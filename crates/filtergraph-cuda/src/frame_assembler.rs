use std::sync::Arc;

use cuda_core::{bytemuck::NoUninit, launch_kernel_on_stream};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorFrameAssemblerF32, DetectorFrameAssemblerF32Configuration,
    DetectorFrameAssemblerPlan, DetectorFrameAssemblerState, DetectorReadoutCalibrationPlan,
    PixelCalibrationReadoutU16F32, PixelCalibrationReadoutU16F32Configuration, ProcessError,
    SampleMetadata,
};

use crate::{
    Error,
    block_input::BlockInput,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg, kernel_slice,
        kernel_stream, load_kernels, memcpy_dtoh_async, parameter_buffer, pinned, write_parameter,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::{
        CalibrationPlane, byte_extent,
        operations::{THREADS, grid},
        readout_window,
    },
};

struct CalibrationPlanes {
    flat: DeviceBuffer<f32>,
    background: DeviceBuffer<f32>,
}

struct Prepared {
    // Destroy the graph before its kernel and all referenced allocations.
    graph: Graph,
    _function: Function,
    stream: Arc<Stream>,
    input: BlockInput,
    _indices: DeviceBuffer<u32>,
    calibration: Option<CalibrationPlanes>,
    frame: DeviceBuffer<f32>,
    host_frame: PinnedHostBuffer<f32>,
}

impl Prepared {
    fn store_block<T: NoUninit>(
        &mut self,
        block: &[T],
        frame: &mut [f32],
        ordinal: usize,
        terminal: bool,
    ) -> Result<(), Error> {
        // Admission bounds the ordinal and the mapping covers every block in order.
        self.input.stage(ordinal * block.len(), block);
        // SAFETY: Prepared owns this block's staged input, mapping and frame.
        unsafe { self.graph.launch() }?;
        if terminal {
            // This transfer follows the terminal scatter on the same stream. Both
            // allocations have the prepared frame extent and stay live through DMA.
            unsafe {
                memcpy_dtoh_async(
                    self.host_frame.as_mut_ptr(),
                    self.frame.cu_deviceptr(),
                    self.host_frame.len(),
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;
        if terminal {
            frame.copy_from_slice(&self.host_frame);
        }
        Ok(())
    }
}

struct FrameAssembly {
    plan: DetectorFrameAssemblerPlan,
    state: DetectorFrameAssemblerState,
    prepared: GraphResources<Prepared>,
    faulted: bool,
}

enum AssemblyInput<'a> {
    Calibrated(DetectorFrameAssemblerPlan),
    Raw(&'a DetectorReadoutCalibrationPlan<f32, u16>),
}

impl FrameAssembly {
    fn new(device: usize, source: AssemblyInput<'_>) -> Result<Self, Error> {
        // Both the scatter map and the packed calibration planes must describe
        // the same detector. Derive them from a single plan for raw input.
        let (plan, kernel, calibration, block_bytes) = match source {
            AssemblyInput::Calibrated(plan) => {
                let bytes = byte_extent::<f32>(plan.readout().block_elements())?;
                (plan, "assemble_detector_frame_block", None, bytes)
            }
            AssemblyInput::Raw(calibration) => {
                let readout = calibration.readout();
                (
                    DetectorFrameAssemblerPlan::new(readout.clone()),
                    "calibrate_and_assemble_detector_block",
                    Some(calibration),
                    byte_extent::<u16>(readout.block_elements())?,
                )
            }
        };
        let readout = plan.readout();
        let block_elements = readout.block_elements();
        let frame_elements = readout.detector_elements();
        byte_extent::<f32>(frame_elements)?;
        let indices = readout
            .detector_indices()
            .iter()
            .map(|&index| u32::try_from(index))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Error::Invalid("detector index exceeds the CUDA scatter map"))?;

        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function(kernel)?;
        let calibration = calibration
            .map(|plan| -> Result<_, Error> {
                Ok(CalibrationPlanes {
                    flat: parameter_buffer(&stream, plan.packed_flat())?,
                    background: parameter_buffer(&stream, plan.packed_background())?,
                })
            })
            .transpose()?;
        let indices = parameter_buffer(&stream, &indices)?;
        let input = BlockInput::new(&stream, block_bytes)?;
        let frame = DeviceBuffer::<f32>::zeroed(&stream, frame_elements)?;
        let host_frame = pinned::<f32>(stream.context(), frame_elements)?;
        stream.synchronize()?;

        let len = block_elements as u64;
        let mut slices = vec![
            if calibration.is_some() {
                kernel_slice::<u16>(input.payload_address(), len)
            } else {
                kernel_slice::<u32>(input.payload_address(), len)
            },
            kernel_slice::<u32>(indices.cu_deviceptr(), indices.len() as u64),
            kernel_slice::<u32>(frame.cu_deviceptr(), frame_elements as u64),
            kernel_slice::<u64>(input.offset_address(), 1),
        ];
        if let Some(planes) = &calibration {
            slices.extend([
                kernel_slice::<f32>(planes.flat.cu_deviceptr(), planes.flat.len() as u64),
                kernel_slice::<f32>(
                    planes.background.cu_deviceptr(),
                    planes.background.len() as u64,
                ),
            ]);
        }
        let mut arguments: Vec<_> = slices.iter().flatten().map(kernel_arg).collect();
        let graph = capture(&stream, || {
            // SAFETY: The block header and payload are aligned and disjoint.
            // Prepared retains all backing allocations. Frames are only
            // accessed atomically by the scatter until the stream reaches download.
            unsafe {
                input.enqueue(&stream)?;
                launch_kernel_on_stream(
                    &function,
                    grid(len),
                    (THREADS, 1, 1),
                    0,
                    &stream,
                    &mut arguments,
                )?;
            }
            Ok(())
        })?;
        drop(lifecycle);

        let assembler = Self {
            plan,
            state: DetectorFrameAssemblerState::default(),
            prepared: GraphResources::new(
                stream.clone(),
                Prepared {
                    graph,
                    _function: function,
                    stream,
                    input,
                    _indices: indices,
                    calibration,
                    frame,
                    host_frame,
                },
            ),
            faulted: false,
        };
        assembler.prepared.graph.upload()?;
        assembler.prepared.stream.synchronize()?;
        Ok(assembler)
    }

    fn process<T: NoUninit>(
        &mut self,
        block: &[T],
        frame: &mut [f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let result = self.plan.process_sample(
            &mut self.state,
            block.len(),
            frame.len(),
            sample,
            |ordinal, terminal| self.prepared.store_block(block, frame, ordinal, terminal),
        );
        self.faulted = matches!(result, Err(Error::Driver(_)));
        result
    }
}

/// Prepared Float32 readout-block assembly with a device-resident detector frame.
pub struct CudaDetectorFrameAssembler(FrameAssembly);

impl CudaDetectorFrameAssembler {
    /// Prepare a fixed-address scatter graph. Other primary-context users must
    /// coordinate device-wide synchronization with graph capture.
    pub fn new(
        device: usize,
        configuration: DetectorFrameAssemblerF32Configuration,
    ) -> Result<Self, Error> {
        let (plan, _, _) = DetectorFrameAssemblerF32::prepare(configuration)?.into_parts();
        Ok(Self(FrameAssembly::new(
            device,
            AssemblyInput::Calibrated(plan),
        )?))
    }

    /// Scatter an admitted block. Only a completed frame is copied to the caller.
    pub fn process(
        &mut self,
        block: &[f32],
        frame: &mut [f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.0.process(block, frame, sample)
    }

    /// Abandon the partial frame and mark the next complete frame discontinuous.
    pub fn reset(&mut self) {
        self.0.state.reset();
    }
}

/// Calibrates raw UInt16 readout blocks directly into a device-resident detector frame.
pub struct CudaCalibratedFrameAssembler {
    assembly: FrameAssembly,
    calibration: DetectorReadoutCalibrationPlan<f32, u16>,
    pending_discontinuity: bool,
}

impl CudaCalibratedFrameAssembler {
    /// Prepare the calibration planes, readout mapping and fused scatter graph.
    /// Other primary-context users must coordinate device-wide synchronization with capture.
    pub fn new(
        device: usize,
        configuration: PixelCalibrationReadoutU16F32Configuration,
    ) -> Result<Self, Error> {
        let (calibration, _, _) =
            PixelCalibrationReadoutU16F32::prepare(configuration)?.into_parts();
        let assembly = FrameAssembly::new(device, AssemblyInput::Raw(&calibration))?;
        Ok(Self {
            assembly,
            calibration,
            pending_discontinuity: false,
        })
    }

    /// Consume a raw block. Calibration errors do not reach the assembler.
    /// An admitted terminal block downloads the complete detector-order image.
    /// Invalid input or output extents leave the frame and pending discontinuity unchanged.
    pub fn process(
        &mut self,
        raw: &[u16],
        frame: &mut [f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        if self.assembly.faulted {
            return Err(Error::Faulted);
        }
        let expected = self.calibration.readout().block_elements();
        if raw.len() != expected {
            return Err(ProcessError::InputExtent {
                expected,
                actual: raw.len(),
            }
            .into());
        }
        let (sample, _) = readout_window(&self.calibration, sample)?;
        let sample =
            sample.with_discontinuity(sample.is_discontinuous() || self.pending_discontinuity);
        let publication = self.assembly.process(raw, frame, Some(sample))?;
        // Both declarations consumed the block, including when assembly deferred.
        // A failed call must preserve this marker for a retry.
        self.pending_discontinuity = false;
        Ok(publication)
    }

    /// Reset both declarations and abandon any partial frame.
    pub fn reset(&mut self) {
        self.assembly.state.reset();
        self.pending_discontinuity = true;
    }

    /// Adopt a flat plane in detector coordinates for subsequent blocks.
    pub fn replace_flat(&mut self, flat: &[f32]) -> Result<(), Error> {
        self.replace(CalibrationPlane::Flat, flat)
    }

    /// Adopt a background plane in detector coordinates for subsequent blocks.
    pub fn replace_background(&mut self, background: &[f32]) -> Result<(), Error> {
        self.replace(CalibrationPlane::Background, background)
    }

    fn replace(&mut self, parameter: CalibrationPlane, values: &[f32]) -> Result<(), Error> {
        if self.assembly.faulted {
            return Err(Error::Faulted);
        }
        let plan = parameter.replace_readout(&self.calibration, values)?;
        let planes = self
            .assembly
            .prepared
            .calibration
            .as_ref()
            .expect("calibrated assembler retains calibration planes");
        let destination = match parameter {
            CalibrationPlane::Flat => &planes.flat,
            CalibrationPlane::Background => &planes.background,
        };
        let result = write_parameter(destination, parameter.packed(&plan));
        self.assembly.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.calibration = plan;
        self.pending_discontinuity = true;
        Ok(())
    }
}
