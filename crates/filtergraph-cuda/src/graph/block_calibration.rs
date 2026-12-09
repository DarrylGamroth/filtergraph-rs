use std::{ops::Range, sync::Arc};

use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorReadoutCalibrationError, DetectorReadoutCalibrationPlan,
    DetectorReadoutCalibrationProcessError, PixelCalibrationPlan, PixelCalibrationReadoutU16F32,
    PixelCalibrationReadoutU16F32Configuration, PixelCalibrationRowU16F32,
    PixelCalibrationRowU16F32Configuration, PixelCalibrationRowU16F32ProcessError,
    PixelCalibrationRowWorkspace, ProcessError, SampleMetadata,
};

use super::{
    byte_extent,
    operations::{THREADS, grid},
};
use crate::{
    Error,
    block_input::BlockInput,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg, kernel_slice,
        kernel_stream, load_kernels, memcpy_dtoh_async, parameter_buffer, pinned, write_parameter,
    },
    gpu::{GraphResources, lock_lifecycle},
};

enum Plan {
    Row(PixelCalibrationPlan<f32, u16>, PixelCalibrationRowWorkspace),
    Readout(DetectorReadoutCalibrationPlan<f32, u16>),
}

pub(crate) fn readout_window(
    plan: &DetectorReadoutCalibrationPlan<f32, u16>,
    sample: Option<SampleMetadata>,
) -> Result<(SampleMetadata, Range<usize>), Error> {
    let sample = sample.ok_or(DetectorReadoutCalibrationProcessError::MissingSampleMetadata)?;
    let ordinal = usize::try_from(sample.offset())
        .map_err(|_| DetectorReadoutCalibrationProcessError::OrdinalOverflow)?;
    Ok((
        sample,
        plan.calibration_window(ordinal, sample.is_terminal())?,
    ))
}

impl Plan {
    fn window(
        &self,
        sample: Option<SampleMetadata>,
    ) -> Result<(SampleMetadata, Range<usize>), Error> {
        match self {
            Self::Row(_, workspace) => {
                let sample =
                    sample.ok_or(PixelCalibrationRowU16F32ProcessError::MissingSampleMetadata)?;
                Ok((sample, workspace.calibration_window(sample)?))
            }
            Self::Readout(plan) => readout_window(plan, sample),
        }
    }

    fn plane(&self, parameter: CalibrationPlane) -> &[f32] {
        match (self, parameter) {
            (Self::Row(plan, _), CalibrationPlane::Flat) => plan.flat(),
            (Self::Row(plan, _), CalibrationPlane::Background) => plan.background(),
            (Self::Readout(plan), parameter) => parameter.packed(plan),
        }
    }

    fn replace(&self, parameter: CalibrationPlane, values: &[f32]) -> Result<Self, Error> {
        match (self, parameter) {
            (Self::Row(plan, workspace), CalibrationPlane::Flat) => {
                Ok(Self::Row(plan.with_flat(values)?, *workspace))
            }
            (Self::Row(plan, workspace), CalibrationPlane::Background) => {
                Ok(Self::Row(plan.with_background(values)?, *workspace))
            }
            (Self::Readout(plan), parameter) => {
                Ok(Self::Readout(parameter.replace_readout(plan, values)?))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CalibrationPlane {
    Flat,
    Background,
}

impl CalibrationPlane {
    pub(crate) fn packed(self, plan: &DetectorReadoutCalibrationPlan<f32, u16>) -> &[f32] {
        match self {
            Self::Flat => plan.packed_flat(),
            Self::Background => plan.packed_background(),
        }
    }

    pub(crate) fn replace_readout(
        self,
        plan: &DetectorReadoutCalibrationPlan<f32, u16>,
        values: &[f32],
    ) -> Result<DetectorReadoutCalibrationPlan<f32, u16>, DetectorReadoutCalibrationError> {
        match self {
            Self::Flat => plan.with_flat(values),
            Self::Background => plan.with_background(values),
        }
    }
}

struct Prepared {
    // Destroy the graph before the function and all referenced allocations.
    graph: Graph,
    _function: Function,
    stream: Arc<Stream>,
    input: BlockInput,
    _calibrated: DeviceBuffer<f32>,
    flat: DeviceBuffer<f32>,
    background: DeviceBuffer<f32>,
    host_calibrated: PinnedHostBuffer<f32>,
}

/// Prepared U16-to-FP32 calibration for one complete detector block at a time.
///
/// One CUDA Graph replays the block uploads, calibration, and result download
/// using private fixed-address buffers. Each call completes before the next
/// call may use the buffers. Other CUDA libraries sharing the primary context
/// must coordinate device-wide synchronization with graph preparation.
pub struct CudaBlockCalibration {
    plan: Plan,
    prepared: GraphResources<Prepared>,
    pending_discontinuity: bool,
    faulted: bool,
}

impl CudaBlockCalibration {
    /// Prepare detector-row calibration. The sample offset is the first detector row.
    pub fn row(
        device: usize,
        configuration: PixelCalibrationRowU16F32Configuration,
    ) -> Result<Self, Error> {
        let (plan, workspace, formats) =
            PixelCalibrationRowU16F32::prepare(configuration)?.into_parts();
        Self::new(device, Plan::Row(plan, workspace), formats[0].elements())
    }

    /// Prepare readout-block calibration. The sample offset is the acquisition ordinal.
    pub fn readout(
        device: usize,
        configuration: PixelCalibrationReadoutU16F32Configuration,
    ) -> Result<Self, Error> {
        let (plan, _, _) = PixelCalibrationReadoutU16F32::prepare(configuration)?.into_parts();
        let block_elements = plan.readout().block_elements();
        Self::new(device, Plan::Readout(plan), block_elements)
    }

    fn new(device: usize, plan: Plan, block_elements: usize) -> Result<Self, Error> {
        byte_extent::<f32>(block_elements)?;
        byte_extent::<f32>(plan.plane(CalibrationPlane::Flat).len())?;
        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function("calibrate_detector_block")?;
        let flat = parameter_buffer(&stream, plan.plane(CalibrationPlane::Flat))?;
        let background = parameter_buffer(&stream, plan.plane(CalibrationPlane::Background))?;
        let input = BlockInput::new(&stream, byte_extent::<u16>(block_elements)?)?;
        let calibrated = DeviceBuffer::<f32>::zeroed(&stream, block_elements)?;
        let mut host_calibrated = pinned::<f32>(stream.context(), block_elements)?;
        stream.synchronize()?;
        let len = block_elements as u64;
        let slices = [
            kernel_slice::<u16>(input.payload_address(), len),
            kernel_slice::<f32>(flat.cu_deviceptr(), flat.len() as u64),
            kernel_slice::<f32>(background.cu_deviceptr(), background.len() as u64),
            kernel_slice::<f32>(calibrated.cu_deviceptr(), len),
            kernel_slice::<u64>(input.offset_address(), 1),
        ];
        let mut args = slices
            .each_ref()
            .map(|pair| pair.each_ref().map(kernel_arg));
        let graph = capture(&stream, || {
            // SAFETY: The offset and payload are disjoint, aligned slices of the
            // uploaded block. Calibration and output have separate backing storage.
            // Capture copies the packet and orders upload, launch and download.
            unsafe {
                input.enqueue(&stream)?;
                launch_kernel_on_stream(
                    &function,
                    grid(len),
                    (THREADS, 1, 1),
                    0,
                    &stream,
                    args.as_flattened_mut(),
                )?;
                memcpy_dtoh_async(
                    host_calibrated.as_mut_ptr(),
                    calibrated.cu_deviceptr(),
                    host_calibrated.len(),
                    &stream,
                )?;
            }
            Ok(())
        })?;
        drop(lifecycle);
        let calibration = Self {
            plan,
            prepared: GraphResources::new(
                stream.clone(),
                Prepared {
                    graph,
                    _function: function,
                    stream,
                    input,
                    _calibrated: calibrated,
                    flat,
                    background,
                    host_calibrated,
                },
            ),
            pending_discontinuity: false,
            faulted: false,
        };
        calibration.prepared.graph.upload()?;
        calibration.prepared.stream.synchronize()?;
        Ok(calibration)
    }

    /// Return the exact number of input and output elements per block.
    pub fn block_elements(&self) -> usize {
        self.prepared.host_calibrated.len()
    }

    /// Calibrate one complete block and publish its metadata after GPU completion.
    ///
    /// The caller's output and any pending discontinuity are preserved on error.
    /// A driver failure requires preparing a new instance.
    pub fn process(
        &mut self,
        raw: &[u16],
        calibrated: &mut [f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let expected = self.block_elements();
        if raw.len() != expected {
            return Err(ProcessError::InputExtent {
                expected,
                actual: raw.len(),
            }
            .into());
        }
        if calibrated.len() != expected {
            return Err(ProcessError::OutputExtent {
                expected,
                actual: calibrated.len(),
            }
            .into());
        }
        let (sample, window) = self.plan.window(sample)?;
        let prepared = &mut *self.prepared;
        // Enforce the device kernel's bounds even if a plan's window calculation changes.
        if window.len() != expected
            || window.end > prepared.flat.len()
            || window.end > prepared.background.len()
        {
            return Err(Error::Invalid(
                "calibration window exceeds the prepared block or detector extent",
            ));
        }
        prepared.input.stage(window.start, raw);
        // SAFETY: Prepared retains the kernel, device storage and private pinned staging.
        let result =
            unsafe { prepared.graph.launch() }.and_then(|()| prepared.stream.synchronize());
        self.faulted = result.is_err();
        result?;
        calibrated.copy_from_slice(&prepared.host_calibrated);
        let pending = std::mem::take(&mut self.pending_discontinuity);
        Ok(AlgorithmProcessResult::complete_with_metadata(
            sample.with_discontinuity(sample.is_discontinuous() || pending),
        ))
    }

    /// Mark the next successful block discontinuous.
    pub fn reset(&mut self) {
        self.pending_discontinuity = true;
    }

    /// Adopt a complete detector-coordinate flat plane in row-major order.
    pub fn replace_flat(&mut self, flat: &[f32]) -> Result<(), Error> {
        self.replace(CalibrationPlane::Flat, flat)
    }

    /// Adopt a complete detector-coordinate background plane in row-major order.
    pub fn replace_background(&mut self, background: &[f32]) -> Result<(), Error> {
        self.replace(CalibrationPlane::Background, background)
    }

    fn replace(&mut self, parameter: CalibrationPlane, values: &[f32]) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let replacement = self.plan.replace(parameter, values)?;
        let destination = match parameter {
            CalibrationPlane::Flat => &self.prepared.flat,
            CalibrationPlane::Background => &self.prepared.background,
        };
        let result = write_parameter(destination, replacement.plane(parameter));
        self.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.plan = replacement;
        self.pending_discontinuity = true;
        Ok(())
    }
}
