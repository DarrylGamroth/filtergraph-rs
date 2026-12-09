use std::{mem::ManuallyDrop, sync::Arc};

use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorFrameAssemblerF32, DetectorFrameAssemblerF32Configuration,
    DetectorFrameAssemblerPlan, DetectorFrameAssemblerState, SampleMetadata,
};

use crate::{
    Error,
    block_input::BlockInput,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg,
        kernel_stream, load_kernels, memcpy_dtoh_async, parameter_buffer, pinned,
    },
    gpu::lock_lifecycle,
    graph::{
        byte_extent,
        operations::{THREADS, grid},
    },
};

struct Prepared {
    // Destroy the graph before its kernel and all referenced allocations.
    graph: Graph,
    _function: Function,
    stream: Arc<Stream>,
    input: BlockInput,
    _indices: DeviceBuffer<u64>,
    frame: DeviceBuffer<f32>,
    host_frame: PinnedHostBuffer<f32>,
}

impl Prepared {
    fn store_block(
        &mut self,
        block: &[f32],
        frame: &mut [f32],
        ordinal: usize,
        terminal: bool,
    ) -> Result<(), Error> {
        // Admission bounds the ordinal and the mapping covers every block in order.
        self.input.stage(ordinal * block.len(), block);
        self.graph.launch()?;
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

/// Prepared Float32 readout-block assembly with a device-resident detector frame.
///
/// The readout mapping and replay addresses are fixed at preparation. A complete
/// frame is copied to the caller after its terminal block finishes on the GPU.
pub struct CudaDetectorFrameAssembler {
    plan: DetectorFrameAssemblerPlan,
    state: DetectorFrameAssemblerState,
    prepared: ManuallyDrop<Prepared>,
    faulted: bool,
}

impl CudaDetectorFrameAssembler {
    /// Prepare a CUDA Graph using the portable detector-frame assembler configuration.
    /// Other CUDA users sharing the primary context must coordinate device-wide
    /// synchronization with graph capture.
    pub fn new(
        device: usize,
        configuration: DetectorFrameAssemblerF32Configuration,
    ) -> Result<Self, Error> {
        let (plan, _, _) = DetectorFrameAssemblerF32::prepare(configuration)?.into_parts();
        let readout = plan.readout();
        let block_elements = readout.block_elements();
        let frame_elements = readout.detector_elements();
        let block_bytes = byte_extent::<f32>(block_elements)?;
        byte_extent::<f32>(frame_elements)?;
        let indices = readout
            .detector_indices()
            .iter()
            .map(|&index| index as u64)
            .collect::<Vec<_>>();

        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function("assemble_detector_frame_block")?;
        let indices = parameter_buffer(&stream, &indices)?;
        let input = BlockInput::new(&stream, block_bytes)?;
        let frame = DeviceBuffer::<f32>::zeroed(&stream, frame_elements)?;
        let host_frame = pinned::<f32>(stream.context(), frame_elements)?;
        stream.synchronize()?;

        let len = block_elements as u64;
        let graph = capture(&stream, || {
            // The graph retains fixed buffer addresses. The packed upload precedes
            // the scatter on this stream, and launch copies the scalar arguments.
            unsafe {
                input.enqueue(&stream)?;
                launch_kernel_on_stream(
                    &function,
                    grid(len),
                    (THREADS, 1, 1),
                    0,
                    &stream,
                    &mut [
                        kernel_arg(&input.payload_address()),
                        kernel_arg(&indices.cu_deviceptr()),
                        kernel_arg(&frame.cu_deviceptr()),
                        kernel_arg(&len),
                        kernel_arg(&input.offset_address()),
                    ],
                )?;
            }
            Ok(())
        })?;
        drop(lifecycle);

        let assembler = Self {
            plan,
            state: DetectorFrameAssemblerState::default(),
            prepared: ManuallyDrop::new(Prepared {
                graph,
                _function: function,
                stream,
                input,
                _indices: indices,
                frame,
                host_frame,
            }),
            faulted: false,
        };
        assembler.prepared.graph.upload()?;
        assembler.prepared.stream.synchronize()?;
        Ok(assembler)
    }

    /// Consume a readout block at the acquisition ordinal supplied by its metadata.
    /// The caller's frame stays unchanged until an admitted terminal block completes.
    pub fn process(
        &mut self,
        block: &[f32],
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

    /// Abandon the partial frame and mark the next complete frame discontinuous.
    pub fn reset(&mut self) {
        self.state.reset();
    }
}

impl Drop for CudaDetectorFrameAssembler {
    fn drop(&mut self) {
        let _lifecycle = lock_lifecycle();
        if self.prepared.stream.synchronize().is_ok() {
            // Retain graph resources if CUDA cannot establish that DMA is idle.
            unsafe { ManuallyDrop::drop(&mut self.prepared) };
        }
    }
}
