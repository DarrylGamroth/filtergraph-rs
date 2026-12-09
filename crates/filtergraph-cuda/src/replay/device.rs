use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use filtergraph_algorithms::{PreparedGemv, PyramidPixelImagePlan};

use super::{
    CudaGraph, CudaSlice, DevicePtr, DevicePtrMut, Error, ManuallyDrop, PinnedHostSlice, Pipeline,
    lock_lifecycle, pinned, result, sys,
};

const PORT_COUNT: usize = 4;
const THREADS: u32 = 256;

struct PreparedDevice {
    graph: CudaGraph,
    pipeline: Pipeline,
    _device_ports: CudaSlice<u64>,
    host_ports: PinnedHostSlice<u64>,
    host_status: PinnedHostSlice<i32>,
}

fn capture(
    pipeline: &mut Pipeline,
    publish: &CudaFunction,
    device_ports: &mut CudaSlice<u64>,
    host_ports: &PinnedHostSlice<u64>,
    host_status: &mut PinnedHostSlice<i32>,
) -> Result<CudaGraph, Error> {
    let stream = &pipeline.gpu.stream;
    let addresses = host_ports.as_slice()?;
    let status = host_status.as_mut_slice()?;
    let pixels_len = pipeline.pyramid.pixels.len() as u32;
    let reconstructed_len = pipeline.reconstructed.len() as u32;

    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let captured = (|| -> Result<(), Error> {
        let raw = stream.cu_stream();
        // The graph borrows only retained allocations. Each replay installs its
        // four external device addresses through the fixed pinned descriptor.
        unsafe {
            result::memcpy_htod_async(device_ports.device_ptr_mut(stream).0, addresses, raw)?
        };
        pipeline
            .pyramid
            .enqueue_device(&pipeline.gpu, device_ports, &mut pipeline.status)?;
        pipeline.reconstructor.multiply(
            &pipeline.gpu,
            &pipeline.pyramid.pixels,
            &mut pipeline.reconstructed,
        )?;
        // The publication kernel validates every reconstructed element first.
        // It only writes the external FP32 outputs when both stages succeeded.
        unsafe {
            stream
                .launch_builder(publish)
                .arg(&*device_ports)
                .arg(&pipeline.pyramid.pixels)
                .arg(&pixels_len)
                .arg(&pipeline.pyramid.mean)
                .arg(&pipeline.reconstructed)
                .arg(&reconstructed_len)
                .arg(&mut pipeline.status)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            result::memcpy_dtoh_async(status, pipeline.status.device_ptr(stream).0, raw)?;
        }
        Ok(())
    })();
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    captured?;
    graph?.ok_or(Error::Invalid("empty CUDA graph"))
}

/// Fixed CUDA Graph for pyramid pupil normalization and reconstruction over device buffers.
///
/// The input and outputs stay on the device. Each replay transfers an address
/// descriptor to the GPU and a completion status back to the CPU.
pub struct DevicePyramidPupilReconstruction {
    prepared: ManuallyDrop<PreparedDevice>,
    faulted: bool,
}

impl DevicePyramidPupilReconstruction {
    /// Prepare on the CUDA device's primary context. Geometry and calibration
    /// stay fixed while external buffer addresses can vary between frames.
    /// Other CUDA libraries sharing the context must coordinate device-wide
    /// synchronization with graph preparation.
    pub fn new(
        device: usize,
        pupil: &PyramidPixelImagePlan<f32>,
        reconstructor: &PreparedGemv<f32>,
    ) -> Result<Self, Error> {
        let lifecycle = lock_lifecycle();
        let mut pipeline = Pipeline::new(device, pupil, reconstructor)?;
        let ctx = pipeline.gpu.stream.context();
        let mut host_ports = pinned(ctx, PORT_COUNT)?;
        let mut host_status = pinned(ctx, 1)?;
        let mut device_ports = pipeline.gpu.stream.alloc_zeros(PORT_COUNT)?;
        let publish = pipeline
            .gpu
            .module
            .load_function("publish_pyramid_outputs")?;
        let graph = capture(
            &mut pipeline,
            &publish,
            &mut device_ports,
            &host_ports,
            &mut host_status,
        )?;
        let stream = &pipeline.gpu.stream;
        let scratch_addresses = [
            pipeline.image.device_ptr(stream).0,
            pipeline.pyramid.pixels.device_ptr(stream).0,
            pipeline.pyramid.mean.device_ptr(stream).0,
            pipeline.reconstructed.device_ptr(stream).0,
        ];
        // Warm replay using the internal buffers. The output writes alias the
        // corresponding scratch reads exactly, with one writer per element.
        host_ports
            .as_mut_slice()?
            .copy_from_slice(&scratch_addresses);
        drop(lifecycle);
        let mut chain = Self {
            prepared: ManuallyDrop::new(PreparedDevice {
                graph,
                pipeline,
                _device_ports: device_ports,
                host_ports,
                host_status,
            }),
            faulted: false,
        };
        chain.prepared.graph.upload()?;
        chain.launch()?;
        chain.reset()?;
        Ok(chain)
    }

    fn launch(&mut self) -> Result<(), Error> {
        self.faulted = true;
        let launch = self.prepared.graph.launch();
        let completion = self.prepared.pipeline.gpu.stream.synchronize();
        launch?;
        completion?;
        self.faulted = false;
        Ok(())
    }

    /// Synchronously process one device-resident image into three device buffers.
    ///
    /// A numerical rejection leaves all three output buffers untouched. A
    /// driver error latches the chain and may leave completion indeterminate.
    ///
    /// # Safety
    ///
    /// All addresses must refer to live, aligned, disjoint CUDA memory in the
    /// prepared primary context. They must cover the prepared FP32 extents for
    /// the image, normalized pixels, one mean, and reconstructed vector. The
    /// input must be ready before calling. No caller may access the outputs
    /// concurrently. After a driver error, keep the mappings live until CUDA
    /// establishes quiescence.
    pub unsafe fn process(
        &mut self,
        image: u64,
        pixels: u64,
        mean: u64,
        reconstructed: u64,
    ) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let addresses = [image, pixels, mean, reconstructed];
        if addresses
            .iter()
            .any(|&address| address == 0 || !address.is_multiple_of(align_of::<f32>() as u64))
        {
            return Err(Error::Invalid("null or unaligned CUDA buffer address"));
        }
        let result = (|| {
            self.prepared
                .host_ports
                .as_mut_slice()?
                .copy_from_slice(&addresses);
            self.launch()?;
            match self.prepared.host_status.as_slice()?[0] {
                0 => Ok(()),
                1 => Err(Error::InvalidPupil),
                2 => Err(Error::NonFiniteReconstruction),
                _ => Err(Error::Invalid("unexpected CUDA pyramid completion status")),
            }
        })();
        if matches!(result, Err(Error::Driver(_))) {
            self.faulted = true;
        }
        result
    }

    /// Restore the zero previous-frame gain.
    pub fn reset(&mut self) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        self.faulted = true;
        let pipeline = &mut self.prepared.pipeline;
        pipeline.pyramid.reset(&pipeline.gpu)?;
        pipeline.gpu.stream.synchronize()?;
        self.faulted = false;
        Ok(())
    }
}

impl Drop for DevicePyramidPupilReconstruction {
    fn drop(&mut self) {
        let _lifecycle = lock_lifecycle();
        if self.prepared.pipeline.gpu.stream.synchronize().is_ok() {
            // The graph no longer has any in-flight use of retained buffers.
            unsafe { ManuallyDrop::drop(&mut self.prepared) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device, cuBLAS and NVRTC"]
    fn rotating_device_buffers_preserve_history_and_suppress_rejected_outputs() {
        let pupil = PyramidPixelImagePlan::from_detector_pupils(
            (2, 2),
            (1, 1),
            &[(0, 0), (0, 1), (1, 0), (1, 1)],
            vec![true],
        )
        .unwrap();
        let matrix = PreparedGemv::new(1, 4, [3.0e38, 0.0, 0.0, 0.0].into()).unwrap();
        let mut chain = DevicePyramidPupilReconstruction::new(0, &pupil, &matrix).unwrap();
        let ctx = chain.prepared.pipeline.gpu.stream.context();
        let staging = ctx.new_stream().unwrap();
        let mut images = [
            staging.alloc_zeros(4).unwrap(),
            staging.alloc_zeros(4).unwrap(),
        ];
        let mut outputs = [
            staging.alloc_zeros::<f32>(6).unwrap(),
            staging.alloc_zeros::<f32>(6).unwrap(),
        ];
        let frames = [
            ([1.0; 4], 0, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            ([2.0; 4], 2, [0.0; 6]),
            ([0.5; 4], 0, [0.25, 0.25, 0.25, 0.25, 0.5, 7.5e37]),
            ([f32::NAN; 4], 1, [0.0; 6]),
            ([0.125; 4], 0, [0.25, 0.25, 0.25, 0.25, 0.125, 7.5e37]),
        ];

        for (index, (image, status, expected)) in frames.into_iter().enumerate() {
            let slot = index % 2;
            staging.memcpy_htod(&image, &mut images[slot]).unwrap();
            staging.synchronize().unwrap();
            let (input, _) = images[slot].device_ptr(&staging);
            let (output, _) = outputs[slot].device_ptr_mut(&staging);
            // Retained CUDA allocations are large enough for the four input
            // pixels and the six output values, and staging has completed.
            let result = unsafe { chain.process(input, output, output + 16, output + 20) };
            match status {
                0 => assert!(result.is_ok(), "{result:?}"),
                1 => assert!(matches!(result, Err(Error::InvalidPupil))),
                2 => assert!(matches!(result, Err(Error::NonFiniteReconstruction))),
                _ => unreachable!(),
            }
            assert_eq!(staging.clone_dtoh(&outputs[slot]).unwrap(), expected);
        }

        chain.reset().unwrap();
        let (input, _) = images[0].device_ptr(&staging);
        let (output, _) = outputs[0].device_ptr_mut(&staging);
        unsafe { chain.process(input, output, output + 16, output + 20) }.unwrap();
        assert_eq!(
            staging.clone_dtoh(&outputs[0]).unwrap(),
            [0.0, 0.0, 0.0, 0.0, 0.125, 0.0]
        );
    }
}
