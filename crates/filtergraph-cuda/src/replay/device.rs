use super::Pipeline;
use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, capture, kernel_arg, kernel_slice,
        memcpy_dtoh_async, memcpy_htod_async, pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
};
use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{PreparedGemv, PyramidPixelImagePlan};

const PORT_COUNT: usize = 4;
const THREADS: u32 = 256;

struct PreparedDevice {
    graph: Graph,
    pipeline: Pipeline,
    _device_ports: DeviceBuffer<u64>,
    host_ports: PinnedHostBuffer<u64>,
    host_status: PinnedHostBuffer<i32>,
}

fn capture_device(
    pipeline: &mut Pipeline,
    publish: &Function,
    device_ports: &DeviceBuffer<u64>,
    host_ports: &PinnedHostBuffer<u64>,
    host_status: &mut PinnedHostBuffer<i32>,
) -> Result<Graph, Error> {
    let stream = &pipeline.gpu.stream;
    let buffers = [
        kernel_slice::<u64>(device_ports.cu_deviceptr(), device_ports.len() as u64),
        kernel_slice::<f32>(
            pipeline.pyramid.pixels.cu_deviceptr(),
            pipeline.pyramid.pixels.len() as u64,
        ),
        kernel_slice::<f32>(pipeline.pyramid.mean.cu_deviceptr(), 1),
        kernel_slice::<f32>(
            pipeline.reconstructed.cu_deviceptr(),
            pipeline.reconstructed.len() as u64,
        ),
        kernel_slice::<i32>(pipeline.status.cu_deviceptr(), 1),
    ];

    capture(stream, || {
        // The graph borrows only retained allocations. Each replay installs its
        // four external device addresses through the fixed pinned descriptor.
        unsafe {
            memcpy_htod_async(
                device_ports.cu_deviceptr(),
                host_ports.as_ptr(),
                host_ports.len(),
                stream,
            )?;
        }
        pipeline
            .pyramid
            .enqueue_device(&pipeline.gpu, device_ports, &mut pipeline.status)?;
        pipeline.reconstructor.multiply(
            &pipeline.gpu.blas,
            &pipeline.pyramid.pixels,
            &pipeline.reconstructed,
        )?;
        // The publication kernel validates every reconstructed element first.
        // It only writes the external FP32 outputs when both stages succeeded.
        unsafe {
            launch_kernel_on_stream(
                publish,
                (1, 1, 1),
                (THREADS, 1, 1),
                0,
                stream,
                buffers
                    .each_ref()
                    .map(|view| view.each_ref().map(kernel_arg))
                    .as_flattened_mut(),
            )?;
            memcpy_dtoh_async(
                host_status.as_mut_ptr(),
                pipeline.status.cu_deviceptr(),
                host_status.len(),
                stream,
            )?;
        }
        Ok(())
    })
}

/// Fixed CUDA Graph for pyramid pupil normalization and reconstruction over device buffers.
///
/// The input and outputs stay on the device. Each replay transfers an address
/// descriptor to the GPU and a completion status back to the CPU.
pub struct DevicePyramidPupilReconstruction {
    prepared: GraphResources<PreparedDevice>,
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
        let device_ports = DeviceBuffer::zeroed(&pipeline.gpu.stream, PORT_COUNT)?;
        let publish = pipeline
            .gpu
            .module
            .load_function("publish_pyramid_outputs")?;
        let graph = capture_device(
            &mut pipeline,
            &publish,
            &device_ports,
            &host_ports,
            &mut host_status,
        )?;
        let scratch_addresses = [
            pipeline.image.cu_deviceptr(),
            pipeline.pyramid.pixels.cu_deviceptr(),
            pipeline.pyramid.mean.cu_deviceptr(),
            pipeline.reconstructed.cu_deviceptr(),
        ];
        // Warm replay using internal buffers. Publication skips copies to the
        // corresponding source addresses.
        host_ports
            .as_mut_slice()
            .copy_from_slice(&scratch_addresses);
        drop(lifecycle);
        let mut chain = Self {
            prepared: GraphResources::new(
                pipeline.gpu.stream.clone(),
                PreparedDevice {
                    graph,
                    pipeline,
                    _device_ports: device_ports,
                    host_ports,
                    host_status,
                },
            ),
            faulted: false,
        };
        chain.prepared.graph.upload()?;
        chain.launch()?;
        chain.reset()?;
        Ok(chain)
    }

    fn launch(&mut self) -> Result<(), Error> {
        self.faulted = true;
        // SAFETY: Prepared retains the pipeline and descriptor. Warm-up supplies its own
        // buffers, and process requires valid external ranges through synchronization.
        let launch = unsafe { self.prepared.graph.launch() };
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
                .as_mut_slice()
                .copy_from_slice(&addresses);
            self.launch()?;
            self.prepared
                .pipeline
                .pyramid
                .check_status(self.prepared.host_status[0])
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
        pipeline.pyramid.reset()?;
        pipeline.gpu.stream.synchronize()?;
        self.faulted = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CudaVectorGraph,
        driver::{parameter_buffer, write_parameter},
    };
    use filtergraph_algorithms::{VectorLinearCombinationPlan, VectorOffsetPlan};

    #[test]
    #[ignore = "requires a CUDA device and cuBLAS 13"]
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
        let images = [
            DeviceBuffer::zeroed(&staging, 4).unwrap(),
            DeviceBuffer::zeroed(&staging, 4).unwrap(),
        ];
        let outputs = [
            DeviceBuffer::<f32>::zeroed(&staging, 6).unwrap(),
            DeviceBuffer::<f32>::zeroed(&staging, 6).unwrap(),
        ];
        let mut readback = pinned(staging.context(), 6).unwrap();
        let mut read_output = |buffer: &DeviceBuffer<f32>| -> [f32; 6] {
            // Pinned storage remains live and is read only after D2H completion.
            unsafe {
                memcpy_dtoh_async(
                    readback.as_mut_ptr(),
                    buffer.cu_deviceptr(),
                    readback.len(),
                    &staging,
                )
                .unwrap();
            }
            staging.synchronize().unwrap();
            readback.as_slice().try_into().unwrap()
        };
        let frames = [
            ([1.0; 4], 0, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            ([2.0; 4], 2, [0.0; 6]),
            ([0.5; 4], 0, [0.25, 0.25, 0.25, 0.25, 0.5, 7.5e37]),
            ([f32::NAN; 4], 1, [0.0; 6]),
            ([0.125; 4], 0, [0.25, 0.25, 0.25, 0.25, 0.125, 7.5e37]),
        ];

        for (index, (image, status, expected)) in frames.into_iter().enumerate() {
            let slot = index % 2;
            write_parameter(&images[slot], &image).unwrap();
            let input = images[slot].cu_deviceptr();
            let output = outputs[slot].cu_deviceptr();
            // Retained CUDA allocations are large enough for the four input
            // pixels and the six output values, and staging has completed.
            let result = unsafe { chain.process(input, output, output + 16, output + 20) };
            match status {
                0 => assert!(result.is_ok(), "{result:?}"),
                1 => assert!(matches!(result, Err(Error::InvalidPupil))),
                2 => assert!(matches!(result, Err(Error::NonFiniteReconstruction))),
                _ => unreachable!(),
            }
            assert_eq!(read_output(&outputs[slot]), expected);
        }

        chain.reset().unwrap();
        let input = images[0].cu_deviceptr();
        let output = outputs[0].cu_deviceptr();
        unsafe { chain.process(input, output, output + 16, output + 20) }.unwrap();
        assert_eq!(read_output(&outputs[0]), [0.0, 0.0, 0.0, 0.0, 0.125, 0.0]);
    }

    #[test]
    #[ignore = "requires a CUDA device and cuBLAS 13"]
    fn parallel_flux_rejection_preserves_device_publication() {
        use filtergraph_algorithms::{
            PyramidPixelError, PyramidPupilImageF32, PyramidPupilImageF32Configuration,
        };

        let pupil = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
            image_size: (2, 2),
            pupil_size: (1, 1),
            pupil_origins: vec![[0, 0], [0, 1], [1, 0], [1, 1]],
            pupil_mask: None,
            ordered_sum: false,
            parallel_sum: true,
            minimum_mean_pupil_intensity: Some(0.5),
        })
        .unwrap();
        let matrix = PreparedGemv::new(1, 4, [1., 0., 0., 0.].into()).unwrap();
        let mut chain = DevicePyramidPupilReconstruction::new(0, pupil.plan(), &matrix).unwrap();
        let ctx = chain.prepared.pipeline.gpu.stream.context();
        let staging = ctx.new_stream().unwrap();
        let input = DeviceBuffer::<f32>::zeroed(&staging, 4).unwrap();
        let output = DeviceBuffer::<f32>::zeroed(&staging, 6).unwrap();
        let mut staging_output = pinned(staging.context(), 6).unwrap();
        let mut process = |image: [f32; 4]| {
            write_parameter(&input, &image).unwrap();
            let address = output.cu_deviceptr();
            // The input and each of the three destination ranges are live and
            // disjoint, and the input upload has completed on the staging stream.
            let result =
                unsafe { chain.process(input.cu_deviceptr(), address, address + 16, address + 20) };
            // Pinned storage remains live until the output copy completes.
            unsafe { memcpy_dtoh_async(staging_output.as_mut_ptr(), address, 6, &staging) }
                .unwrap();
            staging.synchronize().unwrap();
            (
                result,
                <[f32; 6]>::try_from(staging_output.as_slice()).unwrap(),
            )
        };
        let (result, published) = process([2.; 4]);
        result.unwrap();
        assert_eq!(published, [0., 0., 0., 0., 2., 0.]);
        let (result, after_rejection) = process([0.5; 4]);
        assert!(matches!(
            result,
            Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
        ));
        assert_eq!(after_rejection, published);
        let (result, recovered) = process([4.; 4]);
        result.unwrap();
        assert_eq!(recovered, [2., 2., 2., 2., 4., 2.]);
    }

    #[test]
    #[ignore = "requires a CUDA device and cuBLAS 13"]
    fn pyramid_reconstruction_feeds_vector_left_device_buffer() {
        let pupil = PyramidPixelImagePlan::from_detector_pupils(
            (2, 2),
            (1, 1),
            &[(0, 0), (0, 1), (1, 0), (1, 1)],
            vec![true],
        )
        .unwrap();
        let matrix = PreparedGemv::new(
            3,
            4,
            [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0].into(),
        )
        .unwrap();
        let mut reconstruction = DevicePyramidPupilReconstruction::new(0, &pupil, &matrix).unwrap();
        let combination = VectorLinearCombinationPlan::new(3, 2.0, -0.5).unwrap();
        let offset = VectorOffsetPlan::new(3)
            .unwrap()
            .with_offset(&[0.5, -1.0, 2.0])
            .unwrap();
        let mut vector =
            CudaVectorGraph::linear_combination_with_offset(0, &combination, &offset).unwrap();
        vector.upload_right(&[2.0, 4.0, 6.0]).unwrap();
        let left = vector.left_device_address();

        let staging = reconstruction
            .prepared
            .pipeline
            .gpu
            .stream
            .context()
            .new_stream()
            .unwrap();
        let pixels = DeviceBuffer::<f32>::zeroed(&staging, 4).unwrap();
        let mean = DeviceBuffer::<f32>::zeroed(&staging, 1).unwrap();
        // The initial gain is zero. The next accepted frames use the gain
        // from means 2 and 4, even though a finite image overflows the sum.
        let frames = [
            ([2.0_f32; 4], Some([-0.5, -3.0, -1.0])),
            ([2.0, 4.0, 6.0, 4.0], Some([13.5, -3.0, 1.0])),
            ([f32::MAX; 4], None),
            ([4.0, 12.0, 8.0, 0.0], Some([9.5, 3.0, -3.0])),
        ];
        let images = frames
            .each_ref()
            .map(|(image, _)| parameter_buffer(&staging, image).unwrap());

        let mut published = None;
        for ((_, expected), image) in frames.into_iter().zip(&images) {
            // All allocations are disjoint and ready on the selected primary
            // context. The producer completes before the vector reads `left`.
            let result = unsafe {
                reconstruction.process(
                    image.cu_deviceptr(),
                    pixels.cu_deviceptr(),
                    mean.cu_deviceptr(),
                    left,
                )
            };
            if let Some(expected) = expected {
                result.unwrap();
                vector.process().unwrap();
                published = Some(vector.output_device_address().unwrap());
                let mut output = [0.0; 3];
                vector.download_output(&mut output).unwrap();
                assert_eq!(output, expected);
            } else {
                assert!(matches!(result, Err(Error::InvalidPupil)), "{result:?}");
                assert_eq!(vector.output_device_address().ok(), published);
            }
        }
    }
}
