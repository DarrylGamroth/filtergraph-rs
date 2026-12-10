//! Complete four-image SCC calibration responses.
use super::{Arguments, Bindings, ResidentVector, kernel_slice, slice};
use crate::{Error, driver::DeviceBuffer};
use filtergraph_algorithms::{
    AlgorithmProcessResult, SampleMetadata, SccPushPullImageKind as Image,
    SccPushPullResponseError as SampleError, SccPushPullResponseInput, SccPushPullResponsePlan,
};

const IMAGES: [Image; 4] = [
    Image::PushFringed,
    Image::PushUnfringed,
    Image::PullFringed,
    Image::PullUnfringed,
];

struct Buffers {
    images: [DeviceBuffer<f32>; 4],
}

impl Bindings for Buffers {
    const STATUS_WORDS: usize = 2;

    fn arguments(
        &self,
        _: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let mut slices: Vec<_> = self.images.iter().map(slice).collect();
        // The owning CUDA allocation is aligned and these two words are one
        // device atomic UInt64. The low word stores the complete pixel index.
        slices.extend([slice(output), kernel_slice::<u64>(status.cu_deviceptr(), 1)]);
        Arguments {
            slices,
            scalars: vec![],
        }
    }
}

/// Resident complete-frame double difference of the SCC push and pull probes.
pub struct CudaSccPushPullResponse {
    replay: ResidentVector<Buffers>,
    metadata: Option<SampleMetadata>,
}

impl CudaSccPushPullResponse {
    /// Prepare resident storage for four calibration images and their response.
    pub fn new(device: usize, plan: &SccPushPullResponsePlan<f32>) -> Result<Self, Error> {
        let n = plan.pixel_count();
        let replay =
            ResidentVector::prepare(device, n, n, "scc_push_pull_response_f32", |stream, _| {
                Ok(Buffers {
                    images: [
                        DeviceBuffer::zeroed(stream, n)?,
                        DeviceBuffer::zeroed(stream, n)?,
                        DeviceBuffer::zeroed(stream, n)?,
                        DeviceBuffer::zeroed(stream, n)?,
                    ],
                })
            })?;
        Ok(Self {
            replay,
            metadata: None,
        })
    }

    /// Writable primary-context address of the calibration image for this role.
    /// Finish external writes before replay, host upload or destruction. After a
    /// driver error, establish device quiescence before reusing any graph address.
    pub fn input_device_address(&self, image: Image) -> u64 {
        let i = IMAGES
            .iter()
            .position(|&role| role == image)
            .expect("every image role has a buffer");
        self.replay.prepared.buffers.images[i].cu_deviceptr()
    }

    /// Upload the four complete images in their prepared linear pixel order.
    pub fn upload_inputs(&mut self, input: SccPushPullResponseInput<'_, f32>) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let images = [
            input.push_fringed(),
            input.push_unfringed(),
            input.pull_fringed(),
            input.pull_unfringed(),
        ];
        let expected = self.replay.extent();
        for (&values, image) in images.iter().zip(IMAGES) {
            if values.len() != expected {
                return Err(SampleError::ImageExtent {
                    image,
                    expected,
                    actual: values.len(),
                }
                .into());
            }
        }
        for (i, values) in images.into_iter().enumerate() {
            self.replay.upload_operand(
                |b| &b.images[i],
                values,
                SampleError::ImageExtent {
                    image: IMAGES[i],
                    expected,
                    actual: values.len(),
                }
                .into(),
            )?;
        }
        Ok(())
    }

    /// Publish the complete double difference after finite-input and arithmetic validation.
    pub fn process(
        &mut self,
        push_fringed_metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process_rank(|rank| {
            let pixel = rank as u32 as usize;
            let error = match rank >> 32 {
                image @ 0..=3 => SampleError::NonFiniteImage {
                    image: IMAGES[image as usize],
                    pixel,
                },
                4 => SampleError::NonFiniteCalculation { pixel },
                _ => return None,
            };
            Some(error.into())
        })?;
        self.metadata = push_fringed_metadata;
        Ok(push_fringed_metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the last published response when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only primary-context address of the last published response.
    /// Refresh after each success and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published response in prepared pixel order.
    pub fn download_output(&mut self, response: &mut [f32]) -> Result<(), Error> {
        let error = SampleError::ResponseExtent {
            expected: self.replay.extent(),
            actual: response.len(),
        };
        self.replay.download_output(response, error.into())
    }

    /// Retain the last publication. One calibration response carries no history.
    pub fn reset(&mut self) {}
}
