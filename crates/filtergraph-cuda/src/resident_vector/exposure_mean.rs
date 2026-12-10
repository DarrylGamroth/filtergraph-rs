//! Exposure-weighted accumulation with device-resident Float64 sums.
use filtergraph_algorithms::{
    AlgorithmProcessResult, ExposureMeanError, ExposureMeanPlan, ExposureMeanProgress,
    ProcessError, SampleMetadata,
};

use super::{Arguments, Bindings, Companion, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer},
};

const STARTS_EXPOSURE: u64 = 1;
const COMPLETES_EXPOSURE: u64 = 2;
type Overlaps = [[u64; 2]; 2];

struct Buffers {
    input: DeviceBuffer<f32>,
    overlaps: DeviceBuffer<[u64; 2]>,
    exposure_ns: DeviceBuffer<f64>,
    sums: DeviceBuffer<u64>,
}

impl Bindings for Buffers {
    fn staging_bytes(&self) -> usize {
        size_of::<Overlaps>()
    }

    fn companion_blocks(&self) -> u32 {
        (self.input.len() as u32).div_ceil(super::THREADS)
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![slice(&self.input), slice(status)],
            scalars: vec![],
        }
    }

    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.overlaps),
                slice(&self.exposure_ns),
                slice(&self.sums),
                slice(output),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Float32 exposure mean that publishes at the end of a complete exposure.
///
/// Float64 sums stay resident on the device. The host supplies fast-tick
/// metadata and receives the publication metadata. After a driver failure,
/// establish device quiescence before reusing a device address.
pub struct CudaExposureMean {
    replay: ResidentVector<Buffers>,
    plan: ExposureMeanPlan,
    progress: ExposureMeanProgress,
}

impl CudaExposureMean {
    /// Prepare an exposure-weighted mean with its declared input extent and timing.
    pub fn new(device: usize, plan: &ExposureMeanPlan) -> Result<Self, Error> {
        let extent = plan.extent();
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            extent,
            "exposure_mean_f32",
            Some(Companion::Before("validate_temporal_input_f32")),
            |stream, _| {
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, extent)?,
                    overlaps: DeviceBuffer::zeroed(stream, 2)?,
                    exposure_ns: parameter_buffer(stream, &[plan.exposure_ns() as f64])?,
                    sums: DeviceBuffer::zeroed(stream, extent)?,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: *plan,
            progress: ExposureMeanProgress::default(),
        })
    }

    /// Writable Float32 input in the prepared device's primary CUDA context.
    /// Finish external writes before processing the corresponding metadata.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload the complete held input vector for one fast tick.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        let error = ProcessError::InputExtent {
            expected: self.plan.extent(),
            actual: input.len(),
        };
        self.replay.upload_operand(
            |buffers| &buffers.input,
            input,
            ExposureMeanError::Process(error).into(),
        )
    }

    /// Admit the current tick and publish a mean only when a complete exposure is covered.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay.ensure_healthy()?;
        let metadata = metadata.ok_or(ExposureMeanError::MissingSampleMetadata)?;
        let step = self.plan.prepare_step(self.progress, metadata)?;
        let result = step.result();
        if step.requires_finite_input() {
            let mut overlaps: Overlaps = [[0; 2]; 2];
            for (packet, overlap) in overlaps.iter_mut().zip(step.overlaps()) {
                let mut flags = 0;
                if overlap.starts_exposure {
                    flags |= STARTS_EXPOSURE;
                }
                if overlap.completes_exposure {
                    flags |= COMPLETES_EXPOSURE;
                }
                *packet = [(overlap.duration_ns as f64).to_bits(), flags];
            }
            self.replay.upload_operand(
                |buffers| &buffers.overlaps,
                &overlaps,
                Error::Invalid("exposure overlap staging extent differs from preparation"),
            )?;
            self.replay.process_frame(result, |rank| {
                (rank == 1).then(|| ExposureMeanError::NonFiniteInput.into())
            })?;
        }
        self.progress = step.progress();
        Ok(result)
    }

    /// Discard incomplete coverage and begin a new fast-tick epoch.
    /// The last complete mean remains published.
    pub fn reset(&mut self) {
        self.progress = ExposureMeanProgress::default();
    }

    /// Read-only address of the last complete mean.
    /// Finish external reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last complete Float32 mean.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = ProcessError::OutputExtent {
            expected: self.plan.extent(),
            actual: output.len(),
        };
        self.replay
            .download_output(output, ExposureMeanError::Process(error).into())
    }
}
