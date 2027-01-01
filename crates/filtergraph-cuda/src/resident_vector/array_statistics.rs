//! Ordered per-element Float64 statistics over resident Float32 arrays.
use super::{Arguments, Bindings, Companion, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer},
    graph::operations::THREADS,
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, ArrayStatisticsError as SampleError, ArrayStatisticsMode,
    ArrayStatisticsOutput, ArrayStatisticsPlan, SampleMetadata,
};

struct Sample {
    state: DeviceBuffer<[f64; 3]>,
    variance: DeviceBuffer<f32>,
    stddev: DeviceBuffer<f32>,
    count: DeviceBuffer<u64>,
    flags: DeviceBuffer<[u8; 2]>,
}

struct Buffers {
    input: DeviceBuffer<f32>,
    history: Option<DeviceBuffer<f32>>,
    samples: [Sample; 2],
    window: DeviceBuffer<u64>,
    alpha: DeviceBuffer<f64>,
    mode: u32,
}

impl Bindings for Buffers {
    const TRACK_PUBLICATION: bool = true;

    fn staging_bytes(&self) -> usize {
        size_of::<u64>()
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let retained = &self.samples[1 - slot];
        let candidate = &self.samples[slot];
        Arguments {
            slices: vec![
                slice(&self.input),
                self.history
                    .as_ref()
                    .map_or(kernel_slice::<f32>(0, 0), slice),
                slice(&retained.state),
                slice(&retained.count),
                slice(&self.alpha),
                slice(&self.window),
                slice(&candidate.state),
                slice(output),
                slice(&candidate.variance),
                slice(&candidate.stddev),
                slice(&candidate.count),
                slice(&candidate.flags),
                slice(status),
            ],
            scalars: vec![self.mode, u32::from(previous.is_some())],
        }
    }

    fn companion_blocks(&self) -> u32 {
        (self.input.len() as u32).div_ceil(THREADS)
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _: Option<&DeviceBuffer<f32>>,
        _: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(
                    self.history
                        .as_ref()
                        .expect("sliding statistics retain a ring"),
                ),
                slice(&self.samples[slot].count),
                slice(&self.window),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Captured online array statistics with device-resident accepted history.
pub struct CudaArrayStatistics {
    replay: ResidentVector<Buffers>,
    metadata: Option<SampleMetadata>,
}

impl CudaArrayStatistics {
    /// Prepare finite, sliding, or exponential statistics from the validated CPU plan.
    pub fn new(device: usize, plan: &ArrayStatisticsPlan) -> Result<Self, Error> {
        let n = plan.elements();
        let sliding = plan.mode() == ArrayStatisticsMode::Sliding;
        let companion = sliding.then_some(Companion::After("commit_array_statistics_sample_f32"));
        // One warp per block spreads the per-channel history scans across
        // more SMs. The separate ring commit keeps the standard block size.
        let replay = ResidentVector::capture(
            device,
            n,
            n,
            ("array_statistics_f32", 32),
            companion,
            None,
            |stream, _| {
                let sample = || -> Result<Sample, Error> {
                    Ok(Sample {
                        state: DeviceBuffer::zeroed(stream, n)?,
                        variance: DeviceBuffer::zeroed(stream, n)?,
                        stddev: DeviceBuffer::zeroed(stream, n)?,
                        count: DeviceBuffer::zeroed(stream, 1)?,
                        flags: DeviceBuffer::zeroed(stream, 1)?,
                    })
                };
                let history = if sliding {
                    Some(DeviceBuffer::zeroed(stream, n * plan.window_samples())?)
                } else {
                    None
                };
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, n)?,
                    history,
                    samples: [sample()?, sample()?],
                    window: parameter_buffer(stream, &[plan.window_samples() as u64])?,
                    alpha: parameter_buffer(stream, &[plan.alpha()])?,
                    mode: match plan.mode() {
                        ArrayStatisticsMode::Finite => 0,
                        ArrayStatisticsMode::Sliding => 1,
                        ArrayStatisticsMode::Exponential => 2,
                    },
                })
            },
        )?;
        Ok(Self {
            replay,
            metadata: None,
        })
    }

    /// Writable primary-context address of the complete input sample.
    /// Finish external writes before replay, host upload or destruction. After
    /// a driver error, establish quiescence before reusing a graph address.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload the entire prepared array in port order.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, input, SampleError::DimensionMismatch.into())
    }

    /// Update the sample count and statistics or retain the frozen finite result.
    /// A rejected sample leaves all outputs, history, and metadata unchanged.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|rank| {
            let error = match rank {
                1 => SampleError::NonFiniteInput,
                2 => SampleError::SampleCountOverflow,
                3 => SampleError::NonFiniteOutput,
                _ => return None,
            };
            Some(error.into())
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the most recent successful publication when supplied.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only addresses for mean, variance, standard deviation, count, complete
    /// and variance-valid. Refresh after success and finish reads before replay or drop.
    pub fn output_device_addresses(&self) -> Result<[u64; 6], Error> {
        let slot = self.replay.published_slot()?;
        let sample = &self.replay.prepared.buffers.samples[slot];
        let flags = sample.flags.cu_deviceptr();
        Ok([
            self.replay.output_device_address()?,
            sample.variance.cu_deviceptr(),
            sample.stddev.cu_deviceptr(),
            sample.count.cu_deviceptr(),
            flags,
            flags + 1,
        ])
    }

    /// Download the six published ports in declaration order.
    pub fn download_outputs(
        &mut self,
        (mean, variance, stddev, count, complete, valid): ArrayStatisticsOutput<'_>,
    ) -> Result<(), Error> {
        let n = self.replay.extent();
        if mean.len() != n
            || variance.len() != n
            || stddev.len() != n
            || count.len() != 1
            || complete.len() != 1
            || valid.len() != 1
        {
            return Err(SampleError::DimensionMismatch.into());
        }
        self.replay
            .download_output(mean, SampleError::DimensionMismatch.into())?;
        self.replay.download_port(
            |b, slot| &b.samples[slot].variance,
            variance,
            SampleError::DimensionMismatch.into(),
        )?;
        self.replay.download_port(
            |b, slot| &b.samples[slot].stddev,
            stddev,
            SampleError::DimensionMismatch.into(),
        )?;
        self.replay.download_port(
            |b, slot| &b.samples[slot].count,
            count,
            SampleError::DimensionMismatch.into(),
        )?;
        let mut flags = [[0; 2]];
        self.replay.download_port(
            |b, slot| &b.samples[slot].flags,
            &mut flags,
            SampleError::DimensionMismatch.into(),
        )?;
        [complete[0], valid[0]] = flags[0].map(|flag| flag != 0);
        Ok(())
    }

    /// Re-prime statistics on the next accepted sample.
    pub fn reset(&mut self) {
        self.replay.reset_current()
    }
}
