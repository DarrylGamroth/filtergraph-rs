//! Centered DO-CRIME covariance sums and direct device input for independent solves.
use super::{Arguments, Bindings, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, Stream, parameter_buffer},
    graph::byte_extent,
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DocrimeCovarianceError as CovarianceError, DocrimeCovarianceInput,
    DocrimeCovarianceInputKind as Sample, DocrimeCovariancePlan, SampleMetadata,
};
use std::sync::Arc;

mod interaction_matrix;
pub use interaction_matrix::CudaDocrimeInteractionMatrix;

const COUNT_NOT_REPRESENTABLE: u32 = u32::MAX - 5;
const NONFINITE_COVARIANCE: u32 = u32::MAX - 4;

struct Sums {
    cross: DeviceBuffer<f32>,
    covariance: DeviceBuffer<f32>,
    record: DeviceBuffer<u64>,
}

impl Sums {
    fn new(stream: &Arc<Stream>, m: usize, n: usize, record_words: usize) -> Result<Self, Error> {
        Ok(Self {
            cross: DeviceBuffer::zeroed(stream, m * n)?,
            covariance: DeviceBuffer::zeroed(stream, n * n)?,
            record: DeviceBuffer::zeroed(stream, record_words)?,
        })
    }
    fn inputs(&self) -> [[u64; 2]; 3] {
        [
            slice(&self.cross),
            slice(&self.covariance),
            kernel_slice::<u64>(self.record.cu_deviceptr(), 1),
        ]
    }
    fn addresses(&self) -> [u64; 3] {
        [
            self.cross.cu_deviceptr(),
            self.covariance.cu_deviceptr(),
            self.record.cu_deviceptr(),
        ]
    }
}

struct Accumulator {
    measurements: DeviceBuffer<f32>,
    corrector: DeviceBuffer<f32>,
    limit: DeviceBuffer<u64>,
    sums: Arc<[Sums; 2]>,
}

impl Bindings for Accumulator {
    const TRACK_PUBLICATION: bool = true;
    fn staging_bytes(&self) -> usize {
        size_of::<[u64; 2]>()
    }
    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        means: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let current = &self.sums[slot];
        let prior = &self.sums[1 - slot];
        let mut slices = vec![
            slice(&self.measurements),
            slice(&self.corrector),
            previous.map_or_else(|| kernel_slice::<f32>(0, 0), slice),
        ];
        slices.extend(prior.inputs());
        slices.extend([
            slice(&self.limit),
            slice(means),
            slice(&current.cross),
            slice(&current.covariance),
            kernel_slice::<[u64; 2]>(current.record.cu_deviceptr(), 1),
            slice(status),
        ]);
        Arguments {
            slices,
            scalars: vec![],
        }
    }
}

/// Accumulate centered cross-covariance and corrector covariance sums on the GPU.
/// A rejected pair retains both previously published matrices and both running means.
pub struct CudaDocrimeCovariance {
    replay: ResidentVector<Accumulator>,
    limit: Option<usize>,
    metadata: Option<SampleMetadata>,
}

impl CudaDocrimeCovariance {
    /// Allocate two sets of running means, covariance sums and sample records.
    pub fn new(device: usize, plan: &DocrimeCovariancePlan<f32>) -> Result<Self, Error> {
        let m = plan.measurement_count();
        let n = plan.corrector_sample_count();
        let limit = plan.sample_limit();
        let lanes = (m * n).max(n * n);
        // Bound both dimensions before adding the two mean extents.
        byte_extent::<f32>(lanes)?;
        let replay = ResidentVector::prepare(
            device,
            lanes,
            m + n,
            "docrime_covariance_f32",
            |stream, _| {
                Ok(Accumulator {
                    measurements: DeviceBuffer::zeroed(stream, m)?,
                    corrector: DeviceBuffer::zeroed(stream, n)?,
                    limit: parameter_buffer(stream, &[limit.unwrap_or_default() as u64])?,
                    sums: Arc::new([Sums::new(stream, m, n, 2)?, Sums::new(stream, m, n, 2)?]),
                })
            },
        )?;
        Ok(Self {
            replay,
            limit,
            metadata: None,
        })
    }

    /// Writable measurement and corrector addresses. Finish device writes before replay,
    /// host upload or destruction. Establish quiescence after any driver failure.
    pub fn input_device_addresses(&self) -> [u64; 2] {
        let b = &self.replay.prepared.buffers;
        [b.measurements.cu_deviceptr(), b.corrector.cu_deviceptr()]
    }

    /// Upload an exposure-associated input pair after checking both extents.
    pub fn upload_inputs(&mut self, input: DocrimeCovarianceInput<'_, f32>) -> Result<(), Error> {
        let b = &self.replay.prepared.buffers;
        let measurements = input.measurements();
        let corrector = input.corrector_sample();
        let m = b.measurements.len();
        let n = b.corrector.len();
        let first = CovarianceError::InputExtent {
            input: Sample::Measurements,
            expected: m,
            actual: measurements.len(),
        };
        let second = CovarianceError::InputExtent {
            input: Sample::CorrectorSample,
            expected: n,
            actual: corrector.len(),
        };
        if measurements.len() != m {
            return Err(first.into());
        }
        if corrector.len() != n {
            return Err(second.into());
        }
        self.replay
            .upload_operand(|b| &b.measurements, measurements, first.into())?;
        self.replay
            .upload_operand(|b| &b.corrector, corrector, second.into())
    }

    /// Adopt the next sample and publish both sums with the measurement metadata.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let m = self.replay.prepared.buffers.measurements.len();
        let n = self.replay.prepared.buffers.corrector.len();
        let result = self.replay.process(|rank| {
            let error = match rank {
                0 => CovarianceError::SampleLimitReached {
                    sample_limit: self.limit?,
                },
                COUNT_NOT_REPRESENTABLE => CovarianceError::SampleCountNotRepresentable,
                NONFINITE_COVARIANCE => CovarianceError::NonFiniteCalculation,
                i if i as usize <= m => CovarianceError::NonFiniteInput {
                    input: Sample::Measurements,
                    index: i as usize - 1,
                },
                i if i as usize <= m + n => CovarianceError::NonFiniteInput {
                    input: Sample::CorrectorSample,
                    index: i as usize - 1 - m,
                },
                _ => return None,
            };
            Some(error.into())
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Begin a new window at the next accepted pair, retaining the last publication.
    pub fn reset(&mut self) {
        self.replay.reset_current()
    }

    /// Last accepted measurement metadata.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only cross sum, corrector sum, UInt64 count and completion byte.
    /// Refresh after publication and finish external reads before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 4], Error> {
        let slot = self.replay.published_slot()?;
        let [cross, covariance, count] = self.replay.prepared.buffers.sums[slot].addresses();
        Ok([cross, covariance, count, count + 8])
    }

    /// Read the centered sums and return the sample count and completion flag.
    pub fn download_outputs(
        &mut self,
        cross: &mut [f32],
        covariance: &mut [f32],
    ) -> Result<(u64, bool), Error> {
        let slot = self.replay.published_slot()?;
        let sums = &self.replay.prepared.buffers.sums[slot];
        if cross.len() != sums.cross.len() || covariance.len() != sums.covariance.len() {
            return Err(Error::Invalid("DO-CRIME covariance output extent"));
        }
        self.replay.download_port(
            |b, i| &b.sums[i].cross,
            cross,
            Error::Invalid("cross covariance extent"),
        )?;
        self.replay.download_port(
            |b, i| &b.sums[i].covariance,
            covariance,
            Error::Invalid("corrector covariance extent"),
        )?;
        let mut record = [0; 2];
        self.replay.download_port(
            |b, i| &b.sums[i].record,
            &mut record,
            Error::Invalid("DO-CRIME sample record extent"),
        )?;
        Ok((record[0], record[1] != 0))
    }
}
