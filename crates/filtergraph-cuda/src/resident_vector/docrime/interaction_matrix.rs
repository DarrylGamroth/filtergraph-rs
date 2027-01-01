use super::{
    Arguments, Bindings, COUNT_NOT_REPRESENTABLE, CudaDocrimeCovariance, ResidentVector, Sums,
    slice,
};
use crate::{
    Error,
    driver::{DeviceBuffer, Function, Stream, parameter_buffer, write_parameter},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, AlgorithmProperties, DocrimeClosedLoopInteractionMatrixPlan as Closed,
    DocrimeCovariances, DocrimeInteractionMatrixDiagnostics as Diagnostics,
    DocrimeInteractionMatrixError as MatrixError, DocrimeInteractionMatrixInputKind as Input,
    DocrimeInteractionMatrixStage as Stage, DocrimeInteractionMatrixStatus as Status,
    DocrimeOpenLoopInteractionMatrixPlan as Open, PropertyAssignment, SampleMetadata,
};
use std::sync::Arc;

const NONFINITE_CORRELATION: u32 = u32::MAX - 3;
const NONFINITE_FACTOR: u32 = u32::MAX - 2;
const NONFINITE_SOLVE: u32 = u32::MAX - 1;

enum Plan {
    Open(Open<f32>),
    Closed(Closed<f32>),
}
impl Plan {
    fn dimensions(&self) -> (usize, usize) {
        match self {
            Self::Open(p) => (p.measurement_count(), p.corrector_coordinate_count()),
            Self::Closed(p) => (p.measurement_count(), p.corrector_coordinate_count()),
        }
    }
    fn properties(&self) -> [f32; 4] {
        let (criteria, gain) = match self {
            Self::Open(p) => (p.criteria(), 1.0),
            Self::Closed(p) => (p.criteria(), p.loop_gain()),
        };
        [
            criteria.minimum_corrector_variance(),
            criteria.maximum_absolute_corrector_correlation(),
            criteria.minimum_factorization_pivot_ratio(),
            gain,
        ]
    }
}

enum Source {
    Direct(Sums),
    Accumulated(Arc<[Sums; 2]>),
}

impl Source {
    fn slot(&self, index: usize) -> &Sums {
        match self {
            Self::Direct(sums) => sums,
            Self::Accumulated(slots) => &slots[index],
        }
    }

    fn direct(&self) -> Result<&Sums, Error> {
        match self {
            Self::Direct(sums) => Ok(sums),
            Self::Accumulated(_) => Err(Error::Invalid(
                "DO-CRIME input belongs to the covariance accumulator",
            )),
        }
    }
}

struct Solve {
    source: Source,
    properties: DeviceBuffer<f32>,
    pairs_kernel: Function,
    factor_kernel: Function,
    update_kernel: Function,
    factor: DeviceBuffer<f32>,
    measurements: usize,
    record: [DeviceBuffer<u64>; 2],
    metrics: [DeviceBuffer<f32>; 2],
    order: usize,
}

impl Bindings for Solve {
    fn capture_modes(&self) -> &'static [Option<u32>] {
        match self.source {
            Source::Direct(_) => &[Some(0)],
            Source::Accumulated(_) => &[Some(0), Some(1)],
        }
    }
    fn bind_mode(&self, mode: u32, args: &mut Arguments) {
        args.slices
            .push(slice(&self.source.slot(mode as usize).cross));
    }
    fn enqueue_before(
        &self,
        mode: Option<u32>,
        slot: usize,
        stream: &Stream,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        let mut args = Arguments {
            slices: vec![
                slice(&self.properties),
                slice(&self.factor),
                slice(output),
                slice(&self.record[slot]),
                slice(&self.metrics[slot]),
                slice(status),
            ],
            scalars: vec![self.order as u32],
        };
        let source = self
            .source
            .slot(mode.expect("captured DO-CRIME source") as usize);
        let [cross, covariance, count] = source.inputs();
        let pairs = Arguments {
            slices: vec![
                slice(&self.factor),
                slice(output),
                slice(status),
                cross,
                covariance,
                count,
            ],
            scalars: vec![self.order as u32],
        };
        // Eight warps per block, one warp per covariance row.
        pairs.launch(&self.pairs_kernel, self.order.div_ceil(8) as u32, stream)?;
        args.slices.extend([covariance, count]);
        args.scalars.push(0);
        // Each update accumulates one completed panel into the unfinished
        // lower triangle. Keep this width in sync with the device code.
        const PANEL: usize = 16;
        for base in (0..self.order).step_by(PANEL) {
            if base != 0 {
                let update = Arguments {
                    slices: vec![
                        slice(&self.factor),
                        slice(&self.record[slot]),
                        slice(status),
                    ],
                    scalars: vec![self.order as u32, base as u32],
                };
                let remaining = self.order - base;
                let blocks = (remaining * remaining).div_ceil(256);
                update.launch(&self.update_kernel, blocks as u32, stream)?;
            }
            args.scalars[1] = base as u32;
            args.launch(&self.factor_kernel, 1, stream)?;
        }
        Ok(())
    }
    fn launch_lanes(&self) -> Option<usize> {
        // One warp per measurement, striding over rows for narrow matrices.
        Some(self.measurements * self.order.min(32))
    }
    fn staging_bytes(&self) -> usize {
        size_of::<[u64; 4]>()
    }
    fn arguments(
        &self,
        slot: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.properties),
                slice(&self.factor),
                slice(output),
                slice(&self.record[slot]),
                slice(status),
            ],
            scalars: vec![self.order as u32],
        }
    }
}

/// Open- or closed-loop DO-CRIME solve with device-resident Cholesky scratch.
/// Conditioning failures publish diagnostics and a zero matrix. Malformed inputs
/// or nonfinite arithmetic keep the previous matrix and diagnostics published.
pub struct CudaDocrimeInteractionMatrix {
    replay: ResidentVector<Solve>,
    plan: Plan,
    metadata: Option<SampleMetadata>,
}

impl CudaDocrimeInteractionMatrix {
    /// Capture an open-loop solve with independently writable input ports.
    pub fn open_loop(device: usize, plan: &Open<f32>) -> Result<Self, Error> {
        Self::new(device, Plan::Open(*plan), None)
    }
    /// Capture a closed-loop solve with independently writable input ports.
    pub fn closed_loop(device: usize, plan: &Closed<f32>) -> Result<Self, Error> {
        Self::new(device, Plan::Closed(*plan), None)
    }
    /// Capture the open-loop solve against both publication slots of the accumulator.
    pub fn open_loop_from(source: &CudaDocrimeCovariance, plan: &Open<f32>) -> Result<Self, Error> {
        Self::new(0, Plan::Open(*plan), Some(source))
    }
    /// Capture the closed-loop solve against both publication slots of the accumulator.
    pub fn closed_loop_from(
        source: &CudaDocrimeCovariance,
        plan: &Closed<f32>,
    ) -> Result<Self, Error> {
        Self::new(0, Plan::Closed(*plan), Some(source))
    }

    fn new(
        device: usize,
        plan: Plan,
        source: Option<&CudaDocrimeCovariance>,
    ) -> Result<Self, Error> {
        let (m, n) = plan.dimensions();
        let stream = if let Some(source) = source {
            source.replay.ensure_healthy()?;
            let b = &source.replay.prepared.buffers;
            if (b.measurements.len(), b.corrector.len()) != (m, n) {
                return Err(Error::Invalid(
                    "DO-CRIME accumulator and solve dimensions differ",
                ));
            }
            Some(source.replay.prepared.stream.clone())
        } else {
            None
        };
        let replay = ResidentVector::capture(
            device,
            n * n,
            m * n,
            ("docrime_interaction_matrix_f32", 32),
            None,
            stream,
            |stream, module| {
                let source = match source {
                    Some(producer) => {
                        Source::Accumulated(producer.replay.prepared.buffers.sums.clone())
                    }
                    None => Source::Direct(Sums::new(stream, m, n, 1)?),
                };
                Ok(Solve {
                    source,
                    properties: parameter_buffer(stream, &plan.properties())?,
                    pairs_kernel: module.load_function("docrime_pairs_f32")?,
                    update_kernel: module.load_function("docrime_update_f32")?,
                    factor_kernel: module.load_function("docrime_factor_f32")?,
                    factor: DeviceBuffer::zeroed(stream, n * n)?,
                    measurements: m,
                    record: [
                        DeviceBuffer::zeroed(stream, 4)?,
                        DeviceBuffer::zeroed(stream, 4)?,
                    ],
                    metrics: [
                        DeviceBuffer::zeroed(stream, 4)?,
                        DeviceBuffer::zeroed(stream, 4)?,
                    ],
                    order: n,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan,
            metadata: None,
        })
    }

    /// Writable cross sum, corrector sum and UInt64 sample count for independent input.
    /// Finish external writes before upload, replay or destruction.
    pub fn input_device_addresses(&self) -> Result<[u64; 3], Error> {
        self.replay.ensure_healthy()?;
        Ok(self.replay.prepared.buffers.source.direct()?.addresses())
    }

    /// Upload frozen row-major sums and sample count to an independent solve.
    pub fn upload_inputs(&mut self, input: DocrimeCovariances<'_, f32>) -> Result<(), Error> {
        let b = self.replay.prepared.buffers.source.direct()?;
        let cross = input.measurement_corrector_cross_covariance_sum();
        let covariance = input.corrector_covariance_sum();
        let first = MatrixError::InputExtent {
            input: Input::MeasurementCorrectorCrossCovarianceSum,
            expected: b.cross.len(),
            actual: cross.len(),
        };
        let second = MatrixError::InputExtent {
            input: Input::CorrectorCovarianceSum,
            expected: b.covariance.len(),
            actual: covariance.len(),
        };
        if cross.len() != b.cross.len() {
            return Err(first.into());
        }
        if covariance.len() != b.covariance.len() {
            return Err(second.into());
        }
        self.replay
            .upload_operand(|b| &b.source.slot(0).cross, cross, first.into())?;
        self.replay
            .upload_operand(|b| &b.source.slot(0).covariance, covariance, second.into())?;
        self.replay.upload_operand(
            |b| &b.source.slot(0).record,
            &[input.sample_count() as u64],
            Error::Invalid("DO-CRIME input sample count extent"),
        )
    }

    /// Validate a complete threshold and gain transaction before device adoption.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = match self.plan {
            Plan::Open(p) => Plan::Open(p.prepare_properties(assignments)?),
            Plan::Closed(p) => Plan::Closed(p.prepare_properties(assignments)?),
        };
        let result = write_parameter(&self.replay.prepared.buffers.properties, &next.properties());
        self.replay.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.plan = next;
        Ok(())
    }

    /// Compare independently supplied covariance sums using cross-covariance metadata.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay.prepared.buffers.source.direct()?;
        self.solve(0, metadata)
    }

    /// Solve directly from the last accepted sample on the bound accumulator.
    /// Both the identity check and the borrow are needed to keep slot selection
    /// and the lifetime of external device reads consistent with the publication.
    pub fn process_accumulated(
        &mut self,
        source: &CudaDocrimeCovariance,
    ) -> Result<AlgorithmProcessResult, Error> {
        let Source::Accumulated(slots) = &self.replay.prepared.buffers.source else {
            return Err(Error::Invalid("DO-CRIME solve requires independent input"));
        };
        if !Arc::ptr_eq(slots, &source.replay.prepared.buffers.sums) {
            return Err(Error::Invalid(
                "DO-CRIME accumulator differs from the captured source",
            ));
        }
        self.solve(source.replay.published_slot()?, source.metadata)
    }

    fn solve(
        &mut self,
        mode: usize,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let (m, n) = self.plan.dimensions();
        let cross = m * n;
        let square = n * n;
        let result = metadata.map_or_else(
            AlgorithmProcessResult::complete,
            AlgorithmProcessResult::complete_with_metadata,
        );
        self.replay.process_mode(mode, result, |rank| {
            let i = rank as usize;
            let error = if i < cross {
                MatrixError::NonFiniteInput {
                    input: Input::MeasurementCorrectorCrossCovarianceSum,
                    index: i,
                }
            } else if i < cross + square {
                MatrixError::NonFiniteInput {
                    input: Input::CorrectorCovarianceSum,
                    index: i - cross,
                }
            } else if i < cross + 2 * square {
                let offset = i - cross - square;
                MatrixError::NonSymmetricCorrectorCovariance {
                    row: offset / n,
                    column: offset % n,
                }
            } else if i == COUNT_NOT_REPRESENTABLE as usize {
                MatrixError::SampleCountNotRepresentable
            } else {
                let stage = match u32::try_from(rank).ok()? {
                    NONFINITE_CORRELATION => Stage::CorrectorCorrelation,
                    NONFINITE_FACTOR => Stage::Factorization,
                    NONFINITE_SOLVE => Stage::Solve,
                    _ => return None,
                };
                MatrixError::NonFiniteCalculation { stage }
            };
            Some(error.into())
        })?;
        self.metadata = metadata;
        Ok(result)
    }

    /// Metadata of the last published result.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only matrix and diagnostic addresses in declaration order.
    /// The status byte is the low byte of the first little-endian UInt64.
    /// Refresh after publication and finish external reads before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 7], Error> {
        let slot = self.replay.published_slot()?;
        let b = &self.replay.prepared.buffers;
        let record = b.record[slot].cu_deviceptr();
        let metrics = b.metrics[slot].cu_deviceptr();
        Ok([
            self.replay.output_device_address()?,
            record,
            record + 8,
            record + 24,
            metrics,
            metrics + 8,
            metrics + 12,
        ])
    }

    /// Download the last published matrix in measurement-by-corrector order.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = MatrixError::OutputExtent {
            expected: self.replay.extent(),
            actual: output.len(),
        };
        self.replay.download_output(output, error.into())
    }

    /// Read all six diagnostic ports from the two contiguous device records.
    pub fn download_diagnostics(&mut self) -> Result<Diagnostics<f32>, Error> {
        let mut record = [0; 4];
        let mut metrics = [0.0; 4];
        self.replay.download_port(
            |b, i| &b.record[i],
            &mut record,
            Error::Invalid("DO-CRIME status extent"),
        )?;
        self.replay.download_port(
            |b, i| &b.metrics[i],
            &mut metrics,
            Error::Invalid("DO-CRIME diagnostic extent"),
        )?;
        let [code, a, b, samples] = record;
        let corrector_coordinate = a as usize;
        let status = match code {
            0 => Status::Valid,
            1 => Status::InsufficientSamples,
            2 => Status::InsufficientCorrectorVariance {
                corrector_coordinate,
            },
            3 => Status::ExcessiveCorrectorCorrelation {
                first: a as usize,
                second: b as usize,
            },
            4 => Status::NonPositiveDefinite {
                corrector_coordinate,
            },
            5 => Status::InsufficientFactorizationPivot {
                corrector_coordinate,
            },
            _ => return Err(Error::Invalid("invalid DO-CRIME conditioning status")),
        };
        Ok(Diagnostics::from_parts(
            status,
            samples as usize,
            [metrics[0], metrics[1]],
            metrics[2],
            metrics[3],
        ))
    }
}
