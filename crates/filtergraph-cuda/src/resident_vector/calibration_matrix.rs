//! Complete response cycles, matched first differences and window diagnostics.
use super::{Arguments, Bindings, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, AlgorithmProperties, HadamardInteractionMatrixPlan,
    InteractionMatrixStabilityDiagnostics, InteractionMatrixStabilityError as StabilityError,
    InteractionMatrixStabilityInputKind as Window, InteractionMatrixStabilityPlan,
    InteractionMatrixStabilityStatus as StabilityStatus,
    MatchedCalibrationDifferencingError as DifferenceError,
    MatchedCalibrationDifferencingInputKind as Input,
    MatchedCalibrationDifferencingOutputKind as Output, MatchedCalibrationDifferencingPlan,
    PropertyAssignment, SampleMetadata, StructuredInteractionMatrixError as MatrixError,
    ZonalInteractionMatrixPlan,
};

const NONFINITE_CALCULATION: u32 = u32::MAX - 1;

struct Decoder {
    responses: DeviceBuffer<f32>,
    scales: DeviceBuffer<f32>,
    butterflies: Option<DeviceBuffer<f32>>,
    measurements: usize,
    order: usize,
}

impl Bindings for Decoder {
    fn launch_lanes(&self) -> Option<usize> {
        let blocks = match self.order {
            0 => self.measurements.div_ceil(16) * self.scales.len().div_ceil(16),
            1..=256 => self.measurements.div_ceil(2),
            _ => self.measurements,
        };
        // Small matrices can have more padding than response elements.
        // The kernel steps over any tiles beyond the capped launch.
        Some(
            self.responses
                .len()
                .min(blocks.saturating_mul(super::THREADS as usize)),
        )
    }

    fn arguments(
        &self,
        _: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.responses),
                slice(&self.scales),
                self.butterflies
                    .as_ref()
                    .map_or_else(|| kernel_slice::<f32>(0, 0), slice),
                slice(output),
                slice(status),
            ],
            scalars: vec![self.measurements as u32, self.order as u32],
        }
    }
}

/// Decode a complete row-major response cycle into a measurement-by-corrector matrix.
pub struct CudaStructuredInteractionMatrix {
    replay: ResidentVector<Decoder>,
    metadata: Option<SampleMetadata>,
}

impl CudaStructuredInteractionMatrix {
    /// Capture zonal pair differencing with one calibrated scale per coordinate.
    pub fn zonal(device: usize, plan: &ZonalInteractionMatrixPlan<f32>) -> Result<Self, Error> {
        Self::new(
            device,
            plan.measurement_count(),
            plan.response_count(),
            plan.reciprocal_scales(),
            0,
        )
    }

    /// Capture fast Walsh–Hadamard decoding, excluding the constant column.
    pub fn hadamard(
        device: usize,
        plan: &HadamardInteractionMatrixPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            device,
            plan.measurement_count(),
            plan.response_count(),
            plan.reciprocal_scales(),
            plan.order(),
        )
    }

    fn new(
        device: usize,
        measurements: usize,
        responses: usize,
        scales: &[f32],
        order: usize,
    ) -> Result<Self, Error> {
        let replay = ResidentVector::prepare(
            device,
            responses,
            measurements * scales.len(),
            "structured_interaction_matrix_f32",
            |stream, _| {
                Ok(Decoder {
                    responses: DeviceBuffer::zeroed(stream, responses)?,
                    scales: parameter_buffer(stream, scales)?,
                    butterflies: if order <= 256 {
                        None
                    } else {
                        Some(DeviceBuffer::zeroed(stream, responses / 2)?)
                    },
                    measurements,
                    order,
                })
            },
        )?;
        Ok(Self {
            replay,
            metadata: None,
        })
    }

    /// Writable response cycle. Finish external writes before upload, replay or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.responses.cu_deviceptr()
    }

    /// Upload a cycle in acquisition order, with each measurement vector contiguous.
    pub fn upload_responses(&mut self, responses: &[f32]) -> Result<(), Error> {
        let expected = self.replay.prepared.buffers.responses.len();
        self.replay.upload_operand(
            |b| &b.responses,
            responses,
            MatrixError::ResponseExtent {
                expected,
                actual: responses.len(),
            }
            .into(),
        )
    }

    /// Validate and install the inverse scales without changing the prepared geometry.
    pub fn replace_amplitudes(&mut self, amplitudes: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let b = &self.replay.prepared.buffers;
        if amplitudes.len() != b.scales.len() {
            return Err(Error::Invalid("calibration amplitude extent changed"));
        }
        let result = if b.order == 0 {
            let plan = ZonalInteractionMatrixPlan::new(b.measurements, amplitudes)?;
            write_parameter(&b.scales, plan.reciprocal_scales())
        } else {
            let plan = HadamardInteractionMatrixPlan::new(b.measurements, amplitudes)?;
            write_parameter(&b.scales, plan.reciprocal_scales())
        };
        self.replay.faulted = matches!(result, Err(Error::Driver(_)));
        result
    }

    /// Publish the decoded matrix with the response cycle's metadata.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let count = self.replay.prepared.buffers.responses.len();
        let result = self.replay.process(|rank| match rank {
            NONFINITE_CALCULATION => Some(MatrixError::NonFiniteCalculation.into()),
            i if (i as usize) < count => {
                Some(MatrixError::NonFiniteResponse { index: i as usize }.into())
            }
            _ => None,
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the most recent successful cycle.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only matrix address. Finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published row-major interaction matrix.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = MatrixError::OutputExtent {
            expected: self.replay.extent(),
            actual: output.len(),
        };
        self.replay.download_output(output, error.into())
    }
}

struct Pairs {
    measurements: [DeviceBuffer<f32>; 2],
    corrector: [DeviceBuffer<f32>; 2],
    filtered_corrector: [DeviceBuffer<f32>; 2],
    filtered: [DeviceBuffer<u8>; 2],
}

impl Bindings for Pairs {
    const TRACK_PUBLICATION: bool = true;
    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.measurements[slot]),
                slice(&self.corrector[slot]),
                slice(&self.measurements[1 - slot]),
                slice(&self.corrector[1 - slot]),
                slice(output),
                slice(&self.filtered_corrector[slot]),
                slice(&self.filtered[slot]),
                slice(status),
            ],
            scalars: vec![u32::from(previous.is_some())],
        }
    }
}

/// Matched first differences for a measurement and its exposure-associated corrector sample.
/// The last accepted input pair becomes history by swapping slots.
pub struct CudaMatchedCalibrationDifferencing {
    replay: ResidentVector<Pairs>,
    metadata: Option<SampleMetadata>,
}

impl CudaMatchedCalibrationDifferencing {
    /// Capture priming and recurrent graphs for each publication slot.
    pub fn new(
        device: usize,
        plan: &MatchedCalibrationDifferencingPlan<f32>,
    ) -> Result<Self, Error> {
        let m = plan.measurement_count();
        let n = plan.corrector_sample_count();
        let replay = ResidentVector::prepare(
            device,
            m.max(n),
            m,
            "matched_calibration_differencing_f32",
            |stream, _| {
                let pair = |count| {
                    Ok::<_, Error>([
                        DeviceBuffer::zeroed(stream, count)?,
                        DeviceBuffer::zeroed(stream, count)?,
                    ])
                };
                Ok(Pairs {
                    measurements: pair(m)?,
                    corrector: pair(n)?,
                    filtered_corrector: pair(n)?,
                    filtered: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                })
            },
        )?;
        Ok(Self {
            replay,
            metadata: None,
        })
    }

    fn candidate(&self) -> usize {
        self.replay.published.map_or(0, |slot| 1 - slot)
    }

    /// Writable measurement and corrector addresses. Refresh after every successful replay.
    /// Finish writes before replay, upload or destruction. Prior slots hold committed history.
    pub fn input_device_addresses(&self) -> [u64; 2] {
        let b = &self.replay.prepared.buffers;
        let slot = self.candidate();
        [
            b.measurements[slot].cu_deviceptr(),
            b.corrector[slot].cu_deviceptr(),
        ]
    }

    /// Stage a complete pair, checking both extents before either upload.
    pub fn upload_inputs(&mut self, measurements: &[f32], corrector: &[f32]) -> Result<(), Error> {
        let slot = self.candidate();
        let m = self.replay.extent();
        let n = self.replay.prepared.buffers.corrector[slot].len();
        let first = DifferenceError::InputExtent {
            input: Input::Measurements,
            expected: m,
            actual: measurements.len(),
        };
        let second = DifferenceError::InputExtent {
            input: Input::CorrectorSample,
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
            .upload_operand(|b| &b.measurements[slot], measurements, first.into())?;
        self.replay
            .upload_operand(|b| &b.corrector[slot], corrector, second.into())
    }

    /// Publish priming zeros or a complete pair of differences with measurement metadata.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let m = self.replay.extent();
        let n = self.replay.prepared.buffers.corrector[0].len();
        let result = self.replay.process(|rank| {
            let i = rank as usize;
            let error = if rank == NONFINITE_CALCULATION {
                DifferenceError::NonFiniteCalculation
            } else if i < m {
                DifferenceError::NonFiniteInput {
                    input: Input::Measurements,
                    index: i,
                }
            } else if i < m + n {
                DifferenceError::NonFiniteInput {
                    input: Input::CorrectorSample,
                    index: i - m,
                }
            } else {
                return None;
            };
            Some(error.into())
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the last accepted measurement.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Prime again on the next accepted pair. The last published outputs remain readable.
    pub fn reset(&mut self) {
        self.replay.reset_current()
    }

    /// Read-only filtered measurements, filtered corrector sample and Boolean flag.
    /// Finish reads before the next replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 3], Error> {
        let slot = self.replay.published_slot()?;
        let b = &self.replay.prepared.buffers;
        Ok([
            self.replay.output_device_address()?,
            b.filtered_corrector[slot].cu_deviceptr(),
            b.filtered[slot].cu_deviceptr(),
        ])
    }

    /// Read the published differences. Returns true when both differences are usable.
    pub fn download_outputs(
        &mut self,
        measurements: &mut [f32],
        corrector: &mut [f32],
    ) -> Result<bool, Error> {
        let m = self.replay.extent();
        let n = self.replay.prepared.buffers.corrector[0].len();
        let first = DifferenceError::OutputExtent {
            output: Output::FilteredMeasurements,
            expected: m,
            actual: measurements.len(),
        };
        let second = DifferenceError::OutputExtent {
            output: Output::FilteredCorrectorSample,
            expected: n,
            actual: corrector.len(),
        };
        if measurements.len() != m {
            return Err(first.into());
        }
        if corrector.len() != n {
            return Err(second.into());
        }
        self.replay.download_output(measurements, first.into())?;
        self.replay.download_port(
            |b, slot| &b.filtered_corrector[slot],
            corrector,
            second.into(),
        )?;
        let mut flag = [0];
        self.replay.download_port(
            |b, slot| &b.filtered[slot],
            &mut flag,
            Error::Invalid("filtered flag extent"),
        )?;
        Ok(flag[0] != 0)
    }
}

struct Windows {
    first: DeviceBuffer<f32>,
    second: DeviceBuffer<f32>,
    criteria: DeviceBuffer<f32>,
    squares: DeviceBuffer<f32>,
    indices: [DeviceBuffer<[u64; 3]>; 2],
}

impl Bindings for Windows {
    fn launch_lanes(&self) -> Option<usize> {
        Some(1)
    }
    fn staging_bytes(&self) -> usize {
        size_of::<[u64; 3]>()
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
                slice(&self.first),
                slice(&self.second),
                slice(&self.criteria),
                slice(&self.squares),
                kernel_slice::<[f32; 4]>(output.cu_deviceptr(), 1),
                slice(&self.indices[slot]),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

fn criteria(plan: &InteractionMatrixStabilityPlan<f32>) -> [f32; 3] {
    let c = plan.criteria();
    [
        c.minimum_column_norm(),
        c.maximum_relative_column_difference(),
        c.maximum_relative_frobenius_difference(),
    ]
}

/// Compare independent interaction matrices with ordered column and Frobenius norms.
pub struct CudaInteractionMatrixStability {
    replay: ResidentVector<Windows>,
    plan: InteractionMatrixStabilityPlan<f32>,
    metadata: Option<SampleMetadata>,
}

impl CudaInteractionMatrixStability {
    /// Prepare device windows, one set of column partials and two diagnostic slots.
    pub fn new(device: usize, plan: &InteractionMatrixStabilityPlan<f32>) -> Result<Self, Error> {
        let columns = plan.corrector_coordinate_count();
        let count = plan.measurement_count() * columns;
        let replay = ResidentVector::prepare(
            device,
            count,
            4,
            "interaction_matrix_stability_f32",
            |stream, _| {
                Ok(Windows {
                    first: DeviceBuffer::zeroed(stream, count)?,
                    second: DeviceBuffer::zeroed(stream, count)?,
                    criteria: parameter_buffer(stream, &criteria(plan))?,
                    squares: DeviceBuffer::zeroed(stream, 3 * columns)?,
                    indices: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: *plan,
            metadata: None,
        })
    }

    /// Writable first and second row-major matrices. Finish writes before upload, replay or destruction.
    pub fn input_device_addresses(&self) -> [u64; 2] {
        let b = &self.replay.prepared.buffers;
        [b.first.cu_deviceptr(), b.second.cu_deviceptr()]
    }

    /// Upload one independent measurement-by-corrector window.
    pub fn upload_window(&mut self, input: Window, matrix: &[f32]) -> Result<(), Error> {
        let expected = self.replay.prepared.buffers.first.len();
        let error = StabilityError::InputExtent {
            input,
            expected,
            actual: matrix.len(),
        };
        self.replay.upload_operand(
            |b| match input {
                Window::FirstWindow => &b.first,
                Window::SecondWindow => &b.second,
            },
            matrix,
            error.into(),
        )
    }

    /// Adopt validated relative-difference thresholds for subsequent comparisons.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.prepare_properties(assignments)?;
        let result = write_parameter(&self.replay.prepared.buffers.criteria, &criteria(&next));
        self.replay.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.plan = next;
        Ok(())
    }

    /// Publish all six diagnostic ports with second-window metadata, including failed criteria.
    pub fn process(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let count = self.replay.prepared.buffers.first.len();
        let result = self.replay.process(|rank| {
            let i = rank as usize;
            let error = if rank == NONFINITE_CALCULATION {
                StabilityError::NonFiniteCalculation
            } else if i < count {
                StabilityError::NonFiniteInput {
                    input: Window::FirstWindow,
                    index: i,
                }
            } else if i < 2 * count {
                StabilityError::NonFiniteInput {
                    input: Window::SecondWindow,
                    index: i - count,
                }
            } else {
                return None;
            };
            Some(error.into())
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the most recent successful comparison.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only addresses in declaration order. The status byte occupies the low byte of
    /// the first little-endian UInt64. Finish reads before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 6], Error> {
        let slot = self.replay.published_slot()?;
        let values = self.replay.output_device_address()?;
        let indices = self.replay.prepared.buffers.indices[slot].cu_deviceptr();
        Ok([
            indices,
            indices + 8,
            values,
            values + 8,
            indices + 16,
            values + 12,
        ])
    }

    /// Download both compact records and decode the published criterion and coordinates.
    pub fn download_diagnostics(
        &mut self,
    ) -> Result<InteractionMatrixStabilityDiagnostics<f32>, Error> {
        let mut values = [0.0; 4];
        let mut indices = [[0; 3]];
        self.replay
            .download_output(&mut values, Error::Invalid("stability value extent"))?;
        self.replay.download_port(
            |b, slot| &b.indices[slot],
            &mut indices,
            Error::Invalid("stability index extent"),
        )?;
        let [code, coordinate, peak] = indices[0];
        let corrector_coordinate = coordinate as usize;
        let status = match code {
            0 => StabilityStatus::Valid,
            1 => StabilityStatus::InsufficientColumnNorm {
                corrector_coordinate,
            },
            2 => StabilityStatus::ExcessiveRelativeColumnDifference {
                corrector_coordinate,
            },
            3 => StabilityStatus::ExcessiveRelativeFrobeniusDifference,
            _ => return Err(Error::Invalid("unknown stability status")),
        };
        Ok(InteractionMatrixStabilityDiagnostics::from_parts(
            status,
            [values[0], values[1]],
            values[2],
            peak as usize,
            values[3],
        ))
    }
}
