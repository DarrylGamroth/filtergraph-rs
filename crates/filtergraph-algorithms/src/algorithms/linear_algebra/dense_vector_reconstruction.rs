//! Explicitly ordered dense reconstruction with caller-supplied scientific schemas.
#[cfg(feature = "blas")]
use super::matrix_vector::max_abs_row_sum;
use super::matrix_vector::{RowMajorPupil, validate_result, validate_vectors};
use crate::{AlgorithmOperationPlan, GemvError, PreparedGemv, PreparedGemvError};
use alloc::{string::String, sync::Arc, vec, vec::Vec};

#[cfg(feature = "blas")]
mod active_rows;
mod structured;
use super::scaled_half::ScaledHalf;
use structured::Structured;

/// A prepared FP32 projection. Two-axis tip-tilt and centroid correction, and native
/// physical-to-controller feedback, accumulate in FP64 before the FP32 port.
#[derive(Clone, Debug)]
pub struct DenseVectorReconstructorPlan {
    rows: usize,
    columns: usize,
    coefficients: Coefficients,
}

/// Prepared, independently row-scaled binary16 reconstruction coefficients.
/// Values are stored column-major with one Float32 scale per output row.
pub struct ScaledHalfCoefficients<'a> {
    /// Packed binary16 coefficients.
    pub values: &'a [half::f16],
    /// Multipliers applied to the corresponding decoded output row.
    pub row_scales: &'a [f32],
}

/// Compact Float32 coefficients prepared from an exact matrix structure.
#[derive(Clone, Copy, Debug)]
pub enum StructuredF32Coefficients<'a> {
    /// Scalar multiplier shared by all diagonal entries.
    Uniform(f32),
    /// Independent diagonal multipliers.
    Diagonal(&'a [f32]),
    /// One ordered input index for each output row, with unit gain.
    Selection(&'a [usize]),
}

#[derive(Clone, Debug)]
enum Coefficients {
    // SCC and Shack–Hartmann retain their direct FP32 product.
    DirectF32(PreparedGemv<f32>),
    TipTilt(PreparedGemv<f32>),
    Controller(PreparedGemv<f32>),
    PupilF32 {
        dense: PreparedGemv<f32>,
        #[cfg(feature = "blas")]
        active: Option<PupilRows>,
    },
    RowMajorPupil(RowMajorPupil),
    F32 {
        dense: PreparedGemv<f32>,
        detect_structure: bool,
        #[cfg(feature = "blas")]
        active: Option<active_rows::ActiveRows>,
    },
    Structured(Structured),
    ScaledHalf(ScaledHalf),
}

#[cfg(feature = "blas")]
#[derive(Clone, Debug)]
struct PupilRows {
    rows: core::ops::Range<usize>,
    input_limit: f32,
}

#[cfg(feature = "blas")]
impl PupilRows {
    fn prepare(dense: &PreparedGemv<f32>) -> Option<Self> {
        let matrix = dense.matrix();
        let columns = dense.columns();
        let row_count = dense.rows();
        if !(128..=512).contains(&row_count)
            || matrix.len() < 1 << 18
            || !filtergraph_blas::supports_sgemv_dimensions(row_count, columns)
        {
            return None;
        }

        // Leave signed zero coefficients in the evaluated rows.
        let mut active = matrix
            .chunks_exact(columns)
            .enumerate()
            .filter(|(_, row)| row.iter().any(|value| value.to_bits() != 0));
        let (first, _) = active.next()?;
        let last = active.next_back().map_or(first, |(row, _)| row);
        // Keep groups of eight whole so the dispatched kernel need not move
        // active rows from a full group into its scalar tail.
        let rows = (first / 8 * 8)..(last + 1).next_multiple_of(8).min(row_count);
        if rows.len() > row_count / 2 {
            return None;
        }

        let row_bound =
            max_abs_row_sum(&matrix[rows.start * columns..rows.end * columns], columns).max(1.0);
        let rounding = columns as f64 * f64::from(f32::EPSILON);
        let input_limit = (f64::from(f32::MAX) / 8.0 / row_bound * (1.0 - rounding)) as f32;
        Some(Self { rows, input_limit })
    }

    // Called after `multiply_with` validates the vectors.
    fn multiply(&self, dense: &PreparedGemv<f32>, output: &mut [f32], input: &[f32]) {
        let matrix = dense.matrix();
        let columns = dense.columns();
        if filtergraph_blas::sgemv_default_float_mode()
            && input.iter().all(|value| value.abs() <= self.input_limit)
        {
            let rows = self.rows.clone();
            output[..rows.start].fill(0.0);
            output[rows.end..].fill(0.0);
            let coefficients = &matrix[rows.start * columns..rows.end * columns];
            super::multiply_row_major(coefficients, rows.len(), columns, input, &mut output[rows]);
            return;
        }
        super::multiply_row_major(matrix, dense.rows(), columns, input, output);
    }
}

fn controller_projection(configuration: &DenseVectorReconstructorF32Configuration) -> bool {
    use crate::schemas::{
        CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_CONSTRAINT_FEEDBACK_V1,
        CONTROLLER_RESIDUAL_ERROR_V1, NATIVE_PDM_CONSTRAINT_FEEDBACK_V1,
    };
    match (
        configuration.input_schema.as_str(),
        configuration.output_schema.as_str(),
    ) {
        (CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_RESIDUAL_ERROR_V1) => {
            configuration.input_count == 2
        }
        (NATIVE_PDM_CONSTRAINT_FEEDBACK_V1, CONTROLLER_CONSTRAINT_FEEDBACK_V1) => true,
        _ => false,
    }
}

fn wide_dot(row: &[f32], input: &[f32]) -> f32 {
    if input.len() == 2 {
        let first = f64::from(row[0]) * f64::from(input[0]);
        return num_traits::Float::mul_add(f64::from(row[1]), f64::from(input[1]), first) as f32;
    }

    // Preserve the GPU's lane order and binary reduction on every CPU.
    let mut partials = [0.0_f64; 32];
    for (i, (&a, &x)) in row.iter().zip(input).enumerate() {
        let sum = &mut partials[i % 32];
        *sum = num_traits::Float::mul_add(f64::from(a), f64::from(x), *sum);
    }
    for stride in [16, 8, 4, 2, 1] {
        for lane in 0..stride {
            partials[lane] += partials[lane + stride];
        }
    }
    partials[0] as f32
}

fn matrix_elements(rows: usize, columns: usize) -> Result<usize, PreparedGemvError> {
    if rows == 0 || columns == 0 {
        return Err(PreparedGemvError::EmptyDimension);
    }
    rows.checked_mul(columns)
        .filter(|&n| n <= u32::MAX as usize / size_of::<f32>())
        .ok_or(PreparedGemvError::ExtentOverflow)
}

impl PreparedGemv<f32> {
    // Keep I4Q's public GEMV plan while sharing extent checks and zero initialization
    // with the slope and selected-pixel adapters.
    pub(crate) fn from_sensor_calibration(
        rows: usize,
        columns: usize,
        initial: Option<Vec<f32>>,
    ) -> Result<Self, PreparedGemvError> {
        let count = matrix_elements(rows, columns)?;
        Self::new(
            rows,
            columns,
            initial.unwrap_or_else(|| vec![0.0; count]).into(),
        )
    }
}

impl DenseVectorReconstructorPlan {
    pub(crate) fn from_sensor_calibration(
        rows: usize,
        columns: usize,
        storage: &str,
        initial: Option<Vec<f32>>,
    ) -> Result<Self, PreparedGemvError> {
        if storage == "fp32" {
            let dense = PreparedGemv::from_sensor_calibration(rows, columns, initial)?;
            return Ok(Self::direct(dense));
        }
        let count = matrix_elements(rows, columns)?;
        if storage != "fp16" {
            return Err(PreparedGemvError::InvalidCoefficientStorage);
        }
        Self::new(
            rows,
            columns,
            storage,
            initial.unwrap_or_else(|| vec![0.0; count]),
        )
    }

    pub(crate) fn from_pupil_calibration(
        rows: usize,
        columns: usize,
        storage: &str,
        initial: Option<Vec<f32>>,
    ) -> Result<Self, PreparedGemvError> {
        let count = matrix_elements(rows, columns)?;
        let matrix = || initial.unwrap_or_else(|| vec![0.0; count]);
        match storage {
            "fp32" | "fp32-row-major" => {
                Self::pupil(storage == "fp32-row-major", rows, columns, matrix().into())
            }
            "fp16" => Self::new(rows, columns, storage, matrix()),
            _ => Err(PreparedGemvError::InvalidCoefficientStorage),
        }
    }

    fn pupil(
        row_major: bool,
        rows: usize,
        columns: usize,
        matrix: Arc<[f32]>,
    ) -> Result<Self, PreparedGemvError> {
        let coefficients = if row_major {
            Coefficients::RowMajorPupil(RowMajorPupil::new(rows, columns, matrix)?)
        } else {
            let dense = PreparedGemv::new(rows, columns, matrix)?;
            Coefficients::PupilF32 {
                #[cfg(feature = "blas")]
                active: PupilRows::prepare(&dense),
                dense,
            }
        };
        Ok(Self {
            rows,
            columns,
            coefficients,
        })
    }

    fn direct(dense: PreparedGemv<f32>) -> Self {
        Self {
            rows: dense.rows(),
            columns: dense.columns(),
            coefficients: Coefficients::DirectF32(dense),
        }
    }

    fn tip_tilt(rows: usize, values: Arc<[f32]>) -> Result<Self, PreparedGemvError> {
        Ok(Self {
            rows,
            columns: 2,
            coefficients: Coefficients::TipTilt(PreparedGemv::new(rows, 2, values)?),
        })
    }

    fn controller(
        rows: usize,
        columns: usize,
        values: Arc<[f32]>,
    ) -> Result<Self, PreparedGemvError> {
        Ok(Self {
            rows,
            columns,
            coefficients: Coefficients::Controller(PreparedGemv::new(rows, columns, values)?),
        })
    }

    fn new(
        rows: usize,
        columns: usize,
        storage: &str,
        matrix: impl AsRef<[f32]> + Into<Arc<[f32]>>,
    ) -> Result<Self, PreparedGemvError> {
        let coefficients = match storage {
            "fp32" | "structured-fp32" => {
                let detect_structure = storage == "structured-fp32";
                if detect_structure
                    && let Some(prepared) = Structured::prepare(rows, columns, matrix.as_ref())
                {
                    Coefficients::Structured(prepared)
                } else {
                    let dense = PreparedGemv::new(rows, columns, matrix.into())?;
                    Coefficients::F32 {
                        #[cfg(feature = "blas")]
                        active: active_rows::ActiveRows::prepare(&dense),
                        dense,
                        detect_structure,
                    }
                }
            }
            "fp16" => Coefficients::ScaledHalf(ScaledHalf::new(rows, columns, matrix.as_ref())?),
            _ => return Err(PreparedGemvError::InvalidCoefficientStorage),
        };
        Ok(Self {
            rows,
            columns,
            coefficients,
        })
    }

    /// Validates a replacement matrix in the plan's existing coefficient storage.
    pub fn replace(&self, values: &[f32]) -> Result<Self, PreparedGemvError> {
        let storage = match self.coefficients {
            Coefficients::PupilF32 { .. } | Coefficients::RowMajorPupil(_) => {
                return Self::pupil(
                    matches!(self.coefficients, Coefficients::RowMajorPupil(_)),
                    self.rows,
                    self.columns,
                    Arc::from(values),
                );
            }
            Coefficients::TipTilt(_) => return Self::tip_tilt(self.rows, Arc::from(values)),
            Coefficients::Controller(_) => {
                return Self::controller(self.rows, self.columns, Arc::from(values));
            }
            Coefficients::DirectF32(_) => {
                return PreparedGemv::new(self.rows, self.columns, Arc::from(values))
                    .map(Self::direct);
            }
            Coefficients::F32 {
                detect_structure: true,
                ..
            }
            | Coefficients::Structured(_) => "structured-fp32",
            Coefficients::F32 { .. } => "fp32",
            Coefficients::ScaledHalf(_) => "fp16",
        };
        Self::new(self.rows, self.columns, storage, values)
    }

    /// Number of output coordinates.
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Number of ordered input samples.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Borrow the plain FP32 GEMV when storage is fixed to an uncompressed matrix.
    pub fn prepared_gemv(&self) -> Option<&PreparedGemv<f32>> {
        match &self.coefficients {
            Coefficients::DirectF32(dense)
            | Coefficients::F32 {
                dense,
                detect_structure: false,
                ..
            } => Some(dense),
            _ => None,
        }
    }

    /// Row-major X/Y pairs requiring FP64 projection before conversion to FP32.
    pub fn tip_tilt_coefficients(&self) -> Option<&[f32]> {
        match &self.coefficients {
            Coefficients::TipTilt(matrix) => Some(matrix.matrix()),
            _ => None,
        }
    }

    /// Row-major FP32 coefficients requiring an FP64 dot product.
    pub fn fp64_accumulation_coefficients(&self) -> Option<&[f32]> {
        match &self.coefficients {
            Coefficients::TipTilt(matrix) | Coefficients::Controller(matrix) => {
                Some(matrix.matrix())
            }
            _ => None,
        }
    }

    /// Returns the row-major calibration when the plan uses a direct Float32 matrix.
    pub fn matrix(&self) -> Option<&[f32]> {
        self.prepared_gemv()
            .map(PreparedGemv::matrix)
            .or_else(|| match &self.coefficients {
                Coefficients::RowMajorPupil(pupil) => Some(pupil.matrix()),
                Coefficients::TipTilt(matrix) | Coefficients::Controller(matrix) => {
                    Some(matrix.matrix())
                }
                Coefficients::PupilF32 { dense, .. } | Coefficients::F32 { dense, .. } => {
                    Some(dense.matrix())
                }
                _ => None,
            })
    }

    /// Returns prepared structured coefficients when the matrix admits compact storage.
    pub fn structured_coefficients(&self) -> Option<StructuredF32Coefficients<'_>> {
        let Coefficients::Structured(matrix) = &self.coefficients else {
            return None;
        };
        Some(match matrix {
            Structured::Uniform(value) => StructuredF32Coefficients::Uniform(*value),
            Structured::Diagonal(values) => StructuredF32Coefficients::Diagonal(values),
            Structured::Selection(indices) => StructuredF32Coefficients::Selection(indices),
        })
    }

    /// Returns the packed calibration when binary16 coefficient storage is selected.
    pub fn scaled_half_coefficients(&self) -> Option<ScaledHalfCoefficients<'_>> {
        if let Coefficients::ScaledHalf(matrix) = &self.coefficients {
            let (values, row_scales) = matrix.coefficients();
            Some(ScaledHalfCoefficients { values, row_scales })
        } else {
            None
        }
    }
}

impl<'a> From<&'a DenseVectorReconstructorPlan> for AlgorithmOperationPlan<'a> {
    fn from(plan: &'a DenseVectorReconstructorPlan) -> Self {
        match &plan.coefficients {
            Coefficients::DirectF32(dense)
            | Coefficients::PupilF32 { dense, .. }
            | Coefficients::F32 { dense, .. } => Self::DenseF32(dense),
            // A plain external SGEMV would silently change the projection precision.
            Coefficients::TipTilt(_)
            | Coefficients::Controller(_)
            | Coefficients::RowMajorPupil(_)
            | Coefficients::Structured(_)
            | Coefficients::ScaledHalf(_) => Self::StoredDenseF32,
        }
    }
}

/// Execution scratch for a prepared Float32 dense reconstructor.
pub struct DenseVectorReconstructorWorkspace {
    #[cfg(feature = "blas")]
    wide: Option<filtergraph_blas::SgemvWorkspace>,
}

impl DenseVectorReconstructorWorkspace {
    pub(crate) fn new(_plan: &DenseVectorReconstructorPlan) -> Self {
        Self {
            #[cfg(feature = "blas")]
            wide: match _plan.coefficients {
                Coefficients::F32 { .. } | Coefficients::Structured(_) => {
                    // A subsequent parameter may require dense scratch.
                    filtergraph_blas::SgemvWorkspace::for_wide_matrix(_plan.rows, _plan.columns)
                }
                _ => None,
            },
        }
    }

    fn product(&mut self, matrix: &[f32], input: &[f32], output: &mut [f32]) {
        #[cfg(feature = "blas")]
        if let Some(wide) = &mut self.wide {
            wide.multiply_rows(matrix, input, output);
            return;
        }
        super::multiply_row_major(matrix, output.len(), input.len(), input, output);
    }

    pub(crate) fn multiply(
        &mut self,
        plan: &DenseVectorReconstructorPlan,
        output: &mut [f32],
        input: &[f32],
    ) -> Result<(), GemvError> {
        match &plan.coefficients {
            #[cfg(feature = "blas")]
            Coefficients::PupilF32 {
                dense,
                active: Some(active),
            } => dense.multiply_with(output, input, |out, x| active.multiply(dense, out, x)),
            Coefficients::DirectF32(dense) | Coefficients::PupilF32 { dense, .. } => {
                dense.multiply(output, input)
            }
            Coefficients::TipTilt(dense) | Coefficients::Controller(dense) => {
                dense.multiply_with(output, input, |out, input| {
                    for (value, row) in out.iter_mut().zip(dense.matrix().chunks_exact(input.len()))
                    {
                        *value = wide_dot(row, input);
                    }
                })
            }
            Coefficients::RowMajorPupil(pupil) => pupil.multiply(output, input),
            Coefficients::F32 {
                dense,
                #[cfg(feature = "blas")]
                active,
                ..
            } => {
                #[cfg(feature = "blas")]
                if let Some(rows) = active
                    && input.len() == plan.columns
                    && output.len() == plan.rows
                    && rows.accepts(input)
                {
                    rows.multiply(self, dense, output, input);
                    return validate_result(output);
                }
                dense.multiply_with(output, input, |out, x| self.product(dense.matrix(), x, out))
            }
            Coefficients::Structured(matrix) => {
                validate_vectors(plan.rows, plan.columns, output, input)?;
                matrix.multiply(output, input);
                validate_result(output)
            }
            Coefficients::ScaledHalf(matrix) => {
                validate_vectors(plan.rows, plan.columns, output, input)?;
                matrix.multiply(output, input);
                validate_result(output)
            }
        }
    }
}

crate::filtergraph_algorithm! {
    /// Dense reconstruction without implicit ordering, sign, scale or unit conversion.
    ///
    /// See [`DenseVectorReconstructorF32Configuration`] for preparation and coordinate
    /// conventions.
    pub DenseVectorReconstructorF32 {
        label="dense-vector-reconstructor-f32";
        /// Prepare [`DenseVectorReconstructorF32`]. Order matrix columns like the input
        /// vector and rows like the output vector. Bind the coefficient schema to this
        /// ordering even for compact storage.
        configuration DenseVectorReconstructorF32Configuration {
            /// Number of inputs.
            input_count:usize=GraphRebuild;
            /// Number of outputs.
            output_count:usize=GraphRebuild;
            /// Starting linear map from measurement columns to output rows.
            initial_reconstructor:Option<Vec<f32>>=Construction;
            /// Scientific schema identifier for input.
            input_schema:String=GraphRebuild;
            /// Scientific schema identifier for output.
            output_schema:String=GraphRebuild;
            /// Scientific schema identifier for reconstructor.
            reconstructor_schema:String=GraphRebuild;
            /// Storage representation of the reconstruction coefficients.
            coefficient_storage:String=GraphRebuild, default=String::from("fp32");
        }
        plan=DenseVectorReconstructorPlan;operation=DenseF32;workspace=DenseVectorReconstructorWorkspace;properties=none;
        dimensions|plan,_workspace|{inputs_count=plan.columns();outputs_count=plan.rows();}
        inputs{ordered_input:f32[inputs_count]="ordered-input",schema=configuration.input_schema.as_str(), optional_sample_metadata = ["chopped_image_kind", "trigger_state", "acquisition_identity", "exposure_duration_nanoseconds"];}
        outputs{output:f32[outputs_count]="output",schema=configuration.output_schema.as_str(),metadata_from="ordered-input";}
        parameters{reconstructor:f32[outputs_count,inputs_count]="reconstructor",schema=configuration.reconstructor_schema.as_str(),replace|plan,values|{plan.replace(values)};}
        parameter_error=PreparedGemvError;
        prepare|configuration|{
            let rows=configuration.output_count;let columns=configuration.input_count;
            let count=matrix_elements(rows,columns)?;
            let storage = configuration.coefficient_storage.as_str();
            let controller = storage == "fp32" && controller_projection(&configuration);
            let plan = match configuration.initial_reconstructor {
                matrix if columns == 2 && storage == "fp32"
                    && configuration.reconstructor_schema == crate::schemas::TIP_TILT_TO_ACTUATORS_V1 =>
                    DenseVectorReconstructorPlan::tip_tilt(rows, matrix.unwrap_or_else(|| vec![0.0; count]).into())?,
                matrix if controller => DenseVectorReconstructorPlan::controller(
                    rows, columns, matrix.unwrap_or_else(|| vec![0.0; count]).into())?,
                None if storage == "structured-fp32" && rows == columns => DenseVectorReconstructorPlan {
                    rows, columns, coefficients: Coefficients::Structured(Structured::Uniform(0.0)),
                },
                matrix => DenseVectorReconstructorPlan::new(rows, columns, storage, matrix.unwrap_or_else(|| vec![0.0; count]))?,
            };
            let workspace = DenseVectorReconstructorWorkspace::new(&plan);
            Ok((plan, workspace))
        }
        prepare_error=PreparedGemvError;
        process|plan,workspace|{workspace.multiply(plan,output,ordered_input)}
        process_error=GemvError;
        sample_rejection |error| { matches!(error, GemvError::NonFiniteInput) }
    }
}

#[cfg(all(test, feature = "blas"))]
mod tests {
    use super::*;

    #[test]
    fn pupil_span_reuses_dense_coefficients_and_preserves_rejection() {
        let (rows, columns) = (130, 2048);
        let mut matrix = vec![0.0; rows * columns];
        matrix[11 * columns..29 * columns].fill(2.0);
        matrix[35 * columns] = -0.0;
        let coefficients = Arc::from(matrix.as_slice());
        let plan =
            DenseVectorReconstructorPlan::pupil(false, rows, columns, Arc::clone(&coefficients))
                .unwrap();
        let Coefficients::PupilF32 {
            active: Some(active),
            ..
        } = &plan.coefficients
        else {
            panic!("valid pupil span was not prepared");
        };
        // Round both ends to BLAS groups and retain the negative-zero row.
        assert_eq!(active.rows, 8..40);
        let AlgorithmOperationPlan::DenseF32(dense) = (&plan).into() else {
            panic!("pupil operation did not expose the canonical matrix");
        };
        assert!(core::ptr::eq(dense.matrix(), &*coefficients));

        let mut workspace = DenseVectorReconstructorWorkspace::new(&plan);
        let mut output = vec![f32::NAN; rows];
        let mut input = vec![-1.0; columns];
        workspace.multiply(&plan, &mut output, &input).unwrap();
        assert!(output[11..29].iter().all(|&value| value == -4096.0));
        assert!(
            output[..8]
                .iter()
                .chain(&output[40..])
                .all(|value| value.to_bits() == 0)
        );
        let mut expected = vec![f32::NAN; rows];
        dense.multiply(&mut expected, &input).unwrap();
        assert!(
            output
                .iter()
                .zip(&expected)
                .all(|(out, reference)| out.to_bits() == reference.to_bits())
        );

        input[columns - 1] = f32::NAN;
        assert_eq!(
            workspace.multiply(&plan, &mut output, &input),
            Err(GemvError::NonFiniteInput)
        );
        assert_eq!(output, expected);
        input[columns - 1] = f32::MAX;
        assert_eq!(
            workspace.multiply(&plan, &mut output, &input),
            Err(GemvError::NonFiniteOutput)
        );
        assert_eq!(
            dense.multiply(&mut expected, &input),
            Err(GemvError::NonFiniteOutput)
        );
        assert!(
            output
                .iter()
                .zip(&expected)
                .all(|(out, reference)| out.to_bits() == reference.to_bits())
        );

        // Rebinding moves the active span, including the original partial BLAS tail.
        matrix.fill(0.0);
        matrix[(rows - 1) * columns] = 3.0;
        let replacement = plan.replace(&matrix).unwrap();
        let Coefficients::PupilF32 {
            active: Some(active),
            ..
        } = &replacement.coefficients
        else {
            panic!("replacement pupil span was not prepared");
        };
        assert_eq!(active.rows, 128..130);
        input.fill(1.0);
        workspace
            .multiply(&replacement, &mut output, &input)
            .unwrap();
        assert_eq!(output[rows - 1], 3.0);
        assert!(output[..rows - 1].iter().all(|value| value.to_bits() == 0));

        matrix[0] = -0.0;
        let replacement = replacement.replace(&matrix).unwrap();
        assert!(matches!(
            replacement.coefficients,
            Coefficients::PupilF32 { active: None, .. }
        ));
        workspace
            .multiply(&replacement, &mut output, &input)
            .unwrap();
        assert_eq!(output[rows - 1], 3.0);
        assert!(output[..rows - 1].iter().all(|value| value.to_bits() == 0));
    }
}
