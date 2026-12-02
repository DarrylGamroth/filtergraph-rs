//! Explicitly ordered dense reconstruction with caller-supplied scientific schemas.
use super::matrix_vector::{RowMajorPupil, validate_result, validate_vectors};
use crate::{AlgorithmOperationPlan, GemvError, PreparedGemv, PreparedGemvError};
use alloc::{string::String, sync::Arc, vec, vec::Vec};

#[cfg(feature = "blas")]
mod active_rows;
mod structured;
use super::scaled_half::ScaledHalf;
use structured::Structured;

/// A prepared projection with FP32 input, output and accumulation.
#[derive(Clone, Debug)]
pub struct DenseVectorReconstructorPlan {
    rows: usize,
    columns: usize,
    coefficients: Coefficients,
}

#[derive(Clone, Debug)]
enum Coefficients {
    // SCC and Shack–Hartmann retain their direct FP32 product.
    DirectF32(PreparedGemv<f32>),
    PupilF32(PreparedGemv<f32>),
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

fn matrix_elements(rows: usize, columns: usize) -> Result<usize, PreparedGemvError> {
    if rows == 0 || columns == 0 {
        return Err(PreparedGemvError::EmptyDimension);
    }
    rows.checked_mul(columns)
        .filter(|&n| n <= u32::MAX as usize / size_of::<f32>())
        .ok_or(PreparedGemvError::ExtentOverflow)
}

impl DenseVectorReconstructorPlan {
    pub(crate) fn from_sensor_calibration(
        rows: usize,
        columns: usize,
        storage: &str,
        initial: Option<Vec<f32>>,
    ) -> Result<Self, PreparedGemvError> {
        let count = matrix_elements(rows, columns)?;
        let matrix = || initial.unwrap_or_else(|| vec![0.0; count]);
        match storage {
            "fp32" => Self::direct(rows, columns, matrix().into()),
            "fp16" => Self::new(rows, columns, storage, matrix()),
            _ => Err(PreparedGemvError::InvalidCoefficientStorage),
        }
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
            Coefficients::PupilF32(PreparedGemv::new_pupil(rows, columns, matrix)?)
        };
        Ok(Self {
            rows,
            columns,
            coefficients,
        })
    }

    fn direct(rows: usize, columns: usize, values: Arc<[f32]>) -> Result<Self, PreparedGemvError> {
        Ok(Self {
            rows,
            columns,
            coefficients: Coefficients::DirectF32(PreparedGemv::new(rows, columns, values)?),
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

    pub(crate) fn replace(&self, values: &[f32]) -> Result<Self, PreparedGemvError> {
        let storage = match self.coefficients {
            Coefficients::PupilF32(_) | Coefficients::RowMajorPupil(_) => {
                return Self::pupil(
                    matches!(self.coefficients, Coefficients::RowMajorPupil(_)),
                    self.rows,
                    self.columns,
                    Arc::from(values),
                );
            }
            Coefficients::DirectF32(_) => {
                return Self::direct(self.rows, self.columns, Arc::from(values));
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
}

impl<'a> From<&'a DenseVectorReconstructorPlan> for AlgorithmOperationPlan<'a> {
    fn from(plan: &'a DenseVectorReconstructorPlan) -> Self {
        match &plan.coefficients {
            Coefficients::DirectF32(dense)
            | Coefficients::PupilF32(dense)
            | Coefficients::F32 { dense, .. } => Self::DenseF32(dense),
            Coefficients::RowMajorPupil(_)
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
            Coefficients::DirectF32(dense) => dense.multiply(output, input),
            Coefficients::PupilF32(dense) => dense.multiply_pupil(output, input),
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
    pub DenseVectorReconstructorF32 {
        label="dense-vector-reconstructor-f32";
        configuration DenseVectorReconstructorF32Configuration {
            input_count:usize=GraphRebuild;
            output_count:usize=GraphRebuild;
            initial_reconstructor:Option<Vec<f32>>=Construction;
            input_schema:String=GraphRebuild;
            output_schema:String=GraphRebuild;
            reconstructor_schema:String=GraphRebuild;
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
            let plan = match configuration.initial_reconstructor {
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
    }
}
