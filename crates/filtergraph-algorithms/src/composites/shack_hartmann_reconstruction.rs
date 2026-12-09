//! Dense Shack-Hartmann slope reconstruction as a portable graph boundary.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{
    DenseVectorReconstructorPlan, DenseVectorReconstructorWorkspace, GemvError, PreparedGemvError,
};

crate::filtergraph_algorithm! {
    /// Portable Float32 dense Shack-Hartmann reconstruction declaration.
    pub ShackHartmannReconstructorF32 {
        label = "shwfs-reconstructor-f32";
        configuration ShackHartmannReconstructorF32Configuration {
            reconstructed_count: usize = GraphRebuild;
            subaperture_count: usize = GraphRebuild;
            initial_reconstructor: Option<Vec<f32>> = Construction;
            reconstructed_schema: String = GraphRebuild;
            coefficient_storage: String = GraphRebuild, default = String::from("fp32");
        }
        plan = DenseVectorReconstructorPlan;
        operation = DenseF32;
        workspace = DenseVectorReconstructorWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            actuator_count = plan.rows();
            slope_count = plan.columns();
            subaperture_count = slope_count / 2;
        }
        inputs {
            slopes: f32 [subaperture_count, 2] = "slopes",
                schema = crate::schemas::SHACK_HARTMANN_SLOPES_V1, optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs {
            reconstructed: f32 [actuator_count] = "reconstructed",
                schema = configuration.reconstructed_schema.as_str(),
                metadata_from = "slopes";
        }
        parameters {
            reconstructor: f32 [actuator_count, slope_count] = "reconstructor",
                schema = crate::schemas::SHWFS_RECONSTRUCTOR_V1,
                replace |plan, values| {
                    plan.replace(values)
                };
        }
        parameter_error = PreparedGemvError;
        prepare |configuration| {
            let slope_count = configuration
                .subaperture_count
                .checked_mul(2)
                .ok_or(PreparedGemvError::ExtentOverflow)?;
            let plan = DenseVectorReconstructorPlan::from_sensor_calibration(
                configuration.reconstructed_count, slope_count,
                &configuration.coefficient_storage, configuration.initial_reconstructor,
            )?;
            let workspace = DenseVectorReconstructorWorkspace::new(&plan);
            Ok((plan, workspace))
        }
        prepare_error = PreparedGemvError;
        process |plan, workspace| {
            workspace.multiply(plan, reconstructed, slopes)
        }
        process_error = GemvError;
    }
}
