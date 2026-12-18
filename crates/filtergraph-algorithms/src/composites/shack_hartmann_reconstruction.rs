//! Dense Shack-Hartmann slope reconstruction as a portable graph boundary.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{
    DenseVectorReconstructorPlan, DenseVectorReconstructorWorkspace, GemvError, PreparedGemvError,
};

crate::filtergraph_algorithm! {
    /// Float32 dense Shack-Hartmann reconstruction.
    ///
    /// See [`ShackHartmannReconstructorF32Configuration`] for preparation and coordinate
    /// conventions.
    pub ShackHartmannReconstructorF32 {
        label = "shwfs-reconstructor-f32";
        /// Prepare [`ShackHartmannReconstructorF32`]. Match matrix columns to the two slope
        /// coordinates of the configured subapertures. Rows determine the reconstructed
        /// output order.
        configuration ShackHartmannReconstructorF32Configuration {
            /// Length of the reconstructed output vector.
            reconstructed_count: usize = GraphRebuild;
            /// Number of subapertures.
            subaperture_count: usize = GraphRebuild;
            /// Starting linear map from measurement columns to output rows.
            initial_reconstructor: Option<Vec<f32>> = Construction;
            /// Scientific schema identifier for reconstructed.
            reconstructed_schema: String = GraphRebuild;
            /// Storage representation of the reconstruction coefficients.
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
