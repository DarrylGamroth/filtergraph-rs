//! Dense pupil-major reconstruction, distinct from differential I4Q sensing.
use crate::{
    DenseVectorReconstructorPlan, DenseVectorReconstructorWorkspace, GemvError,
    PYRAMID_PUPIL_COUNT, PreparedGemvError,
};
use alloc::{string::String, vec::Vec};
crate::filtergraph_algorithm! {
    /// Reconstruct an ordered four-pupil selected-pixel matrix.
    ///
    /// See [`PyramidPupilReconstructorF32Configuration`] for preparation and coordinate
    /// conventions.
    pub PyramidPupilReconstructorF32 {
        label="pwfs-pupil-reconstructor-f32";
        /// Prepare [`PyramidPupilReconstructorF32`]. Size matrix columns for the selected
        /// pupil pixels in calibration order. A differential two-coordinate reconstructor
        /// expects a different input layout.
        configuration PyramidPupilReconstructorF32Configuration {
            /// Length of the reconstructed output vector.
            reconstructed_count:usize=GraphRebuild;
            /// Number of selected pixels.
            selected_pixel_count:usize=GraphRebuild;
            /// Starting linear map from measurement columns to output rows.
            initial_reconstructor:Option<Vec<f32>>=Construction;
            /// Scientific schema identifier for reconstructed.
            reconstructed_schema:String=GraphRebuild;
            /// Storage representation of the reconstruction coefficients.
            coefficient_storage:String=GraphRebuild, default=String::from("fp32");
        }
        plan=DenseVectorReconstructorPlan;operation=DenseF32;workspace=DenseVectorReconstructorWorkspace;properties=none;
        dimensions|plan,_workspace|{rows=plan.rows();columns=plan.columns();selected=columns/PYRAMID_PUPIL_COUNT;}
        inputs{reconstruction_pixels:f32[PYRAMID_PUPIL_COUNT,selected]="reconstruction-pixels",schema=crate::schemas::PYRAMID_RECONSTRUCTION_PIXELS_V1, optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];}
        outputs{reconstructed:f32[rows]="reconstructed",schema=configuration.reconstructed_schema.as_str(),metadata_from="reconstruction-pixels";}
        parameters{reconstructor:f32[rows,columns]="reconstructor",schema=crate::schemas::PWFS_RECONSTRUCTOR_V1,replace|plan,values|{plan.replace(values)};}
        parameter_error=PreparedGemvError;
        prepare|configuration|{
            let rows=configuration.reconstructed_count;
            let columns=configuration.selected_pixel_count.checked_mul(PYRAMID_PUPIL_COUNT).ok_or(PreparedGemvError::ExtentOverflow)?;
            let plan = DenseVectorReconstructorPlan::from_pupil_calibration(rows, columns, &configuration.coefficient_storage, configuration.initial_reconstructor)?;
            let workspace = DenseVectorReconstructorWorkspace::new(&plan);
            Ok((plan, workspace))
        }
        prepare_error=PreparedGemvError;
        process|plan,workspace|{workspace.multiply(plan,reconstructed,reconstruction_pixels)}
        process_error=GemvError;
    }
}
