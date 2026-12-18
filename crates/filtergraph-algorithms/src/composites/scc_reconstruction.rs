//! Dense SCC selected-dark-hole pixels to named controller residual-error coordinates.
use crate::{
    DenseVectorReconstructorPlan, DenseVectorReconstructorWorkspace, GemvError, PreparedGemvError,
};
use alloc::{string::String, vec::Vec};
crate::filtergraph_algorithm! {
    /// Reconstruct controller residual error, with selected dark-hole pixels in matrix columns.
    ///
    /// See [`SccReconstructorF32Configuration`] for preparation and coordinate conventions.
    pub SccReconstructorF32 {
        label="scc-reconstructor-f32";
        /// Prepare [`SccReconstructorF32`]. Order reconstructor columns by the selected
        /// dark-hole pixels and rows by the controller residual coordinates.
        configuration SccReconstructorF32Configuration {
            /// Number of controller coordinates.
            controller_coordinate_count:usize=GraphRebuild;
            /// Number of selected pixels.
            selected_pixel_count:usize=GraphRebuild;
            /// Starting linear map from measurement columns to output rows.
            initial_reconstructor:Option<Vec<f32>>=Construction;
            /// Storage representation of the reconstruction coefficients.
            coefficient_storage:String=GraphRebuild, default=String::from("fp32");
        }
        plan=DenseVectorReconstructorPlan;operation=DenseF32;workspace=DenseVectorReconstructorWorkspace;properties=none;
        dimensions |plan,_workspace| {controller_coordinate_count=plan.rows();selected_pixel_count=plan.columns();}
        inputs {selected_residuals:f32 [selected_pixel_count]="selected-residuals",schema=crate::schemas::SCC_SELECTED_PIXEL_RESIDUALS_V1;}
        outputs {controller_residual_error:f32 [controller_coordinate_count]="controller-residual-error",schema=crate::schemas::CONTROLLER_RESIDUAL_ERROR_V1,metadata_from="selected-residuals";}
        parameters {reconstructor:f32 [controller_coordinate_count,selected_pixel_count]="reconstructor",schema=crate::schemas::SCC_RECONSTRUCTOR_V1,replace |plan,values| {plan.replace(values)};}
        parameter_error=PreparedGemvError;
        prepare |configuration| {
            let plan = DenseVectorReconstructorPlan::from_sensor_calibration(
                configuration.controller_coordinate_count, configuration.selected_pixel_count,
                &configuration.coefficient_storage, configuration.initial_reconstructor,
            )?;
            let workspace = DenseVectorReconstructorWorkspace::new(&plan);
            Ok((plan, workspace))
        }
        prepare_error=PreparedGemvError;
        process |plan,workspace| {workspace.multiply(plan,controller_residual_error,selected_residuals)}
        process_error=GemvError;
    }
}
