//! Dense reconstruction of a selected I4Q X/Y signal.
use crate::{GemvError, PreparedGemv, PreparedGemvError};
use alloc::{boxed::Box, string::String, sync::Arc, vec, vec::Vec};
/// Disposable canonical component-major ordering scratch.
#[derive(Debug)]
pub struct PyramidReconstructionWorkspace {
    ordered_signal: Option<Box<[f32]>>,
}

impl PyramidReconstructionWorkspace {
    /// Select X-then-Y storage on both ends of an exclusive I4Q edge.
    /// The caller must keep the two workspaces connected for their lifetimes.
    /// Ordinary external ports must retain interleaved X/Y storage.
    pub fn connect_private_signal(&mut self, source: &mut crate::PyramidImageWorkspace) -> bool {
        let Some(scratch) = &self.ordered_signal else {
            return false;
        };
        if !source.select_component_order(scratch.len()) {
            return false;
        }
        self.ordered_signal = None;
        true
    }
}
crate::filtergraph_algorithm! {
    /// Map selected I4Q coordinates through canonical X-then-Y matrix columns.
    ///
    /// See [`PyramidReconstructorF32Configuration`] for preparation and coordinate
    /// conventions.
    pub PyramidReconstructorF32 {
        label="pwfs-reconstructor-f32";
        /// Prepare [`PyramidReconstructorF32`]. Size the matrix for two differential
        /// coordinates per selected location. Keep their ordering consistent with the pyramid
        /// signal.
        configuration PyramidReconstructorF32Configuration {
            /// Length of the reconstructed output vector.
            reconstructed_count:usize=GraphRebuild;
            /// Number of selected coordinates.
            selected_coordinate_count:usize=GraphRebuild;
            /// Starting linear map from measurement columns to output rows.
            initial_reconstructor:Option<Vec<f32>>=Construction;
            /// Scientific schema identifier for reconstructed.
            reconstructed_schema:String=GraphRebuild;
        }
        plan=PreparedGemv<f32>;workspace=PyramidReconstructionWorkspace;properties=none;
        dimensions|plan,_workspace|{rows=plan.rows();columns=plan.columns();selected=columns/2;}
        inputs{signal:f32[selected,2]="signal",schema=crate::schemas::PYRAMID_I4Q_SIGNAL_V1;}
        outputs{reconstructed:f32[rows]="reconstructed",schema=configuration.reconstructed_schema.as_str(),metadata_from="signal";}
        parameters{reconstructor:f32[rows,columns]="reconstructor",schema=crate::schemas::PYRAMID_I4Q_RECONSTRUCTOR_V1,replace|plan,values|{PreparedGemv::new(plan.rows(),plan.columns(),Arc::from(values))};}
        parameter_error=PreparedGemvError;
        prepare|configuration|{
            let columns = configuration.selected_coordinate_count.checked_mul(2)
                .ok_or(PreparedGemvError::ExtentOverflow)?;
            let plan = PreparedGemv::from_sensor_calibration(
                configuration.reconstructed_count, columns, configuration.initial_reconstructor,
            )?;
            Ok((plan, PyramidReconstructionWorkspace {
                ordered_signal: Some(vec![0.0; columns].into_boxed_slice()),
            }))
        }
        prepare_error=PreparedGemvError;
        process|plan,workspace|{
            let Some(ordered) = workspace.ordered_signal.as_deref_mut() else {
                return plan.multiply(reconstructed, signal);
            };
            if signal.len() != plan.columns() { return Err(GemvError::InputExtent); }
            // Keep the calibrated X-then-Y reduction order. GEMV validates the
            // packed values once before touching the caller's output.
            let (xs, ys) = ordered.split_at_mut(plan.columns() / 2);
            let (pairs, _) = signal.as_chunks::<2>();
            for ((x, y), &[sx, sy]) in xs.iter_mut().zip(ys).zip(pairs) {
                *x = sx;
                *y = sy;
            }
            plan.multiply(reconstructed, ordered)
        }
        process_error=GemvError;
    }
}
