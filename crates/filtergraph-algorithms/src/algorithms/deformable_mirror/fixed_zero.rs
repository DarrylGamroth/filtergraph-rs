//! Fixed physical coordinates use the existing validated sparse mirror plan.
use super::{
    PdmProjectionError, VdmActuatorPartition, VdmActuatorRole, VdmToPdmError, VdmToPdmPlan,
};
use crate::AlgorithmPlan;
use alloc::{string::String, vec, vec::Vec};

fn partition(n: usize, fixed: &[usize]) -> Result<VdmToPdmPlan<f32>, PdmProjectionError> {
    let invalid = PdmProjectionError::ProjectionExtent;
    if n <= fixed.len() || n > u32::MAX as usize / 4 {
        return Err(invalid);
    }
    let mut roles = vec![VdmActuatorRole::Controlled; n];
    for &site in fixed {
        if site == 0 || site > n || roles[site - 1] == VdmActuatorRole::Fixed {
            return Err(invalid);
        }
        roles[site - 1] = VdmActuatorRole::Fixed;
    }
    let partition = VdmActuatorPartition::new(roles).map_err(|_| invalid)?;
    VdmToPdmPlan::from_fixed_zero_partition(&partition)
}

crate::filtergraph_algorithm! {
    /// Scatter active commands in physical order and zero the fixed sites.
    /// Units are unchanged. Nonfinite commands reject the complete input.
    pub FixedZeroVdmToPdmF32 {
        label = "fixed-zero-vdm-to-pdm-f32";
        /// One-based fixed physical sites in arbitrary order, without duplicates.
        configuration FixedZeroVdmToPdmF32Configuration {
            /// Number of output channels including fixed sites.
            physical_count: usize = GraphRebuild;
            /// One-based physical indices. At least one channel must remain active.
            fixed_sites: Vec<usize> = GraphRebuild;
            /// Schema of the packed active vector.
            input_schema: String = GraphRebuild;
            /// Schema of the full physical demand.
            output_schema: String = GraphRebuild;
        }
        plan = VdmToPdmPlan<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            count = plan.active_vdm_size();
            total = plan.physical_actuator_extent();
        }
        inputs {active: f32 [count] = "active", schema = configuration.input_schema.as_str();}
        outputs {demanded: f32 [total] = "demanded", schema = configuration.output_schema.as_str(), metadata_from = "active";}
        prepare |configuration| {
            let plan = partition(configuration.physical_count, &configuration.fixed_sites)?;
            let workspace = plan.workspace();
            Ok((plan, workspace))
        }
        prepare_error = PdmProjectionError;
        process |plan, workspace| {plan.process(demanded, workspace, active)}
        process_error = VdmToPdmError;
        sample_rejection |error| {matches!(error, VdmToPdmError::NonFiniteInput)}
    }
}
