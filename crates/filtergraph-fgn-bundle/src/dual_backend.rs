use filtergraph_algorithms::{CpuDualStages, DualControlPlan, DualController};
use filtergraph_fgn::abi;

pub(super) type Workspace = DualController<CpuDualStages>;

pub(super) fn prepare(
    plan: DualControlPlan<'_>,
    domain: [u8; 16],
    device: usize,
    host_centroid: bool,
    parallel_cog: bool,
    registered_inputs: bool,
) -> Result<Workspace, i32> {
    if device != 0 || host_centroid || parallel_cog || registered_inputs {
        return Err(abi::EINVAL);
    }
    let stages = CpuDualStages::new(plan).map_err(|_| abi::EINVAL)?;
    DualController::new(stages, domain).map_err(|_| abi::EINVAL)
}

pub(super) fn with_controller(
    workspace: &mut Workspace,
    operation: impl FnOnce(&mut Workspace) -> Result<(), i32>,
) -> Result<(), i32> {
    operation(workspace)
}
