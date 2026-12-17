use super::{
    Failure,
    context::{Device, preserve},
};
use filtergraph_algorithms::{DualControlPlan, DualController};
use filtergraph_cuda::{CudaDualStages, Error};
use filtergraph_fgn::abi;

type Controller = DualController<CudaDualStages>;
pub(super) type Workspace = Box<Device<Controller>>;

fn errno(e: Failure) -> i32 {
    match e {
        Failure::Device => abi::EFAULT,
        _ => abi::EINVAL,
    }
}

pub(super) fn prepare(
    plan: DualControlPlan<'_>,
    domain: [u8; 16],
    device: usize,
    host_centroid: bool,
    parallel_cog: bool,
    registered_inputs: bool,
) -> Result<Workspace, i32> {
    if host_centroid && parallel_cog {
        return Err(abi::EINVAL);
    }
    Device::capture(|| {
        let stages = if parallel_cog {
            CudaDualStages::with_parallel_centroid(device, plan, registered_inputs)?
        } else if registered_inputs {
            CudaDualStages::with_registered_inputs(device, plan, host_centroid)?
        } else if host_centroid {
            CudaDualStages::with_host_centroid(device, plan)?
        } else {
            CudaDualStages::new(device, plan)?
        };
        DualController::new(stages, domain).map_err(|_| Error::Invalid("invalid command domain"))
    })
    .map_err(errno)
}

pub(super) fn with_controller(
    workspace: &mut Workspace,
    operation: impl FnOnce(&mut Controller) -> Result<(), i32>,
) -> Result<(), i32> {
    preserve(|| Ok(operation(workspace.get_mut()))).map_err(errno)?
}
