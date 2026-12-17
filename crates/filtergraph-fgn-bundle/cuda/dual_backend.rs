use super::{
    Failure,
    context::{Device, preserve},
};
use filtergraph_algorithms::{DualControlPlan, DualController, ExecutionStrategy};
use filtergraph_cuda::{CentroidExecution, CudaDualStages, CudaGroupOptions, Error};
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
    strategy: ExecutionStrategy,
    host_centroid: bool,
    parallel_cog: bool,
    registered_inputs: bool,
) -> Result<Workspace, i32> {
    let centroid = match (host_centroid, parallel_cog) {
        (true, true) => return Err(abi::EINVAL),
        (true, false) => CentroidExecution::Host,
        (false, true) => CentroidExecution::Guarded,
        (false, false) => CentroidExecution::Ordered,
    };
    Device::capture(|| {
        let stages = CudaDualStages::with_options(
            device,
            plan,
            centroid,
            CudaGroupOptions {
                strategy,
                registered_inputs,
            },
        )?;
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
