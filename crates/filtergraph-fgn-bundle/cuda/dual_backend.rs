use super::{
    Failure,
    context::{Device, preserve},
};
use filtergraph_algorithms::{DualControlPlan, DualController, ExecutionStrategy};
use filtergraph_cuda::{CentroidExecution, CudaDualStages, CudaGroupOptions, Error};
use filtergraph_fgn::abi;

type Controller = DualController<CudaDualStages>;
pub(super) type Workspace = Option<Box<Device<Controller>>>;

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
    .map(Some)
    .map_err(errno)
}

pub(super) fn with_controller(
    workspace: &mut Workspace,
    operation: impl FnOnce(&mut Controller) -> Result<(), i32>,
) -> Result<(), i32> {
    // Terminal device admission transfers the controller to its callback.
    // The dedicated device reset has already run before the host reset.
    let Some(workspace) = workspace else {
        return Ok(());
    };
    preserve(|| Ok(operation(workspace.get_mut()))).map_err(errno)?
}

struct Resident(Box<Device<filtergraph_cuda::DeviceDual>>);

pub(super) unsafe fn admit(node: &abi::GroupNode) -> Option<super::device::Device> {
    type Plugin = filtergraph_fgn::DeclaredPlugin<super::dual::DualControllerF32>;
    if (node.n_inputs, node.n_outputs) != (2, 1) {
        return None;
    }
    // SAFETY: only the exact native descriptor reaches this function during
    // quiescent admission. The host will never process this instance on CPU.
    let controller =
        unsafe { Plugin::with_quiescent_workspace(node.instance, Option::take) }.ok()??;
    let dual =
        Device::capture(|| filtergraph_cuda::DeviceDual::prepare(controller.into_inner())).ok()?;
    Some(super::device::Device::resident(Resident(dual)))
}
impl super::device::Operation for Resident {
    fn reset(&mut self) -> i32 {
        preserve(|| self.0.get_mut().reset().map_err(Failure::from)).map_or(-abi::EFAULT, |()| 0)
    }
    unsafe fn run(
        &mut self,
        stream: u64,
        inputs: &[[u64; 2]],
        outputs: &[[u64; 2]],
        metadata: *mut filtergraph_fgn::DeviceMetadata,
    ) -> i32 {
        // SAFETY: the native host owns all payloads until completion and lends
        // exclusive output metadata. Neither device address becomes a slice.
        let records = unsafe { &mut *metadata };
        let result = preserve(|| {
            let mut samples = [None; 2];
            for (i, sample) in samples.iter_mut().enumerate() {
                if records.available(i).map_err(|_| Failure::Invalid)? {
                    *sample = Some(
                        records
                            .sample(i)
                            .map_err(|_| Failure::Invalid)?
                            .ok_or(Failure::Invalid)?,
                    );
                }
            }
            let required: &[u32] = if samples
                .iter()
                .flatten()
                .any(|s| s.reference_timestamp().is_some())
            {
                &[
                    abi::META_ACQUISITION_IDENTITY,
                    abi::META_REFERENCE_TIMESTAMP,
                ]
            } else {
                &[abi::META_ACQUISITION_IDENTITY]
            };
            records.require(0, required).map_err(|_| Failure::Invalid)?;
            // SAFETY: the host retains the controller, inputs and command
            // allocation and drains the borrowed stream even on rejection.
            let publication = unsafe {
                filtergraph_cuda::DeviceFrame::new(stream, inputs, outputs)?
                    .dual(self.0.get_mut(), samples)?
            };
            if let Some(metadata) = publication {
                records.publish(0, metadata).map_err(|_| Failure::Invalid)?;
                Ok(2)
            } else {
                Ok(1)
            }
        });
        result.unwrap_or_else(|e| -errno(e))
    }
}
