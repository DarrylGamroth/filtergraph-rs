use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn validate_dense_reconstruction_f32(
    input: &[f32],
    output: &[f32],
    status: &[DeviceAtomicU32],
) {
    let i = thread::index_1d().get();
    let status = &status[0];
    if input.get(i).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(1, AtomicOrdering::Relaxed);
    } else if output.get(i).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(2, AtomicOrdering::Relaxed);
    }
}
