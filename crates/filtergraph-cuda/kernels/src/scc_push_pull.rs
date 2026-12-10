use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_push_pull_response_f32(
    push_fringed: &[f32],
    push_unfringed: &[f32],
    pull_fringed: &[f32],
    pull_unfringed: &[f32],
    mut response: DisjointSlice<f32>,
    status: &[DeviceAtomicU64],
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(response) = response.get_mut(index) else {
        return;
    };
    let pixels = [
        push_fringed[i],
        push_unfringed[i],
        pull_fringed[i],
        pull_unfringed[i],
    ];
    let status = &status[0];
    // Validate each image before arithmetic in declaration order. The locator
    // retains both the image role and pixel at the largest supported extent.
    if let Some(image) = pixels.iter().position(|x| !x.is_finite()) {
        status.fetch_min(((image as u64) << 32) | i as u64, AtomicOrdering::Relaxed);
        return;
    }
    let push = pixels[0] - pixels[1];
    let pull = pixels[2] - pixels[3];
    let value = push - pull;
    if push.is_finite() && pull.is_finite() && value.is_finite() {
        *response = value;
    } else {
        status.fetch_min((4_u64 << 32) | i as u64, AtomicOrdering::Relaxed);
    }
}
