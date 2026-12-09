use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn calibrate_signed_pixels(
    raw: &[f32],
    flat: &[f32],
    background: &[f32],
    mut calibrated: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    rows: u32,
    columns: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = calibrated.get_mut(index) else {
        return;
    };
    if i >= raw.len()
        || i >= flat.len()
        || i >= background.len()
        || status.is_empty()
        || columns == 0
    {
        return;
    }

    let value = raw[i];
    let result = flat[i] * (value - background[i]);
    *output = result;
    let finite_input = value.is_finite();
    if !finite_input || !result.is_finite() {
        // Storage is row-major. Error precedence follows column-major order,
        // with an input failure first at each pixel. The host byte-extent bound
        // leaves room for the low bit.
        let i = i as u32;
        let column_major = i % columns * rows + i / columns;
        let rank = 2 * column_major + u32::from(finite_input);
        status[0].fetch_min(rank, AtomicOrdering::Relaxed);
    }
}
