use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const SECOND_STAGE: u32 = 1 << 31;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_system_flat_f32(
    requested: &[f32],
    system_flat: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= requested.len() || i >= system_flat.len() || status.is_empty() {
        return;
    }
    if let Some(out) = output.get_mut(index) {
        let request = requested[i];
        store(out, request, request + system_flat[i], 2 * i as u32, status);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_engineering_offset_f32(
    requested: &[f32],
    engineering_offset: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= requested.len() || i >= engineering_offset.len() || status.is_empty() {
        return;
    }
    if let Some(out) = output.get_mut(index) {
        let request = requested[i];
        store(
            out,
            request,
            offset_sum(request, engineering_offset[i]),
            2 * i as u32,
            status,
        );
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_system_flat_engineering_offset_f32(
    requested: &[f32],
    system_flat: &[f32],
    engineering_offset: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= requested.len()
        || i >= system_flat.len()
        || i >= engineering_offset.len()
        || status.is_empty()
    {
        return;
    }
    if let Some(out) = output.get_mut(index) {
        let request = requested[i];
        let flat = request + system_flat[i];
        let rank = 2 * i as u32;
        if flat.is_finite() {
            store(
                out,
                flat,
                offset_sum(flat, engineering_offset[i]),
                SECOND_STAGE | rank,
                status,
            );
        } else {
            status[0].fetch_min(
                rank + u32::from(request.is_finite()),
                AtomicOrdering::Relaxed,
            );
        }
    }
}

#[inline(always)]
fn offset_sum(requested: f32, offset: f32) -> f32 {
    // A zero engineering offset preserves the sign of the command.
    if offset == 0.0 {
        requested
    } else {
        requested + offset
    }
}

#[inline(always)]
fn store(out: &mut f32, input: f32, value: f32, rank: u32, status: &[DeviceAtomicU32]) {
    if value.is_finite() {
        *out = value;
    } else {
        // Order by stage, actuator, then input before output.
        status[0].fetch_min(rank + u32::from(input.is_finite()), AtomicOrdering::Relaxed);
    }
}
