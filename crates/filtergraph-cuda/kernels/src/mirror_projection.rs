use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const CONTIGUOUS: u32 = u32::MAX;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn mirror_projection_f32(
    input: &[f32],
    rows: &[u32],
    projections: &[[u32; 5]],
    coefficients: &[f32],
    sources: &[u32],
    roles: &[u8],
    mut output: DisjointSlice<f32>,
    mut correction_role: DisjointSlice<u8>,
    status: &[DeviceAtomicU32],
    check_input: u32,
    accumulate: u32,
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if check_input != 0 {
        if input.get(row).is_some_and(|value| !value.is_finite()) {
            status.fetch_min(1, Relaxed);
            return;
        }
    } else if status.load(Relaxed) != u32::MAX {
        return;
    }
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let mut sum = 0.0;
    // Each output's projection terms are in command/PDM order. Keep the
    // intermediate result of each projection before the ordered addition.
    for part in rows[row]..rows[row + 1] {
        let [input_start, count, coefficient_start, stride, indexed] = projections[part as usize];
        let value = if stride == 0 {
            input[input_start as usize]
        } else {
            let mut partial = 0.0;
            for i in 0..count {
                let source = if indexed == CONTIGUOUS {
                    input_start + i
                } else {
                    sources[(indexed + i) as usize]
                };
                let coeff = coefficients[(coefficient_start + i * stride) as usize];
                partial = add_rn_f32(partial, mul_rn_f32(coeff, input[source as usize]));
            }
            partial
        };
        sum = if accumulate == 0 {
            value
        } else {
            add_rn_f32(sum, value)
        };
    }
    if !sum.is_finite() {
        status.fetch_min(2, Relaxed);
        return;
    }
    *output = sum;
    if let Some(role) = correction_role.get_mut(thread::index_1d()) {
        *role = roles[row];
    }
}
