use super::reconstruction::ProjectionSum;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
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
    gemv_bound: u32,
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if check_input != 0 || gemv_bound != 0 {
        if input.get(row).is_some_and(|value| {
            !value.is_finite() || (gemv_bound != 0 && value.abs() > f32::from_bits(gemv_bound))
        }) {
            status.fetch_min(1, Relaxed);
            return;
        }
    } else if status.load(Relaxed) != u32::MAX {
        return;
    }
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let products = &projections[rows[row] as usize..rows[row + 1] as usize];
    let sum = if gemv_bound != 0 {
        // A controlled row is an exact copy even when its neighbouring
        // extrapolated rows use GEMV. Preserve its sign, including -0.
        match products {
            [[source, _, _, 0, _]] => input[*source as usize],
            _ => *output,
        }
    } else {
        let mut sum = ProjectionSum::default();
        // Each output's projection terms are in command/PDM order. Keep the
        // intermediate result of each projection before the ordered addition.
        for &[input_start, count, coefficient_start, stride, indexed] in products {
            let value = if stride == 0 {
                ProjectionSum::copy(input[input_start as usize])
            } else {
                let mut partial = ProjectionSum::default();
                for i in 0..count {
                    let source = if indexed == CONTIGUOUS {
                        input_start + i
                    } else {
                        sources[(indexed + i) as usize]
                    };
                    let coeff = coefficients[(coefficient_start + i * stride) as usize];
                    partial.accumulate(coeff, input[source as usize]);
                }
                partial
            };
            if accumulate == 0 {
                sum = value;
            } else {
                sum.add(value);
            }
        }
        sum.finish()
    };
    if !sum.is_finite() {
        status.fetch_min(2, Relaxed);
        return;
    }
    *output = sum;
    if let Some(role) = correction_role.get_mut(thread::index_1d()) {
        *role = roles[row];
    }
}
