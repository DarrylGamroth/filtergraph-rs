use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{fma_rn_f64, sqrt_rn_f64};
use cuda_device::{DisjointSlice, device, kernel, launch_contract, thread};

#[path = "../../../filtergraph-algorithms/src/algorithms/deformable_mirror/rounded_limits.rs"]
mod rounded_limits;

#[device]
fn fused_multiply_add(a: f64, b: f64, c: f64) -> f64 {
    fma_rn_f64(a, b, c)
}

#[device]
fn square_root(value: f64) -> f64 {
    sqrt_rn_f64(value)
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_power_gain_f32(
    input: &[f32],
    mut gain: DisjointSlice<f64>,
    status: &[DeviceAtomicU32],
    max_power: f32,
) {
    let Some(gain) = gain.get_mut(thread::index_1d()) else {
        return;
    };
    if input.iter().any(|value| !value.is_finite()) {
        status[0].store(1, Relaxed);
        return;
    }
    *gain = rounded_limits::power_gain(input.len(), |i| input[i], max_power, square_root);
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_stroke_gain_f32(
    input: &[f32],
    edges: &[[u32; 2]],
    limits: &[f32],
    mut gain: DisjointSlice<f64>,
    status: &[DeviceAtomicU32],
) {
    let Some(gain) = gain.get_mut(thread::index_1d()) else {
        return;
    };
    if input.iter().any(|value| !value.is_finite()) {
        status[0].store(1, Relaxed);
        return;
    }
    *gain = rounded_limits::stroke_gain(
        edges.len(),
        |i| {
            let [first, second] = edges[i];
            (input[first as usize], input[second as usize], limits[i])
        },
        fused_multiply_add,
    );
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn apply_pdm_limit_f32(
    input: &[f32],
    gain: &[f64],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    stroke: u32,
) {
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let value = input[i];
    *output = if stroke == 0 {
        rounded_limits::power_product(value, gain[0])
    } else {
        rounded_limits::stroke_product(value, gain[0], fused_multiply_add)
    };
}
