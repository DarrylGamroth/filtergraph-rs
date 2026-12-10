use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn modal_lqg_f32(
    residual: &[f32],
    applied_command: &[f32],
    measurement_valid: &[u8],
    coefficients: &[f32],
    previous_state: &[[f32; 2]],
    previous_reacquire: &[u8],
    mut next_state: DisjointSlice<[f32; 2]>,
    mut next_reacquire: DisjointSlice<u8>,
    mut command: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let mode = index.get();
    let modes = command.len();
    let Some(output) = command.get_mut(index) else {
        return;
    };
    let valid = measurement_valid[0] != 0;
    let [state1, state2] = previous_state.get(mode).copied().unwrap_or([0.0; 2]);
    if !state1.is_finite()
        || !state2.is_finite()
        || (valid && (!residual[mode].is_finite() || !applied_command[mode].is_finite()))
    {
        status[0].fetch_min(1, Relaxed);
        return;
    }

    let [a11, a12, a21, a22, h1, h2, k1, k2, l1, l2, g] =
        core::array::from_fn(|column| coefficients[column * modes + mode]);
    let (prior1, prior2) = if valid && previous_reacquire.first() == Some(&1) {
        (0.0, 0.0)
    } else {
        (
            add_rn_f32(mul_rn_f32(a11, state1), mul_rn_f32(a12, state2)),
            add_rn_f32(mul_rn_f32(a21, state1), mul_rn_f32(a22, state2)),
        )
    };
    let (posterior1, posterior2) = if valid {
        let predicted_observation = add_rn_f32(mul_rn_f32(h1, prior1), mul_rn_f32(h2, prior2));
        let innovation =
            residual[mode] - mul_rn_f32(g, applied_command[mode]) - predicted_observation;
        (
            add_rn_f32(prior1, mul_rn_f32(k1, innovation)),
            add_rn_f32(prior2, mul_rn_f32(k2, innovation)),
        )
    } else {
        (prior1, prior2)
    };
    let result = add_rn_f32(mul_rn_f32(l1, posterior1), mul_rn_f32(l2, posterior2));
    if !posterior1.is_finite() || !posterior2.is_finite() || !result.is_finite() {
        status[0].fetch_min(2, Relaxed);
        return;
    }

    if let Some(state) = next_state.get_mut(thread::index_1d()) {
        *state = [posterior1, posterior2];
    }
    if let Some(reacquire) = next_reacquire.get_mut(thread::index_1d()) {
        *reacquire = u8::from(!valid);
    }
    *output = result;
}
