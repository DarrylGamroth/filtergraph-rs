use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_CORRECTION: u32 = 2;
const COMMAND_FAILURE: u32 = 3;
const FRINGED: u32 = 1;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn stage_scc_exposure_f32(
    frame: &[f32],
    previous: &[f32],
    mode: &[u32],
    selected: &[u32],
    reference: &[f32],
    mut retained: DisjointSlice<f32>,
    mut residual: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let i = thread::index_1d().get();
    let mode = mode[0];
    let status = &status[0];
    if let Some(retained) = retained.get_mut(thread::index_1d()) {
        let value = frame[i];
        *retained = value;
        if !value.is_finite() || (mode != 0 && !difference(value, previous[i], mode).is_finite()) {
            status.fetch_min(NONFINITE_INPUT, Relaxed);
        }
    }
    if let Some(residual) = residual.get_mut(thread::index_1d()) {
        let value = if mode != 0 {
            let index = selected[i] as usize;
            difference(frame[index], previous[index], mode) - reference[i]
        } else {
            0.0
        };
        if !value.is_finite() {
            status.fetch_min(NONFINITE_INPUT, Relaxed);
        }
        *residual = value;
    }
}

#[inline(always)]
fn difference(current: f32, previous: f32, mode: u32) -> f32 {
    if mode == FRINGED {
        current - previous
    } else {
        previous - current
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn stage_scc_command_f32(
    mode: &[u32],
    properties: &[f32],
    bias: &[f32],
    limits: &[[f32; 2]],
    fringed_response: &[f32],
    unfringed_response: &[f32],
    reconstructed: &[f32],
    previous_command: &[f32],
    previous_exposure_command: &[f32],
    previous_correction: &[f32],
    mut command: DisjointSlice<f32>,
    mut exposure_command: DisjointSlice<f32>,
    mut correction: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let status = &status[0];
    // Only the preceding exposure kernel can write this rank. Later ranks may
    // be written by any lane, so all command lanes must still be evaluated.
    if status.load(Relaxed) == NONFINITE_INPUT {
        return;
    }
    let count = command.len();
    let lane = thread::index_1d();
    let i = lane.get();
    let Some(command) = command.get_mut(lane) else {
        return;
    };
    let Some(exposure_command) = exposure_command.get_mut(thread::index_1d()) else {
        return;
    };
    let Some(correction) = correction.get_mut(thread::index_1d()) else {
        return;
    };
    *exposure_command = previous_command[i];
    let mode = mode[0];
    if mode == 0 {
        *command = previous_command[i];
        *correction = previous_correction[i];
        return;
    }

    let fringed = mode == FRINGED;
    let coefficients = if fringed {
        unfringed_response
    } else {
        fringed_response
    };
    let mut phase = 0.0;
    for column in 0..count {
        let command_difference = previous_command[column] - previous_exposure_command[column];
        phase = fma_rn_f32(coefficients[i * count + column], command_difference, phase);
    }
    let value = if fringed {
        reconstructed[i] - phase
    } else {
        reconstructed[i] + phase
    };
    let next = fma_rn_f32(
        properties[0],
        value,
        mul_rn_f32(properties[1], previous_correction[i]),
    );
    if !value.is_finite() || !next.is_finite() {
        status.fetch_min(NONFINITE_CORRECTION, Relaxed);
        return;
    }

    let value = bias[i] + next;
    let rank = COMMAND_FAILURE + 2 * i as u32;
    let [lower, upper] = limits[i];
    if !value.is_finite() {
        status.fetch_min(rank, Relaxed);
    } else if value < lower || value > upper {
        status.fetch_min(rank + 1, Relaxed);
    } else {
        *command = value;
        *correction = next;
    }
}
