use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_FEEDBACK: u32 = 2;
const NONFINITE_OUTPUT: u32 = 3;
const HOLD_CORRECTION: u32 = u32::MAX - 1;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn validate_temporal_input_f32(input: &[f32], status: &[DeviceAtomicU32]) {
    let i = thread::index_1d().get();
    if input.get(i).is_some_and(|value| !value.is_finite()) {
        status[0].fetch_min(NONFINITE_INPUT, Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn frame_delay_f32(
    input: &[f32],
    history: &[DeviceAtomicU32],
    mut cursor: DisjointSlice<u32>,
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    delay_frames: u32,
    initial_value: f32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let value = input[i];
    if delay_frames == 0 {
        if value.is_finite() {
            *output = value;
        } else {
            status[0].fetch_min(NONFINITE_INPUT, Relaxed);
        }
        return;
    }
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }

    let Some(cursor) = cursor.get_mut(thread::index_1d()) else {
        return;
    };
    // Before the first wrap, every unread ring position is the construction
    // value. After wrap, the cursor stays in [delay_frames, 2 * delay_frames).
    let (head, priming) = if *cursor < delay_frames {
        (*cursor, true)
    } else {
        (*cursor - delay_frames, false)
    };
    let element = &history[head as usize * input.len() + i];
    *output = if priming {
        initial_value
    } else {
        f32::from_bits(element.load(Relaxed))
    };
    element.store(value.to_bits(), Relaxed);
    *cursor += 1;
    if *cursor == 2 * delay_frames {
        *cursor = delay_frames;
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn leaky_integrator_f32(
    input: &[f32],
    previous: &[f32],
    properties: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(output) = output.get_mut(index) {
        let input = input[i];
        if !input.is_finite() {
            status[0].fetch_min(NONFINITE_INPUT, Relaxed);
            return;
        }
        let [gain, pole, closed] = [properties[0], properties[1], properties[2]];
        let previous = previous[i];
        let value = if closed != 0.0 {
            fma_rn_f32(gain, input, mul_rn_f32(pole, previous))
        } else {
            previous
        };
        if value.is_finite() {
            *output = value;
        } else {
            status[0].fetch_min(NONFINITE_OUTPUT, Relaxed);
        }
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn closed_loop_measurement_validity(validity: &[u8], status: &[DeviceAtomicU32]) {
    let i = thread::index_1d().get();
    if validity.get(i) == Some(&0) {
        status[0].fetch_min(HOLD_CORRECTION, Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn closed_loop_hidden_modes_f32(
    previous: &[f32],
    feedback: &[f32],
    shape_to_hidden: &[f32],
    properties: &[f32],
    mut hidden_modes: DisjointSlice<f32>,
    has_output: u32,
) {
    if has_output == 0 || properties[3] == 0.0 {
        return;
    }
    let index = thread::index_1d();
    let mode = index.get();
    let modes = hidden_modes.len();
    let Some(output) = hidden_modes.get_mut(index) else {
        return;
    };
    let mut sum = 0.0;
    for (column, (&previous, &feedback)) in previous.iter().zip(feedback).enumerate() {
        let realized = previous - feedback;
        sum = add_rn_f32(
            sum,
            mul_rn_f32(shape_to_hidden[column * modes + mode], realized),
        );
    }
    *output = sum;
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn closed_loop_integrator_f32(
    residual: &[f32],
    constraint_feedback: &[f32],
    previous_correction: &[f32],
    previous_state: &[f32],
    hidden_modes: &[f32],
    hidden_to_shape: &[f32],
    properties: &[f32],
    mut correction: DisjointSlice<f32>,
    mut controller_state: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    has_output: u32,
    gated: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let rows = correction.len();
    let Some(correction) = correction.get_mut(index) else {
        return;
    };
    if gated != 0 && status[0].load(Relaxed) == HOLD_CORRECTION {
        // The validity prepass completed across the whole input. A held
        // publication consumes neither residual nor constraint feedback.
        *correction = previous_correction[i];
        if let Some(controller_state) = controller_state.get_mut(thread::index_1d()) {
            *controller_state = previous_state[i];
        }
        return;
    }
    let residual = residual[i];
    if !residual.is_finite() {
        status[0].fetch_min(NONFINITE_INPUT, Relaxed);
        return;
    }

    let feedback = if has_output == 0 {
        0.0
    } else {
        let feedback = constraint_feedback[i];
        if !feedback.is_finite() {
            status[0].fetch_min(NONFINITE_FEEDBACK, Relaxed);
            return;
        }
        feedback
    };
    let [gain, pole, anti_windup_gain, closed] =
        [properties[0], properties[1], properties[2], properties[3]];
    let previous_correction = previous_correction[i];
    let state = if closed != 0.0 && has_output != 0 {
        let weighted = fma_rn_f32(-anti_windup_gain, feedback, previous_correction);
        if hidden_modes.is_empty() {
            weighted
        } else {
            let hidden =
                super::projection::rounded_projection(hidden_to_shape, hidden_modes, rows, i);
            fma_rn_f32(-properties[4], hidden, weighted)
        }
    } else {
        previous_state[i]
    };
    let value = if closed != 0.0 {
        fma_rn_f32(gain, residual, mul_rn_f32(pole, state))
    } else {
        previous_correction
    };
    if state.is_finite() && value.is_finite() {
        *correction = value;
        if let Some(controller_state) = controller_state.get_mut(thread::index_1d()) {
            *controller_state = state;
        }
    } else {
        status[0].fetch_min(NONFINITE_OUTPUT, Relaxed);
    }
}
