use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::float::{add_rn_f32, div_rn_f32, div_rn_f64, mul_rn_f32, sqrt_rn_f64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn optical_gain_dither_f32(
    modes: &[[u64; 2]],
    amplitudes: &[f32],
    cosines: &[f32],
    frames_per_estimate: &[u64],
    previous_frame: &[u64],
    mut command: DisjointSlice<f32>,
    mut window_frame: DisjointSlice<u64>,
    mut phase_indices: DisjointSlice<u64>,
    mut completes_window: DisjointSlice<u8>,
) {
    let index = thread::index_1d();
    let lane = index.get();
    let Some(command) = command.get_mut(index) else {
        return;
    };
    let frames = frames_per_estimate[0];
    let frame = match previous_frame.first() {
        Some(&previous) if previous + 1 < frames => previous + 1,
        _ => 0,
    };
    let [offset, period] = modes[lane];
    let phase = frame % period;
    *command = mul_rn_f32(amplitudes[lane], cosines[(offset + phase) as usize]);
    if let Some(index) = phase_indices.get_mut(thread::index_1d()) {
        *index = phase;
    }
    if let Some(index) = window_frame.get_mut(thread::index_1d()) {
        *index = frame;
    }
    if let Some(complete) = completes_window.get_mut(thread::index_1d()) {
        *complete = u8::from(frame + 1 == frames);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn accept_optical_gain_f32(
    command: &[f32],
    response: &[f32],
    gain: &[f32],
    phase: &[f32],
    valid: &[u8],
    complete: &[u8],
    criteria: &[[f32; 5]],
    mut accepted: DisjointSlice<u8>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let lane = index.get();
    let Some(output) = accepted.get_mut(index) else {
        return;
    };
    if complete[0] == 0 {
        *output = 0;
        return;
    }
    let [command, response, gain, phase] = [command[lane], response[lane], gain[lane], phase[lane]];
    if !command.is_finite() || !response.is_finite() || !gain.is_finite() || !phase.is_finite() {
        status[0].fetch_min(lane as u32, Relaxed);
        return;
    }
    let [min_command, min_response, min_gain, max_gain, max_phase] = criteria[lane];
    *output = u8::from(
        valid[lane] != 0
            && command >= min_command
            && response >= min_response
            && gain >= min_gain
            && gain <= max_gain
            && phase.abs() <= max_phase,
    );
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn update_optical_gain_f32(
    accepted: &[u8],
    gain: &[f32],
    dither_modes: &[u32],
    update_fractions: &[f32],
    preceding: &[f32],
    mut optical_gains: DisjointSlice<f32>,
    mut updated: DisjointSlice<u8>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let lane = index.get();
    let Some(output) = optical_gains.get_mut(index) else {
        return;
    };
    let dither_count = accepted.len() as u32;
    if status[0].load(Relaxed) < dither_count {
        return;
    }
    let dither = dither_modes[lane] as usize;
    let apply = accepted.get(dither) == Some(&1);
    let current = preceding[lane];
    let next = if apply {
        let estimate = gain[dither];
        let fraction = update_fractions[lane];
        if fraction == 1.0 {
            estimate
        } else if estimate >= current {
            (current + mul_rn_f32(fraction, estimate - current)).min(estimate)
        } else {
            (current - mul_rn_f32(fraction, current - estimate)).max(estimate)
        }
    } else {
        current
    };
    if !next.is_finite() || next <= 0.0 {
        status[0].fetch_min(dither_count + lane as u32, Relaxed);
        return;
    }
    *output = next;
    if let Some(flag) = updated.get_mut(thread::index_1d()) {
        *flag = u8::from(apply);
    }
}

#[inline(always)]
fn amplitude(cosine: f32, sine: f32) -> f32 {
    // Squaring finite Float32 quadratures in Float64 preserves the full
    // Float32 range, from subnormal values to the largest finite input.
    let cosine = f64::from(cosine);
    let sine = f64::from(sine);
    sqrt_rn_f64(cosine * cosine + sine * sine) as f32
}

#[inline(always)]
fn quadrature_angle(sine: f32, cosine: f32) -> f32 {
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};

    // A valid amplitude guarantees at least one nonzero quadrature. Map the
    // acute angle to a ratio in [0, 1], then reduce around pi/4 so the series
    // argument has magnitude at most sqrt(2) - 1.
    let x = f64::from(cosine).abs();
    let y = f64::from(sine).abs();
    let swap = y > x;
    let ratio = if swap {
        div_rn_f64(x, y)
    } else {
        div_rn_f64(y, x)
    };
    let (origin, reduced) = if ratio > SQRT_2 - 1.0 {
        (FRAC_PI_4, div_rn_f64(ratio - 1.0, ratio + 1.0))
    } else {
        (0.0, ratio)
    };
    // Twelve alternating arctangent terms bound the omitted term by
    // (sqrt(2) - 1)^25 / 25, below 1.1e-11 radians.
    let squared = reduced * reduced;
    let mut polynomial = 0.0;
    for term in (0..12).rev() {
        polynomial = div_rn_f64(1.0, f64::from(2 * term + 1)) - squared * polynomial;
    }
    let acute = origin + reduced * polynomial;
    let angle = if swap { FRAC_PI_2 - acute } else { acute };
    let angle = if cosine.is_sign_negative() {
        PI - angle
    } else {
        angle
    };
    if sine.is_sign_negative() {
        -(angle as f32)
    } else {
        angle as f32
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn optical_gain_estimate_f32(
    command: &[f32],
    response: &[f32],
    frame: &[u64],
    phases: &[u64],
    completes: &[u8],
    expected_frame: &[DeviceAtomicU64],
    modes: &[[u64; 2]],
    cosines: &[f32],
    sines: &[f32],
    window: &[u64],
    calibration: &[f32],
    committed: &[[f32; 4]],
    mut staged: DisjointSlice<[f32; 4]>,
    mut command_amplitudes: DisjointSlice<f32>,
    mut response_amplitudes: DisjointSlice<f32>,
    mut gains: DisjointSlice<f32>,
    mut phase_lags: DisjointSlice<f32>,
    mut validity: DisjointSlice<u8>,
    status: &[DeviceAtomicU32],
    first: u32,
    scale_bits: u32,
) {
    let index = thread::index_1d();
    let mode = index.get();
    let n = staged.len() as u32;
    let Some(accumulation) = staged.get_mut(index) else {
        return;
    };

    // Error ranks preserve declaration validation order across the workgroups.
    let i = mode as u32;
    if !command[mode].is_finite() {
        status[0].fetch_min(i, Relaxed);
        return;
    }
    if !response[mode].is_finite() {
        status[0].fetch_min(n + i, Relaxed);
        return;
    }
    let expected = if first != 0 {
        0
    } else {
        expected_frame[0].load(Relaxed)
    };
    if frame[0] != expected {
        status[0].fetch_min(2 * n, Relaxed);
        return;
    }
    let [offset, period] = modes[mode];
    let phase = expected % period;
    if phases[mode] != phase {
        status[0].fetch_min(2 * n + 1 + i, Relaxed);
        return;
    }
    let terminal = expected + 1 == window[0];
    if (completes[0] != 0) != terminal {
        status[0].fetch_min(3 * n + 1, Relaxed);
        return;
    }

    let index = (offset + phase) as usize;
    let cosine = cosines[index];
    let sine = sines[index];
    let previous = if expected == 0 {
        [0.0; 4]
    } else {
        committed[mode]
    };
    let next = [
        add_rn_f32(previous[0], mul_rn_f32(command[mode], cosine)),
        add_rn_f32(previous[1], mul_rn_f32(command[mode], sine)),
        add_rn_f32(previous[2], mul_rn_f32(response[mode], cosine)),
        add_rn_f32(previous[3], mul_rn_f32(response[mode], sine)),
    ];
    if next.iter().any(|value| !value.is_finite()) {
        status[0].fetch_min(3 * n + 2 + i, Relaxed);
        return;
    }
    *accumulation = next;
    if !terminal {
        return;
    }

    let scale = f32::from_bits(scale_bits);
    let [cc, cs, rc, rs] = next.map(|x| mul_rn_f32(x, scale));
    let command_amplitude = amplitude(cc, cs);
    let response_amplitude = amplitude(rc, rs);
    if !command_amplitude.is_finite() || !response_amplitude.is_finite() {
        status[0].fetch_min(4 * n + 2 + i, Relaxed);
        return;
    }
    let gain = div_rn_f32(
        response_amplitude,
        mul_rn_f32(calibration[mode], command_amplitude),
    );
    let valid = command_amplitude > 0.0 && gain.is_finite() && gain > 0.0;
    let lag = if valid {
        let phase = quadrature_angle(rs, rc) - quadrature_angle(cs, cc);
        if phase > core::f32::consts::PI {
            phase - core::f32::consts::TAU
        } else if phase < -core::f32::consts::PI {
            phase + core::f32::consts::TAU
        } else {
            phase
        }
    } else {
        0.0
    };
    if !lag.is_finite() {
        status[0].fetch_min(4 * n + 2 + i, Relaxed);
        return;
    }
    if let Some(output) = command_amplitudes.get_mut(thread::index_1d()) {
        *output = command_amplitude;
    }
    if let Some(output) = response_amplitudes.get_mut(thread::index_1d()) {
        *output = response_amplitude;
    }
    if let Some(output) = gains.get_mut(thread::index_1d()) {
        *output = if valid { gain } else { 0.0 };
    }
    if let Some(output) = phase_lags.get_mut(thread::index_1d()) {
        *output = lag;
    }
    if let Some(output) = validity.get_mut(thread::index_1d()) {
        *output = u8::from(valid);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn commit_optical_gain_estimate_f32(
    status: &[DeviceAtomicU32],
    frame: &[u64],
    completes: &[u8],
    staged: &[[f32; 4]],
    mut committed: DisjointSlice<[f32; 4]>,
    expected_frame: &[DeviceAtomicU64],
    mut estimate_complete: DisjointSlice<u8>,
) {
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let terminal = completes[0] != 0;
    let index = thread::index_1d();
    let mode = index.get();
    if let Some(sum) = committed.get_mut(index) {
        *sum = staged[mode];
    }
    if let Some(output) = estimate_complete.get_mut(thread::index_1d()) {
        *output = u8::from(terminal);
        expected_frame[0].store(if terminal { 0 } else { frame[0] + 1 }, Relaxed);
    }
}
