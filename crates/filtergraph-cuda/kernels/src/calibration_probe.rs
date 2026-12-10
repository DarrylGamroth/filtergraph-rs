use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

// The source crate and device compilation share the exact integer transition.
#[path = "../../../filtergraph-algorithms/src/algorithms/splitmix64/sequence.rs"]
mod sequence;

/// Emit one structured probe and its three scalar step ports.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn push_pull_probe_f32(
    calibration: &[f32],
    previous: &[[u64; 2]],
    mut step: DisjointSlice<[u64; 2]>,
    mut excitation: DisjointSlice<f32>,
    patterns: u32,
    kind: u32,
) {
    let i = thread::index_1d().get();
    let coordinates = excitation.len();
    let Some(out) = excitation.get_mut(thread::index_1d()) else {
        return;
    };
    let patterns = patterns as usize;
    let (row, negative) = match previous.first() {
        None => (0, false),
        Some(&[p, flags]) => {
            if flags.to_le_bytes()[0] == 0 {
                (p as usize, true)
            } else {
                ((p as usize + 1) % patterns, false)
            }
        }
    };
    *out = match kind {
        0 => {
            let x = calibration[row * coordinates + i];
            if negative { -x } else { x }
        }
        1 => {
            if i == row {
                if negative {
                    -calibration[i]
                } else {
                    calibration[i]
                }
            } else {
                0.0
            }
        }
        _ => {
            let base_negative = (row & (i + 1)).count_ones() % 2 != 0;
            if negative != base_negative {
                -calibration[i]
            } else {
                calibration[i]
            }
        }
    };
    if let Some(step) = step.get_mut(thread::index_1d()) {
        let flags = u64::from_le_bytes([
            negative as u8,
            (negative && row + 1 == patterns) as u8,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        *step = [row as u64, flags];
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn docrime_excitation_f32(
    amplitudes: &[f32],
    previous: &[u64],
    mut next: DisjointSlice<u64>,
    mut excitation: DisjointSlice<f32>,
    binary: u32,
) {
    let i = thread::index_1d().get();
    let Some(out) = excitation.get_mut(thread::index_1d()) else {
        return;
    };
    let state = previous[0];
    let draw = sequence::splitmix64_at(state, i as u64);
    *out = if binary != 0 {
        if draw >> 63 == 0 {
            -amplitudes[i]
        } else {
            amplitudes[i]
        }
    } else {
        // The top 24 bits and the reciprocal denominator are both exact in FP32.
        let unit = mul_rn_f32((draw >> 40) as f32, 1.0 / 16777216.0);
        mul_rn_f32(amplitudes[i], add_rn_f32(unit, unit) - 1.0)
    };
    if let Some(next) = next.get_mut(thread::index_1d()) {
        *next = sequence::splitmix64_advance(state, amplitudes.len() as u64);
    }
}
