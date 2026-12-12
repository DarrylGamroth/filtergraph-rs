//! Range proof for a grouped GEMV that reads calibrated pupil pixels.
use filtergraph_algorithms::PixelCalibrationPlan;

use super::{CudaGroupInput, CudaGroupNode, CudaGroupStage, GEMV_OPERAND_BOUND};

pub(super) fn bounded_pupil_output(nodes: &[CudaGroupNode]) -> Option<CudaGroupInput> {
    let [calibration, pupils, ..] = nodes else {
        return None;
    };
    let (CudaGroupStage::Calibration(calibration_stage), CudaGroupStage::Pupils(pupil_stage)) =
        (&calibration.stage, &pupils.stage)
    else {
        return None;
    };
    if calibration.inputs != [CudaGroupInput::External]
        || pupils.inputs != [CudaGroupInput::Link { node: 0, port: 0 }]
    {
        return None;
    }
    // Full and compact calibration use the same coefficients at these
    // coordinates. Capture owns these generations and recomputes the proof
    // for a new group. Exposing a mutable member prevents capture reentry.
    let calibration = calibration_stage.group_calibration_plan()?;
    let indices = pupil_stage.group_pupil_indices(calibration.len())?;
    let floor = pupil_stage.group_pupil_flux_floor()?;
    bounded_normalization(calibration, indices, floor)
        .then_some(CudaGroupInput::Link { node: 1, port: 0 })
}

fn bounded_normalization(
    calibration: &PixelCalibrationPlan<f32, u16>,
    indices: &[u32],
    floor: f32,
) -> bool {
    if !floor.is_normal() || floor <= 0.0 || indices.is_empty() {
        return false;
    }

    // Cold captures (including reset) use gain zero. A steady capture reads
    // the reciprocal of the previous accepted mean, which exceeded the floor.
    // Widen normal inputs and leave a factor of four per FP32 operation.
    // This covers FP32 rounding, including subnormal results, with room for
    // FP64 rounding in the bound even if the host FP mode has changed.
    const HEADROOM: f64 = 4.0;
    let finite_limit = f64::from(f32::MAX);
    let gain_bound = HEADROOM / f64::from(floor);
    gain_bound <= finite_limit
        && indices.iter().all(|&index| {
            let index = index as usize;
            let (Some(&flat), Some(&background)) = (
                calibration.flat().get(index),
                calibration.background().get(index),
            ) else {
                return false;
            };
            // Avoid widening subnormal coefficients in a host mode that
            // treats them as zero. Subtraction is bounded for every ADC code.
            if flat.is_subnormal() || background.is_subnormal() {
                return false;
            }
            let delta_bound = HEADROOM * (f64::from(u16::MAX) + f64::from(background.abs()));
            let calibrated_bound = HEADROOM * f64::from(flat.abs()) * delta_bound;
            let normalized_bound = HEADROOM * calibrated_bound * gain_bound;
            delta_bound <= finite_limit
                && calibrated_bound <= finite_limit
                && normalized_bound <= f64::from(GEMV_OPERAND_BOUND)
        })
}

pub(super) fn finite_product(columns: u64) -> bool {
    // Eligible column-major FP32 matrices already bound every coefficient by
    // 2^40, so each term is bounded by 2^80. Limit the number of terms so that
    // the FP32 roundoff bound is below a factor of two even for a serial sum.
    // The sum of absolute terms, including rounding, remains below 2^103.
    (1..=(1 << 22)).contains(&columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_bound_checks_calibration_floor_and_replacement() {
        let flat = 2.0_f32.powi(12);
        let calibration = PixelCalibrationPlan::new(
            [flat, -1.0, f32::MAX, f32::from_bits(1)],
            [65_536., 10., 1., 0.],
        )
        .unwrap();
        assert!(bounded_normalization(&calibration, &[0, 1, 0], 1.0));
        assert!(!bounded_normalization(&calibration, &[0], 1.0 / 1024.0));
        assert!(!bounded_normalization(&calibration, &[0], 0.0));
        assert!(!bounded_normalization(
            &calibration,
            &[0],
            f32::from_bits(1)
        ));
        assert!(!bounded_normalization(&calibration, &[2], 1.0));
        assert!(!bounded_normalization(&calibration, &[3], 1.0));
        let changed = calibration
            .with_flat(&[flat * 1024.0, -1.0, f32::MAX, 0.0])
            .unwrap();
        assert!(!bounded_normalization(&changed, &[0], 1.0));
    }

    #[test]
    fn accumulation_bound_excludes_long_products() {
        assert!(!finite_product(0));
        assert!(finite_product(11_104));
        assert!(finite_product(1 << 22));
        assert!(!finite_product((1 << 22) + 1));
    }
}
