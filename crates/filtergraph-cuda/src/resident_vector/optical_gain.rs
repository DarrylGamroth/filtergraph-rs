//! Resident optical-gain calibration.

mod dither;
mod estimator;
mod update;

pub use dither::CudaOpticalGainDither;
pub use estimator::CudaOpticalGainEstimator;
pub use update::CudaOpticalGainUpdate;

use filtergraph_algorithms::OpticalGainDitherSchedule;

fn mode_quadratures(schedule: &OpticalGainDitherSchedule<f32>) -> (Vec<[u64; 2]>, Vec<f32>) {
    let mut modes = Vec::with_capacity(schedule.len());
    let mut cosines = Vec::new();
    for (index, mode) in schedule.modes().iter().enumerate() {
        modes.push([cosines.len() as u64, mode.frames_per_period() as u64]);
        cosines.extend_from_slice(schedule.cosines(index).expect("prepared cosine table"));
    }
    (modes, cosines)
}
