use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::float::{add_rn_f64, div_rn_f64, mul_rn_f64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const STARTS_EXPOSURE: u64 = 1;
const COMPLETES_EXPOSURE: u64 = 2;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn exposure_mean_f32(
    input: &[f32],
    overlaps: &[[u64; 2]],
    exposure_ns: &[f64],
    sums: &[DeviceAtomicU64],
    mut mean: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let Some(mean) = mean.get_mut(index) else {
        return;
    };

    let value = f64::from(input[i]);
    let sum = &sums[i];
    let mut accumulated = f64::from_bits(sum.load(Relaxed));
    for &[duration, flags] in overlaps {
        if duration == 0 {
            continue;
        }
        if flags & STARTS_EXPOSURE != 0 {
            accumulated = 0.0;
        }
        accumulated = add_rn_f64(accumulated, mul_rn_f64(value, f64::from_bits(duration)));
        if flags & COMPLETES_EXPOSURE != 0 {
            let limit = f64::from(f32::MAX);
            *mean = div_rn_f64(accumulated, exposure_ns[0]).clamp(-limit, limit) as f32;
        }
    }
    sum.store(accumulated.to_bits(), Relaxed);
}
