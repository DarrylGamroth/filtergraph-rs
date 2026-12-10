use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, add_rn_f64, div_rn_f32, div_rn_f64, mul_rn_f32};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_contract, thread, warp};

const NORMALIZATION_LANES: usize = 256;
const NONFINITE_INPUT: u32 = 1;
const INVALID_NORMALIZATION: u32 = 2;
const NONFINITE_OUTPUT: u32 = 3;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
#[expect(
    unsafe_code,
    reason = "the cross-warp stages require block-local shared memory"
)]
pub fn pupil_mean_valid_flux_f32(
    image: &[f32],
    origins: &[[u32; 4]],
    selected: &[u32],
    divisor: &[DeviceAtomicF32],
) {
    let lane = thread::threadIdx_x() as usize;
    let mut partial = 0.0;
    let mut i = lane;
    while i < selected.len() {
        let [a, b, c, d] = pupil_values(image, origins[0], selected[i]);
        partial = add_rn_f32(partial, add_rn_f32(add_rn_f32(add_rn_f32(a, b), c), d));
        i += NORMALIZATION_LANES;
    }

    static mut PARTIALS: SharedArray<f32, NORMALIZATION_LANES> = SharedArray::UNINIT;
    // Each lane initializes its own shared slot. The barrier makes the
    // initialized array visible before any lane reads another lane's slot.
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIALS) };
    unsafe { values.add(lane).write(partial) };
    thread::sync_threads();

    // Match the reference's stride-halving order, with one writer per slot.
    for stride in [128, 64] {
        if lane < stride {
            // The upper half is read-only at this stage and was initialized
            // before the previous barrier. This lane exclusively writes lane.
            partial = add_rn_f32(partial, unsafe { values.add(lane + stride).read() });
            unsafe { values.add(lane).write(partial) };
        }
        thread::sync_threads();
    }
    if lane < 32 {
        // The last cross-warp read follows the barrier above. All lanes in
        // this warp then participate in each of the remaining tree stages.
        partial = add_rn_f32(partial, unsafe { values.add(lane + 32).read() });
        for stride in [16, 8, 4, 2, 1] {
            partial = add_rn_f32(partial, warp::shuffle_down_f32(partial, stride));
        }
        if lane == 0 {
            divisor[0].store(
                div_rn_f32(partial, selected.len() as f32),
                AtomicOrdering::Relaxed,
            );
        }
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pupil_differential_image_f32(
    image: &[f32],
    origins: &[[u32; 4]],
    selected: &[u32],
    reference: &[[f32; 2]],
    gain: &[[f32; 2]],
    mut signal: DisjointSlice<[f32; 2]>,
    divisor: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    image_columns: u32,
    pupil_columns: u32,
    pupil_area: u32,
    incidence_flux: f32,
    minimum: f32,
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= pupil_area as usize {
        return;
    }
    let origins = origins[0];
    let status = &status[0];
    let pixel = i as u32;
    let offset = pixel / pupil_columns * image_columns + pixel % pupil_columns;
    let [a, b, c, d] = pupil_values(image, origins, offset);
    // All configured pupil pixels are validatable, even outside support. Atomic
    // minimum orders this failure ahead of any arithmetic failure in other lanes.
    if !(a.is_finite() & b.is_finite() & c.is_finite() & d.is_finite()) {
        status.fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return;
    }
    let d = if incidence_flux > 0.0 {
        incidence_flux
    } else {
        divisor[0].load(AtomicOrdering::Relaxed)
    };
    if !(d.is_finite() && d > minimum) {
        if i == 0 {
            status.fetch_min(INVALID_NORMALIZATION, AtomicOrdering::Relaxed);
        }
        return;
    }
    if i == 0 && incidence_flux > 0.0 {
        divisor[0].store(d, AtomicOrdering::Relaxed);
    }

    let Some(signal) = signal.get_mut(index) else {
        return;
    };
    let [a, b, c, e] = pupil_values(image, origins, selected[i]);
    let [rx, ry] = reference[i];
    let [gx, gy] = gain[i];
    let x = mul_rn_f32(gx, normalized_pupil_difference(a, b, e, c, d) - rx);
    let y = mul_rn_f32(gy, normalized_pupil_difference(a, e, b, c, d) - ry);
    if x.is_finite() & y.is_finite() {
        *signal = [x, y];
    } else {
        status.fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}

#[inline(always)]
fn normalized_pupil_difference(a: f32, b: f32, c: f32, d: f32, divisor: f32) -> f32 {
    let raw = add_rn_f32(a - b, c) - d;
    if raw.is_finite() {
        div_rn_f32(raw, divisor)
    } else {
        // Match JFG's wider intermediate when finite pixels overflow FP32.
        div_rn_f64(
            add_rn_f64(a as f64 - b as f64, c as f64) - d as f64,
            divisor as f64,
        ) as f32
    }
}

#[inline(always)]
fn pupil_values(image: &[f32], [a, b, c, d]: [u32; 4], offset: u32) -> [f32; 4] {
    [
        image[(a + offset) as usize],
        image[(b + offset) as usize],
        image[(c + offset) as usize],
        image[(d + offset) as usize],
    ]
}
