use cuda_device::float::{add_rn_f64, div_rn_f64, mul_rn_f64, sqrt_rn_f64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[allow(unsafe_code)]
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn shack_hartmann_summary_f32(
    slopes: &[[f32; 2]],
    flux: &[f32],
    validity: &[u8],
    mut output: DisjointSlice<[f32; 8]>,
) {
    const TILE: usize = 256;
    // Independent columns hold count, flux, x, y, x² and y². Pad by
    // one element so the six readers address different shared banks.
    const PITCH: usize = TILE + 1;
    static mut TERMS: cuda_device::SharedArray<f64, { 6 * PITCH }> =
        cuda_device::SharedArray::UNINIT;
    // SAFETY: one block owns the storage and barriers separate all accesses.
    let terms = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut TERMS) };
    let lane = thread::threadIdx_x() as usize;
    let mut sum = 0.;
    let mut base = 0;
    while base < validity.len() {
        let i = base + lane;
        let row = if i < validity.len() && validity[i] != 0 {
            let [x, y] = slopes[i].map(f64::from);
            [1., flux[i] as f64, x, y, mul_rn_f64(x, x), mul_rn_f64(y, y)]
        } else {
            [0.; 6]
        };
        for (field, term) in row.into_iter().enumerate() {
            // SAFETY: the 256 lanes own distinct slots in each padded plane.
            unsafe { terms.add(field * PITCH + lane).write(term) };
        }
        thread::sync_threads();
        if lane < 6 {
            // Preserve each field's detector order across tiles.
            for j in 0..TILE {
                // SAFETY: all slots are initialized, including the final padding.
                sum = add_rn_f64(sum, unsafe { terms.add(lane * PITCH + j).read() });
            }
        }
        thread::sync_threads();
        base += TILE;
    }
    if lane < 6 {
        // SAFETY: tile reads are finished. Each writer owns one result.
        unsafe { terms.add(lane).write(sum) };
    }
    thread::sync_threads();
    let Some(summary) = output.get_mut(thread::index_1d()) else {
        return;
    };
    // SAFETY: the first six lanes have published their results.
    let [count, flux_sum, x_sum, y_sum, x_square_sum, y_square_sum] =
        core::array::from_fn(|i| unsafe { terms.add(i).read() });
    // At most 2^24 Float32 terms cannot overflow Float64.
    let finite = flux_sum.is_finite() && x_sum.is_finite() && y_sum.is_finite();
    *summary = [f32::NAN; 8];
    summary[0] = validity.len() as f32;
    summary[1] = count as f32;
    if count != 0. && finite {
        let n = count;
        let x = sqrt_rn_f64(div_rn_f64(x_square_sum, n));
        let y = sqrt_rn_f64(div_rn_f64(y_square_sum, n));
        summary[2] = div_rn_f64(flux_sum, n) as f32;
        summary[3] = x as f32;
        summary[4] = y as f32;
        // Finite FP32 slopes keep the FP64 squared RMS within exponent range.
        summary[5] = sqrt_rn_f64(add_rn_f64(mul_rn_f64(x, x), mul_rn_f64(y, y))) as f32;
        summary[6] = div_rn_f64(x_sum, n) as f32;
        summary[7] = div_rn_f64(y_sum, n) as f32;
    }
}
