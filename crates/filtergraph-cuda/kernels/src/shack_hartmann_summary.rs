use cuda_device::float::{add_rn_f64, div_rn_f64, mul_rn_f64, sqrt_rn_f64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn shack_hartmann_summary_f32(
    slopes: &[[f32; 2]],
    flux: &[f32],
    validity: &[u8],
    mut output: DisjointSlice<[f32; 8]>,
) {
    let Some(summary) = output.get_mut(thread::index_1d()) else {
        return;
    };
    let mut count = 0_u32;
    let mut finite = true;
    let mut flux_sum = 0.0;
    let (mut x_sum, mut y_sum) = (0.0, 0.0);
    let (mut x_square_sum, mut y_square_sum) = (0.0, 0.0);
    // Ordered FP64 accumulation matches the reference even when positive and
    // negative slopes cancel across distant subapertures.
    for i in 0..validity.len() {
        if validity[i] != 0 {
            count += 1;
            let [x, y] = slopes[i].map(f64::from);
            let f = flux[i] as f64;
            finite &= f.is_finite() && x.is_finite() && y.is_finite();
            flux_sum = add_rn_f64(flux_sum, f);
            x_sum = add_rn_f64(x_sum, x);
            y_sum = add_rn_f64(y_sum, y);
            x_square_sum = add_rn_f64(x_square_sum, mul_rn_f64(x, x));
            y_square_sum = add_rn_f64(y_square_sum, mul_rn_f64(y, y));
        }
    }
    *summary = [f32::NAN; 8];
    summary[0] = validity.len() as f32;
    summary[1] = count as f32;
    if count != 0 && finite {
        let n = f64::from(count);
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
