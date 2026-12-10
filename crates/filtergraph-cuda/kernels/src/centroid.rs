use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn centroid_f32(
    image: &[f32],
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    weights: &[f32],
    active: &[u8],
    mut offsets: DisjointSlice<[f32; 2]>,
    mut flux: DisjointSlice<f32>,
    mut validity: DisjointSlice<u8>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    let index = thread::index_1d();
    let region = index.get();
    let Some(offset) = offsets.get_mut(index) else {
        return;
    };
    let [reference_x, reference_y, pixel_threshold, flux_threshold] = calibration[region];
    let origin = origins[region] as usize;
    let weight_offset = region * coordinates.len();
    let columns = columns as usize;
    let row_stride = row_stride as usize;

    let mut x_moment = 0.0;
    let mut y_moment = 0.0;
    let mut measured_flux = 0.0;
    // Match CPU selected-pixel order even when several regions share detector pixels.
    for row in 0..rows as usize {
        let row_offset = origin + row * row_stride;
        for column in 0..columns {
            let pixel = row * columns + column;
            let value = image[row_offset + column];
            if !value.is_finite() || value >= pixel_threshold {
                let [x, y] = coordinates[pixel];
                if weights.is_empty() {
                    x_moment = add_rn_f32(x_moment, mul_rn_f32(value, x));
                    y_moment = add_rn_f32(y_moment, mul_rn_f32(value, y));
                    measured_flux = add_rn_f32(measured_flux, value);
                } else {
                    let weighted = mul_rn_f32(weights[weight_offset + pixel], value);
                    x_moment = fma_rn_f32(weighted, x, x_moment);
                    y_moment = fma_rn_f32(weighted, y, y_moment);
                    measured_flux = add_rn_f32(measured_flux, weighted);
                }
            }
        }
    }

    *offset = [0.0; 2];
    let mut valid =
        measured_flux.is_finite() && measured_flux > 0.0 && measured_flux >= flux_threshold;
    if valid {
        let x = div_rn_f32(x_moment, measured_flux) - reference_x;
        let y = div_rn_f32(y_moment, measured_flux) - reference_y;
        valid = x.is_finite() && y.is_finite();
        if valid && active[region] != 0 {
            *offset = [x, y];
        }
    }
    if let Some(flux) = flux.get_mut(thread::index_1d()) {
        *flux = measured_flux;
    }
    if let Some(validity) = validity.get_mut(thread::index_1d()) {
        *validity = u8::from(valid);
    }
}
