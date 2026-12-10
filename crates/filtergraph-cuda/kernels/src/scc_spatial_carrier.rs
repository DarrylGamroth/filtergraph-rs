use cuda_device::float::{add_rn_f32, div_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_horizontal_carrier_f32(
    difference: &[f32],
    difference_validity: &[u8],
    reference: &[f32],
    static_validity: &[u8],
    conjugate: &[[f32; 2]],
    fir: &[f32],
    mut horizontal: DisjointSlice<[f32; 3]>,
    rows: u32,
    columns: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(horizontal) = horizontal.get_mut(index) else {
        return;
    };
    let rows = rows as usize;
    let (row, column) = (i % rows, i / rows);
    let radius = fir.len() / 2;
    let mut carrier = [0.0; 2];
    let mut support = 0.0;
    for (tap, &coefficient) in fir.iter().enumerate() {
        let c = (column + tap)
            .saturating_sub(radius)
            .min(columns as usize - 1);
        let source = row + c * rows;
        let residual = difference[source] - reference[source];
        let valid = static_validity[source] != 0
            && difference_validity[source] != 0
            && residual.is_finite();
        let value = if valid {
            [
                mul_rn_f32(residual, conjugate[source][0]),
                mul_rn_f32(residual, conjugate[source][1]),
            ]
        } else {
            [0.0; 2]
        };
        carrier[0] = add_rn_f32(carrier[0], mul_rn_f32(coefficient, value[0]));
        carrier[1] = add_rn_f32(carrier[1], mul_rn_f32(coefficient, value[1]));
        support = add_rn_f32(support, mul_rn_f32(coefficient, u8::from(valid) as f32));
    }
    *horizontal = [carrier[0], carrier[1], support];
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_spatial_carrier_demodulation_f32(
    horizontal: &[[f32; 3]],
    selected: &[u32],
    fir: &[f32],
    mut measurements: DisjointSlice<f32>,
    mut weights: DisjointSlice<f32>,
    mut validity: DisjointSlice<u8>,
    rows: u32,
    minimum_support: f32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(measurement) = measurements.get_mut(index) else {
        return;
    };
    let Some(weight) = weights.get_mut(thread::index_1d()) else {
        return;
    };
    let Some(validity) = validity.get_mut(thread::index_1d()) else {
        return;
    };
    let selected_count = selected.len();
    let pixel = selected[i % selected_count] as usize;
    let rows = rows as usize;
    let (row, column) = (pixel % rows, pixel / rows);
    let radius = fir.len() / 2;
    let mut carrier = [0.0; 2];
    let mut support = 0.0;
    for (tap, &coefficient) in fir.iter().enumerate() {
        let r = (row + tap).saturating_sub(radius).min(rows - 1);
        let [real, imaginary, mask] = horizontal[r + column * rows];
        carrier[0] = add_rn_f32(carrier[0], mul_rn_f32(coefficient, real));
        carrier[1] = add_rn_f32(carrier[1], mul_rn_f32(coefficient, imaginary));
        support = add_rn_f32(support, mul_rn_f32(coefficient, mask));
    }
    *measurement = 0.0;
    *weight = 0.0;
    *validity = 0;
    if support.is_finite() && support >= minimum_support {
        let [real, imaginary] = carrier.map(|x| div_rn_f32(x, support));
        if real.is_finite() && imaginary.is_finite() {
            *measurement = if i < selected_count { real } else { imaginary };
            *weight = support;
            *validity = 1;
        }
    }
}
