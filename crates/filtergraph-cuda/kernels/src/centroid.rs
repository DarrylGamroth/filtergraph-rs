use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[derive(Default)]
struct Moments {
    x: f32,
    y: f32,
    flux: f32,
}

impl Moments {
    #[inline(always)]
    fn accumulate(&mut self, value: f32, [x, y]: [f32; 2], weights: &[f32], weight_index: usize) {
        let intensity = if weights.is_empty() {
            self.x = add_rn_f32(self.x, mul_rn_f32(value, x));
            self.y = add_rn_f32(self.y, mul_rn_f32(value, y));
            value
        } else {
            let weighted = mul_rn_f32(weights[weight_index], value);
            self.x = fma_rn_f32(weighted, x, self.x);
            self.y = fma_rn_f32(weighted, y, self.y);
            weighted
        };
        self.flux = add_rn_f32(self.flux, intensity);
    }

    #[inline(always)]
    fn offset(&self, calibration: [f32; 4], active: bool) -> ([f32; 2], bool) {
        let [rx, ry, _, threshold] = calibration;
        if !(self.flux.is_finite() && self.flux > 0.0 && self.flux >= threshold) {
            return ([0.0; 2], false);
        }
        let x = div_rn_f32(self.x, self.flux) - rx;
        let y = div_rn_f32(self.y, self.flux) - ry;
        let valid = x.is_finite() && y.is_finite();
        (if valid && active { [x, y] } else { [0.0; 2] }, valid)
    }
}

#[inline(always)]
fn measure_region(
    image: impl Fn(usize) -> f32,
    origin: u32,
    acquisition_indices: &[u32],
    coordinates: &[[f32; 2]],
    parameters: [f32; 4],
    weights: &[f32],
    region: usize,
    active: bool,
    [rows, columns, row_stride]: [u32; 3],
) -> ([f32; 2], f32, bool) {
    let origin = origin as usize;
    let weight_offset = region * coordinates.len();
    let columns = columns as usize;
    let mut moments = Moments::default();
    for row in 0..rows as usize {
        let row_offset = origin + row * row_stride as usize;
        for column in 0..columns {
            let pixel = row * columns + column;
            let index = row_offset + column;
            let value = image(if acquisition_indices.is_empty() {
                index
            } else {
                acquisition_indices[index] as usize
            });
            if !value.is_finite() || value >= parameters[2] {
                moments.accumulate(value, coordinates[pixel], weights, weight_offset + pixel);
            }
        }
    }
    let (xy, valid) = moments.offset(parameters, active);
    (xy, moments.flux, valid)
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn centroid_f32(
    image: &[f32],
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    weights: &[f32],
    active: &[u8],
    offsets: DisjointSlice<[f32; 2]>,
    flux: DisjointSlice<f32>,
    validity: DisjointSlice<u8>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    centroid(
        |index| image[index],
        origins,
        coordinates,
        calibration,
        weights,
        active,
        offsets,
        flux,
        validity,
        rows,
        columns,
        row_stride,
    );
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn calibrated_centroid_u16(
    raw: &[u16],
    flat: &[f32],
    background: &[f32],
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    weights: &[f32],
    active: &[u8],
    offsets: DisjointSlice<[f32; 2]>,
    flux: DisjointSlice<f32>,
    validity: DisjointSlice<u8>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    centroid(
        |index| {
            let value = raw[index] as f32;
            if flat.is_empty() {
                value
            } else {
                mul_rn_f32(flat[index], value - background[index])
            }
        },
        origins,
        coordinates,
        calibration,
        weights,
        active,
        offsets,
        flux,
        validity,
        rows,
        columns,
        row_stride,
    );
}

#[cuda_device::device]
fn centroid<F: Fn(usize) -> f32>(
    image: F,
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
    let (xy, measured_flux, valid) = measure_region(
        image,
        origins[region],
        &[],
        coordinates,
        calibration[region],
        weights,
        region,
        active[region] != 0,
        [rows, columns, row_stride],
    );
    *offset = xy;
    if let Some(port) = flux.get_mut(thread::index_1d()) {
        *port = measured_flux;
    }
    if let Some(port) = validity.get_mut(thread::index_1d()) {
        *port = u8::from(valid);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn shack_hartmann_measurement_block_f32(
    frame: &[f32],
    regions: &[u32],
    origins: &[u32],
    acquisition_indices: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    weights: &[f32],
    active: &[u8],
    measurements: &[[cuda_device::atomic::DeviceAtomicF32; 2]],
    rows: u32,
    columns: u32,
    row_stride: u32,
    cooperative: u32,
) {
    use cuda_device::{atomic::AtomicOrdering::Relaxed, warp};
    let lane = thread::index_1d().get();
    let i = if cooperative != 0 { lane / 32 } else { lane };
    let Some(offset) = measurements.get(i) else {
        return;
    };
    let region = regions[i] as usize;
    let origin = origins[region];
    let parameters = calibration[region];
    let enabled = active[region] != 0;
    let xy = if cooperative != 0 {
        // One warp per larger subaperture. Walk detector rows first as
        // in Julia CUDA, preserving row-major scientific coordinates.
        let mut moments = Moments::default();
        let mut pixel = lane % 32;
        while pixel < coordinates.len() {
            let row = pixel % rows as usize;
            let col = pixel / rows as usize;
            let coord = row * columns as usize + col;
            let index = origin as usize + row * row_stride as usize + col;
            let value = frame[if acquisition_indices.is_empty() {
                index
            } else {
                acquisition_indices[index] as usize
            }];
            if !value.is_finite() || value >= parameters[2] {
                moments.accumulate(
                    value,
                    coordinates[coord],
                    weights,
                    region * coordinates.len() + coord,
                );
            }
            pixel += 32;
        }
        for stride in [16, 8, 4, 2, 1] {
            moments.x = add_rn_f32(moments.x, warp::shuffle_down_f32(moments.x, stride));
            moments.y = add_rn_f32(moments.y, warp::shuffle_down_f32(moments.y, stride));
            moments.flux = add_rn_f32(moments.flux, warp::shuffle_down_f32(moments.flux, stride));
        }
        if lane % 32 != 0 {
            return;
        }
        moments.offset(parameters, enabled).0
    } else {
        measure_region(
            |index| frame[index],
            origin,
            acquisition_indices,
            coordinates,
            parameters,
            weights,
            region,
            enabled,
            [rows, columns, row_stride],
        )
        .0
    };
    offset[0].store(xy[0], Relaxed);
    offset[1].store(xy[1], Relaxed);
}

/// Add the slopes completed by one acquisition group in their scientific order.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn accumulate_shack_hartmann_f32(
    slopes: &[f32],
    coefficients: &[f32],
    candidate: &[cuda_device::atomic::DeviceAtomicF32],
    status: &[cuda_device::atomic::DeviceAtomicU32],
    first: u32,
    parallel: u32,
) {
    use cuda_device::atomic::AtomicOrdering::Relaxed;
    let rows = candidate.len();
    let row = if parallel != 0 {
        thread::blockIdx_x() as usize
    } else {
        thread::index_1d().get()
    };
    let Some(output) = candidate.get(row) else {
        return;
    };
    let initial = if first != 0 {
        0.0
    } else {
        output.load(Relaxed)
    };
    let sum = if parallel != 0 {
        let partial =
            crate::progressive::dot(slopes.len(), |i| (coefficients[i * rows + row], slopes[i]));
        if thread::threadIdx_x() != 0 {
            return;
        }
        if first != 0 {
            partial
        } else {
            cuda_device::float::add_rn_f32(initial, partial)
        }
    } else {
        let mut value = initial;
        for (column, &slope) in slopes.iter().enumerate() {
            value = fma_rn_f32(coefficients[column * rows + row], slope, value);
        }
        value
    };
    if sum.is_finite() {
        output.store(sum, Relaxed);
    } else {
        status[0].store(1, cuda_device::atomic::AtomicOrdering::Relaxed);
    }
}
