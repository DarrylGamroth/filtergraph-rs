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

#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub fn window_centroid_f32(
    image: &[f32],
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    weights: &[f32],
    active: &[u8],
    offsets: DisjointSlice<[f32; 2], thread::WarpIndex>,
    flux: DisjointSlice<f32, thread::WarpIndex>,
    validity: DisjointSlice<u8, thread::WarpIndex>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    // Specialize the moment loop before entering the tile scan.
    if weights.is_empty() {
        ordered_window(
            |i| image[i],
            origins,
            coordinates,
            calibration,
            &[],
            active,
            offsets,
            flux,
            validity,
            rows,
            columns,
            row_stride,
        );
    } else {
        ordered_window(
            |i| image[i],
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
}

#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub fn calibrated_centroid_u16(
    raw: &[u16],
    flat: &[f32],
    background: &[f32],
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    _weights: &[f32],
    active: &[u8],
    offsets: DisjointSlice<[f32; 2], thread::WarpIndex>,
    flux: DisjointSlice<f32, thread::WarpIndex>,
    validity: DisjointSlice<u8, thread::WarpIndex>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    ordered_window(
        |i| {
            let raw = raw[i] as f32;
            if flat.is_empty() {
                raw
            } else {
                mul_rn_f32(flat[i], raw - background[i])
            }
        },
        origins,
        coordinates,
        calibration,
        &[],
        active,
        offsets,
        flux,
        validity,
        rows,
        columns,
        row_stride,
    );
}

// One warp owns a 256-sample tile. Each lane visits eight samples 32 apart.
// The six partials keep the same operation order as Julia's CUDA centroid.
#[inline(always)]
fn reduce_centroid(mut sums: [f32; 6]) -> [f32; 6] {
    use cuda_device::warp;
    for stride in [16, 8, 4, 2, 1] {
        for value in &mut sums {
            *value = add_rn_f32(*value, warp::shuffle_down_f32(*value, stride));
        }
    }
    sums
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn centroid_partials_f32(
    image: &[f32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    mut partials: DisjointSlice<[f32; 6], thread::WarpIndex>,
) {
    let index = thread::index_1d().get();
    let start = (index / 32) * 256;
    if start >= image.len() {
        return;
    }
    let mut sums = [0.; 6];
    let mut pixel = start + index % 32;
    while pixel < start + 256 && pixel < image.len() {
        let value = image[pixel];
        if !value.is_finite() || value >= calibration[0][2] {
            let [x, y] = coordinates[pixel];
            let vx = mul_rn_f32(value, x);
            let vy = mul_rn_f32(value, y);
            sums[0] = add_rn_f32(sums[0], vx);
            sums[1] = add_rn_f32(sums[1], vy);
            sums[2] = add_rn_f32(sums[2], value);
            sums[3] = add_rn_f32(sums[3], vx.abs());
            sums[4] = add_rn_f32(sums[4], vy.abs());
            sums[5] = add_rn_f32(sums[5], value.abs());
        }
        pixel += 32;
    }
    let sums = reduce_centroid(sums);
    if let Some(i) = thread::warp_index() {
        *partials.get_mut(i).unwrap() = sums;
    }
}

// For n <= 65536, allow for rounding of both sums and the computed sum
// of magnitudes. Recompute in detector order if either validity boundary
// is reachable, or moment, division or reference subtraction might overflow.
#[inline(always)]
fn requires_ordered(sums: [f32; 6], params: [f32; 4], count: f32) -> bool {
    let [x, y, flux, ax, ay, absolute] = sums;
    let limit = f32::from_bits(253 << 23); // 2^126
    if !(ax < limit
        && ay < limit
        && absolute < limit
        && x.is_finite()
        && y.is_finite()
        && flux.is_finite())
    {
        return true;
    }
    if absolute == 0. {
        return false;
    }
    let margin = add_rn_f32(
        mul_rn_f32(2. * count * f32::EPSILON, absolute),
        mul_rn_f32(count, f32::MIN_POSITIVE),
    );
    let threshold = params[3];
    if flux.abs() <= margin || (flux - threshold).abs() <= margin {
        return true;
    }
    if flux > 0. && flux >= threshold {
        let lower = flux - margin;
        return !(div_rn_f32(2. * ax, lower) < limit
            && div_rn_f32(2. * ay, lower) < limit
            && params[0].abs() < limit
            && params[1].abs() < limit);
    }
    false
}

/// A single finishing warp can take the ordered path without another
/// launch, a global fallback flag or a host synchronization.
#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub fn guarded_centroid_f32(
    image: &[f32],
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    partials: &[[f32; 6]],
    active: &[u8],
    mut offsets: DisjointSlice<[f32; 2], thread::WarpIndex>,
    mut flux: DisjointSlice<f32, thread::WarpIndex>,
    mut validity: DisjointSlice<u8, thread::WarpIndex>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    let lane = thread::threadIdx_x() as usize;
    let mut sums = [0.; 6];
    let mut i = lane;
    while i < partials.len() {
        for j in 0..6 {
            sums[j] = add_rn_f32(sums[j], partials[i][j]);
        }
        i += 32;
    }
    let sums = reduce_centroid(sums);
    let fallback = lane == 0 && requires_ordered(sums, calibration[0], columns as f32);
    if cuda_device::warp::shuffle(u32::from(fallback), 0) != 0 {
        ordered_window(
            |i| image[i],
            origins,
            coordinates,
            calibration,
            &[],
            active,
            offsets,
            flux,
            validity,
            rows,
            columns,
            row_stride,
        );
    } else if let Some(index) = thread::warp_index() {
        let moments = Moments {
            x: sums[0],
            y: sums[1],
            flux: sums[2],
        };
        let (xy, valid) = moments.offset(calibration[0], active[0] != 0);
        *offsets.get_mut(index).unwrap() = xy;
        *flux.get_mut(thread::warp_index().unwrap()).unwrap() = moments.flux;
        *validity.get_mut(thread::warp_index().unwrap()).unwrap() = u8::from(valid);
    }
}

/// One block for a contiguous, unweighted low-order sensor. The first
/// three warps carry independent x, y and flux sums in detector order.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes block-local shared storage through raw pointers"
)]
pub fn ordered_centroid_f32(
    image: &[f32],
    _origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    _weights: &[f32],
    active: &[u8],
    mut offsets: DisjointSlice<[f32; 2]>,
    mut flux: DisjointSlice<f32>,
    mut validity: DisjointSlice<u8>,
    _rows: u32,
    _columns: u32,
    _row_stride: u32,
) {
    use cuda_device::SharedArray;
    const TILE: usize = 256;
    static mut TERMS: SharedArray<f32, { 3 * TILE }> = SharedArray::UNINIT;
    // SAFETY: the launch contract reserves three TILE-wide planes in this
    // block. No reference to the shared allocation escapes the kernel.
    let terms = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TERMS) };
    let lane = thread::threadIdx_x() as usize;
    let plane = lane / 32;
    let accumulates = plane < 3 && lane % 32 == 0;
    let params = calibration[0];
    let mut sum = 0.;
    let mut base = 0;
    while base < image.len() {
        let pixel = base + lane;
        // Negative zero preserves either sign of a running zero on addition.
        let mut values = [-0.; 3];
        if pixel < image.len() {
            let value = image[pixel];
            if !value.is_finite() || value >= params[2] {
                let [x, y] = coordinates[pixel];
                values = [mul_rn_f32(value, x), mul_rn_f32(value, y), value];
            }
        }
        // SAFETY: each lane writes one exclusive slot per plane. Both
        // barriers are unconditional, including for the partial last tile.
        unsafe {
            terms.add(lane).write(values[0]);
            terms.add(TILE + lane).write(values[1]);
            terms.add(2 * TILE + lane).write(values[2]);
        }
        thread::sync_threads();
        if accumulates {
            for i in 0..TILE {
                // SAFETY: the plane is one of 0..3, fully initialized and
                // read-only until every accumulator reaches the barrier.
                sum = add_rn_f32(sum, unsafe { terms.add(plane * TILE + i).read() });
            }
        }
        thread::sync_threads();
        base += TILE;
    }
    if accumulates {
        // SAFETY: the three warp leaders own disjoint slots after all reads.
        unsafe { terms.add(plane).write(sum) };
    }
    thread::sync_threads();
    if lane == 0 {
        // SAFETY: all three leaders published their sums before the barrier.
        let moments = unsafe {
            Moments {
                x: terms.read(),
                y: terms.add(1).read(),
                flux: terms.add(2).read(),
            }
        };
        let (xy, valid) = moments.offset(params, active[0] != 0);
        *offsets.get_mut(thread::index_1d()).unwrap() = xy;
        *flux.get_mut(thread::index_1d()).unwrap() = moments.flux;
        *validity.get_mut(thread::index_1d()).unwrap() = u8::from(valid);
    }
}

/// One complete warp per window. Coalesce the detector and calibration reads,
/// then consume the rounded terms in the same row-major order as the CPU.
/// In particular a tree reduction could change a flux threshold decision.
#[cuda_device::device]
#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes shared storage through raw pointers"
)]
fn ordered_window<F: Fn(usize) -> f32>(
    read: F,
    origins: &[u32],
    coordinates: &[[f32; 2]],
    calibration: &[[f32; 4]],
    weights: &[f32],
    active: &[u8],
    mut offsets: DisjointSlice<[f32; 2], thread::WarpIndex>,
    mut flux: DisjointSlice<f32, thread::WarpIndex>,
    mut validity: DisjointSlice<u8, thread::WarpIndex>,
    rows: u32,
    columns: u32,
    row_stride: u32,
) {
    use cuda_device::warp;
    let index = thread::index_1d().get();
    let region = index / 32;
    let Some(&origin) = origins.get(region) else {
        return;
    };
    let params = calibration[region];
    // Each caller launches one warp per block. The first
    // three lanes sum x, y and flux independently in detector order.
    const TILE: usize = 128;
    const PITCH: usize = TILE + 1;
    static mut TERMS: cuda_device::SharedArray<f32, { 3 * PITCH }> =
        cuda_device::SharedArray::UNINIT;
    // SAFETY: block-local storage, used only by this warp.
    let terms = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut TERMS) };
    let lane = index % 32;
    let mut sum = 0.;
    let mut start = 0;
    // The host bounds both detector and coordinate byte extents by u32::MAX.
    let n = rows * columns;
    let stage = |start: u32, slot: usize| {
        let pixel = start + slot as u32;
        // An omitted weighted term contributes -0 to each accumulator,
        // preserving either sign of an existing zero under nearest rounding.
        let mut term = if weights.is_empty() {
            Moments::default()
        } else {
            Moments {
                x: 1.0,
                y: 1.0,
                flux: -0.0,
            }
        };
        if pixel < n {
            let i = origin + (pixel / columns) * row_stride + pixel % columns;
            let value = read(i as usize);
            if !value.is_finite() || value >= params[2] {
                let [x, y] = coordinates[pixel as usize];
                if weights.is_empty() {
                    term.x = mul_rn_f32(value, x);
                    term.y = mul_rn_f32(value, y);
                    term.flux = value;
                } else {
                    // Keep the weighted intensity rounded, then fuse only
                    // the two coordinate moments in the ordered scan below.
                    term.x = x;
                    term.y = y;
                    term.flux =
                        mul_rn_f32(weights[region * coordinates.len() + pixel as usize], value);
                }
            }
        }
        // SAFETY: slots are lane + 32 * k for k in 0..4. The padded
        // planes are disjoint and the three readers use distinct banks.
        unsafe {
            terms.add(slot).write(term.x);
            terms.add(PITCH + slot).write(term.y);
            terms.add(2 * PITCH + slot).write(term.flux);
        }
    };
    while start < n {
        stage(start, lane);
        stage(start, lane + 32);
        stage(start, lane + 64);
        stage(start, lane + 96);
        warp::sync_mask(u32::MAX);
        if lane < 3 {
            for i in 0..TILE {
                // SAFETY: the warp initialized all TILE slots of this plane
                // and cannot reuse them until after the next barrier.
                let term = unsafe { terms.add(lane * PITCH + i).read() };
                sum = if !weights.is_empty() && lane < 2 {
                    // SAFETY: the same warp also filled the flux plane.
                    let intensity = unsafe { terms.add(2 * PITCH + i).read() };
                    fma_rn_f32(intensity, term, sum)
                } else {
                    add_rn_f32(sum, term)
                };
            }
        }
        warp::sync_mask(u32::MAX);
        start += TILE as u32;
    }
    let moments = Moments {
        x: warp::shuffle_f32(sum, 0),
        y: warp::shuffle_f32(sum, 1),
        flux: warp::shuffle_f32(sum, 2),
    };
    if let Some(index) = thread::warp_index() {
        let (xy, valid) = moments.offset(params, active[region] != 0);
        *offsets.get_mut(index).unwrap() = xy;
        *flux.get_mut(thread::warp_index().unwrap()).unwrap() = moments.flux;
        *validity.get_mut(thread::warp_index().unwrap()).unwrap() = u8::from(valid);
    }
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
