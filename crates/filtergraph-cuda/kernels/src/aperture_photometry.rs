//! Independent one-based photometric windows on a row-major detector.
use cuda_device::float::sqrt_rn_f64;
use cuda_device::warp;
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

// One warp owns each aperture. A lane always visits the same rows relative
// to the top of the bounding box. Pair opposite halves at each stride so
// all lanes receive the same total before the next recentering decision.
#[inline(always)]
fn warp_sum(mut value: f64, lane: usize) -> f64 {
    // Explicit strides keep the Oxide backend from spilling a stride table.
    let lane = lane as u32;
    value += warp::shuffle_f64(value, lane ^ 16);
    value += warp::shuffle_f64(value, lane ^ 8);
    value += warp::shuffle_f64(value, lane ^ 4);
    value += warp::shuffle_f64(value, lane ^ 2);
    value += warp::shuffle_f64(value, lane ^ 1);
    value
}

#[inline(always)]
fn first_pixel(bound: f64) -> usize {
    let i = (bound as usize).max(1);
    i + usize::from((i as f64) < bound)
}

#[inline(always)]
fn disk<P: Copy + Into<f64>>(
    image: &[P],
    columns: usize,
    lane: usize,
    x: f64,
    y: f64,
    radius: f64,
    mut visit: impl FnMut(bool, f64, f64, usize, f64) -> u8,
) -> u8 {
    let rows = image.len() / columns;
    let mut col = first_pixel(x - radius);
    let first = first_pixel(y - radius);
    let last_col = columns.min((x + radius) as usize);
    let last_row = rows.min((y + radius) as usize);
    let mut base = first;
    while col <= last_col {
        let dx = col as f64 - x;
        let r = base + lane;
        let dy = r as f64 - y;
        let d2 = dx * dx + dy * dy;
        let active = r <= last_row && d2 <= radius * radius;
        let value = if active {
            image[(r - 1) * columns + col - 1].into()
        } else {
            0.
        };
        let status = visit(active, value, col as f64, base, d2);
        if status != 0 {
            return status;
        }
        base += 32;
        if base > last_row {
            base = first;
            col += 1;
        }
    }
    0
}
// The least set bit selects the first bad detector row, even when
// saturation and nonfinite pixels occur in the same warp.
#[inline(always)]
fn invalid(active: bool, v: f64, saturation: f64) -> u8 {
    let nonfinite = warp::ballot(active && !v.is_finite());
    let saturated = warp::ballot(active && saturation > 0. && v >= saturation);
    if nonfinite | saturated == 0 {
        0
    } else if nonfinite.trailing_zeros() <= saturated.trailing_zeros() {
        1
    } else {
        2
    }
}

#[inline(always)]
fn measure<P: Copy + Into<f64>>(
    image: &[P],
    lane: usize,
    columns: usize,
    settings: &[f64],
    px: f64,
    py: f64,
    out: &mut [f64; 7],
) -> u8 {
    let (search, aperture, background) = (settings[0], settings[1], settings[2]);
    let (snr, minor, saturation) = (settings[3], settings[4], settings[5]);
    let (mut x, mut y, mut peak) = (px, py, f64::NEG_INFINITY);
    let status = disk(
        image,
        columns,
        lane,
        px,
        py,
        search,
        |active, pixel, j, base, _| {
            let failure = invalid(active, pixel, saturation);
            let mut candidates = warp::ballot(active && pixel > peak);
            while candidates != 0 {
                let src = candidates.trailing_zeros();
                let v = warp::shuffle_f64(pixel, src);
                if v > peak {
                    (x, y, peak) = (j, (base + src as usize) as f64, v);
                }
                candidates &= candidates - 1;
            }
            failure
        },
    );
    if status != 0 {
        return status;
    }
    for iteration in 1..=4 {
        // Accumulate uncorrected moments while validating the disk. If
        // the annulus is entirely zero these are already the final moments.
        // Otherwise repeat with the measured mean and centered variance.
        let mut nb = 0.;
        let mut bg = 0.;
        let mut moment = 0.;
        let (mut n, mut flux, mut w, mut sx, mut sy, mut xx, mut yy, mut xy);
        let mut first = true;
        loop {
            let mut sum = 0.;
            let mut nonzero = false;
            (n, flux, w, sx, sy, xx, yy, xy) = (0., 0., 0., 0., 0., 0., 0., 0.);
            let status = disk(
                image,
                columns,
                lane,
                x,
                y,
                background,
                |active, pixel, j, base, d2| {
                    let inside = active && d2 <= aperture * aperture;
                    let annulus = active && !inside;
                    if first {
                        let failure = invalid(active, pixel, saturation);
                        if failure != 0 {
                            return failure;
                        }
                        nb += warp::ballot(annulus).count_ones() as f64;
                        if annulus {
                            sum += pixel;
                        }
                        // Stop accumulating provisional moments once any
                        // annular pixel requires the centered pass.
                        nonzero |= warp::ballot(annulus && pixel != 0.) != 0;
                        if nonzero {
                            return 0;
                        }
                    } else if annulus {
                        let v = pixel - bg;
                        moment += v * v;
                    }
                    n += warp::ballot(inside).count_ones() as f64;
                    if inside && pixel != bg {
                        let (dx, dy) = (j - x, (base + lane) as f64 - y);
                        let v = pixel - bg;
                        let a = v.max(0.);
                        flux += v;
                        w += a;
                        sx += a * dx;
                        sy += a * dy;
                        xx += a * (dx * dx);
                        yy += a * (dy * dy);
                        xy += a * dx * dy;
                    }
                    0
                },
            );
            if status != 0 {
                return status;
            }
            if !nonzero {
                break;
            }
            bg = warp_sum(sum, lane) / nb;
            first = false;
        }
        let moment = warp_sum(moment, lane);
        let flux = warp_sum(flux, lane);
        let w = warp_sum(w, lane);
        let sx = warp_sum(sx, lane);
        let sy = warp_sum(sy, lane);
        let xx = warp_sum(xx, lane);
        let yy = warp_sum(yy, lane);
        let xy = warp_sum(xy, lane);
        let err = sqrt_rn_f64((moment / (nb - 1.)).max(0.) * n * (1. + n / nb));
        if !flux.is_finite() || !w.is_finite() || !err.is_finite() {
            return 1;
        }
        if flux <= snr * err || w <= 0. {
            return 3;
        }
        let (dx, dy) = (sx / w, sy / w);
        let (cx, cy) = (x + dx, y + dy);
        let (u, v) = (cx - px, cy - py);
        if sqrt_rn_f64(u * u + v * v) > search {
            return 4;
        }
        if iteration == 4 || sqrt_rn_f64(dx * dx + dy * dy) < 1e-4 {
            let (a, b, c) = (xx / w - dx * dx, yy / w - dy * dy, xy / w - dx * dy);
            let h = (a - b) / 2.;
            let mid = (a + b) / 2.;
            let half = sqrt_rn_f64(h * h + c * c);
            if !mid.is_finite() || mid <= half {
                return 5;
            }
            let width = sqrt_rn_f64(mid - half);
            if width < minor {
                return 6;
            }
            *out = [0., cx, cy, flux, err, sqrt_rn_f64(mid + half), width];
            return 0;
        }
        (x, y) = (cx, cy);
    }
    5
}

macro_rules! photometry {
    ($name:ident, $pixel:ty) => {
        #[launch_contract(domain = 1, block = (32, 1, 1))]
        #[kernel]
        pub fn $name(
            image: &[$pixel],
            settings: &[f64],
            columns: u64,
            mut output: DisjointSlice<[f64; 7], thread::WarpIndex>,
        ) {
            let index = thread::index_1d().get();
            let i = 6 + 2 * (index / 32);
            let mut values = [f64::NAN; 7];
            values[0] = measure(
                image,
                index % 32,
                columns as usize,
                settings,
                settings[i],
                settings[i + 1],
                &mut values,
            ) as f64;
            if let Some(owner) = thread::warp_index() {
                *output.get_mut(owner).unwrap() = values;
            }
        }
    };
}
photometry!(aperture_photometry_f32, f32);
photometry!(aperture_photometry_u16, u16);
