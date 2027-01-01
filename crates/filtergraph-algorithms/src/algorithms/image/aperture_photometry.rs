//! Independent aperture photometry on unchopped or paired detector images.
use crate::{AlgorithmFormat, FormatError, NoWorkspace};
use alloc::{string::String, vec::Vec};
#[allow(unused_imports)]
use num_traits::Float as _;

/// Independent circular apertures with a local background annulus.
#[derive(Debug, Clone)]
pub struct AperturePhotometry {
    /// Detector rows and columns.
    pub shape: (usize, usize),
    /// One-based x,y pairs in the requested output order.
    pub predictions: Vec<f64>,
    /// Optional carrier in cycles per pixel.
    pub carrier: Option<(f64, f64)>,
    /// Search radius in pixels.
    pub search: f64,
    /// Flux aperture radius in pixels.
    pub aperture: f64,
    /// Outer radius of the background annulus in pixels.
    pub background: f64,
    /// Strict lower bound on the signal to noise ratio.
    pub snr: f64,
    /// Minimum minor RMS width in pixels.
    pub minor: f64,
    /// First saturated camera value, or zero to disable.
    pub saturation: f64,
}

fn square(x: f64) -> f64 {
    x * x
}

impl AperturePhotometry {
    pub(crate) fn validate(&self) -> Result<(), FormatError> {
        let margin = self.search + self.background;
        if self.predictions.is_empty()
            || !self.predictions.len().is_multiple_of(2)
            || ![
                self.search,
                self.aperture,
                self.background,
                self.snr,
                self.minor,
                self.saturation,
            ]
            .iter()
            .all(|x| x.is_finite())
            || self.search < 1.
            || self.aperture < 1.
            || self.background < self.aperture + 1.
            || self.snr <= 0.
            || self.minor < 0.
            || self.minor >= self.aperture
            || self.saturation < 0.
        {
            return Err(FormatError::Dimension);
        }
        if let Some((x, y)) = self.carrier {
            if !x.is_finite()
                || !y.is_finite()
                || x.abs().max(y.abs()) >= 0.5
                || (x == 0. && y == 0.)
            {
                return Err(FormatError::Dimension);
            }
        }
        for (i, p) in self.predictions.chunks_exact(2).enumerate() {
            if !(1. + margin <= p[0]
                && p[0] <= self.shape.1 as f64 - margin
                && 1. + margin <= p[1]
                && p[1] <= self.shape.0 as f64 - margin)
                || self.predictions[..2 * i]
                    .chunks_exact(2)
                    .any(|q| (p[0] - q[0]).hypot(p[1] - q[1]) <= 2. * margin)
            {
                return Err(FormatError::Dimension);
            }
        }
        Ok(())
    }

    // Match the scalar column-then-row traversal over row-major detector storage.
    fn disk(&self, x: f64, y: f64, radius: f64) -> impl Iterator<Item = (usize, f64, f64, f64)> {
        let cols = self.shape.1;
        let rows = self.shape.0;
        let span = |c: f64, n: usize| {
            ((c - radius).ceil() as usize).max(1)..=(c + radius).floor().min(n as f64) as usize
        };
        let ys = span(y, rows);
        span(x, cols).flat_map(move |j| {
            ys.clone().filter_map(move |i| {
                let d2 = square(j as f64 - x) + square(i as f64 - y);
                (d2 <= square(radius)).then_some(((i - 1) * cols + j - 1, j as f64, i as f64, d2))
            })
        })
    }

    fn invalid(&self, v: f64) -> Option<u8> {
        if !v.is_finite() {
            Some(1)
        } else if self.saturation > 0. && v >= self.saturation {
            Some(2)
        } else {
            None
        }
    }

    // Eliminate DC and U from F-U before solving for the two quadratures.
    fn harmonic<P: Copy + Into<f64>>(
        &self,
        u: &[P],
        f: &[P],
        center: (f64, f64),
        flux: f64,
        bg: f64,
        out: &mut [f64],
    ) -> u8 {
        let Some((kx, ky)) = self.carrier else {
            return 8;
        };
        let (mut sc, mut ss, mut sd, mut cc, mut cs, mut s2, mut cd, mut sd2) =
            (0., 0., 0., 0., 0., 0., 0., 0.);
        let (mut tt, mut tc, mut ts, mut td, mut n) = (0., 0., 0., 0., 0.);
        for (i, x, y, _) in self.disk(center.0, center.1, self.aperture) {
            let value = f[i].into();
            if let Some(status) = self.invalid(value) {
                return status;
            }
            let d = value - u[i].into();
            let t = u[i].into() - bg;
            let cycles = kx * (x - 1.) + ky * (y - 1.);
            let (s, c) = (core::f64::consts::TAU * (cycles - cycles.round())).sin_cos();
            n += 1.;
            sc += c;
            ss += s;
            sd += d;
            cc += c * c;
            cs += c * s;
            s2 += s * s;
            cd += c * d;
            sd2 += s * d;
            tt += t * t;
            tc += t * c;
            ts += t * s;
            td += t * d;
        }
        cc -= sc * sc / n;
        cs -= sc * ss / n;
        s2 -= ss * ss / n;
        cd -= sc * sd / n;
        sd2 -= ss * sd / n;
        tc -= flux * sc / n;
        ts -= flux * ss / n;
        td -= flux * sd / n;
        let variance = tt - flux * flux / n;
        if variance <= f64::EPSILON * tt {
            return 5;
        }
        cc -= tc * tc / variance;
        cs -= tc * ts / variance;
        s2 -= ts * ts / variance;
        cd -= tc * td / variance;
        sd2 -= ts * td / variance;
        let det = cc * s2 - cs * cs;
        if det <= f64::EPSILON.sqrt() * square(n) {
            return 5;
        }
        let re = (cd * s2 - sd2 * cs) / det * (n / flux);
        let im = (cd * cs - sd2 * cc) / det * (n / flux);
        if !re.is_finite() || !im.is_finite() {
            return 1;
        }
        out[8] = re;
        out[9] = im;
        0
    }

    fn order<P: Copy + Into<f64>>(
        &self,
        u: &[P],
        f: Option<&[P]>,
        pred: &[f64],
        out: &mut [f64],
    ) -> u8 {
        let (mut x, mut y, mut peak) = (pred[0], pred[1], f64::NEG_INFINITY);
        for (i, j, r, _) in self.disk(x, y, self.search) {
            let v = u[i].into();
            if let Some(status) = self.invalid(v) {
                return status;
            }
            if v > peak {
                (x, y, peak) = (j, r, v)
            }
        }
        for iteration in 1..=4 {
            let (mut bg, mut moment, mut nb) = (0., 0., 0.);
            for (i, _, _, d2) in self.disk(x, y, self.background) {
                let v = u[i].into();
                if let Some(status) = self.invalid(v) {
                    return status;
                }
                if d2 <= square(self.aperture) {
                    continue;
                }
                nb += 1.;
                let delta = v - bg;
                bg += delta / nb;
                moment += delta * (v - bg);
            }
            let (mut n, mut flux, mut w, mut sx, mut sy, mut xx, mut yy, mut xy) =
                (0., 0., 0., 0., 0., 0., 0., 0.);
            for (i, j, r, _) in self.disk(x, y, self.aperture) {
                let (dx, dy) = (j - x, r - y);
                let v = u[i].into() - bg;
                let a = v.max(0.);
                n += 1.;
                flux += v;
                w += a;
                sx += a * dx;
                sy += a * dy;
                xx += a * square(dx);
                yy += a * square(dy);
                xy += a * dx * dy;
            }
            let err = ((moment / (nb - 1.)).max(0.) * n * (1. + n / nb)).sqrt();
            if !flux.is_finite() || !w.is_finite() || !err.is_finite() {
                return 1;
            }
            if flux <= self.snr * err || w <= 0. {
                return 3;
            }
            let (dx, dy) = (sx / w, sy / w);
            let (cx, cy) = (x + dx, y + dy);
            if (cx - pred[0]).hypot(cy - pred[1]) > self.search {
                return 4;
            }
            if iteration == 4 || dx.hypot(dy) < 1e-4 {
                let (a, b, c) = (xx / w - dx * dx, yy / w - dy * dy, xy / w - dx * dy);
                let (mid, half) = ((a + b) / 2., ((a - b) / 2.).hypot(c));
                if !mid.is_finite() || mid <= half {
                    return 5;
                }
                let minor = (mid - half).sqrt();
                if minor < self.minor {
                    return 6;
                }
                out[1..7].copy_from_slice(&[cx, cy, flux, err, (mid + half).sqrt(), minor]);
                if out.len() == 10 {
                    out[7] = match f {
                        Some(f) => self.harmonic(u, f, (x, y), flux, bg, out),
                        None => 8,
                    } as f64;
                }
                return 0;
            }
            (x, y) = (cx, cy)
        }
        unreachable!()
    }

    /// Measure any number of disjoint apertures on row-major images. Each
    /// ten-value block follows SATELLITE_ORDERS_V1. If supplied, the paired
    /// frame is used to fit the normalized harmonic of paired minus image.
    pub fn measure<P: Copy + Into<f64>>(
        &self,
        image: &[P],
        paired: Option<&[P]>,
        out: &mut [f64],
    ) -> Result<(), FormatError> {
        self.validate()?;
        if self.shape.0.checked_mul(self.shape.1) != Some(image.len())
            || paired.is_some_and(|p| p.len() != image.len())
            || self.predictions.len().checked_mul(5) != Some(out.len())
        {
            return Err(FormatError::Dimension);
        }
        self.measure_validated(Some(image), paired, out);
        Ok(())
    }

    pub(crate) fn measure_validated<P: Copy + Into<f64>>(
        &self,
        image: Option<&[P]>,
        paired: Option<&[P]>,
        orders: &mut [f64],
    ) {
        orders.fill(f64::NAN);
        for (out, pred) in orders
            .chunks_exact_mut(10)
            .zip(self.predictions.chunks_exact(2))
        {
            out[7] = 7.;
            out[0] = match image {
                Some(u) => self.order(u, paired, pred, out) as f64,
                None => 7.,
            };
        }
    }
}

impl AperturePhotometry {
    fn photometry<P: Copy + Into<f64>>(&self, image: &[P], apertures: &mut [f64]) {
        apertures.fill(f64::NAN);
        for (out, prediction) in apertures
            .chunks_exact_mut(7)
            .zip(self.predictions.chunks_exact(2))
        {
            out[0] = self.order(image, None, prediction, out) as f64;
        }
    }
}

/// Apertures with a replaceable detector similarity relative to the original
/// one-based predictions. The active windows are validated before adoption.
#[derive(Clone, Debug)]
pub struct WindowedPhotometry<P> {
    initial: Vec<f64>,
    active: AperturePhotometry,
    dx: f64,
    dy: f64,
    cosine: f64,
    sine: f64,
    pixel: core::marker::PhantomData<P>,
}

impl<P> WindowedPhotometry<P> {
    /// Validated one-based windows after the current detector transform.
    pub fn active(&self) -> &AperturePhotometry {
        &self.active
    }

    fn new(active: AperturePhotometry) -> Self {
        Self {
            initial: active.predictions.clone(),
            active,
            dx: 0.,
            dy: 0.,
            cosine: 1.,
            sine: 0.,
            pixel: core::marker::PhantomData,
        }
    }
}

impl<P: Copy + Into<f64> + 'static> crate::AlgorithmPlan for WindowedPhotometry<P> {
    type Input<'a> = &'a [P];
    type Output<'a> = &'a mut [f64];
    type Workspace = NoWorkspace;
    type Error = FormatError;

    fn process(
        &self,
        out: &mut [f64],
        _: &mut NoWorkspace,
        image: &[P],
    ) -> Result<(), FormatError> {
        let p = &self.active;
        if p.shape.0.checked_mul(p.shape.1) != Some(image.len())
            || out.len() != 7 * (p.predictions.len() / 2)
        {
            return Err(FormatError::Dimension);
        }
        p.photometry(image, out);
        Ok(())
    }
}

fn move_windows<P: Copy>(
    plan: &WindowedPhotometry<P>,
    dx: f64,
    dy: f64,
    cosine: f64,
    sine: f64,
) -> Result<WindowedPhotometry<P>, FormatError> {
    let scale = cosine.hypot(sine);
    if !scale.is_finite() || scale <= 0. {
        return Err(FormatError::Dimension);
    }
    let mut next = plan.clone();
    next.dx = dx;
    next.dy = dy;
    next.cosine = cosine;
    next.sine = sine;
    for (q, p) in next
        .active
        .predictions
        .chunks_exact_mut(2)
        .zip(plan.initial.chunks_exact(2))
    {
        q[0] = cosine.mul_add(p[0], (-sine).mul_add(p[1], dx));
        q[1] = sine.mul_add(p[0], cosine.mul_add(p[1], dy));
    }
    next.active.validate()?;
    Ok(next)
}

macro_rules! window_properties {
    ($pixel:ty) => {
        crate::algorithm_properties! {
            impl WindowedPhotometry<$pixel> {
                plan_error = FormatError;
                replace = move_windows;
                properties {
                    0 => dx: Double {
                        name = "dx";
                        description = "Column intercept";
                        unit = "px";
                        update = Runtime;
                        default = 0.;
                        constraint = crate::PropertyConstraint::None;
                    }
                    1 => dy: Double {
                        name = "dy";
                        description = "Row intercept";
                        unit = "px";
                        update = Runtime;
                        default = 0.;
                        constraint = crate::PropertyConstraint::None;
                    }
                    2 => cosine: Double {
                        name = "cosine";
                        description = "Scale times cosine";
                        unit = "1";
                        update = Runtime;
                        default = 1.;
                        constraint = crate::PropertyConstraint::None;
                    }
                    3 => sine: Double {
                        name = "sine";
                        description = "Scale times sine";
                        unit = "1";
                        update = Runtime;
                        default = 0.;
                        constraint = crate::PropertyConstraint::None;
                    }
                }
            }
        }
    };
}
window_properties!(f32);
window_properties!(u16);

crate::filtergraph_algorithm! {
    /// Measure the independent centroids, fluxes and widths on one detector exposure.
    pub AperturePhotometryF32 {
        label = "aperture-photometry-f32";
        /// One-based detector predictions and search, aperture and background radii in pixels.
        configuration AperturePhotometryF32Configuration {
            image_size: (usize, usize) = GraphRebuild;
            input_schema: String = GraphRebuild;
            predictions_xy: Vec<f64> = GraphRebuild;
            search_px: f64 = GraphRebuild;
            aperture_px: f64 = GraphRebuild;
            background_px: f64 = GraphRebuild;
            min_snr: f64 = GraphRebuild;
            min_minor_px: f64 = GraphRebuild;
            saturation: f64 = GraphRebuild;
        }
        plan = WindowedPhotometry<f32>;
        workspace = NoWorkspace;
        properties = runtime;
        dimensions |plan, _workspace| {
            rows = plan.active.shape.0;
            columns = plan.active.shape.1;
            size = 7 * (plan.active.predictions.len() / 2);
        }
        inputs {
            image: f32[rows, columns] = "image", schema = configuration.input_schema.as_str(),
                optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs {
            apertures: f64[size] = "apertures", schema = crate::schemas::APERTURE_PHOTOMETRY_V1, metadata_from = "image";
        }
        prepare |configuration| {
            let (rows, cols) = configuration.image_size;
            AlgorithmFormat::packed::<f32>(&[rows, cols], configuration.input_schema)?;
            let plan = AperturePhotometry {
                shape: (rows, cols), predictions: configuration.predictions_xy,
                carrier: None, search: configuration.search_px, aperture: configuration.aperture_px,
                background: configuration.background_px, snr: configuration.min_snr,
                minor: configuration.min_minor_px, saturation: configuration.saturation,
            };
            plan.validate()?;
            Ok((WindowedPhotometry::new(plan), NoWorkspace))
        }
        prepare_error = FormatError;
        process |plan, _workspace| { crate::AlgorithmPlan::process(plan, apertures, _workspace, image) }
        process_error = FormatError;
        reset |_plan, _workspace| {}
    }
}

crate::filtergraph_algorithm! {
    /// Measure the independent centroids, fluxes and widths on one detector exposure.
    pub AperturePhotometryU16 {
        label = "aperture-photometry-u16";
        /// One-based detector predictions and search, aperture and background radii in pixels.
        configuration AperturePhotometryU16Configuration {
            image_size: (usize, usize) = GraphRebuild;
            input_schema: String = GraphRebuild;
            predictions_xy: Vec<f64> = GraphRebuild;
            search_px: f64 = GraphRebuild;
            aperture_px: f64 = GraphRebuild;
            background_px: f64 = GraphRebuild;
            min_snr: f64 = GraphRebuild;
            min_minor_px: f64 = GraphRebuild;
            saturation: f64 = GraphRebuild;
        }
        plan = WindowedPhotometry<u16>;
        workspace = NoWorkspace;
        properties = runtime;
        dimensions |plan, _workspace| {
            rows = plan.active.shape.0;
            columns = plan.active.shape.1;
            size = 7 * (plan.active.predictions.len() / 2);
        }
        inputs {
            image: u16[rows, columns] = "image", schema = configuration.input_schema.as_str(),
                optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs {
            apertures: f64[size] = "apertures", schema = crate::schemas::APERTURE_PHOTOMETRY_V1, metadata_from = "image";
        }
        prepare |configuration| {
            let (rows, cols) = configuration.image_size;
            AlgorithmFormat::packed::<u16>(&[rows, cols], configuration.input_schema)?;
            let plan = AperturePhotometry {
                shape: (rows, cols), predictions: configuration.predictions_xy,
                carrier: None, search: configuration.search_px, aperture: configuration.aperture_px,
                background: configuration.background_px, snr: configuration.min_snr,
                minor: configuration.min_minor_px, saturation: configuration.saturation,
            };
            plan.validate()?;
            if plan.saturation <= 0.0 {
                return Err(FormatError::Dimension);
            }
            Ok((WindowedPhotometry::new(plan), NoWorkspace))
        }
        prepare_error = FormatError;
        process |plan, _workspace| { crate::AlgorithmPlan::process(plan, apertures, _workspace, image) }
        process_error = FormatError;
        reset |_plan, _workspace| {}
    }
}
