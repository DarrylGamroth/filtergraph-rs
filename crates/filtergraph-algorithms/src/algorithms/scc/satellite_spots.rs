//! Four-order astrometry and aperture photometry with optional chopped carrier.
//! The packet fields and status codes are defined by the satellite schemas.
use crate::{
    AlgorithmFormat, AperturePhotometry, ChoppedImageDifferenceError as ExposureError,
    ChoppedImageKind, FormatError, NoWorkspace, SampleMetadata,
};
use alloc::{string::String, vec, vec::Vec};
#[allow(unused_imports)] // Float methods for no_std builds without feature unification.
use num_traits::Float as _;

/// Immutable detector geometry, aperture limits and maximum F to U interval.
#[derive(Debug, Clone)]
pub struct SatelliteOrdersPlan {
    apertures: AperturePhotometry,
    interval: u64,
}

/// The retained exposure has the precision of the input camera.
#[derive(Debug, Clone)]
pub struct SatelliteHistory<P> {
    previous: Option<SampleMetadata>,
    image: Vec<P>,
}

fn square(x: f64) -> f64 {
    x * x
}

impl SatelliteOrdersPlan {
    fn validate(&self) -> Result<(), FormatError> {
        if !self.apertures.predictions.len().is_multiple_of(8) {
            return Err(FormatError::Dimension);
        }
        self.apertures.validate()
    }

    fn step<P: Copy + Into<f64>>(
        &self,
        w: &mut SatelliteHistory<P>,
        image: &[P],
        sample: Option<SampleMetadata>,
        orders: &mut [f64],
        event: &mut [u8],
    ) -> Result<(), ExposureError> {
        use ChoppedImageKind::{Fringed, Unfringed};
        let sample = sample.ok_or(ExposureError::MetadataMissing)?;
        let id = sample
            .acquisition_identity()
            .ok_or(ExposureError::MetadataMissing)?;
        let duration = sample
            .exposure_duration_nanoseconds()
            .ok_or(ExposureError::MetadataMissing)?;
        let kind = sample
            .chopped_image_kind()
            .ok_or(ExposureError::TriggerMissing)?;
        let mut pair = false;
        if let Some(old) = w.previous {
            let prev = old
                .acquisition_identity()
                .ok_or(ExposureError::MetadataMissing)?;
            if id.domain() == prev.domain() {
                if id.generation() < prev.generation()
                    || (id.generation() == prev.generation() && id.sequence() <= prev.sequence())
                {
                    return Err(ExposureError::SequenceInvalid);
                }
                let timely = matches!((old.timestamp_nanoseconds(),sample.timestamp_nanoseconds()),
                    (Some(a),Some(b)) if a>=0 && b>a && (b-a) as u64<=self.interval);
                pair = old.chopped_image_kind() == Some(Fringed)
                    && !old.is_corrupted()
                    && !sample.is_discontinuous()
                    && id.generation() == prev.generation()
                    && id.sequence() - prev.sequence() == 1
                    && old.exposure_duration_nanoseconds() == Some(duration)
                    && self.apertures.carrier.is_some()
                    && (self.interval == 0 || timely);
            }
        }
        let observe = !sample.is_corrupted() && kind == Unfringed;
        event[0] = if observe {
            if pair { 2 } else { 1 }
        } else if !sample.is_corrupted() && kind == Fringed {
            0
        } else {
            3
        };
        self.apertures.measure_validated(
            observe.then_some(image),
            pair.then_some(w.image.as_slice()),
            orders,
        );
        if event[0] == 0 {
            w.image.copy_from_slice(image)
        }
        w.previous = Some(sample);
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Retain a chopped reference exposure and measure four orders per square.
    pub SatelliteOrdersF32 {
        label = "satellite-orders-f32";
        /// One-based detector predictions, pixel radii, carrier and maximum pair interval in ns.
        configuration SatelliteOrdersF32Configuration {
            image_size: (usize, usize) = GraphRebuild;
            input_schema: String = GraphRebuild;
            predictions_xy: Vec<f64> = GraphRebuild;
            carrier_xy: Vec<f64> = GraphRebuild;
            search_px: f64 = GraphRebuild;
            aperture_px: f64 = GraphRebuild;
            background_px: f64 = GraphRebuild;
            min_snr: f64 = GraphRebuild;
            min_minor_px: f64 = GraphRebuild;
            saturation: f64 = GraphRebuild;
            max_interval_ns: u64 = GraphRebuild;
        }
        plan = SatelliteOrdersPlan;
        workspace = SatelliteHistory<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            rows = plan.apertures.shape.0;
            columns = plan.apertures.shape.1;
            count = 5 * plan.apertures.predictions.len();
        }
        inputs {
            image: f32[rows, columns] = "image", schema = configuration.input_schema.as_str(),
                sample = image_sample,
                required_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"];
        }
        outputs {
            orders: f64[count] = "orders", schema = crate::schemas::SATELLITE_ORDERS_V1, metadata_from = "image";
            event: u8[1] = "event", schema = crate::schemas::SATELLITE_EVENT_V1, metadata_from = "image";
        }
        prepare |configuration| {
            let (rows, cols) = configuration.image_size;
            let format = AlgorithmFormat::packed::<f32>(&[rows, cols], configuration.input_schema)?;
            let carrier = match configuration.carrier_xy.as_slice() {
                [] => None,
                &[x, y] => Some((x, y)),
                _ => return Err(FormatError::Dimension)
            };
            let apertures = AperturePhotometry { shape: (rows, cols), predictions: configuration.predictions_xy, carrier,
                search: configuration.search_px, aperture: configuration.aperture_px, background: configuration.background_px,
                snr: configuration.min_snr, minor: configuration.min_minor_px, saturation: configuration.saturation };
            let plan = SatelliteOrdersPlan { apertures, interval: configuration.max_interval_ns};
            plan.validate()?;
            Ok((plan, SatelliteHistory { previous: None, image: vec![f32::default();format.elements()]}))
        }
        prepare_error = FormatError;
        process |plan, workspace| { plan.step(workspace, image, image_sample, orders, event) }
        process_error = ExposureError;
        reset |_plan, workspace| { workspace.previous = None; }
    }
}

crate::filtergraph_algorithm! {
    /// Retain a chopped reference exposure and measure four orders per square.
    pub SatelliteOrdersU16 {
        label = "satellite-orders-u16";
        /// One-based detector predictions, pixel radii, carrier and maximum pair interval in ns.
        configuration SatelliteOrdersU16Configuration {
            image_size: (usize, usize) = GraphRebuild;
            input_schema: String = GraphRebuild;
            predictions_xy: Vec<f64> = GraphRebuild;
            carrier_xy: Vec<f64> = GraphRebuild;
            search_px: f64 = GraphRebuild;
            aperture_px: f64 = GraphRebuild;
            background_px: f64 = GraphRebuild;
            min_snr: f64 = GraphRebuild;
            min_minor_px: f64 = GraphRebuild;
            saturation: f64 = GraphRebuild;
            max_interval_ns: u64 = GraphRebuild;
        }
        plan = SatelliteOrdersPlan;
        workspace = SatelliteHistory<u16>;
        properties = none;
        dimensions |plan, _workspace| {
            rows = plan.apertures.shape.0;
            columns = plan.apertures.shape.1;
            count = 5 * plan.apertures.predictions.len();
        }
        inputs {
            image: u16[rows, columns] = "image", schema = configuration.input_schema.as_str(),
                sample = image_sample,
                required_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"];
        }
        outputs {
            orders: f64[count] = "orders", schema = crate::schemas::SATELLITE_ORDERS_V1, metadata_from = "image";
            event: u8[1] = "event", schema = crate::schemas::SATELLITE_EVENT_V1, metadata_from = "image";
        }
        prepare |configuration| {
            let (rows, cols) = configuration.image_size;
            if configuration.saturation <= 0. {
                return Err(FormatError::Dimension);
            }
            let format = AlgorithmFormat::packed::<u16>(&[rows, cols], configuration.input_schema)?;
            let carrier = match configuration.carrier_xy.as_slice() {
                [] => None,
                &[x, y] => Some((x, y)),
                _ => return Err(FormatError::Dimension)
            };
            let apertures = AperturePhotometry { shape: (rows, cols), predictions: configuration.predictions_xy, carrier,
                search: configuration.search_px, aperture: configuration.aperture_px, background: configuration.background_px,
                snr: configuration.min_snr, minor: configuration.min_minor_px, saturation: configuration.saturation };
            let plan = SatelliteOrdersPlan { apertures, interval: configuration.max_interval_ns};
            plan.validate()?;
            Ok((plan, SatelliteHistory { previous: None, image: vec![u16::default();format.elements()]}))
        }
        prepare_error = FormatError;
        process |plan, workspace| { plan.step(workspace, image, image_sample, orders, event) }
        process_error = ExposureError;
        reset |_plan, workspace| { workspace.previous = None; }
    }
}

/// Angular radii and independent single-order photometric calibrations.
#[derive(Clone, Debug)]
pub struct SatelliteGridPlan {
    radii: Vec<f64>,
    fractions: Vec<f64>,
    limit: f64,
    lod: f64,
}

impl SatelliteGridPlan {
    fn fit(&self, orders: &[f64], grid: &mut [f64]) {
        grid.fill(f64::NAN);
        for (i, (o, g)) in orders
            .chunks_exact(40)
            .zip(grid.chunks_exact_mut(9))
            .enumerate()
        {
            g[0] = 1.;
            if o.chunks_exact(10).any(|s| s[0] != 0.) {
                continue;
            }
            let mean = |k: usize| (o[k] + o[k + 10] + o[k + 20] + o[k + 30]) / 4.;
            let (x, y, flux) = (mean(1), mean(2), mean(3));
            let a = ((o[1] - o[21]) + (o[12] - o[32])) / 4.;
            let b = ((o[2] - o[22]) - (o[11] - o[31])) / 4.;
            let axis = a.hypot(b);
            let mut error = 0.;
            for (s, (dx, dy)) in o.chunks_exact(10).zip([(a, b), (-b, a), (-a, -b), (b, -a)]) {
                error += square(s[1] - x - dx) + square(s[2] - y - dy);
            }
            let rms = (error / 4.).sqrt();
            if !rms.is_finite() || !flux.is_finite() || flux <= 0. || axis == 0. {
                continue;
            }
            g[5] = rms;
            if rms > self.limit {
                g[0] = 2.;
                continue;
            }
            let scale = axis / self.radii[i];
            if !scale.is_finite()
                || scale <= 0.
                || (self.fractions[i] > 0. && !(flux / self.fractions[i]).is_finite())
                || !(self.lod / scale).is_finite()
            {
                continue;
            }
            g[0] = 0.;
            g[1] = x;
            g[2] = y;
            g[3] = scale;
            g[4] = b.atan2(a).to_degrees();
            g[6] = flux;
            if self.fractions[i] > 0. {
                g[7] = flux / self.fractions[i]
            }
            if self.lod > 0. {
                g[8] = self.lod / g[3]
            }
        }
    }
}

crate::filtergraph_algorithm! {
    /// Fit the translation and common complex scale of each ordered square.
    pub SatelliteGridF64 {
        label = "satellite-grid-f64";
        /// Square radii in λ/D, flux fractions, fit tolerance in pixels and angular scale in mas per λ/D.
        configuration SatelliteGridF64Configuration {
            radii_lod: Vec<f64> = GraphRebuild;
            spot_fractions: Vec<f64> = GraphRebuild;
            max_residual_px: f64 = GraphRebuild;
            lambda_over_d_mas: f64 = GraphRebuild;
        }
        plan = SatelliteGridPlan;
        workspace = NoWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            count = 40 * plan.radii.len();
            size = 9 * plan.radii.len();
        }
        // FGN negotiates output storage from the declared source input.
        inputs {
            orders: f64[count] = "orders", schema = crate::schemas::SATELLITE_ORDERS_V1,
                optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"];
        }
        outputs { grid: f64[size] = "grid", schema = crate::schemas::SATELLITE_GRID_V1, metadata_from = "orders"; }
        prepare |configuration| {
            let plan = SatelliteGridPlan { radii: configuration.radii_lod, fractions: configuration.spot_fractions,
                limit: configuration.max_residual_px, lod: configuration.lambda_over_d_mas};
            if plan.radii.is_empty() || plan.radii.len()!=plan.fractions.len() ||
                !plan.radii.iter().all(|x| x.is_finite() && *x>0.) ||
                !plan.fractions.iter().all(|x| (0.0..1.0).contains(x)) ||
                !plan.limit.is_finite() || plan.limit<=0. || !plan.lod.is_finite() || plan.lod<0. {
                return Err(FormatError::Dimension)
            }
            Ok((plan, NoWorkspace))
        }
        prepare_error = FormatError;
        process |plan, _workspace| { plan.fit(orders, grid); Ok(()) }
        process_error = FormatError;
        reset |_plan, _workspace| {}
    }
}

/// Two field quadratures, weak intensity term and independent rank-test data.
#[derive(Clone, Debug)]
pub struct SatelliteReferencePlan {
    families: usize,
    cosine: [f64; 8],
    sine: [f64; 8],
    intensity: [f64; 8],
    cc: f64,
    cs: f64,
    ss: f64,
    det: f64,
    contraction: f64,
    excursions: Vec<f64>,
    residuals: Vec<f64>,
    probability: f64,
}

fn inner(u: &[f64; 8], v: &[f64; 8]) -> f64 {
    (0..4)
        .map(|k| u[2 * k] * v[2 * k] + u[2 * k + 1] * v[2 * k + 1])
        .sum()
}
fn tail(v: &[f64], x: f64) -> f64 {
    (v.len() + 1 - v.partition_point(|a| *a < x)) as f64 / (v.len() + 1) as f64
}

impl SatelliteReferencePlan {
    fn prepare(c: SatelliteReferenceF64Configuration) -> Result<Self, FormatError> {
        let n = c.healthy_excursion.len();
        if c.families == 0
            || c.families > usize::MAX / 40
            || c.healthy_residual.len() != n
            || !(1. / (n + 1) as f64..1.).contains(&c.probability)
            || ![&c.healthy_excursion, &c.healthy_residual]
                .iter()
                .all(|v| v.is_sorted() && v.iter().all(|x| x.is_finite() && *x >= 0.))
        {
            return Err(FormatError::Dimension);
        }
        let probe = |x: Vec<f64>| <[f64; 8]>::try_from(x).map_err(|_| FormatError::Dimension);
        let cosine = probe(c.cosine)?;
        let sine = probe(c.sine)?;
        let intensity = probe(c.intensity)?;
        let (cc, cs, ss) = (
            inner(&cosine, &cosine),
            inner(&cosine, &sine),
            inner(&sine, &sine),
        );
        let det = cc * ss - cs * cs;
        if !det.is_finite() || det <= f64::EPSILON.sqrt() * cc * ss {
            return Err(FormatError::Dimension);
        }
        let contraction = 2. * inner(&intensity, &intensity).sqrt()
            / (2. * det / (cc + ss + (cc - ss).hypot(2. * cs))).sqrt();
        if !contraction.is_finite() || contraction >= 1. {
            return Err(FormatError::Dimension);
        }
        Ok(Self {
            families: c.families,
            cosine,
            sine,
            intensity,
            cc,
            cs,
            ss,
            det,
            contraction,
            excursions: c.healthy_excursion,
            residuals: c.healthy_residual,
            probability: c.probability,
        })
    }

    fn evaluate(&self, o: &[f64], g: &[f64], health: &mut [f64]) {
        health.fill(f64::NAN);
        health[0] = 0.;
        if g[0] != 0. || (0..4).any(|i| o[10 * i + 7] != 0.) {
            return;
        }
        let z: [f64; 8] = core::array::from_fn(|i| o[(i / 2) * 10 + 8 + i % 2]);
        let (mut a, mut b) = (0., 0.);
        for _ in 0..64 {
            let t = core::array::from_fn(|i| z[i] - (a * a + b * b) * self.intensity[i]);
            let x = inner(&self.cosine, &t);
            let y = inner(&self.sine, &t);
            let (pa, pb) = (a, b);
            a = (x * self.ss - y * self.cs) / self.det;
            b = (y * self.cc - x * self.cs) / self.det;
            if (a - pa).hypot(b - pb) >= 1e-10 {
                continue;
            }
            let mut gain = a.hypot(b);
            if gain <= f64::from(f32::EPSILON) {
                gain = 0.;
                a = 0.;
                b = 0.;
            }
            let phase = if gain == 0. { f64::NAN } else { b.atan2(a) };
            let r = core::array::from_fn(|i| {
                z[i] - (gain * gain * self.intensity[i] + a * self.cosine[i] + b * self.sine[i])
            });
            let residual = (inner(&r, &r) / self.cc).sqrt();
            let excursion = if gain == 0. {
                1.
            } else {
                (gain * phase.cos() - 1.).hypot(gain * phase.sin())
            };
            if !residual.is_finite() || !excursion.is_finite() {
                return;
            }
            let fp = tail(&self.excursions, excursion);
            let rp = tail(&self.residuals, residual);
            let status = if rp <= self.probability {
                3.
            } else if fp <= self.probability {
                2.
            } else {
                1.
            };
            health.copy_from_slice(&[
                status,
                gain,
                phase,
                residual,
                self.contraction,
                excursion,
                fp,
                rp,
            ]);
            return;
        }
    }
}

crate::filtergraph_algorithm! {
    /// Calibrated SCC reference-field gain, phase and empirical tail probabilities.
    pub SatelliteReferenceF64 {
        label = "satellite-reference-f64";
        /// Per-family carrier and intensity calibration, healthy bounds and probability threshold.
        configuration SatelliteReferenceF64Configuration {
            families: usize = GraphRebuild;
            cosine: Vec<f64> = GraphRebuild;
            sine: Vec<f64> = GraphRebuild;
            intensity: Vec<f64> = GraphRebuild;
            healthy_excursion: Vec<f64> = GraphRebuild;
            healthy_residual: Vec<f64> = GraphRebuild;
            probability: f64 = GraphRebuild;
        }
        plan = SatelliteReferencePlan;
        workspace = NoWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            count = 40 * plan.families;
            size = 9 * plan.families;
        }
        inputs {
            orders: f64[count] = "orders", schema = crate::schemas::SATELLITE_ORDERS_V1,
                optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"];
            grid: f64[size] = "grid", schema = crate::schemas::SATELLITE_GRID_V1,
                optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"];
        }
        outputs { health: f64[8] = "health", schema = crate::schemas::SATELLITE_REFERENCE_V1, metadata_from = "grid"; }
        prepare |configuration| {Ok((SatelliteReferencePlan::prepare(configuration)?, NoWorkspace)) }
        prepare_error = FormatError;
        process |plan, _workspace| { plan.evaluate(orders, grid, health); Ok(()) }
        process_error = FormatError;
        reset |_plan, _workspace| {}
    }
}
