//! Least-squares similarity from ordered reference positions to detector centroids.
use crate::{FormatError, NoWorkspace};
use alloc::vec::Vec;
#[allow(unused_imports)]
use num_traits::Float as _;

/// Centered calibration in lambda/D and the optional physical scale factors.
#[derive(Clone, Debug)]
pub struct FocalPlaneRegistrationPlan {
    offsets: Vec<(f64, f64)>,
    origin: (f64, f64),
    power: f64,
    limit: f64,
    fraction: f64,
    lod: f64,
}

impl FocalPlaneRegistrationPlan {
    fn new(c: FocalPlaneRegistrationF64Configuration) -> Result<Self, FormatError> {
        let xy = c.reference_xy_lod;
        if xy.len() < 4
            || !xy.len().is_multiple_of(2)
            || !xy.iter().all(|x| x.is_finite())
            || !(0.0..1.0).contains(&c.spot_fraction)
            || !c.max_residual_px.is_finite()
            || c.max_residual_px <= 0.
            || !c.lambda_over_d_mas.is_finite()
            || c.lambda_over_d_mas < 0.
        {
            return Err(FormatError::Dimension);
        }
        let mut offsets = Vec::with_capacity(xy.len() / 2);
        let (mut x, mut y) = (0., 0.);
        for p in xy.chunks_exact(2) {
            if offsets.contains(&(p[0], p[1])) {
                return Err(FormatError::Dimension);
            }
            offsets.push((p[0], p[1]));
            x += p[0];
            y += p[1];
        }
        let n = offsets.len() as f64;
        let origin = (x / n, y / n);
        let mut power = 0.;
        for (u, v) in &mut offsets {
            *u -= origin.0;
            *v -= origin.1;
            power += *u * *u + *v * *v;
        }
        if !power.is_finite() || power <= 0. {
            return Err(FormatError::Dimension);
        }
        Ok(Self {
            offsets,
            origin,
            power,
            limit: c.max_residual_px,
            fraction: c.spot_fraction,
            lod: c.lambda_over_d_mas,
        })
    }

    fn fit(&self, apertures: &[f64], out: &mut [f64]) {
        out.fill(f64::NAN);
        out[0] = 1.;
        let n = self.offsets.len() as f64;
        let (mut x, mut y, mut flux) = (0., 0., 0.);
        for p in apertures.chunks_exact(7) {
            if p[0] != 0. || p[3] <= 0. {
                return;
            }
            x += p[1];
            y += p[2];
            flux += p[3];
        }
        x /= n;
        y /= n;
        flux /= n;
        let (mut a, mut b) = (0., 0.);
        for (&(u, v), p) in self.offsets.iter().zip(apertures.chunks_exact(7)) {
            a += u * (p[1] - x) + v * (p[2] - y);
            b += u * (p[2] - y) - v * (p[1] - x);
        }
        a /= self.power;
        b /= self.power;
        let scale = a.hypot(b);
        let cx = x - (a * self.origin.0 - b * self.origin.1);
        let cy = y - (a * self.origin.1 + b * self.origin.0);
        let mut error = 0.;
        for (&(u, v), p) in self.offsets.iter().zip(apertures.chunks_exact(7)) {
            let dx = (p[1] - x) - (a * u - b * v);
            let dy = (p[2] - y) - (a * v + b * u);
            error += dx * dx + dy * dy;
        }
        let rms = (error / n).sqrt();
        if ![cx, cy, scale, flux, rms, self.lod / scale]
            .iter()
            .all(|x| x.is_finite())
            || scale <= 0.
            || (self.fraction > 0. && !(flux / self.fraction).is_finite())
        {
            return;
        }
        out[5] = rms;
        if rms > self.limit {
            out[0] = 2.;
            return;
        }
        out[..5].copy_from_slice(&[0., cx, cy, scale, b.atan2(a).to_degrees()]);
        out[6] = flux;
        if self.fraction > 0. {
            out[7] = flux / self.fraction;
        }
        if self.lod > 0. {
            out[8] = self.lod / scale;
        }
    }
}

crate::filtergraph_algorithm! {
    /// Orientation-preserving similarity fit for a calibrated reference pattern.
    pub FocalPlaneRegistrationF64 {
        label = "focal-plane-registration-f64";
        /// Reference coordinates in λ/D, fit tolerance in pixels and angular scale in mas per λ/D.
        configuration FocalPlaneRegistrationF64Configuration {
            reference_xy_lod: Vec<f64> = GraphRebuild;
            max_residual_px: f64 = GraphRebuild;
            spot_fraction: f64 = GraphRebuild;
            lambda_over_d_mas: f64 = GraphRebuild;
        }
        plan = FocalPlaneRegistrationPlan;
        workspace = NoWorkspace;
        properties = none;
        dimensions |plan, _workspace| { count = 7 * plan.offsets.len(); }
        inputs {
            apertures: f64[count] = "apertures", schema = crate::schemas::APERTURE_PHOTOMETRY_V1,
                optional_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs {
            registration: f64[9] = "registration", schema = crate::schemas::FOCAL_PLANE_REGISTRATION_V1, metadata_from = "apertures";
        }
        prepare |configuration| { Ok((FocalPlaneRegistrationPlan::new(configuration)?, NoWorkspace)) }
        prepare_error = FormatError;
        process |plan, _workspace| { plan.fit(apertures, registration); Ok(()) }
        process_error = FormatError;
        reset |_plan, _workspace| {}
    }
}
