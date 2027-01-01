//! Four-window pyramid differences in the compact operator's column-major order.
use super::{PyramidPupilFluxError, PyramidPupilFluxPlan};
use crate::{NoWorkspace, PreparedGemvError};
use alloc::{string::String, vec, vec::Vec};

/// Shared raw detector geometry and a single replaceable calibration.
#[derive(Clone, Debug)]
pub struct PyramidWhiteningPlan {
    geometry: PyramidPupilFluxPlan,
    calibration: Vec<f32>,
}

impl PyramidWhiteningPlan {
    /// Geometry uses zero-based [row, column] origins.
    pub fn geometry(&self) -> &PyramidPupilFluxPlan {
        &self.geometry
    }
    /// Reference image, diagonal weights, cross weights and common scale.
    pub fn calibration(&self) -> &[f32] {
        &self.calibration
    }

    fn new(geometry: PyramidPupilFluxPlan) -> Result<Self, PyramidPupilFluxError> {
        let (height, width) = geometry.image_size();
        let (rows, cols) = geometry.pupil_size();
        let count = (rows * cols)
            .checked_mul(2)
            .and_then(|n| n.checked_add(height * width + 1))
            .filter(|&n| n <= (u32::MAX as usize).min(isize::MAX as usize) / 4)
            .ok_or(PyramidPupilFluxError::Geometry)?;
        Ok(Self {
            geometry,
            calibration: vec![0.; count],
        })
    }

    fn replace(&self, data: &[f32]) -> Result<Self, PreparedGemvError> {
        if data.len() != self.calibration.len() {
            return Err(PreparedGemvError::MatrixExtent);
        }
        if !data.iter().all(|x| x.is_finite()) {
            return Err(PreparedGemvError::NonFiniteMatrix);
        }
        Ok(Self {
            geometry: self.geometry.clone(),
            calibration: data.to_vec(),
        })
    }

    fn apply(&self, raw: &[u16], out: &mut [f32]) -> Result<(), PyramidPupilFluxError> {
        let (height, width) = self.geometry.image_size();
        let (rows, cols) = self.geometry.pupil_size();
        let n = rows * cols;
        if raw.len() != height * width || out.len() != 2 * n {
            return Err(PyramidPupilFluxError::PortExtent);
        }
        let data = self.calibration();
        let scale = data[data.len() - 1];
        let [a0, a1, a2, a3] = self
            .geometry
            .pupil_origins()
            .map(|[row, col]| row * width + col);
        let calibrated = |i: usize| (f32::from(raw[i]) - data[i]) * scale;
        for r in 0..rows {
            for c in 0..cols {
                let offset = r * width + c;
                let w = calibrated(a0 + offset);
                let x = calibrated(a1 + offset);
                let y = calibrated(a2 + offset);
                let z = calibrated(a3 + offset);
                let dx = w - y + x - z;
                let dy = w - x + y - z;
                let i = raw.len() + r * cols + c;
                let (a, b) = (data[i], data[i + n]);
                let j = c * rows + r;
                out[j] = a * dx + b * dy;
                out[j + n] = b * dx + a * dy;
            }
        }
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Subtract the reference in ADU, scale and difference four raw windows,
    /// then apply the symmetric two-axis calibration at each pupil coordinate.
    /// The output concatenates two column-major planes. Replacement is atomic.
    pub PyramidWhiteningU16F32 {
        label = "pyramid-whitening-u16-f32";
        /// Pack the row-major reference and weight planes followed by a common scale.
        configuration PyramidWhiteningU16F32Configuration {
            /// Raw image rows and columns.
            image_size: (usize, usize) = GraphRebuild;
            /// Rows and columns of each of the four windows.
            pupil_size: (usize, usize) = GraphRebuild;
            /// Four zero-based row and column pairs in pyramid order.
            pupil_origins: Vec<[usize; 2]> = GraphRebuild;
            /// Calibrated difference coordinates and units.
            output_schema: String = GraphRebuild;
            /// Fitted reference, weights and scale schema.
            calibration_schema: String = GraphRebuild;
        }
        plan = PyramidWhiteningPlan;
        workspace = NoWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            rows = plan.geometry.image_size().0;
            cols = plan.geometry.image_size().1;
            count = 2 * plan.geometry.pupil_size().0 * plan.geometry.pupil_size().1;
            words = plan.calibration.len();
        }
        inputs { raw: u16 [rows,cols] = "raw", schema = crate::schemas::RAW_DETECTOR_PIXELS_V1; }
        outputs { differences: f32 [count] = "differences", schema = configuration.output_schema.as_str(), metadata_from = "raw"; }
        parameters { whitening: f32 [words] = "whitening", schema = configuration.calibration_schema.as_str(), replace |plan, values| {plan.replace(values)}; }
        parameter_error = PreparedGemvError;
        prepare |configuration| {
            let geometry = PyramidPupilFluxPlan::new(configuration.image_size,configuration.pupil_size,configuration.pupil_origins)?;
            Ok((PyramidWhiteningPlan::new(geometry)?, NoWorkspace))
        }
        prepare_error = PyramidPupilFluxError;
        process |plan, _workspace| {plan.apply(raw, differences)}
        process_error = PyramidPupilFluxError;
    }
}
