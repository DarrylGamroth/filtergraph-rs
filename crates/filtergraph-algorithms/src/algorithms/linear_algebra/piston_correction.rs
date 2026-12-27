//! Calibrated target guard and differential-mode replacement.
use crate::{AlgorithmPlan, GemvError, PreparedGemvError as Prepare};
use alloc::{string::String, sync::Arc, vec, vec::Vec};
use num_traits::Float;

/// Private candidate vector and modal residual for one execution owner.
#[derive(Clone, Debug)]
pub struct PistonCorrectionWorkspace<T> {
    candidate: Vec<T>,
    delta: Vec<T>,
}

impl<T: Float> PistonCorrectionWorkspace<T> {
    fn new(n: usize, modes: usize) -> Self {
        Self {
            candidate: vec![T::zero(); n],
            delta: vec![T::zero(); modes],
        }
    }

    fn validate(
        &self,
        out: &[T],
        y: &[T],
        x: &[T],
        shape: (usize, usize, usize),
    ) -> Result<(), GemvError> {
        let (n, k, m) = shape;
        if y.len() != n || x.len() != k {
            return Err(GemvError::InputExtent);
        }
        if out.len() != n || self.candidate.len() != n || self.delta.len() != m {
            return Err(GemvError::OutputExtent);
        }
        if !y.iter().chain(x).all(|v| v.is_finite()) {
            return Err(GemvError::NonFiniteInput);
        }
        Ok(())
    }

    fn publish(&self, out: &mut [T]) -> Result<(), GemvError> {
        if !self.candidate.iter().all(|v| v.is_finite()) {
            return Err(GemvError::NonFiniteOutput);
        }
        out.copy_from_slice(&self.candidate);
        Ok(())
    }
}

/// Leave-one-out guard on adopted mirror plus proposed increment, in mirror units.
#[derive(Clone, Debug)]
pub struct NeighbourRegularizationPlan<T> {
    offsets: Arc<[usize]>,
    indices: Arc<[usize]>,
    data: Arc<[T]>,
}

impl<T: Float> NeighbourRegularizationPlan<T> {
    /// Concatenate normalized weights in zero-based gather order, then one bound per site.
    pub fn new(widths: &[usize], indices: &[usize], data: &[T]) -> Result<Self, Prepare> {
        if widths.is_empty() || widths.contains(&0) {
            return Err(Prepare::EmptyDimension);
        }
        let mut offsets = vec![0usize];
        for (i, &width) in widths.iter().enumerate() {
            let end = offsets[i]
                .checked_add(width)
                .ok_or(Prepare::ExtentOverflow)?;
            let row = indices.get(offsets[i]..end).ok_or(Prepare::MatrixExtent)?;
            if row.iter().any(|&j| j >= widths.len() || j == i) {
                return Err(Prepare::CoordinateMismatch);
            }
            offsets.push(end);
        }
        if offsets[widths.len()] != indices.len() {
            return Err(Prepare::MatrixExtent);
        }
        Self::bind(offsets.into(), indices.into(), data)
    }

    fn bind(offsets: Arc<[usize]>, indices: Arc<[usize]>, data: &[T]) -> Result<Self, Prepare> {
        if data.len()
            != indices
                .len()
                .checked_add(offsets.len() - 1)
                .ok_or(Prepare::ExtentOverflow)?
        {
            return Err(Prepare::MatrixExtent);
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(Prepare::NonFiniteMatrix);
        }
        if data.iter().any(|&v| v < T::zero()) {
            return Err(Prepare::InvalidCoefficientStorage);
        }
        let tolerance = T::epsilon() * T::from(16).unwrap();
        for window in offsets.windows(2) {
            let sum = data[window[0]..window[1]]
                .iter()
                .fold(T::zero(), |s, &v| s + v);
            if (sum - T::one()).abs() > tolerance {
                return Err(Prepare::InvalidCoefficientStorage);
            }
        }
        Ok(Self {
            offsets,
            indices,
            data: data.into(),
        })
    }

    /// Validate a complete replacement without modifying the active plan.
    pub fn with_calibration(&self, data: &[T]) -> Result<Self, Prepare> {
        Self::bind(self.offsets.clone(), self.indices.clone(), data)
    }

    /// Zero-based row starts including the terminal offset, then gather indices.
    pub fn layout(&self) -> (&[usize], &[usize]) {
        (&self.offsets, &self.indices)
    }

    /// Ordered weights and per-actuator limits.
    pub fn coefficients(&self) -> (&[T], &[T]) {
        self.data.split_at(self.indices.len())
    }

    /// Allocate once at preparation.
    pub fn workspace(&self) -> PistonCorrectionWorkspace<T> {
        PistonCorrectionWorkspace::new(self.offsets.len() - 1, 0)
    }
}

impl<T: Float> AlgorithmPlan for NeighbourRegularizationPlan<T> {
    type Input<'a>
        = (&'a [T], &'a [T])
    where
        T: 'a;
    type Output<'a>
        = &'a mut [T]
    where
        T: 'a;
    type Workspace = PistonCorrectionWorkspace<T>;
    type Error = GemvError;
    fn process<'i, 'o>(
        &self,
        output: Self::Output<'o>,
        w: &mut Self::Workspace,
        (y, u): Self::Input<'i>,
    ) -> Result<(), Self::Error> {
        let (weights, limits) = self.coefficients();
        let n = limits.len();
        w.validate(output, y, u, (n, n, 0))?;
        for i in 0..n {
            let row = self.offsets[i]..self.offsets[i + 1];
            let mut mean = T::zero();
            for j in row {
                let k = self.indices[j];
                mean = weights[j].mul_add(u[k] + y[k], mean);
            }
            let d = (u[i] + y[i]) - mean;
            w.candidate[i] = y[i] - (d - d.max(-limits[i]).min(limits[i]));
        }
        w.publish(output)
    }
}

/// Calibrated differential-mode replacement y + U(E x − L y). The fitter supplies L U ≈ I.
#[derive(Clone, Debug)]
pub struct DifferentialPistonPlan<T> {
    shape: (usize, usize, usize),
    data: Arc<[T]>,
}

impl<T: Float> DifferentialPistonPlan<T> {
    /// Pack column-major E (m × k), L (m × n) and U (n × m) in that order.
    pub fn new(n: usize, k: usize, m: usize, data: &[T]) -> Result<Self, Prepare> {
        if m == 0 || n == 0 || k == 0 {
            return Err(Prepare::EmptyDimension);
        }
        let words = n
            .checked_mul(2)
            .and_then(|a| a.checked_add(k))
            .and_then(|a| a.checked_mul(m))
            .ok_or(Prepare::ExtentOverflow)?;
        if m > n || words != data.len() {
            return Err(Prepare::MatrixExtent);
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(Prepare::NonFiniteMatrix);
        }
        Ok(Self {
            shape: (n, k, m),
            data: data.into(),
        })
    }

    /// Actuator, measurement and differential-mode counts.
    pub fn shape(&self) -> (usize, usize, usize) {
        self.shape
    }

    /// Column-major estimator, readout and lift.
    pub fn coefficients(&self) -> (&[T], &[T], &[T]) {
        let (n, k, m) = self.shape;
        let (e, tail) = self.data.split_at(m * k);
        let (l, u) = tail.split_at(m * n);
        (e, l, u)
    }

    /// Validate and replace all three matrices together.
    pub fn with_calibration(&self, data: &[T]) -> Result<Self, Prepare> {
        let (n, k, m) = self.shape;
        Self::new(n, k, m, data)
    }

    /// Allocate once at preparation.
    pub fn workspace(&self) -> PistonCorrectionWorkspace<T> {
        PistonCorrectionWorkspace::new(self.shape.0, self.shape.2)
    }
}

impl<T: Float> AlgorithmPlan for DifferentialPistonPlan<T> {
    type Input<'a>
        = (&'a [T], &'a [T])
    where
        T: 'a;
    type Output<'a>
        = &'a mut [T]
    where
        T: 'a;
    type Workspace = PistonCorrectionWorkspace<T>;
    type Error = GemvError;
    fn process<'i, 'o>(
        &self,
        output: Self::Output<'o>,
        w: &mut Self::Workspace,
        (y, x): Self::Input<'i>,
    ) -> Result<(), Self::Error> {
        w.validate(output, y, x, self.shape)?;
        let (e, l, u) = self.coefficients();
        let (n, _, m) = self.shape;
        for (i, delta) in w.delta.iter_mut().enumerate() {
            let dot = |a: &[T], v: &[T]| {
                a.chunks_exact(m)
                    .zip(v)
                    .fold(T::zero(), |sum, (col, &b)| col[i].mul_add(b, sum))
            };
            *delta = dot(e, x) - dot(l, y);
        }
        w.candidate.copy_from_slice(y);
        for (column, &v) in u.chunks_exact(n).zip(&w.delta) {
            for (dst, &a) in w.candidate.iter_mut().zip(column) {
                *dst = a.mul_add(v, *dst);
            }
        }
        w.publish(output)
    }
}

crate::filtergraph_algorithm! {
    /// Limit a proposed mirror target using calibrated strong neighbours, returning an increment.
    pub NeighbourRegularizationF32 {
        label = "neighbour-regularization-f32";
        /// One gather width per actuator. Pack weights followed by deviation limits.
        configuration NeighbourRegularizationF32Configuration {
            /// Number of neighbours per output.
            widths: Vec<usize> = GraphRebuild;
            /// Zero-based source sites in gather order.
            indices: Vec<usize> = GraphRebuild;
            /// Input and output correction coordinates.
            increment_schema: String = GraphRebuild;
            /// Realized command at measurement time.
            adopted_schema: String = GraphRebuild;
            /// Bank and limit layout.
            calibration_schema: String = GraphRebuild;
            /// Complete initial bank and limits.
            initial_calibration: Vec<f32> = Construction;
        }
        plan = NeighbourRegularizationPlan<f32>;
        workspace = PistonCorrectionWorkspace<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            rows = plan.offsets.len()-1;
            words = plan.data.len();
        }
        inputs {
            increment: f32 [rows] = "increment", schema = configuration.increment_schema.as_str();
            adopted: f32 [rows] = "adopted", schema = configuration.adopted_schema.as_str();
        }
        outputs {
            output: f32 [rows] = "output", schema = configuration.increment_schema.as_str(), metadata_from = "increment";
        }
        parameters {
            calibration: f32 [words] = "calibration", schema = configuration.calibration_schema.as_str(),
                replace |plan, values| { plan.with_calibration(values) };
        }
        parameter_error = Prepare;
        prepare |configuration| {
            let plan = NeighbourRegularizationPlan::new(&configuration.widths, &configuration.indices, &configuration.initial_calibration)?;
            let workspace = plan.workspace();
            Ok((plan,workspace))
        }
        prepare_error = Prepare;
        process |plan, workspace| { plan.process(output, workspace, (increment,adopted)) }
        process_error = GemvError;
        sample_rejection |error| { matches!(error, GemvError::NonFiniteInput) }
    }
}

crate::filtergraph_algorithm! {
    /// Replace the measured differential components of a mirror increment.
    pub DifferentialPistonF32 {
        label = "differential-piston-f32";
        /// Pack column-major estimator, readout and lift consecutively as one calibration.
        configuration DifferentialPistonF32Configuration {
            /// Increment length.
            actuators: usize = GraphRebuild;
            /// Sensor vector length.
            measurements: usize = GraphRebuild;
            /// Differential coordinates.
            modes: usize = GraphRebuild;
            /// Input and output correction coordinates.
            increment_schema: String = GraphRebuild;
            /// Ordered sensor coordinates.
            measurement_schema: String = GraphRebuild;
            /// Estimator, readout and lift layout.
            calibration_schema: String = GraphRebuild;
            /// Three matrices replaced as a unit.
            initial_calibration: Vec<f32> = Construction;
        }
        plan = DifferentialPistonPlan<f32>;
        workspace = PistonCorrectionWorkspace<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            rows = plan.shape.0;
            columns = plan.shape.1;
            words = plan.data.len();
        }
        inputs {
            increment: f32 [rows] = "increment", schema = configuration.increment_schema.as_str();
            measurements: f32 [columns] = "measurements", schema = configuration.measurement_schema.as_str();
        }
        outputs {
            output: f32 [rows] = "output", schema = configuration.increment_schema.as_str(), metadata_from = "increment";
        }
        parameters {
            calibration: f32 [words] = "calibration", schema = configuration.calibration_schema.as_str(),
                replace |plan, values| { plan.with_calibration(values) };
        }
        parameter_error = Prepare;
        prepare |configuration| {
            let plan = DifferentialPistonPlan::new(configuration.actuators, configuration.measurements, configuration.modes, &configuration.initial_calibration)?;
            let workspace = plan.workspace();
            Ok((plan,workspace))
        }
        prepare_error = Prepare;
        process |plan, workspace| { plan.process(output, workspace, (increment,measurements)) }
        process_error = GemvError;
        sample_rejection |error| { matches!(error, GemvError::NonFiniteInput) }
    }
}

fn tracking_sum(v: &mut [f32]) -> f32 {
    fn reduce(warp: &mut [f32]) -> f32 {
        for d in [16, 8, 4, 2, 1] {
            for i in 0..d {
                warp[i] += warp[i + d];
            }
        }
        warp[0]
    }
    for i in 0..8 {
        v[i] = reduce(&mut v[32 * i..32 * i + 32]);
    }
    v[8..32].fill(0.);
    reduce(&mut v[..32])
}

impl DifferentialPistonPlan<f32> {
    /// Project measurements, increment and adopted demand into three contiguous
    /// sets of modes. The tracking tree has two 256-way reduction levels, with
    /// separately rounded products. Supply 512 + 3*m workspace entries.
    /// Errors preserve the previously published output.
    pub fn tracking_projections(
        &self,
        out: &mut [f32],
        work: &mut [f32],
        x: &[f32],
        y: &[f32],
        u: &[f32],
    ) -> Result<(), GemvError> {
        let (n, k, m) = self.shape();
        if n.max(k) > 65536 || x.len() != k || y.len() != n || u.len() != n {
            return Err(GemvError::InputExtent);
        }
        if out.len() != 3 * m || work.len() != 512 + 3 * m {
            return Err(GemvError::OutputExtent);
        }
        if !x.iter().chain(y).chain(u).all(|v| v.is_finite()) {
            return Err(GemvError::NonFiniteInput);
        }
        let (e, l, _) = self.coefficients();
        let (terms, rest) = work.split_at_mut(256);
        let (parts, candidate) = rest.split_at_mut(256);
        for (dest, (a, v)) in candidate.chunks_exact_mut(m).zip([(e, x), (l, y), (l, u)]) {
            for (mode, value) in dest.iter_mut().enumerate() {
                parts.fill(0.);
                for (block, chunk) in v.chunks(256).enumerate() {
                    terms.fill(0.);
                    for (i, &sample) in chunk.iter().enumerate() {
                        terms[i] = a[(block * 256 + i) * m + mode] * sample;
                    }
                    parts[block] = tracking_sum(terms);
                }
                *value = tracking_sum(parts);
                if !value.is_finite() {
                    return Err(GemvError::NonFiniteOutput);
                }
            }
        }
        out.copy_from_slice(candidate);
        Ok(())
    }
}

#[cfg(test)]
mod tracking_tests {
    use super::*;

    #[test]
    fn cancellation_and_failure_atomicity() {
        let plan = DifferentialPistonPlan::new(2, 3, 1, &[1., 1., 1., 1., 0., 1., 0.]).unwrap();
        let mut output = [0.; 3];
        let mut work = [0.; 515];
        let y = [2., 3.];
        let u = [-5., 4.];
        plan.tracking_projections(&mut output, &mut work, &[16777216., 1., -16777216.], &y, &u)
            .unwrap();
        assert_eq!(output, [1., 2., -5.]);
        for (x, error) in [
            (&[0., 0.][..], GemvError::InputExtent),
            (&[f32::NAN, 0., 0.], GemvError::NonFiniteInput),
            (&[f32::MAX; 3], GemvError::NonFiniteOutput),
        ] {
            assert_eq!(
                plan.tracking_projections(&mut output, &mut work, x, &y, &u),
                Err(error)
            );
            assert_eq!(output, [1., 2., -5.]);
        }
    }
}
