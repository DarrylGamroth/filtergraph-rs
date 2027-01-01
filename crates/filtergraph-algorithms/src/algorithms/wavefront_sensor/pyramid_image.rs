//! Current-frame calibrated pyramid differential signals, distinct from previous-frame PWFS normalization.
//!
//! Pinned JFG orders q1 top-left, q2 bottom-left, q3 bottom-right, q4 top-right.
//! Support coordinates follow column-major order; packed signal rows contain X/Y.
use crate::AlgorithmPlan;
use alloc::{boxed::Box, string::String, sync::Arc, vec, vec::Vec};
use core::fmt;

// Match the JFG CPU and GPU normalization reduction order.
const NORMALIZATION_LANES: usize = 256;

/// Current-frame pyramid normalization policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PyramidImageNormalization {
    /// Mean selected four-pupil flux from the current frame.
    MeanValidFlux,
    /// Finite, strictly positive incidence calibration.
    IncidenceFlux,
}
impl PyramidImageNormalization {
    fn parse(policy: &str) -> Result<Self, PyramidImageError> {
        match policy {
            "mean-valid-flux" => Ok(Self::MeanValidFlux),
            "incidence-flux" => Ok(Self::IncidenceFlux),
            _ => Err(PyramidImageError::Configuration),
        }
    }
}
/// Invalid calibration/storage or rejected complete pyramid frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PyramidImageError {
    /// Geometry, support, normalization policy, or finite calibration is invalid.
    Configuration,
    /// A complete input or output has an incompatible extent.
    PortExtent,
    /// Scratch was prepared for another signal extent.
    WorkspaceExtent,
    /// A configured pupil contains a nonfinite pixel, including outside support.
    NonFiniteInput,
    /// Current normalization is not finite and strictly positive.
    InvalidNormalization,
    /// A calibrated differential component is nonfinite.
    NonFiniteOutput,
}
impl fmt::Display for PyramidImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Configuration => "pyramid calibration or geometry is invalid",
            Self::PortExtent => "pyramid port extent is invalid",
            Self::WorkspaceExtent => "pyramid workspace extent is invalid",
            Self::NonFiniteInput => "pyramid pupil contains a nonfinite pixel",
            Self::InvalidNormalization => "pyramid normalization divisor is invalid",
            Self::NonFiniteOutput => "pyramid differential signal is nonfinite",
        })
    }
}
impl core::error::Error for PyramidImageError {}

pub(crate) fn area(size: (usize, usize)) -> Option<usize> {
    if size.0 == 0 || size.1 == 0 {
        return None;
    }
    size.0
        .checked_mul(size.1)
        .filter(|&n| n <= u32::MAX as usize / 4)
}
pub(crate) fn column_major_to_row_major<T: Copy>(
    values: &[T],
    size: (usize, usize),
) -> Option<Vec<T>> {
    let n = area(size)?;
    if values.len() != n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for row in 0..size.0 {
        for col in 0..size.1 {
            out.push(values[row + col * size.0]);
        }
    }
    Some(out)
}
pub(crate) fn support(values: Option<Vec<bool>>, size: (usize, usize)) -> Option<Box<[bool]>> {
    let n = area(size)?;
    match values {
        Some(values) => Some(column_major_to_row_major(&values, size)?.into_boxed_slice()),
        None => Some(vec![true; n].into_boxed_slice()),
    }
}
pub(crate) fn selected_offsets(mask: &[bool], size: (usize, usize)) -> Vec<usize> {
    let mut selected = Vec::new();
    for col in 0..size.1 {
        for row in 0..size.0 {
            if mask[row * size.1 + col] {
                selected.push(row + col * size.0);
            }
        }
    }
    selected
}
pub(crate) fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

#[inline]
fn normalized_pupil_difference(a: f32, b: f32, c: f32, d: f32, divisor: f32) -> f32 {
    let raw = a - b + c - d;
    if raw.is_finite() {
        raw / divisor
    } else {
        // Match JFG's wider intermediate when finite pixels overflow FP32.
        ((a as f64 - b as f64 + c as f64 - d as f64) / divisor as f64) as f32
    }
}

/// Owned four-pupil calibration. Construction vectors retain JFG column-major meanings.
#[derive(Clone, Debug)]
pub struct PyramidImagePlan {
    image_size: (usize, usize),
    pupil_size: (usize, usize),
    origins: [[usize; 2]; 4],
    support: Arc<[bool]>,
    selected_offsets: Arc<[usize]>,
    image_offsets: Arc<[usize]>,
    reference_signal: Arc<[f32]>,
    optical_gain: Arc<[f32]>,
    normalization: PyramidImageNormalization,
    incidence_flux: f32,
}
impl PyramidImagePlan {
    /// Validate complete Float32 declaration calibration before frame allocation.
    pub fn new(c: PyramidImageF32Configuration) -> Result<Self, PyramidImageError> {
        use PyramidImageError::Configuration as E;
        area(c.image_size).ok_or(E)?;
        area(c.pupil_size).ok_or(E)?;
        let origins: [[usize; 2]; 4] = c.pupil_origins.try_into().map_err(|_| E)?;
        let mask = support(c.i4q_support, c.pupil_size).ok_or(E)?;
        let selected = selected_offsets(&mask, c.pupil_size);
        if selected.is_empty() || selected.len() > u32::MAX as usize / 8 {
            return Err(E);
        }
        let reference = match c.initial_reference_signal {
            Some(v) => column_major_to_row_major(&v, (selected.len(), 2)).ok_or(E)?,
            None => vec![0.0; 2 * selected.len()],
        };
        let gain = match c.initial_optical_gain {
            Some(v) => column_major_to_row_major(&v, (selected.len(), 2)).ok_or(E)?,
            None => vec![1.0; 2 * selected.len()],
        };
        let mut plan = Self {
            image_size: c.image_size,
            pupil_size: c.pupil_size,
            origins,
            support: mask.into(),
            selected_offsets: selected.into(),
            image_offsets: Arc::default(),
            reference_signal: reference.into(),
            optical_gain: gain.into(),
            normalization: PyramidImageNormalization::parse(&c.normalization_policy)?,
            incidence_flux: c.incidence_flux,
        };
        plan.validate()?;
        plan.refresh_image_offsets();
        Ok(plan)
    }
    fn validate(&self) -> Result<(), PyramidImageError> {
        use PyramidImageError::Configuration as E;
        if !finite(&self.reference_signal) || !finite(&self.optical_gain) {
            return Err(E);
        }
        if self.normalization == PyramidImageNormalization::IncidenceFlux
            && !(self.incidence_flux.is_finite() && self.incidence_flux > 0.0)
        {
            return Err(E);
        }
        for &[row, col] in &self.origins {
            if row
                .checked_add(self.pupil_size.0)
                .is_none_or(|v| v > self.image_size.0)
                || col
                    .checked_add(self.pupil_size.1)
                    .is_none_or(|v| v > self.image_size.1)
            {
                return Err(E);
            }
        }
        Ok(())
    }
    /// Detector image rows and columns.
    pub const fn image_size(&self) -> (usize, usize) {
        self.image_size
    }
    /// Pupil rows and columns.
    pub const fn pupil_size(&self) -> (usize, usize) {
        self.pupil_size
    }
    /// Zero-based origin pairs in q1, q2, q3, q4 order.
    pub const fn pupil_origins(&self) -> &[[usize; 2]; 4] {
        &self.origins
    }
    /// Selected pupil offsets in column-major coordinate order.
    pub fn selected_offsets(&self) -> &[usize] {
        &self.selected_offsets
    }
    /// Reference X/Y pairs in selected-coordinate order.
    pub fn reference_signal(&self) -> &[f32] {
        &self.reference_signal
    }
    /// Optical gain X/Y pairs in selected-coordinate order.
    pub fn optical_gain(&self) -> &[f32] {
        &self.optical_gain
    }
    /// The fixed incidence divisor, when selected instead of current mean valid flux.
    pub fn incidence_flux(&self) -> Option<f32> {
        match self.normalization {
            PyramidImageNormalization::MeanValidFlux => None,
            PyramidImageNormalization::IncidenceFlux => Some(self.incidence_flux),
        }
    }
    /// Selected coordinate count in column-major support order.
    pub fn selected_count(&self) -> usize {
        self.selected_offsets.len()
    }
    /// Prepare fixed signal staging and the reference's 256 reduction lanes.
    pub fn workspace(&self) -> PyramidImageWorkspace {
        PyramidImageWorkspace {
            component_major: false,
            staged_signal: vec![0.0; 2 * self.selected_count()].into_boxed_slice(),
            normalization_partials: Box::new([0.0; NORMALIZATION_LANES]),
        }
    }
    /// Replace zero-based origin pairs in logical row-major port order.
    pub fn with_origins(&self, values: &[u32]) -> Result<Self, PyramidImageError> {
        if values.len() != 8 {
            return Err(PyramidImageError::Configuration);
        }
        let mut plan = self.clone();
        for (origin, pair) in plan
            .origins
            .iter_mut()
            .zip(values.as_chunks::<2>().0.iter())
        {
            *origin = [pair[0] as usize, pair[1] as usize];
        }
        plan.validate()?;
        Ok(plan)
    }
    /// Replace a logical row-major pupil support without changing output count.
    pub fn with_support(&self, values: &[bool]) -> Result<Self, PyramidImageError> {
        if values.len() != self.support.len() {
            return Err(PyramidImageError::Configuration);
        }
        let selected = selected_offsets(values, self.pupil_size);
        if selected.len() != self.selected_count() {
            return Err(PyramidImageError::Configuration);
        }
        let mut plan = self.clone();
        plan.support = values.into();
        plan.selected_offsets = selected.into();
        plan.refresh_image_offsets();
        Ok(plan)
    }
    /// Replace logical selected-coordinate X/Y reference pairs.
    pub fn with_reference(&self, values: &[f32]) -> Result<Self, PyramidImageError> {
        self.with_owned_reference(values.into())
    }
    pub(super) fn with_owned_reference(
        &self,
        values: Arc<[f32]>,
    ) -> Result<Self, PyramidImageError> {
        if values.len() != self.reference_signal.len() || !finite(&values) {
            return Err(PyramidImageError::Configuration);
        }
        let mut plan = self.clone();
        plan.reference_signal = values;
        Ok(plan)
    }
    /// Replace logical selected-coordinate X/Y gains.
    pub fn with_gain(&self, values: &[f32]) -> Result<Self, PyramidImageError> {
        if values.len() != self.optical_gain.len() || !finite(values) {
            return Err(PyramidImageError::Configuration);
        }
        let mut plan = self.clone();
        plan.optical_gain = values.into();
        Ok(plan)
    }
    // Signal order is column-major within a pupil. The detector port
    // is row-major. Only support changes affect these relative offsets.
    fn refresh_image_offsets(&mut self) {
        let rows = self.pupil_size.0;
        self.image_offsets = self
            .selected_offsets
            .iter()
            .map(|&i| (i % rows) * self.image_size.1 + i / rows)
            .collect();
    }
    pub(crate) fn check(
        &self,
        signal_len: usize,
        divisor_len: usize,
        w: &PyramidImageWorkspace,
        image_len: usize,
    ) -> Result<(), PyramidImageError> {
        if image_len != self.image_size.0 * self.image_size.1
            || signal_len != 2 * self.selected_count()
            || divisor_len != 1
        {
            return Err(PyramidImageError::PortExtent);
        }
        if w.staged_signal.len() != signal_len {
            return Err(PyramidImageError::WorkspaceExtent);
        }
        Ok(())
    }
    pub(crate) fn process_with_minimum(
        &self,
        (signal, divisor): (&mut [f32], &mut [f32]),
        w: &mut PyramidImageWorkspace,
        image: &[f32],
        minimum: f32,
    ) -> Result<(), PyramidImageError> {
        self.check(signal.len(), divisor.len(), w, image.len())?;
        let mut finite_input = true;
        for &[r, c] in &self.origins {
            for row in r..r + self.pupil_size.0 {
                let start = row * self.image_size.1 + c;
                for &value in &image[start..start + self.pupil_size.1] {
                    finite_input &= value.is_finite();
                }
            }
        }
        if !finite_input {
            return Err(PyramidImageError::NonFiniteInput);
        }
        // Recompute the four bases once per frame so changed origins take
        // effect in both the normalization and signal passes.
        let [p, q, r, s] = self.origins.map(|[row, col]| row * self.image_size.1 + col);
        let pupil_values = |offset: usize| {
            [
                image[p + offset],
                image[q + offset],
                image[r + offset],
                image[s + offset],
            ]
        };
        let d = match self.normalization {
            PyramidImageNormalization::IncidenceFlux => self.incidence_flux,
            PyramidImageNormalization::MeanValidFlux => {
                w.normalization_partials.fill(0.0);
                // Preserve each reference reduction lane's selected-coordinate
                // order while traversing adjacent selected pixels together.
                for selected in self.image_offsets.chunks(NORMALIZATION_LANES) {
                    for (partial, &offset) in w.normalization_partials.iter_mut().zip(selected) {
                        let [a, b, c, d] = pupil_values(offset);
                        *partial += a + b + c + d;
                    }
                }
                let mut stride = NORMALIZATION_LANES / 2;
                while stride > 0 {
                    for lane in 0..stride {
                        w.normalization_partials[lane] += w.normalization_partials[lane + stride];
                    }
                    stride /= 2;
                }
                w.normalization_partials[0] / self.selected_count() as f32
            }
        };
        if !(d.is_finite() && d > minimum) {
            return Err(PyramidImageError::InvalidNormalization);
        }
        // The reference and gain always use public X/Y pairs. Only the
        // private destination may use the reconstructor's X-then-Y order.
        let (stride, y_base) = if w.component_major {
            (1, self.selected_count())
        } else {
            (2, 1)
        };
        let mut finite_signal = true;
        for (i, &offset) in self.image_offsets.iter().enumerate() {
            let [a, b, c, e] = pupil_values(offset);
            let x = self.optical_gain[2 * i]
                * (normalized_pupil_difference(a, b, e, c, d) - self.reference_signal[2 * i]);
            let y = self.optical_gain[2 * i + 1]
                * (normalized_pupil_difference(a, e, b, c, d) - self.reference_signal[2 * i + 1]);
            finite_signal &= x.is_finite() & y.is_finite();
            w.staged_signal[stride * i] = x;
            w.staged_signal[stride * i + y_base] = y;
        }
        if !finite_signal {
            return Err(PyramidImageError::NonFiniteOutput);
        }
        signal.copy_from_slice(&w.staged_signal);
        divisor[0] = d;
        Ok(())
    }
}
/// Disposable output staging and fixed normalization reduction lanes.
#[derive(Clone, Debug)]
pub struct PyramidImageWorkspace {
    component_major: bool,
    staged_signal: Box<[f32]>,
    normalization_partials: Box<[f32; NORMALIZATION_LANES]>,
}
impl PyramidImageWorkspace {
    pub(crate) fn select_component_order(&mut self, columns: usize) -> bool {
        if self.staged_signal.len() != columns {
            return false;
        }
        self.component_major = true;
        true
    }

    /// Stateless reset retains calibration and has no numerical effect.
    pub fn reset(&mut self) {}
}
impl AlgorithmPlan for PyramidImagePlan {
    type Input<'a> = &'a [f32];
    type Output<'a> = (&'a mut [f32], &'a mut [f32]);
    type Workspace = PyramidImageWorkspace;
    type Error = PyramidImageError;
    fn process<'i, 'o>(
        &self,
        output: Self::Output<'o>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'i>,
    ) -> Result<(), Self::Error> {
        self.process_with_minimum(output, workspace, input, 0.0)
    }
}
crate::filtergraph_algorithm! {
    /// Current-frame pyramid I4Q differential signal, with column-major support coordinates.
    ///
    /// See [`PyramidImageF32Configuration`] for preparation and coordinate conventions.
    pub PyramidImageF32 {
        label="pyramid-image-f32";
        /// Prepare [`PyramidImageF32`]. Keep the four pupil origins in calibration order. The
        /// I4Q support, reference and optical gain must describe the same differential
        /// signal.
        configuration PyramidImageF32Configuration {
            /// Dimensions of a complete input image in pixels.
            image_size:(usize,usize)=GraphRebuild;
            /// Pixel dimensions shared by the pupils.
            pupil_size:(usize,usize)=GraphRebuild;
            /// Pupil locations in calibration order.
            pupil_origins:Vec<[usize;2]>=GraphRebuild;
            /// Pupil locations contributing to the four-quadrant differential signal.
            i4q_support:Option<Vec<bool>>=Construction;
            /// Signal zero point in calibrated coordinate order.
            initial_reference_signal:Option<Vec<f32>>=Construction;
            /// Starting gain for the calibrated signal.
            initial_optical_gain:Option<Vec<f32>>=Construction;
            /// Rule for scaling the signal by illumination.
            normalization_policy:String=GraphRebuild;
            /// Incident flux used by the selected normalization policy.
            incidence_flux:f32=Construction;
        }
        plan=PyramidImagePlan;workspace=PyramidImageWorkspace;properties=none;
        dimensions|plan,_workspace|{image_rows=plan.image_size().0;image_columns=plan.image_size().1;pupil_rows=plan.pupil_size().0;pupil_columns=plan.pupil_size().1;selected=plan.selected_count();}
        inputs{image:f32[image_rows,image_columns]="image",schema=crate::schemas::CALIBRATED_PIXELS_V1;}
        outputs{signal:f32[selected,2]="signal",schema=crate::schemas::PYRAMID_I4Q_SIGNAL_V1,metadata_from="image";
            normalization_divisor:f32[1]="normalization-divisor",schema=crate::schemas::PYRAMID_NORMALIZATION_DIVISOR_V1,metadata_from="image";}
        parameters{
            pupil_origins:u32[4,2]="pupil-origins",schema=crate::schemas::REGION_ORIGINS_V1,replace|plan,values|{plan.with_origins(values)};
            i4q_support:bool[pupil_rows,pupil_columns]="i4q-support",schema=crate::schemas::PYRAMID_I4Q_SUPPORT_V1,replace|plan,values|{plan.with_support(values)};
            reference_signal:f32[selected,2]="reference-signal",schema=crate::schemas::PYRAMID_REFERENCE_SIGNAL_V1,replace|plan,values,storage|{plan.with_owned_reference(storage.copy(values))};
            optical_gain:f32[selected,2]="optical-gain",schema=crate::schemas::PYRAMID_OPTICAL_GAIN_V1,replace|plan,values|{plan.with_gain(values)};
        }
        parameter_error=PyramidImageError;
        prepare|configuration|{let plan=PyramidImagePlan::new(configuration)?;let workspace=plan.workspace();Ok((plan,workspace))}
        prepare_error=PyramidImageError;
        process|plan,workspace|{plan.process((signal,normalization_divisor),workspace,image)}
        process_error=PyramidImageError;
        reset|_plan,workspace|{workspace.reset();}
    }
}
