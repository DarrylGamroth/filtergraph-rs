//! Compact reconstruction from externally fitted separable and residual terms.
use super::matrix_vector::{validate_result, validate_vectors};
use crate::{GemvError, PreparedGemvError as Prepare};
use alloc::{string::String, sync::Arc, vec, vec::Vec};
use half::f16;
use num_traits::Float;

mod progressive;
pub use progressive::{CompactBlockError, CompactReadout, ProgressiveCompact};

/// Geometry of a compact projection. Each channel and the output grid are square.
#[derive(Debug, Clone, Copy)]
pub struct CompactShape {
    /// Number of independent input planes.
    pub channels: usize,
    /// Side of one input plane.
    pub side: usize,
    /// Side of the output grid before selection.
    pub grid: usize,
    /// Number of separable pairs per channel.
    pub rank: usize,
    /// Number of sparse residuals per selected row.
    pub sparse: usize,
    /// Number of residual directions, including protected directions.
    pub modes: usize,
    /// Number of selected rows.
    pub outputs: usize,
}

impl CompactShape {
    /// Base calibration length in FP32 words, excluding optional shared filters.
    pub fn words(self) -> Result<usize, Prepare> {
        let Self {
            channels: c,
            side: s,
            grid: p,
            rank: r,
            sparse: k,
            modes: m,
            outputs: n,
        } = self;
        if [c, s, p, r, k, m, n].contains(&0) {
            return Err(Prepare::EmptyDimension);
        }
        let product = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or(Prepare::ExtentOverflow)
        };
        let inputs = product(&[c, s, s])?;
        // Every offset is exactly representable in the FP32 parameter port.
        if inputs > 65536 || product(&[p, p])? > 1 << 24 {
            return Err(Prepare::MatrixExtent);
        }
        let words = [
            product(&[2, c, r, p, s])?,
            product(&[2, n, k])?,
            product(&[n, m])?,
            product(&[m, inputs])?,
            n,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or(Prepare::ExtentOverflow)?;
        if words > (u32::MAX as usize).min(isize::MAX as usize) / size_of::<f32>() {
            return Err(Prepare::ExtentOverflow);
        }
        Ok(words)
    }
}

/// Validated coefficient slices in row-major order, ready for device upload.
pub struct CompactCoefficients {
    /// Horizontal factors [channel, rank, grid, side].
    pub horizontal: Vec<f32>,
    /// Vertical factors [grid, channel, side, rank].
    pub vertical: Vec<f32>,
    /// Sparse residual weights [output, sparse].
    pub weights: Vec<f32>,
    /// Zero-based full-plane offsets [output, sparse].
    pub indices: Vec<u16>,
    /// Residual output map [output, modes].
    pub left: Vec<f32>,
    /// Residual input map [modes, input].
    pub right: Vec<f32>,
    /// Selected zero-based flat grid coordinates.
    pub rows: Vec<u32>,
}

/// Immutable compact operator. Parameter replacement validates the complete fit.
#[derive(Clone)]
pub struct CompactPlan {
    shape: CompactShape,
    coefficients: Arc<CompactCoefficients>,
    protected: usize,
    transposed: Arc<[f32]>,
    stencil: Option<Arc<Stencil>>,
}

/// Private, reusable intermediate matrices and staged output.
pub struct CompactWorkspace {
    rounded: Vec<f32>,
    mid: Vec<f32>,
    grid: Vec<f32>,
    low: Vec<f32>,
    result: Vec<f32>,
    #[cfg(all(feature = "blas", target_arch = "x86_64"))]
    vector: Option<filtergraph_blas::f32_lanes::Avx512Rows>,
}

#[derive(Debug)]
struct Stencil {
    bank: Vec<f32>,
    bases: Vec<u32>,
    groups: Vec<u32>,
}

impl CompactPlan {
    // Reserve the parameter extent at graph construction, even before an external
    // calibration arrives. The unloaded protected basis [I; 0] gives a zero map.
    fn configured(
        shape: CompactShape,
        groups: usize,
        protected: usize,
        initial: Option<Vec<f32>>,
    ) -> Result<Self, Prepare> {
        let base = shape.words()?;
        let n = shape.outputs;
        if protected > 32
            || protected >= shape.modes
            || protected > n
            || (protected != 0 && groups == 0)
            || (groups != 0 && (shape.channels != 2 || shape.side < 16 || shape.sparse != 64))
        {
            return Err(Prepare::MatrixExtent);
        }
        let words = if groups == 0 {
            base
        } else {
            groups
                .checked_mul(512)
                .and_then(|v| v.checked_add(base + 2 * n + 2 * usize::from(protected != 0)))
                .filter(|&v| v <= (u32::MAX as usize).min(isize::MAX as usize) / size_of::<f32>())
                .ok_or(Prepare::ExtentOverflow)?
        };
        let data = if let Some(values) = initial {
            if groups != 0 && values.len() != words {
                return Err(Prepare::MatrixExtent);
            }
            values
        } else {
            let mut values = vec![0.; words];
            if protected != 0 {
                let first = 2 * shape.channels * shape.rank * shape.grid * shape.side
                    + 2 * n * shape.sparse;
                for j in 0..protected {
                    values[first + j * shape.modes + j] = 1.;
                }
                values[words - 2] = -1.;
                values[words - 1] = protected as f32;
            }
            values
        };
        let plan = Self::new(shape, &data)?;
        if plan.protected != protected {
            return Err(Prepare::MatrixExtent);
        }
        Ok(plan)
    }

    /// Validate and unpack one calibration. Offsets must be finite exact integers.
    /// With two planes and 64 exceptions, optionally append row-major
    /// filters [groups,2,16,16], then N origins and N filter IDs (zero-based).
    /// A final [-1, P] selects binary16 separable operands with P protected
    /// columns of the left factor and P dense target rows of the right factor.
    /// The remaining modes are ordinary residuals. The fit supplies Q and H.
    pub fn new(shape: CompactShape, data: &[f32]) -> Result<Self, Prepare> {
        let words = shape.words()?;
        if data.len() < words || data.len() > u32::MAX as usize / 4 {
            return Err(Prepare::MatrixExtent);
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(Prepare::NonFiniteMatrix);
        }
        let CompactShape {
            channels: c,
            side: s,
            grid: p,
            rank: r,
            sparse: k,
            modes: m,
            outputs: n,
        } = shape;
        let (data, suffix) = data.split_at(words);
        let mut protected = 0;
        let suffix = if suffix.len() > 2 * n && (suffix.len() - 2 * n) % 512 == 2 {
            let (st, tag) = suffix.split_at(suffix.len() - 2);
            protected = tag[1] as usize;
            if st.len() <= 2 * n
                || tag[0] != -1.0
                || tag[1] != protected as f32
                || !(1..=32).contains(&protected)
                || protected >= m
                || protected > n
            {
                return Err(Prepare::MatrixExtent);
            }
            st
        } else {
            suffix
        };
        let stencil = if suffix.is_empty() {
            None
        } else {
            if c != 2
                || s < 16
                || k != 64
                || suffix.len() <= 2 * n
                || !(suffix.len() - 2 * n).is_multiple_of(512)
            {
                return Err(Prepare::MatrixExtent);
            }
            let (bank, maps) = suffix.split_at(suffix.len() - 2 * n);
            let (bases, groups) = maps.split_at(n);
            if bases.iter().any(|&v| {
                let i = v as usize;
                i as f32 != v || i / s > s - 16 || i % s > s - 16
            }) || groups
                .iter()
                .any(|&v| v as usize as f32 != v || v as usize >= bank.len() / 512)
            {
                return Err(Prepare::MatrixExtent);
            }
            Some(Arc::new(Stencil {
                bank: bank.to_vec(),
                bases: bases.iter().map(|&v| v as u32).collect(),
                groups: groups.iter().map(|&v| v as u32).collect(),
            }))
        };
        let (horizontal, data) = data.split_at(c * r * p * s);
        let (vertical, data) = data.split_at(c * r * p * s);
        let (weights, data) = data.split_at(n * k);
        let (indices, data) = data.split_at(n * k);
        let (left, data) = data.split_at(n * m);
        let (right, rows) = data.split_at(m * c * s * s);
        let valid = |x: f32, bound: usize| (x as usize) < bound && (x as usize) as f32 == x;
        if !indices.iter().all(|&x| valid(x, c * s * s)) || !rows.iter().all(|&x| valid(x, p * p)) {
            return Err(Prepare::MatrixExtent);
        }
        if protected > 0
            && horizontal
                .iter()
                .chain(vertical)
                .any(|&v| f16::from_f32(v).to_f32() != v)
        {
            return Err(Prepare::MatrixExtent);
        }
        // Projection requires an orthonormal Q. Check once in double precision
        // including on replacement, before any controller uses the calibration.
        let mut gram_error = 0_f64;
        for a in 0..protected {
            for b in 0..=a {
                let dot: f64 = left
                    .chunks_exact(m)
                    .map(|row| f64::from(row[a]) * f64::from(row[b]))
                    .sum();
                let err = dot - if a == b { 1.0 } else { 0.0 };
                gram_error += if a == b { err * err } else { 2.0 * err * err };
            }
        }
        if gram_error > 1e-12 {
            return Err(Prepare::MatrixExtent);
        }
        let mut transposed = vec![0.; horizontal.len()];
        let width = r * p;
        for (src, dst) in horizontal
            .chunks_exact(width * s)
            .zip(transposed.chunks_exact_mut(width * s))
        {
            for (i, &x) in src.iter().enumerate() {
                dst[i % s * width + i / s] = x;
            }
        }
        Ok(Self {
            shape,
            protected,
            transposed: transposed.into(),
            stencil,
            coefficients: Arc::new(CompactCoefficients {
                horizontal: horizontal.to_vec(),
                vertical: vertical.to_vec(),
                weights: weights.to_vec(),
                indices: indices.iter().map(|&x| x as u16).collect(),
                left: left.to_vec(),
                right: right.to_vec(),
                rows: rows.iter().map(|&x| x as u32).collect(),
            }),
        })
    }
    /// Optional shared 2×16×16 filters, zero-based plane origins and filter IDs.
    pub fn stencil(&self) -> Option<(&[f32], &[u32], &[u32])> {
        self.stencil.as_ref().map(|st| {
            (
                st.bank.as_slice(),
                st.bases.as_slice(),
                st.groups.as_slice(),
            )
        })
    }

    /// Parameter length including the optional stencil suffix.
    pub fn packed_words(&self) -> usize {
        self.shape.words().expect("validated shape")
            + self
                .stencil
                .as_ref()
                .map_or(0, |st| st.bank.len() + 2 * self.shape.outputs)
            + 2 * usize::from(self.protected > 0)
    }

    /// Number of leading Q and H modes. Zero selects ordinary FP32 operation.
    pub fn protected_modes(&self) -> usize {
        self.protected
    }

    /// Binary16 bit patterns for the horizontal and vertical factors, if enabled.
    pub fn half_factors(&self) -> Option<(Vec<u16>, Vec<u16>)> {
        let pack = |values: &[f32]| values.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        (self.protected != 0).then(|| {
            (
                pack(&self.coefficients.horizontal),
                pack(&self.coefficients.vertical),
            )
        })
    }

    /// Prepared dimensions.
    pub fn shape(&self) -> CompactShape {
        self.shape
    }
    /// Borrow the fit without copying.
    pub fn coefficients(&self) -> &CompactCoefficients {
        &self.coefficients
    }
    fn sparse_lanes(&self, x: &[f32], i: usize) -> [f32; 32] {
        let k = self.shape.sparse;
        let f = self.coefficients();
        let mut lanes = [0f32; 32];
        if let Some(st) = &self.stencil {
            let base = st.bases[i] as usize;
            let group = st.groups[i] as usize * 512;
            let side = self.shape.side;
            for j in 0..512 {
                let column = base + j / 256 * side * side + j / 16 % 16 * side + j % 16;
                lanes[j % 32] = Float::mul_add(st.bank[group + j], x[column], lanes[j % 32]);
            }
        }
        for j in 0..k {
            let t = i * k + j;
            lanes[j % 32] = Float::mul_add(f.weights[t], x[f.indices[t] as usize], lanes[j % 32]);
        }
        lanes
    }

    /// Allocate scratch and select a CPU implementation once.
    pub fn workspace(&self) -> CompactWorkspace {
        let d = self.shape;
        CompactWorkspace {
            rounded: vec![
                0.;
                if self.protected > 0 {
                    d.channels * d.side * d.side
                } else {
                    0
                }
            ],
            mid: vec![0.; self.transposed.len()],
            grid: vec![0.; d.grid * d.grid],
            low: vec![0.; d.modes],
            result: vec![0.; d.outputs],
            #[cfg(all(feature = "blas", target_arch = "x86_64"))]
            vector: filtergraph_blas::f32_lanes::Avx512Rows::detect(),
        }
    }
}

fn lane_sum(mut lanes: [f32; 32]) -> f32 {
    for stride in [16, 8, 4, 2, 1] {
        for j in 0..stride {
            lanes[j] += lanes[j + stride];
        }
    }
    lanes[0]
}

impl CompactWorkspace {
    /// Whether AVX-512 is selected for sufficiently wide contractions.
    pub fn avx512(&self) -> bool {
        #[cfg(all(feature = "blas", target_arch = "x86_64"))]
        return self.vector.is_some();
        #[cfg(not(all(feature = "blas", target_arch = "x86_64")))]
        false
    }
    /// Force scalar contractions for reference comparisons.
    pub fn use_scalar(&mut self) {
        #[cfg(all(feature = "blas", target_arch = "x86_64"))]
        {
            self.vector = None;
        }
    }

    fn product(&self) -> impl Fn(&[f32], &[f32], &mut [f32], usize) + use<> {
        #[cfg(all(feature = "blas", target_arch = "x86_64"))]
        let vector = self.vector;
        move |a: &[f32], b: &[f32], dst: &mut [f32], width: usize| {
            #[cfg(all(feature = "blas", target_arch = "x86_64"))]
            if vector.is_some_and(|v| v.multiply(a, b, dst, width)) {
                return;
            }
            let inner = b.len() / width;
            for (row, output) in a.chunks_exact(inner).zip(dst.chunks_exact_mut(width)) {
                output.fill(0.);
                for (&v, other) in row.iter().zip(b.chunks_exact(width)) {
                    for (y, &w) in output.iter_mut().zip(other) {
                        *y = Float::mul_add(v, w, *y);
                    }
                }
            }
        }
    }

    /// Compute into scratch before publishing a finite complete vector.
    pub fn apply(
        &mut self,
        plan: &CompactPlan,
        out: &mut [f32],
        x: &[f32],
    ) -> Result<(), GemvError> {
        let CompactShape {
            channels: c,
            side: s,
            grid: p,
            rank: r,
            sparse: _,
            modes: m,
            outputs: n,
        } = plan.shape;
        validate_vectors(n, c * s * s, out, x)?;
        if self.mid.len() != c * s * r * p
            || self.grid.len() != p * p
            || self.low.len() != m
            || self.result.len() != n
        {
            return Err(GemvError::OutputExtent);
        }
        let product = self.product();
        let block = s * r * p;
        let h = plan.protected;
        let planes = if h == 0 {
            x
        } else {
            if self.rounded.len() != x.len() {
                return Err(GemvError::InputExtent);
            }
            for (dest, &v) in self.rounded.iter_mut().zip(x) {
                *dest = f16::from_f32(v).to_f32();
                if !dest.is_finite() {
                    return Err(GemvError::NonFiniteInput);
                }
            }
            &self.rounded
        };
        for ((plane, u), mid) in planes
            .chunks_exact(s * s)
            .zip(plan.transposed.chunks_exact(block))
            .zip(self.mid.chunks_exact_mut(block))
        {
            product(plane, u, mid, r * p);
        }
        if h > 0 {
            for a in &mut self.mid {
                *a = f16::from_f32(*a).to_f32();
            }
        }
        self.finish(plan, out, x, None, None)
    }

    fn finish(
        &mut self,
        plan: &CompactPlan,
        out: &mut [f32],
        x: &[f32],
        partials: Option<&[f32]>,
        prefix: Option<&[[f32; 32]]>,
    ) -> Result<(), GemvError> {
        let CompactShape {
            grid: p, modes: m, ..
        } = plan.shape;
        let h = plan.protected;
        let f = plan.coefficients();
        self.product()(&f.vertical, &self.mid, &mut self.grid, p);
        if let Some(rows) = partials {
            progressive::reduce(rows, &mut self.low);
        } else {
            for (v, row) in self.low.iter_mut().zip(f.right.chunks_exact(x.len())) {
                *v = row
                    .iter()
                    .zip(x)
                    .fold(0., |sum, (&a, &b)| Float::mul_add(a, b, sum));
            }
        }
        for (i, y) in self.result.iter_mut().enumerate() {
            let mut lanes = match prefix {
                Some(values) => values[i],
                None => plan.sparse_lanes(x, i),
            };
            for j in h..m {
                let lane = (j - h) % 32;
                lanes[lane] = Float::mul_add(f.left[i * m + j], self.low[j], lanes[lane]);
            }
            *y = self.grid[f.rows[i] as usize] + lane_sum(lanes);
        }
        if h > 0 {
            for j in 0..h {
                let mut dot = 0.;
                for (i, &y) in self.result.iter().enumerate() {
                    dot = Float::mul_add(f.left[i * m + j], y, dot);
                }
                self.low[j] -= dot;
            }
            for (i, y) in self.result.iter_mut().enumerate() {
                let mut delta = 0.;
                for j in 0..h {
                    delta = Float::mul_add(f.left[i * m + j], self.low[j], delta);
                }
                *y += delta;
            }
        }
        validate_result(&self.result)?;
        out.copy_from_slice(&self.result);
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Apply a fitted sum of separable maps plus sparse and low-rank residuals.
    /// For each plane X, sum V X Uᵀ over pairs and channels, select grid rows,
    /// then add sparse products and L(Rx). All storage is row-major FP32.
    /// CPU contractions use ordered FMA. CUDA uses cuBLAS for contractions.
    /// Both accumulate optional shared filters, sparse terms and low-rank
    /// terms in that order in 32 lanes and halve the
    /// reduction stride from 16 to 1. The final grid addition rounds separately.
    /// An optional protected fit rounds the separable input and intermediate
    /// to binary16. All accumulators and residual terms remain FP32. With Q
    /// and H in the leading left columns and right rows, form y from the
    /// remaining modes, then return y + Q(Hx − Qᵀy).
    pub CompactReconstructorF32 {
        label = "compact-reconstructor-f32";
        /// Dimensions and schemas of one externally fitted compact operator.
        configuration CompactReconstructorF32Configuration {
            /// Number of consecutive input planes C.
            channels: usize = GraphRebuild;
            /// Input plane width and height S. C S² must fit 65,536 samples.
            side: usize = GraphRebuild;
            /// Output grid width and height P before selection.
            grid: usize = GraphRebuild;
            /// Separable rank R per plane.
            rank: usize = GraphRebuild;
            /// Nonzero number K of terms per output row.
            sparse: usize = GraphRebuild;
            /// Total residual rank M including protected modes.
            modes: usize = GraphRebuild;
            /// Selected output count N.
            outputs: usize = GraphRebuild;
            /// Ordered input coordinates and units.
            input_schema: String = GraphRebuild;
            /// Selected output coordinates and units.
            output_schema: String = GraphRebuild;
            /// Identifies the packed parameter coordinates and units.
            reconstructor_schema: String = GraphRebuild;
            /// Shared stencil groups G. Zero permits inference from an initial fit.
            stencil_groups: usize = GraphRebuild, default = 0;
            /// Protected modes D. Nonzero requires a declared stencil.
            protected_modes: usize = GraphRebuild, default = 0;
            /// Concatenate U[C,R,P,S], V[P,C,S,R], weights[N,K], input offsets[N,K],
            /// L[N,M], right[M,C S²], grid offsets[N]. Offsets are zero-based
            /// exact FP32 integers. For C=2, S≥16 and K=64 the initial map can
            /// append filters[G,2,16,16], origins[N] and group IDs[N]. Origins
            /// are first-plane offsets. Group IDs start at zero. The initial
            /// length fixes the parameter extent. Omit for a zero base map.
            /// A stencil trailer [-1, D] selects D protected modes, with
            /// 1 ≤ D ≤ min(32, M−1, N), ‖QᵀQ − I‖F ≤ 1e-6, and U,V exactly
            /// representable in binary16. H uses the original FP32 input.
            initial_reconstructor: Option<Vec<f32>> = Construction;
        }
        plan = CompactPlan;
        workspace = CompactWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            columns = plan.shape.channels * plan.shape.side * plan.shape.side;
            rows = plan.shape.outputs;
            words = plan.packed_words();
        }
        inputs {
            ordered_input: f32 [columns] = "ordered-input", schema = configuration.input_schema.as_str();
        }
        outputs {
            output: f32 [rows] = "output", schema = configuration.output_schema.as_str(), metadata_from = "ordered-input";
        }
        parameters {
            reconstructor: f32 [words] = "reconstructor", schema = configuration.reconstructor_schema.as_str(),
                replace |plan, values| { let next = CompactPlan::new(plan.shape, values)?;
                    if next.packed_words() != plan.packed_words() || next.protected != plan.protected {
                        return Err(Prepare::MatrixExtent);
                    }
                    Ok(next)
                };
        }
        parameter_error = Prepare;
        prepare |configuration| {
            let shape = CompactShape {
                channels: configuration.channels,
                side: configuration.side,
                grid: configuration.grid,
                rank: configuration.rank,
                sparse: configuration.sparse,
                modes: configuration.modes,
                outputs: configuration.outputs,
            };
            let plan = CompactPlan::configured(shape, configuration.stencil_groups,
                configuration.protected_modes, configuration.initial_reconstructor)?;
            let workspace = plan.workspace();
            Ok((plan, workspace))
        }
        prepare_error = Prepare;
        process |plan, workspace| { workspace.apply(plan, output, ordered_input) }
        process_error = GemvError;
        sample_rejection |error| { matches!(error, GemvError::NonFiniteInput) }
    }
}
