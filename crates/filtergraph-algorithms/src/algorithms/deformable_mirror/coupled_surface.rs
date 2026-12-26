//! Ordered projection of a square, separable mirror influence model.
use super::pdm_command::slew::move_toward;
use alloc::{vec, vec::Vec};

/// Physical limits and convergence settings. Use one OPD unit throughout.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceLimits {
    /// Symmetric absolute command bound.
    pub stroke: f32,
    /// Maximum change per accepted frame.
    pub slew: f32,
    /// Largest allowed absolute neighbouring surface difference.
    pub difference: f64,
    /// Distance inside the bound targeted by a violated edge.
    pub inset: f64,
    /// Number of correction sweeps before holding the prior.
    pub max_sweeps: u32,
}

/// Host and device calibration. Grid order is x-fast. Site IDs are one-based
/// with zero for a hole. Edge endpoints and gradient indices are zero-based.
pub struct SurfaceCalibration {
    /// Side length of the square actuator grid.
    pub side: usize,
    /// Number of supported sites.
    pub count: usize,
    /// Command, surface and convergence settings.
    pub limits: SurfaceLimits,
    /// Grid of site IDs or zero for holes.
    pub index: Vec<u32>,
    /// Symmetric one-dimensional influence matrix.
    pub basis: Vec<f64>,
    /// Interleaved endpoint pairs in application order.
    pub edges: Vec<u32>,
    /// Start and end offsets into the gradient arrays.
    pub offsets: Vec<u32>,
    /// Command coordinates for each gradient entry.
    pub ids: Vec<u32>,
    /// Local influence differences.
    pub weights: Vec<f64>,
    /// Squared gradient norm per edge.
    pub power: Vec<f64>,
    /// Complete nonzero half-width in grid pitches.
    pub width: usize,
    /// Screen half-width, equal to width when disabled.
    pub narrow: usize,
    /// Bound on edge uncertainty including rounding.
    pub margin: f64,
}

/// Immutable plan. The command vector and previously accepted demand are
/// supplied by the caller. The workspace contains no persistent controller state.
pub struct CoupledSurfacePlan(SurfaceCalibration, bool);

/// Private scratch for a single in-flight projection.
pub struct SurfaceWorkspace {
    bounds: Vec<(f32, f32)>,
    temp: Vec<f64>,
    surface: Vec<f64>,
}

/// Invalid calibration, command or workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceError {
    /// Invalid grid, influence matrix or edge ordering.
    Geometry,
    /// Invalid bounds, sweep budget or nonfinite error bound.
    Limits,
    /// Degenerate edge projection.
    Gradient,
    /// Invalid extents, nonfinite command or prior outside stroke.
    Input,
}

/// Decision for one projected command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceOutcome {
    /// Number of ordered projection sweeps.
    pub sweeps: u32,
    /// Whether the prior was restored at the sweep limit.
    pub held: bool,
    /// Number of inconclusive screens retried with the complete operator.
    pub checks: u32,
}

impl CoupledSurfacePlan {
    /// Prepare adjacent edges in the supplied order. The local search uses
    /// three pitches. A two-pitch decision screen can be disabled for audits.
    pub fn new(
        side: usize,
        index: &[u32],
        basis: &[f64],
        edges: &[[u32; 2]],
        limits: SurfaceLimits,
        screen: bool,
    ) -> Result<Self, SurfaceError> {
        if !(2..=4096).contains(&side)
            || index.len() != side * side
            || basis.len() != index.len()
            || edges.is_empty()
            || edges.len() > u32::MAX as usize / 56
        {
            return Err(SurfaceError::Geometry);
        }
        let mut count = 0;
        for &id in index {
            if id != 0 {
                count += 1;
                if id as usize != count {
                    return Err(SurfaceError::Geometry);
                }
            }
        }
        let SurfaceLimits {
            stroke,
            slew,
            difference,
            inset,
            max_sweeps,
        } = limits;
        if !stroke.is_finite()
            || !slew.is_finite()
            || !difference.is_finite()
            || !(stroke > 0. && slew > 0. && inset > 0. && difference > inset)
            || max_sweeps == 0
            || max_sweeps > i32::MAX as u32
        {
            return Err(SurfaceError::Limits);
        }
        let mut norm = 0.0_f64;
        let mut tail = 0.0_f64;
        let mut width = 0;
        for i in 0..side {
            let mut row = 0.;
            let mut discarded = 0.;
            for j in 0..side {
                let c = basis[i * side + j];
                if !c.is_finite() || c != basis[j * side + i] {
                    return Err(SurfaceError::Geometry);
                }
                row += c.abs();
                let d = i.abs_diff(j);
                if d > 2 {
                    discarded += c.abs();
                }
                if c != 0. {
                    width = width.max(d);
                }
            }
            norm = norm.max(row);
            tail = tail.max(discarded);
        }
        let margin = 4. * f64::from(stroke) * norm * tail
            + 64.
                * side as f64
                * f64::EPSILON
                * (f64::from(stroke) * (norm * norm)).max(1.).max(difference);
        if !margin.is_finite() {
            return Err(SurfaceError::Limits);
        }
        let narrow = if screen && margin < inset {
            width.min(2)
        } else {
            width
        };
        let mut offsets = vec![0];
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        let mut power = Vec::new();
        for &[a, b] in edges {
            let (a, b) = (a as usize, b as usize);
            let (i, j, k, l) = (a % side, a / side, b % side, b / side);
            if k < i
                || l < j
                || k - i + l - j != 1
                || b >= index.len()
                || index[a] == 0
                || index[b] == 0
            {
                return Err(SurfaceError::Geometry);
            }
            let mut p = 0.;
            for y in j.saturating_sub(3)..=(l + 3).min(side - 1) {
                for x in i.saturating_sub(3)..=(k + 3).min(side - 1) {
                    let id = index[y * side + x];
                    if id == 0 {
                        continue;
                    }
                    let v = basis[i * side + x] * basis[j * side + y]
                        - basis[k * side + x] * basis[l * side + y];
                    p += v * v;
                    ids.push(id - 1);
                    weights.push(v);
                }
            }
            if !p.is_finite() || p <= 0. {
                return Err(SurfaceError::Gradient);
            }
            power.push(p);
            offsets.push(ids.len() as u32);
        }
        Ok(Self(
            SurfaceCalibration {
                side,
                count,
                limits,
                index: index.to_vec(),
                basis: basis.to_vec(),
                edges: edges.as_flattened().to_vec(),
                offsets,
                ids,
                weights,
                power,
                width,
                narrow,
                margin,
            },
            false,
        ))
    }
    /// Request fusion of the vertical screen and outgoing edge scan. Other
    /// layouts retain the separate scan and the complete influence retry.
    #[must_use]
    pub fn with_fused_scan(mut self) -> Self {
        let c = &self.0;
        self.1 = c.side % 32 == 0
            && c.narrow == 2
            && c.narrow < c.width
            && c.edges
                .chunks_exact(2)
                .zip(c.edges.chunks_exact(2).skip(1))
                .all(|(a, b)| a < b);
        self
    }

    /// Whether preparation selected the fused two-pitch scan.
    pub fn uses_fused_scan(&self) -> bool {
        self.1
    }

    /// Borrow the validated coefficients for backend preparation.
    pub fn calibration(&self) -> &SurfaceCalibration {
        &self.0
    }
    /// Allocate scratch once for repeated projections.
    pub fn workspace(&self) -> SurfaceWorkspace {
        let c = &self.0;
        SurfaceWorkspace {
            bounds: vec![(0., 0.); c.count],
            temp: vec![0.; c.index.len()],
            surface: vec![0.; c.index.len()],
        }
    }
    /// Check dimensions, finiteness and the prior stroke box.
    pub fn valid_input(&self, u: &[f32], prior: &[f32]) -> bool {
        u.len() == self.0.count
            && prior.len() == u.len()
            && u.iter().all(|x| x.is_finite())
            && prior.iter().all(|x| x.abs() <= self.0.limits.stroke)
    }
    /// Clip in place, then use the violation set at each sweep opening.
    /// Prior must be a feasible accepted command. Reject before writes on bad input.
    pub fn project(
        &self,
        w: &mut SurfaceWorkspace,
        u: &mut [f32],
        prior: &[f32],
    ) -> Result<SurfaceOutcome, SurfaceError> {
        let c = &self.0;
        let l = c.limits;
        if !self.valid_input(u, prior) || w.bounds.len() != u.len() || w.temp.len() != c.index.len()
        {
            return Err(SurfaceError::Input);
        }
        for ((x, &old), b) in u.iter_mut().zip(prior).zip(&mut w.bounds) {
            *b = (
                move_toward(old, -l.stroke, l.slew),
                move_toward(old, l.stroke, l.slew),
            );
            *x = x.clamp(b.0, b.1);
        }
        let mut checks = 0;
        let mut tile = None;
        for sweeps in 0..=l.max_sweeps {
            let mut batch = [0; 8];
            let opening = evaluate(
                c,
                w,
                u,
                c.narrow,
                tile,
                &mut batch,
                self.uses_fused_scan() && tile.is_none(),
            );
            tile = None;
            let count = match opening {
                Some(count) => {
                    if c.narrow < c.width && (1..=8).contains(&count) {
                        tile = tile_anchor(c, &batch[..count]);
                    }
                    count
                }
                None => {
                    checks += 1;
                    evaluate(c, w, u, c.width, None, &mut batch, false).unwrap()
                }
            };
            if count == 0 {
                return Ok(SurfaceOutcome {
                    sweeps,
                    held: false,
                    checks,
                });
            }
            if sweeps == l.max_sweeps {
                break;
            }
            // Preserve calibration order, including for overlapping gradients.
            let sparse = count <= batch.len();
            for i in 0..if sparse { count } else { c.power.len() } {
                let edge = if sparse {
                    batch[i]
                } else {
                    if difference(&w.surface, &c.edges[2 * i..]) <= l.difference {
                        continue;
                    }
                    i
                };
                let rows = c.offsets[edge] as usize..c.offsets[edge + 1] as usize;
                let mut d = 0.;
                // Read independent products ahead of the ordered sum.
                let mut r = rows.start;
                while r + 4 <= rows.end {
                    let terms: [f64; 4] = core::array::from_fn(|j| {
                        c.weights[r + j] * f64::from(u[c.ids[r + j] as usize])
                    });
                    for term in terms {
                        d += term;
                    }
                    r += 4;
                }
                for i in r..rows.end {
                    d += c.weights[i] * f64::from(u[c.ids[i] as usize]);
                }
                if d.abs() > l.difference {
                    let scale = (d - (l.difference - l.inset).copysign(d)) / c.power[edge];
                    for r in rows {
                        let k = c.ids[r] as usize;
                        let (lo, hi) = w.bounds[k];
                        u[k] = (f64::from(u[k]) - scale * c.weights[r]).clamp(lo.into(), hi.into())
                            as f32;
                    }
                }
            }
        }
        u.copy_from_slice(prior);
        Ok(SurfaceOutcome {
            sweeps: l.max_sweeps,
            held: true,
            checks,
        })
    }
}

// None requests the full surface before any corrections. On overflow the
// solver scans the saved surface again instead of allocating a longer list.
fn classify(
    c: &SurfaceCalibration,
    surface: &[f64],
    batch: &mut [usize; 8],
    screen: bool,
    cursor: &mut usize,
    end: usize,
    mut count: usize,
) -> Option<usize> {
    while *cursor < c.power.len() && (c.edges[2 * *cursor] as usize) < end {
        let edge = *cursor;
        *cursor += 1;
        let pair = &c.edges[2 * edge..];
        let d = difference(surface, pair);
        if screen && (d - c.limits.difference).abs() <= c.margin {
            return None;
        }
        if d > c.limits.difference {
            if count < batch.len() {
                batch[count] = edge;
            }
            count += 1;
        }
    }
    Some(count)
}

fn difference(values: &[f64], edge: &[u32]) -> f64 {
    (values[edge[0] as usize] - values[edge[1] as usize]).abs()
}

// The radius-three update and two-pitch screen fit [-5,6]² about
// each first endpoint. Include two more pitches for a clustered batch.
fn tile_anchor(c: &SurfaceCalibration, batch: &[usize]) -> Option<usize> {
    let n = c.side;
    let anchor = c.edges[2 * batch[0]] as usize;
    for &e in &batch[1..] {
        let a = c.edges[2 * e] as usize;
        if (a % n).abs_diff(anchor % n) > 2 || (a / n).abs_diff(anchor / n) > 2 {
            return None;
        }
    }
    Some(anchor)
}

fn evaluate(
    c: &SurfaceCalibration,
    w: &mut SurfaceWorkspace,
    u: &[f32],
    width: usize,
    tile: Option<usize>,
    batch: &mut [usize; 8],
    fused: bool,
) -> Option<usize> {
    let n = c.side;
    let span = |k: usize| k.saturating_sub(7)..(k + 9).min(n);
    let (xs, ys) = match tile {
        Some(a) => (span(a % n), span(a / n)),
        None => (0..n, 0..n),
    };
    for y in ys.clone() {
        for x in xs.clone() {
            let mut v = 0.;
            for i in x.saturating_sub(width)..=(x + width).min(n - 1) {
                let k = c.index[y * n + i];
                if k > 0 {
                    v = num_traits::Float::mul_add(
                        c.basis[x * n + i],
                        f64::from(u[k as usize - 1]),
                        v,
                    );
                }
            }
            w.temp[y * n + x] = v;
        }
    }
    let mut cursor = 0;
    let mut count = 0;
    for y in ys {
        for x in xs.clone() {
            let mut v = 0.;
            for j in y.saturating_sub(width)..=(y + width).min(n - 1) {
                v = num_traits::Float::mul_add(c.basis[y * n + j], w.temp[j * n + x], v);
            }
            w.surface[y * n + x] = v;
        }
        if fused {
            // Both endpoints of the preceding row are now available.
            let end = if y + 1 == n { n * n } else { y * n };
            count = classify(c, &w.surface, batch, true, &mut cursor, end, count)?;
        }
    }
    if fused {
        Some(count)
    } else {
        classify(c, &w.surface, batch, width < c.width, &mut cursor, n * n, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(tail: f64, cap: u32, screen: bool) -> CoupledSurfacePlan {
        let mut basis = [0.; 16];
        for i in 0..4 {
            basis[5 * i] = 1.;
        }
        basis[3] = tail;
        basis[12] = tail;
        let index: Vec<_> = (1..=16).collect();
        let limits = SurfaceLimits {
            stroke: 4.,
            slew: 2.,
            difference: 1.,
            inset: 0.01,
            max_sweeps: cap,
        };
        CoupledSurfacePlan::new(4, &index, &basis, &[[0, 1], [1, 2]], limits, screen).unwrap()
    }

    #[test]
    fn compare_complete_at_threshold() {
        let tail = 1. / 16_777_216.;
        let plan = model(tail, 32, true);
        let full = model(tail, 32, false);
        assert_eq!(plan.calibration().narrow, 2);
        assert_eq!(model(0.1, 32, true).calibration().narrow, 3);
        let mut w = plan.workspace();
        let prior = [0.; 16];
        for q in [-1., 0., 1.] {
            let mut x = prior;
            x[0] = 1.;
            x[3] = q;
            let mut y = x;
            let info = plan.project(&mut w, &mut x, &prior).unwrap();
            let exact = full.project(&mut w, &mut y, &prior).unwrap();
            assert_eq!(
                info,
                SurfaceOutcome {
                    sweeps: u32::from(q > 0.),
                    held: false,
                    checks: 1
                }
            );
            assert_eq!(exact, SurfaceOutcome { checks: 0, ..info });
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
        }
    }

    #[test]
    fn hold_retry_and_invalid_input() {
        let plan = model(0., 1, true);
        let mut w = plan.workspace();
        let prior = [0.; 16];
        let mut x = prior;
        x[0] = 2.;
        x[2] = -2.;
        let mut y = x;
        assert!(plan.project(&mut w, &mut x, &prior).unwrap().held);
        assert_eq!(x, prior);
        assert!(
            !model(0., 32, true)
                .project(&mut w, &mut y, &prior)
                .unwrap()
                .held
        );
        y[0] = 10.;
        y[2] = f32::NAN;
        let before = y.map(f32::to_bits);
        assert_eq!(
            plan.project(&mut w, &mut y, &prior),
            Err(SurfaceError::Input)
        );
        assert_eq!(y.map(f32::to_bits), before);
        assert_eq!(
            plan.project(&mut w, &mut x[..15], &prior),
            Err(SurfaceError::Input)
        );
    }

    #[test]
    fn fused_scan_fallbacks_and_boundaries() {
        let n = 64;
        let index: Vec<_> = (1..=(n * n) as u32).collect();
        let mut basis = vec![0.; n * n];
        for i in 0..n {
            basis[i * (n + 1)] = 1.;
        }
        basis[3] = 1. / 16_777_216.;
        basis[3 * n] = basis[3];
        let edges = [[0, 1], [31, 32], [31, 95], [4094, 4095]];
        let limits = SurfaceLimits {
            stroke: 4.,
            slew: 2.,
            difference: 1.,
            inset: 0.01,
            max_sweeps: 1,
        };
        let prepare = |pairs: &[[u32; 2]], screen| {
            CoupledSurfacePlan::new(n, &index, &basis, pairs, limits, screen).unwrap()
        };
        let plan = prepare(&edges, true).with_fused_scan();
        assert!(plan.uses_fused_scan());
        let reference = prepare(&edges, true);
        let mut work = reference.workspace();
        let prior = vec![0.; n * n];

        for pairs in [[edges[1], edges[0]], [edges[0], edges[0]]] {
            assert!(!prepare(&pairs, true).with_fused_scan().uses_fused_scan());
        }
        assert!(!prepare(&edges, false).with_fused_scan().uses_fused_scan());
        for (a, b, x, y) in [
            (0, 3, 1., -1.),
            (31, 32, 2., -2.),
            (31, 95, 2., -2.),
            (4094, 4095, 2., -2.),
            (0, 3, 1., 1.),
            (0, 1, 0., 0.),
        ] {
            let mut u = prior.clone();
            u[a] = x;
            u[b] = y;
            let mut expected = u.clone();
            let decision = reference.project(&mut work, &mut expected, &prior).unwrap();
            assert_eq!(decision.checks, u32::from(x == 1.));
            assert_eq!(plan.project(&mut work, &mut u, &prior).unwrap(), decision);
            assert!(
                u.iter()
                    .zip(expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }
}
