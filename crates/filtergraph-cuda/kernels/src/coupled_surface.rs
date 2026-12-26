//! Cooperative projection. The host validates the calibration, input, prior
//! and exact buffer dimensions. All blocks follow the same barrier schedule.
use crate::command_conditioning::move_toward;
use cuda_device::atomic::{
    AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32, DeviceAtomicU64,
};
use cuda_device::float::{div_rn_f64, fma_rn_f64};
use cuda_device::{grid, kernel, launch_contract, thread, warp};

#[inline(always)]
fn bounded(v: f64, old: f32, stroke: f32, slew: f32) -> f32 {
    let lo = move_toward(old, -stroke, slew);
    let hi = move_toward(old, stroke, slew);
    if v < lo as f64 {
        lo
    } else if v > hi as f64 {
        hi
    } else {
        v as f32
    }
}

// The first warp gathers one gradient at a time. Broadcast in calibration
// order to keep separately rounded products and the original FP64 sum.
#[inline(always)]
fn project(
    u: &[DeviceAtomicF32],
    prior: &[f32],
    offsets: &[u32],
    ids: &[u32],
    weights: &[f64],
    power: &[f64],
    edge: usize,
    lane: usize,
    bound: f64,
    inset: f64,
    stroke: f32,
    slew: f32,
) {
    let start = offsets[edge] as usize;
    let stop = offsets[edge + 1] as usize;
    // A radius-three adjacent pair has at most 8*7 entries. Load
    // both segments before starting the ordered FP64 accumulation.
    // Each ID occurs once, so retain its pre-projection value in a register.
    let mut ids_local = [0; 2];
    let mut values = [0.; 2];
    let mut coefficients = [0.; 2];
    for part in 0..2 {
        let i = start + lane + 32 * part;
        if i < stop {
            let k = ids[i] as usize;
            ids_local[part] = k;
            values[part] = u[k].load(Relaxed) as f64;
            coefficients[part] = weights[i];
        }
    }
    let mut d = 0.;
    for part in 0..2 {
        let term = values[part] * coefficients[part];
        // The unused entries contribute +0. A sign change at exact
        // zero cannot affect the strictly positive comparison bound.
        for src in 0..32 {
            d += warp::shuffle_f64(term, src);
        }
    }
    if d.abs() > bound {
        let target = if d > 0. { bound - inset } else { inset - bound };
        let scale = div_rn_f64(d - target, power[edge]);
        for part in 0..2 {
            if start + lane + 32 * part < stop {
                let k = ids_local[part];
                let v = values[part] - scale * coefficients[part];
                u[k].store(bounded(v, prior[k], stroke, slew), Relaxed);
            }
        }
    }
    // Sites within this edge are distinct. The next edge may overlap.
    warp::sync_mask(u32::MAX);
}

#[inline(always)]
fn horizontal(
    u: &[DeviceAtomicF32],
    index: &[u32],
    basis: &[f64],
    temp: &[DeviceAtomicU64],
    x: usize,
    y: usize,
    n: usize,
    width: usize,
) {
    let a = y * n + x;
    let mut v = 0.;
    let mut i = x.saturating_sub(width);
    while i <= x + width && i < n {
        let id = index[y * n + i] as usize;
        if id != 0 {
            v = fma_rn_f64(basis[x * n + i], u[id - 1].load(Relaxed) as f64, v);
        }
        i += 1;
    }
    temp[a].store(v.to_bits(), Relaxed);
}

#[inline(always)]
fn vertical(
    basis: &[f64],
    temp: &[DeviceAtomicU64],
    surface: &[DeviceAtomicU64],
    x: usize,
    y: usize,
    n: usize,
    width: usize,
) {
    let a = y * n + x;
    let mut v = 0.;
    let mut j = y.saturating_sub(width);
    while j <= y + width && j < n {
        v = fma_rn_f64(
            basis[y * n + j],
            f64::from_bits(temp[j * n + x].load(Relaxed)),
            v,
        );
        j += 1;
    }
    surface[a].store(v.to_bits(), Relaxed);
}

// One pitch of spread plus one incoming edge halo fit in [-7,8]².
// All warps must take the same grid barriers.
#[inline(always)]
fn tile_anchor(batch: &[DeviceAtomicU32], count: usize, lane: usize, n: usize) -> u32 {
    let a = batch[8].load(Relaxed);
    if count == 1 {
        return a;
    }
    let mut outside = false;
    if lane < count {
        let b = batch[8 + lane].load(Relaxed) as usize;
        outside = (a as usize % n).abs_diff(b % n) > 1 || (a as usize / n).abs_diff(b / n) > 1;
    }
    if warp::any_sync(u32::MAX, outside) {
        u32::MAX
    } else {
        a
    }
}

// Zero clears a directed pair. Ambiguity and a violated repeated pair
// require a complete calibrated scan of the updated surface.
#[inline(always)]
fn candidate(
    surface: &[DeviceAtomicU64],
    edge: u32,
    a: usize,
    b: usize,
    bound: f64,
    margin: f64,
) -> u32 {
    if edge == 0 {
        return 0;
    }
    let d =
        (f64::from_bits(surface[a].load(Relaxed)) - f64::from_bits(surface[b].load(Relaxed))).abs();
    if (d - bound).abs() <= margin {
        u32::MAX
    } else if d > bound {
        edge
    } else {
        0
    }
}

#[inline(always)]
fn vertical5(basis: &[f64], temp: &[DeviceAtomicU64], x: usize, y: usize, n: usize) -> f64 {
    let mut v = 0.;
    for k in 0..5 {
        let j = (y + k).wrapping_sub(2);
        if j < n {
            v = fma_rn_f64(
                basis[y * n + j],
                f64::from_bits(temp[j * n + x].load(Relaxed)),
                v,
            );
        }
    }
    v
}

#[inline(always)]
fn record_edge(
    e: usize,
    anchor: u32,
    d: f64,
    screen: bool,
    bound: f64,
    margin: f64,
    words: &[DeviceAtomicU32],
    pages: &[DeviceAtomicU32],
    batch: &[DeviceAtomicU32],
    info: &[DeviceAtomicU32],
) {
    if screen && (d - bound).abs() <= margin {
        info[1].store(1, Relaxed);
    }
    if d > bound {
        let word = e >> 5;
        words[word].fetch_or(1u32 << (e & 31), Relaxed);
        pages[word >> 5].fetch_or(1u32 << (word & 31), Relaxed);
        let slot = info[0].fetch_add(1, Relaxed) as usize;
        if slot < 8 {
            batch[slot].store(e as u32, Relaxed);
            batch[slot + 8].store(anchor, Relaxed);
        }
    }
}

/// Always launch cooperatively. Grid synchronizations order global scratch.
/// Only the unambiguous or complete pass is allowed to update the demand.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn coupled_surface_f32(
    u: &[DeviceAtomicF32],
    prior: &[f32],
    index: &[u32],
    basis: &[f64],
    edges: &[u32],
    links: &[u32],
    offsets: &[u32],
    ids: &[u32],
    weights: &[f64],
    power: &[f64],
    temp: &[DeviceAtomicU64],
    surface: &[DeviceAtomicU64],
    words: &[DeviceAtomicU32],
    pages: &[DeviceAtomicU32],
    batch: &[DeviceAtomicU32],
    info: &[DeviceAtomicU32],
    limits: &[f64],
    side: u32,
    full_width: u32,
    screen_width: u32,
    cap: u32,
) {
    let lane = thread::index_1d().get();
    let stride = (thread::gridDim_x() * thread::blockDim_x()) as usize;
    let n = side as usize;
    let stroke = limits[0] as f32;
    let slew = limits[1] as f32;
    let bound = limits[2];
    let inset = limits[3];
    let margin = limits[4];
    let mut k = lane;
    while k < u.len() {
        let x = u[k].load(Relaxed);
        u[k].store(bounded(x as f64, prior[k], stroke, slew), Relaxed);
        k += stride;
    }
    grid::sync();
    let mut sweep = 0_u32;
    let mut checks = 0_u32;
    let mut cached = false;
    let mut width = screen_width as usize;
    loop {
        if lane == 0 {
            info[0].store(0, Relaxed);
            info[1].store(0, Relaxed);
        }
        let mut a = lane;
        while a < words.len() {
            words[a].store(0, Relaxed);
            a += stride;
        }
        a = lane;
        while a < pages.len() {
            pages[a].store(0, Relaxed);
            a += stride;
        }
        let fused = limits[5] != 0. && !cached && width == 2;
        if !cached {
            a = lane;
            while a < index.len() {
                horizontal(u, index, basis, temp, a % n, a / n, n, width);
                a += stride;
            }
            grid::sync();
        }
        if fused {
            // Each warp owns 32 consecutive x sites. Neighbour reads use
            // the horizontal pass alone, never a peer's in-flight store.
            a = lane;
            while a < index.len() {
                let x = a % n;
                let y = a / n;
                let ex = links[2 * a];
                let ey = links[2 * a + 1];
                let v = vertical5(basis, temp, x, y, n);
                surface[a].store(v.to_bits(), Relaxed);
                let mut right = warp::shuffle_f64(v, ((x + 1) & 31) as u32);
                if ex != 0 {
                    if x & 31 == 31 {
                        right = vertical5(basis, temp, x + 1, y, n);
                    }
                    record_edge(
                        (ex - 1) as usize,
                        a as u32,
                        (v - right).abs(),
                        true,
                        bound,
                        margin,
                        words,
                        pages,
                        batch,
                        info,
                    );
                }
                if ey != 0 {
                    let top = vertical5(basis, temp, x, y + 1, n);
                    record_edge(
                        (ey - 1) as usize,
                        a as u32,
                        (v - top).abs(),
                        true,
                        bound,
                        margin,
                        words,
                        pages,
                        batch,
                        info,
                    );
                }
                a += stride;
            }
        } else {
            if !cached {
                a = lane;
                while a < index.len() {
                    vertical(basis, temp, surface, a % n, a / n, n, width);
                    a += stride;
                }
            }
            grid::sync();
            let mut e = lane;
            while e < power.len() {
                let a = surface[edges[e * 2] as usize].load(Relaxed);
                let b = surface[edges[e * 2 + 1] as usize].load(Relaxed);
                let d = (f64::from_bits(a) - f64::from_bits(b)).abs();
                record_edge(
                    e,
                    edges[e * 2],
                    d,
                    width < full_width as usize,
                    bound,
                    margin,
                    words,
                    pages,
                    batch,
                    info,
                );
                e += stride;
            }
        }
        grid::sync();
        let uncertain = info[1].load(Relaxed) != 0;
        if uncertain {
            // Finish reading the flag before lane zero clears it.
            grid::sync();
            cached = false;
            width = full_width as usize;
            checks += 1;
            continue;
        }
        let count = info[0].load(Relaxed) as usize;
        let violated = count != 0;
        if !violated || sweep == cap {
            if lane == 0 {
                info[2].store(sweep, Relaxed);
                info[3].store(violated as u32, Relaxed);
                info[4].store(checks, Relaxed);
            }
            if violated {
                let mut i = lane;
                while i < u.len() {
                    u[i].store(prior[i], Relaxed);
                    i += stride;
                }
            }
            break;
        }
        // Each active warp checks the same set of pairs. The 32 lanes
        // cover the next four positions on a ring of eight, hence every
        // unordered pair. Each radius-three edge touches only [-3,4]^2
        // relative to its first endpoint. Fall back on any possible overlap.
        let mut tile = if width < full_width as usize && count <= 8 {
            tile_anchor(batch, count, lane % 32, n)
        } else {
            u32::MAX
        };
        let group = lane / 32;
        if group == 0 || (count <= 8 && group < count) {
            let local = lane % 32;
            let mut independent = count == 1;
            if count > 1 && count <= 8 {
                let i = local % 8;
                let j = (i + 1 + local / 8) % 8;
                let mut overlap = false;
                if i < count && j < count {
                    let a = batch[i + 8].load(Relaxed) as usize;
                    let b = batch[j + 8].load(Relaxed) as usize;
                    overlap = (a % n).abs_diff(b % n) <= 7 && (a / n).abs_diff(b / n) <= 7;
                }
                independent = !warp::any_sync(u32::MAX, overlap);
            }
            if independent {
                let edge = batch[group].load(Relaxed) as usize;
                project(
                    u, prior, offsets, ids, weights, power, edge, local, bound, inset, stroke, slew,
                );
            } else if group == 0 && count <= 8 {
                // Overlap requires ordered projection. Repeatedly select
                // the lowest remaining ID from the eight register slots.
                let mut candidate = if local < count {
                    batch[local].load(Relaxed)
                } else {
                    u32::MAX
                };
                for _ in 0..count {
                    let mut smallest = candidate;
                    for offset in [4, 2, 1] {
                        smallest = smallest.min(warp::shuffle_xor(smallest, offset));
                    }
                    let edge = warp::shuffle(smallest, 0);
                    project(
                        u,
                        prior,
                        offsets,
                        ids,
                        weights,
                        power,
                        edge as usize,
                        lane,
                        bound,
                        inset,
                        stroke,
                        slew,
                    );
                    if candidate == edge {
                        candidate = u32::MAX;
                    }
                }
            } else if group == 0 {
                for p in 0..pages.len() {
                    let mut mask = pages[p].load(Relaxed);
                    while mask != 0 {
                        let w = p * 32 + mask.trailing_zeros() as usize;
                        let mut bits = words[w].load(Relaxed);
                        while bits != 0 {
                            let edge = w * 32 + bits.trailing_zeros() as usize;
                            project(
                                u, prior, offsets, ids, weights, power, edge, lane, bound, inset,
                                stroke, slew,
                            );
                            bits &= bits - 1;
                        }
                        mask &= mask - 1;
                    }
                }
            }
        }
        sweep += 1;
        cached = tile != u32::MAX;
        if cached && lane < 256 {
            // Only block zero can have projected a small cluster. Continue
            // with a single certain edge or hand the updated screen back
            // to the grid. Two extra batch slots hold a count and edge ID.
            loop {
                thread::sync_threads();
                if lane == 0 {
                    batch[16].store(0, Relaxed);
                }
                let x = (tile as usize % n + lane % 16).wrapping_sub(7);
                let y = (tile as usize / n + lane / 16).wrapping_sub(7);
                if x < n && y < n {
                    horizontal(u, index, basis, temp, x, y, n, width);
                }
                thread::sync_threads();
                if x < n && y < n {
                    vertical(basis, temp, surface, x, y, n, width);
                }
                thread::sync_threads();
                if x < n && y < n {
                    let a = y * n + x;
                    let ex = candidate(surface, links[2 * a], a, a + 1, bound, margin);
                    let ey = candidate(surface, links[2 * a + 1], a, a + n, bound, margin);
                    if ex != 0 || ey != 0 {
                        let id = if ex != 0 && ey != 0 {
                            u32::MAX
                        } else {
                            ex | ey
                        };
                        batch[17].store(id, Relaxed);
                        batch[16].fetch_add(1, Relaxed);
                    }
                }
                thread::sync_threads();
                let pending = batch[16].load(Relaxed);
                if pending != 1 || sweep == cap {
                    break;
                }
                let id = batch[17].load(Relaxed);
                if id == u32::MAX {
                    break;
                }
                let e = (id - 1) as usize;
                tile = edges[2 * e];
                if lane < 32 {
                    project(
                        u, prior, offsets, ids, weights, power, e, lane, bound, inset, stroke, slew,
                    );
                }
                sweep += 1;
            }
            if lane == 0 {
                info[2].store(sweep, Relaxed);
            }
        }
        width = screen_width as usize;
        grid::sync();
        if cached {
            sweep = info[2].load(Relaxed);
            if batch[16].load(Relaxed) == 0 {
                if lane == 0 {
                    info[0].store(0, Relaxed);
                    info[3].store(0, Relaxed);
                    info[4].store(checks, Relaxed);
                }
                break;
            }
        }
    }
}
