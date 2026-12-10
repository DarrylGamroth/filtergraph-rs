use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32, sqrt_rn_f32};
use cuda_device::thread::{blockDim_x, blockIdx_x, sync_threads, threadIdx_x};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const INVALID_WEIGHT: u32 = 1;
const INVALID_MEASUREMENT: u32 = 2;
const SINGULAR_SYSTEM: u32 = 3;
const NOT_CONVERGED: u32 = 4;

struct Workspace<'a> {
    candidate: &'a [DeviceAtomicF32],
    rhs: &'a [DeviceAtomicF32],
    diagonal: &'a [DeviceAtomicF32],
    direction: &'a [DeviceAtomicF32],
    operator_direction: &'a [DeviceAtomicF32],
    measurement_product: &'a [DeviceAtomicF32],
    regularization_product: &'a [DeviceAtomicF32],
}

#[inline(always)]
fn dot(left: &[DeviceAtomicF32], right: &[DeviceAtomicF32]) -> f32 {
    let mut sum = 0.0;
    for (left, right) in left.iter().zip(right) {
        sum = fma_rn_f32(left.load(Relaxed), right.load(Relaxed), sum);
    }
    sum
}

#[inline(always)]
fn norm(values: &[DeviceAtomicF32]) -> f32 {
    let mut scale = 0.0;
    let mut squares = 1.0;
    for value in values {
        let magnitude = value.load(Relaxed).abs();
        if !magnitude.is_finite() {
            return magnitude;
        }
        if magnitude == 0.0 {
            continue;
        }
        if scale < magnitude {
            let ratio = div_rn_f32(scale, magnitude);
            squares = add_rn_f32(1.0, mul_rn_f32(mul_rn_f32(squares, ratio), ratio));
            scale = magnitude;
        } else {
            let ratio = div_rn_f32(magnitude, scale);
            squares = add_rn_f32(squares, mul_rn_f32(ratio, ratio));
        }
    }
    mul_rn_f32(scale, sqrt_rn_f32(squares))
}

#[inline(always)]
fn assemble(
    lane: usize,
    stride: usize,
    workspace: &Workspace<'_>,
    measurements: &[f32],
    weights: &[f32],
    interaction: &[f32],
    penalty: &[f32],
    regularization: f32,
    minimum_diagonal: f32,
    status: &DeviceAtomicU32,
) {
    if lane == 0 {
        // The first invalid coordinate wins, with weight checked before measurement.
        for (&measurement, &weight) in measurements.iter().zip(weights) {
            if !weight.is_finite() || weight < 0.0 {
                status.fetch_min(INVALID_WEIGHT, Relaxed);
                break;
            }
            if weight != 0.0 && !measurement.is_finite() {
                status.fetch_min(INVALID_MEASUREMENT, Relaxed);
                break;
            }
        }
    }
    let n = workspace.candidate.len();
    for i in (lane..n).step_by(stride) {
        let mut rhs = 0.0;
        let mut diagonal = 0.0;
        for (j, (&measurement, &weight)) in measurements.iter().zip(weights).enumerate() {
            if weight != 0.0 {
                let coefficient = interaction[j * n + i];
                rhs = fma_rn_f32(coefficient, mul_rn_f32(weight, measurement), rhs);
                diagonal = fma_rn_f32(mul_rn_f32(weight, coefficient), coefficient, diagonal);
            }
        }
        for j in 0..workspace.regularization_product.len() {
            let coefficient = penalty[j * n + i];
            diagonal = fma_rn_f32(
                mul_rn_f32(regularization, coefficient),
                coefficient,
                diagonal,
            );
        }
        if !diagonal.is_finite() || diagonal < minimum_diagonal {
            status.fetch_min(SINGULAR_SYSTEM, Relaxed);
        }
        workspace.rhs[i].store(rhs, Relaxed);
        workspace.diagonal[i].store(diagonal, Relaxed);
        workspace.candidate[i].store(0.0, Relaxed);
    }
}

#[inline(always)]
fn apply_operator(
    lane: usize,
    stride: usize,
    workspace: &Workspace<'_>,
    weights: &[f32],
    interaction: &[f32],
    penalty: &[f32],
    regularization: f32,
) {
    let n = workspace.candidate.len();
    for j in (lane..weights.len()).step_by(stride) {
        let mut value = 0.0;
        for i in 0..n {
            value = fma_rn_f32(
                interaction[j * n + i],
                workspace.direction[i].load(Relaxed),
                value,
            );
        }
        workspace.measurement_product[j].store(mul_rn_f32(weights[j], value), Relaxed);
    }
    for j in (lane..workspace.regularization_product.len()).step_by(stride) {
        let mut value = 0.0;
        for i in 0..n {
            value = fma_rn_f32(
                penalty[j * n + i],
                workspace.direction[i].load(Relaxed),
                value,
            );
        }
        workspace.regularization_product[j].store(value, Relaxed);
    }
    sync_threads();
    for i in (lane..n).step_by(stride) {
        let mut value = 0.0;
        for (j, product) in workspace.measurement_product.iter().enumerate() {
            value = fma_rn_f32(interaction[j * n + i], product.load(Relaxed), value);
        }
        let mut regularized = 0.0;
        for (j, product) in workspace.regularization_product.iter().enumerate() {
            regularized = fma_rn_f32(penalty[j * n + i], product.load(Relaxed), regularized);
        }
        workspace.operator_direction[i]
            .store(fma_rn_f32(regularization, regularized, value), Relaxed);
    }
}

// One workgroup cooperates on the matrix-free normal operator. Lane zero
// preserves the CPU's dot-product and scaled-norm ordering. The barriers
// also separate every write to a disposition/PCG scalar from its consumers.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_weighted_pcg_f32(
    measurements: &[f32],
    weights: &[f32],
    interaction: &[f32],
    penalty: &[f32],
    iterations: &[u64],
    controller: &[DeviceAtomicF32],
    measurement_product: &[DeviceAtomicF32],
    regularization_product: &[DeviceAtomicF32],
    scalars: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    regularization: f32,
    relative_tolerance: f32,
    minimum_diagonal: f32,
) {
    if blockIdx_x() != 0 {
        return;
    }
    let (lane, stride) = (threadIdx_x() as usize, blockDim_x() as usize);
    let n = controller.len() / 7;
    let (candidate, controller) = controller.split_at(n);
    let (rhs, controller) = controller.split_at(n);
    let (diagonal, controller) = controller.split_at(n);
    let (residual, controller) = controller.split_at(n);
    let (preconditioned, controller) = controller.split_at(n);
    let (direction, operator_direction) = controller.split_at(n);
    let workspace = Workspace {
        candidate,
        rhs,
        diagonal,
        direction,
        operator_direction,
        measurement_product,
        regularization_product,
    };
    let status = &status[0];
    assemble(
        lane,
        stride,
        &workspace,
        measurements,
        weights,
        interaction,
        penalty,
        regularization,
        minimum_diagonal,
        status,
    );
    sync_threads();
    let rhs_scale = &scalars[0];
    let step = &scalars[1];
    let converged = &scalars[2];
    if lane == 0 && status.load(Relaxed) == u32::MAX {
        let mut scale = 0.0_f32;
        for value in rhs {
            let value = value.load(Relaxed);
            if !value.is_finite() {
                status.store(SINGULAR_SYSTEM, Relaxed);
                break;
            }
            scale = scale.max(value.abs());
        }
        rhs_scale.store(scale, Relaxed);
    }
    sync_threads();
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    let scale = rhs_scale.load(Relaxed);
    if scale == 0.0 {
        return;
    }
    for i in (lane..n).step_by(stride) {
        let r = div_rn_f32(rhs[i].load(Relaxed), scale);
        let p = div_rn_f32(r, diagonal[i].load(Relaxed));
        residual[i].store(r, Relaxed);
        preconditioned[i].store(p, Relaxed);
        direction[i].store(p, Relaxed);
    }

    sync_threads();
    let (mut rho, mut tolerance) = (0.0, 0.0);
    if lane == 0 {
        rho = dot(residual, preconditioned);
        if !rho.is_finite() || rho <= 0.0 {
            status.store(SINGULAR_SYSTEM, Relaxed);
        }
        tolerance = mul_rn_f32(relative_tolerance, norm(residual));
    }
    sync_threads();
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    for _ in 0..iterations[0] {
        apply_operator(
            lane,
            stride,
            &workspace,
            weights,
            interaction,
            penalty,
            regularization,
        );
        sync_threads();
        if lane == 0 {
            let denominator = dot(direction, operator_direction);
            if !denominator.is_finite() || denominator <= 0.0 {
                status.store(SINGULAR_SYSTEM, Relaxed);
            } else {
                step.store(div_rn_f32(rho, denominator), Relaxed);
            }
        }
        sync_threads();
        if status.load(Relaxed) != u32::MAX {
            return;
        }

        let alpha = step.load(Relaxed);
        for i in (lane..n).step_by(stride) {
            candidate[i].store(
                fma_rn_f32(
                    alpha,
                    direction[i].load(Relaxed),
                    candidate[i].load(Relaxed),
                ),
                Relaxed,
            );
            let r = fma_rn_f32(
                -alpha,
                operator_direction[i].load(Relaxed),
                residual[i].load(Relaxed),
            );
            residual[i].store(r, Relaxed);
            preconditioned[i].store(div_rn_f32(r, diagonal[i].load(Relaxed)), Relaxed);
        }
        sync_threads();
        if lane == 0 {
            let residual_norm = norm(residual);
            let complete = residual_norm <= tolerance;
            if !residual_norm.is_finite() {
                status.store(SINGULAR_SYSTEM, Relaxed);
            } else if !complete {
                let next_rho = dot(residual, preconditioned);
                if !next_rho.is_finite() || next_rho <= 0.0 {
                    status.store(SINGULAR_SYSTEM, Relaxed);
                } else {
                    step.store(div_rn_f32(next_rho, rho), Relaxed);
                    rho = next_rho;
                }
            }
            converged.store(if complete { 1.0 } else { 0.0 }, Relaxed);
        }
        sync_threads();
        if status.load(Relaxed) != u32::MAX || converged.load(Relaxed) != 0.0 {
            return;
        }

        let beta = step.load(Relaxed);
        for i in (lane..n).step_by(stride) {
            direction[i].store(
                fma_rn_f32(
                    beta,
                    direction[i].load(Relaxed),
                    preconditioned[i].load(Relaxed),
                ),
                Relaxed,
            );
        }
        sync_threads();
    }
    if lane == 0 {
        status.store(NOT_CONVERGED, Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_publish_weighted_reconstruction_f32(
    candidate: &[f32],
    scalars: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let value = mul_rn_f32(candidate[i], scalars[0]);
    if value.is_finite() {
        *output = value;
    } else {
        status[0].fetch_min(SINGULAR_SYSTEM, Relaxed);
    }
}
