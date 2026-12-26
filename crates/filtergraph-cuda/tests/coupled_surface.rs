#![cfg(feature = "cuda")]

use filtergraph_algorithms::{CoupledSurfacePlan, SurfaceLimits};
use filtergraph_cuda::CudaCoupledSurface;

#[test]
#[ignore = "requires a CUDA device"]
fn threshold_hold_and_retry() {
    let mut basis = [0.; 16];
    for i in 0..4 {
        basis[5 * i] = 1.;
    }
    basis[3] = 1. / 16_777_216.;
    basis[12] = basis[3];
    let index: Vec<_> = (1..=16).collect();
    let limits = SurfaceLimits {
        stroke: 4.,
        slew: 2.,
        difference: 1.,
        inset: 0.01,
        max_sweeps: 1,
    };
    let plan = CoupledSurfacePlan::new(4, &index, &basis, &[[0, 1], [1, 2]], limits, true).unwrap();
    let mut w = plan.workspace();
    let mut gpu = CudaCoupledSurface::new(0, &plan).unwrap();
    let prior = [0.; 16];
    let mut bad = prior;
    bad[2] = f32::NAN;
    let before = bad.map(f32::to_bits);
    assert!(gpu.project(&mut bad, &prior).is_err());
    assert_eq!(bad.map(f32::to_bits), before);
    for (first, third, fourth) in [(1., 0., 1.), (2., -2., 0.), (1., 0., -1.), (1., 0., 0.)] {
        let mut command = prior;
        command[0] = first;
        command[2] = third;
        command[3] = fourth;
        let mut expected = command;
        let decision = plan.project(&mut w, &mut expected, &prior).unwrap();
        assert_eq!(decision.held, third != 0.);
        assert_eq!(gpu.project(&mut command, &prior).unwrap(), decision);
        assert_eq!(command.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn sparse_batches_and_ordered_overflow() {
    let n = 24;
    let mut basis = vec![0.; n * n];
    for i in 0..n {
        basis[i * (n + 1)] = 1.;
    }
    let index: Vec<_> = (1..=(n * n) as u32).collect();
    let mut edges: Vec<_> = (0..9)
        .map(|i| {
            let a = (i % 3 + i / 3 * n) as u32 * 8;
            [a, a + 1]
        })
        .collect();
    edges.push([1, 2]);
    let limits = SurfaceLimits {
        stroke: 4.,
        slew: 2.,
        difference: 1.,
        inset: 0.01,
        max_sweeps: 32,
    };
    let plan = CoupledSurfacePlan::new(n, &index, &basis, &edges, limits, true).unwrap();
    let mut w = plan.workspace();
    let mut gpu = CudaCoupledSurface::new(0, &plan).unwrap();
    let prior = vec![0.; n * n];
    for count in (1..=9).rev() {
        for shared in [true, false] {
            let mut u = prior.clone();
            for &[a, b] in &edges[..count] {
                u[a as usize] = 2.;
                u[b as usize] = -2.;
            }
            u[2] = if shared { 2. } else { -2. };
            let mut expected = u.clone();
            let info = plan.project(&mut w, &mut expected, &prior).unwrap();
            assert!(!info.held && info.sweeps > 0);
            assert_eq!(gpu.project(&mut u, &prior).unwrap(), info);
            assert!(
                u.iter()
                    .zip(expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn moving_violation_retry_and_cap() {
    let n = 24;
    let index: Vec<_> = (1..=(n * n) as u32).collect();
    let mut basis = vec![0.; n * n];
    for i in 0..n {
        basis[i * (n + 1)] = 1.;
    }
    basis[3] = 1. / 16_777_216.;
    basis[3 * n] = basis[3];
    let prior = vec![0.; n * n];
    for a in [0, 10 + 11 * n, n * n - 3] {
        let b = a as u32 + 1;
        for duplicate in [false, true] {
            let mut edges = vec![[b, b + 1], [a as u32, b]];
            if duplicate {
                edges.push([b, b + 1]);
            }
            for cap in [1, 32] {
                let limits = SurfaceLimits {
                    stroke: 4.,
                    slew: 2.,
                    difference: 1.,
                    inset: 0.01,
                    max_sweeps: cap,
                };
                let plan =
                    CoupledSurfacePlan::new(n, &index, &basis, &edges, limits, true).unwrap();
                let full =
                    CoupledSurfacePlan::new(n, &index, &basis, &edges, limits, false).unwrap();
                let mut w = plan.workspace();
                let mut gpu = CudaCoupledSurface::new(0, &plan).unwrap();
                for value in [-0.5, -0.495, 0.] {
                    for sign in [-1., 1.] {
                        let mut u = prior.clone();
                        u[a] = 2. * sign;
                        u[a + 2] = value * sign;
                        let mut expected = u.clone();
                        let mut screened = u.clone();
                        let truth = full.project(&mut w, &mut expected, &prior).unwrap();
                        let info = plan.project(&mut w, &mut screened, &prior).unwrap();
                        assert_eq!((info.sweeps, info.held), (truth.sweeps, truth.held));
                        assert_eq!(info.checks > 0, value == -0.495);
                        if value == -0.5 {
                            assert_eq!((info.sweeps, info.held), (cap.min(2), cap == 1));
                        }
                        assert_eq!(gpu.project(&mut u, &prior).unwrap(), info);
                        for cmd in [screened, u] {
                            assert!(
                                cmd.iter()
                                    .zip(&expected)
                                    .all(|(x, y)| x.to_bits() == y.to_bits())
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_scan_warp_boundary_and_full_retry() {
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
    let mut gpu = CudaCoupledSurface::new(0, &plan).unwrap();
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
        assert_eq!(gpu.project(&mut u, &prior).unwrap(), decision);
        assert!(
            u.iter()
                .zip(expected)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }
}
