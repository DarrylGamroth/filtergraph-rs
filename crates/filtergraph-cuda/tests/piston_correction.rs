//! Replay each capture with valid, rejected and recovered frames.
#![cfg(feature = "cuda")]
use filtergraph_algorithms::{DifferentialPistonPlan, GemvError, NeighbourRegularizationPlan};
use filtergraph_cuda::{CudaPistonCorrection, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn two_inputs_uneven_rows_and_recovery() {
    let p = NeighbourRegularizationPlan::new(
        &[1, 2, 1],
        &[1, 0, 2, 1],
        &[1., 0.25, 0.75, 1., 2., 1., 2.],
    )
    .unwrap();
    let m = DifferentialPistonPlan::new(
        3,
        2,
        2,
        &[
            2., -1., 1., 3., 1., 0., 0., 1., -1., -1., 1., 0., 0., 0., 1., 0.,
        ],
    )
    .unwrap();
    let mut guard = CudaPistonCorrection::neighbours(0, &p).unwrap();
    let mut modes = CudaPistonCorrection::differential(0, &m).unwrap();
    let mut v = [0.; 3];
    let y = [1., 2., -3.];
    for _ in 0..2 {
        guard.upload_inputs(&y, &[3., 0., 1.]).unwrap();
        guard.process().unwrap();
        guard.download_output(&mut v).unwrap();
        assert_eq!(v, [1., 0.5, -1.]);
        modes.upload_inputs(&v, &[2., -1.]).unwrap();
        modes.process().unwrap();
        modes.download_output(&mut v).unwrap();
        assert_eq!(v, [2., -6., -1.]);
        let address = modes.output_device_address().unwrap();
        modes.upload_inputs(&y, &[f32::MAX, 0.]).unwrap();
        assert!(matches!(
            modes.process(),
            Err(Error::Reconstruction(GemvError::NonFiniteOutput))
        ));
        assert_eq!(address, modes.output_device_address().unwrap());
        modes.download_output(&mut v).unwrap();
        assert_eq!(v, [2., -6., -1.]);
        for (node, len) in [(&mut guard, 3), (&mut modes, 2)] {
            node.upload_inputs(&y, &vec![f32::NAN; len]).unwrap();
            assert!(matches!(
                node.process(),
                Err(Error::Reconstruction(GemvError::NonFiniteInput))
            ));
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn tracking_readout_tail_rejection_and_retry() {
    use filtergraph_cuda::CudaTrackingProjections;
    for (n, k, m) in [(1, 1, 1), (257, 513, 3), (11212, 32768, 5), (65536, 256, 1)] {
        let values = |size| {
            (0..size)
                .map(|i| ((i * 17 % 37) as f32 - 14.) / 13.)
                .collect::<Vec<_>>()
        };
        let plan = DifferentialPistonPlan::new(n, k, m, &values((k + 2 * n) * m)).unwrap();
        let mut gpu = CudaTrackingProjections::new(0, &plan).unwrap();
        let mut x = values(k);
        let y = values(n);
        let mut u = values(n);
        u.reverse();
        let mut expected = vec![0.; 3 * m];
        let mut actual = expected.clone();
        let mut work = vec![0.; 512 + 3 * m];
        for _ in 0..2 {
            plan.tracking_projections(&mut expected, &mut work, &x, &y, &u)
                .unwrap();
            gpu.upload_inputs(&x, &y, &u).unwrap();
            gpu.process().unwrap();
            gpu.download_output(&mut actual).unwrap();
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let saved = x[0];
            x[0] = f32::NAN;
            gpu.upload_inputs(&x, &y, &u).unwrap();
            assert!(gpu.process().is_err());
            gpu.download_output(&mut actual).unwrap();
            assert_eq!(actual, expected);
            x[0] = saved + 1.;
        }
    }
}
