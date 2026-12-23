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
