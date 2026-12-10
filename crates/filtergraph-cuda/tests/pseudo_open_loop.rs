#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, PseudoOpenLoopInputKind, PseudoOpenLoopMatrix,
    PseudoOpenLoopReconstructionError as Rejection, PseudoOpenLoopReconstructionInput,
    PseudoOpenLoopReconstructionOutput, PseudoOpenLoopReconstructionPlan, PseudoOpenLoopStage,
    SampleMetadata,
};
use filtergraph_cuda::{CudaPseudoOpenLoopReconstruction, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn publishes_two_distinct_extents_and_preserves_metadata_on_rejection() {
    let d = [0.5, 1.0, 0.25, -1.0, 2.0, 0.125];
    let r = [1.0, 0.5, 2.0, 1.0, 0.5, -0.5];
    let p = [1.0, 0.25, -0.5, -0.25, 0.125, 0.5, 1.0, 1.0, -1.0];
    let mut plan =
        PseudoOpenLoopReconstructionPlan::new(2, 3, 3, d.into(), r.into(), p.into()).unwrap();
    let mut state = plan.workspace();
    let mut gpu = CudaPseudoOpenLoopReconstruction::new(0, &plan).unwrap();
    let mut measurements = [0.0; 2];
    let mut error = [0.0; 3];
    assert!(gpu.pseudo_open_loop_measurements_device_address().is_err());
    assert!(gpu.residual_error_device_address().is_err());
    assert!(gpu.upload_residual_measurements(&[0.0]).is_err());
    assert!(gpu.upload_corrector_shape(&[0.0]).is_err());

    for (frame, (label, residual, shape, failure)) in [
        ("original", [1.0, 3.0], [0.25, 0.5, -2.0], None),
        (
            "residual-first",
            [1.0, f32::NAN],
            [f32::NAN, 0.5, -2.0],
            Some(Rejection::NonFiniteInput {
                input: PseudoOpenLoopInputKind::ResidualMeasurements,
                index: 1,
            }),
        ),
        (
            "first-shape-index",
            [1.0, 3.0],
            [0.25, f32::NAN, f32::INFINITY],
            Some(Rejection::NonFiniteInput {
                input: PseudoOpenLoopInputKind::CorrectorShape,
                index: 1,
            }),
        ),
        ("replacement", [-1.0, 0.125], [1.0, -1.0, 0.25], None),
    ]
    .into_iter()
    .enumerate()
    {
        let published_metadata = gpu.published_metadata();
        let published = (
            gpu.pseudo_open_loop_measurements_device_address().ok(),
            gpu.residual_error_device_address().ok(),
        );
        if label == "replacement" {
            let mut changed = p;
            changed[1] = f32::NAN;
            assert!(
                gpu.replace_matrix(PseudoOpenLoopMatrix::CorrectorToError, &changed)
                    .is_err()
            );
            changed[1] = 1.0;
            gpu.replace_matrix(PseudoOpenLoopMatrix::CorrectorToError, &changed)
                .unwrap();
            plan = plan.with_corrector_to_error(changed.into()).unwrap();
            assert_eq!(gpu.published_plan().unwrap().corrector_to_error(), &p);
        }

        let reference = plan.process(
            PseudoOpenLoopReconstructionOutput::new(&mut measurements, &mut error),
            &mut state,
            PseudoOpenLoopReconstructionInput::new(&residual, &shape),
        );
        let metadata = SampleMetadata::new(7 + frame as u64, 1).with_discontinuity(true);
        gpu.upload_residual_measurements(&residual).unwrap();
        gpu.upload_corrector_shape(&shape).unwrap();
        let result = gpu.process(Some(metadata));
        if let Some(rejection) = failure {
            assert_eq!(reference, Err(rejection));
            assert_eq!(gpu.published_metadata(), published_metadata);
            assert!(
                matches!(result, Err(Error::PseudoOpenLoop(reported)) if reported == rejection)
            );
            assert_eq!(
                (
                    gpu.pseudo_open_loop_measurements_device_address().ok(),
                    gpu.residual_error_device_address().ok()
                ),
                published
            );
        } else {
            assert_eq!(reference, Ok(()));
            assert_eq!(gpu.published_metadata(), Some(metadata));
            assert_eq!(
                result.unwrap(),
                AlgorithmProcessResult::complete_with_metadata(metadata)
            );
        }
        let mut actual_measurements = [0.0; 2];
        let mut actual_error = [0.0; 3];
        gpu.download_pseudo_open_loop_measurements(&mut actual_measurements)
            .unwrap();
        gpu.download_residual_error(&mut actual_error).unwrap();
        assert_eq!(
            actual_measurements.map(f32::to_bits),
            measurements.map(f32::to_bits),
            "{label}"
        );
        assert_eq!(
            actual_error.map(f32::to_bits),
            error.map(f32::to_bits),
            "{label}"
        );
        if failure.is_none() {
            println!(
                "ORACLE {label} {:#010x?} {:#010x?}",
                measurements.map(f32::to_bits),
                error.map(f32::to_bits)
            );
        }
    }
    assert_eq!(gpu.published_plan().unwrap(), &plan);
    assert!(
        gpu.download_pseudo_open_loop_measurements(&mut [0.0])
            .is_err()
    );
    assert!(gpu.download_residual_error(&mut [0.0]).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejects_each_numerical_stage_and_reuses_the_previous_publication() {
    use PseudoOpenLoopStage::*;
    let max = f32::MAX;
    let mut gpu = CudaPseudoOpenLoopReconstruction::new(
        0,
        &PseudoOpenLoopReconstructionPlan::new(1, 1, 1, [1.0].into(), [1.0].into(), [1.0].into())
            .unwrap(),
    )
    .unwrap();
    gpu.upload_residual_measurements(&[1.0]).unwrap();
    gpu.upload_corrector_shape(&[1.0]).unwrap();
    assert_eq!(
        gpu.process(None).unwrap(),
        AlgorithmProcessResult::complete()
    );
    let published = [
        gpu.pseudo_open_loop_measurements_device_address().unwrap(),
        gpu.residual_error_device_address().unwrap(),
    ];
    for (stage, d, r, p, residual, shape) in [
        (PredictedMeasurements, max, 1.0, 1.0, 0.0, 2.0),
        (PseudoOpenLoopMeasurements, max, 1.0, 1.0, max, 1.0),
        (OpenLoopEstimate, 0.0, max, max, 2.0, 2.0),
        (CorrectorInErrorCoordinates, 0.0, 1.0, max, 1.0, 2.0),
        (ResidualError, 0.0, max, -max, 1.0, 1.0),
    ] {
        for (matrix, value) in [
            (PseudoOpenLoopMatrix::Interaction, d),
            (PseudoOpenLoopMatrix::Reconstructor, r),
            (PseudoOpenLoopMatrix::CorrectorToError, p),
        ] {
            gpu.replace_matrix(matrix, &[value]).unwrap();
        }
        gpu.upload_residual_measurements(&[residual]).unwrap();
        gpu.upload_corrector_shape(&[shape]).unwrap();
        let rejection = Rejection::NonFiniteCalculation { stage };
        assert!(
            matches!(gpu.process(None), Err(Error::PseudoOpenLoop(reported)) if reported == rejection),
            "{stage:?}"
        );
        let mut pol = [0.0];
        let mut error = [0.0];
        let plan = gpu.plan();
        assert_eq!(
            plan.process(
                PseudoOpenLoopReconstructionOutput::new(&mut pol, &mut error),
                &mut plan.workspace(),
                PseudoOpenLoopReconstructionInput::new(&[residual], &[shape]),
            ),
            Err(rejection)
        );
        assert_eq!(
            [
                gpu.pseudo_open_loop_measurements_device_address().unwrap(),
                gpu.residual_error_device_address().unwrap()
            ],
            published
        );
        gpu.download_pseudo_open_loop_measurements(&mut pol)
            .unwrap();
        gpu.download_residual_error(&mut error).unwrap();
        assert_eq!([pol[0], error[0]], [2.0, 1.0]);
    }
}
