//! Hardware equivalence for controller, virtual-DM and physical-DM projections.
#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, ControllerToVdmError, ControllerToVdmPlan, ControllerToVdmProjection,
    PdmFeedbackToVdmError, PdmFeedbackToVdmPlan, PdmToVdmProjection, VdmExtrapolationStorage,
    VdmFeedbackToControllerPlan, VdmToControllerProjection, VdmToPdmPlan, VdmToPdmProjection,
};
use filtergraph_cuda::{CudaMirrorProjection, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn controller_projection_preserves_partition_order_and_replaces_the_calibration() {
    let plan = ControllerToVdmPlan::from_controller_to_vdm_projections(
        2,
        [
            ControllerToVdmProjection::new(1, vec![2., 3.].into()).unwrap(),
            ControllerToVdmProjection::new(2, vec![1., 0., 0., 1.].into()).unwrap(),
        ]
        .into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::controller_to_vdm(0, &plan).unwrap();
    let input_address = replay.input_device_address();
    let input = [2., 3., 4.];
    let (mut reference, mut output) = ([0.; 2], [0.; 2]);
    plan.process(&mut reference, &mut plan.workspace(), &input)
        .unwrap();
    assert_eq!(reference, [7., 10.]);
    replay.upload_input(&input).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(reference, output);
    let published = replay.output_device_address().unwrap();

    let matrix = [f32::MAX, 0., 0., 0., 2., -2.];
    replay.replace_projection(&matrix).unwrap();
    assert_eq!(replay.input_device_address(), input_address);
    assert_eq!(replay.output_device_address().unwrap(), published);
    replay.upload_input(&[2., f32::NAN, 4.]).unwrap();
    assert!(matches!(
        replay.process(),
        Err(Error::ControllerToVdm(ControllerToVdmError::NonFiniteInput))
    ));
    replay.upload_input(&input).unwrap();
    assert!(matches!(
        replay.process(),
        Err(Error::ControllerToVdm(
            ControllerToVdmError::NonFiniteOutput
        ))
    ));
    replay.reset();
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, reference);

    replay
        .replace_projection(&[0., 1., 3., -1., 2., 0.])
        .unwrap();
    assert!(replay.replace_projection(&[f32::NAN; 6]).is_err());
    // The retained input allocation still holds the earlier upload.
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, [15., 4.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn controller_feedback_copies_identity_coordinates_and_concatenates_partitions() {
    let plan = VdmFeedbackToControllerPlan::from_vdm_to_controller_projections(
        2,
        [
            VdmToControllerProjection::new(2, vec![1., 0., 0., 1.].into()).unwrap(),
            VdmToControllerProjection::new(1, vec![3., -1.].into()).unwrap(),
        ]
        .into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::vdm_feedback_to_controller(0, &plan).unwrap();
    let input = [-0., 4.];
    let (mut reference, mut output) = ([0.; 3], [0.; 3]);
    plan.process(
        &mut reference,
        &mut filtergraph_algorithms::NoWorkspace,
        &input,
    )
    .unwrap();
    replay.upload_input(&input).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(reference.map(f32::to_bits), output.map(f32::to_bits));
    assert_eq!(output[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(output[2], -4.);
    assert!(replay.correction_role_device_address().is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn vdm_extrapolation_exercises_compact_storage_and_atomic_correction_roles() {
    let (active, full) = (7, 9);
    let mut controlled = vec![0.; active * full];
    controlled[4] = 1.;
    controlled[2 * active + 1] = 1.;
    controlled[4 * active + 6] = 1.;
    controlled[8 * active + 4] = 0.25;
    controlled[8 * active + 1] = -0.5;
    let mut csr = vec![0.; active * full];
    csr[2] = 0.5;
    csr[8 * active] = -0.25;
    let dense: Vec<_> = (0..active * full)
        .map(|i| if i % 2 == 0 { 0.25 } else { -0.125 })
        .collect();
    let mut coefficients = vec![0.; 3 * full];
    coefficients[0] = 1.;
    coefficients[full + 8] = 1.;
    coefficients[2 * full + 1] = 2.;
    let mut plan = VdmToPdmPlan::from_vdm_to_pdm_projections(
        active,
        full,
        controlled.clone().into(),
        [VdmToPdmProjection::new(3, coefficients.clone().into()).unwrap()].into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::vdm_to_pdm(0, &plan).unwrap();
    let input = [2., 3., 4., 5., 6., 7., 8.];
    replay.upload_input(&input).unwrap();
    let (mut expected, mut output, mut roles) = ([0.; 3], [0.; 3], [u8::MAX; 3]);
    let mut previous_roles = None;
    for (matrix, storage) in [
        (controlled, VdmExtrapolationStorage::ControlledExtrapolation),
        (csr, VdmExtrapolationStorage::CompressedSparseRow),
        (dense, VdmExtrapolationStorage::RowMajor),
    ] {
        plan = plan.with_active_to_full(matrix.clone().into()).unwrap();
        assert_eq!(plan.extrapolation_storage(), storage);
        replay.replace_active_to_full(&matrix).unwrap();
        if let Some(previous_roles) = previous_roles {
            replay.download_correction_role(&mut roles).unwrap();
            assert_eq!(roles, previous_roles);
        }
        plan.process(&mut expected, &mut plan.workspace(), &input)
            .unwrap();
        replay.process().unwrap();
        replay.download_output(&mut output).unwrap();
        replay.download_correction_role(&mut roles).unwrap();
        assert_eq!(output, expected);
        assert_eq!(roles, plan.correction_roles());
        assert_ne!(
            replay.output_device_address().unwrap(),
            replay.correction_role_device_address().unwrap()
        );
        previous_roles = Some(roles);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn pdm_feedback_rejects_overflow_in_an_unselected_full_vdm_coordinate() {
    let mut plan = PdmFeedbackToVdmPlan::from_pdm_to_vdm_projections(
        1,
        2,
        vec![1., 0.].into(),
        [
            PdmToVdmProjection::new(1, vec![2., 0.].into()).unwrap(),
            PdmToVdmProjection::new(2, vec![1., 0., 0., 1.].into()).unwrap(),
        ]
        .into(),
    )
    .unwrap()
    .with_sparse_feedback(true);
    let mut replay = CudaMirrorProjection::pdm_feedback_to_vdm(0, &plan).unwrap();
    let input = [1., 2., 3.];
    replay.upload_input(&input).unwrap();
    replay.process().unwrap();
    let (mut reference, mut output) = ([0.], [0.]);
    plan.process(&mut reference, &mut plan.workspace(), &input)
        .unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(reference, [4.]);
    assert_eq!(output, reference);

    let published = replay.output_device_address().unwrap();
    let projection = [2., 1., 0., 0., 0., f32::MAX];
    replay.replace_projection(&projection).unwrap();
    assert!(matches!(
        replay.process(),
        Err(Error::PdmFeedbackToVdm(
            PdmFeedbackToVdmError::NonFiniteOutput
        ))
    ));
    assert_eq!(replay.output_device_address().unwrap(), published);

    replay
        .replace_projection(&[2., 1., 0., 0., 0., 1.])
        .unwrap();
    replay.replace_full_to_active(&[0.5, -0.25]).unwrap();
    plan = plan.with_full_to_active(vec![0.5, -0.25].into()).unwrap();
    plan.process(&mut reference, &mut plan.workspace(), &input)
        .unwrap();
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(reference, [1.25]);
    assert_eq!(output, reference);
}

#[test]
#[ignore = "requires a CUDA device"]
fn pdm_feedback_rejects_overflow_from_summing_identity_projections() {
    let identity = PdmToVdmProjection::new(2, vec![1.0, 0.0, 0.0, 1.0].into()).unwrap();
    let plan = PdmFeedbackToVdmPlan::from_pdm_to_vdm_projections(
        1,
        2,
        vec![1.0, 0.0].into(),
        [identity.clone(), identity].into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::pdm_feedback_to_vdm(0, &plan).unwrap();
    replay.upload_input(&[1.0, 4.0, 2.0, 8.0]).unwrap();
    replay.process().unwrap();
    let published = replay.output_device_address().unwrap();
    replay
        .upload_input(&[1.0, f32::MAX, 2.0, f32::MAX])
        .unwrap();
    assert!(matches!(
        replay.process(),
        Err(Error::PdmFeedbackToVdm(
            PdmFeedbackToVdmError::NonFiniteOutput
        ))
    ));
    assert_eq!(replay.output_device_address().unwrap(), published);
    let mut output = [0.0];
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, [3.0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn projection_rounds_once_and_rejects_overflow_before_recovery() {
    let e = f32::EPSILON;
    let plan = ControllerToVdmPlan::from_controller_to_vdm_projections(
        1,
        [ControllerToVdmProjection::new(2, vec![-1., 1. + e].into()).unwrap()].into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::controller_to_vdm(0, &plan).unwrap();
    let mut output = [0.];
    replay.upload_input(&[1., 1. - e]).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, [-(e * e)]);
    replay.replace_projection(&[-1., 2.]).unwrap();
    replay.upload_input(&[f32::MAX, f32::MAX]).unwrap();
    assert!(matches!(
        replay.process(),
        Err(Error::ControllerToVdm(
            ControllerToVdmError::NonFiniteOutput
        ))
    ));
    // Each product is finite. FMA changes which side of the overflow
    // midpoint the final addition lands on, in both directions.
    let half_ulp = f32::from_bits((127 + 103) << 23);
    replay
        .replace_projection(&[f32::MAX, half_ulp * (1. + e)])
        .unwrap();
    replay.upload_input(&[1., 1. - e]).unwrap();
    assert!(matches!(
        replay.process(),
        Err(Error::ControllerToVdm(
            ControllerToVdmError::NonFiniteOutput
        ))
    ));
    let large = f32::from_bits((127 + 127) << 23);
    replay
        .replace_projection(&[half_ulp / 2., (1. + 1536. * e) * large])
        .unwrap();
    replay.upload_input(&[1., 2. - 3072. * e]).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, [f32::MAX]);
    replay.replace_projection(&[-1., 2.]).unwrap();
    replay.upload_input(&[1., 2.]).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, [3.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn projection_checks_the_combined_result_at_the_overflow_boundary() {
    let e = f32::EPSILON;
    let half_ulp = f32::from_bits((127 + 103) << 23);
    let plan = ControllerToVdmPlan::from_controller_to_vdm_projections(
        1,
        [
            ControllerToVdmProjection::new(2, vec![f32::MAX, -half_ulp * (1. + e)].into()).unwrap(),
            ControllerToVdmProjection::new(1, vec![1.].into()).unwrap(),
        ]
        .into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::controller_to_vdm(0, &plan).unwrap();
    replay.upload_input(&[1., 1. - e, half_ulp]).unwrap();
    replay.process().unwrap();
    let mut output = [0.];
    replay.download_output(&mut output).unwrap();
    assert_eq!(output, [f32::MAX.next_down()]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn compact_projection_replaces_dense_and_keeps_rejected_slots() {
    let plan = ControllerToVdmPlan::from_controller_to_vdm_projections(
        2,
        [ControllerToVdmProjection::new(3, vec![1., 1., 0., 0., 1., 1.].into()).unwrap()].into(),
    )
    .unwrap();
    let mut graph = CudaMirrorProjection::controller_to_vdm(0, &plan).unwrap();
    let tiny = f32::from_bits(1);
    let mut output = [0.; 2];
    graph.upload_input(&[2., 3., 4.]).unwrap();
    graph.process().unwrap();
    graph
        .replace_projection(&[0., 0., -2., 0., 0., 0.])
        .unwrap();
    graph.upload_input(&[f32::NAN, 2., 3.]).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::ControllerToVdm(ControllerToVdmError::NonFiniteInput))
    ));
    graph.download_output(&mut output).unwrap();
    assert_eq!(output, [5., 7.]);
    graph.upload_input(&[-0., f32::MAX, tiny]).unwrap();
    graph.process().unwrap();
    graph.download_output(&mut output).unwrap();
    assert_eq!(output.map(f32::to_bits), [(-2. * tiny).to_bits(), 0]);
    graph.replace_projection(&[1., 1., 0., 0., 1., 1.]).unwrap();
    graph.upload_input(&[f32::MAX, f32::MAX, 0.]).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::ControllerToVdm(
            ControllerToVdmError::NonFiniteOutput
        ))
    ));
    graph.download_output(&mut output).unwrap();
    assert_eq!(output.map(f32::to_bits), [(-2. * tiny).to_bits(), 0]);
    graph.upload_input(&[3., 1., 2.]).unwrap();
    graph.process().unwrap();
    graph.download_output(&mut output).unwrap();
    assert_eq!(output, [4., 3.]);
}
