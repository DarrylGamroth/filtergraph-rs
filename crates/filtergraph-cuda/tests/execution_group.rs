#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, BiquadCascadePlan, ClosedLoopCorrectionPlan, DenseVectorReconstructorF32,
    DenseVectorReconstructorF32Configuration, ScalarOrVector, TipTiltCommandF32Configuration,
    VdmExtrapolationStorage, VdmFeedbackToControllerPlan, VdmToControllerProjection, VdmToPdmError,
    VdmToPdmPlan, VdmToPdmProjection, VectorLinearCombinationPlan, schemas,
};
use filtergraph_cuda::{
    CudaBiquadCascade, CudaClosedLoopIntegrator, CudaCommandConditioning,
    CudaDenseVectorReconstructor, CudaExecutionGroup, CudaGraphBuilder,
    CudaGroupInput::{External, Feedback, Link},
    CudaGroupNode, CudaGroupStage, CudaGroupWorker, CudaMirrorProjection, CudaPyramidReconstructor,
    CudaVectorGraph, Error, GroupCompletion,
};

fn controller() -> CudaClosedLoopIntegrator {
    let plan = ClosedLoopCorrectionPlan::new(0.5, 0.75, 0.5, 2).unwrap();
    CudaClosedLoopIntegrator::new(0, &plan).unwrap()
}

fn biquad() -> CudaBiquadCascade {
    let plan = BiquadCascadePlan::new(vec![1., 0.25, 0., -0.25, 0.], 2, 1, 1).unwrap();
    CudaBiquadCascade::new(0, &plan).unwrap()
}

fn dense() -> CudaDenseVectorReconstructor {
    let prepared = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: 2,
        output_count: 2,
        initial_reconstructor: Some(vec![1., 0.25, 0., 1.]),
        input_schema: schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
        output_schema: schemas::CONTROLLER_COMMAND_V1.into(),
        reconstructor_schema: "org.example.matrix/1".into(),
        coefficient_storage: "fp32".into(),
    })
    .unwrap();
    CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap()
}

fn combination() -> CudaVectorGraph {
    let plan = VectorLinearCombinationPlan::new(2, 1., 0.25).unwrap();
    CudaVectorGraph::linear_combination(0, &plan).unwrap()
}

fn command() -> CudaCommandConditioning {
    CudaCommandConditioning::tip_tilt(
        0,
        TipTiltCommandF32Configuration {
            command_limits: (ScalarOrVector::Scalar(-1.), ScalarOrVector::Scalar(1.)),
            slew_limit: Some(ScalarOrVector::Scalar(0.25)),
            initial_current: Some(vec![-0.125, 0.125]),
        },
    )
    .unwrap()
}

fn projection() -> CudaMirrorProjection {
    let plan = VdmFeedbackToControllerPlan::from_vdm_to_controller_projections(
        2,
        [VdmToControllerProjection::new(2, vec![1., 0., 0., 1.].into()).unwrap()].into(),
    )
    .unwrap();
    CudaMirrorProjection::vdm_feedback_to_controller(0, &plan).unwrap()
}

fn copy(n: usize) -> CudaGroupStage {
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(n).unwrap();
    let result = builder.ndarray_copy_f32(&input).unwrap();
    CudaGroupStage::Copy(Box::new(builder.build_host(input, result).unwrap()))
}

fn nodes() -> Vec<CudaGroupNode> {
    vec![
        CudaGroupNode {
            stage: CudaGroupStage::Controller(Box::new(controller())),
            inputs: vec![External, Feedback { node: 5, port: 0 }],
            outputs: vec![true, true],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Biquad(Box::new(biquad())),
            inputs: vec![Link { node: 0, port: 0 }],
            outputs: vec![false],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Dense(Box::new(dense())),
            inputs: vec![Link { node: 1, port: 0 }],
            outputs: vec![false],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Command(Box::new(command())),
            inputs: vec![Link { node: 2, port: 0 }],
            outputs: vec![true, false],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Projection(Box::new(projection())),
            inputs: vec![Link { node: 3, port: 1 }],
            outputs: vec![false],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Vector(Box::new(combination())),
            inputs: vec![Link { node: 4, port: 0 }, Link { node: 3, port: 1 }],
            outputs: vec![true],
        },
        CudaGroupNode {
            stage: copy(2),
            inputs: vec![Link { node: 5, port: 0 }],
            outputs: vec![true],
        },
    ]
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn rotating_registered_and_pageable_inputs_keep_the_same_history() {
    use cuda_core::{Context, PinnedHostBuffer};

    let context = Context::new(0).unwrap();
    let mut first = PinnedHostBuffer::from_slice(&context, &[3.5f32, -4.]).unwrap();
    let second = PinnedHostBuffer::from_slice(&context, &[-5.0f32, 1.]).unwrap();
    let mut staged = CudaExecutionGroup::new(0, nodes()).unwrap();
    let mut direct = CudaExecutionGroup::with_registered_inputs(0, nodes()).unwrap();
    // In algorithm mode retain a sample across reuse of its steady-state
    // phase, as a delayed reader would. The other group stays uninstrumented.
    let sampling = std::env::var("PIPEWIREAO_TRACE_GPU").as_deref() == Ok("algorithms");
    let mut tokens = Vec::new();
    let mut compare = |input: &[f32]| {
        use filtergraph_cuda::timing;
        if sampling {
            timing::begin_replay_timing();
        }
        assert!(staged.process_f32(input).unwrap());
        if sampling && let Some(token) = timing::take_replay_timing() {
            tokens.push(token);
        }
        assert!(direct.process_f32(input).unwrap());
        for (node, port) in [(0, 0), (0, 1), (3, 0), (5, 0)] {
            assert_eq!(direct.output(node, port), staged.output(node, port));
        }
    };
    compare(&first);
    first.fill(f32::NAN);
    compare(&second);
    compare(&[1.25, 0.5]);
    first.copy_from_slice(&[-0.25, 2.]);
    compare(&first);
    if sampling {
        // Cold graph, both steady phases, then an outstanding token.
        assert_eq!(tokens.len(), 3);
        std::thread::spawn(move || {
            for token in tokens {
                let mut words = [0; 9 + 2 * 7];
                let ns = filtergraph_cuda::timing::read_replay_spans(token, &mut words).unwrap();
                assert_eq!(&words[..2], &[7, 1]);
                assert!(words[2] > 0 && words[2..5].is_sorted());
                for pair in words[5..].chunks_exact(2) {
                    assert!(pair[0] <= pair[1] && pair[1] <= ns);
                }
                assert!(
                    words[9..]
                        .chunks_exact(2)
                        .all(|pair| words[6] <= pair[0] && pair[1] <= words[7])
                );
            }
        })
        .join()
        .unwrap();
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn grouped_feedback_and_slew_match_sequential_replay_across_reset_and_rejection() {
    let mut group = CudaExecutionGroup::new(0, nodes()).unwrap();
    let mut reference = controller();
    let mut filter = biquad();
    let mut reconstruction = dense();
    let mut limiter = command();
    let mut combine = combination();
    let mut filtered = [0.; 2];
    let mut requested = [0.; 2];
    let mut constraint = [0.; 2];
    let mut feedback = [0.; 2];
    let mut expected = [0.; 2];
    let mut expected_state = [0.; 2];
    let mut demanded = [0.; 2];
    assert!(group.output(0, 0).is_none());
    assert!(group.process_u16(&[0; 4]).is_err());
    assert!(group.process_f32(&[0.]).is_err());
    for frame in 0..13 {
        if frame == 5 {
            group.reset();
            reference.reset();
            filter.reset();
            limiter.reset();
            feedback.fill(0.);
            assert!(group.output(0, 0).is_none());
        }
        let input = if frame % 3 == 2 {
            [-5., 1.]
        } else {
            [3.5, -4.]
        };
        reference.upload_residual_error(&input).unwrap();
        reference.upload_constraint_feedback(&feedback).unwrap();
        reference.process().unwrap();
        reference.download_correction(&mut expected).unwrap();
        reference
            .download_controller_state(&mut expected_state)
            .unwrap();
        filter.upload_input(&expected).unwrap();
        filter.process().unwrap();
        filter.download_output(&mut filtered).unwrap();
        reconstruction.upload_input(&filtered).unwrap();
        reconstruction.process().unwrap();
        reconstruction.download_output(&mut requested).unwrap();
        limiter.upload_requested(&requested).unwrap();
        limiter.process().unwrap();
        limiter.download_demanded(&mut demanded).unwrap();
        limiter
            .download_constraint_feedback(&mut constraint)
            .unwrap();
        combine.upload_left(&constraint).unwrap();
        combine.upload_right(&constraint).unwrap();
        combine.process().unwrap();
        combine.download_output(&mut feedback).unwrap();
        assert_ne!(feedback, [0.; 2]);
        assert!(group.process_f32(&input).unwrap());
        assert_eq!(group.output(0, 0).unwrap(), expected);
        assert_eq!(group.output(0, 1).unwrap(), expected_state);
        assert!(group.output(1, 0).is_none());
        assert!(group.output(2, 0).is_none());
        assert_eq!(group.output(3, 0).unwrap(), demanded);
        assert!(group.output(3, 1).is_none());
        assert_eq!(group.output(5, 0).unwrap(), feedback);
        assert_eq!(group.output(6, 0).unwrap(), feedback);
        assert!(group.standalone(0).is_none());
    }
    assert!(!group.process_f32(&[f32::NAN, 0.]).unwrap());
    assert!(group.output(3, 0).is_none());
    let retained = group
        .standalone(0)
        .unwrap()
        .downcast_mut::<CudaClosedLoopIntegrator>()
        .unwrap();
    let mut previous = [0.; 2];
    retained.download_correction(&mut previous).unwrap();
    assert_eq!(previous, expected);
    retained.download_controller_state(&mut previous).unwrap();
    assert_eq!(previous, expected_state);
    let retained = group
        .standalone(3)
        .unwrap()
        .downcast_mut::<CudaCommandConditioning>()
        .unwrap();
    retained.download_demanded(&mut previous).unwrap();
    assert_eq!(previous, demanded);
    group.reset();
    assert!(!group.process_f32(&[0.; 2]).unwrap());
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn rejected_first_frame_after_reset_retains_the_previous_device_publication() {
    let mut group = CudaExecutionGroup::new(0, nodes()).unwrap();
    assert!(group.process_f32(&[3.5, -4.]).unwrap());
    let published = group.output(0, 0).unwrap().to_vec();
    group.reset();
    assert!(!group.process_f32(&[f32::NAN, 0.]).unwrap());
    let controller = group
        .standalone(0)
        .unwrap()
        .downcast_mut::<CudaClosedLoopIntegrator>()
        .unwrap();
    let mut retained = [0.; 2];
    controller.download_correction(&mut retained).unwrap();
    assert_eq!(retained.as_slice(), published);
}

fn reentry_nodes() -> Vec<CudaGroupNode> {
    let mut chain = nodes();
    let plan = BiquadCascadePlan::new(vec![4., 0., 0., 0., 0.], 2, 1, 1).unwrap();
    chain[1].stage = CudaGroupStage::Biquad(Box::new(CudaBiquadCascade::new(0, &plan).unwrap()));
    chain
}

#[test]
#[ignore = "requires a CUDA device"]
fn feedback_group_covers_every_row_and_validates_the_input_tail() {
    const ROWS: usize = 9;
    const COLUMNS: usize = 385;
    let mut matrix = vec![0.; ROWS * COLUMNS];
    for (i, row) in matrix.chunks_exact_mut(COLUMNS).enumerate() {
        // A reassociated sum in lane zero would change the answer.
        row[0] = (1u64 << 60) as f32;
        row[32] = 1.;
        row[64] = -row[0];
        row[96] = (i + 1) as f32;
        row[COLUMNS - 1] = 2.;
    }
    let prepared = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: COLUMNS,
        output_count: ROWS,
        initial_reconstructor: Some(matrix),
        input_schema: schemas::NATIVE_PDM_CONSTRAINT_FEEDBACK_V1.into(),
        output_schema: schemas::CONTROLLER_CONSTRAINT_FEEDBACK_V1.into(),
        reconstructor_schema: "org.example.feedback/1".into(),
        coefficient_storage: "fp32".into(),
    })
    .unwrap();
    let feedback = CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap();
    let selection = |second| {
        let mut mask = vec![0.; ROWS * ROWS];
        mask[0] = 1.;
        mask[1] = second;
        let selection =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                input_count: ROWS,
                output_count: ROWS,
                initial_reconstructor: Some(mask),
                input_schema: schemas::CONTROLLER_CONSTRAINT_FEEDBACK_V1.into(),
                output_schema: schemas::CONTROLLER_CONSTRAINT_FEEDBACK_V1.into(),
                reconstructor_schema: "org.example.selection/1".into(),
                coefficient_storage: "fp32".into(),
            })
            .unwrap();
        let selection = CudaDenseVectorReconstructor::new(0, selection.plan()).unwrap();
        CudaGroupNode {
            stage: CudaGroupStage::Dense(Box::new(selection)),
            inputs: vec![Link { node: 1, port: 0 }],
            outputs: vec![true],
        }
    };
    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: copy(COLUMNS),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Dense(Box::new(feedback)),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
            selection(0.),
            selection(1.),
        ],
    )
    .unwrap();
    let mut input = [1.; COLUMNS];
    let expected = |last| std::array::from_fn::<_, ROWS, _>(|i| (i + 1) as f32 + 2. * last);
    for last in [1., 2., -1.] {
        input[COLUMNS - 1] = last;
        assert!(group.process_f32(&input).unwrap());
        assert_eq!(group.output(1, 0).unwrap(), expected(last));
        let masked = group.output(2, 0).unwrap();
        assert_eq!(masked[0], expected(last)[0]);
        assert!(masked[1..].iter().all(|&value| value == 0.));
        let sum = group.output(3, 0).unwrap();
        assert_eq!(sum[0], expected(last)[0] + expected(last)[1]);
        assert!(sum[1..].iter().all(|&value| value == 0.));
    }
    // The producer still fits. Only the second branch sums two nonzero
    // terms, so it must retain the overflow check and veto both outputs.
    input[COLUMNS - 1] = f32::MAX / 2.;
    assert!(!group.process_f32(&input).unwrap());
    for node in 1..=3 {
        assert!(group.output(node, 0).is_none());
    }
    input[COLUMNS - 1] = f32::NAN;
    assert!(!group.process_f32(&input).unwrap());
    assert!(group.output(1, 0).is_none());
    group.reset();
    input[COLUMNS - 1] = 0.;
    assert!(group.process_f32(&input).unwrap());
    assert_eq!(group.output(1, 0).unwrap(), expected(0.));

    input[COLUMNS - 1] = f32::MAX;
    assert!(!group.process_f32(&input).unwrap());
    assert!(group.output(2, 0).is_none());
    let feedback = group
        .standalone(1)
        .unwrap()
        .downcast_mut::<CudaDenseVectorReconstructor>()
        .unwrap();
    let mut retained = [0.; ROWS];
    feedback.download_output(&mut retained).unwrap();
    assert_eq!(retained, expected(0.));
}

#[test]
#[ignore = "requires a CUDA device"]
fn reentry_preserves_stateless_publication_on_cold_and_steady_rejection() {
    let plan = filtergraph_algorithms::VectorOffsetPlan::new(2)
        .unwrap()
        .with_offset(&[1.0, -2.0])
        .unwrap();
    for ticks in [1, 2] {
        let mut group = CudaExecutionGroup::new(
            0,
            vec![
                CudaGroupNode {
                    stage: copy(2),
                    inputs: vec![External],
                    outputs: vec![false],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Vector(Box::new(
                        CudaVectorGraph::offset(0, &plan).unwrap(),
                    )),
                    inputs: vec![Link { node: 0, port: 0 }],
                    outputs: vec![true],
                },
            ],
        )
        .unwrap();
        let rejected = [f32::NAN, 0.];
        assert!(group.process_f32(&[0.5, 0.75]).unwrap());
        assert!(!group.process_f32(&rejected).unwrap());
        let vector = ordinary_member::<CudaVectorGraph>(&mut group, 1);
        for input in 1..=ticks {
            vector.upload_left(&[input as f32, 2.0]).unwrap();
            vector.process().unwrap();
        }

        group.reset();
        assert!(!group.process_f32(&rejected).unwrap());
        let mut output = [0.; 2];
        ordinary_member::<CudaVectorGraph>(&mut group, 1)
            .download_output(&mut output)
            .unwrap();
        assert_eq!(
            output,
            [1.0 + ticks as f32, 0.0],
            "cold rejection after {ticks} ordinary ticks"
        );

        group.reset();
        assert!(group.process_f32(&[6.0, 7.0]).unwrap());
        assert!(!group.process_f32(&rejected).unwrap());
        ordinary_member::<CudaVectorGraph>(&mut group, 1)
            .download_output(&mut output)
            .unwrap();
        assert_eq!(
            output,
            [7.0, 5.0],
            "steady rejection after {ticks} ordinary ticks"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn cold_reentry_retains_mirror_correction_role_bytes() {
    let plan = VdmToPdmPlan::from_vdm_to_pdm_projections(
        2,
        3,
        vec![1., 0., 0., 1., 0.5, 0.5].into(),
        [VdmToPdmProjection::new(3, vec![1., 0., 0., 0., 1., 0., 0., 0., 1.].into()).unwrap()]
            .into(),
    )
    .unwrap();
    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: copy(2),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Projection(Box::new(
                    CudaMirrorProjection::vdm_to_pdm(0, &plan).unwrap(),
                )),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
        ],
    )
    .unwrap();
    // Rejection leaves cold slot zero selected. Ordinary replay publishes
    // into that slot, so reentry must move both payloads to the other slot.
    let invalid = [f32::NAN; 2];
    assert!(!group.process_f32(&invalid).unwrap());
    let projection = ordinary_member::<CudaMirrorProjection>(&mut group, 1);
    projection.upload_input(&[2., 4.]).unwrap();
    projection.process().unwrap();
    group.reset();
    assert!(!group.process_f32(&invalid).unwrap());
    let projection = ordinary_member::<CudaMirrorProjection>(&mut group, 1);
    let mut projected = [0.0; 3];
    let mut roles = [0; 3];
    projection.download_output(&mut projected).unwrap();
    projection.download_correction_role(&mut roles).unwrap();
    assert_eq!(projected, [2., 4., 3.]);
    assert_eq!(roles, [1, 1, 2]);
}

fn ordinary_member<T: 'static>(group: &mut CudaExecutionGroup, node: usize) -> &mut T {
    // SAFETY: The fixture only uploads, processes and downloads on the
    // borrowed member. All work completes before another group callback.
    unsafe { group.standalone_for_replay(node) }
        .unwrap()
        .downcast_mut::<T>()
        .unwrap()
}

fn reject_after_controller_commits(group: &mut CudaExecutionGroup) -> ([f32; 2], [f32; 2]) {
    let input = [f32::MAX, 0.];
    let feedback: [f32; 2] = group.output(5, 0).unwrap().try_into().unwrap();
    assert!(!group.process_f32(&input).unwrap());

    let controller = ordinary_member::<CudaClosedLoopIntegrator>(group, 0);
    controller.upload_residual_error(&input).unwrap();
    controller.upload_constraint_feedback(&feedback).unwrap();
    controller.process().unwrap();
    let (mut correction, mut state) = ([0.; 2], [0.; 2]);
    controller.download_correction(&mut correction).unwrap();
    controller.download_controller_state(&mut state).unwrap();

    let cascade = ordinary_member::<CudaBiquadCascade>(group, 1);
    cascade.upload_input(&correction).unwrap();
    assert!(matches!(cascade.process(), Err(Error::BiquadCascade(_))));
    (correction, state)
}

fn check_cold_group_replay(group: &mut CudaExecutionGroup) {
    let mut fresh = CudaExecutionGroup::new(0, reentry_nodes()).unwrap();
    for input in [[3.5, -4.], [-0.5, 0.25], [0.75, -0.25]] {
        assert!(group.process_f32(&input).unwrap());
        assert!(fresh.process_f32(&input).unwrap());
        for (node, port) in [(0, 0), (0, 1), (3, 0), (5, 0)] {
            assert_eq!(group.output(node, port), fresh.output(node, port));
        }
        assert!(group.standalone(0).is_none());
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn cold_reentry_retains_divergent_publications_on_rejection() {
    let mut group = CudaExecutionGroup::new(0, reentry_nodes()).unwrap();
    assert!(group.process_f32(&[3.5, -4.]).unwrap());
    let previous_command: [f32; 2] = group.output(3, 0).unwrap().try_into().unwrap();
    let (previous_correction, previous_state) = reject_after_controller_commits(&mut group);

    // The controller committed the ordinary retry and the command did not run.
    // Their last publications occupy different slots at this full reset.
    group.reset();
    assert!(!group.process_f32(&[f32::NAN, 0.]).unwrap());
    let controller = ordinary_member::<CudaClosedLoopIntegrator>(&mut group, 0);
    let mut retained = [0.; 2];
    controller.download_correction(&mut retained).unwrap();
    assert_eq!(retained, previous_correction);
    controller.download_controller_state(&mut retained).unwrap();
    assert_eq!(retained, previous_state);
    let command = ordinary_member::<CudaCommandConditioning>(&mut group, 3);
    command.download_demanded(&mut retained).unwrap();
    assert_eq!(retained, previous_command);

    group.reset();
    check_cold_group_replay(&mut group);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn incomplete_member_resets_do_not_reenter_or_carry_across_processing() {
    let chain = reentry_nodes();
    let members = chain.len();
    let mut group = CudaExecutionGroup::new(0, chain).unwrap();
    assert!(group.process_f32(&[3.5, -4.]).unwrap());
    reject_after_controller_commits(&mut group);

    group.reset_member(0);
    group.reset_member(0);
    assert!(!group.process_f32(&[0.5, -1.]).unwrap());
    for index in 1..members {
        group.reset_member(index);
    }
    // The first reset collection was interrupted by a process callback.
    assert!(!group.process_f32(&[0.5, -1.]).unwrap());
    for index in 0..members {
        group.reset_member(index);
    }
    check_cold_group_replay(&mut group);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn incompatible_links_are_declined_before_replay() {
    for issue in 0..6 {
        let mut chain = nodes();
        match issue {
            0 => chain[6].stage = copy(3),
            1 => chain[2].inputs[0] = External,
            2 => chain[0].inputs[1] = Feedback { node: 6, port: 0 },
            3 => chain[2].outputs.push(true),
            4 => chain[1].inputs[0] = Link { node: 2, port: 0 },
            _ => chain[5].inputs[1] = Link { node: 3, port: 2 },
        }
        assert!(matches!(
            CudaExecutionGroup::new(0, chain),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS"]
fn grouped_controlled_extrapolation_preserves_copy_rows() {
    const ACTIVE: usize = 128;
    const FULL: usize = 192;
    let mut active_to_full = vec![0.25; FULL * ACTIVE];
    for (row, coefficients) in active_to_full
        .chunks_exact_mut(ACTIVE)
        .take(ACTIVE)
        .enumerate()
    {
        coefficients.fill(0.);
        coefficients[ACTIVE - 1 - row] = 1.;
    }
    let mut identity = vec![0.; FULL * FULL];
    for row in 0..FULL {
        identity[row * (FULL + 1)] = 1.;
    }
    let plan = VdmToPdmPlan::from_vdm_to_pdm_projections(
        ACTIVE,
        FULL,
        active_to_full.into(),
        [VdmToPdmProjection::new(FULL, identity.into()).unwrap()].into(),
    )
    .unwrap();
    assert_eq!(
        plan.extrapolation_storage(),
        VdmExtrapolationStorage::ControlledExtrapolation
    );

    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: copy(ACTIVE),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Projection(Box::new(
                    CudaMirrorProjection::vdm_to_pdm(0, &plan).unwrap(),
                )),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
        ],
    )
    .unwrap();
    let mut input = [1.0; ACTIVE];
    input[ACTIVE - 1] = -0.0;
    assert!(group.process_f32(&input).unwrap());
    let output = group.output(1, 0).unwrap();
    assert_eq!(output[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(&output[1..ACTIVE], &[1.0; ACTIVE - 1]);
    assert_eq!(
        &output[ACTIVE..],
        &[(ACTIVE - 1) as f32 * 0.25; FULL - ACTIVE]
    );

    // A directly copied finite coordinate can exceed the optimizer bound.
    // The grouped candidate is discarded, then the ordered stage publishes it.
    let large = 2.0_f32.powi(90);
    input.fill(0.0);
    input[ACTIVE - 1] = large;
    assert!(!group.process_f32(&input).unwrap());
    let projection = group
        .standalone(1)
        .unwrap()
        .downcast_mut::<CudaMirrorProjection>()
        .unwrap();
    projection.upload_input(&input).unwrap();
    assert!(projection.process().unwrap().is_complete());
    let mut output = [f32::NAN; FULL];
    projection.download_output(&mut output).unwrap();
    assert_eq!(output[0], large);
    assert_eq!(&output[1..ACTIVE], &[0.0; ACTIVE - 1]);
    assert_eq!(&output[ACTIVE..], &[large * 0.25; FULL - ACTIVE]);

    // The ordered sum of these finite terms overflows. Preserve the
    // classification and the preceding publication.
    projection.upload_input(&[f32::MAX; ACTIVE]).unwrap();
    assert!(matches!(
        projection.process(),
        Err(Error::VdmToPdm(VdmToPdmError::NonFiniteOutput))
    ));
    let mut retained = [f32::NAN; FULL];
    projection.download_output(&mut retained).unwrap();
    assert_eq!(retained, output);
    let mut roles = [0; FULL];
    projection.download_correction_role(&mut roles).unwrap();
    assert_eq!(roles, plan.correction_roles());

    // A new physical projection can no longer publish the completed VDM directly.
    let mut swapped = vec![0.; FULL * FULL];
    for i in 0..FULL {
        swapped[i * FULL + (FULL - 1 - i)] = 1.;
    }
    projection.replace_projection(&swapped).unwrap();
    projection.upload_input(&input).unwrap();
    projection.process().unwrap();
    projection.download_output(&mut retained).unwrap();
    output.reverse();
    assert_eq!(retained, output);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS"]
fn grouped_pupil_gemv_admits_finite_frames_and_retries_outside_its_bound() {
    const N: usize = 256;
    let matrix = (0..N * N)
        .map(|i| {
            let (row, col) = (i / N, i % N);
            if row == col {
                0.5
            } else if col == (row + 1) % N {
                -0.25
            } else {
                0.0
            }
        })
        .collect();
    let (plan, _, _) =
        DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
            output_count: N,
            input_count: N,
            input_schema: filtergraph_algorithms::schemas::PYRAMID_RECONSTRUCTION_PIXELS_V1.into(),
            reconstructor_schema: filtergraph_algorithms::schemas::PWFS_RECONSTRUCTOR_V1.into(),
            initial_reconstructor: Some(matrix),
            output_schema: schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
            coefficient_storage: "fp32".into(),
        })
        .unwrap()
        .into_parts();
    let filter_plan = BiquadCascadePlan::new(vec![1., 0.25, 0., -0.25, 0.], N, 1, 1).unwrap();
    let mut filter_reference = CudaBiquadCascade::new(0, &filter_plan).unwrap();
    let mut expected_filtered = [0.; N];
    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: copy(N),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Reconstructor(Box::new(
                    CudaPyramidReconstructor::pupil(0, &plan).unwrap(),
                )),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Biquad(Box::new(
                    CudaBiquadCascade::new(0, &filter_plan).unwrap(),
                )),
                inputs: vec![Link { node: 1, port: 0 }],
                outputs: vec![true],
            },
        ],
    )
    .unwrap();
    for frame in 0..4 {
        let input: Vec<_> = (0..N)
            .map(|i| (i as f32 - 61. + frame as f32) / 16.)
            .collect();
        let output: Vec<_> = (0..N)
            .map(|i| 0.5 * input[i] - 0.25 * input[(i + 1) % N])
            .collect();
        filter_reference.upload_input(&output).unwrap();
        filter_reference.process().unwrap();
        filter_reference
            .download_output(&mut expected_filtered)
            .unwrap();
        assert!(group.process_f32(&input).unwrap());
        assert_eq!(group.output(1, 0).unwrap(), output);
        assert_eq!(group.output(2, 0).unwrap(), expected_filtered);
    }
    let mut large = [0.; N];
    large[0] = 2.0_f32.powi(90);
    assert!(!group.process_f32(&large).unwrap());
    let fallback = group
        .standalone(1)
        .unwrap()
        .downcast_mut::<CudaPyramidReconstructor>()
        .unwrap();
    fallback.upload_input(&large).unwrap();
    assert!(fallback.process().unwrap().is_complete());
    let mut output = [0.0; N];
    fallback.download_output(&mut output).unwrap();
    let mut expected = [0.; N];
    expected[0] = large[0] * 0.5;
    expected[N - 1] = -large[0] * 0.25;
    assert_eq!(output, expected);

    // Downstream state from the rejected speculation must not advance.
    // Most coordinates have zero input here, so their retained section
    // history determines the ordinary result without rounding ambiguity.
    filter_reference.upload_input(&expected).unwrap();
    filter_reference.process().unwrap();
    filter_reference
        .download_output(&mut expected_filtered)
        .unwrap();
    let filter = group
        .standalone(2)
        .unwrap()
        .downcast_mut::<CudaBiquadCascade>()
        .unwrap();
    filter.upload_input(&output).unwrap();
    filter.process().unwrap();
    filter.download_output(&mut output).unwrap();
    assert_eq!(output, expected_filtered);
}

#[test]
#[ignore = "requires CUDA"]
fn group_readback_keeps_mixed_output_lengths_disjoint() {
    const N: usize = 257;
    let widths = [1, 31, 32, 33, 255, 256, 257, 257];
    let mut references = Vec::new();
    let mut nodes = vec![CudaGroupNode {
        stage: copy(N),
        inputs: vec![External],
        outputs: vec![false],
    }];
    for (port, width) in widths.into_iter().enumerate() {
        let mut matrix = vec![0.; N * width];
        for row in 0..width {
            matrix[row * N + (row + port) % N] = 1.;
        }
        let plan = VdmFeedbackToControllerPlan::from_vdm_to_controller_projections(
            N,
            [VdmToControllerProjection::new(width, matrix.into()).unwrap()].into(),
        )
        .unwrap();
        nodes.push(CudaGroupNode {
            stage: CudaGroupStage::Projection(Box::new(
                CudaMirrorProjection::vdm_feedback_to_controller(0, &plan).unwrap(),
            )),
            inputs: vec![Link { node: 0, port: 0 }],
            outputs: vec![true],
        });
        references.push(plan);
    }
    let left = widths.len() - 1;
    let right = widths.len();
    let sum = nodes.len();
    nodes.push(CudaGroupNode {
        stage: CudaGroupStage::Vector(Box::new(
            CudaVectorGraph::linear_combination(
                0,
                &VectorLinearCombinationPlan::new(N, 1.0, 0.25).unwrap(),
            )
            .unwrap(),
        )),
        inputs: vec![
            Link {
                node: left,
                port: 0,
            },
            Link {
                node: right,
                port: 0,
            },
        ],
        outputs: vec![true],
    });
    let mut group = CudaExecutionGroup::new(0, nodes).unwrap();
    for frame in 0..5 {
        let mut input: [f32; N] = std::array::from_fn(|i| (i + frame * N) as f32);
        input[frame] = -0.;
        assert!(group.process_f32(&input).unwrap());
        for (port, width) in widths.into_iter().enumerate() {
            let values = group.output(port + 1, 0).unwrap();
            assert_eq!(values.len(), width);
            // A projection can add to positive zero even for a one-hot row.
            // Use the algorithm's result, including the sign of exact zeros.
            let mut expected = vec![0.; width];
            references[port]
                .process(
                    &mut expected,
                    &mut filtergraph_algorithms::NoWorkspace,
                    &input,
                )
                .unwrap();
            for (value, reference) in values.iter().zip(expected) {
                assert_eq!(value.to_bits(), reference.to_bits());
            }
        }
        let left = group.output(left, 0).unwrap();
        let right = group.output(right, 0).unwrap();
        let combined = group.output(sum, 0).unwrap();
        for ((&combined, &left), &right) in combined.iter().zip(left).zip(right) {
            assert_eq!(combined, left + 0.25 * right);
        }
    }
    let mut invalid = [1.0; N];
    invalid[0] = f32::NAN;
    assert!(!group.process_f32(&invalid).unwrap());
    assert!(group.standalone(0).is_some());
    for node in 1..=sum {
        assert!(group.output(node, 0).is_none());
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn compact_pupil_ingress_matches_full_calibration_and_retains_fallback() {
    for parallel_sum in [false, true] {
        check_compact_pupil_ingress(parallel_sum);
    }
}

fn check_compact_pupil_ingress(parallel_sum: bool) {
    use filtergraph_algorithms::{
        ExecutionStrategy, IntermediateStorage, PixelCalibrationPlan, PyramidPixelError,
        PyramidPupilImageF32, PyramidPupilImageF32Configuration,
    };
    use filtergraph_cuda::{CudaHostGraph, CudaPyramidPupils};

    const IMAGE_PIXELS: usize = 30;
    const MASKED_PIXEL: usize = 2;
    const OUTSIDE_PUPILS: usize = 29;
    let mut flat = std::array::from_fn::<_, IMAGE_PIXELS, _>(|i| 1. + (i % 5) as f32 * 0.25);
    let mut background = std::array::from_fn::<_, IMAGE_PIXELS, _>(|i| (i % 3) as f32 * 0.5);
    for index in [MASKED_PIXEL, OUTSIDE_PUPILS] {
        flat[index] = f32::MAX;
        background[index] = 1.;
    }
    let calibration = PixelCalibrationPlan::new(flat, background).unwrap();
    let pupil = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: false,
        parallel_sum,
        minimum_mean_pupil_intensity: None,
        image_size: (6, 5),
        pupil_size: (2, 2),
        pupil_origins: vec![[2, 2], [0, 0], [0, 1], [2, 1]],
        pupil_mask: Some(vec![true, false, true, true]),
    })
    .unwrap();
    let prepare_group = |show_calibration, root_fanout, strategy| {
        let mut builder = CudaGraphBuilder::new(0).unwrap();
        let raw = builder.input_u16(IMAGE_PIXELS).unwrap();
        let calibrated = builder
            .pixel_calibration_u16_f32(&raw, &calibration)
            .unwrap();
        let link = Link { node: 0, port: 0 };
        let mut nodes = vec![
            CudaGroupNode {
                stage: CudaGroupStage::Calibration(Box::new(
                    builder.build_host(raw, calibrated).unwrap(),
                )),
                inputs: vec![External],
                outputs: vec![show_calibration],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Pupils(Box::new(
                    CudaPyramidPupils::image(0, pupil.plan()).unwrap(),
                )),
                inputs: vec![link],
                outputs: vec![true, true],
            },
        ];
        if root_fanout {
            nodes.push(CudaGroupNode {
                stage: copy(IMAGE_PIXELS),
                inputs: vec![link],
                outputs: vec![true],
            });
        }
        CudaExecutionGroup::with_options(
            0,
            nodes,
            filtergraph_cuda::CudaGroupOptions {
                strategy,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut compact = prepare_group(false, false, ExecutionStrategy::Auto);
    let mut forced = prepare_group(false, false, ExecutionStrategy::Materialized);
    assert_eq!(
        compact.detector_storage(),
        Some(IntermediateStorage::Compact)
    );
    assert_eq!(
        forced.detector_storage(),
        Some(IntermediateStorage::Materialized)
    );
    let mut full = prepare_group(true, false, ExecutionStrategy::Auto);
    let mut fanout = prepare_group(false, true, ExecutionStrategy::Auto);
    for graph in [&full, &fanout] {
        assert_eq!(
            graph.detector_storage(),
            Some(IntermediateStorage::Materialized)
        );
    }
    let mut frame = [0; IMAGE_PIXELS];
    let mut last = [Vec::new(), Vec::new()];
    for sample in 0..3 {
        for (index, value) in frame.iter_mut().enumerate() {
            *value = (index + 2 + sample) as u16;
        }
        frame[MASKED_PIXEL] = 1;
        frame[OUTSIDE_PUPILS] = [u16::MIN, 1, u16::MAX][sample];
        assert!(compact.process_u16(&frame).unwrap());
        assert!(forced.process_u16(&frame).unwrap());
        assert!(full.process_u16(&frame).unwrap());
        assert!(fanout.process_u16(&frame).unwrap());
        assert_eq!(compact.output(0, 0), None);
        assert_eq!(fanout.output(0, 0), None);
        let calibrated_image = full.output(0, 0).unwrap();
        assert_eq!(fanout.output(2, 0).unwrap(), calibrated_image);
        assert_eq!(
            calibrated_image[OUTSIDE_PUPILS],
            [-f32::MAX, 0., f32::INFINITY][sample]
        );
        for (port, expected) in last.iter_mut().enumerate() {
            let actual = compact.output(1, port).unwrap();
            assert_eq!(actual, full.output(1, port).unwrap());
            assert_eq!(actual, forced.output(1, port).unwrap());
            *expected = actual.to_vec();
        }
    }

    // A masked detector sample still participates in the ordered normalization.
    frame[MASKED_PIXEL] = 3;
    let mut worker = CudaGroupWorker::new(compact).unwrap();
    let mut loan = frame;
    assert!(
        worker
            .try_submit(filtergraph_algorithms::AlgorithmInput::U16(&loan))
            .unwrap()
    );
    loan.fill(0);
    assert_eq!(await_group(&mut worker).unwrap(), GroupCompletion::Retry);
    let Some(filtergraph_algorithms::AlgorithmInput::U16(retry)) = worker.retry_input() else {
        panic!("missing frame")
    };
    assert_eq!(retry, &frame);
    let frame = retry.to_vec();
    let mut compact = worker.into_retry_group().ok().unwrap();
    let calibrate = compact
        .standalone(0)
        .unwrap()
        .downcast_mut::<CudaHostGraph<u16, f32>>()
        .unwrap();
    let mut calibrated = [0.; IMAGE_PIXELS];
    calibrate.process(&frame, &mut calibrated).unwrap();
    let pupils = compact
        .standalone(1)
        .unwrap()
        .downcast_mut::<CudaPyramidPupils>()
        .unwrap();
    assert!(matches!(
        pupils.process_host(&calibrated, None),
        Err(Error::PyramidPixels(
            PyramidPixelError::NonFiniteInput { .. }
        ))
    ));
    let (mut pixels, mut mean) = ([0.; 12], [0.]);
    pupils.download_pupils(&mut pixels, &mut mean).unwrap();
    assert_eq!(pixels.as_slice(), &last[0]);
    assert_eq!(mean.as_slice(), &last[1]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn overlapping_pupil_mean_rejection_preserves_the_previous_gain_and_filter_state() {
    use filtergraph_algorithms::{
        PyramidPixelError, PyramidPupilImageF32, PyramidPupilImageF32Configuration,
    };
    use filtergraph_cuda::CudaPyramidPupils;

    const N: usize = 1024;
    let pupil = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        image_size: (64, 16),
        pupil_size: (16, 16),
        pupil_origins: vec![[0, 0], [16, 0], [32, 0], [48, 0]],
        pupil_mask: None,
        ordered_sum: true,
        parallel_sum: false,
        minimum_mean_pupil_intensity: None,
    })
    .unwrap();
    let filter = BiquadCascadePlan::new(vec![1., 0.25, 0., 0., 0.], N, 1, 1).unwrap();
    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: CudaGroupStage::Pupils(Box::new(
                    CudaPyramidPupils::image(0, pupil.plan()).unwrap(),
                )),
                inputs: vec![External],
                outputs: vec![false, true],
            },
            CudaGroupNode {
                stage: CudaGroupStage::Biquad(Box::new(
                    CudaBiquadCascade::new(0, &filter).unwrap(),
                )),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
        ],
    )
    .unwrap();
    let mut image = [2.0_f32.powi(-17); N];
    image[0] = 512.;
    assert!(group.process_f32(&image).unwrap());
    assert_eq!(group.output(1, 0).unwrap(), [0.; N]);
    assert_eq!(group.output(0, 1).unwrap(), [0.5]);
    // Each pixel times two is finite. Only the ordered sum rejects.
    image.fill(2.0_f32.powi(120));
    assert!(!group.process_f32(&image).unwrap());
    assert_eq!(group.output(1, 0), None);
    let pupils = group
        .standalone(0)
        .unwrap()
        .downcast_mut::<CudaPyramidPupils>()
        .unwrap();
    assert!(matches!(
        pupils.process_host(&image, None),
        Err(Error::PyramidPixels(PyramidPixelError::NonFiniteMean))
    ));
    image.fill(1.);
    pupils.process_host(&image, None).unwrap();
    let mut pixels = [0.; N];
    pupils.download_pupils(&mut pixels, &mut [0.]).unwrap();
    assert_eq!(pixels, [2.; N]);
    let stage = group
        .standalone(1)
        .unwrap()
        .downcast_mut::<CudaBiquadCascade>()
        .unwrap();
    stage.upload_input(&pixels).unwrap();
    stage.process().unwrap();
    let mut filtered = [0.; N];
    stage.download_output(&mut filtered).unwrap();
    assert_eq!(filtered, pixels);
}

#[test]
#[ignore = "requires a CUDA device"]
fn parallel_pupil_group_suppresses_low_flux_publication_and_recovers() {
    use filtergraph_algorithms::{
        AlgorithmInput, PyramidPixelError, PyramidPupilImageF32, PyramidPupilImageF32Configuration,
    };
    use filtergraph_cuda::CudaPyramidPupils;

    const N: usize = 260;
    let pupil = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        image_size: (4, 65),
        pupil_size: (1, 65),
        pupil_origins: vec![[0, 0], [1, 0], [2, 0], [3, 0]],
        pupil_mask: None,
        ordered_sum: false,
        parallel_sum: true,
        minimum_mean_pupil_intensity: Some(1.),
    })
    .unwrap();
    let filter = BiquadCascadePlan::new(vec![1., 0.25, 0., 0., 0.], N, 1, 1).unwrap();
    let prepare = || {
        CudaExecutionGroup::new(
            0,
            vec![
                CudaGroupNode {
                    stage: CudaGroupStage::Pupils(Box::new(
                        CudaPyramidPupils::image(0, pupil.plan()).unwrap(),
                    )),
                    inputs: vec![External],
                    outputs: vec![false, true],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Biquad(Box::new(
                        CudaBiquadCascade::new(0, &filter).unwrap(),
                    )),
                    inputs: vec![Link { node: 0, port: 0 }],
                    outputs: vec![true],
                },
            ],
        )
        .unwrap()
    };
    let mut group = prepare();
    assert!(group.process_f32(&[2.; N]).unwrap());
    assert!(group.process_f32(&[4.; N]).unwrap());
    assert_eq!(group.output(1, 0).unwrap(), [2.; N]);

    // The tentative group state and output are withheld for a frame
    // at the floor, even when the downstream candidate was finite.
    for intensity in [0., 1., -2.] {
        assert!(matches!(
            group.process_publication(AlgorithmInput::F32(&[intensity; N])),
            Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
        ));
        assert!(!group.uses_standalone());
        assert_eq!(group.output(0, 1), None);
        assert_eq!(group.output(1, 0), None);
    }
    assert!(
        group
            .process_publication(AlgorithmInput::F32(&[8.; N]))
            .unwrap()
    );
    assert_eq!(group.output(0, 1).unwrap(), [8.]);
    assert_eq!(group.output(1, 0).unwrap(), [2.5; N]);

    let (ready, events) = std::sync::mpsc::sync_channel(1);
    let mut worker = CudaGroupWorker::with_notification(prepare(), move || {
        ready.try_send(()).unwrap();
    })
    .unwrap();
    let receive = || {
        events
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap()
    };
    assert!(worker.try_submit(AlgorithmInput::F32(&[4.; N])).unwrap());
    receive();
    assert_eq!(
        worker.try_complete(|| true).unwrap().unwrap(),
        GroupCompletion::Published
    );
    assert!(worker.try_submit(AlgorithmInput::F32(&[1.; N])).unwrap());
    receive();
    assert!(matches!(
        worker.try_complete(|| true),
        Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
    ));
    assert!(worker.output(1, 0).is_none());
    assert!(worker.try_submit(AlgorithmInput::F32(&[8.; N])).unwrap());
    receive();
    assert_eq!(
        worker.try_complete(|| true).unwrap().unwrap(),
        GroupCompletion::Published
    );
    assert_eq!(worker.output(1, 0).unwrap(), [2.; N]);

    // Explicit sequential retry must still reproduce the rejecting node.
    group.reset();
    assert!(group.process_f32(&[2.; N]).unwrap());
    assert!(group.process_f32(&[4.; N]).unwrap());
    assert!(!group.process_f32(&[1.; N]).unwrap());
    assert_eq!(group.output(0, 1), None);
    assert_eq!(group.output(1, 0), None);
    let pupils = ordinary_member::<CudaPyramidPupils>(&mut group, 0);
    assert!(matches!(
        pupils.process_host(&[1.; N], None),
        Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
    ));
    let (mut pixels, mut mean) = ([0.; N], [0.]);
    pupils.download_pupils(&mut pixels, &mut mean).unwrap();
    assert_eq!((pixels, mean), ([2.; N], [4.]));
    pupils.process_host(&[8.; N], None).unwrap();
    pupils.download_pupils(&mut pixels, &mut mean).unwrap();
    assert_eq!((pixels, mean), ([2.; N], [8.]));
    let stage = ordinary_member::<CudaBiquadCascade>(&mut group, 1);
    stage.upload_input(&pixels).unwrap();
    stage.process().unwrap();
    let mut filtered = [0.; N];
    stage.download_output(&mut filtered).unwrap();
    assert_eq!(filtered, [2.5; N]);

    group.reset();
    assert!(!group.uses_standalone());
    assert!(group.process_f32(&[2.; N]).unwrap());
    assert_eq!(group.output(0, 1).unwrap(), [2.]);
    assert_eq!(group.output(1, 0).unwrap(), [0.; N]);
    assert!(group.process_f32(&[4.; N]).unwrap());
    assert_eq!(group.output(1, 0).unwrap(), [2.; N]);

    // Acceptance flips the candidate slot, so the two withdrawals exercise
    // reset from both slot parities.
    let mut rejected_after_reset = [false; 2];
    for rejected in &mut rejected_after_reset {
        assert!(matches!(
            group.process_publication(AlgorithmInput::F32(&[1.; N])),
            Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
        ));
        assert!(group.pupil_rejected());
        group.reset();
        *rejected = group.pupil_rejected();
        assert_eq!(group.output(0, 1), None);
        assert!(group.process_f32(&[2.; N]).unwrap());
        assert_eq!(group.output(0, 1).unwrap(), [2.]);
        assert_eq!(group.output(1, 0).unwrap(), [0.; N]);
    }
    assert_eq!(rejected_after_reset, [false; 2]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS"]
fn bounded_pupil_gemv_preserves_floor_gain_and_downstream_results() {
    use filtergraph_algorithms::{
        AlgorithmInput, PixelCalibrationPlan, PyramidPixelError, PyramidPupilImageF32,
        PyramidPupilImageF32Configuration,
    };
    use filtergraph_cuda::CudaPyramidPupils;

    const PIXELS: usize = 4 * 65;
    const SELECTED: usize = 4 * 64;
    const RECONSTRUCTED: usize = 128;
    const FLOOR: f32 = 1.5;
    let mut flat = [1.0 / 8_388_608.0; PIXELS];
    let mut background = [-12_582_911.0; PIXELS];
    flat[..2].copy_from_slice(&[0.5, -0.5]);
    background[..2].copy_from_slice(&[0.0, 3.0]);
    let calibration = PixelCalibrationPlan::new(flat, background).unwrap();
    let mut matrix = vec![0.0; RECONSTRUCTED * SELECTED];
    for i in 0..RECONSTRUCTED {
        matrix[i * SELECTED + i] = 1.0;
    }
    let reconstruction =
        DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
            input_count: SELECTED,
            input_schema: filtergraph_algorithms::schemas::PYRAMID_RECONSTRUCTION_PIXELS_V1.into(),
            reconstructor_schema: filtergraph_algorithms::schemas::PWFS_RECONSTRUCTOR_V1.into(),
            output_count: RECONSTRUCTED,
            initial_reconstructor: Some(matrix),
            output_schema: schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
            coefficient_storage: "fp32".into(),
        })
        .unwrap();
    let filter = BiquadCascadePlan::new(vec![1., 0.25, 0., 0., 0.], RECONSTRUCTED, 1, 1).unwrap();
    let prepare = |minimum_mean_pupil_intensity| {
        let mut builder = CudaGraphBuilder::new(0).unwrap();
        let raw = builder.input_u16(PIXELS).unwrap();
        let calibrated = builder
            .pixel_calibration_u16_f32(&raw, &calibration)
            .unwrap();
        let pupils = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
            image_size: (4, 65),
            pupil_size: (1, 64),
            pupil_origins: vec![[0, 0], [1, 0], [2, 0], [3, 0]],
            pupil_mask: None,
            ordered_sum: false,
            parallel_sum: true,
            minimum_mean_pupil_intensity,
        })
        .unwrap();
        CudaExecutionGroup::new(
            0,
            vec![
                CudaGroupNode {
                    stage: CudaGroupStage::Calibration(Box::new(
                        builder.build_host(raw, calibrated).unwrap(),
                    )),
                    inputs: vec![External],
                    outputs: vec![false],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Pupils(Box::new(
                        CudaPyramidPupils::image(0, pupils.plan()).unwrap(),
                    )),
                    inputs: vec![Link { node: 0, port: 0 }],
                    outputs: vec![true, true],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Reconstructor(Box::new(
                        CudaPyramidReconstructor::pupil(0, reconstruction.plan()).unwrap(),
                    )),
                    inputs: vec![Link { node: 1, port: 0 }],
                    outputs: vec![true],
                },
                CudaGroupNode {
                    stage: copy(RECONSTRUCTED),
                    inputs: vec![Link { node: 2, port: 0 }],
                    outputs: vec![false],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Biquad(Box::new(
                        CudaBiquadCascade::new(0, &filter).unwrap(),
                    )),
                    inputs: vec![Link { node: 3, port: 0 }],
                    outputs: vec![true],
                },
            ],
        )
        .unwrap()
    };
    let mut bounded = prepare(Some(FLOOR));
    let mut validated = prepare(None);
    let frame = |sample| {
        let mut frame = [sample; PIXELS];
        frame[..2].copy_from_slice(&[3, 0]);
        frame
    };
    let check =
        |bounded: &mut CudaExecutionGroup, validated: &mut CudaExecutionGroup, input: &[u16]| {
            assert!(
                bounded
                    .process_publication(AlgorithmInput::U16(input))
                    .unwrap()
            );
            assert!(validated.process_u16(input).unwrap());
            for (node, port) in [(1, 0), (1, 1), (2, 0), (4, 0)] {
                assert_eq!(bounded.output(node, port), validated.output(node, port));
            }
            assert_eq!(
                bounded.output(2, 0).unwrap(),
                &bounded.output(1, 0).unwrap()[..RECONSTRUCTED],
            );
        };

    // Uniformly chosen ADC codes yield the adjacent FP32 means around
    // the inclusive floor after rounding the full reduction.
    check(&mut bounded, &mut validated, &frame(2));
    assert_eq!(bounded.output(1, 1).unwrap(), [FLOOR.next_up()]);
    assert_eq!(bounded.output(4, 0).unwrap(), [0.0; RECONSTRUCTED]);
    let mut unbounded_mean = prepare(None);
    for (sample, mean) in [(0, FLOOR.next_down()), (1, FLOOR)] {
        assert!(unbounded_mean.process_u16(&frame(sample)).unwrap());
        assert_eq!(unbounded_mean.output(1, 1).unwrap(), [mean]);
        assert!(matches!(
            bounded.process_publication(AlgorithmInput::U16(&frame(sample))),
            Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
        ));
        assert!(bounded.pupil_rejected());
        assert!(!bounded.uses_standalone());
        assert_eq!(bounded.output(4, 0), None);
    }

    // Replace two modest positive samples by large opposite-sign samples
    // with the same sum. The previous accepted gain governs both products.
    let mut cancellation = frame(2);
    cancellation[..2].copy_from_slice(&[u16::MAX, u16::MAX - 3]);
    check(&mut bounded, &mut validated, &cancellation);
    assert_eq!(bounded.output(1, 1).unwrap(), [FLOOR.next_up()]);
    assert_eq!(
        bounded.output(2, 0).unwrap()[0],
        (0.5 * f32::from(u16::MAX)) * (1.0 / FLOOR.next_up())
    );
    assert!(!bounded.pupil_rejected());

    bounded.reset();
    validated.reset();
    check(&mut bounded, &mut validated, &cancellation);
    assert_eq!(bounded.output(4, 0).unwrap(), [0.0; RECONSTRUCTED]);
}

fn await_group(worker: &mut CudaGroupWorker) -> Result<GroupCompletion, Error> {
    let start = std::time::Instant::now();
    loop {
        if let Some(result) = worker.try_complete(|| true)? {
            return Ok(result);
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn worker_discards_late_frames_without_advancing_feedback_or_slew() {
    use filtergraph_algorithms::AlgorithmInput::F32;
    let mut reference = CudaExecutionGroup::new(0, nodes()).unwrap();
    let mut worker = CudaGroupWorker::new(CudaExecutionGroup::new(0, nodes()).unwrap()).unwrap();
    assert!(worker.try_complete(|| true).is_err());
    assert!(worker.try_submit(F32(&[1.])).is_err());
    for frame in 0..16 {
        if frame == 9 {
            reference.reset();
            assert!(worker.try_reset().unwrap());
            assert!(worker.output(3, 0).is_none());
        }
        let mut input = [frame as f32 - 4., 4. - frame as f32];
        let original = input;
        assert!(worker.try_submit(F32(&input)).unwrap());
        input.fill(f32::NAN);
        assert!(worker.output(3, 0).is_none());
        assert!(!worker.try_submit(F32(&input)).unwrap());
        assert!(!worker.try_reset().unwrap());
        if frame == 3 {
            // The acceptance window closed after submission. Only the poll
            // which observes the completion may make the final decision.
            let mut called = false;
            let start = std::time::Instant::now();
            loop {
                let completion = worker
                    .try_complete(|| {
                        called = true;
                        false
                    })
                    .unwrap();
                if let Some(result) = completion {
                    assert!(called);
                    assert_eq!(result, GroupCompletion::Discarded);
                    assert!(worker.output(3, 0).is_none());
                    break;
                }
                assert!(!called);
                assert!(start.elapsed() < std::time::Duration::from_secs(30));
                std::thread::yield_now();
            }
        } else if matches!(frame, 0 | 2 | 5 | 6 | 9 | 12) {
            worker.expire();
            worker.expire();
            assert!(!worker.try_submit(F32(&input)).unwrap());
            assert_eq!(
                await_group(&mut worker).unwrap(),
                GroupCompletion::Discarded
            );
            assert!(worker.output(3, 0).is_none());
        } else {
            assert!(reference.process_f32(&original).unwrap());
            assert_eq!(
                await_group(&mut worker).unwrap(),
                GroupCompletion::Published
            );
            for (node, port) in [(0, 0), (0, 1), (3, 0), (5, 0), (6, 0)] {
                assert_eq!(
                    worker.output(node, port).unwrap(),
                    reference.output(node, port).unwrap()
                );
            }
        }
    }
    assert!(worker.try_submit(F32(&[f32::NAN, 1.])).unwrap());
    assert_eq!(await_group(&mut worker).unwrap(), GroupCompletion::Retry);
    assert!(worker.output(3, 0).is_none());
    let Some(F32(retry)) = worker.retry_input() else {
        panic!("missing input")
    };
    assert!(retry[0].is_nan());
    assert_eq!(retry[1], 1.);
    assert!(worker.into_retry_group().ok().unwrap().uses_standalone());
}

#[test]
#[ignore = "requires a CUDA device"]
fn worker_teardown_with_outstanding_input() {
    for _ in 0..4 {
        let group = CudaExecutionGroup::new(
            0,
            vec![
                CudaGroupNode {
                    stage: copy(2048),
                    inputs: vec![External],
                    outputs: vec![false],
                },
                CudaGroupNode {
                    stage: copy(2048),
                    inputs: vec![Link { node: 0, port: 0 }],
                    outputs: vec![true],
                },
            ],
        )
        .unwrap();
        let mut worker = CudaGroupWorker::new(group).unwrap();
        assert!(
            worker
                .try_submit(filtergraph_algorithms::AlgorithmInput::F32(&[2.; 2048]))
                .unwrap()
        );
        drop(worker);
    }
}

fn selection(plan: &filtergraph_algorithms::PixelSelectionPlan<f32>) -> CudaGroupStage {
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(plan.image_extent()).unwrap();
    let selected = builder.pixel_selection_f32(&input, plan).unwrap();
    CudaGroupStage::Selection(Box::new(builder.build_host(input, selected).unwrap()))
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_selection_preserves_order_padding_and_fanout() {
    use filtergraph_algorithms::PixelSelectionPlan;

    // The first selection skips the prefix and row padding. Only the second
    // is an identity. Its output feeds another gather and a visible tap.
    let mut nodes = Vec::new();
    for (i, plan) in [
        PixelSelectionPlan::with_layout((2, 2), [true; 4], 3, 1).unwrap(),
        PixelSelectionPlan::new((2, 2), [true; 4]).unwrap(),
        PixelSelectionPlan::new((2, 2), [false, true, true, false]).unwrap(),
    ]
    .iter()
    .enumerate()
    {
        nodes.push(CudaGroupNode {
            stage: selection(plan),
            inputs: vec![if i == 0 {
                External
            } else {
                Link {
                    node: i - 1,
                    port: 0,
                }
            }],
            outputs: vec![true],
        });
    }
    let mut group = CudaExecutionGroup::new(0, nodes).unwrap();
    for i in [1., 7.] {
        assert!(
            group
                .process_f32(&[f32::NAN, i, 2., f32::INFINITY, 3., 4.])
                .unwrap()
        );
        assert_eq!(group.output(0, 0).unwrap(), [i, 2., 3., 4.]);
        assert_eq!(group.output(1, 0).unwrap(), [i, 2., 3., 4.]);
        assert_eq!(group.output(2, 0).unwrap(), [2., 3.]);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn selected_pixels_integrate_only_once_across_rejection_and_reset() {
    use filtergraph_algorithms::{LeakyIntegratorError, LeakyIntegratorPlan, PixelSelectionPlan};
    use filtergraph_cuda::CudaLeakyIntegrator;

    let mask = PixelSelectionPlan::new((1, 2), [true; 2]).unwrap();
    let plan = LeakyIntegratorPlan::new(2., 0.5).unwrap();
    for (invalid, expected) in [
        (f32::NAN, LeakyIntegratorError::NonFiniteInput),
        (f32::MAX, LeakyIntegratorError::NonFiniteOutput),
    ] {
        let integrator = CudaLeakyIntegrator::new(0, &plan, 2, 4.).unwrap();
        let mut group = CudaExecutionGroup::new(
            0,
            vec![
                CudaGroupNode {
                    stage: selection(&mask),
                    inputs: vec![External],
                    outputs: vec![false],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Leaky(Box::new(integrator)),
                    inputs: vec![Link { node: 0, port: 0 }],
                    outputs: vec![true],
                },
            ],
        )
        .unwrap();
        for _ in 0..2 {
            group.reset();
            for output in [[4., 6.], [4., 7.], [4., 7.5]] {
                assert!(group.process_f32(&[1., 2.]).unwrap());
                assert_eq!(group.output(1, 0).unwrap(), output);
            }
        }
        // The host retries in declaration order. No candidate is visible,
        // and the valid first lane of the rejected frame must not advance.
        let bad = [3., invalid];
        assert!(!group.process_f32(&bad).unwrap());
        assert!(group.output(1, 0).is_none());
        let standalone = group
            .standalone(1)
            .unwrap()
            .downcast_mut::<CudaLeakyIntegrator>()
            .unwrap();
        standalone.upload_input(&bad).unwrap();
        assert!(matches!(standalone.process(), Err(Error::LeakyIntegrator(e)) if e == expected));
        let mut output = [0.; 2];
        standalone.download_output(&mut output).unwrap();
        assert_eq!(output, [4., 7.5]);
        standalone.upload_input(&[0.; 2]).unwrap();
        standalone.process().unwrap();
        standalone.download_output(&mut output).unwrap();
        assert_eq!(output, [2., 3.75]);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn leaky_prefix_advances_once_on_retry_and_never_on_expiry() {
    use filtergraph_algorithms::{AlgorithmInput, LeakyIntegratorPlan};
    use filtergraph_cuda::CudaLeakyIntegrator;

    let node = |gain, pole, input| {
        let plan = LeakyIntegratorPlan::new(gain, pole).unwrap();
        let device = CudaLeakyIntegrator::new(0, &plan, 2, 0.).unwrap();
        CudaGroupNode {
            stage: CudaGroupStage::Leaky(Box::new(device)),
            inputs: vec![input],
            outputs: vec![true],
        }
    };
    let nodes = vec![
        node(1., 1., External),
        node(2., 0., Link { node: 0, port: 0 }),
    ];
    let group = CudaExecutionGroup::new(0, nodes).unwrap();
    let mut worker = CudaGroupWorker::new(group).unwrap();
    for (input, result) in [
        ([1., 2.], GroupCompletion::Published),
        ([3., 4.], GroupCompletion::Discarded),
        ([1., 1.], GroupCompletion::Published),
        ([f32::MAX, 1.], GroupCompletion::Retry),
    ] {
        assert!(worker.try_submit(AlgorithmInput::F32(&input)).unwrap());
        if result == GroupCompletion::Discarded {
            worker.expire();
        }
        assert_eq!(await_group(&mut worker).unwrap(), result);
    }
    // The second node overflowed. The first has not yet committed that input.
    let mut group = worker.into_retry_group().ok().unwrap();
    let prefix = group
        .standalone(0)
        .unwrap()
        .downcast_mut::<CudaLeakyIntegrator>()
        .unwrap();
    let mut output = [0.; 2];
    prefix.download_output(&mut output).unwrap();
    assert_eq!(output, [2., 3.]);
    prefix.upload_input(&[f32::MAX, 1.]).unwrap();
    prefix.process().unwrap();
    prefix.download_output(&mut output).unwrap();
    assert_eq!(output, [f32::MAX, 4.]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn nonfinite_dense_sample_preserves_captured_history_and_replays() {
    use filtergraph_algorithms::{
        AlgorithmInput::F32, GemvError, LeakyIntegratorPlan, PixelSelectionPlan,
    };
    use filtergraph_cuda::CudaLeakyIntegrator;

    let build = |tap| {
        let mask = PixelSelectionPlan::new((1, 3), [true, false, true]).unwrap();
        let plan = LeakyIntegratorPlan::new(1., 1.).unwrap();
        CudaExecutionGroup::new(
            0,
            vec![
                CudaGroupNode {
                    stage: selection(&mask),
                    inputs: vec![External],
                    outputs: vec![tap],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Dense(Box::new(dense())),
                    inputs: vec![Link { node: 0, port: 0 }],
                    outputs: vec![true],
                },
                CudaGroupNode {
                    stage: CudaGroupStage::Leaky(Box::new(
                        CudaLeakyIntegrator::new(0, &plan, 2, 0.).unwrap(),
                    )),
                    inputs: vec![Link { node: 1, port: 0 }],
                    outputs: vec![true],
                },
            ],
        )
        .unwrap()
    };
    let good = [1., f32::NAN, 4.];
    let mut group = build(false);
    for (i, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let invalid = [bad, 2., 1.];
        for publish in [
            CudaExecutionGroup::process_publication,
            CudaExecutionGroup::process_members,
        ] {
            assert!(matches!(
                publish(&mut group, F32(&invalid)),
                Err(Error::Reconstruction(GemvError::NonFiniteInput))
            ));
            assert_eq!(group.rejected_member(), Some(1));
            assert!(!group.uses_standalone());
            assert_eq!(group.output(1, 0), None);
            assert_eq!(group.output(2, 0), None);
        }
        assert!(group.process_publication(F32(&good)).unwrap());
        assert_eq!(group.rejected_member(), None);
        let n = (i + 1) as f32;
        assert_eq!(group.output(2, 0).unwrap(), [2. * n, 4. * n]);
    }
    // A finite input with an overflowing matrix product remains a process error.
    assert!(
        !group
            .process_publication(F32(&[f32::MAX, 1., f32::MAX]))
            .unwrap()
    );
    assert!(group.uses_standalone());
    assert_eq!(group.rejected_member(), None);

    // Atomic publication withdraws the visible selection tap as well.
    // Sequential members need ordinary replay for this visible prefix.
    let mut members = build(true);
    assert!(!members.process_members(F32(&[1., 2., f32::NAN])).unwrap());
    assert!(members.uses_standalone());
    let mut worker = CudaGroupWorker::new(build(true)).unwrap();
    for i in 1..=2 {
        assert!(worker.try_submit(F32(&good)).unwrap());
        assert_eq!(
            await_group(&mut worker).unwrap(),
            GroupCompletion::Published
        );
        assert_eq!(worker.output(2, 0).unwrap(), [2. * i as f32, 4. * i as f32]);
        assert!(worker.try_submit(F32(&[1., 2., f32::NAN])).unwrap());
        assert!(matches!(
            await_group(&mut worker),
            Err(Error::Reconstruction(GemvError::NonFiniteInput))
        ));
        assert_eq!(worker.output(0, 0), None);
        assert_eq!(worker.output(1, 0), None);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn progressive_controller_keeps_private_feedback_across_drops_and_rejections() {
    use filtergraph_algorithms::{
        PyramidRowReconstructorF32, PyramidRowReconstructorF32Configuration, SampleMetadata,
    };
    use filtergraph_cuda::CudaProgressiveReadout;
    let rows = PyramidRowReconstructorF32::prepare(PyramidRowReconstructorF32Configuration {
        image_size: (2, 2),
        row_block_rows: 1,
        pupil_size: (1, 1),
        pupil_origins: vec![[0, 0], [0, 1], [1, 0], [1, 1]],
        pupil_mask: None,
        reconstructed_count: 2,
        initial_reconstructor: Some(vec![1., 1., 1., 1., -1., -1., -1., -1.]),
        reconstructed_schema: schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
    })
    .unwrap();
    let sensor = || CudaProgressiveReadout::pyramid_rows(0, rows.plan()).unwrap();
    for visible in [true, false] {
        let mut stages = nodes();
        stages.pop();
        stages[5].outputs[0] = false;
        let mut group =
            CudaExecutionGroup::new_progressive(0, stages, Box::new(sensor()), visible).unwrap();
        let mut reference = CudaExecutionGroup::new(0, nodes()).unwrap();
        let mut reader = sensor();
        let mut tap = [-99.; 2];
        let mut expected = [0.; 2];
        assert!(group.process_f32(&[1., 1.]).is_err());
        let mut clipped = false;
        for frame in 0..12 {
            if frame == 8 {
                group.reset();
                reference.reset();
                reader.reset().unwrap();
                assert!(group.output(3, 0).is_none());
            }
            let previous = group.output(3, 0).map(<[f32]>::to_vec);
            for row in 0..2 {
                if frame == 4 && row == 1 {
                    continue;
                }
                let sample = Some(SampleMetadata::new(frame, row).with_terminal(row == 1));
                let value = if (frame, row) == (2, 0) || (frame, row) == (6, 1) {
                    f32::NAN
                } else {
                    (frame + 1) as f32
                };
                if frame == 10 && row == 1 {
                    group.abandon_sample();
                    reader.abandon_sample();
                }
                let before = tap;
                let result = group.process_progressive(&[value; 2], sample, &mut tap, None);
                let direct = reader.process(&[value; 2], sample, &mut expected);
                if matches!(frame, 2 | 6) && row == 1 {
                    assert!(matches!(result, Err(Error::PyramidPixels(_))));
                    assert!(matches!(direct, Err(Error::PyramidPixels(_))));
                } else {
                    let report = result.unwrap();
                    assert_eq!(report, direct.unwrap());
                    assert_eq!(report.is_complete(), row == 1 && frame != 10);
                    if report.is_complete() {
                        assert!(reference.process_f32(&expected).unwrap());
                        assert_eq!(tap, if visible { expected } else { before });
                        assert_eq!(group.output(0, 1), reference.output(0, 1));
                        assert_eq!(group.output(3, 0), reference.output(3, 0));
                        assert!(group.output(5, 0).is_none());
                        clipped |= reference.output(5, 0).unwrap() != [0.; 2];
                        continue;
                    }
                }
                assert_eq!(tap, before);
                assert_eq!(group.output(3, 0), previous.as_deref());
                assert!(!group.uses_standalone());
            }
        }
        assert!(clipped, "fixture must exercise nonzero feedback");
        assert!(CudaGroupWorker::new(group).is_err());
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn bad_shape_request_does_not_retire_capture_or_hide_earlier_overflow() {
    use filtergraph_algorithms::{
        AlgorithmInput::F32, VdmShapeOffsetPlan, VectorLinearCombinationError,
    };
    use filtergraph_cuda::CudaVdmShapeOffset;

    let identity = [1., 0., 0., 1.];
    let plan = VdmShapeOffsetPlan::new(2, 2, 2, &identity, &identity, &[f32::MAX, 1.]).unwrap();
    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: CudaGroupStage::Shape(Box::new(CudaVdmShapeOffset::new(0, &plan).unwrap())),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: copy(2),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
        ],
    )
    .unwrap();
    for publish in [
        CudaExecutionGroup::process_members,
        CudaExecutionGroup::process_publication,
    ] {
        assert!(matches!(
            publish(&mut group, F32(&[0., f32::NAN])),
            Err(Error::Vector(VectorLinearCombinationError::NonFiniteInput))
        ));
        assert_eq!(group.rejected_member(), Some(0));
        assert_eq!(group.output(1, 0), None);
        assert!(publish(&mut group, F32(&[-f32::MAX, 1.])).unwrap());
        assert_eq!(group.output(1, 0).unwrap(), [0., 2.]);
    }
    assert!(
        !group
            .process_publication(F32(&[f32::MAX, f32::NAN]))
            .unwrap()
    );
    assert!(group.uses_standalone());
    assert_eq!(group.rejected_member(), None);
}
