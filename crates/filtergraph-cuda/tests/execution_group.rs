#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    BiquadCascadePlan, ClosedLoopCorrectionPlan, DenseVectorReconstructorF32,
    DenseVectorReconstructorF32Configuration, ScalarOrVector, TipTiltCommandF32Configuration,
    VdmFeedbackToControllerPlan, VdmToControllerProjection, VectorLinearCombinationPlan, schemas,
};
use filtergraph_cuda::{
    CudaBiquadCascade, CudaClosedLoopIntegrator, CudaCommandConditioning,
    CudaDenseVectorReconstructor, CudaExecutionGroup, CudaGraphBuilder,
    CudaGroupInput::{External, Feedback, Link},
    CudaGroupNode, CudaGroupStage, CudaMirrorProjection, CudaVectorGraph, Error,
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
        reconstructor_schema: schemas::SCC_RECONSTRUCTOR_V1.into(),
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
