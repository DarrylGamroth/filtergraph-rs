#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    ClosedLoopCorrectionPlan, ScalarOrVector, TipTiltCommandF32Configuration,
    VdmFeedbackToControllerPlan, VdmToControllerProjection,
};
use filtergraph_cuda::{
    CudaClosedLoopIntegrator, CudaCommandConditioning, CudaExecutionGroup, CudaGraphBuilder,
    CudaGroupInput::{External, Feedback, Link},
    CudaGroupNode, CudaGroupStage, CudaMirrorProjection, Error,
};

fn controller() -> CudaClosedLoopIntegrator {
    let plan = ClosedLoopCorrectionPlan::new(0.5, 0.75, 0.5, 2).unwrap();
    CudaClosedLoopIntegrator::new(0, &plan).unwrap()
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
            inputs: vec![External, Feedback { node: 2, port: 0 }],
            outputs: vec![true, true],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Command(Box::new(command())),
            inputs: vec![Link { node: 0, port: 0 }],
            outputs: vec![true, false],
        },
        CudaGroupNode {
            stage: CudaGroupStage::Projection(Box::new(projection())),
            inputs: vec![Link { node: 1, port: 1 }],
            outputs: vec![true],
        },
        CudaGroupNode {
            stage: copy(2),
            inputs: vec![Link { node: 2, port: 0 }],
            outputs: vec![true],
        },
    ]
}

#[test]
#[ignore = "requires a CUDA device"]
fn grouped_feedback_and_slew_match_sequential_replay_across_reset_and_rejection() {
    let mut group = CudaExecutionGroup::new(0, nodes()).unwrap();
    let mut reference = controller();
    let mut limiter = command();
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
        limiter.upload_requested(&expected).unwrap();
        limiter.process().unwrap();
        limiter.download_demanded(&mut demanded).unwrap();
        limiter.download_constraint_feedback(&mut feedback).unwrap();
        assert_ne!(feedback, [0.; 2]);
        assert!(group.process_f32(&input).unwrap());
        assert_eq!(group.output(0, 0).unwrap(), expected);
        assert_eq!(group.output(0, 1).unwrap(), expected_state);
        assert_eq!(group.output(1, 0).unwrap(), demanded);
        assert!(group.output(1, 1).is_none());
        assert_eq!(group.output(2, 0).unwrap(), feedback);
        assert_eq!(group.output(3, 0).unwrap(), feedback);
        assert!(group.standalone(0).is_none());
    }
    assert!(!group.process_f32(&[f32::NAN, 0.]).unwrap());
    assert!(group.output(1, 0).is_none());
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
        .standalone(1)
        .unwrap()
        .downcast_mut::<CudaCommandConditioning>()
        .unwrap();
    retained.download_demanded(&mut previous).unwrap();
    assert_eq!(previous, demanded);
    assert!(!group.process_f32(&[0.; 2]).unwrap());
}

#[test]
#[ignore = "requires a CUDA device"]
fn incompatible_links_are_declined_before_replay() {
    for issue in 0..5 {
        let mut chain = nodes();
        match issue {
            0 => chain[3].stage = copy(3),
            1 => chain[2].inputs[0] = External,
            2 => chain[0].inputs[1] = Feedback { node: 3, port: 0 },
            3 => chain[2].outputs.push(true),
            _ => chain[1].inputs[0] = Link { node: 2, port: 0 },
        }
        assert!(matches!(
            CudaExecutionGroup::new(0, chain),
            Err(Error::Invalid(_))
        ));
    }
}
