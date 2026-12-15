#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, VdmShapeOffsetPlan,
    VdmShapeOffsetPlanError as PlanFailure, VectorLinearCombinationError as Failure,
};
use filtergraph_cuda::{CudaVdmShapeOffset, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn shape_offset_publishes_the_physical_shape_used_for_the_active_command() {
    let completion = [0.5, 0.5, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    let inverse = [
        1.0, 0.0, 2.0, 3.0, -1.0, 0.5, -2.0, 0.25, 1.0, 9.0, 8.0, 7.0,
    ];
    let initial_shape = [0.5, -2.0, 1.0];
    let plan = VdmShapeOffsetPlan::new(2, 4, 3, &completion, &inverse, &initial_shape).unwrap();
    let mut graph = CudaVdmShapeOffset::new(0, &plan).unwrap();
    let mut output = [71.0; 2];
    let mut current = [72.0; 3];
    let requested = [1.0, 2.0];
    let requested_address = graph.requested_device_address();
    assert_ne!(requested_address, 0);
    assert!(graph.output_device_address().is_err());
    assert!(graph.download_output(&mut output).is_err());
    assert!(graph.download_current_offset(&mut current).is_err());
    assert_eq!(output, [71.0; 2]);
    assert_eq!(current, [72.0; 3]);

    graph.upload_requested(&requested).unwrap();
    assert_eq!(graph.process().unwrap(), AlgorithmProcessResult::complete());
    let initial_address = graph.output_device_address().unwrap();
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output, [0.5, 6.0]);
    assert_eq!(current, initial_shape);

    let shape = [1.0, 2.0, -0.0];
    let completion = [1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0];
    let inverse = [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0];
    graph.replace_shape_offset(&shape).unwrap();
    graph.replace_completion(&completion).unwrap();
    graph.replace_inverse(&inverse).unwrap();
    assert!(matches!(
        graph.replace_shape_offset(&[0.0; 2]),
        Err(Error::VdmShapeOffsetPlan(PlanFailure::Extent))
    ));
    assert!(matches!(
        graph.replace_shape_offset(&[f32::MAX; 3]),
        Err(Error::VdmShapeOffsetPlan(PlanFailure::NonFinite))
    ));
    assert!(matches!(
        graph.replace_completion(&[0.0; 8]),
        Err(Error::VdmShapeOffsetPlan(PlanFailure::DirectSelector))
    ));
    assert!(matches!(
        graph.replace_inverse(&[f32::NAN; 12]),
        Err(Error::VdmShapeOffsetPlan(PlanFailure::NonFinite))
    ));
    graph.upload_requested(&[f32::NAN, 2.0]).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::Vector(Failure::NonFiniteInput))
    ));
    graph.reset();
    assert_eq!(graph.output_device_address().unwrap(), initial_address);
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output, [0.5, 6.0]);
    assert_eq!(current, initial_shape);

    graph.upload_requested(&requested).unwrap();
    assert!(matches!(
        graph.upload_requested(&[0.0]),
        Err(Error::Vector(Failure::DimensionMismatch))
    ));
    graph.process().unwrap();
    assert_ne!(graph.output_device_address().unwrap(), initial_address);
    assert_eq!(graph.requested_device_address(), requested_address);
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output, [5.0, 0.0]);
    assert_eq!(current.map(f32::to_bits), shape.map(f32::to_bits));

    let mut wrong = [73.0; 1];
    assert!(matches!(
        graph.download_output(&mut wrong),
        Err(Error::Vector(Failure::DimensionMismatch))
    ));
    assert!(matches!(
        graph.download_current_offset(&mut wrong),
        Err(Error::Vector(Failure::DimensionMismatch))
    ));
    assert_eq!(wrong, [73.0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn shape_offset_uses_coordinate_order_for_failures_across_blocks() {
    let active = 257;
    let mut inverse = vec![0.0; active * 2];
    inverse[0] = 1.0;
    inverse[active * 2 - 1] = 1.0;
    let shape = [f32::MAX; 2];
    let plan = VdmShapeOffsetPlan::neutral(active, active, 2)
        .unwrap()
        .with_inverse(&inverse)
        .unwrap()
        .with_shape_offset(&shape)
        .unwrap();
    let mut workspace = plan.workspace();
    let mut graph = CudaVdmShapeOffset::new(0, &plan).unwrap();
    let mut requested = vec![0.0; active];
    requested[1] = -0.0;
    requested[2] = f32::from_bits(1);
    let mut expected = vec![71.0; active];
    let mut actual = expected.clone();
    let mut current = [72.0; 2];
    let mut expected_current = [72.0; 2];

    for (ends, failure) in [
        ([0.0, 0.0], None),
        ([f32::MAX, f32::NAN], Some(Failure::NonFiniteOutput)),
        ([f32::NAN, f32::MAX], Some(Failure::NonFiniteInput)),
        ([0.0, f32::MAX], Some(Failure::NonFiniteOutput)),
        ([0.0, f32::INFINITY], Some(Failure::NonFiniteInput)),
        ([-f32::MAX, -f32::MAX], None),
    ] {
        requested[0] = ends[0];
        requested[active - 1] = ends[1];
        let previous = graph.output_device_address().ok();
        graph.upload_requested(&requested).unwrap();
        let cpu = plan.process(
            (&mut expected, &mut expected_current),
            &mut workspace,
            &requested,
        );
        let gpu = graph.process();
        match failure {
            Some(failure) => {
                assert_eq!(cpu, Err(failure));
                assert!(matches!(gpu, Err(Error::Vector(error)) if error == failure));
                assert_eq!(graph.output_device_address().ok(), previous);
            }
            None => {
                cpu.unwrap();
                assert_eq!(gpu.unwrap(), AlgorithmProcessResult::complete());
                assert_ne!(graph.output_device_address().ok(), previous);
            }
        }
        graph.download_output(&mut actual).unwrap();
        graph.download_current_offset(&mut current).unwrap();
        assert_eq!(current, expected_current);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn implicit_inverse_keeps_unselected_shape_validation_and_publication() {
    let plan = VdmShapeOffsetPlan::neutral(2, 3, 3)
        .unwrap()
        .with_completion(&[0., 1., 0., 0., 1., 0.])
        .unwrap()
        .with_inverse(&[1., 0., 0., 0., 1., 0., 0., 0., 1.])
        .unwrap();
    let mut graph = CudaVdmShapeOffset::new(0, &plan).unwrap();
    let shape = [-0., 2., f32::from_bits(1)];
    graph.replace_shape_offset(&shape).unwrap();
    graph.upload_requested(&[0., -0.]).unwrap();
    graph.process().unwrap();
    assert!(matches!(
        graph.replace_shape_offset(&[0., f32::NAN, 1.]),
        Err(Error::VdmShapeOffsetPlan(PlanFailure::NonFinite))
    ));
    graph.upload_requested(&[0., f32::NAN]).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::Vector(Failure::NonFiniteInput))
    ));
    let mut output = [0.; 2];
    let mut current = [0.; 3];
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output.map(f32::to_bits), [1, (-0.0f32).to_bits()]);
    assert_eq!(current.map(f32::to_bits), shape.map(f32::to_bits));
    graph.replace_completion(&[1., 0., 0., 1., 0., 0.]).unwrap();
    graph.upload_requested(&[1., 1.]).unwrap();
    graph.process().unwrap();
    graph.download_output(&mut output).unwrap();
    assert_eq!(output, [1., 3.]);
}
