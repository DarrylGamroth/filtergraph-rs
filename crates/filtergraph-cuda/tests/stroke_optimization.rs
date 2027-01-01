#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, PdmStrokeOptimizationError, PdmStrokeOptimizationPlan,
};
use filtergraph_cuda::{CudaPdmStrokeOptimization, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn stroke_optimization_adopts_each_calibration_and_preserves_publication_on_rejection() {
    let mut plan = PdmStrokeOptimizationPlan::new(
        3,
        2,
        [1.0, -2.0, 0.5].into(),
        [0.5, 1.0, 0.0, -1.0, 0.0, 0.25].into(),
        [0.5, 0.0, 0.0, -0.5, 1.0, 2.0].into(),
    )
    .unwrap();
    let mut workspace = plan.workspace();
    let mut graph = CudaPdmStrokeOptimization::new(0, &plan).unwrap();
    let requested_address = graph.input_device_address();
    let mut expected = [71.0; 3];
    let mut actual = expected;
    assert!(graph.download_output(&mut actual).is_err());
    assert_eq!(actual, expected);

    let requested = [2.0, -1.0, 4.5];
    graph.upload_input(&requested).unwrap();
    assert_eq!(graph.process().unwrap(), AlgorithmProcessResult::complete());
    graph.download_output(&mut actual).unwrap();
    plan.process(&mut expected, &mut workspace, &requested)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual, [1.25, -1.0, 3.0]);
    let previous = graph.output_device_address().unwrap();
    let mut wrong = [73.0; 2];
    assert!(matches!(
        graph.download_output(&mut wrong),
        Err(Error::PdmStrokeOptimization(
            PdmStrokeOptimizationError::OutputExtent
        ))
    ));
    assert_eq!(wrong, [73.0; 2]);

    let preferred = [0.5, 1.0, -f32::MAX];
    let to_modes = [1.0, 0.0, 0.0, 0.0, -0.5, 0.0];
    let to_command = [1.0, 2.0, 0.0, 3.0, 0.25, 0.5];
    graph.replace_preferred_command(&preferred).unwrap();
    graph.replace_command_to_null_modes(&to_modes).unwrap();
    graph.replace_null_modes_to_command(&to_command).unwrap();
    assert!(graph.replace_preferred_command(&[f32::NAN; 3]).is_err());
    assert!(graph.replace_command_to_null_modes(&[0.0; 5]).is_err());
    assert!(
        graph
            .replace_null_modes_to_command(&[f32::INFINITY; 6])
            .is_err()
    );

    for (input, error) in [
        (
            [0.0, f32::NAN, f32::MAX],
            PdmStrokeOptimizationError::NonFiniteInput,
        ),
        (
            [0.0, 0.0, f32::MAX],
            PdmStrokeOptimizationError::NonFiniteOutput,
        ),
        (
            [0.0, -f32::MAX, 0.0],
            PdmStrokeOptimizationError::NonFiniteOutput,
        ),
    ] {
        graph.upload_input(&input).unwrap();
        assert!(matches!(graph.process(), Err(Error::PdmStrokeOptimization(e)) if e == error));
        assert_eq!(graph.output_device_address().unwrap(), previous);
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
    graph.reset();
    assert_eq!(graph.output_device_address().unwrap(), previous);

    plan = plan
        .with_preferred_command(preferred.into())
        .unwrap()
        .with_command_to_null_modes(to_modes.into())
        .unwrap()
        .with_null_modes_to_command(to_command.into())
        .unwrap();
    graph.upload_input(&requested).unwrap();
    assert!(matches!(
        graph.upload_input(&[0.0]),
        Err(Error::PdmStrokeOptimization(
            PdmStrokeOptimizationError::InputExtent
        ))
    ));
    graph.process().unwrap();
    assert_eq!(graph.input_device_address(), requested_address);
    assert_ne!(graph.output_device_address().unwrap(), previous);
    graph.download_output(&mut actual).unwrap();
    plan.process(&mut expected, &mut workspace, &requested)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual, [-1.5, -4.0, 3.625]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn stroke_optimization_launch_covers_all_null_modes() {
    let modes = 257;
    let mut to_modes = vec![0.; modes * 2];
    let mut to_command = vec![0.; modes * 2];
    to_modes[modes * 2 - 1] = 0.5;
    to_command[modes - 1] = 2.0;
    let plan = PdmStrokeOptimizationPlan::new(
        2,
        modes,
        [0.0, 0.0].into(),
        to_modes.into(),
        to_command.into(),
    )
    .unwrap();
    let mut graph = CudaPdmStrokeOptimization::new(0, &plan).unwrap();
    graph.upload_input(&[4.0, 2.0]).unwrap();
    graph.process().unwrap();
    let mut actual = [0.0; 2];
    graph.download_output(&mut actual).unwrap();
    assert_eq!(actual, [2.0, 2.0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn null_modes_pair_opposite_lanes_before_adding_the_residual() {
    // Lane 0 cancels lane 16 before lane 1 contributes. A serial f64
    // reduction loses the unit residual. The second mode uses the tail.
    let mut h = [0.0_f32; 130];
    h[0] = 2.0_f32.powi(54);
    h[1] = 1.0;
    h[16] = -h[0];
    h[129] = 3.0;
    let mut j = [0.0_f32; 130];
    j[0] = 1.0;
    j[3] = 1.0;
    let plan = PdmStrokeOptimizationPlan::new(65, 2, [1.0; 65].into(), h.into(), j.into()).unwrap();
    let mut expected = [2.0; 65];
    expected[..2].copy_from_slice(&[1.0, -1.0]);
    let mut overflow = [2.0; 65];
    overflow[64] = f32::MAX;
    let mut actual = [0.0; 65];
    let mut graph = CudaPdmStrokeOptimization::new(0, &plan).unwrap();
    for _ in 0..2 {
        graph.upload_input(&[2.0; 65]).unwrap();
        graph.process().unwrap();
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
        graph.upload_input(&overflow).unwrap();
        assert!(matches!(
            graph.process(),
            Err(Error::PdmStrokeOptimization(
                PdmStrokeOptimizationError::NonFiniteOutput
            ))
        ));
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}
