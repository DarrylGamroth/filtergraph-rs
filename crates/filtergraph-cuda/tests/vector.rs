#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, VectorLinearCombinationError as Failure,
    VectorLinearCombinationPlan, VectorOffsetPlan,
};
use filtergraph_cuda::{CudaVectorGraph, Error};

#[test]
fn incompatible_vector_plans_fail_before_device_selection() {
    let combination = VectorLinearCombinationPlan::new(4, 0.5, -1.0).unwrap();
    let offset = VectorOffsetPlan::new(3).unwrap();
    assert!(matches!(
        CudaVectorGraph::linear_combination_with_offset(usize::MAX, &combination, &offset),
        Err(Error::Vector(Failure::DimensionMismatch))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn standalone_vector_graphs_match_cpu_rounding_input_precedence_and_recovery() {
    // The right product is rounded, while the left product and the sum use one FMA.
    let scale = f32::from_bits(0x3f800001);
    let plan = VectorLinearCombinationPlan::new(513, scale, -1.).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaVectorGraph::linear_combination(0, &plan).unwrap();
    let mut left = vec![scale; 513];
    let mut right = vec![f32::from_bits(0x3f800002); 513];
    let mut expected = vec![91.; 513];
    let mut actual = expected.clone();
    assert!(gpu.download_output(&mut actual).is_err());
    assert!(actual.iter().all(|&x| x == 91.));
    assert!(gpu.replace_offset(&right).is_err());
    assert!(gpu.right_device_address().is_some());
    assert!(gpu.download_current_offset(&mut actual).is_err());

    for step in 0..5 {
        match step {
            1 => {
                left[0] = f32::MAX;
                right[512] = f32::NAN;
            }
            2 => right[512] = 1.,
            3 => {
                left[0] = -0.;
                right[0] = 0.;
                gpu.reset();
            }
            4 => {
                left[512] = f32::from_bits(1);
                right[512] = 0.;
            }
            _ => {}
        }
        gpu.upload_left(&left).unwrap();
        gpu.upload_right(&right).unwrap();
        let reference = plan.process(&mut expected, &mut cpu, (&left, &right));
        let result = gpu.process();
        match reference {
            Ok(()) => assert_eq!(result.unwrap(), AlgorithmProcessResult::complete()),
            Err(failure) => assert!(matches!(result, Err(Error::Vector(e)) if failure == e)),
        }
        gpu.download_output(&mut actual).unwrap();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        if step == 0 {
            assert_eq!(actual[0].to_bits(), (2.0_f32.powi(-46)).to_bits());
        }
    }

    let offset_plan = VectorOffsetPlan::new(3)
        .unwrap()
        .with_offset(&[-0., f32::MAX, f32::from_bits(1)])
        .unwrap();
    let mut offset = CudaVectorGraph::offset(0, &offset_plan).unwrap();
    assert!(offset.right_device_address().is_none());
    assert!(offset.upload_right(&[0.; 3]).is_err());
    let mut current = [17.; 3];
    assert!(offset.download_current_offset(&mut current).is_err());
    assert_eq!(current, [17.; 3]);
    let mut output = [91.; 3];
    offset.upload_left(&[-0., 0., 0.]).unwrap();
    offset.process().unwrap();
    offset.download_output(&mut output).unwrap();
    offset.download_current_offset(&mut current).unwrap();
    assert_eq!(
        output.map(f32::to_bits),
        [-0., f32::MAX, f32::from_bits(1)].map(f32::to_bits)
    );
    assert_eq!(current.map(f32::to_bits), output.map(f32::to_bits));
    offset.upload_left(&[0., f32::MAX, 0.]).unwrap();
    assert!(matches!(
        offset.process(),
        Err(Error::Vector(Failure::NonFiniteOutput))
    ));
    offset.download_output(&mut output).unwrap();
    assert_eq!(output.map(f32::to_bits), current.map(f32::to_bits));
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_vector_publication_tracks_the_last_successful_offset() {
    let combination = VectorLinearCombinationPlan::new(3, 2., 0.).unwrap();
    let initial = VectorOffsetPlan::new(3)
        .unwrap()
        .with_offset(&[1., -0., 3.])
        .unwrap();
    let mut graph =
        CudaVectorGraph::linear_combination_with_offset(0, &combination, &initial).unwrap();
    let mut output = [100.; 3];
    let mut current = [200.; 3];

    graph.upload_left(&[1., -0., 2.]).unwrap();
    graph.upload_right(&[1., -1., 1.]).unwrap();
    graph.process().unwrap();
    let original = graph.output_device_address().unwrap();
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output.map(f32::to_bits), [3., -0., 7.].map(f32::to_bits));
    assert_eq!(current.map(f32::to_bits), [1., -0., 3.].map(f32::to_bits));

    graph.replace_offset(&[1.; 3]).unwrap();
    graph.replace_offset(&[f32::MAX; 3]).unwrap();
    assert!(matches!(
        graph.replace_offset(&[0.; 2]),
        Err(Error::Vector(Failure::DimensionMismatch))
    ));
    assert!(matches!(
        graph.replace_offset(&[f32::NAN; 3]),
        Err(Error::Vector(Failure::NonFiniteConfiguration))
    ));
    graph.upload_left(&[f32::MAX / 2.; 3]).unwrap();
    // Uploads with a wrong extent leave the previously uploaded operand in place.
    assert!(graph.upload_left(&[0.; 2]).is_err());
    assert!(graph.upload_right(&[1.; 2]).is_err());
    assert!(matches!(
        graph.process(),
        Err(Error::Vector(Failure::NonFiniteOutput))
    ));
    graph.upload_right(&[0., 0., f32::INFINITY]).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::Vector(Failure::NonFiniteInput))
    ));
    graph.reset();
    assert_eq!(graph.output_device_address().unwrap(), original);
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output.map(f32::to_bits), [3., -0., 7.].map(f32::to_bits));
    assert_eq!(current.map(f32::to_bits), [1., -0., 3.].map(f32::to_bits));
    let mut wrong = [31.; 2];
    assert!(graph.download_current_offset(&mut wrong).is_err());
    assert!(graph.download_output(&mut wrong).is_err());
    assert_eq!(wrong, [31.; 2]);

    graph.upload_left(&[0.; 3]).unwrap();
    graph.upload_right(&[0.; 3]).unwrap();
    graph.process().unwrap();
    graph.download_output(&mut output).unwrap();
    graph.download_current_offset(&mut current).unwrap();
    assert_eq!(output, [f32::MAX; 3]);
    assert_eq!(current, output);
    assert_ne!(graph.output_device_address().unwrap(), original);
    graph.process().unwrap();
    assert_eq!(graph.output_device_address().unwrap(), original);
}

#[test]
#[ignore = "requires a CUDA device and PIPEWIREAO_TRACE_GPU=1"]
fn replay_timing_only_returns_one_completed_launch() {
    use filtergraph_cuda::timing::{begin_replay_timing, finish_replay_timing};

    let plan = VectorLinearCombinationPlan::new(4, 1., 2.).unwrap();
    let mut graph = CudaVectorGraph::linear_combination(0, &plan).unwrap();
    graph.upload_left(&[1.; 4]).unwrap();
    graph.upload_right(&[2.; 4]).unwrap();
    for launches in [1, 0, 2, 1] {
        begin_replay_timing();
        for _ in 0..launches {
            graph.process().unwrap();
        }
        assert_eq!(finish_replay_timing().is_some(), launches == 1);
        assert_eq!(finish_replay_timing(), None);
    }
    let mut output = [0.; 4];
    graph.download_output(&mut output).unwrap();
    assert_eq!(output, [5.; 4]);
}

#[test]
#[ignore = "requires a CUDA device and PIPEWIREAO_TRACE_GPU=1"]
fn deferred_timing_lends_a_pair_until_the_reader_finishes() {
    use filtergraph_cuda::timing::{begin_replay_timing, read_replay_timing, take_replay_timing};

    let plan = VectorLinearCombinationPlan::new(4, 1., 2.).unwrap();
    let mut graph = CudaVectorGraph::linear_combination(0, &plan).unwrap();
    graph.upload_left(&[1.; 4]).unwrap();
    graph.upload_right(&[2.; 4]).unwrap();
    begin_replay_timing();
    graph.process().unwrap();
    let token = take_replay_timing().unwrap();
    assert!(take_replay_timing().is_none());
    // Successful publications alternate between two graph executables.
    begin_replay_timing();
    graph.process().unwrap();
    let second = take_replay_timing().unwrap();
    assert!(!std::sync::Arc::ptr_eq(&token, &second));
    graph.upload_left(&[3.; 4]).unwrap();
    begin_replay_timing();
    graph.process().unwrap();
    assert!(take_replay_timing().is_none());
    let mut output = [0.; 4];
    graph.download_output(&mut output).unwrap();
    assert_eq!(output, [7.; 4]);
    let read = std::thread::spawn(move || {
        assert!(read_replay_timing(token).is_some());
        read_replay_timing(second)
    });
    assert!(read.join().unwrap().is_some());
    begin_replay_timing();
    graph.process().unwrap();
    let token = take_replay_timing().unwrap();
    drop(graph);
    assert!(read_replay_timing(token).is_some());
}
