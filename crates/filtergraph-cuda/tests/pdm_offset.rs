#![cfg(feature = "cuda")]
use filtergraph_algorithms::{
    AlgorithmPlan, NoWorkspace, PdmEngineeringOffsetError as EngineeringError,
    PdmEngineeringOffsetOutput, PdmEngineeringOffsetPlan, PdmEngineeringOffsetPlanError,
    PdmSystemFlatError as FlatError, PdmSystemFlatPlan, PdmSystemFlatPlanError,
};
use filtergraph_cuda::{CudaPdmOffsetGraph, Error};

#[test]
fn incompatible_physical_actuator_extents_fail_before_device_selection() {
    let flat = PdmSystemFlatPlan::new(vec![0.; 2].into()).unwrap();
    let engineering = PdmEngineeringOffsetPlan::new(vec![0.; 3].into()).unwrap();
    assert!(matches!(
        CudaPdmOffsetGraph::system_flat_with_engineering_offset(usize::MAX, &flat, &engineering),
        Err(Error::PdmEngineeringOffsetPlan(
            PdmEngineeringOffsetPlanError::Extent
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn standalone_corrections_match_cpu_bits_rejections_and_recovery() {
    let offsets = [0., -0., f32::MAX, f32::from_bits(1)];
    let flat = PdmSystemFlatPlan::new(offsets.into()).unwrap();
    let engineering = PdmEngineeringOffsetPlan::new(offsets.into()).unwrap();
    let mut f = CudaPdmOffsetGraph::system_flat(0, &flat).unwrap();
    let mut e = CudaPdmOffsetGraph::engineering_offset(0, &engineering).unwrap();
    assert!(matches!(
        f.upload_requested(&[]),
        Err(Error::PdmSystemFlat(FlatError::InputExtent))
    ));
    assert!(matches!(
        e.upload_requested(&[]),
        Err(Error::PdmEngineeringOffset(EngineeringError::InputExtent))
    ));
    assert!(e.replace_system_flat(&offsets).is_err());
    assert!(f.replace_engineering_offset(&offsets).is_err());
    assert!(f.download_current_offset(&mut [0.; 4]).is_err());
    let mut actual = [0.; 4];
    for requested in [
        [-0., -0., 0., 0.],
        [0., 0., f32::MAX, f32::NAN],
        [f32::INFINITY, 0., f32::MAX, 0.],
        [1., -0., 0., f32::from_bits(1)],
    ] {
        f.upload_requested(&requested).unwrap();
        e.upload_requested(&requested).unwrap();
        let mut expected = [0.; 4];
        let mut current = [0.; 4];
        let flat_ref = flat.process(&mut expected, &mut NoWorkspace, &requested);
        let flat_gpu = f.process();
        match flat_ref {
            Ok(()) => {
                flat_gpu.unwrap();
                f.download_output(&mut actual).unwrap();
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }
            Err(error) => assert!(matches!(flat_gpu,Err(Error::PdmSystemFlat(e)) if e == error)),
        }
        let eng_ref = engineering.process(
            PdmEngineeringOffsetOutput {
                requested_with_offset: &mut expected,
                current_offset: &mut current,
            },
            &mut NoWorkspace,
            &requested,
        );
        let eng_gpu = e.process();
        match eng_ref {
            Ok(()) => {
                eng_gpu.unwrap();
                e.download_output(&mut actual).unwrap();
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                e.download_current_offset(&mut actual).unwrap();
                assert_eq!(actual.map(f32::to_bits), current.map(f32::to_bits));
            }
            Err(error) => {
                assert!(matches!(eng_gpu,Err(Error::PdmEngineeringOffset(e)) if e == error))
            }
        }
    }
    assert!(matches!(
        f.download_output(&mut []),
        Err(Error::PdmSystemFlat(FlatError::OutputExtent))
    ));
    assert!(matches!(
        e.download_output(&mut []),
        Err(Error::PdmEngineeringOffset(EngineeringError::OutputExtent))
    ));
    assert!(matches!(
        e.download_current_offset(&mut []),
        Err(Error::PdmEngineeringOffset(
            EngineeringError::CurrentOffsetExtent
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_corrections_preserve_rounding_stage_order_and_parameter_publication() {
    let n = 513;
    let half_ulp = 2.0_f32.powi(-24);
    let flat = PdmSystemFlatPlan::new(vec![half_ulp; n].into()).unwrap();
    let engineering = PdmEngineeringOffsetPlan::new(vec![half_ulp; n].into()).unwrap();
    let mut graph =
        CudaPdmOffsetGraph::system_flat_with_engineering_offset(0, &flat, &engineering).unwrap();
    let mut requested = vec![1.; n];
    let mut actual = vec![0.; n];
    let input_address = graph.requested_device_address();
    assert!(graph.download_output(&mut actual).is_err());
    assert!(graph.download_current_offset(&mut actual).is_err());
    graph.upload_requested(&requested).unwrap();
    graph.process().unwrap();
    let first = graph.output_device_address().unwrap();
    graph.download_output(&mut actual).unwrap();
    assert_eq!(actual, requested); // Adding the offsets together first gives 1 + one ULP.

    let mut offset = vec![-0.; n];
    offset[0] = f32::MAX;
    graph.replace_engineering_offset(&vec![0.; n]).unwrap();
    graph.replace_engineering_offset(&offset).unwrap();
    assert!(matches!(
        graph.replace_engineering_offset(&[]),
        Err(Error::PdmEngineeringOffsetPlan(
            PdmEngineeringOffsetPlanError::Extent
        ))
    ));
    assert!(matches!(
        graph.replace_engineering_offset(&vec![f32::NAN; n]),
        Err(Error::PdmEngineeringOffsetPlan(
            PdmEngineeringOffsetPlanError::NonFiniteConfiguration
        ))
    ));
    assert!(matches!(
        graph.replace_system_flat(&[]),
        Err(Error::PdmSystemFlatPlan(PdmSystemFlatPlanError::Extent))
    ));
    assert!(matches!(
        graph.replace_system_flat(&vec![f32::NAN; n]),
        Err(Error::PdmSystemFlatPlan(
            PdmSystemFlatPlanError::NonFiniteConfiguration
        ))
    ));

    requested[0] = f32::MAX;
    requested[n - 1] = f32::NAN;
    graph.upload_requested(&requested).unwrap();
    // A later actuator rejects the first declaration before the second can run.
    assert!(matches!(
        graph.process(),
        Err(Error::PdmSystemFlat(FlatError::NonFiniteInput))
    ));
    graph.replace_system_flat(&offset).unwrap();
    // Within the first declaration, the earlier actuator overflow now wins.
    assert!(matches!(
        graph.process(),
        Err(Error::PdmSystemFlat(FlatError::NonFiniteOutput))
    ));
    graph.replace_system_flat(&vec![-0.; n]).unwrap();
    requested[n - 1] = -0.;
    graph.upload_requested(&requested).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::PdmEngineeringOffset(
            EngineeringError::NonFiniteOutput
        ))
    ));
    graph.reset();
    assert_eq!(first, graph.output_device_address().unwrap());
    graph.download_output(&mut actual).unwrap();
    assert_eq!(actual, vec![1.; n]);
    graph.download_current_offset(&mut actual).unwrap();
    assert_eq!(actual, vec![half_ulp; n]);
    requested[0] = 0.;
    graph.upload_requested(&requested).unwrap();
    graph.process().unwrap();
    assert_ne!(first, graph.output_device_address().unwrap());
    assert_eq!(input_address, graph.requested_device_address());
    graph.download_output(&mut actual).unwrap();
    assert_eq!(actual[0], f32::MAX);
    assert_eq!(actual[n - 1].to_bits(), (-0.0_f32).to_bits());
    graph.download_current_offset(&mut actual).unwrap();
    assert!(
        actual
            .iter()
            .zip(offset)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}
