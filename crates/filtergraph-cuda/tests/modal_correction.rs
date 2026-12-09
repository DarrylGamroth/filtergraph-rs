#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, DeclarationParameterError, NoWorkspace,
    OpticalGainCorrectionError, OpticalGainCorrectionPlan, OpticalGainCorrectionPlanError,
    PhysicalOffsetReferencePlan, PhysicalOffsetReferencePlanError, PortError,
    VectorLinearCombinationError,
};
use filtergraph_cuda::{CudaModalCorrection, Error};

const EXTENT: usize = 513;

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
    }
}

#[test]
fn fused_extent_mismatch_fails_before_device_selection() {
    let optical = OpticalGainCorrectionPlan::new([1.; 2]).unwrap();
    let physical = PhysicalOffsetReferencePlan::new(3, 2, 1, 1.).unwrap();
    assert!(matches!(
        CudaModalCorrection::optical_gain_with_physical_offset_reference(
            usize::MAX,
            &optical,
            &physical,
        ),
        Err(Error::Vector(
            VectorLinearCombinationError::DimensionMismatch
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn optical_gain_matches_cpu_bits_and_indexed_rejection_order() {
    let optical = OpticalGainCorrectionPlan::new(vec![0.5; EXTENT]).unwrap();
    let mut gpu = CudaModalCorrection::optical_gain(0, &optical).unwrap();
    let input_address = gpu.input_device_address();
    let mut input: Vec<_> = (0..EXTENT).map(|mode| mode as f32 - 13.5).collect();
    input[0] = -0.;
    input[1] = f32::from_bits(1);
    input[EXTENT - 1] = f32::MIN_POSITIVE;
    let mut expected = vec![0.; EXTENT];
    let mut observed = vec![0.; EXTENT];
    assert!(gpu.output_device_address().is_err());
    assert!(gpu.download_output(&mut observed).is_err());
    assert!(matches!(
        gpu.download_physical_offset(&mut []),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        gpu.upload_input(&[]),
        Err(Error::OpticalGainCorrection(
            OpticalGainCorrectionError::InputExtent {
                actual: 0,
                expected: EXTENT
            }
        ))
    ));
    optical
        .process(&mut expected, &mut NoWorkspace, &input)
        .unwrap();
    gpu.upload_input(&input).unwrap();
    assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
    let address = gpu.output_device_address().unwrap();

    let mut invalid = input.clone();
    invalid[EXTENT - 2] = f32::MAX;
    invalid[EXTENT - 1] = f32::NAN;
    for (frame, rejection) in [
        (
            &invalid,
            OpticalGainCorrectionError::NonFiniteOutput { mode: EXTENT - 2 },
        ),
        (
            &{
                let mut frame = invalid.clone();
                frame[65] = f32::INFINITY;
                frame
            },
            OpticalGainCorrectionError::NonFiniteInput { mode: 65 },
        ),
        (
            &{
                let mut frame = input.clone();
                frame[EXTENT - 1] = f32::NAN;
                frame
            },
            OpticalGainCorrectionError::NonFiniteInput { mode: EXTENT - 1 },
        ),
    ] {
        assert_eq!(
            optical.process(&mut expected, &mut NoWorkspace, frame),
            Err(rejection)
        );
        gpu.upload_input(frame).unwrap();
        assert!(
            matches!(gpu.process(), Err(Error::OpticalGainCorrection(error)) if error == rejection)
        );
        assert_eq!(gpu.output_device_address().unwrap(), address);
        gpu.download_output(&mut observed).unwrap();
        assert_bits(&observed, &expected);
    }
    assert!(matches!(
        gpu.download_output(&mut []),
        Err(Error::OpticalGainCorrection(
            OpticalGainCorrectionError::OutputExtent {
                actual: 0,
                expected: EXTENT
            }
        ))
    ));

    gpu.replace_optical_gains(&vec![0.25; EXTENT]).unwrap();
    let mut gains = vec![1.; EXTENT];
    gpu.replace_optical_gains(&gains).unwrap();
    gains[EXTENT - 1] = f32::NAN;
    assert!(matches!(
        gpu.replace_optical_gains(&gains),
        Err(Error::OpticalGainParameter(
            DeclarationParameterError::Algorithm(
                OpticalGainCorrectionPlanError::InvalidOpticalGain { mode }
            )
        )) if mode == EXTENT - 1
    ));
    assert!(matches!(
        gpu.replace_optical_gains(&[]),
        Err(Error::OpticalGainParameter(
            DeclarationParameterError::Port(PortError::Extent {
                actual: 0,
                expected: EXTENT
            })
        ))
    ));
    assert_eq!(gpu.output_device_address().unwrap(), address);
    gpu.reset();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    assert_eq!(gpu.input_device_address(), input_address);
    assert_ne!(gpu.output_device_address().unwrap(), address);
    gpu.download_output(&mut observed).unwrap();
    assert_bits(&observed, &input);
    gpu.reset();
    gpu.process().unwrap();
    gpu.download_output(&mut observed).unwrap();
    assert_bits(&observed, &input);
}

#[test]
#[ignore = "requires a CUDA device"]
fn physical_reference_rejects_globally_before_publication() {
    let mut modes_to_reference = vec![-0.; EXTENT];
    modes_to_reference[0] = f32::MAX;
    let physical = PhysicalOffsetReferencePlan::new(EXTENT, 2, 1, 1.)
        .unwrap()
        .with_physical_to_modes(&[1., 0.])
        .unwrap()
        .with_modes_to_reference(&modes_to_reference)
        .unwrap()
        .with_offset(&[1., -0.])
        .unwrap();
    let mut gpu = CudaModalCorrection::physical_offset_reference(0, &physical).unwrap();
    let mut input = vec![-0.; EXTENT];
    input[EXTENT - 1] = f32::from_bits(1);
    let mut observed = vec![0.; EXTENT];
    let mut expected = vec![0.; EXTENT];
    let mut observed_offset = [0.; 2];
    let mut expected_offset = [0.; 2];
    let mut workspace = physical.workspace();
    assert!(gpu.download_physical_offset(&mut observed_offset).is_err());
    physical
        .process(
            (&mut expected, &mut expected_offset),
            &mut workspace,
            &input,
        )
        .unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    let published_address = gpu.output_device_address().unwrap();

    input[0] = f32::MAX;
    input[EXTENT - 1] = f32::NAN;
    for (last_input, rejection) in [
        (f32::NAN, VectorLinearCombinationError::NonFiniteInput),
        (0., VectorLinearCombinationError::NonFiniteOutput),
    ] {
        input[EXTENT - 1] = last_input;
        assert_eq!(
            physical.process(
                (&mut expected, &mut expected_offset),
                &mut workspace,
                &input
            ),
            Err(rejection)
        );
        gpu.upload_input(&input).unwrap();
        assert!(matches!(gpu.process(), Err(Error::Vector(error)) if error == rejection));
        assert_eq!(gpu.output_device_address().unwrap(), published_address);
        gpu.download_output(&mut observed).unwrap();
        gpu.download_physical_offset(&mut observed_offset).unwrap();
        assert_bits(&observed, &expected);
        assert_bits(&observed_offset, &expected_offset);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_reference_preserves_separate_rounding_and_stage_priority() {
    let input_term = f32::from_bits(1.0_f32.to_bits() + 1);
    let mut gains = vec![1.; EXTENT];
    gains[0] = input_term;
    gains[EXTENT - 2] = 0.5;
    let optical = OpticalGainCorrectionPlan::new(gains).unwrap();
    let mut modes_to_reference = vec![0.; EXTENT];
    modes_to_reference[0] = -1.;
    modes_to_reference[1] = f32::MAX;
    let physical = PhysicalOffsetReferencePlan::new(EXTENT, 1, 1, 1.)
        .unwrap()
        .with_physical_to_modes(&[1.])
        .unwrap()
        .with_modes_to_reference(&modes_to_reference)
        .unwrap()
        .with_offset(&[1.])
        .unwrap();
    let mut gpu =
        CudaModalCorrection::optical_gain_with_physical_offset_reference(0, &optical, &physical)
            .unwrap();
    let mut input = vec![0.; EXTENT];
    input[0] = input_term;
    assert_ne!(
        input_term.mul_add(optical.reciprocal_corrections()[0], -1.),
        0.
    );
    let mut expected = vec![0.; EXTENT];
    let mut corrected = vec![0.; EXTENT];
    let mut observed = vec![0.; EXTENT];
    optical
        .process(&mut corrected, &mut NoWorkspace, &input)
        .unwrap();
    physical
        .process(
            (&mut expected, &mut [0.]),
            &mut physical.workspace(),
            &corrected,
        )
        .unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    let published = gpu.output_device_address().unwrap();
    gpu.download_output(&mut observed).unwrap();
    assert_bits(&observed, &expected);
    assert_eq!(observed[0].to_bits(), 0.0_f32.to_bits());

    input[1] = f32::MAX;
    input[EXTENT - 2] = f32::MAX;
    input[EXTENT - 1] = f32::NAN;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::OpticalGainCorrection(OpticalGainCorrectionError::NonFiniteOutput { mode }))
            if mode == EXTENT - 2
    ));
    input[EXTENT - 2] = 0.;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::OpticalGainCorrection(OpticalGainCorrectionError::NonFiniteInput { mode }))
            if mode == EXTENT - 1
    ));
    input[EXTENT - 1] = 0.;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::Vector(VectorLinearCombinationError::NonFiniteOutput))
    ));
    assert_eq!(gpu.output_device_address().unwrap(), published);
    gpu.download_output(&mut observed).unwrap();
    assert_bits(&observed, &expected);
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_reference_publishes_the_matching_non_square_calibration_snapshot() {
    let optical = OpticalGainCorrectionPlan::new([0.5, 1., 2.]).unwrap();
    let q = [1., 2., 1., 0., 3., 4., 0., 1.];
    let c = [1., 0., 0., 1., 1., -1.];
    let physical = PhysicalOffsetReferencePlan::new(3, 4, 2, -1.)
        .unwrap()
        .with_physical_to_modes(&q)
        .unwrap()
        .with_modes_to_reference(&c)
        .unwrap()
        .with_offset(&[1., -0., 10., -3.])
        .unwrap();
    let mut gpu =
        CudaModalCorrection::optical_gain_with_physical_offset_reference(0, &optical, &physical)
            .unwrap();
    let input_address = gpu.input_device_address();
    let mut output = [0.; 3];
    let mut offset = [0.; 4];
    gpu.upload_input(&[5., 10., 20.]).unwrap();
    gpu.process().unwrap();
    let first = gpu.output_device_address().unwrap();
    gpu.download_output(&mut output).unwrap();
    gpu.download_physical_offset(&mut offset).unwrap();
    assert_bits(&output, &[-1., 10., -1.]);
    assert_bits(&offset, &[1., -0., 10., -3.]);

    gpu.replace_offset(&[0., 1., 10., -3.]).unwrap();
    gpu.replace_offset(&[2., 1., -2., 4.]).unwrap();
    gpu.replace_physical_to_modes(&[2., 0., 0., 0., 0., 3., 0., 0.])
        .unwrap();
    gpu.replace_physical_to_modes(&[2., 1., 1., 0., 0., 3., 0., 1.])
        .unwrap();
    gpu.replace_modes_to_reference(&[1., 0., 0., 1., 0., 0.])
        .unwrap();
    gpu.replace_modes_to_reference(&[1., 1., 2., 0., 0., -1.])
        .unwrap();
    gpu.replace_optical_gains(&[1., 1., 1.]).unwrap();
    for failure in [
        gpu.replace_offset(&[f32::MAX, 0., 0., 0.]),
        gpu.replace_physical_to_modes(&[f32::MAX; 8]),
        gpu.replace_modes_to_reference(&[f32::MAX; 6]),
    ] {
        assert!(matches!(
            failure,
            Err(Error::PhysicalOffsetReferencePlan(
                PhysicalOffsetReferencePlanError::NonFinite
            ))
        ));
    }
    for failure in [
        gpu.replace_offset(&[]),
        gpu.replace_physical_to_modes(&[]),
        gpu.replace_modes_to_reference(&[]),
    ] {
        assert!(matches!(
            failure,
            Err(Error::PhysicalOffsetReferencePlan(
                PhysicalOffsetReferencePlanError::Extent
            ))
        ));
    }
    gpu.upload_input(&[f32::NAN, 10., 20.]).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::OpticalGainCorrection(
            OpticalGainCorrectionError::NonFiniteInput { mode: 0 }
        ))
    ));
    gpu.reset();
    assert_eq!(gpu.output_device_address().unwrap(), first);
    gpu.download_output(&mut output).unwrap();
    gpu.download_physical_offset(&mut offset).unwrap();
    assert_bits(&output, &[-1., 10., -1.]);
    assert_bits(&offset, &[1., -0., 10., -3.]);
    gpu.upload_input(&[5., 10., 20.]).unwrap();
    gpu.process().unwrap();
    assert_ne!(gpu.output_device_address().unwrap(), first);
    assert_eq!(gpu.input_device_address(), input_address);
    gpu.download_output(&mut output).unwrap();
    gpu.download_physical_offset(&mut offset).unwrap();
    assert_bits(&output, &[-5., 4., 27.]);
    assert_bits(&offset, &[2., 1., -2., 4.]);
}
