#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmProcessResult, DeclarationPreparationError, DeclarationProcessError, PdmCommandError,
    PdmCommandF32, PdmCommandF32Configuration, PdmCommandF32PreparationError,
    PdmCommandWorkspaceError, ScalarOrVector, TipTiltCommandF32, TipTiltCommandF32Configuration,
    VectorConditioningF32, VectorConditioningF32Configuration, VectorConditioningPreparationError,
    schemas::DEMANDED_PDM_COMMAND_V1,
};
use filtergraph_cuda::{CudaCommandConditioning, Error};

fn pdm_configuration(count: usize) -> PdmCommandF32Configuration {
    PdmCommandF32Configuration {
        actuator_count: count,
        command_limits: (
            ScalarOrVector::Scalar(-f32::MAX),
            ScalarOrVector::Scalar(f32::MAX),
        ),
        slew_limit: None,
        initial_current: None,
        quantization_origin: None,
        quantization_step: None,
        dither_seed: None,
        demanded_schema: DEMANDED_PDM_COMMAND_V1.into(),
    }
}

fn tip_tilt_configuration() -> TipTiltCommandF32Configuration {
    TipTiltCommandF32Configuration {
        command_limits: (ScalarOrVector::Scalar(-4.0), ScalarOrVector::Scalar(4.0)),
        slew_limit: Some(ScalarOrVector::Vector(vec![0.5, 1.0])),
        initial_current: Some(vec![-0.0, 1.0]),
    }
}

fn vector_configuration() -> VectorConditioningF32Configuration {
    VectorConditioningF32Configuration {
        count: 3,
        requested_schema: "org.example.vector/1".into(),
        demanded_schema: "org.example.vector/1".into(),
        feedback_schema: "org.example.vector/1".into(),
        command_limits: (
            ScalarOrVector::Vector(vec![-2.0, -2.0, 0.0]),
            ScalarOrVector::Scalar(3.0),
        ),
        slew_limit: None,
        initial_current: None,
        quantization_origin: None,
        quantization_step: None,
        dither_seed: None,
    }
}

#[test]
fn invalid_configurations_fail_before_device_selection() {
    let pdm = PdmCommandF32Configuration {
        quantization_step: Some(1.0),
        ..pdm_configuration(2)
    };
    let tip_tilt = TipTiltCommandF32Configuration {
        initial_current: Some(vec![0.0, 5.0]),
        ..tip_tilt_configuration()
    };
    let vector = VectorConditioningF32Configuration {
        requested_schema: " \t".into(),
        ..vector_configuration()
    };

    let device = usize::MAX;
    let too_wide = u32::MAX as usize / size_of::<f32>() + 1;
    assert!(matches!(
        CudaCommandConditioning::pdm(device, pdm_configuration(too_wide)),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        CudaCommandConditioning::vector(
            device,
            VectorConditioningF32Configuration {
                count: too_wide,
                ..vector_configuration()
            }
        ),
        Err(Error::VectorConditioningPreparation(
            DeclarationPreparationError::Algorithm(VectorConditioningPreparationError::Extent)
        ))
    ));
    assert!(matches!(
        CudaCommandConditioning::pdm(device, pdm),
        Err(Error::PdmCommandPreparation(
            DeclarationPreparationError::Algorithm(
                PdmCommandF32PreparationError::UnsupportedQuantization
            )
        ))
    ));
    assert!(matches!(
        CudaCommandConditioning::tip_tilt(device, tip_tilt),
        Err(Error::PdmCommandPreparation(
            DeclarationPreparationError::Algorithm(PdmCommandF32PreparationError::Workspace(
                PdmCommandWorkspaceError::InitialCurrentOutsideRange
            ))
        ))
    ));
    assert!(matches!(
        CudaCommandConditioning::vector(device, vector),
        Err(Error::VectorConditioningPreparation(
            DeclarationPreparationError::Algorithm(VectorConditioningPreparationError::Schema)
        ))
    ));
}

fn published_addresses(gpu: &CudaCommandConditioning) -> Option<(u64, u64)> {
    let demanded = gpu.demanded_device_address().ok();
    let feedback = gpu.constraint_feedback_device_address().ok();
    assert_eq!(demanded.is_some(), feedback.is_some());
    demanded.zip(feedback)
}

fn assert_publication(
    gpu: &mut CudaCommandConditioning,
    addresses: Option<(u64, u64)>,
    expected_demanded: &[f32],
    expected_feedback: &[f32],
) {
    assert_eq!(published_addresses(gpu), addresses);
    let mut demanded = vec![71.0; expected_demanded.len()];
    let mut feedback = vec![72.0; expected_feedback.len()];
    if let Some((demanded_address, feedback_address)) = addresses {
        assert_ne!(demanded_address, 0);
        assert_ne!(feedback_address, 0);
        assert_ne!(demanded_address, feedback_address);
        gpu.download_demanded(&mut demanded).unwrap();
        gpu.download_constraint_feedback(&mut feedback).unwrap();
        assert!(
            demanded
                .iter()
                .map(|x| x.to_bits())
                .eq(expected_demanded.iter().map(|x| x.to_bits()))
        );
        assert!(
            feedback
                .iter()
                .map(|x| x.to_bits())
                .eq(expected_feedback.iter().map(|x| x.to_bits()))
        );
    } else {
        assert!(gpu.download_demanded(&mut demanded).is_err());
        assert!(gpu.download_constraint_feedback(&mut feedback).is_err());
        assert_eq!(demanded, vec![71.0; expected_demanded.len()]);
        assert_eq!(feedback, vec![72.0; expected_feedback.len()]);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn pdm_rejections_preserve_publication_and_slew_history() {
    const COUNT: usize = 257;
    let mut initial = vec![-0.0; COUNT];
    initial[0] = 1.0;
    initial[1] = -f32::MAX;
    let mut slew = vec![1.0; COUNT];
    slew[1] = 0.0;
    let config = PdmCommandF32Configuration {
        slew_limit: Some(ScalarOrVector::Vector(slew)),
        initial_current: Some(initial),
        ..pdm_configuration(COUNT)
    };
    let mut cpu = PdmCommandF32::prepare(config.clone()).unwrap();
    let mut gpu = CudaCommandConditioning::pdm(0, config).unwrap();
    let requested_address = gpu.requested_device_address();
    assert_ne!(requested_address, 0);
    let mut demanded = vec![71.0; COUNT];
    let mut feedback = vec![72.0; COUNT];
    let mut published = None;
    assert_publication(&mut gpu, published, &demanded, &feedback);
    assert!(matches!(
        gpu.upload_requested(&[]),
        Err(Error::CommandConditioning(PdmCommandError::InputExtent))
    ));

    let mut requested = vec![0.0; COUNT];
    requested[0] = 4.0;
    for (reset, last, frozen, failure, expected_first) in [
        (
            false,
            f32::NAN,
            f32::MAX,
            Some(PdmCommandError::NonFiniteInput),
            71.0,
        ),
        (false, 0.0, -f32::MAX, None, 2.0),
        (
            false,
            0.0,
            f32::MAX,
            Some(PdmCommandError::NonFiniteOutput),
            2.0,
        ),
        (false, 0.0, -f32::MAX, None, 3.0),
        (
            true,
            f32::INFINITY,
            f32::MAX,
            Some(PdmCommandError::NonFiniteInput),
            3.0,
        ),
        (
            false,
            0.0,
            f32::MAX,
            Some(PdmCommandError::NonFiniteOutput),
            3.0,
        ),
        (false, 0.0, -f32::MAX, None, 2.0),
    ] {
        if reset {
            cpu.reset();
            gpu.reset();
            assert_publication(&mut gpu, published, &demanded, &feedback);
        }
        requested[1] = frozen;
        requested[COUNT - 1] = last;
        gpu.upload_requested(&requested).unwrap();
        let cpu_result = PdmCommandF32::process(&mut cpu, &requested, &mut demanded, &mut feedback);
        let gpu_result = gpu.process();
        if let Some(error) = failure {
            assert_eq!(cpu_result, Err(DeclarationProcessError::Algorithm(error)));
            assert!(
                matches!(gpu_result, Err(Error::CommandConditioning(actual)) if actual == error)
            );
        } else {
            cpu_result.unwrap();
            assert_eq!(gpu_result.unwrap(), AlgorithmProcessResult::complete());
            let addresses = published_addresses(&gpu);
            assert!(addresses.is_some());
            assert_ne!(addresses, published);
            published = addresses;
            assert_eq!(demanded[2].to_bits(), (-0.0_f32).to_bits());
            assert_eq!(feedback[2].to_bits(), 0.0_f32.to_bits());
        }
        assert_eq!(demanded[0], expected_first);
        assert_eq!(gpu.requested_device_address(), requested_address);
        assert_publication(&mut gpu, published, &demanded, &feedback);
    }

    let mut wrong = [73.0; COUNT - 1];
    assert!(matches!(
        gpu.download_demanded(&mut wrong),
        Err(Error::CommandConditioning(PdmCommandError::OutputExtent))
    ));
    assert!(matches!(
        gpu.download_constraint_feedback(&mut wrong),
        Err(Error::CommandConditioning(PdmCommandError::OutputExtent))
    ));
    assert_eq!(wrong, [73.0; COUNT - 1]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn tip_tilt_matches_cpu_slew_and_reset() {
    let config = tip_tilt_configuration();
    let mut cpu = TipTiltCommandF32::prepare(config.clone()).unwrap();
    let mut gpu = CudaCommandConditioning::tip_tilt(0, config).unwrap();
    let mut demanded = [0.0; 2];
    let mut feedback = [0.0; 2];
    for (reset, requested, expected) in [
        (false, [0.0, -6.0], [-0.0, 0.0]),
        (false, [8.0, -6.0], [0.5, -1.0]),
        (false, [8.0, -6.0], [1.0, -2.0]),
        (true, [8.0, -6.0], [0.5, 0.0]),
    ] {
        if reset {
            cpu.reset();
            gpu.reset();
        }
        TipTiltCommandF32::process(&mut cpu, &requested, &mut demanded, &mut feedback).unwrap();
        gpu.upload_requested(&requested).unwrap();
        assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
        assert_eq!(demanded.map(f32::to_bits), expected.map(f32::to_bits));
        let published = published_addresses(&gpu);
        assert!(published.is_some());
        assert_publication(&mut gpu, published, &demanded, &feedback);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn vector_without_slew_matches_cpu_without_using_history() {
    let config = vector_configuration();
    let mut cpu = VectorConditioningF32::prepare(config.clone()).unwrap();
    let mut gpu = CudaCommandConditioning::vector(0, config).unwrap();
    let mut demanded = [0.0; 3];
    let mut feedback = [0.0; 3];
    for (requested, expected) in [
        ([-0.0, 5.0, -1.0], [-0.0, 3.0, 0.0]),
        ([1.0, -9.0, -0.0], [1.0, -2.0, -0.0]),
        ([-0.0, 5.0, -1.0], [-0.0, 3.0, 0.0]),
    ] {
        VectorConditioningF32::process(&mut cpu, &requested, &mut demanded, &mut feedback).unwrap();
        gpu.upload_requested(&requested).unwrap();
        assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
        assert_eq!(demanded.map(f32::to_bits), expected.map(f32::to_bits));
        let published = published_addresses(&gpu);
        assert!(published.is_some());
        assert_publication(&mut gpu, published, &demanded, &feedback);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn tip_tilt_rounds_slew_steps_inward_in_both_directions() {
    // Three quarters of one ULP at either starting coefficient.
    let limit = 3.0 * 2.0_f32.powi(-25);
    let config = TipTiltCommandF32Configuration {
        slew_limit: Some(ScalarOrVector::Scalar(limit)),
        initial_current: Some(vec![1.0, -1.0]),
        ..tip_tilt_configuration()
    };
    let mut gpu = CudaCommandConditioning::tip_tilt(0, config).unwrap();
    gpu.upload_requested(&[2.0, -2.0]).unwrap();
    assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
    let published = published_addresses(&gpu);
    assert!(published.is_some());
    assert_publication(&mut gpu, published, &[1.0, -1.0], &[1.0, -1.0]);
}
