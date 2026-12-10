#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmPlan, AlgorithmProcessResult, BiquadCascadeError, BiquadCascadeF32,
    BiquadCascadeF32Configuration, BiquadCascadePlan, BiquadCascadePlanError,
};
use filtergraph_cuda::{CudaBiquadCascade, Error};

fn configuration(plan: &BiquadCascadePlan<f32>) -> BiquadCascadeF32Configuration {
    BiquadCascadeF32Configuration {
        extent: plan.extent(),
        section_count: plan.section_count(),
        per_mode: plan.coefficient_set_count() != 1,
        initial_coefficients: Some(plan.coefficients().to_vec()),
        input_schema: "temporal/biquad-f32/1".into(),
        output_schema: "temporal/biquad-f32/1".into(),
    }
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

fn record(label: &str, output: &[f32]) {
    let words = output
        .iter()
        .map(|value| format!("{:08x}", value.to_bits()))
        .collect::<Vec<_>>();
    println!("ORACLE {label} {}", words.join(","));
}

#[test]
#[ignore = "requires a CUDA device"]
fn biquad_cascades_match_cpu_for_shared_and_per_mode_banks() {
    let sections = [
        [0.5, 0.25, 0.125, -0.5, 0.125],
        [1.25, -0.125, 0.25, 0.125, -0.25],
        [0.75, -0.5, 0.125, 0.5, 0.25],
        [1.0, 0.375, -0.25, -0.25, 0.125],
    ];
    for sets in [1, 2] {
        let plan = BiquadCascadePlan::new(sections[..2 * sets].as_flattened().to_vec(), 2, 2, sets)
            .unwrap();
        let mut cpu = BiquadCascadeF32::prepare(configuration(&plan)).unwrap();
        let mut gpu = CudaBiquadCascade::new(0, &plan).unwrap();
        assert!(gpu.output_device_address().is_err());
        assert!(gpu.published_plan().is_none());
        let mut expected = [0.0; 2];
        let mut output = [0.0; 2];
        for (frame, input) in [[1.0, -0.0], [0.0, 2.0], [-1.0, 0.5]]
            .into_iter()
            .enumerate()
        {
            BiquadCascadeF32::process(&mut cpu, &input, &mut expected).unwrap();
            gpu.upload_input(&input).unwrap();
            assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
            gpu.download_output(&mut output).unwrap();
            assert_bits(&output, &expected);
            record(&format!("biquad-{sets}-initial-{frame}"), &output);
        }

        let published = gpu.output_device_address().unwrap();
        let mut replacement = vec![0.0; plan.coefficients().len()];
        replacement[2 * sets] = 0.5; // b1 of section 0 for set 0 creates history.
        replacement[6 * sets] = 2.0; // a1 of section 0 for set 0 is unstable.
        assert!(matches!(
            gpu.replace_coefficients(&replacement),
            Err(Error::BiquadCascadePlan(
                BiquadCascadePlanError::UnstableDenominator
            ))
        ));
        assert_eq!(gpu.output_device_address().unwrap(), published);
        assert_eq!(gpu.plan().coefficients(), plan.coefficients());
        BiquadCascadeF32::process(&mut cpu, &[0.25, -0.75], &mut expected).unwrap();
        gpu.upload_input(&[0.25, -0.75]).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut output).unwrap();
        assert_bits(&output, &expected);
        record(
            &format!("biquad-{sets}-after-rejected-replacement"),
            &output,
        );

        // Runtime parameters index set fastest, then section, then coefficient.
        replacement[6 * sets] = 0.0;
        for set in 0..sets {
            replacement[set] = 0.75 - set as f32 * 0.5;
            replacement[sets + set] = 1.0;
        }
        cpu.replace_parameter(2, AlgorithmInput::from(replacement.as_slice()))
            .unwrap()
            .unwrap();
        let published = gpu.output_device_address().unwrap();
        gpu.replace_coefficients(&replacement).unwrap();
        assert_eq!(gpu.output_device_address().unwrap(), published);
        assert_eq!(
            gpu.published_plan().unwrap().coefficients(),
            plan.coefficients()
        );
        for (frame, input) in [[4.0, 4.0], [0.0, 2.0]].into_iter().enumerate() {
            BiquadCascadeF32::process(&mut cpu, &input, &mut expected).unwrap();
            gpu.upload_input(&input).unwrap();
            gpu.process().unwrap();
            gpu.download_output(&mut output).unwrap();
            assert_bits(&output, &expected);
            record(&format!("biquad-{sets}-replacement-{frame}"), &output);
        }

        let published = gpu.output_device_address().unwrap();
        BiquadCascadeF32::reset(&mut cpu);
        gpu.reset();
        assert_eq!(gpu.output_device_address().unwrap(), published);
        let input = [0.0, 0.0];
        BiquadCascadeF32::process(&mut cpu, &input, &mut expected).unwrap();
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut output).unwrap();
        assert_bits(&output, &expected);
        record(&format!("biquad-{sets}-reset"), &output);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn biquad_rejects_output_or_state_overflow_without_adopting_history() {
    const N: usize = 257;
    let plan = BiquadCascadePlan::new(vec![1.0, 0.0, f32::MAX, 0.0, 0.0], N, 1, 1).unwrap();
    let mut gpu = CudaBiquadCascade::new(0, &plan).unwrap();
    let mut cpu = plan.workspace();
    let mut expected = [0.0; N];
    let mut actual = [0.0; N];
    let mut input = [0.5; N];
    plan.process(&mut expected, &mut cpu, &input).unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut actual).unwrap();
    assert_bits(&actual, &expected);

    let published = gpu.output_device_address().unwrap();
    input[0] = 2.0;
    input[N - 1] = f32::NAN;
    for expected_error in [
        BiquadCascadeError::NonFiniteInput,
        BiquadCascadeError::NonFiniteOutput,
    ] {
        assert_eq!(
            plan.process(&mut expected, &mut cpu, &input),
            Err(expected_error)
        );
        gpu.upload_input(&input).unwrap();
        assert!(
            matches!(gpu.process(), Err(Error::BiquadCascade(error)) if error == expected_error)
        );
        assert_eq!(gpu.output_device_address().unwrap(), published);
        gpu.download_output(&mut actual).unwrap();
        assert_bits(&actual, &expected);
        input[N - 1] = 0.0;
    }

    for input in [[0.0; N], [0.0; N]] {
        plan.process(&mut expected, &mut cpu, &input).unwrap();
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut actual).unwrap();
        assert_bits(&actual, &expected);
    }
}
