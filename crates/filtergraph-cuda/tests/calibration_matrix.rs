#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProperties, HadamardInteractionMatrixPlan,
    InteractionMatrixStabilityCriteria, InteractionMatrixStabilityDiagnostics,
    InteractionMatrixStabilityInput, InteractionMatrixStabilityInputKind as Window,
    InteractionMatrixStabilityPlan, MatchedCalibrationDifferencingInput,
    MatchedCalibrationDifferencingOutput, MatchedCalibrationDifferencingPlan,
    MatchedCalibrationDifferencingStatus, NoWorkspace, PropertyAssignment, PropertyValue,
    SampleMetadata, ZonalInteractionMatrixPlan,
};
use filtergraph_cuda::{
    CudaInteractionMatrixStability, CudaMatchedCalibrationDifferencing,
    CudaStructuredInteractionMatrix, Error,
};

#[test]
#[ignore = "requires CUDA"]
fn complete_cycles_preserve_order_signs_and_first_failure() {
    check_cycles(53, [1.0, 2.0, 0.25, 3.0, 4.0]);
    // Cross both transpose tile edges and the shared/global FWHT boundary.
    check_cycles(15, [0.25; 17]);
    check_cycles(17, [0.25; 15]);
    check_cycles(19, [0.25; 255]);
    check_cycles(19, [0.25; 256]);
}

fn check_cycles<const N: usize>(m: usize, amplitudes: [f32; N]) {
    for hadamard in [false, true] {
        let zonal = ZonalInteractionMatrixPlan::new(m, amplitudes).unwrap();
        let orthogonal = HadamardInteractionMatrixPlan::new(m, amplitudes).unwrap();
        let (mut gpu, count) = if hadamard {
            (
                CudaStructuredInteractionMatrix::hadamard(0, &orthogonal).unwrap(),
                orthogonal.response_count(),
            )
        } else {
            (
                CudaStructuredInteractionMatrix::zonal(0, &zonal).unwrap(),
                zonal.response_count(),
            )
        };
        assert_ne!(gpu.input_device_address(), 0);
        assert!(gpu.upload_responses(&[1.0]).is_err());
        assert!(gpu.output_device_address().is_err());
        let mut cycle: Vec<_> = (0..count).map(|i| ((i * i + 3 * i) % 29) as f32).collect();
        cycle[0] = -0.0;
        cycle[m] = 0.0;
        let mut expected = vec![0.0; m * amplitudes.len()];
        let mut actual = expected.clone();
        let mut published = None;
        for frame in 0..6 {
            let mut input = cycle.clone();
            let mut amps = amplitudes;
            match frame {
                1 | 2 => {
                    input[0] = f32::MAX;
                    input[m] = -f32::MAX;
                    if frame == 1 {
                        input[count - 1] = f32::INFINITY;
                        input[count - 2] = f32::NAN;
                    }
                }
                3 => {
                    assert!(gpu.replace_amplitudes(&[1.0]).is_err());
                    assert!(gpu.replace_amplitudes(&[0.0; 5]).is_err());
                }
                4 | 5 => {
                    amps[2] = 0.5;
                    gpu.replace_amplitudes(&amps).unwrap();
                    input.reverse();
                    if frame == 5 {
                        input[count - 1] = f32::NAN
                    }
                }
                _ => {}
            }
            let cpu = if hadamard {
                let plan = HadamardInteractionMatrixPlan::new(m, amps).unwrap();
                plan.process(&mut expected, &mut plan.workspace(), &input)
            } else {
                let plan = ZonalInteractionMatrixPlan::new(m, amps).unwrap();
                plan.process(&mut expected, &mut plan.workspace(), &input)
            };
            gpu.upload_responses(&input).unwrap();
            let metadata = Some(SampleMetadata::new(frame, 0));
            match (cpu, gpu.process(metadata)) {
                (Ok(()), Ok(_)) => published = metadata,
                (Err(cpu), Err(Error::StructuredInteractionMatrix(device))) => {
                    assert_eq!(device, cpu)
                }
                other => panic!("{other:?}"),
            }
            assert_eq!(gpu.published_metadata(), published);
            gpu.download_output(&mut actual).unwrap();
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert!(gpu.download_output(&mut [0.0]).is_err());
    }
}

#[test]
#[ignore = "requires CUDA"]
fn rejected_pairs_do_not_rotate_calibration_history() {
    let plan = MatchedCalibrationDifferencingPlan::new(3, 257).unwrap();
    let mut gpu = CudaMatchedCalibrationDifferencing::new(0, &plan).unwrap();
    let mut history = plan.workspace();
    let mut expected = [0.0; 3];
    let mut reference = vec![0.0; 257];
    let mut status = MatchedCalibrationDifferencingStatus::default();
    assert!(gpu.upload_inputs(&[], &[]).is_err());
    assert!(gpu.upload_inputs(&expected, &[]).is_err());
    assert!(gpu.output_device_addresses().is_err());
    let mut published = None;
    for frame in 0..9 {
        let mut measurement = [frame as f32, 0.0, -3.5];
        let mut sample = vec![frame as f32; 257];
        match frame {
            1 => sample[256] = f32::MAX,
            2 => sample[256] = -f32::MAX,
            3 => {
                measurement[2] = f32::NAN;
                sample[0] = f32::NAN;
            }
            4 => sample[7] = f32::INFINITY,
            6 => {
                gpu.reset();
                history.reset();
                measurement[0] = f32::INFINITY;
            }
            _ => {}
        }
        let before = gpu.input_device_addresses();
        gpu.upload_inputs(&measurement, &sample).unwrap();
        let cpu = plan.process(
            MatchedCalibrationDifferencingOutput::new(&mut expected, &mut reference, &mut status),
            &mut history,
            MatchedCalibrationDifferencingInput::new(&measurement, &sample),
        );
        let metadata = Some(SampleMetadata::new(frame, 0));
        match (cpu, gpu.process(metadata)) {
            (Ok(()), Ok(_)) => {
                assert_ne!(before, gpu.input_device_addresses());
                published = metadata;
            }
            (Err(cpu), Err(Error::MatchedCalibrationDifferencing(device))) => {
                assert_eq!(device, cpu);
                assert_eq!(before, gpu.input_device_addresses());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(gpu.published_metadata(), published);
        assert!(
            gpu.output_device_addresses()
                .unwrap()
                .iter()
                .all(|&a| a != 0)
        );
        let mut a = [0.0; 3];
        let mut b = vec![0.0; 257];
        let filtered = gpu.download_outputs(&mut a, &mut b).unwrap();
        assert_eq!(
            filtered,
            status == MatchedCalibrationDifferencingStatus::Filtered
        );
        assert_eq!(a, expected);
        assert_eq!(b, reference);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stability_preserves_column_ties_and_ordered_frobenius_norms() {
    for (rows, n) in [(3, 1), (3, 3), (17, 33), (16, 257)] {
        let criteria = InteractionMatrixStabilityCriteria::new(0.25, 0.5, 0.5).unwrap();
        let mut plan = InteractionMatrixStabilityPlan::new(rows, n, criteria).unwrap();
        let mut gpu = CudaInteractionMatrixStability::new(0, &plan).unwrap();
        let mut expected = InteractionMatrixStabilityDiagnostics::default();
        assert!(gpu.upload_window(Window::FirstWindow, &[]).is_err());
        assert!(gpu.output_device_addresses().is_err());
        assert_ne!(
            gpu.input_device_addresses()[0],
            gpu.input_device_addresses()[1]
        );
        let mut published = None;
        for frame in 0..10 {
            let mut a: Vec<_> = (0..rows * n)
                .map(|i| 1.0 + (i % 7) as f32 * 0.125)
                .collect();
            let mut b = a.clone();
            match frame {
                1 => {
                    a[n] = f32::NAN;
                    b[0] = f32::INFINITY;
                }
                2 => b[rows * n - 1] = f32::NAN,
                3 => b.fill(f32::MAX),
                4 => b.iter_mut().for_each(|x| *x = -*x),
                5 => {
                    for i in (n - 1..rows * n).step_by(n) {
                        b[i] = 0.0;
                    }
                }
                6 => {
                    a.fill(0.0);
                    b.fill(0.0);
                }
                7 => {
                    a.fill(0.0);
                    b.fill(0.0);
                    a[0] = 0.25;
                    b[0] = 0.25;
                }
                8 => {
                    let assign = |v| PropertyAssignment {
                        id: 1,
                        value: PropertyValue::Float(v),
                    };
                    assert!(gpu.replace_properties(&[assign(-1.0)]).is_err());
                    gpu.replace_properties(&[assign(0.1)]).unwrap();
                    plan = plan.prepare_properties(&[assign(0.1)]).unwrap();
                    b.iter_mut().for_each(|x| *x *= 1.4);
                }
                9 if n == 3 => {
                    // At this boundary a one-ULP change in the column norm changes the status.
                    let threshold = PropertyAssignment {
                        id: 0,
                        value: PropertyValue::Float(f32::from_bits(0x3d47_ce07)),
                    };
                    gpu.replace_properties(&[threshold]).unwrap();
                    plan = plan.prepare_properties(&[threshold]).unwrap();
                    b.iter_mut().for_each(|x| *x *= 1.05);
                }
                _ => {}
            }
            let cpu = plan.process(
                &mut expected,
                &mut NoWorkspace,
                InteractionMatrixStabilityInput::new(&a, &b),
            );
            gpu.upload_window(Window::FirstWindow, &a).unwrap();
            gpu.upload_window(Window::SecondWindow, &b).unwrap();
            let metadata = Some(SampleMetadata::new(frame, 0));
            match (cpu, gpu.process(metadata)) {
                (Ok(()), Ok(_)) => published = metadata,
                (Err(cpu), Err(Error::InteractionMatrixStability(device))) => {
                    assert_eq!(device, cpu)
                }
                other => panic!("{other:?}"),
            }
            let [code, coordinate, norms, maximum, peak, frobenius] =
                gpu.output_device_addresses().unwrap();
            assert_eq!(
                (coordinate, maximum, peak, frobenius),
                (code + 8, norms + 8, code + 16, norms + 12)
            );
            assert_eq!(gpu.download_diagnostics().unwrap(), expected);
            if n == 3 && frame == 9 {
                assert_eq!(
                    expected.maximum_relative_column_difference().to_bits(),
                    0x3d47_ce07
                );
                assert!(expected.status().is_valid());
            }
            assert_eq!(gpu.published_metadata(), published);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn hadamard_order_larger_than_two_workgroup_widths() {
    let plan = HadamardInteractionMatrixPlan::new(3, [0.5_f32; 513]).unwrap();
    let mut gpu = CudaStructuredInteractionMatrix::hadamard(0, &plan).unwrap();
    let responses: Vec<_> = (0..plan.response_count())
        .map(|i| ((i * i + i) % 113) as f32 / 7.0)
        .collect();
    let mut expected = vec![0.0; 3 * 513];
    plan.process(&mut expected, &mut plan.workspace(), &responses)
        .unwrap();
    gpu.upload_responses(&responses).unwrap();
    let mut actual = vec![0.0; 3 * 513];
    for _ in 0..2 {
        gpu.process(None).unwrap();
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}
