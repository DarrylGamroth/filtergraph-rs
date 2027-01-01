#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProperties, DocrimeClosedLoopInteractionMatrixPlan as Closed,
    DocrimeConditioningCriteria as Criteria, DocrimeCovarianceInput, DocrimeCovariancePlan,
    DocrimeCovariances, DocrimeInteractionMatrixDiagnostics as Diagnostics,
    DocrimeInteractionMatrixOutput as Output, DocrimeOpenLoopInteractionMatrixPlan as Open,
    PropertyAssignment, PropertyValue, SampleMetadata,
};
use filtergraph_cuda::{CudaDocrimeCovariance, CudaDocrimeInteractionMatrix as Solve, Error};

fn exact(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} versus {b}");
    }
}

#[test]
fn covariance_rejects_unaddressable_means_before_opening_a_device() {
    let plan = DocrimeCovariancePlan::new(usize::MAX, 1).unwrap();
    assert!(matches!(
        CudaDocrimeCovariance::new(usize::MAX, &plan),
        Err(Error::Invalid(_))
    ));
}

#[test]
#[ignore = "requires CUDA"]
fn covariance_fan_out_uses_only_committed_device_slots() {
    let plan = DocrimeCovariancePlan::with_sample_limit(257, 2, 4).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaDocrimeCovariance::new(0, &plan).unwrap();
    let criteria = Criteria::new(0.01, 0.99, 0.001).unwrap();
    let open = Open::new(257, 2, criteria).unwrap();
    let closed = Closed::new(257, 2, 0.375, criteria).unwrap();
    let mut a = Solve::open_loop_from(&gpu, &open).unwrap();
    let mut b = Solve::closed_loop_from(&gpu, &closed).unwrap();
    let other = CudaDocrimeCovariance::new(0, &plan).unwrap();
    assert!(a.process_accumulated(&other).is_err());
    assert!(a.process_accumulated(&gpu).is_err());
    assert!(b.input_device_addresses().is_err());
    assert!(b.process(None).is_err());
    assert!(Solve::open_loop_from(&gpu, &Open::new(1, 2, criteria).unwrap()).is_err());
    assert!(gpu.output_device_addresses().is_err());
    assert!(gpu.input_device_addresses().iter().all(|&p| p != 0));
    assert!(
        gpu.upload_inputs(DocrimeCovarianceInput::new(&[], &[]))
            .is_err()
    );
    assert!(
        gpu.upload_inputs(DocrimeCovarianceInput::new(&[0.; 257], &[]))
            .is_err()
    );
    let mut published = None;
    let mut cross = vec![0.; 514];
    let mut square = [0.; 4];
    for (i, command) in [
        [1., 0.],
        [0., 1.],
        [f32::NAN, 0.],
        [-1., 0.],
        [0., -1.],
        [f32::INFINITY, 2.],
        [1., 2.],
        [1., -1.],
        [f32::MAX, 1.],
        [0., 1.],
    ]
    .into_iter()
    .enumerate()
    {
        if i == 6 {
            cpu.reset();
            gpu.reset();
        }
        let mut measurement: Vec<f32> = (0..257).map(|k| ((k + i) % 13) as f32 * 0.1).collect();
        if i == 2 || i == 6 {
            measurement[256] = f32::NAN;
        }
        let input = DocrimeCovarianceInput::new(&measurement, &command);
        let result = plan.process((), &mut cpu, input);
        let metadata = Some(SampleMetadata::new(i as u64, 0));
        gpu.upload_inputs(input).unwrap();
        match (result, gpu.process(metadata)) {
            (Ok(()), Ok(_)) => published = metadata,
            (Err(expected), Err(Error::DocrimeCovariance(actual))) => assert_eq!(actual, expected),
            other => panic!("{other:?}"),
        }
        assert_eq!(gpu.published_metadata(), published);
        let [_, _, count, complete] = gpu.output_device_addresses().unwrap();
        assert_eq!(complete, count + 8);
        if i == 6 {
            assert_eq!(
                gpu.download_outputs(&mut cross, &mut square).unwrap(),
                (4, true)
            );
            continue;
        }
        // First solve on slot one. Rejected inputs leave both consumers bound to the prior pair.
        if i > 0 {
            for closed_loop in [false, true] {
                let mut expected = vec![0.; 514];
                let mut diagnostics = Diagnostics::default();
                let out = Output::new(&mut expected, &mut diagnostics);
                let solve = if closed_loop {
                    closed
                        .process(out, &mut closed.workspace(), cpu.covariances())
                        .unwrap();
                    &mut b
                } else {
                    open.process(out, &mut open.workspace(), cpu.covariances())
                        .unwrap();
                    &mut a
                };
                solve.process_accumulated(&gpu).unwrap();
                assert_eq!(solve.published_metadata(), published);
                let mut actual = vec![0.; 514];
                solve.download_output(&mut actual).unwrap();
                exact(&actual, &expected);
                assert_eq!(solve.download_diagnostics().unwrap(), diagnostics);
            }
        }
        let record = gpu.download_outputs(&mut cross, &mut square).unwrap();
        assert_eq!(record, (cpu.sample_count() as u64, cpu.sample_count() == 4));
        exact(&cross, cpu.measurement_corrector_cross_covariance_sum());
        exact(&square, cpu.corrector_covariance_sum());
    }
    drop(gpu);
    assert!(a.process_accumulated(&other).is_err());
    assert!(a.output_device_addresses().is_ok());
}

#[test]
#[ignore = "requires CUDA"]
fn conditioning_dispositions_and_arithmetic_errors_follow_cpu_priority() {
    let criteria = Criteria::new(0.25, 0.9, 0.01).unwrap();
    let open = Open::new(3, 3, criteria).unwrap();
    let closed = Closed::new(3, 3, 1., criteria).unwrap();
    let gain = |v| PropertyAssignment {
        id: 0,
        value: PropertyValue::Float(v),
    };
    for closed_loop in [false, true] {
        let mut gpu = if closed_loop {
            Solve::closed_loop(0, &closed)
        } else {
            Solve::open_loop(0, &open)
        }
        .unwrap();
        assert!(
            gpu.input_device_addresses()
                .unwrap()
                .iter()
                .all(|&p| p != 0)
        );
        assert!(gpu.output_device_addresses().is_err());
        assert!(gpu.replace_properties(&[gain(-1.)]).is_err());
        let assignment = gain(if closed_loop { 0.4 } else { 0.9 });
        gpu.replace_properties(&[assignment]).unwrap();
        let closed = closed.prepare_properties(&[gain(0.4)]).unwrap();
        let mut expected = [0.; 9];
        let mut diagnostics = Diagnostics::default();
        let mut published = None;
        for i in 0..14 {
            let mut cross = [2., 5., 1., 4., 3., 2., 6., 1., 2.];
            let mut square = [8., 2., 1., 2., 12., 3., 1., 3., 9.];
            let mut count = 3;
            match i {
                1 => count = 1,
                2 => {
                    square[1] = 3.;
                    count = 2;
                }
                3 => cross[0] = f32::NAN,
                4 => square = [8., 0., 0., 0., 0., 0., 0., 0., 9.],
                5 => square = [4., 4., 0., 4., 4., 0., 0., 0., 9.],
                6 => square = [10., 7.5, 7.5, 7.5, 10., -7.5, 7.5, -7.5, 10.],
                7 => square = [100., 0., 0., 0., 75., 0., 0., 0., 0.5],
                8 => {
                    cross.fill(f32::MAX);
                    square = [0.5, 0., 0., 0., 0.5, 0., 0., 0., 0.5];
                }
                9 => count = (1 << 24) + 2,
                10 => count = usize::MAX,
                11 => count = 4,
                12 => {
                    square[6] = f32::NAN;
                    cross[8] = f32::INFINITY;
                }
                13 => {
                    square[6] = f32::NAN;
                    count = 1;
                }
                _ => {}
            }
            let input = DocrimeCovariances::new(count, &cross, &square);
            let out = Output::new(&mut expected, &mut diagnostics);
            let cpu = if closed_loop {
                closed.process(out, &mut closed.workspace(), input)
            } else {
                open.process(out, &mut open.workspace(), input)
            };
            gpu.upload_inputs(input).unwrap();
            let metadata = Some(SampleMetadata::new(i, 0));
            match (cpu, gpu.process(metadata)) {
                (Ok(()), Ok(_)) => published = metadata,
                (Err(expected), Err(Error::DocrimeInteractionMatrix(actual))) => {
                    assert_eq!(actual, expected)
                }
                other => panic!("case {i}: {other:?}"),
            }
            let [_, code, coordinates, count, range, correlation, pivot] =
                gpu.output_device_addresses().unwrap();
            assert_eq!(
                (coordinates, count, correlation, pivot),
                (code + 8, code + 24, range + 8, range + 12)
            );
            let mut actual = [0.; 9];
            gpu.download_output(&mut actual).unwrap();
            exact(&actual, &expected);
            assert_eq!(gpu.download_diagnostics().unwrap(), diagnostics);
            assert_eq!(gpu.published_metadata(), published);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn covariance_updates_exactly_symmetric_sums_across_workgroups() {
    let plan = DocrimeCovariancePlan::new(2, 257).unwrap();
    let mut workspace = plan.workspace();
    let mut gpu = CudaDocrimeCovariance::new(0, &plan).unwrap();
    let mut cross = vec![0.; 2 * 257];
    let mut square = vec![0.; 257 * 257];
    for i in 0..6 {
        let values = [i as f32 * 0.7, 2.5];
        let corrector: Vec<_> = (0..257)
            .map(|k| ((k * 17 + i * 7) % 31) as f32 * 0.11)
            .collect();
        let input = DocrimeCovarianceInput::new(&values, &corrector);
        plan.process((), &mut workspace, input).unwrap();
        gpu.upload_inputs(input).unwrap();
        gpu.process(None).unwrap();
        assert_eq!(
            gpu.download_outputs(&mut cross, &mut square).unwrap(),
            (i + 1, false)
        );
        exact(
            &cross,
            workspace.measurement_corrector_cross_covariance_sum(),
        );
        exact(&square, workspace.corrector_covariance_sum());
    }
}

#[test]
#[ignore = "requires CUDA"]
fn factor_columns_span_multiple_lane_strides() {
    for (m, n) in [(37, 17), (35, 32), (259, 257)] {
        let plan = Open::new(m, n, Criteria::new(0.1, 0.9, 0.01).unwrap()).unwrap();
        let mut gpu = Solve::open_loop(0, &plan).unwrap();
        let mut covariance = vec![0.; n * n];
        for i in 0..n {
            covariance[i * n + i] = 4.;
            if i > 0 {
                covariance[i * n + i - 1] = 0.125;
                covariance[(i - 1) * n + i] = 0.125;
            }
        }
        let cross: Vec<_> = (0..m * n).map(|i| (i % 13) as f32 * 0.03125).collect();
        let input = DocrimeCovariances::new(3, &cross, &covariance);
        let mut diagnostics = Diagnostics::default();
        let mut expected = vec![0.; cross.len()];
        plan.process(
            Output::new(&mut expected, &mut diagnostics),
            &mut plan.workspace(),
            input,
        )
        .unwrap();
        gpu.upload_inputs(input).unwrap();
        gpu.process(None).unwrap();
        let mut actual = vec![0.; cross.len()];
        gpu.download_output(&mut actual).unwrap();
        exact(&actual, &expected);
        assert_eq!(gpu.download_diagnostics().unwrap(), diagnostics);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn conditioning_preserves_pair_order_and_failed_replay_publication() {
    // Partial final block and warp, with only one output row for scratch.
    // Dense terms extend past four warps in back substitution.
    let n = 131;
    let plan = Open::new(1, n, Criteria::new(0.25, 0.75, 0.01).unwrap()).unwrap();
    let mut gpu = Solve::open_loop(0, &plan).unwrap();
    let mut workspace = plan.workspace();
    let mut expected = vec![0.; n];
    let mut diagnostics = Diagnostics::default();
    let mut published = None;
    for step in 0..11 {
        let mut cross: Vec<_> = (0..n).map(|i| (i as f32 - 31.) / 7.).collect();
        let mut square = vec![0.; n * n];
        for row in 0..n {
            square[row * n + row] = 1.;
            for col in 0..row {
                let x = ((row * col % 11) as f32 - 5.) / 512.;
                square[row * n + col] = x;
                square[col * n + row] = x;
            }
        }
        let mut count = 2;
        match step {
            1 => {
                // The first maximum is in lane 31. Ties in lane 0 and in
                // another block must not replace its coordinates.
                for (i, j) in [(10, 31), (10, 32), (10, 66), (17, 32)] {
                    square[i * n + j] = -0.875;
                    square[j * n + i] = -0.875;
                }
            }
            2..=4 => {
                square[0] = 0.25;
                square[1] = f32::MAX;
                square[n] = f32::MAX;
                if step == 3 {
                    square[n * n - 1] = 0.;
                }
                if step == 4 {
                    count = 1;
                }
            }
            5 => square[n * n - 2] = 2.,
            6 => {
                square[1] = f32::NAN;
                cross[n - 1] = f32::INFINITY;
            }
            7 => {
                // Finite inputs overflow in the final partial forward panel.
                square[n * n - 1] = 0.5;
                cross[n - 1] = f32::MAX;
            }
            8 => {
                // All pair tests pass, but the pivot just inside the third
                // panel fails. No later update may overwrite its diagnostics.
                for (i, j, value) in [(30, 31, 0.625), (30, 32, 0.625), (31, 32, -0.625)] {
                    square[i * n + j] = value;
                    square[j * n + i] = value;
                }
            }
            9 => {
                // Row 33 belongs to lane 1, but row 31 wins the tie.
                for (i, j) in [(31, 66), (33, 34)] {
                    square[i * n + j] = 0.875;
                    square[j * n + i] = 0.875;
                }
            }
            _ => {}
        }
        let input = DocrimeCovariances::new(count, &cross, &square);
        let cpu = plan.process(
            Output::new(&mut expected, &mut diagnostics),
            &mut workspace,
            input,
        );
        gpu.upload_inputs(input).unwrap();
        let metadata = Some(SampleMetadata::new(step, 0));
        match (cpu, gpu.process(metadata)) {
            (Ok(()), Ok(_)) => published = metadata,
            (Err(a), Err(Error::DocrimeInteractionMatrix(b))) => assert_eq!(a, b),
            other => panic!("step {step}: {other:?}"),
        }
        let mut actual = vec![0.; n];
        gpu.download_output(&mut actual).unwrap();
        exact(&actual, &expected);
        assert_eq!(gpu.download_diagnostics().unwrap(), diagnostics);
        assert_eq!(gpu.published_metadata(), published);
    }
}
