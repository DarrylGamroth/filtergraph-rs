#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, ChoppedImageKind, DenseVectorReconstructorF32,
    DenseVectorReconstructorF32Configuration, GemvError, PreparedGemvError, SampleMetadata,
    SampleTriggerState,
};
use filtergraph_cuda::{CudaDenseVectorReconstructor, Error};

const ROWS: usize = 2;
const COLUMNS: usize = 519;

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn dense_projection_retains_publication_and_metadata_after_rejection() {
    let mut matrix = vec![0.; ROWS * COLUMNS];
    matrix[0] = 2.;
    matrix[3] = -3.;
    matrix[COLUMNS + 18] = 0.5;
    let prepared = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: COLUMNS,
        output_count: ROWS,
        initial_reconstructor: Some(matrix.clone()),
        input_schema: filtergraph_algorithms::schemas::SCC_SELECTED_PIXEL_RESIDUALS_V1.into(),
        output_schema: filtergraph_algorithms::schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
        reconstructor_schema: filtergraph_algorithms::schemas::SCC_RECONSTRUCTOR_V1.into(),
        coefficient_storage: "fp32".into(),
    })
    .unwrap();
    let mut gpu = CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap();
    let mut image = vec![0.; COLUMNS];
    image[0] = 8.;
    image[3] = 2.;
    image[18] = 0.5;
    assert!(gpu.output_device_address().is_err());
    assert!(matches!(
        gpu.upload_input(&image[..COLUMNS - 1]),
        Err(Error::Reconstruction(GemvError::InputExtent))
    ));
    gpu.upload_input(&image).unwrap();
    let first = SampleMetadata::new(70, 0)
        .with_chopped_image_kind(Some(ChoppedImageKind::Fringed))
        .with_trigger_state(Some(SampleTriggerState::Low));
    assert_eq!(
        gpu.process_with_metadata(Some(first)).unwrap().metadata(),
        Some(first)
    );
    let address = gpu.output_device_address().unwrap();
    assert_ne!(address, gpu.input_device_address());
    let mut output = [0.; ROWS];
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, [10., 0.25]);
    assert!(matches!(
        gpu.download_output(&mut [0.; 3]),
        Err(Error::Reconstruction(GemvError::OutputExtent))
    ));

    matrix[0] = f32::MAX;
    gpu.replace_reconstructor(&matrix).unwrap();
    let second =
        SampleMetadata::new(71, 0).with_chopped_image_kind(Some(ChoppedImageKind::Unfringed));
    image[COLUMNS - 1] = f32::NAN; // Last block, under a zero coefficient in both rows.
    gpu.upload_input(&image).unwrap();
    assert!(matches!(
        gpu.process_with_metadata(Some(second)),
        Err(Error::Reconstruction(GemvError::NonFiniteInput))
    ));
    image[COLUMNS - 1] = 0.;
    gpu.upload_input(&image).unwrap();
    assert!(matches!(
        gpu.process_with_metadata(Some(second)),
        Err(Error::Reconstruction(GemvError::NonFiniteOutput))
    ));

    gpu.reset();
    assert_eq!(gpu.output_device_address().unwrap(), address);
    assert_eq!(gpu.published_metadata(), Some(first));
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, [10., 0.25]);
    matrix[0] = -2.;
    gpu.replace_reconstructor(&matrix).unwrap();
    assert!(matches!(
        gpu.replace_reconstructor(&matrix[..matrix.len() - 1]),
        Err(Error::ReconstructorPreparation(
            PreparedGemvError::MatrixExtent
        ))
    ));
    matrix[0] = f32::NAN;
    assert!(matches!(
        gpu.replace_reconstructor(&matrix),
        Err(Error::ReconstructorPreparation(
            PreparedGemvError::NonFiniteMatrix
        ))
    ));
    assert_eq!(
        gpu.process_with_metadata(Some(second)).unwrap().metadata(),
        Some(second)
    );
    assert_ne!(gpu.output_device_address().unwrap(), address);
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, [-22., 0.25]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn scc_uses_selected_residual_columns_and_supports_nonsquare_output() {
    let matrix: Vec<_> = (0..COLUMNS).flat_map(|i| [i as f32, -(i as f32)]).collect();
    let prepared = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_schema: filtergraph_algorithms::schemas::SCC_SELECTED_PIXEL_RESIDUALS_V1.into(),
        output_schema: filtergraph_algorithms::schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
        reconstructor_schema: filtergraph_algorithms::schemas::SCC_RECONSTRUCTOR_V1.into(),
        output_count: COLUMNS,
        input_count: 2,
        initial_reconstructor: Some(matrix),
        coefficient_storage: "fp32".into(),
    })
    .unwrap();
    let mut gpu = CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap();
    gpu.upload_input(&[2., 1.]).unwrap();
    gpu.process().unwrap();
    let mut error = vec![f32::NAN; COLUMNS];
    gpu.download_output(&mut error).unwrap();
    for (i, value) in error.into_iter().enumerate() {
        assert_eq!(value, i as f32);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn structured_storage_rebinds_keep_addresses_and_the_last_publication() {
    const N: usize = 259;
    let mut diagonal = vec![0.; N * N];
    for i in 0..N {
        diagonal[i * N + i] = 1.;
    }
    let mut plan = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: N,
        output_count: N,
        initial_reconstructor: Some(diagonal.clone()),
        input_schema: "test/reconstruction-input-f32/1".into(),
        output_schema: "test/reconstruction-output-f32/1".into(),
        reconstructor_schema: "test/reconstructor-f32/1".into(),
        coefficient_storage: "structured-fp32".into(),
    })
    .unwrap();
    let mut gpu = CudaDenseVectorReconstructor::new(0, plan.plan()).unwrap();
    let input: Vec<_> = (0..N)
        .map(|i| match i {
            0 => -0.,
            1 => f32::from_bits(1),
            _ => ((i % 15) as f32 - 7.) / 4.,
        })
        .collect();
    let input_address = gpu.input_device_address();
    let metadata = SampleMetadata::new(70, 0);
    gpu.upload_input(&input).unwrap();
    gpu.process_with_metadata(Some(metadata)).unwrap();
    let first = gpu.output_device_address().unwrap();

    let mut dense = diagonal.clone();
    dense[1] = 0.5;
    gpu.replace_reconstructor(&dense).unwrap();
    assert_eq!(gpu.input_device_address(), input_address);
    assert_eq!(gpu.output_device_address().unwrap(), first);
    let bad = [f32::NAN; N];
    gpu.upload_input(&bad).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::Reconstruction(GemvError::NonFiniteInput))
    ));
    assert_eq!(gpu.published_metadata(), Some(metadata));
    assert_eq!(gpu.output_device_address().unwrap(), first);

    let mut select = vec![0.; N * N];
    for i in 0..N {
        select[i * N + (i * 13 % (N - 1))] = 1.;
    }
    diagonal[0] = -0.;
    diagonal[N + 1] = 2.;
    diagonal[N * N - 1] = -2.;
    let mut actual = vec![0.; N];
    let mut expected = actual.clone();
    gpu.download_output(&mut actual).unwrap();
    assert!(
        actual
            .iter()
            .zip(&input)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    gpu.upload_input(&input).unwrap();
    for (matrix, exact_bits) in [(&select, true), (&dense, false), (&diagonal, true)] {
        let published = gpu.output_device_address().unwrap();
        plan.replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
            .unwrap()
            .unwrap();
        gpu.replace_reconstructor(matrix).unwrap();
        assert_eq!(gpu.input_device_address(), input_address);
        assert_eq!(gpu.output_device_address().unwrap(), published);
        DenseVectorReconstructorF32::process(&mut plan, &input, &mut expected).unwrap();
        gpu.process().unwrap();
        assert_ne!(gpu.output_device_address().unwrap(), published);
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
        if exact_bits {
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    assert!(gpu.published_metadata().is_none());
}

#[test]
#[ignore = "requires a CUDA device"]
fn compact_rectangular_selection_checks_unreferenced_input() {
    const WIDTH: usize = 519;
    let mut matrix = vec![0.; 2 * WIDTH];
    matrix[3] = 1.;
    matrix[WIDTH + 3] = 1.;
    let prepared = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: WIDTH,
        output_count: 2,
        initial_reconstructor: Some(matrix),
        input_schema: "test/reconstruction-input-f32/1".into(),
        output_schema: "test/reconstruction-output-f32/1".into(),
        reconstructor_schema: "test/reconstructor-f32/1".into(),
        coefficient_storage: "structured-fp32".into(),
    })
    .unwrap();
    let mut gpu = CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap();
    let mut input = [0.; WIDTH];
    input[3] = -f32::from_bits(1);
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    let published = gpu.output_device_address().unwrap();
    input[WIDTH - 1] = f32::INFINITY;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::Reconstruction(GemvError::NonFiniteInput))
    ));
    assert_eq!(gpu.output_device_address().unwrap(), published);
    let mut output = [0.; 2];
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output.map(f32::to_bits), [input[3].to_bits(); 2]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn dense_scc_and_shack_hartmann_use_prepared_fp32_and_row_scaled_binary16() {
    for storage in ["fp32", "fp16"] {
        let storage = storage.to_owned();
        let calibration = vec![
            1.0 + 3. / 2048.,
            0.,
            0.,
            0.,
            0.,
            -1e30,
            1e30,
            0.,
            0.,
            0.,
            1e-30,
            -2e-30,
        ];
        let mut dense =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                input_count: 4,
                output_count: 3,
                initial_reconstructor: Some(calibration.clone()),
                input_schema: "test/reconstruction-input-f32/1".into(),
                output_schema: "test/reconstruction-output-f32/1".into(),
                reconstructor_schema: "test/reconstructor-f32/1".into(),
                coefficient_storage: storage.clone(),
            })
            .unwrap();
        let mut scc =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                input_schema: filtergraph_algorithms::schemas::SCC_SELECTED_PIXEL_RESIDUALS_V1
                    .into(),
                output_schema: filtergraph_algorithms::schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
                reconstructor_schema: filtergraph_algorithms::schemas::SCC_RECONSTRUCTOR_V1.into(),
                output_count: 3,
                input_count: 4,
                initial_reconstructor: Some(calibration.clone()),
                coefficient_storage: storage.clone(),
            })
            .unwrap();
        let mut sh =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                output_count: 3,
                input_count: 4,
                input_schema: filtergraph_algorithms::schemas::SHACK_HARTMANN_SLOPES_V1.into(),
                reconstructor_schema: filtergraph_algorithms::schemas::SHWFS_RECONSTRUCTOR_V1
                    .into(),
                initial_reconstructor: Some(calibration.clone()),
                output_schema: filtergraph_algorithms::schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
                coefficient_storage: storage,
            })
            .unwrap();
        let mut devices = [dense.plan(), scc.plan(), sh.plan()]
            .map(|plan| CudaDenseVectorReconstructor::new(0, plan).unwrap());
        let input = [1., -1., 1., 0.5];
        for (cycle, replacement) in [
            calibration.clone(),
            calibration.iter().map(|x| *x * 2.).collect(),
        ]
        .iter()
        .enumerate()
        {
            dense
                .replace_parameter(2, AlgorithmInput::from(replacement.as_slice()))
                .unwrap()
                .unwrap();
            scc.replace_parameter(2, AlgorithmInput::from(replacement.as_slice()))
                .unwrap()
                .unwrap();
            sh.replace_parameter(2, AlgorithmInput::from(replacement.as_slice()))
                .unwrap()
                .unwrap();
            let mut expected = [[0.; 3]; 3];
            DenseVectorReconstructorF32::process(&mut dense, &input, &mut expected[0]).unwrap();
            DenseVectorReconstructorF32::process(&mut scc, &input, &mut expected[1]).unwrap();
            DenseVectorReconstructorF32::process(&mut sh, &input, &mut expected[2]).unwrap();
            for (gpu, expected) in devices.iter_mut().zip(expected) {
                let address = gpu.input_device_address();
                gpu.replace_reconstructor(replacement).unwrap();
                assert_eq!(gpu.input_device_address(), address);
                gpu.upload_input(&input).unwrap();
                gpu.process().unwrap();
                let mut actual = [f32::NAN; 3];
                gpu.download_output(&mut actual).unwrap();
                assert_eq!(
                    actual.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "cycle {cycle}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn tip_tilt_projection_rounds_before_subtraction_and_holds_on_rejection() {
    use filtergraph_algorithms::schemas::{
        REQUESTED_PDM_COMMAND_OPD_M_V1, TIP_TILT_OPD_COEFFICIENTS_M_V1, TIP_TILT_TO_ACTUATORS_V1,
    };
    let prepared = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: 2,
        output_count: 2,
        initial_reconstructor: None,
        input_schema: TIP_TILT_OPD_COEFFICIENTS_M_V1.into(),
        output_schema: REQUESTED_PDM_COMMAND_OPD_M_V1.into(),
        reconstructor_schema: TIP_TILT_TO_ACTUATORS_V1.into(),
        coefficient_storage: "fp32".into(),
    })
    .unwrap();
    let mut gpu = CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap();
    gpu.replace_reconstructor(&[-0.1, -0.6, 2., -2.]).unwrap();
    let mut output = [0.; 2];
    gpu.upload_input(&[f32::MAX; 2]).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output[1], 0.);
    assert_eq!(f32::from_bits(0x7e99999a) - output[0], f32::INFINITY);
    let held = output;
    for (y, error) in [
        (0., GemvError::NonFiniteOutput),
        (f32::NAN, GemvError::NonFiniteInput),
    ] {
        gpu.upload_input(&[f32::MAX, y]).unwrap();
        assert!(matches!(gpu.process(), Err(Error::Reconstruction(actual)) if actual == error));
        gpu.download_output(&mut output).unwrap();
        assert_eq!(output, held);
    }
    gpu.upload_input(&[1., 0.]).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, [-0.1, 2.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn controller_feedback_handles_partial_warps_and_holds_the_last_valid_result() {
    use filtergraph_algorithms::schemas::{
        CONTROLLER_CONSTRAINT_FEEDBACK_V1, NATIVE_PDM_CONSTRAINT_FEEDBACK_V1,
    };
    // Cover partial warps and both sides of the four-pair loop boundary.
    for (rows, columns) in [(13, 69), (4, 127), (4, 128), (4, 129), (2, 519)] {
        let prepared =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                input_count: columns,
                output_count: rows,
                initial_reconstructor: None,
                input_schema: NATIVE_PDM_CONSTRAINT_FEEDBACK_V1.into(),
                output_schema: CONTROLLER_CONSTRAINT_FEEDBACK_V1.into(),
                reconstructor_schema: "org.example.feedback/1".into(),
                coefficient_storage: "fp32".into(),
            })
            .unwrap();
        let mut gpu = CudaDenseVectorReconstructor::new(0, prepared.plan()).unwrap();
        let mut matrix = vec![0.; rows * columns];
        for row in matrix.chunks_exact_mut(columns) {
            row[0] = (1u64 << 60) as f32;
            row[1] = 1.;
            row[16] = -row[0];
        }
        gpu.replace_reconstructor(&matrix).unwrap();
        let mut input = vec![1.; columns];
        let mut output = vec![0.; rows];
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut output).unwrap();
        assert_eq!(output, vec![1.; rows]);
        matrix.fill(0.);
        matrix[0] = 2.;
        matrix[columns - 1] = -2.;
        gpu.replace_reconstructor(&matrix).unwrap();
        input[0] = f32::MAX;
        for (last, error) in [
            (0., GemvError::NonFiniteOutput),
            (f32::INFINITY, GemvError::NonFiniteInput),
        ] {
            input[columns - 1] = last;
            gpu.upload_input(&input).unwrap();
            assert!(matches!(gpu.process(),Err(Error::Reconstruction(actual)) if actual==error));
            gpu.download_output(&mut output).unwrap();
            assert_eq!(output, vec![1.; rows]);
        }
        input[columns - 1] = f32::MAX;
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut output).unwrap();
        assert_eq!(output, vec![0.; rows]);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS"]
fn progressive_compact_preserves_publication_and_plane_strides() {
    use filtergraph_algorithms::{CompactPlan, CompactShape};
    use filtergraph_cuda::CudaProgressiveCompact;
    let shape = CompactShape {
        channels: 2,
        side: 2,
        grid: 1,
        rank: 1,
        sparse: 1,
        modes: 1,
        outputs: 1,
    };
    // Select x[3] + x[4] from the two separable products, x[0]
    // from the sparse term and 2*x[7] from the residual.
    let fit = [
        0., 1., 1., 0., 0., 1., 1., 0., 1., 0., 2., 0., 0., 0., 0., 0., 0., 0., 1., 0.,
    ];
    let plan = CompactPlan::new(shape, &fit).unwrap();
    assert!(CudaProgressiveCompact::with_batch_size(0, &plan, 1, &[1, 0], true, 2, true).is_err());
    for (partials, batch, overlap) in [
        (false, 1, false),
        (true, 1, false),
        (true, 2, false),
        (false, 2, true),
    ] {
        let mut p =
            CudaProgressiveCompact::with_batch_size(0, &plan, 1, &[1, 0], partials, batch, overlap)
                .unwrap();
        let hi = [3., 4., 7., 8.];
        let lo = [1., 2., 5., 6.];
        let begin = |id| SampleMetadata::new(id, 1);
        let end = |id| SampleMetadata::new(id, 0).with_terminal(true);
        assert!(!p.process_block(&hi, begin(1)).unwrap());
        assert!(p.output_device_address().is_err());
        assert!(p.process_block(&lo, end(1)).unwrap());
        let mut result = [0.];
        p.download_output(&mut result).unwrap();
        assert_eq!(result, [26.]);
        let address = p.output_device_address().unwrap();
        assert!(!p.process_block(&hi, begin(2)).unwrap());
        assert!(p.process_block(&lo, end(3)).is_err());
        assert!(!p.process_block(&[f32::NAN; 4], begin(4)).unwrap());
        assert!(matches!(
            p.process_block(&lo, end(4)),
            Err(Error::Reconstruction(GemvError::NonFiniteInput))
        ));
        assert_eq!(p.output_device_address().unwrap(), address);
        assert!(!p.process_block(&hi, begin(5)).unwrap());
        assert!(p.process_block(&lo, end(5)).unwrap());
        p.download_output(&mut result).unwrap();
        assert_eq!(result, [26.]);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS"]
fn progressive_compact_batches_disjoint_rows() {
    use filtergraph_algorithms::{CompactPlan, CompactShape};
    use filtergraph_cuda::CudaProgressiveCompact;
    let shape = CompactShape {
        channels: 2,
        side: 4,
        grid: 1,
        rank: 1,
        sparse: 1,
        modes: 1,
        outputs: 1,
    };
    let mut fit: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    fit.extend([0., 0., 1.]);
    fit.extend([1.; 32]);
    fit.push(0.);
    let plan = CompactPlan::new(shape, &fit).unwrap();
    let x: Vec<f32> = (1..=32).map(|i| i as f32).collect();
    let mut expected = [0.];
    plan.workspace().apply(&plan, &mut expected, &x).unwrap();
    for order in [[1, 2, 0, 3], [3, 1, 2, 0]] {
        for overlap in [false, true] {
            let mut worker =
                CudaProgressiveCompact::with_batch_size(0, &plan, 1, &order, false, 2, overlap)
                    .unwrap();
            for (i, row) in order.into_iter().enumerate() {
                let at = 4 * row;
                let block = [&x[at..at + 4], &x[16 + at..20 + at]].concat();
                let meta = SampleMetadata::new(1, row as u32).with_terminal(i == 3);
                assert_eq!(worker.process_block(&block, meta).unwrap(), i == 3);
            }
            let mut result = [0.];
            worker.download_output(&mut result).unwrap();
            assert_eq!(result, expected);
        }
    }
}
