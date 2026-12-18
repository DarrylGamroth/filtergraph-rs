//! Hardware qualification of standalone pyramid reconstruction declarations.
#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration,
    GemvError, PreparedGemvError, schemas::CONTROLLER_RESIDUAL_ERROR_V1,
};
use filtergraph_cuda::{CudaPyramidReconstructor, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn reconstruct_differential_pairs_in_canonical_column_order() {
    let mut cpu = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_schema: filtergraph_algorithms::schemas::PYRAMID_I4Q_SIGNAL_V1.into(),
        reconstructor_schema: filtergraph_algorithms::schemas::PYRAMID_I4Q_RECONSTRUCTOR_V1.into(),
        coefficient_storage: "fp32".into(),
        output_count: 2,
        input_count: 6,
        initial_reconstructor: Some(vec![1., 2., 4., 8., 16., 32., -1., 0., 0.5, 0., -0.25, 0.]),
        output_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
    })
    .unwrap();
    let mut gpu = CudaPyramidReconstructor::differential(0, cpu.plan()).unwrap();
    let input = [1., 10., 2., 20., 3., 30.];
    let (mut expected, mut actual) = ([0.; 2], [0.; 2]);
    DenseVectorReconstructorF32::process(&mut cpu, &input, &mut expected).unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual, [1377., -4.5]);
    assert_eq!(actual, expected);
    let published = gpu.output_device_address().unwrap();

    let bad_matrix = [f32::NAN; 12];
    assert!(matches!(
        gpu.replace_reconstructor(&bad_matrix),
        Err(Error::ReconstructorPreparation(
            PreparedGemvError::NonFiniteMatrix
        ))
    ));
    assert!(matches!(
        gpu.upload_input(&input[..5]),
        Err(Error::Reconstruction(GemvError::InputExtent))
    ));
    let overflow = [f32::MAX; 6];
    let mut invalid = overflow;
    invalid[5] = f32::NAN;
    gpu.upload_input(&invalid).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::Reconstruction(GemvError::NonFiniteInput))
    ));
    gpu.upload_input(&overflow).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::Reconstruction(GemvError::NonFiniteOutput))
    ));
    assert_eq!(gpu.output_device_address().unwrap(), published);
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual, expected);

    let mut matrix = [-1., 0., 0.5, 0., -0.25, 0., 0., 0., 0., 0., 0., 0.];
    cpu.replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
        .unwrap()
        .unwrap();
    gpu.replace_reconstructor(&matrix).unwrap();
    matrix.fill(f32::NAN);
    gpu.reset();
    assert_eq!(gpu.output_device_address().unwrap(), published);
    DenseVectorReconstructorF32::process(&mut cpu, &overflow, &mut expected).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual, [-0.75 * f32::MAX, 0.]);
    assert_eq!(actual, expected);
    assert_ne!(gpu.output_device_address().unwrap(), published);
}

#[test]
#[ignore = "requires a CUDA device"]
fn reconstruct_pupil_major_pixels_with_all_prepared_coefficient_storage() {
    const SELECTED: usize = 67;
    const COLUMNS: usize = 4 * SELECTED;
    const ROWS: usize = 3;
    let matrix: Vec<_> = (0..ROWS * COLUMNS)
        .map(|i| ((i * 11 % 37) as f32 - 18.) / 16.)
        .collect();
    let input: Vec<_> = (0..COLUMNS)
        .map(|i| ((i * 17 % 29) as f32 - 14.) / 8.)
        .collect();
    for storage in ["fp32", "fp16", "fp32-row-major"] {
        let mut cpu =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                output_count: ROWS,
                input_count: SELECTED * 4,
                input_schema: filtergraph_algorithms::schemas::PYRAMID_RECONSTRUCTION_PIXELS_V1
                    .into(),
                reconstructor_schema: filtergraph_algorithms::schemas::PWFS_RECONSTRUCTOR_V1.into(),
                initial_reconstructor: Some(matrix.clone()),
                output_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
                coefficient_storage: storage.into(),
            })
            .unwrap();
        let mut gpu = CudaPyramidReconstructor::pupil(0, cpu.plan()).unwrap();
        assert!(gpu.output_device_address().is_err());
        let (mut expected, mut actual) = ([0.; ROWS], [0.; ROWS]);
        gpu.upload_input(&input).unwrap();
        DenseVectorReconstructorF32::process(&mut cpu, &input, &mut expected).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected, "{storage}");

        let mut coeffs = vec![0.; ROWS * COLUMNS];
        coeffs[0] = 1.0 + 3.0 / 2048.0; // Rounds up to the even binary16 mantissa.
        coeffs[COLUMNS + 7] = 2.0e-30;
        coeffs[2 * COLUMNS + COLUMNS - 1] = -2.0e30;
        cpu.replace_parameter(2, AlgorithmInput::from(coeffs.as_slice()))
            .unwrap()
            .unwrap();
        gpu.replace_reconstructor(&coeffs).unwrap();
        DenseVectorReconstructorF32::process(&mut cpu, &input, &mut expected).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected, "{storage} replacement");
        let published = gpu.output_device_address().unwrap();
        let mut invalid = input.clone();
        invalid[COLUMNS - 1] = f32::INFINITY;
        gpu.upload_input(&invalid).unwrap();
        assert!(matches!(
            gpu.process(),
            Err(Error::Reconstruction(GemvError::NonFiniteInput))
        ));
        assert_eq!(gpu.output_device_address().unwrap(), published);
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(matches!(
            gpu.download_output(&mut [0.; ROWS + 1]),
            Err(Error::Reconstruction(GemvError::OutputExtent))
        ));
    }
}
