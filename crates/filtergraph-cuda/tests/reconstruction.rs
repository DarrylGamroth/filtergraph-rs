#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    ChoppedImageKind, DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration,
    GemvError, PreparedGemvError, SampleMetadata, SampleTriggerState, SccReconstructorF32,
    SccReconstructorF32Configuration,
};
use filtergraph_cuda::{CudaDenseVectorReconstructor, Error};

const ROWS: usize = 2;
const COLUMNS: usize = 519;

#[test]
fn mixed_storage_plans_are_rejected_before_device_selection() {
    for coefficient_storage in ["fp16", "structured-fp32"] {
        let prepared =
            DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                input_count: 3,
                output_count: 2,
                initial_reconstructor: Some(vec![1., 2., 3., 4., 5., 6.]),
                input_schema: "test/reconstruction-input-f32/1".into(),
                output_schema: "test/reconstruction-output-f32/1".into(),
                reconstructor_schema: "test/reconstructor-f32/1".into(),
                coefficient_storage: coefficient_storage.into(),
            })
            .unwrap();
        assert!(matches!(
            CudaDenseVectorReconstructor::new(usize::MAX, prepared.plan()),
            Err(Error::ReconstructorPreparation(
                PreparedGemvError::InvalidCoefficientStorage
            ))
        ));
    }
}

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
    let prepared = SccReconstructorF32::prepare(SccReconstructorF32Configuration {
        controller_coordinate_count: COLUMNS,
        selected_pixel_count: 2,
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
