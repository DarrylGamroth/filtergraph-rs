#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmProcessResult, CurvaturePairedChannelF32Configuration, CurvaturePairedChannelPlan,
    CurvaturePairedImageF32Configuration, CurvaturePairedImagePlan, CurvaturePairedSignalError,
};
use filtergraph_cuda::{CudaCurvature, Error};

const SIGNATURE: u64 = 0x6789_abcd_0123_4567;
const NEXT_SIGNATURE: u64 = 0x789a_bcde_0123_4567;

fn reject(result: Result<AlgorithmProcessResult, Error>, expected: CurvaturePairedSignalError) {
    assert!(
        matches!(result, Err(Error::Curvature(actual)) if actual == expected),
        "{result:?}"
    );
}

fn assert_output(gpu: &mut CudaCurvature, expected: [f32; 6]) {
    let mut actual = [f32::NAN; 6];
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}

#[test]
#[ignore = "requires a CUDA device"]
fn paired_image_preserves_tile_order_and_admits_the_entire_detector() {
    let plan = CurvaturePairedImagePlan::new(CurvaturePairedImageF32Configuration {
        image_size: (5, 15),
        signal_size: (2, 3),
        branch_size: (4, 6),
        positive_branch_origin: [1, 1],
        negative_branch_origin: [0, 8],
        curvature_support: Some(vec![true, true, false, true, true, false]),
        initial_reference_signal: Some(vec![0., 0.25, -1., 2., 0.125, 0.]),
        initial_branch_scales: None,
        initial_calibration_signature: SIGNATURE,
    })
    .unwrap();
    let mut gpu = CudaCurvature::image(0, &plan).unwrap();
    let input_address = gpu.input_device_address();
    assert!(gpu.output_device_address().is_err());
    assert!(gpu.download_output(&mut [0.; 6]).is_err());
    assert!(matches!(
        gpu.upload_input(&[0.; 6]),
        Err(Error::Curvature(CurvaturePairedSignalError::Extent))
    ));

    let mut input = [[0.; 15]; 5];
    // At the first positive tile, column-then-row gives 2 and row-then-column gives 3.
    input[1][1] = 16_777_216.;
    input[2][1] = 1.;
    input[1][2] = -16_777_216.;
    input[2][2] = 2.;
    input[0][8] = 1.;
    input[3][1] = 2.;
    input[2][8] = 2.;
    input[1][3] = f32::MAX;
    input[2][3] = f32::MAX;
    input[3][3] = -0.;
    input[1][5] = f32::MAX;
    input[0][12] = f32::MAX / 2.;
    let expected = [
        f32::from_bits(0x3eaa_aaab),
        -0.25,
        0.,
        0.,
        f32::from_bits(0x3e55_5556),
        0.,
    ];
    gpu.upload_input(input.as_flattened()).unwrap();
    assert_eq!(
        gpu.process(SIGNATURE).unwrap(),
        AlgorithmProcessResult::complete()
    );
    assert_output(&mut gpu, expected);
    let published = gpu.output_device_address().unwrap();
    assert_ne!(published, input_address);
    assert!(matches!(
        gpu.download_output(&mut [0.; 75]),
        Err(Error::Curvature(CurvaturePairedSignalError::Extent))
    ));

    let mut invalid = input;
    invalid[2][5] = f32::MAX; // Overflow in a supported tile.
    invalid[4][14] = f32::NAN; // Outside both branch rectangles.
    gpu.upload_input(invalid.as_flattened()).unwrap();
    reject(
        gpu.process(NEXT_SIGNATURE),
        CurvaturePairedSignalError::CalibrationMismatch,
    );
    reject(
        gpu.process(SIGNATURE),
        CurvaturePairedSignalError::NonFiniteInput,
    );
    invalid[4][14] = 0.;
    gpu.upload_input(invalid.as_flattened()).unwrap();
    reject(
        gpu.process(SIGNATURE),
        CurvaturePairedSignalError::NonFiniteOutput,
    );
    gpu.reset();
    assert_eq!(gpu.output_device_address().unwrap(), published);
    assert_output(&mut gpu, expected);
    gpu.upload_input(input.as_flattened()).unwrap();
    assert_eq!(
        gpu.process(SIGNATURE).unwrap(),
        AlgorithmProcessResult::complete()
    );
    assert_eq!(gpu.input_device_address(), input_address);
    assert_output(&mut gpu, expected);
}

#[test]
#[ignore = "requires a CUDA device"]
fn paired_channel_maps_the_grid_and_uses_the_adopted_calibration() {
    const COLUMNS: usize = 131;
    let plan = CurvaturePairedChannelPlan::new(CurvaturePairedChannelF32Configuration {
        input_branch_rows: 4,
        input_channels: COLUMNS,
        signal_size: (2, 3),
        positive_branch_row: 3,
        negative_branch_row: 1,
        channel_offsets: vec![130, 2, 90, 2, 101, 5],
        curvature_support: Some(vec![true, false, true, true, false, true]),
        initial_reference_signal: Some(vec![0.125, 3., 0.25, 0., -2., 1.]),
        initial_branch_scales: None,
        initial_calibration_signature: SIGNATURE,
    })
    .unwrap();
    let mut gpu = CudaCurvature::channel(0, &plan).unwrap();
    let input_address = gpu.input_device_address();
    let mut input = [[0.; COLUMNS]; 4];
    input[3][130] = f32::MAX;
    input[1][130] = -f32::MAX / 2.;
    input[3][2] = f32::EPSILON.next_up();
    input[1][2] = -0.;
    input[3][90] = f32::EPSILON;
    input[1][5] = -0.;

    gpu.upload_input(input.as_flattened()).unwrap();
    reject(
        gpu.process(NEXT_SIGNATURE),
        CurvaturePairedSignalError::CalibrationMismatch,
    );
    assert!(gpu.output_device_address().is_err());
    assert_eq!(
        gpu.process(SIGNATURE).unwrap(),
        AlgorithmProcessResult::complete()
    );
    let expected = [2.875, 0., 0., f32::from_bits(0x3f00_0001), 0., 0.];
    assert_output(&mut gpu, expected);
    let published = gpu.output_device_address().unwrap();
    assert_ne!(published, input_address);

    // Replacements receive row-major calibration matrices. Output stays column-major.
    let mut support = [false, true, true, true, false, true];
    let mut reference = [10., 20., 30., 40., 50., 60.];
    let mut scales = [0.5, 2.];
    gpu.replace_support(&support).unwrap();
    gpu.replace_reference(&reference).unwrap();
    gpu.replace_branch_scales(&scales).unwrap();
    gpu.replace_calibration_signature(NEXT_SIGNATURE).unwrap();
    support.fill(false);
    reference.fill(-1.);
    scales.fill(1.);
    assert_eq!(gpu.output_device_address().unwrap(), published);
    assert_output(&mut gpu, expected);
    for error in [
        gpu.replace_support(&[true; 5]),
        gpu.replace_reference(&[1.; 5]),
        gpu.replace_reference(&[f32::NAN; 6]),
        gpu.replace_branch_scales(&[1.]),
        gpu.replace_branch_scales(&[1., -0.]),
        gpu.replace_branch_scales(&[f32::INFINITY, 1.]),
    ] {
        assert!(
            matches!(
                error,
                Err(Error::Curvature(CurvaturePairedSignalError::Configuration))
            ),
            "{error:?}"
        );
    }

    input[3][2] = 8.;
    input[1][2] = 2.;
    input[3][90] = 12.;
    input[1][90] = 3.;
    input[3][101] = 4.;
    input[1][101] = f32::MAX;
    input[3][129] = f32::INFINITY; // Unmapped channel, in the last input block.
    gpu.upload_input(input.as_flattened()).unwrap();
    reject(
        gpu.process(SIGNATURE),
        CurvaturePairedSignalError::CalibrationMismatch,
    );
    reject(
        gpu.process(NEXT_SIGNATURE),
        CurvaturePairedSignalError::NonFiniteInput,
    );
    input[3][129] = 0.;
    gpu.upload_input(input.as_flattened()).unwrap();
    reject(
        gpu.process(NEXT_SIGNATURE),
        CurvaturePairedSignalError::NonFiniteOutput,
    );
    gpu.reset();
    assert_eq!(gpu.output_device_address().unwrap(), published);
    assert_output(&mut gpu, expected);

    input[1][101] = 1.;
    gpu.upload_input(input.as_flattened()).unwrap();
    assert_eq!(
        gpu.process(NEXT_SIGNATURE).unwrap(),
        AlgorithmProcessResult::complete()
    );
    assert_eq!(gpu.input_device_address(), input_address);
    assert_output(&mut gpu, [0., -40., -20., 0., -30., 0.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn paired_channel_writes_every_output_when_the_grid_is_larger_than_input() {
    const OUTPUT_LEN: usize = 9 * 31;
    let plan = CurvaturePairedChannelPlan::new(CurvaturePairedChannelF32Configuration {
        input_branch_rows: 2,
        input_channels: 3,
        signal_size: (9, 31),
        positive_branch_row: 0,
        negative_branch_row: 1,
        channel_offsets: (0..OUTPUT_LEN).map(|index| index % 3).collect(),
        curvature_support: None,
        initial_reference_signal: None,
        initial_branch_scales: None,
        initial_calibration_signature: SIGNATURE,
    })
    .unwrap();
    let mut gpu = CudaCurvature::channel(0, &plan).unwrap();
    gpu.upload_input(&[1., 1., 1., 1., 1., 1.]).unwrap();
    gpu.process(SIGNATURE).unwrap();

    gpu.upload_input(&[f32::MAX, 1., f32::MAX / 2., f32::MAX / 2., 1., f32::MAX])
        .unwrap();
    gpu.process(SIGNATURE).unwrap();
    let mut actual = [f32::NAN; OUTPUT_LEN];
    gpu.download_output(&mut actual).unwrap();
    for (index, value) in actual.into_iter().enumerate() {
        let expected = [0x3eaa_aaab, 0, 0xbeaa_aaab][index % 3];
        assert_eq!(value.to_bits(), expected, "element {index}");
    }
}
