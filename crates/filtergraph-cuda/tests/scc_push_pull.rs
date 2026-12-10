#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, SampleMetadata, SccPushPullImageKind, SccPushPullResponseError,
    SccPushPullResponseInput, SccPushPullResponsePlan,
};
use filtergraph_cuda::{CudaSccPushPullResponse, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn ordered_four_image_errors_preserve_the_last_response() {
    const N: usize = 819;
    fn inputs(images: &[[f32; N]; 4]) -> SccPushPullResponseInput<'_, f32> {
        SccPushPullResponseInput::new(&images[0], &images[1], &images[2], &images[3])
    }

    let plan = SccPushPullResponsePlan::new(N).unwrap();
    let mut gpu = CudaSccPushPullResponse::new(0, &plan).unwrap();
    assert!(gpu.output_device_address().is_err());
    let mut images = [[1.5; N], [2.; N], [4.25; N], [1.25; N]];
    images[0][0] = f32::from_bits(1);
    images[1][0] = 0.;
    images[2][0] = -0.;
    images[3][0] = 0.;
    assert!(matches!(
        gpu.upload_inputs(SccPushPullResponseInput::new(
            &[1.],
            &images[1],
            &images[2],
            &images[3]
        )),
        Err(Error::SccPushPullResponse(
            SccPushPullResponseError::ImageExtent {
                image: SccPushPullImageKind::PushFringed,
                expected: N,
                actual: 1,
            }
        ))
    ));
    gpu.upload_inputs(inputs(&images)).unwrap();
    let mut expected = [f32::NAN; N];
    let mut actual = expected;
    let mut workspace = plan.workspace();
    plan.process(&mut expected, &mut workspace, inputs(&images))
        .unwrap();
    let metadata = SampleMetadata::new(42, 0);
    assert_eq!(
        gpu.process(Some(metadata)).unwrap().metadata(),
        Some(metadata)
    );
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    let published = gpu.output_device_address().unwrap();

    images[0][257] = f32::MAX;
    images[1][257] = -f32::MAX;
    images[2][11] = f32::MAX;
    images[3][11] = -f32::MAX;
    images[3][1] = f32::NAN;
    images[3][5] = f32::INFINITY;
    images[0][N - 1] = f32::INFINITY;
    let cases = [
        (
            0,
            N - 1,
            1.5,
            SccPushPullResponseError::NonFiniteImage {
                image: SccPushPullImageKind::PushFringed,
                pixel: N - 1,
            },
        ),
        (
            3,
            1,
            1.25,
            SccPushPullResponseError::NonFiniteImage {
                image: SccPushPullImageKind::PullUnfringed,
                pixel: 1,
            },
        ),
        (
            3,
            5,
            1.25,
            SccPushPullResponseError::NonFiniteImage {
                image: SccPushPullImageKind::PullUnfringed,
                pixel: 5,
            },
        ),
        (
            2,
            11,
            4.25,
            SccPushPullResponseError::NonFiniteCalculation { pixel: 11 },
        ),
    ];
    for (image, index, value, expected_error) in cases {
        assert_eq!(
            plan.process(&mut expected, &mut workspace, inputs(&images)),
            Err(expected_error)
        );
        gpu.upload_inputs(inputs(&images)).unwrap();
        let result = gpu.process(None);
        assert!(
            matches!(result, Err(Error::SccPushPullResponse(error)) if error == expected_error),
            "{result:?}"
        );
        assert_eq!(gpu.output_device_address().unwrap(), published);
        assert_eq!(gpu.published_metadata(), Some(metadata));
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        images[image][index] = value;
    }
    images[3][11] = 1.25;
    images[0][257] = 1.5;
    images[1][257] = 2.;
    gpu.upload_inputs(inputs(&images)).unwrap();
    gpu.reset();
    gpu.process(None).unwrap();
    assert_ne!(gpu.output_device_address().unwrap(), published);
    assert_eq!(gpu.published_metadata(), None);
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}
