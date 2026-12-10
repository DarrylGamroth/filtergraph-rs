#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, SampleMetadata, SccPixelResidualError, SccPixelResidualPlan,
};
use filtergraph_cuda::{CudaSccPixelResidual, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn orders_dark_hole_residuals_and_commits_all_outputs_together() {
    const PIXELS: usize = 620;
    const SELECTED: usize = PIXELS / 2;
    let mut reference = vec![0.5; PIXELS];
    reference[2] = f32::MAX;
    let mask: Vec<_> = (0..PIXELS).map(|i| i % 2 == 0).collect();
    let mut plan = SccPixelResidualPlan::new(reference, mask, 0.5).unwrap();
    let mut gpu = CudaSccPixelResidual::new(0, &plan).unwrap();
    let metadata = SampleMetadata::new(1, 0);
    let mut difference: Vec<_> = (0..PIXELS).map(|i| (i % 6) as f32).collect();
    difference[0] = f32::NAN;
    difference[2] = -f32::MAX;
    difference[619] = f32::INFINITY;
    let mut detector_validity: Vec<_> = (0..PIXELS).map(|i| i % 7 != 0).collect();
    assert!(gpu.output_device_address().is_err());
    assert!(gpu.validity_device_address().is_err());
    assert!(gpu.fraction_device_address().is_err());
    assert!(matches!(
        gpu.upload_inputs(&difference, &[]),
        Err(Error::SccPixelResidual(
            SccPixelResidualError::DimensionMismatch
        ))
    ));
    gpu.upload_inputs(&difference, &detector_validity).unwrap();
    assert!(matches!(
        gpu.process(0, Some(metadata)),
        Err(Error::SccPixelResidual(
            SccPixelResidualError::IncompletePair
        ))
    ));
    assert!(matches!(
        gpu.process(3, Some(metadata)),
        Err(Error::SccPixelResidual(
            SccPixelResidualError::InvalidPairStatus
        ))
    ));

    let mut expected = [0.; SELECTED];
    let mut expected_validity = [false; SELECTED];
    let mut expected_fraction = 0.;
    plan.process(
        (
            &mut expected,
            &mut expected_validity,
            &mut expected_fraction,
        ),
        &mut plan.workspace(),
        (&difference, &detector_validity, 1),
    )
    .unwrap();
    assert_eq!(
        gpu.process(1, Some(metadata)).unwrap().metadata(),
        Some(metadata)
    );
    let published = [
        gpu.output_device_address().unwrap(),
        gpu.validity_device_address().unwrap(),
        gpu.fraction_device_address().unwrap(),
    ];
    let mut actual = [0.; SELECTED];
    let mut validity = [0; SELECTED];
    let mut fraction = [0.];
    gpu.download_output(&mut actual).unwrap();
    gpu.download_validity(&mut validity).unwrap();
    gpu.download_fraction(&mut fraction).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(validity, expected_validity.map(u8::from));
    assert_eq!(fraction, [expected_fraction]);

    detector_validity.fill(false);
    gpu.upload_inputs(&difference, &detector_validity).unwrap();
    assert!(matches!(
        gpu.process(1, None),
        Err(Error::SccPixelResidual(
            SccPixelResidualError::InsufficientValidPixels
        ))
    ));
    gpu.reset();
    assert_eq!(gpu.published_metadata(), Some(metadata));
    assert_eq!(
        [
            gpu.output_device_address().unwrap(),
            gpu.validity_device_address().unwrap(),
            gpu.fraction_device_address().unwrap()
        ],
        published
    );
    gpu.download_output(&mut actual).unwrap();
    gpu.download_validity(&mut validity).unwrap();
    gpu.download_fraction(&mut fraction).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(validity, expected_validity.map(u8::from));
    assert_eq!(fraction, [expected_fraction]);

    let replacement_mask: Vec<_> = (0..PIXELS).map(|i| i % 2 == 1).collect();
    let replacement_reference = [1.; PIXELS];
    gpu.replace_reference(&replacement_reference).unwrap();
    gpu.replace_mask(&replacement_mask).unwrap();
    assert!(gpu.replace_mask(&[false; PIXELS]).is_err());
    assert!(gpu.replace_reference(&[f32::NAN; PIXELS]).is_err());
    plan = plan
        .with_mask(&replacement_mask)
        .unwrap()
        .with_reference_image(&replacement_reference)
        .unwrap();
    detector_validity.fill(true);
    gpu.upload_inputs(&difference, &detector_validity).unwrap();
    plan.process(
        (
            &mut expected,
            &mut expected_validity,
            &mut expected_fraction,
        ),
        &mut plan.workspace(),
        (&difference, &detector_validity, 1),
    )
    .unwrap();
    gpu.process(1, None).unwrap();
    assert_eq!(gpu.published_metadata(), None);
    gpu.download_output(&mut actual).unwrap();
    gpu.download_validity(&mut validity).unwrap();
    gpu.download_fraction(&mut fraction).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(validity, expected_validity.map(u8::from));
    assert_eq!(fraction, [expected_fraction]);
}
