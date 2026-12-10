#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, SampleMetadata, SccSpatialCarrierDemodulationError,
    SccSpatialCarrierDemodulationPlan,
};
use filtergraph_cuda::{CudaSccSpatialCarrierDemodulation, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn separable_carrier_preserves_detector_order_support_and_publication() {
    const ROWS: usize = 7;
    const COLUMNS: usize = 83;
    const PIXELS: usize = ROWS * COLUMNS;
    let roi: Vec<_> = (0..PIXELS).map(|i| i % 2 == 0).collect();
    let mut reference: Vec<_> = (0..PIXELS).map(|i| (i % 3) as f32 / 16.).collect();
    let static_validity: Vec<_> = (0..PIXELS).map(|i| i % 11 != 0).collect();
    let phase: Vec<_> = (0..PIXELS).map(|i| (i % 7) as f32 / 8.).collect();
    let mut plan = SccSpatialCarrierDemodulationPlan::new(
        (ROWS, COLUMNS),
        &roi,
        3,
        Some(&reference),
        Some(&static_validity),
        Some(&phase),
        Some(&[0.7, -1., 0.5]),
        0.1,
        0.1,
    )
    .unwrap();
    let mut gpu = CudaSccSpatialCarrierDemodulation::new(0, &plan).unwrap();
    let mut difference: Vec<_> = (0..PIXELS).map(|i| (i % 13) as f32 / 16. - 0.5).collect();
    difference[0] = f32::NAN;
    difference[PIXELS - 1] = f32::INFINITY;
    let mut detector_validity: Vec<_> = (0..PIXELS).map(|i| i % 5 != 0).collect();
    let metadata = SampleMetadata::new(61, 0);
    let n = plan.measurement_count();
    let mut expected = vec![0.; n];
    let mut expected_weights = vec![0.; n];
    let mut expected_validity = vec![false; n];
    let mut expected_fraction = 0.;
    let mut output = vec![0.; n];
    let mut weights = vec![0.; n];
    let mut validity = vec![0; n];
    let mut fraction = [0.];
    gpu.upload_inputs(&difference, &detector_validity).unwrap();
    assert!(matches!(
        gpu.process(0, None),
        Err(Error::SccSpatialCarrierDemodulation(
            SccSpatialCarrierDemodulationError::IncompletePair
        ))
    ));
    assert!(matches!(
        gpu.process(2, None),
        Err(Error::SccSpatialCarrierDemodulation(
            SccSpatialCarrierDemodulationError::InvalidPairStatus
        ))
    ));
    assert!(gpu.output_device_address().is_err());

    for next in 0..3 {
        if next == 1 {
            reference.iter_mut().for_each(|x| *x -= 0.125);
            plan = plan.with_reference_difference(&reference).unwrap();
            gpu.replace_reference_difference(&reference).unwrap();
        }
        if next == 2 {
            let reference_mask: Vec<_> = (0..PIXELS).map(|i| i >= PIXELS / 2).collect();
            let filters = [1., 2., 1.];
            plan = plan
                .with_static_validity(&[true; PIXELS])
                .unwrap()
                .with_carrier_phase(&[0.25; PIXELS])
                .unwrap()
                .with_fir(&filters)
                .unwrap()
                .with_roi(&reference_mask)
                .unwrap();
            gpu.replace_static_validity(&[true; PIXELS]).unwrap();
            gpu.replace_carrier_phase(&[0.25; PIXELS]).unwrap();
            gpu.replace_fir(&filters).unwrap();
            gpu.replace_roi(&reference_mask).unwrap();
            assert!(gpu.replace_fir(&[0.; 3]).is_err());
            assert!(gpu.replace_roi(&[true; PIXELS]).is_err());
        }
        gpu.upload_inputs(&difference, &detector_validity).unwrap();
        plan.process(
            (
                &mut expected,
                &mut expected_weights,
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
        gpu.download_output(&mut output).unwrap();
        gpu.download_weights(&mut weights).unwrap();
        gpu.download_validity(&mut validity).unwrap();
        gpu.download_fraction(&mut fraction).unwrap();
        assert!(
            output
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            weights
                .iter()
                .zip(&expected_weights)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            validity
                .iter()
                .zip(&expected_validity)
                .all(|(&a, &b)| a == u8::from(b))
        );
        assert_eq!(fraction, [expected_fraction]);
    }

    let published = [
        gpu.output_device_address().unwrap(),
        gpu.weights_device_address().unwrap(),
        gpu.validity_device_address().unwrap(),
        gpu.fraction_device_address().unwrap(),
    ];
    detector_validity.fill(false);
    gpu.upload_inputs(&difference, &detector_validity).unwrap();
    assert!(matches!(
        gpu.process(1, None),
        Err(Error::SccSpatialCarrierDemodulation(
            SccSpatialCarrierDemodulationError::InsufficientSupport
        ))
    ));
    assert_eq!(gpu.published_metadata(), Some(metadata));
    assert_eq!(
        [
            gpu.output_device_address().unwrap(),
            gpu.weights_device_address().unwrap(),
            gpu.validity_device_address().unwrap(),
            gpu.fraction_device_address().unwrap()
        ],
        published
    );
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, expected);
}
