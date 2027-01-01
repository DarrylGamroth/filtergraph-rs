#![cfg(feature = "cuda")]

use filtergraph_algorithms::{AlgorithmPlan, NoWorkspace, ShackHartmannSummaryPlan};
use filtergraph_cuda::{CudaShackHartmannSummary, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn summary_preserves_order_across_tiles() {
    for n in [255, 256, 257, 513] {
        let plan = ShackHartmannSummaryPlan::new(n).unwrap();
        let mut gpu = CudaShackHartmannSummary::new(0, &plan).unwrap();
        let mut slopes = vec![1.; 2 * n];
        slopes[0] = f32::MAX;
        slopes[2 * (n - 1)] = -f32::MAX;
        let mut flux = vec![2.; n];
        let mut validity = vec![true; n];
        flux[n - 2] = f32::NAN;
        validity[n - 2] = false;
        let mut expected = [0.; 8];
        plan.process(&mut expected, &mut NoWorkspace, (&slopes, &flux, &validity))
            .unwrap();
        gpu.upload_inputs(&slopes, &flux, &validity).unwrap();
        gpu.process().unwrap();
        let mut actual = [0.; 8];
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn ordered_summary_matches_cpu_and_skips_invalid_rows() {
    let plan = ShackHartmannSummaryPlan::new(4).unwrap();
    let mut gpu = CudaShackHartmannSummary::new(0, &plan).unwrap();
    assert!(gpu.output_device_address().is_err());
    let inputs = [
        gpu.slopes_device_address(),
        gpu.flux_device_address(),
        gpu.validity_device_address(),
    ];
    assert!(inputs.iter().all(|&address| address != 0));
    let slopes = [
        f32::MAX,
        -4.,
        1.,
        3.,
        -f32::MAX,
        4.,
        f32::NAN,
        f32::INFINITY,
    ];
    let flux = [2., -1., 1., f32::NAN];
    let mut last = None;
    for validity in [
        [true, true, true, false],
        [false; 4],
        [true; 4],
        [false, true, false, false],
    ] {
        let mut expected = [0.; 8];
        plan.process(&mut expected, &mut NoWorkspace, (&slopes, &flux, &validity))
            .unwrap();
        gpu.upload_inputs(&slopes, &flux, &validity).unwrap();
        for (bad_slopes, bad_flux, bad_validity) in [
            (&slopes[..7], &flux[..], &validity[..]),
            (&slopes[..], &flux[..3], &validity[..]),
            (&slopes[..], &flux[..], &validity[..3]),
        ] {
            assert!(matches!(
                gpu.upload_inputs(bad_slopes, bad_flux, bad_validity),
                Err(Error::ShackHartmannSummary(_))
            ));
        }
        gpu.process().unwrap();
        let address = gpu.output_device_address().unwrap();
        assert!(!inputs.contains(&address));
        assert_ne!(last, Some(address));
        last = Some(address);
        assert!(matches!(
            gpu.download_output(&mut [0.; 7]),
            Err(Error::ShackHartmannSummary(_))
        ));
        let mut actual = [0.; 8];
        gpu.download_output(&mut actual).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn centroid_summary_reads_all_three_ports_in_the_same_replay() {
    use filtergraph_algorithms::{ShackHartmannImagePlan, ShackHartmannWeightedCentroidPlan};
    use filtergraph_cuda::CudaShackHartmannWeightedCentroid;

    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (1, 3),
        (1, 2),
        &[(0, 0), (0, 1)],
        1.,
        0.,
        0.,
        None,
        None,
    )
    .unwrap();
    let centroid = ShackHartmannWeightedCentroidPlan::new(sensing, vec![1., 2., 1., 4.]).unwrap();
    let summary = ShackHartmannSummaryPlan::new(2).unwrap();
    let mut bare = CudaShackHartmannWeightedCentroid::new(0, &centroid).unwrap();
    bare.upload_input(&[1., 3., 9.]).unwrap();
    bare.process().unwrap();
    assert!(bare.summary_device_address().is_err());

    let mut chain = CudaShackHartmannWeightedCentroid::with_summary(0, &centroid).unwrap();
    assert!(chain.summary_device_address().is_err());
    let mut previous = None;
    for image in [[1., 3., 9.], [0., 0., 12.], [f32::NAN, 1., 0.]] {
        let mut slopes = [0.; 4];
        let mut flux = [0.; 2];
        let mut valid = [false; 2];
        centroid
            .process(
                (&mut slopes, &mut flux, &mut valid),
                &mut centroid.workspace(),
                &image,
            )
            .unwrap();
        let mut expected = [0.; 8];
        summary
            .process(&mut expected, &mut NoWorkspace, (&slopes, &flux, &valid))
            .unwrap();
        chain.upload_input(&image).unwrap();
        chain.process().unwrap();
        let address = chain.summary_device_address().unwrap();
        assert_ne!(Some(address), previous);
        previous = Some(address);
        assert!(chain.download_summary(&mut [0.; 7]).is_err());
        let mut result = [0.; 8];
        chain.download_summary(&mut result).unwrap();
        assert_eq!(expected.map(f32::to_bits), result.map(f32::to_bits));
    }
}
