#![cfg(feature = "cuda")]

use cuda_core::{Context, IntoResult, PinnedHostBuffer};
use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, CenterOfGravityOutput, CenterOfGravityPlan, NoWorkspace,
    ProcessError, PropertyAssignment, PropertyValue, RegionExtractionPlan, ShackHartmannImagePlan,
    ShackHartmannWeightedCentroidPlan, WeightedCenterOfGravityPlan,
};
use filtergraph_cuda::{
    CudaCenterOfGravity, CudaShackHartmannWeightedCentroid, CudaWeightedCenterOfGravity, Error,
};

fn assert_f32(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "expected NaN, got {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{actual} vs {expected}"
            );
        }
    }
}

fn record(label: &str, offsets: &[f32], flux: &[f32], validity: &[u8]) {
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| {
                if value.is_nan() {
                    String::from("nan")
                } else {
                    format!("{:08x}", value.to_bits())
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    let validity = validity
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join(",");
    println!("ORACLE {label} {} {} {validity}", bits(offsets), bits(flux));
}

fn center_of_gravity(plan: &CenterOfGravityPlan<f32>, pixels: &[f32]) -> ([f32; 2], f32, bool) {
    let mut offset = [0.0; 2];
    let mut flux = 0.0;
    let mut validity = false;
    let output = CenterOfGravityOutput::new(&mut offset, &mut flux, &mut validity);
    plan.process(output, &mut NoWorkspace, pixels).unwrap();
    (offset, flux, validity)
}

fn weighted_center_of_gravity(
    plan: &WeightedCenterOfGravityPlan,
    pixels: &[f32],
) -> ([f32; 2], f32, bool) {
    let mut offset = [0.0; 2];
    let mut flux = 0.0;
    let mut validity = false;
    plan.process(
        (&mut offset, &mut flux, &mut validity),
        &mut NoWorkspace,
        pixels,
    )
    .unwrap();
    (offset, flux, validity)
}

#[test]
#[ignore = "requires a CUDA device"]
fn center_of_gravity_publishes_threshold_and_overflow_results() {
    let plan = CenterOfGravityPlan::new(vec![-4098.0, 4097.0], vec![0.5, 1.0], [0.0; 2], None, 0.0)
        .unwrap();
    let mut gpu = CudaCenterOfGravity::new(0, &plan).unwrap();
    assert!(gpu.centroid_offset_device_address().is_err());
    assert!(gpu.flux_device_address().is_err());
    assert!(gpu.validity_device_address().is_err());
    assert!(gpu.published_plan().is_none());
    assert!(matches!(
        gpu.upload_input(&[1.0]),
        Err(Error::BlockExtent(ProcessError::InputExtent {
            expected: 2,
            actual: 1
        }))
    ));

    let mut offset = [0.0; 2];
    let mut flux = [0.0];
    let mut validity = [0];
    for (index, pixels) in [[4096.0, 4097.0], [-1.0, 3.0], [0.0; 2], [f32::MAX, 0.0]]
        .into_iter()
        .enumerate()
    {
        gpu.upload_input(&pixels).unwrap();
        assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
        gpu.download_centroid_offset(&mut offset).unwrap();
        gpu.download_flux(&mut flux).unwrap();
        gpu.download_validity(&mut validity).unwrap();
        let expected = center_of_gravity(&plan, &pixels);
        assert_f32(&offset, &expected.0);
        assert_f32(&flux, &[expected.1]);
        assert_eq!(validity, [u8::from(expected.2)]);
        record(&format!("cog-initial-{index}"), &offset, &flux, &validity);
        if pixels[0] == 4096.0 {
            assert_eq!(offset[0].to_bits(), 0);
        }
        if pixels[0] == f32::MAX {
            assert_eq!(validity, [0]); // Finite flux and overflowed moment.
        }
    }

    let published = gpu.centroid_offset_device_address().unwrap();
    let prior = gpu.published_plan().unwrap().reference_centroid();
    let assignments = [
        PropertyAssignment {
            id: 0,
            value: PropertyValue::Float(0.5),
        },
        PropertyAssignment {
            id: 2,
            value: PropertyValue::Bool(true),
        },
        PropertyAssignment {
            id: 3,
            value: PropertyValue::Float(2.0),
        },
        PropertyAssignment {
            id: 4,
            value: PropertyValue::Float(2.0),
        },
    ];
    gpu.replace_properties(&assignments).unwrap();
    gpu.replace_coordinates(&[1.0, 2.0, 0.0, 2.0]).unwrap();
    assert!(gpu.replace_coordinates(&[f32::NAN, 0.0, 0.0, 0.0]).is_err());
    assert!(
        gpu.replace_properties(&[PropertyAssignment {
            id: 4,
            value: PropertyValue::Float(-1.0)
        }])
        .is_err()
    );
    gpu.reset();
    assert_eq!(gpu.centroid_offset_device_address().unwrap(), published);
    assert_eq!(gpu.published_plan().unwrap().reference_centroid(), prior);
    assert_eq!(gpu.plan().reference_centroid(), [0.5, 0.0]);

    for (index, pixels) in [[2.0, 1.0], [f32::NEG_INFINITY, 2.0], [f32::NAN, 2.0]]
        .into_iter()
        .enumerate()
    {
        gpu.upload_input(&pixels).unwrap();
        gpu.process().unwrap();
        gpu.download_centroid_offset(&mut offset).unwrap();
        gpu.download_flux(&mut flux).unwrap();
        gpu.download_validity(&mut validity).unwrap();
        let expected = center_of_gravity(gpu.plan(), &pixels);
        record(&format!("cog-updated-{index}"), &offset, &flux, &validity);
        assert_f32(&offset, &expected.0);
        assert_f32(&flux, &[expected.1]);
        assert_eq!(validity, [u8::from(expected.2)]);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn weighted_center_of_gravity_fuses_only_moments_and_exposes_device_ports() {
    let plan = WeightedCenterOfGravityPlan::new(
        vec![-4098.0, 4097.0],
        vec![0.5, 1.0],
        vec![1.0, 1.0],
        [0.0; 2],
        None,
        0.0,
    )
    .unwrap();
    let mut gpu = CudaWeightedCenterOfGravity::new(0, &plan).unwrap();
    let context = Context::new(0).unwrap();
    context.bind_to_thread().unwrap();
    let pixels = [4096.0f32, 4097.0];
    let external = context.new_stream().unwrap();
    let input = PinnedHostBuffer::from_slice(&context, &pixels).unwrap();
    let mut offset_host = PinnedHostBuffer::<f32>::zeroed(&context, 2).unwrap();
    let mut flux_host = PinnedHostBuffer::<f32>::zeroed(&context, 1).unwrap();
    let mut valid_host = PinnedHostBuffer::<u8>::zeroed(&context, 1).unwrap();

    // SAFETY: The graph owns two writable FP32 input elements and preparation
    // has completed. Keep the pinned source live until the external stream finishes.
    unsafe {
        cuda_bindings::cuMemcpyHtoDAsync_v2(
            gpu.input_device_address(),
            input.as_ptr().cast(),
            size_of_val(&pixels),
            external.cu_stream(),
        )
        .result()
        .unwrap();
    }
    external.synchronize().unwrap();
    gpu.process().unwrap();
    let published = gpu.centroid_offset_device_address().unwrap();
    // SAFETY: Replay has completed. The graph retains the three published
    // allocations through the external stream fence, as do the pinned destinations.
    unsafe {
        for (host, device, bytes) in [
            (
                offset_host.as_mut_ptr().cast(),
                published,
                size_of_val(&*offset_host),
            ),
            (
                flux_host.as_mut_ptr().cast(),
                gpu.flux_device_address().unwrap(),
                size_of_val(&*flux_host),
            ),
            (
                valid_host.as_mut_ptr().cast(),
                gpu.validity_device_address().unwrap(),
                size_of_val(&*valid_host),
            ),
        ] {
            cuda_bindings::cuMemcpyDtoHAsync_v2(host, device, bytes, external.cu_stream())
                .result()
                .unwrap();
        }
    }
    external.synchronize().unwrap();
    let mut offset: [f32; 2] = offset_host.as_slice().try_into().unwrap();
    let mut flux = [flux_host[0]];
    let mut validity = [valid_host[0]];
    record("weighted-cog-initial", &offset, &flux, &validity);
    let expected = weighted_center_of_gravity(&plan, &pixels);
    assert_f32(&offset, &expected.0);
    assert_f32(&flux, &[expected.1]);
    assert_eq!(validity, [1]);
    assert_eq!(offset[0].to_bits(), (1.0f32 / 8193.0).to_bits());

    assert!(gpu.replace_weights(&[-1.0, 1.0]).is_err());
    gpu.replace_weights(&[0.0, 1.5]).unwrap();
    gpu.replace_coordinates(&[0.0, 0.0, 2.0, -1.0]).unwrap();
    gpu.replace_properties(&[
        PropertyAssignment {
            id: 2,
            value: PropertyValue::Bool(true),
        },
        PropertyAssignment {
            id: 3,
            value: PropertyValue::Float(2.0),
        },
        PropertyAssignment {
            id: 4,
            value: PropertyValue::Float(3.0),
        },
    ])
    .unwrap();
    gpu.reset();
    assert_eq!(gpu.published_plan().unwrap().weights(), &[1.0, 1.0]);
    assert_eq!(gpu.centroid_offset_device_address().unwrap(), published);

    for (index, pixels) in [[f32::INFINITY, 2.0], [0.0, 2.0], [100.0, 1.5]]
        .into_iter()
        .enumerate()
    {
        gpu.upload_input(&pixels).unwrap();
        gpu.process().unwrap();
        gpu.download_centroid_offset(&mut offset).unwrap();
        gpu.download_flux(&mut flux).unwrap();
        gpu.download_validity(&mut validity).unwrap();
        let expected = weighted_center_of_gravity(gpu.plan(), &pixels);
        record(
            &format!("weighted-cog-updated-{index}"),
            &offset,
            &flux,
            &validity,
        );
        assert_f32(&offset, &expected.0);
        assert_f32(&flux, &[expected.1]);
        assert_eq!(validity, [u8::from(expected.2)]);
    }
}

fn assert_shack_hartmann(gpu: &mut CudaShackHartmannWeightedCentroid, image: &[f32]) {
    let n = gpu.plan().sensing().measurement().len();
    let mut expected_slopes = vec![0.; 2 * n];
    let mut expected_flux = vec![0.; n];
    let mut expected_validity = vec![false; n];
    gpu.plan()
        .process(
            (
                &mut expected_slopes,
                &mut expected_flux,
                &mut expected_validity,
            ),
            &mut gpu.plan().workspace(),
            image,
        )
        .unwrap();
    gpu.upload_input(image).unwrap();
    gpu.process().unwrap();
    let mut slopes = vec![0.; 2 * n];
    let mut flux = vec![0.; n];
    let mut validity = vec![0; n];
    gpu.download_slopes(&mut slopes).unwrap();
    gpu.download_flux(&mut flux).unwrap();
    gpu.download_validity(&mut validity).unwrap();
    assert_f32(&slopes, &expected_slopes);
    assert_f32(&flux, &expected_flux);
    assert!(
        validity
            .iter()
            .copied()
            .eq(expected_validity.into_iter().map(u8::from))
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn weighted_shack_hartmann_preserves_padded_image_order_and_live_calibration() {
    let origins = [(1, 2), (0, 1), (0, 3)];
    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (3, 5),
        (2, 2),
        &origins,
        2.0,
        2.0,
        1.0,
        Some(vec![0.25, -0.5, 0.5, 0.25, 0., 0.]),
        Some(vec![true, false, true]),
    )
    .unwrap();
    let padded = RegionExtractionPlan::with_layout((3, 5), &origins, (2, 2), 8, 2).unwrap();
    let sensing = ShackHartmannImagePlan::new(padded, sensing.measurement().clone()).unwrap();
    let plan = ShackHartmannWeightedCentroidPlan::new(
        sensing,
        vec![1., 2., 0., 1., 0., 0., 1., 1., 1., 1., 1., 1.],
    )
    .unwrap();
    let mut gpu = CudaShackHartmannWeightedCentroid::new(0, &plan).unwrap();
    let mut image = vec![f32::NAN; gpu.plan().sensing().regions().image_extent() + 2];
    let mut pixels = (1..=15).map(|value| value as f32);
    for row in 0..3 {
        for value in &mut image[2 + row * 8..7 + row * 8] {
            *value = pixels.next().unwrap();
        }
    }
    assert_shack_hartmann(&mut gpu, &image);
    let mut slopes = [f32::NAN; 6];
    let mut flux = [0.0; 3];
    let mut validity = [0; 3];
    gpu.download_slopes(&mut slopes).unwrap();
    gpu.download_flux(&mut flux).unwrap();
    gpu.download_validity(&mut validity).unwrap();
    record("weighted-sh-initial", &slopes, &flux, &validity);
    assert_eq!(&slopes[2..4], &[0., 0.]);
    assert_f32(&flux, &[40.0, 15.0, 28.0]);
    assert_eq!(validity, [1; 3]);

    let published = gpu.slopes_device_address().unwrap();
    gpu.replace_subaperture_origins(&[0, 0, 1, 2, 0, 3])
        .unwrap();
    gpu.replace_coordinates(&[-2., 0., 3., 1., -2., 4., 3., 4.])
        .unwrap();
    gpu.replace_reference_slopes(&[0., 0., 0.25, 0.5, 1., -0.25])
        .unwrap();
    gpu.replace_thresholds(&[1., 4., 9., 12., 2., 0.]).unwrap();
    gpu.replace_active(&[true, true, false]).unwrap();
    gpu.replace_weights(&[2., 1., 1., 1., 1., 2., 3., 4., 0., 1., 1., 0.])
        .unwrap();
    assert!(
        gpu.replace_subaperture_origins(&[3, 0, 1, 2, 0, 3])
            .is_err()
    );
    gpu.reset();
    assert_eq!(gpu.slopes_device_address().unwrap(), published);
    assert_eq!(
        gpu.published_plan().unwrap().sensing().regions().origins(),
        &origins
    );
    assert_eq!(
        gpu.plan().sensing().regions().origins(),
        &[(0, 0), (1, 2), (0, 3)]
    );
    image[14] = f32::NEG_INFINITY; // Inside last subaperture at a zero-weight pixel.
    assert_shack_hartmann(&mut gpu, &image);
    gpu.download_slopes(&mut slopes).unwrap();
    gpu.download_flux(&mut flux).unwrap();
    gpu.download_validity(&mut validity).unwrap();
    record("weighted-sh-updated", &slopes, &flux, &validity);
    assert_eq!(validity, [1, 1, 0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn weighted_windows_keep_order_across_warp_boundaries() {
    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (12, 16),
        (11, 13),
        &[(1, 2), (0, 0)],
        1.0,
        0.25,
        0.0,
        None,
        None,
    )
    .unwrap();
    let weights: Vec<_> = (0..2 * 11 * 13).map(|i| (i % 17) as f32 * 0.1).collect();
    let plan = ShackHartmannWeightedCentroidPlan::new(sensing, weights).unwrap();
    let mut gpu = CudaShackHartmannWeightedCentroid::new(0, &plan).unwrap();
    let image: Vec<_> = (0..12 * 16).map(|i| (i % 7) as f32 * 0.125).collect();
    assert_shack_hartmann(&mut gpu, &image);
    gpu.replace_thresholds(&[0.5, 1.0, 0.25, 0.0]).unwrap();
    assert_shack_hartmann(&mut gpu, &image);
}

#[test]
#[ignore = "requires a CUDA device"]
fn weighted_shack_hartmann_launches_every_subaperture() {
    let origins: Vec<_> = (0..257).map(|index| (0, index % 2)).collect();
    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (1, 3),
        (1, 2),
        &origins,
        1.0,
        0.0,
        0.0,
        None,
        None,
    )
    .unwrap();
    let layout =
        RegionExtractionPlan::with_layout((1, 3), &origins, (1, 2), usize::MAX, 0).unwrap();
    let sensing = ShackHartmannImagePlan::new(layout, sensing.measurement().clone()).unwrap();
    let plan =
        ShackHartmannWeightedCentroidPlan::new(sensing, vec![1.0; 2 * origins.len()]).unwrap();
    let mut gpu = CudaShackHartmannWeightedCentroid::new(0, &plan).unwrap();
    assert_shack_hartmann(&mut gpu, &[1., 2., 3.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn private_window_calibration_matches_materialized_plane() {
    use filtergraph_algorithms::{PixelCalibrationPlan, ShackHartmannOutput};
    use filtergraph_cuda::CudaCalibratedShackHartmannImage;
    let plan = ShackHartmannImagePlan::from_detector_regions(
        (5, 6),
        (2, 2),
        &[(0, 0), (2, 1), (3, 4)],
        1.,
        1.,
        8.,
        None,
        Some(vec![true, false, true]),
    )
    .unwrap();
    let mut flat = [0.75; 30];
    flat[2] = f32::MAX;
    flat[29] = f32::MAX;
    for calibration in [
        PixelCalibrationPlan::new([1.; 30], [0.; 30]).unwrap(),
        PixelCalibrationPlan::new(flat, core::array::from_fn::<_, 30, _>(|i| i as f32)).unwrap(),
    ] {
        let mut gpu = CudaCalibratedShackHartmannImage::new(0, &plan, &calibration).unwrap();
        assert!(gpu.upload_input(&[0; 29]).is_err());
        for raw in [
            [0u16; 30],
            [2; 30],
            [u16::MAX; 30],
            core::array::from_fn(|i| (3 * i) as u16),
        ] {
            let (mut slopes, mut flux, mut valid) = ([0.; 6], [0.; 3], [false; 3]);
            plan.process_calibrated(
                ShackHartmannOutput::new(&mut slopes, &mut flux, &mut valid).unwrap(),
                &calibration,
                &raw,
            )
            .unwrap();
            gpu.upload_input(&raw).unwrap();
            gpu.process().unwrap();
            let (mut x, mut y, mut v) = ([0.; 6], [0.; 3], [0; 3]);
            gpu.download_slopes(&mut x).unwrap();
            gpu.download_flux(&mut y).unwrap();
            gpu.download_validity(&mut v).unwrap();
            assert_f32(&x, &slopes);
            assert_f32(&y, &flux);
            assert_eq!(v, valid.map(u8::from));
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn calibrated_windows_ignore_trailing_detector_padding() {
    use filtergraph_algorithms::{PixelCalibrationPlan, ShackHartmannOutput};
    use filtergraph_cuda::CudaCalibratedShackHartmannImage;
    let base = ShackHartmannImagePlan::from_detector_regions(
        (2, 2),
        (2, 2),
        &[(0, 0)],
        1.,
        0.,
        0.,
        None,
        None,
    )
    .unwrap();
    let geometry = RegionExtractionPlan::with_layout((2, 2), &[(0, 0)], (2, 2), 4, 0).unwrap();
    let plan = ShackHartmannImagePlan::new(geometry, base.measurement().clone()).unwrap();
    let cal = PixelCalibrationPlan::new([2.; 8], [1.; 8]).unwrap();
    let raw = [1, 2, 999, 999, 3, 4, 999, 999];
    let (mut x, mut flux, mut valid) = ([0.; 2], [0.], [false]);
    plan.process_calibrated(
        ShackHartmannOutput::new(&mut x, &mut flux, &mut valid).unwrap(),
        &cal,
        &raw,
    )
    .unwrap();
    assert_eq!(flux, [12.]);
    let mut gpu = CudaCalibratedShackHartmannImage::new(0, &plan, &cal).unwrap();
    assert!(gpu.upload_input(&raw[..6]).is_err());
    gpu.upload_input(&raw).unwrap();
    gpu.process().unwrap();
    let mut result = [0.];
    gpu.download_flux(&mut result).unwrap();
    assert_eq!(result, flux);
}

#[test]
#[ignore = "requires a CUDA device"]
fn ordered_centroid_includes_the_partial_tile_and_preserves_threshold_decisions() {
    // Each unit increment rounds away at 2^24. Summing the tail first
    // would exceed this threshold and incorrectly accept the first sample.
    const N: usize = 257;
    let mut x = [0.; N];
    x[N - 1] = 1.;
    let plan = CenterOfGravityPlan::new(x, [0.; N], [0.; 2], None, 16_777_218.).unwrap();
    let mut gpu = CudaCenterOfGravity::new(0, &plan).unwrap();
    let mut pixels = [1.; N];
    pixels[0] = 16_777_216.;
    for tail in [1., 2., f32::NAN, 4.] {
        pixels[N - 1] = tail;
        let expected = center_of_gravity(&plan, &pixels);
        assert_eq!(expected.2, tail >= 2.);
        gpu.upload_input(&pixels).unwrap();
        gpu.process().unwrap();
        let (mut xy, mut flux, mut valid) = ([0.; 2], [0.], [0]);
        gpu.download_centroid_offset(&mut xy).unwrap();
        gpu.download_flux(&mut flux).unwrap();
        gpu.download_validity(&mut valid).unwrap();
        assert_f32(&xy, &expected.0);
        assert_f32(&flux, &[expected.1]);
        assert_eq!(valid, [u8::from(expected.2)]);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn guarded_centroid_replays_ambiguous_flux_but_parallelizes_clear_frames() {
    // The leading value swallows every sequential addition of 1. A
    // parallel reduction crosses the threshold with the same inputs.
    let n = 4097;
    let mut x = vec![0.; n];
    x[n - 1] = 2.;
    let plan = CenterOfGravityPlan::new(x, vec![1.; n], [0.; 2], Some(1.), 16_777_218.).unwrap();
    let mut gpu = CudaCenterOfGravity::with_parallel_reduction(0, &plan).unwrap();
    let mut pixels = vec![1.; n];
    pixels[0] = 16_777_216.;
    let mut replay = |pixels: &[f32]| {
        gpu.upload_input(pixels).unwrap();
        gpu.process().unwrap();
        let (mut xy, mut flux, mut valid) = ([0.; 2], [0.], [0]);
        gpu.download_centroid_offset(&mut xy).unwrap();
        gpu.download_flux(&mut flux).unwrap();
        gpu.download_validity(&mut valid).unwrap();
        (xy, flux[0], valid[0] != 0)
    };
    for tail in [1., 2., f32::NAN, f32::NEG_INFINITY, f32::MAX, 4.] {
        pixels[n - 1] = tail;
        let expected = center_of_gravity(&plan, &pixels);
        let actual = replay(&pixels);
        assert_f32(&actual.0, &expected.0);
        assert_f32(&[actual.1], &[expected.1]);
        assert_eq!(actual.2, expected.2);
    }
    pixels[0] *= 2.;
    pixels[n - 1] = 1.;
    let (xy, flux, valid) = replay(&pixels);
    assert!(valid);
    assert!(flux > center_of_gravity(&plan, &pixels).1);
    assert_eq!(xy, [2. / flux, 1.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn calibrated_window_fallback_preserves_the_private_measurement() {
    use filtergraph_algorithms::{LeakyIntegratorPlan, PixelCalibrationPlan, ShackHartmannOutput};
    use filtergraph_cuda::{
        CudaCalibratedShackHartmannImage, CudaExecutionGroup,
        CudaGroupInput::{External, Link},
        CudaGroupNode, CudaGroupStage as Stage, CudaLeakyIntegrator,
    };
    let plan = ShackHartmannImagePlan::from_detector_regions(
        (1, 33),
        (1, 33),
        &[(0, 0)],
        1.,
        0.,
        0.,
        None,
        None,
    )
    .unwrap();
    let cal = PixelCalibrationPlan::new([1.; 33], [0.; 33]).unwrap();
    let gain = LeakyIntegratorPlan::new(f32::MAX, 1.).unwrap();
    let mut group = CudaExecutionGroup::new(
        0,
        vec![
            CudaGroupNode {
                stage: Stage::Windows(Box::new(
                    CudaCalibratedShackHartmannImage::new(0, &plan, &cal).unwrap(),
                )),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: Stage::Leaky(Box::new(CudaLeakyIntegrator::new(0, &gain, 2, 0.).unwrap())),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
        ],
    )
    .unwrap();
    for site in [32, 0] {
        let mut raw = [0; 33];
        raw[site] = 4;
        let (mut expected, mut flux, mut valid) = ([0.; 2], [0.], [false]);
        plan.process_calibrated(
            ShackHartmannOutput::new(&mut expected, &mut flux, &mut valid).unwrap(),
            &cal,
            &raw,
        )
        .unwrap();
        group.measure_windows(&raw).unwrap();
        assert!(group.uses_standalone());
        let mut slopes = [0.; 2];
        group.download_detector(&mut slopes).unwrap();
        assert_f32(&slopes, &expected);
        assert!(group.output(1, 0).is_none());
    }
}
