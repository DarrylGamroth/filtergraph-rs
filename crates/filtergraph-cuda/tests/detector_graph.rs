#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmPlan, NdarrayCopyF32, NdarrayCopyF32Configuration,
    PixelCalibrationU16F32, PixelCalibrationU16F32Configuration, PixelSelectionF32,
    PixelSelectionF32Configuration, PixelSelectionPlan, PixelValidityF32,
    PixelValidityF32Configuration, RegionExtractionF32, RegionExtractionF32Configuration,
    RegionExtractionPlan, RegionPixelsMut, schemas::CALIBRATED_PIXELS_V1,
};
use filtergraph_cuda::CudaGraphBuilder;

fn assert_pixel_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&gpu, &cpu)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            gpu.to_bits(),
            cpu.to_bits(),
            "pixel {index}: GPU {gpu}, CPU {cpu}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn complete_detector_graph_matches_cpu_declarations_across_replay_and_updates() {
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    const IMAGE_SIZE: (usize, usize) = (17, 19);
    const EXTENT: usize = IMAGE_SIZE.0 * IMAGE_SIZE.1;
    const MASK: [usize; 4] = [0, 21, 256, EXTENT - 1];
    const REPLACEMENT_MASK: [usize; 4] = [1, 50, 87, 300];
    let mask = |selected: &[usize]| {
        (0..EXTENT)
            .map(|index| selected.contains(&index))
            .collect::<Vec<_>>()
    };
    let mut calibration = PixelCalibrationU16F32::prepare(PixelCalibrationU16F32Configuration {
        image_size: IMAGE_SIZE,
        initial_flat: Some((0..EXTENT).map(|i| (i % 9) as f32 * 0.125 + 0.25).collect()),
        initial_background: Some((0..EXTENT).map(|i| (i % 11) as f32 + 0.5).collect()),
    })
    .unwrap();
    let mut validity = PixelValidityF32::prepare(PixelValidityF32Configuration {
        extent: EXTENT,
        input_schema: CALIBRATED_PIXELS_V1.into(),
    })
    .unwrap();
    let mut selection = PixelSelectionF32::prepare(PixelSelectionF32Configuration {
        image_size: IMAGE_SIZE,
        mask: mask(&MASK),
        input_schema: CALIBRATED_PIXELS_V1.into(),
        output_schema: "org.example.selected-pixels/1".into(),
    })
    .unwrap();
    let mut regions = RegionExtractionF32::prepare(RegionExtractionF32Configuration {
        image_size: IMAGE_SIZE,
        region_size: (2, 3),
        origins: vec![[15, 16], [0, 0]],
    })
    .unwrap();

    let raw = builder.input_u16(EXTENT).unwrap();
    let calibrated = builder
        .pixel_calibration_u16_f32(&raw, calibration.plan())
        .unwrap();
    let valid = builder.pixel_validity_f32(&calibrated).unwrap();
    let selected = builder
        .pixel_selection_f32(&calibrated, selection.plan())
        .unwrap();
    let extracted = builder
        .region_extraction_f32(&calibrated, regions.plan())
        .unwrap();
    let mut graph = builder.build().unwrap();

    let mut cpu_calibrated = [0.0; EXTENT];
    let mut cpu_valid = [false; EXTENT];
    let mut cpu_selected = [0.0; 4];
    let mut cpu_extracted = [0.0; 12];
    let mut gpu_image = [0.0; EXTENT];
    let mut gpu_valid = [false; EXTENT];
    let mut gpu_selected = [0.0; 4];
    let mut gpu_extracted = [0.0; 12];

    for frame in 0..8 {
        match frame {
            1 => {
                let mut flat = [-0.75; EXTENT];
                flat[0] = f32::MAX;
                graph.replace_flat(&calibrated, &flat).unwrap();
                calibration
                    .replace_parameter(2, AlgorithmInput::from(&flat[..]))
                    .unwrap()
                    .unwrap();
            }
            2 => {
                let mut background = [32.25; EXTENT];
                background[0] = 1.0;
                graph.replace_background(&calibrated, &background).unwrap();
                calibration
                    .replace_parameter(3, AlgorithmInput::from(&background[..]))
                    .unwrap()
                    .unwrap();
            }
            3 => {
                let mask = mask(&REPLACEMENT_MASK);
                graph.replace_mask(&selected, &mask).unwrap();
                selection
                    .replace_parameter(2, AlgorithmInput::from(&mask[..]))
                    .unwrap()
                    .unwrap();
            }
            4 => {
                let origins = [7_u32, 9, 1, 2];
                graph.replace_origins(&extracted, &origins).unwrap();
                regions
                    .replace_parameter(2, AlgorithmInput::from(&origins[..]))
                    .unwrap()
                    .unwrap();
            }
            5 => {
                // The bad last coordinate must not replace the first valid origin.
                assert!(graph.replace_origins(&extracted, &[0, 0, 16, 18]).is_err());
                assert!(graph.replace_origins(&extracted, &[0, 0, 1]).is_err());
                assert!(graph.replace_mask(&selected, &mask(&[0])).is_err());
                assert!(
                    graph
                        .replace_mask(&selected, &mask(&MASK)[..EXTENT - 1])
                        .is_err()
                );
                let mut invalid_plane = [2.0; EXTENT];
                invalid_plane[EXTENT - 1] = f32::NAN;
                assert!(graph.replace_flat(&calibrated, &invalid_plane).is_err());
                assert!(
                    graph
                        .replace_background(&calibrated, &invalid_plane)
                        .is_err()
                );
                assert!(
                    graph
                        .replace_background(&calibrated, &[0.0; EXTENT - 1])
                        .is_err()
                );
                assert!(graph.replace_flat(&selected, &[1.0; EXTENT]).is_err());
            }
            7 => {
                let flat = [1.25; EXTENT];
                graph.replace_flat(&calibrated, &flat).unwrap();
                calibration
                    .replace_parameter(2, AlgorithmInput::from(&flat[..]))
                    .unwrap()
                    .unwrap();
            }
            _ => {}
        }

        let mut raw_pixels = core::array::from_fn::<_, EXTENT, _>(|i| {
            ((i * (frame + 11) + 13 * frame) % 65_536) as u16
        });
        raw_pixels[0] = if frame == 6 { 0 } else { u16::MAX };
        graph.upload(&raw, &raw_pixels).unwrap();
        if frame == 5 {
            assert!(graph.upload(&raw, &[0; EXTENT - 1]).is_err());
            assert!(graph.upload(&calibrated, &[0.0; EXTENT]).is_err());
            let mut short = [11.0; 3];
            assert!(graph.download(&selected, &mut short).is_err());
            assert_eq!(short, [11.0; 3]);
        }

        graph.process().unwrap();
        PixelCalibrationU16F32::process(&mut calibration, &raw_pixels, &mut cpu_calibrated)
            .unwrap();
        PixelValidityF32::process(&mut validity, &cpu_calibrated, &mut cpu_valid).unwrap();
        PixelSelectionF32::process(&mut selection, &cpu_calibrated, &mut cpu_selected).unwrap();
        RegionExtractionF32::process(&mut regions, &cpu_calibrated, &mut cpu_extracted).unwrap();

        graph.download(&calibrated, &mut gpu_image).unwrap();
        assert_pixel_bits(&gpu_image, &cpu_calibrated);
        graph.download(&valid, &mut gpu_valid).unwrap();
        assert_eq!(gpu_valid, cpu_valid, "frame {frame}");
        graph.download(&selected, &mut gpu_selected).unwrap();
        assert_pixel_bits(&gpu_selected, &cpu_selected);
        graph.download(&extracted, &mut gpu_extracted).unwrap();
        assert_pixel_bits(&gpu_extracted, &cpu_extracted);
        if (1..=5).contains(&frame) {
            assert_eq!(gpu_image[0], f32::INFINITY);
            assert!(!gpu_valid[0]);
        } else if frame == 6 {
            assert_eq!(gpu_image[0], -f32::MAX);
            assert!(gpu_valid[0]);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn padded_detector_preserves_float_bits_and_logical_geometry() {
    const IMAGE_SIZE: (usize, usize) = (2, 4);
    const STRIDE: usize = 7;
    const FIRST_PIXEL: usize = 2;
    const EXTENT: usize = 19;
    let masks = [
        [true, false, true, false, true, false, false, true],
        [false, true, false, true, false, true, true, false],
    ];
    let selection = |mask: &[bool]| {
        PixelSelectionPlan::with_layout(IMAGE_SIZE, mask.to_vec(), STRIDE, FIRST_PIXEL).unwrap()
    };
    let regions = |origins: &[(usize, usize)]| {
        RegionExtractionPlan::with_layout(IMAGE_SIZE, origins, (2, 2), STRIDE, FIRST_PIXEL).unwrap()
    };
    let initial_regions = [(0, 2), (0, 0)];
    let replacement_regions = [(0, 1), (0, 2)];
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let mut foreign_builder = CudaGraphBuilder::new(0).unwrap();
    let foreign = foreign_builder.input_f32(EXTENT).unwrap();
    assert!(builder.input_f32(0).is_err());
    assert!(builder.input_u16(usize::MAX).is_err());
    let image = builder.input_f32(EXTENT).unwrap();
    let short = builder.input_f32(12).unwrap();
    assert!(builder.pixel_validity_f32(&foreign).is_err());
    assert!(
        builder
            .pixel_selection_f32(&short, &selection(&masks[0]))
            .is_err()
    );
    assert!(
        builder
            .region_extraction_f32(&short, &regions(&initial_regions))
            .is_err()
    );

    let valid = builder.pixel_validity_f32(&image).unwrap();
    let selected = builder
        .pixel_selection_f32(&image, &selection(&masks[0]))
        .unwrap();
    let extracted = builder
        .region_extraction_f32(&image, &regions(&initial_regions))
        .unwrap();
    let mut graph = builder.build().unwrap();
    assert!(graph.upload(&foreign, &[0.0; EXTENT]).is_err());
    assert!(graph.upload(&image, &[0.0; EXTENT + 1]).is_err());

    let mut input = [f32::from_bits(0x7fc0_f00d); EXTENT];
    input[2..6].copy_from_slice(&[
        f32::from_bits(0x7fc0_beef),
        -0.0,
        f32::INFINITY,
        f32::from_bits(1),
    ]);
    input[9..13].copy_from_slice(&[
        f32::from_bits(0xff80_0071),
        f32::NEG_INFINITY,
        f32::from_bits(0x8000_0001),
        0.0,
    ]);
    graph.upload(&image, &input).unwrap();
    for (pass, (mask, origins)) in masks
        .iter()
        .zip([initial_regions, replacement_regions])
        .enumerate()
    {
        if pass != 0 {
            graph.replace_mask(&selected, mask).unwrap();
            graph.replace_origins(&extracted, &[0, 1, 0, 2]).unwrap();
        }
        graph.process().unwrap();
        let mut actual_validity = [false; EXTENT];
        let mut actual_selected = [0.0; 4];
        let mut actual_regions = [0.0; 8];
        graph.download(&valid, &mut actual_validity).unwrap();
        assert_eq!(actual_validity, input.map(f32::is_finite));

        let mut expected_selected = [0.0; 4];
        let selection = selection(mask);
        selection
            .process(&mut expected_selected, &mut selection.workspace(), &input)
            .unwrap();
        graph.download(&selected, &mut actual_selected).unwrap();
        assert_pixel_bits(&actual_selected, &expected_selected);

        let mut expected_regions = [0.0; 8];
        let regions = regions(&origins);
        regions
            .process(
                RegionPixelsMut::new(&mut expected_regions, 4, 2).unwrap(),
                &mut regions.workspace(),
                &input,
            )
            .unwrap();
        graph.download(&extracted, &mut actual_regions).unwrap();
        assert_pixel_bits(&actual_regions, &expected_regions);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn explicit_ndarray_copy_preserves_bits_in_independent_storage() {
    let pixels = [
        f32::from_bits(0x7fc0_beef),
        -0.0,
        f32::from_bits(1),
        f32::NEG_INFINITY,
    ];
    let next = [
        0.0,
        f32::INFINITY,
        f32::from_bits(0x8000_0001),
        f32::from_bits(0xff80_0071),
    ];
    let mut cpu = NdarrayCopyF32::prepare(NdarrayCopyF32Configuration {
        extent: pixels.len(),
        schema: CALIBRATED_PIXELS_V1.into(),
    })
    .unwrap();
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(pixels.len()).unwrap();
    let copied = builder.ndarray_copy_f32(&input).unwrap();
    let mut graph = builder.build().unwrap();
    graph.upload(&input, &pixels).unwrap();

    for (frame, following) in [(&pixels, &next), (&next, &pixels)] {
        let mut expected = [0.0; 4];
        NdarrayCopyF32::process(&mut cpu, frame, &mut expected).unwrap();
        graph.process().unwrap();
        // A new input must leave the previous copy intact until the next replay.
        graph.upload(&input, following).unwrap();
        let mut actual = [0.0; 4];
        graph.download(&copied, &mut actual).unwrap();
        assert_pixel_bits(&actual, &expected);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn raw_pupil_flux_is_exact_across_overlaps_and_replays() {
    use filtergraph_algorithms::{NoWorkspace, PyramidPupilFluxPlan};

    let image = (263, 281);
    let extent = image.0 * image.1;
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let raw = builder.input_u16(extent).unwrap();
    let short = builder.input_u16(extent - 1).unwrap();
    let large =
        PyramidPupilFluxPlan::new(image, (257, 271), vec![[6, 10], [1, 0], [6, 10], [0, 3]])
            .unwrap();
    let single =
        PyramidPupilFluxPlan::new(image, (1, 1), vec![[0, 0], [262, 280], [3, 6], [42, 5]])
            .unwrap();
    assert!(builder.pyramid_pupil_flux_u16_f64(&short, &large).is_err());
    let large_flux = builder.pyramid_pupil_flux_u16_f64(&raw, &large).unwrap();
    let single_flux = builder.pyramid_pupil_flux_u16_f64(&raw, &single).unwrap();
    let mut graph = builder.build().unwrap();

    let mut image = vec![u16::MAX; extent];
    for frame in 0..4 {
        if frame == 2 {
            for (i, value) in image.iter_mut().enumerate() {
                *value = (i * 71 + i / 13) as u16;
            }
        } else if frame == 3 {
            image.fill(0);
        }
        graph.upload(&raw, &image).unwrap();
        graph.process().unwrap();
        for (plan, port) in [(&large, &large_flux), (&single, &single_flux)] {
            let mut expected = [0.0; 4];
            let mut actual = [f64::NAN; 4];
            plan.process(&mut expected, &mut NoWorkspace, &image)
                .unwrap();
            graph.download(port, &mut actual).unwrap();
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        }
        if frame < 2 {
            let mut actual = [0.0; 4];
            graph.download(&large_flux, &mut actual).unwrap();
            assert_eq!(actual, [4_564_316_145.0; 4]);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn host_replay_captures_transfers_around_the_connected_detector_chain() {
    let calibration = PixelCalibrationU16F32::prepare(PixelCalibrationU16F32Configuration {
        image_size: (2, 3),
        initial_flat: Some(vec![1.0, f32::MAX, 1.0, 1.0, f32::MAX, 1.0]),
        initial_background: None,
    })
    .unwrap();
    let selection =
        PixelSelectionPlan::<f32>::new((2, 3), vec![false, true, true, false, true, false])
            .unwrap();
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let raw = builder.input_u16(6).unwrap();
    let calibrated = builder
        .pixel_calibration_u16_f32(&raw, calibration.plan())
        .unwrap();
    let selected = builder
        .pixel_selection_f32(&calibrated, &selection)
        .unwrap();
    let valid = builder.pixel_validity_f32(&selected).unwrap();
    let mut graph = builder.build_host(raw, valid).unwrap();
    let mut untouched = [true, false, false];
    assert!(graph.process(&[0; 5], &mut untouched).is_err());
    assert!(graph.process(&[0; 6], &mut untouched[..2]).is_err());
    assert_eq!(untouched, [true, false, false]);
    for i in 0..24 {
        let a = i % 3;
        let b = (i + 1) % 3;
        let frame = [2, a, 17, 100, b, 1];
        let mut output = [false; 3];
        graph.process(&frame, &mut output).unwrap();
        assert_eq!(output, [a < 2, true, b < 2]);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn host_capture_rejects_unbound_or_foreign_ports() {
    let mut first = CudaGraphBuilder::new(0).unwrap();
    let input = first.input_f32(2).unwrap();
    let result = first.pixel_validity_f32(&input).unwrap();
    let mut second = CudaGraphBuilder::new(0).unwrap();
    let other = second.input_f32(2).unwrap();
    let foreign = second.pixel_validity_f32(&other).unwrap();
    assert!(first.build_host(input, foreign).is_err());
    assert!(second.build_host(other, result).is_err());

    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(2).unwrap();
    let extra = builder.input_f32(2).unwrap();
    let output = builder.pixel_validity_f32(&extra).unwrap();
    assert!(builder.build_host(input, output).is_err());

    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(2).unwrap();
    let result = builder.ndarray_copy_f32(&input).unwrap();
    assert!(builder.build_host(result, input).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn full_raster_selection_owns_an_independent_output_and_rejects_a_changed_extent() {
    let plan = PixelSelectionPlan::new((2, 2), [true; 4]).unwrap();
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(4).unwrap();
    let selected = builder.pixel_selection_f32(&input, &plan).unwrap();
    let mut graph = builder.build().unwrap();
    let pixels = [
        -0.,
        f32::from_bits(0x7fc0_beef),
        f32::INFINITY,
        f32::from_bits(1),
    ];
    graph.upload(&input, &pixels).unwrap();
    graph.process().unwrap();
    graph.upload(&input, &[3.; 4]).unwrap();
    let mut output = [0.; 4];
    graph.download(&selected, &mut output).unwrap();
    assert_pixel_bits(&output, &pixels);
    for mask in [&[true; 3][..], &[true, false, true, true], &[false; 4]] {
        assert!(graph.replace_mask(&selected, mask).is_err());
    }
    graph.replace_mask(&selected, &[true; 4]).unwrap();
    graph.process().unwrap();
    graph.download(&selected, &mut output).unwrap();
    assert_eq!(output, [3.; 4]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn aperture_photometry_replays_raw_and_resident_calibrated_images() {
    use filtergraph_algorithms::{
        AperturePhotometryF32, AperturePhotometryF32Configuration, AperturePhotometryU16,
        AperturePhotometryU16Configuration,
    };

    let shape = (32, 40);
    let n = shape.0 * shape.1;
    let calibration = PixelCalibrationU16F32::prepare(PixelCalibrationU16F32Configuration {
        image_size: shape,
        initial_flat: Some(vec![2.; n]),
        initial_background: Some(vec![1.; n]),
    })
    .unwrap();
    let mut camera = AperturePhotometryU16::prepare(AperturePhotometryU16Configuration {
        image_size: shape,
        input_schema: "test/camera/1".into(),
        predictions_xy: vec![6., 6., 28.25, 18.5],
        search_px: 2.,
        aperture_px: 2.,
        background_px: 3.,
        min_snr: 3.,
        min_minor_px: 0.,
        saturation: 500.,
    })
    .unwrap();
    let mut calibrated = AperturePhotometryF32::prepare(AperturePhotometryF32Configuration {
        image_size: shape,
        input_schema: CALIBRATED_PIXELS_V1.into(),
        predictions_xy: vec![6., 6., 28.25, 18.5],
        search_px: 2.,
        aperture_px: 2.,
        background_px: 3.,
        min_snr: 3.,
        min_minor_px: 0.,
        saturation: 0.,
    })
    .unwrap();
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let short = builder.input_u16(n - 1).unwrap();
    assert!(
        builder
            .aperture_photometry_u16(&short, camera.plan())
            .is_err()
    );
    let raw = builder.input_u16(n).unwrap();
    let pixels = builder
        .pixel_calibration_u16_f32(&raw, calibration.plan())
        .unwrap();
    let adu = builder
        .aperture_photometry_u16(&raw, camera.plan())
        .unwrap();
    let corrected = builder
        .aperture_photometry_f32(&pixels, calibrated.plan())
        .unwrap();
    let mut graph = builder.build().unwrap();
    let mut image = vec![1u16; n];
    let center = 5 * 40 + 5;
    for peak in [100, 500, 0, 100] {
        image.fill(1);
        if peak != 0 {
            image[center] += peak;
            for i in [center - 1, center + 1, center - 40, center + 40] {
                image[i] += 20;
            }
        }
        image[17 * 40 + 27] = 81; // Degenerate, single-pixel second spot.
        graph.upload(&raw, &image).unwrap();
        graph.process().unwrap();
        let mut expected_raw = [0.; 14];
        let mut expected_cal = [0.; 14];
        AperturePhotometryU16::process(&mut camera, &image, &mut expected_raw).unwrap();
        let values: Vec<_> = image.iter().map(|&x| 2. * (f32::from(x) - 1.)).collect();
        AperturePhotometryF32::process(&mut calibrated, &values, &mut expected_cal).unwrap();
        if peak == 100 {
            assert_eq!(&expected_cal[..5], &[0., 6., 6., 360., 0.]);
        }
        for (port, expected) in [(&adu, expected_raw), (&corrected, expected_cal)] {
            let mut actual = [0.; 14];
            graph.download(port, &mut actual).unwrap();
            for (x, y) in actual.into_iter().zip(expected) {
                assert!(x == y || (x.is_nan() && y.is_nan()), "{x} != {y}");
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn aperture_scan_preserves_detector_order_across_warp_boundaries() {
    use filtergraph_algorithms::{AperturePhotometryF32, AperturePhotometryF32Configuration};
    let mut plan = AperturePhotometryF32::prepare(AperturePhotometryF32Configuration {
        image_size: (80, 96),
        input_schema: "test/pixels/1".into(),
        predictions_xy: vec![38., 38.],
        search_px: 17.,
        aperture_px: 10.,
        background_px: 20.,
        min_snr: 1.,
        min_minor_px: 0.,
        saturation: 500.,
    })
    .unwrap();
    let mut builder = CudaGraphBuilder::new(0).unwrap();
    let input = builder.input_f32(80 * 96).unwrap();
    let output = builder
        .aperture_photometry_f32(&input, plan.plan())
        .unwrap();
    let mut graph = builder.build().unwrap();
    let index = |x: usize, y: usize| (y - 1) * 96 + x - 1;
    let mut image = vec![0f32; 80 * 96];
    for row in [21, 55] {
        let i = index(38, row);
        image[i] = 100.;
        for j in [i - 1, i + 1, i - 96, i + 96] {
            image[j] = 20.;
        }
    }
    // Row 55 is in the second chunk. Its failure precedes one in the next column.
    for (a, b, status) in [
        (100., 0., 0.),
        (500., f32::NAN, 2.),
        (f32::NAN, 500., 1.),
        (f32::INFINITY, 500., 1.),
        (500., f32::INFINITY, 2.),
    ] {
        // The last two samples put competing failures in the same ballot.
        if a.is_infinite() || b.is_infinite() {
            image[index(38, 35)] = a;
            image[index(38, 36)] = b;
        }
        image[index(38, 55)] = a;
        image[index(39, 22)] = b;
        let mut expected = [0.; 7];
        AperturePhotometryF32::process(&mut plan, &image, &mut expected).unwrap();
        assert_eq!(expected[0], status);
        graph.upload(&input, &image).unwrap();
        graph.process().unwrap();
        let mut actual = [0.; 7];
        graph.download(&output, &mut actual).unwrap();
        assert_eq!(actual[0], status);
        if status == 0. {
            assert_eq!(actual, expected);
            assert_eq!(actual[2], 21.);
        } else {
            assert!(actual[1..].iter().all(|v| v.is_nan()));
        }
    }
    // The annulus has 940 pixels, with two opposite perturbations.
    // A zero sum does not imply a zero background variance.
    for level in [0., 50.] {
        image.fill(level);
        image[index(38, 38)] += 100.;
        for (x, y) in [(38, 37), (38, 39), (37, 38), (39, 38)] {
            image[index(x, y)] += 20.;
        }
        image[index(38, 20)] += 40.;
        image[index(38, 56)] -= 40.;
        graph.upload(&input, &image).unwrap();
        let err = (3200.0_f64 / 939.0 * 317.0 * (1.0 + 317.0 / 940.0)).sqrt();
        let width = (40.0_f64 / 180.0).sqrt();
        let expected = [0., 38., 38., 180., err, width, width];
        for _ in 0..2 {
            graph.process().unwrap();
            let mut actual = [0.; 7];
            graph.download(&output, &mut actual).unwrap();
            for (a, b) in actual.into_iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "{a} != {b}");
            }
        }
    }
    // A 0.4-pixel recenter includes (20, 3) but excludes (20, 4).
    for vertical in [false, true] {
        let at = |x: usize, y: usize| if vertical { index(y, x) } else { index(x, y) };
        for (offset, code) in [(4, 0.), (3, 1.), (4, 0.)] {
            image.fill(0.);
            image[at(38, 38)] = 100.;
            image[at(39, 38)] = 80.;
            image[at(38, 39)] = 10.;
            image[at(38, 37)] = 10.;
            image[at(58, 38 + offset)] = f32::NAN;
            let mut expected = [0.; 7];
            AperturePhotometryF32::process(&mut plan, &image, &mut expected).unwrap();
            assert_eq!(expected[0], code);
            graph.upload(&input, &image).unwrap();
            graph.process().unwrap();
            let mut actual = [0.; 7];
            graph.download(&output, &mut actual).unwrap();
            assert_eq!(actual[0], code);
            if code == 0. {
                assert_eq!(actual, expected);
            } else {
                assert!(actual[1..].iter().all(|v| v.is_nan()));
            }
        }
    }
}
