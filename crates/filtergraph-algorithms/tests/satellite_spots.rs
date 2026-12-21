//! Analytic row-major camera image and deterministic acquisition history.
use filtergraph_algorithms::{
    ChoppedImageKind, SampleAcquisitionIdentity, SampleMetadata, SatelliteGridF64,
    SatelliteGridF64Configuration, SatelliteOrdersF32 as Detector, SatelliteOrdersF32Configuration,
    SatelliteReferenceF64, SatelliteReferenceF64Configuration,
};

fn camera() -> SatelliteOrdersF32Configuration {
    SatelliteOrdersF32Configuration {
        image_size: (32, 40),
        input_schema: "test.image/1".into(),
        predictions_xy: vec![31., 17., 21., 27., 11., 17., 21., 7.],
        carrier_xy: vec![0.125, 0.25],
        search_px: 2.,
        aperture_px: 2.,
        background_px: 3.,
        min_snr: 3.,
        min_minor_px: 0.,
        saturation: 500.,
        max_interval_ns: 10,
    }
}

fn sample(seq: u64, kind: ChoppedImageKind) -> Option<SampleMetadata> {
    Some(
        SampleMetadata::new(seq, 0)
            .with_acquisition_identity(Some(
                SampleAcquisitionIdentity::new([1; 16], 1, seq).unwrap(),
            ))
            .with_timestamp_nanoseconds(Some(10 * seq as i64))
            .with_exposure_duration_nanoseconds(core::num::NonZeroU64::new(10))
            .with_chopped_image_kind(Some(kind)),
    )
}

#[test]
fn single_aperture_without_chopping() {
    let mut p = filtergraph_algorithms::AperturePhotometry {
        shape: (32, 40),
        predictions: vec![31., 17.],
        carrier: None,
        search: 2.,
        aperture: 2.,
        background: 3.,
        snr: 3.,
        minor: 0.,
        saturation: 500.,
    };
    let mut image = [0u16; 32 * 40];
    let i = 16 * 40 + 30;
    image[i] = 100;
    for j in [i - 1, i + 1, i - 40, i + 40] {
        image[j] = 20;
    }
    let mut out = [0.; 10];
    p.measure(&image, None, &mut out).unwrap();
    assert_eq!(&out[..5], &[0., 31., 17., 180., 0.]);
    assert_eq!(out[7], 8.);
    assert!(out[8].is_nan() && out[9].is_nan());
    assert!(p.measure(&image[1..], None, &mut out).is_err());
    assert!(p.measure(&image, Some(&image[1..]), &mut out).is_err());
    assert!(p.measure(&image, None, &mut out[1..]).is_err());
    p.predictions.pop();
    assert!(p.measure(&image, None, &mut out).is_err());
}

#[test]
fn chopped_camera_and_square() {
    use ChoppedImageKind::{Fringed as F, Mixed, Unfringed as U};
    for bad in [
        SatelliteOrdersF32Configuration {
            predictions_xy: vec![7.; 8],
            ..camera()
        },
        SatelliteOrdersF32Configuration {
            carrier_xy: vec![0.5, 0.],
            ..camera()
        },
        SatelliteOrdersF32Configuration {
            background_px: 2.,
            ..camera()
        },
    ] {
        assert!(Detector::prepare(bad).is_err());
    }
    let mut d = Detector::prepare(camera()).unwrap();
    let mut image = [0f32; 32 * 40];
    for (x, y) in [(31, 17), (21, 27), (11, 17), (21, 7)] {
        let i = (y - 1) * 40 + x - 1;
        image[i] = 100.;
        for j in [i - 1, i + 1, i - 40, i + 40] {
            image[j] = 20.;
        }
    }
    let mut orders = [0.; 40];
    let mut event = [0];
    macro_rules! expose {
        ($sample:expr) => {
            Detector::process_with_metadata(&mut d, &[$sample], &image, &mut orders, &mut event)
        };
    }
    assert!(expose!(None).is_err());
    expose!(sample(1, F)).unwrap();
    assert_eq!(event, [0]);
    assert!(expose!(sample(1, U)).is_err());
    expose!(sample(2, U)).unwrap();
    assert_eq!(event, [2]);
    assert_eq!(&orders[..5], &[0., 31., 17., 180., 0.]);
    assert!((orders[5] - (2f64 / 9.).sqrt()).abs() < 1e-14);
    assert_eq!(orders[5], orders[6]);
    assert!(orders.chunks_exact(10).all(|s| s[7..] == [0., 0., 0.]));
    let mut square = SatelliteGridF64::prepare(SatelliteGridF64Configuration {
        radii_lod: vec![5.],
        spot_fractions: vec![0.01],
        max_residual_px: 0.1,
        lambda_over_d_mas: 40.,
    })
    .unwrap();
    let mut grid = [0.; 9];
    SatelliteGridF64::process(&mut square, &orders, &mut grid).unwrap();
    assert_eq!(grid, [0., 21., 17., 2., 0., 0., 180., 18000., 20.]);
    orders[1] += 1.;
    SatelliteGridF64::process(&mut square, &orders, &mut grid).unwrap();
    assert_eq!(grid[0], 2.);
    assert!(grid[1].is_nan());
    expose!(sample(3, F)).unwrap();
    d.reset();
    for (seq, kind, expected) in [(4, U, 1), (5, Mixed, 3), (6, F, 0), (8, U, 1)] {
        expose!(sample(seq, kind)).unwrap();
        assert_eq!(event, [expected]);
    }
    for (k, (v, code)) in [(f32::NAN, 1.), (500., 2.), (100., 0.)]
        .into_iter()
        .enumerate()
    {
        image[16 * 40 + 30] = v;
        expose!(sample(k as u64 + 9, U)).unwrap();
        assert_eq!(orders[0], code);
    }
    image.fill(0.);
    expose!(sample(12, U)).unwrap();
    assert_eq!(orders[0], 3.);
}

#[test]
fn reference_requires_valid_primary_grid_and_coherent_orders() {
    let mut node = SatelliteReferenceF64::prepare(SatelliteReferenceF64Configuration {
        families: 1,
        cosine: [1., 0.].repeat(4),
        sine: [0., 1.].repeat(4),
        intensity: vec![0.; 8],
        healthy_excursion: vec![0.01],
        healthy_residual: vec![0.01],
        probability: 0.5,
    })
    .unwrap();
    let mut health = [0.; 8];
    let mut orders = [0.; 40];
    let grid = [0.; 9];
    SatelliteReferenceF64::process(&mut node, &orders, &grid, &mut health).unwrap();
    assert_eq!(&health[..2], &[2., 0.]);
    assert!(health[2].is_nan());
    for s in orders.chunks_exact_mut(10) {
        s[8] = 1.;
    }
    SatelliteReferenceF64::process(&mut node, &orders, &grid, &mut health).unwrap();
    assert_eq!(health, [1., 1., 0., 0., 0., 0., 1., 1.]);
    orders[8] = -1.;
    SatelliteReferenceF64::process(&mut node, &orders, &grid, &mut health).unwrap();
    assert_eq!(health[0], 3.);
    orders[7] = 8.;
    SatelliteReferenceF64::process(&mut node, &orders, &grid, &mut health).unwrap();
    assert_eq!(health[0], 0.);
    assert!(health[1..].iter().all(|x| x.is_nan()));
}
