//! Independent unchopped aperture and asymmetric registration examples.
use filtergraph_algorithms::{
    AperturePhotometryU16 as Camera, AperturePhotometryU16Configuration as CameraConfig,
    FocalPlaneRegistrationF64 as Fit, FocalPlaneRegistrationF64Configuration as FitConfig,
};

#[test]
fn unchopped_camera() {
    let config = |saturation| CameraConfig {
        image_size: (32, 40),
        input_schema: "test/camera/1".into(),
        predictions_xy: vec![13., 9.],
        search_px: 2.,
        aperture_px: 2.,
        background_px: 3.,
        min_snr: 3.,
        min_minor_px: 0.,
        saturation,
    };
    assert!(Camera::prepare(config(0.)).is_err());
    let mut plan = Camera::prepare(config(500.)).unwrap();
    let mut image = [0u16; 32 * 40];
    let i = 8 * 40 + 12;
    image[i] = 100;
    for j in [i - 1, i + 1, i - 40, i + 40] {
        image[j] = 20;
    }
    let mut out = [0.; 7];
    Camera::process(&mut plan, &image, &mut out).unwrap();
    assert_eq!(&out[..5], &[0., 13., 9., 180., 0.]);
    assert!((out[5] - (2f64 / 9.).sqrt()).abs() < 1e-14);
    use filtergraph_algorithms::{PropertyAssignment, PropertyValue};
    let shift = |id, v| PropertyAssignment {
        id,
        value: PropertyValue::Double(v),
    };
    plan.replace_properties(&[shift(0, 5.)]).unwrap();
    image.rotate_right(5);
    assert!(plan.replace_properties(&[shift(0, 500.)]).is_err());
    assert!(
        plan.replace_properties(&[shift(0, 0.), shift(2, 0.)])
            .is_err()
    );
    Camera::process(&mut plan, &image, &mut out).unwrap();
    assert_eq!(&out[..5], &[0., 18., 9., 180., 0.]);
    plan.replace_properties(&[shift(0, 0.)]).unwrap();
    image.rotate_left(5);
    image[i] = 500;
    Camera::process(&mut plan, &image, &mut out).unwrap();
    assert_eq!(out[0], 2.);
    assert!(out[1..].iter().all(|x| x.is_nan()));
}

#[test]
fn asymmetric_similarity_and_geometry_rejection() {
    let build = |xy| {
        Fit::prepare(FitConfig {
            reference_xy_lod: xy,
            max_residual_px: 0.1,
            spot_fraction: 0.01,
            lambda_over_d_mas: 48.,
        })
    };
    assert!(build(vec![0., 1.]).is_err());
    assert!(build(vec![0., 1., 0., 1.]).is_err());
    for n in [2, 3, 4, 6] {
        let xy = &[1., 2., 3., -1., -2., 0., -4., 3., 0., 1., 6., -1.][..2 * n];
        let mut plan = build(xy.to_vec()).unwrap();
        let mut input = vec![0.; 7 * n];
        for (p, r) in input.chunks_exact_mut(7).zip(xy.chunks_exact(2)) {
            p[1] = 30. + 3. * r[0] + 4. * r[1];
            p[2] = 40. + 3. * r[1] - 4. * r[0];
            p[3] = 150.;
        }
        let mut out = [0.; 9];
        Fit::process(&mut plan, &input, &mut out).unwrap();
        let expected = [
            0.,
            30.,
            40.,
            5.,
            (-4f64).atan2(3.).to_degrees(),
            0.,
            150.,
            15000.,
            9.6,
        ];
        for (a, b) in out.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-11);
        }
        input[0] = 1.;
        Fit::process(&mut plan, &input, &mut out).unwrap();
        assert_eq!(out[0], 1.);
        assert!(out[1..].iter().all(|x| x.is_nan()));
        if n > 2 {
            input[0] = 0.;
            input[1] += 4.;
            Fit::process(&mut plan, &input, &mut out).unwrap();
            assert_eq!(out[0], 2.);
            assert!(out[5] > 0.1 && out[1].is_nan());
        }
    }
}
