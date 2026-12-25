//! Serial coefficient replacement. The Julia graph tests use the same row-major
//! 2 × 3 plane, reference samples, failed batch and integer detector oracle.
use filtergraph_algorithms::*;

const FLAT: [f32; 6] = [1., 2., 3., -4., 5., 6.];
const BACKGROUND: [f32; 6] = [6., 5., 4., 3., 2., 1.];

fn exercise<D: AlgorithmDeclaration>(
    mut owner: PreparedAlgorithm<D>,
    name: &str,
    coefficients: impl Fn(&D::Plan) -> &[f32],
) where
    D::ParameterError: core::fmt::Debug,
{
    let port = D::PORTS.iter().position(|p| p.name() == name).unwrap();
    let mut slots = [0; 2];
    for i in 0..6 {
        let mut values = FLAT.map(|v| v * (i + 1) as f32);
        let old = coefficients(owner.plan()).to_vec();
        let mut bad = values;
        bad[5] = f32::NAN;
        assert!(
            owner
                .replace_parameter(port, (&bad[..]).into())
                .unwrap()
                .is_err()
        );
        assert_eq!(coefficients(owner.plan()), old);
        owner
            .replace_parameter(port, (&values[..]).into())
            .unwrap()
            .unwrap();
        let active = coefficients(owner.plan());
        assert_eq!(active, values);
        values.fill(0.0);
        assert_ne!(active, values);
        let address = active.as_ptr().addr();
        if i < 2 {
            slots[i] = address;
        } else {
            assert_eq!(address, slots[i % 2]);
        }
    }
    assert_ne!(slots[0], slots[1]);
}

fn pixels() -> PreparedAlgorithm<PixelCalibrationU16F32> {
    PixelCalibrationU16F32::prepare(PixelCalibrationU16F32Configuration {
        image_size: (2, 3),
        initial_flat: None,
        initial_background: None,
    })
    .unwrap()
}

#[test]
fn independently_rotating_planes_and_failed_batch() {
    exercise(pixels(), "flat", |p| p.flat());
    exercise(pixels(), "background", |p| p.background());
    let mut owner = pixels();
    let initial = owner.plan().clone();
    let mut invalid = BACKGROUND;
    invalid[5] = f32::INFINITY;
    let batch = |bg: &'static [f32; 6]| {
        [
            (2, AlgorithmInput::from(&FLAT[..])),
            (3, AlgorithmInput::from(&bg[..])),
        ]
    };
    assert!(
        owner
            .replace_parameters(&[(2, (&FLAT[..]).into()), (3, (&invalid[..]).into())])
            .is_err()
    );
    assert_eq!(owner.plan().flat(), initial.flat());
    assert_eq!(owner.plan().background(), initial.background());
    owner.replace_parameters(&batch(&BACKGROUND)).unwrap();
    let mut output = [0.; 6];
    PixelCalibrationU16F32::process(&mut owner, &[7; 6], &mut output).unwrap();
    assert_eq!(output, [1., 4., 9., -16., 25., 36.]);
    let background = owner.plan().shared_background();
    let first = owner.plan().shared_flat();
    owner
        .replace_parameter(2, (&BACKGROUND[..]).into())
        .unwrap()
        .unwrap();
    let second = owner.plan().shared_flat();
    owner
        .replace_parameter(2, (&[9.0f32; 6][..]).into())
        .unwrap()
        .unwrap();
    assert_eq!(&*first, &FLAT);
    assert_eq!(&*second, &BACKGROUND);
    assert_eq!(owner.plan().flat(), &[9.; 6]);
    assert!(std::sync::Arc::ptr_eq(
        &background,
        &owner.plan().shared_background()
    ));
    let first_address = first.as_ptr().addr();
    drop(first);
    owner
        .replace_parameter(2, (&BACKGROUND[..]).into())
        .unwrap()
        .unwrap();
    assert_eq!(owner.plan().flat().as_ptr().addr(), first_address);
}

#[test]
fn matrix_and_reference_layouts_use_the_same_ownership_rule() {
    exercise(
        DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
            coefficient_storage: "fp32".into(),
            input_count: 3,
            output_count: 2,
            initial_reconstructor: None,
            input_schema: "test.input/1".into(),
            output_schema: "test.output/1".into(),
            reconstructor_schema: "test.matrix/1".into(),
        })
        .unwrap(),
        "reconstructor",
        |p| p.matrix().unwrap(),
    );
    exercise(
        SccPixelResidualF32::prepare(SccPixelResidualF32Configuration {
            pixel_count: 6,
            mask: vec![true, false, true, true, false, true],
            initial_reference_image: None,
            minimum_valid_fraction: 0.5,
        })
        .unwrap(),
        "reference-image",
        |p| p.reference_image(),
    );
    exercise(
        ShackHartmannImageF32::prepare(ShackHartmannImageF32Configuration {
            image_size: (2, 6),
            subaperture_size: (2, 2),
            subaperture_count: 3,
            initial_subaperture_origins: Some(vec![[0, 0], [0, 2], [0, 4]]),
            coordinate_scale: 1.,
            pixel_threshold: 0.,
            flux_threshold: 1.,
            image_schema: "test.image/1".into(),
            reference_slopes: None,
            active: None,
        })
        .unwrap(),
        "reference-slopes",
        |p| p.measurement().reference_slopes(),
    );
    exercise(
        PyramidImageF32::prepare(PyramidImageF32Configuration {
            image_size: (2, 6),
            pupil_size: (1, 3),
            pupil_origins: vec![[0, 0], [1, 0], [1, 3], [0, 3]],
            i4q_support: None,
            initial_reference_signal: None,
            initial_optical_gain: None,
            normalization_policy: "mean-valid-flux".into(),
            incidence_flux: 0.,
        })
        .unwrap(),
        "reference-signal",
        |p| p.reference_signal(),
    );
}

#[test]
fn readout_uses_detector_indices_when_reusing_a_buffer() {
    let mut owner =
        PixelCalibrationReadoutU16F32::prepare(PixelCalibrationReadoutU16F32Configuration {
            region_lines: 2,
            block_lines: 1,
            region_samples: 3,
            detector_origins: vec![[1, 0]],
            detector_line_steps: vec![[-1, 0]],
            detector_sample_steps: vec![[0, 1]],
            initial_flat: None,
            initial_background: None,
            detector_size: (2, 3),
        })
        .unwrap();
    let mut first = 0;
    for i in 1..=3 {
        let values = FLAT.map(|v| v * i as f32);
        owner
            .replace_parameter(2, (&values[..]).into())
            .unwrap()
            .unwrap();
        let packed = owner.plan().packed_flat();
        assert_eq!(packed, [-4., 5., 6., 1., 2., 3.].map(|v| v * i as f32));
        if i == 1 {
            first = packed.as_ptr().addr();
        }
        if i == 3 {
            assert_eq!(packed.as_ptr().addr(), first);
        }
    }
}
