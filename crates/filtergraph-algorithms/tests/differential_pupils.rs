//! Differential image overflow and publication regressions.

use filtergraph_algorithms::{
    AlgorithmPlan, BiOEdgeImageError, BiOEdgeImageF32Configuration, BiOEdgeImagePlan,
    PyramidImageError, PyramidImageF32Configuration, PyramidImagePlan,
};

const ORIGINS: [[usize; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];

#[test]
fn pyramid_widens_only_an_overflowing_raw_difference() {
    let plan = PyramidImagePlan::new(PyramidImageF32Configuration {
        image_size: (2, 2),
        pupil_size: (1, 1),
        pupil_origins: ORIGINS.to_vec(),
        i4q_support: None,
        initial_reference_signal: None,
        initial_optical_gain: None,
        normalization_policy: "incidence-flux".into(),
        incidence_flux: 2.,
    })
    .unwrap();
    let input = [f32::MAX, 0., -f32::MAX, 0.];
    let mut workspace = plan.workspace();
    let (mut signal, mut divisor) = ([-1.; 2], [-1.]);
    plan.process((&mut signal, &mut divisor), &mut workspace, &input)
        .unwrap();
    assert_eq!(signal, [f32::MAX, 0.]);
    assert_eq!(divisor, [2.]);

    let higher_gain = plan.with_gain(&[2., 1.]).unwrap();
    assert_eq!(
        higher_gain.process((&mut signal, &mut divisor), &mut workspace, &input),
        Err(PyramidImageError::NonFiniteOutput)
    );
    assert_eq!(signal, [f32::MAX, 0.]);
    assert_eq!(divisor, [2.]);
}

#[test]
fn bi_o_edge_widens_an_overflowing_difference_after_signature_admission() {
    let signature = [0x4500_0000_0000_ff21];
    let plan = BiOEdgeImagePlan::new(BiOEdgeImageF32Configuration {
        image_size: (2, 2),
        pupil_size: (1, 1),
        pupil_origins: ORIGINS.to_vec(),
        bi_o_edge_support: None,
        initial_reference_signal: None,
        initial_optical_gain: None,
        normalization_policy: "incidence-flux".into(),
        incidence_flux: f32::EPSILON.next_up(),
        initial_calibration_signature: signature[0],
    })
    .unwrap();
    let input = [f32::MAX, -f32::MAX, -f32::MAX, f32::MAX];
    let mut workspace = plan.workspace();
    let (mut signal, mut divisor) = ([-1.; 2], [-1.]);
    assert_eq!(
        plan.process(
            (&mut signal, &mut divisor),
            &mut workspace,
            (&input, &[signature[0] ^ 1]),
        ),
        Err(BiOEdgeImageError::CalibrationMismatch)
    );
    assert_eq!(signal, [-1.; 2]);
    assert_eq!(divisor, [-1.]);
    plan.process(
        (&mut signal, &mut divisor),
        &mut workspace,
        (&input, &signature),
    )
    .unwrap();
    assert_eq!(signal.map(f32::to_bits), [0; 2]);
    assert_eq!(divisor, [f32::EPSILON.next_up()]);
}
