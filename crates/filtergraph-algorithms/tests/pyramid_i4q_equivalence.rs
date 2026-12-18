//! I4Q calibration uses axis-major columns, distinct from four-pupil pixels.
use filtergraph_algorithms::{
    AlgorithmInput, DenseVectorReconstructorF32 as D, DenseVectorReconstructorF32Configuration as C,
};

fn configuration(coefficients: [f32; 6]) -> C {
    use filtergraph_algorithms::schemas::{PYRAMID_I4Q_RECONSTRUCTOR_V1, PYRAMID_I4Q_SIGNAL_V1};
    C {
        input_count: coefficients.len(),
        output_count: 1,
        input_schema: PYRAMID_I4Q_SIGNAL_V1.into(),
        output_schema: "test.pyramid/reconstructed/1".into(),
        reconstructor_schema: PYRAMID_I4Q_RECONSTRUCTOR_V1.into(),
        coefficient_storage: "fp32".into(),
        initial_reconstructor: Some(coefficients.into()),
    }
}

#[test]
fn i4q_shape_schema_column_order_and_replacement_match_reference() {
    let configuration = configuration([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
    let mut p = D::prepare(configuration).unwrap();
    assert_eq!(p.formats()[0].shape(), &[3, 2]);
    assert_eq!(
        p.formats()[0].schema(),
        filtergraph_algorithms::schemas::PYRAMID_I4Q_SIGNAL_V1
    );
    let mut output = [71.0];
    let input = [1.0_f32, 10.0, 2.0, 20.0, 3.0, 30.0];
    D::process(&mut p, &input, &mut output).unwrap();
    assert_eq!(output, [1377.0]);
    let mut bad = input;
    bad[5] = f32::NAN;
    assert!(D::process(&mut p, &bad, &mut output).is_err());
    assert_eq!(output, [1377.0]);
    p.replace_parameter(
        2,
        AlgorithmInput::from([1.0_f32, 0.0, 0.0, 0.0, 0.0, -1.0].as_slice()),
    )
    .unwrap()
    .unwrap();
    D::process(&mut p, &input, &mut output).unwrap();
    assert_eq!(output, [-29.0]);
    assert!(
        p.replace_parameter(2, AlgorithmInput::from([f32::NAN; 6].as_slice()))
            .unwrap()
            .is_err()
    );
    p.reset();
    D::process(&mut p, &input, &mut output).unwrap();
    assert_eq!(output, [-29.0]);
}

#[test]
fn finite_cancellation_does_not_become_backend_overflow() {
    // Actual pinned JFG BLAS result is finite: (-1 + 0.5 - 0.25) * MAX.
    let configuration = configuration([-1.0, 0.0, 0.5, 0.0, -0.25, 0.0]);
    let mut p = D::prepare(configuration).unwrap();
    let mut output = [71.0_f32];
    D::process(&mut p, &[f32::MAX; 6], &mut output)
        .expect("reference finite cancellation must remain accepted");
    assert_eq!(output, [-0.75 * f32::MAX]);
}
