//! Exact coefficient detection and structured reconstruction through the declaration.

use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, AlgorithmOperationPlan, AlgorithmOutput,
    AlgorithmProcessResult, DeclarationProcessError, DenseVectorReconstructorF32,
    DenseVectorReconstructorF32Configuration, GemvError, PreparedAlgorithm,
};

type Reconstructor = DenseVectorReconstructorF32;

fn prepare(
    rows: usize,
    columns: usize,
    matrix: Option<Vec<f32>>,
    storage: &str,
) -> PreparedAlgorithm<Reconstructor> {
    Reconstructor::prepare(DenseVectorReconstructorF32Configuration {
        coefficient_storage: storage.into(),
        input_count: columns,
        output_count: rows,
        initial_reconstructor: matrix,
        input_schema: "org.example.input/1".into(),
        output_schema: "org.example.output/1".into(),
        reconstructor_schema: "org.example.matrix/1".into(),
    })
    .unwrap()
}

#[test]
fn structured_diagonal_and_uniform_rebinding_preserve_scalar_products() {
    let mut prepared = prepare(
        3,
        3,
        Some(vec![1.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -2.0]),
        "structured-fp32",
    );
    let mut output = [71.0; 3];
    Reconstructor::process(&mut prepared, &[-0.0, 3.0, 0.0], &mut output).unwrap();
    assert_eq!(output.map(f32::to_bits), [(-0.0_f32).to_bits(); 3]);
    assert!(matches!(
        Reconstructor::operation_plan(prepared.plan()),
        AlgorithmOperationPlan::StoredDenseF32
    ));

    for scale in [1.0, -2.0] {
        let matrix = [scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale];
        prepared
            .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
            .unwrap()
            .unwrap();
        let input = [-0.0, 0.0, f32::from_bits(1)];
        Reconstructor::process(&mut prepared, &input, &mut output).unwrap();
        assert_eq!(
            output.map(f32::to_bits),
            input.map(|value| (scale * value).to_bits())
        );
    }
    assert!(matches!(
        Reconstructor::process(&mut prepared, &[f32::MAX, 1.0, 2.0], &mut output),
        Err(DeclarationProcessError::Algorithm(
            GemvError::NonFiniteOutput
        ))
    ));
    assert_eq!(output, [f32::NEG_INFINITY, -2.0, -4.0]);
}

#[test]
fn structured_selection_uses_portable_contract_and_checks_unused_inputs() {
    let mut prepared = prepare(
        3,
        4,
        Some(vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]),
        "structured-fp32",
    );
    assert!(matches!(
        Reconstructor::operation_plan(prepared.plan()),
        AlgorithmOperationPlan::StoredDenseF32
    ));
    let mut input = [f32::from_bits(1), 22.0, -0.0, -77.0];
    let mut output = [71.0; 3];
    assert_eq!(
        prepared
            .process(
                &[AlgorithmInput::from(input.as_slice())],
                &mut [AlgorithmOutput::from(output.as_mut_slice())]
            )
            .unwrap(),
        AlgorithmProcessResult::complete()
    );
    let expected = [input[2], input[0], input[2]].map(f32::to_bits);
    assert_eq!(output.map(f32::to_bits), expected);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        input[3] = invalid;
        assert!(matches!(
            Reconstructor::process(&mut prepared, &input, &mut output),
            Err(DeclarationProcessError::Algorithm(
                GemvError::NonFiniteInput
            ))
        ));
        assert_eq!(output.map(f32::to_bits), expected);
    }
    assert!(Reconstructor::process(&mut prepared, &input[..3], &mut output).is_err());
    assert_eq!(output.map(f32::to_bits), expected);
    input[3] = 0.0;
    assert!(Reconstructor::process(&mut prepared, &input, &mut output[..2]).is_err());
    assert_eq!(output.map(f32::to_bits), expected);
}

#[test]
fn exact_structure_is_opt_in_and_dense_rebinding_preserves_the_raw_plan() {
    let identity = [1.0, 0.0, 0.0, 1.0];
    let dense = prepare(2, 2, Some(identity.to_vec()), "fp32");
    assert!(matches!(
        Reconstructor::operation_plan(dense.plan()),
        AlgorithmOperationPlan::DenseF32(_)
    ));

    let mut prepared = prepare(2, 2, None, "structured-fp32");
    for matrix in [
        [1.0, -0.0, 0.0, 1.0],
        [1.0, f32::from_bits(1), 0.0, 1.0],
        [1.0, 2.0, -1.0, 3.0],
    ] {
        prepared
            .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
            .unwrap()
            .unwrap();
        let AlgorithmOperationPlan::DenseF32(plan) = Reconstructor::operation_plan(prepared.plan())
        else {
            panic!("expected dense fallback");
        };
        assert_eq!((plan.rows(), plan.columns()), (2, 2));
        assert_eq!(
            plan.matrix()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            matrix.map(f32::to_bits)
        );
        assert!(
            prepared
                .replace_parameter(
                    2,
                    AlgorithmInput::from([1.0, 0.0, 0.0, f32::NAN].as_slice())
                )
                .unwrap()
                .is_err()
        );
        assert!(matches!(
            Reconstructor::operation_plan(prepared.plan()),
            AlgorithmOperationPlan::DenseF32(_)
        ));

        prepared
            .replace_parameter(2, AlgorithmInput::from(identity.as_slice()))
            .unwrap()
            .unwrap();
        assert!(matches!(
            Reconstructor::operation_plan(prepared.plan()),
            AlgorithmOperationPlan::StoredDenseF32
        ));
    }
}

#[test]
fn compact_wide_selection_can_rebind_to_a_dense_product() {
    let columns = 16_385;
    let mut matrix = vec![0.0; 2 * columns];
    matrix[columns - 1] = 1.0;
    matrix[columns] = 1.0;
    let mut prepared = prepare(2, columns, Some(matrix.clone()), "structured-fp32");
    let mut input = vec![0.0; columns];
    input[0] = 2.0;
    input[columns - 1] = 3.0;
    let mut output = [0.0; 2];
    Reconstructor::process(&mut prepared, &input, &mut output).unwrap();
    assert_eq!(output, [3.0, 2.0]);

    matrix[0] = -2.0;
    matrix[2 * columns - 1] = 4.0;
    prepared
        .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
        .unwrap()
        .unwrap();
    Reconstructor::process(&mut prepared, &input, &mut output).unwrap();
    assert_eq!(output, [-1.0, 14.0]);
}

#[test]
fn tip_tilt_rounds_once_per_actuator_after_wide_accumulation() {
    use filtergraph_algorithms::schemas::{
        REQUESTED_PDM_COMMAND_OPD_M_V1, TIP_TILT_OPD_COEFFICIENTS_M_V1,
    };
    let mut plan = Reconstructor::prepare(DenseVectorReconstructorF32Configuration {
        coefficient_storage: "fp32".into(),
        input_count: 2,
        output_count: 2,
        initial_reconstructor: None,
        input_schema: TIP_TILT_OPD_COEFFICIENTS_M_V1.into(),
        output_schema: REQUESTED_PDM_COMMAND_OPD_M_V1.into(),
        reconstructor_schema: filtergraph_algorithms::schemas::TIP_TILT_TO_ACTUATORS_V1.into(),
    })
    .unwrap();
    let mut output = [0.0; 2];
    let weights = [-0.1_f32, -0.6, 2., -2.];
    plan.replace_parameter(2, AlgorithmInput::from(weights.as_slice()))
        .unwrap()
        .unwrap();
    assert_eq!(
        plan.plan().tip_tilt_coefficients(),
        Some(weights.as_slice())
    );
    for sign in [1.0, -1.0] {
        let x = sign * f32::MAX;
        Reconstructor::process(&mut plan, &[x, x], &mut output).unwrap();
        assert_eq!(output[1], 0.0);
        // Rounding both products separately would publish the largest finite command.
        assert_eq!(
            sign * f32::from_bits(0x7e99999a) - output[0],
            sign * f32::INFINITY
        );
    }
    assert!(matches!(
        Reconstructor::operation_plan(plan.plan()),
        AlgorithmOperationPlan::StoredDenseF32
    ));
    assert!(matches!(
        Reconstructor::process(&mut plan, &[f32::MAX, 0.], &mut output),
        Err(DeclarationProcessError::Algorithm(
            GemvError::NonFiniteOutput
        ))
    ));
    assert!(matches!(
        Reconstructor::process(&mut plan, &[f32::MAX, f32::NAN], &mut output),
        Err(DeclarationProcessError::Algorithm(
            GemvError::NonFiniteInput
        ))
    ));
    Reconstructor::process(&mut plan, &[1., 0.], &mut output).unwrap();
    assert_eq!(output, [-0.1, 2.]);
}

// Two calibrated projections share FP32 ports and an FP64 dot product.
#[test]
fn controller_projections_select_wide_arithmetic_by_both_ports() {
    use filtergraph_algorithms::schemas::{
        CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_CONSTRAINT_FEEDBACK_V1,
        CONTROLLER_RESIDUAL_ERROR_V1, NATIVE_PDM_CONSTRAINT_FEEDBACK_V1,
    };
    let config = |columns, src: &str, dst: &str| DenseVectorReconstructorF32Configuration {
        coefficient_storage: "fp32".into(),
        input_count: columns,
        output_count: 2,
        initial_reconstructor: None,
        input_schema: src.into(),
        output_schema: dst.into(),
        reconstructor_schema: "org.example.projection/1".into(),
    };
    for (columns, src, dst) in [
        (2, CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_RESIDUAL_ERROR_V1),
        (
            69,
            NATIVE_PDM_CONSTRAINT_FEEDBACK_V1,
            CONTROLLER_CONSTRAINT_FEEDBACK_V1,
        ),
    ] {
        let mut prepared = Reconstructor::prepare(config(columns, src, dst)).unwrap();
        assert!(matches!(
            Reconstructor::operation_plan(prepared.plan()),
            AlgorithmOperationPlan::StoredDenseF32
        ));
        let mut matrix = vec![0.; 2 * columns];
        matrix[0] = 2.;
        matrix[columns - 1] = -2.;
        if columns > 2 {
            // Lane 0 cancels lane 16 before lane 1 is added. A serial FP64 sum loses the unit.
            matrix[columns] = (1u64 << 60) as f32;
            matrix[columns + 1] = 1.;
            matrix[columns + 16] = -matrix[columns];
        }
        prepared
            .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
            .unwrap()
            .unwrap();
        assert!(prepared.plan().tip_tilt_coefficients().is_none());
        assert_eq!(
            prepared.plan().fp64_accumulation_coefficients(),
            Some(matrix.as_slice())
        );
        let mut input = vec![1.; columns];
        let mut output = [0.; 2];
        Reconstructor::process(&mut prepared, &input, &mut output).unwrap();
        assert_eq!(output, [0., if columns == 2 { 0. } else { 1. }]);
        input.fill(0.);
        input[0] = f32::MAX;
        input[columns - 1] = f32::MAX;
        if columns > 2 {
            input[16] = f32::MAX;
        }
        Reconstructor::process(&mut prepared, &input, &mut output).unwrap();
        assert_eq!(output, [0.; 2]);
        input[columns - 1] = 0.;
        assert!(matches!(
            Reconstructor::process(&mut prepared, &input, &mut output),
            Err(DeclarationProcessError::Algorithm(
                GemvError::NonFiniteOutput
            ))
        ));
        input[columns - 1] = f32::NAN;
        assert!(matches!(
            Reconstructor::process(&mut prepared, &input, &mut output),
            Err(DeclarationProcessError::Algorithm(
                GemvError::NonFiniteInput
            ))
        ));
        for other in [config(columns, src, src), config(columns, dst, dst)] {
            assert!(
                Reconstructor::prepare(other)
                    .unwrap()
                    .plan()
                    .prepared_gemv()
                    .is_some()
            );
        }
    }
    let unrelated = config(3, CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_RESIDUAL_ERROR_V1);
    assert!(
        Reconstructor::prepare(unrelated)
            .unwrap()
            .plan()
            .prepared_gemv()
            .is_some()
    );
}

#[test]
fn calibrated_columns_choose_logical_shape_and_order_across_replacement() {
    use filtergraph_algorithms::schemas::*;
    let config = |input: &str, matrix: &str, count| DenseVectorReconstructorF32Configuration {
        input_count: count,
        output_count: 1,
        input_schema: input.into(),
        output_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
        reconstructor_schema: matrix.into(),
        coefficient_storage: "fp32".into(),
        initial_reconstructor: Some(vec![1., 10., 100., 1000.]),
    };
    // Public matrices are row-major in Rust. Use unequal X/Y values so a
    // mistaken column convention cannot be hidden by an identity calibration.
    for (input, matrix, shape, expected) in [
        (
            PYRAMID_I4Q_SIGNAL_V1,
            PYRAMID_I4Q_RECONSTRUCTOR_V1,
            &[2, 2][..],
            4231.,
        ),
        (
            SHACK_HARTMANN_SLOPES_V1,
            SHWFS_RECONSTRUCTOR_V1,
            &[2, 2],
            4321.,
        ),
        (
            PYRAMID_RECONSTRUCTION_PIXELS_V1,
            PWFS_RECONSTRUCTOR_V1,
            &[4, 1],
            4321.,
        ),
        (
            SCC_SELECTED_PIXEL_RESIDUALS_V1,
            SCC_RECONSTRUCTOR_V1,
            &[4],
            4321.,
        ),
    ] {
        let mut prepared = Reconstructor::prepare(config(input, matrix, 4)).unwrap();
        assert_eq!(prepared.formats()[0].shape(), shape);
        let mut output = [0.];
        let signal = [1., 2., 3., 4.];
        Reconstructor::process(&mut prepared, &signal, &mut output).unwrap();
        assert_eq!(output, [expected]);
        assert!(
            Reconstructor::process(&mut prepared, &[1., 2., f32::NAN, 4.], &mut output).is_err()
        );
        assert_eq!(output, [expected]);
        assert!(matches!(
            Reconstructor::process(&mut prepared, &[1., 2., 3., f32::MAX], &mut output),
            Err(DeclarationProcessError::Algorithm(
                GemvError::NonFiniteOutput
            ))
        ));
        Reconstructor::process(&mut prepared, &signal, &mut output).unwrap();
        assert_eq!(output, [expected]);
        prepared
            .replace_parameter(2, AlgorithmInput::from(&[-1f32, -10., -100., -1000.][..]))
            .unwrap()
            .unwrap();
        Reconstructor::process(&mut prepared, &signal, &mut output).unwrap();
        assert_eq!(output, [-expected]);
    }
    assert!(
        Reconstructor::prepare(config(PYRAMID_I4Q_SIGNAL_V1, SHWFS_RECONSTRUCTOR_V1, 4)).is_err()
    );
    assert!(
        Reconstructor::prepare(config(
            CONTROLLER_RESIDUAL_ERROR_V1,
            SCC_RECONSTRUCTOR_V1,
            4
        ))
        .is_err()
    );
    let mut i4q = config(PYRAMID_I4Q_SIGNAL_V1, PYRAMID_I4Q_RECONSTRUCTOR_V1, 4);
    i4q.coefficient_storage = "fp16".into();
    assert!(Reconstructor::prepare(i4q).is_err());
    let mut odd = config(SHACK_HARTMANN_SLOPES_V1, SHWFS_RECONSTRUCTOR_V1, 3);
    odd.initial_reconstructor = None;
    assert!(Reconstructor::prepare(odd).is_err());
}

#[test]
fn selected_scc_residuals_keep_structured_vector_storage() {
    use filtergraph_algorithms::schemas::*;
    let mut prepared = Reconstructor::prepare(DenseVectorReconstructorF32Configuration {
        input_count: 2,
        output_count: 2,
        input_schema: SCC_SELECTED_PIXEL_RESIDUALS_V1.into(),
        output_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
        reconstructor_schema: SCC_RECONSTRUCTOR_V1.into(),
        coefficient_storage: "structured-fp32".into(),
        initial_reconstructor: Some(vec![1., 0., 0., 1.]),
    })
    .unwrap();
    let mut output = [0.; 2];
    Reconstructor::process(&mut prepared, &[3., -7.], &mut output).unwrap();
    assert_eq!(output, [3., -7.]);
    prepared
        .replace_parameter(2, AlgorithmInput::from(&[1f32, 2., 3., 4.][..]))
        .unwrap()
        .unwrap();
    Reconstructor::process(&mut prepared, &[3., -7.], &mut output).unwrap();
    assert_eq!(output, [-11., -19.]);
}
