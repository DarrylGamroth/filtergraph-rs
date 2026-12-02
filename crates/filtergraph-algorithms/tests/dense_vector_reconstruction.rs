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
