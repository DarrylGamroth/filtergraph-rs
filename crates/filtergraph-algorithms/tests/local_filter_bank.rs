//! Portable filter bank ordering, precision, and publication tests.
use filtergraph_algorithms::{
    AlgorithmPlan, GemvError, LocalFilterBankPlan as Bank, PreparedGemvError,
};

#[test]
fn calibrated_gathers_replacement_and_recovery() {
    let plan = Bank::new(
        4,
        vec![2, 1],
        vec![2, 1],
        vec![2, 0, 2],
        &[1., 2., 3., 4., -2.],
    )
    .unwrap();
    let mut work = plan.workspace();
    let mut y = [0f32; 3];
    let x = [4., 1., 2., 3.];
    plan.process(&mut y, &mut work, &x).unwrap();
    assert_eq!(y, [14., 20., -4.]);
    assert!(matches!(
        plan.with_coefficients(&[1., 2., 3., 4., f32::NAN]),
        Err(PreparedGemvError::NonFiniteMatrix)
    ));
    assert!(plan.with_coefficients(&[1.]).is_err());
    let large = plan.with_coefficients(&[1., 2., 3., 4., f32::MAX]).unwrap();
    assert_eq!(
        large.process(&mut y, &mut work, &x),
        Err(GemvError::NonFiniteOutput)
    );
    let mut invalid = x;
    invalid[3] = f32::NAN;
    assert_eq!(
        plan.process(&mut y, &mut work, &invalid),
        Err(GemvError::NonFiniteInput)
    );
    assert_eq!(y, [14., 20., -4.]);
    let zero = plan.with_coefficients(&[0.; 5]).unwrap();
    zero.process(&mut y, &mut work, &x).unwrap();
    assert_eq!(y, [0.; 3]);
    assert!(Bank::<f32>::new(1, vec![1], vec![1], vec![1], &[0.]).is_err());
    assert!(Bank::<f32>::new(1, vec![2], vec![1], vec![0], &[0.]).is_err());
    assert!(Bank::<f32>::new(1, vec![1], vec![0], vec![0], &[]).is_err());
    assert!(Bank::<f32>::new(1, vec![usize::MAX], vec![2], vec![], &[]).is_err());
}

#[test]
fn independent_rows_and_single_rounding() {
    for rank in [1, 4, 7, 8, 12, 16, 124] {
        let x = [1f32, 1.0 - 2f32.powi(-13)];
        let mut weights = vec![-1.; rank];
        weights.extend((1..=rank).map(|i| 1. + (i as f32) * 2f32.powi(-13)));
        let plan = Bank::new(2, vec![2], vec![rank], vec![0, 1], &weights).unwrap();
        let mut y = vec![0.; rank];
        plan.process(&mut y, &mut plan.workspace(), &x).unwrap();
        // Dyadic product and subtraction are exact in f64 for this input.
        for (a, &v) in weights[rank..].iter().zip(&y) {
            let oracle = (f64::from(*a) * f64::from(x[1]) - 1.) as f32;
            assert_eq!(v.to_bits(), oracle.to_bits());
        }
        assert_eq!(y[0], -2f32.powi(-26));
    }
}

#[test]
fn graph_ports_and_calibration_match_the_julia_fixture() {
    use filtergraph_algorithms::{
        AlgorithmDeclaration, AlgorithmInput, LocalFilterBankF32 as Node,
        LocalFilterBankF32Configuration,
    };

    let config: LocalFilterBankF32Configuration = serde_json::from_value(serde_json::json!({
        "input_count": 4,
        "widths": [2, 1],
        "ranks": [2, 1],
        "indices": [2, 0, 2],
        "input_schema": "example.x/1",
        "output_schema": "example.y/1",
        "coefficient_schema": "example.bank/1",
        "initial_coefficients": null
    }))
    .unwrap();
    let mut declared = Node::prepare(config).unwrap();
    assert_eq!(Node::NAME, "local-filter-bank-f32");
    assert_eq!(Node::PORTS[0].name(), "ordered-input");
    assert_eq!(Node::PORTS[1].metadata_source(), Some("ordered-input"));
    assert_eq!(Node::PORTS[2].name(), "coefficients");
    assert_eq!(declared.formats()[0].shape(), &[4]);
    assert_eq!(declared.formats()[1].shape(), &[3]);
    assert_eq!(declared.formats()[2].shape(), &[5]);
    assert_eq!(declared.formats()[2].schema(), "example.bank/1");

    let x = [4., 1., 2., 3.];
    let mut output = [1.; 3];
    Node::process(&mut declared, &x, &mut output).unwrap();
    assert_eq!(output, [0.; 3]);
    let weights = [1f32, 2., 3., 4., -2.];
    assert_eq!(
        declared.replace_parameter(2, AlgorithmInput::from(&weights[..])),
        Some(Ok(()))
    );
    let bad = AlgorithmInput::from(&[f32::NAN; 5][..]);
    assert!(matches!(declared.replace_parameter(2, bad), Some(Err(_))));
    Node::process(&mut declared, &x, &mut output).unwrap();
    assert_eq!(output, [14., 20., -4.]);
}
