//! The expected results are exact dyadic numbers.
use filtergraph_algorithms::{
    AlgorithmPlan, DifferentialPistonPlan, GemvError, NeighbourRegularizationPlan,
};

#[test]
fn guard_uses_the_adopted_command_and_rejects_invalid_calibration() {
    let p = NeighbourRegularizationPlan::new(
        &[1, 2, 1],
        &[1, 0, 2, 1],
        &[1., 0.25, 0.75, 1., 2., 1., 2.],
    )
    .unwrap();
    let mut w = p.workspace();
    let mut out = [0f32; 3];
    // The target [4,2,-2] gives means [2,-0.5,2]. Corrections [0,-1.5,+2].
    let y = [1., 2., -3.];
    let u = [3., 0., 1.];
    p.process(&mut out, &mut w, (&y, &u)).unwrap();
    assert_eq!(out, [1., 0.5, -1.]);
    for (bad, err) in [
        ([3., 0., f32::NAN], GemvError::NonFiniteInput),
        ([f32::MAX, -f32::MAX, 0.], GemvError::NonFiniteOutput),
    ] {
        assert_eq!(p.process(&mut out, &mut w, (&y, &bad)), Err(err));
        assert_eq!(out, [1., 0.5, -1.]);
    }
    assert!(
        p.with_calibration(&[1., 0.25, 0.5, 1., 2., 1., 2.])
            .is_err()
    );
    assert!(
        p.with_calibration(&[1., 0.25, 0.75, 1., 2., -1., 2.])
            .is_err()
    );
    assert!(NeighbourRegularizationPlan::new(&[1, 1], &[0, 0], &[1., 1., 0., 0.]).is_err());
    let new = p
        .with_calibration(&[1., 0.25, 0.75, 1., 8., 8., 8.])
        .unwrap();
    new.process(&mut out, &mut w, (&y, &u)).unwrap();
    assert_eq!(out, y);
}

#[test]
fn signed_modes_preserve_the_unmeasured_component() {
    // E*x = [2x₁+x₂, -x₁+3x₂], L*y = [y₁-y₃,y₂-y₃]. U lifts into the first two.
    let a = [
        2., -1., 1., 3., 1., 0., 0., 1., -1., -1., 1., 0., 0., 0., 1., 0.,
    ];
    let p = DifferentialPistonPlan::new(3, 2, 2, &a).unwrap();
    let mut w = p.workspace();
    let mut out = [0f32; 3];
    let y = [5., -7., 3.];
    p.process(&mut out, &mut w, (&y, &[2., -1.])).unwrap();
    assert_eq!(out, [6., -2., 3.]);
    for (bad, err) in [
        ([f32::MAX, f32::NAN], GemvError::NonFiniteInput),
        ([f32::MAX, 0.], GemvError::NonFiniteOutput),
    ] {
        assert_eq!(p.process(&mut out, &mut w, (&y, &bad)), Err(err));
        assert_eq!(out, [6., -2., 3.]);
    }
    assert!(p.with_calibration(&a[..14]).is_err());
    assert!(p.with_calibration(&[f32::INFINITY; 16]).is_err());
    assert!(DifferentialPistonPlan::new(usize::MAX, 2, 2, &a).is_err());
    let new = p.with_calibration(&[0.; 16]).unwrap();
    new.process(&mut out, &mut w, (&y, &[5., 10.])).unwrap();
    assert_eq!(out, y);
}
