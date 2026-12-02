//! Zero-allocation prepared processing for current JFG catalog additions.

#[path = "support/allocation.rs"]
mod allocation;

use allocation::allocations;
use filtergraph_algorithms::*;

#[test]
fn allocation_measurement_counts_only_the_calling_thread() {
    use std::hint::black_box;
    use std::sync::Barrier;
    use std::thread;

    let ready = Barrier::new(2);
    let finished = Barrier::new(2);
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            ready.wait();
            drop(black_box(Box::new(17_u64)));
            finished.wait();
        });
        let count = allocations(|| {
            ready.wait();
            finished.wait();
        });
        worker.join().unwrap();
        assert_eq!(count, 0);
    });

    let mut value = None;
    let count = allocations(|| {
        value = Some(black_box(Box::new(17_u64)));
    });
    assert_eq!(value.as_deref(), Some(&17));
    assert_eq!(count, 1);
}

#[test]
fn current_catalog_process_reject_hold_commit_discard_allocate_nothing() {
    let mut exposure = ExposureMeanF32::prepare(ExposureMeanF32Configuration {
        extent: 48,
        fast_period_ns: 4,
        slow_period_ns: 10,
        exposure_ns: 10,
        exposure_offset_ns: 0,
        schema: "pipewireao/controller-residual-error-f32/1".into(),
    })
    .unwrap();
    let mut mean = [71.0; 48];
    assert_eq!(
        allocations(|| {
            for _ in 0..100 {
                for tick in 0..5 {
                    let metadata = [Some(SampleMetadata::new(tick, 0))];
                    assert_eq!(
                        ExposureMeanF32::process_with_metadata(
                            &mut exposure,
                            &metadata,
                            &[tick as f32; 48],
                            &mut mean,
                        )
                        .unwrap()
                        .is_complete(),
                        tick == 2 || tick == 4,
                    );
                }
                exposure.reset();
            }
        }),
        0,
    );
    let p = PhysicalOffsetReferencePlan::new(3, 2, 2, -1.0)
        .unwrap()
        .with_physical_to_modes(&[1.0, 2.0, -0.5, 3.0])
        .unwrap()
        .with_modes_to_reference(&[1.0, -2.0, 0.5, 1.0, -3.0, 0.25])
        .unwrap()
        .with_offset(&[0.25, -0.5])
        .unwrap();
    let mut w = p.workspace();
    let (mut y, mut offset) = ([0.0; 3], [0.0; 2]);
    p.process((&mut y, &mut offset), &mut w, &[1.0, -2.0, 0.125])
        .unwrap();
    assert_eq!(
        allocations(|| {
            for _ in 0..100 {
                p.process((&mut y, &mut offset), &mut w, &[1.0, -2.0, 0.125])
                    .unwrap();
                assert!(
                    p.process((&mut y, &mut offset), &mut w, &[f32::NAN; 3])
                        .is_err()
                );
                w.reset();
            }
        }),
        0
    );
    let mut p = PixelValidityF32::prepare(PixelValidityF32Configuration {
        extent: 3,
        input_schema: "test.pixels/1".into(),
    })
    .unwrap();
    let mut validity = [false; 3];
    PixelValidityF32::process(&mut p, &[0.0, f32::NAN, f32::INFINITY], &mut validity).unwrap();
    assert_eq!(
        allocations(|| {
            for _ in 0..100 {
                PixelValidityF32::process(&mut p, &[0.0, f32::NAN, f32::INFINITY], &mut validity)
                    .unwrap();
            }
        }),
        0
    );
    let mut lqg = ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 17,
        initial_coefficients: None,
    })
    .unwrap();
    let (residual, applied, mut command) = ([1.0; 17], [0.5; 17], [0.0; 17]);
    ModalLqgF32::process(&mut lqg, &residual, &applied, &[true], &mut command).unwrap();
    assert_eq!(
        allocations(|| {
            for _ in 0..100 {
                ModalLqgF32::process(&mut lqg, &residual, &applied, &[true], &mut command).unwrap();
                ModalLqgF32::process(&mut lqg, &residual, &applied, &[false], &mut command)
                    .unwrap();
                assert!(
                    ModalLqgF32::process(
                        &mut lqg,
                        &[f32::NAN; 17],
                        &applied,
                        &[true],
                        &mut command,
                    )
                    .is_err()
                );
                ModalLqgF32::process(&mut lqg, &residual, &applied, &[true], &mut command).unwrap();
                ModalLqgF32::reset(&mut lqg);
            }
        }),
        0
    );
    for mode in ["finite", "sliding", "exponential"] {
        let p = ArrayStatisticsPlan::new(vec![2, 2], mode, 3, 2.5, 0.2, 268435456).unwrap();
        let mut w = p.workspace();
        let (mut mean, mut variance, mut stddev) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        let (mut count, mut complete, mut valid) = ([0], [false], [false]);
        p.process(
            (
                &mut mean,
                &mut variance,
                &mut stddev,
                &mut count,
                &mut complete,
                &mut valid,
            ),
            &mut w,
            &[1.0; 4],
        )
        .unwrap();
        assert_eq!(
            allocations(|| {
                for _ in 0..100 {
                    w.reset();
                    p.stage(
                        (
                            &mut mean,
                            &mut variance,
                            &mut stddev,
                            &mut count,
                            &mut complete,
                            &mut valid,
                        ),
                        &mut w,
                        &[2.0; 4],
                    )
                    .unwrap();
                    w.discard();
                    w.commit();
                    p.stage(
                        (
                            &mut mean,
                            &mut variance,
                            &mut stddev,
                            &mut count,
                            &mut complete,
                            &mut valid,
                        ),
                        &mut w,
                        &[3.0; 4],
                    )
                    .unwrap();
                    w.commit();
                    assert!(
                        p.process(
                            (
                                &mut mean,
                                &mut variance,
                                &mut stddev,
                                &mut count,
                                &mut complete,
                                &mut valid
                            ),
                            &mut w,
                            &[f32::NAN; 4]
                        )
                        .is_err()
                    );
                    assert!(
                        p.process(
                            (
                                &mut mean,
                                &mut variance,
                                &mut stddev,
                                &mut count,
                                &mut complete,
                                &mut valid
                            ),
                            &mut w,
                            &[f32::MAX; 4]
                        )
                        .is_err()
                    );
                    for sample in [1.0, 4.0, 7.0, 9.0] {
                        p.process(
                            (
                                &mut mean,
                                &mut variance,
                                &mut stddev,
                                &mut count,
                                &mut complete,
                                &mut valid,
                            ),
                            &mut w,
                            &[sample; 4],
                        )
                        .unwrap();
                    }
                }
            }),
            0
        );
    }
    let mut p = ValidityGatedClosedLoopIntegratorF32::prepare(
        ValidityGatedClosedLoopIntegratorF32Configuration {
            state_length: 2,
            validity_length: 2,
            validity_schema: "test.validity/1".into(),
        },
    )
    .unwrap();
    let (mut correction, mut state) = ([0.0; 2], [0.0; 2]);
    ValidityGatedClosedLoopIntegratorF32::process(
        &mut p,
        &[1.0; 2],
        &[0.0; 2],
        &[true; 2],
        &mut correction,
        &mut state,
    )
    .unwrap();
    assert_eq!(
        allocations(|| {
            for _ in 0..100 {
                ValidityGatedClosedLoopIntegratorF32::process(
                    &mut p,
                    &[1.0; 2],
                    &[0.0; 2],
                    &[true; 2],
                    &mut correction,
                    &mut state,
                )
                .unwrap();
                ValidityGatedClosedLoopIntegratorF32::process(
                    &mut p,
                    &[f32::NAN; 2],
                    &[f32::NAN; 2],
                    &[false, true],
                    &mut correction,
                    &mut state,
                )
                .unwrap();
                assert!(
                    ValidityGatedClosedLoopIntegratorF32::process(
                        &mut p,
                        &[f32::NAN; 2],
                        &[0.0; 2],
                        &[true; 2],
                        &mut correction,
                        &mut state
                    )
                    .is_err()
                );
                p.reset();
            }
        }),
        0
    );
}
