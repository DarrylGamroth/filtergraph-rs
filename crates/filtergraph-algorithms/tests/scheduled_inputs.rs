//! Timed exposure admission, ordered retirement and controller policies.

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmInput, ArrivalStatus, DeadlineOutcome, DeadlinePolicy, MatchedInputs,
    ModalLqgDeadline, ModalLqgDeadlineError, ModalLqgF32, ModalLqgF32Configuration, ModalLqgInput,
    PortError, PreparedAlgorithm, SampleAcquisitionIdentity, SampleMetadata, ScheduleStatus,
    ScheduledExposure, ScheduledInputError, ScheduledInputs, ScheduledModalLqg,
    ScheduledModalLqgError, ScheduledOutcome,
};

fn identity(domain: u8, generation: u64, sequence: u64) -> SampleAcquisitionIdentity {
    SampleAcquisitionIdentity::new([domain; 16], generation, sequence).unwrap()
}

fn sample(id: SampleAcquisitionIdentity, publication: u64) -> SampleMetadata {
    SampleMetadata::new(publication, 0).with_acquisition_identity(Some(id))
}

fn f32_format() -> AlgorithmFormat {
    AlgorithmFormat::packed::<f32>(&[1], "test/residual-f32/1").unwrap()
}

#[test]
fn four_required_ports_stage_independent_physical_identities_in_logical_order() {
    let formats = [
        f32_format(),
        AlgorithmFormat::packed::<bool>(&[1], "test/validity/1").unwrap(),
        AlgorithmFormat::packed::<u16>(&[1], "test/count/1").unwrap(),
        AlgorithmFormat::packed::<f64>(&[1], "test/double/1").unwrap(),
    ];
    let mut owner = ScheduledInputs::new(formats.each_ref(), 2).unwrap();
    let first = ScheduledExposure::shared(identity(1, 0, 10), 10, 20);
    let second = ScheduledExposure {
        identity: identity(1, 0, 11),
        contributors: [
            identity(2, 1, 700),
            identity(3, 5, 4),
            identity(4, 0, 1),
            identity(5, 8, 3),
        ],
        close_ns: 12,
        deadline_ns: 30,
    };
    let third = ScheduledExposure::shared(identity(1, 0, 12), 21, 31);
    assert_eq!(owner.schedule(0, first).unwrap(), ScheduleStatus::Scheduled);
    assert_eq!(
        owner.schedule(1, second).unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(owner.schedule(2, third).unwrap(), ScheduleStatus::Full);
    assert_eq!(owner.next_poll_ns(), Some(20));

    let types = [
        AlgorithmInput::F32(&[7.]),
        AlgorithmInput::Bool8(&[true]),
        AlgorithmInput::U16(&[31]),
        AlgorithmInput::F64(&[4.25]),
    ];
    let reports = core::array::from_fn(|port| sample(second.contributors[port], 20 - port as u64));
    assert_eq!(
        owner
            .push(3, second.identity, 0, types[0], reports[1])
            .unwrap(),
        ArrivalStatus::WrongIdentity
    );
    assert_eq!(
        owner
            .push(
                3,
                second.identity,
                0,
                types[0],
                reports[0].with_corrupted(true)
            )
            .unwrap(),
        ArrivalStatus::Corrupted
    );
    assert!(matches!(
        owner.push(3, second.identity, 0, AlgorithmInput::F32(&[]), reports[0]),
        Err(ScheduledInputError::Port(PortError::Extent {
            expected: 1,
            actual: 0
        }))
    ));
    for port in [3, 1, 0, 2] {
        assert_eq!(
            owner
                .push(4, second.identity, port, types[port], reports[port])
                .unwrap(),
            ArrivalStatus::Accepted
        );
    }
    assert_eq!(
        owner
            .push(
                4,
                second.identity,
                0,
                AlgorithmInput::F32(&[99.]),
                reports[0]
            )
            .unwrap(),
        ArrivalStatus::Duplicate
    );
    assert!(owner.poll(15).unwrap().is_none());
    let expired = owner.poll(20).unwrap().unwrap();
    assert_eq!(expired.exposure, first);
    assert_eq!(expired.decision_ns, 20);
    assert_eq!(expired.missing_ports, [true; 4]);
    assert!(matches!(expired.outcome, ScheduledOutcome::Expired));
    assert_eq!(
        owner.schedule(20, third).unwrap(),
        ScheduleStatus::Scheduled
    );
    let measured = owner.poll(20).unwrap().unwrap();
    assert_eq!(measured.exposure, second);
    assert_eq!(measured.missing_ports, [false; 4]);
    let ScheduledOutcome::Measured(matched) = measured.outcome else {
        panic!("expected measurement");
    };
    assert_eq!(matched.metadata, reports.map(Some));
    let [
        AlgorithmInput::F32(residual),
        AlgorithmInput::Bool8(valid),
        AlgorithmInput::U16(count),
        AlgorithmInput::F64(factor),
    ] = matched.inputs
    else {
        panic!("expected four admitted payloads");
    };
    assert_eq!(
        (residual[0], valid[0], count[0], factor[0]),
        (7., true, 31, 4.25)
    );
    assert!(owner.poll(20).unwrap().is_none());
}

#[test]
fn a_single_port_waits_for_close_and_deadline_equality_wins() {
    let format = f32_format();
    assert!(matches!(
        ScheduledInputs::<0>::new([], 1),
        Err(ScheduledInputError::NoInputs)
    ));
    assert!(matches!(
        ScheduledInputs::new([&format], 0),
        Err(ScheduledInputError::ZeroDepth)
    ));
    assert!(matches!(
        ScheduledInputs::new([&format], usize::MAX),
        Err(ScheduledInputError::BufferCapacity)
    ));
    let mut owner = ScheduledInputs::new([&format], 1).unwrap();
    let id = identity(1, 0, 10);
    let value = AlgorithmInput::F32(&[2.]);
    assert_eq!(
        owner
            .schedule(0, ScheduledExposure::shared(id, 5, 9))
            .unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(
        owner.push(1, id, 0, value, sample(id, 1)).unwrap(),
        ArrivalStatus::Accepted
    );
    assert_eq!(owner.next_poll_ns(), Some(5));
    assert!(owner.poll(4).unwrap().is_none());
    assert!(matches!(
        owner.poll(5).unwrap().unwrap().outcome,
        ScheduledOutcome::Measured(_)
    ));
    assert_eq!(
        owner.push(5, id, 0, value, sample(id, 2)).unwrap(),
        ArrivalStatus::Late
    );
    let next = identity(1, 0, 11);
    assert_eq!(
        owner
            .schedule(5, ScheduledExposure::shared(next, 10, 12))
            .unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(
        owner.push(12, next, 0, value, sample(next, 3)).unwrap(),
        ArrivalStatus::Late
    );
    assert_eq!(owner.next_poll_ns(), Some(12));
    assert!(matches!(
        owner.poll(12).unwrap().unwrap().outcome,
        ScheduledOutcome::Expired
    ));
    assert!(owner.poll(12).unwrap().is_none());
    assert!(matches!(
        owner.poll(11),
        Err(ScheduledInputError::ClockRewind)
    ));
}

#[test]
fn only_a_valid_trusted_new_generation_cancels_existing_plans() {
    let format = f32_format();
    let mut owner = ScheduledInputs::new([&format], 1).unwrap();
    let current = identity(1, 2, 42);
    let restart = identity(1, 3, 0);
    let foreign = identity(2, 3, 0);
    let value = AlgorithmInput::F32(&[1.]);
    assert_eq!(
        owner
            .schedule(0, ScheduledExposure::shared(current, 5, 6))
            .unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(
        owner
            .push(1, restart, 0, value, sample(restart, 1))
            .unwrap(),
        ArrivalStatus::Unplanned
    );
    assert_eq!(
        owner
            .push(1, current, 0, value, sample(restart, 1))
            .unwrap(),
        ArrivalStatus::WrongIdentity
    );
    assert!(matches!(
        owner.schedule(1, ScheduledExposure::shared(restart, 5, 5)),
        Err(ScheduledInputError::InvalidTiming)
    ));
    assert_eq!(
        owner
            .schedule(1, ScheduledExposure::shared(foreign, 5, 6))
            .unwrap(),
        ScheduleStatus::DomainMismatch
    );
    assert_eq!(
        owner
            .schedule(3, ScheduledExposure::shared(restart, 1, 2))
            .unwrap(),
        ScheduleStatus::Expired
    );
    assert_eq!(owner.next_poll_ns(), Some(6));
    assert_eq!(
        owner
            .schedule(3, ScheduledExposure::shared(restart, 9, 12))
            .unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(
        owner
            .push(3, current, 0, value, sample(current, 0))
            .unwrap(),
        ArrivalStatus::Late
    );
    assert!(owner.poll(6).unwrap().is_none());
    let decision = owner.poll(12).unwrap().unwrap();
    assert_eq!(decision.exposure.identity, restart);
    assert!(decision.reset_required);
    assert!(owner.poll(12).unwrap().is_none());
    owner.reset();
    assert_eq!(
        owner
            .schedule(12, ScheduledExposure::shared(restart, 13, 14))
            .unwrap(),
        ScheduleStatus::Stale
    );
    assert!(matches!(
        owner.poll(11),
        Err(ScheduledInputError::ClockRewind)
    ));
}

fn controller(policy: DeadlinePolicy) -> ScheduledModalLqg {
    ScheduledModalLqg::new(calibrated_controller(), 2, policy).unwrap()
}

fn calibrated_controller() -> PreparedAlgorithm<ModalLqgF32> {
    ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 1,
        initial_coefficients: Some(vec![0.5, 0., 0., 0., 0., 0., 1., 0., 1., 0., 1.]),
    })
    .unwrap()
}

fn stage_controller(
    controller: &mut ScheduledModalLqg,
    now_ns: u64,
    plan: ScheduledExposure<3>,
    residual: f32,
    applied: f32,
) {
    for (port, values) in [
        AlgorithmInput::F32(&[residual]),
        AlgorithmInput::F32(&[applied]),
        AlgorithmInput::Bool8(&[true]),
    ]
    .into_iter()
    .enumerate()
    {
        let report = sample(plan.contributors[port], 1000 + plan.identity.sequence())
            .with_timestamp_nanoseconds(Some(303));
        assert_eq!(
            controller
                .push(now_ns, plan.identity, port, values, report)
                .unwrap(),
            ArrivalStatus::Accepted
        );
    }
}

#[test]
fn modal_lqg_holds_or_predicts_exactly_once_and_reacquires_using_existing_path() {
    for policy in [DeadlinePolicy::default(), DeadlinePolicy::PredictOnly] {
        let mut controller = controller(policy);
        let predict = policy == DeadlinePolicy::PredictOnly;
        let mut command = [91.];
        let [first, silent, delayed, recovered] = [1, 2, 3, 4].map(|sequence| {
            ScheduledExposure::shared(identity(1, 0, sequence), sequence * 10 - 2, sequence * 10)
        });
        let first = ScheduledExposure {
            contributors: [identity(2, 8, 90), identity(3, 2, 700), identity(4, 0, 5)],
            ..first
        };
        assert_eq!(
            controller.schedule(0, first).unwrap(),
            ScheduleStatus::Scheduled
        );
        assert_eq!(
            controller.schedule(0, silent).unwrap(),
            ScheduleStatus::Scheduled
        );
        stage_controller(&mut controller, 7, first, 10., 2.);
        let measurement = controller.poll(8, &mut command).unwrap().unwrap();
        assert_eq!(measurement.outcome, DeadlineOutcome::Measured);
        assert_eq!(
            measurement.metadata.unwrap().acquisition_identity(),
            Some(first.identity)
        );
        assert_eq!(measurement.metadata.unwrap().sequence(), 1001);
        assert_eq!(command, [8.]);

        assert_eq!(
            controller.schedule(9, delayed).unwrap(),
            ScheduleStatus::Scheduled
        );
        assert!(controller.poll(19, &mut command).unwrap().is_none());
        let decision = controller.poll(20, &mut command).unwrap().unwrap();
        assert_eq!(decision.exposure, silent);
        assert_eq!(decision.missing_ports, [true; 3]);
        assert_eq!(
            decision.outcome,
            if predict {
                DeadlineOutcome::Predicted
            } else {
                DeadlineOutcome::Held
            }
        );
        assert_eq!(
            decision
                .metadata
                .and_then(SampleMetadata::acquisition_identity),
            predict.then_some(silent.identity)
        );
        assert_eq!(command, if predict { [4.] } else { [8.] });
        assert!(controller.poll(20, &mut command).unwrap().is_none());

        stage_controller(&mut controller, 25, delayed, 99., 0.);
        assert!(matches!(
            controller.poll(29, &mut []),
            Err(ScheduledModalLqgError::Input(ScheduledInputError::Port(_)))
        ));
        assert!(matches!(
            controller.poll(28, &mut command),
            Err(ScheduledModalLqgError::Input(
                ScheduledInputError::ClockRewind
            ))
        ));
        let decision = controller.poll(31, &mut command).unwrap().unwrap();
        assert_eq!(decision.missing_ports, [false; 3]);
        assert_eq!(
            decision.outcome,
            if predict {
                DeadlineOutcome::Predicted
            } else {
                DeadlineOutcome::Held
            }
        );
        assert_eq!(command, if predict { [2.] } else { [8.] });

        assert_eq!(
            controller.schedule(32, recovered).unwrap(),
            ScheduleStatus::Scheduled
        );
        stage_controller(&mut controller, 37, recovered, 25., 3.);
        assert_eq!(
            controller.poll(38, &mut command).unwrap().unwrap().outcome,
            DeadlineOutcome::Measured
        );
        assert_eq!(command, if predict { [22.] } else { [26.] });
    }
}

#[test]
fn modal_lqg_predicts_only_for_the_restarted_schedule() {
    let mut controller = controller(DeadlinePolicy::PredictOnly);
    let mut command = [10.];
    let old = ScheduledExposure::shared(identity(1, 0, 8), 2, 5);
    let canceled = ScheduledExposure::shared(identity(1, 0, 9), 6, 9);
    let restarted = ScheduledExposure::shared(identity(1, 1, 0), 12, 14);
    assert_eq!(
        controller.schedule(0, old).unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(
        controller.schedule(0, canceled).unwrap(),
        ScheduleStatus::Scheduled
    );
    stage_controller(&mut controller, 1, old, 10., 2.);
    controller.poll(2, &mut command).unwrap().unwrap();
    assert_eq!(command, [8.]);
    assert_eq!(
        controller.schedule(3, restarted).unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(controller.controller().workspace().state(), &[0.; 2]);
    assert!(controller.poll(9, &mut command).unwrap().is_none());
    assert_eq!(command, [8.]);
    let prediction = controller.poll(14, &mut command).unwrap().unwrap();
    assert_eq!(prediction.outcome, DeadlineOutcome::Predicted);
    assert_eq!(prediction.exposure.identity, restarted.identity);
    assert_eq!(
        prediction.metadata.unwrap().acquisition_identity(),
        Some(restarted.identity)
    );
    assert!(prediction.metadata.unwrap().is_discontinuous());
    assert_eq!(command, [0.]);
    assert!(controller.poll(14, &mut command).unwrap().is_none());
}

#[test]
fn shorter_deadline_behind_the_head_retires_in_order_with_its_own_model_step() {
    let mut controller = controller(DeadlinePolicy::PredictOnly);
    let mut command = [0.];
    let seed = ScheduledExposure::shared(identity(1, 0, 1), 2, 5);
    let head = ScheduledExposure::shared(identity(1, 0, 2), 10, 20);
    let shorter = ScheduledExposure::shared(identity(1, 0, 3), 11, 15);
    assert_eq!(
        controller.schedule(0, seed).unwrap(),
        ScheduleStatus::Scheduled
    );
    stage_controller(&mut controller, 1, seed, 10., 2.);
    controller.poll(2, &mut command).unwrap().unwrap();
    assert_eq!(command, [8.]);

    assert_eq!(
        controller.schedule(3, head).unwrap(),
        ScheduleStatus::Scheduled
    );
    assert_eq!(
        controller.schedule(3, shorter).unwrap(),
        ScheduleStatus::Scheduled
    );
    stage_controller(&mut controller, 12, shorter, 99., 0.);
    assert!(controller.poll(15, &mut command).unwrap().is_none());
    assert_eq!(controller.next_poll_ns(), Some(20));
    assert_eq!(command, [8.]);
    assert_eq!(
        controller
            .push(
                15,
                shorter.identity,
                0,
                AlgorithmInput::F32(&[1.]),
                sample(shorter.identity, 5)
            )
            .unwrap(),
        ArrivalStatus::Late
    );

    for (plan, missing_ports, expected) in [(head, [true; 3], 4.), (shorter, [false; 3], 2.)] {
        let decision = controller.poll(21, &mut command).unwrap().unwrap();
        assert_eq!(decision.outcome, DeadlineOutcome::Predicted);
        assert_eq!(decision.exposure, plan);
        assert_eq!(decision.missing_ports, missing_ports);
        assert_eq!(
            decision.metadata.unwrap().acquisition_identity(),
            Some(plan.identity)
        );
        assert_eq!(command, [expected]);
    }
    assert!(controller.poll(21, &mut command).unwrap().is_none());
}

#[test]
fn four_independent_sensors_use_one_lqg_for_measurement_and_deadline_actions() {
    for policy in [DeadlinePolicy::HoldLast, DeadlinePolicy::PredictOnly] {
        let predict = policy == DeadlinePolicy::PredictOnly;
        let format = f32_format();
        let mut owner = ScheduledInputs::new([&format; 4], 2).unwrap();
        let prepared = ModalLqgF32::prepare(ModalLqgF32Configuration {
            mode_count: 1,
            initial_coefficients: Some(vec![0.5, 0., 0., 0., 1., 0., 0.5, 0., -1., 0., 1.]),
        })
        .unwrap();
        let mut controller = ModalLqgDeadline::new(prepared, policy).unwrap();
        let mut residual = [0.];
        let mut command = [0.];
        let mut reductions = 0;
        let mut previous = None;
        for sequence in 1..=4 {
            let start = sequence * 10;
            let plan = ScheduledExposure {
                identity: identity(1, 0, sequence),
                contributors: core::array::from_fn(|port| {
                    let domain = port as u8 + 2;
                    if port == 2 && sequence >= 3 {
                        identity(domain, 9, sequence - 3)
                    } else {
                        identity(domain, port as u64, sequence + 50)
                    }
                }),
                close_ns: start + 1,
                deadline_ns: start + 3,
            };
            assert_eq!(
                owner.schedule(start, plan).unwrap(),
                ScheduleStatus::Scheduled
            );
            if sequence == 3 {
                let old = previous.unwrap();
                assert_eq!(
                    owner
                        .push(
                            start,
                            plan.identity,
                            2,
                            AlgorithmInput::F32(&[99.]),
                            sample(old, 99)
                        )
                        .unwrap(),
                    ArrivalStatus::WrongIdentity
                );
            }
            previous = Some(plan.contributors[2]);

            for port in 0..if sequence == 2 { 3 } else { 4 } {
                let report = sample(plan.contributors[port], sequence);
                let values = [port as f32 + 1.];
                assert_eq!(
                    owner
                        .push(
                            start + 1,
                            plan.identity,
                            port,
                            AlgorithmInput::F32(&values),
                            report
                        )
                        .unwrap(),
                    ArrivalStatus::Accepted
                );
            }
            let now = if sequence == 2 {
                plan.deadline_ns
            } else {
                plan.close_ns
            };
            let decision = owner.poll(now).unwrap().unwrap();
            let residual = &mut residual;
            let reductions = &mut reductions;
            let decision = controller
                .process(decision, &mut command, move |matched| {
                    *reductions += 1;
                    residual[0] = matched
                        .inputs
                        .iter()
                        .map(|sensor| {
                            let AlgorithmInput::F32(values) = sensor else {
                                unreachable!("four scalar F32 sensors");
                            };
                            values[0]
                        })
                        .sum();
                    (
                        ModalLqgInput {
                            residual,
                            applied_command: &[0.],
                            measurement_valid: sequence != 4,
                        },
                        [None; 3],
                    )
                })
                .unwrap();

            let (outcome, expected_command) = match sequence {
                1 => (DeadlineOutcome::Measured, -5.),
                2 if !predict => (DeadlineOutcome::Held, -5.),
                2 => (DeadlineOutcome::Predicted, -2.5),
                3 if !predict => (DeadlineOutcome::Measured, -6.25),
                3 => (DeadlineOutcome::Measured, -5.),
                4 if !predict => (DeadlineOutcome::Predicted, -3.125),
                4 => (DeadlineOutcome::Predicted, -2.5),
                _ => unreachable!(),
            };
            assert_eq!(decision.outcome, outcome);
            assert_eq!(command, [expected_command]);
            assert_eq!(decision.missing_ports, [false, false, false, sequence == 2]);
            assert_eq!(
                decision
                    .metadata
                    .and_then(SampleMetadata::acquisition_identity),
                (outcome != DeadlineOutcome::Held).then_some(plan.identity)
            );
        }
        assert_eq!(reductions, 3);
    }
}

fn book_scalar(
    owner: &mut ScheduledInputs<1>,
    id: SampleAcquisitionIdentity,
    now: u64,
    values: Option<&[f32]>,
) {
    let plan = ScheduledExposure::shared(id, now, now + 2);
    assert_eq!(
        owner.schedule(now, plan).unwrap(),
        ScheduleStatus::Scheduled
    );
    if let Some(values) = values {
        assert_eq!(
            owner
                .push(
                    now,
                    id,
                    0,
                    AlgorithmInput::F32(values),
                    sample(id, id.sequence())
                )
                .unwrap(),
            ArrivalStatus::Accepted
        );
    }
}

fn bind_scalar(matched: MatchedInputs<'_, 1>) -> (ModalLqgInput<'_>, [Option<SampleMetadata>; 3]) {
    let [AlgorithmInput::F32(residual)] = matched.inputs else {
        unreachable!("scalar F32 inputs");
    };
    (
        ModalLqgInput {
            residual,
            applied_command: &[2.],
            measurement_valid: true,
        },
        [matched.metadata[0], None, None],
    )
}

#[test]
fn generic_lqg_resets_on_a_held_or_malformed_first_decision_of_a_new_generation() {
    let format = f32_format();
    for held in [true, false] {
        let mut owner = ScheduledInputs::new([&format], 1).unwrap();
        let mut controller =
            ModalLqgDeadline::new(calibrated_controller(), DeadlinePolicy::HoldLast).unwrap();
        let mut command = [0.];
        book_scalar(&mut owner, identity(1, 0, 10), 0, Some(&[10.]));
        controller
            .process(owner.poll(0).unwrap().unwrap(), &mut command, bind_scalar)
            .unwrap();
        assert_eq!(command, [8.]);

        let restarted = identity(1, 1, 0);
        if held {
            book_scalar(&mut owner, restarted, 4, None);
            let held = controller
                .process(owner.poll(6).unwrap().unwrap(), &mut command, |_| {
                    unreachable!("expired binding")
                })
                .unwrap();
            assert_eq!(held.outcome, DeadlineOutcome::Held);
            assert_eq!(held.metadata, None);
        } else {
            book_scalar(&mut owner, restarted, 4, Some(&[10.]));
            assert!(matches!(
                controller.process(owner.poll(4).unwrap().unwrap(), &mut [], bind_scalar),
                Err(ScheduledModalLqgError::Input(ScheduledInputError::Port(_)))
            ));
        }
        assert_eq!(controller.controller().workspace().state(), &[0.; 2]);
        assert_eq!(command, [8.]);

        book_scalar(&mut owner, identity(1, 1, 1), 7, Some(&[10.]));
        let resumed = controller
            .process(owner.poll(7).unwrap().unwrap(), &mut command, bind_scalar)
            .unwrap();
        assert_eq!(command, [8.]);
        assert!(resumed.metadata.unwrap().is_discontinuous());
    }
}

#[test]
fn calibrated_reduction_failure_consumes_the_decision_without_a_controller_step() {
    let format = f32_format();
    let mut owner = ScheduledInputs::new([&format], 1).unwrap();
    let mut controller =
        ModalLqgDeadline::new(calibrated_controller(), DeadlinePolicy::PredictOnly).unwrap();
    let mut command = [0.];
    book_scalar(&mut owner, identity(1, 0, 10), 0, Some(&[10.]));
    controller
        .process(owner.poll(0).unwrap().unwrap(), &mut command, bind_scalar)
        .unwrap();
    let rejected = identity(1, 0, 11);
    book_scalar(&mut owner, rejected, 3, Some(&[99.]));
    let refusal = controller.try_process(owner.poll(3).unwrap().unwrap(), &mut command, |_| {
        Err("calibration rejected this input")
    });
    assert!(
        matches!(refusal, Err(ModalLqgDeadlineError::Reduction { identity, error: "calibration rejected this input" }) if identity == rejected)
    );
    assert_eq!(command, [8.]);
    assert_eq!(controller.controller().workspace().state(), &[8., 0.]);
    assert!(owner.poll(5).unwrap().is_none());
    book_scalar(&mut owner, identity(1, 0, 12), 6, Some(&[10.]));
    controller
        .process(owner.poll(6).unwrap().unwrap(), &mut command, bind_scalar)
        .unwrap();
    assert_eq!(command, [12.]);
}
