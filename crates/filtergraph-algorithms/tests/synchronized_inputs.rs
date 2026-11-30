//! Portable exposure-number matching and controller integration.

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmInput, AlgorithmOutput, ExposureMeanF32,
    ExposureMeanF32Configuration, ModalLqgF32, ModalLqgF32Configuration, PortError,
    PreparedAlgorithm, SampleAcquisitionIdentity, SampleMetadata, SynchronizedInputCounters,
    SynchronizedInputMatch, SynchronizedInputs, SynchronizedInputsError,
};

const RESIDUAL: usize = 0;
const APPLIED: usize = 1;
const VALID: usize = 2;

fn controller() -> (PreparedAlgorithm<ModalLqgF32>, SynchronizedInputs<3>) {
    let law = ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 1,
        initial_coefficients: Some(vec![0.5, 0., 0., 0., 1., 0., 0.5, 0., -1., 0., 1.]),
    })
    .unwrap();
    let formats = law.formats();
    let synchronized =
        SynchronizedInputs::new([&formats[RESIDUAL], &formats[APPLIED], &formats[VALID]]).unwrap();
    (law, synchronized)
}

fn arrive(
    law: &mut PreparedAlgorithm<ModalLqgF32>,
    synchronized: &mut SynchronizedInputs<3>,
    command: &mut [f32],
    port: usize,
    input: AlgorithmInput<'_>,
    metadata: SampleMetadata,
) -> bool {
    let Some(matched) = synchronized.push(port, input, metadata).unwrap() else {
        return false;
    };
    law.process_with_metadata(
        &matched.inputs,
        &matched.metadata,
        &mut [AlgorithmOutput::F32(Some(command))],
    )
    .unwrap();
    true
}

#[test]
fn delayed_sensor_and_exposure_mean_match_julia_multirate_fixture() {
    let (mut law, mut synchronized) = controller();
    let mut exposure = ExposureMeanF32::prepare(ExposureMeanF32Configuration {
        extent: 1,
        fast_period_ns: 400_000,
        slow_period_ns: 1_000_000,
        exposure_ns: 800_000,
        exposure_offset_ns: 100_000,
        schema: law.formats()[APPLIED].schema().into(),
    })
    .unwrap();
    assert_eq!(exposure.formats()[0].rate_ratio(), (5, 2));
    assert_eq!(exposure.formats()[1], law.formats()[APPLIED]);

    let mut mean = [-99.0];
    let mut command = [0.0];
    let sensor = |law: &mut PreparedAlgorithm<ModalLqgF32>,
                  synchronized: &mut SynchronizedInputs<3>,
                  command: &mut [f32],
                  sequence: u64,
                  residual: f32,
                  valid: bool| {
        let metadata = SampleMetadata::new(sequence, 0)
            .with_timestamp_nanoseconds(Some((sequence as i64 + 1) * 1_000_000));
        assert!(!arrive(
            law,
            synchronized,
            command,
            VALID,
            AlgorithmInput::Bool8(&[valid]),
            metadata
        ));
        arrive(
            law,
            synchronized,
            command,
            RESIDUAL,
            AlgorithmInput::F32(&[residual]),
            metadata,
        )
    };
    assert!(!sensor(
        &mut law,
        &mut synchronized,
        &mut command,
        0,
        7.0,
        true
    ));

    let expected_means = [3.0, 13.0, 23.0, 33.0];
    let expected_commands = [-2.0, -3.5, -1.75, -1.0];
    let residuals = [7.0, 19.0, f32::NAN, 35.0];
    let mut published = 0;
    for tick in 0..10 {
        let previous_mean = mean;
        let previous_command = command;
        let result = ExposureMeanF32::process_with_metadata(
            &mut exposure,
            &[Some(SampleMetadata::new(tick, 0))],
            &[4.0 * tick as f32],
            &mut mean,
        )
        .unwrap();
        if let Some(metadata) = result.metadata() {
            assert_eq!(tick, [2, 4, 7, 9][published]);
            assert_eq!(metadata.sequence(), published as u64);
            assert_eq!(mean, [expected_means[published]]);
            let completed = arrive(
                &mut law,
                &mut synchronized,
                &mut command,
                APPLIED,
                AlgorithmInput::F32(&mean),
                metadata,
            );
            if published == 0 {
                assert!(completed);
                assert!(!sensor(
                    &mut law,
                    &mut synchronized,
                    &mut command,
                    0,
                    1000.0,
                    true
                ));
            } else {
                assert!(!completed);
                assert_eq!(command, previous_command);
                assert!(sensor(
                    &mut law,
                    &mut synchronized,
                    &mut command,
                    published as u64,
                    residuals[published],
                    published != 2,
                ));
            }
            assert_eq!(command, [expected_commands[published]]);
            published += 1;
        } else {
            assert_eq!(mean, previous_mean);
            assert_eq!(command, previous_command);
        }
    }
    assert_eq!(published, 4);
}

#[test]
fn missing_residual_or_applied_command_does_not_advance_controller() {
    let (mut law, mut synchronized) = controller();
    let mut command = [0.0];
    let mut send = |synchronized: &mut SynchronizedInputs<3>, sequence: u64, port, input| {
        let before = command;
        let completed = arrive(
            &mut law,
            synchronized,
            &mut command,
            port,
            input,
            SampleMetadata::new(sequence, 0),
        );
        if !completed {
            assert_eq!(command, before);
        }
        completed
    };

    assert!(!send(
        &mut synchronized,
        0,
        RESIDUAL,
        AlgorithmInput::F32(&[7.])
    ));
    assert!(!send(
        &mut synchronized,
        0,
        APPLIED,
        AlgorithmInput::F32(&[3.])
    ));
    assert!(send(
        &mut synchronized,
        0,
        VALID,
        AlgorithmInput::Bool8(&[true])
    ));

    // A newer exposure retires the old incomplete window. A late applied
    // command cannot fill the newer window's missing residual.
    assert!(!send(
        &mut synchronized,
        1,
        RESIDUAL,
        AlgorithmInput::F32(&[100.])
    ));
    assert!(!send(
        &mut synchronized,
        1,
        VALID,
        AlgorithmInput::Bool8(&[false])
    ));
    assert!(!send(
        &mut synchronized,
        2,
        APPLIED,
        AlgorithmInput::F32(&[13.])
    ));
    assert!(!send(
        &mut synchronized,
        1,
        APPLIED,
        AlgorithmInput::F32(&[100.])
    ));
    assert!(!send(
        &mut synchronized,
        2,
        VALID,
        AlgorithmInput::Bool8(&[false])
    ));

    assert!(synchronized.expire());
    assert!(!synchronized.expire());
    assert!(!send(
        &mut synchronized,
        2,
        RESIDUAL,
        AlgorithmInput::F32(&[100.])
    ));
    assert!(!send(
        &mut synchronized,
        3,
        RESIDUAL,
        AlgorithmInput::F32(&[19.])
    ));
    assert!(!send(
        &mut synchronized,
        3,
        VALID,
        AlgorithmInput::Bool8(&[true])
    ));
    assert!(send(
        &mut synchronized,
        3,
        APPLIED,
        AlgorithmInput::F32(&[13.])
    ));
    assert_eq!(command, [-3.5]);
}

fn vector_format() -> AlgorithmFormat {
    AlgorithmFormat::packed::<f32>(&[1], "test/vector-f32/1").unwrap()
}

fn vector_matcher() -> SynchronizedInputs<2> {
    let format = vector_format();
    SynchronizedInputs::new([&format, &format]).unwrap()
}

#[track_caller]
fn stage(
    synchronized: &mut SynchronizedInputs<2>,
    port: usize,
    value: f32,
    metadata: SampleMetadata,
) {
    let matched = synchronized
        .push(port, AlgorithmInput::F32(&[value]), metadata)
        .unwrap();
    assert!(matched.is_none());
}

#[test]
fn preparation_requires_at_least_two_participants_with_equal_rates() {
    let slow = vector_format();
    let fast = vector_format().with_rate_ratio(5, 2).unwrap();
    assert_eq!(
        SynchronizedInputs::new([]).unwrap_err(),
        SynchronizedInputsError::TooFewInputs,
    );
    assert_eq!(
        SynchronizedInputs::new([&slow]).unwrap_err(),
        SynchronizedInputsError::TooFewInputs,
    );
    assert_eq!(
        SynchronizedInputs::new([&slow, &fast]).unwrap_err(),
        SynchronizedInputsError::RateMismatch,
    );
}

#[test]
fn copies_payloads_and_matches_sequence_independently_of_other_metadata() {
    let mut synchronized = vector_matcher();
    let first = SampleMetadata::new(10, 4)
        .with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([1; 16], 2, 99).unwrap(),
        ))
        .with_timestamp_nanoseconds(Some(100));
    let second = SampleMetadata::new(10, 0)
        .with_acquisition_identity(Some(SampleAcquisitionIdentity::new([2; 16], 1, 5).unwrap()))
        .with_terminal(true);
    let mut value = [20.0];
    assert!(
        synchronized
            .push(1, AlgorithmInput::F32(&value), second)
            .unwrap()
            .is_none()
    );
    value[0] = 99.0;
    stage(&mut synchronized, 1, value[0], first.with_corrupted(true));
    assert_eq!(synchronized.pending_metadata(), [None, Some(second)]);
    let matched = synchronized
        .push(0, AlgorithmInput::F32(&[10.0]), first)
        .unwrap()
        .unwrap();
    let [AlgorithmInput::F32(left), AlgorithmInput::F32(right)] = matched.inputs else {
        panic!("expected two Float32 inputs");
    };
    assert_eq!(left, &[10.0]);
    assert_eq!(right, &[20.0]);
    assert_eq!(matched.metadata, [Some(first), Some(second)]);
    assert_eq!(synchronized.pending_metadata(), [None; 2]);

    stage(&mut synchronized, 0, value[0], first);
    stage(&mut synchronized, 1, value[0], first);
    assert!(!synchronized.expire());
}

#[test]
fn invalid_type_and_extent_leave_open_window_available_for_retry() {
    let mut synchronized = vector_matcher();
    let sample = SampleMetadata::new(10, 0);
    stage(&mut synchronized, 0, 10.0, sample);

    // An invalid newer or explicitly discontinuous arrival must not expire
    // the pending exposure or alter its metadata.
    let newer = SampleMetadata::new(11, 0).with_discontinuity(true);
    assert!(matches!(
        synchronized.push(1, AlgorithmInput::F64(&[20.]), newer),
        Err(PortError::ElementType)
    ));
    assert!(matches!(
        synchronized.push(1, AlgorithmInput::F32(&[20., 21.]), sample),
        Err(PortError::Extent {
            expected: 1,
            actual: 2
        })
    ));
    assert!(matches!(
        synchronized.push(2, AlgorithmInput::F32(&[20.]), newer),
        Err(PortError::Extra)
    ));
    let matched = synchronized
        .push(1, AlgorithmInput::F32(&[20.]), sample)
        .unwrap()
        .unwrap();
    let [AlgorithmInput::F32(left), AlgorithmInput::F32(right)] = matched.inputs else {
        panic!("expected two Float32 inputs");
    };
    assert_eq!(left, &[10.]);
    assert_eq!(right, &[20.]);
    assert_eq!(matched.metadata, [Some(sample); 2]);
}

#[test]
fn replay_of_completed_sequence_requires_explicit_reset() {
    let mut synchronized = vector_matcher();
    let input = AlgorithmInput::F32(&[1.0]);
    let old = SampleMetadata::new(10, 0);
    stage(&mut synchronized, 0, 1.0, old);
    assert!(synchronized.push(1, input, old).unwrap().is_some());

    let replay = old.with_discontinuity(true);
    stage(&mut synchronized, 0, 1.0, replay);
    stage(&mut synchronized, 1, 1.0, replay);
    assert_eq!(synchronized.pending_metadata(), [None; 2]);

    stage(&mut synchronized, 0, 1.0, SampleMetadata::new(11, 0));
    synchronized.reset();
    assert_eq!(synchronized.pending_metadata(), [None; 2]);
    assert!(!synchronized.expire());
    stage(&mut synchronized, 1, 1.0, old);
    let matched = synchronized.push(0, input, old).unwrap().unwrap();
    assert_eq!(matched.metadata, [Some(old); 2]);
}

#[test]
fn flagged_stale_arrival_keeps_the_newer_window_intact() {
    let mut synchronized = vector_matcher();
    let input = AlgorithmInput::F32(&[1.0]);
    let next = SampleMetadata::new(11, 0);
    stage(&mut synchronized, 0, 1.0, next);
    let stale = SampleMetadata::new(10, 0).with_discontinuity(true);
    stage(&mut synchronized, 1, 99.0, stale);
    assert_eq!(synchronized.pending_metadata(), [Some(next), None]);
    let matched = synchronized.push(1, input, next).unwrap().unwrap();
    assert_eq!(matched.metadata, [Some(next); 2]);
}

#[test]
fn forward_discontinuity_and_active_duplicate_flag_reach_all_participants() {
    let mut synchronized = vector_matcher();
    let input = AlgorithmInput::F32(&[1.0]);
    let first = SampleMetadata::new(10, 0);
    stage(&mut synchronized, 0, 1.0, first);
    assert!(synchronized.push(1, input, first).unwrap().is_some());

    // A forward flag is retained even when the sequence is contiguous.
    let forward = SampleMetadata::new(11, 0);
    stage(&mut synchronized, 0, 1.0, forward.with_discontinuity(true));
    let matched = synchronized.push(1, input, forward).unwrap().unwrap();
    assert_eq!(
        matched.metadata,
        [Some(forward.with_discontinuity(true)); 2]
    );

    let gap = SampleMetadata::new(14, 0);
    stage(&mut synchronized, 0, 1.0, gap);
    let matched = synchronized.push(1, input, gap).unwrap().unwrap();
    assert_eq!(matched.metadata, [Some(gap.with_discontinuity(true)); 2]);

    // A flag on the active sequence also applies to participants already staged.
    let next = SampleMetadata::new(15, 0);
    stage(&mut synchronized, 0, 1.0, next);
    stage(&mut synchronized, 0, 99.0, next.with_discontinuity(true));
    let matched = synchronized.push(1, input, next).unwrap().unwrap();
    assert_eq!(matched.metadata, [Some(next.with_discontinuity(true)); 2]);
    let AlgorithmInput::F32(original) = matched.inputs[0] else {
        panic!("expected Float32 input");
    };
    assert_eq!(original, &[1.0]);
}

#[test]
fn expiry_retires_the_incomplete_sequence_without_flagging_the_next() {
    let mut synchronized = vector_matcher();
    let first = SampleMetadata::new(10, 0);
    stage(&mut synchronized, 0, 1.0, first);
    assert!(synchronized.expire());
    assert_eq!(synchronized.pending_metadata(), [None; 2]);
    stage(&mut synchronized, 1, 1.0, first);
    stage(&mut synchronized, 1, 1.0, first.with_discontinuity(true));
    assert!(!synchronized.expire());

    let next = SampleMetadata::new(11, 0);
    stage(&mut synchronized, 1, 1.0, next);
    let matched = synchronized
        .push(0, AlgorithmInput::F32(&[1.0]), next)
        .unwrap()
        .unwrap();
    assert_eq!(matched.metadata, [Some(next); 2]);
}

#[test]
fn corruption_retires_the_window_without_yielding_payloads() {
    let mut synchronized = vector_matcher();
    for corrupted_port in [0, 1] {
        let sample = SampleMetadata::new(corrupted_port as u64, 0);
        stage(
            &mut synchronized,
            0,
            1.0,
            sample.with_corrupted(corrupted_port == 0),
        );
        stage(
            &mut synchronized,
            1,
            1.0,
            sample.with_corrupted(corrupted_port == 1),
        );
        assert!(!synchronized.expire());
        stage(&mut synchronized, 0, 1.0, sample);
        stage(&mut synchronized, 1, 1.0, sample);
        stage(&mut synchronized, 0, 1.0, sample.with_discontinuity(true));
        stage(&mut synchronized, 1, 1.0, sample.with_discontinuity(true));
    }
    let recovered = SampleMetadata::new(2, 0);
    stage(&mut synchronized, 1, 1.0, recovered);
    let matched = synchronized
        .push(0, AlgorithmInput::F32(&[1.0]), recovered)
        .unwrap()
        .unwrap();
    assert_eq!(matched.metadata, [Some(recovered); 2]);
}

#[test]
fn preview_matches_ordered_admission_without_changing_pending_inputs() {
    let mut synchronized = vector_matcher();
    let pending = SampleMetadata::new(10, 0).with_timestamp_nanoseconds(Some(100));
    stage(&mut synchronized, 0, 10.0, pending);
    let stale = SampleMetadata::new(9, 0).with_discontinuity(true);
    assert_eq!(
        synchronized.preview([(1, stale), (1, pending)]).unwrap(),
        Some([Some(pending); 2]),
    );
    let corrupt = SampleMetadata::new(11, 0);
    let residual = SampleMetadata::new(12, 0).with_timestamp_nanoseconds(Some(200));
    let applied = SampleMetadata::new(12, 0).with_terminal(true);
    let arrivals = [
        (1, stale),
        (0, pending.with_discontinuity(true)),
        (1, corrupt.with_corrupted(true)),
        (0, corrupt),
        (1, applied),
        (1, applied.with_discontinuity(true)),
        (0, residual),
    ];
    let (last, prefix) = arrivals.split_last().unwrap();
    assert_eq!(synchronized.preview(prefix.iter().copied()).unwrap(), None);
    assert_eq!(synchronized.pending_metadata(), [Some(pending), None]);
    assert_eq!(
        synchronized.preview([(1, corrupt), (2, corrupt)]),
        Err(PortError::Extra),
    );
    assert_eq!(synchronized.pending_metadata(), [Some(pending), None]);

    let predicted = synchronized.preview(arrivals).unwrap().unwrap();
    assert_eq!(synchronized.pending_metadata(), [Some(pending), None]);
    for &(port, metadata) in prefix {
        stage(&mut synchronized, port, 12.0, metadata);
    }
    let matched = synchronized
        .push(last.0, AlgorithmInput::F32(&[12.0]), last.1)
        .unwrap()
        .unwrap();
    assert_eq!(matched.metadata, predicted);
    assert_eq!(
        predicted,
        [
            Some(residual.with_discontinuity(true)),
            Some(applied.with_discontinuity(true)),
        ],
    );
}

fn acquisition_matcher() -> SynchronizedInputs<2> {
    let format = vector_format();
    SynchronizedInputs::with_match([&format, &format], SynchronizedInputMatch::Acquisition).unwrap()
}

fn acquisition_metadata(domain: u8, generation: u64, sequence: u64) -> SampleMetadata {
    SampleMetadata::new(100 + sequence, 0).with_acquisition_identity(Some(
        SampleAcquisitionIdentity::new([domain; 16], generation, sequence).unwrap(),
    ))
}

#[test]
fn acquisition_preview_preserves_distinct_publication_metadata() {
    let mut synchronized = acquisition_matcher();
    let first = acquisition_metadata(1, 3, 9).with_timestamp_nanoseconds(Some(100));
    let second = SampleMetadata::new(15, 5)
        .with_timestamp_nanoseconds(Some(370))
        .with_acquisition_identity(first.acquisition_identity());
    let expected = [Some(first), Some(second)];
    stage(&mut synchronized, 0, 8.0, first);
    assert_eq!(synchronized.preview([(1, second)]).unwrap(), Some(expected));
    assert_eq!(synchronized.pending_metadata(), [Some(first), None]);
    let matched = synchronized
        .push(1, AlgorithmInput::F32(&[5.0]), second)
        .unwrap()
        .unwrap();
    assert_eq!(matched.metadata, expected);
    stage(&mut synchronized, 1, 8.0, second.with_discontinuity(true));
    assert_eq!(synchronized.pending_metadata(), [None; 2]);
}

#[test]
fn acquisition_generation_and_domain_admission_survive_reset() {
    let mut synchronized = acquisition_matcher();
    let input = AlgorithmInput::F32(&[1.0]);
    let old = acquisition_metadata(1, 3, 40);
    let new = acquisition_metadata(1, 4, 1);

    stage(&mut synchronized, 0, 1.0, old);
    assert_eq!(
        synchronized
            .preview([(1, new.with_corrupted(true)), (1, old)])
            .unwrap(),
        None
    );
    assert_eq!(synchronized.pending_metadata(), [Some(old), None]);
    let (matched, changed) = synchronized
        .push_with_generation_change(1, input, new.with_corrupted(true))
        .unwrap();
    assert!(matched.is_none() && !changed);
    stage(&mut synchronized, 1, 1.0, old);
    assert_eq!(synchronized.pending_metadata(), [None; 2]);
    let old_next = acquisition_metadata(1, 3, 41);
    stage(&mut synchronized, 0, 1.0, old_next);
    assert!(synchronized.push(1, input, old_next).unwrap().is_some());

    assert!(matches!(
        synchronized.push(0, AlgorithmInput::F64(&[1.0]), new),
        Err(PortError::ElementType)
    ));
    let (matched, changed) = synchronized
        .push_with_generation_change(0, input, new)
        .unwrap();
    assert!(matched.is_none() && changed);
    stage(&mut synchronized, 1, 1.0, old_next.with_discontinuity(true));
    stage(
        &mut synchronized,
        1,
        1.0,
        acquisition_metadata(1, 4, 0).with_discontinuity(true),
    );
    let (matched, changed) = synchronized
        .push_with_generation_change(1, input, new)
        .unwrap();
    assert!(!changed);
    assert_eq!(
        matched.unwrap().metadata,
        [Some(new.with_discontinuity(true)); 2]
    );

    let next = acquisition_metadata(1, 4, 2);
    stage(&mut synchronized, 0, 1.0, next);
    synchronized.reset();
    stage(&mut synchronized, 1, 1.0, next);
    assert_eq!(synchronized.pending_metadata(), [None; 2]);
    let next = acquisition_metadata(1, 4, 3);
    stage(&mut synchronized, 0, 1.0, next);
    stage(
        &mut synchronized,
        1,
        1.0,
        SampleMetadata::new(next.sequence(), 0),
    );
    assert_eq!(synchronized.pending_metadata(), [None; 2]);

    let foreign = acquisition_metadata(2, 4, 4);
    stage(&mut synchronized, 1, 1.0, foreign);
    synchronized.reset();
    stage(&mut synchronized, 0, 1.0, acquisition_metadata(1, 5, 0));
    stage(&mut synchronized, 1, 1.0, acquisition_metadata(1, 5, 0));
    assert_eq!(synchronized.pending_metadata(), [None; 2]);
}

fn buffered_matcher<const N: usize>(depth: usize) -> SynchronizedInputs<N> {
    let format = vector_format();
    SynchronizedInputs::with_buffer_depth([&format; N], SynchronizedInputMatch::Acquisition, depth)
        .unwrap()
}

#[test]
fn acquisition_buffer_depth_admission_and_default_overflow() {
    let format = vector_format();
    for (mode, depth) in [
        (SynchronizedInputMatch::Acquisition, 0),
        (SynchronizedInputMatch::Sequence, 2),
    ] {
        assert_eq!(
            SynchronizedInputs::with_buffer_depth([&format; 2], mode, depth).unwrap_err(),
            SynchronizedInputsError::InvalidBufferDepth
        );
    }
    assert_eq!(
        SynchronizedInputs::with_buffer_depth(
            [&format; 2],
            SynchronizedInputMatch::Acquisition,
            usize::MAX
        )
        .unwrap_err(),
        SynchronizedInputsError::BufferCapacity
    );
    fn requires_sync<T: Sync>() {}
    requires_sync::<SynchronizedInputs<2>>();

    let mut matcher = acquisition_matcher();
    let first = acquisition_metadata(1, 2, 10);
    let second = acquisition_metadata(1, 2, 11);
    stage(&mut matcher, 0, 1., first);
    stage(&mut matcher, 0, 2., second);
    stage(&mut matcher, 1, 1., first.with_discontinuity(true));
    assert_eq!(
        matcher.counters(),
        SynchronizedInputCounters {
            overflow_windows: 1,
            stale_arrivals: 1
        }
    );
    let output = matcher
        .push(1, AlgorithmInput::F32(&[4.]), second)
        .unwrap()
        .unwrap();
    assert_eq!(output.metadata, [Some(second.with_discontinuity(true)); 2]);
}

#[test]
fn buffered_acquisition_evicts_oldest_and_preserves_fifo_payloads() {
    let mut matcher = buffered_matcher::<2>(2);
    let [first, second, third] = [10, 11, 12].map(|sequence| acquisition_metadata(1, 2, sequence));
    stage(&mut matcher, 0, 1., first);
    stage(&mut matcher, 0, 2., second);
    stage(&mut matcher, 0, 3., third);
    assert_eq!(matcher.pending_metadata(), [Some(second), None]);
    stage(&mut matcher, 1, -1., first.with_discontinuity(true));
    for (metadata, expected_value, discontinuity) in [(second, 2., true), (third, 3., false)] {
        let received = matcher
            .push(1, AlgorithmInput::F32(&[10.]), metadata)
            .unwrap()
            .unwrap();
        assert_eq!(
            received.metadata,
            [Some(metadata.with_discontinuity(discontinuity)); 2]
        );
        let [AlgorithmInput::F32(a), AlgorithmInput::F32(b)] = received.inputs else {
            panic!("expected F32 ports");
        };
        assert_eq!((a[0], b[0]), (expected_value, 10.));
    }
    assert_eq!(
        matcher.counters(),
        SynchronizedInputCounters {
            overflow_windows: 1,
            stale_arrivals: 1
        }
    );
}

#[test]
fn buffered_acquisition_keeps_viable_windows_around_a_skipped_sequence() {
    let mut matcher = buffered_matcher::<3>(3);
    let [first, skipped, third] = [1, 2, 3].map(|sequence| acquisition_metadata(1, 2, sequence));
    let values = AlgorithmInput::F32(&[1.]);
    for (port, metadata) in [(0, first), (0, skipped), (0, third), (1, first), (1, third)] {
        assert!(matcher.push(port, values, metadata).unwrap().is_none());
    }
    let arrivals = [
        (2, first),
        (2, skipped.with_discontinuity(true)),
        (2, third),
    ];
    assert_eq!(
        matcher.preview_batch(arrivals).unwrap(),
        (Some([Some(first); 3]), 2)
    );
    assert_eq!(matcher.counters(), SynchronizedInputCounters::default());
    assert_eq!(
        matcher.push(2, values, first).unwrap().unwrap().metadata,
        [Some(first); 3]
    );
    assert!(
        matcher
            .push(2, values, skipped.with_discontinuity(true))
            .unwrap()
            .is_none()
    );
    assert_eq!(
        matcher.push(2, values, third).unwrap().unwrap().metadata,
        [Some(third.with_discontinuity(true)); 3]
    );
    assert_eq!(
        matcher.counters(),
        SynchronizedInputCounters {
            overflow_windows: 0,
            stale_arrivals: 1
        }
    );
}

#[test]
fn buffered_expiry_generation_adoption_and_reset_keep_admission_fences() {
    let mut matcher = buffered_matcher::<2>(2);
    let input = AlgorithmInput::F32(&[1.]);
    let [first, second, third, fourth] =
        [10, 11, 12, 13].map(|sequence| acquisition_metadata(1, 2, sequence));
    stage(&mut matcher, 0, 1., first);
    stage(&mut matcher, 0, 1., second);
    assert!(matcher.expire());
    assert_eq!(matcher.pending_metadata(), [Some(second), None]);
    assert_eq!(
        matcher.push(1, input, second).unwrap().unwrap().metadata,
        [Some(second.with_discontinuity(true)); 2]
    );

    stage(&mut matcher, 0, 1., third);
    let restart = acquisition_metadata(1, 3, 0);
    let (matched, generation_changed) = matcher
        .push_with_generation_change(1, input, restart.with_corrupted(true))
        .unwrap();
    assert!(matched.is_none() && !generation_changed);
    stage(&mut matcher, 1, 1., third);
    stage(&mut matcher, 0, 1., fourth);
    assert_eq!(
        matcher.push(1, input, fourth).unwrap().unwrap().metadata,
        [Some(fourth.with_discontinuity(true)); 2]
    );
    let (matched, generation_changed) = matcher
        .push_with_generation_change(0, input, restart)
        .unwrap();
    assert!(matched.is_none() && generation_changed);
    assert_eq!(
        matcher.push(1, input, restart).unwrap().unwrap().metadata,
        [Some(restart.with_discontinuity(true)); 2]
    );

    let next = acquisition_metadata(1, 3, 1);
    let later = acquisition_metadata(1, 3, 2);
    stage(&mut matcher, 0, 1., next);
    stage(&mut matcher, 0, 1., later);
    matcher.reset();
    stage(&mut matcher, 1, 1., later.with_discontinuity(true));
    stage(&mut matcher, 1, 1., next.with_discontinuity(true));
    assert!(!matcher.expire());
    assert_eq!(
        matcher.counters(),
        SynchronizedInputCounters {
            overflow_windows: 0,
            stale_arrivals: 3
        }
    );
}
