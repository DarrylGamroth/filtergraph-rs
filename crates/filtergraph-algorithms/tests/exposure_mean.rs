//! Exact exposure placement and conditional publication through the portable Rust API.

use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmProcessResult, ChoppedImageKind, ConfigurationValue,
    DeclarationProcessError, ExposureMeanError, ExposureMeanF32, ExposureMeanF32Configuration,
    ExposureMeanPlan, ExposureMeanPreparationError, NativeProcessError, PortPublication,
    SampleAcquisitionIdentity, SampleMetadata, SampleTriggerState,
};
use serde_json::json;

#[test]
fn camera_identity_belongs_to_the_exact_completed_shutter_window() {
    use filtergraph_algorithms::exposure_mean_metadata;

    let camera = SampleAcquisitionIdentity::new([7; 16], 3, 0).unwrap();
    let previous = SampleAcquisitionIdentity::new([7; 16], 2, 0).unwrap();
    let published = SampleMetadata::new(17, 0)
        .with_terminal(true)
        .with_timestamp_nanoseconds(Some(123))
        .with_discontinuity(true);
    let tagged = published.with_acquisition_identity(Some(camera));
    assert_eq!(exposure_mean_metadata(published, 17, camera), Some(tagged));
    assert_eq!(exposure_mean_metadata(tagged, 17, camera), Some(tagged));
    assert_eq!(exposure_mean_metadata(tagged, 17, previous), None);
    assert_eq!(exposure_mean_metadata(published, 16, camera), None);
    assert_eq!(
        exposure_mean_metadata(published.with_offset(1), 17, camera),
        None
    );
    assert_eq!(
        exposure_mean_metadata(published.with_terminal(false), 17, camera),
        None
    );
    assert_eq!(
        exposure_mean_metadata(published.with_corrupted(true), 17, camera),
        None
    );
}

#[test]
fn declaration_checks_configuration_and_preserves_schema_and_shape() {
    use ExposureMeanPreparationError::{Exposure, Extent, Period, Rate};

    for (extent, fast, slow, exposure, offset, expected) in [
        (0, 1, 1, 1, 0, Extent),
        (usize::MAX, 1, 1, 1, 0, Extent),
        (1, 0, 1, 1, 0, Period),
        (1, 1, 0, 1, 0, Period),
        (1, 2, 1, 1, 0, Period),
        (1, 1, 1, 0, 0, Exposure),
        (1, 1, 1, 2, 0, Exposure),
        (1, 1, 2, 1, 2, Exposure),
        (1, u64::MAX, u64::MAX, u64::MAX, 1, Exposure),
        (1, 2, u64::MAX, 1, 0, Rate),
    ] {
        assert_eq!(
            ExposureMeanPlan::new(extent, fast, slow, exposure, offset),
            Err(expected)
        );
    }

    let schema = "pipewireao/controller-residual-error-f32/1";
    let configuration = json!({
        "extent": 2, "fast_period_ns": 400_000, "slow_period_ns": 1_000_000,
        "exposure_ns": 1_000_000, "schema": schema
    });
    let mut missing_schema = configuration.clone();
    missing_schema.as_object_mut().unwrap().remove("schema");
    assert!(serde_json::from_value::<ExposureMeanF32Configuration>(missing_schema).is_err());
    let configuration: ExposureMeanF32Configuration =
        serde_json::from_value(configuration).unwrap();
    assert_eq!(configuration.exposure_offset_ns, 0);
    let mut malformed = configuration.clone();
    malformed.schema = "no version".into();
    assert!(ExposureMeanF32::prepare(malformed).is_err());
    let prepared = ExposureMeanF32::prepare(configuration).unwrap();
    let [input, mean] = prepared.formats() else {
        panic!("expected one input and one output");
    };
    assert_eq!((input.rate_ratio(), mean.rate_ratio()), ((5, 2), (1, 1)));
    assert_eq!((input.schema(), mean.schema()), (schema, schema));
    assert_eq!(input.shape(), &[2]);
    assert_eq!(mean.shape(), &[2]);
    assert_eq!(ExposureMeanF32::PORTS[0].name(), "input");
    assert_eq!(ExposureMeanF32::PORTS[1].name(), "mean");
    assert_eq!(ExposureMeanF32::PORTS[1].metadata_source(), None);
    assert_eq!(
        ExposureMeanF32::PORTS[1].publication(),
        PortPublication::Conditional
    );
    assert_eq!(
        ExposureMeanF32::CONFIGURATION[4].default_value(),
        Some(ConfigurationValue::U64(0))
    );
}

#[test]
fn integer_overlap_oracle_covers_partial_duty_and_noninteger_rate_without_drift() {
    let (fast, slow, exposure, offset, ticks) = (300_007_u64, 1_000_003, 850_001, 130_002, 3000);
    let plan = ExposureMeanPlan::new(2, fast, slow, exposure, offset).unwrap();
    let mut workspace = plan.workspace();
    let mut mean = [71.0; 2];
    let signal = |tick| (tick % 17) as f32 - 8.0;

    // Independently enumerate every slow exposure and its contributing fast ticks.
    let expected: Vec<_> = (0..)
        .map(|sequence| (sequence, sequence * slow + offset))
        .take_while(|&(_, start)| start + exposure <= ticks * fast)
        .map(|(sequence, start)| {
            let end = start + exposure;
            let last_tick = (end - 1) / fast;
            let numerator: i64 = (start / fast..=last_tick)
                .map(|tick| {
                    let weight = end.min((tick + 1) * fast) - start.max(tick * fast);
                    signal(tick) as i64 * weight as i64
                })
                .sum();
            (
                last_tick,
                sequence,
                (numerator as f64 / exposure as f64) as f32,
            )
        })
        .collect();

    let mut expected = expected.into_iter().peekable();
    for tick in 0..ticks {
        let result = plan
            .process(
                &mut mean,
                &mut workspace,
                &[signal(tick), -signal(tick)],
                SampleMetadata::new(tick, 0),
            )
            .unwrap();
        if expected
            .peek()
            .is_some_and(|&(last_tick, _, _)| last_tick == tick)
        {
            let (_, sequence, value) = expected.next().unwrap();
            assert_eq!(
                result.metadata(),
                Some(SampleMetadata::new(sequence, 0).with_terminal(true))
            );
            assert_eq!(mean, [value, -value]);
            mean.fill(71.0);
        } else {
            assert_eq!(result, AlgorithmProcessResult::deferred());
            assert_eq!(mean, [71.0; 2]);
        }
    }
    assert!(expected.next().is_none());
}

#[test]
fn arbitrary_start_and_gap_discard_only_incomplete_exposures() {
    let plan = ExposureMeanPlan::new(1, 4, 10, 10, 0).unwrap();
    let mut workspace = plan.workspace();
    let mut mean = [71.0];

    // Start midway through exposure 0. Tick 2 still starts exposure 1.
    for (tick, value, publication) in [
        (1, 5.0, None),
        (2, 10.0, None),
        (3, 15.0, None),
        (4, 20.0, Some((1, 16.0, false))),
        // Skip tick 5; tick 7 completes the incomplete exposure 2 and starts 3.
        (6, 30.0, None),
        (7, 35.0, None),
        (8, 40.0, None),
        (9, 45.0, Some((3, 41.0, true))),
        (10, 50.0, None),
        (11, 55.0, None),
        (12, 60.0, Some((4, 54.0, false))),
    ] {
        let result = plan
            .process(
                &mut mean,
                &mut workspace,
                &[value],
                SampleMetadata::new(tick, 0),
            )
            .unwrap();
        if let Some((sequence, expected, discontinuity)) = publication {
            assert_eq!(
                result.metadata(),
                Some(
                    SampleMetadata::new(sequence, 0)
                        .with_terminal(true)
                        .with_discontinuity(discontinuity)
                )
            );
            assert_eq!(mean, [expected]);
            mean.fill(71.0);
        } else {
            assert_eq!(result, AlgorithmProcessResult::deferred());
            assert_eq!(mean, [71.0]);
        }
    }
}

#[test]
fn only_overlapping_noncorrupt_ticks_use_payload_and_discontinuity_latches() {
    let plan = ExposureMeanPlan::new(1, 4, 12, 3, 5).unwrap();
    let mut workspace = plan.workspace();
    let mut mean = [71.0];

    for (tick, value, corrupt, discontinuity, publication) in [
        (0, f32::NAN, false, false, None),
        (1, 4.0, false, false, Some((0, false))),
        // Corruption and gaps while the shutter is closed do not skip an exposure.
        (2, f32::INFINITY, true, false, None),
        (4, 7.0, false, false, Some((1, false))),
        (5, f32::NAN, false, false, None),
        // Mark an explicit discontinuity on a closed tick, then skip exposure 2.
        (6, f32::NAN, false, true, None),
        (7, f32::NAN, true, false, None),
        (8, f32::NAN, false, false, None),
        (10, 9.0, false, false, Some((3, true))),
        (11, f32::NAN, false, true, None),
        // Here there is no gap in output sequences, only the latched flag.
        (13, 11.0, false, false, Some((4, true))),
    ] {
        let sample = SampleMetadata::new(tick, 0)
            .with_corrupted(corrupt)
            .with_discontinuity(discontinuity);
        let result = plan
            .process(&mut mean, &mut workspace, &[value], sample)
            .unwrap();
        if let Some((sequence, discontinuity)) = publication {
            assert_eq!(
                result.metadata(),
                Some(
                    SampleMetadata::new(sequence, 0)
                        .with_terminal(true)
                        .with_discontinuity(discontinuity)
                )
            );
            assert_eq!(mean, [value]);
            mean.fill(71.0);
        } else {
            assert_eq!(result, AlgorithmProcessResult::deferred());
            assert_eq!(mean, [71.0]);
        }
    }
    // A corrupt tick consumes its sequence even when no output is produced.
    workspace.reset();
    let sample = SampleMetadata::new(1, 0);
    assert_eq!(
        plan.process(
            &mut mean,
            &mut workspace,
            &[f32::NAN],
            sample.with_corrupted(true)
        ),
        Ok(AlgorithmProcessResult::deferred())
    );
    assert_eq!(
        plan.process(&mut mean, &mut workspace, &[1.0], sample),
        Err(ExposureMeanError::Sequence)
    );
}

#[test]
fn rejected_calls_preserve_history_and_allow_retry_of_a_split_tick() {
    let mut prepared = ExposureMeanF32::prepare(ExposureMeanF32Configuration {
        extent: 2,
        fast_period_ns: 4,
        slow_period_ns: 10,
        exposure_ns: 10,
        exposure_offset_ns: 0,
        schema: "test.vector/1".into(),
    })
    .unwrap();
    let mut mean = [71.0; 2];
    let samples = [
        [Some(SampleMetadata::new(0, 0))],
        [Some(SampleMetadata::new(1, 0))],
        [Some(SampleMetadata::new(2, 0))],
    ];
    for (tick, metadata) in samples[..2].iter().enumerate() {
        let value = tick as f32 * 5.0;
        assert_eq!(
            ExposureMeanF32::process_with_metadata(
                &mut prepared,
                metadata,
                &[value, -value],
                &mut mean
            )
            .unwrap(),
            AlgorithmProcessResult::deferred()
        );
    }
    for (metadata, values, expected) in [
        (
            None,
            [10.0, -10.0],
            ExposureMeanError::MissingSampleMetadata,
        ),
        (
            Some(SampleMetadata::new(2, 1)),
            [10.0, -10.0],
            ExposureMeanError::Offset,
        ),
        (
            Some(SampleMetadata::new(1, 0)),
            [10.0, -10.0],
            ExposureMeanError::Sequence,
        ),
        (
            Some(SampleMetadata::new(0, 0).with_discontinuity(true)),
            [10.0, -10.0],
            ExposureMeanError::Sequence,
        ),
        (
            Some(SampleMetadata::new(2, 0).with_discontinuity(true)),
            [10.0, f32::NAN],
            ExposureMeanError::NonFiniteInput,
        ),
    ] {
        assert_eq!(
            ExposureMeanF32::process_with_metadata(&mut prepared, &[metadata], &values, &mut mean),
            Err(NativeProcessError::Process(
                DeclarationProcessError::Algorithm(expected)
            ))
        );
        assert_eq!(mean, [71.0; 2]);
    }

    let raw = samples[2][0]
        .unwrap()
        .with_timestamp_nanoseconds(Some(42))
        .with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([1; 16], 4, 19).unwrap(),
        ))
        .with_trigger_state(Some(SampleTriggerState::High))
        .with_chopped_image_kind(Some(ChoppedImageKind::Fringed));
    let result = ExposureMeanF32::process_with_metadata(
        &mut prepared,
        &[Some(raw)],
        &[10.0, -10.0],
        &mut mean,
    )
    .unwrap();
    assert_eq!(
        result.metadata(),
        Some(SampleMetadata::new(0, 0).with_terminal(true))
    );
    assert_eq!(mean, [4.0, -4.0]);
    prepared.reset();
    // Reset drops the retained part of exposure 1 and clears tick ordering.
    for metadata in &samples[..2] {
        assert_eq!(
            ExposureMeanF32::process_with_metadata(
                &mut prepared,
                metadata,
                &[5.0, -5.0],
                &mut mean
            )
            .unwrap(),
            AlgorithmProcessResult::deferred()
        );
        assert_eq!(mean, [4.0, -4.0]);
    }
    let result =
        ExposureMeanF32::process_with_metadata(&mut prepared, &samples[2], &[5.0, -5.0], &mut mean)
            .unwrap();
    assert_eq!(
        result.metadata(),
        Some(SampleMetadata::new(0, 0).with_terminal(true))
    );
    assert_eq!(mean, [5.0, -5.0]);
}

#[test]
fn accumulation_is_float64_and_maximum_ticks_keep_exact_placement() {
    let plan = ExposureMeanPlan::new(1, 1, 3, 3, 0).unwrap();
    let mut workspace = plan.workspace();
    let mut mean = [0.0];
    for (tick, value) in [1.0e8, 1.0, -1.0e8].into_iter().enumerate() {
        plan.process(
            &mut mean,
            &mut workspace,
            &[value],
            SampleMetadata::new(tick as u64, 0),
        )
        .unwrap();
    }
    assert_eq!(mean, [1.0 / 3.0]);

    let scale = u64::MAX / 3;
    let plan = ExposureMeanPlan::new(1, 2 * scale, 3 * scale, 2 * scale, 0).unwrap();
    let mut workspace = plan.workspace();
    let last_tick = SampleMetadata::new(u64::MAX, 0);
    assert_eq!(
        plan.process(
            &mut mean,
            &mut workspace,
            &[5.0],
            SampleMetadata::new(u64::MAX - 1, 0)
        ),
        Ok(AlgorithmProcessResult::deferred())
    );
    let complete = plan
        .process(&mut mean, &mut workspace, &[f32::MAX], last_tick)
        .unwrap();
    assert_eq!(
        complete.metadata(),
        Some(SampleMetadata::new(2 * scale, 0).with_terminal(true))
    );
    assert_eq!(mean, [f32::MAX]);
    assert_eq!(
        plan.process(&mut mean, &mut workspace, &[2.0], last_tick),
        Err(ExposureMeanError::Sequence)
    );

    let plan = ExposureMeanPlan::new(1, u64::MAX, u64::MAX, u64::MAX, 0).unwrap();
    let mut workspace = plan.workspace();
    let complete = plan
        .process(&mut mean, &mut workspace, &[-3.0], last_tick)
        .unwrap();
    assert_eq!(complete.metadata(), Some(last_tick.with_terminal(true)));
    assert_eq!(mean, [-3.0]);
}
