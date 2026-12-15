//! Boundary and publication checks supplementing the live JFG model fixtures.
use filtergraph_algorithms::*;

#[test]
fn shape_selector_uses_first_direct_rows_and_retains_physical_readback() {
    let completion = [0.5, 0.5, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    let inverse = [
        1.0, 0.0, 2.0, 3.0, -1.0, 0.5, -2.0, 0.25, 1.0, 9.0, 8.0, 7.0,
    ];
    let plan = VdmShapeOffsetPlan::new(2, 4, 3, &completion, &inverse, &[0.5, -2.0, 1.0]).unwrap();
    assert_eq!(plan.active_offset(), &[-0.5, 4.0]);
    assert_eq!(plan.controlled_actuators(), &[true, true, true]);
    let mut w = plan.workspace();
    let mut output = [71.0; 2];
    let mut current = [71.0; 3];
    plan.process((&mut output, &mut current), &mut w, &[1.0, 2.0])
        .unwrap();
    assert_eq!(output, [0.5, 6.0]);
    assert_eq!(current, [0.5, -2.0, 1.0]);
    w.reset();
    plan.process((&mut output, &mut current), &mut w, &[1.0, 2.0])
        .unwrap();
    assert_eq!(output, [0.5, 6.0]);
    assert!(matches!(
        plan.with_completion(&[0.0; 8]),
        Err(VdmShapeOffsetPlanError::DirectSelector)
    ));
    assert!(matches!(
        plan.with_shape_offset(&[f32::MAX; 3]),
        Err(VdmShapeOffsetPlanError::NonFinite)
    ));
}

#[test]
fn shape_selector_tracks_replaced_rows_and_the_full_inverse() {
    let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let completion = [0., 1., 0., 0., 1., 0.];
    let tiny = f32::from_bits(1);
    let shape = [-0., 2., tiny];
    let neutral = VdmShapeOffsetPlan::neutral(2, 3, 3)
        .unwrap()
        .with_shape_offset(&shape)
        .unwrap()
        .with_completion(&completion)
        .unwrap();
    assert_eq!(neutral.active_offset(), [0., 0.]);
    assert_eq!(neutral.controlled_actuators(), [false; 3]);
    let direct = neutral.with_inverse(&identity).unwrap();
    assert_eq!(direct.controlled_actuators(), [true, false, true]);
    assert_eq!(direct.active_offset()[0].to_bits(), tiny.to_bits());
    assert_eq!(direct.active_offset()[1].to_bits(), 0);
    assert_eq!(direct.shape_offset()[0].to_bits(), (-0.0f32).to_bits());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            direct.with_shape_offset(&[1., bad, 2.]),
            Err(VdmShapeOffsetPlanError::NonFinite)
        ));
    }
    let mut dense = identity;
    dense[1] = tiny;
    let mixed = direct.with_inverse(&dense).unwrap();
    assert_eq!(mixed.active_offset(), [tiny, 2. * tiny]);
    let moved = mixed.with_completion(&[1., 0., 0., 1., 0., 0.]).unwrap();
    assert_eq!(moved.active_offset(), [2. * tiny, 2.]);
    let restored = moved.with_inverse(&identity).unwrap();
    assert_eq!(restored.active_offset(), [0., 2.]);
    assert_eq!(restored.controlled_actuators(), [true, true, false]);
}

#[test]
fn shape_rejection_is_coordinate_ordered_and_preserves_both_outputs() {
    let plan = VdmShapeOffsetPlan::new(
        2,
        2,
        2,
        &[1.0, 0.0, 0.0, 1.0],
        &[1.0, 0.0, 0.0, 1.0],
        &[f32::MAX, 0.0],
    )
    .unwrap();
    let mut w = plan.workspace();
    let mut output = [71.0; 2];
    let mut current = [71.0; 2];
    // The first sum overflows before a later nonfinite input is inspected.
    assert_eq!(
        plan.process((&mut output, &mut current), &mut w, &[f32::MAX, f32::NAN]),
        Err(VectorLinearCombinationError::NonFiniteOutput)
    );
    assert_eq!(output, [71.0; 2]);
    assert_eq!(current, [71.0; 2]);
    assert_eq!(
        plan.process((&mut output, &mut current[..1]), &mut w, &[0.0; 2]),
        Err(VectorLinearCombinationError::DimensionMismatch)
    );
    assert_eq!(output, [71.0; 2]);
    plan.process((&mut output, &mut current), &mut w, &[0.0, -0.0])
        .unwrap();
    assert_eq!(output[1].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn invalid_shape_dimensions_are_rejected_before_neutral_allocation() {
    for (active, full, physical) in [
        (0, 1, 1),
        (2, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (1, usize::MAX, 1),
        (1, 1, u32::MAX as usize),
    ] {
        assert!(VdmShapeOffsetPlan::neutral(active, full, physical).is_err());
    }
}

#[test]
fn ml_model_readiness_parameter_validation_and_reset_keep_output_atomic() {
    assert!(matches!(
        MlLlowfsPlan::new("unknown"),
        Err(MlLlowfsError::Model)
    ));
    let p = MlLlowfsPlan::new(ML_LLOWFS_MODEL).unwrap();
    let mut w = p.workspace();
    let mut out = [71.0; 14];
    assert_eq!(
        p.process(&mut out, &mut w, &[f32::NAN; 400]),
        Err(MlLlowfsError::ParametersMissing)
    );
    assert_eq!(out, [71.0; 14]);
    assert!(p.with_parameters(&[0.0; 1]).is_err());
    let mut parameters = vec![0.0; ML_LLOWFS_PARAMETER_COUNT];
    for (i, v) in parameters[ML_LLOWFS_PARAMETER_COUNT - 14..]
        .iter_mut()
        .enumerate()
    {
        *v = i as f32 - 3.0;
    }
    let p = p.with_parameters(&parameters).unwrap();
    let input: Vec<_> = (0..400).map(|i| 1.0 + (i % 7) as f32).collect();
    p.process(&mut out, &mut w, &input).unwrap();
    assert_eq!(out, core::array::from_fn(|i| i as f32 - 3.0));
    w.reset();
    p.process(&mut out, &mut w, &input).unwrap();
    assert_eq!(out, core::array::from_fn(|i| i as f32 - 3.0));
    out.fill(71.0);
    for (value, expected) in [
        (f32::NAN, MlLlowfsError::NonFiniteInput),
        (f32::INFINITY, MlLlowfsError::NonFiniteInput),
        (0.0, MlLlowfsError::InvalidFlux),
        (-1.0, MlLlowfsError::InvalidFlux),
        (f32::MAX, MlLlowfsError::InvalidFlux),
        (1.0, MlLlowfsError::InvalidStandardDeviation),
    ] {
        assert_eq!(p.process(&mut out, &mut w, &[value; 400]), Err(expected));
        assert_eq!(out, [71.0; 14]);
    }
    parameters[42] = f32::NAN;
    assert!(p.with_parameters(&parameters).is_err());
}

#[test]
fn ml_topology_requires_both_schemas_and_strict_layer_fields() {
    use serde_json::{from_value, json};

    let config = json!({
        "model": { "image_size": [2, 3], "layers": [
            { "type": "flatten" },
            { "type": "dense", "outputs": 2, "activation": "identity" }
        ] },
        "modes_schema": "test/llowfs-modes-f32/1",
        "parameters_schema": "test/llowfs-parameters-f32/1"
    });
    let prepared = MlLlowfsF32::prepare(from_value(config.clone()).unwrap()).unwrap();
    let formats = prepared.formats();
    assert_eq!(formats[0].shape(), &[1, 2, 3]);
    assert_eq!(formats[0].layout(), ArrayLayout::RowMajor);
    assert_eq!(formats[0].schema(), schemas::REGION_PIXELS_V1);
    assert_eq!(formats[1].shape(), &[2]);
    assert_eq!(formats[1].schema(), "test/llowfs-modes-f32/1");
    assert_eq!(formats[2].shape(), &[14]);
    assert_eq!(formats[2].schema(), "test/llowfs-parameters-f32/1");

    for field in ["modes_schema", "parameters_schema"] {
        let mut missing = config.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(matches!(
            MlLlowfsF32::prepare(from_value(missing).unwrap()),
            Err(DeclarationPreparationError::Algorithm(
                MlLlowfsError::Schemas
            ))
        ));
        let mut null = config.clone();
        null[field] = serde_json::Value::Null;
        assert!(MlLlowfsF32::prepare(from_value(null).unwrap()).is_err());
        let mut malformed = config.clone();
        malformed[field] = json!("no-version");
        assert!(matches!(
            MlLlowfsF32::prepare(from_value(malformed).unwrap()),
            Err(DeclarationPreparationError::Format(FormatError::Schema))
        ));
        let mut incompatible = config.clone();
        incompatible[field] = json!(schemas::CALIBRATED_PIXEL_VALIDITY_V1);
        assert!(matches!(
            MlLlowfsF32::prepare(from_value(incompatible).unwrap()),
            Err(DeclarationPreparationError::Algorithm(
                MlLlowfsError::Schemas
            ))
        ));
    }
    for (index, malformed) in [
        (0, json!({ "type": "flatten", "unexpected": 1 })),
        (
            0,
            json!({ "type": "max-pool", "window": [2, 1], "unexpected": 1 }),
        ),
        (
            0,
            json!({ "type": "convolution", "window": [1, 1], "channels": 2,
                    "activation": "identity", "unexpected": 1 }),
        ),
        (
            1,
            json!({ "type": "dense", "outputs": 2, "activation": "abs" }),
        ),
        (
            1,
            json!({ "type": "dense", "outputs": 2, "activation": "identity", "unexpected": 1 }),
        ),
    ] {
        let mut invalid = config.clone();
        invalid["model"]["layers"][index] = malformed;
        assert!(from_value::<MlLlowfsF32Configuration>(invalid).is_err());
    }
    let mut invalid = config;
    invalid["model"]["unexpected"] = json!(1);
    assert!(from_value::<MlLlowfsF32Configuration>(invalid).is_err());

    let legacy =
        MlLlowfsF32::prepare(from_value(json!({ "model": ML_LLOWFS_MODEL })).unwrap()).unwrap();
    assert_eq!(legacy.formats()[0].shape(), &[1, 20, 20]);
    assert_eq!(legacy.formats()[1].schema(), schemas::LLOWFS_MODES_V1);
    assert_eq!(
        legacy.formats()[2].schema(),
        schemas::ML_LLOWFS_PARAMETERS_V1
    );
}

#[test]
fn dense_declaration_preserves_computed_overflow_and_recovers() {
    let mut d = DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        coefficient_storage: "fp32".into(),
        input_count: 2,
        output_count: 1,
        initial_reconstructor: Some(vec![1.0, 2.0]),
        input_schema: "org.example.input/1".into(),
        output_schema: "org.example.output/1".into(),
        reconstructor_schema: "org.example.matrix/1".into(),
    })
    .unwrap();
    let mut out = [71.0];
    assert!(DenseVectorReconstructorF32::process(&mut d, &[1.0, f32::NAN], &mut out).is_err());
    assert_eq!(out, [71.0]);
    assert!(DenseVectorReconstructorF32::process(&mut d, &[1.0, f32::MAX], &mut out).is_err());
    assert_eq!(out, [f32::INFINITY]);
    DenseVectorReconstructorF32::process(&mut d, &[1.0, 2.0], &mut out).unwrap();
    assert_eq!(out, [5.0]);
}

#[test]
fn dense_storage_is_preserved_on_replacement_and_failure() {
    // Two omitted rows save at least 64 KiB. This also exercises the wide BLAS workspace.
    let (rows, columns) = (6, 16_385);
    let mut input = vec![0.0; columns];
    input[columns - 1] = 2.0;
    let mut matrix = vec![0.0; rows * columns];
    let mut output = [0.0; 6];
    let config = |storage: &str| DenseVectorReconstructorF32Configuration {
        coefficient_storage: storage.into(),
        input_count: columns,
        output_count: rows,
        initial_reconstructor: None,
        input_schema: "org.example.input/1".into(),
        output_schema: "org.example.output/1".into(),
        reconstructor_schema: "org.example.matrix/1".into(),
    };
    assert!(DenseVectorReconstructorF32::prepare(config("unknown")).is_err());
    for storage in ["fp32", "fp16"] {
        let mut prepared = DenseVectorReconstructorF32::prepare(config(storage)).unwrap();
        // Move from no calibration to scattered, consecutive, then fully dense rows.
        for active in [&[1usize, 3, 5][..], &[2, 3], &[0, 1, 2, 3, 4, 5]] {
            matrix.fill(0.0);
            let mut expected = [0.0; 6];
            for &row in active {
                let coefficient = 1.0 + 1.0 / 2048.0;
                matrix[(row + 1) * columns - 1] = coefficient;
                expected[row] = if storage == "fp16" {
                    2.0
                } else {
                    2.0 * coefficient
                };
            }
            prepared
                .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
                .unwrap()
                .unwrap();
            output.fill(-81.0);
            DenseVectorReconstructorF32::process(&mut prepared, &input, &mut output).unwrap();
            assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
            matrix[0] = f32::NAN;
            assert!(
                prepared
                    .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
                    .unwrap()
                    .is_err()
            );
            input[0] = f32::INFINITY;
            assert!(
                DenseVectorReconstructorF32::process(&mut prepared, &input, &mut output).is_err()
            );
            assert_eq!(output, expected);
            input[0] = 0.0;
            DenseVectorReconstructorF32::process(&mut prepared, &input, &mut output).unwrap();
            assert_eq!(output, expected);
        }
    }
}

#[test]
fn acquisition_metadata_preserves_identity_optical_role_and_positive_duration() {
    assert!(SampleAcquisitionIdentity::new([0; 16], 0, 0).is_err());
    let full_width = SampleAcquisitionIdentity::new([1; 16], u64::MAX, u64::MAX).unwrap();
    assert_eq!(full_width.generation(), u64::MAX);
    assert_eq!(full_width.sequence(), u64::MAX);
    let id = SampleAcquisitionIdentity::new([1; 16], 7, 19).unwrap();
    let m = SampleMetadata::new(19, 4)
        .with_acquisition_identity(Some(id))
        .with_chopped_image_kind(Some(ChoppedImageKind::Mixed))
        .with_exposure_duration_nanoseconds(core::num::NonZeroU64::new(123));
    assert_eq!(m.acquisition_identity(), Some(id));
    assert_eq!(id.domain(), [1; 16]);
    assert_eq!(id.generation(), 7);
    assert_eq!(id.sequence(), 19);
    assert_eq!(m.chopped_image_kind(), Some(ChoppedImageKind::Mixed));
    assert_eq!(m.exposure_duration_nanoseconds(), Some(123));
    let derived = SampleMetadata::new(20, 0).with_acquisition_identity(Some(id));
    assert_eq!(derived.sequence(), 20);
    assert_eq!(derived.acquisition_identity().unwrap().sequence(), 19);
    let changed = m.with_offset(0).with_terminal(true);
    assert_eq!(changed.acquisition_identity(), Some(id));
    assert_eq!(changed.chopped_image_kind(), m.chopped_image_kind());
    assert_eq!(changed.exposure_duration_nanoseconds(), Some(123));
    assert_eq!(
        m.with_exposure_duration_nanoseconds(None)
            .exposure_duration_nanoseconds(),
        None
    );
}

#[test]
fn ml_cancellation_flux_uses_the_qualified_reference_reduction() {
    let p = MlLlowfsPlan::new(ML_LLOWFS_MODEL)
        .unwrap()
        .with_parameters(&vec![0.0; ML_LLOWFS_PARAMETER_COUNT])
        .unwrap();
    let mut w = p.workspace();
    let mut input = vec![1.0; 400];
    input[0] = 16777216.0;
    input[399] = -16777216.0;
    let mut output = [71.0; 14];
    p.process(&mut output, &mut w, &input).unwrap();
    assert_eq!(output, [0.0; 14]);
}

#[test]
fn exposure_start_and_duration_are_independent_facts() {
    for clock in [
        SampleClock::Monotonic,
        SampleClock::Realtime,
        SampleClock::Tai,
        SampleClock::Model,
    ] {
        let start = SampleExposureStart::new(-42, clock);
        let m = SampleMetadata::new(9, 2).with_exposure_start(Some(start));
        assert_eq!(m.exposure_start(), Some(start));
        assert_eq!(m.exposure_duration_nanoseconds(), None);
        assert_eq!(start.nanoseconds(), -42);
        assert_eq!(start.clock(), clock);
        let duration_only = m
            .with_exposure_start(None)
            .with_exposure_duration_nanoseconds(core::num::NonZeroU64::new(u64::MAX));
        assert_eq!(duration_only.exposure_start(), None);
        assert_eq!(
            duration_only.exposure_duration_nanoseconds(),
            Some(u64::MAX)
        );
    }
}

#[test]
fn compact_metadata_preserves_unsigned_reference_and_independent_classifications() {
    let empty = SampleMetadata::new(19, 0);
    assert_eq!(empty.reference_timestamp(), None);
    assert_eq!(empty.trigger_state(), None);
    assert_eq!(empty.chopped_image_kind(), None);
    let reference = SampleReferenceTimestamp::new(u64::MAX - 1, Some(0), SampleClock::Tai).unwrap();
    assert_eq!(reference.nanoseconds(), u64::MAX - 1);
    assert_eq!(reference.duration_nanoseconds(), Some(0));
    assert_eq!(reference.clock(), SampleClock::Tai);
    assert_eq!(
        SampleReferenceTimestamp::new(u64::MAX, None, SampleClock::Model),
        Err(SampleReferenceTimestampError::Timestamp)
    );
    assert_eq!(
        SampleReferenceTimestamp::new(1, Some(u64::MAX), SampleClock::Model),
        Err(SampleReferenceTimestampError::Duration)
    );
    assert_eq!(
        SampleReferenceTimestamp::new(0, None, SampleClock::Monotonic)
            .unwrap()
            .duration_nanoseconds(),
        None
    );
    for optical in [
        ChoppedImageKind::Absent,
        ChoppedImageKind::Unfringed,
        ChoppedImageKind::Fringed,
        ChoppedImageKind::Mixed,
    ] {
        for electrical in [
            SampleTriggerState::Absent,
            SampleTriggerState::Low,
            SampleTriggerState::High,
            SampleTriggerState::Mixed,
        ] {
            let m = empty
                .with_reference_timestamp(Some(reference))
                .with_chopped_image_kind(Some(optical))
                .with_trigger_state(Some(electrical));
            assert_eq!(m.chopped_image_kind(), Some(optical));
            assert_eq!(m.trigger_state(), Some(electrical));
            assert_eq!(m.reference_timestamp(), Some(reference));
            assert_eq!(
                m.trigger_high(),
                match electrical {
                    SampleTriggerState::Low => Some(false),
                    SampleTriggerState::High => Some(true),
                    _ => None,
                }
            );
            assert_eq!(
                m.with_trigger_state(None).chopped_image_kind(),
                Some(optical)
            );
            assert_eq!(
                m.with_chopped_image_kind(None).trigger_state(),
                Some(electrical)
            );
        }
    }
    assert_eq!(
        [
            SampleClock::Monotonic as u32,
            SampleClock::Realtime as u32,
            SampleClock::Tai as u32,
            SampleClock::Model as u32
        ],
        [1, 2, 3, 4]
    );
}

#[test]
fn ml_topology_validates_layer_sequence_and_storage_bounds() {
    use MlLlowfsActivation::Identity;
    use MlLlowfsLayer::{Convolution, Dense, Flatten, MaxPool};

    let dense = Dense {
        outputs: 2,
        activation: Identity,
    };
    let convolution = Convolution {
        window: [3, 2],
        channels: 2,
        activation: Identity,
    };
    for (image, layers) in [
        ([0, 2], vec![Flatten, dense]),
        ([1, 1], vec![Flatten, dense]),
        ([2, 3], vec![]),
        ([2, 3], vec![dense]),
        ([2, 3], vec![Flatten, Flatten, dense]),
        ([2, 3], vec![Flatten]),
        (
            [2, 3],
            vec![
                Flatten,
                Dense {
                    outputs: 0,
                    activation: Identity,
                },
            ],
        ),
        ([2, 3], vec![convolution, Flatten, dense]),
        (
            [2, 3],
            vec![
                Convolution {
                    window: [2, 2],
                    channels: 0,
                    activation: Identity,
                },
                Flatten,
                dense,
            ],
        ),
        ([2, 3], vec![MaxPool { window: [0, 1] }, Flatten, dense]),
    ] {
        assert_eq!(
            MlLlowfsModel::new(image, &layers),
            Err(MlLlowfsError::Model)
        );
    }
    for (image, layers) in [
        ([usize::MAX, 2], vec![Flatten, dense]),
        (
            [2, 3],
            vec![
                Flatten,
                Dense {
                    outputs: usize::MAX,
                    activation: Identity,
                },
            ],
        ),
        (
            [2, 3],
            vec![
                Convolution {
                    window: [1, 1],
                    channels: usize::MAX,
                    activation: Identity,
                },
                Flatten,
                dense,
            ],
        ),
        (
            [2, 3],
            vec![
                Flatten,
                Dense {
                    outputs: u32::MAX as usize / 4,
                    activation: Identity,
                },
            ],
        ),
    ] {
        assert_eq!(
            MlLlowfsModel::new(image, &layers),
            Err(MlLlowfsError::Extent)
        );
    }
}

#[test]
fn ml_rectangular_topology_infers_with_column_major_weights() {
    use MlLlowfsActivation::{Identity, Relu, Tanh};
    use MlLlowfsLayer::{Convolution, Dense, Flatten, MaxPool};

    let model = MlLlowfsModel::new(
        [5, 7],
        &[
            Convolution {
                window: [2, 3],
                channels: 2,
                activation: Identity,
            },
            Convolution {
                window: [1, 1],
                channels: 2,
                activation: Tanh,
            },
            MaxPool { window: [3, 2] },
            Flatten,
            Dense {
                outputs: 2,
                activation: Relu,
            },
        ],
    )
    .unwrap();
    assert_eq!(model.mode_count(), 2);
    let mut parameters = [
        // Two 2×3 kernels and their biases.
        1.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, -0.5, 0.75, 0.0, 0.0, 0.0, 0.1, -0.3,
        // Two channel-mixing 1×1 kernels and their biases.
        0.8, -0.5, -0.4, 0.9, 0.2, -0.1,
        // The 1×2×2 pooled tensor feeds two dense outputs and biases.
        0.2, -1.0, 0.7, -0.5, -0.3, 0.25, 1.0, -0.7, 1.0, -1.0,
    ];
    assert_eq!(model.parameter_count(), parameters.len());
    let plan = MlLlowfsPlan::from_model(model);
    let mut workspace = plan.workspace();
    let pixels: [f32; 35] = core::array::from_fn(|i| (i + 1) as f32);
    let mut modes = [71.0; 2];
    assert_eq!(
        plan.process(&mut modes, &mut workspace, &pixels),
        Err(MlLlowfsError::ParametersMissing)
    );
    assert_eq!(modes, [71.0; 2]);

    let plan = plan.with_parameters(&parameters).unwrap();
    parameters.fill(f32::NAN);
    assert!(matches!(
        plan.with_parameters(&parameters[..13]),
        Err(MlLlowfsError::Parameters)
    ));
    assert!(matches!(
        plan.with_parameters(&parameters),
        Err(MlLlowfsError::Parameters)
    ));

    let deviation = (pixels
        .iter()
        .map(|&x| (f64::from(x) - 18.0).powi(2))
        .sum::<f64>()
        / 34.0)
        .sqrt();
    let pixel = |row: usize, col: usize| (f64::from(pixels[row * 7 + col]) - 18.0) / deviation;
    let mut pooled = [[f64::NEG_INFINITY; 2]; 2];
    // Stride matches the window, so the final convolution row and column are dropped.
    for row in 0..3 {
        for col in 0..4 {
            let left = pixel(row, col) + 0.25 * pixel(row + 1, col + 2) + 0.1;
            let right = -0.5 * pixel(row + 1, col) + 0.75 * pixel(row, col + 1) - 0.3;
            pooled[0][col / 2] = pooled[0][col / 2].max((0.8 * left - 0.5 * right + 0.2).tanh());
            pooled[1][col / 2] = pooled[1][col / 2].max((-0.4 * left + 0.9 * right - 0.1).tanh());
        }
    }
    let [[a, b], [c, d]] = pooled;
    let expected = [
        (0.2 * a + 0.7 * b - 0.3 * c + d + 1.0).max(0.0),
        (-a - 0.5 * b + 0.25 * c - 0.7 * d - 1.0).max(0.0),
    ];
    assert!(expected[0] > 0.0);
    assert_eq!(expected[1], 0.0);
    for (pixels, failure) in [
        ([f32::NAN; 35], MlLlowfsError::NonFiniteInput),
        ([0.0; 35], MlLlowfsError::InvalidFlux),
        ([1.0; 35], MlLlowfsError::InvalidStandardDeviation),
    ] {
        assert_eq!(
            plan.process(&mut modes, &mut workspace, &pixels),
            Err(failure)
        );
        assert_eq!(modes, [71.0; 2]);
    }
    for _ in 0..2 {
        plan.process(&mut modes, &mut workspace, &pixels).unwrap();
        for (actual, expected) in modes.into_iter().zip(expected) {
            assert!(
                (f64::from(actual) - expected).abs() <= 3e-7,
                "{actual} vs {expected}"
            );
        }
        workspace.reset();
    }
    let other = MlLlowfsPlan::new(ML_LLOWFS_MODEL).unwrap();
    assert_eq!(
        plan.process(&mut modes, &mut other.workspace(), &pixels),
        Err(MlLlowfsError::Extent)
    );
}

#[test]
fn ml_topology_rejects_nonfinite_modes_and_compensates_signed_flux() {
    use MlLlowfsActivation::{Identity, Relu};
    use MlLlowfsLayer::{Convolution, Dense, Flatten, MaxPool};

    let plan = |size, layers: &[MlLlowfsLayer], parameters| {
        MlLlowfsPlan::from_model(MlLlowfsModel::new(size, layers).unwrap())
            .with_parameters(parameters)
            .unwrap()
    };
    let dense = |activation| Dense {
        outputs: 1,
        activation,
    };
    let cancellation = plan(
        [2, 3],
        &[Flatten, dense(Identity)],
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    // Column-major normalization visits [1e8, 1, -1e8, 0, 0, 0].
    let mut modes = [71.0];
    cancellation
        .process(
            &mut modes,
            &mut cancellation.workspace(),
            &[1e8, -1e8, 0.0, 1.0, 0.0, 0.0],
        )
        .unwrap();
    assert!(modes[0] > 0.0);

    let relu = plan(
        [1, 2],
        &[Flatten, dense(Identity), dense(Relu)],
        &[-f32::MAX, f32::MAX, 0.0, 0.0, 1.0],
    );
    modes.fill(71.0);
    assert_eq!(
        relu.process(&mut modes, &mut relu.workspace(), &[1.0, 2.0]),
        Err(MlLlowfsError::NonFiniteOutput)
    );
    assert_eq!(modes, [71.0]);

    let conv = Convolution {
        window: [1, 1],
        channels: 1,
        activation: Identity,
    };
    let pool = plan(
        [1, 3],
        &[conv, conv, MaxPool { window: [1, 3] }, Flatten],
        &[f32::MAX, f32::MAX, 0.0, 2.0],
    );
    let mut workspace = pool.workspace();
    assert_eq!(
        pool.process(&mut modes, &mut workspace, &[1.0, 2.0, 3.0]),
        Err(MlLlowfsError::NonFiniteOutput)
    );
    assert_eq!(modes, [71.0]);
    pool.process(&mut modes, &mut workspace, &[1.0, 3.0, 2.0])
        .unwrap();
    assert_eq!(modes, [2.0]);
}
