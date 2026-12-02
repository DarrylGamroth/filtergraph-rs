use filtergraph_algorithms::{
    AlgorithmDeclaration, ArrayLayout, ChoppedDetectorDifferenceF32 as Declaration,
    ChoppedDetectorDifferenceF32Configuration, ChoppedImageDifferenceError, ChoppedImageKind,
    DeclarationProcessError, NativeProcessError, PreparedAlgorithm, SampleAcquisitionIdentity,
    SampleClock, SampleExposureStart, SampleMetadata, SampleReferenceTimestamp, SampleTriggerState,
};
use serde_json::{Map, Value, json};
use std::num::NonZeroU64;
use toml::Table;

fn sample(step: &Table) -> Option<SampleMetadata> {
    if step.get("metadata").and_then(|value| value.as_bool()) == Some(false) {
        return None;
    }
    let number = |key, default| {
        step.get(key)
            .map_or(default, |value| value.as_integer().unwrap())
    };
    let flag = |key| step.get(key).is_some_and(|value| value.as_bool().unwrap());
    let kind = step.get("kind").map(|value| match value.as_str().unwrap() {
        "fringed" => ChoppedImageKind::Fringed,
        "unfringed" => ChoppedImageKind::Unfringed,
        "mixed" => ChoppedImageKind::Mixed,
        "absent" => ChoppedImageKind::Absent,
        name => panic!("unknown optical role {name}"),
    });
    let identity = step.get("acquisition").map(|value| {
        SampleAcquisitionIdentity::new(
            [number("domain", 1) as u8; 16],
            number("generation", 1) as u64,
            value.as_str().unwrap().parse().unwrap(),
        )
        .unwrap()
    });
    Some(
        SampleMetadata::new(number("publication", 0) as u64, 2)
            .with_timestamp_nanoseconds(Some(823))
            .with_discontinuity(flag("discontinuity"))
            .with_corrupted(flag("corrupted"))
            .with_acquisition_identity(identity)
            .with_exposure_duration_nanoseconds(NonZeroU64::new(number("duration", 17) as u64))
            .with_chopped_image_kind(kind)
            .with_trigger_state(Some(SampleTriggerState::High))
            .with_exposure_start(Some(SampleExposureStart::new(-40, SampleClock::Model)))
            .with_reference_timestamp(Some(
                SampleReferenceTimestamp::new(350, Some(6), SampleClock::Realtime).unwrap(),
            )),
    )
}

pub(super) fn run() -> Value {
    let fixture: Table = toml::from_str(include_str!("chopped_detector_difference.toml")).unwrap();
    let config: ChoppedDetectorDifferenceF32Configuration =
        fixture["configuration"].clone().try_into().unwrap();
    let (rows, columns) = config.image_size;
    let mut prepared = <Declaration as AlgorithmDeclaration>::prepare(config).unwrap();
    let formats: Vec<_> = prepared
        .formats()
        .iter()
        .map(|format| {
            assert_eq!(format.layout(), ArrayLayout::RowMajor);
            json!({"shape": format.shape(), "schema": format.schema()})
        })
        .collect();
    let requirements = prepared.required_sample_metadata(0);
    let mut difference = vec![99.0; rows * columns];
    let mut pair_status = [99];
    let mut steps = Map::new();
    for step in fixture["trace"]["steps"].as_array().unwrap() {
        let step = step.as_table().unwrap();
        let name = step["name"].as_str().unwrap();
        let outcome = match step.get("action").and_then(|value| value.as_str()) {
            Some("reset") => {
                prepared.reset();
                "reset"
            }
            Some("recover") => {
                let (plan, mut workspace, formats) = prepared.into_parts();
                workspace.recover();
                prepared = PreparedAlgorithm::new(plan, workspace, formats);
                "recover"
            }
            None => {
                let image = fixture["images"][step["image"].as_str().unwrap()]
                    .clone()
                    .try_into::<Vec<Vec<f32>>>()
                    .unwrap();
                assert_eq!(image.len(), rows);
                assert!(image.iter().all(|row| row.len() == columns));
                let image: Vec<_> = image.into_iter().flatten().collect();
                let sample = sample(step);
                match Declaration::process_with_metadata(
                    &mut prepared,
                    &[sample],
                    &image,
                    &mut difference,
                    &mut pair_status,
                ) {
                    Ok(result) => {
                        assert!(result.is_complete(), "{name}");
                        assert_eq!(
                            result.metadata().unwrap(),
                            sample
                                .unwrap()
                                .with_trigger_state(None)
                                .with_chopped_image_kind(None)
                                .with_exposure_start(None)
                                .with_reference_timestamp(None)
                                .with_corrupted(false),
                            "{name}",
                        );
                        "published"
                    }
                    Err(NativeProcessError::Process(DeclarationProcessError::Algorithm(error))) => {
                        match error {
                            ChoppedImageDifferenceError::MetadataMissing => "metadata-missing",
                            ChoppedImageDifferenceError::TriggerMissing => "trigger-missing",
                            ChoppedImageDifferenceError::SequenceInvalid => "sequence-invalid",
                            ChoppedImageDifferenceError::ExposureMismatch => "exposure-mismatch",
                            _ => panic!("{name}: {error:?}"),
                        }
                    }
                    Err(error) => panic!("{name}: {error:?}"),
                }
            }
            action => panic!("{name}: unknown action {action:?}"),
        };
        let pixels: Vec<Vec<_>> = difference
            .chunks_exact(columns)
            .map(|row| {
                row.iter()
                    .map(|value| {
                        if value.is_nan() {
                            json!("nan")
                        } else {
                            json!(value)
                        }
                    })
                    .collect()
            })
            .collect();
        steps.insert(
            name.into(),
            json!({"outcome": outcome, "pair_status": pair_status[0], "difference": pixels}),
        );
    }
    json!({"formats": formats, "required_metadata": requirements, "steps": steps})
}
