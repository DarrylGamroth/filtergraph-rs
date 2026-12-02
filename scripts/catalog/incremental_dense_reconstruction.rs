use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, DeclarationProcessError,
    IncrementalDenseReconstructionError as Error, IncrementalDenseReconstructionProcessError,
    IncrementalDenseReconstructorF32, NativeProcessError, SampleAcquisitionIdentity,
    SampleMetadata,
};
use serde_json::{Map, Value, json};
use std::num::NonZeroU64;
use toml::Table;

type Declaration = IncrementalDenseReconstructorF32;

fn values(fixture: &Table, name: &str) -> Vec<f32> {
    fixture[name].clone().try_into().unwrap()
}

fn sample(step: &Table) -> Option<SampleMetadata> {
    let sequence = step.get("sequence")?.as_integer().unwrap() as u64;
    let offset = step.get("offset").map_or(0, |v| v.as_integer().unwrap()) as u32;
    let terminal = step.get("terminal").is_some_and(|v| v.as_bool().unwrap());
    let acquisition = step.get("acquisition").map(|v| {
        SampleAcquisitionIdentity::new([1; 16], 7, v.as_integer().unwrap() as u64).unwrap()
    });
    let exposure = step
        .get("exposure")
        .map(|v| NonZeroU64::new(v.as_integer().unwrap() as u64).unwrap());
    Some(
        SampleMetadata::new(sequence, offset)
            .with_terminal(terminal)
            .with_acquisition_identity(acquisition)
            .with_exposure_duration_nanoseconds(exposure),
    )
}

pub(super) fn run() -> Value {
    let trace: Table =
        toml::from_str(include_str!("incremental_dense_reconstruction.toml")).unwrap();
    let dense: Table = toml::from_str(include_str!("reconstructor_storage.toml")).unwrap();
    let frame = values(&dense, "input");
    let replacement = values(&dense, "replacement");
    let mut config = json!({
        "measurement_count": 4,
        "measurement_block_capacity": 3,
        "blocks_per_sample": 3,
        "reconstructed_count": 3,
        "initial_reconstructor": values(&dense, "initial"),
        "measurements_schema": "ao.measurements/1",
        "column_indices_schema": "ao.measurement-columns/1",
        "measurement_count_schema": "ao.measurement-count/1",
        "reconstructed_schema": "ao.controller-residual-error/1",
        "reconstructor_schema": "ao.reconstructor/1",
    });
    let parameter_port = Declaration::PORTS
        .iter()
        .position(|port| port.name() == "reconstructor")
        .unwrap();
    let mut results = Map::new();
    for (name, storage) in [
        ("default", None),
        ("fp32", Some("fp32")),
        ("fp16", Some("fp16")),
    ] {
        if let Some(storage) = storage {
            config["coefficient_storage"] = json!(storage);
        }
        let mut prepared =
            Declaration::prepare(serde_json::from_value(config.clone()).unwrap()).unwrap();
        let mut output = [71.0, 72.0, 73.0];
        let mut steps = Map::new();
        for step in trace["steps"].as_array().unwrap() {
            let step = step.as_table().unwrap();
            let name = step["name"].as_str().unwrap();
            let status = match step.get("action").and_then(|v| v.as_str()) {
                Some("reset") => {
                    prepared.reset();
                    "reset"
                }
                Some("replace") => {
                    let mut source = replacement.clone();
                    prepared
                        .replace_parameter(parameter_port, AlgorithmInput::from(source.as_slice()))
                        .unwrap()
                        .unwrap();
                    source.fill(0.0);
                    "replace"
                }
                Some("reject-replacement") => {
                    let mut invalid = replacement.clone();
                    invalid[0] = f32::INFINITY;
                    assert!(
                        prepared
                            .replace_parameter(
                                parameter_port,
                                AlgorithmInput::from(invalid.as_slice())
                            )
                            .unwrap()
                            .is_err()
                    );
                    "reject-replacement"
                }
                None => {
                    let mut measurements = [f32::NAN; 3];
                    let mut columns = [u32::MAX; 3];
                    let valid = trace["blocks"][step["block"].as_str().unwrap()]
                        .as_array()
                        .unwrap();
                    for (index, column) in valid.iter().enumerate() {
                        let column = column.as_integer().unwrap() as usize;
                        columns[index] = column as u32;
                        measurements[index] = frame[column];
                    }
                    let count = step
                        .get("count")
                        .map_or(valid.len() as u32, |v| v.as_integer().unwrap() as u32);
                    let sample = sample(step);
                    match Declaration::process_with_metadata(
                        &mut prepared,
                        &[sample, None, None],
                        &measurements,
                        &columns,
                        &[count],
                        &mut output,
                    ) {
                        Ok(result) if result.is_complete() => {
                            let metadata = result.metadata().unwrap();
                            assert_eq!(
                                metadata,
                                sample
                                    .unwrap()
                                    .with_offset(0)
                                    .with_terminal(true)
                                    .with_discontinuity(metadata.is_discontinuous())
                                    .with_corrupted(false),
                                "{name}"
                            );
                            if metadata.is_discontinuous() {
                                "published-discontinuous"
                            } else {
                                "published"
                            }
                        }
                        Ok(_) => "deferred",
                        Err(NativeProcessError::Process(DeclarationProcessError::Algorithm(
                            error,
                        ))) => {
                            use IncrementalDenseReconstructionProcessError::{
                                Algorithm, MissingSampleMetadata,
                            };
                            match error {
                                MissingSampleMetadata => "missing-metadata",
                                Algorithm(Error::CountOutOfRange) => "count-out-of-range",
                                Algorithm(Error::DuplicateColumn) => "duplicate-column",
                                Algorithm(Error::IncompleteSample) => "incomplete-sample",
                                _ => panic!("{name}: {error:?}"),
                            }
                        }
                        Err(error) => panic!("{name}: {error:?}"),
                    }
                }
                action => panic!("{name}: unknown action {action:?}"),
            };
            steps.insert(name.into(), json!({"status": status, "output": output}));
        }
        results.insert(name.into(), json!(steps));
    }
    json!(results)
}
