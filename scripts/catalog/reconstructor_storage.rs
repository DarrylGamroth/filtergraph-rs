use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, AlgorithmOutput, DeclarationParameterError,
    DeclarationProcessError, DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration,
    GemvError, PreparedAlgorithm, PreparedGemvError, PyramidPupilReconstructorF32,
    PyramidPupilReconstructorF32Configuration, ShackHartmannReconstructorF32,
    ShackHartmannReconstructorF32Configuration, schemas::CONTROLLER_RESIDUAL_ERROR_V1,
};
use serde_json::{Map, Value, json};
use toml::Table;

fn values(fixture: &Table, name: &str) -> Vec<f32> {
    fixture[name].clone().try_into().unwrap()
}

fn exercise<D>(
    fixture: &Table,
    mut prepared: PreparedAlgorithm<D>,
    mut without_initial: PreparedAlgorithm<D>,
) -> Value
where
    D: AlgorithmDeclaration<
            ParameterError = PreparedGemvError,
            ProcessError = DeclarationProcessError<GemvError>,
        >,
{
    let parameter_port = D::PORTS
        .iter()
        .position(|port| port.name() == "reconstructor")
        .unwrap();
    let frame = values(fixture, "input");
    let small_frame = fixture.get("small_input_scale").map(|value| {
        let scale = value.as_float().unwrap() as f32;
        frame.iter().map(|value| value * scale).collect::<Vec<_>>()
    });
    let mut invalid_frame = frame.clone();
    invalid_frame[1] = f32::NAN;
    let mut output = [71.0; 3];
    let process = |prepared: &mut PreparedAlgorithm<D>, frame: &[f32], output: &mut [f32]| {
        prepared.process(
            &[AlgorithmInput::from(frame)],
            &mut [AlgorithmOutput::from(output)],
        )
    };
    assert!(process(&mut prepared, &frame[2..], &mut output).is_err());
    assert!(matches!(
        process(&mut prepared, &invalid_frame, &mut output),
        Err(DeclarationProcessError::Algorithm(
            GemvError::NonFiniteInput
        ))
    ));
    assert_eq!(output, [71.0; 3]);

    let mut outputs = Map::new();
    process(&mut without_initial, &frame, &mut output).unwrap();
    outputs.insert("without-initial-reconstructor".into(), json!(output));
    process(&mut prepared, &frame, &mut output).unwrap();
    outputs.insert("initial".into(), json!(output));
    if let Some(frame) = &small_frame {
        process(&mut prepared, frame, &mut output).unwrap();
        outputs.insert("initial-small".into(), json!(output));
    }

    let mut calibration = values(fixture, "replacement");
    prepared
        .replace_parameter(parameter_port, AlgorithmInput::from(calibration.as_slice()))
        .unwrap()
        .unwrap();
    calibration.fill(0.0);
    process(&mut prepared, &frame, &mut output).unwrap();
    outputs.insert("replacement".into(), json!(output));

    if let Some(frame) = &small_frame {
        process(&mut prepared, frame, &mut output).unwrap();
        outputs.insert("replacement-small".into(), json!(output));
    }

    assert!(
        prepared
            .replace_parameter(parameter_port, AlgorithmInput::from(&calibration[1..]))
            .unwrap()
            .is_err()
    );
    process(&mut prepared, &frame, &mut output).unwrap();
    assert_eq!(json!(output), outputs["replacement"]);
    calibration[1] = f32::INFINITY;
    assert!(matches!(
        prepared
            .replace_parameter(parameter_port, AlgorithmInput::from(calibration.as_slice()))
            .unwrap(),
        Err(DeclarationParameterError::Algorithm(
            PreparedGemvError::NonFiniteMatrix
        ))
    ));
    process(&mut prepared, &frame, &mut output).unwrap();
    outputs.insert("after-rejected-replacement".into(), json!(output));
    let overflowing_frame = vec![f32::MAX; frame.len()];
    assert!(matches!(
        process(&mut prepared, &overflowing_frame, &mut output),
        Err(DeclarationProcessError::Algorithm(
            GemvError::NonFiniteOutput
        ))
    ));
    json!(outputs)
}

pub(super) fn run() -> Value {
    let fixture: Table = toml::from_str(include_str!("reconstructor_storage.toml")).unwrap();
    let initial = json!(values(&fixture, "initial"));
    let mut scc = json!({
        "output_count": 3,
        "input_count": 4,
        "input_schema": filtergraph_algorithms::schemas::SCC_SELECTED_PIXEL_RESIDUALS_V1,
        "output_schema": CONTROLLER_RESIDUAL_ERROR_V1,
        "reconstructor_schema": filtergraph_algorithms::schemas::SCC_RECONSTRUCTOR_V1,
    });
    let mut shwfs = json!({
        "reconstructed_count": 3,
        "subaperture_count": 2,
        "reconstructed_schema": CONTROLLER_RESIDUAL_ERROR_V1,
    });
    let scc_prepare = |config: &Value| {
        let configuration: DenseVectorReconstructorF32Configuration =
            serde_json::from_value(config.clone()).expect(DenseVectorReconstructorF32::NAME);
        DenseVectorReconstructorF32::prepare(configuration)
    };
    let shwfs_prepare = |config: &Value| {
        let configuration: ShackHartmannReconstructorF32Configuration =
            serde_json::from_value(config.clone()).expect(ShackHartmannReconstructorF32::NAME);
        ShackHartmannReconstructorF32::prepare(configuration)
    };
    let mut outputs = Map::new();
    for (name, storage) in [
        ("default", None),
        ("fp16", Some("fp16")),
        ("fp32", Some("fp32")),
    ] {
        for config in [&mut scc, &mut shwfs] {
            if let Some(storage) = storage {
                config["coefficient_storage"] = json!(storage);
            }
            config["initial_reconstructor"] = json!([]);
        }
        assert!(scc_prepare(&scc).is_err());
        assert!(shwfs_prepare(&shwfs).is_err());
        for config in [&mut scc, &mut shwfs] {
            config["initial_reconstructor"] = Value::Null;
        }
        let scc_without_initial = scc_prepare(&scc).unwrap();
        let shwfs_without_initial = shwfs_prepare(&shwfs).unwrap();
        for config in [&mut scc, &mut shwfs] {
            config["initial_reconstructor"] = initial.clone();
        }
        outputs.insert(
            name.into(),
            json!({
                (DenseVectorReconstructorF32::NAME): exercise(&fixture, scc_prepare(&scc).unwrap(), scc_without_initial),
                (ShackHartmannReconstructorF32::NAME): exercise(&fixture, shwfs_prepare(&shwfs).unwrap(), shwfs_without_initial),
            }),
        );
    }
    for storage in ["structured-fp32", "bf16"] {
        scc["coefficient_storage"] = json!(storage);
        shwfs["coefficient_storage"] = json!(storage);
        outputs.insert(
            format!("check-{storage}"),
            json!(
                scc_prepare(&scc).is_err() == (storage == "bf16") && shwfs_prepare(&shwfs).is_err()
            ),
        );
    }
    outputs.insert("pupil".into(), pupil_results());
    json!(outputs)
}

fn pupil_results() -> Value {
    let fixture: Table = toml::from_str(include_str!("pupil_reconstructor_storage.toml")).unwrap();
    let initial = json!(values(&fixture, "initial"));
    let mut config = json!({
        "reconstructed_count": 3,
        "selected_pixel_count": 2,
        "reconstructed_schema": CONTROLLER_RESIDUAL_ERROR_V1,
    });
    let prepare = |config: &Value| {
        let configuration: PyramidPupilReconstructorF32Configuration =
            serde_json::from_value(config.clone()).unwrap_or_else(|error| {
                panic!(
                    "{} configuration: {error}",
                    PyramidPupilReconstructorF32::NAME
                )
            });
        PyramidPupilReconstructorF32::prepare(configuration)
    };
    let mut outputs = Map::new();
    for (name, storage) in [
        ("default", None),
        ("fp32", Some("fp32")),
        ("fp16", Some("fp16")),
        ("fp32-row-major", Some("fp32-row-major")),
    ] {
        if let Some(storage) = storage {
            config["coefficient_storage"] = json!(storage);
        }
        config["initial_reconstructor"] = json!([]);
        assert!(prepare(&config).is_err());
        config["initial_reconstructor"] = Value::Null;
        let without_initial = prepare(&config).unwrap();
        config["initial_reconstructor"] = initial.clone();
        outputs.insert(
            name.into(),
            exercise(&fixture, prepare(&config).unwrap(), without_initial),
        );
    }
    for storage in ["structured-fp32", "bf16"] {
        config["coefficient_storage"] = json!(storage);
        outputs.insert(
            format!("reject-{storage}"),
            json!(prepare(&config).is_err()),
        );
    }
    json!(outputs)
}
