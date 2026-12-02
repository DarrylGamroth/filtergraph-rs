use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, AlgorithmOutput, DeclarationProcessError, GemvError,
    PreparedAlgorithm, PreparedGemvError, SccReconstructorF32, SccReconstructorF32Configuration,
    ShackHartmannReconstructorF32, ShackHartmannReconstructorF32Configuration,
    schemas::CONTROLLER_RESIDUAL_ERROR_V1,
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

    let mut calibration = values(fixture, "replacement");
    prepared
        .replace_parameter(parameter_port, AlgorithmInput::from(calibration.as_slice()))
        .unwrap()
        .unwrap();
    calibration.fill(0.0);
    process(&mut prepared, &frame, &mut output).unwrap();
    outputs.insert("replacement".into(), json!(output));

    calibration[1] = f32::INFINITY;
    for invalid in [&calibration[1..], calibration.as_slice()] {
        assert!(
            prepared
                .replace_parameter(parameter_port, AlgorithmInput::from(invalid))
                .unwrap()
                .is_err()
        );
    }
    process(&mut prepared, &frame, &mut output).unwrap();
    outputs.insert("after-rejected-replacement".into(), json!(output));
    assert!(matches!(
        process(&mut prepared, &[f32::MAX; 4], &mut output),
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
        "controller_coordinate_count": 3,
        "selected_pixel_count": 4,
    });
    let mut shwfs = json!({
        "reconstructed_count": 3,
        "subaperture_count": 2,
        "reconstructed_schema": CONTROLLER_RESIDUAL_ERROR_V1,
    });
    let scc_prepare = |config: &Value| {
        let configuration: SccReconstructorF32Configuration =
            serde_json::from_value(config.clone()).expect(SccReconstructorF32::NAME);
        SccReconstructorF32::prepare(configuration)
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
                (SccReconstructorF32::NAME): exercise(&fixture, scc_prepare(&scc).unwrap(), scc_without_initial),
                (ShackHartmannReconstructorF32::NAME): exercise(&fixture, shwfs_prepare(&shwfs).unwrap(), shwfs_without_initial),
            }),
        );
    }
    for storage in ["structured-fp32", "bf16"] {
        scc["coefficient_storage"] = json!(storage);
        shwfs["coefficient_storage"] = json!(storage);
        outputs.insert(
            format!("reject-{storage}"),
            json!(scc_prepare(&scc).is_err() && shwfs_prepare(&shwfs).is_err()),
        );
    }
    json!(outputs)
}
