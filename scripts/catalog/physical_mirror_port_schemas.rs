use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, AlgorithmOutput, PdmFeedbackToVdmF32, PdmSystemFlatF32,
    PreparedAlgorithm, VdmShapeOffsetF32, VdmToPdmF32,
};
use serde_json::{Map, Value, json};
use toml::Table;

fn prepare<D: AlgorithmDeclaration>(
    config: Value,
) -> Result<PreparedAlgorithm<D>, D::PreparationError>
where
    for<'de> D::Configuration: filtergraph_algorithms::__private::Deserialize<'de>,
{
    AlgorithmDeclaration::prepare(serde_json::from_value(config).unwrap())
}

fn schemas<D: AlgorithmDeclaration>(prepared: &PreparedAlgorithm<D>) -> Value {
    json!(
        prepared
            .formats()
            .iter()
            .map(|format| format.schema())
            .collect::<Vec<_>>()
    )
}

pub(super) fn run() -> Value {
    let fixture: Table = toml::from_str(include_str!("physical_mirror_port_schemas.toml")).unwrap();
    let requested: Vec<String> = fixture["requested"].clone().try_into().unwrap();
    let feedback: Vec<String> = fixture["feedback"].clone().try_into().unwrap();
    let command: Vec<f32> = fixture["requested_command"].clone().try_into().unwrap();
    let flat: Vec<f32> = fixture["system_flat"].clone().try_into().unwrap();
    let dimensions = json!({
        "active_vdm_count": 2, "full_vdm_count": 3, "physical_actuator_count": 3,
    });
    let flat_dimensions = json!({"actuator_count": 3});
    let mut results = Map::new();
    for (case, selection) in [
        ("omitted", None),
        ("null", None),
        ("legacy", Some(0)),
        ("metres", Some(1)),
        ("native", Some(2)),
    ] {
        let mut projection_config = dimensions.clone();
        let mut feedback_config = dimensions.clone();
        let mut flat_config = flat_dimensions.clone();
        if case != "omitted" {
            let requested = selection.map(|index| &requested[index]);
            projection_config["requested_schema"] = json!(requested);
            flat_config["requested_schema"] = json!(requested);
            feedback_config["feedback_schema"] = json!(selection.map(|index| &feedback[index]));
        }
        let projection = prepare::<VdmToPdmF32>(projection_config.clone()).unwrap();
        let offset = prepare::<VdmShapeOffsetF32>(projection_config).unwrap();
        let feedback_projection = prepare::<PdmFeedbackToVdmF32>(feedback_config).unwrap();
        let mut system_flat = prepare::<PdmSystemFlatF32>(flat_config).unwrap();
        let expected_requested = &requested[selection.unwrap_or(0)];
        assert_eq!(projection.formats()[1].schema(), expected_requested);
        assert_eq!(offset.formats()[2].schema(), expected_requested);
        assert_eq!(offset.formats()[3].schema(), expected_requested);
        assert_eq!(system_flat.formats()[0].schema(), expected_requested);
        assert_eq!(system_flat.formats()[1].schema(), expected_requested);
        assert_eq!(
            feedback_projection.formats()[0].schema(),
            &feedback[selection.unwrap_or(0)]
        );

        let flat_port = PdmSystemFlatF32::PORTS
            .iter()
            .position(|port| port.name() == "system-flat")
            .unwrap();
        system_flat
            .replace_parameter(flat_port, AlgorithmInput::from(flat.as_slice()))
            .unwrap()
            .unwrap();
        let mut output = [0.0_f32; 3];
        system_flat
            .process(
                &[AlgorithmInput::from(command.as_slice())],
                &mut [AlgorithmOutput::from(output.as_mut_slice())],
            )
            .unwrap();
        assert_eq!(output, [1.5, -1.0, 1.5]);
        results.insert(
            case.into(),
            json!({
                "vdm-to-pdm": schemas(&projection),
                "vdm-shape-offset": schemas(&offset),
                "pdm-system-flat": schemas(&system_flat),
                "pdm-feedback-to-vdm": schemas(&feedback_projection),
                "flat-output": output,
            }),
        );
    }

    for (bad_requested, bad_feedback) in [
        (feedback[1].as_str(), requested[2].as_str()),
        (
            "pipewireao/custom-mirror-command-f32/1",
            "pipewireao/custom-mirror-feedback-f32/1",
        ),
        ("", ""),
    ] {
        let mut projection_config = dimensions.clone();
        projection_config["requested_schema"] = json!(bad_requested);
        let mut feedback_config = dimensions.clone();
        feedback_config["feedback_schema"] = json!(bad_feedback);
        let mut flat_config = flat_dimensions.clone();
        flat_config["requested_schema"] = json!(bad_requested);
        assert!(prepare::<VdmToPdmF32>(projection_config.clone()).is_err());
        assert!(prepare::<VdmShapeOffsetF32>(projection_config).is_err());
        assert!(prepare::<PdmSystemFlatF32>(flat_config).is_err());
        assert!(prepare::<PdmFeedbackToVdmF32>(feedback_config).is_err());
    }
    json!(results)
}
