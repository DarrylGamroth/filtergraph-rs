use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, AlgorithmOutput, DeclarationParameterError,
    DeclarationProcessError, PdmFeedbackToVdmError, PdmFeedbackToVdmF32,
    PdmFeedbackToVdmF32Configuration, PdmProjectionError, PreparedAlgorithm,
};
use serde_json::{Map, Value, json};
use toml::Table;

type Feedback = PreparedAlgorithm<PdmFeedbackToVdmF32>;

fn process(
    prepared: &mut Feedback,
    frame: &[f32],
    output: &mut [f32],
) -> Result<(), DeclarationProcessError<PdmFeedbackToVdmError>> {
    prepared
        .process(
            &[AlgorithmInput::from(frame)],
            &mut [AlgorithmOutput::from(output)],
        )
        .map(|_| ())
}

pub(super) fn run(sparse_feedback_float_mode: bool) -> Value {
    let fixture: Table = toml::from_str(include_str!("pdm_sparse_feedback.toml")).unwrap();
    let extent = fixture["extent"].as_integer().unwrap() as usize;
    let coefficients: Vec<f32> = fixture["coefficients"].clone().try_into().unwrap();
    let first_column: Vec<f32> = fixture["first_column"].clone().try_into().unwrap();
    let mut projection = vec![0.0; extent * extent];
    for (index, row) in projection.chunks_exact_mut(extent).enumerate() {
        let source_row = index % coefficients.len();
        row.fill(coefficients[source_row]);
        row[0] = first_column[source_row];
    }
    let diagonal = |scale| {
        let mut values = vec![0.0; extent * extent];
        for index in 0..extent {
            values[index * (extent + 1)] = scale;
        }
        values
    };
    let identity = diagonal(1.0);
    let scaled_pdm = diagonal(fixture["pdm_scale"].as_float().unwrap() as f32);
    let replacement_scale = fixture["replacement_scale"].as_float().unwrap() as f32;
    let replacement: Vec<_> = projection
        .iter()
        .map(|value| value * replacement_scale)
        .collect();
    let rounding = &fixture["rounding"];
    let divisors: Vec<f32> = rounding["coefficient_divisors"].clone().try_into().unwrap();
    let mut rounding_projection = vec![0.0; extent * extent];
    for (index, row) in rounding_projection.chunks_exact_mut(extent).enumerate() {
        for (column, coefficient) in row.iter_mut().enumerate() {
            *coefficient = (column % 11 + 1) as f32 / divisors[index % divisors.len()];
        }
    }
    let mut rounding_frame = vec![0.0; extent];
    let weight_divisor = rounding["weight_divisor"].as_integer().unwrap() as f32;
    let stride = rounding["stride"].as_integer().unwrap() as usize;
    for index in 0..rounding["count"].as_integer().unwrap() as usize {
        rounding_frame[index * stride] = (index + 1) as f32 / weight_divisor;
    }
    let parameter = |name| {
        PdmFeedbackToVdmF32::PORTS
            .iter()
            .position(|port| port.name() == name)
            .unwrap()
    };
    let active_port = parameter("full-to-active");
    let pdm_port = parameter("pdm-to-vdm");
    let frames: Vec<_> = fixture["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let mut frame = vec![0.0; extent];
            let start = case["start"].as_integer().unwrap() as usize;
            let count = case["count"].as_integer().unwrap() as usize;
            frame[start..start + count].fill(case["weight"].as_float().unwrap() as f32);
            (case["name"].as_str().unwrap(), frame)
        })
        .collect();
    let one = &frames.iter().find(|(name, _)| *name == "one").unwrap().1;
    let mut results = Map::new();
    results.insert(
        "rounding-float-mode".into(),
        json!(sparse_feedback_float_mode),
    );
    for (mode, sparse_feedback) in [
        ("default", None),
        ("dense", Some(false)),
        ("sparse", Some(true)),
    ] {
        let mut config = json!({
            "active_vdm_count": extent,
            "full_vdm_count": extent,
            "physical_actuator_count": extent,
        });
        if let Some(enabled) = sparse_feedback {
            config["sparse_feedback"] = json!(enabled);
        }
        let configuration: PdmFeedbackToVdmF32Configuration =
            serde_json::from_value(config).unwrap();
        let mut prepared = PdmFeedbackToVdmF32::prepare(configuration).unwrap();
        let mut output = vec![71.0; extent];
        let mut invalid_input = one.clone();
        invalid_input[extent - 1] = f32::NAN;
        assert!(matches!(
            process(&mut prepared, &one[1..], &mut output),
            Err(DeclarationProcessError::Port(_))
        ));
        assert_eq!(
            process(&mut prepared, &invalid_input, &mut output),
            Err(DeclarationProcessError::Algorithm(
                PdmFeedbackToVdmError::NonFiniteInput
            ))
        );
        assert!(output.iter().all(|&value| value == 71.0));

        let replace = |prepared: &mut Feedback, port, calibration: &[f32]| {
            prepared
                .replace_parameter(port, AlgorithmInput::from(calibration))
                .unwrap()
                .unwrap();
        };
        let mut outputs = Map::new();
        process(&mut prepared, one, &mut output).unwrap();
        outputs.insert("without-calibration".into(), json!(output));
        replace(&mut prepared, active_port, &projection);
        replace(&mut prepared, pdm_port, &scaled_pdm);
        process(&mut prepared, one, &mut output).unwrap();
        outputs.insert("nonidentity-pdm".into(), json!(output));
        replace(&mut prepared, pdm_port, &identity);
        for (name, frame) in &frames {
            process(&mut prepared, frame, &mut output).unwrap();
            outputs.insert((*name).into(), json!(output));
        }
        assert_eq!(
            process(&mut prepared, &vec![f32::MAX; extent], &mut output),
            Err(DeclarationProcessError::Algorithm(
                PdmFeedbackToVdmError::NonFiniteOutput
            ))
        );

        replace(&mut prepared, active_port, &replacement);
        process(&mut prepared, one, &mut output).unwrap();
        outputs.insert("replacement".into(), json!(output));
        for (port, calibration) in [(active_port, &replacement), (pdm_port, &identity)] {
            assert!(matches!(
                prepared
                    .replace_parameter(port, AlgorithmInput::from(&calibration[1..]))
                    .unwrap(),
                Err(DeclarationParameterError::Algorithm(
                    PdmProjectionError::ProjectionExtent
                ))
            ));
            process(&mut prepared, one, &mut output).unwrap();
            assert_eq!(json!(output), outputs["replacement"]);
            let mut invalid = calibration.clone();
            invalid[0] = f32::INFINITY;
            assert!(matches!(
                prepared
                    .replace_parameter(port, AlgorithmInput::from(invalid.as_slice()))
                    .unwrap(),
                Err(DeclarationParameterError::Algorithm(
                    PdmProjectionError::NonFiniteConfiguration
                ))
            ));
            process(&mut prepared, one, &mut output).unwrap();
            assert_eq!(json!(output), outputs["replacement"]);
        }

        // A row selection must reject overflow even though it would gather
        // only the first full-coordinate value.
        let mut selector = vec![0.0; extent * extent];
        for row in selector.chunks_exact_mut(extent) {
            row[0] = 1.0;
        }
        replace(&mut prepared, active_port, &selector);
        replace(&mut prepared, pdm_port, &scaled_pdm);
        let mut overflow = one.clone();
        overflow[extent - 1] = f32::MAX;
        assert_eq!(
            process(&mut prepared, &overflow, &mut output),
            Err(DeclarationProcessError::Algorithm(
                PdmFeedbackToVdmError::NonFiniteOutput
            )),
            "{mode}: row selection hid overflow in an unselected full VDM coordinate"
        );
        process(&mut prepared, one, &mut output).unwrap();
        outputs.insert("row-selection".into(), json!(output));
        replace(&mut prepared, pdm_port, &identity);
        replace(&mut prepared, active_port, &rounding_projection);
        process(&mut prepared, &rounding_frame, &mut output).unwrap();
        outputs.insert("rounding".into(), json!(output[..divisors.len()]));
        results.insert(mode.into(), json!(outputs));
    }
    json!(results)
}
