use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, ArrayLayout, DeclarationProcessError, MlLlowfsError,
    MlLlowfsF32, MlLlowfsF32Configuration, PreparedAlgorithm,
};
use serde_json::{Map, Value, json};

fn check_rejection(
    prepared: &mut PreparedAlgorithm<MlLlowfsF32>,
    crop: &[f32],
    reason: MlLlowfsError,
) {
    let mut modes = [42.0; 3];
    assert_eq!(
        MlLlowfsF32::process(prepared, crop, &mut modes),
        Err(DeclarationProcessError::Algorithm(reason)),
    );
    assert_eq!(modes, [42.0; 3]);
}

pub(super) fn run() -> Value {
    let fixture: toml::Table = toml::from_str(include_str!("ml_llowfs_topology.toml")).unwrap();
    let config: MlLlowfsF32Configuration = fixture["configuration"].clone().try_into().unwrap();
    let mut prepared = <MlLlowfsF32 as AlgorithmDeclaration>::prepare(config).unwrap();
    let formats: Vec<_> = prepared
        .formats()
        .iter()
        .map(|format| {
            assert_eq!(format.layout(), ArrayLayout::RowMajor);
            json!({"shape": format.shape(), "schema": format.schema()})
        })
        .collect();

    let parameter_port = MlLlowfsF32::PORTS
        .iter()
        .position(|port| port.name() == "model-parameters")
        .unwrap();
    let parameter_count = prepared.formats()[parameter_port].elements() as i32;
    let weights = |seed| {
        (0..parameter_count)
            .map(|i| ((i * i + 7 * i + seed * (i + 3)) % 67 - 33) as f32 / 64.0)
            .collect::<Vec<_>>()
    };
    // Pack the same logical crop as Julia using the Rust declaration's row-major layout.
    let crop = |seed| {
        (0..8)
            .flat_map(|r| {
                (0..13).map(move |c| {
                    (1 + (17 * r + 11 * c + 7 * r * c + seed * (r + 2 * c)) % 79) as f32
                })
            })
            .collect::<Vec<_>>()
    };
    let crop_a = crop(1);
    let crop_b = crop(5);
    let mut outputs = Map::new();
    let mut record = |name: &str, prepared: &mut PreparedAlgorithm<MlLlowfsF32>, crop| {
        let mut modes = [42.0; 3];
        MlLlowfsF32::process(prepared, crop, &mut modes).unwrap();
        assert!(
            modes.iter().all(|mode| mode.is_finite()),
            "{name}: {modes:?}"
        );
        outputs.insert(name.into(), json!(modes));
    };

    check_rejection(&mut prepared, &crop_a, MlLlowfsError::ParametersMissing);
    let mut parameters = weights(2);
    prepared
        .replace_parameter(parameter_port, AlgorithmInput::from(parameters.as_slice()))
        .unwrap()
        .unwrap();
    parameters.fill(0.0);
    record("first-crop", &mut prepared, &crop_a);
    record("second-crop", &mut prepared, &crop_b);

    parameters[0] = f32::NAN;
    for bad in [&parameters[1..], parameters.as_slice()] {
        assert!(
            prepared
                .replace_parameter(parameter_port, AlgorithmInput::from(bad))
                .unwrap()
                .is_err()
        );
    }
    record("after-rejected-parameters", &mut prepared, &crop_a);

    let parameters = weights(9);
    prepared
        .replace_parameter(parameter_port, AlgorithmInput::from(parameters.as_slice()))
        .unwrap()
        .unwrap();
    record("new-parameters", &mut prepared, &crop_a);
    for (value, reason) in [
        (f32::NAN, MlLlowfsError::NonFiniteInput),
        (0.0, MlLlowfsError::InvalidFlux),
        (1.0, MlLlowfsError::InvalidStandardDeviation),
    ] {
        check_rejection(&mut prepared, &[value; 8 * 13], reason);
    }
    record("after-rejected-crops", &mut prepared, &crop_b);
    prepared.reset();
    record("after-reset", &mut prepared, &crop_a);

    json!({"formats": formats, "outputs": outputs})
}
