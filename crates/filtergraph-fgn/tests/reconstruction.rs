//! Prepared block routes and projection state across exposure boundaries.
use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmProcessResult,
    ExecutionStrategy::{Auto, Materialized},
    IncrementalDenseReconstructorF32 as Indexed, PyramidMeasurementBlockF32 as Sensor,
    PyramidRowReconstructorF32 as Fused, SampleMetadata,
    schemas::*,
};
use filtergraph_fgn::reconstruction::prepare_reconstruction;
use serde_json::{Value, from_value, json};

fn graph() -> Value {
    json!({
        "nodes":[
            {"name":"measure","type":"ndarray","label":Sensor::NAME,"config":{
                "image_size":[2,2],"row_block_rows":1,"pupil_size":[1,1],
                "pupil_origins":[[1,0],[0,0],[1,1],[0,1]],"pupil_mask":[true],
                "measurements_schema":"test.measurements/1","column_indices_schema":"test.columns/1",
                "measurement_count_schema":"test.count/1"
            }},
            {"name":"project","type":"ndarray","label":"dense-vector-reconstructor-f32","config":{
                "input_count":4,"output_count":1,"input_schema":PYRAMID_RECONSTRUCTION_PIXELS_V1,
                "reconstructor_schema":PWFS_RECONSTRUCTOR_V1,"output_schema":CONTROLLER_RESIDUAL_ERROR_V1,
                "initial_reconstructor":[0.25,-0.125,0.0625,0.25]
            }}
        ],
        "links":[{"output":"measure:measurements","input":"project:ordered-input"}],
        "inputs":["measure:row-block"],"outputs":["project:output"]
    })
}

#[test]
fn prepared_routes_match_across_loss_recovery_and_reset() {
    let auto = prepare_reconstruction(graph(), Auto).unwrap();
    let split = prepare_reconstruction(graph(), Materialized).unwrap();
    assert_eq!(
        auto["inputs"],
        json!([{"name":"measure:row-block", "endpoint":"project:row-block"}])
    );
    assert_eq!(auto["nodes"][0]["label"], Fused::NAME);
    assert_eq!(auto["outputs"], split["outputs"]);
    assert_eq!(split["links"].as_array().unwrap().len(), 3);
    let mut fused =
        Fused::prepare(from_value(auto["nodes"][0]["config"].clone()).unwrap()).unwrap();
    let mut sensor =
        Sensor::prepare(from_value(split["nodes"][0]["config"].clone()).unwrap()).unwrap();
    let mut indexed =
        Indexed::prepare(from_value(split["nodes"][1]["config"].clone()).unwrap()).unwrap();
    assert_eq!(&sensor.formats()[1..4], &indexed.formats()[..3]);
    let (mut direct, mut separate) = ([-7.], [-7.]);
    for seq in 1..=8 {
        if seq == 5 {
            fused.reset();
            sensor.reset();
            indexed.reset();
        }
        for row in 0..2 {
            let id =
                filtergraph_algorithms::SampleAcquisitionIdentity::new([1; 16], 7, seq).unwrap();
            let publication = if seq == 7 { 10 + u64::from(row) } else { seq };
            let exposure = if seq == 6 { 1 + u64::from(row) } else { 1 };
            let sample = SampleMetadata::new(publication, row)
                .with_acquisition_identity(Some(id))
                .with_exposure_duration_nanoseconds(std::num::NonZeroU64::new(exposure))
                .with_terminal(row == 1)
                .with_corrupted(seq == 3 && row == 1);
            let input = [seq as f32 + row as f32, 2. + 2. * row as f32];
            let previous = direct;
            let actual = Fused::process_with_metadata(
                &mut fused,
                &[Some(sample)],
                &input,
                &mut [0.; 4],
                &mut [0.],
                &mut direct,
            )
            .unwrap();
            let (mut values, mut columns, mut count) = ([0.; 4], [0; 4], [0]);
            let block = Sensor::process_with_metadata(
                &mut sensor,
                &[Some(sample)],
                &input,
                &mut values,
                &mut columns,
                &mut count,
            )
            .unwrap();
            let expected = if block.is_complete() {
                Indexed::process_with_metadata(
                    &mut indexed,
                    &[block.metadata(), None, None],
                    &values,
                    &columns,
                    &count,
                    &mut separate,
                )
                .unwrap()
            } else {
                AlgorithmProcessResult::deferred()
            };
            assert_eq!(actual, expected);
            assert_eq!(direct, separate);
            assert_eq!(actual.is_complete(), !matches!(seq, 3 | 6) && row == 1);
            if !actual.is_complete() {
                assert_eq!(direct, previous);
            }
        }
    }
}

#[test]
fn projection_needs_matching_coordinates_and_an_unobserved_private_block() {
    let mut wrong = graph();
    wrong["nodes"][1]["config"]["reconstructor_schema"] = json!(SHWFS_RECONSTRUCTOR_V1);
    assert!(prepare_reconstruction(wrong, Auto).is_err());
    let mut observed = graph();
    observed["outputs"] = json!(["project:output", "measure:count"]);
    let mut shared = graph();
    shared["links"]
        .as_array_mut()
        .unwrap()
        .push(json!({"output":"measure:columns","input":"consumer:indices"}));
    let mut replaced = graph();
    replaced["inputs"] =
        json!(["measure:row-block", {"name":"matrix", "endpoint":"project:reconstructor"}]);
    let mut primed = graph();
    primed["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"control","measurement-source":"measure"}));
    let mut workers = graph();
    workers["workers"] = json!({"helpers":2});
    let mut calibrated = graph();
    calibrated["inputs"] = json!(["measure:row-block", "measure:pupil-mask"]);
    let mut risky = graph();
    risky["nodes"][1]["config"]["initial_reconstructor"][0] = json!(f32::MAX);
    for source in [
        observed, shared, replaced, primed, workers, calibrated, risky,
    ] {
        let prepared = prepare_reconstruction(source, Auto).unwrap();
        assert_eq!(prepared["nodes"][1]["label"], Indexed::NAME);
        assert_eq!(
            prepare_reconstruction(prepared.clone(), Auto).unwrap(),
            prepared
        );
    }
}

#[test]
fn whole_readout_after_loss_marks_the_first_published_block_discontinuous() {
    use filtergraph_algorithms::PyramidReadoutMeasurementBlockF32 as Readout;
    let mut doc = graph();
    doc["inputs"] = json!([{"name":"pixels","endpoint":"measure"}]);
    doc["outputs"] = json!(["project"]);
    doc["nodes"][0]["label"] = json!(Readout::NAME);
    let config = doc["nodes"][0]["config"].as_object_mut().unwrap();
    config.remove("row_block_rows");
    config.remove("image_size");
    config.extend(
        json!({"detector_size":[2,2], "region_lines":2,"block_lines":2,"region_samples":2,
        "detector_origins":[[0,0]],"detector_line_steps":[[1,0]],"detector_sample_steps":[[0,1]]})
        .as_object()
        .unwrap()
        .clone(),
    );
    let auto = prepare_reconstruction(doc.clone(), Auto).unwrap();
    assert_eq!(
        auto["inputs"][0],
        json!({"name":"pixels","endpoint":"project:readout-block"})
    );
    assert_eq!(
        auto["outputs"][0],
        json!({"name":"project:output","endpoint":"project:reconstructed"})
    );
    let mut sensor =
        Readout::prepare(from_value(doc["nodes"][0]["config"].clone()).unwrap()).unwrap();
    for seq in 1..=3 {
        let sample = SampleMetadata::new(seq, 0)
            .with_terminal(true)
            .with_corrupted(seq == 1);
        let result = Readout::process_with_metadata(
            &mut sensor,
            &[Some(sample)],
            &[1.; 4],
            &mut [0.; 4],
            &mut [0; 4],
            &mut [0],
        )
        .unwrap();
        assert_eq!(
            result.metadata().map(SampleMetadata::is_discontinuous),
            [None, Some(true), Some(false)][seq as usize - 1]
        );
    }
}
