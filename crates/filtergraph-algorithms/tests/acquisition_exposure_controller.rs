//! Camera restart across running command and measurement clocks.

use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmOutput, ExposureMeanPlan, ModalLqgF32, ModalLqgF32Configuration,
    SampleAcquisitionIdentity, SampleMetadata, SynchronizedInputMatch, SynchronizedInputs,
    exposure_mean_metadata,
};

#[test]
fn a_camera_restart_keeps_the_fast_schedule_and_resets_the_slow_controller_once() {
    let mut law = ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 1,
        initial_coefficients: Some(vec![0.5, 0., 0., 0., 1., 0., 0.5, 0., -1., 0., 1.]),
    })
    .unwrap();
    let formats = law.formats();
    let mut matcher = SynchronizedInputs::with_match(
        [&formats[0], &formats[1], &formats[2]],
        SynchronizedInputMatch::Acquisition,
    )
    .unwrap();
    let exposure = ExposureMeanPlan::new(1, 400_000, 1_000_000, 800_000, 100_000).unwrap();
    let mut history = exposure.workspace();
    let mut mean = [0.0];
    let mut command = [0.0];
    let mut resets = 0;
    let mut publications = 0;

    // Both camera generations start at exposure zero. The shutter scheduler's
    // four window ordinals continue monotonically across that camera restart.
    let shutter_identity = [(7, 0), (7, 1), (8, 0), (8, 1)].map(|(generation, sequence)| {
        SampleAcquisitionIdentity::new([1; 16], generation, sequence).unwrap()
    });
    let mut arrive = |port, input: AlgorithmInput<'_>, metadata| {
        let (matched, changed) = matcher
            .push_with_generation_change(port, input, metadata)
            .unwrap();
        if changed {
            law.reset();
            resets += 1;
        }
        if let Some(matched) = matched {
            law.process_with_metadata(
                &matched.inputs,
                &matched.metadata,
                &mut [AlgorithmOutput::F32(Some(&mut command))],
            )
            .unwrap();
            Some(command[0])
        } else {
            None
        }
    };
    for tick in 0..10 {
        let actuator = SampleAcquisitionIdentity::new([9; 16], 1, tick).unwrap();
        let sample = SampleMetadata::new(tick, 0).with_acquisition_identity(Some(actuator));
        let result = exposure
            .process(&mut mean, &mut history, &[4.0 * tick as f32], sample)
            .unwrap();
        let Some(completed) = result.metadata() else {
            continue;
        };
        let window = completed.sequence() as usize;
        let camera = shutter_identity[window];
        let applied = exposure_mean_metadata(completed, window as u64, camera).unwrap();
        assert_eq!(mean[0], [3., 13., 23., 33.][window]);
        assert_eq!(arrive(1, AlgorithmInput::F32(&mean), applied), None);

        if window == 2 {
            // This delayed pre-restart exposure also has physical sequence 0
            // and a newer publication counter than any live sensor packet.
            let late = SampleMetadata::new(999, 0)
                .with_acquisition_identity(Some(shutter_identity[0]))
                .with_discontinuity(true);
            assert_eq!(arrive(0, AlgorithmInput::F32(&[999.]), late), None);
        }
        let residual =
            SampleMetadata::new(100 + window as u64, 0).with_acquisition_identity(Some(camera));
        let valid =
            SampleMetadata::new(500 + window as u64, 0).with_acquisition_identity(Some(camera));
        assert_eq!(arrive(2, AlgorithmInput::Bool8(&[true]), valid), None);
        let value = [7., 19., 27., 39.][window];
        assert_eq!(
            arrive(0, AlgorithmInput::F32(&[value]), residual),
            Some([-2., -3.5, -2., -3.5][window])
        );
        assert_eq!(
            arrive(
                0,
                AlgorithmInput::F32(&[999.]),
                residual.with_discontinuity(true)
            ),
            None
        );
        publications += 1;
    }
    assert_eq!((publications, resets), (4, 1));
}
