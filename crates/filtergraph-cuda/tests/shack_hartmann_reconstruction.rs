#![cfg(feature = "cuda")]
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorReadoutBlockInfo, DetectorReadoutPlan, DetectorReadoutRegion,
    DetectorReadoutResult, PreparedGemv, RowBlockInfo, RowBlockResult, SampleMetadata,
    ShackHartmannImagePlan, ShackHartmannReadoutReconstructionPlan,
    ShackHartmannRowReconstructionPlan,
};
use filtergraph_cuda::CudaShackHartmannReconstruction;

fn sensing() -> ShackHartmannImagePlan<f32> {
    ShackHartmannImagePlan::from_detector_regions(
        (4, 4),
        (1, 2),
        &[(2, 1), (0, 0), (3, 2), (0, 2)],
        1.,
        0.,
        0.,
        Some(vec![0., 0.25, 0.5, 0., 0.25, 0., -0.5, -1.]),
        Some(vec![true, true, false, true]),
    )
    .unwrap()
}

fn matrix() -> PreparedGemv<f32> {
    let values: Vec<_> = (0..24).map(|i| ((5 * i + 2) % 19) as f32 - 9.).collect();
    PreparedGemv::new(3, 8, values.into()).unwrap()
}

fn compare(
    graph: &mut CudaShackHartmannReconstruction,
    mut pipeline: filtergraph_cuda::CudaProgressiveReadout,
    blocks: &[Vec<f32>],
    mut reference: impl FnMut(&mut [f32], &[f32], SampleMetadata) -> Option<bool>,
) {
    assert!(graph.output_device_address().is_err());
    let mut events = vec![(5, 1, false), (6, 0, false), (7, 1, false)];
    events.extend((0..blocks.len()).map(|i| (8, i, false)));
    events.extend([(9, 0, false), (9, 1, true), (10, 0, false)]);
    for seq in 11..=13 {
        events.extend((0..blocks.len()).map(|i| (seq, i, false)));
    }
    for (seq, ordinal, corrupted) in events {
        let block = &blocks[ordinal];
        let sample = SampleMetadata::new(seq, ordinal as u32)
            .with_timestamp_nanoseconds(Some(1357 + seq as i64))
            .with_terminal(ordinal + 1 == blocks.len())
            .with_corrupted(corrupted);
        let mut expected = [97.; 3];
        let discontinuity = reference(&mut expected, block, sample);
        let before = graph.published_metadata();
        // The acquisition slots still contain the preceding frame on sequence 13.
        let status = if seq == 13 {
            graph.process_device(Some(sample))
        } else {
            graph.process(block, Some(sample))
        }
        .unwrap();
        let mut piped = [97.; 3];
        let outcome = pipeline.process(block, Some(sample), &mut piped).unwrap();
        assert_eq!(outcome, status);
        // Progressive CUDA combines partials with a 128-lane tree. The
        // unchanged eager path below must still match serial CPU bits.
        for (value, reference) in piped.into_iter().zip(expected) {
            assert!((value - reference).abs() <= 2e-6, "{value} vs {reference}");
        }
        if let Some(discontinuity) = discontinuity {
            let metadata = sample.with_offset(0).with_discontinuity(discontinuity);
            assert_eq!(
                status,
                AlgorithmProcessResult::complete_with_metadata(metadata)
            );
            let mut output = [97.; 3];
            graph.download(&mut output).unwrap();
            assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(graph.published_metadata(), Some(metadata));
        } else {
            assert_eq!(status, AlgorithmProcessResult::deferred());
            assert_eq!(graph.published_metadata(), before);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn row_reconstruction_matches_cpu_and_preserves_publication_across_failure() {
    let plan = ShackHartmannRowReconstructionPlan::new(sensing(), matrix(), 1).unwrap();
    let mut g = CudaShackHartmannReconstruction::rows(0, &plan).unwrap();
    let mut cpu = plan.workspace();
    let blocks: Vec<Vec<_>> = (0..4)
        .map(|r| (1..=4).map(|c| (r * 4 + c) as f32).collect())
        .collect();
    compare(
        &mut g,
        filtergraph_cuda::CudaProgressiveReadout::shack_hartmann_rows(0, &plan).unwrap(),
        &blocks,
        |out, block, m| {
            let info = RowBlockInfo {
                first_row: m.offset() as usize,
                sequence: m.sequence(),
                terminal: m.is_terminal(),
                discontinuity: m.is_discontinuous(),
                corrupted: m.is_corrupted(),
            };
            match plan.process_block(out, &mut cpu, block, info).unwrap() {
                RowBlockResult::Complete { discontinuity, .. } => Some(discontinuity),
                _ => None,
            }
        },
    );
    let previous = g.output_device_address().unwrap();
    let mut original = [0.; 3];
    g.download(&mut original).unwrap();
    assert!(g.replace_reconstructor(&[1.]).is_err());
    g.replace_reference_slopes(&[-2.; 8]).unwrap();
    g.replace_reconstructor(&[f32::MAX; 24]).unwrap();
    for (i, block) in blocks.iter().enumerate().take(2) {
        assert_eq!(
            g.process(block, Some(SampleMetadata::new(14, i as u32)))
                .unwrap(),
            AlgorithmProcessResult::deferred()
        );
    }
    assert!(matches!(
        g.process(&blocks[2], Some(SampleMetadata::new(14, 2))),
        Err(filtergraph_cuda::Error::ShackHartmannRowReconstruction(_))
    ));
    assert_eq!(g.output_device_address().unwrap(), previous);
    g.reset();
    let mut preserved = [0.; 3];
    g.download(&mut preserved).unwrap();
    assert_eq!(preserved, original);
    assert!(g.process_device(None).is_err());
    g.replace_reconstructor(&[0.; 24]).unwrap();
    for (i, block) in blocks.iter().enumerate() {
        g.process(
            block,
            Some(SampleMetadata::new(15, i as u32).with_terminal(i == 3)),
        )
        .unwrap();
    }
    g.download(&mut preserved).unwrap();
    assert_eq!(preserved, [0.; 3]);
}

#[test]
#[ignore = "requires CUDA"]
fn readout_reconstruction_matches_acquisition_order_and_retains_device_results() {
    let readout = DetectorReadoutPlan::new(
        (4, 4),
        2,
        1,
        4,
        [
            DetectorReadoutRegion::new((0, 0), (1, 0), (0, 1)),
            DetectorReadoutRegion::new((3, 3), (-1, 0), (0, -1)),
        ],
    )
    .unwrap();
    let raw: Vec<_> = readout
        .detector_indices()
        .iter()
        .map(|&i| (1 + i) as f32)
        .collect();
    let blocks = raw
        .chunks_exact(readout.block_elements())
        .map(<[f32]>::to_vec)
        .collect::<Vec<_>>();
    let plan = ShackHartmannReadoutReconstructionPlan::new(sensing(), matrix(), readout).unwrap();
    let mut g = CudaShackHartmannReconstruction::readout(0, &plan).unwrap();
    let mut cpu = plan.workspace();
    compare(
        &mut g,
        filtergraph_cuda::CudaProgressiveReadout::shack_hartmann_readout(0, &plan).unwrap(),
        &blocks,
        |out, block, m| {
            let info = DetectorReadoutBlockInfo {
                ordinal: m.offset() as usize,
                sequence: m.sequence(),
                terminal: m.is_terminal(),
                discontinuity: m.is_discontinuous(),
                corrupted: m.is_corrupted(),
            };
            match plan.process_block(out, &mut cpu, block, info).unwrap() {
                DetectorReadoutResult::Complete { discontinuity, .. } => Some(discontinuity),
                _ => None,
            }
        },
    );
    assert!(g.replace_reconstructor(&[1.; 24]).is_err());
    assert!(g.process_device(None).is_err());
    g.reset();
    for (i, _) in blocks.iter().enumerate() {
        g.process_device(Some(
            SampleMetadata::new(80, i as u32).with_terminal(i + 1 == blocks.len()),
        ))
        .unwrap();
    }
    assert!(g.published_metadata().unwrap().is_discontinuous());
}

#[test]
#[ignore = "requires CUDA"]
fn row_accumulation_matches_julias_single_rounding_before_an_empty_terminal_block() {
    let a = 1. + f32::EPSILON;
    let b = 1. - f32::EPSILON;
    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (2, 1),
        (1, 1),
        &[(0, 0)],
        1.,
        0.,
        0.,
        Some(vec![-1., -b]),
        None,
    )
    .unwrap();
    let matrix = PreparedGemv::new(1, 2, vec![-1., a].into()).unwrap();
    let plan = ShackHartmannRowReconstructionPlan::new(sensing, matrix, 1).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaShackHartmannReconstruction::rows(0, &plan).unwrap();
    let mut out = [97.];
    for row in 0..2 {
        let info = RowBlockInfo {
            first_row: row,
            sequence: 1,
            terminal: row == 1,
            discontinuity: false,
            corrupted: false,
        };
        plan.process_block(&mut out, &mut cpu, &[1.], info).unwrap();
        gpu.process(
            &[1.],
            Some(SampleMetadata::new(1, row as u32).with_terminal(row == 1)),
        )
        .unwrap();
    }
    let mut resident = [0.];
    gpu.download(&mut resident).unwrap();
    let expected = a.mul_add(b, -1.);
    assert_ne!(expected, 0.);
    assert_eq!((out[0], resident[0]), (expected, expected));
}

#[test]
#[ignore = "requires CUDA"]
fn cooperative_flux_meets_the_threshold_and_reset_marks_the_next_frame() {
    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (2, 33),
        (1, 33),
        &[(0, 0)],
        1.,
        0.,
        16777218.,
        Some(vec![1., 0.]),
        None,
    )
    .unwrap();
    let matrix = PreparedGemv::new(1, 2, vec![1., 0.].into()).unwrap();
    let plan = ShackHartmannRowReconstructionPlan::new(sensing, matrix, 1).unwrap();
    let mut graph =
        filtergraph_cuda::CudaProgressiveReadout::shack_hartmann_rows(0, &plan).unwrap();
    let mut block = [0.; 33];
    block[0] = 16777216.;
    block[1] = 1.;
    block[3] = 1.;
    let mut output = [0.];
    graph.reset().unwrap();
    assert_eq!(
        graph
            .process(&block, Some(SampleMetadata::new(1, 0)), &mut output)
            .unwrap(),
        AlgorithmProcessResult::deferred()
    );
    let outcome = graph
        .process(
            &[0.; 33],
            Some(SampleMetadata::new(1, 1).with_terminal(true)),
            &mut output,
        )
        .unwrap();
    assert!(outcome.metadata().unwrap().is_discontinuous());
    assert_ne!(output, [0.]);
    block[3] = 0.;
    assert_eq!(
        graph
            .process(&block, Some(SampleMetadata::new(2, 0)), &mut output)
            .unwrap(),
        AlgorithmProcessResult::deferred()
    );
    graph
        .process(
            &[0.; 33],
            Some(SampleMetadata::new(2, 1).with_terminal(true)),
            &mut output,
        )
        .unwrap();
    assert_eq!(output, [0.]);
}

#[test]
#[ignore = "requires CUDA"]
fn progressive_opposed_readout_matches_julia_cuda() {
    // JuliaFilterGraph's public shack-hartmann/readout.conf with a 1..=36
    // detector ramp. The second exposure invalidates a single subaperture.
    let readout = DetectorReadoutPlan::new(
        (6, 6),
        3,
        1,
        6,
        [
            DetectorReadoutRegion::new((0, 0), (1, 0), (0, 1)),
            DetectorReadoutRegion::new((5, 0), (-1, 0), (0, 1)),
        ],
    )
    .unwrap();
    let sensing = ShackHartmannImagePlan::from_detector_regions(
        (6, 6),
        (2, 2),
        &[(0, 0), (0, 3), (3, 0), (3, 3)],
        1.,
        0.,
        0.,
        None,
        None,
    )
    .unwrap();
    let matrix = (1..=24).map(|i| i as f32 / 100.).collect::<Vec<_>>();
    let matrix = PreparedGemv::new(3, 8, matrix.into()).unwrap();
    let mut raw = readout
        .detector_indices()
        .iter()
        .map(|i| (i + 1) as f32)
        .collect::<Vec<_>>();
    let plan = ShackHartmannReadoutReconstructionPlan::new(sensing, matrix, readout).unwrap();
    let mut g = filtergraph_cuda::CudaProgressiveReadout::shack_hartmann_readout(0, &plan).unwrap();
    for seq in 1..=3 {
        let mut y = [71.; 3];
        raw[0] = if seq == 2 { f32::NAN } else { 1. };
        for (i, block) in raw.chunks_exact(12).enumerate() {
            let m = SampleMetadata::new(seq, i as u32).with_terminal(i == 2);
            let result = g.process(block, Some(m), &mut y).unwrap();
            assert_eq!(result.metadata().is_some(), i == 2);
        }
        // Measured on JuliaFilterGraph 4317b00 with 128 reconstruction lanes.
        // A nonfinite subaperture contributes zero slopes. Its neighbors stay valid.
        let expected = if seq == 2 {
            [0x3c9b_383c, 0x3d4a_0ae6, 0x3da3_3cd7]
        } else {
            [0x3cd6_6256, 0x3db3_8728, 0x3e18_bade]
        };
        assert_eq!(y.map(f32::to_bits), expected);
    }
}
