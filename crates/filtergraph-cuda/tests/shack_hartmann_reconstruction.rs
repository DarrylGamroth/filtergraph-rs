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
    compare(&mut g, &blocks, |out, block, m| {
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
    });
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
    compare(&mut g, &blocks, |out, block, m| {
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
    });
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
