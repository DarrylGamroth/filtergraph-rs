#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorReadoutBlockInfo, DetectorReadoutPlan, DetectorReadoutRegion,
    RowBlockInfo, SampleMetadata, ShackHartmannImagePlan, ShackHartmannMeasurementBlockPlan,
    ShackHartmannMeasurementBlockResult, ShackHartmannReadoutMeasurementBlockPlan,
    ShackHartmannReadoutMeasurementBlockResult, ShackHartmannWeightedCentroidPlan,
    ShackHartmannWeightedMeasurementBlockPlan, ShackHartmannWeightedMeasurementBlockResult,
};
use filtergraph_cuda::CudaShackHartmannMeasurementBlock;

fn sensing() -> ShackHartmannImagePlan<f32> {
    // Scientific ordering is deliberately unrelated to detector row order.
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

fn compare<W>(
    graph: &mut CudaShackHartmannMeasurementBlock,
    blocks: &[Vec<f32>],
    row_height: usize,
    workspace: &mut W,
    reset: impl Fn(&mut W),
    mut cpu: impl FnMut(
        &mut W,
        &[f32],
        SampleMetadata,
        &mut [f32],
        &mut [u32],
        &mut [u32],
    ) -> AlgorithmProcessResult,
) {
    assert!(graph.output_device_addresses().is_err());
    assert!(graph.block_device_address(blocks.len()).is_err());
    let start = graph.block_device_address(0).unwrap();
    for i in 1..blocks.len() {
        assert_eq!(
            graph.block_device_address(i).unwrap(),
            start + (i * blocks[0].len() * 4) as u64
        );
    }
    let mut stream = vec![(5, 1, false), (6, 0, false), (7, 1, false)];
    for i in 0..blocks.len() {
        stream.push((8, i, false));
    }
    stream.extend([(9, 0, false), (9, 1, true), (10, 0, false)]);
    for i in 0..blocks.len() {
        stream.push((11, i, false));
    }
    for (seq, ordinal, corrupt) in stream {
        let sample = SampleMetadata::new(seq, (ordinal * row_height) as u32)
            .with_terminal(ordinal + 1 == blocks.len())
            .with_corrupted(corrupt)
            .with_timestamp_nanoseconds(Some(1357 + seq as i64));
        let (mut slopes, mut cols, mut count) = ([97.; 8], [u32::MAX; 8], [99u32]);
        let expected = cpu(
            workspace,
            &blocks[ordinal],
            sample,
            &mut slopes,
            &mut cols,
            &mut count,
        );
        let old = graph.published_metadata();
        let actual = graph.process(&blocks[ordinal], Some(sample)).unwrap();
        assert_eq!(actual, expected);
        if expected == AlgorithmProcessResult::deferred() {
            assert_eq!(graph.published_metadata(), old);
            continue;
        }
        let addresses = graph.output_device_addresses().unwrap();
        assert!(addresses.iter().all(|&a| a != 0));
        let mut device_slopes = [97.; 8];
        let mut device_columns = [u32::MAX; 8];
        let n = graph
            .download(&mut device_slopes, &mut device_columns)
            .unwrap();
        assert_eq!(n, count[0] as usize);
        assert_eq!(device_slopes.map(f32::to_bits), slopes.map(f32::to_bits));
        assert_eq!(device_columns, cols);
        assert!(graph.download(&mut [0.; 7], &mut device_columns).is_err());
    }
    let last = graph.published_metadata();
    assert!(graph.process_device(None).is_err());
    assert_eq!(graph.published_metadata(), last);
    assert!(
        graph
            .process(&[], Some(SampleMetadata::new(100, 0)))
            .is_err()
    );
    graph.reset();
    reset(workspace);
    assert_eq!(graph.published_metadata(), last);
    // The prior complete frame remains in acquisition storage. Replay these
    // already-written device inputs without uploading a block for the new frame.
    for (ordinal, _) in blocks.iter().enumerate() {
        let sample = SampleMetadata::new(80, (ordinal * row_height) as u32)
            .with_terminal(ordinal + 1 == blocks.len());
        if ordinal == 1 {
            // Extent validation precedes missing metadata. This bad call must
            // leave the admitted first block available to the ongoing frame.
            assert!(matches!(
                graph.process(&[], None),
                Err(filtergraph_cuda::Error::BlockExtent(_))
            ));
        }
        let expected = cpu(
            workspace,
            &blocks[ordinal],
            sample,
            &mut [0.; 8],
            &mut [0; 8],
            &mut [0],
        );
        assert_eq!(graph.process_device(Some(sample)).unwrap(), expected);
    }
}

fn rows(m: SampleMetadata) -> RowBlockInfo {
    RowBlockInfo {
        sequence: m.sequence(),
        first_row: m.offset() as usize,
        terminal: m.is_terminal(),
        discontinuity: m.is_discontinuous(),
        corrupted: m.is_corrupted(),
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn complete_scientific_prefix_and_weighted_rows_match_cpu_through_frame_loss() {
    let blocks: Vec<_> = (0..4)
        .map(|r| (0..4).map(|c| (1 + 4 * r + c) as f32).collect())
        .collect();
    let s = sensing();
    let plan = ShackHartmannMeasurementBlockPlan::new(s.clone(), 1).unwrap();
    let mut g = CudaShackHartmannMeasurementBlock::rows(0, &plan).unwrap();
    let mut ws = plan.workspace();
    compare(
        &mut g,
        &blocks,
        1,
        &mut ws,
        |ws| ws.reset(),
        |ws, block, m, out, c, n| match plan.process_block(out, c, n, ws, block, rows(m)).unwrap() {
            ShackHartmannMeasurementBlockResult::Dropped(_) => AlgorithmProcessResult::deferred(),
            ShackHartmannMeasurementBlockResult::Published { discontinuity } => {
                AlgorithmProcessResult::complete_with_metadata(m.with_discontinuity(discontinuity))
            }
        },
    );
    assert!(g.replace_weights(&[1.; 8]).is_err());
    let weighted =
        ShackHartmannWeightedCentroidPlan::new(s, vec![1., 2., 3., 0., 1., 1., 0.25, 1.]).unwrap();
    let plan = ShackHartmannWeightedMeasurementBlockPlan::new(weighted, 1).unwrap();
    let mut g = CudaShackHartmannMeasurementBlock::weighted_rows(0, &plan).unwrap();
    let mut ws = plan.workspace();
    compare(
        &mut g,
        &blocks,
        1,
        &mut ws,
        |ws| ws.reset(),
        |ws, block, m, out, c, n| match plan.process_block(out, c, n, ws, block, rows(m)).unwrap() {
            ShackHartmannWeightedMeasurementBlockResult::Dropped(_) => {
                AlgorithmProcessResult::deferred()
            }
            ShackHartmannWeightedMeasurementBlockResult::Published { discontinuity } => {
                AlgorithmProcessResult::complete_with_metadata(m.with_discontinuity(discontinuity))
            }
        },
    );
    let old = g.output_device_addresses().unwrap();
    g.replace_subaperture_origins(&[0, 0, 1, 1, 2, 1, 0, 2])
        .unwrap();
    g.replace_active(&[true; 4]).unwrap();
    g.replace_reference_slopes(&[0.; 8]).unwrap();
    g.replace_coordinates(&[-1., 0., 1., 0.]).unwrap();
    g.replace_thresholds(&[0.; 8]).unwrap();
    assert!(g.replace_weights(&[-1.; 8]).is_err());
    g.replace_weights(&[1.; 8]).unwrap();
    assert_eq!(g.output_device_addresses().unwrap(), old);
    let m = SampleMetadata::new(24, 0);
    assert_eq!(
        g.process(&blocks[0], Some(m)).unwrap(),
        AlgorithmProcessResult::complete_with_metadata(m.with_discontinuity(true))
    );
    let (mut v, mut c) = ([97.; 8], [u32::MAX; 8]);
    assert_eq!(g.download(&mut v, &mut c).unwrap(), 2);
    assert_eq!(&v[..2], &[1. / 3., 0.]);
    assert_eq!(&c[..2], &[0, 1]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn opposed_readout_publishes_noncontiguous_columns_in_scientific_order() {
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
    let detector: Vec<_> = (1..=16).map(|i| i as f32).collect();
    let raw: Vec<_> = readout
        .detector_indices()
        .iter()
        .map(|&i| detector[i])
        .collect();
    let blocks: Vec<_> = raw
        .chunks(readout.block_elements())
        .map(<[f32]>::to_vec)
        .collect();
    let plan = ShackHartmannReadoutMeasurementBlockPlan::new(sensing(), readout).unwrap();
    let mut ws = plan.workspace();
    let mut g = CudaShackHartmannMeasurementBlock::readout(0, &plan).unwrap();
    compare(
        &mut g,
        &blocks,
        1,
        &mut ws,
        |ws| ws.reset(),
        |ws, block, m, out, c, n| {
            let info = DetectorReadoutBlockInfo {
                sequence: m.sequence(),
                ordinal: m.offset() as usize,
                terminal: m.is_terminal(),
                discontinuity: m.is_discontinuous(),
                corrupted: m.is_corrupted(),
            };
            match plan.process_block(out, c, n, ws, block, info).unwrap() {
                ShackHartmannReadoutMeasurementBlockResult::Dropped(_) => {
                    AlgorithmProcessResult::deferred()
                }
                ShackHartmannReadoutMeasurementBlockResult::Published { discontinuity } => {
                    AlgorithmProcessResult::complete_with_metadata(
                        m.with_discontinuity(discontinuity),
                    )
                }
            }
        },
    );
}
