#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmProcessResult, IncrementalDenseReconstructionError as E,
    IncrementalDenseReconstructorF32Configuration, IncrementalDenseReconstructorF32Plan,
    RowBlockResult, SampleAcquisitionIdentity, SampleMetadata,
};
use filtergraph_cuda::{CudaIncrementalDenseReconstructor, Error};

fn plan(rows: usize, storage: &str) -> IncrementalDenseReconstructorF32Plan {
    IncrementalDenseReconstructorF32Plan::from_calibration(
        IncrementalDenseReconstructorF32Configuration {
            measurement_count: 4,
            measurement_block_capacity: 4,
            blocks_per_sample: 2,
            reconstructed_count: rows,
            initial_reconstructor: Some(
                (0..rows * 4)
                    .map(|i| ((i * 7) % 13) as f32 * 0.1234567 - 1.0)
                    .collect(),
            ),
            coefficient_storage: storage.into(),
            measurements_schema: "test.measurements/1".into(),
            column_indices_schema: "test.columns/1".into(),
            measurement_count_schema: "test.count/1".into(),
            reconstructed_schema: "test.reconstructed/1".into(),
            reconstructor_schema: "test.reconstructor/1".into(),
        },
    )
    .unwrap()
}

#[test]
#[ignore = "requires CUDA"]
fn fused_and_multiple_workgroups_match_cpu_for_both_matrix_formats() {
    for storage in ["fp32", "fp16"] {
        for rows in [3, 257] {
            let mut plan = plan(rows, storage);
            let mut cpu = plan.workspace();
            let mut g = CudaIncrementalDenseReconstructor::new(0, &plan).unwrap();
            assert!(g.output_device_address().is_err());
            assert!(g.input_device_addresses().iter().all(|&a| a != 0));
            let identity = SampleAcquisitionIdentity::new([5; 16], 1, 88).unwrap();
            let mut out = vec![97.; rows];
            for seq in 0..3 {
                if seq == 1 {
                    let coeffs: Vec<_> = (0..4 * rows)
                        .map(|i| ((i * 11) % 21) as f32 - 0.123456)
                        .collect();
                    assert!(g.replace_reconstructor(&coeffs[1..]).is_err());
                    g.replace_reconstructor(&coeffs).unwrap();
                    plan = plan.with_reconstructor(&coeffs).unwrap();
                    // Declaration adoption abandons the partial acquisition.
                    let _ = plan.process_block(
                        &mut out,
                        &mut cpu,
                        &[0.; 4],
                        &[0; 4],
                        5,
                        SampleMetadata::new(1, 0),
                    );
                }
                for (offset, values, indices, n) in [
                    (0, [2., 3., f32::NAN, 0.], [3, 0, u32::MAX, 0], 2),
                    (1, [f32::NAN; 4], [u32::MAX; 4], 0),
                    (3, [-4., 5., 0., 0.], [2, 1, 0, 0], 2),
                ] {
                    let m = SampleMetadata::new(20 + seq * 3 + offset as u64, offset)
                        .with_acquisition_identity(Some(identity))
                        .with_terminal(offset == 3);
                    let expected = plan
                        .process_block(&mut out, &mut cpu, &values, &indices, n, m)
                        .unwrap();
                    let actual = g.process(&values, &indices, n, Some(m)).unwrap();
                    if let RowBlockResult::Complete { discontinuity, .. } = expected {
                        assert_eq!(
                            actual,
                            AlgorithmProcessResult::complete_with_metadata(
                                m.with_offset(0).with_discontinuity(discontinuity)
                            )
                        );
                        let mut result = vec![0.; rows];
                        g.download(&mut result).unwrap();
                        assert_eq!(result, out);
                    } else {
                        assert_eq!(actual, AlgorithmProcessResult::deferred());
                    }
                }
            }
            // Reuse the last packed indices and values as both input blocks. Duplicate
            // detection must use device state even with no host uploads on either call.
            g.reset();
            assert_eq!(
                g.process_device(Some(SampleMetadata::new(88, 0))).unwrap(),
                AlgorithmProcessResult::deferred()
            );
            assert!(matches!(
                g.process_device(Some(SampleMetadata::new(88, 3).with_terminal(true))),
                Err(Error::IndexedReconstruction(E::DuplicateColumn))
            ));
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn preserves_publication_and_cpu_failure_precedence() {
    let plan = plan(1, "fp32");
    let mut g = CudaIncrementalDenseReconstructor::new(0, &plan).unwrap();
    let m = SampleMetadata::new(4, 0).with_terminal(true);
    g.process(&[1., 2., 3., 4.], &[0, 1, 2, 3], 4, Some(m))
        .unwrap();
    let old = g.output_device_address().unwrap();
    let mut before = [0.];
    g.download(&mut before).unwrap();
    for (v, c, n, err) in [
        ([0.; 4], [0; 4], 5, E::CountOutOfRange),
        ([f32::NAN; 4], [7, 8, 7, 8], 3, E::ColumnOutOfRange),
        ([1., f32::NAN, 1., 1.], [2, 2, 5, 1], 4, E::DuplicateColumn),
        ([f32::NAN; 4], [0, 8, 8, 8], 4, E::NonFiniteInput),
        ([0.; 4], [0, 1, 2, 3], 0, E::IncompleteSample),
    ] {
        assert!(
            matches!(g.process(&v,&c,n,Some(m)),Err(Error::IndexedReconstruction(e)) if e==err)
        );
        assert_eq!(g.output_device_address().unwrap(), old);
    }
    assert!(matches!(
        g.process(&[0.; 4], &[0; 4], 5, Some(m.with_corrupted(true))),
        Err(Error::IndexedReconstruction(E::CountOutOfRange))
    ));
    assert!(matches!(
        g.process(&[0.; 3], &[0; 4], 99, None),
        Err(Error::IndexedReconstruction(E::StorageExtent))
    ));
    assert!(matches!(
        g.process_device(None),
        Err(Error::IndexedSample(_))
    ));
    g.replace_reconstructor(&[f32::MAX; 4]).unwrap();
    assert!(matches!(
        g.process(&[4.; 4], &[0, 1, 2, 3], 1, Some(m)),
        Err(Error::IndexedReconstruction(E::NonFiniteOutput))
    ));
    let mut after = [0.];
    g.download(&mut after).unwrap();
    assert_eq!(after, before);
    assert_eq!(
        g.process_device(Some(m.with_corrupted(true))).unwrap(),
        AlgorithmProcessResult::deferred()
    );
}

#[test]
#[ignore = "requires CUDA"]
fn producer_stream_fills_all_ports_and_invalid_device_count_precedes_a_drop() {
    use cuda_core::{Context, IntoResult, PinnedHostBuffer};
    let cpu = plan(2, "fp32");
    let mut g = CudaIncrementalDenseReconstructor::new(0, &cpu).unwrap();
    let ctx = Context::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let v = PinnedHostBuffer::from_slice(&ctx, &[4.0f32, 1., 5., 2.]).unwrap();
    let c = PinnedHostBuffer::from_slice(&ctx, &[2u32, 0, 3, 1]).unwrap();
    let mut n = PinnedHostBuffer::from_slice(&ctx, &[4u32]).unwrap();
    let [val, col, count] = g.input_device_addresses();
    // SAFETY: Both streams use the same primary context. Preparation has
    // completed and all sources and destinations outlive the stream fence.
    unsafe {
        for (dst, src, bytes) in [
            (val, v.as_ptr().cast(), 16),
            (col, c.as_ptr().cast(), 16),
            (count, n.as_ptr().cast(), 4),
        ] {
            cuda_bindings::cuMemcpyHtoDAsync_v2(dst, src, bytes, stream.cu_stream())
                .result()
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    let m = SampleMetadata::new(4, 0).with_terminal(true);
    assert_eq!(
        g.process_device(Some(m)).unwrap(),
        AlgorithmProcessResult::complete_with_metadata(m)
    );
    let mut expected = [0.; 2];
    cpu.process_block(&mut expected, &mut cpu.workspace(), &v, &c, n[0], m)
        .unwrap();
    let mut actual = [0.; 2];
    g.download(&mut actual).unwrap();
    assert_eq!(actual, expected);
    n[0] = 5;
    // SAFETY: Only the count is replaced, after completed replay. The pinned
    // word and device allocation remain live until the producer stream fence.
    unsafe {
        cuda_bindings::cuMemcpyHtoDAsync_v2(count, n.as_ptr().cast(), 4, stream.cu_stream())
            .result()
            .unwrap();
    }
    stream.synchronize().unwrap();
    for meta in [m.with_corrupted(true), m] {
        assert!(matches!(
            g.process_device(Some(meta)),
            Err(Error::IndexedReconstruction(E::CountOutOfRange))
        ));
    }
    g.download(&mut actual).unwrap();
    assert_eq!(actual, expected);
}
