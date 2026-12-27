//! Independent expansion, preparation, and recovery of compact projections.
use filtergraph_algorithms::{CompactPlan, CompactShape, GemvError, PreparedGemvError as Prepare};

const ONE: CompactShape = CompactShape {
    channels: 1,
    side: 1,
    grid: 1,
    rank: 1,
    sparse: 1,
    modes: 1,
    outputs: 1,
};
const FIT: [f32; 7] = [2., 3., -1., 0., 4., 5., 0.];

#[test]
fn rejects_malformed_fits_and_preserves_output() {
    assert!(matches!(
        CompactShape {
            side: usize::MAX,
            ..ONE
        }
        .words(),
        Err(Prepare::ExtentOverflow)
    ));
    let oversized = (u32::MAX as usize).min(isize::MAX as usize) / 16 + 1;
    assert!(matches!(
        CompactShape {
            outputs: oversized,
            ..ONE
        }
        .words(),
        Err(Prepare::ExtentOverflow)
    ));
    assert!(CompactShape { side: 257, ..ONE }.words().is_err());
    assert!(CompactShape { rank: 0, ..ONE }.words().is_err());
    assert!(CompactPlan::new(ONE, &FIT[..6]).is_err());
    for (index, value) in [
        (0, f32::INFINITY),
        (1, f32::NAN),
        (3, -1.),
        (3, 0.5),
        (3, 1.),
        (6, 1.),
    ] {
        let mut bad = FIT;
        bad[index] = value;
        assert!(CompactPlan::new(ONE, &bad).is_err());
    }
    let plan = CompactPlan::new(ONE, &FIT).unwrap();
    let mut ws = plan.workspace();
    let mut y = [77.];
    for (x, reason) in [
        (f32::NAN, GemvError::NonFiniteInput),
        (f32::MAX, GemvError::NonFiniteOutput),
    ] {
        assert_eq!(ws.apply(&plan, &mut y, &[x]), Err(reason));
        assert_eq!(y, [77.]);
    }
    ws.apply(&plan, &mut y, &[2.]).unwrap();
    assert_eq!(y, [50.]);
}

#[test]
fn full_planes_and_partial_warps_match_expanded_operator() {
    // Two channels, two rank pairs, non-square contraction and vector tails.
    let shape = CompactShape {
        channels: 2,
        side: 3,
        grid: 17,
        rank: 2,
        sparse: 35,
        modes: 33,
        outputs: 3,
    };
    let mut data: Vec<_> = (0..shape.words().unwrap())
        .map(|i| ((i * 13 % 17) as f32 - 8.) / 8.)
        .collect();
    let start = 2 * 2 * 2 * 17 * 3 + 35 * 3;
    for i in 0..105 {
        data[start + i] = (i % 18) as f32;
    }
    let end = data.len();
    data[end - 3..].copy_from_slice(&[288., 0., 53.]);
    let plan = CompactPlan::new(shape, &data).unwrap();
    let f = plan.coefficients();
    let x: Vec<_> = (0..18).map(|i| i as f32 - 4.).collect();
    let mut expected = [0.; 3];
    for (i, y) in expected.iter_mut().enumerate() {
        let row = f.rows[i] as usize;
        let mut sum = 0f64;
        for (j, &value) in x.iter().enumerate() {
            let (channel, u, v) = (j / 9, j % 3, j % 9 / 3);
            let mut weight = 0f64;
            for r in 0..2 {
                weight += f.horizontal[((channel * 2 + r) * 17 + row % 17) * 3 + u] as f64
                    * f.vertical[((row / 17 * 2 + channel) * 3 + v) * 2 + r] as f64;
            }
            for t in i * 35..(i + 1) * 35 {
                if f.indices[t] as usize == j {
                    weight += f.weights[t] as f64;
                }
            }
            for t in 0..33 {
                weight += f.left[i * 33 + t] as f64 * f.right[t * 18 + j] as f64;
            }
            sum += weight * value as f64;
        }
        *y = sum as f32;
    }
    let mut ws = plan.workspace();
    #[cfg(all(feature = "blas", target_arch = "x86_64"))]
    assert_eq!(ws.avx512(), std::is_x86_feature_detected!("avx512f"));
    let mut actual = [0.; 3];
    ws.apply(&plan, &mut actual, &x).unwrap();
    assert_eq!(actual, expected);
    for order in [[0, 1, 2], [2, 0, 1]] {
        for (partials, batch) in [(false, 1), (true, 1), (false, 3), (true, 3)] {
            use filtergraph_algorithms::{ProgressiveCompact, SampleMetadata};
            let mut state =
                ProgressiveCompact::with_batch_size(&plan, 1, &order, partials, batch).unwrap();
            actual.fill(-123.);
            for (i, &offset) in order.iter().enumerate() {
                let start = offset * 3;
                let block = [&x[start..start + 3], &x[start + 9..start + 12]].concat();
                let meta = SampleMetadata::new(13, offset as u32).with_terminal(i == 2);
                assert_eq!(state.process_block(&mut actual, &block, meta), Ok(i == 2));
                assert_eq!(actual, if i == 2 { expected } else { [-123.; 3] });
            }
        }
    }
    ws.use_scalar();
    ws.apply(&plan, &mut actual, &x).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn shared_stencil_selects_both_planes_and_adds_exceptions() {
    let shape = CompactShape {
        channels: 2,
        side: 17,
        grid: 1,
        rank: 1,
        sparse: 64,
        modes: 1,
        outputs: 1,
    };
    let start = shape.words().unwrap();
    let mut data = vec![0.; start + 1026];
    data[68] = 2.;
    data[start + 512] = 3.;
    data[start + 1023] = -1.;
    data[start + 1024] = 18.;
    data[start + 1025] = 1.;
    let plan = CompactPlan::new(shape, &data).unwrap();
    let x: Vec<f32> = (1..=578).map(|i| i as f32).collect();
    let mut y = [0.];
    assert_eq!(plan.packed_words(), data.len());
    plan.workspace().apply(&plan, &mut y, &x).unwrap();
    assert_eq!(y, [3. * 19. - 578. + 2.]);
    use filtergraph_algorithms::{ProgressiveCompact, SampleMetadata};
    let mut split = ProgressiveCompact::with_split_stencil(&plan, 17, &[0], 1).unwrap();
    let end = |id| SampleMetadata::new(id, 0).with_terminal(true);
    let mut actual = [42.];
    assert_eq!(split.process_block(&mut actual, &x, end(1)), Ok(true));
    assert_eq!(actual, y);
    assert!(
        split
            .process_block(&mut actual, &[f32::MAX; 578], end(2))
            .is_err()
    );
    assert_eq!(actual, y);
    assert!(
        split
            .process_block(&mut actual, &[f32::NAN; 578], end(3))
            .is_err()
    );
    assert_eq!(actual, y);
    split.reset();
    assert_eq!(
        split.process_block(&mut actual, &[0.; 578], end(1)),
        Ok(true)
    );
    assert_eq!(actual, [0.]);
    for (offset, value) in [
        (1024, 19.),
        (1024, 34.),
        (1024, 0.5),
        (1025, 2.),
        (1025, -1.),
        (1025, 0.25),
        (0, f32::NAN),
    ] {
        let mut bad = data.clone();
        bad[start + offset] = value;
        assert!(CompactPlan::new(shape, &bad).is_err());
    }
    assert!(CompactPlan::new(shape, &data[..data.len() - 1]).is_err());
}

#[test]
fn mixed_projection_rounds_only_the_separable_branch() {
    let shape = CompactShape {
        channels: 2,
        side: 16,
        grid: 1,
        rank: 1,
        sparse: 64,
        modes: 2,
        outputs: 2,
    };
    let mut fit = vec![0.; shape.words().unwrap() + 512 + 4 + 2];
    // One separable pixel, Q=e0, Hx=x0 and residual [0,2x1].
    fit[0] = 1.;
    fit[32] = 1.;
    let left = 64 + 2 * 2 * 64;
    fit[left] = 1.;
    fit[left + 3] = 2.;
    fit[left + 4] = 1.;
    fit[left + 4 + 512 + 1] = 1.;
    let tag = fit.len() - 2;
    fit[tag..].copy_from_slice(&[-1., 1.]);
    let plan = CompactPlan::new(shape, &fit).unwrap();
    assert_eq!(plan.packed_words(), fit.len());
    assert_eq!(plan.protected_modes(), 1);
    assert!(filtergraph_algorithms::ProgressiveCompact::new(&plan, 8, &[0, 8], false).is_err());
    let mut cpu = plan.workspace();
    let mut x = [0.; 512];
    x[0] = 1.0001;
    x[1] = 3.;
    let mut y = [42.; 2];
    cpu.apply(&plan, &mut y, &x).unwrap();
    assert_eq!(y, [x[0], 7.]);
    for bad in [65520., f32::INFINITY, f32::NAN] {
        x[0] = bad;
        assert_eq!(cpu.apply(&plan, &mut y, &x), Err(GemvError::NonFiniteInput));
        assert_eq!(y, [1.0001, 7.]);
    }
    x[0] = 2.;
    cpu.apply(&plan, &mut y, &x).unwrap();
    assert_eq!(y, [2., 8.]);
    for (pos, value) in [
        (left, 0.),
        (left, 2.),
        (tag, 0.),
        (tag + 1, 0.),
        (tag + 1, 0.5),
        (tag + 1, 2.),
        (0, 1.0001),
    ] {
        let mut bad = fit.clone();
        bad[pos] = value;
        assert!(CompactPlan::new(shape, &bad).is_err());
    }
}

#[test]
fn progressive_aborts_and_preserves_publication() {
    use filtergraph_algorithms::{
        CompactBlockError, ProgressiveCompact, SampleAcquisitionIdentity, SampleMetadata,
    };
    let shape = CompactShape {
        side: 2,
        grid: 2,
        outputs: 2,
        ..ONE
    };
    let fit = [
        1., 2., 0., 1., 0., 1., 2., 1., 3., -1., 3., 0., -2., 1., 1., 0., 1., 0., 2., 1.,
    ];
    let plan = CompactPlan::new(shape, &fit).unwrap();
    assert!(ProgressiveCompact::new(&plan, 1, &[0, 0], false).is_err());
    assert!(ProgressiveCompact::new(&plan, 0, &[0], false).is_err());
    let begin = |seq| SampleMetadata::new(seq, 1);
    let end = |seq| SampleMetadata::new(seq, 0).with_terminal(true);
    for partials in [false, true] {
        let mut p = ProgressiveCompact::new(&plan, 1, &[1, 0], partials).unwrap();
        let mut out = [-42.; 2];
        let (hi, lo) = ([3., 4.], [1., 2.]);
        assert_eq!(
            p.process_block(&mut out, &lo, end(1)),
            Err(CompactBlockError::Sequence)
        );
        assert_eq!(p.process_block(&mut out, &hi, begin(1)), Ok(false));
        assert!(p.process_block(&mut out, &hi, begin(1)).is_err());
        assert!(p.process_block(&mut out, &hi, begin(1)).is_err());
        assert_eq!(p.process_block(&mut out, &hi, begin(2)), Ok(false));
        assert!(p.process_block(&mut out, &lo, end(3)).is_err());
        assert!(
            p.process_block(&mut out, &hi, begin(3).with_terminal(true))
                .is_err()
        );
        assert!(p.process_block(&mut out, &[1.], begin(4)).is_err());
        assert_eq!(
            p.process_block(&mut out, &[f32::NAN; 2], begin(5)),
            Err(CompactBlockError::Projection(GemvError::NonFiniteInput))
        );
        assert_eq!(p.process_block(&mut out, &hi, begin(6)), Ok(false));
        assert_eq!(
            p.process_block(&mut out, &[f32::MAX; 2], end(6)),
            Err(CompactBlockError::Projection(GemvError::NonFiniteOutput))
        );
        assert_eq!(p.process_block(&mut out, &hi, begin(7)), Ok(false));
        assert_eq!(out, [-42.; 2]);
        assert_eq!(p.process_block(&mut out, &lo, end(7)), Ok(true));
        assert_eq!(out, [25., 7.]);
        assert_eq!(p.process_block(&mut out, &hi, begin(8)), Ok(false));
        assert!(
            p.process_block(&mut out, &lo, end(8).with_corrupted(true))
                .is_err()
        );
        assert!(
            p.process_block(&mut out, &hi, begin(9).with_discontinuity(true))
                .is_err()
        );
        assert_eq!(out, [25., 7.]);
        assert_eq!(p.process_block(&mut out, &hi, begin(10)), Ok(false));
        p.discard();
        assert!(p.process_block(&mut out, &hi, begin(10)).is_err());
        p.reset();
        let a = Some(SampleAcquisitionIdentity::new([1; 16], 1, 1).unwrap());
        assert_eq!(
            p.process_block(&mut out, &hi, begin(1).with_acquisition_identity(a)),
            Ok(false)
        );
        assert_eq!(
            p.process_block(&mut out, &lo, end(2).with_acquisition_identity(a)),
            Ok(true)
        );
        assert_eq!(out, [25., 7.]);
        let b = Some(SampleAcquisitionIdentity::new([1; 16], 1, 2).unwrap());
        let other = Some(SampleAcquisitionIdentity::new([2; 16], 1, 2).unwrap());
        assert_eq!(
            p.process_block(&mut out, &hi, begin(3).with_acquisition_identity(b)),
            Ok(false)
        );
        assert!(
            p.process_block(&mut out, &lo, end(4).with_acquisition_identity(other))
                .is_err()
        );
        assert_eq!(out, [25., 7.]);
    }
}

#[test]
fn compact_batch_membership_tracks_arrival_order() {
    use filtergraph_algorithms::CompactReadout;
    let readout = CompactReadout::new(128, 32, &[32, 64, 0, 96]).unwrap();
    assert!(readout.horizontal_batches(0).is_err());
    assert!(readout.horizontal_batches(3).is_err());
    assert_eq!(
        readout.horizontal_batches(2).unwrap(),
        [vec![], vec![], vec![32, 64], vec![0, 96]]
    );
}

#[test]
fn early_stencil_defers_the_tail_exception_and_recovers() {
    use filtergraph_algorithms::{CompactReadout, SampleMetadata};
    let shape = CompactShape {
        channels: 2,
        side: 32,
        grid: 1,
        rank: 1,
        sparse: 64,
        modes: 1,
        outputs: 9,
    };
    let start = shape.words().unwrap();
    let mut data = vec![0.; start + 512 + 18];
    data[start] = 3.;
    data[128 + 8 * 64] = 2.;
    data[128 + 9 * 64 + 8 * 64] = 2047.;
    let plan = CompactPlan::new(shape, &data).unwrap();
    let guard = CompactReadout::new(32, 16, &[0, 16]).unwrap();
    assert_eq!(guard.stencil_slots(&plan, 1).unwrap(), [0, 1]);
    assert_eq!(guard.stencil_slots(&plan, 2).unwrap(), [1, 1]);
    assert!(guard.stencil_slots(&plan, 3).is_err());
    let first = |id| SampleMetadata::new(id, 0);
    let last = |id| SampleMetadata::new(id, 16).with_terminal(true);
    let mut y = [-1.; 9];
    use filtergraph_algorithms::ProgressiveCompact;
    let mut op = ProgressiveCompact::with_early_stencil(&plan, 16, &[0, 16], 2, 1).unwrap();
    assert!(!op.process_block(&mut y, &[7.; 1024], first(1)).unwrap());
    assert!(op.process_block(&mut y, &[0.; 1024], first(1)).is_err());
    assert!(!op.process_block(&mut y, &[2.; 1024], first(2)).unwrap());
    assert_eq!(y, [-1.; 9]);
    assert!(op.process_block(&mut y, &[5.; 1024], last(2)).unwrap());
    assert!(!op.process_block(&mut y, &[1.; 1024], first(3)).unwrap());
    assert!(
        op.process_block(&mut y, &[f32::NAN; 1024], last(3))
            .is_err()
    );
    assert_eq!(&y[..8], &[6.; 8]);
    assert_eq!(y[8], 16.);
}
