#![cfg(feature = "cuda")]
use filtergraph_algorithms::{CompactPlan, CompactShape, GemvError};
use filtergraph_cuda::{CudaCompactReconstructor, Error};

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn interleaved_graphs_keep_private_storage_and_recover() {
    let make = |weight| {
        let shape = CompactShape {
            channels: 1,
            side: 1,
            grid: 1,
            rank: 1,
            sparse: 1,
            modes: 1,
            outputs: 1,
        };
        let plan = CompactPlan::new(shape, &[2., 3., weight, 0., 4., 5., 0.]).unwrap();
        CudaCompactReconstructor::new(0, &plan).unwrap()
    };
    let mut a = make(-1.);
    let mut b = make(1.);
    let mut out = [0.];
    assert!(a.download_output(&mut out).is_err());
    a.upload_input(&[2.]).unwrap();
    b.upload_input(&[3.]).unwrap();
    assert_ne!(a.input_device_address(), b.input_device_address());
    for _ in 0..4 {
        a.process().unwrap();
        b.process().unwrap();
        a.download_output(&mut out).unwrap();
        assert_eq!(out, [50.]);
        b.download_output(&mut out).unwrap();
        assert_eq!(out, [81.]);
    }
    drop(b);
    let address = a.output_device_address().unwrap();
    for (input, error) in [
        (f32::NAN, GemvError::NonFiniteInput),
        (f32::MAX, GemvError::NonFiniteOutput),
    ] {
        a.upload_input(&[input]).unwrap();
        assert!(matches!(a.process(),Err(Error::Reconstruction(reason)) if reason==error));
        assert_eq!(a.output_device_address().unwrap(), address);
        a.download_output(&mut out).unwrap();
        assert_eq!(out, [50.]);
    }
    a.upload_input(&[-1.]).unwrap();
    a.process().unwrap();
    a.download_output(&mut out).unwrap();
    assert_eq!(out, [-25.]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn full_planes_validate_even_unselected_input_and_warp_tails() {
    let shape = CompactShape {
        channels: 2,
        side: 5,
        grid: 3,
        rank: 2,
        sparse: 33,
        modes: 35,
        outputs: 1,
    };
    let mut fit = vec![0.; shape.words().unwrap()];
    // Select grid (1,2). Only pair 1 of channel 1 contributes X[2,3].
    fit[((2 + 1) * 3 + 2) * 5 + 3] = 2.;
    fit[60 + ((2 + 1) * 5 + 2) * 2 + 1] = -3.;
    fit[120 + 32] = 4.;
    fit[120 + 33 + 32] = 9.;
    fit[120 + 66 + 34] = -2.;
    fit[120 + 66 + 35 + 34 * 50 + 5] = 5.;
    *fit.last_mut().unwrap() = 5.;
    let plan = CompactPlan::new(shape, &fit).unwrap();
    let mut gpu = CudaCompactReconstructor::new(0, &plan).unwrap();
    let mut input = [0.; 50];
    input[38] = 1.;
    input[9] = 2.;
    input[5] = 3.;
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    let mut y = [0.];
    gpu.download_output(&mut y).unwrap();
    assert_eq!(y, [-28.]);
    input[49] = f32::NAN;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::Reconstruction(GemvError::NonFiniteInput))
    ));
    gpu.download_output(&mut y).unwrap();
    assert_eq!(y, [-28.]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn external_capture_preserves_publication_and_accumulates_failures() {
    use cuda_bindings as cuda;
    use cuda_core::IntoResult;
    let shape = CompactShape {
        channels: 1,
        side: 1,
        grid: 1,
        rank: 1,
        sparse: 1,
        modes: 1,
        outputs: 1,
    };
    let plan = CompactPlan::new(shape, &[2., 3., -1., 0., 4., 5., 0.]).unwrap();
    let mut gpu = CudaCompactReconstructor::new(0, &plan).unwrap();
    gpu.upload_input(&[2.]).unwrap();
    gpu.process().unwrap();
    assert!(gpu.capture_projection().is_err());
    let published = gpu.output_device_address().unwrap();
    let input = gpu.input_device_address();
    let stream = gpu.stream_handle().cast();
    let mut source = std::ptr::null_mut();
    let mut exec = std::ptr::null_mut();
    // SAFETY: The owner retains its stream, one-word allocations and projection
    // resources through graph destruction. Each transfer below is exactly four
    // bytes and all GPU accesses are ordered on the same synchronized stream.
    unsafe {
        cuda::cuStreamBeginCapture_v2(
            stream,
            cuda::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .result()
        .unwrap();
        let (output, status) = gpu.capture_projection().unwrap();
        assert_ne!(output, published);
        cuda::cuStreamEndCapture(stream, &mut source)
            .result()
            .unwrap();
        cuda::cuGraphInstantiateWithFlags(&mut exec, source, 0)
            .result()
            .unwrap();
        cuda::cuMemsetD8Async(status, 255, 4, stream)
            .result()
            .unwrap();
        for (x, expected) in [(3f32, u32::MAX), (f32::NAN, 1), (4., 1)] {
            cuda::cuMemcpyHtoDAsync_v2(input, (&raw const x).cast(), 4, stream)
                .result()
                .unwrap();
            cuda::cuGraphLaunch(exec, stream).result().unwrap();
            cuda::cuStreamSynchronize(stream).result().unwrap();
            let mut flag = 0u32;
            cuda::cuMemcpyDtoH_v2((&raw mut flag).cast(), status, 4)
                .result()
                .unwrap();
            assert_eq!(flag, expected);
            if flag == u32::MAX {
                let mut y = 0f32;
                cuda::cuMemcpyDtoH_v2((&raw mut y).cast(), output, 4)
                    .result()
                    .unwrap();
                assert_eq!(y, 75.);
            }
        }
        cuda::cuGraphExecDestroy(exec).result().unwrap();
        cuda::cuGraphDestroy(source).result().unwrap();
    }
    let mut y = [0.];
    gpu.download_output(&mut y).unwrap();
    assert_eq!(y, [50.]);
    gpu.process().unwrap();
    gpu.download_output(&mut y).unwrap();
    assert_eq!(y, [100.]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn changing_planes_join_grid_and_correction_before_publication() {
    for sparse in [33, 256] {
        check_changing_planes(sparse);
    }
}

fn check_changing_planes(sparse: usize) {
    let shape = CompactShape {
        channels: 2,
        side: 2,
        grid: 2,
        rank: 2,
        sparse,
        modes: 3,
        outputs: 3,
    };
    // Exact small integers. Change both the grid and residual on each replay.
    let mut fit: Vec<f32> = (0..shape.words().unwrap())
        .map(|i| (i % 7) as f32 - 3.)
        .collect();
    let start = 2 * 2 * 2 * 2 * 2 + 3 * sparse;
    for (i, offset) in fit[start..start + 3 * sparse].iter_mut().enumerate() {
        *offset = (i % 8) as f32;
    }
    let rows = fit.len() - 3;
    fit[rows..].copy_from_slice(&[3., 0., 2.]);
    let plan = CompactPlan::new(shape, &fit).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaCompactReconstructor::new(0, &plan).unwrap();
    for frame in 0..64 {
        let input: [f32; 8] = std::array::from_fn(|i| ((i + frame) % 11) as f32 - 5.);
        let mut expected = [0.; 3];
        let mut actual = [0.; 3];
        cpu.apply(&plan, &mut expected, &input).unwrap();
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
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
    let mut cuda = CudaCompactReconstructor::new(0, &plan).unwrap();
    cuda.upload_input(&x).unwrap();
    cuda.process().unwrap();
    cuda.download_output(&mut y).unwrap();
    assert_eq!(y, [3. * 19. - 578. + 2.]);
    use filtergraph_algorithms::SampleMetadata;
    use filtergraph_cuda::CudaProgressiveCompact;
    let mut split = CudaProgressiveCompact::with_split_stencil(0, &plan, 17, &[0], 1).unwrap();
    let end = |id| SampleMetadata::new(id, 0).with_terminal(true);
    assert!(split.process_block(&x, end(1)).unwrap());
    let mut actual = [0.];
    split.download_output(&mut actual).unwrap();
    assert_eq!(actual, y);
    for (id, value, reason) in [
        (2, f32::MAX, GemvError::NonFiniteOutput),
        (3, f32::NAN, GemvError::NonFiniteInput),
    ] {
        assert!(matches!(split.process_block(&[value; 578], end(id)),
            Err(Error::Reconstruction(e)) if e == reason));
        split.download_output(&mut actual).unwrap();
        assert_eq!(actual, y);
    }
    split.reset().unwrap();
    assert!(split.process_block(&[0.; 578], end(1)).unwrap());
    split.download_output(&mut actual).unwrap();
    assert_eq!(actual, [0.]);
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn stencil_impulses_cover_every_lane_and_exception_at_last_valid_origin() {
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
    // Two separable factors per channel, each 1×17. Keep the grid and
    // modal term zero so every independent impulse has an exact sum.
    let weights = 4 * shape.side;
    for j in 0..64 {
        data[weights + j] = (j + 1) as f32;
        data[weights + 64 + j] = (577 - j) as f32;
    }
    for j in 0..512 {
        data[start + 512 + j] = (j + 1) as f32;
    }
    data[start + 1024] = 18.;
    data[start + 1025] = 1.;
    let plan = CompactPlan::new(shape, &data).unwrap();
    let mut gpu = CudaCompactReconstructor::new(0, &plan).unwrap();
    let mut x = [0.; 578];
    let mut y = [0.];
    for column in 0..578 {
        x[column] = 1.;
        gpu.upload_input(&x).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut y).unwrap();
        x[column] = 0.;
        let (plane, row, col) = (column / 289, column / 17 % 17, column % 17);
        let tap = if row == 0 || col == 0 {
            0
        } else {
            plane * 256 + (row - 1) * 16 + col
        };
        let exception = if column >= 514 { 578 - column } else { 0 };
        assert_eq!(y[0], (tap + exception) as f32, "input {column}");
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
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
    let mut gpu = CudaCompactReconstructor::new(0, &plan).unwrap();
    let mut x = [0.; 512];
    x[1] = 3.;
    let mut y = [0.; 2];
    for value in [1.0001, 2.] {
        x[0] = value;
        gpu.upload_input(&x).unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut y).unwrap();
        let expected = [value, if value == 2. { 8. } else { 7. }];
        assert_eq!(y, expected);
        x[0] = 65520.;
        gpu.upload_input(&x).unwrap();
        assert!(gpu.process().is_err());
        gpu.download_output(&mut y).unwrap();
        assert_eq!(y, expected);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn protected_modes_cross_warp_groups_and_projection_chunks() {
    // Q selects the final P rows. The very last row is in a second
    // 8192-row pass and is alone in the last restoration block.
    let n = 8193;
    for p in [9, 31, 32] {
        let shape = CompactShape {
            channels: 2,
            side: 16,
            grid: 1,
            rank: 1,
            sparse: 64,
            modes: p + 1,
            outputs: n,
        };
        let mut fit = vec![0.; shape.words().unwrap() + 512 + 2 * n + 2];
        fit[0] = 1.;
        fit[32] = 1.;
        let left = 64 + 128 * n;
        let right = left + n * (p + 1);
        for j in 0..p {
            fit[left + (n - p + j) * (p + 1) + j] = 1.;
            fit[right + j * 512 + j + 1] = 1.;
        }
        let tag = fit.len() - 2;
        fit[tag..].copy_from_slice(&[-1., p as f32]);
        let plan = CompactPlan::new(shape, &fit).unwrap();
        let mut gpu = CudaCompactReconstructor::new(0, &plan).unwrap();
        let mut y = vec![0.; n];
        for sign in [1., -1.] {
            let x: [f32; 512] = std::array::from_fn(|i| sign * (i + 1) as f32);
            gpu.upload_input(&x).unwrap();
            gpu.process().unwrap();
            gpu.download_output(&mut y).unwrap();
            assert!(y[..n - p].iter().all(|&value| value == sign));
            assert_eq!(&y[n - p..], &x[1..=p]);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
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
    use filtergraph_cuda::CudaProgressiveCompact;
    let mut op = CudaProgressiveCompact::with_early_stencil(0, &plan, 16, &[0, 16], 2, 1).unwrap();
    assert!(!op.process_block(&[7.; 1024], first(1)).unwrap());
    assert!(op.process_block(&[0.; 1024], first(1)).is_err());
    assert!(!op.process_block(&[2.; 1024], first(2)).unwrap());
    assert!(op.process_block(&[5.; 1024], last(2)).unwrap());
    op.download_output(&mut y).unwrap();
    assert!(!op.process_block(&[1.; 1024], first(3)).unwrap());
    assert!(op.process_block(&[f32::NAN; 1024], last(3)).is_err());
    op.download_output(&mut y).unwrap();
    assert_eq!(&y[..8], &[6.; 8]);
    assert_eq!(y[8], 16.);
}
