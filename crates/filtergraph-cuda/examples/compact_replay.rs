//! Offline cross-backend replay. Read one packed FP32 fit, then one input
//! per frame from stdin. Write one output per frame. All words are little endian.
//! Arguments: backend (cpu, scalar, cuda), C S P R K M N and frame count.
//! Optionally append a positive repeat count to time the last resident input.
//! For extended fits append --words COUNT. For progressive CPU or CUDA
//! replay append --strips ROWS PARTIALS OFFSET... (no repeats). PARTIALS
//! is 0 for the original residual or 1 for the two-level reduction.
//! --split-stencil stages the shared stencil on CPU or forks it on CUDA.
//! Before --strips, --batch COUNT groups ready strips. --overlap enables
//! the captured terminal residual fork on CUDA.
//! Build with filtergraph-algorithms/blas to enable native CPU dispatch.
use filtergraph_algorithms::{CompactPlan, CompactShape, ProgressiveCompact, SampleMetadata};
use filtergraph_cuda::{CudaCompactReconstructor, CudaProgressiveCompact};
use std::io::{Read, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let backend = args.next().ok_or("missing backend")?;
    let args: Vec<_> = args.collect();
    let split = args
        .iter()
        .position(|s| s.starts_with("--"))
        .unwrap_or(args.len());
    let dims = args[..split]
        .iter()
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let (geometry, repeats) = match dims.as_slice() {
        [geometry @ .., n] if geometry.len() == 8 && *n != 0 => (geometry, *n),
        geometry => (geometry, 0),
    };
    let &[channels, side, grid, rank, sparse, modes, outputs, frames] = geometry else {
        return Err("expected C S P R K M N frames".into());
    };
    let shape = CompactShape {
        channels,
        side,
        grid,
        rank,
        sparse,
        modes,
        outputs,
    };
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    let mut read = |values: &mut [f32]| -> std::io::Result<()> {
        let mut bytes = vec![0; std::mem::size_of_val(values)];
        stdin.read_exact(&mut bytes)?;
        for (dst, word) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*word);
        }
        Ok(())
    };
    let mut extra = args[split..].iter();
    let mut words = shape.words()?;
    let mut strips = None;
    let mut batch = 1usize;
    let mut overlap = false;
    let mut split = false;
    let mut interval = None;
    while let Some(flag) = extra.next() {
        match flag.as_str() {
            "--words" => words = extra.next().ok_or("missing fit length")?.parse()?,
            "--batch" => batch = extra.next().ok_or("missing batch size")?.parse()?,
            "--split-stencil" => split = true,
            "--stencil-interval" => {
                split = true;
                interval = Some(extra.next().ok_or("missing stencil interval")?.parse()?);
            }
            "--overlap" if backend == "cuda" => overlap = true,
            "--strips" if repeats == 0 && backend != "scalar" => {
                let rows: usize = extra.next().ok_or("missing strip height")?.parse()?;
                let partials = match extra.next().map(String::as_str) {
                    Some("0") => false,
                    Some("1") => true,
                    _ => return Err("invalid partials flag".into()),
                };
                let order = extra
                    .by_ref()
                    .map(|s| s.parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()?;
                strips = Some((rows, partials, order));
            }
            _ => return Err("unexpected replay options".into()),
        }
    }
    if split && (overlap || strips.as_ref().is_some_and(|(_, partials, _)| *partials)) {
        return Err("split stencil implies the original residual and CUDA overlap".into());
    }
    if strips.is_none() && (split || overlap || batch != 1) {
        return Err("batching requires --strips".into());
    }
    let mut data = vec![0.; words];
    read(&mut data)?;
    let plan = CompactPlan::new(shape, &data)?;
    drop(data);
    let mut cpu = plan.workspace();
    let mut cpu_rows = None;
    let mut gpu_rows = None;
    if let Some((rows, partials, order)) = &strips {
        match backend.as_str() {
            "cpu" if interval.is_some() => {
                cpu_rows = Some(ProgressiveCompact::with_early_stencil(
                    &plan,
                    *rows,
                    order,
                    batch,
                    interval.unwrap(),
                )?)
            }
            "cuda" if interval.is_some() => {
                gpu_rows = Some(CudaProgressiveCompact::with_early_stencil(
                    0,
                    &plan,
                    *rows,
                    order,
                    batch,
                    interval.unwrap(),
                )?)
            }
            "cpu" if split => {
                cpu_rows = Some(ProgressiveCompact::with_split_stencil(
                    &plan, *rows, order, batch,
                )?)
            }
            "cuda" if split => {
                gpu_rows = Some(CudaProgressiveCompact::with_split_stencil(
                    0, &plan, *rows, order, batch,
                )?)
            }
            "cpu" => {
                cpu_rows = Some(ProgressiveCompact::with_batch_size(
                    &plan, *rows, order, *partials, batch,
                )?)
            }
            "cuda" => {
                gpu_rows = Some(CudaProgressiveCompact::with_batch_size(
                    0, &plan, *rows, order, *partials, batch, overlap,
                )?)
            }
            _ => return Err("expected cuda or cpu".into()),
        }
    }
    let mut gpu = match backend.as_str() {
        "cuda" if strips.is_some() => None,
        "cuda" => Some(CudaCompactReconstructor::new(0, &plan)?),
        "scalar" => {
            cpu.use_scalar();
            None
        }
        "cpu" => None,
        _ => return Err("expected cuda, cpu or scalar".into()),
    };
    if gpu.is_none() && gpu_rows.is_none() {
        eprintln!("AVX-512 selected: {}", cpu.avx512());
    }
    if frames == 0 {
        return Err("at least one frame required".into());
    }
    let mut x = vec![0.; channels * side * side];
    let mut y = vec![0.; outputs];
    let mut block = vec![
        0.;
        strips
            .as_ref()
            .map_or(0, |(rows, _, _)| channels * rows * side)
    ];
    for frame in 0..frames {
        read(&mut x)?;
        if let Some((rows, _, order)) = &strips {
            for (i, &offset) in order.iter().enumerate() {
                for (c, plane) in block.chunks_exact_mut(rows * side).enumerate() {
                    let start = (c * side + offset) * side;
                    plane.copy_from_slice(&x[start..start + rows * side]);
                }
                let terminal = i + 1 == order.len();
                let metadata =
                    SampleMetadata::new(frame as u64, offset as u32).with_terminal(terminal);
                let published = if let Some(gpu) = gpu_rows.as_mut() {
                    gpu.process_block(&block, metadata)?
                } else {
                    cpu_rows
                        .as_mut()
                        .unwrap()
                        .process_block(&mut y, &block, metadata)?
                };
                assert_eq!(published, terminal);
            }
            if let Some(gpu) = gpu_rows.as_mut() {
                gpu.download_output(&mut y)?;
            }
        } else if let Some(gpu) = gpu.as_mut() {
            gpu.upload_input(&x)?;
            gpu.process()?;
            gpu.download_output(&mut y)?;
        } else {
            cpu.apply(&plan, &mut y, &x)?;
        }
        for value in &y {
            stdout.write_all(&value.to_le_bytes())?;
        }
        stdout.flush()?;
    }
    if repeats != 0 {
        let expected = y.clone();
        let mut times = Vec::with_capacity(repeats);
        let mut replay = || -> Result<(), Box<dyn std::error::Error>> {
            if let Some(gpu) = &mut gpu {
                gpu.process()?;
            } else {
                cpu.apply(&plan, &mut y, &x)?;
                std::hint::black_box(&y);
            }
            Ok(())
        };
        for _ in 0..repeats.min(128) {
            replay()?;
        }
        for _ in 0..repeats {
            let start = std::time::Instant::now();
            replay()?;
            times.push(start.elapsed().as_nanos());
        }
        if let Some(gpu) = &mut gpu {
            gpu.download_output(&mut y)?;
        }
        assert_eq!(expected, y);
        times.sort_unstable();
        let rank = |p: usize| times[(repeats * p).div_ceil(100) - 1];
        eprintln!(
            "{backend} {repeats} calls, resident p50/p99/max ns {} {} {}",
            rank(50),
            rank(99),
            rank(100)
        );
    }
    Ok(())
}
