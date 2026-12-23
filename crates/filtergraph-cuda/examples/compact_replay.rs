//! Offline cross-backend replay. Read one packed FP32 fit, then one input
//! per frame from stdin. Write one output per frame. All words are little endian.
//! Arguments: backend (cpu, scalar, cuda), C S P R K M N and frame count.
//! Optionally append a positive repeat count to time the last resident input.
//! Build with filtergraph-algorithms/blas to enable native CPU dispatch.
use filtergraph_algorithms::{CompactPlan, CompactShape};
use filtergraph_cuda::CudaCompactReconstructor;
use std::io::{Read, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let backend = args.next().ok_or("missing backend")?;
    let dims = args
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
    let mut data = vec![0.; shape.words()?];
    read(&mut data)?;
    let plan = CompactPlan::new(shape, &data)?;
    drop(data);
    let mut cpu = plan.workspace();
    let mut gpu = match backend.as_str() {
        "cuda" => Some(CudaCompactReconstructor::new(0, &plan)?),
        "scalar" => {
            cpu.use_scalar();
            None
        }
        "cpu" => None,
        _ => return Err("expected cuda, cpu or scalar".into()),
    };
    if gpu.is_none() {
        eprintln!("AVX-512 selected: {}", cpu.avx512());
    }
    if frames == 0 {
        return Err("at least one frame required".into());
    }
    let mut x = vec![0.; channels * side * side];
    let mut y = vec![0.; outputs];
    for _ in 0..frames {
        read(&mut x)?;
        if let Some(gpu) = gpu.as_mut() {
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
