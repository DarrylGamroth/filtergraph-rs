//! Offline optical validation of dense or compact projection and two corrections.
//! With --verify, compact inputs also carry a common raw increment per
//! frame. Emit GPU raw, guard and correction, CPU raw, guard and correction,
//! then the three tracking projections after checking their exact CPU match.
//! Both correction paths consume the supplied common increment in this mode.
//! Arguments: [--verify] N K M frames [channels side grid rank sparse modes words].
//! Stdin: N u32 widths, concatenated u32 indices, then f32 calibrations for
//! neighbours, piston and inverse (row-major dense or packed compact).
//! Each request is K sensor samples and N adopted commands. Return the raw,
//! guarded and corrected N-vectors. Little endian throughout. The host observes
//! every intermediate for correctness. This is not a timing harness.
use filtergraph_algorithms::{
    AlgorithmPlan, CompactPlan, CompactShape, DenseVectorReconstructorF32,
    DenseVectorReconstructorF32Configuration, DifferentialPistonPlan, NeighbourRegularizationPlan,
};
use filtergraph_cuda::{
    CudaCompactReconstructor, CudaDenseVectorReconstructor, CudaPistonCorrection,
    CudaTrackingProjections,
};
use std::io::{Read, Write};

fn read_words<T>(
    input: &mut impl Read,
    dst: &mut [T],
    decode: fn([u8; 4]) -> T,
) -> std::io::Result<()> {
    let mut buffer = [0u8; 16384];
    for chunk in dst.chunks_mut(buffer.len() / 4) {
        let bytes = &mut buffer[..4 * chunk.len()];
        input.read_exact(bytes)?;
        for (v, &word) in chunk.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *v = decode(word);
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let verify = std::env::args().nth(1).as_deref() == Some("--verify");
    let args = std::env::args()
        .skip(if verify { 2 } else { 1 })
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let &[n, k, m, frames, ref geometry @ ..] = args.as_slice() else {
        return Err("expected N K M frames".into());
    };
    let mut input = std::io::stdin().lock();
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let mut widths = vec![0; n];
    read_words(&mut input, &mut widths, |b| u32::from_le_bytes(b) as usize)?;
    let taps = widths
        .iter()
        .try_fold(0usize, |s, &v| s.checked_add(v))
        .ok_or("tap count")?;
    let mut indices = vec![0; taps];
    read_words(&mut input, &mut indices, |b| u32::from_le_bytes(b) as usize)?;
    let mut data = |count| -> std::io::Result<Vec<f32>> {
        let mut v = vec![0.; count];
        read_words(&mut input, &mut v, f32::from_le_bytes)?;
        Ok(v)
    };
    let bank = NeighbourRegularizationPlan::new(
        &widths,
        &indices,
        &data(taps.checked_add(n).ok_or("weights")?)?,
    )?;
    let count = n
        .checked_mul(2)
        .and_then(|s| s.checked_add(k))
        .and_then(|s| s.checked_mul(m))
        .ok_or("mode count")?;
    let modes = DifferentialPistonPlan::new(n, k, m, &data(count)?)?;
    let mut guard = CudaPistonCorrection::neighbours(0, &bank)?;
    let mut piston = CudaPistonCorrection::differential(0, &modes)?;
    type Projector = Box<dyn FnMut(&[f32], &mut [f32]) -> Result<(), filtergraph_cuda::Error>>;
    let mut cpu = None;
    let mut project: Projector = match *geometry {
        [] if !verify => {
            let p =
                DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                    input_count: k,
                    output_count: n,
                    input_schema: "org.example.ordered/1".into(),
                    output_schema: "org.example.increment/1".into(),
                    reconstructor_schema: "org.example.inverse/1".into(),
                    initial_reconstructor: Some(data(n.checked_mul(k).ok_or("dense size")?)?),
                    coefficient_storage: "fp32".into(),
                })?;
            let mut op = CudaDenseVectorReconstructor::new(0, p.plan())?;
            Box::new(move |x, y| {
                op.upload_input(x)?;
                op.process()?;
                op.download_output(y)
            })
        }
        [channels, side, grid, rank, sparse, residual_modes, words] => {
            let shape = CompactShape {
                channels,
                side,
                grid,
                rank,
                sparse,
                modes: residual_modes,
                outputs: n,
            };
            if side.checked_mul(side).and_then(|s| s.checked_mul(channels)) != Some(k) {
                return Err("measurement count".into());
            }
            let p = CompactPlan::new(shape, &data(words)?)?;
            let mut op = CudaCompactReconstructor::new(0, &p)?;
            if verify {
                cpu = Some((p.workspace(), p, CudaTrackingProjections::new(0, &modes)?));
            }
            Box::new(move |x, y| {
                op.upload_input(x)?;
                op.process()?;
                op.download_output(y)
            })
        }
        _ => return Err("wrong geometry".into()),
    };
    let mut x = vec![0.; k];
    let mut adopted = vec![0.; n];
    let mut y = vec![0.; n];
    let mut supplied = vec![0.; n];
    for frame in 0..frames {
        read_words(&mut input, &mut x, f32::from_le_bytes)?;
        read_words(&mut input, &mut adopted, f32::from_le_bytes)?;
        if verify {
            read_words(&mut input, &mut supplied, f32::from_le_bytes)?;
        }
        project(&x, &mut y)?;
        for stage in 0..3 {
            if stage == 1 && verify {
                y.copy_from_slice(&supplied);
            }
            if stage != 0 {
                let (node, aux) = if stage == 1 {
                    (&mut guard, &adopted)
                } else {
                    (&mut piston, &x)
                };
                node.upload_inputs(&y, aux)?;
                node.process()?;
                node.download_output(&mut y)?;
            }
            for v in &y {
                output.write_all(&v.to_le_bytes())?;
            }
        }
        if let Some((work, op, tracker)) = &mut cpu {
            let mut raw = vec![0.; n];
            work.apply(op, &mut raw, &x)?;
            let mut guarded = vec![0.; n];
            bank.process(&mut guarded, &mut bank.workspace(), (&supplied, &adopted))?;
            let mut corrected = vec![0.; n];
            modes.process(&mut corrected, &mut modes.workspace(), (&guarded, &x))?;
            let mut projections = vec![0.; 3 * m];
            let mut device = vec![0.; 3 * m];
            modes.tracking_projections(
                &mut projections,
                &mut vec![0.; 512 + 3 * m],
                &x,
                &supplied,
                &adopted,
            )?;
            tracker.upload_inputs(&x, &supplied, &adopted)?;
            tracker.process()?;
            tracker.download_output(&mut device)?;
            for (a, b) in device.iter().zip(&projections) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "tracking readouts at frame {frame}"
                );
            }
            for v in raw.iter().chain(&guarded).chain(&corrected).chain(&device) {
                output.write_all(&v.to_le_bytes())?;
            }
        }
        output.flush()?;
    }
    Ok(())
}
