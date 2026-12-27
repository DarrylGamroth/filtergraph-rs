//! Offline verification of prepared surface solvers on identical little-endian
//! fixtures. See the field order in read_group. No instrument constants.
use filtergraph_algorithms::{CoupledSurfacePlan, SurfaceLimits, SurfaceOutcome};
use filtergraph_cuda::CudaCoupledSurface;
use std::io::{self, Read};

fn next<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn word(input: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(next(input)?))
}
fn single(input: &mut impl Read) -> io::Result<f32> {
    Ok(f32::from_le_bytes(next(input)?))
}
fn double(input: &mut impl Read) -> io::Result<f64> {
    Ok(f64::from_le_bytes(next(input)?))
}
fn request(input: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    (0..len).map(|_| single(input)).collect()
}

fn read_group(input: &mut impl Read) -> io::Result<()> {
    let n = word(input)? as usize;
    let edges = word(input)?;
    let cases = word(input)?;
    assert!((2..=4096).contains(&n) && edges as usize <= 2 * n * n);
    let max_sweeps = word(input)?;
    let limits = SurfaceLimits {
        stroke: single(input)?,
        slew: single(input)?,
        difference: double(input)?,
        inset: double(input)?,
        max_sweeps,
    };
    let index = (0..n * n)
        .map(|_| word(input))
        .collect::<io::Result<Vec<_>>>()?;
    let basis = (0..n * n)
        .map(|_| double(input))
        .collect::<io::Result<Vec<_>>>()?;
    let pairs = (0..edges)
        .map(|_| Ok([word(input)?, word(input)?]))
        .collect::<io::Result<Vec<_>>>()?;
    let prepare =
        |screen| CoupledSurfacePlan::new(n, &index, &basis, &pairs, limits, screen).unwrap();
    let plan = prepare(true).with_fused_scan();
    eprintln!("side={n} fused_scan={}", plan.uses_fused_scan());
    let full = prepare(false);
    let len = plan.calibration().count;
    let mut workspace = plan.workspace();
    let mut gpu = CudaCoupledSurface::new(0, &plan).unwrap();
    let mut checks = 0;
    let mut holds = 0;
    for frame in 0..cases {
        let prior = request(input, len)?;
        let command = request(input, len)?;
        let expected = request(input, len)?;
        let outcome = SurfaceOutcome {
            sweeps: word(input)?,
            held: word(input)? != 0,
            checks: word(input)?,
        };
        checks += outcome.checks;
        holds += u32::from(outcome.held);
        for backend in ["complete", "screen", "cuda"] {
            let mut result = command.clone();
            let got = match backend {
                "complete" => full.project(&mut workspace, &mut result, &prior).unwrap(),
                "screen" => plan.project(&mut workspace, &mut result, &prior).unwrap(),
                _ => gpu.project(&mut result, &prior).unwrap(),
            };
            let mut target = outcome;
            if backend == "complete" {
                target.checks = 0;
            }
            assert_eq!(got, target, "{backend} frame {frame}");
            for (k, (x, y)) in result.iter().zip(&expected).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{backend} frame {frame} index {k}: {x} vs {y}"
                );
            }
        }
    }
    println!(
        "CPU complete, CPU screened and CUDA match: side={n} cases={cases} checks={checks} holds={holds}"
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let mut input = io::BufReader::new(io::stdin().lock());
    let groups = word(&mut input)?;
    assert!(groups > 0);
    for _ in 0..groups {
        read_group(&mut input)?;
    }
    assert_eq!(input.read(&mut [0])?, 0);
    Ok(())
}
