//! Replay CPU filter banks for cross-language qualification.
//!
//! Pass a frame count and one or more JSON calibration paths. For each
//! frame, exchange one little-endian f32 input/output vector per bank in
//! argument order. The caller supplies the individual graph port samples.
use std::fs::File;
use std::io::{self, BufReader, Read, Write};

use filtergraph_algorithms::{AlgorithmPlan, LocalFilterBankPlan, LocalFilterBankWorkspace};
use serde::Deserialize;

#[derive(Deserialize)]
struct Calibration {
    inputs: usize,
    widths: Vec<usize>,
    ranks: Vec<usize>,
    indices: Vec<usize>,
    coefficients: Vec<f32>,
}

struct Bank {
    plan: LocalFilterBankPlan<f32>,
    work: LocalFilterBankWorkspace<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    bytes: Vec<u8>,
}

// Retain a symbol for inspection of the optimized, monomorphized calculation.
#[inline(never)]
fn apply(bank: &mut Bank) -> Result<(), filtergraph_algorithms::GemvError> {
    bank.plan.process(&mut bank.y, &mut bank.work, &bank.x)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let frames: usize = args.next().ok_or("expected frame count")?.parse()?;
    let mut banks = Vec::new();
    for path in args {
        let c: Calibration = serde_json::from_reader(BufReader::new(File::open(path)?))?;
        let plan =
            LocalFilterBankPlan::new(c.inputs, c.widths, c.ranks, c.indices, &c.coefficients)?;
        let n = plan.output_count();
        banks.push(Bank {
            bytes: vec![0; 4 * c.inputs.max(n)],
            x: vec![0.0; c.inputs],
            y: vec![0.0; n],
            work: plan.workspace(),
            plan,
        });
    }
    if banks.is_empty() || frames == 0 {
        return Err("expected calibrations and frames".into());
    }
    let mut source = io::stdin().lock();
    let mut sink = io::stdout().lock();
    for _ in 0..frames {
        for b in &mut banks {
            source.read_exact(&mut b.bytes[..4 * b.x.len()])?;
            for (v, bytes) in b.x.iter_mut().zip(b.bytes.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*bytes);
            }
            apply(b)?;
            for (v, bytes) in b.y.iter().zip(b.bytes.as_chunks_mut::<4>().0) {
                *bytes = v.to_le_bytes();
            }
            sink.write_all(&b.bytes[..4 * b.y.len()])?;
            sink.flush()?;
        }
    }
    Ok(())
}
