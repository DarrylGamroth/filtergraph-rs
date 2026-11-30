//! Replay Float32 modal LQG frames through the prepared native declaration.

use filtergraph_algorithms::{ModalLqgF32, ModalLqgF32Configuration};
use std::{
    error::Error,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

const COEFFICIENT_COUNT: usize = 11;
const ATOL: f64 = 2e-4;
const RTOL: f64 = 2e-5;

fn read_bank(path: &Path) -> Result<ModalLqgF32Configuration, Box<dyn Error>> {
    let mut columns: [Vec<f32>; COEFFICIENT_COUNT] = core::array::from_fn(|_| Vec::new());
    for (mode, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let line = line?;
        let mut fields = line.split('\t');
        for column in &mut columns {
            let value = fields
                .next()
                .ok_or_else(|| format!("bank row {} must have eleven columns", mode + 1))?;
            column.push(
                value
                    .trim()
                    .parse()
                    .map_err(|error| format!("bank row {}: {error}", mode + 1))?,
            );
        }
        if fields.next().is_some() {
            return Err(format!("bank row {} must have eleven columns", mode + 1).into());
        }
    }
    Ok(ModalLqgF32Configuration {
        mode_count: columns[0].len(),
        initial_coefficients: Some(columns.into_iter().flatten().collect()),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: modal_lqg_replay BANK.tsv REPLAY.tsv";
    let bank = args.next().ok_or(usage)?;
    let replay = args.next().ok_or(usage)?;
    if args.next().is_some() {
        return Err(usage.into());
    }

    let configuration = read_bank(Path::new(&bank))?;
    let n = configuration.mode_count;
    let mut prepared = ModalLqgF32::prepare(configuration)?;
    let mut command = vec![0.0; n];
    let mut values = Vec::with_capacity(3 * n);
    let (mut frame_count, mut max_error) = (0, 0.0_f64);
    for line in BufReader::new(File::open(replay)?).lines() {
        let line = line?;
        frame_count += 1;
        let mut fields = line.split('\t').map(str::trim);
        let valid = match fields.next() {
            Some("0") => false,
            Some("1") => true,
            _ => return Err(format!("frame {frame_count}: validity must be 0 or 1").into()),
        };
        values.clear();
        for field in fields {
            let value: f32 = field
                .parse()
                .map_err(|error| format!("frame {frame_count}: {error}"))?;
            values.push(value);
        }
        if values.len() != 3 * n {
            return Err(format!(
                "frame {frame_count}: expected {n} residuals, applied commands, and expected commands each"
            )
            .into());
        }
        let (residual, tail) = values.split_at(n);
        let (applied, expected) = tail.split_at(n);
        ModalLqgF32::process(&mut prepared, residual, applied, &[valid], &mut command)
            .map_err(|error| format!("frame {frame_count}: {error}"))?;
        for (mode, (&actual, &expected)) in command.iter().zip(expected).enumerate() {
            let reference = f64::from(expected);
            let error = (f64::from(actual) - reference).abs();
            if !actual.is_finite()
                || !reference.is_finite()
                || error > ATOL + RTOL * reference.abs()
            {
                return Err(format!(
                    "frame {frame_count}, mode {}: expected {expected}, got {actual} (absolute error {error})",
                    mode + 1
                )
                .into());
            }
            max_error = max_error.max(error);
        }
    }
    if frame_count == 0 {
        return Err("replay must contain at least one frame".into());
    }
    println!("{frame_count} frames, {n} modes, maximum absolute command error {max_error:e}");
    Ok(())
}
