//! Measure synchronous device-resident replay. Each output line is one call in nanoseconds.
use std::{
    env,
    error::Error,
    io::{self, Write},
    time::Instant,
};

use filtergraph_algorithms::{
    PixelValidityF32, PixelValidityF32Configuration, schemas::CALIBRATED_PIXELS_V1,
};
use filtergraph_cuda::CudaGraphBuilder;

fn detector_frame(len: usize) -> Vec<f32> {
    const EDGES: [u32; 14] = [
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_beef,
        0xffc0_beef,
        0x7f80_0001,
        0xff80_0001,
    ];
    let mut state = 0x5f37_59df_u32;
    (0..len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(EDGES.get(i % 257).copied().unwrap_or(state))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [backend, pixels, warmup, samples] = args.as_slice() else {
        return Err("expected: nvrtc|oxide PIXELS WARMUP_REPLAYS MEASURED_REPLAYS".into());
    };
    let len: usize = pixels.parse()?;
    let warmup: usize = warmup.parse()?;
    let samples: usize = samples.parse()?;
    if samples == 0 {
        return Err("at least one measured replay is required".into());
    }
    let mut cpu = PixelValidityF32::prepare(PixelValidityF32Configuration {
        extent: len,
        input_schema: CALIBRATED_PIXELS_V1.into(),
    })?;
    let mut builder = match backend.as_str() {
        "nvrtc" => CudaGraphBuilder::new(0)?,
        "oxide" => CudaGraphBuilder::new_with_oxide_pixel_validity(0)?,
        _ => return Err("expected backend nvrtc or oxide".into()),
    };
    let image = builder.input_f32(len)?;
    let validity = builder.pixel_validity_f32(&image)?;
    let mut graph = builder.build()?;

    let input = detector_frame(len);
    // Make every validity flag change on the second frame, including grid-stride tails.
    let first: Vec<_> = input
        .iter()
        .map(|p| if p.is_finite() { f32::NAN } else { 1.0 })
        .collect();
    let mut expected = vec![false; len];
    let mut actual = vec![false; len];
    let mut verify = |frame: &[f32], flags: &[bool]| -> Result<(), Box<dyn Error>> {
        PixelValidityF32::process(&mut cpu, frame, &mut expected)?;
        if let Some(i) = flags.iter().zip(&expected).position(|(a, b)| a != b) {
            return Err(format!(
                "pixel {i} (bits {:08x}): expected {}, got {}",
                frame[i].to_bits(),
                expected[i],
                flags[i]
            )
            .into());
        }
        Ok(())
    };
    graph.upload(&image, &first)?;
    graph.process()?;
    graph.download(&validity, &mut actual)?;
    verify(&first, &actual)?;

    graph.upload(&image, &input)?;
    for _ in 0..warmup {
        graph.process()?;
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        graph.process()?;
        times.push(start.elapsed());
    }
    graph.download(&validity, &mut actual)?;
    verify(&input, &actual)?;

    let mut out = io::BufWriter::new(io::stdout().lock());
    for time in times {
        writeln!(out, "{}", time.as_nanos())?;
    }
    out.flush()?;
    Ok(())
}
