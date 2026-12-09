//! Replay the geometry in examples/pwfs-filter-chain.conf with synthetic coefficients.
//! Run with: cargo run -p filtergraph-cuda --features cuda --example pwfs

use filtergraph_algorithms::{PreparedGemv, PyramidPixelImagePlan};
use filtergraph_cuda::PyramidPupilReconstruction;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pyramid = PyramidPixelImagePlan::from_detector_pupils(
        (4, 4),
        (2, 2),
        &[(0, 0), (0, 2), (2, 0), (2, 2)],
        vec![true, false, true, true],
    )?;
    let reconstructor = PreparedGemv::new(
        2,
        12,
        vec![
            1.0, 0.0, -0.5, 0.25, 0.0, 0.0, 0.0, -0.25, 0.5, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0,
            -0.25, 0.5, 0.25, 0.0, 0.0, -0.5, 0.0, -0.75,
        ]
        .into(),
    )?;
    let device = std::env::args()
        .nth(1)
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(0);
    let mut graph = PyramidPupilReconstruction::new(device, &pyramid, &reconstructor)?;
    let mut image = [0.0; 16];
    let mut pixels = [0.0; 12];
    let mut mean = 0.0;
    let mut reconstructed = [0.0; 2];
    for frame in 0..4 {
        for (index, pixel) in image.iter_mut().enumerate() {
            *pixel = (index + 1 + frame * (index % 3 + 1)) as f32;
        }
        graph.process(&image, &mut pixels, &mut mean, &mut reconstructed)?;
        println!(
            "frame={frame} mean={mean} reconstruction_pixels={pixels:?} reconstructed={reconstructed:?}"
        );
    }
    Ok(())
}
