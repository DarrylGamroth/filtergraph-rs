//! Prepared CUDA graphs for complete-frame detector and pyramid pupil processing.
#![cfg(feature = "cuda")]

mod gpu;
mod graph;
mod pyramid;
mod replay;

pub use gpu::Error;
pub use graph::{CudaGraph, CudaGraphBuilder, CudaPort};
pub use replay::PyramidPupilReconstruction;
#[cfg(feature = "device-buffers")]
pub use replay::device::DevicePyramidPupilReconstruction;

use gpu::{DeviceMatrix, Gpu};
