//! GPU-resident pyramid wavefront sensor normalization and dense reconstruction.
//! Enable the `cuda` feature to prepare and replay the complete-frame chain.
#![cfg(feature = "cuda")]

mod gpu;
mod pyramid;
mod replay;

pub use gpu::Error;
pub use replay::PyramidPupilReconstruction;
#[cfg(feature = "device-buffers")]
pub use replay::device::DevicePyramidPupilReconstruction;

use gpu::{DeviceMatrix, Gpu};
