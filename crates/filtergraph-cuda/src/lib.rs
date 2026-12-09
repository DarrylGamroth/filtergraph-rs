//! Prepared CUDA graphs for detector and pyramid pupil processing.
#![cfg(feature = "cuda")]

mod block_input;
mod cublas;
mod driver;
mod frame_assembler;
mod gpu;
mod graph;
mod pyramid;
mod replay;

pub use frame_assembler::CudaDetectorFrameAssembler;
pub use graph::{CudaBlockCalibration, CudaGraph, CudaGraphBuilder, CudaPort};
pub use replay::PyramidPupilReconstruction;
#[cfg(feature = "device-buffers")]
pub use replay::device::DevicePyramidPupilReconstruction;

use filtergraph_algorithms::{
    DeclarationPreparationError, DetectorFrameAssemblerProcessError,
    DetectorReadoutCalibrationError, DetectorReadoutCalibrationProcessError,
    DetectorReadoutProfileError, PixelCalibrationError,
    PixelCalibrationReadoutU16F32PreparationError, PixelCalibrationRowU16F32PreparationError,
    PixelCalibrationRowU16F32ProcessError, ProcessError,
};
use gpu::{DeviceMatrix, Gpu};

/// Preparation, execution and sample errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
    #[error(transparent)]
    RowCalibrationPreparation(
        #[from] DeclarationPreparationError<PixelCalibrationRowU16F32PreparationError>,
    ),
    #[error(transparent)]
    ReadoutCalibrationPreparation(
        #[from] DeclarationPreparationError<PixelCalibrationReadoutU16F32PreparationError>,
    ),
    #[error(transparent)]
    RowCalibrationSample(#[from] PixelCalibrationRowU16F32ProcessError),
    #[error(transparent)]
    ReadoutCalibrationSample(#[from] DetectorReadoutCalibrationProcessError),
    #[error(transparent)]
    RowCalibrationParameter(#[from] PixelCalibrationError),
    #[error(transparent)]
    ReadoutCalibrationParameter(#[from] DetectorReadoutCalibrationError),
    #[error(transparent)]
    BlockExtent(#[from] ProcessError),
    #[error(transparent)]
    DetectorFrameAssemblerPreparation(
        #[from] DeclarationPreparationError<DetectorReadoutProfileError>,
    ),
    #[error(transparent)]
    DetectorFrameAssembler(#[from] DetectorFrameAssemblerProcessError),
    #[error("missing CUDA library: {0}")]
    MissingLibrary(&'static str),
    #[error("incompatible CUDA driver or CUDA 13 library")]
    IncompatibleRuntime,
    #[error("pyramid normalization rejected the sample")]
    InvalidPupil,
    #[error("dense reconstruction produced a nonfinite output")]
    NonFiniteReconstruction,
    #[error("CUDA execution failed previously; prepare a new chain")]
    Faulted,
    #[error("CUDA driver: {0}")]
    Driver(#[from] cuda_core::DriverError),
    #[error("cuBLAS status {0}")]
    Blas(std::ffi::c_int),
}
