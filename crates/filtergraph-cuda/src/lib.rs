//! Prepared CUDA graphs for detector and pyramid pupil processing.
#![cfg(feature = "cuda")]

mod block_input;
mod command_conditioning;
mod cublas;
mod driver;
mod frame_assembler;
mod gpu;
mod graph;
mod pdm_offset;
mod pyramid;
mod replay;
mod resident_vector;
mod signed_calibration;
mod vdm_shape_offset;
mod vector;

pub use command_conditioning::CudaCommandConditioning;
pub use frame_assembler::{CudaCalibratedFrameAssembler, CudaDetectorFrameAssembler};
pub use graph::{CudaBlockCalibration, CudaGraph, CudaGraphBuilder, CudaPort};
pub use pdm_offset::CudaPdmOffsetGraph;
pub use replay::PyramidPupilReconstruction;
#[cfg(feature = "device-buffers")]
pub use replay::device::DevicePyramidPupilReconstruction;
pub use signed_calibration::CudaPixelCalibrationF32;
pub use vdm_shape_offset::CudaVdmShapeOffset;
pub use vector::CudaVectorGraph;

use filtergraph_algorithms::{
    DeclarationParameterError, DeclarationPreparationError, DeclarationProcessError,
    DetectorFrameAssemblerProcessError, DetectorReadoutCalibrationError,
    DetectorReadoutCalibrationProcessError, DetectorReadoutProfileError, PixelCalibrationError,
    PixelCalibrationF32Error, PixelCalibrationReadoutU16F32PreparationError,
    PixelCalibrationRowU16F32PreparationError, PixelCalibrationRowU16F32ProcessError, ProcessError,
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
    SignedCalibrationPreparation(#[from] DeclarationPreparationError<PixelCalibrationF32Error>),
    #[error(transparent)]
    SignedCalibrationSample(#[from] DeclarationProcessError<PixelCalibrationF32Error>),
    #[error(transparent)]
    SignedCalibrationParameter(#[from] DeclarationParameterError<PixelCalibrationError>),
    #[error(transparent)]
    BlockExtent(#[from] ProcessError),
    #[error(transparent)]
    DetectorFrameAssemblerPreparation(
        #[from] DeclarationPreparationError<DetectorReadoutProfileError>,
    ),
    #[error(transparent)]
    DetectorFrameAssembler(#[from] DetectorFrameAssemblerProcessError),
    #[error(transparent)]
    Vector(#[from] filtergraph_algorithms::VectorLinearCombinationError),
    #[error(transparent)]
    PdmEngineeringOffset(#[from] filtergraph_algorithms::PdmEngineeringOffsetError),
    #[error(transparent)]
    PdmEngineeringOffsetPlan(#[from] filtergraph_algorithms::PdmEngineeringOffsetPlanError),
    #[error(transparent)]
    PdmSystemFlat(#[from] filtergraph_algorithms::PdmSystemFlatError),
    #[error(transparent)]
    PdmSystemFlatPlan(#[from] filtergraph_algorithms::PdmSystemFlatPlanError),
    #[error(transparent)]
    VdmShapeOffsetPlan(#[from] filtergraph_algorithms::VdmShapeOffsetPlanError),
    #[error(transparent)]
    PdmCommandPreparation(
        #[from] DeclarationPreparationError<filtergraph_algorithms::PdmCommandF32PreparationError>,
    ),
    #[error(transparent)]
    VectorConditioningPreparation(
        #[from]
        DeclarationPreparationError<filtergraph_algorithms::VectorConditioningPreparationError>,
    ),
    #[error(transparent)]
    CommandConditioning(#[from] filtergraph_algorithms::PdmCommandError),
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
