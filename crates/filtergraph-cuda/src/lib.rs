//! Prepared CUDA Oxide graphs for the public scientific filtergraph algorithms.
#![cfg(feature = "cuda")]
#![deny(unsafe_op_in_unsafe_fn)]

mod block_input;
#[forbid(unsafe_code)]
mod command_conditioning;
mod coupled_surface;
pub use coupled_surface::CudaCoupledSurface;
mod cublas;
mod device_frame;
pub use device_frame::{DeviceFrame, DeviceSensor};
mod device_validity;
mod driver;
pub mod timing;
pub use device_validity::DevicePixelValidity;
mod frame_assembler;
mod gpu;
mod graph;
mod group;
#[forbid(unsafe_code)]
mod modal_correction;
#[forbid(unsafe_code)]
mod pdm_offset;
mod progressive;
mod pyramid;
pub use progressive::{CudaProgressiveReadout, DeviceReadout};
mod pyramid_blocks;
mod replay;
mod resident_vector;
mod signed_calibration;
#[forbid(unsafe_code)]
mod vdm_shape_offset;
#[forbid(unsafe_code)]
mod vector;

pub use command_conditioning::CudaCommandConditioning;
pub use frame_assembler::{CudaCalibratedFrameAssembler, CudaDetectorFrameAssembler};
pub use graph::{CudaBlockCalibration, CudaGraph, CudaGraphBuilder, CudaHostGraph, CudaPort};
pub use group::{
    CentroidExecution, CudaDualStages, CudaExecutionGroup, CudaGroupInput, CudaGroupNode,
    CudaGroupOptions, CudaGroupStage, CudaGroupWorker, DeviceDual, DeviceStage, GroupCompletion,
};
pub use modal_correction::CudaModalCorrection;
pub use pdm_offset::CudaPdmOffsetGraph;
pub use pyramid_blocks::CudaPyramidPupils;
pub use replay::PyramidPupilReconstruction;
#[cfg(feature = "device-buffers")]
pub use replay::device::DevicePyramidPupilReconstruction;
pub use resident_vector::array_statistics::CudaArrayStatistics;
pub use resident_vector::biquad::CudaBiquadCascade;
pub use resident_vector::calibration_matrix::{
    CudaInteractionMatrixStability, CudaMatchedCalibrationDifferencing,
    CudaStructuredInteractionMatrix,
};
pub use resident_vector::calibration_probe::{CudaCalibrationProbe, CudaDocrimeExcitation};
pub use resident_vector::centroid::{
    CudaCalibratedShackHartmannImage, CudaCenterOfGravity, CudaShackHartmannImage,
    CudaShackHartmannWeightedCentroid, CudaWeightedCenterOfGravity,
};
pub use resident_vector::chopped_difference::{CudaChoppedImageDifference, CudaSccChoppedResidual};
pub use resident_vector::compact::{CudaCompactReconstructor, CudaProgressiveCompact};
pub use resident_vector::corrector_allocation::CudaCorrectorAllocation;
pub use resident_vector::curvature::CudaCurvature;
pub use resident_vector::differential_pupils::{CudaBiOEdgeImage, CudaPyramidImage};
pub use resident_vector::docrime::{CudaDocrimeCovariance, CudaDocrimeInteractionMatrix};
pub use resident_vector::exposure_mean::CudaExposureMean;
pub use resident_vector::indexed_reconstruction::CudaIncrementalDenseReconstructor;
pub use resident_vector::mirror_projection::CudaMirrorProjection;
pub use resident_vector::ml_llowfs::CudaMlLlowfs;
pub use resident_vector::modal_lqg::CudaModalLqg;
pub use resident_vector::optical_gain::{
    CudaOpticalGainDither, CudaOpticalGainEstimator, CudaOpticalGainUpdate,
};
pub use resident_vector::pdm_limits::CudaPdmLimit;
pub use resident_vector::piston_correction::{CudaPistonCorrection, CudaTrackingProjections};
pub use resident_vector::pseudo_open_loop::CudaPseudoOpenLoopReconstruction;
pub use resident_vector::pyramid_reconstruction::CudaPyramidReconstructor;
pub use resident_vector::reconstruction::{CudaDenseVectorReconstructor, FeedbackKernel};
pub use resident_vector::scc_correction::CudaSccCorrection;
pub use resident_vector::scc_pixel_residual::CudaSccPixelResidual;
pub use resident_vector::scc_push_pull::CudaSccPushPullResponse;
pub use resident_vector::scc_spatial_carrier::CudaSccSpatialCarrierDemodulation;
pub use resident_vector::scc_weighted_reconstruction::CudaSccWeightedRegularizedReconstructor;
pub use resident_vector::shack_hartmann_block::{
    CudaShackHartmannMeasurementBlock, CudaShackHartmannReconstruction,
};
pub use resident_vector::shack_hartmann_summary::CudaShackHartmannSummary;
pub use resident_vector::stroke_optimization::CudaPdmStrokeOptimization;
pub use resident_vector::temporal::{
    CudaClosedLoopIntegrator, CudaFrameDelay, CudaIntegrator, CudaLeakyIntegrator,
};
pub use resident_vector::zernike::CudaZernikePupilSignal;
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
    #[cfg(feature = "cutile")]
    #[error("cuTile compilation failed: {0}")]
    TileCompilation(String),
    #[error("{0}")]
    Invalid(&'static str),
    #[error(transparent)]
    StructuredInteractionMatrix(#[from] filtergraph_algorithms::StructuredInteractionMatrixError),
    #[error(transparent)]
    StructuredInteractionMatrixPlan(
        #[from] filtergraph_algorithms::StructuredInteractionMatrixPlanError,
    ),
    #[error(transparent)]
    MatchedCalibrationDifferencing(
        #[from] filtergraph_algorithms::MatchedCalibrationDifferencingError,
    ),
    #[error(transparent)]
    InteractionMatrixStability(#[from] filtergraph_algorithms::InteractionMatrixStabilityError),
    #[error(transparent)]
    InteractionMatrixStabilityProperty(
        #[from]
        filtergraph_algorithms::PropertyError<
            filtergraph_algorithms::InteractionMatrixStabilityCriteriaError,
        >,
    ),
    #[error(transparent)]
    CalibrationProbe(#[from] filtergraph_algorithms::CalibrationProbePlanError),
    #[error(transparent)]
    ModalPushPull(#[from] filtergraph_algorithms::ModalPushPullPlanError),
    #[error(transparent)]
    DocrimeCovariance(#[from] filtergraph_algorithms::DocrimeCovarianceError),
    #[error(transparent)]
    DocrimeInteractionMatrix(#[from] filtergraph_algorithms::DocrimeInteractionMatrixError),
    #[error(transparent)]
    DocrimeOpenLoopProperty(
        #[from]
        filtergraph_algorithms::PropertyError<
            filtergraph_algorithms::DocrimeConditioningCriteriaError,
        >,
    ),
    #[error(transparent)]
    DocrimeClosedLoopProperty(
        #[from]
        filtergraph_algorithms::PropertyError<
            filtergraph_algorithms::DocrimeInteractionMatrixPreparationError,
        >,
    ),
    #[error(transparent)]
    DocrimeExcitation(#[from] filtergraph_algorithms::DocrimeExcitationPlanError),
    #[error(transparent)]
    ControllerProjection(#[from] filtergraph_algorithms::ControllerProjectionError),
    #[error(transparent)]
    ControllerToVdm(#[from] filtergraph_algorithms::ControllerToVdmError),
    #[error(transparent)]
    VdmFeedbackToController(#[from] filtergraph_algorithms::VdmFeedbackToControllerError),
    #[error(transparent)]
    PdmProjection(#[from] filtergraph_algorithms::PdmProjectionError),
    #[error(transparent)]
    VdmToPdm(#[from] filtergraph_algorithms::VdmToPdmError),
    #[error(transparent)]
    PdmFeedbackToVdm(#[from] filtergraph_algorithms::PdmFeedbackToVdmError),
    #[error(transparent)]
    InterActuatorStrokeLimitPlan(#[from] filtergraph_algorithms::InterActuatorStrokeLimitPlanError),
    #[error(transparent)]
    InterActuatorStrokeLimit(#[from] filtergraph_algorithms::InterActuatorStrokeLimitError),
    #[error(transparent)]
    PdmCommandPowerLimit(#[from] filtergraph_algorithms::PdmCommandPowerLimitError),
    #[error(transparent)]
    CorrectorAllocationPreparation(
        #[from]
        DeclarationPreparationError<filtergraph_algorithms::CorrectorAllocationPreparationError>,
    ),
    #[error(transparent)]
    CorrectorAllocation(#[from] filtergraph_algorithms::CorrectorAllocationError),
    #[error(transparent)]
    PdmStrokeOptimizationPlan(#[from] filtergraph_algorithms::PdmStrokeOptimizationPlanError),
    #[error(transparent)]
    PdmStrokeOptimization(#[from] filtergraph_algorithms::PdmStrokeOptimizationError),
    #[error(transparent)]
    PyramidPixels(#[from] filtergraph_algorithms::PyramidPixelError),
    #[error(transparent)]
    PyramidPixelParameters(#[from] filtergraph_algorithms::PyramidPixelImagePreparationError),
    #[error(transparent)]
    ArrayStatistics(#[from] filtergraph_algorithms::ArrayStatisticsError),
    #[error(transparent)]
    ZernikePupilSignal(#[from] filtergraph_algorithms::ZernikePupilSignalError),
    #[error(transparent)]
    CenterOfGravity(#[from] filtergraph_algorithms::CenterOfGravityPlanError),
    #[error(transparent)]
    WeightedCenterOfGravity(#[from] filtergraph_algorithms::WeightedCenterOfGravityPlanError),
    #[error(transparent)]
    IndexedReconstruction(#[from] filtergraph_algorithms::IncrementalDenseReconstructionError),
    #[error(transparent)]
    IndexedSample(#[from] filtergraph_algorithms::IncrementalDenseReconstructionProcessError),
    #[error(transparent)]
    IndexedReconstructorCalibration(
        #[from] filtergraph_algorithms::IncrementalDenseReconstructionPreparationError,
    ),
    #[error(transparent)]
    ShackHartmannRowReconstruction(
        #[from] filtergraph_algorithms::ShackHartmannRowReconstructionProcessError,
    ),
    #[error(transparent)]
    ShackHartmannReadoutReconstruction(
        #[from] filtergraph_algorithms::ShackHartmannReadoutReconstructionError,
    ),
    #[error(transparent)]
    ShackHartmannRows(
        #[from] filtergraph_algorithms::ShackHartmannMeasurementBlockPreparationError,
    ),
    #[error(transparent)]
    ShackHartmannReadout(
        #[from] filtergraph_algorithms::ShackHartmannReadoutMeasurementBlockPreparationError,
    ),
    #[error(transparent)]
    ShackHartmannWeightedRows(
        #[from] filtergraph_algorithms::ShackHartmannWeightedMeasurementBlockPreparationError,
    ),
    #[error(transparent)]
    ShackHartmannRowSample(
        #[from] filtergraph_algorithms::ShackHartmannMeasurementBlockProcessError,
    ),
    #[error(transparent)]
    ShackHartmannReadoutSample(
        #[from] filtergraph_algorithms::ShackHartmannReadoutMeasurementBlockProcessError,
    ),
    #[error(transparent)]
    ShackHartmannWeightedRowSample(
        #[from] filtergraph_algorithms::ShackHartmannWeightedMeasurementBlockProcessError,
    ),
    #[error(transparent)]
    ShackHartmannImage(#[from] filtergraph_algorithms::ShackHartmannImagePreparationError),
    #[error(transparent)]
    ShackHartmannWeightedCentroid(
        #[from] filtergraph_algorithms::ShackHartmannWeightedCentroidError,
    ),
    #[error(transparent)]
    CentroidProperty(
        #[from]
        filtergraph_algorithms::PropertyError<filtergraph_algorithms::CenterOfGravityPlanError>,
    ),
    #[error(transparent)]
    PyramidImage(#[from] filtergraph_algorithms::PyramidImageError),
    #[error(transparent)]
    BiOEdgeImage(#[from] filtergraph_algorithms::BiOEdgeImageError),
    #[error(transparent)]
    ShackHartmannSummary(#[from] filtergraph_algorithms::ShackHartmannSummaryError),
    #[error(transparent)]
    ChoppedImageDifference(#[from] filtergraph_algorithms::ChoppedImageDifferenceError),
    #[error(transparent)]
    Curvature(#[from] filtergraph_algorithms::CurvaturePairedSignalError),
    #[error(transparent)]
    SccPixelResidual(#[from] filtergraph_algorithms::SccPixelResidualError),
    #[error(transparent)]
    SccPixelResidualParameter(#[from] filtergraph_algorithms::SccPixelResidualPlanError),
    #[error(transparent)]
    SccPushPullResponse(#[from] filtergraph_algorithms::SccPushPullResponseError),
    #[error(transparent)]
    SccSpatialCarrierDemodulation(
        #[from] filtergraph_algorithms::SccSpatialCarrierDemodulationError,
    ),
    #[error(transparent)]
    SccSpatialCarrierParameter(
        #[from] filtergraph_algorithms::SccSpatialCarrierDemodulationPlanError,
    ),
    #[error(transparent)]
    SccWeightedRegularizedReconstruction(
        #[from] filtergraph_algorithms::SccWeightedRegularizedReconstructionError,
    ),
    #[error(transparent)]
    SccWeightedRegularizedParameter(
        #[from] filtergraph_algorithms::SccWeightedRegularizedReconstructionPlanError,
    ),
    #[error(transparent)]
    ReconstructorPreparation(#[from] filtergraph_algorithms::PreparedGemvError),
    #[error(transparent)]
    MlLlowfs(#[from] filtergraph_algorithms::MlLlowfsError),
    #[error(transparent)]
    ModalLqg(#[from] filtergraph_algorithms::ModalLqgError),
    #[error(transparent)]
    ModalLqgPlan(#[from] filtergraph_algorithms::ModalLqgPlanError),
    #[error(transparent)]
    OpticalGainDither(#[from] filtergraph_algorithms::OpticalGainDitherError),
    #[error(transparent)]
    OpticalGainEstimator(#[from] filtergraph_algorithms::OpticalGainEstimatorError),
    #[error(transparent)]
    OpticalGainEstimatorPlan(#[from] filtergraph_algorithms::OpticalGainEstimatorPlanError),
    #[error(transparent)]
    OpticalGainUpdate(#[from] filtergraph_algorithms::OpticalGainUpdateError),
    #[error(transparent)]
    OpticalGainUpdateWorkspace(#[from] filtergraph_algorithms::OpticalGainUpdateWorkspaceError),
    #[error(transparent)]
    PseudoOpenLoop(#[from] filtergraph_algorithms::PseudoOpenLoopReconstructionError),
    #[error(transparent)]
    PseudoOpenLoopPlan(#[from] filtergraph_algorithms::PseudoOpenLoopReconstructionPlanError),
    #[error(transparent)]
    Reconstruction(#[from] filtergraph_algorithms::GemvError),
    #[error(transparent)]
    SccCorrection(#[from] filtergraph_algorithms::SccCorrectionError),
    #[error(transparent)]
    SccCorrectionProperty(
        #[from]
        filtergraph_algorithms::PropertyError<filtergraph_algorithms::SccCorrectionPlanError>,
    ),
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
    #[error(transparent)]
    OpticalGainCorrection(#[from] filtergraph_algorithms::OpticalGainCorrectionError),
    #[error(transparent)]
    OpticalGainParameter(
        #[from] DeclarationParameterError<filtergraph_algorithms::OpticalGainCorrectionPlanError>,
    ),
    #[error(transparent)]
    PhysicalOffsetReferencePlan(#[from] filtergraph_algorithms::PhysicalOffsetReferencePlanError),
    #[error(transparent)]
    FrameDelayPreparation(
        #[from] DeclarationPreparationError<filtergraph_algorithms::FrameDelayPreparationError>,
    ),
    #[error(transparent)]
    FrameDelay(#[from] filtergraph_algorithms::FrameDelayError),
    #[error(transparent)]
    LeakyIntegratorPreparation(#[from] filtergraph_algorithms::LeakyIntegratorWorkspaceError),
    #[error(transparent)]
    LeakyIntegrator(#[from] filtergraph_algorithms::LeakyIntegratorError),
    #[error(transparent)]
    LeakyIntegratorProperty(
        #[from]
        filtergraph_algorithms::PropertyError<filtergraph_algorithms::LeakyIntegratorPlanError>,
    ),
    #[error(transparent)]
    ClosedLoopIntegrator(#[from] filtergraph_algorithms::ClosedLoopCorrectionError),
    #[error(transparent)]
    ClosedLoopCorrectionPlan(#[from] filtergraph_algorithms::ClosedLoopCorrectionPlanError),
    #[error(transparent)]
    ClosedLoopIntegratorProperty(
        #[from]
        filtergraph_algorithms::PropertyError<
            filtergraph_algorithms::ClosedLoopCorrectionPlanError,
        >,
    ),
    #[error(transparent)]
    BiquadCascadePlan(#[from] filtergraph_algorithms::BiquadCascadePlanError),
    #[error(transparent)]
    BiquadCascade(#[from] filtergraph_algorithms::BiquadCascadeError),
    #[error(transparent)]
    ExposureMean(#[from] filtergraph_algorithms::ExposureMeanError),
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
