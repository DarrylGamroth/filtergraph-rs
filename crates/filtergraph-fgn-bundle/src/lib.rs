//! Production FGN deployment bundle for FilterGraph declarations.
//!
//! The registry selects portable declarations. Optional execution groups
//! compose prepared plans without changing the exported descriptors.

mod dual;
mod dual_backend;
mod pixel_backend;
mod pixels;

/// Prepare synchronous member callbacks for a private detector prefix.
///
/// # Safety
/// The host lends live, distinct, quiescent ABI 8 instances and their
/// initialized route arrays for the duration of this admission call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spa_fgn_prepare_group(
    nodes: *const filtergraph_fgn::abi::GroupNode,
    count: u32,
    execution: *mut filtergraph_fgn::abi::GroupExecution,
) -> i32 {
    use filtergraph_fgn::abi;
    if !execution.is_null() {
        return -abi::ENOTSUP;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: the calling host guarantees the admission contract above.
        if unsafe { pixels::prepare(nodes, count) } {
            0
        } else {
            -abi::ENOTSUP
        }
    })
    .unwrap_or(-abi::EFAULT)
}

use filtergraph_algorithms::{
    ArrayStatisticsF32, PhysicalOffsetReferenceF32, PixelValidityF32,
    ValidityGatedClosedLoopIntegratorF32,
};
use filtergraph_algorithms::{FixedZeroVdmToPdmF32, PyramidWhiteningU16F32};

use filtergraph_algorithms::{
    AperturePhotometryF32, AperturePhotometryU16, BiquadCascadeF32, CenterOfGravityF32,
    ChoppedDetectorDifferenceF32, ChoppedImageDifferenceF32, ClosedLoopCorrectionF32,
    ClosedLoopIntegratorF32, ControllerToVdmF32, CorrectorAllocationF32, DetectorFrameAssemblerF32,
    DocrimeBinaryExcitationF32, DocrimeClosedLoopInteractionMatrixF32, DocrimeCovarianceF32,
    DocrimeExcitationF32, DocrimeOpenLoopInteractionMatrixF32, ExposureMeanF32,
    FocalPlaneRegistrationF64, FrameDelayF32, HadamardInteractionMatrixF32, HadamardPushPullF32,
    IncrementalDenseReconstructorF32, InterActuatorStrokeLimitF32, InteractionMatrixStabilityF32,
    LeakyIntegratorF32, MatchedCalibrationDifferencingF32, ModalLqgF32, ModalPushPullF32,
    NdarrayCopyF32, OpticalGainCorrectionF32, OpticalGainDitherF32, OpticalGainEstimatorF32,
    OpticalGainUpdateF32, PdmCommandF32, PdmCommandPowerLimitF32, PdmEngineeringOffsetF32,
    PdmFeedbackToVdmF32, PdmStrokeOptimizationF32, PdmSystemFlatF32, PixelCalibrationF32,
    PixelCalibrationReadoutU16F32, PixelCalibrationRowU16F32, PixelCalibrationU16F32,
    PixelSelectionF32, PseudoOpenLoopReconstructionF32, PyramidPixelRowF32, PyramidPupilImageF32,
    PyramidReadoutReconstructorF32, PyramidRowReconstructorF32, RegionExtractionF32,
    SatelliteGridF64, SatelliteOrdersF32, SatelliteOrdersU16, SatelliteReferenceF64,
    SccPixelResidualF32, SccPushPullResponseF32, ShackHartmannImageF32,
    ShackHartmannMeasurementBlockF32, ShackHartmannReadoutReconstructorF32,
    ShackHartmannSummaryF32, ShackHartmannWeightedCentroidF32, TipTiltCommandF32,
    VdmFeedbackToControllerF32, VdmToPdmF32, VectorConditioningF32, VectorLinearCombinationF32,
    VectorOffsetF32, WeightedCenterOfGravityF32, ZonalInteractionMatrixF32, ZonalPushPullF32,
};

use filtergraph_algorithms::{
    BiOEdgeImageF32, CompactReconstructorF32, CurvaturePairedChannelF32, CurvaturePairedImageF32,
    DenseVectorReconstructorF32, DifferentialPistonF32, LocalFilterBankF32, MlLlowfsF32,
    NeighbourRegularizationF32, PyramidImageF32, SccCorrectionF32,
    SccSpatialCarrierDemodulationF32, SccWeightedRegularizedReconstructorF32,
    ShackHartmannReadoutMeasurementBlockF32, ShackHartmannRowReconstructorF32,
    ShackHartmannWeightedMeasurementBlockF32, VdmShapeOffsetF32, ZernikePupilSignalF32,
};

use filtergraph_algorithms::{
    PyramidMeasurementBlockF32, PyramidPupilFluxU16F64, PyramidReadoutMeasurementBlockF32,
};

filtergraph_fgn::export_algorithm_declarations!(
    "filtergraph",
    [
        ArrayStatisticsF32,
        PhysicalOffsetReferenceF32,
        PixelValidityF32,
        ValidityGatedClosedLoopIntegratorF32,
        BiOEdgeImageF32,
        CurvaturePairedChannelF32,
        CurvaturePairedImageF32,
        DenseVectorReconstructorF32,
        CompactReconstructorF32,
        FixedZeroVdmToPdmF32,
        PyramidWhiteningU16F32,
        LocalFilterBankF32,
        DifferentialPistonF32,
        NeighbourRegularizationF32,
        MlLlowfsF32,
        PyramidImageF32,
        SccCorrectionF32,
        SccSpatialCarrierDemodulationF32,
        SccWeightedRegularizedReconstructorF32,
        ShackHartmannReadoutMeasurementBlockF32,
        ShackHartmannRowReconstructorF32,
        ShackHartmannWeightedMeasurementBlockF32,
        VdmShapeOffsetF32,
        ZernikePupilSignalF32,
        PyramidMeasurementBlockF32,
        PyramidPupilFluxU16F64,
        PyramidReadoutMeasurementBlockF32,
        LeakyIntegratorF32,
        SccPixelResidualF32,
        ShackHartmannSummaryF32,
        ShackHartmannWeightedCentroidF32,
        ClosedLoopIntegratorF32,
        WeightedCenterOfGravityF32,
        CorrectorAllocationF32,
        PixelCalibrationF32,
        BiquadCascadeF32,
        ModalLqgF32,
        ExposureMeanF32,
        FrameDelayF32,
        VectorConditioningF32,
        VectorLinearCombinationF32,
        VectorOffsetF32,
        DocrimeExcitationF32,
        DocrimeBinaryExcitationF32,
        PixelSelectionF32,
        NdarrayCopyF32,
        RegionExtractionF32,
        SccPushPullResponseF32,
        ChoppedImageDifferenceF32,
        CenterOfGravityF32,
        PixelCalibrationU16F32,
        PixelCalibrationRowU16F32,
        PixelCalibrationReadoutU16F32,
        DetectorFrameAssemblerF32,
        OpticalGainCorrectionF32,
        ShackHartmannImageF32,
        ShackHartmannMeasurementBlockF32,
        IncrementalDenseReconstructorF32,
        ShackHartmannReadoutReconstructorF32,
        PdmCommandF32,
        TipTiltCommandF32,
        PdmCommandPowerLimitF32,
        PdmSystemFlatF32,
        PdmEngineeringOffsetF32,
        InterActuatorStrokeLimitF32,
        PdmStrokeOptimizationF32,
        PseudoOpenLoopReconstructionF32,
        InteractionMatrixStabilityF32,
        MatchedCalibrationDifferencingF32,
        ModalPushPullF32,
        ZonalPushPullF32,
        HadamardPushPullF32,
        ZonalInteractionMatrixF32,
        HadamardInteractionMatrixF32,
        DocrimeCovarianceF32,
        DocrimeOpenLoopInteractionMatrixF32,
        DocrimeClosedLoopInteractionMatrixF32,
        OpticalGainDitherF32,
        OpticalGainEstimatorF32,
        OpticalGainUpdateF32,
        PyramidPupilImageF32,
        PyramidPixelRowF32,
        PyramidRowReconstructorF32,
        PyramidReadoutReconstructorF32,
        ClosedLoopCorrectionF32,
        ControllerToVdmF32,
        VdmToPdmF32,
        PdmFeedbackToVdmF32,
        VdmFeedbackToControllerF32,
        ChoppedDetectorDifferenceF32,
        AperturePhotometryF32,
        AperturePhotometryU16,
        FocalPlaneRegistrationF64,
        SatelliteOrdersF32,
        SatelliteOrdersU16,
        SatelliteGridF64,
        SatelliteReferenceF64,
    ],
    native: [filtergraph_fgn::DeclaredPlugin<filtergraph_fgn::ExposureMatchF32>, filtergraph_fgn::DeclaredPlugin<dual::DualControllerF32>],
);

mod device;
mod version;
pub use version::filtergraph_software_version;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn software_identity_is_immutable_build_metadata() {
        let pointer = filtergraph_software_version();
        // SAFETY: the query returns a static NUL-terminated string.
        let identity = unsafe { std::ffi::CStr::from_ptr(pointer) }
            .to_str()
            .unwrap();
        assert_eq!(
            identity,
            format!(
                "{{\"version\":\"{}\",\"git_commit\":{},\"git_dirty\":{}}}",
                env!("CARGO_PKG_VERSION"),
                env!("FILTERGRAPH_GIT_COMMIT"),
                env!("FILTERGRAPH_GIT_DIRTY")
            )
        );
        assert_eq!(filtergraph_software_version(), pointer);
    }

    #[test]
    fn production_bundle_contains_every_selected_declaration() {
        assert_eq!(filtergraph_fgn_registered_declaration_count(), 99);
        let plugin =
            spa_filter_graph_ndarray_plugin_get_interface(filtergraph_fgn::abi::ABI_VERSION);
        assert!(!plugin.is_null());
        let incompatible_abi = if filtergraph_fgn::abi::ABI_VERSION == 7 {
            8
        } else {
            7
        };
        assert!(spa_filter_graph_ndarray_plugin_get_interface(incompatible_abi).is_null());
        // SAFETY: the generated registry has shared-library lifetime.
        assert_eq!(
            unsafe { (*plugin).flags },
            filtergraph_fgn::abi::PLUGIN_RETAIN_LIBRARY
        );
        // SAFETY: the generated lookup uses static descriptor and label storage.
        let matcher = unsafe { (*plugin).find_descriptor.unwrap()(c"exposure-match-f32".as_ptr()) };
        let matcher = unsafe { matcher.as_ref() }.unwrap();
        // SAFETY: the same static registry owns the local bank descriptor.
        let bank = unsafe { (*plugin).find_descriptor.unwrap()(c"local-filter-bank-f32".as_ptr()) };
        assert_eq!(unsafe { bank.as_ref() }.unwrap().n_ports, 3);
        for label in [c"neighbour-regularization-f32", c"differential-piston-f32"] {
            // SAFETY: static labels and descriptors belong to the retained registry.
            let ports = unsafe { (*plugin).find_descriptor.unwrap()(label.as_ptr()).as_ref() };
            assert_eq!(ports.unwrap().n_ports, 4);
        }
        assert_eq!(matcher.n_ports, 6);
        assert!(matcher.get_port_metadata.is_some());
    }
}

// The portable bundle only needs the host's stream-ordered copy callback.
unsafe fn prepare_resident(_: &filtergraph_fgn::abi::GroupNode) -> Option<device::Device> {
    None
}
