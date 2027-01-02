//! Opt-in CUDA FGN library. The host selects this file per node, and still
//! owns links, parameter transactions, metadata and feedback scheduling.
//! Connected replay completes device work in the first grouped callback.
mod adapter;
mod context;
#[cfg(test)]
mod context_tests;
#[path = "../src/device.rs"]
mod device;
#[path = "../src/dual.rs"]
mod dual;
mod dual_backend;
mod group;
mod pixel_backend;
#[path = "../src/pixels.rs"]
mod pixels;
#[cfg(test)]
mod tests;
#[path = "../src/version.rs"]
mod version;

use adapter::{Cuda, Execution, Failure};
use filtergraph_algorithms::*;
use filtergraph_cuda::*;

const DEVICE: usize = 0;

filtergraph_fgn::export_algorithm_declarations!(
    "filtergraph-cuda",
    [
        Cuda<PixelCalibrationU16F32>,
        Cuda<PixelSelectionF32>,
        Cuda<PixelValidityF32>,
        Cuda<ChoppedImageDifferenceF32>,
        Cuda<SccPixelResidualF32>,
        Cuda<LeakyIntegratorF32>,
        Cuda<PyramidPupilImageF32>,
        Cuda<PyramidWhiteningU16F32>,
        Cuda<PyramidRowReconstructorF32>,
        Cuda<PyramidReadoutReconstructorF32>,
        Cuda<ShackHartmannRowReconstructorF32>,
        Cuda<ShackHartmannReadoutReconstructorF32>,
        Cuda<ClosedLoopCorrectionF32>,
        Cuda<ClosedLoopIntegratorF32>,
        Cuda<ControllerToVdmF32>,
        Cuda<VdmToPdmF32>,
        Cuda<FixedZeroVdmToPdmF32>,
        Cuda<PdmSystemFlatF32>,
        Cuda<PdmEngineeringOffsetF32>,
        Cuda<PdmCommandF32>,
        Cuda<VectorConditioningF32>,
        Cuda<PdmFeedbackToVdmF32>,
        Cuda<VdmFeedbackToControllerF32>,
        Cuda<NdarrayCopyF32>,
        Cuda<ShackHartmannImageF32>,
        Cuda<VdmShapeOffsetF32>,
        Cuda<DenseVectorReconstructorF32>,
        Cuda<CompactReconstructorF32>,
        Cuda<NeighbourRegularizationF32>,
        Cuda<DifferentialPistonF32>,
        Cuda<VectorOffsetF32>,
        Cuda<VectorLinearCombinationF32>,
        Cuda<BiquadCascadeF32>,
        Cuda<TipTiltCommandF32>,
    ],
    native: [filtergraph_fgn::DeclaredPlugin<dual::DualControllerF32>],
);

macro_rules! detector {
    ($declaration:ty, $element:ty, $output:ty, $input:ident, $plan:ident, $builder:ident, $raw:ident,
        $length:expr, $operation:expr) => {
        impl Execution for $declaration {
            type Device = CudaHostGraph<$element, $output>;

            fn capture(
                $plan: &Self::Plan,
                _: Option<Self::Configuration>,
            ) -> Result<Self::Device, Error> {
                let mut $builder = CudaGraphBuilder::new(DEVICE)?;
                let $raw = $builder.$input($length)?;
                let result = $operation?;
                $builder.build_host($raw, result)
            }

            fn execute(
                graph: &mut Self::Device,
                mut inputs: AlgorithmInputs<'_, '_>,
                mut outputs: AlgorithmOutputs<'_, '_>,
            ) -> Result<AlgorithmProcessResult, Failure> {
                let input = inputs.take()?;
                let output = outputs.take()?;
                inputs.finish()?;
                outputs.finish()?;
                graph.process(input, output)?;
                Ok(AlgorithmProcessResult::complete())
            }
        }
    };
}
detector!(
    PyramidWhiteningU16F32,
    u16,
    f32,
    input_u16,
    p,
    b,
    raw,
    p.geometry().image_size().0 * p.geometry().image_size().1,
    b.pyramid_whitening_u16_f32(&raw, p)
);
detector!(
    PixelCalibrationU16F32,
    u16,
    f32,
    input_u16,
    p,
    b,
    raw,
    p.len(),
    b.pixel_calibration_u16_f32(&raw, p)
);
detector!(
    NdarrayCopyF32,
    f32,
    f32,
    input_f32,
    p,
    b,
    raw,
    p.extent(),
    b.ndarray_copy_f32(&raw)
);

detector!(
    PixelSelectionF32,
    f32,
    f32,
    input_f32,
    p,
    b,
    raw,
    p.image_extent(),
    b.pixel_selection_f32(&raw, p)
);
detector!(
    PixelValidityF32,
    f32,
    bool,
    input_f32,
    p,
    b,
    raw,
    *p,
    b.pixel_validity_f32(&raw)
);

impl Execution for PyramidPupilImageF32 {
    type Device = CudaPyramidPupils;
    fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
        CudaPyramidPupils::image(DEVICE, plan)
    }
    fn execute(
        device: &mut Self::Device,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let image = inputs.take()?;
        let pixels = outputs.take()?;
        let mean = outputs.take()?;
        inputs.finish()?;
        outputs.finish()?;
        let result = device.process_host(image, None)?;
        device.download_pupils(pixels, mean)?;
        Ok(result)
    }
    fn inherit(next: &mut Self::Device, previous: &Self::Device) -> Result<(), Error> {
        next.inherit_history(previous)
    }
    fn clear(device: &mut Self::Device) {
        device.reset();
    }
}

// These plans all process one FP32 input and publish one or two typed host arrays.
macro_rules! unary {
    ($declaration:ty, $gpu:ty, $prepare:ident, $upload:ident, $download:ident
        $(, $second:ident => $kind:ident($calibration:ident))?) => {
        impl Execution for $declaration {
            type Device = $gpu;

            fn capture(
                plan: &Self::Plan,
                _: Option<Self::Configuration>,
            ) -> Result<Self::Device, Error> {
                <$gpu>::$prepare(DEVICE, plan)
            }

            fn execute(
                device: &mut Self::Device,
                mut inputs: AlgorithmInputs<'_, '_>,
                mut outputs: AlgorithmOutputs<'_, '_>,
            ) -> Result<AlgorithmProcessResult, Failure> {
                let input = inputs.take()?;
                let first = outputs.take()?;
                $(let $second = outputs.take()?;)?
                inputs.finish()?;
                outputs.finish()?;
                device.$upload(input)?;
                let result = device.process()?;
                device.$download(first)?;
                $(device.$second($second)?;)?
                Ok(result)
            }

            fn clear(device: &mut Self::Device) {
                device.reset();
            }

            $(
                fn group_constant(plan: &Self::Plan) -> Option<group::Constant> {
                    Some(group::Constant::$kind(plan.$calibration().into()))
                }
            )?
        }
    }
}
enum Reconstruction<P = CudaPyramidReconstructor, D = CudaDenseVectorReconstructor> {
    Pupil(P),
    Dense(D),
}

impl Reconstruction<&mut CudaPyramidReconstructor, &mut CudaDenseVectorReconstructor> {
    fn execute(
        self,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let input = inputs.take()?;
        let output = outputs.take()?;
        inputs.finish()?;
        outputs.finish()?;
        match self {
            Self::Pupil(device) => {
                device.upload_input(input)?;
                let result = device.process()?;
                device.download_output(output)?;
                Ok(result)
            }
            Self::Dense(device) => {
                device.upload_input(input)?;
                let result = device.process()?;
                device.download_output(output)?;
                Ok(result)
            }
        }
    }
}

impl Execution for DenseVectorReconstructorF32 {
    type Device = Reconstruction;

    fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
        if plan.uses_pupil_order() {
            CudaPyramidReconstructor::pupil(DEVICE, plan).map(Reconstruction::Pupil)
        } else {
            CudaDenseVectorReconstructor::new(DEVICE, plan).map(Reconstruction::Dense)
        }
    }

    fn execute(
        device: &mut Self::Device,
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let device = match device {
            Reconstruction::Pupil(pupil) => Reconstruction::Pupil(pupil),
            Reconstruction::Dense(dense) => Reconstruction::Dense(dense),
        };
        device.execute(inputs, outputs)
    }

    fn execute_group_member(
        device: &mut (dyn std::any::Any + Send),
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        // The group owns the same specialized execution state directly.
        let device = if let Some(pupil) = device.downcast_mut::<CudaPyramidReconstructor>() {
            Reconstruction::Pupil(pupil)
        } else {
            Reconstruction::Dense(device.downcast_mut().ok_or(Failure::Invalid)?)
        };
        device.execute(inputs, outputs)
    }
}
unary!(
    CompactReconstructorF32,
    CudaCompactReconstructor,
    new,
    upload_input,
    download_output
);
unary!(
    BiquadCascadeF32,
    CudaBiquadCascade,
    new,
    upload_input,
    download_output
);
unary!(
    ControllerToVdmF32,
    CudaMirrorProjection,
    controller_to_vdm,
    upload_input,
    download_output
);
unary!(
    VdmFeedbackToControllerF32,
    CudaMirrorProjection,
    vdm_feedback_to_controller,
    upload_input,
    download_output
);
unary!(
    PdmFeedbackToVdmF32,
    CudaMirrorProjection,
    pdm_feedback_to_vdm,
    upload_input,
    download_output
);
unary!(
    FixedZeroVdmToPdmF32,
    CudaMirrorProjection,
    vdm_to_pdm,
    upload_input,
    download_output
);
unary!(
    VdmToPdmF32,
    CudaMirrorProjection,
    vdm_to_pdm,
    upload_input,
    download_output,
    download_correction_role => U8(correction_roles)
);
unary!(
    VdmShapeOffsetF32,
    CudaVdmShapeOffset,
    new,
    upload_requested,
    download_output,
    download_current_offset => F32(shape_offset)
);
unary!(
    PdmSystemFlatF32,
    CudaPdmOffsetGraph,
    system_flat,
    upload_requested,
    download_output
);
unary!(
    PdmEngineeringOffsetF32,
    CudaPdmOffsetGraph,
    engineering_offset,
    upload_requested,
    download_output,
    download_current_offset => F32(engineering_offset)
);
unary!(
    VectorOffsetF32,
    CudaVectorGraph,
    offset,
    upload_left,
    download_output,
    download_current_offset => F32(offset)
);

impl Execution for VectorLinearCombinationF32 {
    type Device = CudaVectorGraph;
    fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
        CudaVectorGraph::linear_combination(DEVICE, plan)
    }
    fn execute(
        device: &mut Self::Device,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let left = inputs.take()?;
        let right = inputs.take()?;
        let output = outputs.take()?;
        inputs.finish()?;
        outputs.finish()?;
        device.upload_left(left)?;
        device.upload_right(right)?;
        let result = device.process()?;
        device.download_output(output)?;
        Ok(result)
    }
}

macro_rules! controller {
    ($declaration:ty, $prepare:ident) => {
        impl Execution for $declaration {
            type Device = CudaClosedLoopIntegrator;
            fn capture(
                plan: &Self::Plan,
                _: Option<Self::Configuration>,
            ) -> Result<Self::Device, Error> {
                CudaClosedLoopIntegrator::$prepare(DEVICE, plan)
            }
            fn execute(
                device: &mut Self::Device,
                mut inputs: AlgorithmInputs<'_, '_>,
                mut outputs: AlgorithmOutputs<'_, '_>,
            ) -> Result<AlgorithmProcessResult, Failure> {
                let residual = inputs.take()?;
                let feedback = inputs.take()?;
                let correction = outputs.take()?;
                let state = outputs.take()?;
                inputs.finish()?;
                outputs.finish()?;
                device.upload_residual_error(residual)?;
                device.upload_constraint_feedback(feedback)?;
                let result = device.process()?;
                device.download_correction(correction)?;
                device.download_controller_state(state)?;
                Ok(result)
            }
            fn inherit(next: &mut Self::Device, previous: &Self::Device) -> Result<(), Error> {
                next.inherit_history(previous)
            }
            fn clear(device: &mut Self::Device) {
                device.reset();
            }
        }
    };
}
controller!(ClosedLoopCorrectionF32, with_hidden_modes);
controller!(ClosedLoopIntegratorF32, new);

macro_rules! command {
    ($declaration:ty,$prepare:ident) => {
        impl Execution for $declaration {
            type Device = CudaCommandConditioning;
            fn initial(config: &Self::Configuration) -> Option<Self::Configuration> {
                Some(config.clone())
            }
            fn capture(
                _: &Self::Plan,
                initial: Option<Self::Configuration>,
            ) -> Result<Self::Device, Error> {
                CudaCommandConditioning::$prepare(
                    DEVICE,
                    initial.ok_or(Error::Invalid("missing initial command"))?,
                )
            }
            fn execute(
                device: &mut Self::Device,
                mut inputs: AlgorithmInputs<'_, '_>,
                mut outputs: AlgorithmOutputs<'_, '_>,
            ) -> Result<AlgorithmProcessResult, Failure> {
                let requested = inputs.take()?;
                let demanded = outputs.take()?;
                let feedback = outputs.take()?;
                inputs.finish()?;
                outputs.finish()?;
                device.upload_requested(requested)?;
                let result = device.process()?;
                device.download_demanded(demanded)?;
                device.download_constraint_feedback(feedback)?;
                Ok(result)
            }
            fn clear(device: &mut Self::Device) {
                device.reset();
            }
        }
    };
}
command!(PdmCommandF32, pdm);
command!(VectorConditioningF32, vector);
command!(TipTiltCommandF32, tip_tilt);

impl Execution for ShackHartmannImageF32 {
    type Device = (CudaShackHartmannImage, Vec<u8>);
    fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
        Ok((
            CudaShackHartmannImage::new(DEVICE, plan)?,
            vec![0; plan.measurement().len()],
        ))
    }
    fn execute(
        (device, bytes): &mut Self::Device,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let image = inputs.take()?;
        let slopes = outputs.take()?;
        let flux = outputs.take()?;
        let validity = outputs.take::<bool>()?;
        inputs.finish()?;
        outputs.finish()?;
        device.upload_input(image)?;
        let result = device.process()?;
        device.download_slopes(slopes)?;
        device.download_flux(flux)?;
        device.download_validity(bytes)?;
        unpack_validity(bytes, validity)?;
        Ok(result)
    }
}

fn unpack_validity(bytes: &[u8], validity: &mut [bool]) -> Result<(), Failure> {
    if validity.len() != bytes.len() {
        return Err(Failure::Invalid);
    }
    for (dst, &v) in validity.iter_mut().zip(bytes) {
        *dst = match v {
            0 => false,
            1 => true,
            _ => return Err(Failure::Invalid),
        };
    }
    Ok(())
}

impl Execution for LeakyIntegratorF32 {
    type Device = CudaLeakyIntegrator;
    fn initial(config: &Self::Configuration) -> Option<Self::Configuration> {
        Some(config.clone())
    }
    fn capture(
        plan: &Self::Plan,
        initial: Option<Self::Configuration>,
    ) -> Result<Self::Device, Error> {
        let config = initial.ok_or(Error::Invalid("missing integrator configuration"))?;
        CudaLeakyIntegrator::new(DEVICE, plan, config.extent, config.initial_state)
    }
    fn execute(
        device: &mut Self::Device,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let input = inputs.take()?;
        let output = outputs.take()?;
        inputs.finish()?;
        outputs.finish()?;
        device.upload_input(input)?;
        let result = device.process()?;
        device.download_output(output)?;
        Ok(result)
    }
    fn inherit(next: &mut Self::Device, previous: &Self::Device) -> Result<(), Error> {
        next.inherit_history(previous)
    }
    fn clear(device: &mut Self::Device) {
        device.reset();
    }
}

impl Execution for ChoppedImageDifferenceF32 {
    type Device = (CudaChoppedImageDifference, Vec<u8>);
    fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
        Ok((
            CudaChoppedImageDifference::new(DEVICE, plan)?,
            vec![0; plan.pixel_count()],
        ))
    }
    fn execute(
        (device, bytes): &mut Self::Device,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let (image, sample) = inputs.take_sample()?;
        let validity = inputs.take()?;
        let difference = outputs.take()?;
        let output_validity = outputs.take()?;
        let status = outputs.take()?;
        inputs.finish()?;
        outputs.finish()?;
        device.upload_inputs(image, validity)?;
        // The declaration copies the entire image Header to every output.
        // Returning only the scientific subset here would overwrite DTS/flags.
        device.process(sample)?;
        device.download_output(difference)?;
        device.download_validity(bytes)?;
        unpack_validity(bytes, output_validity)?;
        device.download_pair_status(status)?;
        Ok(AlgorithmProcessResult::complete())
    }
    fn clear((device, _): &mut Self::Device) {
        device.reset();
    }
}

impl Execution for SccPixelResidualF32 {
    type Device = (CudaSccPixelResidual, Vec<u8>);
    fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
        Ok((
            CudaSccPixelResidual::new(DEVICE, plan)?,
            vec![0; plan.selected_count()],
        ))
    }
    fn execute(
        (device, bytes): &mut Self::Device,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let difference = inputs.take()?;
        let validity = inputs.take()?;
        let &[status] = inputs.take::<u8>()? else {
            return Err(Failure::Invalid);
        };
        let residuals = outputs.take()?;
        let output_validity = outputs.take()?;
        let fraction = outputs.take()?;
        inputs.finish()?;
        outputs.finish()?;
        device.upload_inputs(difference, validity)?;
        let result = device.process(status, None).map_err(residual_failure)?;
        device.download_output(residuals)?;
        device.download_validity(bytes)?;
        unpack_validity(bytes, output_validity)?;
        device.download_fraction(fraction)?;
        Ok(result)
    }
}

fn readout_failure(error: Error) -> Failure {
    match error {
        Error::PyramidPixels(_) | Error::NonFiniteReconstruction => Failure::Rejected,
        other => Failure::from(other),
    }
}

// FIFO nodes own one acquisition and publish only its terminal transaction.
macro_rules! progressive {
    ($declaration:ty, $prepare:ident, $method:ident $(, $port:ident)*) => {
        impl Execution for $declaration {
            type Device = CudaProgressiveReadout;
            const RECOVERABLE: bool = true;

            fn capture(plan: &Self::Plan, _: Option<Self::Configuration>) -> Result<Self::Device, Error> {
                CudaProgressiveReadout::$prepare(DEVICE, plan)
            }
            fn execute(device: &mut Self::Device, mut inputs: AlgorithmInputs<'_, '_>,
                mut outputs: AlgorithmOutputs<'_, '_>) -> Result<AlgorithmProcessResult, Failure> {
                let (block, sample) = inputs.take_sample()?;
                $(let $port = outputs.take()?;)*
                let result = outputs.take()?;
                inputs.finish()?;
                outputs.finish()?;
                device.$method(block, sample, $($port,)* result).map_err(readout_failure)
            }
            fn inherit(next: &mut Self::Device, previous: &Self::Device) -> Result<(), Error> {
                next.inherit_history(previous)
            }
            fn abandon_sample_device(device: &mut Self::Device) {
                device.abandon_sample();
            }
            fn clear(device: &mut Self::Device) {
                // A failed reset permanently faults the owner. Its next call
                // reports a device failure instead of admitting another block.
                let _ = device.reset();
            }
        }
    };
}
progressive!(
    PyramidRowReconstructorF32,
    pyramid_rows,
    process_pyramid,
    pixels,
    mean
);
progressive!(
    PyramidReadoutReconstructorF32,
    pyramid_readout,
    process_pyramid,
    pixels,
    mean
);
progressive!(
    ShackHartmannRowReconstructorF32,
    shack_hartmann_rows,
    process
);
progressive!(
    ShackHartmannReadoutReconstructorF32,
    shack_hartmann_readout,
    process
);
use group::prepare_resident;

fn residual_failure(error: Error) -> Failure {
    match error {
        Error::SccPixelResidual(reason)
            if SccPixelResidualF32::SAMPLE_REJECTION
                .is_some_and(|reject| reject(&DeclarationProcessError::Algorithm(reason))) =>
        {
            Failure::Rejected
        }
        error => error.into(),
    }
}

macro_rules! correction {
    ($node:ty, $prepare:ident) => {
        impl Execution for $node {
            type Device = CudaPistonCorrection;

            fn capture(
                plan: &Self::Plan,
                _: Option<Self::Configuration>,
            ) -> Result<Self::Device, Error> {
                CudaPistonCorrection::$prepare(DEVICE, plan)
            }

            fn execute(
                device: &mut Self::Device,
                mut inputs: AlgorithmInputs<'_, '_>,
                mut outputs: AlgorithmOutputs<'_, '_>,
            ) -> Result<AlgorithmProcessResult, Failure> {
                let y = inputs.take()?;
                let x = inputs.take()?;
                let output = outputs.take()?;
                inputs.finish()?;
                outputs.finish()?;
                device.upload_inputs(y, x)?;
                let result = device.process()?;
                device.download_output(output)?;
                Ok(result)
            }
        }
    };
}
correction!(NeighbourRegularizationF32, neighbours);
correction!(DifferentialPistonF32, differential);

/// Optional FGN timing extension. Begin and finish run on the dispatch thread.
/// Return nanoseconds plus one, reserving zero for an unavailable measurement.
#[unsafe(no_mangle)]
pub extern "C" fn spa_fgn_cuda_timing_v1(begin: u32) -> u64 {
    if begin != 0 {
        timing::begin_replay_timing();
        return 0;
    }
    context::preserve(|| Ok(timing::finish_replay_timing()))
        .ok()
        .flatten()
        .map_or(0, |ns| ns + 1)
}

/// Close a dispatch scope without querying CUDA. The host transfers the
/// retained pair to its reader before arming another sample.
#[unsafe(no_mangle)]
pub extern "C" fn spa_fgn_cuda_timing_take_v1() -> *const std::ffi::c_void {
    timing::take_replay_timing().map_or(std::ptr::null(), |pair| {
        std::sync::Arc::into_raw(pair).cast()
    })
}

/// Return elapsed ns plus one, or zero when timing was unavailable.
///
/// # Safety
/// The host must pass a non-null token from this library's take function
/// exactly once and keep the library loaded until this call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spa_fgn_cuda_timing_read_v1(token: *const std::ffi::c_void) -> u64 {
    // SAFETY: take transferred one strong reference to the host. This call
    // consumes it, including on driver or context restoration failures.
    let pair = unsafe { std::sync::Arc::<timing::Events>::from_raw(token.cast()) };
    context::preserve(|| Ok(timing::read_replay_timing(pair)))
        .ok()
        .flatten()
        .map_or(0, |ns| ns + 1)
}

/// Consume one token, returning replay ns plus one and optional algorithm spans.
///
/// # Safety
/// A unique token from take_v1 and a writable array of capacity u64 words
/// must be provided. The token cannot subsequently be passed to read_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spa_fgn_cuda_timing_spans_v1(
    token: *const std::ffi::c_void,
    out: *mut u64,
    capacity: u32,
) -> u64 {
    // SAFETY: The caller transfers ownership and provides the output array.
    let (pair, dst) = unsafe {
        (
            std::sync::Arc::<timing::Events>::from_raw(token.cast()),
            std::slice::from_raw_parts_mut(out, capacity as usize),
        )
    };
    context::preserve(|| Ok(timing::read_replay_spans(pair, dst)))
        .ok()
        .flatten()
        .map_or(0, |ns| ns + 1)
}
