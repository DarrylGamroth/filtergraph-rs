//! A single independent-input FGN instance owns both cameras and the mirror.
//! Its calibration is fixed for the lifetime of the instance.
use super::dual_backend as backend;
use filtergraph_algorithms::*;
use filtergraph_fgn::{
    FixedPlan, InputBuffers, NdarrayFormat, OutputBuffers, PluginDeclaration, PreparedInstance, abi,
};
use serde::Deserialize;
use std::ffi::CStr;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Detector {
    shape: [u32; 2],
    schema: String,
    mask: Vec<bool>,
    rate: Option<(u32, u32)>,
}
impl Detector {
    fn prepare(self) -> Result<(NdarrayFormat, PixelSelectionPlan<f32>), i32> {
        let format = NdarrayFormat::packed_with_rate::<f32>(
            Box::new(self.shape),
            abi::LAYOUT_ROW_MAJOR,
            self.rate,
            Some(&self.schema),
        )
        .map_err(invalid)?;
        let selection =
            PixelSelectionPlan::new((self.shape[0] as usize, self.shape[1] as usize), self.mask)
                .map_err(invalid)?;
        Ok((format, selection))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    reconstruction: DenseVectorReconstructorF32Configuration,
    reference: Vec<f32>,
    gain: f32,
    pole: f32,
    anti_windup_gain: f32,
    projection: DenseVectorReconstructorF32Configuration,
    selector: DenseVectorReconstructorF32Configuration,
}

struct PreparedControl {
    reconstruction: DenseVectorReconstructorPlan,
    reference: VectorOffsetPlan,
    controller: ClosedLoopCorrectionPlan<f32>,
    projection: DenseVectorReconstructorPlan,
    selector: DenseVectorReconstructorPlan,
}

fn invalid<T>(_: T) -> i32 {
    abi::EINVAL
}

fn matrix(
    config: DenseVectorReconstructorF32Configuration,
) -> Result<DenseVectorReconstructorPlan, i32> {
    // This declaration has no parameter ports for subsequent installation.
    if config.initial_reconstructor.is_none() {
        return Err(abi::EINVAL);
    }
    Ok(DenseVectorReconstructorF32::prepare(config)
        .map_err(invalid)?
        .into_parts()
        .0)
}

impl Control {
    fn prepare(self) -> Result<PreparedControl, i32> {
        let reconstruction = matrix(self.reconstruction)?;
        let modes = reconstruction.rows();
        Ok(PreparedControl {
            reconstruction,
            reference: VectorOffsetPlan::new(modes)
                .map_err(invalid)?
                .with_offset(&self.reference)
                .map_err(invalid)?,
            controller: ClosedLoopCorrectionPlan::new(
                self.gain,
                self.pole,
                self.anti_windup_gain,
                modes,
            )
            .map_err(invalid)?,
            projection: matrix(self.projection)?,
            selector: matrix(self.selector)?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Configuration {
    domain: [u8; 16],
    rate: Option<(u32, u32)>,
    #[serde(default)]
    device: usize,
    #[serde(default)]
    strategy: ExecutionStrategy,
    #[serde(default)]
    host_centroid: bool,
    #[serde(default)]
    parallel_cog: bool,
    #[serde(default)]
    registered_inputs: bool,
    scc: Detector,
    reference_difference: Vec<f32>,
    low_order: Detector,
    x: Vec<f32>,
    y: Vec<f32>,
    origin: [f32; 2],
    pixel_threshold: Option<f32>,
    flux_threshold: f32,
    controls: [Control; 2],
    full_size: usize,
    active_to_full: Vec<f32>,
    pdm_to_vdm: Vec<f32>,
    shape_offset: Vec<f32>,
    vdm_to_pdm: Vec<f32>,
    command: PdmCommandF32Configuration,
    feedback: DenseVectorReconstructorF32Configuration,
}

const fn requirement<T>(type_: u32, flags: u32) -> abi::SpaMetaRequirement {
    abi::SpaMetaRequirement {
        type_,
        size: size_of::<T>() as u32,
        flags,
        reserved: 0,
    }
}
const ID: abi::SpaMetaRequirement = requirement::<abi::SpaMetaAcquisitionIdentity>(
    abi::META_ACQUISITION_IDENTITY,
    abi::META_REQUIREMENT_REQUIRED,
);
const TIME: abi::SpaMetaRequirement =
    requirement::<abi::SpaMetaReferenceTimestamp>(abi::META_REFERENCE_TIMESTAMP, 0);
const EXPOSURE: abi::SpaMetaRequirement = requirement::<abi::SpaMetaExposureTiming>(
    abi::META_EXPOSURE_TIMING,
    abi::META_REQUIREMENT_REQUIRED,
);
const CHOP: abi::SpaMetaRequirement = requirement::<abi::SpaMetaOpticalChopping>(
    abi::META_OPTICAL_CHOPPING,
    abi::META_REQUIREMENT_REQUIRED,
);

const fn port(index: u32, name: &CStr, metas: &'static [abi::SpaMetaRequirement]) -> abi::PortInfo {
    let (direction, flags) = if index == 2 {
        (abi::DIRECTION_OUTPUT, abi::PORT_CONDITIONAL)
    } else {
        (abi::DIRECTION_INPUT, abi::PORT_OPTIONAL)
    };
    abi::PortInfo {
        n_metas: metas.len() as u32,
        metas: metas.as_ptr(),
        propagation: abi::META_PROPAGATION_PRODUCE,
        ..abi::PortInfo::new(index, direction, flags, name.as_ptr())
    }
}

pub(super) struct DualControllerF32;

impl PluginDeclaration for DualControllerF32 {
    type Configuration = Configuration;
    type Plan = [usize; 3];
    type Workspace = backend::Workspace;
    type Plans = FixedPlan<Self::Plan>;
    type Error = i32;
    const NAME: &CStr = c"dual-controller-f32";
    const PORTS: &[abi::PortInfo] = &[
        port(0, c"scc", &[ID, EXPOSURE, CHOP, TIME]),
        port(
            1,
            c"low-order",
            &[
                ID,
                requirement::<abi::SpaMetaExposureTiming>(abi::META_EXPOSURE_TIMING, 0),
                TIME,
            ],
        ),
        port(2, c"demanded", &[ID, TIME]),
    ];
    fn prepare(c: Configuration) -> Result<PreparedInstance<Self::Plan, Self::Workspace>, i32> {
        let (scc_format, pixels) = c.scc.prepare()?;
        let (low_format, low_order_pixels) = c.low_order.prepare()?;
        let n = pixels.len();
        let chop = ChoppedImageDifferenceF32::prepare(ChoppedImageDifferenceF32Configuration {
            pixel_count: n,
            trigger_high_is_fringed: true,
            input_schema: schemas::CALIBRATED_PIXELS_V1.into(),
            require_acquisition_identity: true,
        })
        .map_err(invalid)?;
        let residual = SccPixelResidualPlan::new(c.reference_difference, vec![true; n], 1.)
            .map_err(invalid)?;
        let scc = SccChoppedResidualPlan::new(pixels, *chop.plan(), residual).ok_or(abi::EINVAL)?;
        let centroid =
            CenterOfGravityPlan::new(c.x, c.y, c.origin, c.pixel_threshold, c.flux_threshold)
                .map_err(invalid)?;
        let [s, l] = c.controls;
        let controls = [s.prepare()?, l.prepare()?];
        let active = controls[0].projection.rows();
        let full = c.full_size;
        let physical = c.command.actuator_count;
        let output = NdarrayFormat::packed_with_rate::<f32>(
            Box::new([physical.try_into().map_err(invalid)?]),
            abi::LAYOUT_ROW_MAJOR,
            c.rate,
            Some(&c.command.demanded_schema),
        )
        .map_err(invalid)?;
        let shape = VdmShapeOffsetPlan::new(
            active,
            full,
            physical,
            &c.active_to_full,
            &c.pdm_to_vdm,
            &c.shape_offset,
        )
        .map_err(invalid)?;
        let projection = VdmToPdmProjection::new(physical, c.vdm_to_pdm.into()).map_err(invalid)?;
        let completion = VdmToPdmPlan::from_vdm_to_pdm_projections(
            active,
            full,
            c.active_to_full.into(),
            [projection].into(),
        )
        .map_err(invalid)?;
        let feedback = matrix(c.feedback)?;
        let lengths = [
            scc.selection().image_extent(),
            low_order_pixels.image_extent(),
            physical,
        ];
        let plan = DualControlPlan {
            scc: &scc,
            low_order_pixels: &low_order_pixels,
            centroid: &centroid,
            cameras: controls.each_ref().map(|camera| CameraControl {
                reconstruction: &camera.reconstruction,
                reference: &camera.reference,
                controller: &camera.controller,
                projection: &camera.projection,
            }),
            shape: &shape,
            completion: &completion,
            command: c.command,
            feedback: &feedback,
            selectors: controls.each_ref().map(|camera| &camera.selector),
        };
        let workspace = backend::prepare(
            plan,
            c.domain,
            c.device,
            c.strategy,
            c.host_centroid,
            c.parallel_cog,
            c.registered_inputs,
        )?;
        Ok(PreparedInstance::new(
            lengths,
            workspace,
            Box::new([scc_format, low_format, output]),
        ))
    }

    fn process(
        lengths: &Self::Plan,
        workspace: &mut Self::Workspace,
        inputs: InputBuffers<'_>,
        outputs: &mut OutputBuffers<'_>,
    ) -> Result<(), i32> {
        let arrival = |i: usize| -> Result<_, i32> {
            if !inputs.independent_sample_available(i)? {
                return Ok(None);
            }
            let metadata = inputs.sample_metadata(i)?.ok_or(abi::EINVAL)?;
            Ok(Some(CameraFrame {
                pixels: inputs.f32(i, lengths[i])?,
                metadata,
            }))
        };
        let cameras = [arrival(0)?, arrival(1)?];
        // A rejected output must not consume either exposure or advance
        // the shared anti-windup state.
        let records: &[u32] = if cameras
            .iter()
            .flatten()
            .any(|f| f.metadata.reference_timestamp().is_some())
        {
            &[
                abi::META_ACQUISITION_IDENTITY,
                abi::META_REFERENCE_TIMESTAMP,
            ]
        } else {
            &[abi::META_ACQUISITION_IDENTITY]
        };
        outputs.require_sample_records(0, records)?;
        let target = outputs.f32_mut(0, lengths[2])?;
        let mut metadata = None;
        backend::with_controller(workspace, |controller| {
            if let Some(publication) = controller
                .process(cameras[0], cameras[1])
                .map_err(invalid)?
            {
                target.copy_from_slice(publication.demanded);
                metadata = Some(publication.metadata);
            }
            Ok(())
        })?;
        if let Some(sample) = metadata {
            outputs.set_sample_metadata(0, sample)?;
            outputs.finish_f32(0, lengths[2])?;
        }
        Ok(())
    }
    fn reset(_: &Self::Plan, workspace: &mut Self::Workspace) -> Result<(), i32> {
        backend::with_controller(workspace, |controller| controller.reset().map_err(invalid))
    }
    fn errno(error: &i32) -> i32 {
        *error
    }
}
