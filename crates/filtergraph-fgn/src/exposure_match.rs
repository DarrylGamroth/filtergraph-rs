//! Associate independently arriving FGN buffers by their slow exposure number.

use core::ffi::CStr;

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmInput, MatchedInputs, SampleMetadata, SynchronizedInputMatch,
    SynchronizedInputs, SynchronizedInputsError,
};
use serde::Deserialize;

use crate::algorithm::{DeploymentFormat, fgn_format, input_view};
use crate::{
    Bool8, FixedPlan, InputBuffers, NdarrayElement, OutputBuffers, PluginDeclaration,
    PreparedInstance, abi, metadata, metadata_view, typed_buffer_view,
};

const N_INPUTS: usize = 3;

const fn metadata_requirement<T>(type_: u32) -> abi::SpaMetaRequirement {
    abi::SpaMetaRequirement {
        type_,
        size: size_of::<T>() as u32,
        flags: 0,
        reserved: 0,
    }
}

static SAMPLE_METADATA: [abi::SpaMetaRequirement; 5] = [
    metadata_requirement::<abi::SpaMetaAcquisitionIdentity>(abi::META_ACQUISITION_IDENTITY),
    metadata_requirement::<abi::SpaMetaExposureTiming>(abi::META_EXPOSURE_TIMING),
    metadata_requirement::<abi::SpaMetaReferenceTimestamp>(abi::META_REFERENCE_TIMESTAMP),
    metadata_requirement::<abi::SpaMetaOpticalChopping>(abi::META_OPTICAL_CHOPPING),
    metadata_requirement::<abi::SpaMetaElectricalTrigger>(abi::META_ELECTRICAL_TRIGGER),
];

const fn port(index: u32, direction: u32, flags: u32, name: &CStr) -> abi::PortInfo {
    abi::PortInfo {
        n_metas: SAMPLE_METADATA.len() as u32,
        metas: SAMPLE_METADATA.as_ptr(),
        ..abi::PortInfo::new(index, direction, flags, name.as_ptr())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureMatchConfiguration {
    residual_extent: usize,
    residual_schema: String,
    command_extent: usize,
    command_schema: String,
    validity_extent: usize,
    validity_schema: String,
    rate: Option<(u32, u32)>,
    #[serde(rename = "match")]
    matching: Option<String>,
    buffer_depth: Option<usize>,
}

/// FGN deployment of an exposure matcher for residuals, applied commands, and validity.
pub struct ExposureMatchF32;

impl PluginDeclaration for ExposureMatchF32 {
    type Configuration = ExposureMatchConfiguration;
    type Plan = [AlgorithmFormat; N_INPUTS];
    type Workspace = SynchronizedInputs<N_INPUTS>;
    type Plans = FixedPlan<Self::Plan>;
    type Error = i32;

    const NAME: &CStr = c"exposure-match-f32";
    const PORTS: &[abi::PortInfo] = &[
        port(0, abi::DIRECTION_INPUT, abi::PORT_OPTIONAL, c"residual"),
        port(
            1,
            abi::DIRECTION_INPUT,
            abi::PORT_OPTIONAL,
            c"applied-command",
        ),
        port(2, abi::DIRECTION_INPUT, abi::PORT_OPTIONAL, c"validity"),
        port(
            3,
            abi::DIRECTION_OUTPUT,
            abi::PORT_CONDITIONAL,
            c"matched-residual",
        ),
        port(
            4,
            abi::DIRECTION_OUTPUT,
            abi::PORT_CONDITIONAL,
            c"matched-applied-command",
        ),
        port(
            5,
            abi::DIRECTION_OUTPUT,
            abi::PORT_CONDITIONAL,
            c"matched-validity",
        ),
    ];

    fn prepare(
        config: Self::Configuration,
    ) -> Result<PreparedInstance<Self::Plan, Self::Workspace>, i32> {
        let plan = [
            AlgorithmFormat::packed::<f32>(&[config.residual_extent], config.residual_schema)
                .map_err(|_| abi::EINVAL)?,
            AlgorithmFormat::packed::<f32>(&[config.command_extent], config.command_schema)
                .map_err(|_| abi::EINVAL)?,
            AlgorithmFormat::packed::<bool>(&[config.validity_extent], config.validity_schema)
                .map_err(|_| abi::EINVAL)?,
        ];
        let deployment = DeploymentFormat { rate: config.rate };
        let formats = plan
            .iter()
            .chain(&plan)
            .map(|format| fgn_format(format, &deployment))
            .collect::<Result<Box<[_]>, _>>()?;
        let matching = match config.matching.as_deref() {
            None | Some("sequence") => SynchronizedInputMatch::Sequence,
            Some("acquisition") => SynchronizedInputMatch::Acquisition,
            Some(_) => return Err(abi::EINVAL),
        };
        let workspace = SynchronizedInputs::with_buffer_depth(
            plan.each_ref(),
            matching,
            config.buffer_depth.unwrap_or(1),
        )
        .map_err(|error| match error {
            SynchronizedInputsError::BufferCapacity => abi::ENOMEM,
            _ => abi::EINVAL,
        })?;
        Ok(PreparedInstance::new(plan, workspace, formats))
    }

    fn process(
        plan: &Self::Plan,
        workspace: &mut Self::Workspace,
        inputs: InputBuffers<'_>,
        outputs: &mut OutputBuffers<'_>,
    ) -> Result<(), i32> {
        let mut arrivals = [None; N_INPUTS];
        for (port, (format, arrival)) in plan.iter().zip(&mut arrivals).enumerate() {
            if inputs.is_disconnected(port)? {
                continue;
            }
            // SAFETY: the common FGN callback lends admitted input storage.
            // input_view checks the representation and extent and validates Bool8.
            let values = unsafe { input_view(&inputs.buffers[port], format) }?;
            let sample = inputs.sample_metadata(port)?.ok_or(abi::EINVAL)?;
            *arrival = Some((port, values, sample));
        }

        // Finish an older window before admitting newer exposures in the same
        // callback. Publication sequence orders only plain matching mode.
        let matching = workspace.matching();
        arrivals.sort_unstable_by_key(|arrival| {
            arrival.map(|(port, _, sample)| {
                let key = match matching {
                    SynchronizedInputMatch::Sequence => Some((0, sample.sequence())),
                    SynchronizedInputMatch::Acquisition => sample
                        .acquisition_identity()
                        .map(|identity| (identity.generation(), identity.sequence())),
                };
                (key, !sample.is_discontinuous(), port)
            })
        });

        let (published, completions) = workspace
            .preview_batch(
                arrivals
                    .iter()
                    .flatten()
                    .map(|&(port, _, sample)| (port, sample)),
            )
            .map_err(|_| abi::EINVAL)?;
        if completions > 1 {
            return Err(abi::EINVAL);
        }
        let published = published.unwrap_or([None; N_INPUTS]);
        for (port, buffer) in outputs.buffers.iter().enumerate() {
            match port {
                0 | 1 => validate_output::<f32>(buffer, plan[port].elements(), published[port]),
                2 => validate_output::<Bool8>(buffer, plan[port].elements(), published[port]),
                _ => return Err(abi::EINVAL),
            }?;
        }

        // Any input missing from an older viable window is also absent from
        // newer windows. Each callback has at most one buffer on that port.
        for (port, values, sample) in arrivals.into_iter().flatten() {
            if let Some(matched) = workspace
                .push(port, values, sample)
                .map_err(|_| abi::EINVAL)?
            {
                publish(outputs, matched)?;
            }
        }
        Ok(())
    }

    fn reset(_plan: &Self::Plan, workspace: &mut Self::Workspace) -> Result<(), i32> {
        workspace.reset();
        Ok(())
    }

    fn errno(error: &i32) -> i32 {
        *error
    }
}

fn validate_output<T: NdarrayElement>(
    buffer: &abi::Buffer,
    elements: usize,
    sample: Option<SampleMetadata>,
) -> Result<(), i32> {
    // SAFETY: the common FGN callback lends this output and its nested storage.
    unsafe { typed_buffer_view::<T>(buffer, elements, true) }?;
    let metadata = unsafe { metadata_view(buffer.buffer) }?;
    if !(0..metadata.n_metas)
        .any(|index| unsafe { (*metadata.metas.add(index)).type_ == abi::META_HEADER })
    {
        return Err(abi::ENOENT);
    }
    if let Some(sample) = sample {
        unsafe { metadata::validate_publication(metadata.metas, metadata.n_metas, sample) }?;
    }
    Ok(())
}

fn publish(
    outputs: &mut OutputBuffers<'_>,
    matched: MatchedInputs<'_, N_INPUTS>,
) -> Result<(), i32> {
    let [
        AlgorithmInput::F32(residual),
        AlgorithmInput::F32(command),
        AlgorithmInput::Bool8(validity),
    ] = matched.inputs
    else {
        return Err(abi::EFAULT);
    };
    outputs
        .f32_mut(0, residual.len())?
        .copy_from_slice(residual);
    outputs.f32_mut(1, command.len())?.copy_from_slice(command);
    for (byte, &value) in outputs
        .slice_mut::<Bool8>(2, validity.len())?
        .iter_mut()
        .zip(validity)
    {
        *byte = value.into();
    }
    for (port, sample) in matched.metadata.into_iter().enumerate() {
        outputs.set_sample_metadata(port, sample.ok_or(abi::EFAULT)?)?;
    }
    outputs.finish_f32(0, residual.len())?;
    outputs.finish_f32(1, command.len())?;
    outputs.finish::<Bool8>(2, validity.len())
}
