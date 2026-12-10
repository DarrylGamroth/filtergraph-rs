//! Rolling optical SCC correction with paired device-resident history.
use super::{Arguments, Bindings, PublishedParameter, ResidentVector, slice};
use crate::{
    Error,
    cublas::Blas,
    driver::{DeviceBuffer, Function, Stream, parameter_buffer, write_parameter},
    gpu::DeviceMatrix,
    graph::operations::THREADS,
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, AlgorithmProperties, ChoppedImageKind, PropertyAssignment,
    SampleAcquisitionIdentity, SampleMetadata, SccCorrectionError, SccCorrectionPlan,
};
use std::sync::Arc;

#[repr(u32)]
enum ExposureRoute {
    Hold = 0,
    Fringed = 1,
    Unfringed = 2,
}

struct Exposure {
    image: DeviceBuffer<f32>,
    command: DeviceBuffer<f32>,
    correction: DeviceBuffer<f32>,
}

impl Exposure {
    fn new(stream: &Arc<Stream>, pixels: usize, coordinates: usize) -> Result<Self, Error> {
        Ok(Self {
            image: DeviceBuffer::zeroed(stream, pixels)?,
            command: DeviceBuffer::zeroed(stream, coordinates)?,
            correction: DeviceBuffer::zeroed(stream, coordinates)?,
        })
    }
}

struct Buffers {
    blas: Blas,
    reconstructor: DeviceMatrix,
    stage_exposure: Function,
    frame: DeviceBuffer<f32>,
    selected: DeviceBuffer<u32>,
    reference: DeviceBuffer<f32>,
    residual: DeviceBuffer<f32>,
    reconstructed: DeviceBuffer<f32>,
    fringed_response: DeviceBuffer<f32>,
    unfringed_response: DeviceBuffer<f32>,
    properties: DeviceBuffer<f32>,
    bias: DeviceBuffer<f32>,
    limits: DeviceBuffer<[f32; 2]>,
    initial_correction: DeviceBuffer<f32>,
    exposure: [Exposure; 2],
}

impl Buffers {
    fn reconstruct(&self) -> Result<(), Error> {
        self.reconstructor
            .multiply(&self.blas, &self.residual, &self.reconstructed)
    }
}

impl Bindings for Buffers {
    fn capture_modes(&self) -> &'static [Option<u32>] {
        &[
            Some(ExposureRoute::Hold as u32),
            Some(ExposureRoute::Fringed as u32),
            Some(ExposureRoute::Unfringed as u32),
        ]
    }

    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.bias)
    }

    fn launch_lanes(&self) -> Option<usize> {
        Some(self.bias.len())
    }

    fn warmup(&self, _: &DeviceBuffer<f32>) -> Result<(), Error> {
        self.reconstruct()
    }

    fn enqueue_before(
        &self,
        mode: Option<u32>,
        slot: usize,
        stream: &Stream,
        _: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        let mode = mode.expect("SCC captures a scalar for each exposure route");
        Arguments {
            slices: vec![
                slice(&self.frame),
                slice(&self.exposure[1 - slot].image),
                slice(&self.selected),
                slice(&self.reference),
                slice(&self.exposure[slot].image),
                slice(&self.residual),
                slice(status),
            ],
            scalars: vec![mode],
        }
        .launch(
            &self.stage_exposure,
            (self.frame.len() as u32).div_ceil(THREADS),
            stream,
        )?;
        if mode != ExposureRoute::Hold as u32 {
            self.reconstruct()?;
        }
        Ok(())
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        command: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let previous = previous.expect("the bias command seeds the SCC graph");
        let initial = previous.cu_deviceptr() == self.bias.cu_deviceptr();
        let prior_exposure = &self.exposure[1 - slot];
        let candidate = &self.exposure[slot];
        Arguments {
            slices: vec![
                slice(&self.properties),
                slice(&self.bias),
                slice(&self.limits),
                slice(&self.fringed_response),
                slice(&self.unfringed_response),
                slice(&self.reconstructed),
                slice(previous),
                slice(if initial {
                    &self.bias
                } else {
                    &prior_exposure.command
                }),
                slice(if initial {
                    &self.initial_correction
                } else {
                    &prior_exposure.correction
                }),
                slice(command),
                slice(&candidate.command),
                slice(&candidate.correction),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// SCC correction for adjacent opposite-role exposures from one acquisition stream.
pub struct CudaSccCorrection {
    replay: ResidentVector<Buffers>,
    plan: PublishedParameter<SccCorrectionPlan>,
    identity: Option<SampleAcquisitionIdentity>,
    retained_kind: Option<ChoppedImageKind>,
    metadata: Option<SampleMetadata>,
}

impl CudaSccCorrection {
    /// Capture the prepared SCC calibration and prime its command from the configured bias.
    pub fn new(device: usize, plan: &SccCorrectionPlan) -> Result<Self, Error> {
        let calibration = plan.calibration();
        let (rows, columns) = calibration.frame_shape;
        let pixels = rows * columns;
        let coordinates = calibration.bias_command.len();
        let selected = calibration.residual.selected_indices();
        // Calibration vectors and selected order are column-major. The runtime
        // detector image stays row-major in its retained device locations.
        let indices: Vec<_> = selected
            .iter()
            .map(|&i| ((i % rows) * columns + i / rows) as u32)
            .collect();
        let reference: Vec<_> = selected
            .iter()
            .map(|&i| calibration.residual.reference_image()[i])
            .collect();
        let limits: Vec<_> = calibration
            .lower_limits
            .iter()
            .zip(&calibration.upper_limits)
            .map(|(&lower, &upper)| [lower, upper])
            .collect();
        let replay = ResidentVector::prepare(
            device,
            pixels,
            coordinates,
            "stage_scc_command_f32",
            |stream, module| {
                Ok(Buffers {
                    blas: Blas::new(stream)?,
                    reconstructor: DeviceMatrix::new(stream, &calibration.reconstructor)?,
                    stage_exposure: module.load_function("stage_scc_exposure_f32")?,
                    frame: DeviceBuffer::zeroed(stream, pixels)?,
                    selected: parameter_buffer(stream, &indices)?,
                    reference: parameter_buffer(stream, &reference)?,
                    residual: DeviceBuffer::zeroed(stream, selected.len())?,
                    reconstructed: DeviceBuffer::zeroed(stream, coordinates)?,
                    fringed_response: parameter_buffer(
                        stream,
                        calibration.fringed_response.matrix(),
                    )?,
                    unfringed_response: parameter_buffer(
                        stream,
                        calibration.unfringed_response.matrix(),
                    )?,
                    properties: parameter_buffer(stream, &plan.integrator_coefficients())?,
                    bias: parameter_buffer(stream, &calibration.bias_command)?,
                    limits: parameter_buffer(stream, &limits)?,
                    initial_correction: DeviceBuffer::zeroed(stream, coordinates)?,
                    exposure: [
                        Exposure::new(stream, pixels, coordinates)?,
                        Exposure::new(stream, pixels, coordinates)?,
                    ],
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: PublishedParameter::new(plan.clone()),
            identity: None,
            retained_kind: None,
            metadata: None,
        })
    }

    /// Writable detector-frame address in the prepared device's primary CUDA context.
    /// Finish external writes before replay, upload or destruction. After a driver
    /// error, establish quiescence before reusing an address from this graph.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.frame.cu_deviceptr()
    }

    /// Upload one complete row-major detector frame.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |b| &b.frame,
            input,
            SccCorrectionError::DimensionMismatch.into(),
        )
    }

    /// Adopt one admitted exposure under the acquisition metadata and command limits.
    /// The exposure must have used the last accepted command. Reset after an external
    /// publication failure before processing any more exposures.
    pub fn process(&mut self, metadata: SampleMetadata) -> Result<AlgorithmProcessResult, Error> {
        use SccCorrectionError as E;
        self.replay.ensure_healthy()?;
        let (kind, identity, adjacent) =
            self.plan.adopted().admit_frame(metadata, self.identity)?;
        let pure = kind != ChoppedImageKind::Mixed;
        let route = if pure && adjacent && self.retained_kind.is_some_and(|old| old != kind) {
            if kind == ChoppedImageKind::Fringed {
                ExposureRoute::Fringed
            } else {
                ExposureRoute::Unfringed
            }
        } else {
            ExposureRoute::Hold
        };
        let result = self.replay.process_mode(
            route as usize,
            AlgorithmProcessResult::complete_with_metadata(metadata),
            |rank| match rank {
                1 => Some(E::NonFiniteInput.into()),
                2 => Some(E::NonFiniteCorrection.into()),
                3.. if rank % 2 == 0 => Some(E::CommandOutOfBounds.into()),
                3.. => Some(E::NonFiniteCorrection.into()),
                _ => None,
            },
        )?;
        self.identity = Some(identity);
        self.retained_kind = pure.then_some(kind);
        self.metadata = Some(metadata);
        self.plan.publish();
        Ok(result)
    }

    /// Adopt a validated gain and pole transaction without resetting the integrator.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.adopted().prepare_properties(assignments)?;
        let update = write_parameter(
            &self.replay.prepared.buffers.properties,
            &next.integrator_coefficients(),
        );
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan.adopt(next);
        Ok(())
    }

    /// Read-only primary-context address of the current published command.
    /// Fetch after successful replay and finish reads before replay or destruction.
    pub fn command_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last accepted command in controller coordinate order.
    pub fn download_command(&mut self, command: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(command, SccCorrectionError::DimensionMismatch.into())
    }

    /// Metadata of the last successful publication.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Restore bias, unprimed acquisition state, and zero integrator history for subsequent frames.
    pub fn reset(&mut self) {
        self.replay.reset_current();
        self.identity = None;
        self.retained_kind = None;
    }
}
