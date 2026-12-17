//! Reference-subtracted SCC dark-hole pixels and selected validity.
use super::{Arguments, Bindings, Companion, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
};
use cuda_core::bytemuck::cast_slice;
use filtergraph_algorithms::{
    AlgorithmProcessResult, SampleMetadata, SccPixelResidualError, SccPixelResidualPlan,
};

struct Buffers {
    difference: DeviceBuffer<f32>,
    difference_validity: DeviceBuffer<u8>,
    selected: DeviceBuffer<u32>,
    reference: DeviceBuffer<f32>,
    validity: [DeviceBuffer<u8>; 2],
    fraction: [DeviceBuffer<f32>; 2],
    minimum_valid_count: u32,
}

impl Bindings for Buffers {
    fn launch_lanes(&self) -> Option<usize> {
        Some(self.selected.len())
    }

    fn arguments(
        &self,
        slot: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.difference),
                slice(&self.difference_validity),
                slice(&self.selected),
                slice(&self.reference),
                slice(output),
                slice(&self.validity[slot]),
            ],
            scalars: vec![],
        }
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.validity[slot]),
                slice(&self.fraction[slot]),
                slice(status),
            ],
            scalars: vec![self.minimum_valid_count],
        }
    }
}

fn indices(plan: &SccPixelResidualPlan<f32>) -> Vec<u32> {
    plan.selected_indices().iter().map(|&i| i as u32).collect()
}

/// Device-resident selection with paired residual, validity, and fraction publication.
pub struct CudaSccPixelResidual {
    replay: ResidentVector<Buffers>,
    plan: SccPixelResidualPlan<f32>,
    metadata: Option<SampleMetadata>,
}

impl CudaSccPixelResidual {
    /// Capture the preset dark-hole selection and matching reference.
    pub fn new(device: usize, plan: &SccPixelResidualPlan<f32>) -> Result<Self, Error> {
        let pixels = plan.pixel_count();
        let selected = plan.selected_count();
        let replay = ResidentVector::prepare_with_companion(
            device,
            pixels,
            selected,
            "scc_pixel_residual_f32",
            Some(Companion::After("scc_valid_fraction_f32")),
            |stream, _| {
                Ok(Buffers {
                    difference: DeviceBuffer::zeroed(stream, pixels)?,
                    difference_validity: DeviceBuffer::zeroed(stream, pixels)?,
                    selected: parameter_buffer(stream, &indices(plan))?,
                    reference: parameter_buffer(stream, plan.reference_image())?,
                    validity: [
                        DeviceBuffer::zeroed(stream, selected)?,
                        DeviceBuffer::zeroed(stream, selected)?,
                    ],
                    fraction: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    minimum_valid_count: plan.minimum_valid_count() as u32,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: plan.clone(),
            metadata: None,
        })
    }

    /// Writable address of the full FP32 difference in the prepared primary context.
    /// Complete external writes before upload, replay or destruction. After a driver
    /// error, establish device quiescence before reusing any graph address.
    pub fn difference_device_address(&self) -> u64 {
        self.replay.prepared.buffers.difference.cu_deviceptr()
    }

    /// Writable address of the full difference validity, one byte per pixel (0 or 1).
    /// Complete external writes before upload, replay or destruction.
    pub fn difference_validity_device_address(&self) -> u64 {
        self.replay
            .prepared
            .buffers
            .difference_validity
            .cu_deviceptr()
    }

    /// Upload the complete chopped difference and its validity in pixel order.
    pub fn upload_inputs(&mut self, difference: &[f32], validity: &[bool]) -> Result<(), Error> {
        let extent = self.plan.pixel_count();
        if difference.len() != extent || validity.len() != extent {
            return Err(SccPixelResidualError::DimensionMismatch.into());
        }
        self.replay.upload_operand(
            |b| &b.difference,
            difference,
            SccPixelResidualError::DimensionMismatch.into(),
        )?;
        self.replay.upload_operand(
            |b| &b.difference_validity,
            cast_slice(validity),
            SccPixelResidualError::DimensionMismatch.into(),
        )
    }

    /// Publish residuals, validity and valid fraction for an admitted complete pair.
    pub fn process(
        &mut self,
        pair_status: u8,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        use SccPixelResidualError as E;
        self.replay.ensure_healthy()?;
        match pair_status {
            0 => return Err(E::IncompletePair.into()),
            1 => {}
            _ => return Err(E::InvalidPairStatus.into()),
        }
        let result = self
            .replay
            .process(|rank| (rank == 1).then(|| E::InsufficientValidPixels.into()))?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the last published products when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Address of the published selected residuals in the prepared primary context.
    /// Fetch after each success and finish external reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Address of published selected validity bytes (0 or 1) in the prepared context.
    /// Fetch after each success and finish external reads before replay or destruction.
    pub fn validity_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.validity[slot].cu_deviceptr())
    }

    /// Address of the published one-element FP32 valid fraction in the prepared context.
    /// Fetch after each success and finish external reads before replay or destruction.
    pub fn fraction_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.fraction[slot].cu_deviceptr())
    }

    /// Download the last published selected residuals.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, SccPixelResidualError::DimensionMismatch.into())
    }

    /// Download the last published selected validity as 0 or 1 bytes.
    pub fn download_validity(&mut self, validity: &mut [u8]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.validity[slot],
            validity,
            SccPixelResidualError::DimensionMismatch.into(),
        )
    }

    /// Download the last published valid fraction into a one-element slice.
    pub fn download_fraction(&mut self, fraction: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.fraction[slot],
            fraction,
            SccPixelResidualError::DimensionMismatch.into(),
        )
    }

    /// Adopt a finite reference matching the complete chopped image extent.
    pub fn replace_reference(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_reference_image(values)?;
        let update = write_parameter(&self.replay.prepared.buffers.reference, values);
        self.adopt(next, update)
    }

    /// Adopt a full detector mask preserving the selected extent.
    pub fn replace_mask(&mut self, values: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_mask(values)?;
        let update = write_parameter(&self.replay.prepared.buffers.selected, &indices(&next));
        self.adopt(next, update)
    }

    fn adopt(
        &mut self,
        next: SccPixelResidualPlan<f32>,
        update: Result<(), Error>,
    ) -> Result<(), Error> {
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan = next;
        Ok(())
    }

    /// Preserve calibration and the last publication. Selection carries no history.
    pub fn reset(&mut self) {}
}

impl CudaSccPixelResidual {
    /// Read only the pair status on the CPU. Publish all products after acceptance.
    pub(crate) fn process_device(&mut self, io: &crate::DeviceFrame<'_>) -> Result<(), Error> {
        let p = &self.replay.prepared;
        let n = p.buffers.difference.len();
        let m = p.outputs[0].len();
        io.check(&p.stream, &[4 * n, n, 1], &[4 * m, m, 4])?;
        io.load(0, &p.buffers.difference)?;
        io.load(1, &p.buffers.difference_validity)?;
        let pair = io.status(2, &mut self.replay.prepared.host_status)?;
        self.process(pair, None)?;
        io.publish(0, self.output_device_address()?)?;
        io.publish(1, self.validity_device_address()?)?;
        io.publish(2, self.fraction_device_address()?)
    }
}
