//! Resident, support-normalized SCC spatial-carrier demodulation.
use super::{Arguments, Bindings, Companion, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, Function, Stream, parameter_buffer, write_parameter},
    graph::operations::THREADS,
};
use cuda_core::bytemuck::cast_slice;
use filtergraph_algorithms::{
    AlgorithmProcessResult, SampleMetadata, SccSpatialCarrierDemodulationError as SampleError,
    SccSpatialCarrierDemodulationPlan as Plan,
};

struct Buffers {
    difference: DeviceBuffer<f32>,
    difference_validity: DeviceBuffer<u8>,
    reference: DeviceBuffer<f32>,
    static_validity: DeviceBuffer<u8>,
    conjugate: DeviceBuffer<[f32; 2]>,
    fir: DeviceBuffer<f32>,
    selected: DeviceBuffer<u32>,
    horizontal: DeviceBuffer<[f32; 3]>,
    horizontal_kernel: Function,
    weights: [DeviceBuffer<f32>; 2],
    validity: [DeviceBuffer<u8>; 2],
    fraction: [DeviceBuffer<f32>; 2],
    rows: u32,
    columns: u32,
    minimum_support: f32,
    minimum_valid_count: u32,
}

impl Bindings for Buffers {
    fn launch_lanes(&self) -> Option<usize> {
        Some(2 * self.selected.len())
    }

    fn enqueue_before(
        &self,
        _: Option<u32>,
        _: usize,
        stream: &Stream,
        _: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        Arguments {
            slices: vec![
                slice(&self.difference),
                slice(&self.difference_validity),
                slice(&self.reference),
                slice(&self.static_validity),
                slice(&self.conjugate),
                slice(&self.fir),
                slice(&self.horizontal),
            ],
            scalars: vec![self.rows, self.columns],
        }
        .launch(
            &self.horizontal_kernel,
            (self.difference.len() as u32).div_ceil(THREADS),
            stream,
        )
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
                slice(&self.horizontal),
                slice(&self.selected),
                slice(&self.fir),
                slice(output),
                slice(&self.weights[slot]),
                slice(&self.validity[slot]),
            ],
            scalars: vec![self.rows, self.minimum_support.to_bits()],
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
            // Both consecutive component blocks publish the same validity for
            // a complex measurement. Count only the first block.
            slices: vec![
                kernel_slice::<u8>(
                    self.validity[slot].cu_deviceptr(),
                    self.selected.len() as u64,
                ),
                slice(&self.fraction[slot]),
                slice(status),
            ],
            scalars: vec![self.minimum_valid_count],
        }
    }
}

fn indices(plan: &Plan) -> Vec<u32> {
    plan.selected_indices().iter().map(|&i| i as u32).collect()
}

/// Spatial-carrier demodulation and selected real/imaginary measurements.
pub struct CudaSccSpatialCarrierDemodulation {
    replay: ResidentVector<Buffers>,
    plan: Plan,
    metadata: Option<SampleMetadata>,
}

impl CudaSccSpatialCarrierDemodulation {
    /// Prepare two separable passes and capture failure-atomic publication.
    pub fn new(device: usize, plan: &Plan) -> Result<Self, Error> {
        let pixels = plan.pixel_count();
        let measurements = plan.measurement_count();
        let (rows, columns) = plan.image_size();
        let replay = ResidentVector::prepare_with_companion(
            device,
            pixels,
            measurements,
            "scc_spatial_carrier_demodulation_f32",
            Some(Companion::After("scc_valid_fraction_f32")),
            |stream, module| {
                Ok(Buffers {
                    difference: DeviceBuffer::zeroed(stream, pixels)?,
                    difference_validity: DeviceBuffer::zeroed(stream, pixels)?,
                    reference: parameter_buffer(stream, plan.reference_difference())?,
                    static_validity: parameter_buffer(stream, cast_slice(plan.static_validity()))?,
                    conjugate: parameter_buffer(stream, plan.carrier_conjugate())?,
                    fir: parameter_buffer(stream, plan.fir())?,
                    selected: parameter_buffer(stream, &indices(plan))?,
                    horizontal: DeviceBuffer::zeroed(stream, pixels)?,
                    horizontal_kernel: module.load_function("scc_horizontal_carrier_f32")?,
                    weights: [
                        DeviceBuffer::zeroed(stream, measurements)?,
                        DeviceBuffer::zeroed(stream, measurements)?,
                    ],
                    validity: [
                        DeviceBuffer::zeroed(stream, measurements)?,
                        DeviceBuffer::zeroed(stream, measurements)?,
                    ],
                    fraction: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    rows: rows as u32,
                    columns: columns as u32,
                    minimum_support: plan.minimum_support(),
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

    /// Writable primary-context address of the column-major FP32 difference.
    /// Finish external writes before replay, host upload or destruction. After a
    /// driver error, establish device quiescence before reusing any graph address.
    pub fn difference_device_address(&self) -> u64 {
        self.replay.prepared.buffers.difference.cu_deviceptr()
    }

    /// Writable primary-context address of the complete difference validity bytes (0 or 1).
    pub fn difference_validity_device_address(&self) -> u64 {
        self.replay
            .prepared
            .buffers
            .difference_validity
            .cu_deviceptr()
    }

    /// Upload the complete detector difference and validity in column-major order.
    pub fn upload_inputs(&mut self, difference: &[f32], validity: &[bool]) -> Result<(), Error> {
        let pixels = self.plan.pixel_count();
        if difference.len() != pixels || validity.len() != pixels {
            return Err(SampleError::DimensionMismatch.into());
        }
        self.replay.upload_operand(
            |b| &b.difference,
            difference,
            SampleError::DimensionMismatch.into(),
        )?;
        self.replay.upload_operand(
            |b| &b.difference_validity,
            cast_slice(validity),
            SampleError::DimensionMismatch.into(),
        )
    }

    /// Publish the selected measurements, support weights, validity and valid fraction together.
    pub fn process(
        &mut self,
        pair_status: u8,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay.ensure_healthy()?;
        match pair_status {
            0 => return Err(SampleError::IncompletePair.into()),
            1 => {}
            _ => return Err(SampleError::InvalidPairStatus.into()),
        }
        let result = self
            .replay
            .process(|rank| (rank == 1).then(|| SampleError::InsufficientSupport.into()))?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the last successful publication when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Address of the published resident measurements in real-block then imaginary-block order.
    /// Refresh all output addresses after each success and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Address of published support weights in the same order as the measurements.
    pub fn weights_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.weights[slot].cu_deviceptr())
    }

    /// Address of published validity bytes (0 or 1) in measurement order.
    pub fn validity_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.validity[slot].cu_deviceptr())
    }

    /// Address of the scalar FP32 valid fraction of selected complex pixels.
    pub fn fraction_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.fraction[slot].cu_deviceptr())
    }

    /// Download the last published measurements in real-block then imaginary-block order.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, SampleError::DimensionMismatch.into())
    }

    /// Download the last published support weights in measurement order.
    pub fn download_weights(&mut self, weights: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.weights[slot],
            weights,
            SampleError::DimensionMismatch.into(),
        )
    }

    /// Download the last published validity in measurement order as 0 or 1 bytes.
    pub fn download_validity(&mut self, validity: &mut [u8]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.validity[slot],
            validity,
            SampleError::DimensionMismatch.into(),
        )
    }

    /// Download the last published valid fraction into a one-element slice.
    pub fn download_fraction(&mut self, fraction: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.fraction[slot],
            fraction,
            SampleError::DimensionMismatch.into(),
        )
    }

    /// Adopt finite complete reference difference in detector order.
    pub fn replace_reference_difference(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_reference_difference(values)?;
        self.adopt(next, |b, p| {
            write_parameter(&b.reference, p.reference_difference())
        })
    }

    /// Adopt the complete static detector validity mask.
    pub fn replace_static_validity(&mut self, values: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_static_validity(values)?;
        self.adopt(next, |b, p| {
            write_parameter(&b.static_validity, cast_slice(p.static_validity()))
        })
    }

    /// Adopt finite phases and their prepared conjugate carrier factors.
    pub fn replace_carrier_phase(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_carrier_phase(values)?;
        self.adopt(next, |b, p| {
            write_parameter(&b.conjugate, p.carrier_conjugate())
        })
    }

    /// Adopt a compatible separable FIR after CPU plan normalization.
    pub fn replace_fir(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_fir(values)?;
        self.adopt(next, |_, _| Ok(()))
    }

    /// Adopt a detector ROI with the same selected complex-pixel extent.
    pub fn replace_roi(&mut self, values: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_roi(values)?;
        self.adopt(next, |b, p| write_parameter(&b.selected, &indices(p)))
    }

    fn adopt(
        &mut self,
        next: Plan,
        transfer: impl FnOnce(&Buffers, &Plan) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let buffers = &self.replay.prepared.buffers;
        let result = (|| {
            // Re-preparing any CPU parameter normalizes the existing taps again.
            if next.fir() != self.plan.fir() {
                write_parameter(&buffers.fir, next.fir())?;
            }
            transfer(buffers, &next)
        })();
        self.replay.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.plan = next;
        Ok(())
    }

    /// Retain calibration and publication. Demodulation carries no history.
    pub fn reset(&mut self) {}
}
