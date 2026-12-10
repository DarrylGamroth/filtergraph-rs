//! Paired-defocus curvature signals with resident acquisition and calibration buffers.
use super::{Arguments, Bindings, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
};
use cuda_core::bytemuck::cast_slice;
use filtergraph_algorithms::{
    AlgorithmProcessResult, CurvatureCalibration, CurvaturePairedChannelPlan,
    CurvaturePairedImagePlan, CurvaturePairedSignalError,
};

struct Buffers {
    input: DeviceBuffer<f32>,
    support: DeviceBuffer<u8>,
    reference: DeviceBuffer<f32>,
    scales: DeviceBuffer<f32>,
    channel_offsets: Option<DeviceBuffer<u32>>,
    geometry: Vec<u32>,
}

impl Bindings for Buffers {
    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let mut slices = vec![
            slice(&self.input),
            slice(&self.support),
            slice(&self.reference),
            slice(&self.scales),
            slice(output),
            slice(status),
        ];
        if let Some(offsets) = &self.channel_offsets {
            slices.push(slice(offsets));
        }
        Arguments {
            slices,
            scalars: self.geometry.clone(),
        }
    }
}

/// Compute a column-major curvature signal from a detector image or channel matrix.
/// Input and calibration use the row-major storage of the prepared Rust plans.
pub struct CudaCurvature {
    replay: ResidentVector<Buffers>,
    calibration: CurvatureCalibration,
}

impl CudaCurvature {
    /// Prepare the two image branches, including the ordered sum over each detector tile.
    pub fn image(device: usize, plan: &CurvaturePairedImagePlan) -> Result<Self, Error> {
        let (input_rows, input_columns) = plan.image_size();
        let (rows, columns) = plan.signal_size();
        let (branch_rows, branch_columns) = plan.branch_size();
        let [plus, minus] = plan.branch_origins().map(|[r, c]| r * input_columns + c);
        let geometry = [
            rows,
            columns,
            plus,
            minus,
            branch_rows / rows,
            branch_columns / columns,
            input_columns,
        ];
        Self::prepare(
            device,
            input_rows * input_columns,
            plan.calibration(),
            &geometry,
            None,
        )
    }

    /// Prepare two branch rows and the fixed map from signal coordinates to channels.
    pub fn channel(device: usize, plan: &CurvaturePairedChannelPlan) -> Result<Self, Error> {
        let (input_rows, input_columns) = plan.input_size();
        let (rows, columns) = plan.signal_size();
        let [plus, minus] = plan.branch_rows().map(|r| r * input_columns);
        Self::prepare(
            device,
            input_rows * input_columns,
            plan.calibration(),
            &[rows, columns, plus, minus],
            Some(plan.channel_offsets()),
        )
    }

    fn prepare(
        device: usize,
        input_len: usize,
        calibration: &CurvatureCalibration,
        geometry: &[usize],
        channel_offsets: Option<&[usize]>,
    ) -> Result<Self, Error> {
        // The CPU plans bound each FP32 plane's byte extent by u32::MAX and
        // validate every map index and rectangular branch against that plane.
        let kernel = if channel_offsets.is_some() {
            "curvature_paired_channel_f32"
        } else {
            "curvature_paired_image_f32"
        };
        let replay = ResidentVector::prepare(
            device,
            input_len,
            calibration.support().len(),
            kernel,
            |stream, _| {
                let channel_offsets = channel_offsets
                    .map(|map| {
                        let offsets: Vec<_> = map.iter().map(|&i| i as u32).collect();
                        parameter_buffer(stream, &offsets)
                    })
                    .transpose()?;
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, input_len)?,
                    support: parameter_buffer(stream, cast_slice(calibration.support()))?,
                    reference: parameter_buffer(stream, calibration.reference_signal())?,
                    scales: parameter_buffer(stream, calibration.branch_scales())?,
                    channel_offsets,
                    geometry: geometry.iter().map(|&v| v as u32).collect(),
                })
            },
        )?;
        Ok(Self {
            replay,
            calibration: calibration.clone(),
        })
    }

    /// Writable device address of the complete acquired image or channel matrix.
    /// Use the prepared device's primary CUDA context. Finish external writes
    /// before replay, host upload or destruction. After a driver error, establish
    /// quiescence before reusing an address from this graph.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete row-major image or branch-by-channel matrix.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |b| &b.input,
            input,
            CurvaturePairedSignalError::Extent.into(),
        )
    }

    /// Admit the frame signature, validate the complete acquisition and publish its signal.
    pub fn process(
        &mut self,
        frame_calibration_signature: u64,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay.ensure_healthy()?;
        if frame_calibration_signature != self.calibration.calibration_signature() {
            return Err(CurvaturePairedSignalError::CalibrationMismatch.into());
        }
        self.replay.process(|rank| match rank {
            1 => Some(CurvaturePairedSignalError::NonFiniteInput.into()),
            2 => Some(CurvaturePairedSignalError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only last published signal in the prepared device's primary CUDA context.
    /// Fetch this address after each successful replay as the output slot alternates.
    /// Complete external reads before the next replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successful full signal grid in column-major coordinate order.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, CurvaturePairedSignalError::Extent.into())
    }

    /// Adopt a full-grid row-major support. Inactive coordinates publish positive zero.
    pub fn replace_support(&mut self, values: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.calibration.with_support(values)?;
        let update = write_parameter(&self.replay.prepared.buffers.support, cast_slice(values));
        self.adopt(next, update)
    }

    /// Adopt a finite full-grid row-major reference.
    pub fn replace_reference(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.calibration.with_reference(values)?;
        let update = write_parameter(&self.replay.prepared.buffers.reference, values);
        self.adopt(next, update)
    }

    /// Adopt finite positive scales in positive-branch, negative-branch order.
    pub fn replace_branch_scales(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.calibration.with_branch_scales(values)?;
        let update = write_parameter(&self.replay.prepared.buffers.scales, values);
        self.adopt(next, update)
    }

    fn adopt(
        &mut self,
        next: CurvatureCalibration,
        update: Result<(), Error>,
    ) -> Result<(), Error> {
        // A failed DMA may have partially overwritten the device calibration.
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.calibration = next;
        Ok(())
    }

    /// Adopt the signature expected on subsequent frames.
    pub fn replace_calibration_signature(&mut self, signature: u64) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        self.calibration = self.calibration.with_calibration_signature(signature);
        Ok(())
    }

    /// The curvature declaration is stateless. Calibration and last publication are retained.
    pub fn reset(&mut self) {}
}
