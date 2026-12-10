//! Progressive reconstruction from the packed slopes produced on the same stream.
use super::*;
use crate::driver::memset_d8_async;
use filtergraph_algorithms::{
    PreparedGemv, ProgressiveGemvError, ShackHartmannReadoutReconstructionError,
    ShackHartmannReadoutReconstructionPlan, ShackHartmannRowReconstructionError,
    ShackHartmannRowReconstructionPlan, ShackHartmannRowReconstructionProcessError,
};

pub(super) struct Reconstruction {
    function: Function,
    coefficients: DeviceBuffer<f32>,
    outputs: [DeviceBuffer<f32>; 2],
    staging: PinnedHostBuffer<f32>,
    status: DeviceBuffer<u32>,
    host_status: PinnedHostBuffer<u32>,
    readout: bool,
    pub(super) published: Option<usize>,
}

fn column_major(matrix: &PreparedGemv<f32>) -> Vec<f32> {
    (0..matrix.columns())
        .flat_map(|column| {
            matrix
                .matrix()
                .chunks_exact(matrix.columns())
                .map(move |row| row[column])
        })
        .collect()
}

impl Reconstruction {
    pub(super) fn new(
        stream: &Arc<Stream>,
        rows: usize,
        packed: &[f32],
        readout: bool,
    ) -> Result<Self, Error> {
        u32::try_from(rows)
            .map_err(|_| Error::Invalid("reconstructed extent exceeds CUDA launch domain"))?;
        Ok(Self {
            function: load_kernels(stream)?.load_function("accumulate_shack_hartmann_f32")?,
            coefficients: parameter_buffer(stream, packed)?,
            outputs: [
                DeviceBuffer::zeroed(stream, rows)?,
                DeviceBuffer::zeroed(stream, rows)?,
            ],
            staging: pinned(stream.context(), rows)?,
            status: DeviceBuffer::zeroed(stream, 1)?,
            host_status: pinned(stream.context(), 1)?,
            readout,
            published: None,
        })
    }

    pub(super) fn candidate(&self) -> usize {
        self.published.map_or(0, |slot| 1 - slot)
    }

    pub(super) fn enqueue(
        &mut self,
        stream: &Stream,
        measurements: &DeviceBuffer<f32>,
        group: &Range<usize>,
        slot: usize,
    ) -> Result<(), Error> {
        let rows = self.outputs[slot].len();
        let first_column = 2 * group.start;
        let count = 2 * group.len();
        let args = [
            kernel_slice::<f32>(measurements.cu_deviceptr(), count as u64),
            kernel_slice::<f32>(
                self.coefficients.cu_deviceptr() + (first_column * rows * 4) as u64,
                (count * rows) as u64,
            ),
            slice(&self.outputs[slot]),
            slice(&self.status),
        ];
        let first = u32::from(first_column == 0);
        let mut packet: Vec<_> = args
            .iter()
            .flatten()
            .map(kernel_arg)
            .chain([kernel_arg(&first)])
            .collect();
        // SAFETY: Fixed capture buffers cover this group's prepared coefficient
        // columns and slopes. Each output lane owns its candidate element. Both
        // status allocations are live across replay and host synchronization.
        unsafe {
            memset_d8_async(self.status.cu_deviceptr(), 0, 4, stream)?;
            launch_kernel_on_stream(
                &self.function,
                ((rows as u32).div_ceil(THREADS), 1, 1),
                (THREADS, 1, 1),
                0,
                stream,
                &mut packet,
            )?;
            memcpy_dtoh_async(
                self.host_status.as_mut_ptr(),
                self.status.cu_deviceptr(),
                1,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn check(&self) -> Result<(), Error> {
        if self.host_status[0] == 0 {
            return Ok(());
        }
        if self.readout {
            Err(ShackHartmannReadoutReconstructionError::Reconstruction(
                ProgressiveGemvError::NonFiniteOutput,
            )
            .into())
        } else {
            Err(ShackHartmannRowReconstructionProcessError::Algorithm(
                ShackHartmannRowReconstructionError::NonFiniteReconstruction,
            )
            .into())
        }
    }

    pub(super) fn missing(&self) -> Error {
        if self.readout {
            ShackHartmannReadoutReconstructionError::MissingSampleMetadata.into()
        } else {
            ShackHartmannRowReconstructionProcessError::MissingSampleMetadata.into()
        }
    }
}

/// Progressive reconstruction of Shack–Hartmann row or readout blocks.
/// Complete external device writes before submitting their metadata. Finish
/// consuming a published output before replaying or dropping this owner.
pub struct CudaShackHartmannReconstruction {
    blocks: CudaShackHartmannMeasurementBlock,
}

impl CudaShackHartmannReconstruction {
    /// Prepare ordered rows using the CPU plan's scientific column ordering.
    pub fn rows(
        device: usize,
        plan: &ShackHartmannRowReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        let sensing =
            ShackHartmannMeasurementBlockPlan::new(plan.sensing().clone(), plan.block_rows())?;
        let matrix = plan.reconstructor();
        let blocks = CudaShackHartmannMeasurementBlock::prepare(
            device,
            Plan::Rows(sensing),
            Some((matrix.rows(), &column_major(matrix))),
        )?;
        Ok(Self { blocks })
    }

    /// Prepare acquisition-group reconstruction with the plan's packed coefficients.
    pub fn readout(
        device: usize,
        plan: &ShackHartmannReadoutReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        let sensing = ShackHartmannReadoutMeasurementBlockPlan::new(
            plan.sensing().clone(),
            plan.readout().clone(),
        )?;
        let matrix = plan.reconstructor();
        let blocks = CudaShackHartmannMeasurementBlock::prepare(
            device,
            Plan::Readout(sensing),
            Some((matrix.canonical().rows(), matrix.coefficients())),
        )?;
        Ok(Self { blocks })
    }

    fn reconstruction(&self) -> &Reconstruction {
        self.blocks
            .gpu
            .reconstruction
            .as_ref()
            .expect("reconstruction prepared")
    }

    /// Device address for an acquisition block. Write the complete block before replay.
    pub fn block_device_address(&self, ordinal: usize) -> Result<u64, Error> {
        self.blocks.block_device_address(ordinal)
    }
    /// Upload one admitted detector block directly to its acquisition slot.
    pub fn process(
        &mut self,
        block: &[f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.blocks.process(block, sample)
    }
    /// Process a resident detector block, publishing the reconstruction at terminal admission.
    pub fn process_device(
        &mut self,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.blocks.process_device(sample)
    }
    /// Discard partial reconstruction and retain the previous complete output.
    pub fn reset(&mut self) {
        self.blocks.reset();
    }
    /// Sample identity of the most recent terminal publication.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.blocks.published_metadata()
    }
    /// Read-only address of the last complete reconstruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.blocks.healthy()?;
        let r = self.reconstruction();
        let slot = r
            .published
            .ok_or(Error::Invalid("no reconstruction has been published"))?;
        Ok(r.outputs[slot].cu_deviceptr())
    }
    /// Download the last published vector.
    pub fn download(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let address = self.output_device_address()?;
        let p = &mut *self.blocks.gpu;
        let r = p.reconstruction.as_mut().unwrap();
        if output.len() != r.staging.len() {
            return Err(Error::Invalid("wrong reconstructed output extent"));
        }
        // SAFETY: The published slot and pinned staging area both hold output.len()
        // floats and remain alive through synchronization on the preparing stream.
        let copied =
            unsafe { memcpy_dtoh_async(r.staging.as_mut_ptr(), address, output.len(), &p.stream) };
        let done = p.stream.synchronize();
        self.blocks.faulted = copied.is_err() || done.is_err();
        done?;
        copied?;
        output.copy_from_slice(&r.staging);
        Ok(())
    }

    /// Adopt an equal-shape row-major reconstructor for subsequent detector rows.
    pub fn replace_reconstructor(&mut self, values: &[f32]) -> Result<(), Error> {
        self.blocks.healthy()?;
        if self.reconstruction().readout {
            return Err(Error::Invalid(
                "readout reconstructor is fixed at preparation",
            ));
        }
        let r = self.reconstruction();
        let rows = r.outputs[0].len();
        let replacement = PreparedGemv::new(rows, r.coefficients.len() / rows, Arc::from(values))?;
        let result = write_parameter(&r.coefficients, &column_major(&replacement));
        self.blocks.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.blocks.progress.abandon();
        Ok(())
    }
}

macro_rules! row_parameter {
    ($name:ident, $t:ty, $doc:literal) => {
        impl CudaShackHartmannReconstruction {
            #[doc=$doc]
            pub fn $name(&mut self, values: &[$t]) -> Result<(), Error> {
                if self.reconstruction().readout {
                    return Err(Error::Invalid(
                        "readout calibration is fixed at preparation",
                    ));
                }
                self.blocks.$name(values)
            }
        }
    };
}
row_parameter!(
    replace_subaperture_origins,
    u32,
    "Replace row-plan detector origins and regroup completed subapertures."
);
row_parameter!(
    replace_coordinates,
    f32,
    "Replace pair-interleaved row-plan coordinates."
);
row_parameter!(
    replace_reference_slopes,
    f32,
    "Replace pair-interleaved row-plan reference slopes."
);
row_parameter!(
    replace_thresholds,
    f32,
    "Replace row-plan pixel and flux thresholds."
);
row_parameter!(
    replace_active,
    bool,
    "Replace the row-plan active subaperture mask."
);
