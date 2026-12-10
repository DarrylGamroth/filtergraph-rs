//! Sample-aware progressive projection from device-resident indexed measurement ports.
use super::slice;
use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg,
        kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async, memset_d8_async,
        parameter_buffer, pinned, write_parameter,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::operations::THREADS,
};
use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{
    AlgorithmProcessResult, IncrementalDenseReconstructionError as E,
    IncrementalDenseReconstructionProcessError, IncrementalDenseReconstructorF32Plan,
    IndexedCoefficients, IndexedSample, SampleMetadata,
};
use std::sync::Arc;

struct Matrix {
    fp32: DeviceBuffer<f32>,
    half: DeviceBuffer<u16>,
    scales: DeviceBuffer<f32>,
}

impl Matrix {
    fn new(
        stream: &Arc<Stream>,
        plan: &IncrementalDenseReconstructorF32Plan,
    ) -> Result<Self, Error> {
        let (fp32, half, scales) = match plan.coefficients() {
            IndexedCoefficients::Fp32(values) => (values, Vec::new(), &[][..]),
            IndexedCoefficients::ScaledHalf { values, row_scales } => (
                &[][..],
                values.iter().map(|v| v.to_bits()).collect(),
                row_scales,
            ),
        };
        Ok(Self {
            fp32: parameter_buffer(stream, fp32)?,
            half: parameter_buffer(stream, &half)?,
            scales: parameter_buffer(stream, scales)?,
        })
    }
    fn replace(&self, plan: &IncrementalDenseReconstructorF32Plan) -> Result<(), Error> {
        match plan.coefficients() {
            IndexedCoefficients::Fp32(values) => write_parameter(&self.fp32, values),
            IndexedCoefficients::ScaledHalf { values, row_scales } => {
                write_parameter(
                    &self.half,
                    &values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                )?;
                write_parameter(&self.scales, row_scales)
            }
        }
    }
}

enum Kernels {
    Fused(Function),
    Separate {
        validate: Function,
        accumulate: Function,
    },
}

struct Prepared {
    // Graphs must be destroyed before any captured address or kernel module.
    graphs: Vec<Graph>,
    kernels: Kernels,
    stream: Arc<Stream>,
    matrix: Matrix,
    measurements: DeviceBuffer<f32>,
    columns: DeviceBuffer<u32>,
    count: DeviceBuffer<u32>,
    seen: DeviceBuffer<u32>,
    seen_count: DeviceBuffer<u32>,
    status: DeviceBuffer<u32>,
    outputs: [DeviceBuffer<f32>; 2],
    measurements_host: PinnedHostBuffer<f32>,
    columns_host: PinnedHostBuffer<u32>,
    count_host: PinnedHostBuffer<u32>,
    status_host: PinnedHostBuffer<u32>,
    output_host: PinnedHostBuffer<f32>,
}

impl Prepared {
    fn new(
        stream: Arc<Stream>,
        plan: &IncrementalDenseReconstructorF32Plan,
    ) -> Result<Self, Error> {
        let module = load_kernels(&stream)?;
        let rows = plan.rows();
        let kernels = if rows <= THREADS as usize {
            Kernels::Fused(module.load_function("indexed_reconstruct_f32")?)
        } else {
            Kernels::Separate {
                validate: module.load_function("indexed_validate_f32")?,
                accumulate: module.load_function("indexed_accumulate_f32")?,
            }
        };
        let capacity = plan.block_capacity();
        let ctx = stream.context();
        let mut p = Self {
            graphs: Vec::with_capacity(8),
            kernels,
            matrix: Matrix::new(&stream, plan)?,
            measurements: DeviceBuffer::zeroed(&stream, capacity)?,
            columns: DeviceBuffer::zeroed(&stream, capacity)?,
            count: DeviceBuffer::zeroed(&stream, 1)?,
            seen: DeviceBuffer::zeroed(&stream, plan.columns())?,
            seen_count: DeviceBuffer::zeroed(&stream, 1)?,
            status: DeviceBuffer::zeroed(&stream, 1)?,
            outputs: [
                DeviceBuffer::zeroed(&stream, rows)?,
                DeviceBuffer::zeroed(&stream, rows)?,
            ],
            measurements_host: pinned(ctx, capacity)?,
            columns_host: pinned(ctx, capacity)?,
            count_host: pinned(ctx, 1)?,
            status_host: pinned(ctx, 1)?,
            output_host: pinned(ctx, rows)?,
            stream,
        };
        for slot in 0..2 {
            for first in [false, true] {
                for terminal in [false, true] {
                    let graph = p.capture(slot, first, terminal)?;
                    graph.upload()?;
                    p.graphs.push(graph);
                }
            }
        }
        p.stream.synchronize()?;
        Ok(p)
    }

    fn capture(&mut self, slot: usize, first: bool, terminal: bool) -> Result<Graph, Error> {
        let stream = &self.stream;
        let input = [
            slice(&self.measurements),
            slice(&self.columns),
            slice(&self.count),
        ];
        let validation = [
            slice(&self.seen),
            slice(&self.seen_count),
            slice(&self.status),
        ];
        let output = [
            slice(&self.matrix.fp32),
            slice(&self.matrix.half),
            slice(&self.matrix.scales),
            slice(&self.outputs[slot]),
        ];
        let blocks = (self.outputs[slot].len() as u32).div_ceil(THREADS);
        let launch =
            |function: &Function, grid, slices: &[[u64; 2]], flags: &[u32]| -> Result<(), Error> {
                let mut args: Vec<_> = slices
                    .iter()
                    .flatten()
                    .map(kernel_arg)
                    .chain(flags.iter().map(kernel_arg))
                    .collect();
                // SAFETY: The argument lists below follow the respective PTX entry ABIs.
                // All buffers have the plan's extents and remain owned by this Prepared.
                unsafe {
                    launch_kernel_on_stream(
                        function,
                        (grid, 1, 1),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
                Ok(())
            };
        capture(stream, || {
            if first {
                // SAFETY: Both addresses name live device allocations on this stream.
                unsafe {
                    memset_d8_async(self.seen.cu_deviceptr(), 0, 4 * self.seen.len(), stream)?;
                    memset_d8_async(self.seen_count.cu_deviceptr(), 0, 4, stream)?;
                }
            }
            match &self.kernels {
                Kernels::Fused(f) => launch(
                    f,
                    1,
                    &[input.as_slice(), &validation, &output].concat(),
                    &[u32::from(first), u32::from(terminal)],
                )?,
                Kernels::Separate {
                    validate,
                    accumulate,
                } => {
                    launch(
                        validate,
                        1,
                        &[input.as_slice(), &validation].concat(),
                        &[u32::from(terminal)],
                    )?;
                    launch(
                        accumulate,
                        blocks,
                        &[input.as_slice(), &output, &[slice(&self.status)]].concat(),
                        &[u32::from(first)],
                    )?;
                }
            }
            // SAFETY: Both status buffers hold one u32 and outlive each replay.
            unsafe {
                memcpy_dtoh_async(
                    self.status_host.as_mut_ptr(),
                    self.status.cu_deviceptr(),
                    1,
                    stream,
                )?;
            }
            Ok(())
        })
    }
    fn upload(&mut self, values: &[f32], columns: &[u32], count: u32) -> Result<(), Error> {
        let n = count as usize;
        self.measurements_host[..n].copy_from_slice(&values[..n]);
        self.columns_host[..n].copy_from_slice(&columns[..n]);
        self.count_host[0] = count;
        // SAFETY: The admitted count fits both port capacities. Staging stays
        // live and untouched until replay or error handling synchronizes the stream.
        unsafe {
            if n != 0 {
                memcpy_htod_async(
                    self.measurements.cu_deviceptr(),
                    self.measurements_host.as_ptr(),
                    n,
                    &self.stream,
                )?;
                memcpy_htod_async(
                    self.columns.cu_deviceptr(),
                    self.columns_host.as_ptr(),
                    n,
                    &self.stream,
                )?;
            }
            memcpy_htod_async(
                self.count.cu_deviceptr(),
                self.count_host.as_ptr(),
                1,
                &self.stream,
            )?;
        }
        Ok(())
    }
}

/// Incremental dense reconstruction from packed measurements, column indices and count.
/// Complete external writes in the prepared device's primary context before
/// admission. Consume a published output before the next replay or destruction.
pub struct CudaIncrementalDenseReconstructor {
    gpu: GraphResources<Prepared>,
    plan: IncrementalDenseReconstructorF32Plan,
    sample: IndexedSample,
    published: Option<(usize, SampleMetadata)>,
    faulted: bool,
}

impl CudaIncrementalDenseReconstructor {
    /// Prepare both publication slots with the declaration's FP32 or scaled-binary16 calibration.
    pub fn new(device: usize, plan: &IncrementalDenseReconstructorF32Plan) -> Result<Self, Error> {
        let _lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let prepared = Prepared::new(stream.clone(), plan)?;
        Ok(Self {
            gpu: GraphResources::new(stream, prepared),
            plan: plan.clone(),
            sample: IndexedSample::default(),
            published: None,
            faulted: false,
        })
    }
    fn healthy(&self) -> Result<(), Error> {
        if self.faulted {
            Err(Error::Faulted)
        } else {
            Ok(())
        }
    }

    /// Writable device addresses in measurements, columns and count port order.
    pub fn input_device_addresses(&self) -> [u64; 3] {
        [
            self.gpu.measurements.cu_deviceptr(),
            self.gpu.columns.cu_deviceptr(),
            self.gpu.count.cu_deviceptr(),
        ]
    }
    /// Upload the valid measurement and index prefixes of an admitted host packet.
    pub fn process(
        &mut self,
        measurements: &[f32],
        columns: &[u32],
        count: u32,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.healthy()?;
        if measurements.len() != self.plan.block_capacity()
            || columns.len() != self.plan.block_capacity()
        {
            return Err(E::StorageExtent.into());
        }
        self.replay(Some((measurements, columns, count)), sample)
    }
    /// Process a packet already written into all three device input ports.
    pub fn process_device(
        &mut self,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.healthy()?;
        self.replay(None, sample)
    }
    fn replay(
        &mut self,
        host: Option<(&[f32], &[u32], u32)>,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let Some(sample) = sample else {
            self.sample.abandon();
            return Err(IncrementalDenseReconstructionProcessError::MissingSampleMetadata.into());
        };
        if host.is_some_and(|(_, _, count)| count as usize > self.plan.block_capacity()) {
            self.sample.abandon();
            return Err(E::CountOutOfRange.into());
        }
        if self.sample.accept(sample).is_err() {
            if host.is_none() {
                let p = &mut *self.gpu;
                // Port count takes precedence over metadata drops. Only this word
                // is needed when admission has already discarded a resident packet.
                // SAFETY: One live u32 is read into the owner's pinned buffer.
                let copy = unsafe {
                    memcpy_dtoh_async(
                        p.count_host.as_mut_ptr(),
                        p.count.cu_deviceptr(),
                        1,
                        &p.stream,
                    )
                };
                let done = p.stream.synchronize();
                self.faulted = copy.is_err() || done.is_err();
                done?;
                copy?;
                if p.count_host[0] as usize > self.plan.block_capacity() {
                    return Err(E::CountOutOfRange.into());
                }
            }
            return Ok(AlgorithmProcessResult::deferred());
        }
        let slot = self.published.map_or(0, |(slot, _)| 1 - slot);
        let index =
            slot * 4 + usize::from(sample.offset() == 0) * 2 + usize::from(sample.is_terminal());
        let p = &mut *self.gpu;
        let submitted = (|| -> Result<(), Error> {
            if let Some((values, columns, count)) = host {
                p.upload(values, columns, count)?;
            }
            // SAFETY: Prepared retains all captured buffers through synchronization.
            unsafe {
                p.graphs[index].launch()?;
            }
            Ok(())
        })();
        let done = p.stream.synchronize();
        self.faulted = submitted.is_err() || done.is_err();
        done?;
        submitted?;
        let error = match p.status_host[0] {
            0 => None,
            1 => Some(E::CountOutOfRange),
            2 => Some(E::ColumnOutOfRange),
            3 => Some(E::DuplicateColumn),
            4 => Some(E::NonFiniteInput),
            5 => Some(E::NonFiniteOutput),
            6 => Some(E::IncompleteSample),
            _ => {
                self.faulted = true;
                return Err(Error::Invalid("unexpected indexed reconstruction status"));
            }
        };
        if let Some(error) = error {
            self.sample.abandon();
            return Err(error.into());
        }
        if !sample.is_terminal() {
            return Ok(AlgorithmProcessResult::deferred());
        }
        let metadata = sample
            .with_offset(0)
            .with_discontinuity(self.sample.discontinuity());
        self.published = Some((slot, metadata));
        self.sample.complete();
        Ok(AlgorithmProcessResult::complete_with_metadata(metadata))
    }

    /// Last completed sample's metadata.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.published.map(|(_, sample)| sample)
    }
    /// Read-only last completed vector in the device's primary context.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.healthy()?;
        let (slot, _) = self
            .published
            .ok_or(Error::Invalid("no indexed sample has been published"))?;
        Ok(self.gpu.outputs[slot].cu_deviceptr())
    }
    /// Download the last published reconstructed vector.
    pub fn download(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let address = self.output_device_address()?;
        if output.len() != self.plan.rows() {
            return Err(E::StorageExtent.into());
        }
        let p = &mut *self.gpu;
        // SAFETY: Source and pinned staging are live for all rows until completion.
        let copied = unsafe {
            memcpy_dtoh_async(p.output_host.as_mut_ptr(), address, output.len(), &p.stream)
        };
        let done = p.stream.synchronize();
        self.faulted = copied.is_err() || done.is_err();
        done?;
        copied?;
        output.copy_from_slice(&p.output_host);
        Ok(())
    }
    /// Replace the row-major calibration without changing its prepared representation.
    pub fn replace_reconstructor(&mut self, values: &[f32]) -> Result<(), Error> {
        self.healthy()?;
        let plan = self.plan.with_reconstructor(values)?;
        let updated = self.gpu.matrix.replace(&plan);
        self.faulted = matches!(updated, Err(Error::Driver(_)));
        updated?;
        self.plan = plan;
        self.sample.abandon();
        Ok(())
    }
    /// Discard any partial sample and begin clean admission history.
    pub fn reset(&mut self) {
        self.sample.reset();
    }
}
