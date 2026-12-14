//! Resident pyramid pupil normalization and progressive reconstruction.
use std::sync::Arc;

use cuda_core::{
    DriverError,
    bytemuck::{Pod, cast_slice, cast_slice_mut},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorReadoutBlockInfo, DetectorReadoutFrame, DetectorReadoutPlan,
    PreparedGemv, PyramidPixelError, PyramidPixelImagePlan, PyramidPixelRowPlan,
    PyramidReadoutMeasurementBlockPlan, PyramidReadoutReconstructionPlan,
    PyramidRowReconstructionPlan, RowBlockFrame, RowBlockInfo, SampleMetadata,
};

use crate::{
    Error,
    block_input::{FrameInput, acquisition_indices},
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, copy_device_history,
        kernel_slice, kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async,
        memset_d8_async, parameter_buffer, pinned, write_parameter,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::{byte_extent, operations::THREADS},
    resident_vector::{Arguments, Grid},
};

const UNSELECTED: u32 = u32::MAX;

enum Acquisition {
    Image,
    Rows {
        block_rows: usize,
        image_rows: usize,
        frame: RowBlockFrame,
    },
    Readout {
        plan: DetectorReadoutPlan,
        frame: DetectorReadoutFrame,
    },
}

impl Acquisition {
    fn rows(plan: &PyramidPixelRowPlan<f32>) -> Self {
        Self::Rows {
            block_rows: plan.block_rows(),
            image_rows: plan.image().pupil_regions().image_size().0,
            frame: RowBlockFrame::new(),
        }
    }

    fn readout(plan: &DetectorReadoutPlan) -> Self {
        Self::Readout {
            plan: plan.clone(),
            frame: DetectorReadoutFrame::new(),
        }
    }

    fn mode(&self) -> u32 {
        match self {
            Self::Image => 0,
            Self::Rows { .. } => 1,
            Self::Readout { .. } => 2,
        }
    }

    fn extents(&self, plan: &PyramidPixelImagePlan<f32>) -> (usize, usize) {
        match self {
            Self::Image => (plan.pupil_regions().image_extent(), 1),
            Self::Rows {
                block_rows,
                image_rows,
                ..
            } => (
                block_rows * plan.pupil_regions().image_size().1,
                image_rows / block_rows,
            ),
            Self::Readout { plan, .. } => (plan.block_elements(), plan.blocks()),
        }
    }

    fn accept(&mut self, sample: Option<SampleMetadata>) -> Result<Option<usize>, Error> {
        if matches!(self, Self::Image) {
            return Ok(Some(0));
        }
        let Some(sample) = sample else {
            self.abandon();
            return Err(Error::Invalid(
                "pyramid acquisition requires sample metadata",
            ));
        };
        let offset = usize::try_from(sample.offset())
            .map_err(|_| Error::Invalid("sample offset exceeds the detector extent"))?;
        let sequence = sample.sequence();
        let terminal = sample.is_terminal();
        let discontinuity = sample.is_discontinuous();
        let corrupted = sample.is_corrupted();
        let accepted = match self {
            Self::Rows {
                block_rows,
                image_rows,
                frame,
            } => frame
                .accept(
                    RowBlockInfo {
                        sequence,
                        first_row: offset,
                        terminal,
                        discontinuity,
                        corrupted,
                    },
                    *block_rows,
                    *image_rows,
                )
                .ok()
                .map(|_| offset / *block_rows),
            Self::Readout { plan, frame } => frame
                .accept(
                    DetectorReadoutBlockInfo {
                        sequence,
                        ordinal: offset,
                        terminal,
                        discontinuity,
                        corrupted,
                    },
                    plan.blocks(),
                )
                .ok()
                .map(|()| offset),
            Self::Image => unreachable!(),
        };
        Ok(accepted)
    }

    fn discontinuity(&self) -> bool {
        match self {
            Self::Image => false,
            Self::Rows { frame, .. } => frame.discontinuity(),
            Self::Readout { frame, .. } => frame.discontinuity(),
        }
    }

    fn complete(&mut self) {
        match self {
            Self::Image => {}
            Self::Rows { frame, .. } => frame.complete(),
            Self::Readout { frame, .. } => frame.complete(),
        }
    }

    fn abandon(&mut self) {
        match self {
            Self::Image => {}
            Self::Rows { frame, .. } => frame.abandon(),
            Self::Readout { frame, .. } => frame.abandon(),
        }
    }
}

struct Coordinates {
    full: Vec<u32>,
    selected: Vec<u32>,
    selected_by_full: Vec<u32>,
    work: Vec<[u32; 4]>,
    blocks: Vec<[u32; 6]>,
    launch_lanes: usize,
}

impl Coordinates {
    fn new(plan: &PyramidPixelImagePlan<f32>, acquisition: &Acquisition) -> Self {
        let (block_elements, blocks) = acquisition.extents(plan);
        let regions = plan.pupil_regions();
        let (pupil_rows, pupil_columns) = regions.region_size();
        let mask = plan.normalization().mask();
        let map = match acquisition {
            Acquisition::Readout { plan, .. } => Some(acquisition_indices(plan)),
            _ => None,
        };
        let full_count = regions.origins().len() * mask.len();
        let selected_count = plan.normalization().output_pixel_count();
        let mut full = Vec::with_capacity(full_count);
        let mut selected_by_full = Vec::with_capacity(full_count);
        let mut groups = vec![Vec::new(); blocks];
        let mut next_column = 0;
        for &(origin_row, origin_col) in regions.origins() {
            for (pixel, &selected) in mask.iter().enumerate() {
                let r = origin_row + pixel / pupil_columns;
                let c = origin_col + pixel % pupil_columns;
                let detector = regions.first_pixel() + r * regions.row_stride() + c;
                let source = map.as_ref().map_or(detector, |map| map[detector]);
                let full_index = full.len() as u32;
                let column = if selected {
                    let column = next_column;
                    next_column += 1;
                    column
                } else {
                    UNSELECTED
                };
                full.push(source as u32);
                selected_by_full.push(column);
                if selected || !matches!(acquisition, Acquisition::Readout { .. }) {
                    groups[source / block_elements].push([source as u32, full_index, column, 0]);
                }
            }
        }
        let launch_lanes = match acquisition {
            Acquisition::Rows { block_rows, .. } => {
                regions.origins().len() * pupil_rows.min(*block_rows) * pupil_columns
            }
            _ => groups.iter().map(Vec::len).max().unwrap_or(0).max(1),
        };
        let mut work = Vec::with_capacity(full_count);
        let mut selected = Vec::with_capacity(selected_count);
        let mut prefix = 0;
        let blocks = groups
            .into_iter()
            .enumerate()
            .map(|(ordinal, group)| {
                let work_start = work.len() as u32;
                let selected_start = selected.len() as u32;
                for mut cell in group {
                    let column = cell[2];
                    if column != UNSELECTED {
                        cell[3] = selected.len() as u32;
                        selected.push(column);
                    }
                    work.push(cell);
                }
                let mean_start = prefix as u32;
                if matches!(acquisition, Acquisition::Rows { .. }) {
                    while prefix < full.len() && (full[prefix] as usize) / block_elements <= ordinal
                    {
                        prefix += 1;
                    }
                } else if ordinal + 1 == blocks {
                    prefix = full.len();
                }
                [
                    work_start,
                    work.len() as u32,
                    mean_start,
                    prefix as u32,
                    selected_start,
                    selected.len() as u32,
                ]
            })
            .collect();
        Self {
            full,
            selected,
            selected_by_full,
            work,
            blocks,
            launch_lanes,
        }
    }

    fn packed_reconstructor(&self, matrix: &PreparedGemv<f32>) -> Vec<f32> {
        let rows = matrix.rows();
        let columns = matrix.columns();
        let values = matrix.matrix();
        let mut packed = vec![0.; values.len()];
        for (i, row) in values.chunks_exact(columns).enumerate() {
            for (j, &column) in self.selected.iter().enumerate() {
                packed[j * rows + i] = row[column as usize];
            }
        }
        packed
    }

    fn failure(&self, rank: u32, mode: u32, pupil_pixels: usize) -> Error {
        let base = 2 * self.full.len() as u32;
        let nonfinite_input = |full: u32| PyramidPixelError::NonFiniteInput {
            pupil: full as usize / pupil_pixels,
            pixel: full as usize % pupil_pixels,
        };
        let nonfinite_output = |full: u32| PyramidPixelError::NonFiniteOutput {
            index: self.selected_by_full[full as usize] as usize,
        };
        if rank < base {
            return if rank.is_multiple_of(2) {
                nonfinite_input(rank / 2)
            } else {
                nonfinite_output(rank / 2)
            }
            .into();
        }
        match rank - base {
            0 if mode == 0 => PyramidPixelError::InsufficientFlux.into(),
            1 => PyramidPixelError::NonFiniteMean.into(),
            2 => Error::NonFiniteReconstruction,
            3 => PyramidPixelError::NonFiniteNormalizationGain.into(),
            delta if mode == 0 && delta >= 4 && delta - 4 < self.full.len() as u32 => {
                nonfinite_output(delta - 4).into()
            }
            delta if mode == 2 && delta >= 4 => match (delta - 4).cmp(&(self.full.len() as u32)) {
                std::cmp::Ordering::Less => nonfinite_input(delta - 4).into(),
                std::cmp::Ordering::Equal => PyramidPixelError::NonFiniteMean.into(),
                std::cmp::Ordering::Greater if delta - 5 == self.full.len() as u32 => {
                    PyramidPixelError::NonFiniteNormalizationGain.into()
                }
                _ => Error::Invalid("unknown pyramid CUDA status"),
            },
            _ => Error::Invalid("unknown pyramid CUDA status"),
        }
    }
}

struct DeviceCoordinates {
    full: DeviceBuffer<u32>,
    selected: DeviceBuffer<u32>,
    work: DeviceBuffer<[u32; 4]>,
    blocks: DeviceBuffer<[u32; 6]>,
}

impl DeviceCoordinates {
    fn new(stream: &Arc<Stream>, map: &Coordinates) -> Result<Self, Error> {
        Ok(Self {
            full: parameter_buffer(stream, &map.full)?,
            selected: parameter_buffer(stream, &map.selected)?,
            work: parameter_buffer(stream, &map.work)?,
            blocks: parameter_buffer(stream, &map.blocks)?,
        })
    }

    fn replace(&self, map: &Coordinates) -> Result<(), Error> {
        write_parameter(&self.full, &map.full)?;
        write_parameter(&self.selected, &map.selected)?;
        write_parameter(&self.work, &map.work)?;
        write_parameter(&self.blocks, &map.blocks)
    }
}

struct Outputs {
    pixels: DeviceBuffer<f32>,
    mean: DeviceBuffer<f32>,
    reconstructed: DeviceBuffer<f32>,
    measurements: DeviceBuffer<f32>,
    columns: DeviceBuffer<u32>,
    count: DeviceBuffer<u32>,
}

impl Outputs {
    fn new(
        stream: &Arc<Stream>,
        count: usize,
        reconstructed: usize,
        sparse: bool,
    ) -> Result<Self, Error> {
        let (pixels, batch) = if sparse { (0, count) } else { (count, 0) };
        Ok(Self {
            pixels: DeviceBuffer::zeroed(stream, pixels)?,
            mean: DeviceBuffer::zeroed(stream, 1)?,
            reconstructed: DeviceBuffer::zeroed(stream, reconstructed)?,
            measurements: DeviceBuffer::zeroed(stream, batch)?,
            columns: DeviceBuffer::zeroed(stream, batch)?,
            count: DeviceBuffer::zeroed(stream, usize::from(sparse))?,
        })
    }
}

struct Buffers {
    frame: FrameInput,
    coordinates: DeviceCoordinates,
    reconstructor: DeviceBuffer<f32>,
    gain: DeviceBuffer<f32>,
    partial_sum: DeviceBuffer<f32>,
    ordered_image: DeviceBuffer<f32>,
    execution: DeviceBuffer<u32>,
    status: DeviceBuffer<u32>,
}

fn slice<T>(buffer: &DeviceBuffer<T>) -> [u64; 2] {
    kernel_slice::<T>(buffer.cu_deviceptr(), buffer.len() as u64)
}

impl Buffers {
    fn arguments(
        &self,
        output: &Outputs,
        execution: &DeviceBuffer<u32>,
        full_count: u32,
        plan: &PyramidPixelImagePlan<f32>,
        mode: u32,
        status: [u64; 2],
    ) -> [Arguments; 2] {
        let normalize_slices = vec![
            slice(self.frame.buffer()),
            slice(&self.coordinates.work),
            slice(&self.coordinates.blocks),
            slice(execution),
            slice(&self.gain),
            slice(&output.pixels),
            slice(&output.measurements),
            slice(&output.columns),
            slice(&output.count),
            status,
            slice(&self.ordered_image),
        ];
        let complete_slices = vec![
            slice(self.frame.buffer()),
            slice(&self.coordinates.full),
            slice(&self.coordinates.selected),
            slice(&self.coordinates.blocks),
            slice(execution),
            slice(&self.gain),
            slice(&output.pixels),
            slice(&self.partial_sum),
            slice(&output.mean),
            slice(&self.reconstructor),
            slice(&output.reconstructed),
            status,
            slice(&self.ordered_image),
        ];
        [
            Arguments {
                slices: normalize_slices,
                scalars: vec![full_count, mode],
            },
            Arguments {
                slices: complete_slices,
                scalars: vec![
                    plan.normalization().mean_pupil_intensity_scale().to_bits(),
                    mode,
                    u32::from(plan.parallel_sum()),
                    plan.minimum_mean_pupil_intensity()
                        .unwrap_or(f32::NEG_INFINITY)
                        .to_bits(),
                ],
            },
        ]
    }
}

struct Prepared {
    graphs: [Graph; 2],
    normalize: Function,
    complete: Function,
    stream: Arc<Stream>,
    buffers: Buffers,
    outputs: [Outputs; 2],
    execution: PinnedHostBuffer<u32>,
    host_status: PinnedHostBuffer<u32>,
    staging: PinnedHostBuffer<f32>,
}

impl Prepared {
    fn new(
        device: usize,
        plan: &PyramidPixelImagePlan<f32>,
        acquisition: &Acquisition,
        matrix: Option<&PreparedGemv<f32>>,
        coordinates: &Coordinates,
        sparse: bool,
    ) -> Result<GraphResources<Self>, Error> {
        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let module = load_kernels(&stream)?;
        let normalize = module.load_function("normalize_pyramid_block_f32")?;
        let complete = module.load_function("complete_pyramid_block_f32")?;
        let (block_elements, blocks) = acquisition.extents(plan);
        let mode = acquisition.mode();
        let rows = matrix.map_or(0, PreparedGemv::rows);
        let full_count = coordinates.full.len() as u32;
        let selected = coordinates.selected.len();
        let packed =
            matrix.map_or_else(Vec::new, |matrix| coordinates.packed_reconstructor(matrix));
        let buffers = Buffers {
            frame: FrameInput::new(&stream, block_elements, blocks)?,
            coordinates: DeviceCoordinates::new(&stream, coordinates)?,
            reconstructor: parameter_buffer(&stream, &packed)?,
            gain: DeviceBuffer::zeroed(&stream, 2)?,
            partial_sum: DeviceBuffer::zeroed(&stream, 1)?,
            ordered_image: DeviceBuffer::zeroed(
                &stream,
                if matches!(acquisition, Acquisition::Image) {
                    coordinates.full.len()
                } else {
                    0
                },
            )?,
            execution: DeviceBuffer::zeroed(&stream, 3)?,
            status: DeviceBuffer::zeroed(&stream, 1)?,
        };
        let outputs = [
            Outputs::new(&stream, selected, rows, sparse)?,
            Outputs::new(&stream, selected, rows, sparse)?,
        ];
        let execution = pinned::<u32>(stream.context(), 3)?;
        let mut host_status = pinned::<u32>(stream.context(), 1)?;
        let staging = pinned::<f32>(stream.context(), selected.max(rows))?;
        stream.synchronize()?;
        let mut capture_slot = |slot: usize| {
            let output = &outputs[slot];
            let [normalize_args, complete_args] = buffers.arguments(
                output,
                &buffers.execution,
                full_count,
                plan,
                mode,
                slice(&buffers.status),
            );
            capture(&stream, || {
                // SAFETY: Each slice covers its checked allocation and matches
                // the CUDA entry's ABI. The two device stages use disjoint slots,
                // except for buffers explicitly synchronized by their stream order.
                // Every captured allocation lives in the returned GraphResources.
                unsafe {
                    memcpy_htod_async(
                        buffers.execution.cu_deviceptr(),
                        execution.as_ptr(),
                        3,
                        &stream,
                    )?;
                    memset_d8_async(
                        buffers.status.cu_deviceptr(),
                        0xff,
                        size_of::<u32>(),
                        &stream,
                    )?;
                }
                normalize_args.launch(
                    &normalize,
                    (coordinates.launch_lanes as u32).div_ceil(THREADS),
                    &stream,
                )?;
                complete_args.launch(&complete, (rows.max(1) as u32).div_ceil(THREADS), &stream)?;
                // SAFETY: These one-word device and pinned host status buffers
                // are retained together by the prepared graph.
                unsafe {
                    memcpy_dtoh_async(
                        host_status.as_mut_ptr(),
                        buffers.status.cu_deviceptr(),
                        1,
                        &stream,
                    )?;
                }
                Ok(())
            })
        };
        let graphs = [capture_slot(0)?, capture_slot(1)?];
        drop(lifecycle);
        let prepared = GraphResources::new(
            stream.clone(),
            Self {
                graphs,
                normalize,
                complete,
                stream,
                buffers,
                outputs,
                execution,
                host_status,
                staging,
            },
        );
        for graph in &prepared.graphs {
            graph.upload()?;
        }
        prepared.stream.synchronize()?;
        Ok(prepared)
    }
}

/// Resident calibrated-image or progressive detector-block pyramid processing.
///
/// Whole-frame processing publishes a pupil-major pixel vector and its mean
/// with optional reconstruction. Measurement-block processing publishes the
/// ready pupil pixels, canonical column indices and count on each admitted block.
pub struct CudaPyramidPupils {
    plan: PyramidPixelImagePlan<f32>,
    acquisition: Acquisition,
    coordinates: Coordinates,
    reconstructor: Option<PreparedGemv<f32>>,
    sparse: bool,
    prepared: GraphResources<Prepared>,
    published: Option<(usize, usize)>,
    committed_gain: Option<u32>,
    faulted: bool,
}

impl CudaPyramidPupils {
    /// Prepare complete-image previous-frame pupil normalization.
    pub fn image(device: usize, plan: &PyramidPixelImagePlan<f32>) -> Result<Self, Error> {
        Self::new(device, plan, Acquisition::Image, None, false)
    }

    /// Prepare row-block pupil normalization with terminal publication.
    pub fn rows(device: usize, plan: &PyramidPixelRowPlan<f32>) -> Result<Self, Error> {
        Self::new(device, plan.image(), Acquisition::rows(plan), None, false)
    }

    /// Prepare row-block normalization with sparse per-block publication.
    pub fn row_measurements(device: usize, plan: &PyramidPixelRowPlan<f32>) -> Result<Self, Error> {
        Self::new(device, plan.image(), Acquisition::rows(plan), None, true)
    }

    /// Prepare readout-block normalization with sparse per-block publication.
    pub fn readout_measurements(
        device: usize,
        plan: &PyramidReadoutMeasurementBlockPlan,
    ) -> Result<Self, Error> {
        let source = plan.source();
        Self::new(
            device,
            source.image(),
            Acquisition::readout(source.readout()),
            None,
            true,
        )
    }

    /// Prepare row-block normalization and ordered reconstruction with terminal publication.
    pub fn row_reconstruction(
        device: usize,
        plan: &PyramidRowReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            device,
            plan.pixels().image(),
            Acquisition::rows(plan.pixels()),
            Some(plan.reconstructor()),
            false,
        )
    }

    /// Prepare readout-block normalization and ordered reconstruction with terminal publication.
    pub fn readout_reconstruction(
        device: usize,
        plan: &PyramidReadoutReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            device,
            plan.image(),
            Acquisition::readout(plan.readout()),
            Some(plan.reconstructor().canonical()),
            false,
        )
    }

    fn new(
        device: usize,
        plan: &PyramidPixelImagePlan<f32>,
        acquisition: Acquisition,
        matrix: Option<&PreparedGemv<f32>>,
        sparse: bool,
    ) -> Result<Self, Error> {
        let regions = plan.pupil_regions();
        byte_extent::<f32>(regions.image_extent())?;
        let full = plan
            .normalization()
            .pupil_pixel_count()
            .checked_mul(regions.origins().len())
            .ok_or(Error::Invalid("pyramid coordinate extent overflow"))?;
        byte_extent::<f32>(full)?;
        if let Some(matrix) = matrix {
            byte_extent::<f32>(matrix.matrix().len())?;
        }
        let coordinates = Coordinates::new(plan, &acquisition);
        byte_extent::<u32>(coordinates.blocks.len())?;
        let prepared = Prepared::new(device, plan, &acquisition, matrix, &coordinates, sparse)?;
        Ok(Self {
            plan: plan.clone(),
            acquisition,
            coordinates,
            reconstructor: matrix.cloned(),
            sparse,
            prepared,
            published: None,
            committed_gain: None,
            faulted: false,
        })
    }

    pub(crate) fn pipeline(&self) -> Result<crate::progressive::Pipeline, Error> {
        let p = &self.prepared;
        let result = &p.outputs[0].reconstructed;
        let lanes = (self.coordinates.launch_lanes as u32).div_ceil(THREADS);
        // This private owner is never replayed via the eager entry point.
        // Neighboring lanes consume adjacent columns of a canonical row.
        write_parameter(
            &p.buffers.reconstructor,
            self.reconstructor.as_ref().unwrap().matrix(),
        )?;
        let rows = result.len() as u32;
        crate::progressive::Pipeline::capture(
            &p.stream,
            &p.buffers.frame,
            self.coordinates.blocks.len(),
            result,
            Some((&p.outputs[0].pixels, &p.outputs[0].mean)),
            |ordinal, execution, status, wfs, mvm| {
                let [mut measure, mut accumulate] = p.buffers.arguments(
                    &p.outputs[0],
                    execution.unwrap(),
                    self.coordinates.full.len() as u32,
                    &self.plan,
                    self.acquisition.mode(),
                    status,
                );
                const PIPELINED: u32 = 3;
                measure.scalars[1] = PIPELINED;
                accumulate.scalars[1] = PIPELINED;
                let rows = rows + u32::from(ordinal + 1 == self.coordinates.blocks.len());
                // Distinct ordinals normalize disjoint selected pixels. Only
                // the ordered stream writes the running sum and candidate gain.
                Ok((
                    Some(capture(wfs, || measure.launch(&p.normalize, lanes, wfs))?),
                    Some(capture(mvm, || accumulate.launch(&p.complete, rows, mvm))?),
                ))
            },
        )
    }

    pub(crate) fn inherit_readout_gain(&mut self, previous: &Self, slot: u32) -> Result<(), Error> {
        let p = &mut *self.prepared;
        let prev = &*previous.prepared;
        let start = slot as usize;
        copy_device_history(
            &p.stream,
            &prev.stream,
            &mut [(&mut p.buffers.gain, &prev.buffers.gain, start..start + 1)],
        )
    }

    pub(crate) fn pipeline_error(&self, rank: u32) -> Error {
        if rank == u32::MAX - 1 {
            return Error::NonFiniteReconstruction;
        }
        self.coordinates.failure(
            rank,
            2, // terminal full-pupil mean follows the readout failure order
            self.plan.normalization().pupil_pixel_count(),
        )
    }

    fn ensure_healthy(&self) -> Result<(), Error> {
        if self.faulted {
            Err(Error::Faulted)
        } else {
            Ok(())
        }
    }

    /// Seed a fresh complete-image owner with the previous owner's committed normalization gain.
    /// Both owners must have matching geometry and use the same CUDA device. Complete all external
    /// device accesses before the transfer. The new calibration applies to the next image, which
    /// must process successfully before any output is available from this owner.
    pub fn inherit_history(&mut self, previous: &Self) -> Result<(), Error> {
        self.ensure_healthy()?;
        previous.ensure_healthy()?;
        let next = self.plan.pupil_regions();
        let prior = previous.plan.pupil_regions();
        if !matches!(self.acquisition, Acquisition::Image)
            || !matches!(previous.acquisition, Acquisition::Image)
            || self.published.is_some()
            || next.image_size() != prior.image_size()
            || next.image_extent() != prior.image_extent()
            || next.region_size() != prior.region_size()
            || next.origins().len() != prior.origins().len()
            || self.coordinates.selected.len() != previous.coordinates.selected.len()
        {
            return Err(Error::Invalid(
                "pyramid history requires a fresh complete-image owner with matching geometry",
            ));
        }

        let gain = previous.committed_gain.map_or(0..0, |slot| {
            let slot = slot as usize;
            slot..slot + 1
        });
        let prepared = &mut *self.prepared;
        let transfer = copy_device_history(
            &prepared.stream,
            &previous.prepared.stream,
            &mut [(
                &mut prepared.buffers.gain,
                &previous.prepared.buffers.gain,
                gain,
            )],
        );
        self.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.committed_gain = previous.committed_gain;
        Ok(())
    }

    /// Writable address of a block in the device's primary context.
    ///
    /// Use ordinal zero for complete images. Finish external writes before
    /// processing and before reusing a block range or destroying the graph.
    pub fn block_device_address(&self, ordinal: usize) -> Result<u64, Error> {
        self.ensure_healthy()?;
        self.prepared.buffers.frame.block_device_address(ordinal)
    }

    /// Process a resident acquisition. Row and readout blocks require sample metadata.
    pub fn process(
        &mut self,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.process_input(None, sample)
    }

    /// Upload and process a complete image or one block.
    pub fn process_host(
        &mut self,
        input: &[f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.process_input(Some(input), sample)
    }

    fn process_input(
        &mut self,
        input: Option<&[f32]>,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.ensure_healthy()?;
        let (block_elements, blocks) = self.acquisition.extents(&self.plan);
        if input.is_some_and(|input| input.len() != block_elements) {
            return Err(Error::Invalid(
                "detector block extent differs from preparation",
            ));
        }
        let Some(ordinal) = self.acquisition.accept(sample)? else {
            return Ok(AlgorithmProcessResult::deferred());
        };
        if let Some(input) = input {
            let transfer = self.prepared.buffers.frame.upload(ordinal, input);
            self.faulted = matches!(transfer, Err(Error::Driver(_)));
            transfer?;
        }
        let slot = self.published.map_or(0, |(slot, _)| 1 - slot);
        let gain = self.committed_gain.map_or(0, |slot| 1 - slot);
        self.prepared.execution.copy_from_slice(&[
            ordinal as u32,
            self.committed_gain.unwrap_or(2),
            gain,
        ]);
        // SAFETY: Prepared retains the captured buffers and pinned operands.
        let submission = unsafe { self.prepared.graphs[slot].launch() };
        self.finish(submission)?;
        let rank = self.prepared.host_status[0];
        if rank != u32::MAX {
            self.acquisition.abandon();
            return Err(self.coordinates.failure(
                rank,
                self.acquisition.mode(),
                self.plan.normalization().pupil_pixel_count(),
            ));
        }

        let terminal = ordinal + 1 == blocks;
        let discontinuity = self.acquisition.discontinuity();
        if terminal {
            self.acquisition.complete();
            self.committed_gain = Some(gain);
        }
        if self.sparse {
            let [_, _, _, _, first, end] = self.coordinates.blocks[ordinal];
            self.published = Some((slot, (end - first) as usize));
        } else if terminal {
            self.published = Some((slot, 0));
        } else {
            return Ok(AlgorithmProcessResult::deferred());
        }
        let output = match sample {
            Some(sample) if self.sparse => {
                AlgorithmProcessResult::complete_with_metadata(sample.with_discontinuity(
                    sample.is_discontinuous() || (ordinal == 0 && discontinuity),
                ))
            }
            Some(sample) if self.acquisition.mode() != 0 => {
                AlgorithmProcessResult::complete_with_metadata(
                    sample
                        .with_offset(0)
                        .with_terminal(true)
                        .with_discontinuity(discontinuity)
                        .with_corrupted(false),
                )
            }
            Some(sample) => AlgorithmProcessResult::complete_with_metadata(sample),
            None => AlgorithmProcessResult::complete(),
        };
        Ok(output)
    }

    fn finish(&mut self, submission: Result<(), DriverError>) -> Result<(), Error> {
        let completion = self.prepared.stream.synchronize();
        self.faulted = submission.is_err() || completion.is_err();
        completion?;
        Ok(submission?)
    }

    fn published(&self) -> Result<(&Outputs, usize), Error> {
        self.ensure_healthy()?;
        let (slot, count) = self
            .published
            .ok_or(Error::Invalid("no pyramid output has been published"))?;
        Ok((&self.prepared.outputs[slot], count))
    }

    fn address<T>(&self, port: impl FnOnce(&Outputs) -> &DeviceBuffer<T>) -> Result<u64, Error> {
        let buffer = port(self.published()?.0);
        if buffer.len() == 0 {
            return Err(Error::Invalid(
                "output port is absent from this pyramid operation",
            ));
        }
        Ok(buffer.cu_deviceptr())
    }

    /// Read-only address of the published reconstruction pixels.
    pub fn pixels_device_address(&self) -> Result<u64, Error> {
        self.address(|o| &o.pixels)
    }

    /// Read-only address of the published mean pupil intensity.
    pub fn mean_device_address(&self) -> Result<u64, Error> {
        if self.sparse {
            return Err(Error::Invalid(
                "measurement blocks have no mean-intensity output port",
            ));
        }
        self.address(|o| &o.mean)
    }

    /// Read-only address of the published reconstruction.
    pub fn reconstructed_device_address(&self) -> Result<u64, Error> {
        self.address(|o| &o.reconstructed)
    }

    /// Read-only addresses of the last published measurements, columns and count.
    pub fn measurement_device_addresses(&self) -> Result<[u64; 3], Error> {
        Ok([
            self.address(|o| &o.measurements)?,
            self.address(|o| &o.columns)?,
            self.address(|o| &o.count)?,
        ])
    }

    fn download<T: Pod>(
        &mut self,
        port: impl FnOnce(&Outputs) -> &DeviceBuffer<T>,
        output: &mut [T],
        prefix: Option<usize>,
    ) -> Result<(), Error> {
        let buffer = port(self.published()?.0);
        if buffer.len() == 0 || output.len() != buffer.len() {
            return Err(Error::Invalid(
                "output port extent differs from preparation",
            ));
        }
        let addr = buffer.cu_deviceptr();
        let count = prefix.unwrap_or(output.len());
        if count == 0 {
            return Ok(());
        }
        let bytes = count * size_of::<T>();
        let prepared = &mut *self.prepared;
        let destination = cast_slice_mut::<f32, u8>(&mut prepared.staging);
        // SAFETY: The buffer and staging cover the requested output prefix.
        // Prepared retains both allocations until the synchronized download completes.
        let transfer =
            unsafe { memcpy_dtoh_async(destination.as_mut_ptr(), addr, bytes, &prepared.stream) };
        self.finish(transfer)?;
        cast_slice_mut(&mut output[..count])
            .copy_from_slice(&cast_slice::<f32, u8>(&self.prepared.staging)[..bytes]);
        Ok(())
    }

    /// Download the last published pupil-major reconstruction pixels and mean.
    pub fn download_pupils(&mut self, pixels: &mut [f32], mean: &mut [f32]) -> Result<(), Error> {
        if mean.len() != 1 {
            return Err(Error::Invalid(
                "mean pupil intensity requires one output element",
            ));
        }
        self.download(|o| &o.pixels, pixels, None)?;
        self.download(|o| &o.mean, mean, None)
    }

    /// Download the last published reconstruction.
    pub fn download_reconstructed(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.download(|o| &o.reconstructed, output, None)
    }

    /// Download the last published batch into full-capacity arrays, preserving their suffix.
    pub fn download_measurements(
        &mut self,
        measurements: &mut [f32],
        columns: &mut [u32],
    ) -> Result<usize, Error> {
        let (outputs, count) = self.published()?;
        if measurements.len() != outputs.measurements.len()
            || columns.len() != outputs.columns.len()
        {
            return Err(Error::Invalid(
                "measurement port extent differs from preparation",
            ));
        }
        self.download(|o| &o.measurements, measurements, Some(count))?;
        self.download(|o| &o.columns, columns, Some(count))?;
        Ok(count)
    }

    /// Adopt compatible pupil origins and abandon a partial detector frame.
    pub fn replace_origins(&mut self, values: &[u32]) -> Result<(), Error> {
        self.ensure_pupil_parameters()?;
        let next = self.plan.with_u32_pupil_origins(values)?;
        self.adopt_pupils(next)
    }

    /// Adopt a row-major mask with the same selected count.
    pub fn replace_mask(&mut self, values: &[bool]) -> Result<(), Error> {
        self.ensure_pupil_parameters()?;
        let next = self.plan.with_pupil_mask(values)?;
        self.adopt_pupils(next)
    }

    fn ensure_pupil_parameters(&self) -> Result<(), Error> {
        self.ensure_healthy()?;
        if matches!(self.acquisition, Acquisition::Readout { .. }) {
            return Err(Error::Invalid(
                "readout pupil calibration requires graph preparation",
            ));
        }
        Ok(())
    }

    fn adopt_pupils(&mut self, next: PyramidPixelImagePlan<f32>) -> Result<(), Error> {
        let coordinates = Coordinates::new(&next, &self.acquisition);
        let packed = self
            .reconstructor
            .as_ref()
            .map(|matrix| coordinates.packed_reconstructor(matrix));
        let update = self
            .prepared
            .buffers
            .coordinates
            .replace(&coordinates)
            .and_then(|()| {
                if let Some(packed) = packed {
                    write_parameter(&self.prepared.buffers.reconstructor, &packed)
                } else {
                    Ok(())
                }
            });
        self.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.acquisition.abandon();
        self.plan = next;
        self.coordinates = coordinates;
        Ok(())
    }

    /// Adopt a compatible row-block reconstructor and abandon partial accumulation.
    pub fn replace_reconstructor(&mut self, values: &[f32]) -> Result<(), Error> {
        self.ensure_pupil_parameters()?;
        let previous = self
            .reconstructor
            .as_ref()
            .ok_or(Error::Invalid("no reconstructor is prepared"))?;
        let next = PreparedGemv::new(previous.rows(), previous.columns(), values.into())?;
        let update = write_parameter(
            &self.prepared.buffers.reconstructor,
            &self.coordinates.packed_reconstructor(&next),
        );
        self.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.acquisition.abandon();
        self.reconstructor = Some(next);
        Ok(())
    }

    /// Abandon incomplete acquisition, restore zero-gain startup and retain the last publication.
    pub fn reset(&mut self) {
        self.acquisition.complete();
        self.committed_gain = None;
    }
}

impl CudaPyramidPupils {
    pub(crate) fn group_pupil_indices(&self, frame_extent: usize) -> Option<&[u32]> {
        (matches!(self.acquisition, Acquisition::Image)
            && self.reconstructor.is_none()
            && self.plan.pupil_regions().image_extent() == frame_extent)
            .then_some(&self.coordinates.full)
    }

    pub(crate) fn group_pupil_flux_floor(&self) -> Option<f32> {
        self.plan.minimum_mean_pupil_intensity()
    }

    pub(crate) fn group_pupil_work(
        &self,
        stream: &Arc<Stream>,
    ) -> Result<DeviceBuffer<[u32; 4]>, Error> {
        let work: Vec<_> = self
            .coordinates
            .work
            .iter()
            .map(|&[_, full, selected, packed]| [full, full, selected, packed])
            .collect();
        parameter_buffer(stream, &work)
    }

    pub(crate) fn is_flux_rejection(&self, rank: u32) -> bool {
        matches!(self.acquisition, Acquisition::Image)
            && rank == 2 * self.coordinates.full.len() as u32
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
        execution: &DeviceBuffer<u32>,
        compact: Option<(&DeviceBuffer<f32>, &DeviceBuffer<[u32; 4]>)>,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.ensure_healthy()?;
        if !matches!(self.acquisition, Acquisition::Image) || self.reconstructor.is_some() {
            return Err(Error::Invalid("expected a complete pyramid image"));
        }
        let p = &*self.prepared;
        let output = &p.outputs[phase.slot];
        let [mut normalize, mut complete] = p.buffers.arguments(
            output,
            execution,
            self.coordinates.full.len() as u32,
            &self.plan,
            self.acquisition.mode(),
            slice(&p.buffers.status),
        );
        if let Some((image, work)) = compact {
            normalize.slices[0] = slice(image);
            normalize.slices[1] = slice(work);
            // The compact calibration already produces all samples in
            // declaration order, including the masked pupil coordinates.
            *normalize.slices.last_mut().expect("ordered pupil samples") =
                kernel_slice::<f32>(0, 0);
            complete.slices[0] = slice(image);
            *complete.slices.last_mut().expect("ordered pupil samples") = slice(image);
        }
        let mut step =
            crate::group::Step::new(&p.stream, normalize.slices[0], slice(&output.pixels));
        step.status = Some(slice(&p.buffers.status));
        step.outputs.push(slice(&output.mean));
        step.kernels.push((
            &p.normalize,
            Grid::standard((self.coordinates.launch_lanes as u32).div_ceil(THREADS)),
            normalize,
        ));
        step.kernels
            .push((&p.complete, Grid::standard(1), complete));
        Ok(step)
    }

    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.published.as_mut().map(|(slot, _)| slot)
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.published = Some((slot, 0));
        self.committed_gain = Some(slot as u32);
    }
}
