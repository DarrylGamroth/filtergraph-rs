//! Progressive slope measurements from fixed-height rows or acquisition-order readout.
mod reconstruction;
pub use reconstruction::CudaShackHartmannReconstruction;
use reconstruction::Reconstruction;

use super::{
    PublishedParameter,
    centroid::{ImagePlan, coordinates, region_calibration},
    slice,
};
use crate::{
    Error,
    block_input::{FrameInput, acquisition_indices},
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg, kernel_slice,
        kernel_stream, load_kernels, memcpy_dtoh_async, parameter_buffer, pinned, write_parameter,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::operations::THREADS,
};
use cuda_core::{bytemuck::cast_slice, launch_kernel_on_stream};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorReadoutBlockInfo, DetectorReadoutFrame, RowBlockFrame,
    RowBlockInfo, SampleMetadata, ShackHartmannImagePlan, ShackHartmannMeasurementBlockPlan,
    ShackHartmannMeasurementBlockProcessError, ShackHartmannReadoutMeasurementBlockPlan,
    ShackHartmannReadoutMeasurementBlockProcessError, ShackHartmannWeightedMeasurementBlockPlan,
    ShackHartmannWeightedMeasurementBlockProcessError,
};
use std::{ops::Range, sync::Arc};

enum Change<'a> {
    Origins,
    Coordinates(&'a [f32]),
    ReferenceOrThresholds,
    Active(&'a [bool]),
    Weights(&'a [f32]),
}

enum Plan {
    Rows(ShackHartmannMeasurementBlockPlan<f32>),
    Weighted(ShackHartmannWeightedMeasurementBlockPlan),
    Readout(ShackHartmannReadoutMeasurementBlockPlan<f32>),
}

impl Plan {
    fn image(&self) -> &ShackHartmannImagePlan<f32> {
        match self {
            Self::Rows(p) => p.sensing(),
            Self::Weighted(p) => p.sensing().sensing(),
            Self::Readout(p) => p.sensing(),
        }
    }

    fn row_height(&self) -> Option<usize> {
        match self {
            Self::Rows(p) => Some(p.block_rows()),
            Self::Weighted(p) => Some(p.block_rows()),
            Self::Readout(_) => None,
        }
    }

    fn blocks(&self) -> usize {
        match self {
            Self::Readout(p) => p.readout().blocks(),
            _ => self.image().regions().image_size().0 / self.row_height().unwrap(),
        }
    }

    fn missing_metadata(&self) -> Error {
        match self {
            Self::Rows(_) => {
                ShackHartmannMeasurementBlockProcessError::MissingSampleMetadata.into()
            }
            Self::Weighted(_) => {
                ShackHartmannWeightedMeasurementBlockProcessError::MissingSampleMetadata.into()
            }
            Self::Readout(_) => {
                ShackHartmannReadoutMeasurementBlockProcessError::MissingSampleMetadata.into()
            }
        }
    }

    fn groups(&self) -> Vec<Vec<usize>> {
        if let Self::Readout(p) = self {
            return p.completion_groups().iter().map(|g| g.to_vec()).collect();
        }
        let height = self.row_height().unwrap();
        let regions = self.image().regions();
        let mut groups = vec![Vec::new(); self.blocks()];
        // Row declarations publish only the longest ready scientific-order prefix.
        let mut ordinal = 0;
        for (i, &(row, _)) in regions.origins().iter().enumerate() {
            ordinal = ordinal.max((row + regions.region_size().0 - 1) / height);
            groups[ordinal].push(i);
        }
        groups
    }
}

enum Progress {
    Rows(RowBlockFrame),
    Readout(DetectorReadoutFrame),
}

impl Progress {
    fn abandon(&mut self) {
        match self {
            Self::Rows(s) => s.abandon(),
            Self::Readout(s) => s.abandon(),
        }
    }
    fn reset(&mut self) {
        match self {
            Self::Rows(s) => s.reset(),
            Self::Readout(s) => s.abandon(),
        }
    }
    fn admit(
        &mut self,
        plan: &Plan,
        sample: SampleMetadata,
        whole_frame: bool,
    ) -> Option<(usize, SampleMetadata)> {
        let offset = sample.offset() as usize;
        let (ordinal, discontinuity) = match self {
            Self::Rows(s) => {
                let height = plan.row_height().unwrap();
                s.accept(
                    RowBlockInfo {
                        sequence: sample.sequence(),
                        first_row: offset,
                        terminal: sample.is_terminal(),
                        discontinuity: sample.is_discontinuous(),
                        corrupted: sample.is_corrupted(),
                    },
                    height,
                    plan.image().regions().image_size().0,
                )
                .ok()?;
                let gap = if whole_frame {
                    s.discontinuity()
                } else {
                    sample.is_discontinuous() || offset == 0 && s.discontinuity()
                };
                if sample.is_terminal() {
                    s.complete();
                }
                (offset / height, gap)
            }
            Self::Readout(s) => {
                s.accept(
                    DetectorReadoutBlockInfo {
                        sequence: sample.sequence(),
                        ordinal: offset,
                        terminal: sample.is_terminal(),
                        discontinuity: sample.is_discontinuous(),
                        corrupted: sample.is_corrupted(),
                    },
                    plan.blocks(),
                )
                .ok()?;
                let gap = if whole_frame {
                    s.discontinuity()
                } else {
                    sample.is_discontinuous() || offset == 0 && s.discontinuity()
                };
                if sample.is_terminal() {
                    s.complete();
                }
                (offset, gap)
            }
        };
        Some((ordinal, sample.with_discontinuity(discontinuity)))
    }
}

// Each nonempty group owns a captured launch. The following buffers must
// outlive the launches, including the calibrated parameters of a prior publication.
struct Generation {
    graphs: Vec<Vec<Graph>>,
    packet: Option<MeasurementPacket>,
    _region_order: DeviceBuffer<u32>,
    _origins: DeviceBuffer<u32>,
    _acquisition_indices: DeviceBuffer<u32>,
    coordinates: DeviceBuffer<[f32; 2]>,
    calibration: DeviceBuffer<[f32; 4]>,
    weights: DeviceBuffer<f32>,
    active: DeviceBuffer<u8>,
    ranges: Vec<Range<usize>>,
    plan: Plan,
}

/// Static columns and valid prefix lengths for the public measurement ports.
struct MeasurementPacket {
    columns: DeviceBuffer<u32>,
    counts: DeviceBuffer<u32>,
    host_columns: Vec<u32>,
}

impl MeasurementPacket {
    fn new(stream: &Arc<Stream>, order: Vec<u32>, ranges: &[Range<usize>]) -> Result<Self, Error> {
        let host_columns: Vec<_> = order.into_iter().flat_map(|i| [2 * i, 2 * i + 1]).collect();
        // Every exposed address spans the full port capacity even at count zero.
        let mut padded = host_columns.clone();
        padded.resize(2 * host_columns.len(), 0);
        let counts: Vec<_> = ranges.iter().map(|r| (2 * r.len()) as u32).collect();
        Ok(Self {
            columns: parameter_buffer(stream, &padded)?,
            counts: parameter_buffer(stream, &counts)?,
            host_columns,
        })
    }
}

impl Generation {
    fn new(
        stream: &Arc<Stream>,
        function: &Function,
        frame: &FrameInput,
        output: &DeviceBuffer<f32>,
        plan: Plan,
        mut reconstruction: Option<&mut Reconstruction>,
    ) -> Result<Self, Error> {
        let image = plan.image();
        let regions = image.regions();
        let measurement = image.measurement();
        let (height, width) = regions.region_size();
        let n = regions.len();
        let inverse: Vec<u32> = match &plan {
            Plan::Readout(p) => acquisition_indices(p.readout())
                .into_iter()
                .map(|i| i as u32)
                .collect(),
            _ => vec![],
        };
        // One entry per detector pixel, independent of how many subapertures overlap.
        let acquisition_indices = parameter_buffer(stream, &inverse)?;
        let origins: Vec<_> = regions
            .origins()
            .iter()
            .map(|&(r, c)| (r * regions.row_stride() + c) as u32)
            .collect();
        let origins = parameter_buffer(stream, &origins)?;
        let coords = parameter_buffer(
            stream,
            &coordinates(measurement.x_coordinates(), measurement.y_coordinates()),
        )?;
        let calibration = parameter_buffer(stream, &region_calibration(image))?;
        let weights = match &plan {
            Plan::Weighted(p) => p.sensing().weights_for_upload()?,
            _ => vec![],
        };
        let weights = parameter_buffer(stream, &weights)?;
        let active = parameter_buffer(stream, cast_slice(measurement.active()))?;
        let mut order = Vec::with_capacity(n);
        let mut ranges = Vec::with_capacity(plan.blocks());
        for group in plan.groups() {
            let start = order.len();
            order.extend(group.into_iter().map(|i| i as u32));
            ranges.push(start..order.len());
        }
        let region_order = parameter_buffer(stream, &order)?;
        let packet = if reconstruction.is_some() {
            None
        } else {
            Some(MeasurementPacket::new(stream, order, &ranges)?)
        };

        let mut graphs = Vec::with_capacity(ranges.len());
        for group in &ranges {
            if group.is_empty() {
                graphs.push(Vec::new());
                continue;
            }
            let args = [
                slice(frame.buffer()),
                kernel_slice::<u32>(
                    region_order.cu_deviceptr() + 4 * group.start as u64,
                    group.len() as u64,
                ),
                slice(&origins),
                slice(&acquisition_indices),
                slice(&coords),
                slice(&calibration),
                slice(&weights),
                slice(&active),
                kernel_slice::<[f32; 2]>(output.cu_deviceptr(), group.len() as u64),
            ];
            let geometry = [height as u32, width as u32, regions.row_stride() as u32];
            let mut packet: Vec<_> = args
                .iter()
                .flatten()
                .map(kernel_arg)
                .chain(geometry.iter().map(kernel_arg))
                .collect();
            let mut variants = Vec::new();
            let slots = if reconstruction.is_some() { 2 } else { 1 };
            for slot in 0..slots {
                let graph = capture(stream, || {
                    // SAFETY: The fixed group contains indices into the prepared calibration.
                    // Its writable XY prefix and every input are disjoint. The parent retains
                    // the frame and output, and this generation retains the map and calibration.
                    unsafe {
                        launch_kernel_on_stream(
                            function,
                            ((group.len() as u32).div_ceil(THREADS), 1, 1),
                            (THREADS, 1, 1),
                            0,
                            stream,
                            &mut packet,
                        )?;
                    }
                    if let Some(r) = reconstruction.as_deref_mut() {
                        r.enqueue(stream, output, group, slot)?;
                    }
                    Ok(())
                })?;
                graph.upload()?;
                variants.push(graph);
            }
            graphs.push(variants);
        }
        stream.synchronize()?;
        Ok(Self {
            graphs,
            packet,
            _region_order: region_order,
            _origins: origins,
            _acquisition_indices: acquisition_indices,
            coordinates: coords,
            calibration,
            weights,
            active,
            ranges,
            plan,
        })
    }
}

struct Prepared {
    generations: PublishedParameter<Generation>,
    reconstruction: Option<Reconstruction>,
    input: FrameInput,
    output: DeviceBuffer<f32>,
    staging: PinnedHostBuffer<f32>,
    function: Function,
    stream: Arc<Stream>,
}

/// Progressive Shack–Hartmann slopes and their zero-based reconstructor columns.
/// A producer may write the next block directly to its acquisition-order device
/// address. Complete external access in the prepared primary context before replay
/// or destruction. Only the first published count entries of each output are valid.
pub struct CudaShackHartmannMeasurementBlock {
    gpu: GraphResources<Prepared>,
    progress: Progress,
    block_elements: usize,
    published: Option<(usize, SampleMetadata)>,
    faulted: bool,
}

impl CudaShackHartmannMeasurementBlock {
    /// Prepare ordered compact detector rows.
    pub fn rows(
        device: usize,
        plan: &ShackHartmannMeasurementBlockPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(device, Plan::Rows(plan.clone()))
    }
    /// Prepare weighted subaperture measurements from compact detector rows.
    pub fn weighted_rows(
        device: usize,
        plan: &ShackHartmannWeightedMeasurementBlockPlan,
    ) -> Result<Self, Error> {
        Self::new(device, Plan::Weighted(plan.clone()))
    }
    /// Prepare opposed or tiled acquisition using the plan's detector readout map.
    pub fn readout(
        device: usize,
        plan: &ShackHartmannReadoutMeasurementBlockPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(device, Plan::Readout(plan.clone()))
    }
    fn new(device: usize, plan: Plan) -> Result<Self, Error> {
        Self::prepare(device, plan, None)
    }
    fn prepare(device: usize, plan: Plan, matrix: Option<(usize, &[f32])>) -> Result<Self, Error> {
        let blocks = plan.blocks();
        let image = plan.image();
        let (rows, columns) = image.regions().image_size();
        let block_elements = rows * columns / blocks;
        let capacity = 2 * image.measurement().len();
        let progress = if plan.row_height().is_some() {
            Progress::Rows(Default::default())
        } else {
            Progress::Readout(Default::default())
        };
        let _lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let module = load_kernels(&stream)?;
        let function = module.load_function("shack_hartmann_measurement_block_f32")?;
        let input = FrameInput::new(&stream, block_elements, blocks)?;
        let output = DeviceBuffer::zeroed(&stream, capacity)?;
        let staging = pinned(stream.context(), matrix.map_or(capacity, |(rows, _)| rows))?;
        let mut reconstruction = matrix
            .map(|(rows, packed)| {
                Reconstruction::new(
                    &stream,
                    module.load_function("accumulate_shack_hartmann_f32")?,
                    rows,
                    packed,
                    matches!(plan, Plan::Readout(_)),
                )
            })
            .transpose()?;
        let generation = Generation::new(
            &stream,
            &function,
            &input,
            &output,
            plan,
            reconstruction.as_mut(),
        )?;
        Ok(Self {
            gpu: GraphResources::new(
                stream.clone(),
                Prepared {
                    generations: PublishedParameter::new(generation),
                    reconstruction,
                    input,
                    output,
                    staging,
                    function,
                    stream,
                },
            ),
            progress,
            block_elements,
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
    /// Writable device address for one zero-based acquisition ordinal.
    pub fn block_device_address(&self, ordinal: usize) -> Result<u64, Error> {
        self.healthy()?;
        self.gpu.input.block_device_address(ordinal)
    }
    /// Admit metadata and transfer one host block to its final acquisition slot.
    pub fn process(
        &mut self,
        block: &[f32],
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay(Some(block), sample)
    }
    /// Admit a block already written to the corresponding acquisition slot.
    pub fn process_device(
        &mut self,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay(None, sample)
    }
    fn replay(
        &mut self,
        block: Option<&[f32]>,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.healthy()?;
        let plan = &self.gpu.generations.adopted().plan;
        if let Some(block) = block
            && block.len() != self.block_elements
        {
            return Err(filtergraph_algorithms::ProcessError::InputExtent {
                expected: self.block_elements,
                actual: block.len(),
            }
            .into());
        }
        let Some(sample) = sample else {
            self.progress.abandon();
            return Err(self
                .gpu
                .reconstruction
                .as_ref()
                .map_or_else(|| plan.missing_metadata(), Reconstruction::missing));
        };
        let Some((ordinal, metadata)) =
            self.progress
                .admit(plan, sample, self.gpu.reconstruction.is_some())
        else {
            return Ok(AlgorithmProcessResult::deferred());
        };
        if let Some(values) = block
            && let Err(error) = self.gpu.input.upload(ordinal, values)
        {
            self.faulted = true;
            return Err(error);
        }
        let slot = self
            .gpu
            .reconstruction
            .as_ref()
            .map_or(0, Reconstruction::candidate);
        if let Some(graph) = self.gpu.generations.adopted().graphs[ordinal].get(slot) {
            // SAFETY: Admission proves every required acquisition block has arrived.
            // Prepared keeps the graph and all captured buffers alive through synchronization.
            let launched = unsafe { graph.launch() };
            let done = self.gpu.stream.synchronize();
            self.faulted = launched.is_err() || done.is_err();
            done?;
            launched?;
            if let Some(r) = &self.gpu.reconstruction
                && let Err(error) = r.check()
            {
                self.progress.abandon();
                return Err(error);
            }
        }
        let mut metadata = metadata;
        if let Some(r) = &mut self.gpu.reconstruction {
            if !sample.is_terminal() {
                return Ok(AlgorithmProcessResult::deferred());
            }
            r.published = Some(slot);
            metadata = metadata.with_offset(0);
        }
        self.gpu.generations.publish();
        self.published = Some((ordinal, metadata));
        Ok(AlgorithmProcessResult::complete_with_metadata(metadata))
    }
    /// Clear partial-frame history and retain the last publication.
    pub fn reset(&mut self) {
        self.progress.reset();
    }
    fn publication(&self) -> Result<(&Generation, usize), Error> {
        self.healthy()?;
        let (ordinal, _) = self
            .published
            .ok_or(Error::Invalid("no measurement block has been published"))?;
        Ok((self.gpu.generations.published().unwrap(), ordinal))
    }
    /// The three published addresses in measurements, columns, count port order.
    pub fn output_device_addresses(&self) -> Result<[u64; 3], Error> {
        let (g, i) = self.publication()?;
        let packet = g.packet.as_ref().expect("measurement ports prepared");
        Ok([
            self.gpu.output.cu_deviceptr(),
            packet.columns.cu_deviceptr() + 8 * g.ranges[i].start as u64,
            packet.counts.cu_deviceptr() + 4 * i as u64,
        ])
    }
    /// Metadata of the last published block, including any detected discontinuity.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.published.map(|(_, m)| m)
    }
    /// Copy the published prefix, preserving the unused caller-owned suffix.
    /// Static column indices and count are already available on the host.
    pub fn download(
        &mut self,
        measurements: &mut [f32],
        columns: &mut [u32],
    ) -> Result<usize, Error> {
        let (g, i) = self.publication()?;
        let capacity = self.gpu.output.len();
        if measurements.len() != capacity || columns.len() != capacity {
            return Err(Error::Invalid(
                "measurement block port extent differs from preparation",
            ));
        }
        let range = g.ranges[i].clone();
        let entries = 2 * range.len();
        if entries != 0 {
            let p = &mut *self.gpu;
            // SAFETY: The group writes exactly this prefix. The pinned staging
            // and device buffers remain alive through the stream fence.
            let transfer = unsafe {
                memcpy_dtoh_async(
                    p.staging.as_mut_ptr(),
                    p.output.cu_deviceptr(),
                    entries,
                    &p.stream,
                )
            };
            let done = p.stream.synchronize();
            self.faulted = transfer.is_err() || done.is_err();
            done?;
            transfer?;
            measurements[..entries].copy_from_slice(&p.staging[..entries]);
            columns[..entries].copy_from_slice(
                &p.generations
                    .published()
                    .unwrap()
                    .packet
                    .as_ref()
                    .expect("measurement ports prepared")
                    .host_columns[2 * range.start..2 * range.end],
            );
        }
        Ok(entries)
    }

    fn adopt(&mut self, plan: Plan, change: Change<'_>) -> Result<(), Error> {
        self.healthy()?;
        let p = &mut *self.gpu;
        let generation = &mut p.generations.adopted;
        let updated = match change {
            Change::Origins => {
                // Origins can move a region to another block and change publication order.
                let _lifecycle = lock_lifecycle();
                let next = Generation::new(
                    &p.stream,
                    &p.function,
                    &p.input,
                    &p.output,
                    plan,
                    p.reconstruction.as_mut(),
                );
                self.faulted = matches!(next, Err(Error::Driver(_)));
                p.generations.adopt(next?);
                self.progress.abandon();
                return Ok(());
            }
            Change::Coordinates(values) => {
                write_parameter(&generation.coordinates, cast_slice(values))
            }
            Change::ReferenceOrThresholds => {
                write_parameter(&generation.calibration, &region_calibration(plan.image()))
            }
            Change::Active(values) => write_parameter(&generation.active, cast_slice(values)),
            Change::Weights(values) => write_parameter(&generation.weights, values),
        };
        self.faulted = matches!(updated, Err(Error::Driver(_)));
        updated?;
        generation.plan = plan;
        self.progress.abandon();
        Ok(())
    }
    /// Replace the weighted-row plan's per-subaperture weight bank.
    pub fn replace_weights(&mut self, values: &[f32]) -> Result<(), Error> {
        self.healthy()?;
        let Plan::Weighted(p) = &self.gpu.generations.adopted().plan else {
            return Err(Error::Invalid("measurement plan has no weights"));
        };
        self.adopt(
            Plan::Weighted(p.with_weights(values)?),
            Change::Weights(values),
        )
    }
}

macro_rules! calibration_port {
    ($method:ident,$plan_method:ident,$element:ty,$change:expr,$doc:literal) => {
        impl CudaShackHartmannMeasurementBlock {
            #[doc=$doc]
            pub fn $method(&mut self, values: &[$element]) -> Result<(), Error> {
                self.healthy()?;
                let next = match &self.gpu.generations.adopted().plan {
                    Plan::Rows(p) => Plan::Rows(p.$plan_method(values)?),
                    Plan::Weighted(p) => Plan::Weighted(p.$plan_method(values)?),
                    Plan::Readout(p) => Plan::Readout(p.$plan_method(values)?),
                };
                self.adopt(next, ($change)(values))
            }
        }
    };
}
calibration_port!(
    replace_subaperture_origins,
    with_u32_subaperture_origins,
    u32,
    |_| Change::Origins,
    "Adopt zero-based detector row and column origins."
);
calibration_port!(
    replace_coordinates,
    with_pair_interleaved_coordinates,
    f32,
    Change::Coordinates,
    "Adopt X/Y pixel coordinate pairs."
);
calibration_port!(
    replace_reference_slopes,
    with_reference_slopes,
    f32,
    |_| Change::ReferenceOrThresholds,
    "Adopt the pair-interleaved reference slopes."
);
calibration_port!(
    replace_thresholds,
    with_pair_interleaved_thresholds,
    f32,
    |_| Change::ReferenceOrThresholds,
    "Adopt per-region pixel and flux thresholds."
);
calibration_port!(
    replace_active,
    with_active,
    bool,
    Change::Active,
    "Adopt the active subaperture mask."
);
