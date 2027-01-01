//! Capture connected, fixed-shape, complete-frame operations on one stream.
//! Capture is cold work. A phase selects the same candidate slot in every
//! double-buffered operation, leaving the previous publication untouched.
mod dependencies;
#[forbid(unsafe_code)]
mod dual;
pub use dual::{CentroidExecution, CudaDualStages, DeviceDual};
mod pupil_gemv;
mod pupil_ingress;
mod readback;
#[forbid(unsafe_code)]
mod worker;
pub use worker::{CudaGroupWorker, GroupCompletion};

use std::{any::Any, sync::Arc};

use cuda_core::{DriverError, bytemuck::cast_slice};
use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmProcessResult, ExecutionStrategy, GemvError, IntermediateStorage,
    PyramidPixelError, SampleMetadata,
};

use crate::{
    CudaBiquadCascade, CudaClosedLoopIntegrator, CudaCommandConditioning,
    CudaDenseVectorReconstructor, CudaHostGraph, CudaLeakyIntegrator, CudaMirrorProjection,
    CudaPdmOffsetGraph, CudaProgressiveReadout, CudaPyramidPupils, CudaPyramidReconstructor,
    CudaVdmShapeOffset, CudaVectorGraph, Error,
    cublas::Blas,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_stream,
        load_kernels, memcpy_dtod_async, memcpy_htod_async, memset_d8_async, parameter_buffer,
        pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::operations::THREADS,
    resident_vector::{Arguments, Grid},
};

use dependencies::CaptureDependencies;
use pupil_ingress::PupilIngress;
use readback::Readback;

/// Cold preparation settings. Storage, numerical policy and host registration
/// are independent. No timing or device probing takes place during replay.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaGroupOptions {
    /// Use compact pupil calibration and direct SCC selection when eligible.
    pub strategy: ExecutionStrategy,
    /// Permit borrowing a page-locked source for synchronous replay.
    pub registered_inputs: bool,
}

/// Data sources in group order. Parameter ports are already bound at preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaGroupInput {
    /// The group's single external input, on its first operation.
    External,
    /// An earlier operation's FP32 output in this frame.
    Link { node: usize, port: usize },
    /// A projected correction from the previous successful frame, initially zero.
    Feedback { node: usize, port: usize },
}

/// Prepared operations supported by connected replay. The group starts with
/// construction history and owns these devices exclusively through completion.
pub enum CudaGroupStage {
    /// Private calibrated windows, exposing only interleaved slopes.
    Windows(Box<crate::CudaCalibratedShackHartmannImage>),
    /// Private selection, validity, chop and residual. Requires metadata admission.
    Chopped(Box<crate::CudaSccChoppedResidual>),
    /// Center of gravity of an already selected detector region.
    Centroid(Box<crate::CudaCenterOfGravity>),
    Calibration(Box<CudaHostGraph<u16, f32>>),
    Copy(Box<CudaHostGraph<f32, f32>>),
    Selection(Box<CudaHostGraph<f32, f32>>),
    Leaky(Box<CudaLeakyIntegrator>),
    Pupils(Box<CudaPyramidPupils>),
    Reconstructor(Box<CudaPyramidReconstructor>),
    Controller(Box<CudaClosedLoopIntegrator>),
    Biquad(Box<CudaBiquadCascade>),
    Dense(Box<CudaDenseVectorReconstructor>),
    Vector(Box<CudaVectorGraph>),
    Shape(Box<CudaVdmShapeOffset>),
    Projection(Box<CudaMirrorProjection>),
    Offset(Box<CudaPdmOffsetGraph>),
    Command(Box<CudaCommandConditioning>),
}

/// An operation, its data sources and the ports that need host publication.
/// Internal FP32 links can fan out to multiple readers without a copy.
pub struct CudaGroupNode {
    pub stage: CudaGroupStage,
    pub inputs: Vec<CudaGroupInput>,
    pub outputs: Vec<bool>,
}

#[derive(Clone, Copy)]
pub(crate) struct Phase {
    pub(crate) slot: usize,
    pub(crate) initial: bool,
}

const PHASES: [Phase; 4] = [
    Phase {
        slot: 0,
        initial: true,
    },
    Phase {
        slot: 1,
        initial: true,
    },
    Phase {
        slot: 0,
        initial: false,
    },
    Phase {
        slot: 1,
        initial: false,
    },
];

// CUDA Oxide slice representation. The only rebindings are equal-length
// Float32 input slices and one UInt32 status word per operation.
type Slice = [u64; 2];
type PublicationSpan = (u64, usize);
// For either sum order, a product is at most 2^80. A matrix whose
// byte extent fits UInt32 has fewer than 2^30 columns. This leaves ample
// room for intermediate sums, including rounding.
pub(crate) const GEMV_OPERAND_BOUND: f32 = (1_u64 << 40) as f32;

struct GroupGemv {
    blas: Blas,
    validate: Function,
}

impl GroupGemv {
    fn new(stream: &Arc<Stream>) -> Result<Self, Error> {
        let _lifecycle = lock_lifecycle();
        let validate = load_kernels(stream)?.load_function("validate_group_pupil_gemv_f32")?;
        Ok(Self {
            blas: Blas::new(stream)?,
            validate,
        })
    }

    fn enqueue(&self, gemv: &Gemv<'_>) -> Result<(), Error> {
        let [input, columns] = gemv.input;
        let [output, rows] = gemv.output;
        let matrix = gemv.matrix;
        let columns = i32::try_from(columns).map_err(|_| Error::Invalid("GEMV column count"))?;
        let rows = i32::try_from(rows).map_err(|_| Error::Invalid("GEMV row count"))?;
        if rows == 0
            || columns == 0
            || matrix.len() != rows as usize * columns as usize
            || matrix.stream().context().cu_ctx() != self.blas.stream().context().cu_ctx()
            || input == output
        {
            return Err(Error::Invalid("incompatible grouped GEMV operands"));
        }
        // SAFETY: All ports are disjoint, fixed-length device allocations
        // in this context. Preparation supplies the matrix in the layout selected here.
        // The group retains all allocations and serializes replay until idle.
        // Within capture, dependency-ordered products may share a handle.
        unsafe {
            if gemv.row_major {
                self.blas
                    .gemv(rows, columns, matrix.cu_deviceptr(), input, output)
            } else {
                self.blas
                    .gemv_column_major(rows, columns, matrix.cu_deviceptr(), input, output)
            }
        }
    }
}

struct GroupGemvs {
    // Each handle owns one cuBLAS workspace. Only dependency-ordered stages
    // share scratch because independent capture branches can execute together.
    handles: Vec<GraphResources<GroupGemv>>,
    by_node: Vec<Option<usize>>,
    parallel: bool,
}

impl GroupGemvs {
    fn new(stream: &Arc<Stream>, nodes: &mut [CudaGroupNode]) -> Result<Self, Error> {
        let branched = dependencies::has_branches(nodes);
        let mut groups = Self {
            handles: Vec::new(),
            by_node: vec![None; nodes.len()],
            // Capture dependency replacement with edge data requires CUDA 12.3.
            parallel: (branched || dependencies::has_pixel_reader(nodes))
                && crate::driver::supports_driver_api(12030),
        };
        let inputs: Vec<_> = nodes.iter().map(|node| node.inputs.as_slice()).collect();
        let eligible: Vec<_> = nodes
            .iter()
            .map(|node| match &node.stage {
                CudaGroupStage::Reconstructor(d) => d.group_matrix().is_some(),
                CudaGroupStage::Dense(d) => d.group_matrix().is_some(),
                CudaGroupStage::Projection(d) => d.group_uses_gemv(),
                _ => false,
            })
            .collect();
        let slots =
            dependencies::gemv_workspace_slots(&inputs, &eligible, branched && groups.parallel);
        for (index, (node, slot)) in nodes.iter_mut().zip(slots).enumerate() {
            let Some(slot) = slot else { continue };
            if slot == groups.handles.len() {
                match GroupGemv::new(stream) {
                    Ok(gemv) => groups
                        .handles
                        .push(GraphResources::new(stream.clone(), gemv)),
                    Err(Error::MissingLibrary(_) | Error::IncompatibleRuntime) => break,
                    Err(error) => return Err(error),
                }
            }
            if let CudaGroupStage::Projection(d) = &mut node.stage {
                d.prepare_group_extrapolation()?;
            }
            groups.by_node[index] = Some(slot);
        }
        Ok(groups)
    }

    fn get(&self, node: usize) -> Option<&GroupGemv> {
        let index = self.by_node.get(node).copied().flatten()?;
        self.handles.get(index).map(|handle| &**handle)
    }
}

pub(crate) struct Gemv<'a> {
    before: usize,
    matrix: &'a DeviceBuffer<f32>,
    input: Slice,
    output: Slice,
    row_major: bool,
}

pub(crate) struct Step<'a> {
    stream: &'a Stream,
    input: Slice,
    pub(crate) second_input: Option<Slice>,
    pub(crate) feedback: Option<Slice>,
    pub(crate) validity: Option<Slice>,
    pub(crate) outputs: Vec<Slice>,
    // Auxiliary device publication, with its extent in bytes.
    pub(crate) auxiliary_publication: Option<PublicationSpan>,
    pub(crate) status: Option<Slice>,
    gemvs: Vec<Gemv<'a>>,
    pub(crate) kernels: Vec<(&'a Function, Grid, Arguments)>,
}

impl<'a> Step<'a> {
    pub(crate) fn new(stream: &'a Stream, input: Slice, output: Slice) -> Self {
        Self {
            stream,
            input,
            second_input: None,
            feedback: None,
            validity: None,
            outputs: vec![output],
            auxiliary_publication: None,
            status: None,
            gemvs: Vec::new(),
            kernels: Vec::new(),
        }
    }

    pub(crate) fn gemv_before(
        &mut self,
        before: usize,
        matrix: &'a DeviceBuffer<f32>,
        input: Slice,
        output: Slice,
        row_major: bool,
    ) {
        self.gemvs.push(Gemv {
            before,
            matrix,
            input,
            output,
            row_major,
        });
    }

    fn bind(&mut self, from: Slice, to: Slice) -> Result<(), Error> {
        if from[1] != to[1] || from[1] == 0 {
            return Err(Error::Invalid("group port extent mismatch"));
        }
        let mut used = false;
        for (_, _, args) in &mut self.kernels {
            for operand in &mut args.slices {
                if *operand == from {
                    *operand = to;
                    used = true;
                }
            }
        }
        for gemv in &mut self.gemvs {
            if gemv.output == from {
                gemv.output = to;
                used = true;
            }
            if gemv.input == from {
                gemv.input = to;
                used = true;
            }
        }
        if !used {
            return Err(Error::Invalid("unbound CUDA group operand"));
        }
        Ok(())
    }
}

mod device;
pub use device::DeviceStage;

fn enqueue_step(
    stream: &Arc<Stream>,
    stage: &CudaGroupStage,
    step: &Step<'_>,
    gemv: Option<&GroupGemv>,
    mut dependencies: Option<&mut CaptureDependencies>,
) -> Result<(), Error> {
    let mut products = step.gemvs.iter().peekable();
    let mut enqueue_products = |index| -> Result<(), Error> {
        while products
            .peek()
            .is_some_and(|product| product.before == index)
        {
            gemv.ok_or(Error::Invalid("missing group cuBLAS handle"))?
                .enqueue(products.next().expect("validated matrix product"))?;
        }
        Ok(())
    };
    let kernel_count = step.kernels.len();
    for (index, (kernel, grid, arguments)) in step.kernels.iter().enumerate() {
        enqueue_products(index)?;
        #[cfg(feature = "cutile")]
        if let CudaGroupStage::Dense(dense) = stage {
            dense.enqueue_group_tile(stream, arguments)?;
        }
        arguments.launch_grid(kernel, *grid, stream)?;
        // Whole-image normalization reads only the previous gain.
        // Its second kernel never modifies the normalized pixels.
        if index == 0
            && matches!(stage, CudaGroupStage::Pupils(_))
            && let Some(dependencies) = dependencies.as_deref_mut()
        {
            dependencies.after_pupil_pixels()?;
        }
    }
    // For a GEMV with no trailing validation, its own captured
    // frontier supplies the edges to consumers and readback.
    enqueue_products(kernel_count)?;
    if products.next().is_some() {
        return Err(Error::Invalid("invalid group matrix product order"));
    }
    Ok(())
}

impl CudaGroupStage {
    fn step<'a>(
        &'a self,
        phase: Phase,
        execution: &DeviceBuffer<u32>,
        gemv: Option<&'a GroupGemv>,
        bounded_pupil_input: bool,
        ingress: Option<&PupilIngress>,
        mode: u32,
    ) -> Result<Step<'a>, Error> {
        match self {
            Self::Centroid(d) => d.group_step(phase),
            Self::Windows(d) => d.group_step(phase),
            Self::Chopped(d) => d.group_step(phase, mode),
            Self::Calibration(d) => {
                let mut step = d.group_step(true)?;
                if let Some(ingress) = ingress {
                    let input = &ingress.calibration.input;
                    let output = &ingress.calibration.output;
                    step.input = [input.cu_deviceptr(), input.len() as u64];
                    step.outputs[0] = [output.cu_deviceptr(), output.len() as u64];
                }
                Ok(step)
            }
            Self::Copy(d) => d.group_step(false),
            Self::Selection(d) => d.selection_step(),
            Self::Pupils(d) => d.group_step(
                phase,
                execution,
                ingress.map(|ingress| (&ingress.calibration.output, &ingress.work)),
            ),
            Self::Reconstructor(d) => {
                let mut step = d.group_step(phase)?;
                if let Some(gemv) = gemv
                    && let Some(matrix) = d.group_matrix()
                {
                    step.gemv_before(0, matrix, step.input, step.outputs[0], false);
                    step.kernels.clear();
                    if bounded_pupil_input && pupil_gemv::finite_product(step.input[1]) {
                        step.status = None;
                    } else {
                        let blocks =
                            (step.input[1].max(step.outputs[0][1]) as u32).div_ceil(THREADS);
                        step.kernels.push((
                            &gemv.validate,
                            Grid::standard(blocks),
                            Arguments {
                                slices: vec![
                                    step.input,
                                    step.outputs[0],
                                    step.status.expect("validated GEMV status"),
                                ],
                                scalars: vec![GEMV_OPERAND_BOUND.to_bits()],
                            },
                        ));
                    }
                }
                Ok(step)
            }
            Self::Controller(d) => d.group_step(phase),
            Self::Leaky(d) => d.group_step(phase),
            Self::Biquad(d) => d.group_step(phase),
            Self::Dense(d) => d.group_step(phase, gemv.is_some()),
            Self::Vector(d) => d.group_step(phase),
            Self::Shape(d) => d.group_step(phase),
            Self::Projection(d) if gemv.is_some() => d.group_step_with_gemv(phase),
            Self::Projection(d) => d.group_step(phase),
            Self::Offset(d) => d.replay.command_step(phase),
            Self::Command(d) => d.replay.command_step(phase),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Chopped(d) => d.reset(),
            Self::Pupils(d) => d.reset(),
            Self::Controller(d) => d.reset(),
            Self::Leaky(d) => d.reset(),
            Self::Biquad(d) => d.reset(),
            Self::Command(d) => d.reset(),
            _ => {}
        }
    }

    fn publication_slot(&mut self) -> Option<&mut usize> {
        match self {
            Self::Pupils(d) => d.group_publication_slot(),
            Self::Reconstructor(d) => d.group_publication_slot(),
            Self::Controller(d) => d.group_publication_slot(),
            Self::Leaky(d) => d.group_publication_slot(),
            Self::Biquad(d) => d.group_publication_slot(),
            Self::Dense(d) => d.group_publication_slot(),
            Self::Vector(d) => d.group_publication_slot(),
            Self::Shape(d) => d.group_publication_slot(),
            Self::Projection(d) => d.group_publication_slot(),
            Self::Offset(d) => d.group_publication_slot(),
            Self::Command(d) => d.replay.group_publication_slot(),
            Self::Centroid(_)
            | Self::Windows(_)
            | Self::Chopped(_)
            | Self::Calibration(_)
            | Self::Copy(_)
            | Self::Selection(_) => None,
        }
    }

    fn accept_group_slot(&mut self, slot: usize) {
        match self {
            Self::Pupils(d) => d.accept_group_slot(slot),
            Self::Reconstructor(d) => d.accept_group_slot(slot),
            Self::Controller(d) => d.accept_group_slot(slot),
            Self::Leaky(d) => d.accept_group_slot(slot),
            Self::Biquad(d) => d.accept_group_slot(slot),
            Self::Dense(d) => d.accept_group_slot(slot),
            Self::Vector(d) => d.accept_group_slot(slot),
            Self::Shape(d) => d.accept_group_slot(slot),
            Self::Projection(d) => d.accept_group_slot(slot),
            Self::Offset(d) => d.accept_group_slot(slot),
            Self::Command(d) => d.replay.accept_group_slot(slot),
            Self::Centroid(_)
            | Self::Windows(_)
            | Self::Chopped(_)
            | Self::Calibration(_)
            | Self::Copy(_)
            | Self::Selection(_) => {}
        }
    }

    fn device(&mut self) -> &mut (dyn Any + Send) {
        match self {
            Self::Centroid(d) => d.as_mut(),
            Self::Windows(d) => d.as_mut(),
            Self::Chopped(d) => d.as_mut(),
            Self::Calibration(d) => d.as_mut(),
            Self::Copy(d) | Self::Selection(d) => d.as_mut(),
            Self::Pupils(d) => d.as_mut(),
            Self::Reconstructor(d) => d.as_mut(),
            Self::Controller(d) => d.as_mut(),
            Self::Leaky(d) => d.as_mut(),
            Self::Biquad(d) => d.as_mut(),
            Self::Dense(d) => d.as_mut(),
            Self::Vector(d) => d.as_mut(),
            Self::Shape(d) => d.as_mut(),
            Self::Projection(d) => d.as_mut(),
            Self::Offset(d) => d.as_mut(),
            Self::Command(d) => d.as_mut(),
        }
    }
}

enum FrameInput<'a> {
    Device,
    Staged,
    Registered(&'a [u8]),
}

struct Boundary {
    // Retain cross-stage storage until every captured executable is destroyed.
    dual: Option<dual::Binding>,
    resident: Option<Slice>,
    raw: bool,
    input: PinnedHostBuffer<u8>,
    // A varying host source is uploaded before replay.
    // This address belongs to the first device operation, never to a caller.
    upload: Option<u64>,
    status: DeviceBuffer<u32>,
    readback: Option<Readback>,
    sizes: Vec<usize>,
    ports: Vec<Vec<Option<usize>>>,
}

impl Boundary {
    fn new(stream: &Arc<Stream>, nodes: &[CudaGroupNode], first: &Step<'_>) -> Result<Self, Error> {
        let raw = matches!(
            nodes[0].stage,
            CudaGroupStage::Calibration(_) | CudaGroupStage::Windows(_)
        );
        let bytes = first.input[1] as usize
            * if raw {
                size_of::<u16>()
            } else {
                size_of::<f32>()
            };
        Ok(Self {
            dual: None,
            resident: None,
            raw,
            input: pinned(stream.context(), bytes)?,
            upload: None,
            status: DeviceBuffer::zeroed(stream, nodes.len())?,
            readback: None,
            sizes: Vec::new(),
            ports: nodes
                .iter()
                .map(|node| vec![None; node.outputs.len()])
                .collect(),
        })
    }

    fn wire(
        &mut self,
        nodes: &[CudaGroupNode],
        steps: &mut [Step<'_>],
        phase: Phase,
    ) -> Result<Vec<Slice>, Error> {
        let mut sources = Vec::new();
        for (index, node) in nodes.iter().enumerate() {
            let (prior, current) = steps.split_at_mut(index);
            let step = &mut current[0];
            // An identity selection shares the same immutable port as a copy.
            let is_copy = matches!(
                node.stage,
                CudaGroupStage::Copy(_) | CudaGroupStage::Selection(_)
            ) && step.kernels.is_empty();
            if step.stream.context().cu_ctx() != self.status.stream().context().cu_ctx()
                || (index != 0
                    && matches!(
                        node.stage,
                        CudaGroupStage::Calibration(_)
                            | CudaGroupStage::Windows(_)
                            | CudaGroupStage::Chopped(_)
                    ))
                || (step.validity.is_some() && matches!(node.stage, CudaGroupStage::Controller(_)))
                || node.inputs.len()
                    != 1 + usize::from(step.feedback.is_some())
                        + usize::from(step.second_input.is_some())
                || node.outputs.is_empty()
            {
                return Err(Error::Invalid("incompatible CUDA group operation"));
            }
            match node.inputs[0] {
                CudaGroupInput::External if index == 0 => {
                    if let Some(source) = self.resident {
                        step.bind(step.input, source)?;
                        step.input = source;
                    }
                    if is_copy {
                        step.outputs[0] = step.input;
                    }
                }
                CudaGroupInput::Link { node, port } => {
                    let &source = prior
                        .get(node)
                        .and_then(|s| s.outputs.get(port))
                        .ok_or(Error::Invalid("invalid forward data link"))?;
                    // A copy exports the same immutable value. Host outputs still
                    // receive separate storage, including when the source is tapped.
                    if is_copy && source[1] == step.input[1] {
                        step.outputs[0] = source;
                    } else {
                        step.bind(step.input, source)?;
                        step.input = source;
                        // A successful dense producer proves every coordinate
                        // finite. A binary diagonal contributes at most one
                        // exact nonzero term per row. Retain the GEMV itself
                        // for signed zeros and the producer's rejection status.
                        if port == 0
                            && matches!(nodes[node].stage, CudaGroupStage::Dense(_))
                            && let CudaGroupStage::Dense(mask) = &nodes[index].stage
                            && mask.is_binary_diagonal_gemv()
                        {
                            step.kernels.clear();
                            step.status = None;
                        }
                    }
                }
                _ => return Err(Error::Invalid("expected a single group input")),
            }
            if let Some(feedback) = step.feedback {
                let CudaGroupInput::Feedback {
                    node: producer,
                    port: 0,
                } = node.inputs[1]
                else {
                    return Err(Error::Invalid("expected delayed controller feedback"));
                };
                let producer = nodes
                    .get(producer)
                    .ok_or(Error::Invalid("invalid feedback producer"))?;
                let previous_phase = Phase {
                    slot: 1 - phase.slot,
                    initial: false,
                };
                let previous = match &producer.stage {
                    CudaGroupStage::Projection(d) => d.group_step(previous_phase)?,
                    CudaGroupStage::Vector(d) => d.group_step(previous_phase)?,
                    _ => return Err(Error::Invalid("expected double-buffered feedback")),
                }
                .outputs[0];
                if previous[1] != feedback[1] {
                    return Err(Error::Invalid("controller feedback extent mismatch"));
                }
                if !phase.initial {
                    step.bind(feedback, previous)?;
                }
            }
            if let Some(second_input) = step.second_input {
                let CudaGroupInput::Link { node, port } = node.inputs[1] else {
                    return Err(Error::Invalid("expected a second group link"));
                };
                let &source = prior
                    .get(node)
                    .and_then(|s| s.outputs.get(port))
                    .ok_or(Error::Invalid("invalid second group link"))?;
                step.bind(second_input, source)?;
            }
            if let Some(status) = step.status {
                let word = self.status.cu_deviceptr() + (index * size_of::<u32>()) as u64;
                step.bind(status, [word, 1])?;
            }
            for (port, &visible) in node.outputs.iter().enumerate() {
                if !visible {
                    continue;
                }
                let &source = step
                    .outputs
                    .get(port)
                    .ok_or(Error::Invalid("unsupported group output"))?;
                let slot = sources
                    .iter()
                    .position(|&s| s == source)
                    .unwrap_or_else(|| {
                        sources.push(source);
                        sources.len() - 1
                    });
                if self.readback.is_none() {
                    if self.sizes.len() == slot {
                        self.sizes.push(source[1] as usize);
                    }
                    self.ports[index][port] = Some(slot);
                } else if self.ports[index][port] != Some(slot)
                    || self.sizes.get(slot) != Some(&(source[1] as usize))
                {
                    return Err(Error::Invalid("group output changed across captures"));
                }
            }
        }
        Ok(sources)
    }

    fn capture(
        &mut self,
        stream: &Arc<Stream>,
        nodes: &[CudaGroupNode],
        phase: Phase,
        mut steps: Vec<Step<'_>>,
        gemvs: &GroupGemvs,
        ingress: Option<&PupilIngress>,
    ) -> Result<Graph, Error> {
        let sources = self.wire(nodes, &mut steps, phase)?;
        if self.readback.is_none() {
            self.readback = Some(Readback::new(stream, self.status.len(), &self.sizes)?);
        }
        let readback = self.readback.as_mut().expect("prepared readback");
        readback.prepare(stream, &self.status, &sources)?;
        let mut enqueue = |events: Option<&crate::timing::Events>| {
            let mark = |step, edge| events.map_or(Ok(()), |events| events.mark(stream, step, edge));
            mark(0, 0)?;
            // SAFETY: The validated root determines both spans. Each status
            // operand points at one word of this retained allocation.
            unsafe {
                if self.resident.is_none() && self.upload.is_none() {
                    memcpy_htod_async(
                        steps[0].input[0],
                        self.input.as_ptr(),
                        self.input.len(),
                        stream,
                    )?;
                }
                memset_d8_async(
                    self.status.cu_deviceptr(),
                    0xff,
                    self.status.len() * size_of::<u32>(),
                    stream,
                )?;
            }
            mark(0, 1)?;
            let mut dependencies = gemvs
                .parallel
                .then(|| CaptureDependencies::new(stream))
                .transpose()?;
            for (index, (node, step)) in nodes.iter().zip(&steps).enumerate() {
                if let Some(dependencies) = &dependencies {
                    dependencies.before_node(&node.inputs)?;
                }
                mark(index + 2, 0)?;
                if phase.initial
                    && let Some([address, count]) = step.feedback
                {
                    // SAFETY: This is the controller's private input, disjoint
                    // from all published slots, and still bound for cold start.
                    unsafe {
                        memset_d8_async(address, 0, count as usize * size_of::<f32>(), stream)?
                    };
                }
                if let CudaGroupStage::Calibration(d) = &node.stage {
                    if let Some(ingress) = ingress {
                        ingress.calibration.enqueue(stream)?;
                    } else {
                        d.enqueue_calibration(stream)?;
                    }
                }
                enqueue_step(
                    stream,
                    &node.stage,
                    step,
                    gemvs.get(index),
                    dependencies.as_mut(),
                )?;
                mark(index + 2, 1)?;
                if let Some(dependencies) = &mut dependencies {
                    dependencies.after_node()?;
                }
            }
            if let Some(dependencies) = &dependencies {
                dependencies.join()?;
            }
            mark(1, 0)?;
            readback.enqueue(stream, &self.status, &sources)?;
            mark(1, 1)?;
            Ok(())
        };
        let mut graph = capture(stream, || enqueue(None))?;
        // Each logical node has its own step. Layout 1 denotes an unfused prefix.
        if let Some(events) = crate::timing::Events::prepare_steps(stream.context(), nodes.len(), 1)
        {
            let sampled = capture(stream, || enqueue(Some(&events)))?;
            graph.instrument(sampled, events);
        }
        Ok(graph)
    }
}

struct PairedPublication {
    addresses: [u64; 2],
    bytes: usize,
}

fn paired_publications(
    cold_outputs: [Vec<Vec<PublicationSpan>>; 2],
) -> Result<Vec<Vec<PairedPublication>>, Error> {
    let [first, second] = cold_outputs;
    first
        .into_iter()
        .zip(second)
        .map(|(first, second)| {
            if first.len() != second.len() {
                return Err(Error::Invalid(
                    "publication ports changed across cold captures",
                ));
            }
            let mut pairs = Vec::with_capacity(first.len());
            for ((address, bytes), (other, other_bytes)) in first.into_iter().zip(second) {
                if bytes != other_bytes {
                    return Err(Error::Invalid(
                        "publication extent changed across cold captures",
                    ));
                }
                if bytes != 0 && address != other {
                    pairs.push(PairedPublication {
                        addresses: [address, other],
                        bytes,
                    });
                }
            }
            Ok(pairs)
        })
        .collect()
}

struct Prepared {
    graphs: Vec<Graph>,
    _gemvs: GroupGemvs,
    nodes: Vec<CudaGroupNode>,
    paired_publications: Vec<Vec<PairedPublication>>,
    _execution: Vec<DeviceBuffer<u32>>,
    boundary: Boundary,
    ingress: Option<PupilIngress>,
    // Drop the executable graphs before their bound reconstruction storage.
    readout: Option<Box<CudaProgressiveReadout>>,
}

impl Prepared {
    fn preserve_cold_publications(
        &mut self,
        stream: &Stream,
        slot: usize,
    ) -> Result<(), DriverError> {
        for (index, member) in self.nodes.iter_mut().enumerate() {
            if member.stage.publication_slot().copied() != Some(slot) {
                continue;
            }
            for publication in &self.paired_publications[index] {
                let source = publication.addresses[slot];
                let destination = publication.addresses[1 - slot];
                // SAFETY: Both ports were bound to distinct candidate buffers
                // of this operation in the same context. All member replays
                // have finished. The captured kernel overwrites address only
                // after this copy on the group stream.
                unsafe {
                    memcpy_dtod_async(destination, source, publication.bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    fn relocate_publications(&mut self, slot: usize) {
        for node in &mut self.nodes {
            if let Some(published) = node.stage.publication_slot()
                && *published == slot
            {
                *published = 1 - slot;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Publication {
    Sequential,
    Members,
    Whole,
}

/// A CUDA Graph for connected complete-frame operations on one device.
///
/// Capture prepares cold and alternating history slots. Each replay submits
/// one executable and waits once before allowing host publication.
pub struct CudaExecutionGroup {
    stream: Arc<Stream>,
    prepared: Option<Prepared>,
    phase: usize,
    faulted: bool,
    fallback: bool,
    rejection: Option<usize>,
    standalone_exposed: bool,
    reset_members: Vec<bool>,
    n_reset_members: usize,
    reentry: bool,
    chopped_staged: bool,
}

impl Drop for CudaExecutionGroup {
    fn drop(&mut self) {
        // Members have independent resource guards for their original streams.
        // Do not drop them while holding the lifecycle lock they also acquire.
        let result = {
            let _lock = lock_lifecycle();
            self.stream.synchronize()
        };
        if result.is_err() {
            std::mem::forget(self.prepared.take());
        }
    }
}

impl CudaExecutionGroup {
    /// Prepare a connected sequence from fresh operations on a single device.
    /// Only the first stage may read an external data input. Projected feedback
    /// edges are delayed by one accepted frame.
    pub fn new(device: usize, nodes: Vec<CudaGroupNode>) -> Result<Self, Error> {
        Self::with_options(device, nodes, CudaGroupOptions::default())
    }

    /// Allow synchronous calls to borrow a contiguous page-locked input
    /// through completion. Ordinary memory, packed ingress, split staging
    /// and worker submissions continue to use private storage.
    pub fn with_registered_inputs(device: usize, nodes: Vec<CudaGroupNode>) -> Result<Self, Error> {
        Self::with_options(
            device,
            nodes,
            CudaGroupOptions {
                registered_inputs: true,
                ..Default::default()
            },
        )
    }

    /// Prepare the same graph with an explicit policy for private detector data.
    pub fn with_options(
        device: usize,
        nodes: Vec<CudaGroupNode>,
        options: CudaGroupOptions,
    ) -> Result<Self, Error> {
        Self::prepare(device, nodes, None, false, None, options)
    }

    /// Effective calibration or SCC selection storage at the detector input.
    /// Other graph roots have no such choice.
    pub fn detector_storage(&self) -> Option<IntermediateStorage> {
        let prepared = self.prepared.as_ref()?;
        match &prepared.nodes.first()?.stage {
            CudaGroupStage::Calibration(_) if prepared.ingress.is_some() => {
                Some(IntermediateStorage::Compact)
            }
            CudaGroupStage::Calibration(_) => Some(IntermediateStorage::Materialized),
            CudaGroupStage::Chopped(sensor) => Some(sensor.group_storage()),
            _ => None,
        }
    }

    /// Bind a progressive reconstruction directly to a controller. Only a
    /// complete, valid acquisition runs the suffix and advances its delay.
    /// The caller must reset the group after a fatal controller error.
    pub fn new_progressive(
        device: usize,
        nodes: Vec<CudaGroupNode>,
        readout: Box<CudaProgressiveReadout>,
        visible: bool,
    ) -> Result<Self, Error> {
        if !matches!(
            nodes.first().map(|n| &n.stage),
            Some(CudaGroupStage::Controller(_))
        ) {
            return Err(Error::Invalid("expected a controller after the readout"));
        }
        Self::prepare(
            device,
            nodes,
            Some(readout),
            visible,
            None,
            CudaGroupOptions::default(),
        )
    }

    fn prepare(
        device: usize,
        mut nodes: Vec<CudaGroupNode>,
        mut readout: Option<Box<CudaProgressiveReadout>>,
        visible: bool,
        dual: Option<dual::Binding>,
        options: CudaGroupOptions,
    ) -> Result<Self, Error> {
        let CudaGroupOptions {
            strategy,
            registered_inputs,
        } = options;
        if nodes.len() < 2 {
            return Err(Error::Invalid("a group requires at least two operations"));
        }
        let modes = if matches!(nodes[0].stage, CudaGroupStage::Chopped(_)) {
            3
        } else {
            1
        };
        if matches!(
            nodes[0].stage,
            CudaGroupStage::Chopped(_) | CudaGroupStage::Windows(_)
        ) && (readout.is_some()
            || nodes[0].inputs != [CudaGroupInput::External]
            || nodes[0].outputs.len() != 1)
        {
            return Err(Error::Invalid("detector must be the group root"));
        }
        let stream = kernel_stream(device)?;
        let resident = readout
            .as_mut()
            .map(|r| r.bind_group(&stream, visible))
            .transpose()?;
        if let CudaGroupStage::Chopped(sensor) = &mut nodes[0].stage {
            sensor.prepare_group_storage(device, &stream, strategy)?;
        }
        let gemvs = GroupGemvs::new(&stream, &mut nodes)?;
        let lifecycle = lock_lifecycle();
        let ingress = match strategy {
            ExecutionStrategy::Auto => PupilIngress::prepare(&nodes, &stream)?,
            ExecutionStrategy::Materialized => None,
        };
        let bounded_pupil_output = pupil_gemv::bounded_pupil_output(&nodes);
        let mut execution = Vec::new();
        let mut graphs = Vec::new();
        let mut boundary = None;
        let mut cold_outputs = [Vec::new(), Vec::new()];
        // The chop role follows physical exposure metadata, independently of
        // the controller's accepted slot. Select an executable, never recapture.
        for (mode, phase) in (0..modes).flat_map(|mode| PHASES.map(|phase| (mode, phase))) {
            // The whole-image normalizer consumes a constant ordinal and
            // previous/candidate gain slots for each executable.
            let previous = if phase.initial {
                2
            } else {
                1 - phase.slot as u32
            };
            let control = parameter_buffer(&stream, &[0, previous, phase.slot as u32])?;
            let mut steps = nodes
                .iter()
                .enumerate()
                .map(|(index, node)| {
                    let ingress = ingress.as_ref().filter(|_| index < 2);
                    let bounded_pupil_input =
                        bounded_pupil_output.is_some_and(|source| node.inputs == [source]);
                    node.stage.step(
                        phase,
                        &control,
                        gemvs.get(index),
                        bounded_pupil_input,
                        ingress,
                        mode,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(binding) = &dual {
                binding.connect(&mut steps, mode)?;
            }
            if phase.initial {
                cold_outputs[phase.slot] = steps
                    .iter()
                    .map(|step| {
                        step.outputs
                            .iter()
                            .map(|&[address, count]| (address, count as usize * size_of::<f32>()))
                            .chain(step.auxiliary_publication)
                            .collect()
                    })
                    .collect();
            }
            if boundary.is_none() {
                let mut io = Boundary::new(&stream, &nodes, &steps[0])?;
                io.dual = dual.clone();
                io.resident = dual.as_ref().and_then(dual::Binding::resident).or(resident);
                if registered_inputs && ingress.is_none() && io.resident.is_none() {
                    io.upload = Some(steps[0].input[0]);
                }
                boundary = Some(io);
                stream.synchronize()?;
            }
            if boundary
                .as_ref()
                .unwrap()
                .upload
                .is_some_and(|dst| dst != steps[0].input[0])
            {
                return Err(Error::Invalid("group input varies between replay phases"));
            }
            let graph = boundary.as_mut().unwrap().capture(
                &stream,
                &nodes,
                phase,
                steps,
                &gemvs,
                ingress.as_ref(),
            )?;
            graphs.push(graph);
            execution.push(control);
        }
        drop(lifecycle);
        let reset_members = vec![false; nodes.len()];
        let group = Self {
            stream,
            prepared: Some(Prepared {
                graphs,
                _gemvs: gemvs,
                nodes,
                paired_publications: paired_publications(cold_outputs)?,
                _execution: execution,
                boundary: boundary.unwrap(),
                ingress,
                readout,
            }),
            phase: 0,
            faulted: false,
            fallback: false,
            rejection: None,
            standalone_exposed: false,
            reset_members,
            n_reset_members: 0,
            reentry: false,
            chopped_staged: false,
        };
        for graph in &group.prepared.as_ref().unwrap().graphs {
            graph.upload()?;
        }
        group.stream.synchronize()?;
        Ok(group)
    }

    /// Run one raw detector frame. False requests a sequential retry with
    /// the retained devices, starting at the first operation of this frame.
    pub fn process_u16(&mut self, input: &[u16]) -> Result<bool, Error> {
        self.process(true, cast_slice(input), Publication::Sequential)
    }

    /// Run an FP32 frame with the same completion and retry contract as raw input.
    pub fn process_f32(&mut self, input: &[f32]) -> Result<bool, Error> {
        self.process(false, cast_slice(input), Publication::Sequential)
    }

    /// Withdraw an invalid sample without advancing history. Member callbacks
    /// report the rejection at the operation that detected it.
    #[doc(hidden)]
    pub fn process_publication(&mut self, input: AlgorithmInput<'_>) -> Result<bool, Error> {
        self.publish(input, Publication::Whole)
    }

    /// Member callbacks must preserve any visible prefix on rejection.
    #[doc(hidden)]
    pub fn process_members(&mut self, input: AlgorithmInput<'_>) -> Result<bool, Error> {
        self.publish(input, Publication::Members)
    }

    fn publish(
        &mut self,
        input: AlgorithmInput<'_>,
        publication: Publication,
    ) -> Result<bool, Error> {
        match input {
            AlgorithmInput::U16(values) => self.process(true, cast_slice(values), publication),
            AlgorithmInput::F32(values) => self.process(false, cast_slice(values), publication),
            _ => Err(Error::Invalid("unsupported group publication input")),
        }
    }

    fn process(
        &mut self,
        raw: bool,
        input: &[u8],
        publication: Publication,
    ) -> Result<bool, Error> {
        if self.chopped() {
            return Err(Error::Invalid("chop requires exposure metadata"));
        }
        let Some(source) = self.prepare_input(raw, input, true)? else {
            return Ok(false);
        };
        self.launch_mode(0, source)?;
        self.complete_staged(publication)
    }

    pub(super) fn chopped(&self) -> bool {
        matches!(
            self.prepared.as_ref().unwrap().nodes[0].stage,
            CudaGroupStage::Chopped(_)
        )
    }

    /// Process the private calibrated windows for member callbacks. On a
    /// suffix rejection only the stateless measurement needs to be repeated.
    #[doc(hidden)]
    pub fn measure_windows(&mut self, raw: &[u16]) -> Result<(), Error> {
        if !matches!(
            self.prepared.as_ref().unwrap().nodes[0].stage,
            CudaGroupStage::Windows(_)
        ) {
            return Err(Error::Invalid("expected calibrated windows"));
        }
        if !self.process_members(AlgorithmInput::U16(raw))? {
            let CudaGroupStage::Windows(sensor) =
                &mut self.prepared.as_mut().unwrap().nodes[0].stage
            else {
                unreachable!()
            };
            sensor.upload_input(raw)?;
            sensor.process()?;
        }
        Ok(())
    }

    /// Recover only the private measurement on the sequential path. The
    /// remaining original members perform their normal publication checks.
    #[doc(hidden)]
    pub fn download_detector(&mut self, values: &mut [f32]) -> Result<(), Error> {
        if !self.uses_standalone() || self.rejection.is_some() {
            return Err(Error::Invalid("missing standalone detector result"));
        }
        match &mut self.prepared.as_mut().unwrap().nodes[0].stage {
            CudaGroupStage::Windows(d) => d.download_slopes(values),
            CudaGroupStage::Chopped(d) => d.download_output(values),
            _ => Err(Error::Invalid("expected a captured detector")),
        }
    }

    /// Stage a detector frame without admitting it. The chop callback owns
    /// metadata validation. A missing callback may be replaced by a newer frame.
    pub fn stage_chopped(&mut self, image: &[f32]) -> Result<(), Error> {
        self.prepare_chopped(image, false).map(|_| ())
    }

    /// Process an exposure in a single borrow, including admission and completion.
    pub fn process_chopped(
        &mut self,
        image: &[f32],
        sample: Option<SampleMetadata>,
    ) -> Result<bool, Error> {
        let source = self.prepare_chopped(image, true)?;
        self.finish_chopped(sample, source)
    }

    fn prepare_chopped<'a>(
        &mut self,
        image: &'a [f32],
        borrow: bool,
    ) -> Result<FrameInput<'a>, Error> {
        self.chopped_staged = false;
        if !self.chopped() {
            return Err(Error::Invalid("expected captured chop input"));
        }
        self.rejection = Some(0);
        let source = if let Some(source) = self.prepare_input(false, cast_slice(image), borrow)? {
            source
        } else {
            let CudaGroupStage::Chopped(sensor) =
                &mut self.prepared.as_mut().unwrap().nodes[0].stage
            else {
                unreachable!()
            };
            sensor.upload_input(image)?;
            FrameInput::Staged
        };
        self.chopped_staged = true;
        Ok(source)
    }

    /// Admit the staged exposure exactly once, then run the selected graph.
    /// Rejected pairs still supply history, but never advance control state.
    /// Return false when the detector succeeded but the original suffix
    /// callbacks must run using [Self::download_detector].
    pub fn commit_chopped(&mut self, sample: Option<SampleMetadata>) -> Result<bool, Error> {
        self.finish_chopped(sample, FrameInput::Staged)
    }

    fn finish_chopped(
        &mut self,
        sample: Option<SampleMetadata>,
        source: FrameInput<'_>,
    ) -> Result<bool, Error> {
        self.rejection = Some(0);
        if !std::mem::take(&mut self.chopped_staged) || self.faulted {
            return Err(Error::Invalid("no staged exposure"));
        }
        let CudaGroupStage::Chopped(sensor) = &mut self.prepared.as_mut().unwrap().nodes[0].stage
        else {
            return Err(Error::Invalid("missing chopped sensor"));
        };
        if self.fallback {
            sensor.process(sample)?;
            self.rejection = None;
            return Ok(false);
        }
        let mode = sensor.admit(sample)?;
        self.launch_mode(mode, source)?;
        let captured = self.complete_staged(Publication::Members)?;
        if !captured {
            // Optical history was already advanced. Expose precisely this
            // candidate to the suffix without admitting the same sample twice.
            let CudaGroupStage::Chopped(sensor) =
                &mut self.prepared.as_mut().unwrap().nodes[0].stage
            else {
                unreachable!()
            };
            sensor.accept_detector_slot(PHASES[self.phase].slot, sample);
            self.rejection = None;
        }
        Ok(captured)
    }

    /// Discard pending blocks without changing the accepted gain or delay.
    pub fn abandon_sample(&mut self) {
        if let Some(readout) = self.prepared.as_mut().and_then(|p| p.readout.as_mut()) {
            readout.abandon_sample();
        }
    }

    /// Whether this group consumes a resident progressive reconstruction.
    pub fn is_progressive(&self) -> bool {
        self.prepared.as_ref().is_some_and(|p| p.readout.is_some())
    }

    /// Submit a calibrated packet. The output slice is written only if the
    /// reconstruction was requested at preparation. Optional pupil taps are
    /// available only for a pyramid readout.
    pub fn process_progressive(
        &mut self,
        input: &[f32],
        sample: Option<SampleMetadata>,
        output: &mut [f32],
        pupils: Option<(&mut [f32], &mut [f32])>,
    ) -> Result<AlgorithmProcessResult, Error> {
        if self.faulted || self.fallback {
            return Err(Error::Invalid("progressive group requires reset"));
        }
        let readout = self
            .prepared
            .as_mut()
            .unwrap()
            .readout
            .as_mut()
            .ok_or(Error::Invalid("expected a progressive group"))?;
        let result = readout.process_block(input, sample, output, pupils)?;
        if result.is_complete() {
            self.execute_staged()?;
            // A private delay cannot be replayed from a stale host buffer.
            // Admission excludes recoverable errors in the controller suffix.
            if !self.complete_staged(Publication::Sequential)? {
                return Err(Error::Invalid("progressive controller failed"));
            }
        }
        Ok(result)
    }

    fn stage(&mut self, raw: bool, input: &[u8]) -> Result<bool, Error> {
        Ok(self.prepare_input(raw, input, false)?.is_some())
    }

    fn prepare_input<'a>(
        &mut self,
        raw: bool,
        input: &'a [u8],
        borrow: bool,
    ) -> Result<Option<FrameInput<'a>>, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        if self.is_progressive() {
            return Err(Error::Invalid("expected a progressive packet"));
        }
        if self.fallback {
            self.forget_member_resets();
            return Ok(None);
        }
        let p = self.prepared.as_mut().unwrap();
        let io = &mut p.boundary;
        let expected = p
            .ingress
            .as_ref()
            .map_or(io.input.len(), PupilIngress::frame_bytes);
        if raw != io.raw || input.len() != expected {
            return Err(Error::Invalid("group input type or extent mismatch"));
        }
        if let Some(ingress) = &p.ingress {
            ingress.pack(input, &mut io.input);
        } else if borrow && io.upload.is_some() && crate::driver::pinned_input(&self.stream, input)?
        {
            return Ok(Some(FrameInput::Registered(input)));
        } else {
            io.input.copy_from_slice(input);
        }
        Ok(Some(FrameInput::Staged))
    }

    fn execute_staged(&mut self) -> Result<(), Error> {
        self.launch_mode(0, FrameInput::Staged)
    }

    fn launch_mode(&mut self, mode: usize, source: FrameInput<'_>) -> Result<(), Error> {
        let p = self.prepared.as_mut().unwrap();
        let slot = PHASES[self.phase].slot;
        let reentry = self.reentry;
        let submission = if reentry {
            p.preserve_cold_publications(&self.stream, slot)
        } else {
            Ok(())
        };
        let submission = submission.and_then(|()| {
            if let Some(dst) = p.boundary.upload {
                // SAFETY: Both sources cover the checked device extent and
                // the group owns the destination. A foreign loan ends at
                // the synchronous copy even if the graph fails to drain.
                match source {
                    FrameInput::Device => {}
                    FrameInput::Registered(bytes) => unsafe {
                        crate::driver::upload_registered(dst, bytes, &self.stream)?;
                    },
                    FrameInput::Staged => {
                        let bytes = &p.boundary.input;
                        unsafe {
                            memcpy_htod_async(dst, bytes.as_ptr(), bytes.len(), &self.stream)?
                        };
                    }
                }
            }
            Ok(())
        });
        // SAFETY: The group exclusively owns all kernels, DMA and state
        // allocations, and synchronizes before inspecting or reusing storage.
        let submission = submission
            .and_then(|()| unsafe { p.graphs[mode * PHASES.len() + self.phase].launch() });
        let completion = self.stream.synchronize();
        crate::timing::synchronized();
        if let Err(error) = completion.and(submission) {
            self.faulted = true;
            return Err(error.into());
        }
        if reentry {
            p.relocate_publications(slot);
            self.reentry = false;
        }
        Ok(())
    }

    fn complete_staged(&mut self, publication: Publication) -> Result<bool, Error> {
        let p = self.prepared.as_mut().unwrap();
        let slot = PHASES[self.phase].slot;
        if let Some((index, &rank)) = p
            .boundary
            .readback
            .as_ref()
            .expect("prepared readback")
            .status()
            .iter()
            .enumerate()
            .find(|&(index, &status)| {
                status != u32::MAX
                    && !matches!(&p.nodes[index].stage,
                CudaGroupStage::Controller(controller) if controller.holds(status))
            })
        {
            if index == 0 && matches!(p.nodes[0].stage, CudaGroupStage::Chopped(_)) {
                self.rejection = Some(index);
                use filtergraph_algorithms::SccPixelResidualError;
                return Err(match rank {
                    0 => SccPixelResidualError::IncompletePair,
                    1 => SccPixelResidualError::InsufficientValidPixels,
                    _ => return Err(Error::Invalid("invalid chopped status")),
                }
                .into());
            }
            // Calibration has no history. With no other prefix, discarding
            // the candidate slot is equivalent to stopping at the pupil.
            // Keep the same phase so the next replay reads the accepted slot.
            if publication != Publication::Sequential
                && let CudaGroupStage::Pupils(pupil) = &p.nodes[index].stage
                && pupil.is_flux_rejection(rank)
                && (index == 0
                    || (index == 1 && matches!(p.nodes[0].stage, CudaGroupStage::Calibration(_))))
            {
                self.rejection = Some(index);
                return Err(PyramidPixelError::InsufficientFlux.into());
            }
            // A bad request has no state to commit. In member mode only
            // reject directly at ingress, where no prefix needs replay.
            if publication != Publication::Sequential
                && (index == 0 || publication == Publication::Whole)
                && let CudaGroupStage::Shape(shape) = &p.nodes[index].stage
                && let Some(error) = shape.request_rejection(rank)
            {
                self.rejection = Some(index);
                return Err(error);
            }
            // Only nonfinite input is recoverable. Finite input overflowing
            // the projection still requires the ordinary error path. Whole
            // publication discards every candidate together. Member callbacks
            // can skip replay only for a private, stateless prefix.
            if publication != Publication::Sequential
                && matches!(
                    p.nodes[index].stage,
                    CudaGroupStage::Dense(_) | CudaGroupStage::Reconstructor(_)
                )
                && rank == 1
                && (publication == Publication::Whole
                    || p.nodes[..index].iter().all(|node| {
                        matches!(
                            node.stage,
                            CudaGroupStage::Selection(_)
                                | CudaGroupStage::Copy(_)
                                | CudaGroupStage::Calibration(_)
                        ) && !node.outputs.contains(&true)
                    }))
            {
                self.rejection = Some(index);
                return Err(GemvError::NonFiniteInput.into());
            }
            // A failed candidate cannot replace history. Sequential replay
            // reproduces the exact first error and any earlier publications.
            self.fallback = true;
            return Ok(false);
        }
        for node in &mut p.nodes {
            node.stage.accept_group_slot(slot);
        }
        self.phase = 2 + (1 - slot);
        self.rejection = None;
        Ok(true)
    }

    /// Index of the member that must report the withdrawn sample.
    #[doc(hidden)]
    pub fn rejected_member(&self) -> Option<usize> {
        self.rejection.filter(|_| !self.fallback && !self.faulted)
    }

    #[doc(hidden)]
    pub fn pupil_rejected(&self) -> bool {
        self.rejected_member().is_some_and(|index| {
            matches!(
                self.prepared.as_ref().unwrap().nodes[index].stage,
                CudaGroupStage::Pupils(_)
            )
        })
    }

    /// Whether this group can no longer execute after a terminal device fault.
    pub fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// Stop all group members after a terminal fault observed by the caller.
    pub fn fault(&mut self) {
        self.faulted = true;
    }

    /// Return the fixed element count of a prepared host-visible FP32 output.
    pub fn output_len(&self, node: usize, port: usize) -> Option<usize> {
        let io = &self.prepared.as_ref()?.boundary;
        let slot = (*io.ports.get(node)?.get(port)?)?;
        io.sizes.get(slot).copied()
    }

    /// Return a requested FP32 boundary value only after successful publication.
    pub fn output(&self, node: usize, port: usize) -> Option<&[f32]> {
        if self.faulted || self.fallback || self.rejection.is_some() || PHASES[self.phase].initial {
            return None;
        }
        let io = &self.prepared.as_ref()?.boundary;
        let slot = (*io.ports.get(node)?.get(port)?)?;
        Some(io.readback.as_ref()?.output(slot))
    }

    /// Restore the group's initial state, including zero delayed feedback.
    /// A previously rejected group can resume captured execution at the next
    /// frame when its original devices have been used only for replay.
    pub fn reset(&mut self) {
        if self.faulted || self.standalone_exposed {
            return;
        }
        if let Some(readout) = &mut self.prepared.as_mut().unwrap().readout
            && readout.reset().is_err()
        {
            self.faulted = true;
            return;
        }
        for node in &mut self.prepared.as_mut().unwrap().nodes {
            node.stage.reset();
        }
        self.reset_phase();
    }

    /// Reset a member through the host callback. During sequential fallback
    /// all members must reset without intervening processing before reentry.
    /// The host must also clear retained feedback before processing resumes.
    #[doc(hidden)]
    pub fn reset_member(&mut self, node: usize) {
        if self.faulted || node >= self.reset_members.len() {
            return;
        }
        if !self.fallback {
            if node == 0 {
                self.reset();
            }
            return;
        }
        self.prepared.as_mut().unwrap().nodes[node].stage.reset();
        if !self.standalone_exposed && !self.reset_members[node] {
            self.reset_members[node] = true;
            self.n_reset_members += 1;
            if self.n_reset_members == self.reset_members.len() {
                self.reset_phase();
            }
        }
    }

    fn reset_phase(&mut self) {
        self.chopped_staged = false;
        // Use the cold graph for the next candidate slot. If the ordinary
        // callbacks advanced only some stages, the first replay preserves
        // any last publication that currently occupies that slot.
        self.phase = PHASES[self.phase].slot;
        self.reentry |= self.fallback;
        self.fallback = false;
        self.rejection = None;
        self.forget_member_resets();
    }

    fn forget_member_resets(&mut self) {
        if self.n_reset_members != 0 {
            self.reset_members.fill(false);
            self.n_reset_members = 0;
        }
    }

    /// Whether a numerical rejection has selected ordinary member callbacks.
    #[doc(hidden)]
    pub fn uses_standalone(&self) -> bool {
        self.fallback && !self.faulted
    }

    /// After numerical rejection, use the original owner until reentry.
    ///
    /// # Safety
    /// Use this borrow only to upload frame data, replay and read an output.
    /// Do not replace a plan, rebind an operand, or change any resource retained
    /// by capture. Complete all device work before releasing the borrow.
    #[doc(hidden)]
    pub unsafe fn standalone_for_replay(&mut self, node: usize) -> Option<&mut (dyn Any + Send)> {
        self.borrow_standalone(node)
    }

    /// After numerical rejection, access the original owner with the last
    /// accepted history. This unrestricted borrow permanently selects
    /// sequential replay because captured resources can be changed.
    pub fn standalone(&mut self, node: usize) -> Option<&mut (dyn Any + Send)> {
        if self.uses_standalone() && node < self.reset_members.len() {
            self.standalone_exposed = true;
        }
        self.borrow_standalone(node)
    }

    fn borrow_standalone(&mut self, node: usize) -> Option<&mut (dyn Any + Send)> {
        if !self.uses_standalone() {
            return None;
        }
        self.forget_member_resets();
        Some(self.prepared.as_mut()?.nodes.get_mut(node)?.stage.device())
    }
}

/// Record two branches from the same input frontier. Both must have
/// disjoint writes and private library scratch until the join.
pub(crate) fn capture_independent(
    stream: &Stream,
    first: impl FnOnce() -> Result<(), Error>,
    second: impl FnOnce() -> Result<(), Error>,
) -> Result<(), Error> {
    let mut deps = CaptureDependencies::new(stream)?;
    first()?;
    deps.after_node()?;
    deps.before_node(&[])?;
    second()?;
    deps.after_node()?;
    deps.join()
}
