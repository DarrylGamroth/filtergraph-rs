//! Capture connected, fixed-shape, complete-frame operations on one stream.
//! Capture is cold work. A phase selects the same candidate slot in every
//! double-buffered operation, leaving the previous publication untouched.
mod dependencies;
mod pupil_ingress;
mod readback;

use std::{any::Any, sync::Arc};

use cuda_core::bytemuck::cast_slice;

use crate::{
    CudaBiquadCascade, CudaClosedLoopIntegrator, CudaCommandConditioning,
    CudaDenseVectorReconstructor, CudaHostGraph, CudaMirrorProjection, CudaPdmOffsetGraph,
    CudaPyramidPupils, CudaPyramidReconstructor, CudaVdmShapeOffset, CudaVectorGraph, Error,
    cublas::Blas,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_stream,
        load_kernels, memcpy_htod_async, memset_d8_async, parameter_buffer, pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::operations::THREADS,
    resident_vector::Arguments,
};

use dependencies::CaptureDependencies;
use pupil_ingress::PupilIngress;
use readback::Readback;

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
    Calibration(Box<CudaHostGraph<u16, f32>>),
    Copy(Box<CudaHostGraph<f32, f32>>),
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
    // Each independent GEMV stage needs a private cuBLAS workspace. Linear
    // chains can share one handle because CUDA executes their GEMVs in order.
    handles: Vec<GraphResources<GroupGemv>>,
    by_node: Vec<Option<usize>>,
    parallel: bool,
}

impl GroupGemvs {
    fn new(stream: &Arc<Stream>, nodes: &mut [CudaGroupNode]) -> Result<Self, Error> {
        let mut groups = Self {
            handles: Vec::new(),
            by_node: vec![None; nodes.len()],
            parallel: dependencies::available(nodes),
        };
        for (index, node) in nodes.iter_mut().enumerate() {
            let uses_gemv = match &node.stage {
                CudaGroupStage::Reconstructor(d) => d.group_matrix().is_some(),
                CudaGroupStage::Dense(d) => d.group_matrix().is_some(),
                CudaGroupStage::Projection(d) => d.group_uses_gemv(),
                _ => false,
            };
            if !uses_gemv {
                continue;
            }
            if groups.parallel || groups.handles.is_empty() {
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
            groups.by_node[index] = Some(groups.handles.len() - 1);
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
    pub(crate) outputs: Vec<Slice>,
    pub(crate) status: Option<Slice>,
    gemvs: Vec<Gemv<'a>>,
    pub(crate) kernels: Vec<(&'a Function, u32, Arguments)>,
}

impl<'a> Step<'a> {
    pub(crate) fn new(stream: &'a Stream, input: Slice, output: Slice) -> Self {
        Self {
            stream,
            input,
            second_input: None,
            feedback: None,
            outputs: vec![output],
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

impl CudaGroupStage {
    fn step<'a>(
        &'a self,
        phase: Phase,
        execution: &DeviceBuffer<u32>,
        gemv: Option<&'a GroupGemv>,
        ingress: Option<&PupilIngress>,
    ) -> Result<Step<'a>, Error> {
        match self {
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
                    let blocks = (step.input[1].max(step.outputs[0][1]) as u32).div_ceil(THREADS);
                    step.gemv_before(0, matrix, step.input, step.outputs[0], false);
                    step.kernels.clear();
                    step.kernels.push((
                        &gemv.validate,
                        blocks,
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
                Ok(step)
            }
            Self::Controller(d) => d.group_step(phase),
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

    fn device(&mut self) -> &mut (dyn Any + Send) {
        match self {
            Self::Calibration(d) => d.as_mut(),
            Self::Copy(d) => d.as_mut(),
            Self::Pupils(d) => d.as_mut(),
            Self::Reconstructor(d) => d.as_mut(),
            Self::Controller(d) => d.as_mut(),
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

struct Boundary {
    raw: bool,
    input: PinnedHostBuffer<u8>,
    status: DeviceBuffer<u32>,
    readback: Option<Readback>,
    sizes: Vec<usize>,
    ports: Vec<Vec<Option<usize>>>,
}

impl Boundary {
    fn new(stream: &Arc<Stream>, nodes: &[CudaGroupNode], first: &Step<'_>) -> Result<Self, Error> {
        let raw = matches!(nodes[0].stage, CudaGroupStage::Calibration(_));
        let bytes = first.input[1] as usize
            * if raw {
                size_of::<u16>()
            } else {
                size_of::<f32>()
            };
        Ok(Self {
            raw,
            input: pinned(stream.context(), bytes)?,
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
            let is_copy = matches!(node.stage, CudaGroupStage::Copy(_));
            if step.stream.context().cu_ctx() != self.status.stream().context().cu_ctx()
                || (index != 0 && matches!(node.stage, CudaGroupStage::Calibration(_)))
                || node.inputs.len()
                    != 1 + usize::from(step.feedback.is_some())
                        + usize::from(step.second_input.is_some())
                || node.outputs.is_empty()
            {
                return Err(Error::Invalid("incompatible CUDA group operation"));
            }
            match node.inputs[0] {
                CudaGroupInput::External if index == 0 => {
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
        capture(stream, || {
            // SAFETY: The validated root determines both spans. Each status
            // operand points at one word of this retained allocation.
            unsafe {
                memcpy_htod_async(
                    steps[0].input[0],
                    self.input.as_ptr(),
                    self.input.len(),
                    stream,
                )?;
                memset_d8_async(
                    self.status.cu_deviceptr(),
                    0xff,
                    self.status.len() * size_of::<u32>(),
                    stream,
                )?;
            }
            let mut dependencies = gemvs
                .parallel
                .then(|| CaptureDependencies::new(stream))
                .transpose()?;
            for (index, (node, step)) in nodes.iter().zip(steps).enumerate() {
                if let Some(dependencies) = &dependencies {
                    dependencies.before_node(&node.inputs)?;
                }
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
                let gemv = gemvs.get(index);
                let mut products = step.gemvs.iter().peekable();
                for (index, (kernel, blocks, arguments)) in step.kernels.into_iter().enumerate() {
                    if products
                        .peek()
                        .is_some_and(|product| product.before == index)
                    {
                        gemv.ok_or(Error::Invalid("missing group cuBLAS handle"))?
                            .enqueue(products.next().expect("validated matrix product"))?;
                    }
                    arguments.launch(kernel, blocks, stream)?;
                }
                if products.next().is_some() {
                    return Err(Error::Invalid("group matrix product lacks validation"));
                }
                if let Some(dependencies) = &mut dependencies {
                    dependencies.after_node()?;
                }
            }
            if let Some(dependencies) = &dependencies {
                dependencies.join()?;
            }
            readback.enqueue(stream, &self.status, &sources)
        })
    }
}

struct Prepared {
    graphs: Vec<Graph>,
    _gemvs: GroupGemvs,
    nodes: Vec<CudaGroupNode>,
    _execution: Vec<DeviceBuffer<u32>>,
    boundary: Boundary,
    ingress: Option<PupilIngress>,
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
    pub fn new(device: usize, mut nodes: Vec<CudaGroupNode>) -> Result<Self, Error> {
        if nodes.len() < 2 {
            return Err(Error::Invalid("a group requires at least two operations"));
        }
        let stream = kernel_stream(device)?;
        let gemvs = GroupGemvs::new(&stream, &mut nodes)?;
        let lifecycle = lock_lifecycle();
        let ingress = PupilIngress::prepare(&nodes, &stream)?;
        let mut execution = Vec::new();
        let mut graphs = Vec::new();
        let mut boundary = None;
        for phase in PHASES {
            // The whole-image normalizer consumes a constant ordinal and
            // previous/candidate gain slots for each executable.
            let previous = if phase.initial {
                2
            } else {
                1 - phase.slot as u32
            };
            let control = parameter_buffer(&stream, &[0, previous, phase.slot as u32])?;
            let steps = nodes
                .iter()
                .enumerate()
                .map(|(index, node)| {
                    let ingress = ingress.as_ref().filter(|_| index < 2);
                    node.stage.step(phase, &control, gemvs.get(index), ingress)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if boundary.is_none() {
                boundary = Some(Boundary::new(&stream, &nodes, &steps[0])?);
                stream.synchronize()?;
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
        let group = Self {
            stream,
            prepared: Some(Prepared {
                graphs,
                _gemvs: gemvs,
                nodes,
                _execution: execution,
                boundary: boundary.unwrap(),
                ingress,
            }),
            phase: 0,
            faulted: false,
            fallback: false,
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
        self.process(true, cast_slice(input))
    }

    /// Run an FP32 frame with the same completion and retry contract as raw input.
    pub fn process_f32(&mut self, input: &[f32]) -> Result<bool, Error> {
        self.process(false, cast_slice(input))
    }

    fn process(&mut self, raw: bool, input: &[u8]) -> Result<bool, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        if self.fallback {
            return Ok(false);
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
        } else {
            io.input.copy_from_slice(input);
        }
        // SAFETY: The group exclusively owns all kernels, DMA and state
        // allocations, and synchronizes before inspecting or reusing storage.
        let launch = unsafe { p.graphs[self.phase].launch() };
        if let Err(error) = launch.and_then(|()| self.stream.synchronize()) {
            self.faulted = true;
            return Err(error.into());
        }
        if io
            .readback
            .as_ref()
            .expect("prepared readback")
            .status()
            .iter()
            .any(|&status| status != u32::MAX)
        {
            // A failed candidate cannot replace history. Sequential replay
            // reproduces the exact first error and any earlier publications.
            self.fallback = true;
            return Ok(false);
        }
        let slot = PHASES[self.phase].slot;
        for node in &mut p.nodes {
            match &mut node.stage {
                CudaGroupStage::Pupils(d) => d.accept_group_slot(slot),
                CudaGroupStage::Controller(d) => d.accept_group_slot(slot),
                CudaGroupStage::Biquad(d) => d.accept_group_slot(slot),
                CudaGroupStage::Command(d) => d.replay.accept_command(slot),
                _ => {}
            }
        }
        self.phase = 2 + (1 - slot);
        Ok(true)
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
        if self.faulted || self.fallback || PHASES[self.phase].initial {
            return None;
        }
        let io = &self.prepared.as_ref()?.boundary;
        let slot = (*io.ports.get(node)?.get(port)?)?;
        Some(io.readback.as_ref()?.output(slot))
    }

    /// Restore the initial feedback, normalization, controller and slew state.
    /// Once sequential replay is selected, reset each standalone device instead.
    pub fn reset(&mut self) {
        if self.fallback || self.faulted {
            return;
        }
        // Replay cold history in the same candidate slot selected for the
        // next frame, leaving the previous publication untouched on failure.
        self.phase = PHASES[self.phase].slot;
        for node in &mut self.prepared.as_mut().unwrap().nodes {
            match &mut node.stage {
                CudaGroupStage::Pupils(d) => d.reset(),
                CudaGroupStage::Controller(d) => d.reset(),
                CudaGroupStage::Biquad(d) => d.reset(),
                CudaGroupStage::Command(d) => d.reset(),
                _ => {}
            }
        }
    }

    /// After a numerical rejection, access the original owner with the last
    /// accepted history. Grouped launch stays disabled for its remaining lifetime.
    pub fn standalone(&mut self, node: usize) -> Option<&mut (dyn Any + Send)> {
        if !self.fallback || self.faulted {
            return None;
        }
        Some(self.prepared.as_mut()?.nodes.get_mut(node)?.stage.device())
    }
}
