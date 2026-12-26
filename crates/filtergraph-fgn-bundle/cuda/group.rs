//! Cold admission of optional local CUDA groups. The host owns metadata and
//! chunk publication. A whole-group callback and the ordinary member
//! callbacks share the device state.
use std::ffi::c_void;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crossbeam_utils::atomic::AtomicCell;
use filtergraph_algorithms::*;
use filtergraph_cuda::*;
use filtergraph_fgn::{AlgorithmInstance, FgnDeclarationProperties, PluginInstance, abi};

use super::adapter::{Cuda, Execution, Failure, Plan, Workspace};
use super::context::{self, Device};

type Shared = Arc<AtomicCell<Option<Box<Device<CudaExecutionGroup>>>>>;

pub(super) struct Member {
    shared: Shared,
    index: Option<usize>,
    outputs: Vec<Output>,
}

pub(super) enum Constant {
    F32(Box<[f32]>),
    U8(Box<[u8]>),
}

enum Output {
    Internal,
    Device,
    Constant(Constant),
}

// Taking the graph transfers exclusive ownership to one callback. The host
// serializes the whole group's callbacks, and this guard restores ownership
// on errors and unwinding without allocating or reclaiming device storage.
struct Borrowed<'a> {
    shared: &'a AtomicCell<Option<Box<Device<CudaExecutionGroup>>>>,
    graph: Option<Box<Device<CudaExecutionGroup>>>,
}
impl<'a> Borrowed<'a> {
    fn take(
        shared: &'a AtomicCell<Option<Box<Device<CudaExecutionGroup>>>>,
    ) -> Result<Self, Failure> {
        let graph = shared.take().ok_or(Failure::Invalid)?;
        Ok(Self {
            shared,
            graph: Some(graph),
        })
    }
    fn graph(&mut self) -> &mut CudaExecutionGroup {
        self.graph.as_mut().expect("owned group").get_mut()
    }
}
impl Drop for Borrowed<'_> {
    fn drop(&mut self) {
        self.shared.store(self.graph.take());
    }
}

impl Member {
    pub(super) fn process<D: Execution>(
        &self,
        mut inputs: AlgorithmInputs<'_, '_>,
        mut outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        let mut owned = Borrowed::take(&self.shared)?;
        let group = owned.graph();
        if group.is_faulted() {
            return Err(Failure::Device);
        }
        let Some(index) = self.index else {
            let (block, sample) = inputs.take_sample()?;
            let taps = match self.outputs.as_slice() {
                [_] => None,
                [a, b, _] => {
                    let pixels = outputs.take()?;
                    let mean = outputs.take()?;
                    (!matches!((a, b), (Output::Internal, Output::Internal)))
                        .then_some((pixels, mean))
                }
                _ => return Err(Failure::Invalid),
            };
            let result = outputs.take()?;
            inputs.finish()?;
            outputs.finish()?;
            let outcome = context::preserve(|| {
                group
                    .process_progressive(block, sample, result, taps)
                    .map_err(super::readout_failure)
            });
            if matches!(outcome, Err(Failure::Device)) {
                group.fault();
            }
            return outcome;
        };
        if index == 0 && !group.is_progressive() && !group.uses_standalone() {
            let input = if D::NAME == PixelCalibrationU16F32::NAME {
                AlgorithmInput::U16(inputs.take::<u16>()?)
            } else {
                AlgorithmInput::F32(inputs.take::<f32>()?)
            };
            let result = context::preserve(|| {
                // A visible calibration must publish its ordinary result
                // before a subsequent member can reject the sample.
                if let AlgorithmInput::U16(values) = input
                    && !matches!(self.outputs.as_slice(), [Output::Internal])
                {
                    return Ok(group.process_u16(values)?);
                }
                match group.process_members(input) {
                    Err(
                        Error::PyramidPixels(PyramidPixelError::InsufficientFlux)
                        | Error::Reconstruction(GemvError::NonFiniteInput),
                    ) if group.rejected_member().is_some_and(|index| index > 0) => Ok(true),
                    result => Ok(result?),
                }
            });
            if matches!(result, Err(Failure::Device)) {
                group.fault();
            }
            let success = result?;
            if !success {
                // The same sample must reach the first original stage when
                // graph validation requests sequential fallback.
                if matches!(
                    D::NAME,
                    ClosedLoopCorrectionF32::NAME | ClosedLoopIntegratorF32::NAME
                ) {
                    // A controller can start a group. Its second input is the
                    // host's last committed delay, including after a reset.
                    let feedback = AlgorithmInput::F32(inputs.take()?);
                    inputs.finish()?;
                    return execute::<D>(
                        group,
                        index,
                        AlgorithmInputs::new(&[input, feedback]),
                        outputs,
                    );
                }
                inputs.finish()?;
                return execute::<D>(group, index, AlgorithmInputs::new(&[input]), outputs);
            }
        }
        if group.uses_standalone() {
            return execute::<D>(group, index, inputs, outputs);
        }
        if group.rejected_member() == Some(index) {
            return Err(Failure::Rejected);
        }
        for (port_index, (port, source)) in D::PORTS
            .iter()
            .filter(|port| port.direction() == PortDirection::Output)
            .zip(&self.outputs)
            .enumerate()
        {
            match (port.element_type(), source) {
                (ElementType::F32, Output::Device) => {
                    let output = outputs.take::<f32>()?;
                    let cached = group.output(index, port_index).ok_or(Failure::Invalid)?;
                    copy(cached, output)?;
                }
                (ElementType::F32, Output::Constant(Constant::F32(values))) => {
                    copy(values, outputs.take()?)?;
                }
                (ElementType::U8, Output::Constant(Constant::U8(values))) => {
                    copy(values, outputs.take()?)?;
                }
                (ElementType::F32, Output::Internal) => {
                    let _ = outputs.take::<f32>()?;
                }
                (ElementType::U8, Output::Internal) => {
                    let _ = outputs.take::<u8>()?;
                }
                _ => return Err(Failure::Invalid),
            }
        }
        outputs.finish()?;
        Ok(AlgorithmProcessResult::complete())
    }

    pub(super) fn abandon_sample(&self) {
        if self.index.is_none()
            && let Ok(mut owned) = Borrowed::take(&self.shared)
        {
            owned.graph().abandon_sample();
        }
    }

    pub(super) fn reset(&self) {
        let Ok(mut owned) = Borrowed::take(&self.shared) else {
            return;
        };
        let group = owned.graph();
        if !group.is_progressive() {
            if let Some(index) = self.index {
                group.reset_member(index);
            }
        } else if self.index.is_none()
            && context::preserve(|| {
                group.reset();
                Ok(())
            })
            .is_err()
        {
            group.fault();
        }
    }
}

fn execute<D: Execution>(
    group: &mut CudaExecutionGroup,
    index: usize,
    inputs: AlgorithmInputs<'_, '_>,
    outputs: AlgorithmOutputs<'_, '_>,
) -> Result<AlgorithmProcessResult, Failure> {
    // SAFETY: Admitted instances exclude plan and resource changes. The
    // typed execution adapter only uploads this frame, replays synchronously
    // and reads its results before releasing the borrow.
    let device = unsafe { group.standalone_for_replay(index) }.ok_or(Failure::Invalid)?;
    let result = context::preserve(|| D::execute_group_member(device, inputs, outputs));
    if matches!(result, Err(Failure::Device)) {
        group.fault();
    }
    result
}

fn copy<T: Copy>(source: &[T], output: &mut [T]) -> Result<(), Failure> {
    if source.len() != output.len() {
        return Err(Failure::Invalid);
    }
    output.copy_from_slice(source);
    Ok(())
}

struct Captured<S = CudaGroupStage> {
    recoverable: bool,
    raw: bool,
    stage: S,
    constant: Option<Constant>,
    workspace: *mut c_void,
    install: unsafe fn(*mut c_void, Member),
}

unsafe fn install<D: Execution>(workspace: *mut c_void, member: Member) {
    // SAFETY: capture created this pointer for exactly Workspace<D>, and the
    // admission hook still owns the same quiescent host interval.
    let workspace = unsafe { &mut *workspace.cast::<Workspace<D>>() };
    workspace.group = Some(member);
    // Reclaim the old standalone allocation on control, before activation.
    drop(workspace.device.take());
}

#[derive(Clone, Copy, PartialEq)]
enum Admission {
    Member,
    Publication,
    Device,
    Sensor,
}

unsafe fn capture<D: Execution, S>(
    node: &abi::GroupNode,
    wrap: fn(Box<D::Device>) -> S,
    admission: Admission,
) -> Result<Captured<S>, ()>
where
    D::Plan: Send + Sync,
    D::ScalarProperties: FgnDeclarationProperties<Plan<D>, D::Parameters>,
    AlgorithmInstance<Cuda<D>>: PluginInstance,
{
    if node.n_inputs as usize
        != D::PORTS
            .iter()
            .filter(|p| p.direction() == PortDirection::Input)
            .count()
        || node.n_outputs as usize
            != D::PORTS
                .iter()
                .filter(|p| p.direction() == PortDirection::Output)
                .count()
    {
        return Err(());
    }
    // SAFETY: the admission loop validated these array pointers and lengths.
    let inputs = unsafe { std::slice::from_raw_parts(node.inputs, node.n_inputs as usize) };
    if D::PORTS
        .iter()
        .filter(|p| p.direction() == PortDirection::Input)
        .zip(inputs)
        .any(|(port, input)| {
            (port.role() == PortRole::Parameter) != (input.flags & abi::GROUP_INPUT_PARAMETER != 0)
        })
    {
        return Err(());
    }
    // SAFETY: the exported hook requires exact labels and instance types, no
    // concurrent callbacks, adopted startup updates, and no previous process.
    unsafe {
        AlgorithmInstance::<Cuda<D>>::with_quiescent_state(node.instance, |plan, workspace| {
            if workspace.failed || workspace.group.is_some() || workspace.device.is_none() {
                return Err(());
            }
            // Every output must inherit the current sample. A delay is
            // allowed for data, but cannot be a metadata source.
            if matches!(admission, Admission::Publication | Admission::Device)
                && !D::PORTS.iter().enumerate().all(|(index, port)| {
                    if port.direction() == PortDirection::Input {
                        return D::required_sample_metadata(&plan.scientific, index).is_empty();
                    }
                    port.publication() != PortPublication::Conditional
                        && port.produced_sample_metadata().is_empty()
                        && port.metadata_source().is_some_and(|name| {
                            D::PORTS
                                .iter()
                                .filter(|p| p.direction() == PortDirection::Input)
                                .zip(inputs)
                                .filter(|(_, link)| link.flags == 0)
                                .take(if admission == Admission::Device {
                                    1
                                } else {
                                    usize::MAX
                                })
                                .any(|(p, _)| p.name() == name)
                        })
                })
            {
                return Err(());
            }
            // Device admission is terminal. Transfer the prepared operation
            // instead of allocating a duplicate calibration and workspace.
            let stage = wrap(Box::new(
                if matches!(admission, Admission::Device | Admission::Sensor) {
                    workspace.device.take().ok_or(())?.into_inner()
                } else {
                    D::capture(&plan.scientific, plan.initial.clone()).map_err(|_| ())?
                },
            ));
            Ok(Captured {
                recoverable: D::RECOVERABLE,
                raw: D::NAME == PixelCalibrationU16F32::NAME,
                stage,
                constant: D::group_constant(&plan.scientific),
                workspace: (workspace as *mut Workspace<D>).cast(),
                install: install::<D>,
            })
        })
    }
    .map_err(|_| ())?
}

fn descriptor_name(node: &abi::GroupNode) -> Result<&'static str, ()> {
    if node.instance.is_null() {
        return Err(());
    }
    super::filtergraph_algorithm_registry()
        .and_then(|registry| registry.descriptor_name(node.descriptor))
        .ok_or(())?
        .to_str()
        .map_err(|_| ())
}

unsafe fn capture_readout(
    node: &abi::GroupNode,
    admission: Admission,
) -> Result<Captured<Box<CudaProgressiveReadout>>, ()> {
    // SAFETY: The registry selects the matching typed declaration. The
    // host lends the quiescent instance and port arrays for admission.
    unsafe {
        match descriptor_name(node)? {
            PyramidRowReconstructorF32::NAME => {
                capture::<PyramidRowReconstructorF32, _>(node, std::convert::identity, admission)
            }
            PyramidReadoutReconstructorF32::NAME => capture::<PyramidReadoutReconstructorF32, _>(
                node,
                std::convert::identity,
                admission,
            ),
            ShackHartmannRowReconstructorF32::NAME => {
                capture::<ShackHartmannRowReconstructorF32, _>(
                    node,
                    std::convert::identity,
                    admission,
                )
            }
            ShackHartmannReadoutReconstructorF32::NAME => capture::<
                ShackHartmannReadoutReconstructorF32,
                _,
            >(
                node, std::convert::identity, admission
            ),
            _ => Err(()),
        }
    }
}

unsafe fn capture_named(node: &abi::GroupNode, admission: Admission) -> Result<Captured, ()> {
    let name = descriptor_name(node)?;
    macro_rules! declarations {
        ($($d:ty => $stage:ident),* $(,)?) => { match name {
            $(<$d>::NAME => {
                // SAFETY: the registry identifies the exact declaration, and
                // the host supplies its matching live and quiescent instance.
                unsafe { capture::<$d, _>(node, CudaGroupStage::$stage, admission) }
            },)*
            _ => Err(()),
        } };
    }
    if name == DenseVectorReconstructorF32::NAME {
        // SAFETY: The registry identifies the exact declaration, and the host
        // supplies the matching live and quiescent instance.
        return unsafe {
            capture::<DenseVectorReconstructorF32, _>(
                node,
                |device| match *device {
                    super::Reconstruction::Pupil(device) => {
                        CudaGroupStage::Reconstructor(Box::new(device))
                    }
                    super::Reconstruction::Dense(device) => CudaGroupStage::Dense(Box::new(device)),
                },
                admission,
            )
        };
    }
    declarations!(
        PixelCalibrationU16F32 => Calibration,
        NdarrayCopyF32 => Copy,
        PixelSelectionF32 => Selection,
        LeakyIntegratorF32 => Leaky,
        PyramidPupilImageF32 => Pupils,
        ClosedLoopCorrectionF32 => Controller,
        ClosedLoopIntegratorF32 => Controller,
        BiquadCascadeF32 => Biquad,
        VectorOffsetF32 => Vector,
        VectorLinearCombinationF32 => Vector,
        VdmShapeOffsetF32 => Shape,
        ControllerToVdmF32 => Projection,
        VdmToPdmF32 => Projection,
        PdmFeedbackToVdmF32 => Projection,
        VdmFeedbackToControllerF32 => Projection,
        PdmSystemFlatF32 => Offset,
        PdmEngineeringOffsetF32 => Offset,
        PdmCommandF32 => Command,
        VectorConditioningF32 => Command,
        TipTiltCommandF32 => Command,
    )
}

struct PreparedMember {
    workspace: *mut c_void,
    install: unsafe fn(*mut c_void, Member),
    outputs: Vec<Output>,
}

struct PreparedGroup {
    shared: Shared,
    members: Vec<PreparedMember>,
    publication: Option<Box<Publication>>,
}

unsafe fn prepare(
    nodes: &[abi::GroupNode],
    direct: bool,
    progressive: bool,
    sensor: Option<(usize, CudaGroupStage)>,
) -> Result<PreparedGroup, ()> {
    const { assert!(AtomicCell::<Option<Box<Device<CudaExecutionGroup>>>>::is_lock_free()) };
    let mut members = Vec::with_capacity(nodes.len());
    let mut description = Vec::with_capacity(nodes.len());
    let mut raw = false;
    let mut readout = None;
    let (base, skip) = if let Some((root, stage)) = sensor {
        description.push(CudaGroupNode {
            stage,
            inputs: vec![CudaGroupInput::External],
            outputs: vec![false],
        });
        (root, root + 1)
    } else {
        (usize::from(progressive), 0)
    };
    for (index, node) in nodes.iter().enumerate().skip(skip) {
        if node.inputs.is_null()
            || !node.inputs.is_aligned()
            || node.outputs.is_null()
            || !node.outputs.is_aligned()
            || node.n_inputs > 64
            || node.n_outputs > 64
            || nodes[..index]
                .iter()
                .any(|previous| previous.instance == node.instance)
        {
            return Err(());
        }
        // SAFETY: the C admission contract supplies arrays of the given sizes.
        let inputs = unsafe { std::slice::from_raw_parts(node.inputs, node.n_inputs as usize) };
        // SAFETY: the same contract applies to the output flags array.
        let outputs = unsafe { std::slice::from_raw_parts(node.outputs, node.n_outputs as usize) };
        let mut links = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.flags & !(abi::GROUP_INPUT_PARAMETER | abi::GROUP_INPUT_FEEDBACK) != 0 {
                return Err(());
            }
            if input.flags & abi::GROUP_INPUT_PARAMETER != 0 {
                continue;
            }
            links.push(if input.node == abi::GROUP_INPUT_EXTERNAL {
                if input.flags != 0 || (progressive && index != 0) {
                    return Err(());
                }
                CudaGroupInput::External
            } else {
                let producer = input.node as usize;
                if (skip != 0 && producer < base)
                    || producer >= nodes.len()
                    || input.port >= nodes[producer].n_outputs
                {
                    return Err(());
                }
                if progressive && producer == 0 {
                    if index != 1 || input.flags != 0 || input.port + 1 != nodes[0].n_outputs {
                        return Err(());
                    }
                    CudaGroupInput::External
                } else if input.flags & abi::GROUP_INPUT_FEEDBACK != 0 {
                    CudaGroupInput::Feedback {
                        node: producer - base,
                        port: input.port as usize,
                    }
                } else {
                    if producer >= index {
                        return Err(());
                    }
                    CudaGroupInput::Link {
                        node: producer - base,
                        port: input.port as usize,
                    }
                }
            });
        }
        if outputs
            .iter()
            .any(|flags| flags & !(abi::GROUP_OUTPUT_EXTERNAL | abi::GROUP_OUTPUT_DELAY) != 0)
        {
            return Err(());
        }
        if progressive && index == 0 {
            if links != [CudaGroupInput::External]
                || outputs
                    .iter()
                    .any(|flags| flags & abi::GROUP_OUTPUT_DELAY != 0)
            {
                return Err(());
            }
            // SAFETY: The root has the same live instance contract as the suffix.
            let root = unsafe { capture_readout(node, Admission::Member) }?;
            let visible = *outputs.last().ok_or(())? != 0;
            readout = Some((root.stage, visible));
            members.push(PreparedMember {
                workspace: root.workspace,
                install: root.install,
                outputs: outputs
                    .iter()
                    .map(|&f| {
                        if f == 0 {
                            Output::Internal
                        } else {
                            Output::Device
                        }
                    })
                    .collect(),
            });
            continue;
        }
        // SAFETY: every node follows the hook's live, typed instance contract.
        let mut capture = unsafe {
            capture_named(
                node,
                if direct {
                    Admission::Publication
                } else {
                    Admission::Member
                },
            )
        }?;
        if progressive && capture.recoverable {
            return Err(());
        }
        if index == 0 {
            raw = capture.raw;
        }
        let outputs: Vec<_> = outputs
            .iter()
            .enumerate()
            .map(|(port, flags)| {
                if *flags == 0 || (progressive && *flags == abi::GROUP_OUTPUT_DELAY) {
                    Output::Internal
                } else if port == 1
                    && let Some(values) = capture.constant.take()
                {
                    Output::Constant(values)
                } else {
                    Output::Device
                }
            })
            .collect();
        if direct
            && outputs
                .iter()
                .any(|output| matches!(output, Output::Constant(_)))
        {
            return Err(());
        }
        let device_outputs = outputs
            .iter()
            .map(|output| matches!(output, Output::Device))
            .collect();
        members.push(PreparedMember {
            workspace: capture.workspace,
            install: capture.install,
            outputs,
        });
        description.push(CudaGroupNode {
            stage: capture.stage,
            inputs: links,
            outputs: device_outputs,
        });
    }
    let mut group = Device::capture(|| match readout {
        Some((sensor, visible)) => {
            CudaExecutionGroup::new_progressive(super::DEVICE, description, sensor, visible)
        }
        None => CudaExecutionGroup::new(super::DEVICE, description),
    })
    .map_err(|_| ())?;
    let mut published = Vec::new();
    if direct {
        for (node, member) in members.iter().enumerate() {
            for (port, output) in member.outputs.iter().enumerate() {
                if matches!(output, Output::Device) {
                    let bytes = group
                        .get_mut()
                        .output_len(node, port)
                        .and_then(|len| len.checked_mul(size_of::<f32>()))
                        .ok_or(())?;
                    published.push(PublishedPort { node, port, bytes });
                }
            }
        }
        if published.is_empty() {
            return Err(());
        }
    }
    let shared = Arc::new(AtomicCell::new(Some(group)));
    let publication = direct.then(|| {
        Box::new(Publication {
            shared: shared.clone(),
            raw,
            outputs: published.into_boxed_slice(),
            worker: None,
        })
    });
    Ok(PreparedGroup {
        shared,
        members,
        publication,
    })
}

/// The detector runs at the original member boundary. All downstream
/// callbacks read the same publication and retain their ordinary metadata.
pub(super) struct Detector(Shared, usize);

impl Detector {
    pub(super) fn new(
        chain: super::pixels::Chain<'_>,
        measurement_len: usize,
        capture: impl FnOnce() -> Result<CudaGroupStage, Error>,
    ) -> Option<Self> {
        let (nodes, root): (&[abi::GroupNode], usize) = chain.into();
        let prepared = context::preserve(|| {
            let stage = capture()?;
            // SAFETY: Chain is only issued by the validated detector hook
            // during the exclusive cold interval. The suffix is disjoint
            // from all borrowed prefix slots.
            unsafe { prepare(nodes, false, false, Some((root, stage))) }
                .map_err(|_| Failure::Invalid)
        })
        .ok()?;
        let PreparedGroup {
            shared, members, ..
        } = prepared;
        for (index, member) in members.into_iter().enumerate() {
            // SAFETY: each capture paired the install function and typed
            // workspace. The host has not resumed processing.
            unsafe {
                (member.install)(
                    member.workspace,
                    Member {
                        shared: shared.clone(),
                        index: Some(index + 1),
                        outputs: member.outputs,
                    },
                )
            };
        }
        Some(Self(shared, measurement_len))
    }

    pub(super) fn measurement_len(&self) -> usize {
        self.1
    }

    pub(super) fn with<T>(
        &self,
        f: impl FnOnce(&mut CudaExecutionGroup) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        let mut owner = Borrowed::take(&self.0)?;
        f(owner.graph())
    }
}

unsafe fn admit(
    nodes: &[abi::GroupNode],
    direct: bool,
    progressive: bool,
) -> Result<Option<Box<Publication>>, Failure> {
    let PreparedGroup {
        shared,
        members,
        publication,
    } = context::preserve(|| {
        // SAFETY: all instances obey the group admission contract.
        unsafe { prepare(nodes, direct, progressive, None) }.map_err(|_| Failure::Invalid)
    })?;
    // The original CUDA context is restored before installing any members.
    for (index, member) in members.into_iter().enumerate() {
        // SAFETY: each typed workspace remains exclusive and live until the
        // cold hook returns. Preparation checked its type and identity.
        unsafe {
            (member.install)(
                member.workspace,
                Member {
                    shared: shared.clone(),
                    index: index.checked_sub(usize::from(progressive)),
                    outputs: member.outputs,
                },
            );
        }
    }
    Ok(publication)
}

struct PublishedPort {
    node: usize,
    port: usize,
    bytes: usize,
}

struct Publication {
    shared: Shared,
    raw: bool,
    outputs: Box<[PublishedPort]>,
    worker: Option<CudaGroupWorker>,
}

impl Drop for Publication {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            // Moving the worker into the closure ensures it is joined even if
            // the driver cannot save the context during teardown.
            let _ = context::preserve(move || {
                drop(worker);
                Ok(())
            });
        }
    }
}

unsafe fn with_input<T, R>(
    input: *const c_void,
    bytes: usize,
    run: impl FnOnce(&[T]) -> Result<R, Error>,
) -> Result<R, Failure> {
    if input.is_null()
        || !input.cast::<T>().is_aligned()
        || bytes > isize::MAX as usize
        || !bytes.is_multiple_of(size_of::<T>())
    {
        return Err(Failure::Invalid);
    }
    // SAFETY: the host lends a readable range of the captured input type
    // for the duration of this callback.
    let values = unsafe { std::slice::from_raw_parts(input.cast::<T>(), bytes / size_of::<T>()) };
    Ok(run(values)?)
}

unsafe fn output_payloads<'a>(
    ports: &[PublishedPort],
    outputs: *const abi::GroupOutput,
    count: u32,
) -> Result<&'a [abi::GroupOutput], Failure> {
    if count as usize != ports.len() || outputs.is_null() || !outputs.is_aligned() {
        return Err(Failure::Invalid);
    }
    // SAFETY: the host lends the initialized output table for the callback.
    let outputs = unsafe { std::slice::from_raw_parts(outputs, ports.len()) };
    if ports.iter().zip(outputs).any(|(port, output)| {
        output.data.is_null()
            || !output.data.cast::<f32>().is_aligned()
            || output.size != port.bytes
    }) {
        return Err(Failure::Invalid);
    }
    Ok(outputs)
}

unsafe fn copy_payloads<'a>(
    ports: &[PublishedPort],
    outputs: &[abi::GroupOutput],
    source: impl Fn(usize, usize) -> Option<&'a [f32]>,
) {
    for (port, output) in ports.iter().zip(outputs) {
        let values = source(port.node, port.port).expect("prepared publication");
        // SAFETY: DMA has completed. The fixed output extent matches the
        // validated range. The host lends writable disjoint payloads.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                output.data.cast::<u8>(),
                port.bytes,
            );
        }
    }
}

unsafe extern "C" fn publish(
    data: *mut c_void,
    input: *const c_void,
    bytes: usize,
    outputs: *const abi::GroupOutput,
    count: u32,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: admission returned the unique box and the host serializes
        // replay with every member callback, reset and destruction.
        let publication = unsafe { data.cast::<Publication>().as_ref() }.ok_or(Failure::Invalid)?;
        // SAFETY: the host lends the initialized output array for this callback.
        let outputs = unsafe { output_payloads(&publication.outputs, outputs, count) }?;
        let mut owned = Borrowed::take(&publication.shared)?;
        let group = owned.graph();
        let complete = context::preserve(|| {
            // SAFETY: group preparation captured the input type and the host
            // lends the corresponding aligned initialized payload.
            unsafe {
                if publication.raw {
                    with_input(input, bytes, |values| {
                        group.process_publication(AlgorithmInput::U16(values))
                    })
                } else {
                    with_input(input, bytes, |values| {
                        group.process_publication(AlgorithmInput::F32(values))
                    })
                }
            }
        });
        if matches!(complete, Err(Failure::Device)) {
            group.fault();
        }
        if !complete? {
            return Ok(abi::GROUP_RETRY);
        }
        // SAFETY: replay completed and the host payloads passed validation.
        unsafe {
            copy_payloads(&publication.outputs, outputs, |node, port| {
                group.output(node, port)
            })
        };
        Ok(0)
    }));
    match result {
        Ok(Ok(status)) => status,
        Ok(Err(Failure::Rejected)) => abi::SAMPLE_REJECTED,
        // The member adapter maps process failures to EINVAL.
        Ok(Err(_)) => -abi::EINVAL,
        Err(_) => -abi::EFAULT,
    }
}

unsafe extern "C" fn destroy_publication(data: *mut c_void) {
    // SAFETY: the host returns the unique box once, quiescently, before
    // destroying member instances that retain the CUDA group.
    drop(unsafe { Box::from_raw(data.cast::<Publication>()) });
}

/// Prepare grouped member callbacks or, with execution storage, whole-graph publication.
///
/// # Safety
/// The host lends initialized arrays, descriptors and their live instances
/// after startup adoption and before processing or reset. It serializes member
/// callbacks in order and freezes configuration after successful admission.
/// A non-null execution pointer must be writable. On success the host checks
/// layouts, lends exact disjoint payloads, commits sizes only on success and
/// destroys the execution descriptor once before any member cleanup.
/// On sample rejection it withdraws all outputs and skips feedback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spa_fgn_prepare_group(
    nodes: *const abi::GroupNode,
    n: u32,
    execution: *mut abi::GroupExecution,
) -> i32 {
    // SAFETY: Forward the complete admission contract unchanged.
    unsafe { prepare_group(nodes, n, execution, false) }
}

/// Admit one terminal-only readout followed by a resident controller.
///
/// # Safety
/// As for [`spa_fgn_prepare_group`]. The host additionally guarantees
/// complete conditional scheduling and lends private delays exclusively
/// to this group. No member may read a private host delay payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spa_fgn_prepare_progressive_group(
    nodes: *const abi::GroupNode,
    n: u32,
    execution: *mut abi::GroupExecution,
) -> i32 {
    if !execution.is_null() || n < 3 {
        return -abi::ENOTSUP;
    }
    // SAFETY: Forward the member-only admission contract unchanged.
    unsafe { prepare_group(nodes, n, execution, true) }
}

unsafe fn prepare_group(
    nodes: *const abi::GroupNode,
    n: u32,
    execution: *mut abi::GroupExecution,
    progressive: bool,
) -> i32 {
    if nodes.is_null()
        || !nodes.is_aligned()
        || !(2..=1024).contains(&n)
        || (!execution.is_null() && !execution.is_aligned())
    {
        return -abi::ENOTSUP;
    }
    let direct = !execution.is_null();
    let result = catch_unwind(AssertUnwindSafe(|| {
        // Pixel groups use member callbacks so the host routes acquisition
        // records and the residual node retains its rejection boundary.
        // SAFETY: the host lends these initialized arrays and their quiescent instances.
        if !progressive && !direct && unsafe { super::pixels::prepare(nodes, n) } {
            return Ok(None);
        }
        // SAFETY: the host lends the initialized nodes and live, quiescent instances.
        let nodes = unsafe { std::slice::from_raw_parts(nodes, n as usize) };
        // SAFETY: each paired instance is live, quiescent and exclusive.
        unsafe { admit(nodes, direct, progressive) }
    }));
    match result {
        Ok(Ok(None)) if !direct => 0,
        Ok(Ok(Some(publication))) if direct => {
            // SAFETY: the host lends writable execution descriptor storage.
            unsafe {
                execution.write(abi::GroupExecution {
                    data: Box::into_raw(publication).cast(),
                    process: publish,
                    destroy: destroy_publication,
                });
            }
            0
        }
        Ok(_) => -abi::ENOTSUP,
        Err(_) => -abi::EFAULT,
    }
}

fn async_status(run: impl FnOnce() -> Result<i32, i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(status) | Err(status)) => status,
        Err(_) => -abi::EFAULT,
    }
}

fn async_error(failure: Failure) -> i32 {
    match failure {
        Failure::Invalid => -abi::EINVAL,
        Failure::Rejected => abi::SAMPLE_REJECTED,
        Failure::Device => -libc::EIO,
    }
}

fn signal_ready(fd: i32) {
    let increment = 1u64.to_ne_bytes();
    loop {
        // SAFETY: the host lends this nonblocking eventfd through worker
        // teardown, and increment is a valid native-endian eight-byte value.
        let written = unsafe { libc::write(fd, increment.as_ptr().cast(), increment.len() as _) };
        if written >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            // At saturation the descriptor is already readable.
            return;
        }
    }
}

/// Enable readiness-driven publication on an admitted direct CUDA group.
///
/// # Safety
/// The host calls once on control after admission and before processing.
/// It supplies writable callback storage and a borrowed nonblocking eventfd
/// that stays live through destruction. It uses the same group data for the
/// asynchronous callbacks and serializes them with reset and destruction.
/// Submit lends one checked input payload until it returns. Complete runs
/// once per readiness signal, with fresh disjoint outputs for acceptance,
/// or a null output table and zero count for discard. The host destroys the
/// execution descriptor if enable fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spa_fgn_group_enable_async(
    data: *mut c_void,
    fd: i32,
    ops: *mut abi::GroupAsync,
) -> i32 {
    if data.is_null() || fd < 0 || ops.is_null() || !ops.is_aligned() {
        return -abi::EINVAL;
    }
    async_status(|| {
        // SAFETY: this is the exclusive, quiescent direct group from admission.
        let publication = unsafe { &mut *data.cast::<Publication>() };
        if publication.worker.is_some() {
            return Err(-abi::EBUSY);
        }
        context::preserve(|| {
            let graph = publication.shared.take().ok_or(Failure::Invalid)?;
            let cpu = std::env::var_os("FILTERGRAPH_CUDA_WORKER_CPU")
                .map(|value| {
                    let text = value.to_str().ok_or(Failure::Invalid)?;
                    if !text.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(Failure::Invalid);
                    }
                    text.parse::<usize>().map_err(|_| Failure::Invalid)
                })
                .transpose()?;
            let worker =
                CudaGroupWorker::with_notification_on_cpu(graph.into_inner(), cpu, move || {
                    signal_ready(fd)
                })
                .map_err(|_| Failure::Device)?;
            publication.worker = Some(worker);
            Ok(())
        })
        .map_err(async_error)?;
        // SAFETY: the caller provides writable storage for the callback table.
        unsafe {
            ops.write(abi::GroupAsync {
                submit: submit_async,
                complete: complete_async,
                reset: reset_async,
            });
        }
        Ok(0)
    })
}

unsafe extern "C" fn submit_async(data: *mut c_void, input: *const c_void, bytes: usize) -> i32 {
    async_status(|| {
        // SAFETY: the host serializes access to the admitted group.
        let publication = unsafe { &mut *data.cast::<Publication>() };
        let worker = publication.worker.as_mut().ok_or(-abi::EINVAL)?;
        // SAFETY: the host lends the initialized input in the admitted format.
        let submitted = unsafe {
            if publication.raw {
                with_input(input, bytes, |values| {
                    worker.try_submit(AlgorithmInput::U16(values))
                })
            } else {
                with_input(input, bytes, |values| {
                    worker.try_submit(AlgorithmInput::F32(values))
                })
            }
        }
        .map_err(async_error)?;
        if submitted { Ok(0) } else { Err(-abi::EBUSY) }
    })
}

unsafe extern "C" fn complete_async(
    data: *mut c_void,
    outputs: *const abi::GroupOutput,
    count: u32,
    accept: bool,
) -> i32 {
    async_status(|| {
        // SAFETY: the host serializes access to the admitted group.
        let publication = unsafe { &mut *data.cast::<Publication>() };
        let payloads = if accept {
            // SAFETY: the host lends the initialized array and writable payloads.
            unsafe { output_payloads(&publication.outputs, outputs, count) }.map(Some)
        } else if outputs.is_null() && count == 0 {
            Ok(None)
        } else {
            Err(Failure::Invalid)
        };
        let worker = publication.worker.as_mut().ok_or(-abi::EINVAL)?;
        let completion = worker
            .try_complete(|| matches!(payloads, Ok(Some(_))))
            .map_err(|error| async_error(error.into()))?
            .ok_or(-abi::EBUSY)?;
        let payloads = payloads.map_err(async_error)?;
        match completion {
            GroupCompletion::Published => {
                // SAFETY: completion committed only with validated payloads.
                unsafe {
                    copy_payloads(
                        &publication.outputs,
                        payloads.expect("accepted publication"),
                        |node, port| worker.output(node, port),
                    );
                }
                Ok(0)
            }
            GroupCompletion::Discarded => Ok(abi::SAMPLE_REJECTED),
            // Retrying the member callbacks would enter CUDA on the data loop.
            GroupCompletion::Retry => Err(-abi::EINVAL),
        }
    })
}

unsafe extern "C" fn reset_async(data: *mut c_void) -> i32 {
    async_status(|| {
        // SAFETY: the control plane owns the quiescent admitted group.
        let publication = unsafe { &mut *data.cast::<Publication>() };
        let worker = publication.worker.as_mut().ok_or(-abi::EINVAL)?;
        let reset = context::preserve(|| Ok(worker.try_reset()?)).map_err(async_error)?;
        // The outstanding sample is consumed by completion, even after expiry.
        if reset { Ok(0) } else { Err(-abi::EBUSY) }
    })
}

pub(super) unsafe fn prepare_resident(node: &abi::GroupNode) -> Option<super::device::Device> {
    let name = descriptor_name(node).ok()?;
    if name == "dual-controller-f32" {
        // SAFETY: the plugin registry identifies the concrete dual adapter
        // and the host excludes all callbacks during terminal admission.
        return unsafe { super::dual_backend::admit(node) };
    }
    if matches!(
        name,
        ShackHartmannImageF32::NAME
            | ChoppedImageDifferenceF32::NAME
            | SccPixelResidualF32::NAME
            | PyramidRowReconstructorF32::NAME
            | PyramidReadoutReconstructorF32::NAME
            | ShackHartmannRowReconstructorF32::NAME
            | ShackHartmannReadoutReconstructorF32::NAME
    ) {
        let sensor = Device::capture(|| {
            let invalid = |_| Error::Invalid("device sensor admission");
            // SAFETY: descriptor identity selects the exact live instance and
            // the host lends every port for exclusive, terminal preparation.
            unsafe {
                match name {
                    ShackHartmannImageF32::NAME => Ok(Sensor::Image(
                        capture::<ShackHartmannImageF32, _>(
                            node,
                            |d| Box::new(d.0),
                            Admission::Sensor,
                        )
                        .map_err(invalid)?
                        .stage,
                    )),
                    ChoppedImageDifferenceF32::NAME => Ok(Sensor::Chop(
                        capture::<ChoppedImageDifferenceF32, _>(
                            node,
                            |d| Box::new(d.0),
                            Admission::Sensor,
                        )
                        .map_err(invalid)?
                        .stage,
                    )),
                    SccPixelResidualF32::NAME => Ok(Sensor::Residual(
                        capture::<SccPixelResidualF32, _>(
                            node,
                            |d| Box::new(d.0),
                            Admission::Sensor,
                        )
                        .map_err(invalid)?
                        .stage,
                    )),
                    _ => Ok(Sensor::Readout(Box::new(
                        capture_readout(node, Admission::Sensor)
                            .map_err(invalid)?
                            .stage
                            .into_device()?,
                    ))),
                }
            }
        })
        .ok()?;
        return Some(super::device::Device::resident(sensor));
    }
    let mut recoverable = false;
    let stage = Device::capture(|| {
        // SAFETY: the device hook checks the descriptor and the host lends
        // the matching quiescent instance exclusively until admission returns.
        let captured = unsafe { capture_named(node, Admission::Device) }
            .map_err(|_| Error::Invalid("unsupported device operation"))?;
        recoverable = captured.recoverable;
        let constant = match captured.constant {
            Some(Constant::F32(values)) => Some(
                values
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<_>>(),
            ),
            Some(Constant::U8(values)) => Some(values.into_vec()),
            None => None,
        };
        DeviceStage::prepare(super::DEVICE, captured.stage, constant.as_deref())
    })
    .ok()?;
    Some(super::device::Device::resident(Resident {
        stage,
        recoverable,
    }))
}

pub(super) struct Resident {
    stage: Box<Device<DeviceStage>>,
    recoverable: bool,
}
impl super::device::Operation for Resident {
    fn reset(&mut self) -> i32 {
        self.stage.get_mut().reset();
        0
    }
    unsafe fn run(
        &mut self,
        stream: u64,
        inputs: &[[u64; 2]],
        outputs: &[[u64; 2]],
        _: *mut filtergraph_fgn::DeviceMetadata,
    ) -> i32 {
        // SAFETY: the FGN host guarantees exclusive device spans and drains the
        // borrowed stream before any subsequent submission or destruction.
        match unsafe { self.stage.get_mut().submit(stream, inputs, outputs) } {
            Ok(true) => 0,
            Ok(false) if self.recoverable => abi::SAMPLE_REJECTED,
            _ => -5,
        }
    }
}

use filtergraph_cuda::DeviceSensor as Sensor;

impl super::device::Operation for Box<Device<Sensor>> {
    fn reset(&mut self) -> i32 {
        match self.get_mut() {
            Sensor::Readout(d) => {
                return context::preserve(|| d.reset().map_err(Failure::from))
                    .map_or(-abi::EFAULT, |_| 0);
            }
            Sensor::Chop(d) => d.reset(),
            _ => {}
        }
        0
    }
    fn abandon(&mut self) {
        if let Sensor::Readout(d) = self.get_mut() {
            d.abandon_sample();
        }
    }
    unsafe fn run(
        &mut self,
        stream: u64,
        inputs: &[[u64; 2]],
        outputs: &[[u64; 2]],
        source: *mut filtergraph_fgn::DeviceMetadata,
    ) -> i32 {
        // SAFETY: the native host retains the borrowed device operands and
        // the metadata table through this operation and drains before reuse.
        let Ok(io) = (unsafe { DeviceFrame::new(stream, inputs, outputs) }) else {
            return -abi::EINVAL;
        };
        // SAFETY: the native host retains these admitted tables and grants
        // exclusive metadata publication to this callback.
        let records = unsafe { &mut *source };
        let sample = records.sample(0).map_err(|_| Failure::Invalid);
        context::preserve(|| {
            let sensor = self.get_mut();
            // SAFETY: direct admission allows Bool8 only from typed device
            // producers. The host drains this stream before reuse or teardown.
            let result = unsafe { io.sensor(sensor, sample?) }.map_err(|error| match sensor {
                Sensor::Residual(_) => super::residual_failure(error),
                Sensor::Readout(_) => super::readout_failure(error),
                _ => Failure::from(error),
            })?;
            if !result.is_complete() {
                return Ok(1);
            }
            if let Some(metadata) = result.metadata() {
                for i in 0..outputs.len() {
                    records.publish(i, metadata).map_err(|_| Failure::Invalid)?;
                }
                return Ok(2);
            }
            Ok(0)
        })
        .unwrap_or_else(|e| match e {
            Failure::Rejected => abi::SAMPLE_REJECTED,
            Failure::Invalid => -abi::EINVAL,
            Failure::Device => -abi::EFAULT,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context_tests::{ForeignContext, current_context};

    #[cfg(target_os = "linux")]
    #[test]
    fn completion_signal_uses_borrowed_eventfd() -> io::Result<()> {
        use std::fs::File;
        use std::io::Read;
        use std::os::fd::{FromRawFd, OwnedFd};

        // SAFETY: the successful call returns a new descriptor.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is live and its ownership passes to this test.
        let mut event = File::from(unsafe { OwnedFd::from_raw_fd(fd) });
        signal_ready(fd);
        signal_ready(fd);
        let mut count = [0; size_of::<u64>()];
        event.read_exact(&mut count)?;
        assert_eq!(u64::from_ne_bytes(count), 2);
        assert_eq!(
            event.read(&mut count).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        Ok(())
    }

    #[test]
    fn same_label_from_another_registry_is_not_our_descriptor() {
        let owned = filtergraph_fgn::AlgorithmDescriptor::new::<Cuda<NdarrayCopyF32>>().unwrap();
        let registry = crate::filtergraph_algorithm_registry().unwrap();
        assert_eq!(registry.descriptor_name(owned.as_abi()), None);
        assert_eq!(
            registry.descriptor_name(registry.find(c"ndarray-copy-f32")),
            Some(c"ndarray-copy-f32")
        );
    }

    #[test]
    fn declines_empty_and_oversized_groups_without_cuda() {
        // SAFETY: null is explicitly admitted as a declined optional request.
        assert_eq!(
            unsafe { spa_fgn_prepare_group(std::ptr::null(), 0, std::ptr::null_mut()) },
            -abi::ENOTSUP
        );
        let node = abi::GroupNode {
            descriptor: std::ptr::null(),
            instance: std::ptr::null_mut(),
            inputs: std::ptr::null(),
            n_inputs: 0,
            outputs: std::ptr::null(),
            n_outputs: 0,
        };
        // SAFETY: n > 1024 is rejected without dereferencing the array.
        assert_eq!(
            unsafe { spa_fgn_prepare_group(&node, 1025, std::ptr::null_mut()) },
            -abi::ENOTSUP
        );
    }

    #[test]
    fn declines_incompatible_links_before_reading_instances() {
        let input = [abi::GroupInput {
            node: 1,
            port: 0,
            flags: 0,
        }];
        let output = [0];
        let nodes = [0, 1].map(|_| abi::GroupNode {
            descriptor: std::ptr::null(),
            instance: std::ptr::null_mut(),
            inputs: input.as_ptr(),
            n_inputs: 1,
            outputs: output.as_ptr(),
            n_outputs: 1,
        });
        // SAFETY: arrays are live; the invalid forward edge is rejected before
        // instance access. This needs neither an initialized plugin nor CUDA.
        assert_eq!(
            unsafe { spa_fgn_prepare_group(nodes.as_ptr(), 2, std::ptr::null_mut()) },
            -abi::ENOTSUP
        );
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn member_callbacks_reject_at_pupil_and_keep_capture() {
        let pupil = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
            image_size: (4, 1),
            pupil_size: (1, 1),
            pupil_origins: vec![[0, 0], [1, 0], [2, 0], [3, 0]],
            pupil_mask: None,
            ordered_sum: false,
            parallel_sum: true,
            minimum_mean_pupil_intensity: Some(1.),
        })
        .unwrap();
        let plan = PixelCalibrationPlan::new([1.; 4], [0.; 4]).unwrap();
        let group = Device::capture(|| {
            let mut builder = CudaGraphBuilder::new(0)?;
            let input = builder.input_u16(4)?;
            let calibrated = builder.pixel_calibration_u16_f32(&input, &plan)?;
            CudaExecutionGroup::new(
                0,
                vec![
                    CudaGroupNode {
                        stage: CudaGroupStage::Calibration(Box::new(
                            builder.build_host(input, calibrated)?,
                        )),
                        inputs: vec![CudaGroupInput::External],
                        outputs: vec![false],
                    },
                    CudaGroupNode {
                        stage: CudaGroupStage::Pupils(Box::new(CudaPyramidPupils::image(
                            0,
                            pupil.plan(),
                        )?)),
                        inputs: vec![CudaGroupInput::Link { node: 0, port: 0 }],
                        outputs: vec![true, true],
                    },
                ],
            )
        })
        .unwrap();
        let shared = Arc::new(AtomicCell::new(Some(group)));
        let calibration = Member {
            shared: shared.clone(),
            index: Some(0),
            outputs: vec![Output::Internal],
        };
        let pupils = Member {
            shared: shared.clone(),
            index: Some(1),
            outputs: vec![Output::Device, Output::Device],
        };
        let mut calibrated = [0.; 4];
        let mut pixels = [0.; 4];
        let mut mean = [0.];
        for value in [2u16, 1, 0, 4] {
            calibration
                .process::<PixelCalibrationU16F32>(
                    AlgorithmInputs::new(&[AlgorithmInput::U16(&[value; 4])]),
                    AlgorithmOutputs::new(&mut [AlgorithmOutput::F32(Some(&mut calibrated))]),
                )
                .unwrap();
            let result = pupils.process::<PyramidPupilImageF32>(
                AlgorithmInputs::new(&[AlgorithmInput::F32(&calibrated)]),
                AlgorithmOutputs::new(&mut [
                    AlgorithmOutput::F32(Some(&mut pixels)),
                    AlgorithmOutput::F32(Some(&mut mean)),
                ]),
            );
            if value <= 1 {
                assert!(matches!(result, Err(Failure::Rejected)));
                assert_eq!(mean, [2.]);
            } else {
                result.unwrap();
                assert_eq!(mean, [value as f32]);
            }
            assert!(!Borrowed::take(&shared).unwrap().graph().uses_standalone());
        }
        assert_eq!(pixels, [2.; 4]);
    }

    fn command_publication() -> Box<Publication> {
        let group = Device::capture(|| {
            let mut builder = CudaGraphBuilder::new(super::super::DEVICE)?;
            let input = builder.input_f32(2)?;
            let copied = builder.ndarray_copy_f32(&input)?;
            let command = CudaCommandConditioning::tip_tilt(
                super::super::DEVICE,
                TipTiltCommandF32Configuration {
                    command_limits: (ScalarOrVector::Scalar(-1.), ScalarOrVector::Scalar(1.)),
                    slew_limit: Some(ScalarOrVector::Scalar(0.25)),
                    initial_current: Some(vec![0.0; 2]),
                },
            )?;
            CudaExecutionGroup::new(
                super::super::DEVICE,
                vec![
                    CudaGroupNode {
                        stage: CudaGroupStage::Copy(Box::new(builder.build_host(input, copied)?)),
                        inputs: vec![CudaGroupInput::External],
                        outputs: vec![false],
                    },
                    CudaGroupNode {
                        stage: CudaGroupStage::Command(Box::new(command)),
                        inputs: vec![CudaGroupInput::Link { node: 0, port: 0 }],
                        outputs: vec![true, false],
                    },
                ],
            )
        })
        .unwrap();
        let shared = Arc::new(AtomicCell::new(Some(group)));
        Box::new(Publication {
            shared,
            raw: false,
            worker: None,
            outputs: Box::new([PublishedPort {
                node: 1,
                port: 0,
                bytes: 8,
            }]),
        })
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires CUDA"]
    fn async_group_drains_expired_frame_without_advancing_command() -> io::Result<()> {
        use std::fs::File;
        use std::io::Read;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::time::{Duration, Instant};

        // SAFETY: the successful call returns a new descriptor.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the file takes sole ownership and outlives the publication.
        let mut event = unsafe { File::from_raw_fd(fd) };
        let mut publication = command_publication();
        let data = (&mut *publication as *mut Publication).cast();
        let mut table = std::mem::MaybeUninit::uninit();
        // SAFETY: enable receives a quiescent owner, a live fd and writable table.
        let ops = unsafe {
            assert_eq!(
                spa_fgn_group_enable_async(data, event.as_raw_fd(), table.as_mut_ptr()),
                0
            );
            table.assume_init()
        };
        let mut output = [7.0_f32; 2];
        for (index, expected) in [0.25, 0.25, 0.5, 0.25].into_iter().enumerate() {
            let mut input = [0.75_f32, -0.75];
            // SAFETY: these calls are serialized and the input is an exact live slice.
            unsafe {
                assert_eq!(
                    (ops.submit)(data, input.as_ptr().cast(), size_of_val(&input)),
                    0
                );
                assert_eq!((ops.reset)(data), -abi::EBUSY);
                assert_eq!(
                    (ops.submit)(data, input.as_ptr().cast(), size_of_val(&input)),
                    -abi::EBUSY
                );
            }
            input.fill(f32::NAN);
            let limit = Instant::now() + Duration::from_secs(30);
            let mut count = [0; 8];
            loop {
                match event.read_exact(&mut count) {
                    Ok(()) => break,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < limit => {
                        std::thread::yield_now();
                    }
                    Err(e) => return Err(e),
                }
            }
            assert_eq!(u64::from_ne_bytes(count), 1);
            if index == 1 {
                // SAFETY: a discard requires no borrowed output table.
                let res = unsafe { (ops.complete)(data, std::ptr::null(), 0, false) };
                assert_eq!(res, abi::SAMPLE_REJECTED);
            } else {
                let view = abi::GroupOutput {
                    data: output.as_mut_ptr().cast(),
                    size: size_of_val(&output),
                };
                // SAFETY: the destination is a unique, live pair of floats.
                assert_eq!(unsafe { (ops.complete)(data, &view, 1, true) }, 0);
            }
            assert_eq!(output, [expected, -expected]);
            if index == 2 {
                // SAFETY: completion drained the slot and we own the descriptor.
                assert_eq!(unsafe { (ops.reset)(data) }, 0);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn rejected_publication_preserves_payload_and_member_history() {
        let mut publication = command_publication();
        let shared = publication.shared.clone();
        let data = (&mut *publication as *mut Publication).cast();
        let mut output = [0.0; 2];
        let first = [0.75f32, -0.75];
        let invalid = [f32::NAN, 0.0];
        let process = |input: &[f32; 2], output: &mut [f32; 2]| {
            let view = abi::GroupOutput {
                data: output.as_mut_ptr().cast(),
                size: size_of_val(output),
            };
            // SAFETY: The call is serialized and borrows live, exact,
            // disjoint input and output ranges and a live publication.
            unsafe { publish(data, input.as_ptr().cast(), size_of_val(input), &view, 1) }
        };
        assert_eq!(process(&first, &mut output), 0);
        assert_eq!(output, [0.25, -0.25]);
        output.fill(7.0);
        assert_eq!(process(&invalid, &mut output), abi::GROUP_RETRY);
        assert_eq!(output, [7.0; 2]);
        let mut owned = Borrowed::take(&shared).unwrap();
        let command = owned
            .graph()
            .standalone(1)
            .unwrap()
            .downcast_mut::<CudaCommandConditioning>()
            .unwrap();
        command.download_demanded(&mut output).unwrap();
        assert_eq!(output, [0.25, -0.25]);
    }

    struct Buffer {
        values: Box<[f32]>,
        chunk: Box<abi::SpaChunk>,
        _data: Box<abi::SpaData>,
        header: Box<abi::SpaMetaHeader>,
        _meta: Box<abi::SpaMeta>,
        buffer: Box<abi::SpaBuffer>,
        format: *const abi::Format,
    }
    impl Buffer {
        fn new(values: [f32; 4], format: *const abi::Format) -> Self {
            let mut values: Box<[f32]> = Box::new(values);
            let mut chunk = Box::new(abi::SpaChunk {
                offset: 4,
                size: 8,
                stride: 4,
                flags: 0,
                reserved: 0,
            });
            let mut data = Box::new(abi::SpaData {
                type_: 0,
                flags: 0,
                fd: -1,
                mapoffset: 0,
                maxsize: 16,
                data: values.as_mut_ptr().cast(),
                chunk: &mut *chunk,
            });
            let mut header = Box::new(abi::SpaMetaHeader {
                flags: 0,
                offset: 0,
                pts: 0,
                dts_offset: 0,
                seq: 0,
            });
            let mut meta = Box::new(abi::SpaMeta {
                type_: abi::META_HEADER,
                size: size_of::<abi::SpaMetaHeader>() as u32,
                data: (&mut *header as *mut abi::SpaMetaHeader).cast(),
            });
            let buffer = Box::new(abi::SpaBuffer {
                n_metas: 1,
                n_datas: 1,
                metas: &mut *meta,
                datas: &mut *data,
            });
            Self {
                values,
                chunk,
                _data: data,
                header,
                _meta: meta,
                buffer,
                format,
            }
        }
        fn view(&mut self) -> abi::Buffer {
            abi::Buffer {
                buffer: &mut *self.buffer,
                format: self.format,
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn copy_group_preserves_host_callbacks_and_private_payloads() {
        check_copy_group(false);
        check_copy_group(true);
    }

    fn check_copy_group(direct: bool) {
        let descriptor = crate::filtergraph_algorithm_registry()
            .unwrap()
            .find(c"ndarray-copy-f32");
        assert!(!descriptor.is_null());
        let executor = abi::Executor {
            struct_size: size_of::<abi::Executor>() as u32,
            version: abi::EXECUTOR_VERSION,
            flags: 0,
            n_lanes: 1,
            data: std::ptr::null_mut(),
            run_dense_f32: None,
            run_lanes: None,
            cache_line_size: 0,
            reserved: 0,
        };
        let mut instances = [std::ptr::null_mut(); 2];
        // SAFETY: descriptor, executor and both instances stay live through
        // cleanup; callbacks are sequential and admission precedes processing.
        unsafe {
            let descriptor = &*descriptor;
            for instance in &mut instances {
                assert_eq!(
                    (descriptor.instantiate.unwrap())(
                        descriptor,
                        c"{\"extent\":2,\"schema\":\"test.values/1\"}".as_ptr(),
                        &executor,
                        instance
                    ),
                    0
                );
            }
            let first = [abi::GroupInput {
                node: abi::GROUP_INPUT_EXTERNAL,
                port: 0,
                flags: 0,
            }];
            let second = [abi::GroupInput {
                node: 0,
                port: 0,
                flags: 0,
            }];
            let private = [0];
            let visible = [abi::GROUP_OUTPUT_EXTERNAL];
            let nodes = [
                abi::GroupNode {
                    descriptor,
                    instance: instances[0],
                    inputs: first.as_ptr(),
                    n_inputs: 1,
                    outputs: private.as_ptr(),
                    n_outputs: 1,
                },
                abi::GroupNode {
                    descriptor,
                    instance: instances[1],
                    inputs: second.as_ptr(),
                    n_inputs: 1,
                    outputs: visible.as_ptr(),
                    n_outputs: 1,
                },
            ];
            let _foreign_context = ForeignContext::new();
            let caller_context = current_context();
            assert!(!caller_context.is_null());
            let execution = if direct {
                let mut execution = std::mem::MaybeUninit::uninit();
                assert_eq!(
                    spa_fgn_prepare_group(nodes.as_ptr(), 2, execution.as_mut_ptr()),
                    0
                );
                Some(execution.assume_init())
            } else {
                assert_eq!(
                    spa_fgn_prepare_group(nodes.as_ptr(), 2, std::ptr::null_mut()),
                    0
                );
                None
            };
            assert_eq!(current_context(), caller_context);
            assert_eq!(
                spa_fgn_prepare_group(nodes.as_ptr(), 2, std::ptr::null_mut()),
                -abi::ENOTSUP
            );
            assert_eq!(current_context(), caller_context);
            let mut format = std::ptr::null();
            assert_eq!(
                (descriptor.get_port_format.unwrap())(instances[0], 0, &mut format),
                0
            );
            let mut input = Buffer::new([99.0, 2.0, -3.0, 99.0], format);
            input.header.seq = 42;
            input.header.pts = 1234;
            let mut middle = Buffer::new([77.0; 4], format);
            let mut output = Buffer::new([88.0; 4], format);
            output.chunk.size = 0;
            if let Some(execution) = &execution {
                let source = input.values[1..3].as_ptr().cast();
                let mut destination = abi::GroupOutput {
                    data: output.values[1..3].as_mut_ptr().cast(),
                    size: 4,
                };
                // A malformed destination cannot commit state or change payloads.
                assert_eq!(
                    (execution.process)(execution.data, source, 8, &destination, 1),
                    -abi::EINVAL
                );
                assert_eq!(output.values.as_ref(), &[88.0; 4]);
                destination.size = 8;
                assert_eq!(
                    (execution.process)(execution.data, source, 8, &destination, 1),
                    0
                );
                assert_eq!(current_context(), caller_context);
                assert_eq!(output.values.as_ref(), &[88.0, 2.0, -3.0, 88.0]);
                assert_eq!(output.chunk.size, 0);
                assert_eq!((output.header.seq, output.header.pts), (0, 0));
                input.values[1..3].copy_from_slice(&[4.0, -5.0]);
            }
            assert_eq!(
                (descriptor.process.unwrap())(
                    instances[0],
                    &input.view(),
                    1,
                    &mut middle.view(),
                    1
                ),
                0
            );
            assert_eq!(current_context(), caller_context);
            assert_eq!(middle.values.as_ref(), &[77.0; 4]);
            assert_eq!(middle.chunk.size, 8);
            assert_eq!((middle.header.seq, middle.header.pts), (42, 1234));
            assert_eq!(
                (descriptor.process.unwrap())(
                    instances[1],
                    &middle.view(),
                    1,
                    &mut output.view(),
                    1
                ),
                0
            );
            assert_eq!(current_context(), caller_context);
            let expected = if direct { [4.0, -5.0] } else { [2.0, -3.0] };
            assert_eq!(
                output.values.as_ref(),
                &[88.0, expected[0], expected[1], 88.0]
            );
            assert_eq!((output.chunk.offset, output.chunk.size), (4, 8));
            assert_eq!((output.header.seq, output.header.pts), (42, 1234));
            if let Some(execution) = execution {
                (execution.destroy)(execution.data);
                assert_eq!(current_context(), caller_context);
            }
            for instance in instances {
                (descriptor.cleanup.unwrap())(instance);
                assert_eq!(current_context(), caller_context);
            }
        }
    }
}
