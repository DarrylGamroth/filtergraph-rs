//! Cold recognition of serial detector prefixes. The host still runs each
//! member, copies its metadata, and owns downstream scheduling and withdrawal.
use std::sync::Arc;

use super::pixel_backend::{self as backend, Node, Residual, Windows};
use crossbeam_utils::atomic::AtomicCell;
use filtergraph_algorithms::*;
use filtergraph_fgn::{
    AlgorithmInstance, Bool8, GroupMember, InputBuffers, MemberWorkspace, OutputBuffers, abi,
};

trait Prefix: Send + 'static {
    fn process(
        &mut self,
        index: usize,
        inputs: &InputBuffers<'_>,
        outputs: &mut OutputBuffers<'_>,
    ) -> Result<(), i32>;
    fn reset(&mut self, index: usize) -> Result<(), i32>;
}

struct Shared<P> {
    prefix: AtomicCell<Option<Box<P>>>,
    failed: std::sync::atomic::AtomicBool,
}

struct Member<P> {
    index: usize,
    shared: Arc<Shared<P>>,
}

struct CalibratedWindows {
    capture: Windows,
    pixels: usize,
    ready: bool,
}

struct Scc {
    capture: Residual,
    pixels: usize,
    selected: usize,
    outcome: Option<Outcome>,
}

#[derive(Clone, Copy)]
pub(super) enum Outcome {
    Priming,
    Insufficient,
    Accepted,
    Invalid,
}

impl Prefix for CalibratedWindows {
    fn reset(&mut self, index: usize) -> Result<(), i32> {
        self.ready = false;
        if index == 0 {
            self.capture.reset()?;
        }
        Ok(())
    }
    fn process(
        &mut self,
        index: usize,
        inputs: &InputBuffers<'_>,
        outputs: &mut OutputBuffers<'_>,
    ) -> Result<(), i32> {
        match index {
            0 => {
                self.ready = false;
                let raw = inputs.slice::<u16>(0, self.pixels)?;
                outputs.f32_mut(0, self.pixels)?;
                self.capture.measure(raw)?;
                self.ready = true;
                Ok(())
            }
            1 if std::mem::take(&mut self.ready) => {
                inputs.f32(0, self.pixels)?;
                self.capture.publish(outputs)
            }
            _ => Err(abi::EINVAL),
        }
    }
}

impl Prefix for Scc {
    fn reset(&mut self, index: usize) -> Result<(), i32> {
        self.outcome = None;
        if index == 2 {
            self.capture.reset()?;
        }
        Ok(())
    }
    fn process(
        &mut self,
        index: usize,
        inputs: &InputBuffers<'_>,
        outputs: &mut OutputBuffers<'_>,
    ) -> Result<(), i32> {
        let n = self.selected;
        match index {
            0 => {
                self.outcome = None;
                let image = inputs.f32(0, self.pixels)?;
                outputs.f32_mut(0, n)?;
                self.capture.stage(image, inputs.sample_metadata(0)?)?;
                Ok(())
            }
            1 => {
                inputs.f32(0, n)?;
                // Validate the private buffer without touching its payload.
                outputs.slice_mut::<Bool8>(0, n)?;
                Ok(())
            }
            2 => {
                inputs.f32(0, n)?;
                inputs.slice::<Bool8>(1, n)?;
                outputs.f32_mut(0, n)?;
                outputs.slice_mut::<Bool8>(1, n)?;
                let pair = outputs.slice_mut::<u8>(2, 1)?;
                self.outcome = Some(self.capture.commit(inputs.sample_metadata(0)?)?);
                pair[0] = match self.outcome {
                    Some(Outcome::Priming) => 0,
                    Some(Outcome::Insufficient | Outcome::Accepted) => 1,
                    _ => return Err(abi::EINVAL),
                };
                Ok(())
            }
            3 => {
                inputs.f32(0, n)?;
                inputs.slice::<Bool8>(1, n)?;
                inputs.slice::<u8>(2, 1)?;
                // The chop has committed its optical history. Only the
                // residual declaration may reject an incomplete pair.
                match self.outcome.take() {
                    Some(Outcome::Accepted) => self.capture.publish(outputs, n),
                    Some(Outcome::Insufficient | Outcome::Priming) => Err(abi::ENODATA),
                    _ => Err(abi::EINVAL),
                }
            }
            _ => Err(abi::EINVAL),
        }
    }
}

impl<P: Prefix> Member<P> {
    fn with_prefix(&self, f: impl FnOnce(&mut P) -> Result<(), i32>) -> Result<(), i32> {
        if self
            .shared
            .failed
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err(abi::EFAULT);
        }
        let mut prefix = self.shared.prefix.take().ok_or(abi::EFAULT)?;
        // Keep the capture alive for control-thread cleanup on faults and
        // unwinding. As with ordinary CUDA members, never retry a driver fault.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut prefix)))
            .unwrap_or(Err(abi::EFAULT));
        if result == Err(abi::EFAULT) {
            self.shared
                .failed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        self.shared.prefix.store(Some(prefix));
        result
    }
}

impl<P: Prefix> GroupMember for Member<P> {
    fn process(
        &self,
        inputs: &InputBuffers<'_>,
        outputs: &mut OutputBuffers<'_>,
    ) -> Result<(), i32> {
        self.with_prefix(|prefix| prefix.process(self.index, inputs, outputs))
    }

    fn reset(&self) -> Result<(), i32> {
        self.with_prefix(|prefix| prefix.reset(self.index))
    }
}

// Allocate all member handles before replacing any standalone workspaces.
fn members<P: Prefix, const N: usize>(prefix: P) -> [Box<dyn GroupMember>; N] {
    const { assert!(AtomicCell::<Option<Box<P>>>::is_lock_free()) };
    let shared = Arc::new(Shared {
        prefix: AtomicCell::new(Some(Box::new(prefix))),
        failed: false.into(),
    });
    std::array::from_fn(|index| {
        Box::new(Member {
            index,
            shared: shared.clone(),
        }) as Box<dyn GroupMember>
    })
}

struct Route<'a> {
    node: &'a abi::GroupNode,
    name: &'a str,
    inputs: &'a [abi::GroupInput],
    outputs: &'a [u32],
}

impl Route<'_> {
    fn matches<D: AlgorithmDeclaration>(&self, sources: &[(u32, u32)]) -> bool {
        let mut sources = sources.iter();
        let mut inputs = self.inputs.iter();
        let mut outputs = 0;
        if self.name != D::NAME {
            return false;
        }
        for port in D::PORTS {
            if port.direction() == PortDirection::Output {
                outputs += 1;
                continue;
            }
            let Some(input) = inputs.next() else {
                return false;
            };
            if port.role() == PortRole::Parameter {
                if input.flags != abi::GROUP_INPUT_PARAMETER {
                    return false;
                }
            } else if input.flags != 0 || sources.next() != Some(&(input.node, input.port)) {
                return false;
            }
        }
        inputs.len() == 0 && sources.len() == 0 && self.outputs.len() == outputs
    }
}

// Keep the instance pointers behind a checked route pair. The host supplies
// the complete list in execution order, including feedback and external flags.
pub(super) struct PrivateI4q<'a>(&'a abi::GroupNode, &'a abi::GroupNode);

impl<'a> From<PrivateI4q<'a>> for (&'a abi::GroupNode, &'a abi::GroupNode) {
    fn from(pair: PrivateI4q<'a>) -> Self {
        (pair.0, pair.1)
    }
}

fn private_i4q<'a>(routes: &[Route<'a>], source: usize) -> Option<PrivateI4q<'a>> {
    let producer = &routes[source];
    if producer.name != PyramidImageF32::NAME || producer.outputs.first() != Some(&0) {
        return None;
    }
    let image = producer.inputs.first()?;
    if !producer.matches::<PyramidImageF32>(&[(image.node, image.port)]) {
        return None;
    }
    let edge = (source as u32, 0);
    let mut readers = routes
        .iter()
        .enumerate()
        .filter(|(_, r)| r.inputs.iter().any(|i| (i.node, i.port) == edge));
    let (index, reader) = readers.next()?;
    (index > source
        && readers.next().is_none()
        && reader.matches::<DenseVectorReconstructorF32>(&[edge]))
    .then_some(PrivateI4q(producer.node, reader.node))
}

/// Validated cold admission. Only constructed below while the host lends
/// distinct quiescent instances. The prefix owns every edge up to its last
/// private FP32 port, which is the only route into the remaining graph.
pub(super) struct Chain<'a> {
    nodes: &'a [abi::GroupNode],
    root: usize,
}
impl<'a> From<Chain<'a>> for (&'a [abi::GroupNode], usize) {
    fn from(chain: Chain<'a>) -> Self {
        (chain.nodes, chain.root)
    }
}

/// The host lends initialized ABI arrays and distinct live instances paired
/// with their descriptors, exclusively until this synchronous hook returns.
pub(super) unsafe fn prepare(nodes: *const abi::GroupNode, count: u32) -> bool {
    if nodes.is_null() || !nodes.is_aligned() || !(2..=1024).contains(&count) {
        return false;
    }
    // SAFETY: the admission contract covers the bounds and lifetime of each array.
    let nodes = unsafe { std::slice::from_raw_parts(nodes, count as usize) };
    let Some(registry) = super::filtergraph_algorithm_registry() else {
        return false;
    };
    let mut routes = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        let Some(name) = registry
            .descriptor_name(node.descriptor)
            .and_then(|s| s.to_str().ok())
        else {
            return false;
        };
        if node.instance.is_null()
            || nodes[..index].iter().any(|n| n.instance == node.instance)
            || node.inputs.is_null()
            || !node.inputs.is_aligned()
            || node.n_inputs > 64
            || node.outputs.is_null()
            || !node.outputs.is_aligned()
            || node.n_outputs > 64
        {
            return false;
        }
        // SAFETY: both typed arrays are initialized by the host for this node.
        let (inputs, outputs) = unsafe {
            (
                std::slice::from_raw_parts(node.inputs, node.n_inputs as usize),
                std::slice::from_raw_parts(node.outputs, node.n_outputs as usize),
            )
        };
        routes.push(Route {
            node,
            name,
            inputs,
            outputs,
        });
    }

    // These pairs are disjoint from both detector prefixes. Keep the group
    // admitted even if its optional prefix cannot also be prepared.
    let mut selected = false;
    for source in 0..routes.len() {
        if let Some(pair) = private_i4q(&routes, source) {
            selected |= backend::select_layout(pair);
        }
    }
    // Bind the registry-checked descriptor to its concrete CPU or CUDA wrapper.
    macro_rules! bind {
        ($i:literal, $decl:ty, $edges:expr) => {{
            let route = &routes[$i];
            if !route.matches::<$decl>($edges) {
                return selected;
            }
            // SAFETY: exact registry identity, unique instances and the host's
            // exclusive quiescent borrow were established above.
            let Ok((plan, slot)) = (unsafe {
                AlgorithmInstance::<Node<$decl>>::quiescent_member(route.node.instance)
            }) else {
                return selected;
            };
            let MemberWorkspace::Standalone(workspace) = &*slot else {
                return selected;
            };
            let Some(plan) = backend::plan::<$decl>(plan, workspace) else {
                return selected;
            };
            (plan, slot)
        }};
    }
    let private = |end: usize, producer: usize, port: usize| {
        routes[producer].outputs.get(port) == Some(&0)
            && !routes[end..].iter().any(|r| {
                r.inputs
                    .iter()
                    .any(|input| input.node as usize == producer && input.port as usize == port)
            })
    };
    let chain = |root: usize| {
        (nodes.len() > root + 1
            && routes[..=root]
                .iter()
                .all(|route| route.outputs.iter().all(|f| *f == 0))
            && routes[root + 1..].iter().all(|route| {
                route.inputs.iter().all(|input| {
                    input.node as usize > root
                        || (input.node as usize == root && input.port == 0 && input.flags == 0)
                })
            }))
        .then_some(Chain { nodes, root })
    };
    let external = &[(abi::GROUP_INPUT_EXTERNAL, u32::MAX)];
    if routes[0].name == PixelCalibrationU16F32::NAME && private(2, 0, 0) {
        let (cal, first) = bind!(0, PixelCalibrationU16F32, external);
        let (spots, second) = bind!(1, ShackHartmannImageF32, &[(0, 0)]);
        if cal.len() != spots.regions().image_extent() {
            return selected;
        }
        let Some(capture) = Windows::new(cal, spots, chain(1)) else {
            return selected;
        };
        let [a, b] = members(CalibratedWindows {
            capture,
            pixels: cal.len(),
            ready: false,
        });
        *first = MemberWorkspace::Grouped(a);
        *second = MemberWorkspace::Grouped(b);
    } else if routes.len() >= 4
        && routes[0].name == PixelSelectionF32::NAME
        && private(4, 0, 0)
        && private(4, 1, 0)
        && private(4, 2, 0)
        && private(4, 2, 1)
    {
        let (select, first) = bind!(0, PixelSelectionF32, external);
        let (valid, second) = bind!(1, PixelValidityF32, &[(0, 0)]);
        let (chop, third) = bind!(2, ChoppedImageDifferenceF32, &[(0, 0), (1, 0)]);
        let (residual, fourth) = bind!(3, SccPixelResidualF32, &[(2, 0), (2, 1), (2, 2)]);
        if *valid != select.len() {
            return selected;
        }
        let Some(plan) = SccChoppedResidualPlan::new(select.clone(), *chop, residual.clone())
        else {
            return selected;
        };
        let Some(capture) = Residual::new(plan, chain(3)) else {
            return selected;
        };
        let [a, b, c, d] = members(Scc {
            capture,
            pixels: select.image_extent(),
            selected: *valid,
            outcome: None,
        });
        *first = MemberWorkspace::Grouped(a);
        *second = MemberWorkspace::Grouped(b);
        *third = MemberWorkspace::Grouped(c);
        *fourth = MemberWorkspace::Grouped(d);
    } else {
        return selected;
    }
    true
}
