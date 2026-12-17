//! A single outstanding publication. The worker alone enters CUDA during replay.
//! Ownership of the complete group crosses the boundary, including pinned I/O.
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use crossbeam_utils::atomic::AtomicCell;
use cuda_core::bytemuck::cast_slice;
use filtergraph_algorithms::AlgorithmInput;

use super::{CudaExecutionGroup, Error};

/// Outcome of a completed asynchronous publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupCompletion {
    /// All nodes succeeded and the candidate became the new history.
    Published,
    /// The caller expired the frame. Nothing became visible or advanced.
    Discarded,
    /// Numerical failure requiring the group's ordinary sequential retry.
    Retry,
}

#[cfg(target_os = "linux")]
fn pin_worker(cpu: usize) -> io::Result<()> {
    use rustix::thread::{CpuSet, sched_getaffinity, sched_setaffinity};
    if cpu >= CpuSet::MAX_CPU {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid worker CPU",
        ));
    }
    let mut mask = CpuSet::new();
    mask.set(cpu);
    sched_setaffinity(None, &mask)?;
    if sched_getaffinity(None)? != mask {
        return Err(io::Error::other("CUDA worker affinity mismatch"));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn pin_worker(_: usize) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "worker affinity requires Linux",
    ))
}

fn spawn_worker(
    cpu: Option<usize>,
    run: impl FnOnce() + Send + 'static,
) -> io::Result<JoinHandle<()>> {
    let builder = thread::Builder::new().name("cuda-group".into());
    let Some(cpu) = cpu else {
        return builder.spawn(run);
    };
    // The owner must see placement failure before it admits any frames.
    let (ready, startup) = std::sync::mpsc::sync_channel(0);
    let worker = builder.spawn(move || {
        let result = pin_worker(cpu);
        let pinned = result.is_ok();
        if ready.send(result).is_ok() && pinned {
            run();
        }
    })?;
    if let Err(error) = startup
        .recv()
        .unwrap_or_else(|_| Err(io::Error::other("CUDA worker exited during startup")))
    {
        let _ = worker.join();
        return Err(error);
    }
    Ok(worker)
}

struct Slot {
    group: CudaExecutionGroup,
    // A compact capture cannot reconstruct the original input on retry.
    // Only that configuration needs a second, full-frame host buffer.
    detector: Option<Box<[u16]>>,
    result: Result<(), Error>,
}

type Mailbox = AtomicCell<Option<Box<Slot>>>;
const _: () = assert!(Mailbox::is_lock_free());

#[derive(Default)]
struct Exchange {
    request: Mailbox,
    response: Mailbox,
    stop: AtomicBool,
}

impl Exchange {
    fn run(&self, on_ready: impl Fn()) {
        while !self.stop.load(Ordering::Acquire) {
            if let Some(mut slot) = self.request.take() {
                if let Some(frame) = &slot.detector {
                    let prepared = slot.group.prepared.as_mut().unwrap();
                    prepared
                        .ingress
                        .as_ref()
                        .unwrap()
                        .pack(cast_slice(frame), &mut prepared.boundary.input);
                }
                slot.result = slot.group.execute_staged();
                self.response.store(Some(slot));
                // The loop can consume the result immediately upon waking.
                // Never lend the signaler a frame pointer or ownership.
                on_ready();
            } else {
                thread::yield_now();
            }
        }
    }
}

/// Experimental single-owner CUDA group with a dedicated polling worker.
///
/// Submission performs only bounded host staging and an atomic handoff. Poll
/// from the same serialized owner. Expiry is irrevocable, including if the
/// worker has finished but the result has not yet been accepted. There is no
/// automatic timeout or scheduling guarantee. The receiver owns its deadline
/// and hold policy. The worker needs a CPU on which it can make progress.
///
/// Stop and drop on the control plane. Joining can wait for a stalled driver.
pub struct CudaGroupWorker {
    exchange: Arc<Exchange>,
    worker: Option<JoinHandle<()>>,
    idle: Option<Box<Slot>>,
    expired: bool,
    published: bool,
}

impl CudaGroupWorker {
    /// Move an exclusively owned group to a new capacity-one executor.
    pub fn new(group: CudaExecutionGroup) -> std::io::Result<Self> {
        Self::with_notification(group, || {})
    }

    /// Notify an external loop after each completed frame, including errors
    /// and expirations. The callback runs on the worker and must only signal
    /// readiness. It must never panic or wait for the loop to acknowledge.
    /// Notifications may coalesce. The serialized loop must still poll and
    /// check its own deadline, and keep the signal target alive through drop.
    pub fn with_notification(
        group: CudaExecutionGroup,
        on_ready: impl Fn() + Send + 'static,
    ) -> std::io::Result<Self> {
        Self::with_notification_on_cpu(group, None, on_ready)
    }

    /// Like [`Self::with_notification`], optionally pinning just the polling
    /// thread to a Linux CPU. Setup fails before submission if pinning fails.
    pub fn with_notification_on_cpu(
        group: CudaExecutionGroup,
        cpu: Option<usize>,
        on_ready: impl Fn() + Send + 'static,
    ) -> io::Result<Self> {
        if group.faulted || group.fallback || group.is_progressive() || group.chopped() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "group unavailable for captured replay",
            ));
        }
        let prepared = group.prepared.as_ref().unwrap();
        let detector = prepared
            .ingress
            .as_ref()
            .map(|ingress| vec![0u16; ingress.frame_bytes() / size_of::<u16>()].into_boxed_slice());
        let exchange = Arc::new(Exchange::default());
        let shared = exchange.clone();
        let worker = spawn_worker(cpu, move || shared.run(on_ready))?;
        Ok(Self {
            exchange,
            worker: Some(worker),
            idle: Some(Box::new(Slot {
                group,
                detector,
                result: Ok(()),
            })),
            expired: false,
            published: false,
        })
    }

    /// Copy a borrowed input before returning. False means occupied, even
    /// when CUDA has completed and the previous result awaits a decision.
    pub fn try_submit(&mut self, input: AlgorithmInput<'_>) -> Result<bool, Error> {
        let Some(slot) = self.idle.as_mut() else {
            return Ok(false);
        };
        if self.worker.as_ref().unwrap().is_finished() {
            return Err(Error::Faulted);
        }
        let (raw, bytes) = match input {
            AlgorithmInput::U16(values) => (true, cast_slice(values)),
            AlgorithmInput::F32(values) => (false, cast_slice(values)),
            _ => return Err(Error::Invalid("unsupported group publication input")),
        };
        if slot.group.faulted {
            return Err(Error::Faulted);
        }
        if slot.group.fallback {
            return Err(Error::Invalid("group requires sequential replay"));
        }
        if let Some(frame) = &mut slot.detector {
            if !raw || bytes.len() != size_of_val(&**frame) {
                return Err(Error::Invalid("group input type or extent mismatch"));
            }
            cuda_core::bytemuck::cast_slice_mut(frame).copy_from_slice(bytes);
        } else if !slot.group.stage(raw, bytes)? {
            return Err(Error::Invalid("group requires sequential replay"));
        }
        self.expired = false;
        self.published = false;
        self.exchange.request.store(self.idle.take());
        Ok(true)
    }

    /// Suppress publication without releasing pinned memory or candidate state.
    pub fn expire(&mut self) {
        if self.idle.is_none() {
            self.expired = true;
        }
    }

    /// Poll once. Check the deadline in `accept`, after observing completion
    /// and before advancing history. The predicate must be bounded and must
    /// include any margin needed for downstream publication. It is skipped
    /// for pending, expired and faulted work. A driver failure poisons the group.
    pub fn try_complete(
        &mut self,
        accept: impl FnOnce() -> bool,
    ) -> Result<Option<GroupCompletion>, Error> {
        if self.idle.is_some() {
            return Err(Error::Invalid("no pending group publication"));
        }
        let Some(slot) = self.exchange.response.take() else {
            if self.worker.as_ref().unwrap().is_finished() {
                return Err(Error::Faulted);
            }
            return Ok(None);
        };
        let slot = self.idle.insert(slot);
        if let Err(error) = std::mem::replace(&mut slot.result, Ok(())) {
            slot.group.fault();
            return Err(error);
        }
        if self.expired || !accept() {
            return Ok(Some(GroupCompletion::Discarded));
        }
        self.published = slot.group.complete_staged(super::Publication::Whole)?;
        Ok(Some(if self.published {
            GroupCompletion::Published
        } else {
            GroupCompletion::Retry
        }))
    }

    /// Only the last accepted frame is visible, until the next submission or reset.
    pub fn output(&self, node: usize, port: usize) -> Option<&[f32]> {
        if !self.published {
            return None;
        }
        self.idle.as_ref()?.group.output(node, port)
    }

    /// Reset only at an idle lifecycle boundary. False means still occupied.
    pub fn try_reset(&mut self) -> Result<bool, Error> {
        let Some(slot) = self.idle.as_mut() else {
            return Ok(false);
        };
        if slot.group.is_faulted() {
            return Err(Error::Faulted);
        }
        slot.group.reset();
        self.published = false;
        Ok(true)
    }

    /// The complete original frame after Retry. Copy before extracting the
    /// group. This includes unselected pixels even with compact device ingress.
    pub fn retry_input(&self) -> Option<AlgorithmInput<'_>> {
        let slot = self.idle.as_ref()?;
        if !slot.group.uses_standalone() {
            return None;
        }
        if let Some(frame) = &slot.detector {
            return Some(AlgorithmInput::U16(frame));
        }
        let io = &slot.group.prepared.as_ref()?.boundary;
        // CUDA pinned allocations are aligned for the original scalar type.
        Some(if io.raw {
            AlgorithmInput::U16(cast_slice(&io.input))
        } else {
            AlgorithmInput::F32(cast_slice(&io.input))
        })
    }

    /// After Retry, return the owner for ordinary sequential replay.
    /// Other states return the worker unchanged. This control-plane operation joins.
    pub fn into_retry_group(mut self) -> Result<CudaExecutionGroup, Self> {
        if !self
            .idle
            .as_ref()
            .is_some_and(|s| s.group.uses_standalone())
        {
            return Err(self);
        }
        let slot = self.idle.take().unwrap();
        self.stop();
        Ok(slot.group)
    }

    fn stop(&mut self) {
        self.exchange.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for CudaGroupWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaGraphBuilder, CudaGroupInput, CudaGroupNode, CudaGroupStage};

    #[cfg(target_os = "linux")]
    #[test]
    fn placement_precedes_work_and_leaves_owner_alone() {
        use rustix::thread::{CpuSet, sched_getaffinity};
        let before = sched_getaffinity(None).unwrap();
        let cpu = (0..CpuSet::MAX_CPU).find(|&i| before.is_set(i)).unwrap();
        spawn_worker(Some(cpu), move || {
            let actual = sched_getaffinity(None).unwrap();
            assert!(actual.is_set(cpu));
            assert_eq!(actual.count(), 1);
        })
        .unwrap()
        .join()
        .unwrap();
        assert_eq!(sched_getaffinity(None).unwrap(), before);
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        let error = spawn_worker(Some(CpuSet::MAX_CPU), move || {
            flag.store(true, Ordering::Release)
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(!ran.load(Ordering::Acquire));
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn stalled_then_failed_completion_overrides_expiry() {
        let nodes = [
            CudaGroupInput::External,
            CudaGroupInput::Link { node: 0, port: 0 },
        ]
        .into_iter()
        .enumerate()
        .map(|(index, input)| {
            let mut builder = CudaGraphBuilder::new(0).unwrap();
            let a = builder.input_f32(2).unwrap();
            let b = builder.ndarray_copy_f32(&a).unwrap();
            CudaGroupNode {
                stage: CudaGroupStage::Copy(Box::new(builder.build_host(a, b).unwrap())),
                inputs: vec![input],
                outputs: vec![index == 1],
            }
        })
        .collect();
        let group = CudaExecutionGroup::new(0, nodes).unwrap();
        // Hold the only slot outside the worker, then inject a completion
        // failure at the return mailbox. Never poison the real device.
        let mut worker = CudaGroupWorker::new(group).unwrap();
        let mut slot = worker.idle.take().unwrap();
        worker.expire();
        for _ in 0..256 {
            assert!(
                worker
                    .try_complete(|| panic!("ineligible completion"))
                    .unwrap()
                    .is_none()
            );
            assert!(!worker.try_submit(AlgorithmInput::F32(&[2.; 2])).unwrap());
            assert!(!worker.try_reset().unwrap());
        }
        slot.result = Err(Error::Faulted);
        worker.exchange.response.store(Some(slot));
        assert!(matches!(
            worker.try_complete(|| panic!("ineligible completion")),
            Err(Error::Faulted)
        ));
        assert!(worker.output(1, 0).is_none());
        assert!(matches!(worker.try_reset(), Err(Error::Faulted)));
        assert!(matches!(
            worker.try_submit(AlgorithmInput::F32(&[2.; 2])),
            Err(Error::Faulted)
        ));
    }
}
