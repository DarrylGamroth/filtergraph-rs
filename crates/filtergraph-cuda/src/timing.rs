//! Optional event pair for one synchronous graph replay per host dispatch.
use cuda_bindings as cuda;
use cuda_core::{Context, Event, IntoResult, Stream};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::{cell::Cell, sync::Arc};

/// An owned timing pair. Only the graph can record it. A retained sample
/// prevents re-recording while a different thread reads the timestamps.
pub struct Events {
    start: Event,
    end: Event,
    steps: Vec<[Event; 2]>,
    layout: u64,
    host: [AtomicU64; 3],
}

enum Scope {
    Idle,
    Armed,
    Recorded(Arc<Events>),
    Ambiguous,
}

thread_local! {
    // FGN brackets the call on its own thread. Never hold a borrowed CUDA handle.
    static SCOPE: Cell<Scope> = const { Cell::new(Scope::Idle) };
}

/// Arm the next synchronous host dispatch on this thread.
pub fn begin_replay_timing() {
    SCOPE.set(Scope::Armed);
}

/// Return the completed replay duration in nanoseconds. Never wait for a stream.
/// The caller must restore its previous CUDA context after this call.
pub fn finish_replay_timing() -> Option<u64> {
    read_replay_timing(take_replay_timing()?)
}

/// End the dispatch scope on its original thread without calling CUDA.
pub fn take_replay_timing() -> Option<Arc<Events>> {
    match SCOPE.replace(Scope::Idle) {
        Scope::Recorded(events) => Some(events),
        _ => None,
    }
}

/// Consume a retained pair on the reader thread. As for synchronous
/// collection, the caller must restore the previous CUDA context.
pub fn read_replay_timing(events: Arc<Events>) -> Option<u64> {
    read_replay_spans(events, &mut [])
}

/// Consume a sample. The optional output contains the step count, prefix width
/// or a tagged fusion mask, three host CLOCK_MONOTONIC timestamps, then device offsets in ns
/// (setup, readback and each step). Empty output requests only the duration.
pub fn read_replay_spans(events: Arc<Events>, out: &mut [u64]) -> Option<u64> {
    let mut ms = 0.0;
    // Event::query calls Context::check_err and can consume a pending
    // controller error on the reader thread. Use the driver directly.
    // SAFETY: the pair retains its context and both handles. The graph
    // recorded them on one stream and cannot re-record until we release it.
    unsafe {
        cuda::cuCtxSetCurrent(events.end.context().cu_ctx())
            .result()
            .ok()?;
        cuda::cuEventQuery(events.end.cu_event()).result().ok()?;
        cuda::cu_event_elapsed_time(&mut ms, events.start.cu_event(), events.end.cu_event())
            .result()
            .ok()?;
    }
    let ns = nanos(ms)?;
    if out.is_empty() {
        return Some(ns);
    }
    out[0] = 0;
    if !events.steps.is_empty() {
        let dst = out.get_mut(..5 + 2 * events.steps.len())?;
        dst[0] = (events.steps.len() - 2) as u64;
        dst[1] = events.layout;
        for (stamp, cell) in events.host.iter().zip(&mut dst[2..5]) {
            *cell = stamp.load(Relaxed);
        }
        for (event, cell) in events.steps.iter().flatten().zip(&mut dst[5..]) {
            // SAFETY: The end event follows the graph join. The token
            // prevents another launch of this instrumented executable.
            unsafe {
                cuda::cu_event_elapsed_time(&mut ms, events.start.cu_event(), event.cu_event())
            }
            .result()
            .ok()?;
            *cell = nanos(ms)?.min(ns);
        }
    }
    Some(ns)
}

fn nanos(ms: f32) -> Option<u64> {
    (0.0..=10_000.0)
        .contains(&ms)
        .then(|| (f64::from(ms) * 1e6).round() as u64)
}

impl Events {
    pub(crate) fn prepare(context: &Arc<Context>) -> Option<Arc<Self>> {
        if !matches!(
            std::env::var("PIPEWIREAO_TRACE_GPU").as_deref(),
            Ok("1" | "algorithms")
        ) {
            return None;
        }
        let flags = Some(cuda::CUevent_flags_enum_CU_EVENT_DEFAULT);
        Some(Arc::new(Self {
            steps: Vec::new(),
            layout: 1,
            host: Default::default(),
            start: context.new_event_with_flags(flags).ok()?,
            end: context.new_event_with_flags(flags).ok()?,
        }))
    }

    pub(crate) fn prepare_steps(
        context: &Arc<Context>,
        count: usize,
        layout: u64,
    ) -> Option<Arc<Self>> {
        if std::env::var("PIPEWIREAO_TRACE_GPU").as_deref() != Ok("algorithms")
            || count > 64
            || layout == 0
        {
            return None;
        }
        let mut events = Self::prepare(context)?;
        let unique = Arc::get_mut(&mut events)?;
        unique.layout = layout;
        let event = || {
            context
                .new_event_with_flags(Some(cuda::CUevent_flags_enum_CU_EVENT_DEFAULT))
                .ok()
        };
        for _ in 0..count + 2 {
            unique.steps.push([event()?, event()?]);
        }
        Some(events)
    }

    pub(crate) fn mark(
        &self,
        stream: &Stream,
        step: usize,
        edge: usize,
    ) -> Result<(), cuda_core::DriverError> {
        // SAFETY: Same-context events retained alongside the executable.
        // EXTERNAL keeps the event as a timed node during stream capture.
        unsafe {
            cuda::cuEventRecordWithFlags(
                self.steps[step][edge].cu_event(),
                stream.cu_stream(),
                cuda::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL,
            )
        }
        .result()
    }

    pub(crate) fn stamp(&self, index: usize) {
        #[cfg(target_os = "linux")]
        if !self.steps.is_empty() {
            use rustix::time::{ClockId, clock_gettime};
            let t = clock_gettime(ClockId::Monotonic);
            self.host[index].store(t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64, Relaxed);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = index;
    }

    fn record(event: &Event, stream: &Stream) -> bool {
        // Avoid consuming pending controller errors here too. Graph::launch
        // has already bound the stream's context on the dispatch thread.
        // SAFETY: the graph owns the stream and its same-context events.
        unsafe { cuda::cuEventRecord(event.cu_event(), stream.cu_stream()) }
            .result()
            .is_ok()
    }

    pub(crate) fn start(self: &Arc<Self>, stream: &Stream) -> bool {
        match SCOPE.replace(Scope::Idle) {
            Scope::Idle => false,
            Scope::Armed => {
                SCOPE.set(Scope::Ambiguous);
                // Graph launches are serialized. Only this owner can lend
                // another reference, so a unique pair stays ours until stop.
                Arc::strong_count(self) == 1 && Self::record(&self.start, stream)
            }
            // More than one replay cannot be described by a single pair.
            _ => {
                SCOPE.set(Scope::Ambiguous);
                false
            }
        }
    }

    pub(crate) fn stop(self: &Arc<Self>, stream: &Stream) {
        if Self::record(&self.end, stream) {
            SCOPE.set(Scope::Recorded(self.clone()));
        }
    }
}

pub(crate) fn synchronized() {
    let scope = SCOPE.replace(Scope::Idle);
    if let Scope::Recorded(events) = &scope {
        events.stamp(2);
    }
    SCOPE.set(scope);
}

#[test]
#[ignore = "requires a CUDA device and PIPEWIREAO_TRACE_GPU=1"]
fn profiling_preserves_deferred_controller_errors() {
    let context = Context::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let events = Events::prepare(&context).unwrap();
    begin_replay_timing();
    assert!(events.start(&stream));
    events.stop(&stream);
    stream.synchronize().unwrap();
    let token = take_replay_timing().unwrap();
    let code = cuda::cudaError_enum_CUDA_ERROR_INVALID_VALUE;
    context.record_err::<()>(Err(cuda_core::DriverError(code)));
    let read = std::thread::spawn(move || read_replay_timing(token));
    let duration = read.join().unwrap();
    assert_eq!(context.check_err().unwrap_err().0, code);
    assert!(duration.is_some());

    context.record_err::<()>(Err(cuda_core::DriverError(code)));
    begin_replay_timing();
    assert!(events.start(&stream));
    events.stop(&stream);
    assert_eq!(context.check_err().unwrap_err().0, code);
    assert!(take_replay_timing().is_some());
}
