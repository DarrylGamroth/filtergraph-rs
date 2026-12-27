//! Synchronous device-only DMA-BUF loans for a dedicated PipeWireAO coordinator.
//! Never project these buffers as Rust slices. The peer owns RDMA registration
//! and must finish its accesses before the corresponding frame is admitted.
use crate::abi::SpaBuffer;
use filtergraph_algorithms::AlgorithmFormat;
use std::ffi::c_void;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr;

#[repr(C)]
struct Port {
    buffer: *mut SpaBuffer,
    bytes: u64,
    alignment: u32,
    address: u64,
    stream: u64,
}

// Resolve the existing host once on the preparation thread. A CPU-only
// plugin can still be built and loaded without a native RDMA SDK.
struct Api {
    new: unsafe extern "C" fn(*const u64, u32, *mut *mut c_void) -> i32,
    export: unsafe extern "C" fn(*mut c_void, u32) -> i32,
    begin: unsafe extern "C" fn(*mut c_void, *mut Port, u32, u32, bool) -> i32,
    finish: unsafe extern "C" fn(*mut c_void, bool) -> i32,
    destroy: unsafe extern "C" fn(*mut c_void) -> i32,
}

impl Api {
    fn load() -> io::Result<Self> {
        let host = libloading::os::unix::Library::this();
        let missing = |e| io::Error::new(io::ErrorKind::Unsupported, e);
        // SAFETY: PipeWireAO owns the process, outlives its plugins and exports
        // these signatures from pipewire/rdma.h. No symbol lookup in callbacks.
        unsafe {
            Ok(Self {
                new: *host.get(b"pw_rdma_pool_new").map_err(missing)?,
                export: *host.get(b"pw_rdma_pool_export").map_err(missing)?,
                begin: *host.get(b"pw_rdma_begin_stream").map_err(missing)?,
                finish: *host.get(b"pw_rdma_finish").map_err(missing)?,
                destroy: *host.get(b"pw_rdma_pool_destroy").map_err(missing)?,
            })
        }
    }
}

fn check(code: i32) -> io::Result<i32> {
    if code < 0 {
        Err(io::Error::from_raw_os_error(-code))
    } else {
        Ok(code)
    }
}

/// Prepared port extents and device allocations. Explicitly close after peer
/// deregistration. Dropping an open pool leaks it to avoid freeing live DMA.
#[must_use]
pub struct RdmaPool {
    api: Api,
    handle: *mut c_void,
    ports: Vec<Port>,
    addresses: Vec<u64>,
    inputs: usize,
}

impl RdmaPool {
    /// Prepare one or more rotating sets of allocations in the current primary context.
    pub fn new(
        inputs: &[AlgorithmFormat],
        outputs: &[AlgorithmFormat],
        capacities: &[u64],
    ) -> io::Result<Self> {
        if inputs.is_empty()
            || outputs.is_empty()
            || inputs.len() + outputs.len() > capacities.len()
            || capacities.len() > 4096
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let ports: Vec<_> = inputs
            .iter()
            .chain(outputs)
            .map(|f| {
                let bytes = f
                    .elements()
                    .checked_mul(f.element_type().size())
                    .and_then(|n| u64::try_from(n).ok())
                    .ok_or(io::ErrorKind::InvalidInput)?;
                Ok(Port {
                    buffer: ptr::null_mut(),
                    bytes,
                    alignment: f.element_type().size() as u32,
                    address: 0,
                    stream: 0,
                })
            })
            .collect::<io::Result<_>>()?;
        // Loans select slots by descriptor. The native host checks the actual
        // pairing at frame admission, so do not assume a fixed slot order.
        let largest = capacities.iter().copied().max().unwrap_or(0);
        if ports.iter().any(|port| port.bytes > largest) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut pool = Self {
            api: Api::load()?,
            handle: ptr::null_mut(),
            addresses: vec![0; ports.len()],
            ports,
            inputs: inputs.len(),
        };
        // SAFETY: sizes and result storage are live for this synchronous call.
        check(unsafe {
            (pool.api.new)(
                capacities.as_ptr(),
                capacities.len() as u32,
                &mut pool.handle,
            )
        })?;
        Ok(pool)
    }

    /// Duplicate a zero-based allocation descriptor for the peer.
    pub fn export(&self, index: u32) -> io::Result<OwnedFd> {
        // SAFETY: the pool is live or null and export returns a new owned fd.
        let fd = check(unsafe { (self.api.export)(self.handle, index) })?;
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// Execute on device addresses, inputs first. Return false to discard.
    /// A failed finish requires quarantine of all loans until teardown.
    ///
    /// # Safety
    /// Lend valid, exclusive, format-matched SPA buffers and nested storage until
    /// return. Signal completion only after the peer stopped accessing the frame.
    /// Submit all work on the supplied nonblocking CUDA stream or join it there
    /// before returning. Never retain the borrowed stream or addresses.
    pub unsafe fn process(
        &mut self,
        buffers: &[*mut SpaBuffer],
        peer_complete: bool,
        execute: impl FnOnce(u64, &[u64], &[u64]) -> bool,
    ) -> io::Result<bool> {
        if buffers.len() != self.ports.len() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        for (port, buffer) in self.ports.iter_mut().zip(buffers) {
            port.buffer = *buffer;
        }
        // SAFETY: the caller guarantees the buffer loans and the checked counts cover ports.
        check(unsafe {
            (self.api.begin)(
                self.handle,
                self.ports.as_mut_ptr(),
                self.inputs as u32,
                (self.ports.len() - self.inputs) as u32,
                peer_complete,
            )
        })?;
        for (address, port) in self.addresses.iter_mut().zip(&self.ports) {
            *address = port.address;
        }
        let (inputs, outputs) = self.addresses.split_at(self.inputs);
        let result = catch_unwind(AssertUnwindSafe(|| {
            execute(self.ports[0].stream, inputs, outputs)
        }));
        // SAFETY: exactly one finish per successful begin, including on callback panic.
        let status = unsafe { (self.api.finish)(self.handle, matches!(result, Ok(true))) };
        // A transport fault requires quarantine even if the executor panicked.
        check(status)?;
        Ok(result.unwrap_or_else(|err| resume_unwind(err)))
    }

    /// Install this pool while loading the stock ndarray filter chain with
    /// either `pipewireao.ndarray.staged-rdma = true` for host callbacks or
    /// `pipewireao.ndarray.device-rdma = true` for device callbacks.
    /// Export producer slots before attaching the pool. The synchronous module takes
    /// an exclusive loan until destruction. The context entry is temporary.
    ///
    /// # Safety
    /// Supply a live, exclusively controlled PipeWireAO context on its control
    /// thread. Keep it alive throughout `load`, including unwinding. The peer
    /// must complete DMA before queueing each loan for the loaded module.
    pub unsafe fn with_fgn_context<T>(
        &mut self,
        context: *mut c_void,
        load: impl FnOnce() -> T,
    ) -> io::Result<T> {
        use std::ffi::c_char;
        type Get = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
        type Set = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void) -> i32;
        if context.is_null() || self.handle.is_null() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let host = libloading::os::unix::Library::this();
        let missing = |e| io::Error::new(io::ErrorKind::Unsupported, e);
        let key = c"PipeWireAO:RDMA:Pool".as_ptr();
        // SAFETY: PipeWireAO exports these signatures from pipewire/context.h.
        // The caller owns the context and the key has static lifetime.
        let set = unsafe {
            let get = *host.get::<Get>(b"pw_context_get_object").map_err(missing)?;
            let set = *host.get::<Set>(b"pw_context_set_object").map_err(missing)?;
            if !get(context, key).is_null() {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
            check(set(context, key, self.handle))?;
            set
        };
        let result = catch_unwind(AssertUnwindSafe(load));
        // SAFETY: the context remains exclusive until this function returns.
        check(unsafe { set(context, key, ptr::null_mut()) })?;
        Ok(result.unwrap_or_else(|err| resume_unwind(err)))
    }

    /// Release the allocations after peer deregistration. Retry if quiescence failed.
    ///
    /// # Safety
    /// Stop all peer access and release every exported descriptor before closing.
    pub unsafe fn close(&mut self) -> io::Result<()> {
        if !self.handle.is_null() {
            // SAFETY: exclusive borrow and caller-provided peer quiescence.
            check(unsafe { (self.api.destroy)(self.handle) })?;
            self.handle = ptr::null_mut();
        }
        Ok(())
    }
}
