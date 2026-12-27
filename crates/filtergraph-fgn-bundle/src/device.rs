//! Fixed-parameter device execution extension from filter-graph-ndarray.h.
use filtergraph_fgn::abi::{self, GroupNode};
use std::{ffi::c_void, panic::catch_unwind};

type Port = [u64; 2]; // device address and byte extent
type CopyDevice = unsafe extern "C" fn(u64, u64, u64, u64) -> i32;
type Submit = unsafe extern "C" fn(
    *mut c_void,
    u64,
    *const Port,
    u32,
    *const Port,
    u32,
    *mut filtergraph_fgn::DeviceMetadata,
    CopyDevice,
) -> i32;
#[repr(C)]
pub(super) struct Device {
    state: *mut c_void,
    submit: Submit,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    reset: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    abandon: Option<unsafe extern "C" fn(*mut c_void)>,
}

unsafe extern "C" fn copy(
    _: *mut c_void,
    stream: u64,
    inputs: *const Port,
    n: u32,
    outputs: *const Port,
    m: u32,
    _: *mut filtergraph_fgn::DeviceMetadata,
    transfer: CopyDevice,
) -> i32 {
    if n != 1 || m != 1 || inputs.is_null() || outputs.is_null() || stream == 0 {
        return -abi::EINVAL;
    }
    // SAFETY: the host supplied a single initialized span in each array.
    let ([src, bytes], [dst, len]) = unsafe { (*inputs, *outputs) };
    if bytes != len
        || bytes == 0
        || src.checked_add(bytes).is_none()
        || dst.checked_add(bytes).is_none()
        || bytes % 4 != 0
        || src == 0
        || dst == 0
    {
        return -abi::EINVAL;
    }
    // SAFETY: the host admits disjoint ranges and retains them until completion.
    unsafe { transfer(stream, dst, src, bytes) }
}

#[cfg(feature = "cuda")]
pub(super) trait Operation {
    fn reset(&mut self) -> i32 {
        0
    }
    fn abandon(&mut self) {}
    /// # Safety
    /// All device spans must be valid and held through stream completion.
    unsafe fn run(
        &mut self,
        stream: u64,
        inputs: &[Port],
        outputs: &[Port],
        source: *mut filtergraph_fgn::DeviceMetadata,
    ) -> i32;
}
#[cfg(feature = "cuda")]
impl Device {
    pub(super) fn resident<T: Operation + Send + 'static>(operation: T) -> Self {
        unsafe extern "C" fn submit<T: Operation>(
            state: *mut c_void,
            stream: u64,
            inputs: *const Port,
            n: u32,
            outputs: *const Port,
            m: u32,
            source: *mut filtergraph_fgn::DeviceMetadata,
            _: CopyDevice,
        ) -> i32 {
            if state.is_null()
                || source.is_null()
                || inputs.is_null()
                || outputs.is_null()
                || stream == 0
                || n == 0
                || m == 0
            {
                return -abi::EINVAL;
            }
            catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: preparation paired the callbacks with this exact T.
                // The host serializes calls, lends initialized port tables and
                // retains their device ranges until the pool stream drains.
                unsafe {
                    (&mut *state.cast::<T>()).run(
                        stream,
                        std::slice::from_raw_parts(inputs, n as usize),
                        std::slice::from_raw_parts(outputs, m as usize),
                        source,
                    )
                }
            }))
            .unwrap_or(-5)
        }
        unsafe extern "C" fn reset<T: Operation>(state: *mut c_void) -> i32 {
            // SAFETY: the host serializes resets with submissions and destruction.
            catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                (&mut *state.cast::<T>()).reset()
            }))
            .unwrap_or(-abi::EFAULT)
        }
        unsafe extern "C" fn abandon<T: Operation>(state: *mut c_void) {
            // SAFETY: rejection runs on the serialized owner thread.
            unsafe { (&mut *state.cast::<T>()).abandon() }
        }
        unsafe extern "C" fn destroy<T>(state: *mut c_void) {
            // SAFETY: after quiescence the host releases this exact box once.
            drop(unsafe { Box::from_raw(state.cast::<T>()) });
        }
        Self {
            state: Box::into_raw(Box::new(operation)).cast(),
            submit: submit::<T>,
            destroy: Some(destroy::<T>),
            reset: Some(reset::<T>),
            abandon: Some(abandon::<T>),
        }
    }
}

#[cfg(feature = "cuda")]
impl Operation for filtergraph_cuda::DevicePixelValidity {
    unsafe fn run(
        &mut self,
        stream: u64,
        inputs: &[Port],
        outputs: &[Port],
        _: *mut filtergraph_fgn::DeviceMetadata,
    ) -> i32 {
        let ([[src, n]], [[dst, m]]) = (inputs, outputs) else {
            return -abi::EINVAL;
        };
        if *m > u32::MAX as u64 || *n != 4 * *m {
            return -abi::EINVAL;
        }
        // SAFETY: the host retains both validated ranges through completion.
        unsafe { self.submit(stream, *src, *dst, *m as u32) }.map_or(-5, |()| 0)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn spa_fgn_prepare_device_v2(node: *const GroupNode, out: *mut Device) -> i32 {
    if node.is_null() || out.is_null() {
        return -abi::EINVAL;
    }
    // SAFETY: native admission lends one initialized node description.
    let node = unsafe { &*node };
    if node.instance.is_null() || node.inputs.is_null() || node.outputs.is_null() {
        return -abi::EINVAL;
    }
    let result = catch_unwind(|| {
        let registry = super::filtergraph_algorithm_registry()?;
        match registry.descriptor_name(node.descriptor)?.to_bytes() {
            b"ndarray-copy-f32" if node.n_inputs == 1 && node.n_outputs == 1 => Some(Device {
                state: std::ptr::null_mut(),
                submit: copy,
                destroy: None,
                reset: None,
                abandon: None,
            }),
            #[cfg(feature = "cuda")]
            b"pixel-validity-f32" if node.n_inputs == 1 && node.n_outputs == 1 => Some(
                Device::resident(filtergraph_cuda::DevicePixelValidity::prepare().ok()?),
            ),
            // SAFETY: the registry owns the descriptor. The host supplies its
            // initialized instance and all ports at a quiescent boundary.
            _ => unsafe { super::prepare_resident(node) },
        }
    });
    let Ok(Some(device)) = result else {
        return -abi::ENOTSUP;
    };
    // SAFETY: the host supplies writable storage for one device table.
    unsafe { out.write(device) };
    0
}
