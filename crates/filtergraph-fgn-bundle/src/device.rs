//! Optional stateless device execution extension from filter-graph-ndarray.h.
use filtergraph_fgn::abi::Descriptor;
use std::ffi::c_void;
type CopyDevice = unsafe extern "C" fn(u64, u64, u64, u32) -> i32;
type Submit = unsafe extern "C" fn(*mut c_void, u64, u64, u64, u32, u32, CopyDevice) -> i32;
#[repr(C)]
struct Device {
    state: *mut c_void,
    submit: Submit,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

unsafe extern "C" fn copy(
    _: *mut c_void,
    stream: u64,
    src: u64,
    dst: u64,
    n: u32,
    m: u32,
    transfer: CopyDevice,
) -> i32 {
    if n != m || n == 0 || n % 4 != 0 {
        return -22;
    }
    // SAFETY: the host admits disjoint ranges and retains them until completion.
    unsafe { transfer(stream, dst, src, n) }
}

#[cfg(feature = "cuda")]
mod validity {
    use super::*;
    use filtergraph_cuda::DevicePixelValidity;
    unsafe extern "C" fn submit(
        state: *mut c_void,
        stream: u64,
        src: u64,
        dst: u64,
        n: u32,
        m: u32,
        _: CopyDevice,
    ) -> i32 {
        if m.checked_mul(4) != Some(n) {
            return -22;
        }
        std::panic::catch_unwind(|| {
            // SAFETY: prepare allocated this kernel. The host validates the
            // negotiated buffers and holds the device loans through completion.
            unsafe { (&*state.cast::<DevicePixelValidity>()).submit(stream, src, dst, m) }
                .map_or(-5, |()| 0)
        })
        .unwrap_or(-5)
    }
    unsafe extern "C" fn destroy(state: *mut c_void) {
        // SAFETY: the host releases the prepared state once after quiescence.
        drop(unsafe { Box::from_raw(state.cast::<DevicePixelValidity>()) });
    }
    pub(super) fn prepare() -> Option<Device> {
        Some(Device {
            state: Box::into_raw(Box::new(DevicePixelValidity::prepare().ok()?)).cast(),
            submit,
            destroy: Some(destroy),
        })
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn spa_fgn_prepare_device_v1(
    descriptor: *const Descriptor,
    out: *mut Device,
) -> i32 {
    if descriptor.is_null() || out.is_null() {
        return -22;
    }
    let result = std::panic::catch_unwind(|| {
        let registry = super::filtergraph_algorithm_registry()?;
        match registry.descriptor_name(descriptor)?.to_bytes() {
            b"ndarray-copy-f32" => Some(Device {
                state: std::ptr::null_mut(),
                submit: copy,
                destroy: None,
            }),
            #[cfg(feature = "cuda")]
            b"pixel-validity-f32" => validity::prepare(),
            _ => None,
        }
    });
    let Ok(Some(device)) = result else {
        return -95;
    };
    // SAFETY: the host supplies writable storage for one device table.
    unsafe { out.write(device) };
    0
}
