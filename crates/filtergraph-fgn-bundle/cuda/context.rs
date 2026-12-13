use super::adapter::Failure;
use cuda_bindings as cuda;
use std::{
    fmt,
    io::{self, Write},
    ptr::null_mut,
};

// CUDA Oxide binds its context with cuCtxSetCurrent. Save the calling
// thread's context around a whole device operation, including destructors.
struct SavedContext(cuda::CUcontext);

impl SavedContext {
    fn save() -> Result<Self, cuda::CUresult> {
        let mut current = null_mut();
        // SAFETY: The driver writes a handle to valid local storage.
        check(unsafe { cuda::cuCtxGetCurrent(&mut current) })?;
        Ok(Self(current))
    }

    fn set_current(&self) -> Result<(), cuda::CUresult> {
        // SAFETY: The caller owns the saved context. We restore it on the same
        // thread without dereferencing the handle. A null handle clears it.
        check(unsafe { cuda::cuCtxSetCurrent(self.0) })
    }

    fn restore(self) -> Result<(), cuda::CUresult> {
        self.set_current()?;
        std::mem::forget(self);
        Ok(())
    }
}

impl Drop for SavedContext {
    fn drop(&mut self) {
        let _ = self.set_current();
    }
}

fn check(status: cuda::CUresult) -> Result<(), cuda::CUresult> {
    if status == cuda::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(status)
    }
}

pub(super) fn preserve<T>(operation: impl FnOnce() -> Result<T, Failure>) -> Result<T, Failure> {
    let context = SavedContext::save().map_err(|_| Failure::Device)?;
    let result = operation();
    context.restore().map_err(|_| Failure::Device)?;
    result
}

fn report(message: fmt::Arguments<'_>) {
    let _ = writeln!(io::stderr().lock(), "filtergraph-cuda: {message}");
}

pub(super) struct Device<T>(Option<T>);

impl<T> Device<T> {
    pub(super) fn capture(
        prepare: impl FnOnce() -> Result<T, filtergraph_cuda::Error>,
    ) -> Result<Box<Self>, Failure> {
        if let Some(error) = cuda::cuda_driver_load_error() {
            report(format_args!("{error}"));
            return Err(Failure::Device);
        }
        let context = match SavedContext::save() {
            Err(cuda::cudaError_enum_CUDA_ERROR_NOT_INITIALIZED) => {
                // SAFETY: The CUDA driver requires flags to be zero.
                check(unsafe { cuda::cuInit(0) }).and_then(|()| SavedContext::save())
            }
            previous => previous,
        }
        .map_err(|status| {
            report(format_args!(
                "could not save the current CUDA context (driver status {status})"
            ));
            Failure::Device
        })?;
        let prepared = prepare()
            .map(|device| Box::new(Self(Some(device))))
            .map_err(|error| {
                report(format_args!("could not prepare the CUDA device: {error}"));
                Failure::from(error)
            });
        context.restore().map_err(|status| {
            report(format_args!(
                "could not restore the current CUDA context (driver status {status})"
            ));
            Failure::Device
        })?;
        prepared
    }

    pub(super) fn get(&self) -> &T {
        self.0.as_ref().unwrap()
    }

    pub(super) fn get_mut(&mut self) -> &mut T {
        self.0.as_mut().unwrap()
    }

    pub(super) fn into_inner(mut self) -> T {
        self.0.take().unwrap()
    }
}

impl<T> Drop for Device<T> {
    fn drop(&mut self) {
        let Some(value) = self.0.take() else {
            return;
        };
        let Ok(_context) = SavedContext::save() else {
            // If the driver cannot report the current context, retain the
            // device resources instead of risking a context switch on teardown.
            std::mem::forget(value);
            return;
        };
        drop(value);
    }
}
