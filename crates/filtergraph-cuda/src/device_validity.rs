//! Device-only execution of the same CUDA Oxide operation as the graph builder.
use crate::{
    Error,
    driver::{Function, kernel_arg, kernel_slice, kernel_stream, load_kernels},
    graph::operations::{THREADS, grid},
};
use cuda_bindings as cuda;
use cuda_core::IntoResult;

/// Prepared Float32 validity kernel borrowing an external stream at submission.
pub struct DevicePixelValidity(Function);

impl DevicePixelValidity {
    /// Load the kernel in the current primary context during graph preparation.
    pub fn prepare() -> Result<Self, Error> {
        let mut device = 0;
        // SAFETY: the driver writes the current ordinal to this local integer.
        unsafe { cuda::cuCtxGetDevice(&mut device) }.result()?;
        let stream = kernel_stream(device as usize)?;
        Ok(Self(
            load_kernels(&stream)?.load_function("detector_pixel_validity")?,
        ))
    }

    /// Submit without synchronizing or transferring either payload.
    ///
    /// # Safety
    /// The stream and disjoint aligned ranges must belong to the prepared context.
    /// Keep the kernel, stream, input Float32s and output bytes live until completion.
    pub unsafe fn submit(&self, stream: u64, src: u64, dst: u64, count: u32) -> Result<(), Error> {
        if count == 0 || stream == 0 || src == 0 || src % 4 != 0 || dst == 0 {
            return Err(Error::Invalid("invalid device validity loan"));
        }
        let n = u64::from(count);
        let slices = [kernel_slice::<f32>(src, n), kernel_slice::<u8>(dst, n)];
        let mut args = slices
            .each_ref()
            .map(|pair| pair.each_ref().map(kernel_arg));
        // SAFETY: the ABI matches Operation::Validity. CUDA copies the argument
        // values during submission. The caller retains all device resources.
        unsafe {
            cuda::cuLaunchKernel(
                self.0.cu_function(),
                grid(n).0,
                1,
                1,
                THREADS,
                1,
                1,
                0,
                stream as cuda::CUstream,
                args.as_flattened_mut().as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .result()?;
        Ok(())
    }
}
