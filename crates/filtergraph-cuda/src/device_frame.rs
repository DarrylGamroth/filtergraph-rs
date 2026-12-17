//! Transport-neutral device views for algorithms with specialized admission.
use crate::{
    Error,
    driver::{DeviceBuffer, Stream},
};
use cuda_bindings as cuda;
use cuda_core::IntoResult;

/// One externally owned set of device address/byte-count pairs.
pub struct DeviceFrame<'a> {
    stream: cuda::CUstream,
    inputs: &'a [[u64; 2]],
    outputs: &'a [[u64; 2]],
}

impl<'a> DeviceFrame<'a> {
    /// # Safety
    /// The caller supplies live, read-only inputs, disjoint writable outputs and an exclusive stream
    /// in the current CUDA context. Retain all resources through stream drain,
    /// even after a failed submission. A missing camera is represented by [0,0].
    pub unsafe fn new(
        stream: u64,
        inputs: &'a [[u64; 2]],
        outputs: &'a [[u64; 2]],
    ) -> Result<Self, Error> {
        if stream == 0
            || inputs
                .iter()
                .filter(|p| **p != [0, 0])
                .chain(outputs)
                .any(|&[ptr, len]| ptr == 0 || len == 0 || ptr.checked_add(len).is_none())
        {
            return Err(Error::Invalid("invalid external device range"));
        }
        Ok(Self {
            stream: stream as cuda::CUstream,
            inputs,
            outputs,
        })
    }
    pub(crate) fn check(
        &self,
        owner: &Stream,
        input: &[usize],
        output: &[usize],
    ) -> Result<(), Error> {
        let mut current = std::ptr::null_mut();
        // SAFETY: the driver writes one handle into local storage.
        unsafe { cuda::cuCtxGetCurrent(&mut current) }.result()?;
        if current != owner.context().cu_ctx()
            || !self
                .inputs
                .iter()
                .map(|p| p[1])
                .eq(input.iter().map(|&n| n as u64))
            || !self
                .outputs
                .iter()
                .map(|p| p[1])
                .eq(output.iter().map(|&n| n as u64))
        {
            return Err(Error::Invalid("device frame context or extent"));
        }
        Ok(())
    }
    pub(crate) fn present(&self, index: usize) -> bool {
        self.inputs.get(index).is_some_and(|p| p[0] != 0)
    }
    pub(crate) fn input_bytes(&self) -> u64 {
        self.inputs.first().map_or(0, |p| p[1])
    }
    pub(crate) fn load<T>(&self, i: usize, dst: &DeviceBuffer<T>) -> Result<(), Error> {
        self.load_range(i, dst.cu_deviceptr(), dst.len() * size_of::<T>())
    }
    pub(crate) fn load_range(&self, i: usize, dst: u64, bytes: usize) -> Result<(), Error> {
        let [src, len] = self.inputs[i];
        if len < bytes as u64 {
            return Err(Error::Invalid("short device input"));
        }
        // SAFETY: the checked external source and private destination remain live
        // until the stream wait. No device addresses become host references.
        unsafe { cuda::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream) }.result()?;
        Ok(())
    }
    pub(crate) fn status(
        &self,
        i: usize,
        word: &mut crate::driver::PinnedHostBuffer<u32>,
    ) -> Result<u8, Error> {
        // SAFETY: admission established the one-byte source. The replay
        // retains its pinned status word through drain, including on failure.
        unsafe {
            cuda::cuMemcpyDtoHAsync_v2(word.as_mut_ptr().cast(), self.inputs[i][0], 1, self.stream)
        }
        .result()?;
        self.wait()?;
        Ok(word[0].to_ne_bytes()[0])
    }
    pub(crate) fn wait(&self) -> Result<(), Error> {
        // SAFETY: construction requires an exclusive live stream.
        unsafe { cuda::cuStreamSynchronize(self.stream) }.result()?;
        Ok(())
    }
    pub(crate) fn publish(&self, i: usize, src: u64) -> Result<(), Error> {
        let [dst, bytes] = self.outputs[i];
        // SAFETY: each caller checked exact output extents before execution.
        // The host drains the borrowed stream before publication or reuse.
        unsafe { cuda::cuMemcpyDtoDAsync_v2(dst, src, bytes as usize, self.stream) }.result()?;
        Ok(())
    }
}

impl DeviceFrame<'_> {
    pub(crate) fn elements(&self, i: usize) -> usize {
        self.inputs.get(i).map_or(0, |p| p[1] as usize / 4)
    }

    /// Process independent arrivals, copying only a newly published command.
    ///
    /// # Safety
    /// Retain the controller and all loans through stream drain on every return.
    pub unsafe fn dual(
        &self,
        owner: &mut crate::DeviceDual,
        samples: [Option<filtergraph_algorithms::SampleMetadata>; 2],
    ) -> Result<Option<filtergraph_algorithms::SampleMetadata>, Error> {
        owner.process(self, samples)
    }
}

/// Sensors with independent validity, pair or block-admission protocols.
pub enum DeviceSensor {
    /// Complete calibrated Shack-Hartmann frame.
    Image(Box<crate::CudaShackHartmannImage>),
    /// Rolling labeled exposure difference.
    Chop(Box<crate::CudaChoppedImageDifference>),
    /// Selected, validity-gated dark-hole pixels.
    Residual(Box<crate::CudaSccPixelResidual>),
    /// Conditional publication on a complete detector acquisition.
    Readout(Box<crate::DeviceReadout>),
}

impl DeviceFrame<'_> {
    /// Run a sensor on the borrowed device operands.
    ///
    /// # Safety
    /// Retain the sensor and loans until the borrowed stream drains, including
    /// after errors. Validity inputs must contain only canonical 0 or 1 bytes.
    pub unsafe fn sensor(
        &self,
        sensor: &mut DeviceSensor,
        sample: Option<filtergraph_algorithms::SampleMetadata>,
    ) -> Result<filtergraph_algorithms::AlgorithmProcessResult, Error> {
        match sensor {
            DeviceSensor::Image(d) => d.process_device(self)?,
            DeviceSensor::Chop(d) => d.process_device(self, sample)?,
            DeviceSensor::Residual(d) => d.process_device(self)?,
            DeviceSensor::Readout(d) => return d.process(self, sample),
        }
        Ok(filtergraph_algorithms::AlgorithmProcessResult::complete())
    }
}
