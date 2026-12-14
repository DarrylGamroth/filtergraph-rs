use crate::{
    Error,
    driver::{DeviceBuffer, PinnedHostBuffer, Stream, memcpy_htod_async, pinned},
    graph::byte_extent,
};
use cuda_core::bytemuck::{NoUninit, cast_slice};
use filtergraph_algorithms::DetectorReadoutPlan;
use std::sync::Arc;

/// Full detector storage in acquisition order, with a writable region for each block.
pub(crate) struct FrameInput {
    stream: Arc<Stream>,
    host: PinnedHostBuffer<f32>,
    device: DeviceBuffer<f32>,
    block_elements: usize,
    blocks: usize,
}

impl FrameInput {
    pub(crate) fn new(
        stream: &Arc<Stream>,
        block_elements: usize,
        blocks: usize,
    ) -> Result<Self, Error> {
        let elements = block_elements
            .checked_mul(blocks)
            .ok_or(Error::Invalid("detector frame extent overflow"))?;
        byte_extent::<f32>(elements)?;
        Ok(Self {
            stream: stream.clone(),
            host: pinned(stream.context(), block_elements)?,
            device: DeviceBuffer::zeroed(stream, elements)?,
            block_elements,
            blocks,
        })
    }

    pub(crate) fn block_elements(&self) -> usize {
        self.block_elements
    }

    pub(crate) fn buffer(&self) -> &DeviceBuffer<f32> {
        &self.device
    }

    pub(crate) fn block_device_address(&self, ordinal: usize) -> Result<u64, Error> {
        if ordinal >= self.blocks {
            return Err(Error::Invalid(
                "block ordinal exceeds the prepared detector frame",
            ));
        }
        let offset = ordinal * self.block_elements * size_of::<f32>();
        Ok(self.device.cu_deviceptr() + offset as u64)
    }

    /// Upload into the final acquisition-order range, retaining pinned storage
    /// until completion. Owners keep the allocation alive after a driver error.
    pub(crate) fn upload(&mut self, ordinal: usize, block: &[f32]) -> Result<(), Error> {
        let address = self.block_device_address(ordinal)?;
        if block.len() != self.block_elements {
            return Err(Error::Invalid(
                "input block extent differs from preparation",
            ));
        }
        self.host.as_mut_slice().copy_from_slice(block);
        // SAFETY: The checked ordinal and extent identify one whole range in
        // the retained device allocation. Synchronization gates host reuse.
        let transfer =
            unsafe { memcpy_htod_async(address, self.host.as_ptr(), block.len(), &self.stream) };
        self.stream.synchronize()?;
        Ok(transfer?)
    }
}

/// Convert a row-major detector index to its position in acquisition storage.
pub(crate) fn acquisition_indices(readout: &DetectorReadoutPlan) -> Vec<usize> {
    let mut inverse = vec![0; readout.detector_elements()];
    for (index, &detector_index) in readout.detector_indices().iter().enumerate() {
        inverse[detector_index] = index;
    }
    inverse
}

/// The first eight bytes hold the block’s first element index in the calibration
/// plane or readout map. The UInt16 or FP32 payload follows at an aligned address.
pub(crate) struct BlockInput {
    host: PinnedHostBuffer<u8>,
    device: DeviceBuffer<u8>,
}

impl BlockInput {
    const HEADER: usize = size_of::<u64>();

    pub(crate) fn new(stream: &Arc<Stream>, payload_bytes: usize) -> Result<Self, Error> {
        let bytes = Self::HEADER
            .checked_add(payload_bytes)
            .ok_or(Error::Invalid("detector block upload size overflow"))?;
        Ok(Self {
            host: pinned(stream.context(), bytes)?,
            device: DeviceBuffer::zeroed(stream, bytes)?,
        })
    }

    pub(crate) fn stage<T: NoUninit>(&mut self, start: usize, values: &[T]) {
        let (offset, payload) = self.host.as_mut_slice().split_at_mut(Self::HEADER);
        offset.copy_from_slice(&(start as u64).to_le_bytes());
        payload.copy_from_slice(cast_slice(values));
    }

    pub(crate) fn offset_address(&self) -> u64 {
        self.device.cu_deviceptr()
    }

    pub(crate) fn payload_address(&self) -> u64 {
        self.device.cu_deviceptr() + Self::HEADER as u64
    }

    /// # Safety
    /// The captured graph must retain both allocations until all replays finish.
    /// Only stage the next block after the preceding transfer completes.
    pub(crate) unsafe fn enqueue(&self, stream: &Stream) -> Result<(), Error> {
        unsafe {
            memcpy_htod_async(
                self.device.cu_deviceptr(),
                self.host.as_ptr(),
                self.host.len(),
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{kernel_stream, memcpy_dtoh_async};
    use filtergraph_algorithms::DetectorReadoutRegion;

    #[test]
    fn opposed_readout_indices_invert_the_acquisition_permutation() {
        let readout = DetectorReadoutPlan::new(
            (4, 2),
            2,
            1,
            2,
            [
                DetectorReadoutRegion::new((0, 0), (1, 0), (0, 1)),
                DetectorReadoutRegion::new((3, 1), (-1, 0), (0, -1)),
            ],
        )
        .unwrap();
        assert_eq!(acquisition_indices(&readout), [0, 1, 4, 5, 7, 6, 3, 2]);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn frame_upload_writes_the_final_block_address() {
        let stream = kernel_stream(0).unwrap();
        let mut input = FrameInput::new(&stream, 3, 4).unwrap();
        assert!(input.block_device_address(4).is_err());
        assert_eq!(
            input.block_device_address(2).unwrap(),
            input.buffer().cu_deviceptr() + 24
        );
        assert!(input.upload(3, &[1.]).is_err());
        input.upload(2, &[2., 3., 4.]).unwrap();
        input.upload(0, &[1., 5., 8.]).unwrap();
        let mut host = pinned::<f32>(stream.context(), 12).unwrap();
        // SAFETY: The frame and host staging each hold twelve Float32 samples.
        unsafe {
            memcpy_dtoh_async(
                host.as_mut_ptr(),
                input.buffer().cu_deviceptr(),
                12,
                &stream,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(&*host, &[1., 5., 8., 0., 0., 0., 2., 3., 4., 0., 0., 0.]);
    }
}
