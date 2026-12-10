use crate::{
    Error,
    driver::{DeviceBuffer, PinnedHostBuffer, Stream, memcpy_htod_async, pinned},
};
use cuda_core::bytemuck::{NoUninit, cast_slice};
use std::sync::Arc;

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
