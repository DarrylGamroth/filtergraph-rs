use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn assemble_detector_frame_block(
    block: &[u32],
    detector_indices: &[u32],
    frame: &[DeviceAtomicU32],
    block_start: &[u64],
) {
    let index = thread::index_1d().get();
    if index < block.len()
        && let Some(packed) = packed_index(index, block_start, detector_indices.len())
    {
        // Copy binary32 encodings so all bits survive assembly.
        store_pixel(frame, detector_indices[packed] as usize, block[index]);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn calibrate_and_assemble_detector_block(
    raw: &[u16],
    detector_indices: &[u32],
    frame: &[DeviceAtomicU32],
    block_start: &[u64],
    flat: &[f32],
    background: &[f32],
) {
    let index = thread::index_1d().get();
    if index < raw.len()
        && let Some(packed) = packed_index(index, block_start, detector_indices.len())
        && packed < flat.len()
        && packed < background.len()
    {
        let value = super::detector::calibrate_pixel(raw[index], flat[packed], background[packed]);
        store_pixel(frame, detector_indices[packed] as usize, value.to_bits());
    }
}

#[inline(always)]
fn packed_index(index: usize, block_start: &[u64], detector_extent: usize) -> Option<usize> {
    if block_start.is_empty() {
        return None;
    }
    let packed = index.checked_add(block_start[0] as usize)?;
    if packed < detector_extent {
        Some(packed)
    } else {
        None
    }
}

#[inline(always)]
fn store_pixel(frame: &[DeviceAtomicU32], destination: usize, bits: u32) {
    // The detector map selects each destination from data, so a thread token
    // cannot witness its uniqueness. The stream orders publication after the scatter.
    if destination < frame.len() {
        frame[destination].store(bits, AtomicOrdering::Relaxed);
    }
}
