use std::{ops::Range, sync::Arc};

use cuda_bindings as cuda;
use cuda_core::{IntoResult, bytemuck::cast_slice};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, PinnedHostBuffer, Stream, kernel_slice, load_kernels,
        memcpy_dtoh_async, parameter_buffer, pinned, supports_driver_api,
    },
    resident_vector::Arguments,
};

use super::{PHASES, Slice};

pub(super) enum Readback {
    Direct {
        batch: bool,
        status: PinnedHostBuffer<u32>,
        outputs: Vec<PinnedHostBuffer<f32>>,
    },
    Packed(PackedReadback),
}

// One descriptor per warp in pack_group_readback. Adjacent small fields
// can share a launch block without sharing a warp or overwriting padding.
const READBACK_WORDS_PER_WARP: usize = 32;

pub(super) struct PackedReadback {
    device: DeviceBuffer<u32>,
    host: PinnedHostBuffer<u32>,
    kernel: Function,
    spans: Vec<Range<usize>>,
    descriptors: Vec<DeviceBuffer<[u64; 2]>>,
}

impl Readback {
    pub(super) fn new(
        stream: &Arc<Stream>,
        status_len: usize,
        sizes: &[usize],
    ) -> Result<Self, Error> {
        // CUDA 13.5 can capture a batch as one graph node. On older drivers
        // keep packing large groups and issuing small sets of copies directly.
        let batch = !sizes.is_empty() && supports_driver_api(13050);
        if !batch
            && sizes.len() >= 4
            && let Some((spans, capacity)) = packed_layout(status_len, sizes)
        {
            return Ok(Self::Packed(PackedReadback {
                device: DeviceBuffer::zeroed(stream, capacity)?,
                host: pinned(stream.context(), capacity)?,
                kernel: load_kernels(stream)?.load_function("pack_group_readback")?,
                spans,
                descriptors: Vec::with_capacity(PHASES.len()),
            }));
        }
        Ok(Self::Direct {
            batch,
            status: pinned(stream.context(), status_len)?,
            outputs: sizes
                .iter()
                .map(|&len| pinned(stream.context(), len))
                .collect::<Result<_, _>>()?,
        })
    }

    pub(super) fn prepare(
        &mut self,
        stream: &Arc<Stream>,
        status: &DeviceBuffer<u32>,
        sources: &[Slice],
    ) -> Result<(), Error> {
        let Self::Packed(packed) = self else {
            return Ok(());
        };
        let mut warps = Vec::with_capacity(packed.device.len() / READBACK_WORDS_PER_WARP);
        for [address, length] in std::iter::once([status.cu_deviceptr(), status.len() as u64])
            .chain(sources.iter().copied())
        {
            for offset in (0..length).step_by(READBACK_WORDS_PER_WARP) {
                warps.push([
                    address + offset * size_of::<u32>() as u64,
                    (length - offset).min(READBACK_WORDS_PER_WARP as u64),
                ]);
            }
        }
        packed.descriptors.push(parameter_buffer(stream, &warps)?);
        Ok(())
    }

    pub(super) fn enqueue(
        &mut self,
        stream: &Stream,
        status: &DeviceBuffer<u32>,
        sources: &[Slice],
    ) -> Result<(), Error> {
        match self {
            Self::Direct {
                batch,
                status: results,
                outputs,
            } => {
                if *batch {
                    return capture_batch(stream, status, sources, results, outputs);
                }
                // SAFETY: The group retains each checked device source and its
                // pinned destination until the stream is complete.
                unsafe {
                    memcpy_dtoh_async(
                        results.as_mut_ptr(),
                        status.cu_deviceptr(),
                        results.len(),
                        stream,
                    )?;
                    for (source, dst) in sources.iter().zip(outputs) {
                        memcpy_dtoh_async(dst.as_mut_ptr(), source[0], dst.len(), stream)?;
                    }
                }
            }
            Self::Packed(packed) => {
                let descriptors = packed
                    .descriptors
                    .last()
                    .expect("prepared readback descriptors");
                Arguments {
                    slices: vec![
                        kernel_slice::<[u64; 2]>(
                            descriptors.cu_deviceptr(),
                            descriptors.len() as u64,
                        ),
                        kernel_slice::<u32>(
                            packed.device.cu_deviceptr(),
                            packed.device.len() as u64,
                        ),
                    ],
                    scalars: Vec::new(),
                }
                .launch(
                    &packed.kernel,
                    crate::graph::operations::grid(packed.device.len() as u64).0,
                    stream,
                )?;
                // SAFETY: The packing kernel and the transfer are on the same
                // stream. Both allocations survive through completion.
                unsafe {
                    memcpy_dtoh_async(
                        packed.host.as_mut_ptr(),
                        packed.device.cu_deviceptr(),
                        packed.host.len(),
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn status(&self) -> &[u32] {
        match self {
            Self::Direct { status, .. } => status,
            Self::Packed(packed) => &packed.host[packed.spans[0].clone()],
        }
    }

    pub(super) fn output(&self, slot: usize) -> &[f32] {
        match self {
            Self::Direct { outputs, .. } => &outputs[slot],
            Self::Packed(packed) => cast_slice(&packed.host[packed.spans[slot + 1].clone()]),
        }
    }
}

// The driver copies the descriptors into each phase's graph at capture.
fn capture_batch(
    stream: &Stream,
    status: &DeviceBuffer<u32>,
    sources: &[Slice],
    results: &mut PinnedHostBuffer<u32>,
    outputs: &mut [PinnedHostBuffer<f32>],
) -> Result<(), Error> {
    if sources.len() != outputs.len() || status.len() != results.len() {
        return Err(Error::Invalid("group readback layout mismatch"));
    }
    let count = sources.len() + 1;
    let mut dst = Vec::with_capacity(count);
    let mut src = Vec::with_capacity(count);
    let mut bytes = Vec::with_capacity(count);
    dst.push(results.as_mut_ptr() as cuda::CUdeviceptr);
    src.push(status.cu_deviceptr());
    bytes.push(results.num_bytes());
    for (&[address, len], output) in sources.iter().zip(outputs) {
        if len != output.len() as u64 {
            return Err(Error::Invalid("group readback size mismatch"));
        }
        dst.push(output.as_mut_ptr() as cuda::CUdeviceptr);
        src.push(address);
        bytes.push(output.num_bytes());
    }
    // SAFETY: The C attributes contain integer fields and location hints
    // (a union in newer headers). Zero means no hints and no flags.
    let mut attrs: cuda::CUmemcpyAttributes = unsafe { std::mem::zeroed() };
    attrs.srcAccessOrder = cuda::CUmemcpySrcAccessOrder_enum_CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    let mut first = 0;
    stream.context().bind_to_thread()?;
    // SAFETY: Boundary::wire checks each phase's source slots and extents.
    // The group owns the device sources and disjoint pinned destinations
    // through synchronization. All reads follow the joined branch frontier
    // and are independent within the batch. One attribute covers all copies.
    unsafe {
        cuda::cuMemcpyBatchAsync_v2(
            dst.as_mut_ptr(),
            src.as_mut_ptr(),
            bytes.as_mut_ptr(),
            count,
            &mut attrs,
            &mut first,
            1,
            stream.cu_stream(),
        )
    }
    .result()?;
    Ok(())
}

fn packed_layout(status_len: usize, sizes: &[usize]) -> Option<(Vec<Range<usize>>, usize)> {
    let mut capacity = 0usize;
    let mut spans = Vec::with_capacity(sizes.len() + 1);
    for count in std::iter::once(status_len).chain(sizes.iter().copied()) {
        let end = capacity.checked_add(count)?;
        spans.push(capacity..end);
        capacity = end.checked_next_multiple_of(READBACK_WORDS_PER_WARP)?;
    }
    crate::graph::byte_extent::<u32>(capacity).ok()?;
    Some((spans, capacity))
}
