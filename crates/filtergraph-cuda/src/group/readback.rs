use std::{ops::Range, sync::Arc};

use cuda_core::bytemuck::cast_slice;

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, PinnedHostBuffer, Stream, kernel_slice, load_kernels,
        memcpy_dtoh_async, parameter_buffer, pinned,
    },
    resident_vector::Arguments,
};

use super::{PHASES, Slice};

pub(super) enum Readback {
    Separate {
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
        // Several output transfers amortize one packing kernel. Keep
        // direct copies when the aggregate doesn't fit one checked extent.
        if sizes.len() >= 4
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
        Ok(Self::Separate {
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
            Self::Separate {
                status: results,
                outputs,
            } => {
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
            Self::Separate { status, .. } => status,
            Self::Packed(packed) => &packed.host[packed.spans[0].clone()],
        }
    }

    pub(super) fn output(&self, slot: usize) -> &[f32] {
        match self {
            Self::Separate { outputs, .. } => &outputs[slot],
            Self::Packed(packed) => cast_slice(&packed.host[packed.spans[slot + 1].clone()]),
        }
    }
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
