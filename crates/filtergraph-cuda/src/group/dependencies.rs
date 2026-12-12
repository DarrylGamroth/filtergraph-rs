//! Preserve declared data dependencies while capturing each stage on one stream.
//!
//! CUDA lets a capture replace the predecessor set of its next operation. Each
//! stage retains its internal stream order, while independent stages become
//! independent branches in the resulting native graph. Delayed feedback reads
//! the previous frame and therefore adds no dependency within this frame.
use std::ptr;

use cuda_bindings as cuda;
use cuda_core::IntoResult;

use crate::{Error, driver::Stream};

use super::{CudaGroupInput, CudaGroupNode, CudaGroupStage};

pub(super) fn has_branches(nodes: &[CudaGroupNode]) -> bool {
    nodes.iter().enumerate().skip(1).any(|(index, group_node)| {
        !group_node
            .inputs
            .iter()
            .any(|input| matches!(input, CudaGroupInput::Link { node, .. } if *node == index - 1))
    })
}

/// A linear chain can still use the normalized pixels before the mean is
/// complete. This fork does not make consecutive GEMVs independent.
pub(super) fn has_pixel_reader(nodes: &[CudaGroupNode]) -> bool {
    nodes.windows(2).enumerate().any(|(node, pair)| {
        matches!(pair[0].stage, CudaGroupStage::Pupils(_))
            && pair[1]
                .inputs
                .contains(&CudaGroupInput::Link { node, port: 0 })
    })
}

/// Assign each workspace to a chain of GEMVs ordered by actual capture edges.
pub(super) fn gemv_workspace_slots(
    inputs: &[&[CudaGroupInput]],
    eligible: &[bool],
    parallel: bool,
) -> Vec<Option<usize>> {
    if !parallel {
        return eligible.iter().map(|&used| used.then_some(0)).collect();
    }

    let mut tails = Vec::new();
    let mut ancestors = vec![false; inputs.len()];
    let mut slots = vec![None; inputs.len()];
    for (index, &used) in eligible.iter().enumerate() {
        if !used {
            continue;
        }
        ancestors.fill(false);
        ancestors[index] = true;
        for node in (0..=index).rev() {
            if !ancestors[node] {
                continue;
            }
            for input in inputs[node] {
                // Even an early pupil pixel edge waits for the inputs to
                // normalization. A no-op copy propagates its producer edge.
                // Delayed feedback supplies no same-frame ordering.
                if let CudaGroupInput::Link { node: producer, .. } = *input
                    && producer < node
                {
                    ancestors[producer] = true;
                }
            }
        }

        let slot = tails
            .iter()
            .position(|&tail| ancestors[tail])
            .unwrap_or(tails.len());
        if slot == tails.len() {
            tails.push(index);
        } else {
            tails[slot] = index;
        }
        slots[index] = Some(slot);
    }
    slots
}

/// Replacing capture dependencies with edge data is available from CUDA 12.3.
pub(super) fn available() -> bool {
    let mut version = 0;
    // SAFETY: the driver writes its integer API version to this local value.
    unsafe { cuda::cuDriverGetVersion(&mut version) }
        .result()
        .is_ok()
        && version >= 12030
}

pub(super) struct CaptureDependencies<'a> {
    stream: &'a Stream,
    roots: Vec<cuda::CUgraphNode>,
    ends: Vec<NodeEnd>,
    pixels: Option<Vec<cuda::CUgraphNode>>,
}

struct NodeEnd {
    complete: Vec<cuda::CUgraphNode>,
    pixels: Option<Vec<cuda::CUgraphNode>>,
}

impl<'a> CaptureDependencies<'a> {
    /// Call after the input transfer and status initialization, during capture.
    /// All stages must finish before the final readback is enqueued.
    pub(super) fn new(stream: &'a Stream) -> Result<Self, Error> {
        Ok(Self {
            stream,
            roots: frontier(stream)?,
            ends: Vec::new(),
            pixels: None,
        })
    }

    pub(super) fn before_node(&self, inputs: &[CudaGroupInput]) -> Result<(), Error> {
        let mut dependencies = Vec::new();
        for input in inputs {
            if let CudaGroupInput::Link { node, port } = input {
                let end = self
                    .ends
                    .get(*node)
                    .ok_or(Error::Invalid("invalid CUDA capture dependency"))?;
                let ready = match (*port, &end.pixels) {
                    (0, Some(pixels)) => pixels,
                    _ => &end.complete,
                };
                extend_unique(&mut dependencies, ready);
            }
        }
        if dependencies.is_empty() {
            dependencies.extend_from_slice(&self.roots);
        }
        self.replace(&mut dependencies)
    }

    /// Only normalized pixels can be read early. The mean, candidate gain
    /// and rejection status are still pending until the node completes.
    pub(super) fn after_pupil_pixels(&mut self) -> Result<(), Error> {
        self.pixels = Some(frontier(self.stream)?);
        Ok(())
    }

    pub(super) fn after_node(&mut self) -> Result<(), Error> {
        // An aliasing Copy has no work. In that case the frontier is unchanged
        // and propagates its producer's dependencies to downstream readers.
        self.ends.push(NodeEnd {
            complete: frontier(self.stream)?,
            pixels: self.pixels.take(),
        });
        Ok(())
    }

    pub(super) fn join(&self) -> Result<(), Error> {
        let mut dependencies = Vec::new();
        for end in &self.ends {
            extend_unique(&mut dependencies, &end.complete);
        }
        self.replace(&mut dependencies)
    }

    fn replace(&self, dependencies: &mut [cuda::CUgraphNode]) -> Result<(), Error> {
        self.stream.context().bind_to_thread()?;
        // SAFETY: Every handle was copied from this stream's active capture.
        // The driver reads the slice synchronously and retains the graph nodes.
        // Null edge data requests ordinary completion dependencies throughout.
        unsafe {
            cuda::cuStreamUpdateCaptureDependencies_v2(
                self.stream.cu_stream(),
                dependencies.as_mut_ptr(),
                ptr::null(),
                dependencies.len(),
                cuda::CUstreamUpdateCaptureDependencies_flags_enum_CU_STREAM_SET_CAPTURE_DEPENDENCIES,
            )
        }
        .result()?;
        Ok(())
    }
}

fn extend_unique(nodes: &mut Vec<cuda::CUgraphNode>, additional: &[cuda::CUgraphNode]) {
    for &node in additional {
        if !nodes.contains(&node) {
            nodes.push(node);
        }
    }
}

fn frontier(stream: &Stream) -> Result<Vec<cuda::CUgraphNode>, Error> {
    stream.context().bind_to_thread()?;
    let mut status = cuda::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
    let mut dependencies = ptr::null();
    let mut count = 0;
    // SAFETY: All outputs are local values. The driver-owned dependency array
    // is copied before any further API call can change or invalidate it.
    unsafe {
        cuda::cuStreamGetCaptureInfo_v3(
            stream.cu_stream(),
            &mut status,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut dependencies,
            ptr::null_mut(),
            &mut count,
        )
        .result()?;
        if status != cuda::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE {
            return Err(Error::Invalid("expected active CUDA group capture"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        Ok(std::slice::from_raw_parts(dependencies, count).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        driver::{DeviceBuffer, capture, kernel_stream, memset_d8_async},
        gpu::lock_lifecycle,
    };

    #[test]
    fn gemv_workspaces_follow_same_frame_paths() {
        use CudaGroupInput::{External, Feedback, Link};

        let inputs: &[&[_]] = &[
            &[External],
            &[Link { node: 0, port: 0 }],
            &[Link { node: 0, port: 0 }, Feedback { node: 1, port: 0 }],
            &[Link { node: 1, port: 0 }],
            &[Link { node: 3, port: 0 }],
            &[Link { node: 2, port: 0 }],
            &[Link { node: 4, port: 0 }, Link { node: 5, port: 0 }],
        ];
        let eligible = [false, true, true, false, true, true, true];
        assert_eq!(
            gemv_workspace_slots(inputs, &eligible, true),
            [None, Some(0), Some(1), None, Some(0), Some(1), Some(0)]
        );
        assert_eq!(
            gemv_workspace_slots(inputs, &eligible, false),
            [None, Some(0), Some(0), None, Some(0), Some(0), Some(0)]
        );
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn captured_branches_join_and_aliases_propagate_dependencies() {
        let _lifecycle = lock_lifecycle();
        let stream = kernel_stream(0).unwrap();
        let buffer = DeviceBuffer::<u8>::zeroed(&stream, 5).unwrap();
        stream.synchronize().unwrap();
        let graph = capture(&stream, || {
            let write = |offset| {
                // SAFETY: Each offset is a distinct byte in the retained
                // allocation; only capture commands use it in this test.
                unsafe { memset_d8_async(buffer.cu_deviceptr() + offset, 0, 1, &stream) }
                    .map_err(Error::from)
            };
            write(0)?;
            let mut order = CaptureDependencies::new(&stream)?;
            order.before_node(&[CudaGroupInput::External])?;
            write(1)?;
            order.after_pupil_pixels()?;
            let parent = frontier(&stream)?;
            write(4)?;
            order.after_node()?;
            let mean = frontier(&stream)?;
            assert_ne!(parent, mean);
            order.before_node(&[CudaGroupInput::Link { node: 0, port: 1 }])?;
            assert_eq!(frontier(&stream)?, mean);

            order.before_node(&[CudaGroupInput::Link { node: 0, port: 0 }])?;
            assert_eq!(frontier(&stream)?, parent);
            write(2)?;
            order.after_node()?;
            let first_branch = frontier(&stream)?;
            assert_ne!(parent, first_branch);

            order.before_node(&[CudaGroupInput::Link { node: 0, port: 0 }])?;
            assert_eq!(frontier(&stream)?, parent);
            // A no-op copy must propagate its parent, not the previous branch.
            order.after_node()?;
            order.before_node(&[
                CudaGroupInput::Link { node: 1, port: 0 },
                CudaGroupInput::Link { node: 2, port: 0 },
            ])?;
            let merged = frontier(&stream)?;
            assert_eq!(merged.len(), 2);
            assert!(merged.contains(&parent[0]));
            assert!(merged.contains(&first_branch[0]));
            write(3)?;
            order.after_node()?;
            let last = frontier(&stream)?;
            order.join()?;
            let joined = frontier(&stream)?;
            assert!(joined.contains(&mean[0]));
            assert!(joined.contains(&last[0]));
            assert!(joined.contains(&first_branch[0]));
            Ok(())
        })
        .unwrap();
        // SAFETY: The allocation and graph survive until completion. Joining
        // every stage makes the original stream wait cover the whole graph.
        unsafe { graph.launch() }.unwrap();
        stream.synchronize().unwrap();
    }
}
