use std::{ops::Range, sync::Arc};

use crate::{
    Error,
    driver::{DeviceBuffer, Stream},
    graph::CompactCalibration,
    group::{CudaGroupInput, CudaGroupNode, CudaGroupStage},
};

pub(super) struct PupilIngress {
    pub(super) calibration: CompactCalibration,
    pub(super) work: DeviceBuffer<[u32; 4]>,
    frame_bytes: usize,
    ranges: Vec<Range<usize>>,
}

impl PupilIngress {
    pub(super) fn prepare(
        nodes: &[CudaGroupNode],
        stream: &Arc<Stream>,
    ) -> Result<Option<Self>, Error> {
        let [calibration, pupils, downstream @ ..] = nodes else {
            return Ok(None);
        };
        let (CudaGroupStage::Calibration(calibration_stage), CudaGroupStage::Pupils(pupils_stage)) =
            (&calibration.stage, &pupils.stage)
        else {
            return Ok(None);
        };
        if calibration.inputs != [CudaGroupInput::External]
            || calibration.outputs != [false]
            || pupils.inputs != [CudaGroupInput::Link { node: 0, port: 0 }]
            || downstream
                .iter()
                .flat_map(|node| &node.inputs)
                .any(|input| {
                    matches!(
                        input,
                        CudaGroupInput::Link { node: 0, .. }
                            | CudaGroupInput::Feedback { node: 0, .. }
                    )
                })
        {
            return Ok(None);
        }

        let frame_extent = calibration_stage.group_calibration_extent();
        let Some(indices) = pupils_stage.group_pupil_indices(frame_extent) else {
            return Ok(None);
        };
        if indices.is_empty()
            || indices.len() >= frame_extent
            || indices
                .iter()
                .any(|&source| source as usize >= frame_extent)
        {
            return Ok(None);
        }
        Ok(Some(Self {
            calibration: calibration_stage.prepare_compact(stream, indices)?,
            work: pupils_stage.group_pupil_work(stream)?,
            frame_bytes: frame_extent * size_of::<u16>(),
            ranges: byte_ranges(indices),
        }))
    }

    pub(super) fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    pub(super) fn pack(&self, frame: &[u8], mut packed: &mut [u8]) {
        for source in &self.ranges {
            let (destination, remaining) = packed.split_at_mut(source.len());
            destination.copy_from_slice(&frame[source.clone()]);
            packed = remaining;
        }
        debug_assert!(packed.is_empty());
    }
}

fn byte_ranges(indices: &[u32]) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for &index in indices {
        let start = index as usize * size_of::<u16>();
        let end = start + size_of::<u16>();
        if let Some(last) = ranges.last_mut()
            && last.end == start
        {
            last.end = end;
        } else {
            ranges.push(start..end);
        }
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::byte_ranges;

    #[test]
    fn pupil_packing_keeps_region_order_and_overlap() {
        assert_eq!(byte_ranges(&[2, 3, 4, 3, 4, 7, 8]), [4..10, 6..10, 14..18]);
    }
}
