//! One frame in flight. Transfer, sensing and ordered accumulation have separate
//! streams. Each ordinal owns its input until the frame is retired.
use crate::{
    CudaPyramidPupils, CudaShackHartmannReconstruction, Error,
    block_input::FrameInput,
    driver::{
        DeviceBuffer, Graph, PinnedHostBuffer, Stream, capture, kernel_slice, memcpy_dtoh_async,
        memcpy_htod_async, memset_d8_async, pinned,
    },
    gpu::lock_lifecycle,
};
use cuda_core::Event;
use filtergraph_algorithms::{
    AlgorithmProcessResult, DetectorReadoutBlockInfo, DetectorReadoutFrame,
    PyramidReadoutReconstructionPlan, PyramidRowReconstructionPlan, SampleMetadata,
    ShackHartmannReadoutReconstructionPlan, ShackHartmannRowReconstructionPlan,
};
use std::sync::Arc;

enum BlockIo<'a> {
    Host {
        input: &'a [f32],
        output: &'a mut [f32],
        pupils: Option<(&'a mut [f32], &'a mut [f32])>,
    },
    Device(&'a crate::DeviceFrame<'a>),
}

struct PupilReadback {
    addresses: [u64; 2],
    graph: Graph,
    pixels: PinnedHostBuffer<f32>,
    mean: PinnedHostBuffer<f32>,
}

struct Block {
    dest: u64,
    input: PinnedHostBuffer<f32>,
    execution: Option<PinnedHostBuffer<u32>>,
    _control: Option<DeviceBuffer<u32>>,
    transfer: Graph,
    sensing: Option<Graph>,
    reconstruction: Option<Graph>,
}

pub(crate) struct Pipeline {
    blocks: Vec<Block>,
    readback: Graph,
    pupils: Option<PupilReadback>,
    transfer: Arc<Stream>,
    sensing: Arc<Stream>,
    reconstruction: Arc<Stream>,
    uploaded: Event,
    measured: Event,
    device_status: DeviceBuffer<u32>,
    status: PinnedHostBuffer<u32>,
    output: PinnedHostBuffer<f32>,
    result: [u64; 2],
    publish_result: bool,
    pending: bool,
}

impl Pipeline {
    /// The caller retains the sensor, frame, output and kernel arguments for
    /// the entire pipeline lifetime. No buffers are rebound during replay.
    pub(crate) fn capture(
        stream: &Arc<Stream>,
        frame: &FrameInput,
        count: usize,
        result: &DeviceBuffer<f32>,
        pupil_buffers: Option<(&DeviceBuffer<f32>, &DeviceBuffer<f32>)>,
        mut stages: impl FnMut(
            usize,
            Option<&DeviceBuffer<u32>>,
            [u64; 2],
            &Arc<Stream>,
            &Arc<Stream>,
        ) -> Result<(Option<Graph>, Option<Graph>), Error>,
    ) -> Result<Self, Error> {
        let pyramid = pupil_buffers.is_some();
        let _guard = lock_lifecycle();
        let context = stream.context();
        let transfer = context.new_stream()?;
        let sensing = context.new_stream()?;
        let status = DeviceBuffer::<u32>::zeroed(stream, count)?;
        let mut host_status = pinned(context, count)?;
        let mut output = pinned(context, result.len())?;
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            let dest = frame.block_device_address(i)?;
            let input = pinned::<f32>(context, frame.block_elements())?;
            let execution = pyramid.then(|| pinned::<u32>(context, 3)).transpose()?;
            let control = pyramid
                .then(|| DeviceBuffer::<u32>::zeroed(stream, 3))
                .transpose()?;
            let upload = capture(&transfer, || {
                // SAFETY: The block owns pinned inputs, the frame owns the
                // checked disjoint destination and control has exactly 3 words.
                unsafe {
                    if i == 0 {
                        memset_d8_async(
                            status.cu_deviceptr(),
                            if pyramid { 255 } else { 0 },
                            count * size_of::<u32>(),
                            &transfer,
                        )?;
                    }
                    memcpy_htod_async(dest, input.as_ptr(), input.len(), &transfer)?;
                    if let (Some(src), Some(dst)) = (&execution, &control) {
                        memcpy_htod_async(dst.cu_deviceptr(), src.as_ptr(), 3, &transfer)?;
                    }
                }
                Ok(())
            })?;
            let word = kernel_slice::<u32>(status.cu_deviceptr() + 4 * i as u64, 1);
            let (measure, accumulate) = stages(i, control.as_ref(), word, &sensing, stream)?;
            blocks.push(Block {
                dest,
                input,
                execution,
                _control: control,
                transfer: upload,
                sensing: measure,
                reconstruction: accumulate,
            });
        }
        let readback = capture(stream, || {
            // SAFETY: Only the terminal replay writes these private pinned
            // arrays. The stream is synchronized before host access or reuse.
            unsafe {
                memcpy_dtoh_async(
                    host_status.as_mut_ptr(),
                    status.cu_deviceptr(),
                    count,
                    stream,
                )?;
                memcpy_dtoh_async(
                    output.as_mut_ptr(),
                    result.cu_deviceptr(),
                    result.len(),
                    stream,
                )?;
            }
            Ok(())
        })?;
        let pupils = if let Some((pixels, mean)) = pupil_buffers {
            let mut host_pixels = pinned(context, pixels.len())?;
            let mut host_mean = pinned(context, mean.len())?;
            let graph = capture(stream, || {
                // SAFETY: These paired host and device arrays have the same
                // extent and remain private until the terminal stream drains.
                unsafe {
                    memcpy_dtoh_async(
                        host_pixels.as_mut_ptr(),
                        pixels.cu_deviceptr(),
                        pixels.len(),
                        stream,
                    )?;
                    memcpy_dtoh_async(
                        host_mean.as_mut_ptr(),
                        mean.cu_deviceptr(),
                        mean.len(),
                        stream,
                    )?;
                }
                Ok(())
            })?;
            graph.upload()?;
            Some(PupilReadback {
                addresses: [pixels.cu_deviceptr(), mean.cu_deviceptr()],
                graph,
                pixels: host_pixels,
                mean: host_mean,
            })
        } else {
            None
        };
        for b in &blocks {
            b.transfer.upload()?;
            for graph in b.sensing.iter().chain(&b.reconstruction) {
                graph.upload()?;
            }
        }
        readback.upload()?;
        transfer.synchronize()?;
        sensing.synchronize()?;
        stream.synchronize()?;
        Ok(Self {
            blocks,
            transfer,
            sensing,
            reconstruction: stream.clone(),
            uploaded: context.new_event()?,
            measured: context.new_event()?,
            device_status: status,
            status: host_status,
            output,
            result: [result.cu_deviceptr(), result.len() as u64],
            publish_result: true,
            readback,
            pupils,
            pending: false,
        })
    }

    fn submit(&mut self, i: usize, io: &BlockIo<'_>, gain: Option<u32>) -> Result<(), Error> {
        let block = &mut self.blocks[i];
        if let BlockIo::Host { input, .. } = io {
            block.input.copy_from_slice(input);
        }
        if let Some(control) = &mut block.execution {
            control.copy_from_slice(&[i as u32, gain.unwrap_or(2), gain.map_or(0, |g| 1 - g)]);
        }
        self.pending = true;
        // SAFETY: Admission guarantees one submission per pinned slot before
        // drain. Each wait observes the preceding record, even when the event
        // is subsequently re-recorded. Reconstruction consumes disjoint WFS
        // ranges in arrival order. The owner retains all storage until drain.
        unsafe {
            match io {
                BlockIo::Host { .. } => block.transfer.launch()?,
                BlockIo::Device(frame) => {
                    // Complete the borrowed read before the loan can return.
                    // Sensing and reconstruction still overlap later blocks.
                    frame.load_range(0, block.dest, block.input.len() * 4)?;
                    frame.wait()?;
                    if i == 0 {
                        memset_d8_async(
                            self.device_status.cu_deviceptr(),
                            if self.pupils.is_some() { 255 } else { 0 },
                            self.status.len() * 4,
                            &self.transfer,
                        )?;
                    }
                    if let (Some(src), Some(dst)) = (&block.execution, &block._control) {
                        memcpy_htod_async(dst.cu_deviceptr(), src.as_ptr(), 3, &self.transfer)?;
                    }
                }
            }
            self.uploaded.record(&self.transfer)?;
            self.sensing.wait_event(&self.uploaded)?;
            if let Some(g) = &block.sensing {
                g.launch()?;
            }
            self.measured.record(&self.sensing)?;
            self.reconstruction.wait_event(&self.measured)?;
            if let Some(g) = &block.reconstruction {
                g.launch()?;
            }
            if i + 1 == self.blocks.len() {
                if matches!(
                    io,
                    BlockIo::Host {
                        pupils: Some(_),
                        ..
                    }
                ) {
                    self.pupils.as_ref().unwrap().graph.launch()?;
                }
                self.readback.launch()?;
                self.reconstruction.synchronize()?;
                self.pending = false;
            }
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<(), Error> {
        if self.pending {
            // A failed submission can leave either auxiliary stream unjoined.
            self.transfer.synchronize()?;
            self.sensing.synchronize()?;
            self.reconstruction.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }
}

enum Sensor {
    Pyramid(CudaPyramidPupils),
    ShackHartmann(CudaShackHartmannReconstruction),
}

struct Resources {
    pipeline: Pipeline,
    sensor: Sensor,
}

/// Bounded progressive CUDA reconstruction for calibrated FP32 detector blocks.
/// Row plans use first-row offsets. Readout plans use acquisition ordinals.
/// A successful nonterminal call releases its input immediately after staging.
/// Only terminal success changes the caller's output and the retained pupil gain.
pub struct CudaProgressiveReadout {
    resources: Option<Box<Resources>>,
    frame: DetectorReadoutFrame,
    first: Option<SampleMetadata>,
    offset_step: usize,
    gain: Option<u32>,
    faulted: bool,
}

impl CudaProgressiveReadout {
    fn new(sensor: Sensor, offset_step: usize) -> Result<Self, Error> {
        let pipeline = match &sensor {
            Sensor::Pyramid(p) => p.pipeline()?,
            Sensor::ShackHartmann(p) => p.pipeline()?,
        };
        Ok(Self {
            resources: Some(Box::new(Resources { pipeline, sensor })),
            frame: DetectorReadoutFrame::new(),
            first: None,
            offset_step,
            gain: None,
            faulted: false,
        })
    }
    /// Prepare a pyramid with arbitrary acquisition order.
    pub fn pyramid_readout(
        device: usize,
        plan: &PyramidReadoutReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            Sensor::Pyramid(CudaPyramidPupils::readout_reconstruction(device, plan)?),
            1,
        )
    }
    /// Prepare a pyramid receiving contiguous detector rows.
    pub fn pyramid_rows(
        device: usize,
        plan: &PyramidRowReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            Sensor::Pyramid(CudaPyramidPupils::row_reconstruction(device, plan)?),
            plan.pixels().block_rows(),
        )
    }
    /// Prepare Shack–Hartmann sensing with arbitrary acquisition order.
    pub fn shack_hartmann_readout(
        device: usize,
        plan: &ShackHartmannReadoutReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            Sensor::ShackHartmann(CudaShackHartmannReconstruction::readout(device, plan)?),
            1,
        )
    }
    /// Prepare Shack–Hartmann sensing receiving contiguous detector rows.
    pub fn shack_hartmann_rows(
        device: usize,
        plan: &ShackHartmannRowReconstructionPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(
            Sensor::ShackHartmann(CudaShackHartmannReconstruction::rows(device, plan)?),
            plan.block_rows(),
        )
    }

    /// Adopt a replacement plan at a frame boundary. Discard any partial
    /// acquisition and carry only the last successful normalization gain.
    pub fn inherit_history(&mut self, previous: &Self) -> Result<(), Error> {
        if self.faulted || previous.faulted {
            return Err(Error::Faulted);
        }
        let next = self.resources.as_mut().unwrap();
        let prior = previous.resources.as_ref().unwrap();
        if next.pipeline.pending
            || self.first.is_some()
            || self.offset_step != previous.offset_step
            || next.pipeline.blocks.len() != prior.pipeline.blocks.len()
            || next.pipeline.blocks[0].input.len() != prior.pipeline.blocks[0].input.len()
            || next.pipeline.output.len() != prior.pipeline.output.len()
        {
            return Err(Error::Invalid(
                "readout adoption requires a fresh compatible owner",
            ));
        }
        match (&mut next.sensor, &prior.sensor) {
            (Sensor::Pyramid(new), Sensor::Pyramid(old)) => {
                if let Some(slot) = previous.gain {
                    self.faulted = true;
                    new.inherit_readout_gain(old, slot)?;
                    self.gain = Some(slot);
                    self.faulted = false;
                }
            }
            (Sensor::ShackHartmann(_), Sensor::ShackHartmann(_)) => {}
            _ => return Err(Error::Invalid("readout sensor changed")),
        }
        self.frame.abandon();
        Ok(())
    }

    /// Retire a partial acquisition. The next initial packet drains pending
    /// streams before reusing their buffers. No device work or wait here.
    pub fn abandon_sample(&mut self) {
        self.frame.abandon();
        self.first = None;
    }

    /// Discard partial work and reset normalization history. Device errors
    /// permanently fault this owner, including a failed reset.
    pub fn reset(&mut self) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        self.faulted = true;
        self.resources.as_mut().unwrap().pipeline.drain()?;
        self.frame = DetectorReadoutFrame::new();
        if matches!(
            self.resources.as_ref().unwrap().sensor,
            Sensor::ShackHartmann(_)
        ) {
            self.frame.abandon();
        }
        self.first = None;
        self.gain = None;
        self.faulted = false;
        Ok(())
    }

    // The group retains this owner for the lifetime of the captured suffix.
    // An unobserved reconstruction needs only the block status words on host.
    pub(crate) fn bind_group(&mut self, stream: &Stream, visible: bool) -> Result<[u64; 2], Error> {
        self.reset()?;
        let p = &mut self.resources.as_mut().unwrap().pipeline;
        if p.reconstruction.context().cu_ctx() != stream.context().cu_ctx() {
            return Err(Error::Invalid("progressive group context mismatch"));
        }
        if !visible {
            let _guard = lock_lifecycle();
            p.readback = capture(&p.reconstruction, || {
                // SAFETY: Both status allocations belong to the pipeline, have
                // one word per block and outlive the synchronized terminal replay.
                unsafe {
                    memcpy_dtoh_async(
                        p.status.as_mut_ptr(),
                        p.device_status.cu_deviceptr(),
                        p.status.len(),
                        &p.reconstruction,
                    )?;
                }
                Ok(())
            })?;
            p.readback.upload()?;
            p.reconstruction.synchronize()?;
            p.publish_result = false;
        }
        Ok(p.result)
    }

    /// Submit one block. Invalid order drops the acquisition. Numerical errors
    /// are returned in block order at terminal completion, before publication.
    pub fn process(
        &mut self,
        input: &[f32],
        sample: Option<SampleMetadata>,
        output: &mut [f32],
    ) -> Result<AlgorithmProcessResult, Error> {
        self.process_block(input, sample, output, None)
    }

    /// Also return normalized pixels and mean for the three-output pyramid declaration.
    pub fn process_pyramid(
        &mut self,
        input: &[f32],
        sample: Option<SampleMetadata>,
        pixels: &mut [f32],
        mean: &mut [f32],
        output: &mut [f32],
    ) -> Result<AlgorithmProcessResult, Error> {
        self.process_block(input, sample, output, Some((pixels, mean)))
    }

    pub(crate) fn process_block(
        &mut self,
        input: &[f32],
        sample: Option<SampleMetadata>,
        output: &mut [f32],
        pupils: Option<(&mut [f32], &mut [f32])>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.process_io(
            BlockIo::Host {
                input,
                output,
                pupils,
            },
            sample,
        )
    }

    /// Consume this owner and specialize terminal readback to status only.
    pub fn into_device(mut self) -> Result<DeviceReadout, Error> {
        let stream = self
            .resources
            .as_ref()
            .unwrap()
            .pipeline
            .reconstruction
            .clone();
        self.bind_group(&stream, false)?;
        Ok(DeviceReadout(self))
    }

    fn process_io(
        &mut self,
        io: BlockIo<'_>,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let Resources { pipeline, sensor } = self.resources.as_deref_mut().unwrap();
        let valid = match &io {
            BlockIo::Host {
                input,
                output,
                pupils,
            } => {
                pupils.as_ref().is_none_or(|(pixels, mean)| {
                    pipeline.pupils.as_ref().is_some_and(|p| {
                        pixels.len() == p.pixels.len() && mean.len() == p.mean.len()
                    })
                }) && input.len() == pipeline.blocks[0].input.len()
                    && output.len() == pipeline.output.len()
            }
            BlockIo::Device(frame) => {
                let input = [pipeline.blocks[0].input.len() * 4];
                let result = pipeline.output.len() * 4;
                if let Some(p) = &pipeline.pupils {
                    frame.check(
                        &pipeline.transfer,
                        &input,
                        &[p.pixels.len() * 4, p.mean.len() * 4, result],
                    )?;
                } else {
                    frame.check(&pipeline.transfer, &input, &[result])?;
                }
                true
            }
        };
        let Some(sample) = sample.filter(|_| valid) else {
            self.frame.abandon();
            return Err(Error::Invalid(
                "missing sample metadata or wrong progressive extent",
            ));
        };
        let offset = sample.offset() as usize;
        if !offset.is_multiple_of(self.offset_step) {
            self.frame.abandon();
            return Ok(AlgorithmProcessResult::deferred());
        }
        let i = offset / self.offset_step;
        if i == 0 {
            self.first = Some(sample);
        }
        let Some(first) = self.first.filter(|first| first.same_acquisition(sample)) else {
            self.frame.abandon();
            return Ok(AlgorithmProcessResult::deferred());
        };
        let info = DetectorReadoutBlockInfo {
            sequence: first.sequence(),
            ordinal: i,
            terminal: sample.is_terminal(),
            discontinuity: sample.is_discontinuous(),
            corrupted: sample.is_corrupted(),
        };
        if self.frame.accept(info, pipeline.blocks.len()).is_err() {
            return Ok(AlgorithmProcessResult::deferred());
        }
        self.faulted = true;
        if i == 0 {
            pipeline.drain()?;
        }
        pipeline.submit(i, &io, self.gain)?;
        self.faulted = false;
        if !sample.is_terminal() {
            return Ok(AlgorithmProcessResult::deferred());
        }
        for &rank in pipeline.status.iter() {
            let error = match sensor {
                Sensor::Pyramid(p) if rank != u32::MAX => p.pipeline_error(rank),
                Sensor::ShackHartmann(_) if rank != 0 => Error::NonFiniteReconstruction,
                _ => continue,
            };
            self.frame.abandon();
            return Err(error);
        }
        let metadata = sample
            .with_offset(0)
            .with_discontinuity(self.frame.discontinuity());
        self.frame.complete();
        self.gain = Some(self.gain.map_or(0, |g| 1 - g));
        match io {
            BlockIo::Host { output, pupils, .. } => {
                if let Some((pixels, mean)) = pupils {
                    let host = pipeline.pupils.as_ref().unwrap();
                    pixels.copy_from_slice(&host.pixels);
                    mean.copy_from_slice(&host.mean);
                }
                if pipeline.publish_result {
                    output.copy_from_slice(&pipeline.output);
                }
            }
            BlockIo::Device(frame) => {
                let index = if let Some(p) = &pipeline.pupils {
                    frame.publish(0, p.addresses[0])?;
                    frame.publish(1, p.addresses[1])?;
                    2
                } else {
                    0
                };
                frame.publish(index, pipeline.result[0])?;
            }
        }
        Ok(AlgorithmProcessResult::complete_with_metadata(metadata))
    }
}

impl Drop for CudaProgressiveReadout {
    fn drop(&mut self) {
        let mut resources = self.resources.take().unwrap();
        if resources.pipeline.drain().is_err() {
            // A failed drain leaves the driver potentially using any of the three streams.
            std::mem::forget(resources);
        }
    }
}

/// Progressive owner whose terminal capture reads only block status words.
pub struct DeviceReadout(CudaProgressiveReadout);
impl DeviceReadout {
    /// Submit one device block using the ordinary acquisition and rejection rules.
    pub(crate) fn process(
        &mut self,
        io: &crate::DeviceFrame<'_>,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.0.process_io(BlockIo::Device(io), sample)
    }
    /// Discard an interrupted acquisition while retaining accepted history.
    pub fn abandon_sample(&mut self) {
        self.0.abandon_sample();
    }
    /// Drain all pipeline streams and reset normalization.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.0.reset()
    }
}
