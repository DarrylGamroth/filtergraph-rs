//! Complete-frame device loans. The capture owns fixed operands and the host
//! lends different external addresses each cycle. Only status crosses to CPU.
use super::*;
use cuda_bindings as cuda;
use cuda_core::IntoResult;

struct Replay {
    graph: Option<Graph>,
    inputs: Vec<Slice>,
    outputs: Vec<Slice>,
    checks_status: bool,
    _control: DeviceBuffer<u32>,
}

/// One configured operation with private candidate history on the device.
pub struct DeviceStage {
    phases: Vec<Replay>,
    phase: usize,
    status: PinnedHostBuffer<u32>,
    stage: CudaGroupStage,
    _constant: Option<DeviceBuffer<u8>>,
    _gemv: Option<GraphResources<GroupGemv>>,
    stream: Arc<Stream>,
}

fn span([address, len]: Slice, width: u64) -> Result<Slice, Error> {
    let bytes = len
        .checked_mul(width)
        .filter(|&n| n != 0 && n <= u32::MAX as u64)
        .ok_or(Error::Invalid("device port extent"))?;
    Ok([address, bytes])
}

fn validate(expected: &[Slice], loans: &[Slice]) -> Result<(), Error> {
    if expected.len() != loans.len()
        || expected.iter().zip(loans).any(|(port, &[address, bytes])| {
            address == 0 || port[1] != bytes || address.checked_add(bytes).is_none()
        })
    {
        return Err(Error::Invalid("device loan mismatch"));
    }
    Ok(())
}

impl DeviceStage {
    /// Capture all accepted-history phases. A fixed secondary publication is
    /// uploaded once when it isn't already a device result of the operation.
    pub fn prepare(
        device: usize,
        stage: CudaGroupStage,
        constant: Option<&[u8]>,
    ) -> Result<Self, Error> {
        if matches!(
            stage,
            CudaGroupStage::Chopped(_) | CudaGroupStage::Windows(_) | CudaGroupStage::Centroid(_)
        ) {
            return Err(Error::Invalid("requires specialized admission"));
        }
        let stream = kernel_stream(device)?;
        // Only dense storage that already uses BLAS in standalone replay
        // needs a handle. Group-only projection and pupil GEMVs rely on a
        // sequential retry outside their bounded operand range.
        let gemv = if matches!(&stage,CudaGroupStage::Dense(d) if d.group_matrix().is_some()) {
            Some(GraphResources::new(
                stream.clone(),
                GroupGemv::new(&stream)?,
            ))
        } else {
            None
        };
        let mut status = pinned::<u32>(stream.context(), 1)?;
        let mut phases = Vec::new();
        let mut fixed = None;
        let _lock = lock_lifecycle();
        for phase in PHASES {
            let previous = if phase.initial {
                2
            } else {
                1 - phase.slot as u32
            };
            let control = parameter_buffer(&stream, &[0, previous, phase.slot as u32])?;
            let step = stage.step(phase, &control, gemv.as_deref(), false, None, 0)?;
            if step.stream.context().cu_ctx() != stream.context().cu_ctx()
                || step.validity.is_some()
            {
                return Err(Error::Invalid("unsupported device binding"));
            }
            let width = if matches!(stage, CudaGroupStage::Calibration(_)) {
                2
            } else {
                4
            };
            let mut inputs = vec![span(step.input, width)?];
            for operand in step.second_input.into_iter().chain(step.feedback) {
                inputs.push(span(operand, 4)?);
            }
            let mut outputs = step
                .outputs
                .iter()
                .map(|&port| span(port, 4))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some((ptr, len)) = step.auxiliary_publication {
                outputs.push([ptr, len as u64]);
            } else if let Some(values) = constant {
                if fixed.is_none() {
                    fixed = Some(parameter_buffer(&stream, values)?);
                }
                let buffer = fixed.as_ref().unwrap();
                outputs.push([buffer.cu_deviceptr(), buffer.len() as u64]);
            }
            let check = step.status;
            if check.is_some_and(|s| s[1] != 1) {
                return Err(Error::Invalid("device status extent"));
            }
            let identity = matches!(
                stage,
                CudaGroupStage::Copy(_) | CudaGroupStage::Selection(_)
            ) && step.kernels.is_empty();
            let graph = if identity {
                if inputs[0][1] != outputs[0][1] {
                    return Err(Error::Invalid("device identity extent"));
                }
                None
            } else {
                stream.synchronize()?;
                Some(capture(&stream, || {
                    if let Some([ptr, _]) = check {
                        // SAFETY: the step owns one status word through replay.
                        unsafe { memset_d8_async(ptr, 0xff, 4, &stream)? };
                    }
                    if let CudaGroupStage::Calibration(d) = &stage {
                        d.enqueue_calibration(&stream)?;
                    }
                    enqueue_step(&stream, &stage, &step, gemv.as_deref(), None)?;
                    if let Some([ptr, _]) = check {
                        // SAFETY: both words are retained and read only after the stream wait.
                        unsafe {
                            crate::driver::memcpy_dtoh_async(status.as_mut_ptr(), ptr, 1, &stream)?
                        };
                    }
                    Ok(())
                })?)
            };
            if let Some(graph) = &graph {
                graph.upload()?;
                stream.synchronize()?;
            }
            phases.push(Replay {
                graph,
                inputs,
                outputs,
                checks_status: check.is_some(),
                _control: control,
            });
        }
        Ok(Self {
            phases,
            phase: 0,
            status,
            stage,
            _constant: fixed,
            _gemv: gemv,
            stream,
        })
    }

    /// Return to the initial state without another capture.
    pub fn reset(&mut self) {
        self.stage.reset();
        self.phase = 0;
    }

    /// Submit one frame. False denotes a recoverable rejection.
    ///
    /// # Safety
    /// Each pair is a device address and byte count. Supply disjoint live
    /// spans and an exclusive stream in this context. Drain the stream even
    /// on error before releasing or reusing any resource, including self.
    pub unsafe fn submit(
        &mut self,
        stream: u64,
        inputs: &[[u64; 2]],
        outputs: &[[u64; 2]],
    ) -> Result<bool, Error> {
        let replay = &self.phases[self.phase];
        validate(&replay.inputs, inputs)?;
        validate(&replay.outputs, outputs)?;
        let mut current = std::ptr::null_mut();
        // SAFETY: driver writes one current-context handle.
        unsafe { cuda::cuCtxGetCurrent(&mut current) }.result()?;
        if stream == 0 || current != self.stream.context().cu_ctx() {
            return Err(Error::Invalid("device stream context mismatch"));
        }
        let raw = stream as cuda::CUstream;
        let copy = |dst: Slice, src: Slice| {
            // SAFETY: the host holds external ranges, the stage owns private
            // operands and validation above proved matching byte counts.
            unsafe { cuda::cuMemcpyDtoDAsync_v2(dst[0], src[0], src[1] as usize, raw) }.result()
        };
        let Some(graph) = &replay.graph else {
            copy(outputs[0], inputs[0])?;
            return Ok(true);
        };
        for (&dst, &src) in replay.inputs.iter().zip(inputs) {
            copy(dst, src)?;
        }
        // SAFETY: all capture resources are retained by this stage through drain.
        unsafe { graph.launch_on(raw)? };
        if replay.checks_status {
            // SAFETY: the caller lends this stream until completion.
            unsafe { cuda::cuStreamSynchronize(raw) }.result()?;
            let rank = self.status.as_mut_slice()[0];
            if rank != u32::MAX {
                let rejected = match &self.stage {
                    CudaGroupStage::Pupils(p) => p.is_flux_rejection(rank),
                    CudaGroupStage::Shape(s) => s.request_rejection(rank).is_some(),
                    CudaGroupStage::Vector(_)
                    | CudaGroupStage::Dense(_)
                    | CudaGroupStage::Reconstructor(_) => rank == 1,
                    _ => false,
                };
                return if rejected {
                    Ok(false)
                } else {
                    Err(Error::Invalid("device operation failed"))
                };
            }
        }
        for (&dst, &src) in outputs.iter().zip(&replay.outputs) {
            copy(dst, src)?;
        }
        let slot = PHASES[self.phase].slot;
        self.stage.accept_group_slot(slot);
        self.phase = 2 + (1 - slot);
        Ok(true)
    }
}
