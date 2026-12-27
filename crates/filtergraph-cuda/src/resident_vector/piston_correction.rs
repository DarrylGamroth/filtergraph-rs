//! Resident post-reconstruction corrections. All scratch belongs to one capture.
use super::{Arguments, Bindings, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, Function, Stream, parameter_buffer},
    graph::operations::THREADS,
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DifferentialPistonPlan, GemvError, NeighbourRegularizationPlan,
};

type Vector = DeviceBuffer<f32>;
enum Correction {
    Neighbours {
        offsets: DeviceBuffer<u32>,
        indices: DeviceBuffer<u32>,
        weights: Vector,
        limits: Vector,
    },
    Piston {
        estimator: Vector,
        readout: Vector,
        lift: Vector,
        target: Vector,
        measured: Vector,
        delta: Vector,
        project: Function,
        difference: Function,
    },
}

struct Buffers {
    y: Vector,
    x: Vector,
    validate: Function,
    stage: Correction,
}

fn blocks(n: usize) -> Result<u32, Error> {
    u32::try_from(n.div_ceil(THREADS as usize))
        .map_err(|_| Error::Invalid("correction launch extent"))
}

// Each warp reads contiguous coordinates of one mode.
fn mode_major(a: &[f32], m: usize) -> Vec<f32> {
    (0..m)
        .flat_map(|i| a.chunks_exact(m).map(move |col| col[i]))
        .collect()
}

impl Bindings for Buffers {
    fn staging_bytes(&self) -> usize {
        self.y.len().max(self.x.len()) * size_of::<f32>()
    }

    fn enqueue_before(
        &self,
        _: Option<u32>,
        _: usize,
        stream: &Stream,
        _: &Vector,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        for v in [&self.y, &self.x] {
            Arguments {
                slices: vec![slice(v), slice(status)],
                scalars: vec![],
            }
            .launch(&self.validate, blocks(v.len())?, stream)?;
        }
        if let Correction::Piston {
            estimator,
            readout,
            target,
            measured,
            delta,
            project,
            difference,
            ..
        } = &self.stage
        {
            Arguments {
                slices: vec![
                    slice(estimator),
                    slice(&self.x),
                    slice(target),
                    slice(readout),
                    slice(&self.y),
                    slice(measured),
                ],
                scalars: vec![],
            }
            .launch(project, (target.len() + measured.len()) as u32, stream)?;
            Arguments {
                slices: vec![slice(target), slice(measured), slice(delta)],
                scalars: vec![],
            }
            .launch(difference, blocks(target.len())?, stream)?;
        }
        Ok(())
    }

    fn arguments(
        &self,
        _: usize,
        _: Option<&Vector>,
        out: &Vector,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let slices = match &self.stage {
            Correction::Neighbours {
                offsets,
                indices,
                weights,
                limits,
            } => vec![
                slice(&self.y),
                slice(&self.x),
                slice(offsets),
                slice(indices),
                slice(weights),
                slice(limits),
                slice(out),
                slice(status),
            ],
            Correction::Piston { lift, delta, .. } => vec![
                slice(&self.y),
                slice(lift),
                slice(delta),
                slice(out),
                slice(status),
            ],
        };
        Arguments {
            slices,
            scalars: vec![],
        }
    }
}

/// Two-input capture with failure-atomic publication of the corrected increment.
pub struct CudaPistonCorrection {
    replay: ResidentVector<Buffers>,
}

impl CudaPistonCorrection {
    /// Capture the target guard. The second input is the adopted command.
    pub fn neighbours(device: usize, p: &NeighbourRegularizationPlan<f32>) -> Result<Self, Error> {
        fn indices32(v: &[usize]) -> Result<Vec<u32>, Error> {
            v.iter()
                .map(|&j| u32::try_from(j).map_err(|_| Error::Invalid("neighbour index extent")))
                .collect()
        }
        let (offsets, indices) = p.layout();
        let (weights, limits) = p.coefficients();
        let n = limits.len();
        let replay = ResidentVector::capture(
            device,
            n,
            n,
            ("neighbour_regularization_f32", THREADS),
            None,
            None,
            |stream, module| {
                Ok(Buffers {
                    y: DeviceBuffer::zeroed(stream, n)?,
                    x: DeviceBuffer::zeroed(stream, n)?,
                    validate: module.load_function("compact_validate_f32")?,
                    stage: Correction::Neighbours {
                        offsets: parameter_buffer(stream, &indices32(offsets)?)?,
                        indices: parameter_buffer(stream, &indices32(indices)?)?,
                        weights: parameter_buffer(stream, weights)?,
                        limits: parameter_buffer(stream, limits)?,
                    },
                })
            },
        )?;
        Ok(Self { replay })
    }

    /// Capture modal replacement. The second input is the sensor vector.
    pub fn differential(device: usize, p: &DifferentialPistonPlan<f32>) -> Result<Self, Error> {
        let (n, k, m) = p.shape();
        if m > (i32::MAX as usize) / 64 {
            return Err(Error::Invalid("piston grid extent"));
        }
        let (e, l, u) = p.coefficients();
        let replay = ResidentVector::capture(
            device,
            n,
            n,
            ("piston_lift_f32", THREADS),
            None,
            None,
            |stream, module| {
                Ok(Buffers {
                    y: DeviceBuffer::zeroed(stream, n)?,
                    x: DeviceBuffer::zeroed(stream, k)?,
                    validate: module.load_function("compact_validate_f32")?,
                    stage: Correction::Piston {
                        estimator: parameter_buffer(stream, &mode_major(e, m))?,
                        readout: parameter_buffer(stream, &mode_major(l, m))?,
                        lift: parameter_buffer(stream, u)?,
                        target: DeviceBuffer::zeroed(stream, m * 32)?,
                        measured: DeviceBuffer::zeroed(stream, m * 32)?,
                        delta: DeviceBuffer::zeroed(stream, m)?,
                        project: module.load_function("piston_project_pair")?,
                        difference: module.load_function("piston_delta_f32")?,
                    },
                })
            },
        )?;
        Ok(Self { replay })
    }

    /// Supply both input ports, in declaration order.
    pub fn upload_inputs(&mut self, y: &[f32], x: &[f32]) -> Result<(), Error> {
        if y.len() != self.replay.prepared.buffers.y.len()
            || x.len() != self.replay.prepared.buffers.x.len()
        {
            return Err(GemvError::InputExtent.into());
        }
        self.replay
            .upload_operand(|b| &b.y, y, GemvError::InputExtent.into())?;
        self.replay
            .upload_operand(|b| &b.x, x, GemvError::InputExtent.into())
    }

    /// Writable addresses, valid until destruction. Finish both writes before replay.
    pub fn input_device_addresses(&self) -> (u64, u64) {
        let b = &self.replay.prepared.buffers;
        (b.y.cu_deviceptr(), b.x.cu_deviceptr())
    }

    /// Replay and publish only if both inputs and every result are finite.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| match rank {
            1 => Some(GemvError::NonFiniteInput.into()),
            2 => Some(GemvError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only published address. Finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Copy the most recent successful result.
    pub fn download_output(&mut self, out: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(out, GemvError::OutputExtent.into())
    }
}

struct TrackingBuffers {
    e: Vector,
    l: Vector,
    x: Vector,
    y: Vector,
    u: Vector,
    parts: Vector,
    first: Function,
    nx: u32,
    ny: u32,
}

impl Bindings for TrackingBuffers {
    fn staging_bytes(&self) -> usize {
        self.x.len().max(self.y.len()) * size_of::<f32>()
    }
    fn enqueue_before(
        &self,
        _: Option<u32>,
        _: usize,
        stream: &Stream,
        _: &Vector,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        Arguments {
            slices: vec![
                slice(&self.e),
                slice(&self.l),
                slice(&self.x),
                slice(&self.y),
                slice(&self.u),
                slice(&self.parts),
                slice(status),
            ],
            scalars: vec![self.nx, self.ny],
        }
        .launch(&self.first, self.parts.len() as u32, stream)
    }
    fn arguments(
        &self,
        _: usize,
        _: Option<&Vector>,
        out: &Vector,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![slice(&self.parts), slice(out), slice(status)],
            scalars: vec![self.nx, self.ny],
        }
    }
}

/// Simultaneous E*x, L*y and L*u with two levels of fixed-width FP32 reduction.
/// The output is three contiguous sets of modes. One owner per in-flight frame.
pub struct CudaTrackingProjections {
    replay: ResidentVector<TrackingBuffers>,
}

impl CudaTrackingProjections {
    /// Bind immutable calibration, the three frame inputs and private scratch.
    pub fn new(device: usize, p: &DifferentialPistonPlan<f32>) -> Result<Self, Error> {
        let (n, k, m) = p.shape();
        if n.max(k) > 65536 {
            return Err(Error::Invalid("tracking projection extent"));
        }
        let (e, l, _) = p.coefficients();
        let nx = blocks(k)?;
        let ny = blocks(n)?;
        // One final block per input and mode. Each first-pass chunk of
        // 256 terms consumes one entry in the private partials array.
        let replay = ResidentVector::capture(
            device,
            3 * m * 256,
            3 * m,
            ("tracking_finish", THREADS),
            None,
            None,
            |stream, module| {
                Ok(TrackingBuffers {
                    e: parameter_buffer(stream, &mode_major(e, m))?,
                    l: parameter_buffer(stream, &mode_major(l, m))?,
                    x: DeviceBuffer::zeroed(stream, k)?,
                    y: DeviceBuffer::zeroed(stream, n)?,
                    u: DeviceBuffer::zeroed(stream, n)?,
                    parts: DeviceBuffer::zeroed(stream, (nx + 2 * ny) as usize * m)?,
                    first: module.load_function("tracking_parts")?,
                    nx,
                    ny,
                })
            },
        )?;
        Ok(Self { replay })
    }

    /// Upload the measurements, increment and adopted command.
    pub fn upload_inputs(&mut self, x: &[f32], y: &[f32], u: &[f32]) -> Result<(), Error> {
        let b = &self.replay.prepared.buffers;
        if x.len() != b.x.len() || y.len() != b.y.len() || u.len() != b.u.len() {
            return Err(GemvError::InputExtent.into());
        }
        self.replay
            .upload_operand(|b| &b.x, x, GemvError::InputExtent.into())?;
        self.replay
            .upload_operand(|b| &b.y, y, GemvError::InputExtent.into())?;
        self.replay
            .upload_operand(|b| &b.u, u, GemvError::InputExtent.into())
    }

    /// Writable measurement, increment and adopted-command addresses.
    /// Complete writes before replay. Retain the owner until all uses finish.
    pub fn input_device_addresses(&self) -> (u64, u64, u64) {
        let b = &self.replay.prepared.buffers;
        (b.x.cu_deviceptr(), b.y.cu_deviceptr(), b.u.cu_deviceptr())
    }

    /// Publish all three projections together on success.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| match rank {
            1 => Some(GemvError::NonFiniteInput.into()),
            2 => Some(GemvError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only results until the next replay. Finish reads before destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Copy all three most recently published sets of modes.
    pub fn download_output(&mut self, out: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(out, GemvError::OutputExtent.into())
    }
}
