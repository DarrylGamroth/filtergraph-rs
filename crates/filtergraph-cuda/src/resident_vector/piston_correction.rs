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
            for (matrix, vector, partial) in
                [(estimator, &self.x, target), (readout, &self.y, measured)]
            {
                Arguments {
                    slices: vec![slice(matrix), slice(vector), slice(partial)],
                    scalars: vec![],
                }
                .launch(project, partial.len() as u32, stream)?;
            }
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
        if m > (i32::MAX as usize) / 32 {
            return Err(Error::Invalid("piston grid extent"));
        }
        let (e, l, u) = p.coefficients();
        // Each warp reads contiguous coordinates of one mode.
        let transpose = |a: &[f32]| -> Vec<f32> {
            (0..m)
                .flat_map(|i| a.chunks_exact(m).map(move |col| col[i]))
                .collect()
        };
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
                        estimator: parameter_buffer(stream, &transpose(e))?,
                        readout: parameter_buffer(stream, &transpose(l))?,
                        lift: parameter_buffer(stream, u)?,
                        target: DeviceBuffer::zeroed(stream, m * 32)?,
                        measured: DeviceBuffer::zeroed(stream, m * 32)?,
                        delta: DeviceBuffer::zeroed(stream, m)?,
                        project: module.load_function("compact_project")?,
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
