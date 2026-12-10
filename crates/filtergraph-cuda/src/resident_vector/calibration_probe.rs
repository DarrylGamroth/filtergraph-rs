//! Source graphs with resident command, probe step and random sequence state.
use super::{Arguments, Bindings, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, kernel_slice, parameter_buffer, write_parameter},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, CalibrationProbePolarity, DocrimeBinaryExcitationPlan,
    DocrimeExcitationPlan, HadamardPushPullPlan, ModalPushPullPlan, ZonalPushPullPlan,
};
use std::sync::Arc;

enum Probe {
    Modal(ModalPushPullPlan<f32>),
    Zonal(ZonalPushPullPlan<f32>),
    Hadamard(HadamardPushPullPlan<f32>),
}
impl Probe {
    fn calibration(&self) -> &[f32] {
        match self {
            Self::Modal(p) => p.positive_commands(),
            Self::Zonal(p) => p.amplitudes(),
            Self::Hadamard(p) => p.amplitudes(),
        }
    }
}

struct ProbeBuffers {
    calibration: DeviceBuffer<f32>,
    // Two naturally aligned words. Byte offsets 0, 8 and 9 are the portable
    // pattern-index, polarity and completes-cycle ports in a single allocation.
    step: [DeviceBuffer<[u64; 2]>; 2],
    coordinates: usize,
    patterns: u32,
    kind: u32,
}
impl Bindings for ProbeBuffers {
    const CHECK_STATUS: bool = false;
    const TRACK_PUBLICATION: bool = true;
    fn launch_lanes(&self) -> Option<usize> {
        Some(self.coordinates)
    }
    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.calibration),
                previous.map_or_else(
                    || kernel_slice::<[u64; 2]>(0, 0),
                    |_| slice(&self.step[1 - slot]),
                ),
                slice(&self.step[slot]),
                slice(output),
            ],
            scalars: vec![self.patterns, self.kind],
        }
    }
}

/// Periodic positive and negative excitations with device-resident step telemetry.
/// Finish external reads in the preparing primary context before replay or destruction.
pub struct CudaCalibrationProbe {
    graph: ResidentVector<ProbeBuffers>,
    plan: Probe,
}
impl CudaCalibrationProbe {
    /// Prepare calibrated modal rows in their declared order.
    pub fn modal(device: usize, plan: &ModalPushPullPlan<f32>) -> Result<Self, Error> {
        Self::new(device, Probe::Modal(plan.clone()))
    }
    /// Prepare individual corrector-coordinate probes.
    pub fn zonal(device: usize, plan: &ZonalPushPullPlan<f32>) -> Result<Self, Error> {
        Self::new(device, Probe::Zonal(plan.clone()))
    }
    /// Prepare positive and negative rows of the declaration's Hadamard sequence.
    pub fn hadamard(device: usize, plan: &HadamardPushPullPlan<f32>) -> Result<Self, Error> {
        Self::new(device, Probe::Hadamard(plan.clone()))
    }
    fn new(device: usize, plan: Probe) -> Result<Self, Error> {
        let (kind, coordinates, patterns) = match &plan {
            Probe::Modal(p) => (0, p.corrector_coordinate_count(), p.mode_count()),
            Probe::Zonal(p) => (1, p.len(), p.len()),
            Probe::Hadamard(p) => (2, p.len(), p.order()),
        };
        let patterns = patterns
            .try_into()
            .map_err(|_| Error::Invalid("pattern count exceeds the CUDA launch argument"))?;
        // Four floats of pinned staging can hold the entire two-word telemetry record.
        let graph = ResidentVector::prepare(
            device,
            coordinates.max(4),
            coordinates,
            "push_pull_probe_f32",
            |stream, _| {
                Ok(ProbeBuffers {
                    calibration: parameter_buffer(stream, plan.calibration())?,
                    step: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    coordinates,
                    patterns,
                    kind,
                })
            },
        )?;
        Ok(Self { graph, plan })
    }

    /// Generate one excitation and publish all four ports together.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.graph.process(|_| None)
    }
    /// Return to positive pattern zero on the next replay. Retain the previous publication.
    pub fn reset(&mut self) {
        self.graph.reset_current();
    }
    /// Read-only addresses in excitation, pattern-index, polarity and completes-cycle order.
    pub fn output_device_addresses(&self) -> Result<[u64; 4], Error> {
        let slot = self.graph.published_slot()?;
        let step = self.graph.prepared.buffers.step[slot].cu_deviceptr();
        Ok([
            self.graph.output_device_address()?,
            step,
            step + 8,
            step + 9,
        ])
    }
    /// Download the most recent excitation in corrector-coordinate order.
    pub fn download_excitation(&mut self, values: &mut [f32]) -> Result<(), Error> {
        self.graph
            .download_output(values, Error::Invalid("incorrect excitation extent"))
    }
    /// Download zero-based pattern index, polarity and cycle completion together.
    pub fn download_step(&mut self) -> Result<(u64, CalibrationProbePolarity, bool), Error> {
        let mut record = [[0u64; 2]];
        self.graph.download_port(
            |b, slot| &b.step[slot],
            &mut record,
            Error::Invalid("incorrect calibration step extent"),
        )?;
        let [index, flags] = record[0];
        let flags = flags.to_le_bytes();
        let polarity = if flags[0] == 0 {
            CalibrationProbePolarity::Positive
        } else {
            CalibrationProbePolarity::Negative
        };
        Ok((index, polarity, flags[1] != 0))
    }
    /// Replace modal positive commands with an equal-shape row-major bank.
    pub fn replace_positive_commands(&mut self, values: &[f32]) -> Result<(), Error> {
        let Probe::Modal(p) = &self.plan else {
            return Err(Error::Invalid(
                "positive-command bank requires a modal probe",
            ));
        };
        self.replace(Probe::Modal(p.with_positive_commands(Arc::from(values))?))
    }
    /// Replace per-coordinate zonal or Hadamard amplitudes without advancing the sequence.
    pub fn replace_amplitudes(&mut self, values: &[f32]) -> Result<(), Error> {
        self.graph.ensure_healthy()?;
        if values.len() != self.graph.prepared.buffers.coordinates {
            return Err(Error::Invalid("incorrect probe amplitude extent"));
        }
        let next = match &self.plan {
            Probe::Modal(_) => {
                return Err(Error::Invalid("modal probes use a positive-command bank"));
            }
            Probe::Zonal(_) => Probe::Zonal(ZonalPushPullPlan::new(values)?),
            Probe::Hadamard(_) => Probe::Hadamard(HadamardPushPullPlan::new(values)?),
        };
        self.replace(next)
    }
    fn replace(&mut self, plan: Probe) -> Result<(), Error> {
        self.graph.ensure_healthy()?;
        let updated = write_parameter(&self.graph.prepared.buffers.calibration, plan.calibration());
        self.graph.faulted = matches!(updated, Err(Error::Driver(_)));
        updated?;
        self.plan = plan;
        Ok(())
    }
}

struct RandomBuffers {
    amplitudes: DeviceBuffer<f32>,
    seed: DeviceBuffer<u64>,
    state: [DeviceBuffer<u64>; 2],
    binary: bool,
}
impl Bindings for RandomBuffers {
    const CHECK_STATUS: bool = false;
    const TRACK_PUBLICATION: bool = true;
    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Arguments {
        let previous = previous.map_or(&self.seed, |_| &self.state[1 - slot]);
        Arguments {
            slices: vec![
                slice(&self.amplitudes),
                slice(previous),
                slice(&self.state[slot]),
                slice(output),
            ],
            scalars: vec![u32::from(self.binary)],
        }
    }
}

/// Deterministic continuous or binary DO-CRIME excitation with device-resident SplitMix64 state.
/// Consume published vectors on the preparing device before replay or destruction.
pub struct CudaDocrimeExcitation {
    graph: ResidentVector<RandomBuffers>,
    seed: u64,
}
impl CudaDocrimeExcitation {
    /// Prepare the continuous uniform excitation declaration.
    pub fn continuous(device: usize, plan: &DocrimeExcitationPlan<f32>) -> Result<Self, Error> {
        Self::new(device, plan.amplitudes(), plan.seed(), false)
    }
    /// Prepare the two-level binary excitation declaration.
    pub fn binary(device: usize, plan: &DocrimeBinaryExcitationPlan<f32>) -> Result<Self, Error> {
        Self::new(device, plan.amplitudes(), plan.seed(), true)
    }
    fn new(device: usize, amps: &[f32], seed: u64, binary: bool) -> Result<Self, Error> {
        let graph = ResidentVector::prepare(
            device,
            amps.len(),
            amps.len(),
            "docrime_excitation_f32",
            |stream, _| {
                Ok(RandomBuffers {
                    amplitudes: parameter_buffer(stream, amps)?,
                    seed: parameter_buffer(stream, &[seed])?,
                    state: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    binary,
                })
            },
        )?;
        Ok(Self { graph, seed })
    }
    /// Publish the next excitation and commit its advanced random state.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.graph.process(|_| None)
    }
    /// Restart at the prepared seed on the next replay.
    pub fn reset(&mut self) {
        self.graph.reset_current();
    }
    /// Read-only excitation vector in the preparing primary context.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.graph.output_device_address()
    }
    /// Download the last generated excitation.
    pub fn download(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.graph
            .download_output(output, Error::Invalid("incorrect excitation extent"))
    }
    /// Adopt positive finite per-coordinate amplitudes while preserving the random sequence.
    pub fn replace_amplitudes(&mut self, values: &[f32]) -> Result<(), Error> {
        self.graph.ensure_healthy()?;
        let buffers = &self.graph.prepared.buffers;
        if values.len() != buffers.amplitudes.len() {
            return Err(Error::Invalid("incorrect excitation amplitude extent"));
        }
        if buffers.binary {
            DocrimeBinaryExcitationPlan::new(values, self.seed)?;
        } else {
            DocrimeExcitationPlan::new(values, self.seed)?;
        }
        let result = write_parameter(&buffers.amplitudes, values);
        self.graph.faulted = matches!(result, Err(Error::Driver(_)));
        result
    }
}
