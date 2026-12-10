//! Complete-frame flux and slope diagnostics.
use super::{Arguments, Bindings, DeviceBuffer, ResidentVector, kernel_slice, slice};
use crate::Error;
use cuda_core::bytemuck::cast_slice;
use filtergraph_algorithms::{
    AlgorithmProcessResult, ShackHartmannSummaryError, ShackHartmannSummaryPlan,
};

struct Inputs {
    slopes: DeviceBuffer<f32>,
    flux: DeviceBuffer<f32>,
    validity: DeviceBuffer<u8>,
}

impl Bindings for Inputs {
    const CHECK_STATUS: bool = false;

    fn launch_lanes(&self) -> Option<usize> {
        Some(1)
    }

    fn arguments(
        &self,
        _: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Arguments {
        summary_arguments(&self.slopes, &self.flux, &self.validity, output)
    }
}

pub(super) const KERNEL: &str = "shack_hartmann_summary_f32";

pub(super) fn summary_arguments(
    slopes: &DeviceBuffer<f32>,
    flux: &DeviceBuffer<f32>,
    validity: &DeviceBuffer<u8>,
    output: &DeviceBuffer<f32>,
) -> Arguments {
    debug_assert_eq!(slopes.len(), 2 * flux.len());
    debug_assert_eq!(validity.len(), flux.len());
    debug_assert_eq!(output.len(), 8);
    Arguments {
        slices: vec![
            kernel_slice::<[f32; 2]>(slopes.cu_deviceptr(), flux.len() as u64),
            slice(flux),
            slice(validity),
            kernel_slice::<[f32; 8]>(output.cu_deviceptr(), 1),
        ],
        scalars: vec![],
    }
}

/// Eight diagnostic fields for a complete Shack–Hartmann frame.
/// Finish external writes to the three inputs before replay. All addresses
/// belong to the prepared device's primary context. Complete external access
/// before replay or destruction.
pub struct CudaShackHartmannSummary {
    replay: ResidentVector<Inputs>,
}

fn extent(port: &'static str, expected: usize, actual: usize) -> Error {
    ShackHartmannSummaryError::PortExtent {
        port,
        expected,
        actual,
    }
    .into()
}

impl CudaShackHartmannSummary {
    /// Prepare for the plan's fixed subaperture count.
    pub fn new(device: usize, plan: &ShackHartmannSummaryPlan) -> Result<Self, Error> {
        let n = plan.subaperture_count();
        let replay = ResidentVector::prepare(device, 2 * n, 8, KERNEL, |s, _| {
            Ok(Inputs {
                slopes: DeviceBuffer::zeroed(s, 2 * n)?,
                flux: DeviceBuffer::zeroed(s, n)?,
                validity: DeviceBuffer::zeroed(s, n)?,
            })
        })?;
        Ok(Self { replay })
    }

    /// Writable input address, holding interleaved FP32 X/Y pairs.
    pub fn slopes_device_address(&self) -> u64 {
        self.replay.prepared.buffers.slopes.cu_deviceptr()
    }

    /// Writable input address, holding one FP32 flux per subaperture.
    pub fn flux_device_address(&self) -> u64 {
        self.replay.prepared.buffers.flux.cu_deviceptr()
    }

    /// Writable input address, holding one Boolean byte (0 or 1) per subaperture.
    pub fn validity_device_address(&self) -> u64 {
        self.replay.prepared.buffers.validity.cu_deviceptr()
    }

    /// Upload all three host inputs for one frame, validating extents before the first copy.
    pub fn upload_inputs(
        &mut self,
        slopes: &[f32],
        flux: &[f32],
        validity: &[bool],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let n = self.replay.prepared.buffers.flux.len();
        let ports = [
            ("slopes", 2 * n, slopes.len()),
            ("flux", n, flux.len()),
            ("validity", n, validity.len()),
        ];
        for (port, expected, actual) in ports {
            if expected != actual {
                return Err(extent(port, expected, actual));
            }
        }
        self.replay
            .upload_operand(|b| &b.slopes, slopes, extent("slopes", 2 * n, slopes.len()))?;
        self.replay
            .upload_operand(|b| &b.flux, flux, extent("flux", n, flux.len()))?;
        self.replay.upload_operand(
            |b| &b.validity,
            cast_slice(validity),
            extent("validity", n, validity.len()),
        )
    }

    /// Compute the counts, valid flux, RMS and mean slopes in one kernel.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|_| None)
    }

    /// Read-only address of the last eight published fields. Refresh after each replay.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Copy all eight fields to host memory on request.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let err = extent("summary", 8, output.len());
        self.replay.download_output(output, err)
    }
}
