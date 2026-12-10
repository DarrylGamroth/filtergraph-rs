use std::sync::Arc;

use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{
    AlgorithmProcessResult, DeclarationParameterError, DeclarationProcessError,
    PixelCalibrationF32, PixelCalibrationF32Configuration, PixelCalibrationF32Error,
    PixelCalibrationPlan, PortError,
};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg, kernel_slice,
        kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async, memset_d8_async,
        parameter_buffer, pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::operations::{THREADS, grid},
};

struct Prepared {
    graph: Graph,
    _function: Function,
    stream: Arc<Stream>,
    _raw: DeviceBuffer<f32>,
    _calibrated: DeviceBuffer<f32>,
    flat: DeviceBuffer<f32>,
    background: DeviceBuffer<f32>,
    host_raw: PinnedHostBuffer<f32>,
    host_calibrated: PinnedHostBuffer<f32>,
}

/// Prepared `pixel-calibration-f32` for complete row-major detector frames.
///
/// A private CUDA Graph uploads raw pixels, evaluates the signed calibration,
/// and downloads the candidate and its validation status. Each call completes
/// on the private stream before publishing the caller's output. Other CUDA
/// users sharing the primary context must coordinate device-wide synchronization
/// with graph capture.
pub struct CudaPixelCalibrationF32 {
    plan: PixelCalibrationPlan<f32, f32>,
    prepared: GraphResources<Prepared>,
    faulted: bool,
}

impl CudaPixelCalibrationF32 {
    /// Validate the portable declaration and prepare its CUDA Graph.
    pub fn new(
        device: usize,
        configuration: PixelCalibrationF32Configuration,
    ) -> Result<Self, Error> {
        let (plan, _, formats) = PixelCalibrationF32::prepare(configuration)?.into_parts();
        let rows = formats[0].shape()[0];
        let columns = formats[0].shape()[1];
        let elements = plan.len();
        // The portable declaration guarantees that the pixel byte extent fits u32.
        let len = elements as u64;

        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function("calibrate_signed_pixels")?;
        let flat = parameter_buffer(&stream, plan.flat())?;
        let background = parameter_buffer(&stream, plan.background())?;
        let raw = DeviceBuffer::<f32>::zeroed(&stream, elements)?;
        let calibrated = DeviceBuffer::<f32>::zeroed(&stream, elements + 1)?;
        let host_raw = pinned::<f32>(stream.context(), elements)?;
        let mut host_calibrated = pinned::<f32>(stream.context(), elements + 1)?;
        let status = calibrated.cu_deviceptr() + len * size_of::<f32>() as u64;
        stream.synchronize()?;

        let slices = [
            kernel_slice::<f32>(raw.cu_deviceptr(), len),
            kernel_slice::<f32>(flat.cu_deviceptr(), len),
            kernel_slice::<f32>(background.cu_deviceptr(), len),
            kernel_slice::<f32>(calibrated.cu_deviceptr(), len),
            kernel_slice::<u32>(status, 1),
        ];
        let mut args: Vec<_> = slices
            .iter()
            .flatten()
            .map(kernel_arg)
            .chain([kernel_arg(&rows), kernel_arg(&columns)])
            .collect();
        let graph = capture(&stream, || {
            // SAFETY: All arguments refer to live, aligned, disjoint extents.
            // The atomic status occupies the extra word after the candidate.
            // The stream orders initialization and the combined download with
            // the kernel, so no non-atomic access overlaps an atomic access.
            unsafe {
                memcpy_htod_async(raw.cu_deviceptr(), host_raw.as_ptr(), elements, &stream)?;
                memset_d8_async(status, u8::MAX, size_of::<u32>(), &stream)?;
                launch_kernel_on_stream(
                    &function,
                    grid(len),
                    (THREADS, 1, 1),
                    0,
                    &stream,
                    &mut args,
                )?;
                memcpy_dtoh_async(
                    host_calibrated.as_mut_ptr(),
                    calibrated.cu_deviceptr(),
                    host_calibrated.len(),
                    &stream,
                )?;
            }
            Ok(())
        })?;
        drop(lifecycle);

        let calibration = Self {
            plan,
            prepared: GraphResources::new(
                stream.clone(),
                Prepared {
                    graph,
                    _function: function,
                    stream,
                    _raw: raw,
                    _calibrated: calibrated,
                    flat,
                    background,
                    host_raw,
                    host_calibrated,
                },
            ),
            faulted: false,
        };
        calibration.prepared.graph.upload()?;
        calibration.prepared.stream.synchronize()?;
        Ok(calibration)
    }

    /// Calibrate one complete frame. A rejection leaves the caller's output unchanged.
    /// A driver failure requires preparing a new instance.
    pub fn process(
        &mut self,
        raw: &[f32],
        calibrated: &mut [f32],
    ) -> Result<AlgorithmProcessResult, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let expected = self.plan.len();
        for actual in [raw.len(), calibrated.len()] {
            if actual != expected {
                return Err(
                    DeclarationProcessError::Port(PortError::Extent { expected, actual }).into(),
                );
            }
        }

        let prepared = &mut *self.prepared;
        prepared.host_raw.copy_from_slice(raw);
        // SAFETY: Prepared retains the kernel, device storage and private pinned staging.
        let result =
            unsafe { prepared.graph.launch() }.and_then(|()| prepared.stream.synchronize());
        self.faulted = result.is_err();
        result?;
        let status = prepared.host_calibrated[expected].to_bits();
        if status != u32::MAX {
            let error = if status & 1 == 0 {
                PixelCalibrationF32Error::NonFiniteInput
            } else {
                PixelCalibrationF32Error::NonFiniteOutput
            };
            return Err(DeclarationProcessError::Algorithm(error).into());
        }
        calibrated.copy_from_slice(&prepared.host_calibrated[..expected]);
        Ok(AlgorithmProcessResult::complete())
    }

    /// Reset the operation while retaining the adopted calibration.
    pub fn reset(&mut self) {
        // Every replay replaces the entire candidate frame and status.
    }

    /// Adopt a complete detector-coordinate flat plane in row-major order.
    pub fn replace_flat(&mut self, flat: &[f32]) -> Result<(), Error> {
        self.replace(Some(flat), None)
    }

    /// Adopt a complete detector-coordinate background plane in row-major order.
    pub fn replace_background(&mut self, background: &[f32]) -> Result<(), Error> {
        self.replace(None, Some(background))
    }

    /// Validate and adopt a paired flat and background update.
    pub fn replace_calibration(&mut self, flat: &[f32], background: &[f32]) -> Result<(), Error> {
        self.replace(Some(flat), Some(background))
    }

    fn replace(&mut self, flat: Option<&[f32]>, background: Option<&[f32]>) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let mut replacement = self.plan.clone();
        if let Some(values) = flat {
            replacement = replacement
                .with_flat(values)
                .map_err(DeclarationParameterError::Algorithm)?;
        }
        if let Some(values) = background {
            replacement = replacement
                .with_background(values)
                .map_err(DeclarationParameterError::Algorithm)?;
        }
        let prepared = &mut *self.prepared;
        for (changed, values, destination) in [
            (flat.is_some(), replacement.flat(), &prepared.flat),
            (
                background.is_some(),
                replacement.background(),
                &prepared.background,
            ),
        ] {
            if !changed {
                continue;
            }
            // Processing is serialized, so this update can reuse the frame
            // upload's pinned buffer. Each copy must finish before it is reused.
            prepared.host_raw.copy_from_slice(values);
            let upload = unsafe {
                memcpy_htod_async(
                    destination.cu_deviceptr(),
                    prepared.host_raw.as_ptr(),
                    values.len(),
                    &prepared.stream,
                )
            };
            let completion = prepared.stream.synchronize();
            // A failed upload after another plane was written invalidates replay.
            self.faulted = upload.is_err() || completion.is_err();
            completion?;
            upload?;
        }
        self.plan = replacement;
        Ok(())
    }
}
