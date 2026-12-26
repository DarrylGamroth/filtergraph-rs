//! Prepared CUDA Oxide surface projection and synchronous host replay.
use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, kernel_arg, kernel_slice, kernel_stream, load_kernels,
        parameter_buffer, write_parameter,
    },
};
use cuda_bindings as cuda;
use cuda_core::{DeviceCopy, IntoResult, launch_kernel_cooperative_on_stream};
use filtergraph_algorithms::{CoupledSurfacePlan, SurfaceOutcome};

/// Cooperative grid with fixed device calibration, command and scratch storage.
pub struct CudaCoupledSurface {
    function: Function,
    blocks: u32,
    dimensions: [u32; 4],
    stroke: f32,
    command: DeviceBuffer<f32>,
    previous: DeviceBuffer<f32>,
    index: DeviceBuffer<u32>,
    basis: DeviceBuffer<f64>,
    edges: DeviceBuffer<u32>,
    links: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f64>,
    power: DeviceBuffer<f64>,
    temp: DeviceBuffer<u64>,
    surface: DeviceBuffer<u64>,
    words: DeviceBuffer<u32>,
    pages: DeviceBuffer<u32>,
    batch: DeviceBuffer<u32>,
    info: DeviceBuffer<u32>,
    limits: DeviceBuffer<f64>,
}

fn slice<T>(v: &DeviceBuffer<T>) -> [u64; 2] {
    kernel_slice::<T>(v.cu_deviceptr(), v.len() as u64)
}

fn read<T: DeviceCopy>(src: &DeviceBuffer<T>, dst: &mut [T]) -> Result<(), Error> {
    assert_eq!(dst.len(), src.len());
    src.stream().synchronize()?;
    // SAFETY: the owning stream has completed. The synchronous copy uses
    // equal extents and releases the exclusive host borrow before returning.
    unsafe {
        cuda::cuMemcpyDtoH_v2(
            dst.as_mut_ptr().cast(),
            src.cu_deviceptr(),
            size_of_val(dst),
        )
    }
    .result()?;
    Ok(())
}

impl CudaCoupledSurface {
    /// Upload a validated CPU calibration. Use one instance per in-flight solve.
    pub fn new(device: usize, plan: &CoupledSurfacePlan) -> Result<Self, Error> {
        let c = plan.calibration();
        let l = c.limits;
        // Outgoing x and y edges, one-based. Repeated pairs require the
        // ordered general scan if they exceed the bound.
        let mut links = vec![0_u32; 2 * c.index.len()];
        for (e, pair) in c.edges.chunks_exact(2).enumerate() {
            let slot = 2 * pair[0] as usize + usize::from(pair[1] != pair[0] + 1);
            links[slot] = if links[slot] == 0 {
                e as u32 + 1
            } else {
                u32::MAX
            };
        }
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function("coupled_surface_f32")?;
        let mut blocks = 0;
        // SAFETY: the device belongs to the current context. The driver
        // writes a single integer into the local output.
        unsafe {
            cuda::cuDeviceGetAttribute(
                &mut blocks,
                cuda::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                stream.context().cu_device(),
            )
        }
        .result()?;
        Ok(Self {
            function,
            blocks: blocks as u32,
            dimensions: [c.side as u32, c.width as u32, c.narrow as u32, l.max_sweeps],
            stroke: l.stroke,
            command: DeviceBuffer::zeroed(&stream, c.count)?,
            previous: DeviceBuffer::zeroed(&stream, c.count)?,
            index: parameter_buffer(&stream, &c.index)?,
            basis: parameter_buffer(&stream, &c.basis)?,
            edges: parameter_buffer(&stream, &c.edges)?,
            links: parameter_buffer(&stream, &links)?,
            offsets: parameter_buffer(&stream, &c.offsets)?,
            ids: parameter_buffer(&stream, &c.ids)?,
            weights: parameter_buffer(&stream, &c.weights)?,
            power: parameter_buffer(&stream, &c.power)?,
            temp: DeviceBuffer::zeroed(&stream, c.index.len())?,
            surface: DeviceBuffer::zeroed(&stream, c.index.len())?,
            words: DeviceBuffer::zeroed(&stream, c.power.len().div_ceil(32))?,
            pages: DeviceBuffer::zeroed(&stream, c.power.len().div_ceil(1024))?,
            batch: DeviceBuffer::zeroed(&stream, 18)?,
            info: DeviceBuffer::zeroed(&stream, 5)?,
            limits: parameter_buffer(
                &stream,
                &[
                    l.stroke.into(),
                    l.slew.into(),
                    l.difference,
                    l.inset,
                    c.margin,
                    if plan.uses_fused_scan() { 1.0 } else { 0.0 },
                ],
            )?,
        })
    }

    fn launch(&self) -> Result<(), Error> {
        let slices = [
            slice(&self.command),
            slice(&self.previous),
            slice(&self.index),
            slice(&self.basis),
            slice(&self.edges),
            slice(&self.links),
            slice(&self.offsets),
            slice(&self.ids),
            slice(&self.weights),
            slice(&self.power),
            slice(&self.temp),
            slice(&self.surface),
            slice(&self.words),
            slice(&self.pages),
            slice(&self.batch),
            slice(&self.info),
            slice(&self.limits),
        ];
        let mut args = [std::ptr::null_mut(); 38];
        for (arg, src) in args.iter_mut().zip(
            slices
                .iter()
                .flatten()
                .map(kernel_arg)
                .chain(self.dimensions.iter().map(kernel_arg)),
        ) {
            *arg = src;
        }
        // SAFETY: the slices and scalars follow coupled_surface_f32's ABI.
        // Each extent comes from the same validated plan. All storage is
        // owned on one stream through completion. Grid barriers require a
        // cooperative launch, with one 256-thread block per SM.
        unsafe {
            launch_kernel_cooperative_on_stream(
                &self.function,
                (self.blocks, 1, 1),
                (256, 1, 1),
                0,
                self.command.stream(),
                &mut args,
            )?
        };
        Ok(())
    }

    /// Project a host command against a previously accepted feasible command.
    /// Includes uploads and readback for offline validation.
    pub fn project(
        &mut self,
        command: &mut [f32],
        previous: &[f32],
    ) -> Result<SurfaceOutcome, Error> {
        if command.len() != self.command.len()
            || previous.len() != command.len()
            || !command.iter().all(|v| v.is_finite())
            || !previous.iter().all(|v| v.abs() <= self.stroke)
        {
            return Err(Error::Invalid("invalid surface demand or prior"));
        }
        write_parameter(&self.command, command)?;
        write_parameter(&self.previous, previous)?;
        self.launch()?;
        let mut info = [0; 5];
        read(&self.info, &mut info)?;
        read(&self.command, command)?;
        Ok(SurfaceOutcome {
            sweeps: info[2],
            held: info[3] != 0,
            checks: info[4],
        })
    }
}
