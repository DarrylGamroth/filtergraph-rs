//! Each detector capture retains its own results until the publishing member.
use super::adapter::{Cuda, Execution, Failure, Plan, Workspace};
use super::context::{self, Device};
use super::pixels::Outcome;
use filtergraph_algorithms::*;
use filtergraph_cuda::{CudaCalibratedShackHartmannImage, CudaSccChoppedResidual, Error};
use filtergraph_fgn::{Bool8, OutputBuffers, abi};

pub(super) type Node<D> = Cuda<D>;

pub(super) fn plan<'a, D: Execution>(
    plan: &'a Plan<D>,
    workspace: &Workspace<D>,
) -> Option<&'a D::Plan> {
    (!workspace.failed && workspace.group.is_none() && workspace.device.is_some())
        .then_some(&plan.scientific)
}

fn device<T>(f: impl FnOnce() -> Result<T, Failure>) -> Result<T, i32> {
    context::preserve(f).map_err(|error| match error {
        Failure::Device => abi::EFAULT,
        _ => abi::EINVAL,
    })
}

fn validity(bytes: &[u8], outputs: &mut OutputBuffers<'_>, port: usize) -> Result<(), i32> {
    for (dst, &value) in outputs
        .slice_mut::<Bool8>(port, bytes.len())?
        .iter_mut()
        .zip(bytes)
    {
        if value > 1 {
            return Err(abi::EINVAL);
        }
        *dst = Bool8::new(value == 1);
    }
    Ok(())
}

pub(super) struct Windows {
    graph: Box<Device<CudaCalibratedShackHartmannImage>>,
    bytes: Vec<u8>,
}

impl Windows {
    pub(super) fn new(
        cal: &PixelCalibrationPlan<f32, u16>,
        spots: &ShackHartmannImagePlan<f32>,
    ) -> Option<Self> {
        let graph =
            Device::capture(|| CudaCalibratedShackHartmannImage::new(super::DEVICE, spots, cal))
                .ok()?;
        Some(Self {
            graph,
            bytes: vec![0; spots.measurement().len()],
        })
    }

    pub(super) fn measure(&mut self, raw: &[u16]) -> Result<(), i32> {
        let graph = self.graph.get_mut();
        device(|| {
            graph.upload_input(raw)?;
            graph.process()?;
            Ok(())
        })
    }

    pub(super) fn publish(&mut self, outputs: &mut OutputBuffers<'_>) -> Result<(), i32> {
        let n = self.bytes.len();
        let graph = self.graph.get_mut();
        device(|| {
            graph.download_slopes(outputs.f32_mut(0, 2 * n).map_err(|_| Failure::Invalid)?)?;
            graph.download_flux(outputs.f32_mut(1, n).map_err(|_| Failure::Invalid)?)?;
            graph.download_validity(&mut self.bytes)?;
            Ok(())
        })?;
        validity(&self.bytes, outputs, 2)
    }
}

pub(super) struct Residual {
    graph: Box<Device<CudaSccChoppedResidual>>,
    bytes: Vec<u8>,
}

impl Residual {
    pub(super) fn new(plan: SccChoppedResidualPlan) -> Option<Self> {
        let graph = Device::capture(|| CudaSccChoppedResidual::new(super::DEVICE, &plan)).ok()?;
        Some(Self {
            graph,
            bytes: vec![0; plan.selection().len()],
        })
    }

    pub(super) fn stage(&mut self, image: &[f32], _: Option<SampleMetadata>) -> Result<(), i32> {
        device(|| Ok(self.graph.get_mut().upload_input(image)?))
    }

    pub(super) fn commit(&mut self, sample: Option<SampleMetadata>) -> Result<Outcome, i32> {
        let graph = self.graph.get_mut();
        device(|| match graph.process(sample) {
            Ok(_) => Ok(Outcome::Accepted),
            Err(Error::SccPixelResidual(SccPixelResidualError::IncompletePair)) => {
                Ok(Outcome::Priming)
            }
            Err(Error::SccPixelResidual(SccPixelResidualError::InsufficientValidPixels)) => {
                Ok(Outcome::Insufficient)
            }
            Err(Error::ChoppedImageDifference(_)) => Ok(Outcome::Invalid),
            Err(error) => Err(error.into()),
        })
    }

    pub(super) fn publish(&mut self, outputs: &mut OutputBuffers<'_>, n: usize) -> Result<(), i32> {
        let graph = self.graph.get_mut();
        device(|| {
            graph.download_output(outputs.f32_mut(0, n).map_err(|_| Failure::Invalid)?)?;
            graph.download_fraction(outputs.f32_mut(2, 1).map_err(|_| Failure::Invalid)?)?;
            graph.download_validity(&mut self.bytes)?;
            Ok(())
        })?;
        validity(&self.bytes, outputs, 1)
    }

    pub(super) fn reset(&mut self) {
        self.graph.get_mut().reset();
    }
}
