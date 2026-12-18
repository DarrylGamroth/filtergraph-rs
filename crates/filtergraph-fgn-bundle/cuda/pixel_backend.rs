//! Each detector capture retains its own results until the publishing member.
use super::adapter::{Cuda, Execution, Failure, Plan, Workspace};
use super::context::{self, Device};
use super::group::Detector;
use super::pixels::{Chain, Outcome};
use filtergraph_algorithms::*;
use filtergraph_cuda::{
    CudaCalibratedShackHartmannImage, CudaGroupStage, CudaSccChoppedResidual, Error,
};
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
    context::preserve(f).map_err(code)
}
fn code(error: Failure) -> i32 {
    match error {
        Failure::Device => abi::EFAULT,
        _ => abi::EINVAL,
    }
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

impl Detector {
    fn publish_measurement(&self, outputs: &mut OutputBuffers<'_>) -> Result<(), i32> {
        self.with(|group| {
            if group.uses_standalone() {
                let values = outputs
                    .f32_mut(0, self.measurement_len())
                    .map_err(|_| Failure::Invalid)?;
                context::preserve(|| Ok(group.download_detector(values)?))?;
            }
            Ok(())
        })
        .map_err(code)
    }

    fn reset(&self) -> Result<(), i32> {
        self.with(|group| {
            group.reset_member(0);
            if group.is_faulted() {
                Err(Failure::Device)
            } else {
                Ok(())
            }
        })
        .map_err(code)
    }
}

pub(super) enum Windows {
    Standalone {
        graph: Box<Device<CudaCalibratedShackHartmannImage>>,
        bytes: Vec<u8>,
    },
    Chain(Detector),
}

impl Windows {
    pub(super) fn new(
        cal: &PixelCalibrationPlan<f32, u16>,
        spots: &ShackHartmannImagePlan<f32>,
        chain: Option<Chain<'_>>,
    ) -> Option<Self> {
        if let Some(chain) = chain
            && let Some(detector) = Detector::new(chain, 2 * spots.measurement().len(), || {
                Ok(CudaGroupStage::Windows(Box::new(
                    CudaCalibratedShackHartmannImage::new(super::DEVICE, spots, cal)?,
                )))
            })
        {
            return Some(Self::Chain(detector));
        }
        let graph =
            Device::capture(|| CudaCalibratedShackHartmannImage::new(super::DEVICE, spots, cal))
                .ok()?;
        Some(Self::Standalone {
            graph,
            bytes: vec![0; spots.measurement().len()],
        })
    }

    pub(super) fn measure(&mut self, raw: &[u16]) -> Result<(), i32> {
        device(|| match self {
            Self::Chain(d) => d.with(|group| Ok(group.measure_windows(raw)?)),
            Self::Standalone { graph, .. } => {
                let graph = graph.get_mut();
                graph.upload_input(raw)?;
                graph.process()?;
                Ok(())
            }
        })
    }

    pub(super) fn publish(&mut self, outputs: &mut OutputBuffers<'_>) -> Result<(), i32> {
        let (graph, bytes) = match self {
            Self::Chain(d) => return d.publish_measurement(outputs),
            Self::Standalone { graph, bytes } => (graph, bytes),
        };
        let n = bytes.len();
        let graph = graph.get_mut();
        device(|| {
            graph.download_slopes(outputs.f32_mut(0, 2 * n).map_err(|_| Failure::Invalid)?)?;
            graph.download_flux(outputs.f32_mut(1, n).map_err(|_| Failure::Invalid)?)?;
            graph.download_validity(bytes)?;
            Ok(())
        })?;
        validity(bytes, outputs, 2)
    }

    pub(super) fn reset(&mut self) -> Result<(), i32> {
        match self {
            Self::Standalone { .. } => Ok(()),
            Self::Chain(d) => d.reset(),
        }
    }
}

pub(super) enum Residual {
    Standalone {
        graph: Box<Device<CudaSccChoppedResidual>>,
        bytes: Vec<u8>,
    },
    Chain(Detector),
}

impl Residual {
    pub(super) fn new(plan: SccChoppedResidualPlan, chain: Option<Chain<'_>>) -> Option<Self> {
        if let Some(chain) = chain
            && let Some(detector) = Detector::new(chain, plan.selection().len(), || {
                Ok(CudaGroupStage::Chopped(Box::new(
                    CudaSccChoppedResidual::new(super::DEVICE, &plan)?,
                )))
            })
        {
            return Some(Self::Chain(detector));
        }
        let graph = Device::capture(|| CudaSccChoppedResidual::new(super::DEVICE, &plan)).ok()?;
        Some(Self::Standalone {
            graph,
            bytes: vec![0; plan.selection().len()],
        })
    }

    pub(super) fn stage(&mut self, image: &[f32], _: Option<SampleMetadata>) -> Result<(), i32> {
        device(|| match self {
            Self::Standalone { graph, .. } => Ok(graph.get_mut().upload_input(image)?),
            Self::Chain(d) => d.with(|group| Ok(group.stage_chopped(image)?)),
        })
    }

    pub(super) fn commit(&mut self, sample: Option<SampleMetadata>) -> Result<Outcome, i32> {
        device(|| {
            let outcome = |result: Result<(), Error>| match result {
                Ok(()) => Ok(Outcome::Accepted),
                Err(Error::SccPixelResidual(SccPixelResidualError::IncompletePair)) => {
                    Ok(Outcome::Priming)
                }
                Err(Error::SccPixelResidual(SccPixelResidualError::InsufficientValidPixels)) => {
                    Ok(Outcome::Insufficient)
                }
                Err(Error::ChoppedImageDifference(_)) => Ok(Outcome::Invalid),
                Err(error) => Err(error.into()),
            };
            match self {
                Self::Standalone { graph, .. } => {
                    outcome(graph.get_mut().process(sample).map(|_| ()))
                }
                Self::Chain(d) => d.with(|group| outcome(group.commit_chopped(sample).map(|_| ()))),
            }
        })
    }

    pub(super) fn publish(&mut self, outputs: &mut OutputBuffers<'_>, n: usize) -> Result<(), i32> {
        let (graph, bytes) = match self {
            Self::Chain(d) => return d.publish_measurement(outputs),
            Self::Standalone { graph, bytes } => (graph, bytes),
        };
        let graph = graph.get_mut();
        device(|| {
            graph.download_output(outputs.f32_mut(0, n).map_err(|_| Failure::Invalid)?)?;
            graph.download_fraction(outputs.f32_mut(2, 1).map_err(|_| Failure::Invalid)?)?;
            graph.download_validity(bytes)?;
            Ok(())
        })?;
        validity(bytes, outputs, 1)
    }

    pub(super) fn reset(&mut self) -> Result<(), i32> {
        match self {
            Self::Standalone { graph, .. } => {
                graph.get_mut().reset();
                Ok(())
            }
            Self::Chain(d) => d.reset(),
        }
    }
}

// CUDA captures select their own device layouts.
pub(super) fn select_layout(_: super::pixels::PrivateI4q<'_>) -> bool {
    false
}
