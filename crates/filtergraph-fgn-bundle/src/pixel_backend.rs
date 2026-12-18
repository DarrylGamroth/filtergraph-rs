//! CPU storage for the two private detector operations.
use super::pixels::{Outcome, PrivateI4q};
use filtergraph_algorithms::*;
use filtergraph_fgn::{Bool8, OutputBuffers, abi};

pub(super) type Node<D> = D;

pub(super) fn plan<'a, D: AlgorithmDeclaration>(
    plan: &'a D::Plan,
    _: &D::Workspace,
) -> Option<&'a D::Plan> {
    Some(plan)
}

pub(super) struct Windows {
    calibration: PixelCalibrationPlan<f32, u16>,
    spots: ShackHartmannImagePlan<f32>,
    slopes: Vec<f32>,
    flux: Vec<f32>,
    validity: Vec<bool>,
}

impl Windows {
    pub(super) fn reset(&mut self) -> Result<(), i32> {
        Ok(())
    }
    pub(super) fn new(
        cal: &PixelCalibrationPlan<f32, u16>,
        spots: &ShackHartmannImagePlan<f32>,
        _: Option<super::pixels::Chain<'_>>,
    ) -> Option<Self> {
        let n = spots.measurement().len();
        Some(Self {
            calibration: cal.clone(),
            spots: spots.clone(),
            slopes: vec![0.; 2 * n],
            flux: vec![0.; n],
            validity: vec![false; n],
        })
    }

    pub(super) fn measure(&mut self, raw: &[u16]) -> Result<(), i32> {
        let outputs =
            ShackHartmannOutput::new(&mut self.slopes, &mut self.flux, &mut self.validity)
                .map_err(|_| abi::EINVAL)?;
        self.spots
            .process_calibrated(outputs, &self.calibration, raw)
            .map_err(|_| abi::EINVAL)
    }

    pub(super) fn publish(&self, outputs: &mut OutputBuffers<'_>) -> Result<(), i32> {
        outputs
            .f32_mut(0, self.slopes.len())?
            .copy_from_slice(&self.slopes);
        outputs
            .f32_mut(1, self.flux.len())?
            .copy_from_slice(&self.flux);
        validity(outputs, 2, &self.validity)
    }
}

fn validity(out: &mut OutputBuffers<'_>, port: usize, source: &[bool]) -> Result<(), i32> {
    for (dst, &value) in out
        .slice_mut::<Bool8>(port, source.len())?
        .iter_mut()
        .zip(source)
    {
        *dst = Bool8::new(value);
    }
    Ok(())
}

pub(super) struct Residual(SccChoppedResidual);

impl Residual {
    pub(super) fn new(
        plan: SccChoppedResidualPlan,
        _: Option<super::pixels::Chain<'_>>,
    ) -> Option<Self> {
        Some(Self(plan.prepare().with_staging()))
    }

    pub(super) fn stage(
        &mut self,
        image: &[f32],
        sample: Option<SampleMetadata>,
    ) -> Result<(), i32> {
        if let Some(sample) = sample {
            // A metadata error belongs to the chop callback, not selection.
            if let Err(SccChoppedResidualError::Residual(_)) = self.0.stage(image, sample) {
                return Err(abi::EINVAL);
            }
        }
        Ok(())
    }

    pub(super) fn commit(&mut self, sample: Option<SampleMetadata>) -> Result<Outcome, i32> {
        use SccChoppedResidualError::{Admission, Residual};
        let Some(sample) = sample else {
            return Ok(Outcome::Invalid);
        };
        Ok(match self.0.commit(sample) {
            Ok(_) => Outcome::Accepted,
            Err(Admission(_)) => Outcome::Invalid,
            Err(Residual(SccPixelResidualError::IncompletePair)) => Outcome::Priming,
            Err(Residual(SccPixelResidualError::InsufficientValidPixels)) => Outcome::Insufficient,
            Err(_) => return Err(abi::EINVAL),
        })
    }

    pub(super) fn publish(&self, outputs: &mut OutputBuffers<'_>, n: usize) -> Result<(), i32> {
        let (values, valid, fraction) = self.0.result().ok_or(abi::EINVAL)?;
        outputs.f32_mut(0, n)?.copy_from_slice(values);
        validity(outputs, 1, valid)?;
        outputs.f32_mut(2, 1)?[0] = fraction;
        Ok(())
    }

    pub(super) fn reset(&mut self) -> Result<(), i32> {
        self.0.reset();
        Ok(())
    }
}

/// Keep standalone callbacks for admission, metadata and reset.
pub(super) fn select_layout(pair: PrivateI4q<'_>) -> bool {
    use filtergraph_fgn::{AlgorithmInstance, MemberWorkspace::Standalone};
    let (source, reader): (&abi::GroupNode, &abi::GroupNode) = pair.into();
    // SAFETY: PrivateI4q is constructed only during the host's exclusive
    // quiescent borrow after verifying both exact CPU descriptor types and
    // distinct instances. No workspace borrow escapes this call.
    let (producer, consumer) = unsafe {
        (
            AlgorithmInstance::<PyramidImageF32>::quiescent_member(source.instance),
            AlgorithmInstance::<DenseVectorReconstructorF32>::quiescent_member(reader.instance),
        )
    };
    match (producer, consumer) {
        (Ok((_, Standalone(image))), Ok((_, Standalone(reconstructor)))) => {
            reconstructor.connect_private_signal(image)
        }
        _ => false,
    }
}
