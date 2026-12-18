//! Use the existing FGN declaration adapter and publication protocol. CUDA
//! preparation and reclamation belong to the control thread. Only the data
//! loop owns the active device workspace.
use std::{any::Any, marker::PhantomData};

use super::context::{self, Device};
use crossbeam_utils::atomic::AtomicCell;
use filtergraph_algorithms::{
    AlgorithmConfiguration, AlgorithmDeclaration, AlgorithmInput, AlgorithmInputs,
    AlgorithmOutputs, AlgorithmPlan, AlgorithmPort, AlgorithmProcessResult, AlgorithmProperties,
    DeclarationParameterError, GemvError, PortError, PreparedAlgorithm, PropertyAssignment,
    PropertyInfo, PropertyValue, PyramidPixelError, VectorLinearCombinationError,
};
use filtergraph_cuda::Error;

pub(super) trait Execution:
    AlgorithmDeclaration<Configuration: Clone + Send + Sync>
{
    type Device: Send + 'static;
    const RECOVERABLE: bool = Self::SAMPLE_REJECTION.is_some();
    fn initial(_: &Self::Configuration) -> Option<Self::Configuration> {
        None
    }

    fn capture(
        plan: &Self::Plan,
        initial: Option<Self::Configuration>,
    ) -> Result<Self::Device, Error>;

    fn execute(
        device: &mut Self::Device,
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure>;

    /// Replay a grouped member after validation requires sequential execution.
    fn execute_group_member(
        device: &mut (dyn Any + Send),
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        Self::execute(
            device
                .downcast_mut::<Self::Device>()
                .ok_or(Failure::Invalid)?,
            inputs,
            outputs,
        )
    }

    fn inherit(_next: &mut Self::Device, _previous: &Self::Device) -> Result<(), Error> {
        Ok(())
    }

    /// A second output that reports a fixed parameter or calibration fact.
    fn group_constant(_plan: &Self::Plan) -> Option<super::group::Constant> {
        None
    }

    // Reset host-side replay state. Device work belongs in execute.
    fn clear(_device: &mut Self::Device) {}
    fn abandon_sample_device(_device: &mut Self::Device) {}
}

#[derive(Debug)]
pub(super) enum Failure {
    Invalid,
    Rejected,
    Device,
}
use Failure::Invalid;
impl From<PortError> for Failure {
    fn from(_: PortError) -> Self {
        Invalid
    }
}
impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        match error {
            Error::PyramidPixels(PyramidPixelError::InsufficientFlux)
            | Error::Vector(VectorLinearCombinationError::NonFiniteInput)
            | Error::Reconstruction(GemvError::NonFiniteInput) => Self::Rejected,
            Error::MissingLibrary(_)
            | Error::IncompatibleRuntime
            | Error::Driver(_)
            | Error::Blas(_)
            | Error::Faulted => Self::Device,
            _ => Invalid,
        }
    }
}

pub(super) struct Cuda<D>(PhantomData<D>);

pub(super) struct Plan<D: Execution> {
    pub(super) scientific: D::Plan,
    // Only declarations whose configuration carries extra construction state
    // retain it across updates (for example the leaky integrator's initial value).
    pub(super) initial: Option<D::Configuration>,
    // Control installs a new graph. The data loop hands back the old one
    // before the publication store admits another preparation.
    exchange: AtomicCell<Option<Box<Device<D::Device>>>>,
}

pub(super) struct Workspace<D: Execution> {
    pub(super) device: Option<Box<Device<D::Device>>>,
    pub(super) failed: bool,
    pub(super) group: Option<super::group::Member>,
}

impl<D: Execution> Plan<D> {
    fn replacement(&self, scientific: D::Plan) -> Result<Self, Failure> {
        // Reclaim the retired device allocations on the control thread before
        // allocating another generation. The active device lives in Workspace.
        drop(self.exchange.take());
        let device = Device::capture(|| D::capture(&scientific, self.initial.clone()))?;
        Ok(Self {
            scientific,
            initial: self.initial.clone(),
            exchange: AtomicCell::new(Some(device)),
        })
    }
}

impl<D: Execution> AlgorithmDeclaration for Cuda<D> {
    type Configuration = D::Configuration;
    type Plan = Plan<D>;
    type Workspace = Workspace<D>;
    type PreparationError = Failure;
    type ProcessError = Failure;
    type ScalarProperties = D::ScalarProperties;
    type Parameters = D::Parameters;
    type ParameterError = Failure;

    const NAME: &'static str = D::NAME;
    const CONFIGURATION: &'static [AlgorithmConfiguration] = D::CONFIGURATION;
    const PORTS: &'static [AlgorithmPort] = D::PORTS;
    const DATA_LOOP_RESET: bool = D::DATA_LOOP_RESET;

    const PLAN_TRANSITION: Option<fn(&Self::Plan, &mut Self::Workspace) -> Result<(), Failure>> =
        Some(Self::inherit);

    const SAMPLE_REJECTION: Option<fn(&Failure) -> bool> = if D::RECOVERABLE {
        Some(|error| matches!(error, Failure::Rejected))
    } else {
        None
    };

    fn active_subapertures(plan: &Self::Plan) -> Option<&[bool]> {
        D::active_subapertures(&plan.scientific)
    }

    fn required_sample_metadata(plan: &Self::Plan, port: usize) -> &'static [&'static str] {
        D::required_sample_metadata(&plan.scientific, port)
    }

    fn prepare(config: Self::Configuration) -> Result<PreparedAlgorithm<Self>, Failure> {
        const { assert!(AtomicCell::<Option<Box<Device<D::Device>>>>::is_lock_free()) };
        let initial = D::initial(&config);
        let (scientific, _, formats) = D::prepare(config).map_err(|_| Invalid)?.into_parts();
        let device = Device::capture(|| D::capture(&scientific, initial.clone()))?;
        Ok(PreparedAlgorithm::new(
            Plan {
                scientific,
                initial,
                exchange: AtomicCell::new(None),
            },
            Workspace {
                device: Some(device),
                failed: false,
                group: None,
            },
            formats,
        ))
    }

    fn prepare_parameter(
        plan: &Self::Plan,
        port: usize,
        value: AlgorithmInput<'_>,
    ) -> Option<Result<Self::Plan, DeclarationParameterError<Failure>>> {
        Some(Self::prepare_parameters(plan, &[(port, value)]))
    }

    fn prepare_parameters(
        plan: &Self::Plan,
        parameters: &[(usize, AlgorithmInput<'_>)],
    ) -> Result<Self::Plan, DeclarationParameterError<Failure>> {
        let scientific = D::prepare_parameters(&plan.scientific, parameters)
            .map_err(|_| DeclarationParameterError::Algorithm(Invalid))?;
        plan.replacement(scientific)
            .map_err(DeclarationParameterError::Algorithm)
    }

    fn abandon_sample(state: &mut Self::Workspace) {
        if let Some(member) = &state.group {
            member.abandon_sample();
        } else if let Some(device) = &mut state.device {
            D::abandon_sample_device(device.get_mut());
        }
    }

    fn reset(_: &Self::Plan, state: &mut Self::Workspace) {
        if !state.failed {
            if let Some(member) = &state.group {
                member.reset();
            } else if let Some(device) = &mut state.device {
                D::clear(device.get_mut());
            }
        }
    }

    fn process(
        _: &Self::Plan,
        state: &mut Self::Workspace,
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        if state.failed {
            return Err(Failure::Device);
        }
        let result = if let Some(member) = &state.group {
            member.process::<D>(inputs, outputs)
        } else {
            let device = state.device.as_mut().ok_or(Invalid)?;
            context::preserve(|| D::execute(device.get_mut(), inputs, outputs))
        };
        state.failed = matches!(result, Err(Failure::Device));
        result
    }
}

impl<D: Execution> Cuda<D> {
    fn inherit(plan: &Plan<D>, state: &mut Workspace<D>) -> Result<(), Failure> {
        if state.failed {
            return Err(Failure::Device);
        }
        let Some(current) = &mut state.device else {
            return Err(Invalid);
        };
        let Some(mut next) = plan.exchange.take() else {
            state.failed = true;
            return Err(Invalid);
        };
        let result =
            context::preserve(|| D::inherit(next.get_mut(), current.get()).map_err(Failure::from));
        if result.is_ok() {
            std::mem::swap(&mut next, current);
        } else {
            state.failed = true;
        }
        // Control reclaims the previous device on success and the rejected
        // candidate on failure. Neither branch destroys a device here.
        plan.exchange.store(Some(next));
        result
    }
}

// The property runtime requires an AlgorithmPlan. Both entry points run the
// device workspace. Keep the CPU plan solely for scientific admission.
impl<D: Execution> AlgorithmPlan for Plan<D> {
    type Input<'a> = AlgorithmInputs<'a, 'a>;
    type Output<'a> = AlgorithmOutputs<'a, 'a>;
    type Workspace = Workspace<D>;
    type Error = Failure;

    fn process<'i, 'o>(
        &self,
        output: Self::Output<'o>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'i>,
    ) -> Result<(), Failure> {
        Cuda::<D>::process(self, workspace, input, output).map(|_| ())
    }
}

impl<D: Execution> AlgorithmProperties for Plan<D>
where
    D::Plan: AlgorithmProperties,
{
    type PropertyError = Failure;

    const WORKSPACE_TRANSITION_ERROR: Option<fn() -> Failure> = Some(|| Failure::Device);

    fn property_info(&self, index: usize) -> Option<PropertyInfo<'static>> {
        self.scientific.property_info(index)
    }
    fn property(&self, id: u32) -> Result<PropertyValue<'_>, Failure> {
        self.scientific.property(id).map_err(|_| Invalid)
    }
    fn prepare_properties(&self, assignments: &[PropertyAssignment<'_>]) -> Result<Self, Failure> {
        let scientific = self
            .scientific
            .prepare_properties(assignments)
            .map_err(|_| Invalid)?;
        self.replacement(scientific)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use filtergraph_algorithms::{
        ValidityGatedClosedLoopIntegratorF32, ValidityGatedClosedLoopIntegratorF32Configuration,
    };

    impl Execution for ValidityGatedClosedLoopIntegratorF32 {
        type Device = f32;

        fn capture(
            plan: &Self::Plan,
            _: Option<Self::Configuration>,
        ) -> Result<Self::Device, Error> {
            Ok(plan.gain())
        }

        fn execute(
            _: &mut Self::Device,
            _: AlgorithmInputs<'_, '_>,
            _: AlgorithmOutputs<'_, '_>,
        ) -> Result<AlgorithmProcessResult, Failure> {
            unreachable!("failed history transfer must stop device processing")
        }

        fn inherit(next: &mut Self::Device, _: &Self::Device) -> Result<(), Error> {
            *next = f32::NAN;
            Err(Error::Invalid("injected history transfer failure"))
        }
    }

    #[test]
    #[ignore = "requires CUDA context"]
    fn failed_native_history_transfer_retains_the_old_plan_and_device() {
        type Integrator = Cuda<ValidityGatedClosedLoopIntegratorF32>;
        let mut prepared = Integrator::prepare(ValidityGatedClosedLoopIntegratorF32Configuration {
            state_length: 1,
            validity_length: 1,
            validity_schema: "test.validity/1".into(),
        })
        .unwrap();
        let replacement = [PropertyAssignment {
            id: 0,
            value: PropertyValue::Float(0.5),
        }];

        assert!(matches!(
            prepared.replace_properties(&replacement),
            Err(Failure::Device)
        ));
        assert_eq!(prepared.plan().scientific.gain(), 1.0);
        assert_eq!(*prepared.workspace().device.as_ref().unwrap().get(), 1.0);
        prepared.reset();
        assert!(matches!(
            prepared.process(&[], &mut []),
            Err(Failure::Device)
        ));
    }
}
