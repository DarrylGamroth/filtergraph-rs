//! Use the existing FGN declaration adapter and publication protocol. CUDA
//! preparation and reclamation belong to the control thread. Only the data
//! loop owns the active device workspace.
use std::marker::PhantomData;

use crossbeam_utils::atomic::AtomicCell;
use filtergraph_algorithms::{
    AlgorithmConfiguration, AlgorithmDeclaration, AlgorithmInput, AlgorithmInputs,
    AlgorithmOutputs, AlgorithmPlan, AlgorithmPort, AlgorithmProcessResult, AlgorithmProperties,
    DeclarationParameterError, PortError, PreparedAlgorithm, PropertyAssignment, PropertyInfo,
    PropertyValue,
};
use filtergraph_cuda::Error;

pub(super) trait Execution:
    AlgorithmDeclaration<Configuration: Clone + Send + Sync>
{
    type Device: Send + 'static;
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

    fn inherit(_next: &mut Self::Device, _previous: &Self::Device) -> Result<(), Error> {
        Ok(())
    }

    fn clear(_device: &mut Self::Device) {}
}

#[derive(Debug)]
pub(super) enum Failure {
    Invalid,
    Rejected,
}
use Failure::Invalid;
impl From<PortError> for Failure {
    fn from(_: PortError) -> Self {
        Invalid
    }
}
impl From<Error> for Failure {
    fn from(_: Error) -> Self {
        Invalid
    }
}

pub(super) struct Cuda<D>(PhantomData<D>);

pub(super) struct Plan<D: Execution> {
    scientific: D::Plan,
    // Only declarations whose configuration carries extra construction state
    // retain it across updates (for example the leaky integrator's initial value).
    initial: Option<D::Configuration>,
    // Control installs a new graph. The data loop hands back the old one
    // before the publication store admits another preparation.
    exchange: AtomicCell<Option<Box<D::Device>>>,
}

pub(super) struct Workspace<D: Execution> {
    device: Box<D::Device>,
    failed: bool,
}

impl<D: Execution> Plan<D> {
    fn replacement(&self, scientific: D::Plan) -> Result<Self, Failure> {
        // Reclaim the retired device allocations on the control thread before
        // allocating another generation. The active device lives in Workspace.
        drop(self.exchange.take());
        let device = Box::new(D::capture(&scientific, self.initial.clone())?);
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

    const SAMPLE_REJECTION: Option<fn(&Failure) -> bool> = if D::SAMPLE_REJECTION.is_some() {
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
        const { assert!(AtomicCell::<Option<Box<D::Device>>>::is_lock_free()) };
        let initial = D::initial(&config);
        let (scientific, _, formats) = D::prepare(config).map_err(|_| Invalid)?.into_parts();
        let device = Box::new(D::capture(&scientific, initial.clone())?);
        Ok(PreparedAlgorithm::new(
            Plan {
                scientific,
                initial,
                exchange: AtomicCell::new(None),
            },
            Workspace {
                device,
                failed: false,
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

    fn plan_adopted(plan: &Self::Plan, state: &mut Self::Workspace) {
        let Some(mut next) = plan.exchange.take() else {
            state.failed = true;
            return;
        };
        state.failed |= D::inherit(&mut next, &state.device).is_err();
        std::mem::swap(&mut next, &mut state.device);
        plan.exchange.store(Some(next));
    }

    fn reset(_: &Self::Plan, state: &mut Self::Workspace) {
        D::clear(&mut state.device);
    }

    fn process(
        _: &Self::Plan,
        state: &mut Self::Workspace,
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Failure> {
        if state.failed {
            return Err(Invalid);
        }
        D::execute(&mut state.device, inputs, outputs)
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
