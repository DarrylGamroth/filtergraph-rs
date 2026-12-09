//! Open-loop acquisition observation for FGN controller inputs.

use core::cell::Cell;
use core::ffi::CStr;
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::{Bool8, FgnProperties, InputBuffers, abi};
use filtergraph_algorithms::SampleAcquisitionIdentity;

pub(crate) const PRIMED_ID: u32 = u32::MAX - 4;
const PRIMED_NAME: &CStr = c"closed.primed";
const INITIAL: u8 = 0;
const OPEN_PREPARED: u8 = 1;
const OPEN_ADOPTED: u8 = 2;

pub(crate) struct Priming {
    input: usize,
    elements: usize,
    validity: Option<(usize, usize)>,
    measurement: Cell<Option<Option<SampleAcquisitionIdentity>>>,
    closed: u32,
    startup: AtomicU8,
    revision: AtomicU64,
}

impl Priming {
    pub(crate) fn new(
        input: usize,
        elements: usize,
        validity: Option<(usize, usize)>,
        properties: &impl FgnProperties,
    ) -> Result<Self, i32> {
        let mut closed = None;
        for property in (0..).map_while(|index| properties.property_info(index)) {
            // SAFETY: the property owner lends a valid name for each descriptor.
            let name = unsafe { CStr::from_ptr(property.name) };
            if property.id == PRIMED_ID || name == PRIMED_NAME {
                return Err(abi::EINVAL);
            }
            if name == c"closed"
                && property.default_value.type_ == abi::TYPE_BOOL
                && property.flags & abi::PROPERTY_RUNTIME != 0
            {
                closed = Some(property.id);
            }
        }
        Ok(Self {
            input,
            elements,
            validity,
            measurement: Cell::new(None),
            closed: closed.ok_or(abi::EINVAL)?,
            startup: AtomicU8::new(INITIAL),
            revision: AtomicU64::new(0),
        })
    }

    pub(crate) fn prepare_initial_open(&self, assignments: &[abi::Property]) -> Result<bool, i32> {
        if self.startup.load(Ordering::Acquire) == OPEN_ADOPTED {
            return Ok(false);
        }
        let Some(closure) = assignments
            .iter()
            .find(|property| property.id == self.closed)
        else {
            return Ok(false);
        };
        if !is_open(closure.value) {
            return Err(abi::EINVAL);
        }
        Ok(true)
    }

    pub(crate) fn open_prepared(&self) {
        let _ = self.startup.compare_exchange(
            INITIAL,
            OPEN_PREPARED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub(crate) fn discard_initial_open(&self) {
        let _ = self.startup.compare_exchange(
            OPEN_PREPARED,
            INITIAL,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub(crate) fn activate(&self, properties: &impl FgnProperties) -> Result<(), i32> {
        // The C host publishes prepared graph properties at the first cycle.
        // The active default may still be closed at this lifecycle callback.
        if self.startup.load(Ordering::Acquire) == INITIAL && !self.open(properties) {
            return Err(abi::EINVAL);
        }
        Ok(())
    }

    pub(crate) fn check_initial_plan(&self, properties: &impl FgnProperties) -> Result<(), i32> {
        if self.startup.load(Ordering::Acquire) != OPEN_ADOPTED {
            if !self.open(properties) {
                return Err(abi::EINVAL);
            }
            self.startup.store(OPEN_ADOPTED, Ordering::Release);
        }
        Ok(())
    }

    pub(crate) fn plan_adopted(&self, properties: &impl FgnProperties) {
        if !self.open(properties) {
            self.clear();
        }
    }

    pub(crate) fn observe(&self, inputs: &InputBuffers<'_>, properties: &impl FgnProperties) {
        let measurement = self.measurement.get();
        self.discard_measurement();
        let usable = self.open(properties)
            && self.usable_acquisition(inputs, measurement)
            && inputs
                .f32(self.input, self.elements)
                .is_ok_and(|residual| residual.iter().all(|value| value.is_finite()));
        self.set(usable);
    }

    pub(crate) fn set_measurement(&self, identity: Option<SampleAcquisitionIdentity>) {
        self.measurement.set(Some(identity));
    }

    fn discard_measurement(&self) {
        if self.measurement.get().is_some() {
            self.measurement.set(Some(None));
        }
    }

    fn usable_acquisition(
        &self,
        inputs: &InputBuffers<'_>,
        measurement: Option<Option<SampleAcquisitionIdentity>>,
    ) -> bool {
        let Ok(Some(sample)) = inputs.sample_metadata(self.input) else {
            return false;
        };
        let Some(identity) = sample.acquisition_identity() else {
            return false;
        };
        if sample.is_corrupted()
            || identity.sequence() == 0
            || measurement.is_some_and(|sensor| sensor != Some(identity))
            || sample
                .exposure_duration_nanoseconds()
                .is_none_or(|duration| duration == 0)
        {
            return false;
        }
        let Some((input, elements)) = self.validity else {
            return true;
        };
        inputs
            .sample_metadata(input)
            .ok()
            .flatten()
            .is_some_and(|validity| {
                !validity.is_corrupted() && validity.acquisition_identity() == Some(identity)
            })
            && inputs
                .slice::<Bool8>(input, elements)
                .is_ok_and(|values| values.iter().all(|value| value.get() == Some(true)))
    }

    fn open(&self, properties: &impl FgnProperties) -> bool {
        properties.property(self.closed).is_ok_and(is_open)
    }

    pub(crate) fn clear(&self) {
        self.discard_measurement();
        self.set(false);
    }

    pub(crate) fn property(&self) -> abi::Value {
        bool_value(self.revision() & 2 != 0)
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    fn set(&self, primed: bool) {
        // Processing, deactivation and reset are serialized by the host. Each
        // transition changes an even revision and the observed value together.
        let revision = self.revision.load(Ordering::Relaxed);
        if (revision & 2 != 0) != primed {
            self.revision
                .store(revision.wrapping_add(2), Ordering::Release);
        }
    }
}

fn is_open(value: abi::Value) -> bool {
    // SAFETY: read the Boolean union field only with its matching tag.
    value.type_ == abi::TYPE_BOOL && unsafe { value.value.boolean } == 0
}

pub(crate) fn primed_info() -> abi::PropertyInfo {
    abi::PropertyInfo {
        struct_size: size_of::<abi::PropertyInfo>() as u32,
        id: PRIMED_ID,
        flags: abi::PROPERTY_READONLY,
        reserved: 0,
        name: PRIMED_NAME.as_ptr(),
        description: c"A usable acquisition was processed while the controller was open".as_ptr(),
        unit: c"1".as_ptr(),
        default_value: bool_value(false),
        minimum: abi::Value::NONE,
        maximum: abi::Value::NONE,
        n_choices: 0,
        choices_reserved: 0,
        choices: ptr::null(),
    }
}

fn bool_value(value: bool) -> abi::Value {
    abi::Value {
        type_: abi::TYPE_BOOL,
        reserved: 0,
        value: abi::ValueBody {
            boolean: i32::from(value),
        },
    }
}
