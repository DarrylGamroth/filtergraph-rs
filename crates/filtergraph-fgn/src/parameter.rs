//! Bounded publication of complete plans prepared from ndarray parameters.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::{FgnProperties, PlanStore, abi, publication::Publication};

/// Read-only property ID for the latest accepted parameter sequence.
pub const REQUESTED_PARAMETER_SEQUENCE_ID: u32 = u32::MAX - 2;
/// Read-only property ID for the parameter sequence used by processing.
pub const ACTIVE_PARAMETER_SEQUENCE_ID: u32 = u32::MAX - 3;

/// Read the number of adopted parameter plans. Write the next number to
/// select the preceding resident plan through the graph Props transaction.
pub const SWITCH_PARAMETER_GENERATION_ID: u32 = u32::MAX - 5;

pub(crate) const SEQUENCE_MAX: u64 = i64::MAX as u64;

/// Bounded plan publication driven by sparse ndarray parameter updates.
pub struct ParameterRuntime<P> {
    publication: Publication<P, u64>,
    requested_sequence: AtomicU64,
    active_sequence: AtomicU64,
    generation: AtomicU64,
    revision: AtomicU64,
}

impl<P> ParameterRuntime<P>
where
    P: Send + Sync,
{
    /// Construct a runtime with one initial active plan at sequence zero.
    pub fn new(plan: P) -> Self {
        Self {
            publication: Publication::new(plan),
            requested_sequence: AtomicU64::new(0),
            active_sequence: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            revision: AtomicU64::new(0),
        }
    }

    /// Keep the first uploaded plan available across further uploads.
    /// Selecting that plan pins the outgoing plan for reverse selection.
    pub fn triple_buffered(plan: P) -> Self {
        let mut runtime = Self::new(plan);
        runtime.publication = runtime.publication.with_third_slot();
        runtime
    }

    fn active_plan_ref(&self) -> &P {
        self.publication.active()
    }

    /// Prepare a complete replacement plan on the serial parameter path.
    pub fn prepare_with<E>(
        &self,
        sequence: u64,
        prepare: impl FnOnce(&P) -> Result<P, E>,
    ) -> Result<*mut c_void, i32> {
        self.prepare_optional_with(Some(sequence), prepare)
    }

    /// Prepare a replacement plan with the next latest-accepted sequence.
    pub fn prepare_next_with<E>(
        &self,
        prepare: impl FnOnce(&P) -> Result<P, E>,
    ) -> Result<*mut c_void, i32> {
        self.prepare_optional_with(None, prepare)
    }

    fn prepare_optional_with<E>(
        &self,
        sequence: Option<u64>,
        prepare: impl FnOnce(&P) -> Result<P, E>,
    ) -> Result<*mut c_void, i32> {
        if sequence.is_some_and(|sequence| sequence > SEQUENCE_MAX) {
            return Err(abi::EOVERFLOW);
        }
        let sequence = match sequence {
            Some(sequence) => sequence,
            None => {
                let Some(sequence) = self
                    .requested_sequence
                    .load(Ordering::Acquire)
                    .checked_add(1)
                    .filter(|sequence| *sequence <= SEQUENCE_MAX)
                else {
                    return Err(abi::EOVERFLOW);
                };
                sequence
            }
        };
        self.publication.prepare(sequence, prepare)
    }

    /// Publish one prepared plan for adoption by a later process call.
    ///
    /// # Safety
    ///
    /// `prepared` must be a token returned by [`Self::prepare_with`] for this
    /// runtime and must be consumed exactly once.
    pub unsafe fn commit(&self, prepared: *mut c_void) {
        // SAFETY: forwarded token provenance and exactly-once consumption are
        // this method's caller contract.
        unsafe {
            self.publication.commit(prepared, |sequence| {
                self.revision.fetch_add(1, Ordering::AcqRel);
                self.requested_sequence.store(*sequence, Ordering::Release);
                self.revision.fetch_add(1, Ordering::Release);
            });
        }
    }

    /// Discard one unpublished prepared plan on the serial parameter path.
    ///
    /// # Safety
    ///
    /// `prepared` must be a token returned by [`Self::prepare_with`] for this
    /// runtime and must be consumed exactly once.
    pub unsafe fn discard(&self, prepared: *mut c_void) {
        // SAFETY: forwarded token provenance and exactly-once consumption are
        // this method's caller contract.
        unsafe { self.publication.discard(prepared) }
    }

    fn adopt_requested(
        &self,
        transition: impl FnOnce(&P) -> bool,
        adopted: impl FnOnce(&P),
    ) -> Result<bool, i32> {
        self.publication.adopt(
            || {
                self.revision.fetch_add(1, Ordering::AcqRel);
            },
            |sequence| {
                self.active_sequence.store(*sequence, Ordering::Release);
                // Only the serialized frame owner advances the generation.
                let generation = self.generation.load(Ordering::Relaxed);
                self.generation
                    .store((generation + 1).min(SEQUENCE_MAX), Ordering::Release);
                self.revision.fetch_add(1, Ordering::Release);
            },
            transition,
            adopted,
        )
    }
}

impl<P> PlanStore for ParameterRuntime<P>
where
    P: Send + Sync,
{
    type Plan = P;

    fn from_plan(plan: Self::Plan) -> Result<Self, i32> {
        Ok(Self::new(plan))
    }

    fn with_parameter_buffers(plan: P, buffers: usize) -> Result<Self, i32> {
        match buffers {
            2 => Ok(Self::new(plan)),
            3 => Ok(Self::triple_buffered(plan)),
            _ => Err(abi::EINVAL),
        }
    }

    fn active_plan(&self) -> &Self::Plan {
        self.active_plan_ref()
    }

    fn adopt(&self) -> bool {
        self.adopt_with(|_| {})
    }

    fn adopt_with(&self, adopted: impl FnOnce(&P)) -> bool {
        self.adopt_requested(|_| true, adopted).unwrap_or(false)
    }

    fn try_adopt_with(&self, transition: impl FnOnce(&P) -> bool) -> Result<bool, i32> {
        self.adopt_requested(transition, |_| {})
    }

    fn prepare_parameter_with<E>(
        &self,
        sequence: Option<u64>,
        prepare: impl FnOnce(&Self::Plan) -> Result<Self::Plan, E>,
    ) -> Result<*mut c_void, i32> {
        match sequence {
            Some(sequence) => self.prepare_with(sequence, prepare),
            None => self.prepare_next_with(prepare),
        }
    }

    unsafe fn commit_parameter(&self, prepared: *mut c_void) {
        unsafe { self.commit(prepared) }
    }

    unsafe fn discard_parameter(&self, prepared: *mut c_void) {
        unsafe { self.discard(prepared) }
    }
}

impl<P> FgnProperties for ParameterRuntime<P>
where
    P: Send + Sync,
{
    fn property_info(&self, index: usize) -> Option<abi::PropertyInfo> {
        if index == 2 {
            return Some(abi::PropertyInfo {
                id: SWITCH_PARAMETER_GENERATION_ID,
                flags: abi::PROPERTY_RUNTIME,
                name: c"switch-parameter-generation".as_ptr(),
                description: c"Active generation. Write the next generation to select the previous resident plan".as_ptr(),
                ..parameter_sequence_info(0)?
            });
        }
        parameter_sequence_info(index)
    }

    fn property(&self, id: u32) -> Result<abi::Value, i32> {
        match id {
            REQUESTED_PARAMETER_SEQUENCE_ID => {
                Ok(long_value(self.requested_sequence.load(Ordering::Acquire)))
            }
            ACTIVE_PARAMETER_SEQUENCE_ID => {
                Ok(long_value(self.active_sequence.load(Ordering::Acquire)))
            }
            SWITCH_PARAMETER_GENERATION_ID => {
                Ok(long_value(self.generation.load(Ordering::Acquire)))
            }
            _ => Err(-abi::ENOENT),
        }
    }

    fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    unsafe fn prepare(
        &self,
        properties: *const abi::Property,
        n_properties: u32,
        result: *mut *mut c_void,
    ) -> i32 {
        if result.is_null() {
            return -abi::EINVAL;
        }
        // SAFETY: FGN lends a writable result for this transaction.
        unsafe { *result = ptr::null_mut() };
        if n_properties != 1 || properties.is_null() {
            return -abi::EINVAL;
        }
        // SAFETY: the checked count admits one caller-owned assignment.
        let property = unsafe { &*properties };
        if property.id != SWITCH_PARAMETER_GENERATION_ID {
            return -abi::ENOENT;
        }
        if property.value.type_ != abi::TYPE_LONG
            || property.reserved != 0
            || property.value.reserved != 0
        {
            return -abi::EINVAL;
        }
        // SAFETY: the checked tag selects the signed Long member.
        let target = unsafe { property.value.value.long_integer };
        let token = self.publication.prepare_previous(|| {
            let current = self.generation.load(Ordering::Acquire);
            let sequence = self.active_sequence.load(Ordering::Acquire);
            if current == SEQUENCE_MAX || sequence == SEQUENCE_MAX {
                return Err(abi::EOVERFLOW);
            }
            // Never roll back into the construction placeholder. Generations
            // do not depend on potentially repeated external Header sequences.
            if current < 2 || target <= 0 || target as u64 != current + 1 {
                return Err(abi::EINVAL);
            }
            Ok(sequence + 1)
        });
        match token {
            Ok(token) => {
                // SAFETY: the caller consumes this prepared selection exactly once.
                unsafe { *result = token };
                0
            }
            Err(error) => -error,
        }
    }

    unsafe fn commit(&self, prepared: *mut c_void) {
        // SAFETY: a selection is a prepared slot from the same publication.
        unsafe { ParameterRuntime::commit(self, prepared) };
    }

    unsafe fn discard(&self, prepared: *mut c_void) {
        self.publication.discard_previous(prepared);
    }
}

pub(crate) fn parameter_sequence_info(index: usize) -> Option<abi::PropertyInfo> {
    let (id, name, description) = match index {
        0 => (
            REQUESTED_PARAMETER_SEQUENCE_ID,
            c"requested-parameter-sequence",
            c"Sequence of the latest accepted ndarray parameter",
        ),
        1 => (
            ACTIVE_PARAMETER_SEQUENCE_ID,
            c"active-parameter-sequence",
            c"Parameter sequence used by numerical processing",
        ),
        _ => return None,
    };
    Some(abi::PropertyInfo {
        struct_size: size_of::<abi::PropertyInfo>() as u32,
        id,
        flags: abi::PROPERTY_READONLY,
        reserved: 0,
        name: name.as_ptr(),
        description: description.as_ptr(),
        unit: c"1".as_ptr(),
        default_value: long_value(0),
        minimum: abi::Value::NONE,
        maximum: abi::Value::NONE,
        n_choices: 0,
        choices_reserved: 0,
        choices: ptr::null(),
    })
}

pub(crate) fn long_value(value: u64) -> abi::Value {
    abi::Value {
        type_: abi::TYPE_LONG,
        reserved: 0,
        value: abi::ValueBody {
            long_integer: value as i64,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_cannot_reclaim_a_slot_during_workspace_adoption() {
        let store = ParameterRuntime::new(0u32);
        let token = store.prepare_next_with(|_| Ok::<_, ()>(1)).unwrap();
        // SAFETY: this store created the token and consumes it only once.
        unsafe { store.commit(token) };
        assert!(store.adopt_with(|plan| {
            assert_eq!(*plan, 1);
            assert_eq!(
                store.prepare_next_with(|_| -> Result<u32, ()> { panic!("early preparation") }),
                Err(abi::EBUSY)
            );
        }));
        let token = store
            .prepare_next_with(|plan| Ok::<_, ()>(*plan + 1))
            .unwrap();
        // SAFETY: the newly prepared token belongs to this store and is unused.
        unsafe { store.commit(token) };
        assert!(store.adopt());
        assert_eq!(*store.active_plan(), 2);
    }

    #[test]
    fn failed_adoption_keeps_the_active_sequence_and_reclaims_on_control() {
        use std::sync::mpsc::{self, Sender};
        use std::thread::{self, ThreadId};

        struct Plan {
            id: u32,
            dropped: Sender<(u32, ThreadId)>,
        }

        impl Drop for Plan {
            fn drop(&mut self) {
                self.dropped
                    .send((self.id, thread::current().id()))
                    .unwrap();
            }
        }

        let (dropped, drops) = mpsc::channel();
        let store = ParameterRuntime::new(Plan { id: 0, dropped });
        let token = store
            .prepare_with(4, |active| {
                Ok::<_, ()>(Plan {
                    id: 1,
                    dropped: active.dropped.clone(),
                })
            })
            .unwrap();
        // SAFETY: this store created the token and consumes it only once.
        unsafe { store.commit(token) };
        let revision = store.revision();
        thread::scope(|scope| {
            scope
                .spawn(|| {
                    assert_eq!(
                        store.try_adopt_with(|candidate| {
                            assert_eq!(candidate.id, 1);
                            false
                        }),
                        Err(abi::EFAULT)
                    );
                    assert_eq!(store.try_adopt_with(|_| unreachable!()), Err(abi::EFAULT));
                })
                .join()
                .unwrap();
        });

        assert!(drops.try_recv().is_err());
        assert_eq!(store.active_plan().id, 0);
        assert_eq!(store.requested_sequence.load(Ordering::Acquire), 4);
        assert_eq!(store.active_sequence.load(Ordering::Acquire), 0);
        assert_eq!(store.revision(), revision);
        assert_eq!(
            store.prepare_next_with(|_| -> Result<Plan, ()> { unreachable!() }),
            Err(abi::EFAULT)
        );
        let control = thread::current().id();
        assert_eq!(drops.try_recv().unwrap(), (1, control));
        drop(store);
        assert_eq!(drops.try_recv().unwrap(), (0, control));
    }
}
