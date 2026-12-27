//! Shared bounded publication for immutable FilterGraph plans.

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::MaybeUninit;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::abi;

const SLOT_FREE: u8 = 0;
const SLOT_ACTIVE: u8 = 1;
const SLOT_WRITING: u8 = 2;
const SLOT_PREPARED: u8 = 3;
const SLOT_REQUESTED: u8 = 4;
const SLOT_RETIRED: u8 = 5;
const SLOT_NONE: u32 = u32::MAX;
const SLOT_FAILED: u32 = SLOT_NONE - 1;

struct Slot<P, K> {
    state: AtomicU8,
    plan: UnsafeCell<MaybeUninit<P>>,
    kind: UnsafeCell<MaybeUninit<K>>,
}

impl<P, K> Slot<P, K> {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_FREE),
            plan: UnsafeCell::new(MaybeUninit::uninit()),
            kind: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }
}

// Only a triple-buffered instance needs a separate writer reservation.
// A free third slot would otherwise admit a second writer during adoption.
struct ThirdSlot<P, K> {
    slot: Slot<P, K>,
    busy: AtomicBool,
    // None of the construction placeholder's coefficients are rollback data.
    pinned: AtomicU32,
}
const SLOT_STARTUP: u32 = SLOT_NONE - 2;

/// One active plan plus at most one prepared or requested replacement.
///
/// The serial control owner prepares and reclaims slots. The data-loop owner
/// publishes property replacements and adopts every replacement; the serial
/// parameter owner publishes parameter replacements. Callers own the
/// observable generation or sequence counters because their meaning depends
/// on the update kind. A failed workspace transition leaves this publication
/// on its old active slot until instance cleanup.
pub(crate) struct Publication<P, K> {
    slots: [Slot<P, K>; 2],
    third: Option<Box<ThirdSlot<P, K>>>,
    active_slot: AtomicU32,
    requested_slot: AtomicU32,
}

// SAFETY: the serial owner writes only FREE/WRITING slots. Release publication
// makes the complete plan and kind visible to the data-loop owner, which reads
// ACTIVE/REQUESTED slots. Only the serial owner destroys RETIRED values.
unsafe impl<P, K> Sync for Publication<P, K>
where
    P: Send + Sync,
    K: Copy + Send + Sync,
{
}

impl<P, K> Publication<P, K>
where
    P: Send + Sync,
    K: Copy + Send + Sync,
{
    pub(crate) fn new(plan: P) -> Self {
        let publication = Self {
            slots: [Slot::new(), Slot::new()],
            third: None,
            active_slot: AtomicU32::new(0),
            requested_slot: AtomicU32::new(SLOT_NONE),
        };
        // SAFETY: the unpublished runtime owns uninitialized slot zero.
        unsafe {
            (*publication.slots[0].plan.get()).write(plan);
        }
        publication.slots[0]
            .state
            .store(SLOT_ACTIVE, Ordering::Relaxed);
        publication
    }

    pub(crate) fn with_third_slot(mut self) -> Self {
        self.third = Some(Box::new(ThirdSlot {
            slot: Slot::new(),
            busy: AtomicBool::new(false),
            pinned: AtomicU32::new(SLOT_STARTUP),
        }));
        self
    }

    fn slots(&self) -> impl Iterator<Item = &Slot<P, K>> {
        self.slots
            .iter()
            .chain(self.third.iter().map(|extra| &extra.slot))
    }

    fn slot(&self, index: usize) -> &Slot<P, K> {
        if index == 2 {
            &self.third.as_ref().expect("third slot was reserved").slot
        } else {
            &self.slots[index]
        }
    }

    fn reserve(
        &self,
        prepare: impl FnOnce() -> Result<*mut c_void, i32>,
    ) -> Result<*mut c_void, i32> {
        let Some(extra) = &self.third else {
            return prepare();
        };
        if extra.busy.swap(true, Ordering::Acquire) {
            return Err(abi::EBUSY);
        }
        // On success only discard or the end of adoption releases the writer.
        prepare().inspect_err(|_| self.release_writer())
    }

    fn release_writer(&self) {
        if let Some(extra) = &self.third {
            extra.busy.store(false, Ordering::Release);
        }
    }

    pub(crate) fn active(&self) -> &P {
        let index = self.active_slot.load(Ordering::Acquire) as usize;
        // SAFETY: active_slot names one initialized ACTIVE slot. A retired slot
        // is not published until after active_slot changes.
        unsafe { (&*self.slot(index).plan.get()).assume_init_ref() }
    }

    fn reclaim_retired(&self) {
        let pinned = self
            .third
            .as_ref()
            .map(|extra| extra.pinned.load(Ordering::Relaxed));
        for (index, slot) in self.slots().enumerate() {
            if pinned == Some(index as u32) {
                continue;
            }
            if slot
                .state
                .compare_exchange(
                    SLOT_RETIRED,
                    SLOT_WRITING,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                // SAFETY: RETIRED is no longer reachable by the data loop and
                // this serial owner exclusively holds WRITING.
                unsafe {
                    (&mut *slot.plan.get()).assume_init_drop();
                }
                slot.state.store(SLOT_FREE, Ordering::Release);
            }
        }
    }

    pub(crate) fn prepare<E>(
        &self,
        kind: K,
        prepare: impl FnOnce(&P) -> Result<P, E>,
    ) -> Result<*mut c_void, i32> {
        self.reserve(|| self.prepare_reserved(kind, prepare))
    }

    fn prepare_reserved<E>(
        &self,
        kind: K,
        prepare: impl FnOnce(&P) -> Result<P, E>,
    ) -> Result<*mut c_void, i32> {
        self.reclaim_retired();
        match self.requested_slot.load(Ordering::Acquire) {
            SLOT_NONE => {}
            SLOT_FAILED => return Err(abi::EFAULT),
            _ => return Err(abi::EBUSY),
        }
        let Some(slot) = self
            .slots()
            .find(|slot| slot.state.load(Ordering::Acquire) == SLOT_FREE)
        else {
            return Err(abi::EBUSY);
        };
        if slot
            .state
            .compare_exchange(
                SLOT_FREE,
                SLOT_WRITING,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return Err(abi::EBUSY);
        }
        let plan = match catch_unwind(AssertUnwindSafe(|| prepare(self.active()))) {
            Ok(Ok(plan)) => plan,
            Ok(Err(_)) => {
                slot.state.store(SLOT_FREE, Ordering::Release);
                return Err(abi::EINVAL);
            }
            Err(_) => {
                slot.state.store(SLOT_FREE, Ordering::Release);
                return Err(abi::EFAULT);
            }
        };
        // SAFETY: the serial owner exclusively owns this WRITING slot.
        unsafe {
            (*slot.plan.get()).write(plan);
            (*slot.kind.get()).write(kind);
        }
        slot.state.store(SLOT_PREPARED, Ordering::Release);
        Ok(ptr::from_ref(slot).cast_mut().cast())
    }

    /// Reserve the predecessor in place, without reading, moving or cloning P.
    /// The serial owner can only claim it after the complete adoption hook.
    pub(crate) fn prepare_previous(
        &self,
        kind: impl FnOnce() -> Result<K, i32>,
    ) -> Result<*mut c_void, i32> {
        self.reserve(|| self.reserve_previous(kind))
    }

    fn reserve_previous(&self, kind: impl FnOnce() -> Result<K, i32>) -> Result<*mut c_void, i32> {
        if self.requested_slot.load(Ordering::Acquire) == SLOT_FAILED {
            return Err(abi::EFAULT);
        }
        let pinned = self
            .third
            .as_ref()
            .map(|extra| extra.pinned.load(Ordering::Relaxed));
        let (_, slot) = self
            .slots()
            .enumerate()
            .find(|(index, slot)| {
                if pinned.is_some_and(|id| id != *index as u32) {
                    return false;
                }
                slot.state
                    .compare_exchange(
                        SLOT_RETIRED,
                        SLOT_WRITING,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    )
                    .is_ok()
            })
            .ok_or(abi::EBUSY)?;
        // Validate the generation *after* acquiring the retired slot. A frame
        // can finish an earlier adoption concurrently with the control call.
        // A failed transition also retires a slot, but that rejected plan
        // must never be offered as a rollback target.
        if self.requested_slot.load(Ordering::Acquire) == SLOT_FAILED {
            slot.state.store(SLOT_RETIRED, Ordering::Release);
            return Err(abi::EFAULT);
        }
        let tag = match kind() {
            Ok(tag) => tag,
            Err(error) => {
                slot.state.store(SLOT_RETIRED, Ordering::Release);
                return Err(error);
            }
        };
        // SAFETY: WRITING belongs exclusively to this control call. The old
        // tag is Copy and the immutable plan is still initialized.
        unsafe { (*slot.kind.get()).write(tag) };
        slot.state.store(SLOT_PREPARED, Ordering::Release);
        Ok(ptr::from_ref(slot).cast_mut().cast())
    }

    /// Cancel a selection without destroying either resident plan.
    pub(crate) fn discard_previous(&self, token: *mut c_void) {
        if let Some(index) = self.slot_index(token)
            && self
                .slot(index)
                .state
                .compare_exchange(
                    SLOT_PREPARED,
                    SLOT_RETIRED,
                    Ordering::Release,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            self.release_writer();
        }
    }

    fn slot_index(&self, token: *mut c_void) -> Option<usize> {
        self.slots()
            .position(|slot| ptr::from_ref(slot).cast::<c_void>() == token.cast_const())
    }

    /// Publish a prepared replacement for adoption by a later process call.
    ///
    /// `publish` updates the requested observation before the requested slot
    /// receives its release publication.
    ///
    /// # Safety
    ///
    /// `token` belongs to this publication and is consumed exactly once.
    pub(crate) unsafe fn commit(&self, token: *mut c_void, publish: impl FnOnce(&mut K)) {
        let Some(index) = self.slot_index(token) else {
            return;
        };
        let slot = self.slot(index);
        if slot
            .state
            .compare_exchange(
                SLOT_PREPARED,
                SLOT_REQUESTED,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }
        // SAFETY: this callback owner exclusively consumes the PREPARED slot;
        // requested_slot has not published it to adoption yet.
        publish(unsafe { (&mut *slot.kind.get()).assume_init_mut() });
        self.requested_slot.store(index as u32, Ordering::Release);
    }

    /// Destroy one unpublished replacement on the serial control path.
    ///
    /// # Safety
    ///
    /// `token` belongs to this publication and is consumed exactly once.
    pub(crate) unsafe fn discard(&self, token: *mut c_void) {
        let Some(index) = self.slot_index(token) else {
            return;
        };
        let slot = self.slot(index);
        if slot
            .state
            .compare_exchange(
                SLOT_PREPARED,
                SLOT_WRITING,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }
        // SAFETY: the serial owner exclusively owns this WRITING slot.
        unsafe {
            (&mut *slot.plan.get()).assume_init_drop();
        }
        slot.state.store(SLOT_FREE, Ordering::Release);
        self.release_writer();
    }

    /// Adopt one requested replacement immediately before processing.
    ///
    /// The fallible transition runs before any active observation changes.
    /// On failure, only the control path can reclaim the rejected replacement.
    /// `begin` and `finish` bracket the active-plan change. The post-adoption
    /// hook runs before reclamation. Callbacks must not unwind.
    pub(crate) fn adopt(
        &self,
        begin: impl FnOnce(),
        finish: impl FnOnce(&K),
        transition: impl FnOnce(&P) -> bool,
        adopted: impl FnOnce(&P),
    ) -> Result<bool, i32> {
        let requested = match self.requested_slot.load(Ordering::Acquire) {
            SLOT_NONE => return Ok(false),
            SLOT_FAILED => return Err(abi::EFAULT),
            requested => requested,
        };
        match self.requested_slot.compare_exchange(
            requested,
            SLOT_NONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {}
            Err(SLOT_FAILED) => return Err(abi::EFAULT),
            Err(_) => return Ok(false),
        }
        let requested = requested as usize;
        let slot = self.slot(requested);
        // SAFETY: the acquire load admits the initialized plan and kind. The
        // transition owns the requested slot. Neither slot is free to prepare
        // until it publishes retirement.
        let candidate = unsafe { (&*slot.plan.get()).assume_init_ref() };
        if !transition(candidate) {
            self.requested_slot.store(SLOT_FAILED, Ordering::Release);
            slot.state.store(SLOT_RETIRED, Ordering::Release);
            self.release_writer();
            return Err(abi::EFAULT);
        }
        // SAFETY: the same request still admits the initialized kind.
        let kind = unsafe { (&*slot.kind.get()).assume_init_ref() };
        begin();
        slot.state.store(SLOT_ACTIVE, Ordering::Relaxed);
        let previous = self.active_slot.swap(requested as u32, Ordering::AcqRel) as usize;
        finish(kind);
        adopted(candidate);
        // Reclamation becomes visible only after the complete observation
        // bracket closes, so no plan is destroyed on this data-loop call.
        self.slot(previous)
            .state
            .store(SLOT_RETIRED, Ordering::Release);
        if let Some(extra) = &self.third {
            // Leave A pinned across B -> C. Selecting A pins the outgoing
            // plan instead. The writer reservation publishes this change.
            let pinned = extra.pinned.load(Ordering::Relaxed);
            if pinned == SLOT_STARTUP {
                extra.pinned.store(SLOT_NONE, Ordering::Relaxed);
            } else if pinned == SLOT_NONE || pinned == requested as u32 {
                extra.pinned.store(previous as u32, Ordering::Relaxed);
            }
            self.release_writer();
        }
        Ok(true)
    }
}

impl<P, K> Drop for Publication<P, K> {
    fn drop(&mut self) {
        for slot in self
            .slots
            .iter_mut()
            .chain(self.third.iter_mut().map(|extra| &mut extra.slot))
        {
            if matches!(
                *slot.state.get_mut(),
                SLOT_ACTIVE | SLOT_PREPARED | SLOT_REQUESTED | SLOT_RETIRED
            ) {
                // SAFETY: cleanup runs after all publication callbacks stop.
                unsafe {
                    slot.plan.get_mut().assume_init_drop();
                }
            }
        }
    }
}
