//! Bounded ndarray-parameter plan publication tests.

use core::ffi::CStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use filtergraph_fgn::{
    ACTIVE_PARAMETER_SEQUENCE_ID, FgnProperties, ParameterRuntime, PlanStore,
    REQUESTED_PARAMETER_SEQUENCE_ID, SWITCH_PARAMETER_GENERATION_ID, abi,
};

fn long_property<P: Send + Sync>(runtime: &ParameterRuntime<P>, id: u32) -> i64 {
    let value = runtime.property(id).unwrap();
    assert_eq!(value.type_, abi::TYPE_LONG);
    // SAFETY: the checked type selects the long union member.
    unsafe { value.value.long_integer }
}

#[test]
fn parameter_plans_publish_with_backpressure_and_process_boundary_adoption() {
    let runtime = ParameterRuntime::new(vec![1.0_f32, 1.0]);
    let requested = runtime.property_info(0).unwrap();
    let active = runtime.property_info(1).unwrap();
    // SAFETY: descriptor strings have static adapter lifetime.
    assert_eq!(
        unsafe { CStr::from_ptr(requested.name) },
        c"requested-parameter-sequence"
    );
    // SAFETY: descriptor strings have static adapter lifetime.
    assert_eq!(
        unsafe { CStr::from_ptr(active.name) },
        c"active-parameter-sequence"
    );
    assert_eq!(
        runtime.property_info(2).unwrap().id,
        SWITCH_PARAMETER_GENERATION_ID
    );
    assert!(runtime.property_info(3).is_none());

    let prepared = runtime
        .prepare_with(7, |_| Ok::<_, ()>(vec![2.0, 4.0]))
        .unwrap();
    // SAFETY: consume the token once on the same runtime.
    unsafe { runtime.commit(prepared) };
    assert_eq!(long_property(&runtime, REQUESTED_PARAMETER_SEQUENCE_ID), 7);
    assert_eq!(long_property(&runtime, ACTIVE_PARAMETER_SEQUENCE_ID), 0);
    assert_eq!(
        runtime.prepare_with(8, |_| Ok::<_, ()>(vec![8.0, 8.0])),
        Err(abi::EBUSY)
    );

    PlanStore::adopt(&runtime);
    assert_eq!(runtime.active_plan(), &[2.0, 4.0]);
    assert_eq!(long_property(&runtime, ACTIVE_PARAMETER_SEQUENCE_ID), 7);

    let discarded = runtime
        .prepare_with(8, |_| Ok::<_, ()>(vec![8.0, 8.0]))
        .unwrap();
    // SAFETY: discard the unpublished token once.
    unsafe { runtime.discard(discarded) };
    assert_eq!(runtime.active_plan(), &[2.0, 4.0]);
    assert_eq!(long_property(&runtime, ACTIVE_PARAMETER_SEQUENCE_ID), 7);
}

#[test]
fn rejected_or_panicking_parameter_preparation_releases_capacity() {
    let runtime = ParameterRuntime::new(vec![1.0_f32]);
    assert_eq!(
        runtime.prepare_with(1, |_| Err::<Vec<f32>, _>(())),
        Err(abi::EINVAL)
    );
    assert_eq!(
        runtime.prepare_with(i64::MAX as u64 + 1, |_| Ok::<_, ()>(vec![2.0])),
        Err(abi::EOVERFLOW)
    );
    assert_eq!(
        runtime.prepare_with(1, |_| -> Result<Vec<f32>, ()> {
            panic!("parameter preparation panic")
        }),
        Err(abi::EFAULT)
    );

    let prepared = runtime
        .prepare_with(1, |_| Ok::<_, ()>(vec![3.0]))
        .expect("capacity must recover after failure");
    // SAFETY: discard the unpublished token once.
    unsafe { runtime.discard(prepared) };
}

#[test]
fn exhausted_automatic_sequence_releases_the_claimed_slot() {
    let runtime = ParameterRuntime::new(0_u64);
    let prepared = runtime
        .prepare_with(i64::MAX as u64, |_| Ok::<_, ()>(1))
        .unwrap();
    // SAFETY: consume the token once on the same runtime.
    unsafe { runtime.commit(prepared) };
    PlanStore::adopt(&runtime);

    assert_eq!(
        runtime.prepare_next_with(|_| Ok::<_, ()>(2)),
        Err(abi::EOVERFLOW)
    );
    let prepared = runtime
        .prepare_with(1, |_| Ok::<_, ()>(3))
        .expect("sequence overflow must not strand the inactive slot");
    // SAFETY: discard the unpublished token once.
    unsafe { runtime.discard(prepared) };
}

#[test]
fn headerless_sequences_remain_monotonic_during_concurrent_adoption() {
    let runtime = Arc::new(ParameterRuntime::new(0_u64));
    let done = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(2));
    let control_runtime = Arc::clone(&runtime);
    let control_done = Arc::clone(&done);
    let control_start = Arc::clone(&start);
    let control = thread::spawn(move || {
        control_start.wait();
        for expected in 1_u64..=10_000 {
            loop {
                match control_runtime.prepare_next_with(|_| Ok::<_, ()>(expected)) {
                    Ok(prepared) => {
                        // SAFETY: this serial control owner consumes its token once.
                        unsafe { control_runtime.commit(prepared) };
                        assert_eq!(
                            long_property(&control_runtime, REQUESTED_PARAMETER_SEQUENCE_ID),
                            expected as i64
                        );
                        break;
                    }
                    Err(error) => {
                        assert_eq!(error, abi::EBUSY);
                        thread::yield_now();
                    }
                }
            }
        }
        control_done.store(true, Ordering::Release);
    });

    let mut previous_requested = 0_i64;
    let mut previous_active = 0_i64;
    start.wait();
    while !done.load(Ordering::Acquire)
        || long_property(&runtime, ACTIVE_PARAMETER_SEQUENCE_ID) != 10_000
    {
        PlanStore::adopt(&*runtime);
        loop {
            let before = runtime.revision();
            if before & 1 != 0 {
                continue;
            }
            let requested = long_property(&runtime, REQUESTED_PARAMETER_SEQUENCE_ID);
            let active = long_property(&runtime, ACTIVE_PARAMETER_SEQUENCE_ID);
            let after = runtime.revision();
            if before == after && after & 1 == 0 {
                assert!(requested >= previous_requested);
                assert!(active >= previous_active);
                assert!(active <= requested);
                previous_requested = requested;
                previous_active = active;
                break;
            }
        }
    }
    control.join().unwrap();
    assert_eq!(*runtime.active_plan(), 10_000);
}

fn select<P: Send + Sync>(
    store: &ParameterRuntime<P>,
    target: i64,
) -> Result<*mut core::ffi::c_void, i32> {
    let assignment = abi::Property {
        id: SWITCH_PARAMETER_GENERATION_ID,
        reserved: 0,
        value: abi::Value {
            type_: abi::TYPE_LONG,
            reserved: 0,
            value: abi::ValueBody {
                long_integer: target,
            },
        },
    };
    let mut token = core::ptr::null_mut();
    // SAFETY: one initialized assignment and one writable token pointer.
    let code = unsafe { FgnProperties::prepare(store, &assignment, 1, &mut token) };
    if code == 0 {
        assert!(!token.is_null());
        Ok(token)
    } else {
        assert!(token.is_null());
        Err(code)
    }
}

#[test]
fn repeated_selection_preserves_both_allocations_and_checks_adoption() {
    let store = ParameterRuntime::new(vec![0u8]);
    let mut addresses = Vec::new();
    assert!(select(&store, 1).is_err());
    for i in 1..=2 {
        let coefficients = vec![i; 32];
        addresses.push(coefficients.as_ptr());
        let token = store
            .prepare_with(8, |_| Ok::<_, ()>(coefficients))
            .unwrap();
        // SAFETY: newly prepared token consumed once by its owner.
        unsafe { store.commit(token) };
        assert!(store.adopt());
        if i == 1 {
            assert!(select(&store, 2).is_err());
        }
    }
    let cancelled = select(&store, 3).unwrap();
    assert_eq!(select(&store, 3), Err(-abi::EBUSY));
    assert_eq!(
        store.prepare_next_with(|_| Ok::<_, ()>(vec![9])),
        Err(abi::EBUSY)
    );
    // SAFETY: this is an unpublished Props token of this store.
    unsafe { FgnProperties::discard(&store, cancelled) };
    for generation in 3..=102 {
        assert_eq!(select(&store, generation - 1), Err(-abi::EINVAL));
        let token = select(&store, generation).unwrap();
        // SAFETY: matching owner and exactly one Props commit.
        unsafe { FgnProperties::commit(&store, token) };
        assert_eq!(
            long_property(&store, ACTIVE_PARAMETER_SEQUENCE_ID),
            generation + 5
        );
        assert_eq!(
            long_property(&store, REQUESTED_PARAMETER_SEQUENCE_ID),
            generation + 6
        );
        assert_eq!(select(&store, generation + 1), Err(-abi::EBUSY));
        assert!(store.adopt_with(|_| assert_eq!(select(&store, generation + 1), Err(-abi::EBUSY))));
        assert!(!store.adopt());
        assert_eq!(
            long_property(&store, SWITCH_PARAMETER_GENERATION_ID),
            generation
        );
        assert_eq!(
            long_property(&store, ACTIVE_PARAMETER_SEQUENCE_ID),
            generation + 6
        );
        assert_eq!(
            store.active_plan().as_ptr(),
            addresses[(generation as usize + 1) % 2]
        );
    }
    let token = store.prepare_next_with(|_| Ok::<_, ()>(vec![3])).unwrap();
    // SAFETY: newly prepared token consumed once by its owner.
    unsafe { store.commit(token) };
    assert!(store.adopt());
    assert_eq!(store.active_plan(), &[3]);
}

#[test]
fn rejected_transition_and_exhausted_sequence_cannot_be_replayed() {
    let store = ParameterRuntime::new(0);
    for (i, sequence) in [1, i64::MAX as u64, 3].into_iter().enumerate() {
        let token = store
            .prepare_with(sequence, |_| Ok::<_, ()>(i + 1))
            .unwrap();
        // SAFETY: each token belongs to this store and is committed exactly once.
        unsafe { store.commit(token) };
        assert!(store.adopt());
        if i == 1 {
            assert_eq!(select(&store, 3), Err(-abi::EOVERFLOW));
        }
    }
    let token = select(&store, 4).unwrap();
    // SAFETY: the successful selection returned an unused token from this store.
    unsafe { FgnProperties::commit(&store, token) };
    assert_eq!(store.try_adopt_with(|_| false), Err(abi::EFAULT));
    assert_eq!(select(&store, 4), Err(-abi::EFAULT));
    assert_eq!(long_property(&store, SWITCH_PARAMETER_GENERATION_ID), 3);
    assert_eq!(store.active_plan(), &3);
}

#[test]
fn triple_retains_first_upload_through_rejection_discard_and_repeated_refresh() {
    use filtergraph_algorithms::ParameterStorage;
    let store = ParameterRuntime::triple_buffered(Arc::<[f32]>::from([0.0]));
    let mut storage = ParameterStorage::triple_buffered();
    let mut addresses = [core::ptr::null(); 3];
    assert!(select(&store, 1).is_err());
    for generation in 1..=102 {
        if generation == 3 {
            assert_eq!(
                store.prepare_next_with(|_| {
                    let failed = storage.port(0).copy(&[f32::NAN; 32]);
                    addresses[2] = failed.as_ptr();
                    Err::<Arc<[f32]>, _>(())
                }),
                Err(abi::EINVAL)
            );
            let discarded = store
                .prepare_next_with(|_| {
                    let c = storage.port(0).copy(&[99.0; 32]);
                    assert_eq!(c.as_ptr(), addresses[2]);
                    Ok::<_, ()>(c)
                })
                .unwrap();
            // SAFETY: the unpublished candidate belongs to this store.
            unsafe { store.discard(discarded) };
            assert!(!store.adopt());
            let aborted = select(&store, generation).unwrap();
            // SAFETY: cancel exactly one prepared selection without committing.
            unsafe { FgnProperties::discard(&store, aborted) };
            assert_eq!(long_property(&store, REQUESTED_PARAMETER_SEQUENCE_ID), 2);
            assert_eq!(store.active_plan().as_ptr(), addresses[1]);
        }
        let token = store
            .prepare_next_with(|_| Ok::<_, ()>(storage.port(0).copy(&[generation as f32; 32])))
            .unwrap();
        assert_eq!(select(&store, generation), Err(-abi::EBUSY));
        // SAFETY: newly prepared complete plan committed exactly once.
        unsafe { store.commit(token) };
        assert_eq!(
            long_property(&store, ACTIVE_PARAMETER_SEQUENCE_ID),
            generation - 1
        );
        assert!(store.adopt_with(|_| {
            assert_eq!(
                store.prepare_next_with(|_| -> Result<_, ()> { panic!("during adoption") }),
                Err(abi::EBUSY)
            );
            assert_eq!(select(&store, generation + 1), Err(-abi::EBUSY));
        }));
        let ptr = store.active_plan().as_ptr();
        if generation <= 2 {
            addresses[generation as usize - 1] = ptr;
        } else {
            assert_eq!(ptr, addresses[1 + generation as usize % 2]);
        }
        assert_eq!(**store.active_plan(), [generation as f32; 32]);
    }
    assert!(
        addresses[0] != addresses[1]
            && addresses[0] != addresses[2]
            && addresses[1] != addresses[2]
    );
    for (generation, index, value) in [(103, 0, 1.0), (104, 1, 102.0)] {
        assert_eq!(select(&store, generation - 1), Err(-abi::EINVAL));
        let token = select(&store, generation).unwrap();
        // SAFETY: this is the only prepared selection.
        unsafe { FgnProperties::commit(&store, token) };
        assert!(store.adopt());
        assert_eq!(store.active_plan().as_ptr(), addresses[index]);
        assert_eq!(**store.active_plan(), [value; 32]);
    }
}

#[test]
fn triple_rejects_concurrent_changes_and_can_roll_back_after_failed_prepare() {
    let store = ParameterRuntime::triple_buffered(0u32);
    for value in [1, 2] {
        let token = store.prepare_next_with(|_| Ok::<_, ()>(value)).unwrap();
        // SAFETY: the only prepared plan belongs to this store.
        unsafe { store.commit(token) };
        assert!(store.adopt());
    }
    let barrier = Barrier::new(2);
    thread::scope(|scope| {
        scope.spawn(|| {
            assert_eq!(
                store.prepare_next_with(|active| {
                    assert_eq!(*active, 2);
                    barrier.wait();
                    barrier.wait();
                    Err::<u32, _>(())
                }),
                Err(abi::EINVAL)
            );
        });
        barrier.wait();
        assert!(!store.adopt());
        assert_eq!(*store.active_plan(), 2);
        assert_eq!(select(&store, 3), Err(-abi::EBUSY));
        barrier.wait();
    });
    let token = select(&store, 3).unwrap();
    // SAFETY: one generation-checked prepared selection.
    unsafe { FgnProperties::commit(&store, token) };
    assert!(store.adopt());
    assert_eq!(*store.active_plan(), 1);
    let token = store.prepare_next_with(|_| Ok::<_, ()>(4)).unwrap();
    // SAFETY: this token is committed once.
    unsafe { store.commit(token) };
    assert_eq!(store.try_adopt_with(|_| false), Err(abi::EFAULT));
    assert_eq!(*store.active_plan(), 1);
    assert_eq!(select(&store, 4), Err(-abi::EFAULT));
}
