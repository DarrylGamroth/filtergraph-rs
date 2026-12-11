use super::*;
use cuda_bindings as cuda;
use std::ptr::null_mut;

pub(super) struct ForeignContext(cuda::CUcontext);

impl ForeignContext {
    pub(super) fn new() -> Self {
        let mut device = 0;
        let mut context = null_mut();
        // SAFETY: The output pointers are valid and a null parameter list
        // requests a standard CUDA context separate from the primary context.
        unsafe {
            assert_eq!(cuda::cuDeviceGet(&mut device, DEVICE as i32), 0);
            assert_eq!(cuda::cuCtxCreate_v4(&mut context, null_mut(), 0, device), 0);
        }
        Self(context)
    }
}

impl Drop for ForeignContext {
    fn drop(&mut self) {
        // SAFETY: This test owns the context and completed all uses.
        unsafe { cuda::cuCtxDestroy_v2(self.0) };
    }
}

pub(super) fn current_context() -> cuda::CUcontext {
    let mut current = null_mut();
    // SAFETY: The driver writes the current handle to valid local storage.
    assert_eq!(unsafe { cuda::cuCtxGetCurrent(&mut current) }, 0);
    current
}

#[test]
#[ignore = "requires CUDA"]
fn callbacks_preserve_the_calling_thread_cuda_context() {
    // SAFETY: The CUDA driver requires flags to be zero.
    assert_eq!(unsafe { cuda::cuInit(0) }, 0);
    let foreign = ForeignContext::new();
    let mut changes = Vec::new();
    for expected in [null_mut(), foreign.0] {
        // SAFETY: The foreign context remains live, and null clears the context.
        assert_eq!(unsafe { cuda::cuCtxSetCurrent(expected) }, 0);
        let mut check = |operation| {
            if current_context() != expected {
                changes.push((!expected.is_null(), operation));
                // SAFETY: Restore the test context to check subsequent operations independently.
                assert_eq!(unsafe { cuda::cuCtxSetCurrent(expected) }, 0);
            }
        };
        exercise_callbacks(&mut check);
    }
    assert!(
        changes.is_empty(),
        "current context changed (had foreign context, callback): {changes:?}"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn capture_failure_restores_the_calling_thread_cuda_context() {
    // SAFETY: The CUDA driver requires flags to be zero.
    assert_eq!(unsafe { cuda::cuInit(0) }, 0);
    let lower = ForeignContext::new();
    let fail_capture = || {
        context::Device::<()>::capture(|| {
            // SAFETY: The test retains the context throughout the capture.
            assert_eq!(unsafe { cuda::cuCtxSetCurrent(lower.0) }, 0);
            Err(Error::Invalid("injected capture failure"))
        })
    };
    {
        let sentinel = ForeignContext::new();
        assert!(fail_capture().is_err());
        assert_eq!(current_context(), sentinel.0);
    }
    assert_eq!(current_context(), lower.0);

    // SAFETY: A null handle clears the calling thread's current context.
    assert_eq!(unsafe { cuda::cuCtxSetCurrent(null_mut()) }, 0);
    assert!(fail_capture().is_err());
    assert!(current_context().is_null());
}

fn exercise_callbacks(check: &mut impl FnMut(&'static str)) {
    type Integrator = Cuda<LeakyIntegratorF32>;
    let mut gpu = Integrator::prepare(LeakyIntegratorF32Configuration {
        extent: 1,
        initial_state: 2.0,
        input_schema: "test.residual/1".into(),
        output_schema: "test.control/1".into(),
    })
    .unwrap();
    check("prepare");

    let inputs = [AlgorithmInput::F32(&[3.0])];
    let mut output = [f32::NAN];
    gpu.process(&inputs, &mut [AlgorithmOutput::F32(Some(&mut output))])
        .unwrap();
    assert_eq!(output, [3.0]);
    check("process");

    assert!(
        gpu.process(
            &[AlgorithmInput::F32(&[f32::NAN])],
            &mut [AlgorithmOutput::F32(Some(&mut output))],
        )
        .is_err()
    );
    assert_eq!(output, [3.0]);
    check("process error");

    let (old, mut workspace, formats) = gpu.into_parts();
    let properties = [PropertyAssignment {
        id: 1,
        value: PropertyValue::Float(0.5),
    }];
    let plan = old.prepare_properties(&properties).unwrap();
    check("prepare replacement");
    (Integrator::PLAN_TRANSITION.unwrap())(&plan, &mut workspace).unwrap();
    check("adopt replacement");
    drop(old);
    let mut gpu = PreparedAlgorithm::<Integrator>::new(plan, workspace, formats);
    gpu.process(&inputs, &mut [AlgorithmOutput::F32(Some(&mut output))])
        .unwrap();
    assert_eq!(output, [4.5]);
    check("process replacement");

    gpu.reset();
    check("reset");
    gpu.process(&inputs, &mut [AlgorithmOutput::F32(Some(&mut output))])
        .unwrap();
    assert_eq!(output, [4.0]);
    check("process after reset");

    let pending = gpu.plan().prepare_properties(&properties).unwrap();
    check("reclaim old allocation and prepare replacement");
    drop(pending);
    check("drop pending plan");
    drop(gpu);
    check("drop active workspace");
}
