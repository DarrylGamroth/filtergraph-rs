//! Standalone two-pass VDM completion and physical projection.
#![cfg(feature = "cuda")]

use filtergraph_algorithms::{VdmToPdmError, VdmToPdmPlan, VdmToPdmProjection};
use filtergraph_cuda::{CudaMirrorProjection, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn dense_completion_retries_before_publishing_commands_and_roles() {
    let (active, full, physical) = (67, 65, 66);
    let mut completion = vec![0.; active * full];
    for (i, row) in completion.chunks_exact_mut(active).enumerate() {
        row[0] = 1.;
        row[1] = -1.;
        row[active - 1] = (i + 1) as f32;
    }
    let mut projection = vec![0.; full * physical];
    for row in projection.chunks_exact_mut(full) {
        row[0] = 0.5;
        row[full - 1] = 0.5;
    }
    let plan = VdmToPdmPlan::from_vdm_to_pdm_projections(
        active,
        full,
        completion.clone().into(),
        [VdmToPdmProjection::new(physical, projection.into()).unwrap()].into(),
    )
    .unwrap();
    let mut replay = CudaMirrorProjection::vdm_to_pdm(0, &plan).unwrap();
    let mut x = vec![0.; active];
    let mut y = vec![0.; physical];
    let mut roles = vec![u8::MAX; physical];
    // Exact cancellation, then retry due to the input and due only to the
    // completed mirror. The mean of the first and last row is 33 times x[last].
    for (common, last) in [(1., 0.25), (f32::MAX, 1.), (0., (1u64 << 36) as f32)] {
        x[0] = common;
        x[1] = common;
        x[active - 1] = last;
        replay.upload_input(&x).unwrap();
        replay.process().unwrap();
        replay.download_output(&mut y).unwrap();
        replay.download_correction_role(&mut roles).unwrap();
        assert!(y.iter().all(|&v| v == 33. * last));
        assert_eq!(roles, plan.correction_roles());
    }
    let saved = y.clone();
    let address = replay.output_device_address().unwrap();
    let role_address = replay.correction_role_device_address().unwrap();
    for (bad, expected) in [
        (f32::NAN, VdmToPdmError::NonFiniteInput),
        (f32::INFINITY, VdmToPdmError::NonFiniteInput),
        (f32::MAX, VdmToPdmError::NonFiniteOutput),
    ] {
        x[active - 1] = bad;
        replay.upload_input(&x).unwrap();
        assert!(matches!(replay.process(), Err(Error::VdmToPdm(e)) if e == expected));
        assert_eq!(replay.output_device_address().unwrap(), address);
        assert_eq!(
            replay.correction_role_device_address().unwrap(),
            role_address
        );
        replay.download_output(&mut y).unwrap();
        replay.download_correction_role(&mut roles).unwrap();
        assert_eq!(y, saved);
        assert_eq!(roles, plan.correction_roles());
    }
    let mut sparse = vec![0.; active * full];
    sparse[0] = 1.;
    replay.replace_active_to_full(&sparse).unwrap();
    x.fill(2.);
    replay.upload_input(&x).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut y).unwrap();
    assert!(y.iter().all(|&v| v == 1.));
    replay.replace_active_to_full(&completion).unwrap();
    replay.process().unwrap();
    replay.download_output(&mut y).unwrap();
    replay.download_correction_role(&mut roles).unwrap();
    assert!(y.iter().all(|&v| v == 66.));
    assert_eq!(roles, plan.correction_roles());
}
