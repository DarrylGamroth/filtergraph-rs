#![cfg(feature = "cuda")]
use filtergraph_algorithms::{
    AlgorithmPlan, CalibrationProbeOutput, CalibrationProbePolarity, CalibrationProbeStep,
    DocrimeBinaryExcitationPlan, DocrimeExcitationPlan, HadamardPushPullPlan, ModalPushPullPlan,
    ZonalPushPullPlan,
};
use filtergraph_cuda::{CudaCalibrationProbe, CudaDocrimeExcitation};
use std::sync::Arc;

fn compare_probes(
    gpu: &mut CudaCalibrationProbe,
    coordinates: usize,
    frames: usize,
    mut reference: impl FnMut(&mut [f32], &mut CalibrationProbeStep),
) {
    let mut expected = vec![0.; coordinates];
    let mut actual = expected.clone();
    for _ in 0..frames {
        let mut step = CalibrationProbeStep::default();
        reference(&mut expected, &mut step);
        gpu.process().unwrap();
        let [excitation, pattern, polarity, completed] = gpu.output_device_addresses().unwrap();
        assert_ne!(excitation, 0);
        assert_eq!((polarity, completed), (pattern + 8, pattern + 9));
        gpu.download_excitation(&mut actual).unwrap();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        assert_eq!(
            gpu.download_step().unwrap(),
            (
                step.pattern_index() as u64,
                step.polarity(),
                step.completes_cycle()
            )
        );
    }
}
#[test]
#[ignore = "requires CUDA"]
fn periodic_commands_steps_adoption_and_reset_match_cpu() {
    let mut m = ModalPushPullPlan::new(2, 3, Arc::from([1., 0., -0., -2., 0., 3.])).unwrap();
    let mut gpu = CudaCalibrationProbe::modal(0, &m).unwrap();
    let mut w = m.workspace();
    assert!(gpu.output_device_addresses().is_err());
    compare_probes(&mut gpu, 3, 5, |v, s| {
        m.process(CalibrationProbeOutput::new(v, s), &mut w, ())
            .unwrap()
    });
    let next = [0., -2., 0., 0., 0., 1.];
    m = m.with_positive_commands(Arc::from(next)).unwrap();
    assert!(gpu.replace_positive_commands(&[0.; 6]).is_err());
    gpu.replace_positive_commands(&next).unwrap();
    compare_probes(&mut gpu, 3, 2, |v, s| {
        m.process(CalibrationProbeOutput::new(v, s), &mut w, ())
            .unwrap()
    });
    let prior = gpu.output_device_addresses().unwrap();
    gpu.reset();
    w.reset();
    assert_eq!(gpu.output_device_addresses().unwrap(), prior);
    compare_probes(&mut gpu, 3, 1, |v, s| {
        m.process(CalibrationProbeOutput::new(v, s), &mut w, ())
            .unwrap()
    });

    let z = ZonalPushPullPlan::new([0.25f32; 1]).unwrap();
    let mut w = z.workspace();
    let mut gpu = CudaCalibrationProbe::zonal(0, &z).unwrap();
    compare_probes(&mut gpu, 1, 3, |v, s| {
        z.process(CalibrationProbeOutput::new(v, s), &mut w, ())
            .unwrap()
    });
    assert_eq!(
        gpu.download_step().unwrap(),
        (0, CalibrationProbePolarity::Positive, false)
    );
    assert!(gpu.replace_amplitudes(&[1., 2.]).is_err());
    gpu.replace_amplitudes(&[0.125]).unwrap();
    let z = ZonalPushPullPlan::new([0.125]).unwrap();
    compare_probes(&mut gpu, 1, 3, |v, s| {
        z.process(CalibrationProbeOutput::new(v, s), &mut w, ())
            .unwrap()
    });

    let h = HadamardPushPullPlan::new([0.25, 1., 2., 4., 8.]).unwrap();
    let mut w = h.workspace();
    let mut gpu = CudaCalibrationProbe::hadamard(0, &h).unwrap();
    compare_probes(&mut gpu, 5, 2 * h.order() + 3, |v, s| {
        h.process(CalibrationProbeOutput::new(v, s), &mut w, ())
            .unwrap()
    });
}
#[test]
#[ignore = "requires CUDA"]
fn uniform_and_binary_draws_match_cpu_over_workgroups_and_restart() {
    const SEED: u64 = 0xdead_beef_5678_abcd;
    let mut amplitudes: Vec<_> = (0..259).map(|i| 1.0f32 / (i + 1) as f32).collect();
    amplitudes[258] = f32::MAX;
    let scaled: Vec<_> = amplitudes.iter().map(|a| a * 0.5).collect();
    macro_rules! check {
        ($constructor:ident,$plan:ident) => {{
            let mut p = $plan::new(amplitudes.clone(), SEED).unwrap();
            let mut w = p.workspace();
            let mut g = CudaDocrimeExcitation::$constructor(0, &p).unwrap();
            let mut expected = vec![0.; amplitudes.len()];
            let mut actual = expected.clone();
            assert!(g.output_device_address().is_err());
            for tick in 0..6 {
                if tick == 2 {
                    assert!(g.replace_amplitudes(&[1.]).is_err());
                    let mut bad = scaled.clone();
                    bad[258] = f32::NAN;
                    assert!(g.replace_amplitudes(&bad).is_err());
                    g.replace_amplitudes(&scaled).unwrap();
                    p = $plan::new(scaled.clone(), SEED).unwrap();
                }
                if tick == 4 {
                    let previous = g.output_device_address().unwrap();
                    g.reset();
                    w = p.workspace();
                    assert_eq!(previous, g.output_device_address().unwrap());
                }
                p.process(&mut expected, &mut w, ()).unwrap();
                g.process().unwrap();
                g.download(&mut actual).unwrap();
                assert!(
                    expected
                        .iter()
                        .zip(&actual)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }};
    }
    check!(continuous, DocrimeExcitationPlan);
    check!(binary, DocrimeBinaryExcitationPlan);
}
