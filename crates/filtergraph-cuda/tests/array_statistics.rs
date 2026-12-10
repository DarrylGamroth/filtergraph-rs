#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, ArrayStatisticsError as Disposition, ArrayStatisticsOutput, ArrayStatisticsPlan,
    SampleMetadata,
};
use filtergraph_cuda::{CudaArrayStatistics, Error};

#[derive(Clone, Debug, PartialEq)]
struct Statistics {
    mean: Vec<f32>,
    variance: Vec<f32>,
    stddev: Vec<f32>,
    count: [u64; 1],
    complete: [bool; 1],
    valid: [bool; 1],
}

impl Statistics {
    fn new(n: usize) -> Self {
        Self {
            mean: vec![71.; n],
            variance: vec![72.; n],
            stddev: vec![73.; n],
            count: [74],
            complete: [false],
            valid: [false],
        }
    }

    fn ports(&mut self) -> ArrayStatisticsOutput<'_> {
        (
            &mut self.mean,
            &mut self.variance,
            &mut self.stddev,
            &mut self.count,
            &mut self.complete,
            &mut self.valid,
        )
    }

    fn assert_same(&self, expected: &Self) {
        assert_eq!(self, expected);
        for (actual, expected) in [
            (&self.mean, &expected.mean),
            (&self.variance, &expected.variance),
            (&self.stddev, &expected.stddev),
        ] {
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "different Float32 encodings"
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn wide_statistics_preserve_sample_order_and_roll_back_all_outputs() {
    const N: usize = 7 * 77;
    let mut frames: Vec<_> = (0..9)
        .map(|tick| {
            (0..N)
                .map(|i| ((i * 7 % 17) as f32 - 8.) * 0.125 + tick as f32 * 0.5)
                .collect::<Vec<_>>()
        })
        .collect();
    frames[1][N - 1] = f32::NAN;
    frames[1][0] = f32::MAX;
    frames[2][N - 23] = f32::MAX;
    frames[6][N - 1] = f32::INFINITY;
    for mode in ["finite", "sliding", "exponential"] {
        let plan = ArrayStatisticsPlan::new(vec![7, 77], mode, 3, 0.5, 0.125, 1 << 20).unwrap();
        let mut gpu = CudaArrayStatistics::new(0, &plan).unwrap();
        let mut state = plan.workspace();
        let (mut expected, mut actual) = (Statistics::new(N), Statistics::new(N));
        assert!(gpu.output_device_addresses().is_err());
        assert!(matches!(
            gpu.upload_input(&frames[0][..N - 1]),
            Err(Error::ArrayStatistics(Disposition::DimensionMismatch))
        ));
        for (i, frame) in frames.iter().enumerate() {
            let previous = gpu.output_device_addresses().ok();
            let published_metadata = gpu.published_metadata();
            let metadata = SampleMetadata::new(i as u64, 0);
            gpu.upload_input(frame).unwrap();
            let result = gpu.process(Some(metadata));
            match plan.process(expected.ports(), &mut state, frame) {
                Ok(()) => {
                    assert_eq!(result.unwrap().metadata(), Some(metadata));
                    assert_ne!(gpu.output_device_addresses().ok(), previous);
                    assert_eq!(gpu.published_metadata(), Some(metadata));
                }
                Err(error) => {
                    assert!(
                        matches!(result, Err(Error::ArrayStatistics(e)) if e == error),
                        "{mode} sample {i}: {result:?}"
                    );
                    assert_eq!(gpu.output_device_addresses().ok(), previous);
                    assert_eq!(gpu.published_metadata(), published_metadata);
                }
            }
            gpu.download_outputs(actual.ports()).unwrap();
            actual.assert_same(&expected);
        }

        assert_eq!(actual.complete, [mode == "finite"]);
        assert_eq!(actual.count, [if mode == "finite" { 3 } else { 6 }]);
        let published = gpu.output_device_addresses().unwrap();
        gpu.reset();
        state.reset();
        assert_eq!(gpu.output_device_addresses().unwrap(), published);
        gpu.download_outputs(actual.ports()).unwrap();
        actual.assert_same(&expected);
        gpu.upload_input(&frames[8]).unwrap();
        gpu.process(None).unwrap();
        plan.process(expected.ports(), &mut state, &frames[8])
            .unwrap();
        gpu.download_outputs(actual.ports()).unwrap();
        actual.assert_same(&expected);
        assert_eq!(actual.count, [1]);
        assert_eq!(actual.valid, [mode == "exponential"]);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn one_sample_windows_and_compensated_cancellation_keep_float32_destinations() {
    for (mode, count, period) in [
        ("finite", 1, 1.),
        ("sliding", 1, 1.),
        ("exponential", 1, 1000.),
        ("finite", 3, 1.),
        ("sliding", 3, 1.),
    ] {
        let plan = ArrayStatisticsPlan::new(vec![1], mode, count, 1., period, 1024).unwrap();
        let mut gpu = CudaArrayStatistics::new(0, &plan).unwrap();
        let mut state = plan.workspace();
        let (mut expected, mut actual) = (Statistics::new(1), Statistics::new(1));
        let inputs = if count == 1 {
            [-f32::from_bits(1), 2., 1.]
        } else {
            [1.0e19, 1., -1.0e19]
        };
        for value in inputs {
            gpu.upload_input(&[value]).unwrap();
            gpu.process(None).unwrap();
            plan.process(expected.ports(), &mut state, &[value])
                .unwrap();
            gpu.download_outputs(actual.ports()).unwrap();
            actual.assert_same(&expected);
        }
        if count == 3 {
            assert_eq!(actual.mean, [1.0 / 3.0]);
        }
        if mode == "finite" {
            gpu.upload_input(&[f32::NAN]).unwrap();
            gpu.process(None).unwrap();
            gpu.download_outputs(actual.ports()).unwrap();
            actual.assert_same(&expected);
        }
    }
}
