#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, ML_LLOWFS_MODEL, MlLlowfsActivation as Activation, MlLlowfsError, MlLlowfsLayer,
    MlLlowfsModel, MlLlowfsPlan, SampleMetadata,
};
use filtergraph_cuda::{CudaMlLlowfs, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn legacy_and_structured_models_match_the_cpu_on_asymmetric_images() {
    let model = MlLlowfsModel::new(
        [3, 5],
        &[
            MlLlowfsLayer::Convolution {
                window: [2, 2],
                channels: 2,
                activation: Activation::Tanh,
            },
            MlLlowfsLayer::MaxPool { window: [2, 2] },
            MlLlowfsLayer::Flatten,
            MlLlowfsLayer::Dense {
                outputs: 2,
                activation: Activation::Identity,
            },
        ],
    )
    .unwrap();
    let plans = [
        MlLlowfsPlan::from_model(model),
        MlLlowfsPlan::new(ML_LLOWFS_MODEL).unwrap(),
    ];
    for plan in plans {
        let model = plan.model();
        let [rows, columns] = model.image_size();
        let parameters: Vec<_> = (0..model.parameter_count())
            .map(|i| ((i * 13 % 71) as f32 - 28.) / 256.)
            .collect();
        let plan = plan.with_parameters(&parameters).unwrap();
        let mut workspace = plan.workspace();
        let mut gpu = CudaMlLlowfs::new(0, &plan).unwrap();
        let mut actual = vec![0.; gpu.model().mode_count()];
        let mut expected = actual.clone();
        for frame in 0..4 {
            let input: Vec<_> = (0..rows * columns)
                .map(|i| ((i * (13 + frame) + frame * 7) % 71) as f32 + 1.)
                .collect();
            plan.process(&mut expected, &mut workspace, &input).unwrap();
            gpu.upload_input(&input).unwrap();
            gpu.process().unwrap();
            gpu.download_output(&mut actual).unwrap();
            for (i, (&gpu, &cpu)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (gpu - cpu).abs() <= 2e-6 + cpu.abs() * 5e-6,
                    "frame {frame}, mode {i}: GPU {gpu}, CPU {cpu}"
                );
            }
        }
    }
}

fn reject(
    result: Result<filtergraph_algorithms::AlgorithmProcessResult, Error>,
    wanted: MlLlowfsError,
) {
    assert!(
        matches!(result, Err(Error::MlLlowfs(actual)) if actual == wanted),
        "{result:?}"
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejected_inputs_and_parameters_retain_the_last_inference() {
    let model = MlLlowfsModel::new(
        [1, 2],
        &[
            MlLlowfsLayer::Flatten,
            MlLlowfsLayer::Dense {
                outputs: 1,
                activation: Activation::Identity,
            },
        ],
    )
    .unwrap();
    let plan = MlLlowfsPlan::from_model(model);
    let mut gpu = CudaMlLlowfs::new(0, &plan).unwrap();
    assert!(gpu.output_device_address().is_err());
    gpu.upload_input(&[f32::NAN, 0.]).unwrap();
    reject(gpu.process(), MlLlowfsError::ParametersMissing);
    gpu.replace_parameters(&[0., 0., 5.]).unwrap();
    gpu.upload_input(&[1., 2.]).unwrap();
    let published_metadata = SampleMetadata::new(91, 0);
    gpu.process_with_metadata(Some(published_metadata)).unwrap();
    let published = gpu.output_device_address().unwrap();
    assert_ne!(published, gpu.input_device_address());

    let rejected_metadata = SampleMetadata::new(92, 0);
    for (input, reason) in [
        ([0., f32::NAN], MlLlowfsError::NonFiniteInput),
        ([-1., 0.], MlLlowfsError::InvalidFlux),
        ([1., 1.], MlLlowfsError::InvalidStandardDeviation),
    ] {
        gpu.upload_input(&input).unwrap();
        reject(gpu.process_with_metadata(Some(rejected_metadata)), reason);
        assert_eq!(gpu.output_device_address().unwrap(), published);
        assert_eq!(gpu.published_metadata(), Some(published_metadata));
    }
    gpu.replace_parameters(&[0., f32::MAX, f32::MAX]).unwrap();
    gpu.upload_input(&[1., 2.]).unwrap();
    reject(gpu.process(), MlLlowfsError::NonFiniteOutput);
    gpu.reset();
    assert_eq!(gpu.output_device_address().unwrap(), published);
    let mut output = [0.];
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, [5.]);
    assert!(matches!(
        gpu.replace_parameters(&[0.; 2]),
        Err(Error::MlLlowfs(MlLlowfsError::Parameters))
    ));
    assert!(matches!(
        gpu.replace_parameters(&[f32::NAN; 3]),
        Err(Error::MlLlowfs(MlLlowfsError::Parameters))
    ));
    reject(gpu.process(), MlLlowfsError::NonFiniteOutput);
    gpu.replace_parameters(&[0., 0., -1.]).unwrap();
    gpu.process().unwrap();
    assert_ne!(gpu.output_device_address().unwrap(), published);
    assert_eq!(gpu.published_metadata(), None);
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output, [-1.]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn flattened_convolution_and_pooling_validate_only_inferred_modes() {
    let mut input = [1.0; 257];
    input[256] = 2.0;
    // Only the final pixel overflows after scaling. A two-column pool drops
    // the incomplete final window, so that overflow never reaches a mode.
    for window in [None, Some([1, 1]), Some([1, 2])] {
        let mut layers = vec![MlLlowfsLayer::Convolution {
            window: [1, 1],
            channels: 1,
            activation: Activation::Identity,
        }];
        if let Some(window) = window {
            layers.push(MlLlowfsLayer::MaxPool { window });
        }
        layers.push(MlLlowfsLayer::Flatten);
        let model = MlLlowfsModel::new([1, input.len()], &layers).unwrap();
        let mut expected = vec![5.; model.mode_count()];
        let mut actual = expected.clone();
        let plan = MlLlowfsPlan::from_model(model)
            .with_parameters(&[0., 5.])
            .unwrap();
        let mut gpu = CudaMlLlowfs::new(0, &plan).unwrap();
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        let previous = gpu.output_device_address().unwrap();

        let scale = [f32::MAX, 0.];
        let plan = plan.with_parameters(&scale).unwrap();
        gpu.replace_parameters(&scale).unwrap();
        let cpu = plan.process(&mut expected, &mut plan.workspace(), &input);
        if window == Some([1, 2]) {
            cpu.unwrap();
            gpu.process().unwrap();
            assert_ne!(gpu.output_device_address().unwrap(), previous);
        } else {
            assert_eq!(cpu, Err(MlLlowfsError::NonFiniteOutput));
            reject(gpu.process(), MlLlowfsError::NonFiniteOutput);
            assert_eq!(gpu.output_device_address().unwrap(), previous);
        }
        gpu.download_output(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}
