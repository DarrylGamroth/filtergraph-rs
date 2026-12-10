//! Inference with the prepared SimpleChains parameter order and tensor layout.
use super::{Arguments, Bindings, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, Function, Stream, parameter_buffer, write_parameter},
    graph::{byte_extent, operations::THREADS},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, MlLlowfsActivation, MlLlowfsError, MlLlowfsModel, MlLlowfsOperation,
    MlLlowfsPlan, SampleMetadata,
};
use std::ops::Range;

struct Layer {
    function: Function,
    taps: Option<DeviceBuffer<u32>>,
    parameters: Range<usize>,
    scalars: Vec<u32>,
    output_elements: usize,
}

struct Buffers {
    input: DeviceBuffer<f32>,
    statistics: DeviceBuffer<[f64; 3]>,
    normalized: DeviceBuffer<f32>,
    tensors: [DeviceBuffer<f32>; 2],
    parameters: DeviceBuffer<f32>,
    statistics_kernel: Function,
    normalize_kernel: Function,
    layers: Vec<Layer>,
    detector: [u32; 3],
}

fn view(buffer: &DeviceBuffer<f32>, range: Range<usize>) -> [u64; 2] {
    assert!(range.end <= buffer.len());
    kernel_slice::<f32>(
        buffer.cu_deviceptr() + (range.start * size_of::<f32>()) as u64,
        range.len() as u64,
    )
}

fn blocks(elements: usize) -> u32 {
    (elements as u32).div_ceil(THREADS)
}

impl Bindings for Buffers {
    fn enqueue_before(
        &self,
        _: Option<u32>,
        _: usize,
        stream: &Stream,
        modes: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        Arguments {
            slices: vec![slice(&self.input), slice(&self.statistics), slice(status)],
            scalars: self.detector.into(),
        }
        .launch(&self.statistics_kernel, 1, stream)?;
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.statistics),
                slice(&self.normalized),
                slice(status),
            ],
            scalars: self.detector.into(),
        }
        .launch(&self.normalize_kernel, blocks(self.input.len()), stream)?;

        let mut input = slice(&self.normalized);
        for (i, layer) in self.layers.iter().enumerate() {
            let output = if i == self.layers.len() - 1 {
                modes
            } else {
                &self.tensors[i % 2]
            };
            let output = view(output, 0..layer.output_elements);
            let mut slices = vec![input];
            if !layer.parameters.is_empty() {
                slices.push(view(&self.parameters, layer.parameters.clone()));
            }
            if let Some(taps) = &layer.taps {
                slices.push(slice(taps));
            }
            slices.extend([output, slice(status)]);
            Arguments {
                slices,
                scalars: layer.scalars.clone(),
            }
            .launch(&layer.function, blocks(layer.output_elements), stream)?;
            input = output;
        }
        Ok(())
    }

    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![slice(output), slice(status)],
            scalars: vec![],
        }
    }
}

fn activation_code(activation: MlLlowfsActivation) -> u32 {
    match activation {
        MlLlowfsActivation::Identity => 0,
        MlLlowfsActivation::Tanh => 1,
        MlLlowfsActivation::Relu => 2,
    }
}

/// Device-resident inference for the legacy preset or a prepared SimpleChains model.
pub struct CudaMlLlowfs {
    replay: ResidentVector<Buffers>,
    plan: MlLlowfsPlan,
    metadata: Option<SampleMetadata>,
}

impl CudaMlLlowfs {
    /// Capture normalization and the prepared layer sequence on one CUDA stream.
    pub fn new(device: usize, plan: &MlLlowfsPlan) -> Result<Self, Error> {
        let model = plan.model();
        let [rows, columns] = model.image_size();
        let input_elements = rows * columns;
        let legacy = u32::from(model.is_legacy());
        let layers = model.prepared_layers();
        let mut tensor_lengths = [0; 2];
        for (i, layer) in layers.iter().enumerate() {
            byte_extent::<f32>(layer.output_elements)?;
            if i != layers.len() - 1 {
                tensor_lengths[i % 2] = tensor_lengths[i % 2].max(layer.output_elements);
            }
        }
        let replay = ResidentVector::prepare(
            device,
            input_elements,
            model.mode_count(),
            "validate_ml_llowfs_modes_f32",
            |stream, module| {
                let layers = layers
                    .iter()
                    .map(|layer| {
                        let (entry, taps, scalars) = match &layer.operation {
                            MlLlowfsOperation::Convolution {
                                input_rows,
                                output,
                                taps,
                                activation,
                            } => {
                                let indices: Vec<_> = taps
                                    .iter()
                                    .map(|&(input_offset, _)| input_offset as u32)
                                    .collect();
                                (
                                    "ml_llowfs_convolution_f32",
                                    Some(parameter_buffer(stream, &indices)?),
                                    vec![
                                        *input_rows as u32,
                                        output[0] as u32,
                                        output[1] as u32,
                                        output[2] as u32,
                                        activation_code(*activation),
                                        legacy,
                                    ],
                                )
                            }
                            MlLlowfsOperation::MaxPool {
                                input,
                                output,
                                window,
                            } => (
                                "ml_llowfs_max_pool_f32",
                                None,
                                vec![
                                    input[0] as u32,
                                    input[1] as u32,
                                    output[0] as u32,
                                    output[1] as u32,
                                    window[0] as u32,
                                    window[1] as u32,
                                    legacy,
                                ],
                            ),
                            MlLlowfsOperation::Dense(activation) => (
                                "ml_llowfs_dense_f32",
                                None,
                                vec![activation_code(*activation), legacy],
                            ),
                        };
                        Ok(Layer {
                            function: module.load_function(entry)?,
                            taps,
                            scalars,
                            parameters: layer.parameters.clone(),
                            output_elements: layer.output_elements,
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let parameters = if let Some(values) = plan.packed_parameters() {
                    parameter_buffer(stream, values)?
                } else {
                    DeviceBuffer::zeroed(stream, model.parameter_count())?
                };
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, input_elements)?,
                    statistics: DeviceBuffer::zeroed(stream, 1)?,
                    normalized: DeviceBuffer::zeroed(stream, input_elements)?,
                    tensors: [
                        DeviceBuffer::zeroed(stream, tensor_lengths[0])?,
                        DeviceBuffer::zeroed(stream, tensor_lengths[1])?,
                    ],
                    parameters,
                    statistics_kernel: module.load_function("ml_llowfs_statistics_f32")?,
                    normalize_kernel: module.load_function("ml_llowfs_normalize_f32")?,
                    layers,
                    detector: [rows as u32, columns as u32, legacy],
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: plan.clone(),
            metadata: None,
        })
    }

    /// The fixed model topology used by both preparation and parameter adoption.
    pub fn model(&self) -> &MlLlowfsModel {
        self.plan.model()
    }

    /// Writable primary-context device address of the row-major detector region.
    /// Finish external writes before replay, upload or destruction. After a driver
    /// error, establish quiescence before reusing an address from this graph.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete row-major detector region.
    pub fn upload_input(&mut self, pixels: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, pixels, MlLlowfsError::Extent.into())
    }

    /// Adopt a complete finite calibration in flat SimpleChains parameter order.
    pub fn replace_parameters(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_parameters(values)?;
        let packed = next
            .packed_parameters()
            .ok_or(MlLlowfsError::ParametersMissing)?;
        let update = write_parameter(&self.replay.prepared.buffers.parameters, packed);
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan = next;
        Ok(())
    }

    /// Normalize the admitted region, infer the modes and publish on success.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.process_with_metadata(None)
    }

    /// Publish the same metadata as the detector region on successful inference.
    pub fn process_with_metadata(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        use MlLlowfsError as E;
        self.replay.ensure_healthy()?;
        if self.plan.packed_parameters().is_none() {
            return Err(E::ParametersMissing.into());
        }
        let result = self.replay.process(|rank| match rank {
            1 => Some(E::NonFiniteInput.into()),
            2 => Some(E::InvalidFlux.into()),
            3 => Some(E::InvalidStandardDeviation.into()),
            4 => Some(E::NonFiniteOutput.into()),
            _ => None,
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the last successful inference when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only primary-context address of the last published inferred modes.
    /// Fetch after successful replay and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successful inference in configured mode order.
    pub fn download_output(&mut self, modes: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(modes, MlLlowfsError::Extent.into())
    }

    /// Retain the model and last publication. Inference carries no mathematical history.
    pub fn reset(&mut self) {}
}
