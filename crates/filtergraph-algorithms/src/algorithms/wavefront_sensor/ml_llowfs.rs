//! CPU inference using the SimpleChains parameter order and tensor layout.
use super::super::array_statistics::compensated_add;
use super::llowfs_model::{Layer, Operation};
use super::{MlLlowfsActivation, MlLlowfsModel};
use crate::AlgorithmPlan;
use alloc::{string::String, vec, vec::Vec};
use core::fmt;
use num_traits::Float;

/// Invalid model preparation, storage, input, or inference result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MlLlowfsError {
    /// The model identifier, layer sequence, or geometry is unsupported.
    Model,
    /// The model requires mode and parameter schemas compatible with Float32.
    Schemas,
    /// Parameter count or finite-value validation failed.
    Parameters,
    /// Caller storage has the wrong extent.
    Extent,
    /// Model parameters have not been adopted.
    ParametersMissing,
    /// An input pixel is nonfinite.
    NonFiniteInput,
    /// Total flux is nonpositive or nonfinite.
    InvalidFlux,
    /// Normalized sample deviation is nonpositive or nonfinite.
    InvalidStandardDeviation,
    /// At least one inferred mode is nonfinite.
    NonFiniteOutput,
}
impl fmt::Display for MlLlowfsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ML LLOWFS: {self:?}")
    }
}
impl core::error::Error for MlLlowfsError {}

/// Immutable finite model parameters; parameter adoption makes the model ready.
#[derive(Clone, Debug)]
pub struct MlLlowfsPlan {
    model: MlLlowfsModel,
    parameters: Option<Vec<f32>>,
}
/// Fixed inference scratch, without carried mathematical history.
#[derive(Clone, Debug)]
pub struct MlLlowfsWorkspace {
    input: Vec<f32>,
    left: Vec<f32>,
    right: Vec<f32>,
}
impl MlLlowfsWorkspace {
    /// Clear disposable inference scratch, retaining adopted parameters.
    pub fn reset(&mut self) {
        self.input.fill(0.0);
        self.left.fill(0.0);
        self.right.fill(0.0);
    }
}
impl MlLlowfsPlan {
    /// Construct the legacy preset without model parameters.
    pub fn new(model: &str) -> Result<Self, MlLlowfsError> {
        Ok(Self::from_model(MlLlowfsModel::preset(model)?))
    }
    /// Construct a plan from a validated topology without model parameters.
    pub fn from_model(model: MlLlowfsModel) -> Self {
        Self {
            model,
            parameters: None,
        }
    }

    /// Topology used by the prepared plan.
    pub const fn model(&self) -> &MlLlowfsModel {
        &self.model
    }

    #[doc(hidden)]
    pub fn packed_parameters(&self) -> Option<&[f32]> {
        self.parameters.as_deref()
    }
    /// Copy a complete finite parameter replacement in SimpleChains flat order.
    ///
    /// Consume each parameterized layer in model order. Convolution weights have
    /// axes `(kernel_row, kernel_column, input_channel, output_channel)`; dense
    /// weights have axes `(output, input)`. Both are column-major and followed
    /// by the layer's contiguous bias vector.
    pub fn with_parameters(&self, values: &[f32]) -> Result<Self, MlLlowfsError> {
        if values.len() != self.model.parameter_count() || values.iter().any(|v| !v.is_finite()) {
            return Err(MlLlowfsError::Parameters);
        }
        let mut parameters = values.to_vec();
        for layer in self.model.layers.iter() {
            if let Operation::Convolution {
                output, ref taps, ..
            } = layer.operation
            {
                let start = layer.parameters.start;
                let end = layer.parameters.end - output[2];
                for (packed, weights) in parameters[start..end]
                    .chunks_exact_mut(taps.len())
                    .zip(values[start..end].chunks_exact(taps.len()))
                {
                    for (coefficient, &(_, offset)) in packed.iter_mut().zip(taps.iter()) {
                        *coefficient = weights[offset];
                    }
                }
            }
        }
        Ok(Self {
            model: self.model.clone(),
            parameters: Some(parameters),
        })
    }
    /// Allocate inference tensors during preparation.
    pub fn workspace(&self) -> MlLlowfsWorkspace {
        MlLlowfsWorkspace {
            input: vec![0.0; self.model.input_elements],
            left: vec![0.0; self.model.tensor_elements[0]],
            right: vec![0.0; self.model.tensor_elements[1]],
        }
    }
}

impl MlLlowfsActivation {
    #[inline]
    fn apply(self, value: f32, legacy: bool) -> f32 {
        match self {
            Self::Identity => value,
            Self::Tanh => Float::tanh(value),
            Self::Relu if legacy => value.max(0.0),
            Self::Relu if value < 0.0 => 0.0,
            Self::Relu => value,
        }
    }
}

// Tensor and convolution-kernel axes follow Julia column-major order:
// (row,column,channel) and (kernel_row,kernel_column,input_channel,output_channel).
fn convolution(
    input: &[f32],
    output: &mut [f32],
    input_rows: usize,
    [out_rows, out_columns, out_channels]: [usize; 3],
    taps: &[(usize, usize)],
    activate: impl Fn(f32) -> f32,
    parameters: &[f32],
) {
    // Adjacent rows have independent accumulators. Without hardware FMA,
    // evaluate one row at a time in the same reduction order.
    const LANES: usize = if cfg!(all(feature = "blas", target_feature = "fma")) {
        16
    } else {
        1
    };
    let (weights, biases) = parameters.split_at(parameters.len() - out_channels);
    for ((plane, weights), &bias) in output
        .chunks_exact_mut(out_rows * out_columns)
        .zip(weights.chunks_exact(taps.len()))
        .zip(biases)
    {
        let activate = |sum| activate(sum + bias);
        for (col, output) in plane.chunks_exact_mut(out_rows).enumerate() {
            let (blocks, tail) = output.as_chunks_mut::<LANES>();
            let mut origin = col * input_rows;
            for output in blocks {
                convolution_rows::<LANES>(input, output, origin, weights, taps, activate);
                origin += LANES;
            }
            // Fixed-size tails keep the live accumulators in registers.
            match tail.len() {
                0 => {}
                1 => convolution_rows::<1>(input, tail, origin, weights, taps, activate),
                2 => convolution_rows::<2>(input, tail, origin, weights, taps, activate),
                3 => convolution_rows::<3>(input, tail, origin, weights, taps, activate),
                4 => convolution_rows::<4>(input, tail, origin, weights, taps, activate),
                5 => convolution_rows::<5>(input, tail, origin, weights, taps, activate),
                6 => convolution_rows::<6>(input, tail, origin, weights, taps, activate),
                7 => convolution_rows::<7>(input, tail, origin, weights, taps, activate),
                8 => convolution_rows::<8>(input, tail, origin, weights, taps, activate),
                9 => convolution_rows::<9>(input, tail, origin, weights, taps, activate),
                10 => convolution_rows::<10>(input, tail, origin, weights, taps, activate),
                11 => convolution_rows::<11>(input, tail, origin, weights, taps, activate),
                12 => convolution_rows::<12>(input, tail, origin, weights, taps, activate),
                13 => convolution_rows::<13>(input, tail, origin, weights, taps, activate),
                14 => convolution_rows::<14>(input, tail, origin, weights, taps, activate),
                15 => convolution_rows::<15>(input, tail, origin, weights, taps, activate),
                _ => unreachable!("tail is smaller than a row tile"),
            }
        }
    }
}

#[inline]
fn convolution_rows<const ROWS: usize>(
    input: &[f32],
    output: &mut [f32],
    origin: usize,
    weights: &[f32],
    taps: &[(usize, usize)],
    activate: impl Fn(f32) -> f32,
) {
    let mut sums = [0.0; ROWS];
    for (&(input_offset, _), &w) in taps.iter().zip(weights) {
        let start = origin + input_offset;
        for (sum, &x) in sums.iter_mut().zip(&input[start..start + ROWS]) {
            *sum = x.mul_add(w, *sum);
        }
    }
    for (value, sum) in output.iter_mut().zip(sums) {
        *value = activate(sum);
    }
}

fn max_pool(
    input: &[f32],
    output: &mut [f32],
    [rows, columns, _]: [usize; 3],
    [out_rows, out_columns, channels]: [usize; 3],
    [window_rows, window_columns]: [usize; 2],
    legacy: bool,
) {
    for ch in 0..channels {
        for col in 0..out_columns {
            for row in 0..out_rows {
                let start = row * window_rows + rows * (col * window_columns + columns * ch);
                let mut value = input[start];
                for col in 0..window_columns {
                    for row in 0..window_rows {
                        let pixel = input[start + row + rows * col];
                        // The structured topology follows SimpleChains' observed
                        // max selection on unordered operands.
                        value = if legacy {
                            value.max(pixel)
                        } else if value > pixel {
                            value
                        } else {
                            pixel
                        };
                    }
                }
                output[row + out_rows * (col + out_columns * ch)] = value;
            }
        }
    }
}

fn dense(
    input: &[f32],
    output: &mut [f32],
    parameters: &[f32],
    activate_value: impl Fn(f32) -> f32,
) {
    if !cfg!(all(feature = "blas", target_feature = "fma")) {
        return dense_scalar(input, output, parameters, activate_value);
    }

    let extent = output.len();
    let weights = input.len() * extent;
    let (coefficients, biases) = parameters.split_at(weights);
    // Keep independent outputs in registers across successive input weights.
    const LANES: usize = 32;
    let (blocks, tail) = output.as_chunks_mut::<LANES>();
    for (block, output) in blocks.iter_mut().enumerate() {
        let start = block * LANES;
        let sums = dense_sums::<LANES>(input, coefficients, extent, start);
        activate(
            output,
            &sums,
            &biases[start..start + LANES],
            &activate_value,
        );
    }
    let start = blocks.len() * LANES;
    let (blocks, tail) = tail.as_chunks_mut::<8>();
    for (block, output) in blocks.iter_mut().enumerate() {
        let start = start + block * 8;
        let sums = dense_sums::<8>(input, coefficients, extent, start);
        activate(output, &sums, &biases[start..start + 8], &activate_value);
    }
    for (neuron, value) in (extent - tail.len()..).zip(tail) {
        let sum = dense_sums::<1>(input, coefficients, extent, neuron)[0] + biases[neuron];
        *value = activate_value(sum);
    }
}

#[inline]
fn dense_sums<const LANES: usize>(
    input: &[f32],
    coefficients: &[f32],
    extent: usize,
    start: usize,
) -> [f32; LANES] {
    let mut sums = [0.0; LANES];
    for (&x, weights) in input.iter().zip(coefficients.chunks_exact(extent)) {
        for (sum, &w) in sums.iter_mut().zip(&weights[start..start + LANES]) {
            *sum = x.mul_add(w, *sum);
        }
    }
    sums
}

fn activate(output: &mut [f32], sums: &[f32], biases: &[f32], activate_value: impl Fn(f32) -> f32) {
    for ((value, &sum), &bias) in output.iter_mut().zip(sums).zip(biases) {
        *value = activate_value(sum + bias);
    }
}

fn dense_scalar(
    input: &[f32],
    output: &mut [f32],
    parameters: &[f32],
    activate_value: impl Fn(f32) -> f32,
) {
    let weights = input.len() * output.len();
    let extent = output.len();
    for (o, value) in output.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (i, &x) in input.iter().enumerate() {
            sum = x.mul_add(parameters[o + extent * i], sum);
        }
        sum += parameters[weights + o];
        *value = activate_value(sum);
    }
}

// Julia 1.13.2's Array{Float32,3} mapreduce on the qualified znver3 CPU
// initializes with the first two values, accumulates four eight-lane groups,
// then a four-lane epilogue and scalar tail. Preserve that observed order:
// cancellation can change the flux/deviation rejection category. See the
// recorded code-generation evidence.
fn model_sum(input: &[f32], map: impl Fn(f32) -> f32) -> f32 {
    debug_assert_eq!(input.len(), 400);
    let mut lanes = [[-0.0f32; 8]; 4];
    lanes[0][0] = map(input[0]) + map(input[1]);
    for block in input[2..386].as_chunks::<32>().0 {
        for group in 0..4 {
            for lane in 0..8 {
                lanes[group][lane] += map(block[group * 8 + lane]);
            }
        }
    }
    let mut combined = [0.0; 8];
    for lane in 0..8 {
        combined[lane] = ((lanes[1][lane] + lanes[0][lane]) + lanes[2][lane]) + lanes[3][lane];
    }
    let reduce4 = |v: [f32; 4]| (v[0] + v[2]) + (v[1] + v[3]);
    let mut epilogue = [
        reduce4(core::array::from_fn(|i| combined[i] + combined[i + 4])),
        -0.0,
        -0.0,
        -0.0,
    ];
    for block in input[386..398].as_chunks::<4>().0 {
        for lane in 0..4 {
            epilogue[lane] += map(block[lane]);
        }
    }
    (reduce4(epilogue) + map(input[398])) + map(input[399])
}
fn normalize_legacy(input: &mut [f32]) -> Result<(), MlLlowfsError> {
    let flux = model_sum(input, |value| value);
    if !flux.is_finite() || flux <= 0.0 {
        return Err(MlLlowfsError::InvalidFlux);
    }
    for value in &mut *input {
        *value /= flux;
    }
    let mean = model_sum(input, |value| value) / 400.0;
    for value in &mut *input {
        *value -= mean;
    }
    // The historical Julia Statistics.std uses a fresh mean of the centered image.
    let centered_mean = model_sum(input, |value| value) / 400.0;
    let variance = model_sum(input, |value| {
        let d = value - centered_mean;
        d * d
    }) / 399.0;
    divide_by_deviation(input, Float::sqrt(variance))
}

fn normalize(input: &mut [f32]) -> Result<(), MlLlowfsError> {
    let (total, correction) = input
        .iter()
        .fold((0.0, 0.0), |(total, correction), &value| {
            compensated_add(total, correction, f64::from(value))
        });
    let flux = (total + correction) as f32;
    if !flux.is_finite() || flux <= 0.0 {
        return Err(MlLlowfsError::InvalidFlux);
    }
    let (total, correction) = input
        .iter_mut()
        .fold((0.0, 0.0), |(total, correction), value| {
            *value /= flux;
            compensated_add(total, correction, f64::from(*value))
        });
    let mean = (total + correction) / input.len() as f64;
    let mut squares = 0.0;
    for value in &mut *input {
        let delta = f64::from(*value) - mean;
        squares = Float::mul_add(delta, delta, squares);
        *value = delta as f32;
    }
    let deviation = Float::sqrt(squares / (input.len() - 1) as f64) as f32;
    divide_by_deviation(input, deviation)
}

fn divide_by_deviation(input: &mut [f32], deviation: f32) -> Result<(), MlLlowfsError> {
    if !deviation.is_finite() || deviation <= 0.0 {
        return Err(MlLlowfsError::InvalidStandardDeviation);
    }
    for value in input {
        *value /= deviation;
    }
    Ok(())
}

impl Layer {
    fn process(&self, input: &[f32], output: &mut [f32], parameters: &[f32], legacy: bool) {
        let output = &mut output[..self.output_elements];
        match self.operation {
            Operation::Convolution {
                input_rows,
                output: output_shape,
                ref taps,
                activation,
            } => convolution(
                input,
                output,
                input_rows,
                output_shape,
                taps,
                |value| activation.apply(value, legacy),
                &parameters[self.parameters.clone()],
            ),
            Operation::MaxPool {
                input: input_shape,
                output: output_shape,
                window,
            } => {
                max_pool(input, output, input_shape, output_shape, window, legacy);
            }
            Operation::Dense(activation) => {
                dense(
                    input,
                    output,
                    &parameters[self.parameters.clone()],
                    |value| activation.apply(value, legacy),
                );
            }
        }
    }
}

impl AlgorithmPlan for MlLlowfsPlan {
    /// One detector region in native row-major storage.
    type Input<'a> = &'a [f32];
    /// Coefficients in the configured LLOWFS mode order.
    type Output<'a> = &'a mut [f32];
    type Workspace = MlLlowfsWorkspace;
    type Error = MlLlowfsError;
    fn process<'input, 'output>(
        &self,
        output: Self::Output<'output>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'input>,
    ) -> Result<(), Self::Error> {
        let model = &self.model;
        if input.len() != model.input_elements
            || output.len() != model.mode_count()
            || workspace.input.len() != model.input_elements
            || [workspace.left.len(), workspace.right.len()] != model.tensor_elements
        {
            return Err(MlLlowfsError::Extent);
        }
        let parameters = self
            .parameters
            .as_deref()
            .ok_or(MlLlowfsError::ParametersMissing)?;
        let [rows, columns] = model.image_size();
        for row in 0..rows {
            for col in 0..columns {
                let value = input[row * columns + col];
                if !value.is_finite() {
                    return Err(MlLlowfsError::NonFiniteInput);
                }
                workspace.input[row + rows * col] = value;
            }
        }
        if model.legacy {
            normalize_legacy(&mut workspace.input)?;
        } else {
            normalize(&mut workspace.input)?;
        }

        // Prepared layers omit Flatten, which leaves the column-major tensor in place.
        let mut layers = model.layers.iter();
        let first = layers.next().expect("a parameterized model has a layer");
        let mut previous = &mut workspace.left;
        let mut next = &mut workspace.right;
        first.process(&workspace.input, previous, parameters, model.legacy);
        let mut elements = first.output_elements;
        for layer in layers {
            layer.process(&previous[..elements], next, parameters, model.legacy);
            elements = layer.output_elements;
            core::mem::swap(&mut previous, &mut next);
        }
        let inferred = &previous[..elements];
        if inferred.iter().any(|v| !v.is_finite()) {
            return Err(MlLlowfsError::NonFiniteOutput);
        }
        output.copy_from_slice(inferred);
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// CPU inference for the configured LLOWFS model.
    pub MlLlowfsF32 {
        label = "ml-llowfs-f32";
        configuration MlLlowfsF32Configuration {
            model: MlLlowfsModel = GraphRebuild;
            modes_schema: Option<String> = GraphRebuild, default = None;
            parameters_schema: Option<String> = GraphRebuild, default = None;
        }
        plan = MlLlowfsPlan;
        properties = none;
        dimensions |plan, _workspace| {
            regions = 1;
            rows = plan.model.image_size()[0];
            columns = plan.model.image_size()[1];
            mode_count = plan.model.mode_count();
            parameter_count = plan.model.parameter_count();
        }
        inputs {
            region_pixels: f32 [regions, rows, columns] = "region-pixels",
                schema = crate::schemas::REGION_PIXELS_V1,
                optional_sample_metadata = ["chopped_image_kind", "trigger_state",
                    "acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs { modes: f32 [mode_count] = "modes", schema = configuration.modes_schema.as_deref().unwrap_or(crate::schemas::LLOWFS_MODES_V1), metadata_from = "region-pixels"; }
        parameters { model_parameters: f32 [parameter_count] = "model-parameters", schema = configuration.parameters_schema.as_deref().unwrap_or(crate::schemas::ML_LLOWFS_PARAMETERS_V1), replace |plan, values| { plan.with_parameters(values) }; }
        parameter_error = MlLlowfsError;
        prepare |configuration| {
            if !configuration.model.legacy
                && (configuration.modes_schema.is_none() || configuration.parameters_schema.is_none())
            {
                return Err(MlLlowfsError::Schemas);
            }
            let schemas = [
                configuration.modes_schema.as_deref().unwrap_or(crate::schemas::LLOWFS_MODES_V1),
                configuration.parameters_schema.as_deref().unwrap_or(crate::schemas::ML_LLOWFS_PARAMETERS_V1),
            ];
            if !schemas.into_iter().all(crate::schemas::admits_f32_binding) {
                return Err(MlLlowfsError::Schemas);
            }
            let plan = MlLlowfsPlan::from_model(configuration.model);
            let workspace = plan.workspace();
            Ok((plan, workspace))
        }
        prepare_error = MlLlowfsError;
        process |plan, workspace| { plan.process(modes, workspace, region_pixels) }
        process_error = MlLlowfsError;
        sample_rejection |error| {
            matches!(
                error,
                MlLlowfsError::NonFiniteInput
                    | MlLlowfsError::InvalidFlux
                    | MlLlowfsError::InvalidStandardDeviation
            )
        }
        reset |_plan, workspace| { workspace.reset(); }
    }
}

#[cfg(all(test, feature = "blas", target_feature = "fma"))]
mod tests {
    use super::MlLlowfsActivation::{Identity, Relu, Tanh};
    use super::{MlLlowfsActivation, MlLlowfsPlan, dense, dense_scalar};
    use alloc::vec;

    fn convolution_scalar(
        input: &[f32],
        output: &mut [f32],
        [rows, columns, channels]: [usize; 3],
        [out_rows, out_columns, out_channels]: [usize; 3],
        [kernel_rows, kernel_columns]: [usize; 2],
        activation: MlLlowfsActivation,
        parameters: &[f32],
    ) {
        let weights = parameters.len() - out_channels;
        for o in 0..out_channels {
            for col in 0..out_columns {
                for row in 0..out_rows {
                    let mut sum = 0.0;
                    for kr in 0..kernel_rows {
                        for kc in 0..kernel_columns {
                            for i in 0..channels {
                                let x = input[row + kr + rows * (col + kc + columns * i)];
                                let w = parameters
                                    [kr + kernel_rows * (kc + kernel_columns * (i + channels * o))];
                                sum = x.mul_add(w, sum);
                            }
                        }
                    }
                    output[row + out_rows * (col + out_columns * o)] =
                        activation.apply(sum + parameters[weights + o], true);
                }
            }
        }
    }

    #[test]
    fn layer_outputs_match_scalar_fma_order() {
        let convolution_input: [_; 17 * 17 * 10] =
            core::array::from_fn(|i| (i % 113) as f32 / 29.0 - 2.1);
        let convolution_parameters: [_; 4 * 4 * 10 * 10 + 10] =
            core::array::from_fn(|i| (i % 41) as f32 / 23.0 - 0.89);
        let mut output = [0.0; 14 * 14 * 10];
        let mut reference = output;
        let model = super::MlLlowfsModel::new(
            [20, 20],
            &[
                crate::MlLlowfsLayer::Convolution {
                    window: [4, 4],
                    channels: 10,
                    activation: Tanh,
                },
                crate::MlLlowfsLayer::Convolution {
                    window: [4, 4],
                    channels: 10,
                    activation: Tanh,
                },
                crate::MlLlowfsLayer::Flatten,
            ],
        )
        .unwrap();
        let mut parameters = vec![0.0; model.parameter_count()];
        parameters[model.layers[1].parameters.clone()].copy_from_slice(&convolution_parameters);
        let plan = MlLlowfsPlan::from_model(model)
            .with_parameters(&parameters)
            .unwrap();
        plan.model.layers[1].process(
            &convolution_input,
            &mut output,
            plan.parameters.as_deref().unwrap(),
            true,
        );
        convolution_scalar(
            &convolution_input,
            &mut reference,
            [17, 17, 10],
            [14, 14, 10],
            [4, 4],
            Tanh,
            &convolution_parameters,
        );
        assert_eq!(output.map(f32::to_bits), reference.map(f32::to_bits));

        // Exercise a full tile, a full vector in the tail, and scalar neurons.
        let mut input = [0.1, 0.2, 0.3, 0.4];
        let mut parameters: [_; 43 * 5] = core::array::from_fn(|i| (i % 29) as f32 / 11.0 - 1.2);
        for activation in [Relu, Identity, Tanh] {
            let mut output = [0.0; 43];
            let mut reference = output;
            dense(&input, &mut output, &parameters, |value| {
                activation.apply(value, true)
            });
            dense_scalar(&input, &mut reference, &parameters, |value| {
                activation.apply(value, true)
            });
            assert_eq!(output.map(f32::to_bits), reference.map(f32::to_bits));
        }

        input = [2.0, 2.0, 0.0, -0.0];
        for neuron in [0, 32, 42] {
            parameters[neuron] = f32::MAX;
            parameters[43 + neuron] = -f32::MAX;
        }
        let mut output = [0.0; 43];
        let mut reference = output;
        dense(&input, &mut output, &parameters, |value| value);
        dense_scalar(&input, &mut reference, &parameters, |value| value);
        assert_eq!(output.map(f32::to_bits), reference.map(f32::to_bits));
        assert!(
            [0, 32, 42]
                .into_iter()
                .all(|neuron| output[neuron] == f32::INFINITY)
        );
    }
}
