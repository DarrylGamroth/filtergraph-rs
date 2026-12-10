use super::MlLlowfsError;
use alloc::{boxed::Box, string::String, sync::Arc, vec::Vec};
use core::ops::Range;
use serde::{Deserialize, Deserializer, de::Error as _};

/// Number of parameters in `legacy-simplechains-llowfs-v1`.
pub const ML_LLOWFS_PARAMETER_COUNT: usize = 240_584;
/// Name of the compatibility preset for existing Rust graphs.
pub const ML_LLOWFS_MODEL: &str = "legacy-simplechains-llowfs-v1";

/// Supported activations for SimpleChains convolution and dense layers.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum MlLlowfsActivation {
    /// Return the input unchanged.
    Identity,
    /// Apply the hyperbolic tangent.
    Tanh,
    /// Apply the rectified linear unit.
    Relu,
}

/// Supported SimpleChains layers in inference order.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum MlLlowfsLayer {
    /// Valid, unit-stride two-dimensional convolution with biases.
    Convolution {
        /// Kernel rows and columns.
        window: [usize; 2],
        /// Number of output channels.
        channels: usize,
        /// Activation after bias addition.
        activation: MlLlowfsActivation,
    },
    /// Max pooling with stride equal to the window and no padding.
    MaxPool {
        /// Window rows and columns.
        window: [usize; 2],
    },
    /// Flatten all three image axes in SimpleChains column-major order.
    #[serde(deserialize_with = "deserialize_flatten")]
    Flatten,
    /// Dense layer with biases.
    Dense {
        /// Number of outputs.
        outputs: usize,
        /// Activation after bias addition.
        activation: MlLlowfsActivation,
    },
}

fn deserialize_flatten<'de, D: Deserializer<'de>>(deserializer: D) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Fields {}
    Fields::deserialize(deserializer).map(|_| ())
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[doc(hidden)]
pub enum Operation {
    Convolution {
        input_rows: usize,
        output: [usize; 3],
        taps: Box<[(usize, usize)]>,
        activation: MlLlowfsActivation,
    },
    MaxPool {
        input: [usize; 3],
        output: [usize; 3],
        window: [usize; 2],
    },
    Dense(MlLlowfsActivation),
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[doc(hidden)]
pub struct Layer {
    pub operation: Operation,
    pub output_elements: usize,
    pub parameters: Range<usize>,
}

/// Validated SimpleChains model topology without parameter values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MlLlowfsModel {
    image_size: [usize; 2],
    mode_count: usize,
    parameter_count: usize,
    pub(super) legacy: bool,
    pub(super) input_elements: usize,
    pub(super) tensor_elements: [usize; 2],
    pub(super) layers: Arc<[Layer]>,
}

#[derive(Clone, Copy)]
enum Shape {
    Image([usize; 3]),
    Vector(usize),
}

const MAX_FLOATS: usize = isize::MAX as usize / size_of::<f32>();
const MAX_PORT_FLOATS: usize = if u32::MAX as usize / size_of::<f32>() < MAX_FLOATS {
    u32::MAX as usize / size_of::<f32>()
} else {
    MAX_FLOATS
};

fn checked_elements(shape: [usize; 3]) -> Result<usize, MlLlowfsError> {
    shape
        .into_iter()
        .try_fold(1_usize, usize::checked_mul)
        .filter(|&n| n <= MAX_FLOATS)
        .ok_or(MlLlowfsError::Extent)
}

fn valid_window([rows, columns]: [usize; 2], input: [usize; 3]) -> bool {
    rows > 0 && columns > 0 && rows <= input[0] && columns <= input[1]
}

fn convolution_taps(
    [rows, columns, channels]: [usize; 3],
    [kernel_rows, kernel_columns]: [usize; 2],
    count: usize,
) -> Box<[(usize, usize)]> {
    let mut taps = Vec::with_capacity(count);
    for kr in 0..kernel_rows {
        for kc in 0..kernel_columns {
            for channel in 0..channels {
                let input = kr + rows * (kc + columns * channel);
                let weight = kr + kernel_rows * (kc + kernel_columns * channel);
                taps.push((input, weight));
            }
        }
    }
    taps.into_boxed_slice()
}

impl MlLlowfsModel {
    /// Validate the fixed detector shape, ordered layers, and Float32 storage extents.
    /// The input port is one row-major detector region with shape `(1, rows, columns)`.
    pub fn new(image_size: [usize; 2], layers: &[MlLlowfsLayer]) -> Result<Self, MlLlowfsError> {
        let [rows, columns] = image_size;
        let image = [rows, columns, 1];
        let input_elements = checked_elements(image)?;
        if input_elements < 2 {
            return Err(MlLlowfsError::Model);
        }
        if input_elements > MAX_PORT_FLOATS {
            return Err(MlLlowfsError::Extent);
        }
        let mut shape = Shape::Image(image);
        let mut parameter_count = 0_usize;
        let mut tensor_elements = [0_usize; 2];
        let mut prepared = Vec::with_capacity(layers.len());
        for &layer in layers {
            let (operation, output_shape, parameter_elements) = match (layer, shape) {
                (
                    MlLlowfsLayer::Convolution {
                        window,
                        channels,
                        activation,
                    },
                    Shape::Image(input),
                ) if channels > 0 && valid_window(window, input) => {
                    let [rows, columns] = window;
                    let output = [input[0] - rows + 1, input[1] - columns + 1, channels];
                    let taps = checked_elements([rows, columns, input[2]])?;
                    let parameters = taps
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(channels))
                        .filter(|&n| n <= MAX_PORT_FLOATS - parameter_count)
                        .ok_or(MlLlowfsError::Extent)?;
                    if taps > isize::MAX as usize / size_of::<(usize, usize)>() {
                        return Err(MlLlowfsError::Extent);
                    }
                    (
                        Operation::Convolution {
                            input_rows: input[0],
                            output,
                            taps: convolution_taps(input, window, taps),
                            activation,
                        },
                        Shape::Image(output),
                        parameters,
                    )
                }
                (MlLlowfsLayer::MaxPool { window }, Shape::Image(input))
                    if valid_window(window, input) =>
                {
                    let output = [input[0] / window[0], input[1] / window[1], input[2]];
                    (
                        Operation::MaxPool {
                            input,
                            output,
                            window,
                        },
                        Shape::Image(output),
                        0,
                    )
                }
                (MlLlowfsLayer::Flatten, Shape::Image(input)) => {
                    shape = Shape::Vector(checked_elements(input)?);
                    continue;
                }
                (
                    MlLlowfsLayer::Dense {
                        outputs,
                        activation,
                    },
                    Shape::Vector(input),
                ) if outputs > 0 => {
                    let parameters = input
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(outputs))
                        .ok_or(MlLlowfsError::Extent)?;
                    (
                        Operation::Dense(activation),
                        Shape::Vector(outputs),
                        parameters,
                    )
                }
                _ => return Err(MlLlowfsError::Model),
            };
            let output_elements = match output_shape {
                Shape::Image(output) => checked_elements(output)?,
                Shape::Vector(outputs) => outputs,
            };
            let parameter_end = parameter_count
                .checked_add(parameter_elements)
                .filter(|&n| n <= MAX_PORT_FLOATS)
                .ok_or(MlLlowfsError::Extent)?;
            let buffer = &mut tensor_elements[prepared.len() % 2];
            *buffer = (*buffer).max(output_elements);
            prepared.push(Layer {
                operation,
                output_elements,
                parameters: parameter_count..parameter_end,
            });
            parameter_count = parameter_end;
            shape = output_shape;
        }
        let Shape::Vector(mode_count) = shape else {
            return Err(MlLlowfsError::Model);
        };
        if parameter_count == 0 {
            return Err(MlLlowfsError::Model);
        }
        input_elements
            .checked_add(tensor_elements[0])
            .and_then(|n| n.checked_add(tensor_elements[1]))
            .filter(|&n| n <= MAX_FLOATS)
            .ok_or(MlLlowfsError::Extent)?;
        Ok(Self {
            image_size,
            mode_count,
            parameter_count,
            legacy: false,
            input_elements,
            tensor_elements,
            layers: prepared.into(),
        })
    }

    /// Detector rows and columns.
    pub const fn image_size(&self) -> [usize; 2] {
        self.image_size
    }

    /// Number of inferred modes.
    pub const fn mode_count(&self) -> usize {
        self.mode_count
    }

    /// Size of the flat SimpleChains parameter vector.
    pub const fn parameter_count(&self) -> usize {
        self.parameter_count
    }

    #[doc(hidden)]
    pub fn prepared_layers(&self) -> &[Layer] {
        &self.layers
    }

    #[doc(hidden)]
    pub const fn is_legacy(&self) -> bool {
        self.legacy
    }

    pub(super) fn preset(name: &str) -> Result<Self, MlLlowfsError> {
        if name != ML_LLOWFS_MODEL {
            return Err(MlLlowfsError::Model);
        }
        use MlLlowfsActivation::{Identity, Relu, Tanh};
        use MlLlowfsLayer::{Convolution, Dense, Flatten, MaxPool};
        let mut model = Self::new(
            [20, 20],
            &[
                Convolution {
                    window: [4, 4],
                    channels: 10,
                    activation: Tanh,
                },
                Convolution {
                    window: [4, 4],
                    channels: 10,
                    activation: Tanh,
                },
                MaxPool { window: [2, 2] },
                Convolution {
                    window: [2, 2],
                    channels: 20,
                    activation: Tanh,
                },
                Convolution {
                    window: [2, 2],
                    channels: 20,
                    activation: Tanh,
                },
                Flatten,
                Dense {
                    outputs: 300,
                    activation: Relu,
                },
                Dense {
                    outputs: 200,
                    activation: Relu,
                },
                Dense {
                    outputs: 100,
                    activation: Relu,
                },
                Dense {
                    outputs: 50,
                    activation: Relu,
                },
                Dense {
                    outputs: 14,
                    activation: Identity,
                },
            ],
        )?;
        debug_assert_eq!(model.parameter_count, ML_LLOWFS_PARAMETER_COUNT);
        model.legacy = true;
        Ok(model)
    }
}

impl<'de> Deserialize<'de> for MlLlowfsModel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged, deny_unknown_fields)]
        enum Model {
            Preset(String),
            Topology {
                image_size: [usize; 2],
                layers: Vec<MlLlowfsLayer>,
            },
        }
        match Model::deserialize(deserializer)? {
            Model::Preset(name) => Self::preset(&name),
            Model::Topology { image_size, layers } => Self::new(image_size, &layers),
        }
        .map_err(D::Error::custom)
    }
}
