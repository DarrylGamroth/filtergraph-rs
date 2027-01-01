//! Shape-preserving physical-DM actuator-value power projection.

use core::{any::TypeId, fmt};

use num_traits::Float;

use super::rounded_limits::{power_gain, power_product, square};
use crate::{AlgorithmPlan, NoWorkspace};

/// Invalid prepared PDM command-power configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdmCommandPowerLimitPlanError {
    /// At least one physical actuator is required.
    Empty,
    /// The maximum command power is non-finite or negative.
    InvalidMaximum,
}

impl fmt::Display for PdmCommandPowerLimitPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("PDM command-power extent must be nonempty"),
            Self::InvalidMaximum => {
                formatter.write_str("maximum PDM command power must be finite and nonnegative")
            }
        }
    }
}

impl core::error::Error for PdmCommandPowerLimitPlanError {}

/// Invalid PDM command-power input or output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdmCommandPowerLimitError {
    /// The input vector has the wrong PDM extent.
    InputExtent,
    /// The output vector has the wrong PDM extent.
    OutputExtent,
    /// The input vector contains a non-finite value.
    NonFiniteInput,
}

impl fmt::Display for PdmCommandPowerLimitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputExtent => formatter.write_str("PDM command-power input extent is invalid"),
            Self::OutputExtent => formatter.write_str("PDM command-power output extent is invalid"),
            Self::NonFiniteInput => formatter.write_str("PDM command-power input must be finite"),
        }
    }
}

impl core::error::Error for PdmCommandPowerLimitError {}

/// Prepared projection onto a total PDM command-power ball.
///
/// Command power is `sum(command[i] * command[i])`. A command outside the
/// prepared bound is multiplied by one common gain, preserving its direction
/// in physical-actuator coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PdmCommandPowerLimitPlan<T> {
    pdm_size: usize,
    max_command_power: T,
    max_norm: T,
}

impl<T> PdmCommandPowerLimitPlan<T>
where
    T: Float,
{
    /// Prepares a nonnegative sum-of-squares command-power bound.
    pub fn new(
        pdm_size: usize,
        max_command_power: T,
    ) -> Result<Self, PdmCommandPowerLimitPlanError> {
        if pdm_size == 0 {
            return Err(PdmCommandPowerLimitPlanError::Empty);
        }
        if !max_command_power.is_finite() || max_command_power < T::zero() {
            return Err(PdmCommandPowerLimitPlanError::InvalidMaximum);
        }
        Ok(Self {
            pdm_size,
            max_command_power,
            max_norm: max_command_power.sqrt(),
        })
    }

    /// Returns the physical-actuator extent.
    pub fn len(&self) -> usize {
        self.pdm_size
    }

    /// Returns whether the physical-actuator extent is zero.
    pub fn is_empty(&self) -> bool {
        self.pdm_size == 0
    }

    /// Returns the prepared sum-of-squares command-power bound.
    pub fn max_command_power(&self) -> T {
        self.max_command_power
    }
}

impl<T> AlgorithmPlan for PdmCommandPowerLimitPlan<T>
where
    T: Float + 'static,
{
    type Input<'a>
        = &'a [T]
    where
        Self: 'a;
    type Output<'a>
        = &'a mut [T]
    where
        Self: 'a;
    type Workspace = NoWorkspace;
    type Error = PdmCommandPowerLimitError;

    fn process<'input, 'output>(
        &self,
        output: Self::Output<'output>,
        _: &mut Self::Workspace,
        input: Self::Input<'input>,
    ) -> Result<(), Self::Error> {
        if input.len() != self.pdm_size {
            return Err(PdmCommandPowerLimitError::InputExtent);
        }
        if output.len() != self.pdm_size {
            return Err(PdmCommandPowerLimitError::OutputExtent);
        }
        if !crate::algorithms::all_finite(input) {
            return Err(PdmCommandPowerLimitError::NonFiniteInput);
        }
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // Native narrowing matches the bit-level subnormal path only with
            // gradual underflow and round-to-nearest on this execution thread.
            #[cfg(feature = "blas")]
            let native = filtergraph_blas::sgemv_default_float_mode();
            #[cfg(not(feature = "blas"))]
            let native = false;
            let gain = power_gain(
                input.len(),
                |i| input[i].to_f32().expect("Float32 input"),
                self.max_command_power
                    .to_f32()
                    .expect("Float32 power bound"),
                <f64 as Float>::sqrt,
                |gain| {
                    if native {
                        // Keep the initial gain estimate in actuator order. Subsequent
                        // sums only classify feasibility under the existing error bound.
                        if gain != 1.0 {
                            let term = |value: &T| {
                                let x = f64::from(value.to_f32().expect("Float32 input"));
                                let rounded = f64::from((x * gain) as f32);
                                rounded * rounded
                            };
                            let mut sums = [0.0; 8];
                            let mut groups = input.chunks_exact(8);
                            for group in groups.by_ref() {
                                for (partial, value) in sums.iter_mut().zip(group) {
                                    *partial += term(value);
                                }
                            }
                            return groups
                                .remainder()
                                .iter()
                                .fold(sums.iter().sum(), |total, value| total + term(value));
                        }
                        return input.iter().fold(0.0, |total, value| {
                            let x = f64::from(value.to_f32().expect("Float32 input"));
                            total + x * x
                        });
                    }
                    input.iter().fold(0.0, |total, value| {
                        total + square(value.to_f32().expect("Float32 input"), gain)
                    })
                },
            );
            for (destination, source) in output.iter_mut().zip(input) {
                let value = source.to_f32().expect("Float32 input");
                let rounded = if native {
                    (f64::from(value) * gain) as f32
                } else {
                    power_product(value, gain)
                };
                *destination = T::from(rounded).expect("Float32 output");
            }
            return Ok(());
        }
        let (scale, sum_squares) = scaled_l2_components(input);
        let gain = if scale == T::zero() {
            T::one()
        } else if self.max_norm == T::zero() {
            T::zero()
        } else {
            let normalized_norm = sum_squares.sqrt();
            if scale <= self.max_norm / normalized_norm {
                T::one()
            } else {
                (self.max_norm / scale) / normalized_norm
            }
        };
        for (destination, source) in output.iter_mut().zip(input) {
            *destination = *source * gain;
        }
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Float32 PDM command-power projection.
    ///
    /// See [`PdmCommandPowerLimitF32Configuration`] for preparation and coordinate
    /// conventions.
    pub PdmCommandPowerLimitF32 {
        label = "pdm-command-power-limit-f32";
        /// Prepare [`PdmCommandPowerLimitF32`]. Bound the sum of squared actuator commands in
        /// squared command units. The projected vector still requires downstream command
        /// conditioning.
        configuration PdmCommandPowerLimitF32Configuration {
            /// Number of actuators.
            actuator_count: usize = GraphRebuild;
            /// Upper bound on the sum of squared actuator commands.
            max_command_power: f32 = Construction;
        }
        plan = PdmCommandPowerLimitPlan<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            actuator_count = plan.len();
        }
        inputs {
            requested: f32 [actuator_count] = "requested",
                schema = crate::schemas::REQUESTED_PDM_COMMAND_V1;
        }
        outputs {
            power_limited: f32 [actuator_count] = "power-limited",
                schema = crate::schemas::REQUESTED_PDM_COMMAND_V1,
                metadata_from = "requested";
        }
        prepare |configuration| {
            Ok((
                PdmCommandPowerLimitPlan::new(
                    configuration.actuator_count,
                    configuration.max_command_power,
                )?,
                NoWorkspace,
            ))
        }
        prepare_error = PdmCommandPowerLimitPlanError;
        process |plan, workspace| {
            plan.process(power_limited, workspace, requested)
        }
        process_error = PdmCommandPowerLimitError;
    }
}

fn scaled_l2_components<T>(values: &[T]) -> (T, T)
where
    T: Float,
{
    let mut scale = T::zero();
    let mut sum_squares = T::one();
    for value in values {
        let magnitude = value.abs();
        if magnitude == T::zero() {
            continue;
        }
        if scale < magnitude {
            let ratio = scale / magnitude;
            sum_squares = T::one() + sum_squares * ratio * ratio;
            scale = magnitude;
        } else {
            let ratio = magnitude / scale;
            sum_squares = sum_squares + ratio * ratio;
        }
    }
    (scale, sum_squares)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_order_at_the_smallest_normal_command() {
        // The small terms round away after the leading 1 in actuator order.
        // Reassociating them changes the gain after the first correction
        // and rounds the last actuator just below the normal range.
        let mut input = [1.0_f32 / 134_217_728.0; 128];
        input[0] = 1.0;
        input[127] = 2.0 * f32::MIN_POSITIVE;
        let mut output = [0.0; 128];
        PdmCommandPowerLimitPlan::new(input.len(), 0.25)
            .unwrap()
            .process(&mut output, &mut NoWorkspace, &input)
            .unwrap();
        assert_eq!(output[127].to_bits(), f32::MIN_POSITIVE.to_bits());
    }

    #[test]
    fn rounded_power_matches_serial_feasibility_checks() {
        let mut commands = [0.0_f32; 257];
        for (index, value) in commands.iter_mut().enumerate() {
            *value = match index % 7 {
                0 => f32::from_bits(1),
                1 => -f32::MIN_POSITIVE,
                2 => -0.75,
                _ => ((index * 19) % 29) as f32 / 32.0,
            };
        }
        for size in [1, 7, 8, 9, 15, 16, 17, 255, 256, 257] {
            let input = &commands[..size];
            for limit in [0.0, f32::MIN_POSITIVE, 0.01, 0.125, 1.0, 512.0] {
                let expected = power_gain(
                    size,
                    |i| input[i],
                    limit,
                    <f64 as Float>::sqrt,
                    |gain| input.iter().map(|&v| square(v, gain)).sum(),
                );
                let mut output = [0.0; 257];
                PdmCommandPowerLimitPlan::new(size, limit)
                    .unwrap()
                    .process(&mut output[..size], &mut NoWorkspace, input)
                    .unwrap();
                for (&x, &y) in input.iter().zip(&output) {
                    assert_eq!(y.to_bits(), power_product(x, expected).to_bits());
                }
            }
        }
    }
}
