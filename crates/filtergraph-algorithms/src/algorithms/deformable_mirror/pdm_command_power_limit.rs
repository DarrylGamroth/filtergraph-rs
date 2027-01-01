//! Shape-preserving physical-DM actuator-value power projection.

use core::{any::TypeId, fmt};

use num_traits::Float;

use super::rounded_limits::{power_gain, power_product, widen};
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
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // Native narrowing matches the bit-level subnormal path only with
            // gradual underflow and round-to-nearest on this execution thread.
            #[cfg(feature = "blas")]
            let native = filtergraph_blas::sgemv_default_float_mode();
            #[cfg(not(feature = "blas"))]
            let native = false;
            // With non-default exception masks, reject invalid values before
            // doing any arithmetic that could trap.
            if !native && !crate::algorithms::all_finite(input) {
                return Err(PdmCommandPowerLimitError::NonFiniteInput);
            }
            // Every finite Float32 square is less than 2^256.
            // Even usize::MAX finite squares cannot overflow Float64. Reject
            // a nonfinite sum before the zero-bound shortcut or any store.
            let total = if native {
                sum_power(input, |v| f64::from(v.to_f32().expect("Float32 input")))
            } else {
                sum_power(input, |v| widen(v.to_f32().expect("Float32 input")))
            };
            if !total.is_finite() {
                return Err(PdmCommandPowerLimitError::NonFiniteInput);
            }
            let gain = power_gain(
                input.len(),
                |i| input[i].to_f32().expect("Float32 input"),
                self.max_command_power
                    .to_f32()
                    .expect("Float32 power bound"),
                <f64 as Float>::sqrt,
                |gain| {
                    if gain == 1.0 {
                        return total;
                    }
                    if native {
                        sum_power(input, |value| {
                            let x = f64::from(value.to_f32().expect("Float32 input"));
                            f64::from((x * gain) as f32)
                        })
                    } else {
                        sum_power(input, |value| {
                            widen(power_product(value.to_f32().expect("Float32 input"), gain))
                        })
                    }
                },
            );
            if gain == 1.0 {
                output.copy_from_slice(input);
                return Ok(());
            }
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
        if !crate::algorithms::all_finite(input) {
            return Err(PdmCommandPowerLimitError::NonFiniteInput);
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

// Four independent vectors on AVX-512. Keep the tree fixed on other targets.
// A widened Float32 square is exact in Float64, so FMA changes no rounding.
const POWER_LANES: usize = 32;

#[inline]
fn sum_power<T>(input: &[T], project: impl Fn(&T) -> f64) -> f64 {
    let mut sums = [0.0; POWER_LANES];
    let mut groups = input.chunks_exact(POWER_LANES);
    for group in groups.by_ref() {
        for (partial, value) in sums.iter_mut().zip(group) {
            let x = project(value);
            *partial = if cfg!(all(
                feature = "blas",
                any(target_feature = "fma", target_arch = "aarch64")
            )) {
                x.mul_add(x, *partial)
            } else {
                *partial + x * x
            };
        }
    }
    // Merge halves in a fixed tree rather than chaining 32 dependent adds.
    let mut width = POWER_LANES / 2;
    while width != 0 {
        for lane in 0..width {
            sums[lane] += sums[lane + width];
        }
        width /= 2;
    }
    groups.remainder().iter().fold(sums[0], |a, v| {
        let x = project(v);
        a + x * x
    })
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
    use super::super::rounded_limits::square;
    use super::*;

    #[test]
    fn fixed_lanes_preserve_small_terms_in_the_gain_estimate() {
        // Actuator-order addition loses small terms following the leading one.
        // The parallel estimate rounds the last command one step lower,
        // across the boundary between normal and subnormal values.
        let mut input = [1.0_f32 / 134_217_728.0; 128];
        input[0] = 1.0;
        input[127] = 2.0 * f32::MIN_POSITIVE;
        let mut output = [0.0; 128];
        PdmCommandPowerLimitPlan::new(input.len(), 0.25)
            .unwrap()
            .process(&mut output, &mut NoWorkspace, &input)
            .unwrap();
        assert_eq!(output[127].to_bits(), f32::MIN_POSITIVE.to_bits() - 1);

        // Every eighth input shared one accumulator in the earlier tree.
        // Separating these terms retains their contribution to the estimate.
        for stride in [8, 16] {
            input[1..127].fill(0.0);
            for i in (stride..127).step_by(stride) {
                input[i] = 1.0 / 134_217_728.0;
            }
            PdmCommandPowerLimitPlan::new(input.len(), 0.25)
                .unwrap()
                .process(&mut output, &mut NoWorkspace, &input)
                .unwrap();
            assert_eq!(output[127].to_bits(), f32::MIN_POSITIVE.to_bits() - 1);
        }

        // The same rounding decision can affect a normal actuator too.
        let mut input = [1.0_f32 / 134_217_728.0; 2304];
        input[..4].copy_from_slice(&[0.49999997, 0.005, 0.86601096, 0.00020044793]);
        let mut output = [0.0; 2304];
        PdmCommandPowerLimitPlan::new(input.len(), 0.5625)
            .unwrap()
            .process(&mut output, &mut NoWorkspace, &input)
            .unwrap();
        assert_eq!(output[0].to_bits(), 0x3ebf_fffe);
    }

    #[test]
    fn power_validation_rejects_invalid_lanes_before_writing() {
        for bound in [0.0_f32, 1.0, f32::MAX] {
            let plan = PdmCommandPowerLimitPlan::new(65, bound).unwrap();
            for index in [0, 31, 32, 63, 64] {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut input = [0.0; 65];
                    let mut output = [7.0; 65];
                    input[index] = bad;
                    assert_eq!(
                        plan.process(&mut output, &mut NoWorkspace, &input),
                        Err(PdmCommandPowerLimitError::NonFiniteInput)
                    );
                    assert_eq!(output, [7.0; 65]);
                    input[index] = -0.0;
                    plan.process(&mut output, &mut NoWorkspace, &input).unwrap();
                    assert_eq!(output.map(f32::to_bits), input.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn gain_product_rounds_to_float64_before_storage() {
        // The exact product is 2^-71 above a Float32 midpoint. Float64
        // rounds to that midpoint, then Float32 ties to the even value.
        let input = [0x3f80_0001, 0x39b5_04f3, 0x3402_5aca, 0x2b80_0000].map(f32::from_bits);
        let bound = f32::from_bits(0x3e80_0002);
        let mut output = [0.0; 4];
        PdmCommandPowerLimitPlan::new(input.len(), bound)
            .unwrap()
            .process(&mut output, &mut NoWorkspace, &input)
            .unwrap();
        assert_eq!(output[0], 0.5);
        // An unnecessary gain correction would lower the fourth value.
        assert_eq!(output[3].to_bits(), 0x2aff_ffff);
    }

    #[test]
    fn exact_power_decides_whether_to_limit_across_lane_boundaries() {
        // Even Float64 cannot distinguish 1 + 2^-298 from 1. The exact
        // comparison must notice a single nonzero actuator in any tail.
        for size in [7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257] {
            let plan = PdmCommandPowerLimitPlan::new(size, 1.0_f32).unwrap();
            let mut input = [-0.0_f32; 257];
            let mut output = [0.0_f32; 257];
            input[0] = 1.0;
            plan.process(&mut output[..size], &mut NoWorkspace, &input[..size])
                .unwrap();
            assert_eq!(output[0], 1.0);
            assert_eq!(output[1].to_bits(), (-0.0_f32).to_bits());
            input[size - 1] = f32::from_bits(1);
            plan.process(&mut output[..size], &mut NoWorkspace, &input[..size])
                .unwrap();
            assert_eq!(output[0].to_bits(), 1.0_f32.to_bits() - 1);
            assert_eq!(output[size - 1].to_bits(), 1);
        }
    }

    #[test]
    fn rounded_power_matches_serial_feasibility_for_the_same_seed() {
        let mut commands = [0.0_f32; 257];
        for (index, value) in commands.iter_mut().enumerate() {
            *value = match index % 7 {
                0 => f32::from_bits(1),
                1 => -f32::MIN_POSITIVE,
                2 => -0.75,
                _ => ((index * 19) % 29) as f32 / 32.0,
            };
        }
        for size in [
            1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257,
        ] {
            let input = &commands[..size];
            for limit in [0.0, f32::MIN_POSITIVE, 0.01, 0.125, 1.0, 512.0] {
                // Hold the initial estimate fixed to isolate the serial
                // feasibility checks from the parallel candidate sums.
                let seed = sum_power(input, |v| widen(*v));
                let expected = power_gain(
                    size,
                    |i| input[i],
                    limit,
                    <f64 as Float>::sqrt,
                    |gain| {
                        if gain == 1.0 {
                            seed
                        } else {
                            input.iter().map(|&v| square(v, gain)).sum()
                        }
                    },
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
