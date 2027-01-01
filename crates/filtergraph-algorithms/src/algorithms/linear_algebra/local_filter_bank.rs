//! Local matrix products over explicitly ordered gathers.
use crate::{AlgorithmPlan, GemvError, PreparedGemvError as Prepare};
use alloc::{string::String, sync::Arc, vec, vec::Vec};
use num_traits::Float;

#[derive(Clone, Debug)]
struct Layout {
    inputs: usize,
    outputs: usize,
    terms: usize,
    widths: Vec<usize>,
    ranks: Vec<usize>,
    indices: Vec<usize>,
}

impl Layout {
    fn new(
        inputs: usize,
        widths: Vec<usize>,
        ranks: Vec<usize>,
        indices: Vec<usize>,
    ) -> Result<Self, Prepare> {
        if inputs == 0 || widths.is_empty() || widths.contains(&0) || ranks.contains(&0) {
            return Err(Prepare::EmptyDimension);
        }
        if widths.len() != ranks.len() || indices.iter().any(|&i| i >= inputs) {
            return Err(Prepare::MatrixExtent);
        }
        let (mut gathers, mut outputs, mut terms) = (0usize, 0usize, 0usize);
        for (&w, &r) in widths.iter().zip(&ranks) {
            gathers = gathers.checked_add(w).ok_or(Prepare::ExtentOverflow)?;
            outputs = outputs.checked_add(r).ok_or(Prepare::ExtentOverflow)?;
            terms = terms
                .checked_add(w.checked_mul(r).ok_or(Prepare::ExtentOverflow)?)
                .ok_or(Prepare::ExtentOverflow)?;
        }
        if gathers != indices.len() {
            return Err(Prepare::MatrixExtent);
        }
        if terms > isize::MAX as usize / size_of::<f32>() {
            return Err(Prepare::ExtentOverflow);
        }
        Ok(Self {
            inputs,
            outputs,
            terms,
            widths,
            ranks,
            indices,
        })
    }
}

/// Ordered local matrix products. A gather may repeat or overlap other gathers.
/// Each block's rank × width matrix uses column-major output-unit/input-unit
/// coefficients. Outputs concatenate the blocks without padding.
#[derive(Clone, Debug)]
pub struct LocalFilterBankPlan<T> {
    layout: Arc<Layout>,
    coefficients: Arc<[T]>,
}

/// Staging owned by one execution. Failure publishes no partial vector.
#[derive(Clone, Debug)]
pub struct LocalFilterBankWorkspace<T> {
    candidate: Vec<T>,
}

impl<T: Float> LocalFilterBankPlan<T> {
    /// Each width consumes the next group of zero-based input indices.
    pub fn new(
        input_count: usize,
        widths: Vec<usize>,
        ranks: Vec<usize>,
        indices: Vec<usize>,
        coefficients: &[T],
    ) -> Result<Self, Prepare> {
        let layout = Layout::new(input_count, widths, ranks, indices)?;
        Self::bind(Arc::new(layout), coefficients)
    }

    fn bind(layout: Arc<Layout>, coefficients: &[T]) -> Result<Self, Prepare> {
        if coefficients.len() != layout.terms {
            return Err(Prepare::MatrixExtent);
        }
        if !coefficients.iter().all(|x| x.is_finite()) {
            return Err(Prepare::NonFiniteMatrix);
        }
        Ok(Self {
            layout,
            coefficients: Arc::from(coefficients),
        })
    }

    /// Retain the index geometry while replacing the complete calibration.
    pub fn with_coefficients(&self, values: &[T]) -> Result<Self, Prepare> {
        Self::bind(self.layout.clone(), values)
    }

    /// Total number of emitted coordinates.
    pub fn output_count(&self) -> usize {
        self.layout.outputs
    }

    /// Allocate candidate output storage once at preparation.
    pub fn workspace(&self) -> LocalFilterBankWorkspace<T> {
        LocalFilterBankWorkspace {
            candidate: vec![T::zero(); self.layout.outputs],
        }
    }
}

// Fixed independent accumulators let LLVM lower the column update to
// packed FMA on supported targets without changing a row's reduction order.
// Keep the constant-width reduction separate from the runtime-width loop.
#[inline(never)]
fn lanes<T: Float, const N: usize>(weights: &[[T; N]], indices: &[usize], input: &[T]) -> [T; N] {
    let mut sums = [T::zero(); N];
    for (column, &index) in weights.iter().zip(indices) {
        let x = input[index];
        sums = core::array::from_fn(|lane| column[lane].mul_add(x, sums[lane]));
    }
    sums
}

impl<T: Float> AlgorithmPlan for LocalFilterBankPlan<T> {
    type Input<'a>
        = &'a [T]
    where
        T: 'a;
    type Output<'a>
        = &'a mut [T]
    where
        T: 'a;
    type Workspace = LocalFilterBankWorkspace<T>;
    type Error = GemvError;

    fn process<'i, 'o>(
        &self,
        output: Self::Output<'o>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'i>,
    ) -> Result<(), Self::Error> {
        let layout = &self.layout;
        let y = &mut workspace.candidate;
        if input.len() != layout.inputs {
            return Err(GemvError::InputExtent);
        }
        if output.len() != layout.outputs || y.len() != layout.outputs {
            return Err(GemvError::OutputExtent);
        }
        if !crate::algorithms::all_finite(input) {
            return Err(GemvError::NonFiniteInput);
        }
        y.fill(T::zero());
        let mut gathers = &layout.indices[..];
        let mut coefficients = &self.coefficients[..];
        let mut remaining = &mut y[..];
        for (&width, &rank) in layout.widths.iter().zip(&layout.ranks) {
            let (block, tail) = remaining.split_at_mut(rank);
            remaining = tail;
            let (indices, next) = gathers.split_at(width);
            gathers = next;
            let (weights, next) = coefficients.split_at(width * rank);
            coefficients = next;
            match rank {
                1 => block.copy_from_slice(&lanes(weights.as_chunks::<1>().0, indices, input)),
                8 => block.copy_from_slice(&lanes(weights.as_chunks::<8>().0, indices, input)),
                4 => block.copy_from_slice(&lanes(weights.as_chunks::<4>().0, indices, input)),
                _ => {
                    for (column, &index) in weights.chunks_exact(rank).zip(indices) {
                        let x = input[index];
                        for (sum, &weight) in block.iter_mut().zip(column) {
                            *sum = weight.mul_add(x, *sum);
                        }
                    }
                }
            }
        }
        if !crate::algorithms::all_finite(y) {
            return Err(GemvError::NonFiniteOutput);
        }
        output.copy_from_slice(y);
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Apply calibrated local matrices in gather order with Float32 fused multiply-add.
    /// Reject a nonfinite input or result without publishing. See [`LocalFilterBankPlan`].
    pub LocalFilterBankF32 {
        label = "local-filter-bank-f32";
        /// Concatenate gathers and column-major rank × width blocks. Replace all coefficients together.
        configuration LocalFilterBankF32Configuration {
            /// Total length of the incoming vector.
            input_count: usize = GraphRebuild;
            /// Positive gather lengths in block order.
            widths: Vec<usize> = GraphRebuild;
            /// Positive output lengths in block order.
            ranks: Vec<usize> = GraphRebuild;
            /// Concatenated zero-based input indices, possibly repeated.
            indices: Vec<usize> = GraphRebuild;
            /// Input coordinates and units.
            input_schema: String = GraphRebuild;
            /// Output coordinates and units.
            output_schema: String = GraphRebuild;
            /// Coefficient layout and units.
            coefficient_schema: String = GraphRebuild;
            /// Starting coefficients. Omit for the zero map.
            initial_coefficients: Option<Vec<f32>> = Construction;
        }
        plan = LocalFilterBankPlan<f32>;
        workspace = LocalFilterBankWorkspace<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            columns = plan.layout.inputs;
            rows = plan.output_count();
            words = plan.layout.terms;
        }
        inputs {
            ordered_input: f32 [columns] = "ordered-input", schema = configuration.input_schema.as_str();
        }
        outputs {
            output: f32 [rows] = "output", schema = configuration.output_schema.as_str(), metadata_from = "ordered-input";
        }
        parameters {
            coefficients: f32 [words] = "coefficients", schema = configuration.coefficient_schema.as_str(),
                replace |plan, values| { plan.with_coefficients(values) };
        }
        parameter_error = Prepare;
        prepare |configuration| {
            let layout = Layout::new(configuration.input_count, configuration.widths, configuration.ranks, configuration.indices)?;
            let data = configuration.initial_coefficients.unwrap_or_else(|| vec![0.0;layout.terms]);
            let plan = LocalFilterBankPlan::bind(Arc::new(layout), &data)?;
            let workspace = plan.workspace();
            Ok((plan,workspace))
        }
        prepare_error = Prepare;
        process |plan, workspace| { plan.process(output, workspace, ordered_input) }
        process_error = GemvError;
        sample_rejection |error| { matches!(error, GemvError::NonFiniteInput) }
    }
}
