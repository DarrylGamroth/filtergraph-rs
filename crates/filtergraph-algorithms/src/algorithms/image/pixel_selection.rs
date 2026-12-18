//! Prepared arbitrary detector-pixel selection.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::ops::Range;
use once_cell::race::OnceBox;

use crate::{
    AlgorithmPlan, InputProgress, OutputProgress, ProcessError, ProgressResult, ProgressWorkspace,
};

/// Invalid prepared pixel-selection geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelSelectionPlanError {
    /// Logical detector image has a zero dimension.
    EmptyImage,

    /// The mask does not contain one entry for every logical image pixel.
    MaskExtent {
        /// Required row-major mask extent.
        expected: usize,
        /// Supplied mask extent.
        actual: usize,
    },

    /// The mask selects no pixels.
    NoSelectedPixels,

    /// Physical row stride cannot contain the logical image width.
    RowStrideTooSmall {
        /// Logical image width.
        columns: usize,
        /// Supplied physical row stride.
        stride: usize,
    },

    /// Prepared detector geometry cannot be represented by `usize`.
    LayoutOverflow,
}

impl fmt::Display for PixelSelectionPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyImage => formatter.write_str("image dimensions must be positive"),
            Self::MaskExtent { expected, actual } => write!(
                formatter,
                "pixel-selection mask extent {actual} does not match {expected}"
            ),
            Self::NoSelectedPixels => {
                formatter.write_str("pixel-selection mask must select pixels")
            }
            Self::RowStrideTooSmall { columns, stride } => write!(
                formatter,
                "row stride {stride} is smaller than logical image width {columns}"
            ),
            Self::LayoutOverflow => formatter.write_str("detector layout overflows usize"),
        }
    }
}

impl core::error::Error for PixelSelectionPlanError {}

/// Invalid shape-preserving pixel-selection mask replacement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelSelectionParameterError {
    /// The replacement mask is not a valid selection for the detector shape.
    Plan(PixelSelectionPlanError),
    /// Changing the selected-pixel count requires rebuilding the graph.
    SelectedPixelCount {
        /// Selected-pixel count fixed by the active output format.
        expected: usize,
        /// Selected-pixel count produced by the replacement mask.
        actual: usize,
    },
}

impl From<PixelSelectionPlanError> for PixelSelectionParameterError {
    fn from(error: PixelSelectionPlanError) -> Self {
        Self::Plan(error)
    }
}

impl fmt::Display for PixelSelectionParameterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(error) => error.fmt(formatter),
            Self::SelectedPixelCount { expected, actual } => write!(
                formatter,
                "replacement mask selects {actual} pixels but the graph format requires {expected}"
            ),
        }
    }
}

impl core::error::Error for PixelSelectionParameterError {}

fn image_index(
    first_pixel: usize,
    row_stride: usize,
    row: usize,
    column: usize,
) -> Result<usize, PixelSelectionPlanError> {
    row.checked_mul(row_stride)
        .and_then(|offset| offset.checked_add(column))
        .and_then(|offset| first_pixel.checked_add(offset))
        .ok_or(PixelSelectionPlanError::LayoutOverflow)
}

#[derive(Debug)]
enum PixelPacking {
    Rectangle {
        first: usize,
        width: usize,
        // Only callers explicitly requesting a slice need an index table.
        indices: OnceBox<Vec<usize>>,
    },
    Indexed {
        indices: Box<[usize]>,
        runs: Box<[Range<usize>]>,
    },
}

impl PixelPacking {
    fn prepare(
        mask: &[bool],
        columns: usize,
        stride: usize,
        offset: usize,
    ) -> Result<(Self, usize), PixelSelectionPlanError> {
        let first = mask
            .iter()
            .position(|&v| v)
            .ok_or(PixelSelectionPlanError::NoSelectedPixels)?;
        let last = mask.iter().rposition(|&v| v).unwrap();
        let count = mask.iter().filter(|&&v| v).count();
        let height = last / columns - first / columns + 1;
        let left = first % columns;
        let right = last % columns + 1;
        // The endpoints bound a candidate window. Prove every row is full
        // and the count rules out extra pixels outside those columns.
        if right > left {
            let width = right - left;
            if width * height == count
                && mask[first..=last]
                    .chunks(columns)
                    .all(|row| row[..width].iter().all(|&v| v))
            {
                let first = image_index(offset, stride, first / columns, left)?;
                // Collapse adjacent complete rows to one copy.
                let width = if width == stride { count } else { width };
                return Ok((
                    Self::Rectangle {
                        first,
                        width,
                        indices: OnceBox::new(),
                    },
                    count,
                ));
            }
        }

        let mut indices = Vec::with_capacity(count);
        for (i, &selected) in mask.iter().enumerate() {
            if selected {
                indices.push(image_index(offset, stride, i / columns, i % columns)?);
            }
        }
        let runs = || indices.chunk_by(|previous, next| previous + 1 == *next);
        // In the Float32 sweep, copies broke even around four pixels per
        // run. Keep a margin for mixed runs and other storage layouts.
        const MIN_AVERAGE_RUN_LENGTH: usize = 16;
        let runs = if count / runs().count() >= MIN_AVERAGE_RUN_LENGTH {
            runs().map(|run| run[0]..run[0] + run.len()).collect()
        } else {
            Box::default()
        };
        Ok((
            Self::Indexed {
                indices: indices.into_boxed_slice(),
                runs,
            },
            count,
        ))
    }
}

/// Prepared selection of an arbitrary row-major detector-pixel mask.
///
/// `image_size` uses `(rows, columns)` order and Rust's zero-based indexing.
/// The mask contains one entry per logical image pixel in row-major order.
/// Rectangles use implicit row geometry. Other masks use strictly increasing
/// physical input indices accounting for `first_pixel` and row padding.
/// This order is the output coordinate contract and must match the prepared
/// reconstructor's pixel order.
///
/// The plan copies selected values without interpreting saturation,
/// non-finite values, or pixel validity. Those policies belong to the image
/// operation that produces the selected input image.
///
/// For progressive execution, one semantic input unit is one selected pixel
/// in this canonical output order. Every completed range therefore makes the
/// corresponding output prefix immutable.
#[derive(Clone, Debug)]
pub struct PixelSelectionPlan<T> {
    mask: Arc<[bool]>,
    selected_count: usize,
    packing: Arc<PixelPacking>,
    image_size: (usize, usize),
    row_stride: usize,
    first_pixel: usize,
    image_extent: usize,
    pixel: PhantomData<fn(T)>,
}

impl<T> PixelSelectionPlan<T> {
    /// Prepares selection from a compact row-major detector image.
    pub fn new(
        image_size: (usize, usize),
        mask: impl Into<Arc<[bool]>>,
    ) -> Result<Self, PixelSelectionPlanError> {
        Self::with_layout(image_size, mask, image_size.1, 0)
    }

    /// Prepares selection with explicit physical detector layout.
    pub fn with_layout(
        image_size: (usize, usize),
        mask: impl Into<Arc<[bool]>>,
        row_stride: usize,
        first_pixel: usize,
    ) -> Result<Self, PixelSelectionPlanError> {
        let (image_rows, image_columns) = image_size;
        if image_rows == 0 || image_columns == 0 {
            return Err(PixelSelectionPlanError::EmptyImage);
        }
        let logical_extent = image_rows
            .checked_mul(image_columns)
            .ok_or(PixelSelectionPlanError::LayoutOverflow)?;
        let mask = mask.into();
        if mask.len() != logical_extent {
            return Err(PixelSelectionPlanError::MaskExtent {
                expected: logical_extent,
                actual: mask.len(),
            });
        }
        if row_stride < image_columns {
            return Err(PixelSelectionPlanError::RowStrideTooSmall {
                columns: image_columns,
                stride: row_stride,
            });
        }

        let image_extent = image_index(first_pixel, row_stride, image_rows - 1, image_columns - 1)?
            .checked_add(1)
            .ok_or(PixelSelectionPlanError::LayoutOverflow)?;

        let (packing, selected_count) =
            PixelPacking::prepare(&mask, image_columns, row_stride, first_pixel)?;
        Ok(Self {
            mask,
            selected_count,
            packing: Arc::new(packing),
            image_size,
            row_stride,
            first_pixel,
            image_extent,
            pixel: PhantomData,
        })
    }

    /// Returns the logical row-major selection mask.
    pub fn mask(&self) -> &[bool] {
        &self.mask
    }

    /// Returns shared ownership of the logical row-major selection mask.
    pub fn shared_mask(&self) -> Arc<[bool]> {
        Arc::clone(&self.mask)
    }

    /// Returns selected physical input indices in canonical output order.
    ///
    /// For rectangles, the first request allocates a shared slice. Request
    /// it during preparation or use [`Self::iter_indices`] for allocation-free traversal.
    pub fn selected_indices(&self) -> &[usize] {
        match &*self.packing {
            PixelPacking::Rectangle { indices, .. } => {
                indices.get_or_init(|| Box::new(self.iter_indices().collect()))
            }
            PixelPacking::Indexed { indices, .. } => indices,
        }
    }

    /// Contiguous slices of a proven rectangle in detector order.
    pub(crate) fn selected_rows<'a>(
        &self,
        image: &'a [T],
    ) -> Option<impl Iterator<Item = &'a [T]> + 'a> {
        let PixelPacking::Rectangle { first, width, .. } = &*self.packing else {
            return None;
        };
        let (first, width, stride) = (*first, *width, self.row_stride);
        Some((0..self.len() / width).map(move |i| {
            let start = first + i * stride;
            &image[start..start + width]
        }))
    }

    /// Visits physical input indices in output order without materializing a table.
    pub fn iter_indices(&self) -> impl Iterator<Item = usize> + '_ {
        let (first, width, rows, explicit) = match &*self.packing {
            PixelPacking::Rectangle { first, width, .. } => {
                (*first, *width, self.len() / width, &[][..])
            }
            PixelPacking::Indexed { indices, .. } => (0, 0, 0, indices.as_ref()),
        };
        (0..rows)
            .flat_map(move |row| {
                let start = first + row * self.row_stride;
                start..start + width
            })
            .chain(explicit.iter().copied())
    }

    /// Returns logical detector size in `(rows, columns)` order.
    pub const fn image_size(&self) -> (usize, usize) {
        self.image_size
    }

    /// Returns physical detector-row stride in elements.
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Returns the zero-based input index of logical detector pixel `(0, 0)`.
    pub const fn first_pixel(&self) -> usize {
        self.first_pixel
    }

    /// Returns the minimum caller-owned input-storage extent.
    pub const fn image_extent(&self) -> usize {
        self.image_extent
    }

    /// Returns the selected output-pixel extent.
    pub const fn len(&self) -> usize {
        self.selected_count
    }

    /// Returns `false`; valid selection contains at least one pixel.
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Creates idle progressive sequence state.
    pub const fn workspace(&self) -> ProgressWorkspace {
        ProgressWorkspace::new()
    }

    fn validate(&self, output_len: usize, input_len: usize) -> Result<(), ProcessError> {
        if input_len < self.image_extent {
            return Err(ProcessError::InputExtent {
                expected: self.image_extent,
                actual: input_len,
            });
        }
        if output_len != self.len() {
            return Err(ProcessError::OutputExtent {
                expected: self.len(),
                actual: output_len,
            });
        }
        Ok(())
    }

    fn select(&self, output: &mut [T], image: &[T], workrange: Range<usize>)
    where
        T: Copy,
    {
        let mut remaining = &mut output[workrange.clone()];
        match &*self.packing {
            PixelPacking::Rectangle { first, width, .. } => {
                // A progressive prefix can begin or end inside a row.
                let mut column = workrange.start % width;
                for row in workrange.start / width..workrange.end.div_ceil(*width) {
                    let start = first + row * self.row_stride + column;
                    let n = remaining.len().min(width - column);
                    let (dest, tail) = remaining.split_at_mut(n);
                    dest.copy_from_slice(&image[start..start + n]);
                    remaining = tail;
                    column = 0;
                }
            }
            PixelPacking::Indexed { runs, .. }
                if !runs.is_empty() && remaining.len() == self.len() =>
            {
                for source in runs {
                    let (dest, tail) = remaining.split_at_mut(source.len());
                    dest.copy_from_slice(&image[source.clone()]);
                    remaining = tail;
                }
            }
            PixelPacking::Indexed { indices, .. } => {
                for (value, &i) in remaining.iter_mut().zip(&indices[workrange]) {
                    *value = image[i];
                }
            }
        }
    }
}

impl<T> AlgorithmPlan for PixelSelectionPlan<T>
where
    T: Copy + 'static,
{
    type Input<'a> = &'a [T];
    type Output<'a> = &'a mut [T];
    type Workspace = ProgressWorkspace;
    type Error = ProcessError;

    fn process<'input, 'output>(
        &self,
        output: Self::Output<'output>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'input>,
    ) -> Result<(), Self::Error> {
        workspace.ensure_idle()?;
        self.validate(output.len(), input.len())?;
        self.select(output, input, 0..self.len());
        Ok(())
    }
}

impl<T> InputProgress for PixelSelectionPlan<T>
where
    T: Copy + 'static,
{
    fn start(&self, workspace: &mut Self::Workspace) -> Result<(), Self::Error> {
        workspace.start()
    }

    fn process_range<'input, 'output>(
        &self,
        output: Self::Output<'output>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'input>,
        workrange: Range<usize>,
    ) -> Result<ProgressResult, Self::Error> {
        workspace.validate_range(&workrange, self.len())?;
        self.validate(output.len(), input.len())?;

        let immutable_count = workrange.end;
        self.select(output, input, workrange);
        workspace.advance(immutable_count);
        Ok(ProgressResult::new(immutable_count))
    }

    fn finish<'output>(
        &self,
        _output: Self::Output<'output>,
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        workspace.finish(self.len())
    }

    fn abort(&self, workspace: &mut Self::Workspace) -> Result<(), Self::Error> {
        workspace.abort()
    }
}

impl<T> OutputProgress for PixelSelectionPlan<T> where T: Copy + 'static {}

crate::filtergraph_algorithm! {
    /// Float32 packed-image pixel-selection.
    ///
    /// See [`PixelSelectionF32Configuration`] for preparation and coordinate conventions.
    pub PixelSelectionF32 {
        label = "pixel-selection-f32";
        /// Prepare [`PixelSelectionF32`]. Align the mask with the complete image. The
        /// selected pixel order also determines the coordinate order for downstream
        /// centroiding.
        configuration PixelSelectionF32Configuration {
            /// Dimensions of a complete input image in pixels.
            image_size: (usize, usize) = GraphRebuild;
            /// Pixels selected in input order.
            mask: Vec<bool> = GraphRebuild;
            /// Scientific schema identifier for input.
            input_schema: String = GraphRebuild;
            /// Scientific schema identifier for output.
            output_schema: String = GraphRebuild;
        }
        plan = PixelSelectionPlan<f32>;
        workspace = ProgressWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            image_rows = plan.image_size().0;
            image_columns = plan.image_size().1;
            selected_pixel_count = plan.len();
        }
        inputs {
            image: f32 [image_rows, image_columns] = "image",
                schema = configuration.input_schema.as_str(),
                optional_sample_metadata = ["chopped_image_kind", "trigger_state", "acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs {
            selected_pixels: f32 [selected_pixel_count] = "selected-pixels",
                schema = configuration.output_schema.as_str(),
                metadata_from = "image";
        }
        parameters {
            mask: bool [image_rows, image_columns] = "mask",
                schema = crate::schemas::PIXEL_SELECTION_MASK_V1,
                replace |plan, values| {
                    let replacement = PixelSelectionPlan::new(
                        plan.image_size(),
                        Arc::<[bool]>::from(values),
                    )?;
                    if replacement.len() != plan.len() {
                        return Err(PixelSelectionParameterError::SelectedPixelCount {
                            expected: plan.len(),
                            actual: replacement.len(),
                        });
                    }
                    Ok(replacement)
                };
        }
        parameter_error = PixelSelectionParameterError;
        prepare |configuration| {
            let plan = PixelSelectionPlan::new(
                configuration.image_size,
                configuration.mask,
            )?;
            let workspace = plan.workspace();
            Ok((plan, workspace))
        }
        prepare_error = PixelSelectionPlanError;
        process |plan, workspace| {
            plan.process(selected_pixels, workspace, image)
        }
        process_error = ProcessError;
        reset |plan, workspace| {
            *workspace = plan.workspace();
        }
    }
}
