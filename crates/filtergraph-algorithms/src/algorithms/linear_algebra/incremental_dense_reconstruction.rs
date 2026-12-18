//! Sensor-independent dense reconstruction from indexed measurement blocks.

use alloc::{boxed::Box, string::String, vec, vec::Vec};
use core::{fmt, ops::Range};

use crate::composites::row_block::{RowBlockDropReason, RowBlockInfo, RowBlockResult};
use crate::{
    AlgorithmProcessResult, MatrixElement, PreparedGemv, PreparedGemvError, SampleMetadata,
};

/// Invalid preparation or shape-preserving reconstructor replacement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncrementalDenseReconstructionPreparationError {
    /// The canonical reconstruction matrix is invalid.
    Reconstructor(PreparedGemvError),
    /// Measurement capacity and block count must both be positive.
    EmptyBlockDimension,
    /// Measurement column indices must fit the declared UInt32 representation.
    ColumnIndexRange,
    /// Prepared extent arithmetic overflowed.
    ExtentOverflow,
}
impl fmt::Display for IncrementalDenseReconstructionPreparationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reconstructor(error) => error.fmt(f),
            Self::EmptyBlockDimension => {
                f.write_str("measurement capacity and block count must be positive")
            }
            Self::ColumnIndexRange => f.write_str("measurement column indices must fit UInt32"),
            Self::ExtentOverflow => f.write_str("incremental reconstruction extent overflow"),
        }
    }
}
impl core::error::Error for IncrementalDenseReconstructionPreparationError {}
impl From<PreparedGemvError> for IncrementalDenseReconstructionPreparationError {
    fn from(error: PreparedGemvError) -> Self {
        Self::Reconstructor(error)
    }
}

/// Invalid caller storage, measurement coverage, or numerical result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncrementalDenseReconstructionError {
    /// One input or output has an incompatible extent.
    StorageExtent,
    /// The count exceeds the prepared block capacity.
    CountOutOfRange,
    /// One zero-based reconstructor column is outside the matrix.
    ColumnOutOfRange,
    /// A measurement column contributed more than once to this sample.
    DuplicateColumn,
    /// One consumed measurement is not finite.
    NonFiniteInput,
    /// Incremental accumulation produced a non-finite value.
    NonFiniteOutput,
    /// The terminal block did not cover every measurement column.
    IncompleteSample,
    /// A helper selected an invalid batch or output partition.
    PartitionRange,
}
impl fmt::Display for IncrementalDenseReconstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::StorageExtent => "incremental reconstruction storage extent is invalid",
            Self::CountOutOfRange => "measurement count exceeds block capacity",
            Self::ColumnOutOfRange => "measurement column is outside the reconstructor",
            Self::DuplicateColumn => "measurement column contributes more than once",
            Self::NonFiniteInput => "measurement must be finite",
            Self::NonFiniteOutput => "incremental reconstruction produced a non-finite value",
            Self::IncompleteSample => "terminal sample does not cover every measurement column",
            Self::PartitionRange => "incremental reconstruction partition is invalid",
        })
    }
}
impl core::error::Error for IncrementalDenseReconstructionError {}

/// Failure from scientific processing or its synchronous deployment executor.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncrementalDenseReconstructionExecutionError<E> {
    /// Scientific validation or numerical processing failed.
    Algorithm(IncrementalDenseReconstructionError),
    /// The deployment-owned reconstruction executor failed.
    Executor(E),
}

/// Failure at the portable declaration boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncrementalDenseReconstructionProcessError {
    /// Indexed blocks require transport-neutral sample identity.
    MissingSampleMetadata,
    /// The sample-piece offset does not fit the current target.
    OffsetOverflow,
    /// Scientific validation or numerical processing failed.
    Algorithm(IncrementalDenseReconstructionError),
}
impl fmt::Display for IncrementalDenseReconstructionProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSampleMetadata => f.write_str("measurement sample metadata is required"),
            Self::OffsetOverflow => {
                f.write_str("measurement sample-piece offset does not fit usize")
            }
            Self::Algorithm(error) => error.fmt(f),
        }
    }
}
impl core::error::Error for IncrementalDenseReconstructionProcessError {}
impl From<IncrementalDenseReconstructionError> for IncrementalDenseReconstructionProcessError {
    fn from(error: IncrementalDenseReconstructionError) -> Self {
        Self::Algorithm(error)
    }
}

/// Metadata for one indexed block. Row offsets remain native-width.
#[derive(Clone, Copy, Debug)]
pub struct IndexedBlock {
    metadata: SampleMetadata,
    offset: u64,
}

impl From<SampleMetadata> for IndexedBlock {
    fn from(metadata: SampleMetadata) -> Self {
        Self {
            metadata,
            offset: u64::from(metadata.offset()),
        }
    }
}

impl From<RowBlockInfo> for IndexedBlock {
    fn from(info: RowBlockInfo) -> Self {
        Self {
            metadata: info.sample,
            offset: info.first_row as u64,
        }
    }
}

mod coefficients;
pub use coefficients::IndexedCoefficients;
use coefficients::{DenseColumns, StoredColumns};

/// Immutable indexed reconstruction with contiguous coefficients per input column.
/// `IncrementalDenseReconstructionPlan<T>` retains the native FP32/FP64 API.
#[derive(Clone, Debug)]
pub struct IndexedReconstructionPlan<C> {
    coefficients: C,
    rows: usize,
    columns: usize,
    block_capacity: usize,
    blocks_per_sample: usize,
}

/// Native dense plan retaining its canonical row-major reconstructor.
pub type IncrementalDenseReconstructionPlan<T> = IndexedReconstructionPlan<DenseColumns<T>>;
/// Graph plan with the configured Float32 or row-scaled binary16 coefficients.
pub type IncrementalDenseReconstructorF32Plan = IndexedReconstructionPlan<StoredColumns>;

impl<T: MatrixElement> IncrementalDenseReconstructionPlan<T> {
    /// Packs matrix columns once during preparation.
    pub fn new(
        reconstructor: PreparedGemv<T>,
        block_capacity: usize,
        blocks_per_sample: usize,
    ) -> Result<Self, IncrementalDenseReconstructionPreparationError> {
        let (rows, columns) = (reconstructor.rows(), reconstructor.columns());
        Self::prepare(rows, columns, block_capacity, blocks_per_sample, || {
            Ok(DenseColumns::new(reconstructor))
        })
    }

    /// Returns the canonical row-major reconstructor.
    pub const fn reconstructor(&self) -> &PreparedGemv<T> {
        &self.coefficients.reconstructor
    }

    /// Replaces a canonical row-major matrix without changing prepared extents.
    pub fn with_reconstructor(
        &self,
        values: &[T],
    ) -> Result<Self, IncrementalDenseReconstructionPreparationError> {
        Self::new(
            PreparedGemv::new(self.rows, self.columns, values.into())?,
            self.block_capacity,
            self.blocks_per_sample,
        )
    }
}

impl IncrementalDenseReconstructorF32Plan {
    /// Borrow the canonical input-column-major coefficients used for indexed accumulation.
    pub fn coefficients(&self) -> IndexedCoefficients<'_> {
        self.coefficients.view()
    }

    /// Prepare the declaration's selected matrix storage and packet dimensions.
    pub fn from_calibration(
        config: IncrementalDenseReconstructorF32Configuration,
    ) -> Result<Self, IncrementalDenseReconstructionPreparationError> {
        let rows = config.reconstructed_count;
        let columns = config.measurement_count;
        Self::prepare(
            rows,
            columns,
            config.measurement_block_capacity,
            config.blocks_per_sample,
            || {
                let extent = rows
                    .checked_mul(columns)
                    .filter(|&n| n <= u32::MAX as usize / size_of::<f32>())
                    .ok_or(IncrementalDenseReconstructionPreparationError::ExtentOverflow)?;
                let values = || {
                    config
                        .initial_reconstructor
                        .unwrap_or_else(|| vec![0.0; extent])
                };
                match config.coefficient_storage.as_str() {
                    "fp32" => Ok(StoredColumns::dense(rows, columns, values().into())?),
                    "fp16" => Ok(StoredColumns::scaled(rows, columns, &values())?),
                    _ => Err(PreparedGemvError::InvalidCoefficientStorage.into()),
                }
            },
        )
    }

    /// Repack a complete Float32 calibration in the originally selected representation.
    pub fn with_reconstructor(
        &self,
        values: &[f32],
    ) -> Result<Self, IncrementalDenseReconstructionPreparationError> {
        let coefficients = self.coefficients.replace(self.rows, self.columns, values)?;
        Ok(Self {
            coefficients,
            ..*self
        })
    }
}

impl<C> IndexedReconstructionPlan<C> {
    fn prepare(
        rows: usize,
        columns: usize,
        block_capacity: usize,
        blocks_per_sample: usize,
        coefficients: impl FnOnce() -> Result<C, IncrementalDenseReconstructionPreparationError>,
    ) -> Result<Self, IncrementalDenseReconstructionPreparationError> {
        if rows == 0 || columns == 0 {
            return Err(PreparedGemvError::EmptyDimension.into());
        }
        if block_capacity == 0 || blocks_per_sample == 0 {
            return Err(IncrementalDenseReconstructionPreparationError::EmptyBlockDimension);
        }
        if columns - 1 > u32::MAX as usize {
            return Err(IncrementalDenseReconstructionPreparationError::ColumnIndexRange);
        }
        Ok(Self {
            coefficients: coefficients()?,
            rows,
            columns,
            block_capacity,
            blocks_per_sample,
        })
    }

    /// Number of reconstructed coordinates.
    pub const fn rows(&self) -> usize {
        self.rows
    }
    /// Number of measurement columns.
    pub const fn columns(&self) -> usize {
        self.columns
    }
    /// Maximum measurements published in one block.
    pub const fn block_capacity(&self) -> usize {
        self.block_capacity
    }
    /// Nominal input-to-output rate multiplier.
    pub const fn blocks_per_sample(&self) -> usize {
        self.blocks_per_sample
    }
}

impl<T: MatrixElement, C: coefficients::ColumnProduct<Element = T>> IndexedReconstructionPlan<C> {
    /// Allocates bounded single-owner candidate and column-coverage storage.
    pub fn workspace(&self) -> IncrementalDenseReconstructionWorkspace<T> {
        IncrementalDenseReconstructionWorkspace {
            candidate: vec![T::zero(); self.rows].into_boxed_slice(),
            seen: vec![false; self.columns].into_boxed_slice(),
            seen_count: 0,
            frame: IndexedSample::default(),
        }
    }
    /// Accumulates one indexed measurement batch into a disjoint output shard.
    ///
    /// The coordinator validates duplicate columns before delegating. This safe
    /// adapter hook checks all borrowed extents and preserves measurement order.
    #[doc(hidden)]
    pub fn accumulate_reconstruction_partition(
        &self,
        measurements: &[T],
        columns: &[u32],
        output: &mut [T],
        batch: Range<usize>,
        first_output: usize,
    ) -> Result<(), IncrementalDenseReconstructionError> {
        if measurements.len() != columns.len()
            || batch.start > batch.end
            || batch.end > measurements.len()
        {
            return Err(IncrementalDenseReconstructionError::PartitionRange);
        }
        first_output
            .checked_add(output.len())
            .filter(|&last| last <= self.rows)
            .ok_or(IncrementalDenseReconstructionError::PartitionRange)?;
        for index in batch.clone() {
            if columns[index] as usize >= self.columns {
                return Err(IncrementalDenseReconstructionError::ColumnOutOfRange);
            }
            if !measurements[index].is_finite() {
                return Err(IncrementalDenseReconstructionError::NonFiniteInput);
            }
        }
        self.coefficients.accumulate(
            &measurements[batch.clone()],
            &columns[batch],
            output,
            first_output,
        );
        Ok(())
    }
    /// Consumes one indexed block with a strictly increasing sample-piece offset.
    /// Caller-owned output is changed only for complete, finite sample coverage.
    pub fn process_block(
        &self,
        output: &mut [T],
        workspace: &mut IncrementalDenseReconstructionWorkspace<T>,
        measurements: &[T],
        columns: &[u32],
        count: u32,
        block: impl Into<IndexedBlock>,
    ) -> Result<RowBlockResult, IncrementalDenseReconstructionError> {
        match self.process_block_with_reconstruction(
            output,
            workspace,
            measurements,
            columns,
            count,
            block,
            |plan, values, indices, candidate| {
                plan.accumulate_reconstruction_partition(
                    values,
                    indices,
                    candidate,
                    0..values.len(),
                    0,
                )
            },
        ) {
            Ok(result) => Ok(result),
            Err(
                IncrementalDenseReconstructionExecutionError::Algorithm(error)
                | IncrementalDenseReconstructionExecutionError::Executor(error),
            ) => Err(error),
        }
    }
    /// Consumes one indexed block with synchronous executor-owned output shards.
    ///
    /// The callback receives only the consumed measurement prefix and its
    /// indices. It must return every disjoint candidate shard before returning.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn process_block_with_reconstruction<E, F>(
        &self,
        output: &mut [T],
        workspace: &mut IncrementalDenseReconstructionWorkspace<T>,
        measurements: &[T],
        columns: &[u32],
        count: u32,
        block: impl Into<IndexedBlock>,
        reconstruct: F,
    ) -> Result<RowBlockResult, IncrementalDenseReconstructionExecutionError<E>>
    where
        F: FnOnce(&Self, &[T], &[u32], &mut [T]) -> Result<(), E>,
    {
        use IncrementalDenseReconstructionExecutionError::{Algorithm, Executor};
        if output.len() != self.rows
            || measurements.len() != self.block_capacity
            || columns.len() != self.block_capacity
            || workspace.candidate.len() != self.rows
            || workspace.seen.len() != self.columns
        {
            return Err(Algorithm(
                IncrementalDenseReconstructionError::StorageExtent,
            ));
        }
        let count = count as usize;
        if count > self.block_capacity {
            workspace.abandon();
            return Err(Algorithm(
                IncrementalDenseReconstructionError::CountOutOfRange,
            ));
        }
        let block = block.into();
        if let Err(reason) = workspace.frame.accept(block) {
            workspace.clear_partial();
            return Ok(RowBlockResult::Dropped(reason));
        }
        if block.offset == 0 {
            workspace.clear_partial();
        }
        for index in 0..count {
            let column = columns[index] as usize;
            let error = if column >= self.columns {
                Some(IncrementalDenseReconstructionError::ColumnOutOfRange)
            } else if workspace.seen[column] {
                Some(IncrementalDenseReconstructionError::DuplicateColumn)
            } else if !measurements[index].is_finite() {
                Some(IncrementalDenseReconstructionError::NonFiniteInput)
            } else {
                None
            };
            if let Some(error) = error {
                workspace.abandon();
                return Err(Algorithm(error));
            }
            workspace.seen[column] = true;
            workspace.seen_count += 1;
        }
        if count != 0 {
            if let Err(error) = reconstruct(
                self,
                &measurements[..count],
                &columns[..count],
                &mut workspace.candidate,
            ) {
                workspace.abandon();
                return Err(Executor(error));
            }
            if workspace.candidate.iter().any(|value| !value.is_finite()) {
                workspace.abandon();
                return Err(Algorithm(
                    IncrementalDenseReconstructionError::NonFiniteOutput,
                ));
            }
        }
        if !block.metadata.is_terminal() {
            return Ok(RowBlockResult::Pending);
        }
        if workspace.seen_count != self.columns {
            workspace.abandon();
            return Err(Algorithm(
                IncrementalDenseReconstructionError::IncompleteSample,
            ));
        }
        output.copy_from_slice(&workspace.candidate);
        let result = RowBlockResult::Complete {
            sequence: block.metadata.sequence(),
            discontinuity: workspace.frame.discontinuity(),
        };
        workspace.frame.complete();
        workspace.clear_partial();
        Ok(result)
    }
}

/// Bounded mutable candidate and scientific-column coverage for one owner.
#[derive(Debug)]
pub struct IncrementalDenseReconstructionWorkspace<T> {
    candidate: Box<[T]>,
    seen: Box<[bool]>,
    seen_count: usize,
    frame: IndexedSample,
}

/// Logical sample admission shared by host and device reconstruction. Packet offsets
/// must increase within an acquisition. The final packet carries the output metadata.
#[derive(Clone, Copy, Debug, Default)]
pub struct IndexedSample {
    sample: Option<SampleMetadata>,
    last_offset: u64,
    pending_discontinuity: bool,
    current_discontinuity: bool,
}
impl<T: MatrixElement> IncrementalDenseReconstructionWorkspace<T> {
    /// Returns the active logical sample identity.
    pub const fn sequence(&self) -> Option<u64> {
        self.frame.sequence()
    }
    /// Returns the unique measurement columns consumed for the active sample.
    pub const fn seen_count(&self) -> usize {
        self.seen_count
    }
    /// Clear reconstruction history and begin a clean logical sample stream.
    pub fn reset(&mut self) {
        self.frame.reset();
        self.clear_partial();
    }
    fn abandon(&mut self) {
        self.frame.abandon();
        self.clear_partial();
    }
    fn clear_partial(&mut self) {
        self.candidate.fill(T::zero());
        self.seen.fill(false);
        self.seen_count = 0;
    }
}

impl IndexedSample {
    /// Publication sequence of the first packet of the active sample.
    pub const fn sequence(&self) -> Option<u64> {
        match self.sample {
            Some(m) => Some(m.sequence()),
            None => None,
        }
    }
    /// Propagated loss or supersession for the active acquisition.
    pub const fn discontinuity(&self) -> bool {
        self.current_discontinuity
    }
    /// Finish a published acquisition.
    pub fn complete(&mut self) {
        *self = Self::default();
    }
    /// Start a clean stream.
    pub fn reset(&mut self) {
        self.complete();
    }
    /// Discard an erroneous sample and mark the next acquisition discontinuous.
    pub fn abandon(&mut self) {
        self.complete();
        self.pending_discontinuity = true;
    }
    /// Admit one block by acquisition identity and increasing offset.
    pub fn accept(&mut self, block: impl Into<IndexedBlock>) -> Result<(), RowBlockDropReason> {
        let block = block.into();
        let sample = block.metadata;
        let reason = if sample.is_corrupted() {
            Some(RowBlockDropReason::Corrupted)
        } else if block.offset == 0 {
            let superseded = self.sample.is_some();
            self.current_discontinuity =
                self.pending_discontinuity || sample.is_discontinuous() || superseded;
            self.pending_discontinuity = false;
            self.sample = Some(sample);
            None
        } else if let Some(first) = self.sample {
            if !first.same_acquisition(sample) {
                Some(RowBlockDropReason::Sequence)
            } else if sample.is_discontinuous() {
                Some(RowBlockDropReason::MidFrameDiscontinuity)
            } else if block.offset <= self.last_offset {
                Some(RowBlockDropReason::RowGap)
            } else {
                None
            }
        } else {
            Some(RowBlockDropReason::MissingStart)
        };
        if let Some(reason) = reason {
            self.abandon();
            return Err(reason);
        }
        self.last_offset = block.offset;
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Sensor-independent Float32 reconstruction from indexed measurement blocks.
    ///
    /// See [`IncrementalDenseReconstructorF32Configuration`] for preparation and coordinate
    /// conventions.
    pub IncrementalDenseReconstructorF32 {
        label = "incremental-dense-reconstructor-f32";
        /// Prepare [`IncrementalDenseReconstructorF32`]. Distinguish the full matrix width
        /// from sparse block capacity. Accumulate the specified number of blocks per sample
        /// using only each block's counted prefix.
        configuration IncrementalDenseReconstructorF32Configuration {
            /// Number of measurements.
            measurement_count: usize = GraphRebuild;
            /// Maximum number of sparse entries per block.
            measurement_block_capacity: usize = GraphRebuild;
            /// Number of contributions needed for one complete sample.
            blocks_per_sample: usize = GraphRebuild;
            /// Length of the reconstructed output vector.
            reconstructed_count: usize = GraphRebuild;
            /// Starting linear map from measurement columns to output rows.
            initial_reconstructor: Option<Vec<f32>> = Construction;
            /// Scientific schema identifier for measurements.
            measurements_schema: String = GraphRebuild;
            /// Scientific schema identifier for column indices.
            column_indices_schema: String = GraphRebuild;
            /// Scientific schema identifier for measurement count.
            measurement_count_schema: String = GraphRebuild;
            /// Scientific schema identifier for reconstructed.
            reconstructed_schema: String = GraphRebuild;
            /// Scientific schema identifier for reconstructor.
            reconstructor_schema: String = GraphRebuild;
            /// Storage representation of the reconstruction coefficients.
            coefficient_storage: String = GraphRebuild, default = String::from("fp32");
        }
        plan = IncrementalDenseReconstructorF32Plan;
        operation = IncrementalDenseReconstructionF32;
        workspace = IncrementalDenseReconstructionWorkspace<f32>;
        properties = none;
        dimensions |plan, _workspace| {
            measurement_count = plan.columns();
            measurement_block_capacity = plan.block_capacity();
            reconstructed_count = plan.rows();
            block_rate_multiplier = u32::try_from(plan.blocks_per_sample())
                .map_err(|_| crate::DeclarationPreparationError::Format(crate::FormatError::Rate))?;
        }
        inputs {
            measurements: f32 [measurement_block_capacity] = "measurements", schema = configuration.measurements_schema.as_str(), sample = measurement_sample,
                optional_sample_metadata = ["acquisition_identity", "exposure_start", "exposure_duration_nanoseconds",
                    "reference_timestamp", "trigger_state", "chopped_image_kind"], rate = [block_rate_multiplier, 1];
            columns: u32 [measurement_block_capacity] = "columns", schema = configuration.column_indices_schema.as_str(), rate = [block_rate_multiplier, 1];
            count: u32 [1] = "count", schema = configuration.measurement_count_schema.as_str(), rate = [block_rate_multiplier, 1];
        }
        outputs {
            reconstructed: f32 [reconstructed_count] = "reconstructed", schema = configuration.reconstructed_schema.as_str(), metadata_from = "measurements", publication = conditional;
        }
        parameters {
            reconstructor: f32 [reconstructed_count, measurement_count] = "reconstructor", schema = configuration.reconstructor_schema.as_str(), replace |plan, values| { plan.with_reconstructor(values) };
        }
        parameter_error = IncrementalDenseReconstructionPreparationError;
        prepare |configuration| {
            let plan = IncrementalDenseReconstructorF32Plan::from_calibration(configuration)?;
            let workspace = plan.workspace();
            Ok((plan, workspace))
        }
        prepare_error = IncrementalDenseReconstructionPreparationError;
        process |plan, workspace| {
            let Some(sample)=measurement_sample else {
                workspace.abandon();
                return Err(IncrementalDenseReconstructionProcessError::MissingSampleMetadata);
            };
            let result = plan.process_block(reconstructed, workspace, measurements, columns, count[0], sample)?;
            Ok(match result {
                RowBlockResult::Pending | RowBlockResult::Dropped(_) => AlgorithmProcessResult::deferred(),
                RowBlockResult::Complete { sequence: _, discontinuity } => AlgorithmProcessResult::complete_with_metadata(
                    sample.with_offset(0).with_terminal(true).with_discontinuity(discontinuity).with_corrupted(false)),
            })
        }
        process_error = IncrementalDenseReconstructionProcessError;
        sample_rejection |error| {
            matches!(error, IncrementalDenseReconstructionProcessError::Algorithm(
                IncrementalDenseReconstructionError::NonFiniteInput |
                IncrementalDenseReconstructionError::NonFiniteOutput))
        }
        reset |_plan, workspace| { workspace.reset(); }
        abandon_sample |workspace| { workspace.abandon(); }
        plan_adopted |_plan, workspace| { workspace.abandon(); }
    }
}
