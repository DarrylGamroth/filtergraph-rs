//! Shared scientific identity and recovery for complete detector-row blocks.

use crate::SampleMetadata;
use core::mem;

/// Portable identity and placement of one complete detector-row block.
///
/// This is scientific sample information rather than a transport header. An
/// FGN adapter maps standard SPA Header fields to this value; a native caller
/// or another graph runtime can construct it directly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowBlockInfo {
    /// Publication flags, physical acquisition identity and exposure facts.
    pub sample: SampleMetadata,
    /// Zero-based first detector row in this block.
    pub first_row: usize,
}

/// Recoverable reason that one partial detector frame was abandoned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowBlockDropReason {
    /// A non-initial block arrived without an active frame.
    MissingStart,
    /// Acquisition identity or exposure facts disagree with the first block.
    Sequence,
    /// The next block did not begin at the next required detector row.
    RowGap,
    /// A block range exceeded the prepared detector image.
    RowRange,
    /// The terminal indication did not match the prepared detector height.
    Terminal,
    /// Discontinuity was asserted after the first block of a frame.
    MidFrameDiscontinuity,
    /// Acquisition marked the block corrupt.
    Corrupted,
}

/// Publication result after consuming one complete row block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowBlockResult {
    /// The frame remains in progress and caller-owned output is unchanged.
    Pending,
    /// A complete frame-rate result was written to caller-owned output.
    Complete {
        /// Stable detector-frame identity of the completed result.
        sequence: u64,
        /// Whether the result follows any reported or locally detected loss.
        discontinuity: bool,
    },
    /// The supplied block abandoned a partial frame without publishing output.
    Dropped(RowBlockDropReason),
}

/// Placement of an accepted detector-row block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AcceptedRowBlock {
    /// Exclusive end of the contiguous detector rows received so far.
    pub end_row: usize,
}

/// Common single-owner ordering state for fixed-height detector-row blocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RowBlockFrame {
    first: Option<SampleMetadata>,
    expected_row: usize,
    pending_discontinuity: bool,
    current_discontinuity: bool,
}

impl RowBlockFrame {
    /// Start without a partial detector frame or pending discontinuity.
    pub const fn new() -> Self {
        Self {
            first: None,
            expected_row: 0,
            pending_discontinuity: false,
            current_discontinuity: false,
        }
    }

    /// Clear admission state and any pending discontinuity.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Return the identity of the detector frame in progress.
    pub const fn sequence(&self) -> Option<u64> {
        match self.first {
            Some(sample) => Some(sample.sequence()),
            None => None,
        }
    }

    /// Report whether the admitted detector frame follows a discontinuity.
    pub const fn discontinuity(&self) -> bool {
        self.current_discontinuity
    }

    fn start(&mut self, info: RowBlockInfo) {
        self.first = Some(info.sample);
        self.expected_row = 0;
        self.current_discontinuity =
            mem::take(&mut self.pending_discontinuity) || info.sample.is_discontinuous();
    }

    /// Admit the next block for the prepared block height and detector height.
    pub fn accept(
        &mut self,
        info: RowBlockInfo,
        block_rows: usize,
        image_rows: usize,
    ) -> Result<AcceptedRowBlock, RowBlockDropReason> {
        if info.sample.is_corrupted() {
            self.abandon();
            return Err(RowBlockDropReason::Corrupted);
        }
        if info.first_row == 0 {
            let superseded = self.first.is_some();
            if superseded {
                self.abandon();
            }
            self.start(info);
            if superseded {
                self.current_discontinuity = true;
            }
        } else {
            let Some(first) = self.first else {
                self.abandon();
                return Err(RowBlockDropReason::MissingStart);
            };
            if !first.same_acquisition(info.sample) {
                self.abandon();
                return Err(RowBlockDropReason::Sequence);
            }
            if info.sample.is_discontinuous() {
                self.abandon();
                return Err(RowBlockDropReason::MidFrameDiscontinuity);
            }
        }
        if info.first_row != self.expected_row {
            self.abandon();
            return Err(RowBlockDropReason::RowGap);
        }
        let Some(end_row) = info.first_row.checked_add(block_rows) else {
            self.abandon();
            return Err(RowBlockDropReason::RowRange);
        };
        if end_row > image_rows {
            self.abandon();
            return Err(RowBlockDropReason::RowRange);
        }
        if info.sample.is_terminal() != (end_row == image_rows) {
            self.abandon();
            return Err(RowBlockDropReason::Terminal);
        }
        self.expected_row = end_row;
        Ok(AcceptedRowBlock { end_row })
    }

    /// Abandon the partial frame and mark the next frame discontinuous.
    pub fn abandon(&mut self) {
        self.first = None;
        self.expected_row = 0;
        self.pending_discontinuity = true;
        self.current_discontinuity = false;
    }

    /// Clear the frame after successful terminal publication.
    pub fn complete(&mut self) {
        self.first = None;
        self.expected_row = 0;
        self.pending_discontinuity = false;
        self.current_discontinuity = false;
    }
}
