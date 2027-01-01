//! Resident command and constraint-feedback projections between controller, VDM and PDM coordinates.
use std::{ops::Range, sync::Arc};

use filtergraph_algorithms::{
    AlgorithmProcessResult, ControllerProjectionError, ControllerToVdmError, ControllerToVdmPlan,
    ControllerToVdmProjection, PdmFeedbackToVdmError, PdmFeedbackToVdmPlan, PdmProjectionArtifacts,
    PdmProjectionError, PdmToVdmProjection, VdmExtrapolationArtifacts,
    VdmFeedbackToControllerError, VdmFeedbackToControllerPlan, VdmToControllerProjection,
    VdmToPdmError, VdmToPdmPlan, VdmToPdmProjection, VdmTruncationArtifacts,
};

use super::{Arguments, Bindings, Companion, PublishedParameter, ResidentVector, slice};
use crate::{
    Error,
    cublas::Blas,
    driver::{DeviceBuffer, Stream, kernel_slice, parameter_buffer},
    graph::{byte_extent, operations::THREADS},
};

const KERNEL: &str = "mirror_projection_f32";
const CONTIGUOUS: u32 = u32::MAX;
const GEMV_MIN_COEFFICIENTS: usize = 4_096;

// Each row retains its independent matrix products in calibration order.
// A product's five fields are input start, column count, coefficient start,
// coefficient stride and optional input-index start. A zero stride copies a
// single input coordinate, retaining signed zero.
struct ProjectionRows {
    parts: Vec<Vec<[u32; 5]>>,
    values: Vec<f32>,
    indices: Vec<u32>,
    accumulate: bool,
}

impl ProjectionRows {
    fn new(rows: usize, accumulate: bool) -> Self {
        Self {
            parts: vec![Vec::new(); rows],
            values: Vec::new(),
            indices: Vec::new(),
            accumulate,
        }
    }

    fn copy(&mut self, rows: impl Iterator<Item = usize>, input: impl Iterator<Item = usize>) {
        for (row, source) in rows.zip(input) {
            self.parts[row].push([source as u32, 0, 0, 0, CONTIGUOUS]);
        }
    }

    fn matrix(
        &mut self,
        rows: impl ExactSizeIterator<Item = usize>,
        columns: Range<usize>,
        map: Option<&[usize]>,
        coefficients: &[f32],
    ) -> Result<(), Error> {
        let stride = rows.len();
        let count = columns.len();
        if stride == 0 || count == 0 {
            return Ok(());
        }
        let start = self.values.len();
        byte_extent::<f32>(start.checked_add(coefficients.len()).ok_or(Error::Invalid(
            "mirror projection coefficient extent overflow",
        ))?)?;
        // Keep dense rows together for cuBLAS. A pure selector or embedding
        // only needs one coefficient per row, including the zero padding rows.
        // Resolve mapped inputs here so the compact case needs no device map.
        let compact = count > 1
            && coefficients.chunks_exact(count).all(|values| {
                values
                    .iter()
                    .filter(|v| v.to_bits() & 0x7fff_ffff != 0)
                    .nth(1)
                    .is_none()
            });
        let indexed = if compact {
            CONTIGUOUS
        } else if let Some(map) = map {
            let first = self.indices.len();
            byte_extent::<u32>(
                first
                    .checked_add(map.len())
                    .ok_or(Error::Invalid("mirror projection index extent overflow"))?,
            )?;
            self.indices.extend(map.iter().map(|&i| i as u32));
            first as u32
        } else {
            CONTIGUOUS
        };
        self.values.resize(
            start + if compact { stride } else { coefficients.len() },
            0.0,
        );
        for (i, row) in rows.enumerate() {
            let base = start + i;
            let values = &coefficients[i * count..(i + 1) * count];
            let mut nonzero = values
                .iter()
                .enumerate()
                .filter(|(_, x)| x.to_bits() & 0x7fff_ffff != 0);
            let first = nonzero.next().map_or(0, |(column, _)| column);
            if nonzero.next().is_none() {
                // With finite input, skipped zero products cannot affect the
                // sum. Keep the multiply and addition to +0 for the sign of zero.
                let source = map.map_or(columns.start + first, |map| map[first]);
                self.parts[row].push([
                    source as u32,
                    1,
                    if compact { base } else { base + first * stride } as u32,
                    1,
                    CONTIGUOUS,
                ]);
            } else {
                self.parts[row].push([
                    columns.start as u32,
                    count as u32,
                    base as u32,
                    stride as u32,
                    indexed,
                ]);
            }
            if compact {
                self.values[base] = values[first];
                continue;
            }
            // Adjacent GPU lanes read consecutive coefficients of dense rows.
            for (column, &coefficient) in values.iter().enumerate() {
                self.values[base + column * stride] = coefficient;
            }
        }
        Ok(())
    }

    fn unshortened(&self) -> bool {
        self.parts
            .iter()
            .all(|row| matches!(row.as_slice(), [[_, count, _, _, _]] if *count > 1))
    }

    fn group_gemv(&self, columns: usize) -> bool {
        let rows = self.parts.len();
        // Mixed matrices retain their full coefficient buffer even for rows
        // shortened to one product. Admit only one contiguous dense matrix;
        // mapped inputs, copy rows and ordered sums of matrices keep the kernel.
        self.values.len() >= GEMV_MIN_COEFFICIENTS
            && rows.checked_mul(columns) == Some(self.values.len())
            && self.indices.is_empty()
            && self
                .values
                .iter()
                .all(|value| value.abs() <= crate::group::GEMV_OPERAND_BOUND)
            && self.parts.iter().flatten().any(|part| part[1] > 1)
            && self.parts.iter().enumerate().all(|(row, parts)| {
                let [part] = parts.as_slice() else {
                    return false;
                };
                let [input, count, coefficient, stride, indexed] = *part;
                indexed == CONTIGUOUS
                    && ((input == 0
                        && count as usize == columns
                        && coefficient as usize == row
                        && stride as usize == rows)
                        || (count == 1
                            && stride == 1
                            && (input as usize) < columns
                            && coefficient as usize == row + input as usize * rows))
            })
    }

    fn upload(self, stream: &Arc<Stream>, columns: usize) -> Result<DeviceProjectionRows, Error> {
        let group_gemv = self.group_gemv(columns);
        let mut rows = Vec::with_capacity(self.parts.len() + 1);
        let mut parts = Vec::new();
        rows.push(0);
        for row in self.parts {
            parts.extend(row);
            rows.push(
                u32::try_from(parts.len())
                    .map_err(|_| Error::Invalid("mirror projection has too many parts"))?,
            );
        }
        Ok(DeviceProjectionRows {
            rows: parameter_buffer(stream, &rows)?,
            parts: parameter_buffer(stream, &parts)?,
            values: parameter_buffer(stream, &self.values)?,
            indices: parameter_buffer(stream, &self.indices)?,
            accumulate: self.accumulate,
            group_gemv,
            expanded: None,
        })
    }
}

struct DeviceProjectionRows {
    rows: DeviceBuffer<u32>,
    parts: DeviceBuffer<[u32; 5]>,
    values: DeviceBuffer<f32>,
    indices: DeviceBuffer<u32>,
    accumulate: bool,
    group_gemv: bool,
    expanded: Option<DeviceBuffer<f32>>,
}

impl DeviceProjectionRows {
    fn gemv_matrix(&self) -> Option<&DeviceBuffer<f32>> {
        self.expanded
            .as_ref()
            .or(self.group_gemv.then_some(&self.values))
    }

    fn arguments(
        &self,
        input: &DeviceBuffer<f32>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
        roles: Option<(&DeviceBuffer<u8>, &DeviceBuffer<u8>)>,
        check_input: bool,
    ) -> Arguments {
        let (roles, correction_role) = roles
            .map(|(roles, output)| (slice(roles), slice(output)))
            .unwrap_or_else(|| (kernel_slice::<u8>(0, 0), kernel_slice::<u8>(0, 0)));
        Arguments {
            slices: vec![
                slice(input),
                slice(&self.rows),
                slice(&self.parts),
                slice(&self.values),
                slice(&self.indices),
                roles,
                slice(output),
                correction_role,
                slice(status),
            ],
            scalars: vec![u32::from(check_input), u32::from(self.accumulate), 0],
        }
    }
}

struct Buffers {
    blas: Option<Blas>,
    input: Arc<DeviceBuffer<f32>>,
    intermediate: Option<(DeviceProjectionRows, DeviceBuffer<f32>)>,
    output: DeviceProjectionRows,
    roles: Option<(DeviceBuffer<u8>, [DeviceBuffer<u8>; 2])>,
}

impl Bindings for Buffers {
    fn projection_pair(&self) -> Option<super::ProjectionPair<'_>> {
        let (map, full) = self.intermediate.as_ref()?;
        Some(super::ProjectionPair {
            blas: self.blas.as_ref()?,
            input: &self.input,
            completion: &map.values,
            full,
            projection: &self.output.values,
        })
    }

    fn capture_modes(&self) -> &'static [Option<u32>] {
        const DENSE: &[Option<u32>] = &[None, Some(crate::group::GEMV_OPERAND_BOUND.to_bits())];
        if self.blas.is_some() { DENSE } else { &[None] }
    }

    fn bind_mode(&self, bound: u32, args: &mut Arguments) {
        args.scalars[2] = bound;
    }

    fn arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let roles = self
            .roles
            .as_ref()
            .map(|(values, output)| (values, &output[slot]));
        let input = self
            .intermediate
            .as_ref()
            .map_or(self.input.as_ref(), |(_, input)| input);
        self.output
            .arguments(input, output, status, roles, self.intermediate.is_none())
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let (projection, output) = self
            .intermediate
            .as_ref()
            .expect("prepared two-stage projection");
        projection.arguments(&self.input, output, status, None, true)
    }

    fn companion_blocks(&self) -> u32 {
        let (_, intermediate) = self
            .intermediate
            .as_ref()
            .expect("prepared two-stage projection");
        (self.input.len().max(intermediate.len()) as u32).div_ceil(THREADS)
    }
}

enum Plan {
    ControllerToVdm(ControllerToVdmPlan<f32>),
    VdmFeedbackToController(VdmFeedbackToControllerPlan<f32>),
    VdmToPdm(VdmToPdmPlan<f32>),
    PdmFeedbackToVdm(PdmFeedbackToVdmPlan<f32>),
}

impl Plan {
    fn dimensions(&self) -> (usize, Option<usize>, usize) {
        match self {
            Self::ControllerToVdm(plan) => {
                (plan.controller_command_extent(), None, plan.vdm_size())
            }
            Self::VdmFeedbackToController(plan) => {
                (plan.vdm_size(), None, plan.controller_command_extent())
            }
            Self::VdmToPdm(plan) => (
                plan.active_vdm_size(),
                Some(plan.full_vdm_size()),
                plan.physical_actuator_extent(),
            ),
            Self::PdmFeedbackToVdm(plan) => (
                plan.physical_actuator_extent(),
                Some(plan.full_vdm_size()),
                plan.active_vdm_size(),
            ),
        }
    }

    fn error(&self, rank: u32) -> Error {
        match self {
            Self::ControllerToVdm(_) => match rank {
                0 => ControllerToVdmError::InputExtent,
                1 => ControllerToVdmError::NonFiniteInput,
                2 => ControllerToVdmError::NonFiniteOutput,
                _ => ControllerToVdmError::OutputExtent,
            }
            .into(),
            Self::VdmFeedbackToController(_) => match rank {
                0 => VdmFeedbackToControllerError::InputExtent,
                1 => VdmFeedbackToControllerError::NonFiniteInput,
                2 => VdmFeedbackToControllerError::NonFiniteOutput,
                _ => VdmFeedbackToControllerError::OutputExtent,
            }
            .into(),
            Self::VdmToPdm(_) => match rank {
                0 => VdmToPdmError::InputExtent,
                1 => VdmToPdmError::NonFiniteInput,
                2 => VdmToPdmError::NonFiniteOutput,
                _ => VdmToPdmError::OutputExtent,
            }
            .into(),
            Self::PdmFeedbackToVdm(_) => match rank {
                0 => PdmFeedbackToVdmError::InputExtent,
                1 => PdmFeedbackToVdmError::NonFiniteInput,
                2 => PdmFeedbackToVdmError::NonFiniteOutput,
                _ => PdmFeedbackToVdmError::OutputExtent,
            }
            .into(),
        }
    }

    fn roles(&self) -> Option<&[u8]> {
        if let Self::VdmToPdm(plan) = self {
            Some(plan.correction_roles())
        } else {
            None
        }
    }

    fn projections(&self) -> Result<(Option<ProjectionRows>, ProjectionRows), Error> {
        match self {
            Self::ControllerToVdm(plan) => {
                let rows = plan.vdm_size();
                let mut output = ProjectionRows::new(rows, true);
                let mut start = 0;
                for projection in plan.controller_to_vdm_projections() {
                    let end = start + projection.command_size();
                    if projection.is_identity() {
                        output.copy(0..rows, start..end);
                    } else {
                        output.matrix(0..rows, start..end, None, projection.controller_to_vdm())?;
                    }
                    start = end;
                }
                Ok((None, output))
            }
            Self::VdmFeedbackToController(plan) => {
                let vdm = plan.vdm_size();
                let mut output = ProjectionRows::new(plan.controller_command_extent(), false);
                let mut start = 0;
                for projection in plan.vdm_to_controller_projections() {
                    let end = start + projection.command_size();
                    if projection.is_identity() {
                        output.copy(start..end, 0..vdm);
                    } else {
                        output.matrix(start..end, 0..vdm, None, projection.vdm_to_controller())?;
                    }
                    start = end;
                }
                Ok((None, output))
            }
            Self::VdmToPdm(plan) => {
                let full = plan.full_vdm_size();
                let active = plan.active_vdm_size();
                let mut extrapolation = ProjectionRows::new(full, false);
                match plan.extrapolation_artifacts() {
                    VdmExtrapolationArtifacts::Identity => extrapolation.copy(0..full, 0..active),
                    VdmExtrapolationArtifacts::RowMajor(matrix) => {
                        extrapolation.matrix(0..full, 0..active, None, matrix)?;
                    }
                    VdmExtrapolationArtifacts::ControlledExtrapolation {
                        controlled_rows,
                        input_columns,
                        extrapolated_rows,
                        coefficients,
                    } => {
                        let rows = controlled_rows.iter().copied();
                        if let Some(columns) = input_columns {
                            extrapolation.copy(rows, columns.iter().copied());
                        } else {
                            extrapolation.copy(rows, 0..active);
                        }
                        extrapolation.matrix(
                            extrapolated_rows.iter().copied(),
                            0..controlled_rows.len(),
                            input_columns,
                            coefficients,
                        )?;
                    }
                    VdmExtrapolationArtifacts::CompressedSparseRow {
                        row_offsets,
                        column_indices,
                        coefficients,
                    } => {
                        for (row, bounds) in row_offsets.windows(2).enumerate() {
                            let entries = bounds[0]..bounds[1];
                            extrapolation.matrix(
                                row..row + 1,
                                0..entries.len(),
                                Some(&column_indices[entries.clone()]),
                                &coefficients[entries],
                            )?;
                        }
                    }
                }
                // A single identity PDM consumes the completed VDM unchanged.
                // Write that FP32 result and its roles into the candidate slot.
                if let [projection] = plan.vdm_to_pdm_projections()
                    && matches!(projection.artifacts(), PdmProjectionArtifacts::Identity)
                {
                    return Ok((None, extrapolation));
                }
                let mut output = ProjectionRows::new(plan.physical_actuator_extent(), false);
                let mut start = 0;
                for projection in plan.vdm_to_pdm_projections() {
                    let end = start + projection.pdm_size();
                    match projection.artifacts() {
                        PdmProjectionArtifacts::Identity => output.copy(start..end, 0..full),
                        PdmProjectionArtifacts::RowMajor(matrix) => {
                            output.matrix(start..end, 0..full, None, matrix)?;
                        }
                    }
                    start = end;
                }
                Ok((Some(extrapolation), output))
            }
            Self::PdmFeedbackToVdm(plan) => {
                let full = plan.full_vdm_size();
                let active = plan.active_vdm_size();
                let mut feedback = ProjectionRows::new(full, plan.pdm_count() > 1);
                let mut start = 0;
                for projection in plan.pdm_to_vdm_projections() {
                    let end = start + projection.pdm_size();
                    match projection.artifacts() {
                        PdmProjectionArtifacts::Identity => feedback.copy(0..full, start..end),
                        PdmProjectionArtifacts::RowMajor(matrix) => {
                            feedback.matrix(0..full, start..end, None, matrix)?;
                        }
                    }
                    start = end;
                }
                let mut output = ProjectionRows::new(active, false);
                match plan.truncation_artifacts() {
                    VdmTruncationArtifacts::Identity => output.copy(0..active, 0..full),
                    VdmTruncationArtifacts::RowSelection(columns) => {
                        output.copy(0..active, columns.iter().copied());
                    }
                    VdmTruncationArtifacts::RowMajor(matrix) => {
                        output.matrix(0..active, 0..full, None, matrix)?;
                    }
                }
                Ok((Some(feedback), output))
            }
        }
    }

    fn with_projection(&self, values: &[f32]) -> Result<Self, Error> {
        let (input, intermediate, output) = self.dimensions();
        let extent = match self {
            Self::VdmToPdm(_) => intermediate.unwrap().checked_mul(output),
            Self::PdmFeedbackToVdm(_) => input.checked_mul(intermediate.unwrap()),
            _ => input.checked_mul(output),
        };
        if extent != Some(values.len()) {
            return Err(match self {
                Self::ControllerToVdm(_) | Self::VdmFeedbackToController(_) => {
                    ControllerProjectionError::ProjectionExtent.into()
                }
                _ => PdmProjectionError::ProjectionExtent.into(),
            });
        }
        match self {
            Self::ControllerToVdm(plan) => {
                let mut start = 0;
                let projections: Vec<_> = plan
                    .controller_to_vdm_projections()
                    .iter()
                    .map(|projection| {
                        let columns = projection.command_size();
                        let matrix = matrix_columns(values, input, start..start + columns);
                        start += columns;
                        ControllerToVdmProjection::new(columns, matrix)
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Self::ControllerToVdm(
                    ControllerToVdmPlan::from_controller_to_vdm_projections(
                        output,
                        projections.into(),
                    )?,
                ))
            }
            Self::VdmFeedbackToController(plan) => {
                let mut start = 0;
                let projections: Vec<_> = plan
                    .vdm_to_controller_projections()
                    .iter()
                    .map(|projection| {
                        let rows = projection.command_size();
                        let end = start + rows * input;
                        let projection =
                            VdmToControllerProjection::new(rows, values[start..end].into());
                        start = end;
                        projection
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Self::VdmFeedbackToController(
                    VdmFeedbackToControllerPlan::from_vdm_to_controller_projections(
                        input,
                        projections.into(),
                    )?,
                ))
            }
            Self::VdmToPdm(plan) => {
                let mut start = 0;
                let projections: Vec<_> = plan
                    .vdm_to_pdm_projections()
                    .iter()
                    .map(|projection| {
                        let rows = projection.pdm_size();
                        let end = start + rows * plan.full_vdm_size();
                        let projection = VdmToPdmProjection::new(rows, values[start..end].into());
                        start = end;
                        projection
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Self::VdmToPdm(
                    plan.with_vdm_to_pdm_projections(projections.into())?,
                ))
            }
            Self::PdmFeedbackToVdm(plan) => {
                let mut start = 0;
                let projections: Vec<_> = plan
                    .pdm_to_vdm_projections()
                    .iter()
                    .map(|projection| {
                        let columns = projection.pdm_size();
                        let matrix = matrix_columns(values, input, start..start + columns);
                        start += columns;
                        PdmToVdmProjection::new(columns, matrix)
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Self::PdmFeedbackToVdm(
                    plan.with_pdm_to_vdm_projections(projections.into())?,
                ))
            }
        }
    }
}

fn matrix_columns(values: &[f32], stride: usize, columns: Range<usize>) -> Arc<[f32]> {
    let mut packed = Vec::with_capacity(values.len() / stride * columns.len());
    for row in values.chunks_exact(stride) {
        packed.extend_from_slice(&row[columns.clone()]);
    }
    packed.into()
}

/// Captured command or feedback projection with resident calibration and publication buffers.
pub struct CudaMirrorProjection {
    device: usize,
    plan: Plan,
    replay: PublishedParameter<ResidentVector<Buffers>>,
}

impl CudaMirrorProjection {
    /// Prepare controller commands projected into common active VDM coordinates.
    pub fn controller_to_vdm(
        device: usize,
        plan: &ControllerToVdmPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(device, Plan::ControllerToVdm(plan.clone()))
    }

    /// Prepare active VDM constraint feedback projected into controller coordinates.
    pub fn vdm_feedback_to_controller(
        device: usize,
        plan: &VdmFeedbackToControllerPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(device, Plan::VdmFeedbackToController(plan.clone()))
    }

    /// Prepare active-to-full VDM extrapolation and the physical PDM command projection.
    pub fn vdm_to_pdm(device: usize, plan: &VdmToPdmPlan<f32>) -> Result<Self, Error> {
        Self::new(device, Plan::VdmToPdm(plan.clone()))
    }

    /// Prepare physical PDM constraint feedback and full-to-active VDM truncation.
    pub fn pdm_feedback_to_vdm(
        device: usize,
        plan: &PdmFeedbackToVdmPlan<f32>,
    ) -> Result<Self, Error> {
        Self::new(device, Plan::PdmFeedbackToVdm(plan.clone()))
    }

    fn new(device: usize, plan: Plan) -> Result<Self, Error> {
        let replay = Self::prepare(device, &plan, None)?;
        Ok(Self {
            device,
            plan,
            replay: PublishedParameter::new(replay),
        })
    }

    fn prepare(
        device: usize,
        plan: &Plan,
        input: Option<Arc<DeviceBuffer<f32>>>,
    ) -> Result<ResidentVector<Buffers>, Error> {
        let (columns, full, rows) = plan.dimensions();
        byte_extent::<f32>(columns)?;
        byte_extent::<f32>(rows)?;
        if let Some(full) = full {
            byte_extent::<f32>(full)?;
        }
        let (intermediate, output) = plan.projections()?;
        // Preserve the signed-zero behavior of shortened rows. The second
        // grid must also be large enough to validate the full VDM operand.
        let dense = matches!(plan, Plan::VdmToPdm(_))
            && full.is_some_and(|n| n <= columns.max(rows))
            && intermediate
                .as_ref()
                .is_some_and(ProjectionRows::unshortened)
            && output.unshortened();
        let full = full.filter(|_| intermediate.is_some());
        ResidentVector::prepare_with_companion(
            device,
            columns,
            rows,
            KERNEL,
            full.map(|_| Companion::Before(KERNEL)),
            |stream, _module| {
                let input = match input {
                    Some(input) => input,
                    None => Arc::new(DeviceBuffer::zeroed(stream, columns)?),
                };
                let intermediate = intermediate
                    .zip(full)
                    .map(|(projection, full)| {
                        Ok::<_, Error>((
                            projection.upload(stream, columns)?,
                            DeviceBuffer::zeroed(stream, full)?,
                        ))
                    })
                    .transpose()?;
                let roles = plan
                    .roles()
                    .map(|values| {
                        Ok::<_, Error>((
                            parameter_buffer(stream, values)?,
                            [
                                DeviceBuffer::zeroed(stream, rows)?,
                                DeviceBuffer::zeroed(stream, rows)?,
                            ],
                        ))
                    })
                    .transpose()?;
                let output = output.upload(stream, full.unwrap_or(columns))?;
                let dense = dense
                    && output.group_gemv
                    && intermediate.as_ref().is_some_and(|(map, _)| map.group_gemv);
                let blas = if dense {
                    match Blas::new(stream) {
                        Ok(blas) => Some(blas),
                        Err(Error::MissingLibrary(_) | Error::IncompatibleRuntime) => None,
                        Err(err) => return Err(err),
                    }
                } else {
                    None
                };
                Ok(Buffers {
                    blas,
                    input,
                    intermediate,
                    output,
                    roles,
                })
            },
        )
    }

    /// Writable input address in the device's primary context.
    ///
    /// Finish external writes before replay, host upload or destruction.
    /// After a driver failure, establish quiescence before reusing the address.
    pub fn input_device_address(&self) -> u64 {
        self.replay.adopted().prepared.buffers.input.cu_deviceptr()
    }

    /// Upload the full command or feedback vector in its declared coordinate order.
    pub fn upload_input(&mut self, values: &[f32]) -> Result<(), Error> {
        let extent = self.plan.error(0);
        self.replay
            .adopted_mut()
            .upload_operand(|b| b.input.as_ref(), values, extent)
    }

    /// Publish the projected vector and any correction-role output together.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let replay = self.replay.adopted_mut();
        let decode = |rank| matches!(rank, 1 | 2).then(|| self.plan.error(rank));
        let result = if replay.prepared.buffers.blas.is_some() {
            // Either operand can exceed the bound. Replay both ordered passes
            // before publication to distinguish input rejection from overflow.
            match replay.process_mode(1, AlgorithmProcessResult::complete(), |rank| {
                decode(rank as u32)
            }) {
                Err(Error::VdmToPdm(VdmToPdmError::NonFiniteInput)) => replay.process(decode)?,
                result => result?,
            }
        } else {
            replay.process(decode)?
        };
        self.replay.publish();
        Ok(result)
    }

    /// Read-only address of the last published vector in the primary context.
    ///
    /// Fetch the address after each success and finish external reads before
    /// replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.published()?.output_device_address()
    }

    /// Read-only address of the last published physical actuator role vector.
    pub fn correction_role_device_address(&self) -> Result<u64, Error> {
        let replay = self.published()?;
        let slot = replay.published_slot()?;
        let (_, roles) = replay
            .prepared
            .buffers
            .roles
            .as_ref()
            .ok_or(Error::Invalid(
                "only VDM-to-PDM projection publishes correction roles",
            ))?;
        Ok(roles[slot].cu_deviceptr())
    }

    fn published(&self) -> Result<&ResidentVector<Buffers>, Error> {
        self.replay.adopted().ensure_healthy()?;
        self.replay
            .published()
            .ok_or(Error::Invalid("no mirror projection has been published"))
    }

    fn published_mut(&mut self) -> Result<&mut ResidentVector<Buffers>, Error> {
        self.replay.adopted().ensure_healthy()?;
        self.replay
            .published_mut()
            .ok_or(Error::Invalid("no mirror projection has been published"))
    }

    /// Download the last published projected vector.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let extent = self.plan.error(3);
        self.published_mut()?.download_output(output, extent)
    }

    /// Download the last published physical actuator role vector.
    pub fn download_correction_role(&mut self, output: &mut [u8]) -> Result<(), Error> {
        if self.plan.roles().is_none() {
            return Err(Error::Invalid(
                "only VDM-to-PDM projection publishes correction roles",
            ));
        }
        let extent = self.plan.error(3);
        self.published_mut()?.download_port(
            |b, slot| &b.roles.as_ref().expect("prepared role port").1[slot],
            output,
            extent,
        )
    }

    /// Replace the declared controller/VDM or VDM/PDM projection matrix.
    ///
    /// Values use the row-major parameter order with the prepared controller
    /// or PDM partition boundaries.
    pub fn replace_projection(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.adopted().ensure_healthy()?;
        self.adopt(self.plan.with_projection(values)?)
    }

    /// Replace the row-major active-to-full VDM extrapolation on a VDM-to-PDM graph.
    pub fn replace_active_to_full(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.adopted().ensure_healthy()?;
        let Plan::VdmToPdm(plan) = &self.plan else {
            return Err(Error::Invalid(
                "active-to-full belongs to VDM-to-PDM projection",
            ));
        };
        self.adopt(Plan::VdmToPdm(plan.with_active_to_full(values.into())?))
    }

    /// Replace the row-major full-to-active VDM truncation on a PDM-feedback graph.
    pub fn replace_full_to_active(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.adopted().ensure_healthy()?;
        let Plan::PdmFeedbackToVdm(plan) = &self.plan else {
            return Err(Error::Invalid(
                "full-to-active belongs to PDM feedback projection",
            ));
        };
        self.adopt(Plan::PdmFeedbackToVdm(
            plan.with_full_to_active(values.into())?,
        ))
    }

    fn adopt(&mut self, plan: Plan) -> Result<(), Error> {
        // The new storage can switch between dense, indexed and identity maps.
        // Keep the existing acquisition address and publish the new slots only
        // after the first successful frame with the replacement.
        let input = self.replay.adopted().prepared.buffers.input.clone();
        let replay = Self::prepare(self.device, &plan, Some(input))?;
        self.replay.adopt(replay);
        self.plan = plan;
        Ok(())
    }

    /// Stateless reset retains calibration and the last publication.
    pub fn reset(&mut self) {}
}

impl CudaMirrorProjection {
    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.adopted_mut().group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.adopted_mut().accept_group_slot(slot);
        self.replay.publish();
    }

    fn group_extrapolation(&self) -> Option<(&VdmToPdmPlan<f32>, usize)> {
        let Plan::VdmToPdm(plan) = &self.plan else {
            return None;
        };
        let VdmExtrapolationArtifacts::ControlledExtrapolation { coefficients, .. } =
            plan.extrapolation_artifacts()
        else {
            return None;
        };
        let extent = plan.full_vdm_size().checked_mul(plan.active_vdm_size())?;
        // Cap expansion relative to the stored dense rows. Very sparse maps
        // keep their compact kernel even when the full extent would fit.
        (coefficients.len() >= GEMV_MIN_COEFFICIENTS
            && extent <= coefficients.len().saturating_mul(8)
            && byte_extent::<f32>(extent).is_ok())
        .then_some((plan, extent))
    }

    pub(crate) fn prepare_group_extrapolation(&mut self) -> Result<(), Error> {
        let Some((plan, extent)) = self.group_extrapolation() else {
            return Ok(());
        };
        let VdmExtrapolationArtifacts::ControlledExtrapolation {
            controlled_rows,
            input_columns,
            extrapolated_rows,
            coefficients,
        } = plan.extrapolation_artifacts()
        else {
            unreachable!("checked controlled extrapolation");
        };
        if coefficients
            .iter()
            .any(|value| value.abs() > crate::group::GEMV_OPERAND_BOUND)
        {
            return Ok(());
        }

        let full = plan.full_vdm_size();
        let mut expanded = vec![0.0; extent];
        let column = |i| input_columns.map_or(i, |columns| columns[i]);
        for (i, &row) in controlled_rows.iter().enumerate() {
            expanded[column(i) * full + row] = 1.0;
        }
        for (&row, values) in extrapolated_rows
            .iter()
            .zip(coefficients.chunks_exact(controlled_rows.len()))
        {
            for (i, &value) in values.iter().enumerate() {
                expanded[column(i) * full + row] = value;
            }
        }

        let buffers = &mut self.replay.adopted_mut().prepared.buffers;
        let projection = match &mut buffers.intermediate {
            Some((projection, _)) => projection,
            None => &mut buffers.output,
        };
        projection.expanded = Some(parameter_buffer(buffers.input.stream(), &expanded)?);
        Ok(())
    }

    pub(crate) fn group_uses_gemv(&self) -> bool {
        let buffers = &self.replay.adopted().prepared.buffers;
        self.group_extrapolation().is_some()
            || buffers.output.gemv_matrix().is_some()
            || buffers
                .intermediate
                .as_ref()
                .is_some_and(|(projection, _)| projection.gemv_matrix().is_some())
    }

    pub(crate) fn group_step_with_gemv(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        let replay = self.replay.adopted();
        let buffers = &replay.prepared.buffers;
        let mut step = self.group_step(phase)?;
        if let Some((projection, output)) = &buffers.intermediate
            && let Some(matrix) = projection.gemv_matrix()
        {
            step.gemv_before(0, matrix, slice(&buffers.input), slice(output), false);
            step.kernels[0].2.scalars[2] = crate::group::GEMV_OPERAND_BOUND.to_bits();
        }
        if let Some(matrix) = buffers.output.gemv_matrix() {
            let input = buffers
                .intermediate
                .as_ref()
                .map_or(buffers.input.as_ref(), |(_, input)| input);
            let index = usize::from(buffers.intermediate.is_some());
            step.gemv_before(
                index,
                matrix,
                slice(input),
                slice(&replay.prepared.outputs[phase.slot]),
                false,
            );
            step.kernels[index].2.scalars[2] = crate::group::GEMV_OPERAND_BOUND.to_bits();
        }
        Ok(step)
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        let replay = self.replay.adopted();
        let buffers = &replay.prepared.buffers;
        let mut step = replay.group_step(phase, &buffers.input)?;
        step.auxiliary_publication = buffers.roles.as_ref().map(|(_, roles)| {
            let values = &roles[phase.slot];
            (values.cu_deviceptr(), values.len())
        });
        Ok(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_single_product_rows_store_only_reachable_coefficients() {
        let mut projection = ProjectionRows::new(3, false);
        let tiny = f32::from_bits(1);
        projection
            .matrix(
                0..3,
                0..3,
                Some(&[5, 7, 3]),
                &[0., 0., -2., -0., 0., 0., 0., tiny, 0.],
            )
            .unwrap();
        assert_eq!(projection.values, [-2., -0., tiny]);
        assert_eq!(projection.values[1].to_bits(), (-0.0f32).to_bits());
        assert!(projection.indices.is_empty());
        for (row, source) in [3, 5, 7].into_iter().enumerate() {
            assert_eq!(
                projection.parts[row],
                [[source, 1, row as u32, 1, CONTIGUOUS]]
            );
        }
        assert!(!projection.group_gemv(3));
    }

    #[test]
    fn grouped_gemv_retains_complete_matrix_with_shortened_rows() {
        let (rows, columns) = (128, 256);
        let mut values = vec![0.5; rows * columns];
        values[..columns].fill(0.0);
        values[columns..2 * columns].fill(0.0);
        values[columns + 17] = -2.0;
        let mut projection = ProjectionRows::new(rows, true);
        projection
            .matrix(0..rows, 0..columns, None, &values)
            .unwrap();
        assert_eq!(projection.parts[0][0][1], 1);
        assert_eq!(projection.parts[1][0][1], 1);
        assert!(projection.group_gemv(columns));
        assert_eq!(projection.values[1 + 17 * rows], -2.0);
        assert!(!projection.group_gemv(columns - 1));
        projection.values[2] = 2.0 * crate::group::GEMV_OPERAND_BOUND;
        assert!(!projection.group_gemv(columns));
    }

    #[test]
    fn grouped_gemv_excludes_mapped_partitioned_copy_and_small_projections() {
        let (rows, columns) = (128, 256);
        let values = vec![0.5; rows * columns];
        let mut mapped = ProjectionRows::new(rows, false);
        let map: Vec<_> = (0..columns).rev().collect();
        mapped
            .matrix(0..rows, 0..columns, Some(&map), &values)
            .unwrap();
        assert!(!mapped.group_gemv(columns));
        let mut partitioned = ProjectionRows::new(rows, true);
        for start in [0, columns / 2] {
            partitioned
                .matrix(
                    0..rows,
                    start..start + columns / 2,
                    None,
                    &values[..rows * columns / 2],
                )
                .unwrap();
        }
        assert!(!partitioned.group_gemv(columns));
        let mut copy = ProjectionRows::new(rows, false);
        copy.copy(0..rows, 0..rows);
        assert!(!copy.group_gemv(rows));
        let mut small = ProjectionRows::new(2, false);
        small.matrix(0..2, 0..2, None, &[0.5; 4]).unwrap();
        assert!(!small.group_gemv(2));
    }
}
