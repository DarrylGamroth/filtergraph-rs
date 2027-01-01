//! Device-resident centroid measurements over calibrated detector regions.

use cuda_core::{
    DeviceCopy,
    bytemuck::{Pod, cast_slice},
};
use filtergraph_algorithms::PixelCalibrationPlan;
use filtergraph_algorithms::{
    AlgorithmProcessResult, AlgorithmProperties, CenterOfGravityPlan, ProcessError,
    PropertyAssignment, RegionExtractionPlan, ShackHartmannImagePlan,
    ShackHartmannWeightedCentroidPlan, WeightedCenterOfGravityPlan,
};

use super::{Arguments, Bindings, PublishedParameter, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, kernel_slice, parameter_buffer, write_parameter},
    graph::byte_extent,
};

/// Prepared Float32 center of gravity of one selected-pixel vector.
pub type CudaCenterOfGravity = CudaCentroid<CenterOfGravityPlan<f32>>;

/// Prepared weighted Float32 center of gravity of one selected-pixel vector.
pub type CudaWeightedCenterOfGravity = CudaCentroid<WeightedCenterOfGravityPlan>;

/// Prepared unweighted Float32 centroids of rectangular detector subapertures.
pub type CudaShackHartmannImage = CudaCentroid<ShackHartmannImagePlan<f32>>;

/// Prepared weighted Float32 centroids of rectangular subapertures in a detector image.
pub type CudaShackHartmannWeightedCentroid = CudaCentroid<ShackHartmannWeightedCentroidPlan>;

/// Device-resident centroid measurement with separately published offset, flux and validity ports.
pub struct CudaCentroid<P, I = f32> {
    replay: ResidentVector<Buffers<I>>,
    plan: PublishedParameter<P>,
}

struct Geometry {
    rows: u32,
    columns: u32,
    row_stride: u32,
    allow_input_padding: bool,
}

struct Buffers<I = f32> {
    input: DeviceBuffer<I>,
    pixels: Option<[DeviceBuffer<f32>; 2]>,
    origins: DeviceBuffer<u32>,
    coordinates: DeviceBuffer<[f32; 2]>,
    calibration: DeviceBuffer<[f32; 4]>,
    weights: DeviceBuffer<f32>,
    partials: Option<DeviceBuffer<[f32; 6]>>,
    lanes_per_region: usize,
    active: DeviceBuffer<u8>,
    flux: [DeviceBuffer<f32>; 2],
    validity: [DeviceBuffer<u8>; 2],
    geometry: Geometry,
    summary: Option<[DeviceBuffer<f32>; 2]>,
}

impl<I> Bindings for Buffers<I> {
    const CHECK_STATUS: bool = false;

    fn launch_lanes(&self) -> Option<usize> {
        Some(self.calibration.len() * self.lanes_per_region)
    }

    fn companion_blocks(&self) -> u32 {
        // The partial kernel computes one tile per complete warp.
        self.partials
            .as_ref()
            .map_or(1, |p| (p.len() as u32).div_ceil(8))
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Arguments {
        if let Some(partials) = &self.partials {
            return Arguments {
                slices: vec![
                    slice(&self.input),
                    slice(&self.coordinates),
                    slice(&self.calibration),
                    slice(partials),
                ],
                scalars: vec![],
            };
        }
        let summary = self
            .summary
            .as_ref()
            .expect("summary enabled at preparation");
        super::shack_hartmann_summary::summary_arguments(
            output,
            &self.flux[slot],
            &self.validity[slot],
            &summary[slot],
        )
    }

    fn arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let mut slices = vec![slice(&self.input)];
        if let Some([flat, background]) = &self.pixels {
            slices.extend([slice(flat), slice(background)]);
        }
        slices.extend([
            slice(&self.origins),
            slice(&self.coordinates),
            slice(&self.calibration),
            self.partials
                .as_ref()
                .map_or_else(|| slice(&self.weights), slice),
            slice(&self.active),
            kernel_slice::<[f32; 2]>(output.cu_deviceptr(), (output.len() / 2) as u64),
            slice(&self.flux[slot]),
            slice(&self.validity[slot]),
        ]);
        Arguments {
            slices,
            scalars: vec![
                self.geometry.rows,
                self.geometry.columns,
                self.geometry.row_stride,
            ],
        }
    }
}

struct Calibration<'a> {
    origins: &'a [u32],
    coordinates: &'a [[f32; 2]],
    reference_and_thresholds: &'a [[f32; 4]],
    weights: &'a [f32],
    active: &'a [u8],
}

#[derive(Clone, Copy)]
enum Reduction {
    Ordered,
    Guarded,
    Summary,
}

fn prepare<I: DeviceCopy>(
    device: usize,
    input_len: usize,
    geometry: Geometry,
    calibration: Calibration<'_>,
    reduction: Reduction,
    pixels: Option<&PixelCalibrationPlan<f32, u16>>,
) -> Result<ResidentVector<Buffers<I>>, Error> {
    let regions = calibration.origins.len();
    byte_extent::<[f32; 4]>(regions)?;
    byte_extent::<[f32; 2]>(calibration.coordinates.len())?;
    let with_summary = matches!(reduction, Reduction::Summary);
    let parallel = matches!(reduction, Reduction::Guarded) && (4096..=65536).contains(&input_len);
    let (largest_input_or_auxiliary_port, companion) = if parallel {
        (
            input_len,
            Some(super::Companion::Before("centroid_partials_f32")),
        )
    } else if with_summary {
        filtergraph_algorithms::ShackHartmannSummaryPlan::new(regions)?;
        (
            input_len.max(8),
            Some(super::Companion::After(
                super::shack_hartmann_summary::KERNEL,
            )),
        )
    } else {
        (input_len, None)
    };
    // Preserve the ordered unweighted sum, including for large single-centroid
    // sensors. Weighted windows retain fused moment updates.
    let (kernel, lanes_per_region) = if pixels.is_some() {
        if !calibration.weights.is_empty() {
            return Err(Error::Invalid("raw calibrated windows must be unweighted"));
        }
        (("calibrated_centroid_u16", 32), 32usize)
    } else if geometry.row_stride != 0 && calibration.coordinates.len() >= 128 {
        // Once a window fills a tile, share the raw detector's warp-wide
        // staging and detector-order sums even with a materialized image.
        (("window_centroid_f32", 32), 32)
    } else if regions == 1
        && calibration.weights.is_empty()
        && calibration.coordinates.len() >= 32
        && geometry.row_stride == 0
        && calibration.origins == [0]
        && input_len == calibration.coordinates.len()
    {
        if parallel {
            (("guarded_centroid_f32", 32), 32)
        } else {
            (("ordered_centroid_f32", 256), 256)
        }
    } else {
        (("centroid_f32", crate::graph::operations::THREADS), 1)
    };
    let extent = largest_input_or_auxiliary_port.max(
        regions
            .checked_mul(lanes_per_region)
            .ok_or(Error::Invalid("window grid overflow"))?,
    );
    ResidentVector::capture(
        device,
        extent,
        2 * regions,
        kernel,
        companion,
        None,
        |stream, _| {
            Ok(Buffers {
                lanes_per_region,
                input: DeviceBuffer::zeroed(stream, input_len)?,
                pixels: if let Some(plan) = pixels {
                    let (flat, background): (&[f32], &[f32]) = if plan.is_neutral() {
                        (&[], &[])
                    } else {
                        (plan.flat(), plan.background())
                    };
                    Some([
                        parameter_buffer(stream, flat)?,
                        parameter_buffer(stream, background)?,
                    ])
                } else {
                    None
                },
                origins: parameter_buffer(stream, calibration.origins)?,
                coordinates: parameter_buffer(stream, calibration.coordinates)?,
                calibration: parameter_buffer(stream, calibration.reference_and_thresholds)?,
                weights: parameter_buffer(stream, calibration.weights)?,
                partials: parallel
                    .then(|| DeviceBuffer::zeroed(stream, input_len.div_ceil(256)))
                    .transpose()?,
                active: parameter_buffer(stream, calibration.active)?,
                flux: [
                    DeviceBuffer::zeroed(stream, regions)?,
                    DeviceBuffer::zeroed(stream, regions)?,
                ],
                validity: [
                    DeviceBuffer::zeroed(stream, regions)?,
                    DeviceBuffer::zeroed(stream, regions)?,
                ],
                geometry,
                summary: if with_summary {
                    Some([
                        DeviceBuffer::zeroed(stream, 8)?,
                        DeviceBuffer::zeroed(stream, 8)?,
                    ])
                } else {
                    None
                },
            })
        },
    )
}

fn prepare_selected_region(
    device: usize,
    coordinates: &[[f32; 2]],
    calibration: [f32; 4],
    weights: &[f32],
    reduction: Reduction,
) -> Result<ResidentVector<Buffers>, Error> {
    let count = coordinates.len();
    byte_extent::<f32>(count)?;
    let geometry = Geometry {
        rows: 1,
        columns: count as u32,
        row_stride: 0,
        allow_input_padding: false,
    };
    prepare(
        device,
        count,
        geometry,
        Calibration {
            origins: &[0],
            coordinates,
            reference_and_thresholds: &[calibration],
            weights,
            active: &[1],
        },
        reduction,
        None,
    )
}

fn output_extent(expected: usize, actual: usize) -> Error {
    ProcessError::OutputExtent { expected, actual }.into()
}

pub(super) fn coordinates(x: &[f32], y: &[f32]) -> Vec<[f32; 2]> {
    x.iter().zip(y).map(|(&x, &y)| [x, y]).collect()
}

fn calibration(reference: [f32; 2], pixel: Option<f32>, flux: f32) -> [f32; 4] {
    // Every finite pixel passes when thresholding is disabled.
    [
        reference[0],
        reference[1],
        pixel.unwrap_or(f32::NEG_INFINITY),
        flux,
    ]
}

fn origins(regions: &RegionExtractionPlan<f32>) -> Vec<u32> {
    // Geometry validates every origin and the caller bounds the input byte extent.
    regions
        .origins()
        .iter()
        .map(|&(row, col)| (regions.first_pixel() + row * regions.row_stride() + col) as u32)
        .collect()
}

pub(super) fn region_calibration(plan: &ShackHartmannImagePlan<f32>) -> Vec<[f32; 4]> {
    let measurement = plan.measurement();
    measurement
        .reference_slopes()
        .as_chunks::<2>()
        .0
        .iter()
        .zip(measurement.pixel_thresholds())
        .zip(measurement.flux_thresholds())
        .map(|((reference, &pixel), &flux)| {
            calibration([reference[0], reference[1]], Some(pixel), flux)
        })
        .collect()
}

impl CudaCenterOfGravity {
    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        let mut step = self.centroid_step(phase)?;
        step.validity = Some(slice(&self.replay.prepared.buffers.validity[phase.slot]));
        Ok(step)
    }

    /// Prepare the detector coordinates and scalar properties.
    pub fn new(device: usize, plan: &CenterOfGravityPlan<f32>) -> Result<Self, Error> {
        Self::with_reduction(device, plan, Reduction::Ordered)
    }

    /// Use a parallel FP32 reduction for 4,096 through 65,536 samples.
    /// A device guard replays ambiguous validity decisions in detector order.
    /// Away from the guard, moments and flux can round differently from [Self::new].
    pub fn with_parallel_reduction(
        device: usize,
        plan: &CenterOfGravityPlan<f32>,
    ) -> Result<Self, Error> {
        Self::with_reduction(device, plan, Reduction::Guarded)
    }

    fn with_reduction(
        device: usize,
        plan: &CenterOfGravityPlan<f32>,
        reduction: Reduction,
    ) -> Result<Self, Error> {
        let coordinates = coordinates(plan.x_coordinates(), plan.y_coordinates());
        let calibration = calibration(
            plan.reference_centroid(),
            plan.pixel_threshold(),
            plan.flux_threshold(),
        );
        Ok(Self {
            replay: prepare_selected_region(device, &coordinates, calibration, &[], reduction)?,
            plan: PublishedParameter::new(plan.clone()),
        })
    }

    /// Adopt finite pair-interleaved X/Y coordinates in selected-pixel order.
    pub fn replace_coordinates(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(
            |plan| Ok(plan.with_pair_interleaved_coordinates(values)?),
            |buffers, _| write_parameter(&buffers.coordinates, cast_slice(values)),
        )
    }

    /// Validate and adopt a complete runtime property transaction.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replace(
            |plan| Ok(plan.prepare_properties(assignments)?),
            |buffers, plan| {
                write_parameter(
                    &buffers.calibration,
                    &[calibration(
                        plan.reference_centroid(),
                        plan.pixel_threshold(),
                        plan.flux_threshold(),
                    )],
                )
            },
        )
    }

    /// Read-only Float32 X/Y centroid offset in the last published measurement.
    pub fn centroid_offset_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the published X/Y centroid offset.
    pub fn download_centroid_offset(&mut self, values: &mut [f32; 2]) -> Result<(), Error> {
        self.download_offsets(values)
    }
}

impl CudaWeightedCenterOfGravity {
    /// Prepare the detector coordinates, dimensionless weights, and scalar properties.
    pub fn new(device: usize, plan: &WeightedCenterOfGravityPlan) -> Result<Self, Error> {
        let coordinates = coordinates(plan.x_coordinates(), plan.y_coordinates());
        let calibration = calibration(
            plan.reference_centroid(),
            plan.pixel_threshold(),
            plan.flux_threshold(),
        );
        Ok(Self {
            replay: prepare_selected_region(
                device,
                &coordinates,
                calibration,
                plan.weights(),
                Reduction::Ordered,
            )?,
            plan: PublishedParameter::new(plan.clone()),
        })
    }

    /// Adopt finite pair-interleaved X/Y coordinates in selected-pixel order.
    pub fn replace_coordinates(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(
            |plan| Ok(plan.with_pair_interleaved_coordinates(values)?),
            |buffers, _| write_parameter(&buffers.coordinates, cast_slice(values)),
        )
    }

    /// Adopt one finite nonnegative unnormalized weight per selected pixel.
    pub fn replace_weights(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(
            |plan| Ok(plan.with_weights(values)?),
            |buffers, _| write_parameter(&buffers.weights, values),
        )
    }

    /// Validate and adopt a complete runtime property transaction.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replace(
            |plan| Ok(plan.prepare_properties(assignments)?),
            |buffers, plan| {
                write_parameter(
                    &buffers.calibration,
                    &[calibration(
                        plan.reference_centroid(),
                        plan.pixel_threshold(),
                        plan.flux_threshold(),
                    )],
                )
            },
        )
    }

    /// Read-only Float32 X/Y centroid offset in the last published measurement.
    pub fn centroid_offset_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the published X/Y centroid offset.
    pub fn download_centroid_offset(&mut self, values: &mut [f32; 2]) -> Result<(), Error> {
        self.download_offsets(values)
    }
}

// Both declarations use the same detector geometry and five calibration ports.
pub(super) trait ImagePlan: Clone {
    fn image_plan(&self) -> &ShackHartmannImagePlan<f32>;
    fn weights_for_upload(&self) -> Result<Vec<f32>, Error> {
        Ok(Vec::new())
    }
}

impl ImagePlan for ShackHartmannImagePlan<f32> {
    fn image_plan(&self) -> &Self {
        self
    }
}

impl ImagePlan for ShackHartmannWeightedCentroidPlan {
    fn image_plan(&self) -> &ShackHartmannImagePlan<f32> {
        self.sensing()
    }

    fn weights_for_upload(&self) -> Result<Vec<f32>, Error> {
        let regions = self.sensing().regions().len();
        let pixels = self.sensing().measurement().pixel_count();
        byte_extent::<f32>(
            regions
                .checked_mul(pixels)
                .ok_or(Error::Invalid("Shack-Hartmann weight extent overflow"))?,
        )?;
        Ok((0..regions)
            .flat_map(|region| self.weights(region).unwrap().iter().copied())
            .collect())
    }
}

fn prepare_image<P: ImagePlan, I: DeviceCopy>(
    device: usize,
    plan: &P,
    with_summary: bool,
    pixels: Option<&PixelCalibrationPlan<f32, u16>>,
) -> Result<CudaCentroid<P, I>, Error> {
    let image = plan.image_plan();
    let regions = image.regions();
    let input_len = pixels.map_or(regions.image_extent(), PixelCalibrationPlan::len);
    let (rows, columns) = regions.region_size();
    let measurement = image.measurement();
    byte_extent::<f32>(input_len)?;
    let geometry = Geometry {
        rows: rows as u32,
        columns: columns as u32,
        row_stride: if rows == 1 {
            0
        } else {
            regions.row_stride() as u32
        },
        allow_input_padding: pixels.is_none(),
    };
    let replay = prepare(
        device,
        input_len,
        geometry,
        Calibration {
            origins: &origins(regions),
            coordinates: &coordinates(measurement.x_coordinates(), measurement.y_coordinates()),
            reference_and_thresholds: &region_calibration(image),
            weights: &plan.weights_for_upload()?,
            active: cast_slice(measurement.active()),
        },
        if with_summary {
            Reduction::Summary
        } else {
            Reduction::Ordered
        },
        pixels,
    )?;
    Ok(CudaCentroid {
        replay,
        plan: PublishedParameter::new(plan.clone()),
    })
}

macro_rules! image_centroid {
    ($graph:ty, $plan:ty) => {
        impl $graph {
            /// Prepare one ordered measurement per detector subaperture.
            pub fn new(device: usize, plan: &$plan) -> Result<Self, Error> {
                prepare_image(device, plan, false, None)
            }
            /// Capture subaperture centroids and their summary in one graph.
            pub fn with_summary(device: usize, plan: &$plan) -> Result<Self, Error> {
                prepare_image(device, plan, true, None)
            }
            /// Read-only address of the last complete diagnostic from a graph prepared with
            /// `with_summary`. Refresh after replay and complete reads before replay or destruction.
            pub fn summary_device_address(&self) -> Result<u64, Error> {
                let slot = self.replay.published_slot()?;
                let summary =
                    self.replay
                        .prepared
                        .buffers
                        .summary
                        .as_ref()
                        .ok_or(Error::Invalid(
                            "centroid graph was prepared without a summary",
                        ))?;
                Ok(summary[slot].cu_deviceptr())
            }

            /// Download the optional eight-field diagnostic.
            pub fn download_summary(&mut self, values: &mut [f32]) -> Result<(), Error> {
                let address = self.summary_device_address()?;
                let extent_error = output_extent(8, values.len());
                self.replay.download(address, 8, values, extent_error)
            }

            /// Adopt zero-based, pair-interleaved detector row and column origins.
            pub fn replace_subaperture_origins(&mut self, values: &[u32]) -> Result<(), Error> {
                self.replace(
                    |plan| Ok(plan.with_u32_subaperture_origins(values)?),
                    |buffers, plan| {
                        write_parameter(&buffers.origins, &origins(plan.image_plan().regions()))
                    },
                )
            }

            /// Adopt pair-interleaved X/Y coordinates shared across subapertures.
            pub fn replace_coordinates(&mut self, values: &[f32]) -> Result<(), Error> {
                self.replace(
                    |plan| Ok(plan.with_pair_interleaved_coordinates(values)?),
                    |buffers, _| write_parameter(&buffers.coordinates, cast_slice(values)),
                )
            }

            /// Adopt pair-interleaved reference X/Y slopes.
            pub fn replace_reference_slopes(&mut self, values: &[f32]) -> Result<(), Error> {
                self.replace(
                    |plan| Ok(plan.with_reference_slopes(values)?),
                    |buffers, plan| {
                        write_parameter(
                            &buffers.calibration,
                            &region_calibration(plan.image_plan()),
                        )
                    },
                )
            }

            /// Adopt pair-interleaved pixel and flux thresholds for each subaperture.
            pub fn replace_thresholds(&mut self, values: &[f32]) -> Result<(), Error> {
                self.replace(
                    |plan| Ok(plan.with_pair_interleaved_thresholds(values)?),
                    |buffers, plan| {
                        write_parameter(
                            &buffers.calibration,
                            &region_calibration(plan.image_plan()),
                        )
                    },
                )
            }

            /// Adopt the active mask. Inactive subapertures keep their measured flux and validity.
            pub fn replace_active(&mut self, values: &[bool]) -> Result<(), Error> {
                self.replace(
                    |plan| Ok(plan.with_active(values)?),
                    |buffers, _| write_parameter(&buffers.active, cast_slice(values)),
                )
            }

            /// Read-only pair-interleaved Float32 X/Y slopes in the last published image measurement.
            pub fn slopes_device_address(&self) -> Result<u64, Error> {
                self.replay.output_device_address()
            }

            /// Download pair-interleaved Float32 X/Y subaperture slopes.
            pub fn download_slopes(&mut self, values: &mut [f32]) -> Result<(), Error> {
                self.download_offsets(values)
            }
        }
    };
}
image_centroid!(CudaShackHartmannImage, ShackHartmannImagePlan<f32>);
image_centroid!(
    CudaShackHartmannWeightedCentroid,
    ShackHartmannWeightedCentroidPlan
);

impl CudaShackHartmannWeightedCentroid {
    /// Adopt one row-major dimensionless weight bank in subaperture, selected-pixel order.
    pub fn replace_weights(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(
            |plan| Ok(plan.with_weights(values)?),
            |buffers, _| write_parameter(&buffers.weights, values),
        )
    }
}

/// Raw UInt16 input with calibration performed at each centroid window load.
pub type CudaCalibratedShackHartmannImage = CudaCentroid<ShackHartmannImagePlan<f32>, u16>;

impl<P, I: DeviceCopy> CudaCentroid<P, I> {
    fn centroid_step(&self, phase: crate::group::Phase) -> Result<crate::group::Step<'_>, Error> {
        self.replay.ensure_healthy()?;
        let p = &*self.replay.prepared;
        let slot = phase.slot;
        let output = &p.outputs[slot];
        let mut step = crate::group::Step::new(&p.stream, slice(&p.buffers.input), slice(output));
        if let Some(super::Companion::Before(kernel)) = &p.companion {
            step.kernels.push((
                kernel,
                super::Grid::standard(p.buffers.companion_blocks()),
                p.buffers.companion_arguments(slot, None, output, &p.status),
            ));
        }
        step.kernels.push((
            &p.function,
            p.grid,
            p.buffers.arguments(slot, None, output, &p.status),
        ));
        Ok(step)
    }
}

impl CudaCalibratedShackHartmannImage {
    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.centroid_step(phase)
    }

    /// Capture immutable raw calibration in the image plan's detector layout.
    /// Prepare a new capture when either calibration plane changes.
    pub fn new(
        device: usize,
        plan: &ShackHartmannImagePlan<f32>,
        calibration: &PixelCalibrationPlan<f32, u16>,
    ) -> Result<Self, Error> {
        let expected = plan.regions().image_extent();
        if calibration.len() < expected {
            return Err(ProcessError::InputExtent {
                expected,
                actual: calibration.len(),
            }
            .into());
        }
        prepare_image(device, plan, false, Some(calibration))
    }

    /// Read-only interleaved slopes of the most recent successful frame.
    pub fn slopes_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the interleaved slopes without materializing a calibrated image.
    pub fn download_slopes(&mut self, values: &mut [f32]) -> Result<(), Error> {
        self.download_offsets(values)
    }
}

impl<P, I: Pod> CudaCentroid<P, I> {
    /// Borrow the adopted CPU calibration plan.
    pub fn plan(&self) -> &P {
        self.plan.adopted()
    }

    /// Borrow the exact calibration used in the last published measurement.
    pub fn published_plan(&self) -> Option<&P> {
        self.plan.published()
    }

    fn replace(
        &mut self,
        update: impl FnOnce(&P) -> Result<P, Error>,
        upload: impl FnOnce(&Buffers<I>, &P) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = update(self.plan.adopted())?;
        let transfer = upload(&self.replay.prepared.buffers, &next);
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.plan.adopt(next);
        Ok(())
    }

    /// Fixed writable device address in the prepared device's primary CUDA context.
    /// Complete external writes before replay, host upload or destruction. After a
    /// driver failure, establish quiescence before reusing any device address.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete image or selected-pixel vector in the prepared input layout.
    pub fn upload_input(&mut self, input: &[I]) -> Result<(), Error> {
        let expected = self.replay.prepared.buffers.input.len();
        let input = if self.replay.prepared.buffers.geometry.allow_input_padding {
            &input[..input.len().min(expected)]
        } else {
            input
        };
        self.replay.upload_operand(
            |b| &b.input,
            input,
            ProcessError::InputExtent {
                expected,
                actual: input.len(),
            }
            .into(),
        )
    }

    /// Publish offsets, flux, and validity together. Invalid measurements publish zero offsets.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|_| None)?;
        self.plan.publish();
        Ok(result)
    }

    /// Read-only Float32 flux port. Reacquire its address after each replay.
    /// Finish external reads before replay or destruction.
    pub fn flux_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.flux[slot].cu_deviceptr())
    }

    /// Read-only validity port, with one byte (0 or 1) per measurement.
    /// Reacquire its address after replay. Finish external reads before replay or destruction.
    pub fn validity_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.validity[slot].cu_deviceptr())
    }

    /// Download the published Float32 flux port.
    pub fn download_flux(&mut self, values: &mut [f32]) -> Result<(), Error> {
        let error = output_extent(self.replay.extent() / 2, values.len());
        self.replay
            .download_port(|b, slot| &b.flux[slot], values, error)
    }

    /// Download the published validity port as canonical Boolean bytes (zero or one).
    pub fn download_validity(&mut self, values: &mut [u8]) -> Result<(), Error> {
        let error = output_extent(self.replay.extent() / 2, values.len());
        self.replay
            .download_port(|b, slot| &b.validity[slot], values, error)
    }

    fn download_offsets(&mut self, values: &mut [f32]) -> Result<(), Error> {
        let error = output_extent(self.replay.extent(), values.len());
        self.replay.download_output(values, error)
    }

    /// Retain adopted calibration and the last publication. Centroiding has no temporal state.
    pub fn reset(&mut self) {}
}

impl CudaShackHartmannImage {
    /// Publish slopes, flux and byte validity without host payload transfers.
    pub(crate) fn process_device(&mut self, io: &crate::DeviceFrame<'_>) -> Result<(), Error> {
        let p = &self.replay.prepared;
        let bytes = 4 * p.buffers.input.len();
        let input = if p.buffers.geometry.allow_input_padding && io.input_bytes().is_multiple_of(4)
        {
            bytes.max(io.input_bytes() as usize)
        } else {
            bytes
        };
        io.check(
            &p.stream,
            &[input],
            &[
                4 * p.outputs[0].len(),
                4 * p.buffers.flux[0].len(),
                p.buffers.validity[0].len(),
            ],
        )?;
        io.load(0, &p.buffers.input)?;
        io.wait()?;
        self.process()?;
        io.publish(0, self.slopes_device_address()?)?;
        io.publish(1, self.flux_device_address()?)?;
        io.publish(2, self.validity_device_address()?)
    }
}
