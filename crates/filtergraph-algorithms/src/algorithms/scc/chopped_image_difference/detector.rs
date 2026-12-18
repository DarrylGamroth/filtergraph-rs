//! Rolling fringed-minus-unfringed difference on a complete detector image.

use super::{
    ChoppedImageDifferenceError, ChoppedImageDifferencePlan, ChoppedImageDifferenceWorkspace,
};
use crate::{AlgorithmFormat, AlgorithmProcessResult, FormatError};
use alloc::{boxed::Box, string::String, vec};

/// Prepared detector shape and acquisition-aware rolling difference.
#[derive(Clone, Debug)]
pub struct ChoppedDetectorDifferencePlan {
    image_size: (usize, usize),
    pair: ChoppedImageDifferencePlan<f32>,
    input_validity: Box<[bool]>,
}

impl ChoppedDetectorDifferencePlan {
    /// Returns the acquisition-aware difference plan for the full detector ROI.
    pub fn difference_plan(&self) -> &ChoppedImageDifferencePlan<f32> {
        &self.pair
    }

    /// Metadata of the difference and pair status derived from the current exposure.
    pub fn output_metadata(sample: crate::SampleMetadata) -> crate::SampleMetadata {
        sample
            .with_trigger_state(None)
            .with_chopped_image_kind(None)
            .with_exposure_start(None)
            .with_reference_timestamp(None)
            .with_corrupted(false)
    }
}

/// Retained exposure and per-pixel validity for one detector stream.
#[derive(Clone, Debug)]
pub struct ChoppedDetectorDifferenceWorkspace {
    pair: ChoppedImageDifferenceWorkspace<f32>,
    output_validity: Box<[bool]>,
}

impl ChoppedDetectorDifferenceWorkspace {
    /// Drop the retained image while keeping the last admitted acquisition and duration.
    pub fn recover(&mut self) {
        self.pair.retained_kind = None;
        self.pair.discard();
    }
}

crate::filtergraph_algorithm! {
    /// Difference adjacent opposite-role optical exposures on the full detector ROI.
    ///
    /// See [`ChoppedDetectorDifferenceF32Configuration`] for preparation and coordinate
    /// conventions.
    pub ChoppedDetectorDifferenceF32 {
        label = "chopped-detector-difference-f32";
        /// Prepare [`ChoppedDetectorDifferenceF32`]. Keep the complete detector region in the
        /// input schema's pixel order. A completed pair uses fringed minus unfringed
        /// independent of acquisition order.
        configuration ChoppedDetectorDifferenceF32Configuration {
            /// Dimensions of a complete input image in pixels.
            image_size: (usize, usize) = GraphRebuild;
            /// Scientific schema identifier for input.
            input_schema: String = GraphRebuild;
        }
        plan = ChoppedDetectorDifferencePlan;
        workspace = ChoppedDetectorDifferenceWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            rows = plan.image_size.0;
            columns = plan.image_size.1;
        }
        inputs {
            image: f32 [rows, columns] = "image", schema = configuration.input_schema.as_str(),
                sample = image_sample, required_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"];
        }
        outputs {
            difference: f32 [rows, columns] = "difference", schema = crate::schemas::SCC_CHOPPED_IMAGE_DIFFERENCE_V1,
                produced_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];
            pair_status: u8 [1] = "pair-status", schema = crate::schemas::SCC_CHOPPED_DIFFERENCE_STATUS_V1,
                produced_sample_metadata = ["acquisition_identity", "exposure_duration_nanoseconds"];
        }
        prepare |configuration| {
            let (rows, columns) = configuration.image_size;
            // Validate the portable byte extent before allocating detector-sized history.
            let format = AlgorithmFormat::packed::<f32>(&[rows, columns], configuration.input_schema)?;
            let count = format.elements();
            let mut pair = ChoppedImageDifferencePlan::new(count).map_err(|_| FormatError::Dimension)?;
            pair.require_acquisition_identity = true;
            let workspace = ChoppedDetectorDifferenceWorkspace {
                pair: pair.workspace(),
                output_validity: vec![false; count].into_boxed_slice(),
            };
            Ok((ChoppedDetectorDifferencePlan {
                image_size: (rows, columns),
                pair,
                input_validity: vec![true; count].into_boxed_slice(),
            }, workspace))
        }
        prepare_error = FormatError;
        process |plan, workspace| {
            let sample = image_sample.ok_or(ChoppedImageDifferenceError::MetadataMissing)?;
            plan.pair.process_sample(
                &mut workspace.pair, sample,
                (image, &plan.input_validity),
                (difference, &mut workspace.output_validity, pair_status),
            )?;
            for (pixel, &valid) in difference.iter_mut().zip(&workspace.output_validity) {
                if !valid {
                    *pixel = f32::NAN;
                }
            }
            Ok(AlgorithmProcessResult::complete_with_metadata(
                ChoppedDetectorDifferencePlan::output_metadata(sample),
            ))
        }
        process_error = ChoppedImageDifferenceError;
        reset |_plan, workspace| { workspace.pair.reset(); }
    }
}
