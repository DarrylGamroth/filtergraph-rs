//! Self-Coherent Camera image and calibration operations.
//!
//! Rolling and push-pull differences preserve the calibrated image unit; on
//! the canonical detector boundary that unit is PDE. Push-pull response does
//! not divide by probe amplitude. A later normalized response would therefore
//! use image-unit/probe-unit.

mod satellite_spots;
pub use satellite_spots::*;
mod chopped_image_difference;
mod push_pull_response;

pub use chopped_image_difference::{
    ChoppedDetectorDifferenceF32, ChoppedDetectorDifferenceF32Configuration,
    ChoppedDetectorDifferencePlan, ChoppedDetectorDifferenceWorkspace, ChoppedImageDifferenceError,
    ChoppedImageDifferenceF32, ChoppedImageDifferenceF32Configuration, ChoppedImageDifferenceInput,
    ChoppedImageDifferenceOutput, ChoppedImageDifferencePlan, ChoppedImageDifferencePlanError,
    ChoppedImageDifferenceStatus, ChoppedImageDifferenceWorkspace, ChoppedImageKind,
};
pub use push_pull_response::{
    SccPushPullImageKind, SccPushPullResponseError, SccPushPullResponseF32,
    SccPushPullResponseF32Configuration, SccPushPullResponseInput, SccPushPullResponsePlan,
    SccPushPullResponsePlanError, SccPushPullResponseWorkspace,
};

mod chopped_residual;
pub use chopped_residual::*;
mod pixel_residual;
pub use pixel_residual::*;

mod spatial_carrier_demodulation;
pub use spatial_carrier_demodulation::*;

mod weighted_regularized_reconstructor;
pub use weighted_regularized_reconstructor::*;
