#![feature(f16)]
#![no_std]
#![deny(unsafe_code, unsafe_op_in_unsafe_fn, unfulfilled_lint_expectations)]

mod array_statistics;
mod assembler;
mod biquad;
mod calibration_matrix;
mod calibration_probe;
mod centroid;
mod chopped_difference;
mod command_conditioning;
mod corrector_allocation;
mod coupled_surface;
mod curvature;
mod detector;
mod differential_pupils;
mod docrime;
mod exposure_mean;
mod group;
mod indexed_reconstruction;
mod mirror_offset;
mod mirror_projection;
mod ml_llowfs;
mod modal_correction;
mod modal_lqg;
mod optical_gain;
mod pdm_limits;
mod piston_correction;
mod progressive;
mod pseudo_open_loop;
mod pyramid;
mod pyramid_blocks;
mod pyramid_reconstruction;
mod reconstruction;
mod protected_compact;
mod scc_correction;
mod scc_pixel_residual;
mod scc_push_pull;
mod scc_spatial_carrier;
mod scc_weighted_reconstruction;
mod shack_hartmann_summary;
mod signed_calibration;
mod stroke_optimization;
mod temporal;
mod vector;
mod zernike;
