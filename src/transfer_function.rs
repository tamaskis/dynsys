// Module declarations.
pub(crate) mod backend_core;
mod bilinear;
mod compare_roots;
mod display;
pub(crate) mod divide;
mod exponent_of;
pub(crate) mod frequency_factors;
mod frequency_sample;
mod frequency_scan;
pub(crate) mod margins;
mod mul_exp2;
mod operations;
pub(crate) mod polynomial;
pub(crate) mod rational;
mod rescale;
mod scaled_coeffs;
mod scaled_complex;
pub(crate) mod time_domain;
mod token;
mod tracked_coeffs;
#[allow(clippy::module_inception)]
pub(crate) mod transfer_function;
pub(crate) mod transfer_function_backend;
pub(crate) mod transfer_function_error;
mod underflow;
pub(crate) mod zpk;
