// Module declarations.
pub(crate) mod backend;
pub(crate) mod c2d;
mod display;
mod frequency_response;
mod numerics;
mod operations;
pub(crate) mod polynomial;
pub(crate) mod rational;
pub(crate) mod time_domain;
#[allow(clippy::module_inception)]
pub(crate) mod transfer_function;
pub(crate) mod transfer_function_error;
pub(crate) mod zpk;
