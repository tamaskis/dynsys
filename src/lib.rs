//! [![github]](https://github.com/tamaskis/dynsys)&ensp;[![crates-io]](https://crates.io/crates/dynsys)&ensp;[![docs-rs]](https://docs.rs/dynsys)&ensp;[![mdbook]](https://tamaskis.github.io/dynsys/)
//!
//! [github]: https://img.shields.io/badge/github-8da0cb?style=for-the-badge&labelColor=555555&logo=github
//! [crates-io]: https://img.shields.io/badge/crates.io-fc8d62?style=for-the-badge&labelColor=555555&logo=rust
//! [docs-rs]: https://img.shields.io/badge/docs.rs-66c2a5?style=for-the-badge&labelColor=555555&logo=docs.rs
//! [mdbook]: https://img.shields.io/badge/mdbook-ffd92f?style=for-the-badge&labelColor=555555&logo=bookstack
//!
//! Modeling, control, and estimation of dynamic systems.
//!
//! Use `use dynsys::prelude::*;` to import the most commonly used types and traits.

// Linter setup.
#![warn(missing_docs, clippy::all, clippy::pedantic, clippy::cargo)]
#![deny(rustdoc::broken_intra_doc_links)]
#![allow(clippy::multiple_crate_versions)]

// Macros (must be declared before the modules that use them).
#[macro_use]
mod macros;

// Module declarations.
mod j;
pub mod prelude;
#[cfg(test)]
mod test_utils;
mod transfer_function;

// Re-exports.
pub use crate::j::j;
pub use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
pub use crate::transfer_function::c2d::c2d::c2d;
pub use crate::transfer_function::c2d::discretization_method::DiscretizationMethod;
pub use crate::transfer_function::polynomial::polynomial::Polynomial;
pub use crate::transfer_function::polynomial::roots_error::RootsError;
pub use crate::transfer_function::rational::rational::Rational;
pub use crate::transfer_function::time_domain::TimeDomain;
pub use crate::transfer_function::transfer_function::TransferFunction;
pub use crate::transfer_function::transfer_function_error::TransferFunctionError;
pub use crate::transfer_function::zpk::zpk::Zpk;
pub use num_complex::{Complex, Complex64};
