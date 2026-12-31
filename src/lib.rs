//! [![github]](https://github.com/tamaskis/dynsys)&ensp;[![crates-io]](https://crates.io/crates/dynsys)&ensp;[![docs-rs]](https://docs.rs/dynsys)&ensp;[![mdbook]](https://tamaskis.github.io/dynsys/)
//!
//! [github]: https://img.shields.io/badge/github-8da0cb?style=for-the-badge&labelColor=555555&logo=github
//! [crates-io]: https://img.shields.io/badge/crates.io-fc8d62?style=for-the-badge&labelColor=555555&logo=rust
//! [docs-rs]: https://img.shields.io/badge/docs.rs-66c2a5?style=for-the-badge&labelColor=555555&logo=docs.rs
//! [mdbook]: https://img.shields.io/badge/mdbook-ffd92f?style=for-the-badge&labelColor=555555&logo=bookstack
//!
//! Modeling, control, and estimation of dynamic systems.

// Linter setup.
#![warn(missing_docs, clippy::all, clippy::pedantic, clippy::cargo)]
#![deny(rustdoc::broken_intra_doc_links)]
#![allow(clippy::multiple_crate_versions)]

// Module declarations.
mod polynomial;

// Re-exports.
pub use crate::polynomial::polynomial::Polynomial;
pub use crate::polynomial::roots::RootsError;
pub use num_complex::Complex;
