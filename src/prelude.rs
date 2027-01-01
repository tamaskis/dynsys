//! Commonly used types and traits.
//!
//! # Example
//!
//! ```
//! use numtest::*;
//!
//! use dynsys::prelude::*;
//!
//! // G(s) = 10 / (s + 2)
//! let g = TransferFunction::from_num_den_continuous(
//!     Polynomial::constant(10.0),
//!     Polynomial::from_descending(&[1.0, 2.0]),
//! )?;
//!
//! // Compute the DC gain.
//! assert_equal_to_decimal!(g.dc_gain(), 5.0, 15);
//! assert_eq!(g.is_stable(), Ok(true));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub use crate::{
    Complex, Complex64, DiscretizationMethod, Polynomial, Rational, TimeDomain, TransferFunction,
    TransferFunctionBackend, Zpk, c2d,
};
