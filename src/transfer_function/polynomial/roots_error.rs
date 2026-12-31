use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// Error returned when the roots of a polynomial cannot be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootsError {
    /// The polynomial is the zero polynomial, so every number is a root.
    ZeroPolynomial,

    /// The polynomial has infinite or NaN coefficients, or its coefficients differ so much in
    /// magnitude that they overflow when normalized.
    NonFinite,

    /// The eigenvalue solver did not converge, or converged to values that are not even approximately
    /// roots of the polynomial.
    NoConvergence,
}

impl Display for RootsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroPolynomial => "every number is a root of the zero polynomial",
            Self::NonFinite => "the normalized polynomial coefficients are not finite",
            Self::NoConvergence => "the eigenvalue solver did not converge to the roots",
        })
    }
}

impl Error for RootsError {}
