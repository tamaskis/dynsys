use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// Error returned when a transfer function cannot be constructed or computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferFunctionError {
    /// The denominator is the zero polynomial.
    ZeroDenominator,

    /// The coefficients (either as provided or after dividing by the leading coefficient of the
    /// denominator), zeros, poles, or gain are infinite or NaN. This also includes values that are so
    /// small that losing them to underflow would change the transfer function completely.
    NonFinite,

    /// The sample time of a discrete-time system is not positive and finite.
    InvalidSampleTime,

    /// A complex zero or pole does not have a matching complex conjugate.
    UnpairedComplexRoot,

    /// The zeros or poles have to be solved for, but the eigenvalue solver did not converge.
    NoConvergence,
}

impl Display for TransferFunctionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroDenominator => "the denominator is zero",
            Self::NonFinite => "the transfer function has non-finite values",
            Self::InvalidSampleTime => "the sample time must be positive and finite",
            Self::UnpairedComplexRoot => "complex zeros and poles must be in conjugate pairs",
            Self::NoConvergence => "the eigenvalue solver did not converge",
        })
    }
}

impl Error for TransferFunctionError {}
