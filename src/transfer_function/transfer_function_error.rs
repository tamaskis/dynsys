use crate::transfer_function::polynomial::roots_error::RootsError;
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

    /// The transfer function has to be in continuous time, but is in discrete time.
    NotContinuous,

    /// The prewarp frequency is not between 0 and the Nyquist frequency (both exclusive).
    InvalidPrewarpFrequency,

    /// The transfer function has to be proper, but has more zeros than poles.
    Improper,

    /// A complex zero or pole does not have a matching complex conjugate.
    UnpairedComplexRoot,

    /// The zeros or poles have to be solved for, but the eigenvalue solver did not converge.
    NoConvergence,
}

impl TransferFunctionError {
    /// Convert an error of the root finder.
    ///
    /// # Arguments
    ///
    /// * `error` - Error of the root finder.
    ///
    /// # Returns
    ///
    /// Equivalent error for a transfer function. The roots of the zero polynomial are reported as
    /// [`TransferFunctionError::NonFinite`], so the caller should handle that case separately.
    pub(super) fn from_roots_error(error: RootsError) -> Self {
        match error {
            RootsError::NoConvergence => Self::NoConvergence,
            RootsError::NonFinite | RootsError::ZeroPolynomial => Self::NonFinite,
        }
    }
}

impl Display for TransferFunctionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroDenominator => "the denominator is zero",
            Self::NonFinite => "the transfer function has non-finite values",
            Self::InvalidSampleTime => "the sample time must be positive and finite",
            Self::NotContinuous => "the transfer function must be in continuous time",
            Self::Improper => "the transfer function must be proper",
            Self::InvalidPrewarpFrequency => {
                "the prewarp frequency must be between 0 and the Nyquist frequency"
            }
            Self::UnpairedComplexRoot => "complex zeros and poles must be in conjugate pairs",
            Self::NoConvergence => "the eigenvalue solver did not converge",
        })
    }
}

impl Error for TransferFunctionError {}
