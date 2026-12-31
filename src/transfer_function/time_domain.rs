use crate::transfer_function::transfer_function_error::TransferFunctionError;
use num_complex::Complex64;

/// Time domain of a system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeDomain {
    /// Continuous time, where transfer functions are functions of the Laplace variable, `s`.
    Continuous,

    /// Discrete time, where transfer functions are functions of the z-transform variable, `z`.
    Discrete {
        /// Sample time, `T` \[s\].
        sample_time: f64,
    },
}

impl TimeDomain {
    /// Check that the sample time (if any) is valid.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the time domain is valid.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::InvalidSampleTime`] if the sample time is not positive and
    ///   finite.
    pub(super) fn validate(self) -> Result<(), TransferFunctionError> {
        match self {
            Self::Discrete { sample_time } if !(sample_time.is_finite() && sample_time > 0.0) => {
                Err(TransferFunctionError::InvalidSampleTime)
            }
            _ => Ok(()),
        }
    }

    /// Panic if another time domain is different from this one.
    ///
    /// # Arguments
    ///
    /// * `other` - Other time domain.
    ///
    /// # Panics
    ///
    /// If the time domains are different.
    pub(super) fn assert_same(self, other: Self) {
        assert!(
            self == other,
            "Transfer functions have different time domains: {self:?} and {other:?}."
        );
    }

    /// Check whether all poles are strictly inside the stable region.
    ///
    /// # Arguments
    ///
    /// * `poles` - Poles.
    ///
    /// # Returns
    ///
    /// `true` if all the poles are in the open left half-plane (continuous time) or the open unit
    /// disk (discrete time), `false` otherwise.
    pub(super) fn are_poles_stable(self, poles: &[Complex64]) -> bool {
        poles.iter().all(|p| match self {
            Self::Continuous => p.re < 0.0,
            Self::Discrete { .. } => p.norm() < 1.0,
        })
    }

    /// Get the point at which to evaluate a transfer function to get its frequency response.
    ///
    /// # Arguments
    ///
    /// * `omega` - Angular frequency, `ω` \[rad/s\].
    ///
    /// # Returns
    ///
    /// `jω` (continuous time) or `e^(jωT)` (discrete time).
    pub(super) fn frequency_point(self, omega: f64) -> Complex64 {
        match self {
            Self::Continuous => Complex64::new(0.0, omega),
            Self::Discrete { sample_time } => Complex64::cis(omega * sample_time),
        }
    }

    /// Get the name of the variable that transfer functions are a function of.
    ///
    /// # Returns
    ///
    /// `"s"` (continuous time) or `"z"` (discrete time).
    pub(super) fn variable(self) -> &'static str {
        match self {
            Self::Continuous => "s",
            Self::Discrete { .. } => "z",
        }
    }

    /// Get the point at which to evaluate a transfer function to get its DC gain.
    ///
    /// # Returns
    ///
    /// 0 (continuous time) or 1 (discrete time).
    pub(super) fn dc_point(self) -> f64 {
        match self {
            Self::Continuous => 0.0,
            Self::Discrete { .. } => 1.0,
        }
    }
}
