use crate::transfer_function::transfer_function_error::TransferFunctionError;
use std::f64::consts::PI;

/// Substitution that converts a continuous-time transfer function to discrete time.
///
/// Every [`DiscretizationMethod`] except for the zero-order hold has the form
///
/// ```text
///     c(z - 1)
/// s = ────────
///      az + b
/// ```
///
/// [`DiscretizationMethod`]: crate::DiscretizationMethod
pub struct Substitution {
    /// Factor in the numerator, `c`.
    pub(crate) c: f64,

    /// Coefficient of `z` in the denominator, `a` (either 0 or 1).
    pub(crate) a: f64,

    /// Constant term of the denominator, `b` (either 0 or 1).
    pub(crate) b: f64,
}

impl Substitution {
    /// Construct the substitution for the forward Euler method.
    ///
    /// # Arguments
    ///
    /// * `sample_time` - Sample time, `T` \[s\]. This must be positive and finite.
    ///
    /// # Returns
    ///
    /// Substitution, `s = (z - 1) / T`.
    pub(crate) fn forward_euler(sample_time: f64) -> Self {
        Self {
            c: 1.0 / sample_time,
            a: 0.0,
            b: 1.0,
        }
    }

    /// Construct the substitution for the backward Euler method.
    ///
    /// # Arguments
    ///
    /// * `sample_time` - Sample time, `T` \[s\]. This must be positive and finite.
    ///
    /// # Returns
    ///
    /// Substitution, `s = (z - 1) / (Tz)`.
    pub(crate) fn backward_euler(sample_time: f64) -> Self {
        Self {
            c: 1.0 / sample_time,
            a: 1.0,
            b: 0.0,
        }
    }

    /// Construct the substitution for Tustin's method.
    ///
    /// # Arguments
    ///
    /// * `sample_time` - Sample time, `T` \[s\]. This must be positive and finite.
    /// * `prewarp_frequency` - Angular frequency at which the frequency response is preserved, `ω`
    ///   \[rad/s\]. Defaults to no prewarping.
    ///
    /// # Returns
    ///
    /// Substitution, `s = c(z - 1) / (z + 1)`, where `c = ω / tan(ωT/2)`, or `c = 2/T` without
    /// prewarping.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::InvalidPrewarpFrequency`] if the prewarp frequency is not between
    ///   0 and the Nyquist frequency.
    pub(crate) fn tustin(
        sample_time: f64,
        prewarp_frequency: Option<f64>,
    ) -> Result<Self, TransferFunctionError> {
        // Compute the factor in the numerator.
        let c = if let Some(omega) = prewarp_frequency {
            // The prewarp frequency must be below the Nyquist frequency.
            //  --> Note: This also rejects NaN.
            let angle = omega * sample_time;
            if !(angle > 0.0 && angle < PI) {
                return Err(TransferFunctionError::InvalidPrewarpFrequency);
            }
            omega / (0.5 * angle).tan()
        } else {
            2.0 / sample_time
        };

        // Return the result.
        Ok(Self { c, a: 1.0, b: 1.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numtest::*;

    #[test]
    fn test_substitution_prewarp() {
        // With ωT/2 = π/4, c = ω.
        let substitution = Substitution::tustin(0.5, Some(PI)).unwrap();
        assert_equal_to_decimal!(substitution.c, PI, 15);
    }

    #[test]
    fn test_substitution_invalid_prewarp_frequency() {
        // The Nyquist frequency is π/0.5 = 2π.
        for omega in [0.0, -1.0, 2.0 * PI, 10.0, f64::INFINITY, f64::NAN] {
            assert_eq!(
                Substitution::tustin(0.5, Some(omega)).err(),
                Some(TransferFunctionError::InvalidPrewarpFrequency)
            );
        }
    }
}
