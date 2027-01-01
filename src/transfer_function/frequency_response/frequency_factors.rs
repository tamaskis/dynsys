use crate::transfer_function::polynomial::polynomial::Polynomial;

/// Factors of the frequency response of a transfer function.
///
/// These are polynomials in a variable `w`, which is on the imaginary axis at every frequency. In
/// continuous time, `w = s`. In discrete time, `w` is defined by the bilinear transform,
/// `z = (1 + w) / (1 - w)`, and both the numerator and denominator are multiplied by
/// `(1 - w)ⁿ`, where `n` is the larger of the degrees of
/// the numerator and denominator of the transfer function.
///
/// The factors are kept separate so that they can be scaled before they are multiplied together,
/// since the coefficients of their product could overflow.
pub struct FrequencyFactors {
    /// Factors of the numerator, `N(w)`.
    pub num: Vec<FrequencyFactor>,

    /// Factors of the denominator, `D(w)`.
    pub den: Vec<FrequencyFactor>,

    /// Numerator and denominator in terms of `z`, if the transfer function is defined by their
    /// coefficients. The bilinear transform can make the factors much less accurate than these.
    pub z_form: Option<(Polynomial, Polynomial)>,
}

/// Single factor of the frequency response of a transfer function.
#[derive(Clone)]
pub struct FrequencyFactor {
    /// Factor, as a polynomial in `w`.
    pub polynomial: Polynomial,

    /// Polynomial whose (nonnegative) coefficients are the scale of the errors in the coefficients
    /// of `polynomial`.
    ///
    /// The error of each coefficient is on the order of the machine epsilon multiplied by its
    /// scale. This includes the effect of rounding the coefficients, zeros, and poles of the
    /// transfer function itself. In discrete time, the scale can be much larger than the
    /// coefficient, since the bilinear transform subtracts numbers that are almost equal.
    pub error_scale: Polynomial,
}

impl FrequencyFactor {
    /// Construct a factor whose coefficients are all accurate to (almost) machine precision.
    ///
    /// # Arguments
    ///
    /// * `polynomial` - Factor, as a polynomial in `w`.
    ///
    /// # Returns
    ///
    /// Factor whose error scale is the magnitude of each coefficient.
    pub fn from_accurate(polynomial: Polynomial) -> Self {
        let error_scale = polynomial.abs_coeffs();
        Self {
            polynomial,
            error_scale,
        }
    }
}
