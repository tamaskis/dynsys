use crate::transfer_function::frequency_response::frequency_factors::{
    FrequencyFactor, FrequencyFactors,
};
use crate::transfer_function::numerics::exponent_of::exponent_of;
use crate::transfer_function::numerics::mul_exp2::{mul_exp2, mul_exp2_complex};
use crate::transfer_function::numerics::scaled_coeffs::{
    max_term_exponent, scaled_coeffs_descending,
};
use crate::transfer_function::polynomial::polynomial::Polynomial;
use num_complex::Complex64;
use std::f64::consts::LN_2;

/// Frequency response at a single frequency, along with an estimate of its error.
#[derive(Clone, Copy)]
pub(super) struct FrequencySample {
    /// Frequency, `ν` (where `w = jν`).
    pub(super) nu: f64,

    /// Value of the frequency response, `G`. This can overflow or underflow.
    pub(super) value: Complex64,

    /// Direction of the frequency response, `G / |G|`.
    pub(super) direction: Complex64,

    /// Natural logarithm of the magnitude, `ln|G|`.
    pub(super) log_magnitude: f64,

    /// Approximate bound on the relative error of the value, which is also the absolute error of
    /// the logarithm of the magnitude and of the direction. This is infinite on a zero or a pole.
    pub(super) error: f64,
}

impl FrequencySample {
    /// Constructor.
    ///
    /// # Arguments
    ///
    /// * `nu` - Frequency, `ν`.
    /// * `mantissa` - Value of the frequency response, divided by `2ᵏ`.
    /// * `exponent` - Exponent of the factor that was divided by, `k`.
    /// * `error` - Approximate bound on the relative error of the value.
    ///
    /// # Returns
    ///
    /// Sample. Its error is infinite if the value is not usable.
    fn new(nu: f64, mantissa: Complex64, exponent: i32, error: f64) -> Self {
        // The direction and the logarithm of the magnitude cannot overflow or underflow.
        let norm = mantissa.norm();
        let direction = mantissa / norm;
        let log_magnitude = norm.ln() + f64::from(exponent) * LN_2;

        // Note: This is written such that NaN values are not considered usable.
        let is_usable = norm > 0.0 && norm.is_finite() && error.is_finite();

        // Return the result.
        Self {
            nu,
            value: mul_exp2_complex(mantissa, exponent),
            direction,
            log_magnitude,
            error: if is_usable { error } else { f64::INFINITY },
        }
    }
}

impl FrequencyFactors {
    /// Evaluate the frequency response without expanding the factors.
    ///
    /// # Arguments
    ///
    /// * `nu` - Frequency, `ν > 0` (where `w = jν`).
    ///
    /// # Returns
    ///
    /// Frequency response, using whichever form of the transfer function is the most accurate.
    pub(super) fn sample(&self, nu: f64) -> FrequencySample {
        let sample = self.sample_factors(nu);
        match &self.z_form {
            Some((num, den)) => {
                let other = sample_z_form(num, den, nu);
                if other.error < sample.error {
                    other
                } else {
                    sample
                }
            }
            None => sample,
        }
    }

    /// Evaluate the frequency response from the factors in terms of `w`.
    ///
    /// # Arguments
    ///
    /// * `nu` - Frequency, `ν > 0`.
    ///
    /// # Returns
    ///
    /// Frequency response.
    fn sample_factors(&self, nu: f64) -> FrequencySample {
        // Value, G = mantissa * 2ᵏ, and its relative error.
        let mut mantissa = Complex64::ONE;
        let mut exponent = 0;
        let mut error = 0.0;

        // Alternate between the numerator and denominator, so that the exponent stays small.
        for i in 0..self.num.len().max(self.den.len()) {
            if let Some(factor) = self.num.get(i) {
                let (value, factor_exponent, factor_error) = eval_factor(factor, nu);
                mantissa *= value;
                exponent += factor_exponent;
                error += factor_error;
            }
            if let Some(factor) = self.den.get(i) {
                let (value, factor_exponent, factor_error) = eval_factor(factor, nu);
                mantissa /= value;
                exponent -= factor_exponent;
                error += factor_error;
            }

            // Move the magnitude to the exponent before it can overflow or underflow.
            let norm: f64 = mantissa.norm();
            if norm > 0.0 && norm.is_finite() && !(1e-50..=1e50).contains(&norm) {
                let shift = exponent_of(norm);
                mantissa = mul_exp2_complex(mantissa, -shift);
                exponent += shift;
            }
        }

        // Return the result.
        FrequencySample::new(nu, mantissa, exponent, error)
    }
}

/// Evaluate a factor on the imaginary axis, `w = jν`.
///
/// # Arguments
///
/// * `factor` - Factor, `p(w)`.
/// * `nu` - Frequency, `ν > 0`.
///
/// # Returns
///
/// * `value` - `p(jν) / 2ᵏ`.
/// * `exponent` - Exponent, `k`, for which the largest term of `value` is on the order of one.
/// * `error` - Approximate bound on the relative error of the value.
///
/// The value and error are NaN if any of the coefficients are not finite.
fn eval_factor(factor: &FrequencyFactor, nu: f64) -> (Complex64, i32, f64) {
    let coeffs = factor.polynomial.coeffs();

    // The exponents below are only meaningful for finite coefficients. An error of NaN means that
    // the sample is not usable.
    if !factor.polynomial.is_finite() {
        return (Complex64::new(f64::NAN, f64::NAN), 0, f64::NAN);
    }

    // Split the frequency into ν = m * 2ᵉ, with m between 1 and 2, since its powers can overflow.
    let nu_exponent = exponent_of(nu);
    let m = mul_exp2(nu, -nu_exponent);

    // Exponent of the largest term.
    let exponent = max_term_exponent(coeffs, nu_exponent);

    // Evaluate the polynomial at jm and the scale of its error at m using Horner's method.
    let value = scaled_coeffs_descending(coeffs, nu_exponent, exponent)
        .fold(Complex64::ZERO, |acc, c| {
            Complex64::new(c - acc.im * m, acc.re * m)
        });
    let scale = scaled_coeffs_descending(factor.error_scale.coeffs(), nu_exponent, exponent)
        .fold(0.0, |acc, c| acc * m + c);

    // The rounding error of a sum grows with its number of terms.
    #[allow(clippy::cast_precision_loss)]
    let error = f64::EPSILON * coeffs.len() as f64 * scale / value.norm();

    // Return the result.
    (value, exponent, error)
}

/// Evaluate the frequency response of a ratio of polynomials in `z`.
///
/// # Arguments
///
/// * `num` - Numerator, `N(z)`.
/// * `den` - Denominator, `D(z)`.
/// * `nu` - Frequency, `ν = tan(ωT/2) > 0`.
///
/// # Returns
///
/// Frequency response, `N(z) / D(z)` for `z = e^(jωT)`.
fn sample_z_form(num: &Polynomial, den: &Polynomial, nu: f64) -> FrequencySample {
    // Evaluation point on the unit circle.
    let z = Complex64::cis(2.0 * nu.atan());

    // Each multiplication by z adds another rounding error to a term.
    let error = |p: &Polynomial, value: Complex64| {
        let terms = p.coeffs().iter().rev();
        let scale = terms.fold((0.0, 0.0), |(sum, weighted), c| {
            (sum + c.abs(), weighted + sum + c.abs())
        });
        f64::EPSILON * scale.1 / value.norm()
    };

    // Evaluate both polynomials.
    let (n, d) = (num.eval_complex(z), den.eval_complex(z));
    FrequencySample::new(nu, n / d, 0, error(num, n) + error(den, d))
}
