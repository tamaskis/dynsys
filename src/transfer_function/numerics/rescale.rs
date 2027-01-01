use crate::transfer_function::numerics::exponent_of::exponent_of;
use crate::transfer_function::numerics::mul_exp2::mul_exp2_complex;
use num_complex::Complex64;

/// Factor a power of two out of a complex number whose magnitude is extremely large or small.
///
/// This keeps the running products of long sequences of factors from overflowing or underflowing.
/// The product of two numbers that have been rescaled is always representable, and so is their
/// quotient.
///
/// # Arguments
///
/// * `z` - Complex number.
///
/// # Returns
///
/// * `mantissa` - Rescaled number, `z / 2ᵏ`.
/// * `exponent` - Exponent of the factor, `k`. This is 0 if the magnitude is not extreme, or if `z`
///   is zero or not finite.
#[inline]
pub(crate) fn rescale(z: Complex64) -> (Complex64, i32) {
    // Magnitude of the largest component. Unlike the norm, this cannot overflow.
    let size = z.re.abs().max(z.im.abs());

    // Most numbers do not have to be rescaled.
    if size == 0.0 || !z.is_finite() || (1e-100..=1e100).contains(&size) {
        return (z, 0);
    }

    // Factor out the magnitude. This does not introduce any rounding errors.
    let exponent = exponent_of(size);
    let mantissa = mul_exp2_complex(z, -exponent);
    (mantissa, exponent)
}

/// Factor a power of two out of a real number whose magnitude is extremely large or small.
///
/// # Arguments
///
/// * `x` - Real number.
///
/// # Returns
///
/// Rescaled number and exponent (see [`rescale`]).
#[inline]
pub(crate) fn rescale_real(x: f64) -> (f64, i32) {
    let (mantissa, exponent) = rescale(Complex64::new(x, 0.0));
    (mantissa.re, exponent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer_function::numerics::mul_exp2::mul_exp2;

    #[test]
    fn test_rescale() {
        // Extreme magnitudes are factored out exactly.
        for scale in [1e-320, 1e-200, 1e200, 1e307] {
            let z = Complex64::new(3.0 * scale, -scale);
            let (mantissa, exponent) = rescale(z);
            assert!((1.0..=2.0).contains(&mantissa.re));
            assert_eq!(mul_exp2(mantissa.re, exponent), z.re);
            assert_eq!(mul_exp2(mantissa.im, exponent), z.im);
        }

        // Other numbers are not changed.
        for z in [Complex64::ZERO, Complex64::ONE, Complex64::new(0.0, 1e50)] {
            assert_eq!(rescale(z), (z, 0));
        }
        let infinite = Complex64::new(f64::INFINITY, 0.0);
        assert_eq!(rescale(infinite), (infinite, 0));
    }
}
