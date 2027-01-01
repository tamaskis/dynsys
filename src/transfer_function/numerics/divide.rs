use num_complex::Complex64;

/// Divide two complex numbers without unnecessary overflow or underflow.
///
/// The `/` operator of [`Complex64`] squares the magnitude of the denominator, which overflows for
/// magnitudes above about `1e154` and underflows for magnitudes below about `1e-162`, even if the
/// quotient itself is representable. This function uses Smith's algorithm instead, which scales by
/// the ratio of the denominator's components.
///
/// # Arguments
///
/// * `num` - Numerator.
/// * `den` - Denominator.
///
/// # Returns
///
/// Quotient, `num / den`. This is `NaN + NaN·j` if `den` is zero.
///
/// # References
///
/// * \[1\] R. L. Smith, "Algorithm 116: Complex division", Communications of the ACM, 1962.
#[inline]
pub(crate) fn divide(num: Complex64, den: Complex64) -> Complex64 {
    /// Largest magnitude of the components for which the sums below cannot overflow.
    const MAX_COMPONENT: f64 = f64::MAX / 4.0;

    // Scale both operands down if they are close to overflowing. This does not change the quotient.
    //  --> Note: This is only done if needed, because it can make much smaller components
    //      underflow.
    let is_large = |z: Complex64| z.re.abs().max(z.im.abs()) > MAX_COMPONENT;
    let (num, den) = if is_large(num) || is_large(den) {
        (num * 0.25, den * 0.25)
    } else {
        (num, den)
    };

    // Divide the scaled operands.
    if den.re.abs() >= den.im.abs() {
        // Scale by Re(den).
        let ratio = den.im / den.re;
        let scale = den.re + den.im * ratio;
        Complex64::new(
            (num.re + num.im * ratio) / scale,
            (num.im - num.re * ratio) / scale,
        )
    } else {
        // Scale by Im(den).
        let ratio = den.re / den.im;
        let scale = den.re * ratio + den.im;
        Complex64::new(
            (num.re * ratio + num.im) / scale,
            (num.im * ratio - num.re) / scale,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numtest::*;

    /// (4 + 2j) / (1 + 3j) = 1 - j and (4 + 2j) / (3 + j) = 1.4 + 0.2j cover both branches. Scaling
    /// both operands must not change the result, even if the squared magnitude is not
    /// representable.
    #[test]
    fn test_divide() {
        let num = Complex64::new(4.0, 2.0);
        for scale in [1.0, -1.0, 1e200, 1e-200] {
            let result = divide(num * scale, Complex64::new(1.0, 3.0) * scale);
            assert_equal_to_decimal!(result.re, 1.0, 15);
            assert_equal_to_decimal!(result.im, -1.0, 15);

            let result = divide(num * scale, Complex64::new(3.0, 1.0) * scale);
            assert_equal_to_decimal!(result.re, 1.4, 15);
            assert_equal_to_decimal!(result.im, 0.2, 15);
        }
    }

    #[test]
    fn test_divide_by_zero() {
        assert!(divide(Complex64::ONE, Complex64::ZERO).is_nan());
    }

    /// The components of the denominator can be finite even if their sum is not.
    #[test]
    fn test_divide_close_to_overflow() {
        let den = Complex64::new(-1e308, 1e308);
        let result = divide(Complex64::new(-1e308, 0.0), den);
        assert_equal_to_decimal!(result.re, 0.5, 15);
        assert_equal_to_decimal!(result.im, 0.5, 15);
    }
}
