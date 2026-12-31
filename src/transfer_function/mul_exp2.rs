use num_complex::Complex64;

/// Multiply a number by a power of two.
///
/// # Arguments
///
/// * `x` - Number.
/// * `exponent` - Exponent of the power of two, `n`.
///
/// # Returns
///
/// Product, `x * 2ⁿ`. This is exact unless it overflows or underflows.
pub(super) fn mul_exp2(mut x: f64, mut exponent: i32) -> f64 {
    /// Largest exponent (in magnitude) to apply at once.
    const MAX_STEP: i32 = 1000;

    // Note: The power by itself can overflow or underflow, even if its product with x does not.
    while exponent != 0 {
        let step = exponent.clamp(-MAX_STEP, MAX_STEP);
        x *= f64::from(step).exp2();
        exponent -= step;
    }

    // Return the result.
    x
}

/// Multiply a complex number by a power of two.
///
/// # Arguments
///
/// * `z` - Complex number.
/// * `exponent` - Exponent of the power of two, `n`.
///
/// # Returns
///
/// Product, `z * 2ⁿ`. This is exact unless it overflows or underflows.
pub(super) fn mul_exp2_complex(z: Complex64, exponent: i32) -> Complex64 {
    Complex64::new(mul_exp2(z.re, exponent), mul_exp2(z.im, exponent))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The power of two can be out of range even if the product is not.
    #[test]
    fn test_mul_exp2() {
        assert_eq!(mul_exp2(3.0, 4), 48.0);
        assert_eq!(mul_exp2(3.0, -1), 1.5);
        assert_eq!(
            mul_exp2(1e-300, 1100),
            1e-300 * 1000.0_f64.exp2() * 100.0_f64.exp2()
        );
    }
}
