use crate::transfer_function::numerics::mul_exp2::mul_exp2;
use crate::transfer_function::numerics::rescale::rescale_real;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use num_complex::Complex64;

/// Number whose exponent is stored separately, `mantissa * 2ᵏ`, so that it cannot overflow or
/// underflow.
pub(crate) type Term = (f64, i32);

/// Check whether a value that was computed in floating-point arithmetic was lost to underflow.
///
/// A result that underflows becomes zero, or a subnormal number with only a few accurate digits.
/// Unlike an overflow, this would go unnoticed, since the result is still finite.
///
/// # Arguments
///
/// * `actual` - Computed value.
/// * `terms` - Terms whose sum `actual` should be equal to.
///
/// # Returns
///
/// `true` if the error of `actual` is too large to be explained by rounding errors, `false`
/// otherwise. This is always `false` if `actual` is not finite, or if the terms cancel each other
/// to within rounding errors. A subnormal value is not considered lost if it is still accurate.
pub(crate) fn is_lost_to_underflow(actual: f64, terms: &[Term]) -> bool {
    /// Largest relative error of the value that can be explained by rounding errors.
    const MAX_ERROR: f64 = 1e-10;

    /// Largest error, relative to the magnitudes of the terms, that can be explained by rounding
    /// errors. This only matters if the terms (almost) cancel each other.
    const CANCELLATION_TOL: f64 = 4.0 * f64::EPSILON;

    // Factor out the largest exponent. A term that underflows because of this is negligible.
    let exponent = terms.iter().map(|&(_, k)| k).max().unwrap_or(0);
    let (expected, magnitude) = terms
        .iter()
        .map(|&(mantissa, k)| mul_exp2(mantissa, k - exponent))
        .fold((0.0, 0.0), |(sum, magnitude), term| {
            (sum + term, magnitude + term.abs())
        });
    let actual = mul_exp2(actual, -exponent);

    // Compare the actual value to the expected one.
    let max_error = MAX_ERROR * f64::abs(expected) + CANCELLATION_TOL * magnitude;
    actual.is_finite() && (actual - expected).abs() > max_error
}

/// Multiply two numbers, and check for underflow.
///
/// # Arguments
///
/// * `a` - First number.
/// * `b` - Second number.
///
/// # Returns
///
/// Product, `a * b`, or NaN if it is lost to underflow. This way, an underflow is reported in the
/// same way as an overflow by anything that checks whether the result is finite.
pub(crate) fn checked_product(a: f64, b: f64) -> f64 {
    let product = a * b;
    if is_lost_to_underflow(product, &[product_term(a, b)]) {
        f64::NAN
    } else {
        product
    }
}

/// Compute the squared magnitude of a complex number, and check it for underflow.
///
/// # Arguments
///
/// * `z` - Complex number.
///
/// # Returns
///
/// Squared magnitude, `|z|²`, or NaN if it is lost to underflow.
pub(crate) fn checked_norm_sqr(z: Complex64) -> f64 {
    let norm = z.norm();
    if checked_product(norm, norm).is_nan() {
        f64::NAN
    } else {
        z.norm_sqr()
    }
}

/// Divide two numbers, and check for underflow.
///
/// # Arguments
///
/// * `a` - Numerator.
/// * `b` - Denominator (must be nonzero).
///
/// # Returns
///
/// Quotient, `a / b`, or NaN if it is lost to underflow (see [`checked_product`]).
pub(crate) fn checked_quotient(a: f64, b: f64) -> f64 {
    // Quotient with its exponent kept separate.
    let ((a_mantissa, a_exponent), (b_mantissa, b_exponent)) = (rescale_real(a), rescale_real(b));
    let term = (a_mantissa / b_mantissa, a_exponent - b_exponent);

    // Return the result.
    let quotient = a / b;
    if is_lost_to_underflow(quotient, &[term]) {
        f64::NAN
    } else {
        quotient
    }
}

/// Mark the lowest coefficient of a sum of products of polynomials if it is lost to underflow.
///
/// If the lowest nonzero coefficient of a polynomial becomes zero, its smallest root moves to the
/// origin (or the polynomial becomes zero everywhere, if there are no other coefficients). For a
/// denominator, this makes a stable system unstable. The other coefficients do not have this issue,
/// since their lost terms are negligible unless the roots are extremely far apart.
///
/// # Arguments
///
/// * `coeffs` - Computed coefficients of `p₁q₁ + p₂q₂ + ...`, in ascending order. If the lowest one
///   is lost to underflow, it is replaced by NaN, so that it is reported in the same way as an
///   overflow.
/// * `products` - Pairs of polynomials, `(p₁, q₁), (p₂, q₂), ...`.
///
/// # Note
///
/// If the lowest coefficients of the products cancel each other, the coefficients after them are
/// not checked.
pub(crate) fn mark_lost_lowest_coeff(coeffs: &mut [f64], products: &[(&Polynomial, &Polynomial)]) {
    // The lowest nonzero coefficient of a product is the product of the lowest nonzero coefficients.
    // There is none if either polynomial is zero.
    let lowest: Vec<(usize, Term)> = products
        .iter()
        .filter_map(|(p, q)| {
            let ((i, a), (j, b)) = (lowest_coeff(p)?, lowest_coeff(q)?);
            Some((i + j, product_term(a, b)))
        })
        .collect();

    // Only the products that contribute to the lowest power matter.
    let Some(index) = lowest.iter().map(|&(i, _)| i).min() else {
        return;
    };
    let terms: Vec<Term> = lowest
        .iter()
        .filter(|&&(i, _)| i == index)
        .map(|&(_, term)| term)
        .collect();

    // Note: The coefficient does not exist if it is zero and there are no higher ones, so the caller
    // has to pass the coefficients before any trailing zeros are removed.
    if is_lost_to_underflow(coeffs[index], &terms) {
        coeffs[index] = f64::NAN;
    }
}

/// Find the lowest nonzero coefficient of a polynomial.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(x)`.
///
/// # Returns
///
/// * `index` - Power of `x` that the coefficient multiplies.
/// * `coeff` - Coefficient.
///
/// This is [`None`] for the zero polynomial.
pub(crate) fn lowest_coeff(p: &Polynomial) -> Option<(usize, f64)> {
    p.coeffs().iter().copied().enumerate().find(|c| c.1 != 0.0)
}

/// Multiply two numbers without overflow or underflow.
///
/// # Arguments
///
/// * `a` - First number.
/// * `b` - Second number.
///
/// # Returns
///
/// Product, `a * b`, with its exponent kept separate.
fn product_term(a: f64, b: f64) -> Term {
    let ((a_mantissa, a_exponent), (b_mantissa, b_exponent)) = (rescale_real(a), rescale_real(b));
    (a_mantissa * b_mantissa, a_exponent + b_exponent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checked_product_and_quotient() {
        // Results that are representable are not changed, even if they are subnormal.
        assert_eq!(checked_product(3.0, -2.0), -6.0);
        assert_eq!(checked_product(0.0, 1e-300), 0.0);
        assert_eq!(checked_product(1e-155, 1e-155), 1e-155 * 1e-155);
        assert_eq!(checked_quotient(3.0, -2.0), -1.5);
        assert_eq!(checked_quotient(0.0, 1e300), 0.0);
        assert_eq!(checked_quotient(1e-310, 1.0), 1e-310);

        // Results that become zero or only have a few accurate digits are lost.
        for (a, b) in [(1e-200, 1e-200), (1e-200, -1e-200), (1e-160, 1e-161)] {
            assert!(checked_product(a, b).is_nan());
            assert!(checked_quotient(a, 1.0 / b).is_nan());
        }

        // An overflow is still an overflow.
        assert_eq!(checked_product(1e200, 1e200), f64::INFINITY);
        assert_eq!(checked_quotient(1e200, 1e-200), f64::INFINITY);
    }

    #[test]
    fn test_is_lost_to_underflow_sum() {
        let (large, small) = ((1.0, 0), (1.0, -1200));

        // Losing a term is not a problem if it is negligible compared to the others.
        assert!(!is_lost_to_underflow(1.0, &[large, small]));
        assert!(is_lost_to_underflow(0.0, &[small, small]));

        // Nothing is lost if the terms cancel, including if they don't do so exactly.
        assert!(!is_lost_to_underflow(0.0, &[small, (-1.0, -1200)]));
        let inexact = (-1.0 - f64::EPSILON, -1200);
        assert!(!is_lost_to_underflow(0.0, &[small, inexact]));

        // The rounding error can be much larger than MAX_ERROR if the terms almost cancel.
        assert!(!is_lost_to_underflow(
            1e-14 + f64::EPSILON,
            &[large, (-1.0 + 1e-14, 0)]
        ));
    }

    #[test]
    fn test_mark_lost_lowest_coeff() {
        // (x² + 1e-200x)², whose lowest nonzero coefficient is that of x².
        let p = Polynomial::from_ascending(&[0.0, 1e-200, 1.0]);
        let mut coeffs = [0.0, 0.0, 0.0, 2e-200, 1.0];
        mark_lost_lowest_coeff(&mut coeffs, &[(&p, &p)]);
        assert!(coeffs[2].is_nan());
        assert_eq!((coeffs[0], coeffs[1]), (0.0, 0.0));

        // It is negligible if another product has a larger term with the same power.
        let one = Polynomial::one();
        let square = Polynomial::from_ascending(&[0.0, 0.0, 1.0]);
        let mut coeffs = [0.0, 0.0, 1.0, 2e-200, 1.0];
        mark_lost_lowest_coeff(&mut coeffs, &[(&p, &p), (&square, &one)]);
        assert_eq!(coeffs, [0.0, 0.0, 1.0, 2e-200, 1.0]);

        // The zero polynomial has nothing to lose.
        mark_lost_lowest_coeff(&mut [], &[(&Polynomial::zero(), &p)]);
    }

    #[test]
    fn test_checked_norm_sqr() {
        assert_eq!(checked_norm_sqr(Complex64::new(3.0, -4.0)), 25.0);
        assert_eq!(checked_norm_sqr(Complex64::ZERO), 0.0);
        assert!(checked_norm_sqr(Complex64::new(1e-170, 1e-170)).is_nan());
        assert_eq!(checked_norm_sqr(Complex64::new(1e200, 0.0)), f64::INFINITY);
    }
}
