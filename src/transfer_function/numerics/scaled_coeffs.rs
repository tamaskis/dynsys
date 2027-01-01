use crate::transfer_function::numerics::exponent_of::exponent_of;
use crate::transfer_function::numerics::mul_exp2::mul_exp2;

/// Compute the exponent of the largest term of a polynomial whose variable is scaled.
///
/// Substituting `x = 2ᵃy` turns the term `cᵢxⁱ` into `cᵢ2ᵃⁱyⁱ`.
///
/// # Arguments
///
/// * `coeffs` - Coefficients in ascending order, `cᵢ`.
/// * `variable_exponent` - Exponent of the scaling factor of the variable, `a`.
///
/// # Returns
///
/// Exponent of the largest scaled coefficient, `cᵢ2ᵃⁱ`, or 0 if all of the coefficients are zero.
pub(crate) fn max_term_exponent(coeffs: &[f64], variable_exponent: i32) -> i32 {
    coeffs
        .iter()
        .zip(0..)
        .filter(|&(&c, _)| c != 0.0)
        .map(|(&c, i)| exponent_of(c.abs()) + i * variable_exponent)
        .max()
        .unwrap_or(0)
}

/// Scale the coefficients of a polynomial for evaluating it using Horner's method.
///
/// # Arguments
///
/// * `coeffs` - Coefficients in ascending order, `cᵢ`.
/// * `variable_exponent` - Exponent of the scaling factor of the variable, `a`.
/// * `exponent` - Exponent of the magnitude to factor out, `k`. See [`max_term_exponent`].
///
/// # Returns
///
/// Scaled coefficients, `cᵢ2ᵃⁱ / 2ᵏ`, in descending order.
pub(crate) fn scaled_coeffs_descending(
    coeffs: &[f64],
    variable_exponent: i32,
    exponent: i32,
) -> impl Iterator<Item = f64> {
    // Note: Both scaling factors are combined before applying them, since they can be very large.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)] // The degree is small.
    coeffs
        .iter()
        .enumerate()
        .rev()
        .map(move |(i, &c)| mul_exp2(c, i as i32 * variable_exponent - exponent))
}
