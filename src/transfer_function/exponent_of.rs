/// Get the exponent of a number.
///
/// # Arguments
///
/// * `x` - Number (must be nonnegative).
///
/// # Returns
///
/// Exponent of the largest power of two that does not exceed `x` (to within rounding errors). See
/// [`to_exponent`] for how zero and infinity are handled.
pub(super) fn exponent_of(x: f64) -> i32 {
    to_exponent(x.log2())
}

/// Round a base-2 logarithm down to an integer.
///
/// # Arguments
///
/// * `log2` - Base-2 logarithm of the magnitude of a number.
///
/// # Returns
///
/// Exponent, limited to slightly more than the range of exponents of finite numbers. This keeps the
/// result usable for zero and infinity.
#[allow(clippy::cast_possible_truncation)] // The value is an integer within the range of `i32`.
pub(super) fn to_exponent(log2: f64) -> i32 {
    log2.floor().clamp(-1100.0, 1100.0) as i32
}
