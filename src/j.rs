use num_complex::Complex64;

/// Imaginary unit, `j = √(-1)`.
///
/// # Note
///
/// This is not included in the [`prelude`](crate::prelude), because Rust does not allow a constant
/// that is in scope to be shadowed by a variable. Wherever `j` is imported, `let j = ...` and
/// `for j in ...` do not compile.
///
/// # Example
///
/// ```
/// use dynsys::{Complex64, j};
///
/// // s = 1 + 2j
/// let s: Complex64 = 1.0 + j * 2.0;
/// assert_eq!(s, Complex64::new(1.0, 2.0));
///
/// // The scalar can be on either side.
/// assert_eq!(1.0 + 2.0 * j, s);
/// ```
#[allow(non_upper_case_globals)]
pub const j: Complex64 = Complex64::new(0.0, 1.0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_j_squared() {
        assert_eq!(j * j, Complex64::new(-1.0, 0.0));
    }

    #[test]
    fn test_j_rectangular_form() {
        assert_eq!(1.0_f64 + j * 2.0_f64, Complex64::new(1.0, 2.0));
        assert_eq!(1.0 - 2.0 * j, Complex64::new(1.0, -2.0));
    }
}
