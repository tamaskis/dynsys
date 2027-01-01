use num_complex::Complex64;

/// Compute `eˣ - 1` without cancellation for small `x`.
///
/// # Arguments
///
/// * `x` - Exponent, `x ∈ ℂ`.
///
/// # Returns
///
/// `eˣ - 1`. The results for complex conjugates are exact conjugates.
pub(super) fn expm1(x: Complex64) -> Complex64 {
    // With x = a + bj, the real part is eᵃcos(b) - 1 = (eᵃ - 1)cos(b) - 2sin²(b/2).
    let half_sine = (0.5 * x.im).sin();
    Complex64::new(
        x.re.exp_m1() * x.im.cos() - 2.0 * half_sine * half_sine,
        x.re.exp() * x.im.sin(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;

    #[test]
    fn test_expm1() {
        // Compare to the definition where it is accurate.
        for x in [c(1.0, 2.0), c(-3.0, -1.5), c(0.5, 0.0), c(0.0, 3.0)] {
            assert!((expm1(x) - (x.exp() - 1.0)).norm() < 1e-14);
        }

        // For small x, eˣ - 1 ≈ x + x²/2.
        let x = c(-1e-9, 2e-9);
        assert!((expm1(x) - (x + 0.5 * x * x)).norm() < 1e-15 * x.norm());
    }
}
