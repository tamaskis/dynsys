use faer::{Mat, Scale};
use num_complex::Complex64;

/// Compute the integral of a matrix exponential, `F = ∫₀¹ e^(Aτ) dτ`.
///
/// This is equal to `A⁻¹(e^A - I)` if `A` is invertible, but is also defined if it is not. It is
/// computed from its Taylor series over a short interval, which is then doubled repeatedly.
///
/// # Arguments
///
/// * `a` - Square matrix, `A`.
///
/// # Returns
///
/// Integral, `F`. This has non-finite elements if it overflows or if the norm of `A` is not finite.
///
/// # Note
///
/// This requires about `16 + 2 log₂‖A‖` matrix multiplications.
pub(super) fn exp_integral(a: &Mat<Complex64>) -> Mat<Complex64> {
    /// Largest norm of `Ah` for which the Taylor series is used.
    const MAX_NORM: f64 = 0.5;

    /// Number of terms of the Taylor series. The first term that is left out is below `10⁻¹⁹`.
    const N_TERMS: u32 = 16;

    // Identity matrix.
    let n = a.nrows();
    let identity = Mat::<Complex64>::identity(n, n);

    // The loop below would not terminate for an infinite norm.
    let mut norm = a.norm_l1();
    if !norm.is_finite() {
        return Mat::full(n, n, Complex64::new(f64::NAN, f64::NAN));
    }

    // Halve the length of the interval, h, until the Taylor series converges quickly.
    let mut h = 1.0;
    let mut n_doublings = 0;
    while norm > MAX_NORM {
        norm *= 0.5;
        h *= 0.5;
        n_doublings += 1;
    }

    // Evaluate the Taylor series, F(h)/h = I + (Ah)/2! + (Ah)²/3! + ..., using Horner's method.
    let scaled = a * Scale(Complex64::new(h, 0.0));
    let mut integral = identity.clone();
    for k in (2..=N_TERMS).rev() {
        integral = &identity + &scaled * &integral * Scale(Complex64::new(1.0 / f64::from(k), 0.0));
    }
    integral = &integral * Scale(Complex64::new(h, 0.0));

    // Double the interval using F(2h) = F(h)(I + e^(Ah)), where e^(Ah) = I + AF(h).
    let two = &identity * Scale(Complex64::new(2.0, 0.0));
    for _ in 0..n_doublings {
        integral = &integral * (&two + a * &integral);
    }

    // Return the result.
    integral
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;

    #[test]
    fn test_exp_integral_diagonal() {
        // Each element is (eᵃ - 1)/a.
        let values = [c(-1e-8, 0.0), c(-2.0, 3.0), c(4.0, 0.0), c(-1e6, 0.0)];
        let a = Mat::from_fn(4, 4, |i, j| if i == j { values[i] } else { c(0.0, 0.0) });
        let integral = exp_integral(&a);
        assert!((integral[(0, 0)] - (1.0 - 0.5e-8)).norm() < 1e-15);
        for i in 1..4 {
            let expected = (values[i].exp() - 1.0) / values[i];
            assert!((integral[(i, i)] - expected).norm() < 1e-13 * expected.norm());
        }
    }

    #[test]
    fn test_exp_integral_singular() {
        // For a chain of integrators, the elements are 1/(i - j + 1)!.
        let a = Mat::from_fn(3, 3, |i, j| c(f64::from(u8::from(i == j + 1)), 0.0));
        let integral = exp_integral(&a);
        for (i, expected) in [1.0, 1.0 / 2.0, 1.0 / 6.0].into_iter().enumerate() {
            assert!((integral[(i, 0)] - expected).norm() < 1e-15);
        }
    }

    #[test]
    fn test_exp_integral_non_finite() {
        // e¹⁰⁰⁰ overflows, and infinite elements should not cause an infinite loop.
        for value in [1e3, f64::INFINITY] {
            let a = Mat::full(1, 1, c(value, 0.0));
            assert!(!exp_integral(&a)[(0, 0)].is_finite());
        }
    }
}
