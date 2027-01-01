use crate::transfer_function::c2d::substitution::Substitution;
use crate::transfer_function::numerics::tracked_coeffs::TrackedCoeffs;
use crate::transfer_function::numerics::underflow::checked_product;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::rational::rational::Rational;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function_error::TransferFunctionError;

/// Convert a continuous-time transfer function to discrete time.
///
/// # Arguments
///
/// * `g` - Continuous-time transfer function, `G(s)`.
/// * `substitution` - Substitution for `s`.
/// * `sample_time` - Sample time, `T` \[s\].
///
/// # Returns
///
/// Discrete-time transfer function, `G(z)`.
///
/// # Errors
///
/// * [`TransferFunctionError::InvalidSampleTime`] if the sample time is not positive and finite.
/// * [`TransferFunctionError::NonFinite`] if the coefficients overflow or underflow.
pub(crate) fn substitute_rational(
    g: &Rational,
    substitution: &Substitution,
    sample_time: f64,
) -> Result<Rational, TransferFunctionError> {
    // Multiplying both polynomials by the same power of az + b preserves their ratio.
    let order = g.num.degree().max(g.den.degree()).unwrap_or(0);

    // Apply the substitution. The constructor makes the denominator monic again.
    Rational::new(
        substitute(&g.num, substitution, order),
        substitute(&g.den, substitution, order),
        TimeDomain::Discrete { sample_time },
    )
}

/// Apply the substitution `s = c(z - 1) / (az + b)` to a polynomial.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(s)`.
/// * `substitution` - Substitution for `s`.
/// * `order` - Power of `az + b` to multiply by, `n`. This must be at least the degree of `p`.
///
/// # Returns
///
/// Polynomial in `z`, `(az + b)ⁿ * p(c(z - 1) / (az + b))`. This has non-finite coefficients if any
/// of its terms overflow or are lost to underflow.
fn substitute(p: &Polynomial, substitution: &Substitution, order: usize) -> Polynomial {
    // Coefficients of the transformed polynomial. Those that should cancel have to be exactly zero,
    // since they would otherwise introduce spurious zeros or poles.
    let mut transformed = TrackedCoeffs::zeros(order + 1);

    // Power of c, cᵏ.
    let mut power = 1.0;

    // Variables to store the roots of the expanded factors and the scaled coefficient.
    let mut roots: Vec<f64>;
    let mut scaled: f64;

    // Add the contribution of each term, aₖcᵏ(z - 1)ᵏ(az + b)ⁿ⁻ᵏ.
    for (k, &coeff) in p.coeffs().iter().enumerate() {
        // Update the power of c.
        if k > 0 {
            power = checked_product(power, substitution.c);
        }

        // Skip zero coefficients, for which it does not matter if the power overflows.
        if coeff == 0.0 {
            continue;
        }

        // The factors have k roots at 1, and n - k roots at -b (unless az + b = 1).
        roots = vec![1.0; k];
        if substitution.a != 0.0 {
            roots.resize(order, -substitution.b);
        }

        // Expand the factors, and add their contribution.
        scaled = checked_product(coeff, power);
        for (i, &x) in Polynomial::from_roots(&roots).coeffs().iter().enumerate() {
            transformed.add(i, scaled * x);
        }
    }

    // Return the result.
    Polynomial::from_vec(transformed.round())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check the transformation of p(s) = s² + 3 for each form of the substitution.
    #[test]
    fn test_substitute() {
        let p = Polynomial::from_descending(&[1.0, 0.0, 3.0]);

        // (a, b) and the transformed polynomial for c = 2.
        let cases = [
            // 4(z - 1)² + 3
            (0.0, 1.0, [4.0, -8.0, 7.0]),
            // 4(z - 1)² + 3z²
            (1.0, 0.0, [7.0, -8.0, 4.0]),
            // 4(z - 1)² + 3(z + 1)²
            (1.0, 1.0, [7.0, -2.0, 7.0]),
        ];
        for (a, b, expected) in cases {
            let substitution = Substitution { c: 2.0, a, b };
            assert_eq!(
                substitute(&p, &substitution, 2),
                Polynomial::from_descending(&expected)
            );
        }
    }

    /// Terms that overflow or underflow should not be lost silently.
    #[test]
    fn test_substitute_extreme() {
        let p = Polynomial::from_descending(&[1.0, 0.0, 1.0]);
        for c in [1e200, 1e-200] {
            let substitution = Substitution { c, a: 1.0, b: 1.0 };
            assert!(!substitute(&p, &substitution, 2).is_finite());
        }
    }
}
