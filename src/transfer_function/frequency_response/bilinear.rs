use crate::transfer_function::frequency_response::frequency_factors::FrequencyFactor;
use crate::transfer_function::numerics::tracked_coeffs::TrackedCoeffs;
use crate::transfer_function::polynomial::polynomial::Polynomial;

/// Apply the bilinear transform `z = (1 + w) / (1 - w)` to a polynomial.
///
/// See `FrequencyResponse` in [`margins`] for why this is needed.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(z)`.
/// * `order` - Power of `1 - w` to multiply by, `n`. This must be at least the degree of `p`.
///
/// # Returns
///
/// Polynomial in `w`, `(1 - w)ⁿ * p((1 + w) / (1 - w))`, along with the scale of its errors.
///
/// [`margins`]: crate::transfer_function::frequency_response::margins
pub(crate) fn bilinear(p: &Polynomial, order: usize) -> FrequencyFactor {
    // Coefficients of the transformed polynomial.
    let mut transformed = TrackedCoeffs::zeros(order + 1);

    // Variables to store the roots and sign of the expanded factors.
    let mut roots: Vec<f64>;
    let mut sign: f64;

    // Add the contribution of each term, aₖ(1 + w)ᵏ(1 - w)ⁿ⁻ᵏ.
    for (k, &a) in p.coeffs().iter().enumerate() {
        // The factors have k roots at -1 and n - k roots at 1.
        roots = vec![-1.0; k];
        roots.resize(order, 1.0);

        // Each factor of 1 - w = -(w - 1) contributes a sign change.
        sign = if (order - k) % 2 == 0 { 1.0 } else { -1.0 };

        // Expand the factors, and add their contribution.
        for (i, &c) in Polynomial::from_roots(&roots).coeffs().iter().enumerate() {
            transformed.add(i, sign * a * c);
        }
    }

    // The coefficients of p(z) have a relative error on the order of the machine epsilon, so the
    // errors are proportional to the magnitudes of the terms.
    FrequencyFactor {
        polynomial: Polynomial::from_vec(transformed.round()),
        error_scale: Polynomial::from_vec(transformed.magnitudes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bilinear() {
        // p(z) = z² - 1 gives (1 + w)² - (1 - w)² = 4w. The other coefficients cancel.
        let factor = bilinear(&Polynomial::from_descending(&[1.0, 0.0, -1.0]), 2);
        assert_eq!(factor.polynomial, Polynomial::from_ascending(&[0.0, 4.0]));
        assert_eq!(
            factor.error_scale,
            Polynomial::from_ascending(&[2.0, 4.0, 2.0])
        );
    }
}
