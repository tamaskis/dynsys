use crate::transfer_function::numerics::mul_exp2::mul_exp2;
use crate::transfer_function::polynomial::polynomial::Polynomial;

/// Polynomial coefficients that keep track of their rounding errors.
///
/// Coefficients that should cancel exactly often don't in floating-point arithmetic, which would
/// introduce spurious roots.
pub(crate) struct TrackedCoeffs {
    /// Coefficients in ascending order.
    pub(crate) values: Vec<f64>,

    /// Sum of the magnitudes of the terms that were added to get each coefficient. The rounding
    /// error of a coefficient is proportional to this, instead of to the coefficient itself.
    pub(crate) magnitudes: Vec<f64>,
}

impl TrackedCoeffs {
    /// Construct coefficients that are all zero.
    ///
    /// # Arguments
    ///
    /// * `len` - Number of coefficients.
    ///
    /// # Returns
    ///
    /// Zero coefficients.
    pub(crate) fn zeros(len: usize) -> Self {
        Self {
            values: vec![0.0; len],
            magnitudes: vec![0.0; len],
        }
    }

    /// Construct the coefficients of a polynomial that has not been affected by cancellation.
    ///
    /// # Arguments
    ///
    /// * `p` - Polynomial, `p(x)`.
    ///
    /// # Returns
    ///
    /// Coefficients that each consist of a single term.
    pub(crate) fn from_polynomial(p: &Polynomial) -> Self {
        Self {
            values: p.coeffs().to_vec(),
            magnitudes: p.coeffs().iter().map(|c| c.abs()).collect(),
        }
    }

    /// Multiply two polynomials.
    ///
    /// # Arguments
    ///
    /// * `p` - First polynomial, `p(x)`.
    /// * `q` - Second polynomial, `q(x)`.
    ///
    /// # Returns
    ///
    /// Coefficients of the product, `p(x) * q(x)`.
    pub(crate) fn from_product(p: &Polynomial, q: &Polynomial) -> Self {
        // The coefficient of xᵏ is the sum of aᵢbⱼ over all i + j = k.
        let mut product = Self::zeros((p.coeffs().len() + q.coeffs().len()).saturating_sub(1));
        for (i, &a) in p.coeffs().iter().enumerate() {
            for (j, &b) in q.coeffs().iter().enumerate() {
                product.add(i + j, a * b);
            }
        }

        // Return the result.
        product
    }

    /// Add a term to a coefficient.
    ///
    /// # Arguments
    ///
    /// * `i` - Index of the coefficient.
    /// * `term` - Term to add.
    pub(crate) fn add(&mut self, i: usize, term: f64) {
        self.values[i] += term;
        self.magnitudes[i] += term.abs();
    }

    /// Add a multiple of other coefficients to these.
    ///
    /// # Arguments
    ///
    /// * `other` - Coefficients to add.
    /// * `k` - Factor to multiply the other coefficients by.
    pub(crate) fn add_scaled(&mut self, other: &Self, k: f64) {
        // Pad these coefficients with zeros if there are fewer of them.
        let len = self.values.len().max(other.values.len());
        self.values.resize(len, 0.0);
        self.magnitudes.resize(len, 0.0);

        // Add the values. The magnitudes always accumulate, even if the values cancel.
        for (i, (value, magnitude)) in other.values.iter().zip(&other.magnitudes).enumerate() {
            self.values[i] += k * value;
            self.magnitudes[i] += k.abs() * magnitude;
        }
    }

    /// Multiply the coefficients by a power of two.
    ///
    /// # Arguments
    ///
    /// * `exponent` - Exponent of the power of two.
    pub(crate) fn scale(&mut self, exponent: i32) {
        for x in self.values.iter_mut().chain(&mut self.magnitudes) {
            *x = mul_exp2(*x, exponent);
        }
    }

    /// Check whether a coefficient is indistinguishable from rounding errors.
    ///
    /// # Arguments
    ///
    /// * `i` - Index of the coefficient.
    ///
    /// # Returns
    ///
    /// `true` if the coefficient is negligible compared to the magnitudes of its terms, `false`
    /// otherwise. This is always `false` if the coefficient or the magnitude is not finite.
    fn is_noise(&self, i: usize) -> bool {
        is_rounding_noise(self.values[i], self.magnitudes[i], self.values.len())
    }

    /// Check whether all the coefficients are indistinguishable from rounding errors.
    ///
    /// # Returns
    ///
    /// `true` if every coefficient is negligible compared to the magnitudes of its terms, `false`
    /// otherwise.
    pub(crate) fn is_all_noise(&self) -> bool {
        (0..self.values.len()).all(|i| self.is_noise(i))
    }

    /// Replace the coefficients that are indistinguishable from rounding errors by zero.
    ///
    /// # Returns
    ///
    /// Rounded coefficients in ascending order. Non-finite values are kept so that they are
    /// reported by the root finder.
    pub(crate) fn round(&self) -> Vec<f64> {
        (0..self.values.len())
            .map(|i| {
                if self.is_noise(i) {
                    0.0
                } else {
                    self.values[i]
                }
            })
            .collect()
    }

    /// Remove the coefficients of the highest powers that are indistinguishable from rounding
    /// errors.
    ///
    /// If the leading coefficients of a sum should cancel, but leave a rounding error behind, the
    /// sum has a spurious root whose magnitude is on the order of `1 / ε`, and its leading
    /// coefficient is meaningless.
    ///
    /// # Returns
    ///
    /// Polynomial without the negligible leading coefficients. This is the zero polynomial if all
    /// the coefficients are negligible.
    ///
    /// # Note
    ///
    /// The other coefficients are kept as is, even if they are negligible. They cannot introduce a
    /// spurious root, and can still have some information about the smallest roots.
    pub(crate) fn trim_leading(mut self) -> Polynomial {
        // The tolerance depends on the original number of coefficients, so count the remaining ones
        // before removing any of them.
        let len = (0..self.values.len())
            .rposition(|i| !self.is_noise(i))
            .map_or(0, |i| i + 1);
        self.values.truncate(len);

        // Return the result.
        Polynomial::from_vec(self.values)
    }
}

/// Check whether a sum is indistinguishable from rounding errors.
///
/// # Arguments
///
/// * `value` - Computed sum.
/// * `magnitude` - Sum of the magnitudes of the terms.
/// * `n_terms` - Number of terms.
///
/// # Returns
///
/// `true` if the sum is negligible compared to the magnitudes of its terms, `false` otherwise. This
/// is always `false` if the sum or the magnitude is not finite.
pub(crate) fn is_rounding_noise(value: f64, magnitude: f64, n_terms: usize) -> bool {
    // The rounding error of a sum grows with its number of terms.
    #[allow(clippy::cast_precision_loss)]
    let rtol = f64::EPSILON * n_terms as f64;

    // Compare the sum to the magnitude of its terms.
    //  --> Note: An infinite magnitude does not say anything about the rounding error.
    magnitude.is_finite() && value.abs() <= rtol * magnitude
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construct coefficients whose terms have a magnitude of 1.
    ///
    /// # Arguments
    ///
    /// * `values` - Coefficients in ascending order.
    ///
    /// # Returns
    ///
    /// Tracked coefficients.
    fn unit_magnitude(values: &[f64]) -> TrackedCoeffs {
        TrackedCoeffs {
            values: values.to_vec(),
            magnitudes: vec![1.0; values.len()],
        }
    }

    #[test]
    fn test_from_product() {
        // (x - 1)(x + 1) = x² - 1, where the terms of the coefficient of x cancel.
        let p = Polynomial::from_descending(&[1.0, -1.0]);
        let q = Polynomial::from_descending(&[1.0, 1.0]);
        let product = TrackedCoeffs::from_product(&p, &q);
        assert_eq!(product.values, [-1.0, 0.0, 1.0]);
        assert_eq!(product.magnitudes, [1.0, 2.0, 1.0]);

        // The product with the zero polynomial has no nonzero coefficients.
        let product = TrackedCoeffs::from_product(&Polynomial::zero(), &q);
        assert!(product.trim_leading().is_zero());
        let product = TrackedCoeffs::from_product(&Polynomial::zero(), &Polynomial::zero());
        assert!(product.trim_leading().is_zero());
    }

    /// The magnitudes accumulate even if the values cancel.
    #[test]
    fn test_add_scaled() {
        let p = Polynomial::from_ascending(&[1.0, 2.0]);
        let q = Polynomial::from_ascending(&[0.5, 1.0, 3.0]);
        let mut sum = TrackedCoeffs::from_polynomial(&p);
        sum.add_scaled(&TrackedCoeffs::from_polynomial(&q), -2.0);
        assert_eq!(sum.values, [0.0, 0.0, -6.0]);
        assert_eq!(sum.magnitudes, [2.0, 4.0, 6.0]);
    }

    /// Rounding applies to every coefficient, but only leading coefficients are removed.
    #[test]
    fn test_round_and_trim_leading() {
        let coeffs = unit_magnitude(&[1e-17, 0.5, 1e-17, 0.25, 1e-17, -1e-17]);
        assert_eq!(coeffs.round(), [0.0, 0.5, 0.0, 0.25, 0.0, 0.0]);
        assert_eq!(
            coeffs.trim_leading(),
            Polynomial::from_ascending(&[1e-17, 0.5, 1e-17, 0.25])
        );
    }

    #[test]
    fn test_all_noise() {
        assert!(unit_magnitude(&[1e-17, -1e-17]).is_all_noise());
        assert!(!unit_magnitude(&[1e-17, 1e-14]).is_all_noise());
        assert!(unit_magnitude(&[1e-17, -1e-17]).trim_leading().is_zero());
    }

    /// Small coefficients are not negligible if their terms are also small.
    #[test]
    fn test_trim_leading_small() {
        let p = Polynomial::from_ascending(&[1.0, 1e-30]);
        assert_eq!(TrackedCoeffs::from_polynomial(&p).trim_leading(), p);
    }

    /// Non-finite coefficients must not be hidden.
    #[test]
    fn test_non_finite() {
        for value in [f64::NAN, f64::INFINITY] {
            let coeffs = unit_magnitude(&[1.0, value]);
            assert!(!coeffs.is_all_noise());
            assert!(!coeffs.round()[1].is_finite());
            assert!(!coeffs.trim_leading().is_finite());
        }

        // A coefficient is kept if its error is not known.
        let coeffs = TrackedCoeffs {
            values: vec![1.0],
            magnitudes: vec![f64::INFINITY],
        };
        assert_eq!(coeffs.round(), [1.0]);
    }
}
