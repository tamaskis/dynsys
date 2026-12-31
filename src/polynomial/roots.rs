use crate::polynomial::polynomial::Polynomial;
use faer::Mat;
use num_complex::Complex;
use std::error::Error;
use std::fmt::{Display, Formatter};

/// Error returned when the roots of a polynomial cannot be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RootsError {
    /// The polynomial is the zero polynomial, so every number is a root.
    ZeroPolynomial,

    /// The polynomial has infinite or NaN coefficients, or its coefficients differ so much in
    /// magnitude that they overflow when normalized.
    NonFinite,

    /// The eigenvalue solver did not converge.
    NoConvergence,
}

impl Display for RootsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ZeroPolynomial => "every number is a root of the zero polynomial",
            Self::NonFinite => "the normalized polynomial coefficients are not finite",
            Self::NoConvergence => "the eigenvalue solver did not converge",
        })
    }
}

impl Error for RootsError {}

impl Polynomial {
    /// Compute all the (real and complex) roots.
    ///
    /// The roots are computed as the eigenvalues of the polynomial's companion matrix.
    ///
    /// # Returns
    ///
    /// Roots, in no particular order. There are as many roots as the degree of the polynomial, with
    /// repeated roots included multiple times. A nonzero constant has no roots.
    ///
    /// # Errors
    ///
    /// * [`RootsError::ZeroPolynomial`] if this is the zero polynomial.
    /// * [`RootsError::NonFinite`] if the (normalized) coefficients are not finite.
    /// * [`RootsError::NoConvergence`] if the eigenvalue solver does not converge.
    ///
    /// # Note
    ///
    /// Repeated roots are very sensitive to floating-point error. A root repeated `m` times is
    /// typically computed as a cluster of `m` distinct roots with a relative error on the order of
    /// `ε^(1/m)`, where `ε` is the machine epsilon.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// // p(x) = x² + 2x + 5 has roots at -1 ± 2i.
    /// let p = Polynomial::from_descending(&[1.0, 2.0, 5.0]);
    /// for root in p.roots().unwrap() {
    ///     assert!((root.re + 1.0).abs() < 1e-12);
    ///     assert!((root.im.abs() - 2.0).abs() < 1e-12);
    /// }
    /// ```
    pub fn roots(&self) -> Result<Vec<Complex<f64>>, RootsError> {
        if self.is_zero() {
            return Err(RootsError::ZeroPolynomial);
        }

        // Each zero coefficient at the start corresponds to a root at exactly zero.
        let n_zero = self.coeffs().iter().take_while(|&&c| c == 0.0).count();
        let mut roots = vec![Complex::new(0.0, 0.0); n_zero];
        let coeffs = &self.coeffs()[n_zero..];

        // Degree of the remaining polynomial.
        let n = coeffs.len() - 1;
        if n == 0 {
            return if coeffs[0].is_finite() {
                Ok(roots)
            } else {
                Err(RootsError::NonFinite)
            };
        }

        // Substitute x = αy, where α is the geometric mean of the root magnitudes. This improves
        // the accuracy when the coefficients have very different magnitudes. Rounding α to a power
        // of two means that the scaling doesn't introduce any rounding errors.
        #[allow(clippy::cast_precision_loss)]
        let scale = ((coeffs[0].abs().log2() - coeffs[n].abs().log2()) / n as f64)
            .round()
            .exp2();

        // Coefficients of the monic polynomial in y.
        let mut scaled = vec![0.0; n];
        let mut factor = 1.0;
        for i in (0..n).rev() {
            factor /= scale;
            scaled[i] = coeffs[i] / coeffs[n] * factor;
        }
        if !scale.is_finite() || scaled.iter().any(|c| !c.is_finite()) {
            return Err(RootsError::NonFinite);
        }

        // Companion matrix of the monic polynomial in y.
        let companion = Mat::from_fn(n, n, |i, j| {
            if i == 0 {
                -scaled[n - 1 - j]
            } else if i == j + 1 {
                1.0
            } else {
                0.0
            }
        });

        // Compute the roots in y as the eigenvalues of the companion matrix.
        //
        // We use `faer` instead of `nalgebra` because `nalgebra`'s eigenvalue solver does not
        // converge for some companion matrices whose eigenvalues are evenly spaced around a circle.
        // With `nalgebra` v0.35.0, `Schur::try_new` failed to converge within 10,000 iterations for
        // x⁴ + 1 and x⁸ - 1, while `faer` v0.24.4 solved both to near machine precision. Such
        // polynomials do come up in practice (e.g. the poles of a normalized Butterworth filter are
        // evenly spaced around a circle).
        //
        // The eigenvalues are then converted from y back to x.
        let eigenvalues = companion
            .eigenvalues()
            .map_err(|_| RootsError::NoConvergence)?;
        roots.extend(
            eigenvalues
                .iter()
                .map(|y| Complex::new(y.re * scale, y.im * scale)),
        );
        Ok(roots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check the roots of a polynomial to within a relative tolerance.
    ///
    /// # Arguments
    ///
    /// * `coeffs` - Coefficients of the polynomial in descending order.
    /// * `expected` - Real and imaginary parts of each expected root, in any order. The expected
    ///   roots must be nonzero.
    /// * `rtol` - Relative tolerance.
    ///
    /// # Panics
    ///
    /// If the roots cannot be computed, if the number of roots is not as expected, or if any root
    /// is not within the relative tolerance.
    fn check_roots(coeffs: &[f64], expected: &[(f64, f64)], rtol: f64) {
        let mut roots = Polynomial::from_descending(coeffs).roots().unwrap();
        assert_eq!(roots.len(), expected.len());

        // Match each expected root with the closest computed root.
        for &(re, im) in expected {
            let expected = Complex::new(re, im);
            let (i, error) = roots
                .iter()
                .map(|root| (root - expected).norm() / expected.norm())
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(error <= rtol, "{expected}: {} ({error:e})", roots[i]);
            roots.swap_remove(i);
        }
    }

    #[test]
    fn test_roots_linear() {
        check_roots(&[2.0, 4.0], &[(-2.0, 0.0)], 1e-15);
    }

    #[test]
    fn test_roots_real() {
        check_roots(
            &[1.0, -6.0, 11.0, -6.0],
            &[(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
            1e-13,
        );
    }

    #[test]
    fn test_roots_complex() {
        check_roots(&[1.0, 2.0, 5.0], &[(-1.0, 2.0), (-1.0, -2.0)], 1e-14);
    }

    /// Roots of unity, x⁴ - 1 = 0. The companion matrix is a permutation matrix, for which basic QR
    /// iterations do not converge.
    #[test]
    fn test_roots_of_unity() {
        check_roots(
            &[1.0, 0.0, 0.0, 0.0, -1.0],
            &[(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)],
            1e-14,
        );
    }

    /// Roots of x⁴ + 1 = 0 and x⁸ - 1 = 0, for which `nalgebra`'s eigenvalue solver does not
    /// converge (see the comment in [`Polynomial::roots`]).
    #[test]
    fn test_roots_evenly_spaced_on_circle() {
        let a = std::f64::consts::FRAC_1_SQRT_2;
        let diagonal = [(a, a), (a, -a), (-a, a), (-a, -a)];
        check_roots(&[1.0, 0.0, 0.0, 0.0, 1.0], &diagonal, 1e-14);

        let mut expected = vec![(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];
        expected.extend(diagonal);
        check_roots(
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            &expected,
            1e-14,
        );
    }

    #[test]
    fn test_roots_widely_separated() {
        check_roots(&[1.0, 1e8, 1.0], &[(-1e8, 0.0), (-1e-8, 0.0)], 1e-14);
    }

    #[test]
    fn test_roots_badly_scaled() {
        // (x + 1e6)(x + 2e6)(x + 3e6)
        check_roots(
            &[1.0, 6e6, 11e12, 6e18],
            &[(-1e6, 0.0), (-2e6, 0.0), (-3e6, 0.0)],
            1e-13,
        );
    }

    #[test]
    fn test_roots_repeated() {
        check_roots(&[1.0, 3.0, 3.0, 1.0], &[(-1.0, 0.0); 3], 1e-4);
    }

    #[test]
    fn test_roots_at_zero() {
        let roots = Polynomial::from_descending(&[1.0, 2.0, 0.0, 0.0])
            .roots()
            .unwrap();
        assert_eq!(roots.len(), 3);
        assert_eq!(roots[..2], [Complex::new(0.0, 0.0); 2]);
        assert!((roots[2] - Complex::new(-2.0, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn test_roots_constant() {
        assert_eq!(Polynomial::constant(3.0).roots(), Ok(vec![]));
    }

    #[test]
    fn test_roots_errors() {
        assert_eq!(Polynomial::zero().roots(), Err(RootsError::ZeroPolynomial));
        for coeffs in [
            vec![f64::NAN],
            vec![f64::INFINITY],
            vec![1.0, f64::NAN],
            vec![1.0, f64::INFINITY],
            vec![f64::INFINITY, 1.0],
            vec![1.0, f64::NAN, 1.0],
            vec![1e-300, 1e300],
        ] {
            assert_eq!(
                Polynomial::from_descending(&coeffs).roots(),
                Err(RootsError::NonFinite),
                "{coeffs:?}"
            );
        }
    }
}
