use crate::transfer_function::numerics::exponent_of::{exponent_of, to_exponent};
use crate::transfer_function::numerics::mul_exp2::{mul_exp2, mul_exp2_complex};
use crate::transfer_function::numerics::rescale::rescale_real;
use crate::transfer_function::numerics::scaled_coeffs::{
    max_term_exponent, scaled_coeffs_descending,
};
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use faer::Mat;
use num_complex::Complex64;

/// Largest backward error of the roots for which the balanced companion matrix is trusted.
///
/// This is well above the backward errors of roots that are computed accurately (on the order of the
/// machine epsilon multiplied by the degree), but far below those of roots that are wrong.
const MAX_BACKWARD_ERROR: f64 = 1e-12;

/// Largest backward error of the roots for which they are returned at all.
///
/// Above this, at least one of the roots is typically wrong by more than 10%, and often by many orders
/// of magnitude. Below this, the roots are at least reasonable approximations, although they are not
/// necessarily accurate. This was determined using random polynomials whose roots are up to 60 orders
/// of magnitude apart.
const MAX_ACCEPTED_BACKWARD_ERROR: f64 = 1e-2;

impl Polynomial {
    /// Compute all the (real and complex) roots.
    ///
    /// The roots are computed as the eigenvalues of the polynomial's companion matrix, which is
    /// balanced first so that small roots stay accurate in the presence of much larger ones. If the
    /// result does not satisfy the polynomial accurately, the matrix is also solved without balancing
    /// it, and the more accurate result is returned.
    ///
    /// # Returns
    ///
    /// Roots, in no particular order. There are as many roots as the degree of the polynomial, with
    /// repeated roots included multiple times. A nonzero constant has no roots.
    ///
    /// # Errors
    ///
    /// * [`RootsError::ZeroPolynomial`] if this is the zero polynomial.
    /// * [`RootsError::NonFinite`] if the (normalized) coefficients, the sum of their magnitudes, or
    ///   the roots are not finite.
    /// * [`RootsError::NoConvergence`] if the eigenvalue solver does not converge, or if the roots that
    ///   it converges to do not even approximately satisfy the polynomial. The latter can happen if
    ///   the roots differ by many orders of magnitude (typically more than 20).
    ///
    /// # Note
    ///
    /// Repeated roots are very sensitive to floating-point error. A root repeated `m` times is
    /// typically computed as a cluster of `m` distinct roots with a relative error on the order of
    /// `ε¹ᐟᵐ`, where `ε` is the machine epsilon.
    ///
    /// Roots can also be inaccurate if the coefficients differ by many orders of magnitude without
    /// the roots all being well separated. This is only an error if they are completely wrong.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// // p(x) = x² + 2x + 5 has roots at -1 ± 2j.
    /// let p = Polynomial::from_descending(&[1.0, 2.0, 5.0]);
    /// for root in p.roots()? {
    ///     assert!((root.re + 1.0).abs() < 1e-12);
    ///     assert!((root.im.abs() - 2.0).abs() < 1e-12);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn roots(&self) -> Result<Vec<Complex64>, RootsError> {
        // Roots that do not even approximately satisfy the polynomial must not be returned as if
        // they were valid. The solver converges in that case, but to the eigenvalues of a matrix
        // that is too far from the actual one.
        let (roots, error) = self.approximate_roots()?;
        if error > MAX_ACCEPTED_BACKWARD_ERROR {
            return Err(RootsError::NoConvergence);
        }

        // Return the result.
        Ok(roots)
    }

    /// Compute all the (real and complex) roots, regardless of how accurate they are.
    ///
    /// This is only meant for callers that check or refine the roots themselves. See
    /// [`Polynomial::roots`] for how the roots are computed.
    ///
    /// # Returns
    ///
    /// * `roots` - Roots, in no particular order.
    /// * `error` - Largest backward error of any of the roots (see [`backward_error`]). A value close
    ///   to 1 means that at least one of the roots is completely wrong.
    ///
    /// # Errors
    ///
    /// See [`Polynomial::roots`], except that inaccurate roots are not an error.
    pub(crate) fn approximate_roots(&self) -> Result<(Vec<Complex64>, f64), RootsError> {
        // Every number is a root of the zero polynomial.
        if self.is_zero() {
            return Err(RootsError::ZeroPolynomial);
        }

        // Each zero coefficient at the start corresponds to a root at exactly zero.
        let n_zero = self.coeffs().iter().take_while(|&&c| c == 0.0).count();
        let mut roots = vec![Complex64::new(0.0, 0.0); n_zero];
        let coeffs = &self.coeffs()[n_zero..];

        // Degree of the remaining polynomial.
        let n = coeffs.len() - 1;

        // A nonzero constant does not have any other roots.
        if n == 0 {
            return if coeffs[0].is_finite() {
                Ok((roots, 0.0))
            } else {
                Err(RootsError::NonFinite)
            };
        }

        // Substitute x = αy, where α is the geometric mean of the root magnitudes. This improves
        // the accuracy when the coefficients have very different magnitudes. Rounding α to a power
        // of two means that the scaling doesn't introduce any rounding errors.
        #[allow(clippy::cast_precision_loss)]
        let log2_scale = ((coeffs[0].abs().log2() - coeffs[n].abs().log2()) / n as f64).round();
        let scale = log2_scale.exp2();

        // The scale is not finite if the first or last coefficient is not. Otherwise, the roots are
        // too large or too small to be represented if the scale is.
        if !scale.is_normal() {
            return Err(RootsError::NonFinite);
        }
        let scale_exponent = to_exponent(log2_scale);

        // Coefficients of the monic polynomial in y, (cᵢ / cₙ) * αⁱ⁻ⁿ.
        //  --> Note: Both the ratio and the power of α can overflow or underflow even if their
        //      product does not, so combine all of the exponents before applying them.
        let mut scaled = vec![0.0; n];
        let (leading, leading_exponent) = rescale_real(coeffs[n]);
        let mut factor_exponent = -leading_exponent;
        for i in (0..n).rev() {
            factor_exponent -= scale_exponent;
            let (c, c_exponent) = rescale_real(coeffs[i]);
            scaled[i] = mul_exp2(c / leading, c_exponent + factor_exponent);
        }

        // The eigenvalue solver requires finite values. Balancing also requires the norms of the
        // companion matrix to be finite. The sum of finite coefficients can still overflow, so
        // check the sum instead of the individual coefficients (it is not finite if any of them
        // are not finite).
        let norm: f64 = scaled.iter().map(|c| c.abs()).sum();
        if !norm.is_finite() {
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
        let solve = |matrix: &Mat<f64>| matrix.eigenvalues().map_err(|_| RootsError::NoConvergence);

        // The absolute error of the eigenvalues is proportional to the norm of the matrix, which
        // can be much larger than the smallest roots. Balancing reduces the norm without changing
        // the eigenvalues, so that roots many orders of magnitude apart are usually all computed
        // accurately.
        let mut balanced = companion.clone();
        balance(&mut balanced);
        let mut eigenvalues = solve(&balanced);

        // Balancing is not always an improvement. For example, it leads to a root of exactly zero
        // for x³ + 1e-15x² + 1e11x + 1e-15 (instead of -1e-26), and to two real roots instead of a
        // complex pair for x³ + 1e100(x² + x + 1). Therefore, check the roots against the
        // polynomial itself. If they are not accurate, solve for them without balancing as well,
        // and keep whichever result is better.
        //  --> Note: This also covers the case where the solver only converges for one of the
        //      matrices.
        scaled.push(1.0);
        let error = |eigenvalues: &Result<Vec<Complex64>, RootsError>| {
            eigenvalues
                .as_ref()
                .map_or(f64::INFINITY, |roots| backward_error(&scaled, roots))
        };
        let mut best_error = error(&eigenvalues);
        if best_error > MAX_BACKWARD_ERROR {
            let unbalanced = solve(&companion);
            let unbalanced_error = error(&unbalanced);
            if unbalanced_error < best_error {
                eigenvalues = unbalanced;
                best_error = unbalanced_error;
            }
        }

        // Convert the roots from y back to x.
        roots.extend(
            eigenvalues?
                .iter()
                .map(|y| Complex64::new(y.re * scale, y.im * scale)),
        );

        // A root can be too large to be represented even if all of the coefficients are finite.
        if !roots.iter().all(|root| root.is_finite()) {
            return Err(RootsError::NonFinite);
        }

        // Return the result.
        Ok((roots, best_error))
    }
}

/// Balance a square matrix in place, without changing its eigenvalues.
///
/// This applies a similarity transformation, `D⁻¹AD`, where `D` is a diagonal matrix chosen such
/// that the off-diagonal parts of row `i` and column `i` have similar 1-norms for every `i`. The
/// diagonal elements of `D` are powers of two, so (barring underflow) this does not introduce any
/// rounding errors.
///
/// # Arguments
///
/// * `a` - Square matrix, `A`. The sum of the magnitudes of its elements must be finite, since the
///   iteration might not terminate otherwise. This is overwritten with `D⁻¹AD`.
///
/// # References
///
/// * \[1\] B. N. Parlett and C. Reinsch, "Balancing a Matrix for Calculation of Eigenvalues and
///   Eigenvectors", Numerische Mathematik, 1969.
fn balance(a: &mut Mat<f64>) {
    /// Rescaling must reduce the combined norm of a row and column to below this fraction of its
    /// previous value to be applied. This guarantees that the iteration terminates.
    const REQUIRED_REDUCTION: f64 = 0.95;

    // Number of rows and columns.
    let n = a.nrows();

    // Note: Rescaling only ever reduces the sum of the magnitudes of the off-diagonal elements.
    // Since that sum is finite to begin with, the norms below cannot overflow.

    // Variables to store the 1-norms of row i and column i.
    let mut row_norm: f64;
    let mut col_norm: f64;

    // Variable to store the scaling factor for row i and column i.
    let mut f: f64;

    // Rescaling one row and column changes the norms of the others, so repeat until none of them
    // can be improved any further.
    let mut is_balanced = false;
    while !is_balanced {
        is_balanced = true;
        for i in 0..n {
            // 1-norms of row i and column i, excluding the diagonal (which is not affected).
            row_norm = 0.0;
            col_norm = 0.0;
            for j in (0..n).filter(|&j| j != i) {
                row_norm += a[(i, j)].abs();
                col_norm += a[(j, i)].abs();
            }

            // The norms cannot be made similar if either of them is zero.
            if row_norm == 0.0 || col_norm == 0.0 {
                continue;
            }

            // Dividing the row and multiplying the column by f = √(row_norm / col_norm) makes their
            // norms equal. Round f to a power of two to avoid rounding errors.
            //  --> Note: The logarithms are subtracted because the ratio itself could overflow.
            f = ((row_norm.log2() - col_norm.log2()) / 2.0).round().exp2();

            // Skip this row and column if rescaling them would not help enough.
            if row_norm / f + col_norm * f >= REQUIRED_REDUCTION * (row_norm + col_norm) {
                continue;
            }

            // Rescale row i and column i.
            for j in (0..n).filter(|&j| j != i) {
                a[(i, j)] /= f;
                a[(j, i)] *= f;
            }

            // The norms of the other rows and columns have changed, so they must be checked again.
            is_balanced = false;
        }
    }
}

/// Compute how accurately a set of roots satisfies a polynomial.
///
/// The backward error of a single root, `r`, is
///
/// ```text
/// |p(r)| / (|c₀| + |c₁r| + ... + |cₙrⁿ|)
/// ```
///
/// This is the smallest relative change of the coefficients for which `r` is an exact root. Unlike
/// the error of the root itself, it is also small for repeated roots that are computed as well as
/// they can be. It is equal to 1 for a root at zero if `c₀ ≠ 0`.
///
/// # Arguments
///
/// * `coeffs` - Coefficients of the polynomial in ascending order, `(c₀, ..., cₙ)`. At least one of
///   them must be nonzero.
/// * `roots` - Roots.
///
/// # Returns
///
/// Largest backward error of any of the roots, or `∞` if any of the roots are not finite.
fn backward_error(coeffs: &[f64], roots: &[Complex64]) -> f64 {
    // Backward error of a single root.
    let error = |root: &Complex64| {
        // The maximum below would ignore NaN values.
        if !root.is_finite() {
            return f64::INFINITY;
        }

        // Only the constant term is left for a root at zero.
        if *root == Complex64::ZERO {
            return if coeffs[0] == 0.0 { 0.0 } else { 1.0 };
        }

        // Split the root into r = m * 2ᵉ, with |m| on the order of one, since its powers can
        // overflow or underflow.
        let root_exponent = exponent_of(root.re.abs().max(root.im.abs()));
        let m = mul_exp2_complex(*root, -root_exponent);

        // Evaluate the polynomial at m, and the sum of the magnitudes of its terms, using Horner's
        // method.
        let norm = m.norm();
        let exponent = max_term_exponent(coeffs, root_exponent);
        let (value, magnitude) = scaled_coeffs_descending(coeffs, root_exponent, exponent)
            .fold((Complex64::new(0.0, 0.0), 0.0), |(value, magnitude), c| {
                (value * m + c, magnitude * norm + c.abs())
            });
        value.norm() / magnitude
    };

    // Return the largest error.
    roots.iter().map(error).fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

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
            let expected = Complex64::new(re, im);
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
        let a = FRAC_1_SQRT_2;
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

    /// Without balancing, the errors here are larger than the smallest roots.
    #[test]
    fn test_roots_many_decades() {
        // Real roots at -1e-3, -1e-2, ..., -1e8.
        let roots: Vec<f64> = (-3..=8).map(|k| -(10.0_f64.powi(k))).collect();
        let expected: Vec<(f64, f64)> = roots.iter().map(|&root| (root, 0.0)).collect();
        let p = Polynomial::from_roots(&roots);
        let coeffs: Vec<f64> = p.coeffs().iter().rev().copied().collect();
        check_roots(&coeffs, &expected, 1e-12);

        // Complex pairs at (-3 ± 4j)a for a = 1e-4, 1e-3, ..., 1e6.
        let mut p = Polynomial::one();
        let mut expected = Vec::new();
        for k in -4..=6 {
            let a = 10.0_f64.powi(k);
            p = p * Polynomial::from_descending(&[1.0, 6.0 * a, 25.0 * a * a]);
            expected.extend([(-3.0 * a, 4.0 * a), (-3.0 * a, -4.0 * a)]);
        }
        let coeffs: Vec<f64> = p.coeffs().iter().rev().copied().collect();
        check_roots(&coeffs, &expected, 1e-11);
    }

    /// Balancing the companion matrix makes the roots of these polynomials completely wrong, so they
    /// have to be solved for without it.
    #[test]
    fn test_roots_balancing_inaccurate() {
        // The small root used to be computed as exactly zero. The others are ±√1e11j, with a real
        // part of -(1e-15 - 1e-26) / 2 that is lost to rounding errors.
        let omega = 1e11_f64.sqrt();
        check_roots(
            &[1.0, 1e-15, 1e11, 1e-15],
            &[(-1e-26, 0.0), (0.0, omega), (0.0, -omega)],
            1e-14,
        );

        // The complex pair (the roots of x² + x + 1) used to be computed as -1 and 0.
        let im = 0.75_f64.sqrt();
        check_roots(
            &[1.0, 1e100, 1e100, 1e100],
            &[(-1e100, 0.0), (-0.5, im), (-0.5, -im)],
            1e-14,
        );
    }

    /// Construct a polynomial with roots at about `1e29`, `1`, and `1e-29`, which neither the balanced
    /// nor the unbalanced companion matrix can be solved accurately for.
    ///
    /// # Returns
    ///
    /// Polynomial of degree 7.
    fn unsolvable() -> Polynomial {
        [1e29, 1e-29, 3e-29]
            .iter()
            .map(|&a| Polynomial::from_descending(&[1.0, a, a * a]))
            .fold(Polynomial::from_roots(&[-1.0]), |p, factor| p * factor)
    }

    /// Roots that are known to be completely wrong must not be returned as if they were valid.
    ///
    /// Some of the roots used to be exactly zero, even though the constant term is not.
    #[test]
    fn test_roots_inaccurate() {
        let p = unsolvable();
        assert!(p.coeffs()[0] != 0.0);
        assert_eq!(p.roots(), Err(RootsError::NoConvergence));

        // The approximate roots are still available to callers that refine them.
        let (roots, error) = p.approximate_roots().unwrap();
        assert_eq!(roots.len(), 7);
        assert!(error > MAX_ACCEPTED_BACKWARD_ERROR);
    }

    #[test]
    fn test_backward_error() {
        // (x - 1)(x - 2) = x² - 3x + 2
        let coeffs = [2.0, -3.0, 1.0];
        let error = |roots: &[f64]| {
            let roots: Vec<_> = roots.iter().map(|&re| Complex64::new(re, 0.0)).collect();
            backward_error(&coeffs, &roots)
        };
        assert_eq!(error(&[1.0, 2.0]), 0.0);

        // |p(3)| / (2 + 9 + 9) = 0.1, and the largest error counts.
        assert!((error(&[1.0, 3.0]) - 0.1).abs() < 1e-15);
        assert_eq!(error(&[0.0, 1.0]), 1.0);
        assert_eq!(error(&[f64::NAN, 1.0]), f64::INFINITY);

        // The powers of the root overflow. The terms of x² - 1e200x cancel exactly.
        let root = Complex64::new(1e200, 0.0);
        assert_eq!(backward_error(&[0.0, -1e200, 1.0], &[root]), 0.0);
    }

    #[test]
    fn test_balance() {
        // f = 2⁻¹⁰ for the first row and column, which makes both off-diagonal elements 2¹⁰.
        let mut a = Mat::from_fn(2, 2, |i, j| [[3.0, 1.0], [1_048_576.0, 5.0]][i][j]);
        balance(&mut a);
        assert_eq!(
            a,
            Mat::from_fn(2, 2, |i, j| [[3.0, 1024.0], [1024.0, 5.0]][i][j])
        );

        // A triangular matrix has a zero row or column norm, so it must be left unchanged.
        let triangular = Mat::from_fn(2, 2, |i, j| [[1.0, 1e10], [0.0, 2.0]][i][j]);
        let mut a = triangular.clone();
        balance(&mut a);
        assert_eq!(a, triangular);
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

    /// The powers of the scaling factor overflow here, but the scaled coefficients do not.
    #[test]
    fn test_roots_small() {
        // The roots of x⁹ + 3e-308 are evenly spaced around a circle.
        let p = Polynomial::from_descending(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3e-308]);
        let roots = p.roots().unwrap();
        assert_eq!(roots.len(), 9);
        for root in roots {
            assert!((root.norm() / 3e-308_f64.powf(1.0 / 9.0) - 1.0).abs() < 1e-13);
        }

        // The ratio of the coefficients overflows, but the roots, ±1e200j, do not.
        check_roots(&[1e-200, 0.0, 1e200], &[(0.0, 1e200), (0.0, -1e200)], 1e-13);
    }

    /// One of the roots of `1e-300x² + 1e10x + 1` is about `-1e310`.
    #[test]
    fn test_roots_overflow() {
        assert_eq!(
            Polynomial::from_descending(&[1e-300, 1e10, 1.0]).roots(),
            Err(RootsError::NonFinite)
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
        assert_eq!(roots[..2], [Complex64::new(0.0, 0.0); 2]);
        assert!((roots[2] - Complex64::new(-2.0, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn test_roots_constant() {
        assert_eq!(Polynomial::constant(3.0).roots(), Ok(vec![]));
    }

    /// All of the coefficients are finite, but the norm of the companion matrix overflows.
    /// Balancing used to loop forever in this case.
    #[test]
    fn test_roots_norm_overflow() {
        assert_eq!(
            Polynomial::from_descending(&[1.0, 0.0, 1.5e308, 1.5e308, 1.0]).roots(),
            Err(RootsError::NonFinite)
        );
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
