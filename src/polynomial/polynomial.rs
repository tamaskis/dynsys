use linalg_traits::RealField;
use num_complex::Complex;

/// Univariate polynomial with real coefficients.
///
/// A polynomial of degree `n` is defined as
///
/// ```text
/// p(x) = a₀ + a₁x + ... + aₙxⁿ
/// ```
///
/// # Representation
///
/// Coefficients are stored in ascending order (i.e. the coefficient at index `i` multiplies
/// `xⁱ`). Coefficients of the highest powers that are exactly zero are removed, so the last
/// stored coefficient is always nonzero. The zero polynomial has no coefficients.
///
/// # Supported Operations
///
/// * `-p`
/// * `p + q`, `p - q`, and `p * q` for polynomials `p` and `q`
/// * `p * k` and `k * p` for a scalar `k`
///
/// All of these accept polynomials either by value or by reference.
///
/// # Example
///
/// ```
/// use dynsys::Polynomial;
///
/// // p(x) = x² + 3x + 2
/// let p = Polynomial::from_descending(&[1.0, 3.0, 2.0]);
///
/// // q(x) = x + 1
/// let q = Polynomial::from_descending(&[1.0, 1.0]);
///
/// assert_eq!(p.degree(), Some(2));
/// assert_eq!(p.eval(2.0), 12.0);
/// assert_eq!(&p + &q, Polynomial::from_descending(&[1.0, 4.0, 3.0]));
/// assert_eq!(p.div_rem(&q).0, Polynomial::from_descending(&[1.0, 2.0]));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Polynomial {
    /// Coefficients in ascending order, where the last coefficient (if any) is nonzero.
    coeffs: Vec<f64>,
}

impl Polynomial {
    /// Construct a polynomial from a vector of coefficients in ascending order.
    ///
    /// # Arguments
    ///
    /// * `coeffs` - Coefficients in ascending order, `(a₀, a₁, ..., aₙ)`.
    ///
    /// # Returns
    ///
    /// Polynomial with any zero coefficients of the highest powers removed.
    pub(super) fn from_vec(mut coeffs: Vec<f64>) -> Self {
        while coeffs.last().is_some_and(|c| *c == 0.0) {
            coeffs.pop();
        }
        Self { coeffs }
    }

    /// Construct a polynomial from its coefficients in ascending order (constant term first).
    ///
    /// # Arguments
    ///
    /// * `coeffs` - Coefficients in ascending order, `(a₀, a₁, ..., aₙ)`.
    ///
    /// # Returns
    ///
    /// Polynomial, `p(x) = a₀ + a₁x + ... + aₙxⁿ`.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// // p(x) = 2 + 3x + x²
    /// let p = Polynomial::from_ascending(&[2.0, 3.0, 1.0]);
    /// assert_eq!(p.eval(2.0), 12.0);
    /// ```
    #[must_use]
    pub fn from_ascending(coeffs: &[f64]) -> Self {
        Self::from_vec(coeffs.to_vec())
    }

    /// Construct a polynomial from its coefficients in descending order (highest power first).
    ///
    /// This is the same convention that is used by MATLAB.
    ///
    /// # Arguments
    ///
    /// * `coeffs` - Coefficients in descending order, `(aₙ, aₙ₋₁, ..., a₀)`.
    ///
    /// # Returns
    ///
    /// Polynomial, `p(x) = aₙxⁿ + aₙ₋₁xⁿ⁻¹ + ... + a₀`.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// // p(x) = x² + 3x + 2
    /// let p = Polynomial::from_descending(&[1.0, 3.0, 2.0]);
    /// assert_eq!(p.eval(2.0), 12.0);
    /// ```
    #[must_use]
    pub fn from_descending(coeffs: &[f64]) -> Self {
        Self::from_vec(coeffs.iter().rev().copied().collect())
    }

    /// Construct the monic polynomial with the specified real roots.
    ///
    /// # Arguments
    ///
    /// * `roots` - Real roots, `(r₁, ..., rₙ)`. Repeat a root to give it a multiplicity
    ///   greater than one.
    ///
    /// # Returns
    ///
    /// Polynomial, `p(x) = (x - r₁)...(x - rₙ)`. If there are no roots, this is `p(x) = 1`.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// let p = Polynomial::from_roots(&[-1.0, -2.0]);
    /// assert_eq!(p, Polynomial::from_descending(&[1.0, 3.0, 2.0]));
    /// ```
    #[must_use]
    pub fn from_roots(roots: &[f64]) -> Self {
        roots
            .iter()
            .fold(Self::one(), |p, &root| p * Self::from_vec(vec![-root, 1.0]))
    }

    /// Construct a constant polynomial.
    ///
    /// # Arguments
    ///
    /// * `value` - Value of the constant, `a₀`.
    ///
    /// # Returns
    ///
    /// Constant polynomial, `p(x) = a₀`.
    #[must_use]
    pub fn constant(value: f64) -> Self {
        Self::from_vec(vec![value])
    }

    /// Construct the zero polynomial.
    ///
    /// # Returns
    ///
    /// Zero polynomial, `p(x) = 0`.
    #[must_use]
    pub fn zero() -> Self {
        Self { coeffs: Vec::new() }
    }

    /// Construct the constant polynomial equal to one.
    ///
    /// # Returns
    ///
    /// Constant polynomial, `p(x) = 1`.
    #[must_use]
    pub fn one() -> Self {
        Self::constant(1.0)
    }

    /// Get the coefficients in ascending order (constant term first).
    ///
    /// # Returns
    ///
    /// Coefficients in ascending order, `(a₀, a₁, ..., aₙ)`. This is empty for the zero
    /// polynomial.
    #[must_use]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs
    }

    /// Get the degree.
    ///
    /// # Returns
    ///
    /// Degree, `n`, or [`None`] for the zero polynomial (which has no well-defined degree).
    #[must_use]
    pub fn degree(&self) -> Option<usize> {
        self.coeffs.len().checked_sub(1)
    }

    /// Get the leading coefficient.
    ///
    /// # Returns
    ///
    /// Coefficient of the highest power, `aₙ`, or [`None`] for the zero polynomial.
    #[must_use]
    pub fn leading_coeff(&self) -> Option<f64> {
        self.coeffs.last().copied()
    }

    /// Check whether this is the zero polynomial.
    ///
    /// # Returns
    ///
    /// `true` if this is the zero polynomial, `false` otherwise.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Evaluate the polynomial at a real number using Horner's method.
    ///
    /// This is generic over the type of `x` so that functions that evaluate polynomials can be
    /// differentiated using automatic differentiation (e.g. using the
    /// [`numdiff`](https://docs.rs/numdiff) crate).
    ///
    /// # Arguments
    ///
    /// * `x` - Evaluation point, `x ∈ ℝ`.
    ///
    /// # Returns
    ///
    /// Value of the polynomial, `p(x) ∈ ℝ`.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    /// use numdiff::Dual;
    ///
    /// // p(x) = x² + 3x + 2
    /// let p = Polynomial::from_descending(&[1.0, 3.0, 2.0]);
    /// assert_eq!(p.eval(2.0), 12.0);
    ///
    /// // Evaluate p(2) and p'(2) together.
    /// let result = p.eval(Dual::new(2.0, 1.0));
    /// assert_eq!(result.get_real(), 12.0);
    /// assert_eq!(result.get_dual(), 7.0);
    /// ```
    #[must_use]
    pub fn eval<T: RealField>(&self, x: T) -> T {
        self.coeffs
            .iter()
            .rev()
            .fold(T::zero(), |acc, &c| acc * x + c)
    }

    /// Evaluate the polynomial at a complex number using Horner's method.
    ///
    /// # Arguments
    ///
    /// * `z` - Evaluation point, `z ∈ ℂ`.
    ///
    /// # Returns
    ///
    /// Value of the polynomial, `p(z) ∈ ℂ`.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Complex, Polynomial};
    ///
    /// // p(x) = x² + 1 has a root at the imaginary unit.
    /// let p = Polynomial::from_descending(&[1.0, 0.0, 1.0]);
    /// assert_eq!(p.eval_complex(Complex::new(0.0, 1.0)), Complex::new(0.0, 0.0));
    /// ```
    #[must_use]
    pub fn eval_complex(&self, z: Complex<f64>) -> Complex<f64> {
        self.coeffs
            .iter()
            .rev()
            .fold(Complex::new(0.0, 0.0), |acc, &c| acc * z + c)
    }

    /// Get the derivative.
    ///
    /// # Returns
    ///
    /// Derivative, `p'(x) = a₁ + 2a₂x + ... + naₙxⁿ⁻¹`.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// let p = Polynomial::from_descending(&[1.0, 3.0, 2.0]);
    /// assert_eq!(p.derivative(), Polynomial::from_descending(&[2.0, 3.0]));
    /// ```
    #[must_use]
    pub fn derivative(&self) -> Self {
        let mut power = 0.0;
        let mut coeffs = Vec::with_capacity(self.coeffs.len().saturating_sub(1));
        for &c in self.coeffs.iter().skip(1) {
            power += 1.0;
            coeffs.push(power * c);
        }
        Self::from_vec(coeffs)
    }

    /// Scale the polynomial so that its leading coefficient is one.
    ///
    /// # Returns
    ///
    /// Monic polynomial, `p(x) / aₙ`. The zero polynomial is returned unchanged.
    #[must_use]
    pub fn to_monic(&self) -> Self {
        let Some((&leading, rest)) = self.coeffs.split_last() else {
            return Self::zero();
        };
        let mut coeffs: Vec<f64> = rest.iter().map(|&c| c / leading).collect();
        coeffs.push(1.0);
        Self { coeffs }
    }

    /// Divide by another polynomial using polynomial long division.
    ///
    /// # Arguments
    ///
    /// * `divisor` - Divisor, `d(x)`.
    ///
    /// # Returns
    ///
    /// * `quotient` - Quotient, `q(x)`.
    /// * `remainder` - Remainder, `r(x)`, which is either zero or of lower degree than `d(x)`.
    ///
    /// These satisfy `p(x) = q(x) * d(x) + r(x)` (to within floating-point error).
    ///
    /// # Panics
    ///
    /// If `divisor` is the zero polynomial.
    ///
    /// # Note
    ///
    /// Due to floating-point error, the remainder may have small nonzero coefficients even if the
    /// division is exact mathematically.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::Polynomial;
    ///
    /// // x² + 3x + 5 = (x + 1)(x + 2) + 3
    /// let p = Polynomial::from_descending(&[1.0, 3.0, 5.0]);
    /// let (quotient, remainder) = p.div_rem(&Polynomial::from_descending(&[1.0, 1.0]));
    /// assert_eq!(quotient, Polynomial::from_descending(&[1.0, 2.0]));
    /// assert_eq!(remainder, Polynomial::constant(3.0));
    /// ```
    #[must_use]
    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        let Some((&leading, divisor_rest)) = divisor.coeffs.split_last() else {
            panic!("Cannot divide by the zero polynomial.");
        };

        // The quotient is zero if the divisor has a higher degree.
        let n_rest = divisor_rest.len();
        if self.coeffs.len() <= n_rest {
            return (Self::zero(), self.clone());
        }

        // Eliminate the highest power of the remainder at each step.
        let mut remainder = self.coeffs.clone();
        let mut quotient = vec![0.0; self.coeffs.len() - n_rest];
        for (shift, q) in quotient.iter_mut().enumerate().rev() {
            *q = remainder[shift + n_rest] / leading;
            for (r, &d) in remainder[shift..].iter_mut().zip(divisor_rest) {
                *r -= *q * d;
            }
        }

        // The higher powers of the remainder are zero by construction.
        remainder.truncate(n_rest);

        (Self::from_vec(quotient), Self::from_vec(remainder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numdiff::Dual;
    use numtest::*;

    #[test]
    fn test_construction() {
        let p = Polynomial::from_ascending(&[2.0, 3.0, 1.0]);
        assert_eq!(p, Polynomial::from_descending(&[1.0, 3.0, 2.0]));
        assert_eq!(p.coeffs(), [2.0, 3.0, 1.0]);
        assert_eq!(p.degree(), Some(2));
        assert_eq!(p.leading_coeff(), Some(1.0));
        assert!(!p.is_zero());
    }

    #[test]
    fn test_construction_removes_leading_zeros() {
        let p = Polynomial::from_descending(&[0.0, -0.0, 1.0, 0.0]);
        assert_eq!(p.coeffs(), [0.0, 1.0]);
        assert_eq!(p.degree(), Some(1));
    }

    #[test]
    fn test_zero_polynomial() {
        for p in [
            Polynomial::zero(),
            Polynomial::constant(0.0),
            Polynomial::from_ascending(&[]),
            Polynomial::from_descending(&[0.0, 0.0]),
        ] {
            assert!(p.is_zero());
            assert_eq!(p.coeffs(), [0.0; 0]);
            assert_eq!(p.degree(), None);
            assert_eq!(p.leading_coeff(), None);
            assert_eq!(p.eval(3.0), 0.0);
            assert_eq!(p.derivative(), Polynomial::zero());
            assert_eq!(p.to_monic(), Polynomial::zero());
        }
    }

    #[test]
    fn test_from_roots() {
        assert_eq!(Polynomial::from_roots(&[]), Polynomial::one());
        assert_eq!(
            Polynomial::from_roots(&[1.0, 2.0, 3.0]),
            Polynomial::from_descending(&[1.0, -6.0, 11.0, -6.0])
        );
    }

    #[test]
    fn test_eval() {
        let p = Polynomial::from_descending(&[2.0, -6.0, 2.0, -1.0]);
        assert_eq!(p.eval(3.0), 5.0);
        assert_eq!(p.eval(0.0), -1.0);
    }

    #[test]
    fn test_eval_complex() {
        // (1 + 2i)² + 3(1 + 2i) + 2 = 2 + 10i
        let p = Polynomial::from_descending(&[1.0, 3.0, 2.0]);
        assert_eq!(
            p.eval_complex(Complex::new(1.0, 2.0)),
            Complex::new(2.0, 10.0)
        );
    }

    /// Automatic differentiation through `eval` should match the analytical derivative.
    #[test]
    fn test_eval_dual() {
        let p = Polynomial::from_descending(&[2.0, -6.0, 2.0, -1.0]);
        let result = p.eval(Dual::new(1.5, 1.0));
        assert_equal_to_decimal!(result.get_real(), p.eval(1.5), 14);
        assert_equal_to_decimal!(result.get_dual(), p.derivative().eval(1.5), 14);
    }

    #[test]
    fn test_derivative() {
        let p = Polynomial::from_descending(&[2.0, -6.0, 2.0, -1.0]);
        assert_eq!(
            p.derivative(),
            Polynomial::from_descending(&[6.0, -12.0, 2.0])
        );
        assert!(Polynomial::constant(5.0).derivative().is_zero());
    }

    #[test]
    fn test_to_monic() {
        let p = Polynomial::from_descending(&[2.0, 6.0, 5.0]);
        assert_eq!(p.to_monic(), Polynomial::from_descending(&[1.0, 3.0, 2.5]));
    }

    #[test]
    fn test_div_rem() {
        // Check that p = q * d + r using numbers that are exact in floating-point arithmetic.
        let p = Polynomial::from_descending(&[4.0, 0.0, -3.0, 7.0, 1.0]);
        let d = Polynomial::from_descending(&[2.0, 1.0, -1.0]);
        let (q, r) = p.div_rem(&d);
        assert_eq!(q.degree(), Some(2));
        assert!(r.degree() < d.degree());
        assert_eq!(q * d + r, p);
    }

    #[test]
    fn test_div_rem_exact() {
        let d = Polynomial::from_descending(&[1.0, 2.0]);
        let q = Polynomial::from_descending(&[1.0, 0.0, 3.0]);
        assert_eq!((&d * &q).div_rem(&d), (q, Polynomial::zero()));
    }

    #[test]
    fn test_div_rem_by_higher_degree() {
        let p = Polynomial::from_descending(&[1.0, 2.0]);
        let d = Polynomial::from_descending(&[1.0, 0.0, 3.0]);
        assert_eq!(p.div_rem(&d), (Polynomial::zero(), p.clone()));
        assert_eq!(
            Polynomial::zero().div_rem(&d),
            (Polynomial::zero(), Polynomial::zero())
        );
    }

    #[test]
    fn test_div_rem_by_constant() {
        let p = Polynomial::from_descending(&[2.0, 4.0]);
        assert_eq!(
            p.div_rem(&Polynomial::constant(2.0)),
            (Polynomial::from_descending(&[1.0, 2.0]), Polynomial::zero())
        );
    }

    #[test]
    #[should_panic(expected = "Cannot divide by the zero polynomial.")]
    fn test_div_rem_by_zero() {
        let _ = Polynomial::one().div_rem(&Polynomial::zero());
    }
}
