use crate::transfer_function::backend::backend_core::BackendCore;
use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::c2d::substitute_rational::substitute_rational;
use crate::transfer_function::c2d::substitution::Substitution;
use crate::transfer_function::frequency_response::bilinear::bilinear;
use crate::transfer_function::frequency_response::frequency_factors::{
    FrequencyFactor, FrequencyFactors,
};
use crate::transfer_function::numerics::divide::divide;
use crate::transfer_function::numerics::exponent_of::exponent_of;
use crate::transfer_function::numerics::mul_exp2::mul_exp2_complex;
use crate::transfer_function::numerics::scaled_coeffs::{
    max_term_exponent, scaled_coeffs_descending,
};
use crate::transfer_function::numerics::scaled_complex::ScaledComplex;
use crate::transfer_function::numerics::tracked_coeffs::is_rounding_noise;
use crate::transfer_function::numerics::underflow::{checked_quotient, lowest_coeff};
use crate::transfer_function::polynomial::display::format_polynomial;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::rational::operations::{feedback, parallel, scale, series};
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function::TransferFunction;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::zpk::Zpk;
use num_complex::Complex64;
use std::cmp::Ordering;

/// Magnitude of a polynomial below which its value can be inaccurate because of underflow.
const UNDERFLOW_THRESHOLD: f64 = f64::MIN_POSITIVE / f64::EPSILON;

/// Representation of a [`TransferFunction`] as a ratio of polynomials.
///
/// The transfer function is stored as its numerator (`N`) and denominator (`D`),
///
/// ```text
/// G(s) = N(s) / D(s)    (continuous time)
/// G(z) = N(z) / D(z)    (discrete time)
/// ```
///
/// The numerator and denominator are both divided by the leading coefficient of the denominator, so
/// the denominator is always monic.
///
/// Common factors of the numerator and denominator are **not** cancelled, since doing so could hide
/// unstable modes.
///
/// See [`Zpk`](crate::Zpk) for a representation that is better suited to high-order systems.
///
/// # Example
///
/// ```
/// use dynsys::{Polynomial, Rational, TransferFunction};
///
/// // G(s) = (4s + 2) / (2s + 6) = (2s + 1) / (s + 3)
/// let g: TransferFunction<Rational> = TransferFunction::from_num_den_continuous(
///     Polynomial::from_descending(&[4.0, 2.0]),
///     Polynomial::from_descending(&[2.0, 6.0]),
/// )?;
///
/// // Get the numerator and denominator.
/// assert_eq!(g.num_ref(), &Polynomial::from_descending(&[2.0, 1.0]));
/// assert_eq!(g.den_ref(), &Polynomial::from_descending(&[1.0, 3.0]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Rational {
    /// Numerator.
    pub(crate) num: Polynomial,

    /// Denominator (always monic).
    pub(crate) den: Polynomial,

    /// Time domain.
    pub(crate) time_domain: TimeDomain,
}

impl Rational {
    /// Constructor.
    ///
    /// # Arguments
    ///
    /// * `num` - Numerator.
    /// * `den` - Denominator.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::ZeroDenominator`] if `den` is the zero polynomial.
    /// * [`TransferFunctionError::NonFinite`] if the (normalized) coefficients are not finite, or if
    ///   the lowest nonzero coefficient of either polynomial underflows when it is normalized. The
    ///   latter would otherwise move zeros or poles to the origin, which can make a stable system
    ///   unstable.
    /// * [`TransferFunctionError::InvalidSampleTime`] if `time_domain` is discrete with a sample
    ///   time that is not positive and finite.
    #[allow(clippy::needless_pass_by_value)] // Avoids callers having to borrow temporaries.
    pub(crate) fn new(
        num: Polynomial,
        den: Polynomial,
        time_domain: TimeDomain,
    ) -> Result<Self, TransferFunctionError> {
        // The sample time must be valid.
        time_domain.validate()?;

        // The transfer function is undefined if the denominator is zero everywhere.
        let Some(leading) = den.leading_coeff() else {
            return Err(TransferFunctionError::ZeroDenominator);
        };

        // Dividing by a large leading coefficient can make the lowest nonzero coefficient underflow,
        // which would move a zero or pole to the origin. For example, 1e200s² + 2e25s + 1e-150 would
        // become s² + 2e-175s. All of the coefficients are still finite in that case, so this has to
        // be checked separately.
        let is_lowest_lost = [&num, &den]
            .into_iter()
            .filter_map(lowest_coeff)
            .any(|(_, lowest)| checked_quotient(lowest, leading).is_nan());

        // Divide by the leading coefficient of the denominator to make the denominator monic.
        let num = Polynomial::from_vec(num.coeffs().iter().map(|c| c / leading).collect());
        let den = den.to_monic();

        // The leading coefficient has to be checked separately since it has been divided out.
        if is_lowest_lost || !(leading.is_finite() && num.is_finite() && den.is_finite()) {
            return Err(TransferFunctionError::NonFinite);
        }

        // Return the result.
        Ok(Self {
            num,
            den,
            time_domain,
        })
    }

    /// Construct a transfer function from the result of an operation on valid transfer functions.
    ///
    /// # Arguments
    ///
    /// * `num` - Numerator. If its lowest nonzero coefficient was lost to underflow, that coefficient
    ///   must be NaN (see [`mark_lost_lowest_coeff`]).
    /// * `den` - Denominator (must be monic). The same applies to its lowest nonzero coefficient.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function.
    ///
    /// # Panics
    ///
    /// If any of the coefficients are not finite.
    ///
    /// [`mark_lost_lowest_coeff`]: crate::transfer_function::numerics::underflow::mark_lost_lowest_coeff
    pub(super) fn from_parts(num: Polynomial, den: Polynomial, time_domain: TimeDomain) -> Self {
        // Operations on finite coefficients can still overflow or underflow.
        assert!(
            num.is_finite() && den.is_finite(),
            "Transfer function has non-finite values."
        );

        // The product of monic polynomials is monic, so there is no need to normalize again.
        debug_assert_eq!(den.leading_coeff(), Some(1.0));

        // Return the result.
        Self {
            num,
            den,
            time_domain,
        }
    }

    /// Evaluate the numerator and denominator at a large complex number, with both divided by the
    /// same power of that number so that they do not overflow.
    ///
    /// With `m` and `n` as the degrees of the numerator and denominator, and `y = 1/x`,
    ///
    /// ```text
    ///        N(x)   xᵐ [N(x) / xᵐ]   yⁿ⁻ᵐ [N(x) / xᵐ]
    /// G(x) = ──── = ────────────── = ────────────────
    ///        D(x)   xⁿ [D(x) / xⁿ]     [D(x) / xⁿ]
    /// ```
    ///
    /// The terms in brackets are polynomials in `y`, which stay bounded as `|x|` increases. The
    /// remaining power of `x` can still overflow or underflow, so its exponent is kept separate.
    ///
    /// # Arguments
    ///
    /// * `x` - Evaluation point, `x ∈ ℂ`. This should satisfy `|x| > 1`, since the powers of `y`
    ///   could otherwise overflow instead.
    ///
    /// # Returns
    ///
    /// * `num` - Mantissa of the scaled numerator, `N(x) / (2ᵏxⁿ)`.
    /// * `den` - Scaled denominator, `D(x) / xⁿ`.
    /// * `exponent` - Exponent of the scaled numerator, `k`.
    fn eval_scaled(&self, x: Complex64) -> (Complex64, Complex64, i32) {
        // Reciprocal of the evaluation point, y = 1/x.
        let y = divide(Complex64::ONE, x);

        // N(x) / xᵐ and D(x) / xⁿ.
        let mut num = ScaledComplex::new(self.num.eval_complex_reversed(y));
        let den = self.den.eval_complex_reversed(y);

        // Number of coefficients, which exceeds the degree by one (this cancels out below).
        let num_len = self.num.coeffs().len();
        let den_len = self.den.coeffs().len();

        // Convert N(x) / xᵐ to N(x) / xⁿ by dividing by xⁿ⁻ᵐ if n > m, or multiplying by xᵐ⁻ⁿ if
        // m > n.
        //  --> Note: The factors are applied one at a time, and the exponent is factored out after
        //      each of them. Otherwise, the product could overflow or underflow even if dividing it
        //      by the denominator would bring it back into range. An overflow would also not simply
        //      give an infinite result, since multiplying complex numbers with infinite parts gives
        //      NaN.
        let x = ScaledComplex::new(x);
        for _ in num_len..den_len {
            num = num / x;
        }
        for _ in den_len..num_len {
            num = num * x;
        }

        // Return the result.
        (num.mantissa, den, num.exponent)
    }

    /// Evaluate the numerator and denominator at the point that corresponds to zero frequency,
    /// `s = 0` or `z = 1`.
    ///
    /// In discrete time, `D(1)` is the sum of all the coefficients. If there is a pole at `z = 1`
    /// (i.e. an integrator), they should cancel, but usually only do so to within rounding errors.
    /// For example, `(z - 1)(z - 0.3) = z² - 1.3z + 0.3`, but `1 - 1.3 + 0.3` is about `5e-17` in
    /// floating-point arithmetic. The gain would then be huge with an arbitrary sign, instead of
    /// infinite. Therefore, a sum that is indistinguishable from rounding errors is replaced by
    /// zero. The same applies to a zero at `z = 1`.
    ///
    /// In continuous time, the values are the constant terms, which are always kept as is.
    ///
    /// # Returns
    ///
    /// * `num` - Numerator, `N(0)` or `N(1)`.
    /// * `den` - Denominator, `D(0)` or `D(1)`.
    ///
    /// # Note
    ///
    /// A pole or zero that is not exactly at `z = 1`, but too close to it to be resolved by the
    /// coefficients, is treated as if it were.
    fn eval_dc(&self) -> (f64, f64) {
        // Evaluation point, s = 0 or z = 1.
        let x = self.time_domain.dc_point();

        // Evaluate a polynomial, and compare the result to the sum of the magnitudes of its terms.
        let eval = |p: &Polynomial| {
            let value = p.eval(x);
            let magnitude = p.abs_coeffs().eval(x);
            if is_rounding_noise(value, magnitude, p.coeffs().len()) {
                0.0
            } else {
                value
            }
        };

        // Return the result.
        (eval(&self.num), eval(&self.den))
    }
}

// ------------------------------------------------------
// `TransferFunction<Rational>` constructors and getters.
// ------------------------------------------------------

impl TransferFunction<Rational> {
    /// Construct a transfer function from its numerator and denominator.
    ///
    /// # Arguments
    ///
    /// * `num` - Numerator.
    /// * `den` - Denominator.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::ZeroDenominator`] if `den` is the zero polynomial.
    /// * [`TransferFunctionError::NonFinite`] if the (normalized) coefficients are not finite, or if
    ///   the lowest nonzero coefficient of either polynomial underflows when it is normalized. The
    ///   latter would otherwise move zeros or poles to the origin, which can make a stable system
    ///   unstable.
    /// * [`TransferFunctionError::InvalidSampleTime`] if `time_domain` is discrete with a sample
    ///   time that is not positive and finite.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TimeDomain, TransferFunction};
    ///
    /// // G(s) = 6 / (2s + 4) = 3 / (s + 2)
    /// let g = TransferFunction::from_num_den(
    ///     Polynomial::constant(6.0),
    ///     Polynomial::from_descending(&[2.0, 4.0]),
    ///     TimeDomain::Continuous,
    /// )?;
    ///
    /// // Get the gain of the zero-pole-gain form.
    /// assert_equal_to_decimal!(g.gain(), 3.0, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_num_den(
        num: Polynomial,
        den: Polynomial,
        time_domain: TimeDomain,
    ) -> Result<Self, TransferFunctionError> {
        Ok(Self {
            backend: Rational::new(num, den, time_domain)?,
        })
    }

    /// Construct a continuous-time transfer function from its numerator and denominator.
    ///
    /// # Arguments
    ///
    /// * `num` - Numerator, `N(s)`.
    /// * `den` - Denominator, `D(s)`.
    ///
    /// # Returns
    ///
    /// Continuous-time transfer function, `G(s) = N(s) / D(s)`.
    ///
    /// # Errors
    ///
    /// See [`TransferFunction::from_num_den`].
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 6 / (2s + 4) = 3 / (s + 2)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(6.0),
    ///     Polynomial::from_descending(&[2.0, 4.0]),
    /// )?;
    ///
    /// // Get the gain of the zero-pole-gain form.
    /// assert_equal_to_decimal!(g.gain(), 3.0, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_num_den_continuous(
        num: Polynomial,
        den: Polynomial,
    ) -> Result<Self, TransferFunctionError> {
        Self::from_num_den(num, den, TimeDomain::Continuous)
    }

    /// Construct a discrete-time transfer function from its numerator and denominator.
    ///
    /// # Arguments
    ///
    /// * `num` - Numerator, `N(z)`.
    /// * `den` - Denominator, `D(z)`.
    /// * `sample_time` - Sample time, `T` \[s\].
    ///
    /// # Returns
    ///
    /// Discrete-time transfer function, `G(z) = N(z) / D(z)`.
    ///
    /// # Errors
    ///
    /// See [`TransferFunction::from_num_den`].
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Polynomial, TimeDomain, TransferFunction};
    ///
    /// // G(z) = 1 / (z - 0.5) with a sample time of 0.1 s
    /// let g = TransferFunction::from_num_den_discrete(
    ///     Polynomial::one(),
    ///     Polynomial::from_descending(&[1.0, -0.5]),
    ///     0.1,
    /// )?;
    ///
    /// // Get the time domain.
    /// assert_eq!(g.time_domain(), TimeDomain::Discrete { sample_time: 0.1 });
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_num_den_discrete(
        num: Polynomial,
        den: Polynomial,
        sample_time: f64,
    ) -> Result<Self, TransferFunctionError> {
        Self::from_num_den(num, den, TimeDomain::Discrete { sample_time })
    }

    /// Get a reference to the numerator.
    ///
    /// Unlike [`TransferFunction::num`], this does not copy the numerator.
    ///
    /// # Returns
    ///
    /// Numerator, scaled such that the denominator is monic.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 6 / (2s + 4) = 3 / (s + 2)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(6.0),
    ///     Polynomial::from_descending(&[2.0, 4.0]),
    /// )?;
    ///
    /// // Get the numerator.
    /// assert_eq!(g.num_ref(), &Polynomial::constant(3.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn num_ref(&self) -> &Polynomial {
        &self.backend.num
    }

    /// Get a reference to the denominator.
    ///
    /// Unlike [`TransferFunction::den`], this does not copy the denominator.
    ///
    /// # Returns
    ///
    /// Monic denominator.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 6 / (2s + 4) = 3 / (s + 2)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(6.0),
    ///     Polynomial::from_descending(&[2.0, 4.0]),
    /// )?;
    ///
    /// // Get the denominator.
    /// assert_eq!(g.den_ref(), &Polynomial::from_descending(&[1.0, 2.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn den_ref(&self) -> &Polynomial {
        &self.backend.den
    }
}

// -----------------------------------------
// `TransferFunctionBackend` implementation.
// -----------------------------------------

impl TransferFunctionBackend for Rational {}

impl BackendCore for Rational {
    fn from_gain(
        gain: f64,
        time_domain: TimeDomain,
        _: Token,
    ) -> Result<Self, TransferFunctionError> {
        Self::new(Polynomial::constant(gain), Polynomial::one(), time_domain)
    }

    fn time_domain(&self, _: Token) -> TimeDomain {
        self.time_domain
    }

    fn zeros(&self, _: Token) -> Result<Vec<Complex64>, RootsError> {
        self.num.roots()
    }

    fn poles(&self, _: Token) -> Result<Vec<Complex64>, RootsError> {
        self.den.roots()
    }

    fn gain(&self, _: Token) -> f64 {
        self.num.leading_coeff().unwrap_or(0.0)
    }

    fn num(&self, _: Token) -> Polynomial {
        self.num.clone()
    }

    fn den(&self, _: Token) -> Polynomial {
        self.den.clone()
    }

    fn frequency_factors(&self, _: Token) -> FrequencyFactors {
        // Convert both to polynomials in w.
        //  --> Note: The factors of the polynomials are not known, so each of them is a single
        //      factor.
        match self.time_domain {
            TimeDomain::Continuous => FrequencyFactors {
                num: vec![FrequencyFactor::from_accurate(self.num.clone())],
                den: vec![FrequencyFactor::from_accurate(self.den.clone())],
                z_form: None,
            },
            TimeDomain::Discrete { .. } => {
                // Using the same order for both bilinear transforms preserves their ratio.
                let order = self.num.degree().max(self.den.degree()).unwrap_or(0);
                FrequencyFactors {
                    num: vec![bilinear(&self.num, order)],
                    den: vec![bilinear(&self.den, order)],
                    z_form: Some((self.num.clone(), self.den.clone())),
                }
            }
        }
    }

    fn is_proper(&self, _: Token) -> bool {
        self.num.degree() <= self.den.degree()
    }

    fn eval(&self, x: Complex64, _: Token) -> Complex64 {
        // At infinity, only the leading terms matter, and the denominator is monic.
        //  --> Note: This has to be handled separately, since multiplying complex numbers with
        //      infinite parts gives NaN.
        if x.is_infinite() {
            let limit = match (
                self.num.leading_coeff(),
                self.num.degree().cmp(&self.den.degree()),
            ) {
                (None, _) | (_, Ordering::Less) => 0.0,
                (Some(leading), Ordering::Equal) => leading,
                (_, Ordering::Greater) => f64::INFINITY,
            };
            return Complex64::new(limit, 0.0);
        }

        // Evaluate the numerator and denominator.
        //  --> Note: At zero frequency, this has to detect poles in the same way as the DC gain.
        let (mut num, mut den) = if x == Complex64::new(self.time_domain.dc_point(), 0.0) {
            let (num, den) = self.eval_dc();
            (Complex64::new(num, 0.0), Complex64::new(den, 0.0))
        } else {
            (self.num.eval_complex(x), self.den.eval_complex(x))
        };

        // Exponent of the ratio, which is kept separate if the magnitudes are extreme.
        let mut exponent = 0;

        // For large |x|, N(x) and D(x) can overflow even if their ratio is finite, so divide both
        // by the same power of x.
        //  --> Note: This is only done if needed, because the rounding error in 1/x means that D(x)
        //      might no longer be exactly zero at a pole.
        if !(num.is_finite() && den.is_finite()) && x.norm() > 1.0 {
            (num, den, exponent) = self.eval_scaled(x);
        }

        // For small |x|, N(x) and D(x) can underflow even if their ratio does not, so factor out
        // their magnitudes.
        if x != Complex64::ZERO
            && x.norm() < 1.0
            && num.norm().min(den.norm()) < UNDERFLOW_THRESHOLD
        {
            let (num_exponent, den_exponent);
            (num, num_exponent) = eval_mantissa(&self.num, x);
            (den, den_exponent) = eval_mantissa(&self.den, x);
            exponent = num_exponent - den_exponent;
        }

        // Complex division by zero always gives NaN, but the value at a pole is infinite unless the
        // numerator is also zero.
        if den == Complex64::ZERO && num != Complex64::ZERO && !num.is_nan() {
            return Complex64::new(f64::INFINITY, 0.0);
        }

        // Return the result.
        let ratio = divide(num, den);
        mul_exp2_complex(ratio, exponent)
    }

    fn dc_gain(&self, _: Token) -> f64 {
        // Note: Real division by zero gives ±∞, so poles do not have to be handled separately.
        let (num, den) = self.eval_dc();
        num / den
    }

    fn substitute(
        &self,
        substitution: &Substitution,
        sample_time: f64,
        _: Token,
    ) -> Result<Self, TransferFunctionError> {
        substitute_rational(self, substitution, sample_time)
    }

    fn to_zpk(&self, _: Token) -> Result<Zpk, TransferFunctionError> {
        let g = TransferFunction {
            backend: self.clone(),
        };
        Ok(g.to_zpk()
            .map_err(TransferFunctionError::from_roots_error)?
            .backend)
    }

    fn from_zpk(zpk: Zpk, _: Token) -> Result<Self, TransferFunctionError> {
        Ok(TransferFunction { backend: zpk }.to_rational()?.backend)
    }

    fn feedback(&self, h: &Self, _: Token) -> Result<Self, TransferFunctionError> {
        feedback(self, h)
    }

    fn parallel(&self, h: &Self, _: Token) -> Self {
        parallel(self, h)
    }

    fn series(&self, h: &Self, _: Token) -> Self {
        series(self, h)
    }

    fn format_fraction(
        &self,
        variable: &str,
        precision: Option<usize>,
        _: Token,
    ) -> (String, Option<String>) {
        // The denominator is monic, so it is equal to one if it is constant.
        let den = (self.den.degree() != Some(0))
            .then(|| format_polynomial(&self.den, variable, precision));

        // Return the result.
        (format_polynomial(&self.num, variable, precision), den)
    }

    fn scale(&self, k: f64, _: Token) -> Self {
        scale(self, k)
    }
}

// -----------------
// Helper functions.
// -----------------

/// Evaluate a polynomial at a small complex number, with its magnitude factored out so that it does
/// not underflow.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(x)`.
/// * `x` - Evaluation point, `x ∈ ℂ`. This must be finite and nonzero.
///
/// # Returns
///
/// * `mantissa` - Scaled value, `p(x) / 2ᵏ`.
/// * `exponent` - Exponent, `k`, for which the largest term of `mantissa` is on the order of one.
fn eval_mantissa(p: &Polynomial, x: Complex64) -> (Complex64, i32) {
    // Split the evaluation point into x = 2ᵉy, with |y| between 1 and 2.
    let x_exponent = exponent_of(x.norm());
    let y = mul_exp2_complex(x, -x_exponent);

    // Evaluate the polynomial in terms of y using Horner's method.
    //  --> Note: Scaling by powers of two is exact, so the value is still exactly zero at a root if
    //      it would be without scaling.
    let exponent = max_term_exponent(p.coeffs(), x_exponent);
    let mantissa = scaled_coeffs_descending(p.coeffs(), x_exponent, exponent)
        .fold(Complex64::ZERO, |acc, c| acc * y + c);

    // Return the result.
    (mantissa, exponent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{dtf, tf};
    use numtest::*;

    /// Construct a polynomial.
    ///
    /// # Arguments
    ///
    /// * `coeffs` - Coefficients in descending order.
    ///
    /// # Returns
    ///
    /// Polynomial.
    fn poly(coeffs: &[f64]) -> Polynomial {
        Polynomial::from_descending(coeffs)
    }

    #[test]
    fn test_new_normalizes() {
        let g = tf(&[4.0, 2.0], &[2.0, 6.0, 8.0]);
        assert_eq!(g.num_ref(), &poly(&[2.0, 1.0]));
        assert_eq!(g.den_ref(), &poly(&[1.0, 3.0, 4.0]));
        assert_eq!(g.time_domain(), TimeDomain::Continuous);
    }

    #[test]
    fn test_new_errors() {
        let one = Polynomial::one;
        assert_eq!(
            TransferFunction::from_num_den_continuous(one(), Polynomial::zero()),
            Err(TransferFunctionError::ZeroDenominator)
        );
        for (num, den) in [
            (poly(&[f64::NAN]), one()),
            (poly(&[f64::INFINITY]), one()),
            (one(), poly(&[1.0, f64::NAN])),
            (one(), poly(&[f64::INFINITY])),
            (one(), poly(&[f64::NAN, 1.0])),
            (poly(&[1e300]), poly(&[1e-300])),
        ] {
            assert_eq!(
                TransferFunction::from_num_den_continuous(num, den),
                Err(TransferFunctionError::NonFinite)
            );
        }
        for sample_time in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                TransferFunction::from_num_den_discrete(one(), one(), sample_time),
                Err(TransferFunctionError::InvalidSampleTime)
            );
        }
    }

    /// Normalizing the denominator must not silently move a pole or zero to the origin.
    #[test]
    fn test_new_underflow() {
        for (num, den) in [
            // The denominator used to become s² + 2e-175s.
            (Polynomial::one(), poly(&[1e200, 2e25, 1e-150])),
            // The same can happen to the numerator, including if it becomes zero everywhere.
            (poly(&[1e200, 1e-150]), poly(&[1e200, 1.0])),
            (poly(&[1e-150]), poly(&[1e200, 1.0])),
            // There can also be a pole that is actually at the origin.
            (Polynomial::one(), poly(&[1e200, 2e25, 1e-150, 0.0])),
        ] {
            assert_eq!(
                TransferFunction::from_num_den_continuous(num, den),
                Err(TransferFunctionError::NonFinite)
            );
        }

        // Coefficients that are small but accurate, or exactly zero, are not a problem.
        let g = tf(&[1e-310], &[1.0, 1e-310, 0.0]);
        assert_eq!(g.den_ref(), &poly(&[1.0, 1e-310, 0.0]));
    }

    #[test]
    fn test_gain() {
        assert_equal_to_decimal!(tf(&[6.0, 3.0], &[2.0, 8.0]).gain(), 3.0, 15);
        assert_equal_to_decimal!(tf(&[], &[1.0, 1.0]).gain(), 0.0, 15);
        let g = TransferFunction::<Rational>::from_gain(4.0, TimeDomain::Continuous).unwrap();
        assert_eq!(g, tf(&[4.0], &[1.0]));
        assert_equal_to_decimal!(g.gain(), 4.0, 15);
    }

    #[test]
    fn test_is_proper() {
        assert!(tf(&[1.0], &[1.0, 1.0]).is_proper());
        assert!(tf(&[1.0, 0.0], &[1.0, 1.0]).is_proper());
        assert!(!tf(&[1.0, 0.0], &[1.0]).is_proper());
        assert!(tf(&[], &[1.0]).is_proper());
    }

    #[test]
    fn test_poles_and_zeros() {
        // G(s) = (s + 3) / (s² + 2s + 5)
        let g = tf(&[1.0, 3.0], &[1.0, 2.0, 5.0]);
        let zeros = g.zeros().unwrap();
        assert_eq!(zeros.len(), 1);
        assert_equal_to_decimal!(zeros[0].re, -3.0, 14);
        let poles = g.poles().unwrap();
        assert_eq!(poles.len(), 2);
        for pole in poles {
            assert_equal_to_decimal!(pole.re, -1.0, 14);
            assert_equal_to_decimal!(pole.im.abs(), 2.0, 14);
        }
        assert_eq!(tf(&[], &[1.0]).zeros(), Err(RootsError::ZeroPolynomial));
    }

    #[test]
    fn test_is_stable_continuous() {
        assert_eq!(tf(&[1.0], &[1.0, 2.0, 5.0]).is_stable(), Ok(true));
        assert_eq!(tf(&[1.0], &[1.0, -2.0]).is_stable(), Ok(false));
        assert_eq!(tf(&[1.0], &[1.0, 0.0]).is_stable(), Ok(false));
        assert_eq!(tf(&[1.0], &[1.0]).is_stable(), Ok(true));
    }

    #[test]
    fn test_is_stable_discrete() {
        assert_eq!(dtf(&[1.0], &[1.0, -0.5]).is_stable(), Ok(true));
        assert_eq!(dtf(&[1.0], &[1.0, 0.5]).is_stable(), Ok(true));
        assert_eq!(dtf(&[1.0], &[1.0, 2.0]).is_stable(), Ok(false));
        assert_eq!(dtf(&[1.0], &[1.0, -1.0]).is_stable(), Ok(false));
    }

    /// An unstable pole must not be hidden by a matching zero.
    #[test]
    fn test_is_stable_with_cancellation() {
        // G(s) = (s - 1) / ((s - 1)(s + 3))
        assert_eq!(tf(&[1.0, -1.0], &[1.0, 2.0, -3.0]).is_stable(), Ok(false));
    }

    #[test]
    fn test_eval() {
        // G(1 + j) = 1 / (2 + j) = 0.4 - 0.2j
        let result = tf(&[1.0], &[1.0, 1.0]).eval(Complex64::new(1.0, 1.0));
        assert_equal_to_decimal!(result.re, 0.4, 15);
        assert_equal_to_decimal!(result.im, -0.2, 15);
    }

    /// The limit at infinite frequency only depends on the leading terms. It used to be NaN for
    /// improper transfer functions.
    #[test]
    fn test_eval_infinite_frequency() {
        for (g, expected) in [
            (tf(&[1.0, 0.0], &[1.0]), f64::INFINITY),
            (tf(&[-2.0, 0.0, 1.0], &[1.0, 1.0]), f64::INFINITY),
            (tf(&[6.0, 1.0], &[2.0, 1.0]), 3.0),
            (tf(&[1.0], &[1.0, 1.0]), 0.0),
            (tf(&[], &[1.0]), 0.0),
        ] {
            let response = g.frequency_response(f64::INFINITY);
            assert_eq!(response, Complex64::new(expected, 0.0));
        }
    }

    /// The squared magnitude of the denominator overflows or underflows here, but the result does
    /// not.
    #[test]
    fn test_eval_extreme_denominator() {
        for corner in [1e10, 1e-11] {
            let low_pass = tf(&[corner], &[1.0, corner]);
            let high_pass = tf(&[1.0, 0.0], &[1.0, corner]);
            let mut low_passes = low_pass.clone();
            let mut high_passes = high_pass.clone();
            for _ in 1..16 {
                low_passes = low_passes * &low_pass;
                high_passes = high_passes * &high_pass;
            }
            assert_equal_to_decimal!(low_passes.magnitude(0.0), 1.0, 13);
            assert_equal_to_decimal!(low_passes.magnitude(corner), 2.0_f64.powi(-8), 13);
            assert_equal_to_decimal!(high_passes.magnitude(corner), 2.0_f64.powi(-8), 13);
        }
    }

    /// N(jω) and D(jω) both overflow here, but the result does not.
    #[test]
    fn test_eval_high_frequency() {
        // Raise a first-order transfer function to the specified power.
        let power = |g: &TransferFunction<Rational>, n: usize| {
            (1..n).fold(g.clone(), |product, _| product * g)
        };
        let low_pass = tf(&[1.0], &[1.0, 1.0]);
        let high_pass = tf(&[1.0, 0.0], &[1.0, 1.0]);

        // (s / (s + 1))ⁿ → 1 as ω → ∞.
        for (n, omega) in [(16, 1e20), (16, 1e300), (32, 1e10)] {
            let response = power(&high_pass, n).frequency_response(omega);
            assert_equal_to_decimal!(response.re, 1.0, 15);
            assert_equal_to_decimal!(response.im, 0.0, 8);
        }

        // 1 / (s + 1)¹⁶ → 0 as ω → ∞.
        assert_equal_to_decimal!(power(&low_pass, 16).magnitude(1e30), 0.0, 15);

        // s¹⁷ / (s + 1)¹⁶ → s as ω → ∞, which has more zeros than poles.
        let improper = power(&high_pass, 16) * tf(&[1.0, 0.0], &[1.0]);
        let response = improper.frequency_response(1e20);
        assert_equal_to_rtol!(response.im, 1e20, 1e-14);

        // The zero transfer function is zero everywhere.
        assert_equal_to_decimal!((power(&low_pass, 16) * 0.0).magnitude(1e30), 0.0, 15);
    }

    /// (1/ω)¹⁶ = 1e-400 underflows here, but its product with the numerator (1e160) does not.
    #[test]
    fn test_eval_high_frequency_large_numerator() {
        let low_pass = tf(&[1e10], &[1.0, 1e10]);
        let low_passes = (1..16).fold(low_pass.clone(), |product, _| product * &low_pass);
        assert_equal_to_rtol!(low_passes.magnitude(1e25), 1e-240, 1e-13);
    }

    /// Improper transfer functions grow without bound, which used to give NaN instead of infinity.
    #[test]
    fn test_eval_improper_overflow() {
        // G(s) = s³
        let g = tf(&[1.0, 0.0, 0.0, 0.0], &[1.0]);
        assert_eq!(g.magnitude(1e200), f64::INFINITY);
        assert_equal_to_rtol!(g.magnitude(1e100), 1e300, 1e-13);
    }

    /// The numerator divided by the highest power of the denominator overflows here, but the result
    /// does not. This used to be infinite.
    #[test]
    fn test_eval_improper_large_numerator() {
        // G(s) = 4e268(s + 1)⁴ / ((s + 1)(s + 1e147)(s + 5e147))
        let c = |re: f64| Complex64::new(re, 0.0);
        let zpk = TransferFunction::from_zpk_continuous(
            vec![c(-1.0); 4],
            vec![c(-1.0), c(-1e147), c(-5e147)],
            4e268,
        )
        .unwrap();
        let g = zpk.to_rational().unwrap();
        let (actual, expected) = (g.frequency_response(1e50), zpk.frequency_response(1e50));
        assert_equal_to_rtol!(expected.norm(), 8e123, 1e-13);
        assert!((actual - expected).norm() < 1e-13 * expected.norm());
    }

    /// The result must be consistent on both sides of the frequency where D(jω) starts to overflow.
    #[test]
    fn test_eval_continuous_across_overflow() {
        // G(s) = ((s + 5e18) / (s + 1e19))¹⁶, for which D(jω) overflows above ω ≈ 1.6e19.
        let factor = tf(&[1.0, 5e18], &[1.0, 1e19]);
        let g = (1..16).fold(factor.clone(), |product, _| product * &factor);
        for omega in [1e18, 1e19, 1.5e19, 3e19, 1e20, 1e21] {
            let expected = factor.magnitude(omega).powi(16);
            assert_equal_to_rtol!(g.magnitude(omega), expected, 1e-13);
        }
    }

    /// A pole must still be detected exactly, even though 49 * (1/49) ≠ 1 in floating point.
    #[test]
    fn test_eval_at_large_pole() {
        let result = tf(&[1.0], &[1.0, -49.0]).eval(Complex64::new(49.0, 0.0));
        assert_eq!(result, Complex64::new(f64::INFINITY, 0.0));
    }

    #[test]
    fn test_frequency_response_discrete() {
        // A one-sample delay has unity gain and a phase of -ωT.
        let response = dtf(&[1.0], &[1.0, 0.0]).frequency_response(5.0);
        assert_equal_to_decimal!(response.norm(), 1.0, 15);
        assert_equal_to_decimal!(response.arg(), -0.5, 15);
    }

    #[test]
    fn test_dc_gain() {
        assert_equal_to_decimal!(tf(&[1.0, 6.0], &[1.0, 5.0, 2.0]).dc_gain(), 3.0, 15);
        assert_equal_to_decimal!(dtf(&[1.0], &[1.0, -0.5]).dc_gain(), 2.0, 15);
        assert!(tf(&[1.0], &[1.0, 0.0]).dc_gain().is_infinite());
        assert!(tf(&[1.0, 0.0], &[1.0, 0.0]).dc_gain().is_nan());
    }

    /// The coefficients of a denominator with a pole at `z = 1` often only cancel to within rounding
    /// errors, which used to give a huge finite gain with an arbitrary sign.
    #[test]
    fn test_dc_gain_discrete_integrator() {
        for pole in [0.1, 0.2, 0.3, 0.4, 0.6, 0.9] {
            // Integrator, G(z) = 1 / ((z - 1)(z - p)).
            let integrator = Polynomial::from_roots(&[1.0, pole]);
            let coeffs: Vec<f64> = integrator.coeffs().iter().rev().copied().collect();
            let g = dtf(&[1.0], &coeffs);
            assert!(g.dc_gain().is_infinite());
            assert_eq!(g.magnitude(0.0), f64::INFINITY);
            let response = g.frequency_response(0.0);
            assert_eq!(response, Complex64::new(f64::INFINITY, 0.0));

            // Differentiator, G(z) = (z - 1)(z - p) / z².
            let g = dtf(&coeffs, &[1.0, 0.0, 0.0]);
            assert_eq!(g.dc_gain(), 0.0);
            assert_eq!(g.magnitude(0.0), 0.0);

            // Both a pole and a zero at z = 1.
            let g = dtf(&coeffs, &coeffs);
            assert!(g.dc_gain().is_nan());
            assert!(g.frequency_response(0.0).is_nan());
        }
    }

    /// Poles that are close to `z = 1` must not be mistaken for integrators.
    #[test]
    fn test_dc_gain_slow_discrete_pole() {
        let g = dtf(&[1e-12], &[1.0, -1.0 + 1e-12]);
        assert_equal_to_rtol!(g.dc_gain(), 1.0, 1e-3);
        assert_eq!(g.frequency_response(0.0).re, g.dc_gain());

        // In continuous time, the constant term is accurate no matter how small it is.
        let g = tf(&[1e-300], &[1.0, 1e-300]);
        assert_equal_to_decimal!(g.dc_gain(), 1.0, 15);
        assert_equal_to_decimal!(g.magnitude(0.0), 1.0, 15);
    }

    #[test]
    fn test_feedback() {
        // G(s) = 2 / (s + 1) and H(s) = 3 / (s + 4)
        let g = tf(&[2.0], &[1.0, 1.0]);
        let h = tf(&[3.0], &[1.0, 4.0]);
        let closed_loop = g.feedback(&h).unwrap();
        assert_eq!(closed_loop, tf(&[2.0, 8.0], &[1.0, 5.0, 10.0]));

        // The result should equal G / (1 + GH) at any point.
        let s = Complex64::new(0.3, 1.7);
        let expected = g.eval(s) / (1.0 + g.eval(s) * h.eval(s));
        assert!((closed_loop.eval(s) - expected).norm() < 1e-15);
    }

    #[test]
    fn test_feedback_algebraic_loop() {
        let g = TransferFunction::<Rational>::from_gain(1.0, TimeDomain::Continuous).unwrap();
        assert_eq!(
            g.feedback(&-&g),
            Err(TransferFunctionError::ZeroDenominator)
        );
    }

    #[test]
    #[should_panic(expected = "Transfer functions have different time domains: \
                               Continuous and Discrete { sample_time: 0.1 }.")]
    fn test_feedback_mismatched_time_domains() {
        let _ = tf(&[1.0], &[1.0, 1.0]).feedback(&dtf(&[1.0], &[1.0]));
    }

    /// The numerator and denominator both underflow here, but their ratio does not.
    #[test]
    fn test_eval_low_frequency() {
        // G(s) = s¹⁶ / (s¹⁸ + s¹⁷) ≈ 1/s
        let mut num = vec![1.0];
        num.resize(17, 0.0);
        let mut den = vec![1.0, 1.0];
        den.resize(19, 0.0);
        let g = tf(&num, &den);
        for omega in [1e-10, 1e-17, 1e-18, 1e-19, 1e-21, 1e-100, 1e-300] {
            let response = g.frequency_response(omega);
            assert_equal_to_rtol!(response.im, -1.0 / omega, 1e-14);
        }

        // There is still a pole and a zero at s = 0.
        assert!(g.eval(Complex64::ZERO).is_nan());

        // A zero with a small magnitude is still exact.
        let g = tf(&[1.0, -1e-200], &[1.0, 1.0]);
        assert_eq!(g.eval(Complex64::new(1e-200, 0.0)), Complex64::ZERO);
    }

    /// The numerator and denominator can be so close to overflowing that dividing them overflows.
    #[test]
    fn test_eval_close_to_overflow() {
        // G(s) = s² / (s² + 1e154s) = s / (s + 1e154), so |G(jω)| = x / √(x² + 1) for x = ω / 1e154.
        let g = tf(&[1.0, 0.0, 0.0], &[1.0, 1e154, 0.0]);
        for x in [0.1, 1.0, 1.2, 1.3, 2.0_f64] {
            assert_equal_to_decimal!(g.magnitude(x * 1e154), x / x.hypot(1.0), 14);
        }
    }
}
