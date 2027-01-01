use crate::transfer_function::backend::backend_core::BackendCore;
use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::c2d::substitute_zpk::substitute_zpk;
use crate::transfer_function::c2d::substitution::Substitution;
use crate::transfer_function::frequency_response::frequency_factors::{
    FrequencyFactor, FrequencyFactors,
};
use crate::transfer_function::numerics::mul_exp2::{mul_exp2, mul_exp2_complex};
use crate::transfer_function::numerics::rescale::{rescale, rescale_real};
use crate::transfer_function::numerics::scaled_complex::ScaledComplex;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function::TransferFunction;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::conversions::{expand_factored, frequency_factors_from_roots};
use crate::transfer_function::zpk::display::format_factored;
use crate::transfer_function::zpk::operations::{feedback, parallel, scale, series};
use num_complex::Complex64;
use std::cmp::Ordering;

/// Relative tolerance used for matching complex conjugates.
const CONJUGATE_RTOL: f64 = 1e-12;

/// Representation of a [`TransferFunction`] in zero-pole-gain form.
///
/// The transfer function is stored as its zeros (`zᵢ`), poles (`pᵢ`), and gain (`k`),
///
/// ```text
///          (s - z₁)(s - z₂)...(s - zₘ)
/// G(s) = k ───────────────────────────
///          (s - p₁)(s - p₂)...(s - pₙ)
/// ```
///
/// where `s` is replaced by `z` in discrete time. Note that `k` is generally not the DC gain (see
/// [`TransferFunction::dc_gain`]).
///
/// Compared to [`Rational`](crate::Rational), this form is much less sensitive to floating-point
/// error for high-order systems, and its poles and zeros are known without having to solve for
/// them.
///
/// Complex zeros and poles always come in exact conjugate pairs, since the transfer function has
/// real coefficients. Matching zeros and poles are **not** cancelled, since doing so could hide
/// unstable modes.
///
/// # Supported Operations
///
/// `g + h` and `g - h` have to solve for the new zeros, and feedback connections have to solve for
/// the new poles. These are subject to the limitations described in [`Polynomial::roots`], while
/// all the other zeros and poles are kept exactly. `g + h` and `g - h` also panic if the new zeros
/// cannot be computed, which can happen if the polynomial coefficients overflow.
///
/// # Equality
///
/// Two transfer functions are only equal (`==`) if their zeros and poles are in the same order.
///
/// # Example
///
/// ```
/// use numtest::*;
///
/// use dynsys::{Complex64, TransferFunction, Zpk, j};
///
/// // G(s) = 10(s + 1) / ((s + 1 - 2j)(s + 1 + 2j))
/// let g: TransferFunction<Zpk> = TransferFunction::from_zpk_continuous(
///     vec![Complex64::new(-1.0, 0.0)],
///     vec![-1.0 + 2.0 * j, -1.0 - 2.0 * j],
///     10.0,
/// )?;
///
/// // Compute the DC gain.
/// assert_equal_to_decimal!(g.dc_gain(), 2.0, 15);
/// assert_eq!(g.is_stable(), Ok(true));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Zpk {
    /// Zeros (complex zeros are in exact conjugate pairs).
    pub(crate) zeros: Vec<Complex64>,

    /// Poles (complex poles are in exact conjugate pairs).
    pub(crate) poles: Vec<Complex64>,

    /// Gain.
    pub(crate) gain: f64,

    /// Time domain.
    pub(crate) time_domain: TimeDomain,
}

impl Zpk {
    /// Constructor.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros, `(z₁, ..., zₘ)`.
    /// * `poles` - Poles, `(p₁, ..., pₙ)`.
    /// * `gain` - Gain, `k`.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function in zero-pole-gain form.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::NonFinite`] if any of the zeros, poles, or gain are not finite.
    /// * [`TransferFunctionError::UnpairedComplexRoot`] if any complex zero or pole does not have a
    ///   matching complex conjugate.
    /// * [`TransferFunctionError::InvalidSampleTime`] if `time_domain` is discrete with a sample
    ///   time that is not positive and finite.
    ///
    /// # Note
    ///
    /// Complex conjugates only need to match to within a relative tolerance of `1e-12`. They are
    /// averaged so that the stored pairs are exact conjugates.
    ///
    /// A complex root without a match is accepted as a real root if it is equal to its own conjugate
    /// to within the same tolerance. Its imaginary part is then set to zero.
    pub(crate) fn new(
        mut zeros: Vec<Complex64>,
        mut poles: Vec<Complex64>,
        gain: f64,
        time_domain: TimeDomain,
    ) -> Result<Self, TransferFunctionError> {
        // The sample time must be valid.
        time_domain.validate()?;

        // All of the values must be finite.
        if !(gain.is_finite() && zeros.iter().chain(&poles).all(|r| r.is_finite())) {
            return Err(TransferFunctionError::NonFinite);
        }

        // Make the conjugate pairs exact. The coefficients are only real if every root is paired.
        if !(pair_conjugates(&mut zeros) && pair_conjugates(&mut poles)) {
            return Err(TransferFunctionError::UnpairedComplexRoot);
        }

        // Return the result.
        Ok(Self {
            zeros,
            poles,
            gain,
            time_domain,
        })
    }

    /// Construct a transfer function from the result of an operation on valid transfer functions.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros (complex zeros must be in exact conjugate pairs).
    /// * `poles` - Poles (complex poles must be in exact conjugate pairs).
    /// * `gain` - Gain. If it was lost to underflow, this must be NaN (see [`checked_product`]).
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function in zero-pole-gain form.
    ///
    /// # Panics
    ///
    /// If `gain` is not finite.
    ///
    /// [`checked_product`]: crate::transfer_function::numerics::underflow::checked_product
    pub(super) fn from_parts(
        zeros: Vec<Complex64>,
        poles: Vec<Complex64>,
        gain: f64,
        time_domain: TimeDomain,
    ) -> Self {
        // The product of finite gains can still overflow or underflow.
        assert!(gain.is_finite(), "Transfer function has non-finite values.");

        // Return the result.
        Self {
            zeros,
            poles,
            gain,
            time_domain,
        }
    }

    /// Construct a transfer function from zeros and poles that may have been solved for.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros.
    /// * `poles` - Poles.
    /// * `gain` - Gain.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function in zero-pole-gain form.
    ///
    /// # Errors
    ///
    /// See [`Zpk::new`], except that unpaired complex roots are reported as
    /// [`TransferFunctionError::NoConvergence`], since they can only come from the solver.
    pub(crate) fn from_solved(
        zeros: Vec<Complex64>,
        poles: Vec<Complex64>,
        gain: f64,
        time_domain: TimeDomain,
    ) -> Result<Self, TransferFunctionError> {
        Self::new(zeros, poles, gain, time_domain).map_err(|e| match e {
            TransferFunctionError::UnpairedComplexRoot => TransferFunctionError::NoConvergence,
            _ => e,
        })
    }
}

/// Solve for the approximate roots of a nonzero polynomial.
///
/// Unlike [`Polynomial::roots`], this does not return an error if the roots are inaccurate. The
/// caller is expected to refine them, for which even a poor approximation can be good enough.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(x)` (must not be the zero polynomial).
///
/// # Returns
///
/// Approximate roots, in no particular order.
///
/// # Errors
///
/// * [`TransferFunctionError::NonFinite`] if the (normalized) coefficients are not finite.
/// * [`TransferFunctionError::NoConvergence`] if the eigenvalue solver does not converge.
pub(super) fn solve_roots(p: &Polynomial) -> Result<Vec<Complex64>, TransferFunctionError> {
    // Every number is a root of the zero polynomial, so the caller has to handle it separately.
    debug_assert!(!p.is_zero());

    // Solve for the roots, and convert any error.
    let (roots, _) = p
        .approximate_roots()
        .map_err(TransferFunctionError::from_roots_error)?;

    // Return the result.
    Ok(roots)
}

// -------------------------------------------------
// `TransferFunction<Zpk>` constructors and getters.
// -------------------------------------------------

impl TransferFunction<Zpk> {
    /// Construct a transfer function from its zeros, poles, and gain.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros, `(z₁, ..., zₘ)`.
    /// * `poles` - Poles, `(p₁, ..., pₙ)`.
    /// * `gain` - Gain, `k`.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function in zero-pole-gain form.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::NonFinite`] if any of the zeros, poles, or gain are not finite.
    /// * [`TransferFunctionError::UnpairedComplexRoot`] if any complex zero or pole does not have a
    ///   matching complex conjugate.
    /// * [`TransferFunctionError::InvalidSampleTime`] if `time_domain` is discrete with a sample
    ///   time that is not positive and finite.
    ///
    /// # Note
    ///
    /// Complex conjugates only need to match to within a relative tolerance of `1e-12`. They are
    /// averaged so that the stored pairs are exact conjugates.
    ///
    /// A complex root without a match is accepted as a real root if it is equal to its own conjugate
    /// to within the same tolerance. Its imaginary part is then set to zero.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Complex64, TimeDomain, TransferFunction};
    ///
    /// // G(s) = 6 / (s + 2)
    /// let pole = Complex64::new(-2.0, 0.0);
    /// let time_domain = TimeDomain::Continuous;
    /// let g = TransferFunction::from_zpk(vec![], vec![pole], 6.0, time_domain)?;
    ///
    /// // Compute the DC gain.
    /// assert_equal_to_decimal!(g.dc_gain(), 3.0, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_zpk(
        zeros: Vec<Complex64>,
        poles: Vec<Complex64>,
        gain: f64,
        time_domain: TimeDomain,
    ) -> Result<Self, TransferFunctionError> {
        Ok(Self {
            backend: Zpk::new(zeros, poles, gain, time_domain)?,
        })
    }

    /// Construct a continuous-time transfer function from its zeros, poles, and gain.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros, `(z₁, ..., zₘ)`.
    /// * `poles` - Poles, `(p₁, ..., pₙ)`.
    /// * `gain` - Gain, `k`.
    ///
    /// # Returns
    ///
    /// Continuous-time transfer function in zero-pole-gain form.
    ///
    /// # Errors
    ///
    /// See [`TransferFunction::from_zpk`].
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Complex64, TransferFunction};
    ///
    /// // G(s) = 5(s + 1) / (s + 2)
    /// let zero = Complex64::new(-1.0, 0.0);
    /// let pole = Complex64::new(-2.0, 0.0);
    /// let g = TransferFunction::from_zpk_continuous(vec![zero], vec![pole], 5.0)?;
    ///
    /// // Compute the DC gain.
    /// assert_equal_to_decimal!(g.dc_gain(), 2.5, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_zpk_continuous(
        zeros: Vec<Complex64>,
        poles: Vec<Complex64>,
        gain: f64,
    ) -> Result<Self, TransferFunctionError> {
        Self::from_zpk(zeros, poles, gain, TimeDomain::Continuous)
    }

    /// Construct a discrete-time transfer function from its zeros, poles, and gain.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros, `(z₁, ..., zₘ)`.
    /// * `poles` - Poles, `(p₁, ..., pₙ)`.
    /// * `gain` - Gain, `k`.
    /// * `sample_time` - Sample time, `T` \[s\].
    ///
    /// # Returns
    ///
    /// Discrete-time transfer function in zero-pole-gain form.
    ///
    /// # Errors
    ///
    /// See [`TransferFunction::from_zpk`].
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Complex64, TransferFunction};
    ///
    /// // G(z) = 1 / (z - 0.5) with a sample time of 0.1 s
    /// let pole = Complex64::new(0.5, 0.0);
    /// let g = TransferFunction::from_zpk_discrete(vec![], vec![pole], 1.0, 0.1)?;
    ///
    /// // Compute the DC gain.
    /// assert_equal_to_decimal!(g.dc_gain(), 2.0, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_zpk_discrete(
        zeros: Vec<Complex64>,
        poles: Vec<Complex64>,
        gain: f64,
        sample_time: f64,
    ) -> Result<Self, TransferFunctionError> {
        Self::from_zpk(zeros, poles, gain, TimeDomain::Discrete { sample_time })
    }

    /// Get a reference to the zeros.
    ///
    /// Unlike [`TransferFunction::zeros`], this cannot fail and does not copy the zeros.
    ///
    /// # Returns
    ///
    /// Zeros, including any that have a matching pole.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Complex64, TransferFunction};
    ///
    /// // G(s) = 5(s + 1) / (s + 2)
    /// let zero = Complex64::new(-1.0, 0.0);
    /// let pole = Complex64::new(-2.0, 0.0);
    /// let g = TransferFunction::from_zpk_continuous(vec![zero], vec![pole], 5.0)?;
    ///
    /// // Get the zeros.
    /// assert_eq!(g.zeros_ref(), [zero]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn zeros_ref(&self) -> &[Complex64] {
        &self.backend.zeros
    }

    /// Get a reference to the poles.
    ///
    /// Unlike [`TransferFunction::poles`], this cannot fail and does not copy the poles.
    ///
    /// # Returns
    ///
    /// Poles, including any that have a matching zero.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Complex64, TransferFunction};
    ///
    /// // G(s) = 5(s + 1) / (s + 2)
    /// let zero = Complex64::new(-1.0, 0.0);
    /// let pole = Complex64::new(-2.0, 0.0);
    /// let g = TransferFunction::from_zpk_continuous(vec![zero], vec![pole], 5.0)?;
    ///
    /// // Get the poles.
    /// assert_eq!(g.poles_ref(), [pole]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn poles_ref(&self) -> &[Complex64] {
        &self.backend.poles
    }
}

// -----------------------------------------
// `TransferFunctionBackend` implementation.
// -----------------------------------------

impl TransferFunctionBackend for Zpk {}

impl BackendCore for Zpk {
    fn from_gain(
        gain: f64,
        time_domain: TimeDomain,
        _: Token,
    ) -> Result<Self, TransferFunctionError> {
        Self::new(Vec::new(), Vec::new(), gain, time_domain)
    }

    fn time_domain(&self, _: Token) -> TimeDomain {
        self.time_domain
    }

    fn zeros(&self, _: Token) -> Result<Vec<Complex64>, RootsError> {
        Ok(self.zeros.clone())
    }

    fn poles(&self, _: Token) -> Result<Vec<Complex64>, RootsError> {
        Ok(self.poles.clone())
    }

    fn gain(&self, _: Token) -> f64 {
        self.gain
    }

    fn num(&self, _: Token) -> Polynomial {
        expand_factored(self.gain, &self.zeros)
    }

    fn den(&self, _: Token) -> Polynomial {
        expand_factored(1.0, &self.poles)
    }

    fn frequency_factors(&self, _: Token) -> FrequencyFactors {
        // Order of the bilinear transform. Using the same order for both preserves their ratio.
        let order = self.zeros.len().max(self.poles.len());

        // The gain is an additional (constant) factor of the numerator.
        let mut num = frequency_factors_from_roots(&self.zeros, order, self.time_domain);
        num.push(FrequencyFactor::from_accurate(Polynomial::constant(
            self.gain,
        )));

        // Return the result.
        FrequencyFactors {
            num,
            den: frequency_factors_from_roots(&self.poles, order, self.time_domain),
            z_form: None,
        }
    }

    fn is_proper(&self, _: Token) -> bool {
        self.gain == 0.0 || self.zeros.len() <= self.poles.len()
    }

    fn eval(&self, x: Complex64, _: Token) -> Complex64 {
        // At infinity, every factor of x - r has the same magnitude, so the limit only depends on
        // how many zeros and poles there are.
        //  --> Note: This has to be handled separately, since multiplying complex numbers with
        //      infinite parts gives NaN.
        if x.is_infinite() {
            let limit = match self.zeros.len().cmp(&self.poles.len()) {
                _ if self.gain == 0.0 => 0.0,
                Ordering::Less => 0.0,
                Ordering::Equal => self.gain,
                Ordering::Greater => f64::INFINITY,
            };
            return Complex64::new(limit, 0.0);
        }

        // Complex division by zero always gives NaN, but the value at a pole is infinite unless the
        // numerator is also zero.
        if self.poles.contains(&x) && self.gain != 0.0 && !self.zeros.contains(&x) {
            return Complex64::new(f64::INFINITY, 0.0);
        }

        // Keep track of the exponent separately, since the intermediate results can overflow or
        // underflow even if the final result does not.
        let mut value = ScaledComplex::new(Complex64::new(self.gain, 0.0));

        // Include the zeros.
        for zero in &self.zeros {
            value = value * ScaledComplex::new(x - zero);
        }

        // Include the poles.
        for pole in &self.poles {
            value = value / ScaledComplex::new(x - pole);
        }

        // Return the result.
        value.relative_to(0)
    }

    fn dc_gain(&self, _: Token) -> f64 {
        // Evaluation point, s = 0 or z = 1.
        let x = self.time_domain.dc_point();

        // Each conjugate pair contributes a real factor of (x - r)(x - r*) = |x - r|². Each of its
        // two roots contributes |x - r|, since the square can overflow or underflow.
        let factor = |root: &Complex64| {
            if root.im == 0.0 {
                x - root.re
            } else {
                (x - root).norm()
            }
        };

        // Keep track of the exponent separately for the same reason as in `eval`.
        let (mut mantissa, mut exponent) = rescale_real(self.gain);

        // Variable to store the change of the exponent.
        let mut shift: i32;

        // Include the zeros.
        for zero in &self.zeros {
            let (factor, factor_exponent) = rescale_real(factor(zero));
            (mantissa, shift) = rescale_real(mantissa * factor);
            exponent += factor_exponent + shift;
        }

        // Include the poles.
        //  --> Note: Real division by zero gives ±∞, so poles do not have to be handled separately.
        for pole in &self.poles {
            let (factor, factor_exponent) = rescale_real(factor(pole));
            (mantissa, shift) = rescale_real(mantissa / factor);
            exponent += shift - factor_exponent;
        }

        // Return the result.
        mul_exp2(mantissa, exponent)
    }

    fn substitute(
        &self,
        substitution: &Substitution,
        sample_time: f64,
        _: Token,
    ) -> Result<Self, TransferFunctionError> {
        substitute_zpk(self, substitution, sample_time)
    }

    fn to_zpk(&self, _: Token) -> Result<Zpk, TransferFunctionError> {
        Ok(self.clone())
    }

    fn from_zpk(zpk: Zpk, _: Token) -> Result<Self, TransferFunctionError> {
        Ok(zpk)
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
        // The denominator is equal to one if there are no poles.
        let den = (!self.poles.is_empty())
            .then(|| format_factored(1.0, &self.poles, variable, precision));

        // Return the result.
        (
            format_factored(self.gain, &self.zeros, variable, precision),
            den,
        )
    }

    fn scale(&self, k: f64, _: Token) -> Self {
        scale(self, k)
    }
}

// -----------------
// Helper functions.
// -----------------

/// Match complex roots with their complex conjugates, and make each pair exactly conjugate.
///
/// # Arguments
///
/// * `roots` - Roots. Their order is not changed.
///
/// # Returns
///
/// `true` if every complex root has a matching conjugate, `false` otherwise.
///
/// # Note
///
/// A real root that was computed in complex arithmetic often has a tiny imaginary part. For example,
/// `e^(jπ)` is `-1 + 1.2e-16j` in floating-point arithmetic. Such a root is its own conjugate to
/// within the tolerance, so if it does not match any other root, its imaginary part is set to zero.
fn pair_conjugates(roots: &mut [Complex64]) -> bool {
    // Flags for the roots that have already been matched.
    let mut is_paired = vec![false; roots.len()];

    // Variable to store the root that is being matched.
    let mut root: Complex64;

    // Match each root with one of the roots after it.
    for i in 0..roots.len() {
        // Real roots do not need a conjugate.
        root = roots[i];
        if is_paired[i] || root.im == 0.0 {
            continue;
        }

        // Conjugate of the root. Its magnitude is factored out if it is extreme, since the norms
        // below could otherwise overflow, in which case any candidate would be close enough.
        let (conjugate, exponent) = rescale(root.conj());
        let distance = |other: Complex64| (mul_exp2_complex(other, -exponent) - conjugate).norm();

        // Find the closest match for the conjugate.
        //  --> Note: Only consider roots on the other side of the real axis. If the imaginary part
        //      is tiny, a real root (or another root on the same side) can be closer to the
        //      conjugate than its actual match is, since the match is allowed to be inexact.
        let is_candidate = |other: Complex64| {
            other.im != 0.0 && other.im.is_sign_positive() != root.im.is_sign_positive()
        };
        let closest = (i + 1..roots.len())
            .filter(|&j| !is_paired[j] && is_candidate(roots[j]))
            .map(|j| (j, distance(roots[j])))
            .min_by(|a, b| a.1.total_cmp(&b.1));

        // The match must be close enough.
        let Some((j, _)) = closest.filter(|(_, d)| *d <= CONJUGATE_RTOL * conjugate.norm()) else {
            // Without a match, the root can only be real. The distance to its own conjugate is
            // 2|Im(r)|, which has to be within the same tolerance.
            //  --> Note: This is only checked after looking for a match, so that a complex pair
            //      that is extremely close to the real axis is kept as is. |r| ≈ |Re(r)| here.
            if root.im.abs() <= 0.5 * CONJUGATE_RTOL * root.re.abs() {
                roots[i].im = 0.0;
                continue;
            }
            return false;
        };

        // Replace both with their average (halving first to avoid overflow).
        roots[i] = root * 0.5 + roots[j].conj() * 0.5;
        roots[j] = roots[i].conj();

        // Do not match either of them again.
        is_paired[i] = true;
        is_paired[j] = true;
    }

    // Every complex root has been matched.
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;
    use numtest::*;
    use std::f64::consts::PI;

    /// Construct a continuous-time transfer function.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros.
    /// * `poles` - Poles.
    /// * `gain` - Gain.
    ///
    /// # Returns
    ///
    /// Transfer function.
    ///
    /// # Panics
    ///
    /// If the transfer function is not valid.
    fn zpk(zeros: &[Complex64], poles: &[Complex64], gain: f64) -> TransferFunction<Zpk> {
        TransferFunction::from_zpk_continuous(zeros.to_vec(), poles.to_vec(), gain).unwrap()
    }

    /// Construct a discrete-time transfer function with a sample time of 0.1 s.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros.
    /// * `poles` - Poles.
    /// * `gain` - Gain.
    ///
    /// # Returns
    ///
    /// Transfer function.
    ///
    /// # Panics
    ///
    /// If the transfer function is not valid.
    fn dzpk(zeros: &[Complex64], poles: &[Complex64], gain: f64) -> TransferFunction<Zpk> {
        TransferFunction::from_zpk_discrete(zeros.to_vec(), poles.to_vec(), gain, 0.1).unwrap()
    }

    #[test]
    fn test_new() {
        let zeros = [c(-3.0, 0.0)];
        let poles = [c(-1.0, 2.0), c(-5.0, 0.0), c(-1.0, -2.0)];
        let g = zpk(&zeros, &poles, 4.0);
        assert_eq!(g.zeros_ref(), zeros);
        assert_eq!(g.poles_ref(), poles);
        assert_equal_to_decimal!(g.gain(), 4.0, 15);
        assert_eq!(g.time_domain(), TimeDomain::Continuous);
    }

    /// Conjugates that only differ by floating-point error should be made exact.
    #[test]
    fn test_new_inexact_conjugates() {
        let angle = 0.75 * PI;
        let poles = [Complex64::cis(angle), Complex64::cis(2.0 * PI - angle)];
        assert_ne!(poles[0], poles[1].conj());
        let g = zpk(&[], &poles, 1.0);
        assert_eq!(g.poles_ref()[0], g.poles_ref()[1].conj());
        assert!((g.poles_ref()[0] - poles[0]).norm() < 1e-15);
    }

    /// The norm of a root can overflow even if the root itself is finite. Any two such roots used to
    /// be accepted as a conjugate pair.
    #[test]
    fn test_new_huge_conjugates() {
        let p = c(1.5e308, 1.5e308);
        assert_eq!(
            TransferFunction::from_zpk_continuous(vec![], vec![p, c(-1.0, -1.5e308)], 1.0),
            Err(TransferFunctionError::UnpairedComplexRoot)
        );

        // Actual conjugates are still accepted.
        assert_eq!(zpk(&[], &[p, p.conj()], 1.0).poles_ref(), [p, p.conj()]);
    }

    #[test]
    fn test_new_repeated_conjugates() {
        let (p, q) = (c(-1.0, 2.0), c(-1.0, -2.0));
        assert_eq!(zpk(&[], &[p, p, q, q], 1.0).poles_ref(), [p, p, q, q]);
    }

    /// A root that is not a valid match must not hide the actual conjugate, even if it is closer.
    #[test]
    fn test_new_conjugates_close_to_other_roots() {
        // The real pole at -1 is closer to the conjugate of the first pole than the last pole is.
        let (p, q) = (c(-1.0, 1e-14), c(-1.0 + 1e-13, -1e-14));
        let g = zpk(&[], &[p, c(-1.0, 0.0), q], 1.0);
        let poles = g.poles_ref();
        assert_eq!(poles[0], poles[2].conj());
        assert_eq!(poles[1], c(-1.0, 0.0));
        assert!((poles[0] - p).norm() < 1e-13);
        assert!(poles[0].im > 0.0);

        // The same is true for a repeated pole on the same side of the real axis, which would
        // otherwise be merged with the first one into two real poles.
        let g = zpk(&[], &[p, p, q, q], 1.0);
        let poles = g.poles_ref();
        assert_eq!((poles[0], poles[1]), (poles[2].conj(), poles[3].conj()));
        assert!(poles[0].im > 0.0 && poles[1].im > 0.0);

        // Two poles on the same side are not a conjugate pair, no matter how close they are. They
        // are real to within the tolerance here, but not if they are further from the real axis.
        assert_eq!(zpk(&[], &[p, p], 1.0).poles_ref(), [c(-1.0, 0.0); 2]);
        let p = c(-1.0, 1e-11);
        assert_eq!(
            TransferFunction::from_zpk_continuous(vec![], vec![p, p], 1.0),
            Err(TransferFunctionError::UnpairedComplexRoot)
        );
    }

    /// A real root that was computed in complex arithmetic can have a tiny imaginary part, which used
    /// to be an error.
    #[test]
    fn test_new_real_roots_with_rounding_errors() {
        // The signs of the imaginary parts do not matter.
        let roots = [c(-1.0, 1e-17), c(2.0, -1e-17), c(-1e200, 1e187)];
        let expected = [c(-1.0, 0.0), c(2.0, 0.0), c(-1e200, 0.0)];
        assert_eq!(zpk(&[], &roots, 1.0).poles_ref(), expected);
        assert_eq!(zpk(&roots, &[], 1.0).zeros_ref(), expected);

        // Poles of a third-order Butterworth filter, the second of which is e^(jπ).
        let poles = [2.0, 3.0, 4.0].map(|k| Complex64::from_polar(1.0, k * PI / 3.0));
        assert_ne!(poles[1].im, 0.0);
        let g = zpk(&[], &poles, 1.0);
        assert_eq!(g.poles_ref()[1].im, 0.0);
        assert_eq!(g.poles_ref()[0], g.poles_ref()[2].conj());
        assert_equal_to_decimal!(g.magnitude(1.0), 0.5_f64.sqrt(), 14);

        // The imaginary part is compared to the magnitude of the root, so roots close to the origin
        // are not real just because they are small.
        for root in [c(0.0, 1e-17), c(-1e-17, 1e-17), c(-1.0, 1e-12)] {
            assert_eq!(
                TransferFunction::from_zpk_continuous(vec![], vec![root], 1.0),
                Err(TransferFunctionError::UnpairedComplexRoot)
            );
        }
    }

    #[test]
    fn test_new_errors() {
        for roots in [
            vec![c(-1.0, 2.0)],
            vec![c(-1.0, 2.0), c(-1.0, 2.0)],
            vec![c(-1.0, 2.0), c(-1.0, -2.1)],
            vec![c(-1.0, 2.0), c(-1.0, -2.0), c(-1.0, 2.0)],
            vec![c(-1.0, 1e-11), c(-1.0, 0.0)],
        ] {
            for (zeros, poles) in [(roots.clone(), vec![]), (vec![], roots)] {
                assert_eq!(
                    TransferFunction::from_zpk_continuous(zeros, poles, 1.0),
                    Err(TransferFunctionError::UnpairedComplexRoot)
                );
            }
        }
        for (root, gain) in [
            (c(f64::NAN, 0.0), 1.0),
            (c(0.0, f64::INFINITY), 1.0),
            (c(0.0, 0.0), f64::NAN),
        ] {
            assert_eq!(
                TransferFunction::from_zpk_continuous(vec![], vec![root], gain),
                Err(TransferFunctionError::NonFinite)
            );
        }
        assert_eq!(
            TransferFunction::from_zpk_discrete(vec![], vec![], 1.0, 0.0),
            Err(TransferFunctionError::InvalidSampleTime)
        );
    }

    #[test]
    fn test_from_gain() {
        let g = TransferFunction::<Zpk>::from_gain(4.0, TimeDomain::Continuous).unwrap();
        assert_eq!(g, zpk(&[], &[], 4.0));
        assert_eq!(
            TransferFunction::<Zpk>::from_gain(f64::NAN, TimeDomain::Continuous),
            Err(TransferFunctionError::NonFinite)
        );
    }

    #[test]
    fn test_feedback() {
        // G(s) = 2(s + 3) / (s + 1) and H(s) = 3 / (s + 4)
        let g = zpk(&[c(-3.0, 0.0)], &[c(-1.0, 0.0)], 2.0);
        let h = zpk(&[], &[c(-4.0, 0.0)], 3.0);
        let closed_loop = g.feedback(&h).unwrap();

        // The zeros should be known exactly.
        assert_eq!(closed_loop.zeros_ref(), [c(-3.0, 0.0), c(-4.0, 0.0)]);
        assert_equal_to_decimal!(closed_loop.gain(), 2.0, 15);

        // The result should equal G / (1 + GH) at any point.
        let s = c(0.3, 1.7);
        let expected = g.eval(s) / (1.0 + g.eval(s) * h.eval(s));
        assert!((closed_loop.eval(s) - expected).norm() < 1e-14);
    }

    /// The closed-loop poles must stay accurate even if they are many orders of magnitude apart.
    #[test]
    fn test_feedback_many_decades() {
        // The feedback is too weak to noticeably move the open-loop poles.
        let poles: Vec<Complex64> = (-3..=8).map(|k| c(-(10.0_f64.powi(k)), 0.0)).collect();
        let g = zpk(&[], &poles, 1.0);
        let closed_loop = g.feedback(&zpk(&[], &[], 1e-3)).unwrap();
        assert_eq!(closed_loop.is_stable(), Ok(true));
        assert_equal_to_rtol!(closed_loop.dc_gain(), 1e-30, 1e-11);

        // The same applies to poles that are solved for after converting to a ratio of polynomials.
        assert_eq!(g.to_rational().unwrap().is_stable(), Ok(true));
    }

    /// The gain must account for a closed-loop denominator that is not monic.
    #[test]
    fn test_feedback_static_gain() {
        let g = zpk(&[], &[], 4.0);
        assert_eq!(g.feedback(&zpk(&[], &[], 1.0)), Ok(zpk(&[], &[], 0.8)));
    }

    /// The closed-loop poles are known exactly if either gain is zero, so they must not be moved by
    /// solving for them.
    #[test]
    fn test_feedback_zero_gain() {
        let poles = [c(0.9, 0.0); 16];
        let g = dzpk(&[c(0.2, 0.0)], &poles, 3.0);

        // Zero gain in the feedback path.
        let closed_loop = g.feedback(&dzpk(&[], &[], 0.0)).unwrap();
        assert_eq!(closed_loop, g);
        assert_eq!(closed_loop.is_stable(), Ok(true));

        // Zero gain in the feedback path, with a pole.
        let h = dzpk(&[], &[c(0.5, 0.0)], 0.0);
        let expected_poles = [&poles[..], &[c(0.5, 0.0)]].concat();
        assert_eq!(
            g.feedback(&h),
            Ok(dzpk(&[c(0.2, 0.0), c(0.5, 0.0)], &expected_poles, 3.0))
        );

        // Zero gain in the forward path.
        let g = dzpk(&[], &poles, 0.0);
        assert_eq!(g.feedback(&dzpk(&[], &[], 1.0)), Ok(g));
    }

    #[test]
    fn test_feedback_errors() {
        let g = zpk(&[], &[], 1.0);
        assert_eq!(
            g.feedback(&-&g),
            Err(TransferFunctionError::ZeroDenominator)
        );
        let g = zpk(&[], &[c(1e200, 0.0); 2], 1.0);
        assert_eq!(g.feedback(&g), Err(TransferFunctionError::NonFinite));
    }

    #[test]
    #[should_panic(expected = "Transfer functions have different time domains: \
                               Continuous and Discrete { sample_time: 0.1 }.")]
    fn test_feedback_mismatched_time_domains() {
        let _ = zpk(&[], &[], 1.0).feedback(&dzpk(&[], &[], 1.0));
    }

    #[test]
    fn test_is_proper() {
        let r = c(-1.0, 0.0);
        assert!(zpk(&[], &[r], 1.0).is_proper());
        assert!(zpk(&[r], &[r], 1.0).is_proper());
        assert!(!zpk(&[r], &[], 1.0).is_proper());
        assert!(zpk(&[r], &[], 0.0).is_proper());
    }

    #[test]
    fn test_is_stable() {
        assert_eq!(zpk(&[], &[], 1.0).is_stable(), Ok(true));
        assert_eq!(
            zpk(&[], &[c(-1.0, 2.0), c(-1.0, -2.0)], 1.0).is_stable(),
            Ok(true)
        );
        assert_eq!(zpk(&[], &[c(0.0, 0.0)], 1.0).is_stable(), Ok(false));
        assert_eq!(dzpk(&[], &[c(0.5, 0.0)], 1.0).is_stable(), Ok(true));
        assert_eq!(dzpk(&[], &[c(-1.0, 0.0)], 1.0).is_stable(), Ok(false));

        // An unstable pole must not be hidden by a matching zero.
        assert_eq!(
            zpk(&[c(1.0, 0.0)], &[c(1.0, 0.0)], 1.0).is_stable(),
            Ok(false)
        );
    }

    #[test]
    fn test_eval() {
        // G(s) = 2(s + 3) / (s² + 2s + 5) at s = j is (6 + 2j) / (4 + 2j) = 1.4 - 0.2j
        let g = zpk(&[c(-3.0, 0.0)], &[c(-1.0, 2.0), c(-1.0, -2.0)], 2.0);
        let expected = c(1.4, -0.2);
        assert!((g.eval(c(0.0, 1.0)) - expected).norm() < 1e-15);
        assert!((g.frequency_response(1.0) - expected).norm() < 1e-15);
        assert!(!g.eval(c(-1.0, 2.0)).is_finite());
    }

    /// The squared distance to the pole underflows or overflows here, but the result does not.
    #[test]
    fn test_eval_extreme_distance_to_pole() {
        let integrator = zpk(&[], &[c(0.0, 0.0)], 1.0);
        for omega in [1e-200, 1e200] {
            assert_equal_to_rtol!(integrator.magnitude(omega), 1.0 / omega, 1e-15);
        }
    }

    /// Multiplying by an infinite factor used to give NaN if there were any zeros.
    #[test]
    fn test_eval_at_infinity() {
        let (zero, pole) = (c(-1.0, 0.0), c(-2.0, 0.0));
        for (zeros, poles, gain, expected) in [
            // The limit is the gain if there are as many zeros as poles.
            (vec![zero], vec![pole], -3.0, -3.0),
            (vec![], vec![], -3.0, -3.0),
            // Otherwise, it is zero or infinite.
            (vec![zero], vec![pole; 2], -3.0, 0.0),
            (vec![zero; 2], vec![pole], -3.0, f64::INFINITY),
            // A gain of zero is zero everywhere, regardless of the number of zeros.
            (vec![zero; 2], vec![pole], 0.0, 0.0),
        ] {
            let g = zpk(&zeros, &poles, gain);
            assert_eq!(g.frequency_response(f64::INFINITY), c(expected, 0.0));
            assert_eq!(g.eval(c(f64::NEG_INFINITY, 0.0)), c(expected, 0.0));
            assert_eq!(g.magnitude(f64::INFINITY), expected.abs());
        }

        // The other representation has the same limit.
        let g = zpk(&[zero], &[pole], 3.0);
        let rational = g.to_rational().unwrap();
        assert_eq!(rational.frequency_response(f64::INFINITY), c(3.0, 0.0));
        assert_eq!(g.phase_rad(f64::INFINITY), 0.0);
    }

    #[test]
    fn test_frequency_response_discrete() {
        // A one-sample delay has unity gain and a phase of -ωT.
        let response = dzpk(&[], &[c(0.0, 0.0)], 1.0).frequency_response(5.0);
        assert_equal_to_decimal!(response.norm(), 1.0, 15);
        assert_equal_to_decimal!(response.arg(), -0.5, 15);
    }

    #[test]
    fn test_dc_gain() {
        let origin = c(0.0, 0.0);
        let g = zpk(&[c(-3.0, 0.0)], &[c(-1.0, 2.0), c(-1.0, -2.0)], 2.0);
        assert_equal_to_decimal!(g.dc_gain(), 1.2, 15);
        assert_equal_to_decimal!(dzpk(&[], &[c(0.5, 0.0)], 1.0).dc_gain(), 2.0, 15);
        assert!(zpk(&[], &[origin], 1.0).dc_gain().is_infinite());
        assert!(zpk(&[origin], &[origin], 1.0).dc_gain().is_nan());
    }

    /// The squared magnitude of each root overflows or underflows here, but the result does not.
    #[test]
    fn test_dc_gain_extreme_complex_roots() {
        let large = [c(-1e160, 1e160), c(-1e160, -1e160)];
        assert_equal_to_rtol!(zpk(&large, &large, 1.0).dc_gain(), 1.0, 1e-15);

        let small = [c(-1e-170, 1e-170), c(-1e-170, -1e-170)];
        assert_equal_to_rtol!(zpk(&[], &small, 1e-300).dc_gain(), 5e39, 1e-14);
    }

    /// The product of all the poles overflows here, but the result does not.
    #[test]
    fn test_large_roots_do_not_overflow() {
        let g = zpk(&[c(-2e10, 0.0); 40], &[c(-1e10, 0.0); 40], 1.0);
        let expected = 2.0_f64.powi(40);
        assert_equal_to_rtol!(g.dc_gain(), expected, 1e-14);
        assert_equal_to_rtol!(g.frequency_response(0.0).re, expected, 1e-14);
    }

    /// The order of the poles must not matter, even if their partial products overflow.
    #[test]
    fn test_pole_order_does_not_overflow() {
        let slow = [c(-1e-4, 0.0); 80];
        let fast = [c(-1e4, 0.0); 80];
        for poles in [[slow, fast].concat(), [fast, slow].concat()] {
            // Poles, and zeros in the reciprocal of the transfer function.
            for g in [zpk(&[], &poles, 1.0), zpk(&poles, &[], 1.0)] {
                assert_equal_to_rtol!(g.dc_gain(), 1.0, 1e-13);
                let response = g.frequency_response(0.0);
                assert_equal_to_rtol!(response.re, 1.0, 1e-13);
                assert_eq!(response.im, 0.0);
            }
        }
    }
}
