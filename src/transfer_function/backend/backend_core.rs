use crate::transfer_function::backend::token::Token;
use crate::transfer_function::c2d::substitution::Substitution;
use crate::transfer_function::frequency_response::frequency_factors::FrequencyFactors;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::zpk::Zpk;
use num_complex::Complex64;

/// Operations that depend on the representation of a transfer function.
///
/// # Purpose
///
/// This is the interface between [`TransferFunction`](crate::TransferFunction) and its
/// representations:
///
/// * [`TransferFunction`](crate::TransferFunction) implements everything that is the same for every
///   representation, and calls these methods for everything that isn't. Each representation
///   ([`Rational`](crate::Rational) and [`Zpk`](crate::Zpk)) only has to implement this trait.
/// * It seals [`TransferFunctionBackend`](crate::TransferFunctionBackend), of which it is a
///   supertrait. Other crates cannot implement that trait, since they would have to implement this
///   one too, but cannot name it (it is in a private module and is not re-exported).
///
/// # Visibility
///
/// Being in a private module does **not** hide the methods of this trait. The methods of a
/// supertrait are in scope wherever there is a `B: TransferFunctionBackend` bound, even if the
/// supertrait itself cannot be named. They are kept out of the public API separately, so every
/// method must have both of the following:
///
/// * An argument of type [`Token`], which other crates cannot construct. This is what prevents them
///   from calling the method.
/// * `#[doc(hidden)]`, which keeps the method out of the documentation and editor completions. This
///   does not prevent any calls by itself.
///
/// For example, this does not compile without the token:
///
/// ```compile_fail,E0061
/// use dynsys::TransferFunctionBackend;
///
/// fn add<B: TransferFunctionBackend>(g: &B, h: &B) -> B {
///     g.parallel(h)
/// }
/// ```
///
/// # Contract
///
/// The methods that share a name with a method of [`TransferFunction`](crate::TransferFunction)
/// have the same behavior. See that method for notes and examples.
///
/// The methods that combine two transfer functions require both to have the same time domain. They
/// do not check this themselves, so the caller has to.
#[doc(hidden)]
pub trait BackendCore: Sized {
    /// Construct a static gain.
    ///
    /// # Arguments
    ///
    /// * `gain` - Gain, `K`.
    /// * `time_domain` - Time domain.
    ///
    /// # Returns
    ///
    /// Transfer function that is equal to `K` everywhere.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::NonFinite`] if `gain` is not finite.
    /// * [`TransferFunctionError::InvalidSampleTime`] if `time_domain` is discrete with a sample
    ///   time that is not positive and finite.
    #[doc(hidden)]
    fn from_gain(
        gain: f64,
        time_domain: TimeDomain,
        _: Token,
    ) -> Result<Self, TransferFunctionError>;

    /// Get the time domain.
    ///
    /// # Returns
    ///
    /// Time domain.
    #[doc(hidden)]
    fn time_domain(&self, _: Token) -> TimeDomain;

    /// Get the zeros.
    ///
    /// # Returns
    ///
    /// Zeros, in no particular order. This includes any zeros that have a matching pole.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the zeros have to be solved for, but cannot be. This never happens for
    ///   [`Zpk`](crate::Zpk). For [`Rational`](crate::Rational), this includes
    ///   [`RootsError::ZeroPolynomial`] if the transfer function is zero everywhere.
    #[doc(hidden)]
    fn zeros(&self, _: Token) -> Result<Vec<Complex64>, RootsError>;

    /// Get the poles.
    ///
    /// # Returns
    ///
    /// Poles, in no particular order. This includes any poles that have a matching zero.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the poles have to be solved for, but cannot be. This never happens for
    ///   [`Zpk`](crate::Zpk).
    #[doc(hidden)]
    fn poles(&self, _: Token) -> Result<Vec<Complex64>, RootsError>;

    /// Get the gain of the zero-pole-gain form.
    ///
    /// # Returns
    ///
    /// Gain, `k`. This is the leading coefficient of the numerator when the denominator is monic,
    /// or zero if the transfer function is zero everywhere.
    #[doc(hidden)]
    fn gain(&self, _: Token) -> f64;

    /// Get the numerator polynomial.
    ///
    /// # Returns
    ///
    /// Numerator, scaled such that the denominator is monic.
    #[doc(hidden)]
    fn num(&self, _: Token) -> Polynomial;

    /// Get the denominator polynomial.
    ///
    /// # Returns
    ///
    /// Monic denominator.
    #[doc(hidden)]
    fn den(&self, _: Token) -> Polynomial;

    /// Get the factors of the frequency response.
    ///
    /// # Returns
    ///
    /// Factors of the numerator and denominator, as polynomials in a variable that is on the
    /// imaginary axis at every frequency.
    #[doc(hidden)]
    fn frequency_factors(&self, _: Token) -> FrequencyFactors;

    /// Check whether the transfer function is proper.
    ///
    /// # Returns
    ///
    /// `true` if there are at least as many poles as zeros or if the transfer function is zero
    /// everywhere, `false` otherwise.
    #[doc(hidden)]
    fn is_proper(&self, _: Token) -> bool;

    /// Evaluate the transfer function at a complex number.
    ///
    /// # Arguments
    ///
    /// * `x` - Evaluation point, `s ∈ ℂ` (continuous time) or `z ∈ ℂ` (discrete time).
    ///
    /// # Returns
    ///
    /// Value of the transfer function. If `x` is exactly a pole, this is `∞ + 0j`, or `NaN + NaN·j`
    /// if `x` is also a zero or the transfer function is zero everywhere.
    #[doc(hidden)]
    fn eval(&self, x: Complex64, _: Token) -> Complex64;

    /// Compute the DC gain.
    ///
    /// # Returns
    ///
    /// DC gain, `G(s = 0)` (continuous time) or `G(z = 1)` (discrete time). This is infinite (with
    /// an arbitrary sign) if there is a pole at that point, or NaN if there is both a pole and a
    /// zero at that point.
    #[doc(hidden)]
    fn dc_gain(&self, _: Token) -> f64;

    /// Convert from continuous to discrete time by replacing `s`.
    ///
    /// The transfer function must be in continuous time. This is not checked, so the caller has to.
    ///
    /// # Arguments
    ///
    /// * `substitution` - Substitution for `s`.
    /// * `sample_time` - Sample time, `T` \[s\].
    ///
    /// # Returns
    ///
    /// Discrete-time transfer function, `G(z)`.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::InvalidSampleTime`] if the sample time is not positive and
    ///   finite.
    /// * [`TransferFunctionError::NonFinite`] if the resulting transfer function, or an
    ///   intermediate result needed to compute it, overflows or is lost to underflow.
    #[doc(hidden)]
    fn substitute(
        &self,
        substitution: &Substitution,
        sample_time: f64,
        _: Token,
    ) -> Result<Self, TransferFunctionError>;

    /// Convert to zero-pole-gain form.
    ///
    /// # Returns
    ///
    /// Equivalent transfer function in zero-pole-gain form.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::NonFinite`] if the zeros or poles have to be solved for, but they,
    ///   or an intermediate result, overflow or are lost to underflow.
    /// * [`TransferFunctionError::NoConvergence`] if the zeros or poles have to be solved for, but
    ///   the solver does not converge.
    #[doc(hidden)]
    fn to_zpk(&self, _: Token) -> Result<Zpk, TransferFunctionError>;

    /// Convert from zero-pole-gain form.
    ///
    /// # Arguments
    ///
    /// * `zpk` - Transfer function in zero-pole-gain form.
    ///
    /// # Returns
    ///
    /// Equivalent transfer function with this representation.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::NonFinite`] if the polynomials have to be expanded, but their
    ///   coefficients overflow or are lost to underflow.
    #[doc(hidden)]
    fn from_zpk(zpk: Zpk, _: Token) -> Result<Self, TransferFunctionError>;

    /// Connect another transfer function in a negative feedback loop around this one.
    ///
    /// # Arguments
    ///
    /// * `h` - Transfer function in the feedback path, `H`. Use a gain of 1 for unity
    ///   feedback, or negate `h` for positive feedback.
    ///
    /// # Returns
    ///
    /// Closed-loop transfer function,
    ///
    /// ```text
    /// G / (1 + GH) = (N_G D_H) / (D_G D_H + N_G N_H)
    /// ```
    ///
    /// Its zeros are the zeros of `G` and the poles of `H`.
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::ZeroDenominator`] if `1 + GH = 0` everywhere.
    /// * [`TransferFunctionError::NonFinite`] if the resulting transfer function, or a polynomial
    ///   needed to compute it, has non-finite values.
    /// * [`TransferFunctionError::NoConvergence`] if the closed-loop poles have to be solved for,
    ///   but the solver does not converge. This never happens for
    ///   [`Rational`](crate::Rational).
    #[doc(hidden)]
    fn feedback(&self, h: &Self, _: Token) -> Result<Self, TransferFunctionError>;

    /// Connect another transfer function in parallel with this one.
    ///
    /// # Arguments
    ///
    /// * `h` - Other transfer function, `H`.
    ///
    /// # Returns
    ///
    /// Sum of the transfer functions, `G + H`.
    ///
    /// # Panics
    ///
    /// If the sum cannot be computed or has non-finite values.
    #[doc(hidden)]
    fn parallel(&self, h: &Self, _: Token) -> Self;

    /// Connect another transfer function in series with this one.
    ///
    /// # Arguments
    ///
    /// * `h` - Other transfer function, `H`.
    ///
    /// # Returns
    ///
    /// Product of the transfer functions, `GH`.
    ///
    /// # Panics
    ///
    /// If the product has non-finite values.
    #[doc(hidden)]
    fn series(&self, h: &Self, _: Token) -> Self;

    /// Format the numerator and denominator.
    ///
    /// # Arguments
    ///
    /// * `variable` - Name of the variable.
    /// * `precision` - Number of decimals of each number. Defaults to as many as are needed to
    ///   represent them exactly.
    ///
    /// # Returns
    ///
    /// * `num` - Formatted numerator.
    /// * `den` - Formatted denominator, or [`None`] if it is equal to one.
    #[doc(hidden)]
    fn format_fraction(
        &self,
        variable: &str,
        precision: Option<usize>,
        _: Token,
    ) -> (String, Option<String>);

    /// Multiply by a scalar.
    ///
    /// # Arguments
    ///
    /// * `k` - Scalar, `k`.
    ///
    /// # Returns
    ///
    /// Scaled transfer function, `kG`.
    ///
    /// # Panics
    ///
    /// If `k` is not finite or the result has non-finite values.
    #[doc(hidden)]
    fn scale(&self, k: f64, _: Token) -> Self;
}
