use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::c2d::c2d::c2d;
use crate::transfer_function::c2d::discretization_method::DiscretizationMethod;
use crate::transfer_function::frequency_response::margins;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use num_complex::Complex64;

/// Single-input, single-output (SISO) transfer function.
///
/// The type parameter selects the internal representation at compile time:
///
/// * [`Rational`](crate::Rational) - Ratio of two polynomials. Constructed using
///   [`TransferFunction::from_num_den`], [`TransferFunction::from_num_den_continuous`], or
///   [`TransferFunction::from_num_den_discrete`].
/// * [`Zpk`](crate::Zpk) - Zeros, poles, and gain. Constructed using
///   [`TransferFunction::from_zpk`], [`TransferFunction::from_zpk_continuous`], or
///   [`TransferFunction::from_zpk_discrete`].
///
/// The representation is inferred when using these constructors. [`TransferFunction::from_gain`]
/// supports both, so the representation may have to be specified explicitly. Use
/// [`TransferFunction::to_zpk`] and [`TransferFunction::to_rational`] to convert between the two.
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Supported Operations
///
/// The following operators are supported:
///
/// * `-g`
/// * `g + h` (parallel connection), `g - h`, and `g * h` (series connection) for transfer functions
///   `g` and `h` with the same representation
/// * `g * k` and `k * g` for a scalar `k`
///
/// All of these accept transfer functions either by value or by reference. The operations between
/// two transfer functions panic if they have different time domains (including different sample
/// times).
///
/// All of the operators also panic if the result has non-finite values, either because of overflow
/// or because a scalar is not finite. The same applies if an underflow would make the result
/// completely wrong, i.e. if the gain ([`Zpk`](crate::Zpk)) or the lowest nonzero coefficient of the
/// numerator or denominator ([`Rational`](crate::Rational)) is lost. See [`Zpk`](crate::Zpk) for an additional case where `g + h`
/// and `g - h` panic.
///
/// See [`TransferFunction::feedback`] for feedback connections, and [`TransferFunction::c2d`] for
/// converting from continuous to discrete time.
///
/// Transfer functions can also be printed as a fraction using `{}`, or `{:.3}` to round each number
/// to three decimals.
///
/// # Example
///
/// ```
/// use numtest::*;
///
/// use dynsys::{Polynomial, TransferFunction};
///
/// // Plant, G(s) = 1 / (s² + s)
/// let plant = TransferFunction::from_num_den_continuous(
///     Polynomial::one(),
///     Polynomial::from_descending(&[1.0, 1.0, 0.0]),
/// )?;
///
/// // Closed loop using a proportional gain of 4, 4 / (s² + s + 4)
/// let sensor = TransferFunction::from_gain(1.0, plant.time_domain())?;
/// let closed_loop = (4.0 * &plant).feedback(&sensor)?;
///
/// // Check the closed loop.
/// assert_eq!(closed_loop.num_ref(), &Polynomial::constant(4.0));
/// assert_eq!(closed_loop.den_ref(), &Polynomial::from_descending(&[1.0, 1.0, 4.0]));
/// assert_equal_to_decimal!(closed_loop.dc_gain(), 1.0, 15);
/// assert!(closed_loop.is_stable()?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TransferFunction<B: TransferFunctionBackend> {
    /// Internal representation.
    pub(super) backend: B,
}

impl<B> TransferFunction<B>
where
    B: TransferFunctionBackend,
{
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
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Rational, TimeDomain, TransferFunction};
    ///
    /// let g = TransferFunction::<Rational>::from_gain(3.0, TimeDomain::Continuous)?;
    ///
    /// // Compute the DC gain.
    /// assert_equal_to_decimal!(g.dc_gain(), 3.0, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_gain(gain: f64, time_domain: TimeDomain) -> Result<Self, TransferFunctionError> {
        Ok(Self {
            backend: B::from_gain(gain, time_domain, Token)?,
        })
    }

    /// Get the time domain.
    ///
    /// # Returns
    ///
    /// Time domain.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Rational, TimeDomain, TransferFunction};
    ///
    /// // Static gain in continuous time.
    /// let g = TransferFunction::<Rational>::from_gain(3.0, TimeDomain::Continuous)?;
    ///
    /// // Get the time domain.
    /// assert_eq!(g.time_domain(), TimeDomain::Continuous);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn time_domain(&self) -> TimeDomain {
        self.backend.time_domain(Token)
    }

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
    /// assert_eq!(g.zeros(), Ok(vec![zero]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn zeros(&self) -> Result<Vec<Complex64>, RootsError> {
        self.backend.zeros(Token)
    }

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
    /// assert_eq!(g.poles(), Ok(vec![pole]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn poles(&self) -> Result<Vec<Complex64>, RootsError> {
        self.backend.poles(Token)
    }

    /// Get the gain of the zero-pole-gain form.
    ///
    /// # Returns
    ///
    /// Gain, `k`. This is the leading coefficient of the numerator when the denominator is monic,
    /// or zero if the transfer function is zero everywhere. This is generally neither the DC gain
    /// (see [`TransferFunction::dc_gain`]) nor the magnitude at a given frequency
    /// (see [`TransferFunction::magnitude`]).
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = (6s + 3) / (2s + 8) = 3(s + 0.5) / (s + 4)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::from_descending(&[6.0, 3.0]),
    ///     Polynomial::from_descending(&[2.0, 8.0]),
    /// )?;
    ///
    /// // Get the gain of the zero-pole-gain form.
    /// assert_equal_to_decimal!(g.gain(), 3.0, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn gain(&self) -> f64 {
        self.backend.gain(Token)
    }

    /// Get the numerator polynomial.
    ///
    /// # Returns
    ///
    /// Numerator, scaled such that the denominator is monic.
    ///
    /// # Note
    ///
    /// [`Zpk`](crate::Zpk) expands the polynomial on every call.
    /// This can lose a significant amount of accuracy for high-order systems, and gives non-finite
    /// coefficients if they overflow. The lowest nonzero coefficient is NaN if it underflows, since
    /// zeros or poles would otherwise move to the origin.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Complex64, Polynomial, TransferFunction};
    ///
    /// // G(s) = 5(s + 1) / (s + 2)
    /// let g = TransferFunction::from_zpk_continuous(
    ///     vec![Complex64::new(-1.0, 0.0)],
    ///     vec![Complex64::new(-2.0, 0.0)],
    ///     5.0,
    /// )?;
    ///
    /// // Get the numerator and denominator.
    /// assert_eq!(g.num(), Polynomial::from_descending(&[5.0, 5.0]));
    /// assert_eq!(g.den(), Polynomial::from_descending(&[1.0, 2.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn num(&self) -> Polynomial {
        self.backend.num(Token)
    }

    /// Get the denominator polynomial.
    ///
    /// # Returns
    ///
    /// Monic denominator.
    ///
    /// # Note
    ///
    /// See [`TransferFunction::num`].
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
    /// assert_eq!(g.den(), Polynomial::from_descending(&[1.0, 2.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn den(&self) -> Polynomial {
        self.backend.den(Token)
    }

    /// Check whether the transfer function is proper.
    ///
    /// # Returns
    ///
    /// `true` if there are at least as many poles as zeros or if the transfer function is zero
    /// everywhere, `false` otherwise.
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
    /// // There are fewer zeros than poles.
    /// assert!(g.is_proper());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn is_proper(&self) -> bool {
        self.backend.is_proper(Token)
    }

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
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Complex64, Polynomial, TransferFunction};
    ///
    /// // G(s) = 6 / (2s + 4) = 3 / (s + 2)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(6.0),
    ///     Polynomial::from_descending(&[2.0, 4.0]),
    /// )?;
    ///
    /// // G(1) = 3 / (1 + 2) = 1
    /// let result: Complex64 = g.eval(Complex64::new(1.0, 0.0));
    /// assert!((result - 1.0).norm() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn eval(&self, x: Complex64) -> Complex64 {
        self.backend.eval(x, Token)
    }

    /// Compute the DC gain.
    ///
    /// # Returns
    ///
    /// DC gain, `G(s = 0)` (continuous time) or `G(z = 1)` (discrete time). This is infinite (with
    /// an arbitrary sign) if there is a pole at that point, or NaN if there is both a pole and a
    /// zero at that point.
    ///
    /// # Note
    ///
    /// * This is only the steady-state gain if the system is stable.
    /// * For a discrete-time [`Rational`](crate::Rational) transfer function, a pole or zero that is
    ///   indistinguishable from `z = 1` (given the rounding errors of the coefficients) is treated as
    ///   being exactly there. [`TransferFunction::eval`] does the same for `z = 1`.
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
    /// // G(0) = 3 / 2
    /// assert_equal_to_decimal!(g.dc_gain(), 1.5, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn dc_gain(&self) -> f64 {
        self.backend.dc_gain(Token)
    }

    /// Evaluate the frequency response at a single frequency.
    ///
    /// # Arguments
    ///
    /// * `omega` - Angular frequency, `ω` \[rad/s\].
    ///
    /// # Returns
    ///
    /// Frequency response, `G(jω)` (continuous time) or `G(e^(jωT))` (discrete time).
    /// See [`TransferFunction::magnitude`] and [`TransferFunction::phase_rad`] for its magnitude
    /// and phase.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 1 / (s + 1) has a magnitude of 1/√2 and a phase of -45° at its corner frequency.
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::one(),
    ///     Polynomial::from_descending(&[1.0, 1.0]),
    /// )?;
    /// let response = g.frequency_response(1.0);
    ///
    /// // Check the magnitude and phase.
    /// assert!((response.norm() - 0.5_f64.sqrt()).abs() < 1e-15);
    /// assert_equal_to_decimal!(response.arg().to_degrees(), -45.0, 13);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn frequency_response(&self, omega: f64) -> Complex64 {
        self.eval(self.time_domain().frequency_point(omega))
    }

    /// Compute the magnitude at a single frequency.
    ///
    /// # Arguments
    ///
    /// * `omega` - Angular frequency, `ω` \[rad/s\].
    ///
    /// # Returns
    ///
    /// Magnitude, `|G(jω)|` (continuous time) or `|G(e^(jωT))|` (discrete time), as an absolute
    /// value (not in decibels). This is `∞` if the frequency is exactly on a pole, or NaN if there
    /// is both a pole and a zero at that frequency.
    ///
    /// # Note
    ///
    /// This is often also called the gain, but it is not the gain of the zero-pole-gain form (see
    /// [`TransferFunction::gain`]).
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 1 / (s + 1)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::one(),
    ///     Polynomial::from_descending(&[1.0, 1.0]),
    /// )?;
    ///
    /// // Compute the magnitude.
    /// assert_equal_to_decimal!(g.magnitude(1.0), 0.5_f64.sqrt(), 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn magnitude(&self, omega: f64) -> f64 {
        self.frequency_response(omega).norm()
    }

    /// Compute the magnitude in decibels at a single frequency.
    ///
    /// # Arguments
    ///
    /// * `omega` - Angular frequency, `ω` \[rad/s\].
    ///
    /// # Returns
    ///
    /// Magnitude, `20 log₁₀|G(jω)|` (continuous time) or `20 log₁₀|G(e^(jωT))|` (discrete time)
    /// \[dB\]. This is `-∞` if the frequency response is zero, `∞` if the frequency is exactly on a
    /// pole, or NaN if there is both a pole and a zero at that frequency.
    ///
    /// # Note
    ///
    /// This is [`TransferFunction::magnitude`] converted to decibels.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 10 / (s + 1) has a DC gain of 20 dB.
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(10.0),
    ///     Polynomial::from_descending(&[1.0, 1.0]),
    /// )?;
    ///
    /// // Compute the magnitude.
    /// assert_equal_to_decimal!(g.magnitude_db(0.0), 20.0, 14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn magnitude_db(&self, omega: f64) -> f64 {
        to_db(self.magnitude(omega))
    }

    /// Compute the phase in radians at a single frequency.
    ///
    /// # Arguments
    ///
    /// * `omega` - Angular frequency, `ω` \[rad/s\].
    ///
    /// # Returns
    ///
    /// Phase, `∠G(jω)` (continuous time) or `∠G(e^(jωT))` (discrete time) \[rad\], wrapped to
    /// `[-π, π]`.
    ///
    /// # Note
    ///
    /// The phase is not meaningful if the frequency is exactly on a zero or a pole.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    /// use std::f64::consts::FRAC_PI_4;
    ///
    /// // G(s) = 1 / (s + 1)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::one(),
    ///     Polynomial::from_descending(&[1.0, 1.0]),
    /// )?;
    ///
    /// // Compute the phase.
    /// assert_equal_to_decimal!(g.phase_rad(1.0), -FRAC_PI_4, 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn phase_rad(&self, omega: f64) -> f64 {
        self.frequency_response(omega).arg()
    }

    /// Compute the phase in degrees at a single frequency.
    ///
    /// # Arguments
    ///
    /// * `omega` - Angular frequency, `ω` \[rad/s\].
    ///
    /// # Returns
    ///
    /// Phase, `∠G(jω)` (continuous time) or `∠G(e^(jωT))` (discrete time) \[°\], wrapped to
    /// `[-180°, 180°]`.
    ///
    /// # Note
    ///
    /// The phase is not meaningful if the frequency is exactly on a zero or a pole.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 1 / (s + 1)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::one(),
    ///     Polynomial::from_descending(&[1.0, 1.0]),
    /// )?;
    ///
    /// // Compute the phase.
    /// assert_equal_to_decimal!(g.phase_deg(1.0), -45.0, 13);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn phase_deg(&self, omega: f64) -> f64 {
        self.phase_rad(omega).to_degrees()
    }

    /// Compute the gain margin.
    ///
    /// # Returns
    ///
    /// Gain margin, `1 / |G|` at the phase crossover frequency (where the phase is ±180°), as an
    /// absolute value (not in decibels). This is the factor by which the gain can be multiplied
    /// before the closed loop reaches the stability limit. It is less than 1 if the gain has to
    /// decrease to reach the limit, or `∞` if there are no phase crossovers.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the phase crossover frequencies cannot be determined, e.g. because the
    ///   frequency response is not finite.
    ///
    /// # Note
    ///
    /// * This is the open-loop transfer function, `G`, of a negative unity feedback loop. Include
    ///   any controller and sensor dynamics in it.
    /// * Margins only indicate robustness if the closed loop is stable, which they do not check.
    ///   Use [`TransferFunction::feedback`] and [`TransferFunction::is_stable`] to do so.
    /// * If there are multiple phase crossovers, this is the margin closest to 1 (0 dB). Crossovers
    ///   at zero frequency, the Nyquist frequency (discrete time), and in the limit `ω → ∞`
    ///   (continuous time) are included, but frequencies exactly on a zero or a pole are not.
    /// * For a discrete-time [`Rational`](crate::Rational) transfer function with several poles
    ///   that are slow relative to the sample rate, the coefficients do not determine the poles
    ///   accurately, so the margins can be wrong. Construct a [`Zpk`](crate::Zpk) transfer function
    ///   from the zeros and poles instead.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 4 / (s + 1)³ is -1/2 at ω = √3 rad/s.
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(4.0),
    ///     Polynomial::from_descending(&[1.0, 3.0, 3.0, 1.0]),
    /// )?;
    ///
    /// // Compute the gain margin.
    /// assert_equal_to_decimal!(g.gain_margin()?, 2.0, 13);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn gain_margin(&self) -> Result<f64, RootsError> {
        margins::gain_margin(self)
    }

    /// Compute the gain margin in decibels.
    ///
    /// # Returns
    ///
    /// Gain margin, `-20 log₁₀|G|` at the phase crossover frequency (where the phase is ±180°)
    /// \[dB\]. This is negative if the gain has to decrease to reach the stability limit, or `∞` if
    /// there are no phase crossovers.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the phase crossover frequencies cannot be determined, e.g. because the
    ///   frequency response is not finite.
    ///
    /// # Note
    ///
    /// This is [`TransferFunction::gain_margin`] converted to decibels. See its notes.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = 4 / (s + 1)³ is -1/2 at ω = √3 rad/s.
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(4.0),
    ///     Polynomial::from_descending(&[1.0, 3.0, 3.0, 1.0]),
    /// )?;
    ///
    /// // Compute the gain margin.
    /// assert_equal_to_decimal!(g.gain_margin_db()?, 20.0 * 2.0_f64.log10(), 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn gain_margin_db(&self) -> Result<f64, RootsError> {
        Ok(to_db(self.gain_margin()?))
    }

    /// Compute the phase margin in radians.
    ///
    /// # Returns
    ///
    /// Phase margin, `π + ∠G` at the gain crossover frequency (where the magnitude is 1) \[rad\],
    /// wrapped to `(-π, π]`. This is the additional phase lag at which the closed loop reaches the
    /// stability limit. It is negative if phase lead is needed to reach the limit, or `∞` if there
    /// are no gain crossovers.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the gain crossover frequencies cannot be determined, e.g. because the
    ///   frequency response is not finite.
    ///
    /// # Note
    ///
    /// * This is the open-loop transfer function, `G`, of a negative unity feedback loop. Include
    ///   any controller and sensor dynamics in it.
    /// * Margins only indicate robustness if the closed loop is stable, which they do not check.
    ///   Use [`TransferFunction::feedback`] and [`TransferFunction::is_stable`] to do so.
    /// * If there are multiple gain crossovers, this is the margin with the smallest absolute
    ///   value. Crossovers at zero frequency, the Nyquist frequency (discrete time), and in the
    ///   limit `ω → ∞` (continuous time) are included.
    /// * For a discrete-time [`Rational`](crate::Rational) transfer function with several poles
    ///   that are slow relative to the sample rate, the coefficients do not determine the poles
    ///   accurately, so the margins can be wrong. Construct a [`Zpk`](crate::Zpk) transfer function
    ///   from the zeros and poles instead.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    /// use std::f64::consts::FRAC_PI_4;
    ///
    /// // G(s) = √2 / (s(s + 1)) has a magnitude of 1 and a phase of -135° at ω = 1 rad/s.
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(2.0_f64.sqrt()),
    ///     Polynomial::from_descending(&[1.0, 1.0, 0.0]),
    /// )?;
    ///
    /// // Compute the phase margin.
    /// assert_equal_to_decimal!(g.phase_margin_rad()?, FRAC_PI_4, 14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_margin_rad(&self) -> Result<f64, RootsError> {
        margins::phase_margin(self)
    }

    /// Compute the phase margin in degrees.
    ///
    /// # Returns
    ///
    /// Phase margin, `180° + ∠G` at the gain crossover frequency (where the magnitude is 1) \[°\],
    /// wrapped to `(-180°, 180°]`. This is negative if phase lead is needed to reach the stability
    /// limit, or `∞` if there are no gain crossovers.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the gain crossover frequencies cannot be determined, e.g. because the
    ///   frequency response is not finite.
    ///
    /// # Note
    ///
    /// This is [`TransferFunction::phase_margin_rad`] converted to degrees. See its notes.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Polynomial, TransferFunction};
    ///
    /// // G(s) = √2 / (s(s + 1)) has a magnitude of 1 and a phase of -135° at ω = 1 rad/s.
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::constant(2.0_f64.sqrt()),
    ///     Polynomial::from_descending(&[1.0, 1.0, 0.0]),
    /// )?;
    ///
    /// // Compute the phase margin.
    /// assert_equal_to_decimal!(g.phase_margin_deg()?, 45.0, 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn phase_margin_deg(&self) -> Result<f64, RootsError> {
        Ok(self.phase_margin_rad()?.to_degrees())
    }

    /// Check whether the system is asymptotically stable.
    ///
    /// # Returns
    ///
    /// `true` if all the poles are strictly inside the stable region, `false` otherwise. The stable
    /// region is the open left half-plane in continuous time, and the open unit disk in discrete
    /// time.
    ///
    /// # Errors
    ///
    /// See [`TransferFunction::poles`].
    ///
    /// # Note
    ///
    /// * Poles that have a matching zero are included, so a system with an unstable mode that is
    ///   hidden by a pole-zero cancellation is not considered stable.
    /// * If the poles have to be solved for, they are subject to floating-point error, so the
    ///   result is not reliable for systems with poles extremely close to the stability boundary.
    ///   Repeated poles are affected the most, since their error is much larger (see
    ///   [`Polynomial::roots`]).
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
    /// // The pole is in the open left half-plane.
    /// assert_eq!(g.is_stable(), Ok(true));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn is_stable(&self) -> Result<bool, RootsError> {
        Ok(self.time_domain().are_poles_stable(&self.poles()?))
    }

    /// Convert from continuous to discrete time.
    ///
    /// # Arguments
    ///
    /// * `sample_time` - Sample time, `T` \[s\].
    /// * `method` - Discretization method.
    ///
    /// # Returns
    ///
    /// Discrete-time transfer function, `G(z)`, with the same representation.
    ///
    /// # Errors
    ///
    /// See [`c2d`](crate::c2d()).
    ///
    /// # Note
    ///
    /// This is equivalent to the [`c2d`](crate::c2d()) function. See it for additional notes.
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{DiscretizationMethod, Polynomial, TransferFunction};
    ///
    /// // G(s) = 1 / (s + 1)
    /// let g = TransferFunction::from_num_den_continuous(
    ///     Polynomial::one(),
    ///     Polynomial::from_descending(&[1.0, 1.0]),
    /// )?;
    ///
    /// // Tustin's method with T = 0.1 s gives G(z) = (z + 1) / (21z - 19).
    /// let tustin = DiscretizationMethod::Tustin { prewarp_frequency: None };
    /// let g_discrete = g.c2d(0.1, tustin)?;
    ///
    /// // Check the coefficients (the denominator is scaled to be monic).
    /// assert_arrays_equal_to_decimal!(
    ///     g_discrete.num_ref().coeffs(),
    ///     [1.0 / 21.0, 1.0 / 21.0],
    ///     15
    /// );
    /// assert_arrays_equal_to_decimal!(g_discrete.den_ref().coeffs(), [-19.0 / 21.0, 1.0], 15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn c2d(
        &self,
        sample_time: f64,
        method: DiscretizationMethod,
    ) -> Result<Self, TransferFunctionError> {
        c2d(self, sample_time, method)
    }

    /// Connect another transfer function in a negative feedback loop around this one.
    ///
    /// # Arguments
    ///
    /// * `h` - Transfer function in the feedback path, `H`. Use a [`TransferFunction::from_gain`]
    ///   of 1 for unity feedback, or negate `h` for positive feedback.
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
    ///   but the solver does not converge to accurate poles. This never happens for
    ///   [`Rational`](crate::Rational).
    ///
    /// # Panics
    ///
    /// If the transfer functions have different time domains.
    ///
    /// # Note
    ///
    /// [`Zpk`](crate::Zpk) solves for the closed-loop poles, which
    /// are subject to the limitations described in [`Polynomial::roots`].
    ///
    /// # Example
    ///
    /// ```
    /// use numtest::*;
    ///
    /// use dynsys::{Complex64, TransferFunction, TransferFunctionBackend, TransferFunctionError};
    ///
    /// /// Close a unity feedback loop around any transfer function.
    /// fn close_loop<B: TransferFunctionBackend>(
    ///     g: &TransferFunction<B>,
    /// ) -> Result<TransferFunction<B>, TransferFunctionError> {
    ///     g.feedback(&TransferFunction::from_gain(1.0, g.time_domain())?)
    /// }
    ///
    /// // Unity feedback around G(s) = 4 / (s + 1) gives 4 / (s + 5).
    /// let pole = Complex64::new(-1.0, 0.0);
    /// let g = TransferFunction::from_zpk_continuous(vec![], vec![pole], 4.0)?;
    /// let closed_loop = close_loop(&g)?;
    ///
    /// // Check the closed loop.
    /// assert_equal_to_decimal!(closed_loop.gain(), 4.0, 15);
    /// assert!((closed_loop.poles_ref()[0] + 5.0).norm() < 1e-14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn feedback(&self, h: &Self) -> Result<Self, TransferFunctionError> {
        // The result is only defined if both transfer functions have the same time domain.
        self.time_domain().assert_same(h.time_domain());

        // Return the result.
        Ok(Self {
            backend: self.backend.feedback(&h.backend, Token)?,
        })
    }
}

/// Convert a magnitude to decibels.
///
/// # Arguments
///
/// * `magnitude` - Magnitude, as an absolute value.
///
/// # Returns
///
/// Magnitude \[dB\].
fn to_db(magnitude: f64) -> f64 {
    20.0 * magnitude.log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::j;
    use crate::transfer_function::rational::rational::Rational;
    use numtest::*;
    use std::f64::consts::PI;

    /// Check the properties of G(s) = 2(s + 3) / (s + 1) using only the generic interface.
    ///
    /// # Arguments
    ///
    /// * `g` - Representation of `G(s)`.
    ///
    /// # Panics
    ///
    /// If any of the properties are not as expected.
    fn check_properties<B>(g: &TransferFunction<B>)
    where
        B: TransferFunctionBackend,
    {
        assert_eq!(g.time_domain(), TimeDomain::Continuous);
        assert!((g.zeros().unwrap()[0] + 3.0).norm() < 1e-14);
        assert!((g.poles().unwrap()[0] + 1.0).norm() < 1e-14);
        assert_equal_to_decimal!(g.gain(), 2.0, 15);
        assert_eq!(g.num(), Polynomial::from_descending(&[2.0, 6.0]));
        assert_eq!(g.den(), Polynomial::from_descending(&[1.0, 1.0]));
        assert!(g.is_proper());
        assert_eq!(g.is_stable(), Ok(true));
        assert_equal_to_decimal!(g.dc_gain(), 6.0, 14);

        // G(j) = 2(3 + j) / (1 + j) = 4 - 2j
        let response = g.frequency_response(1.0);
        assert!((response - Complex64::new(4.0, -2.0)).norm() < 1e-14);

        // |G(j)| = √20 and ∠G(j) = atan2(-2, 4)
        assert_equal_to_decimal!(g.magnitude(1.0), 20.0_f64.sqrt(), 14);
        assert_equal_to_decimal!(g.magnitude_db(1.0), 10.0 * 20.0_f64.log10(), 13);
        assert_equal_to_decimal!(g.phase_rad(1.0), (-0.5_f64).atan(), 15);
        assert_equal_to_decimal!(g.phase_deg(1.0), (-0.5_f64).atan().to_degrees(), 13);
    }

    /// Both representations should behave identically.
    #[test]
    fn test_representations_are_interchangeable() {
        let rational = TransferFunction::from_num_den_continuous(
            Polynomial::from_descending(&[2.0, 6.0]),
            Polynomial::from_descending(&[1.0, 1.0]),
        )
        .unwrap();
        let zpk = TransferFunction::from_zpk_continuous(
            vec![Complex64::new(-3.0, 0.0)],
            vec![Complex64::new(-1.0, 0.0)],
            2.0,
        )
        .unwrap();
        check_properties(&rational);
        check_properties(&zpk);
    }

    /// Check unity feedback around G(s) = 2(s + 3) / (s + 1) using only the generic interface.
    ///
    /// # Arguments
    ///
    /// * `g` - Representation of `G(s)`.
    ///
    /// # Panics
    ///
    /// If the closed-loop transfer function is not as expected.
    fn check_unity_feedback<B>(g: &TransferFunction<B>)
    where
        B: TransferFunctionBackend,
    {
        let sensor = TransferFunction::from_gain(1.0, g.time_domain()).unwrap();
        let closed_loop = g.feedback(&sensor).unwrap();

        // 2(s + 3) / (3s + 7)
        assert!((closed_loop.gain() - 2.0 / 3.0).abs() < 1e-15);
        assert!((closed_loop.dc_gain() - 6.0 / 7.0).abs() < 1e-14);
        assert!((closed_loop.poles().unwrap()[0] + 7.0 / 3.0).norm() < 1e-14);
    }

    /// G(z) = 1 / (z - 0.5) is -2/3 at the Nyquist frequency (z = -1).
    #[test]
    fn test_magnitude_and_phase_discrete() {
        let g =
            TransferFunction::from_zpk_discrete(vec![], vec![Complex64::new(0.5, 0.0)], 1.0, 0.1)
                .unwrap();
        let omega = PI / 0.1;
        assert_equal_to_decimal!(g.magnitude(omega), 2.0 / 3.0, 15);
        assert_equal_to_decimal!(g.phase_rad(omega).abs(), PI, 15);
        assert_equal_to_decimal!(g.phase_deg(omega).abs(), 180.0, 13);
    }

    #[test]
    fn test_magnitude_db_zero() {
        let g = TransferFunction::<Rational>::from_gain(0.0, TimeDomain::Continuous).unwrap();
        assert_eq!(g.magnitude_db(1.0), f64::NEG_INFINITY);
    }

    /// The magnitude is infinite exactly on a pole.
    #[test]
    fn test_magnitude_on_pole() {
        let origin = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        let sample_time = 0.1;

        // 1 / s, 1 / (z - 1), and -2 / (s² + 1), with the frequency of a pole.
        let systems = [
            (
                TransferFunction::from_zpk_continuous(vec![], vec![origin], 1.0).unwrap(),
                0.0,
            ),
            (
                TransferFunction::from_zpk_discrete(vec![], vec![one], 1.0, sample_time).unwrap(),
                0.0,
            ),
            (
                TransferFunction::from_zpk_continuous(vec![], vec![j, -j], -2.0).unwrap(),
                1.0,
            ),
        ];
        for (zpk, omega) in systems {
            let rational = zpk.to_rational().unwrap();
            assert_eq!(zpk.magnitude_db(omega), f64::INFINITY);
            assert_eq!(zpk.magnitude(omega), f64::INFINITY);
            assert_eq!(rational.magnitude_db(omega), f64::INFINITY);
            assert_eq!(rational.magnitude(omega), f64::INFINITY);
        }
    }

    /// The magnitude is undefined if there is both a pole and a zero at the frequency.
    #[test]
    fn test_magnitude_on_coincident_pole_and_zero() {
        let origin = Complex64::new(0.0, 0.0);
        for (zeros, gain) in [(vec![origin], 1.0), (vec![], 0.0)] {
            let zpk = TransferFunction::from_zpk_continuous(zeros, vec![origin], gain).unwrap();
            assert!(zpk.magnitude(0.0).is_nan());
            assert!(zpk.magnitude_db(0.0).is_nan());
            assert!(zpk.to_rational().unwrap().magnitude_db(0.0).is_nan());
        }
    }

    /// Check the margins of G(s) = 4 / (s + 1)³ using only the generic interface.
    ///
    /// # Arguments
    ///
    /// * `g` - Representation of `G(s)`.
    ///
    /// # Panics
    ///
    /// If any of the margins are not as expected.
    fn check_margins<B>(g: &TransferFunction<B>)
    where
        B: TransferFunctionBackend,
    {
        // The magnitude is 1 at ω = √(4²ᐟ³ - 1).
        let phase_margin = PI - 3.0 * (16.0_f64.cbrt() - 1.0).sqrt().atan();
        assert_equal_to_decimal!(g.gain_margin().unwrap(), 2.0, 13);
        assert_equal_to_decimal!(g.gain_margin_db().unwrap(), 20.0 * 2.0_f64.log10(), 12);
        assert_equal_to_decimal!(g.phase_margin_rad().unwrap(), phase_margin, 13);
        let phase_margin_deg = phase_margin.to_degrees();
        assert_equal_to_decimal!(g.phase_margin_deg().unwrap(), phase_margin_deg, 12);
    }

    /// Both representations should have the same margins.
    #[test]
    fn test_margins() {
        let pole = Complex64::new(-1.0, 0.0);
        let zpk = TransferFunction::from_zpk_continuous(vec![], vec![pole; 3], 4.0).unwrap();
        check_margins(&zpk);
        check_margins(&zpk.to_rational().unwrap());
    }

    #[test]
    fn test_generic_feedback() {
        let g = TransferFunction::from_zpk_continuous(
            vec![Complex64::new(-3.0, 0.0)],
            vec![Complex64::new(-1.0, 0.0)],
            2.0,
        )
        .unwrap();
        check_unity_feedback(&g);
        check_unity_feedback(&g.to_rational().unwrap());
    }
}
