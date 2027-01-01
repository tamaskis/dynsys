use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::frequency_response::frequency_factors::{
    FrequencyFactor, FrequencyFactors,
};
use crate::transfer_function::frequency_response::frequency_sample::FrequencySample;
use crate::transfer_function::frequency_response::frequency_scan::{
    Crossover, FrequencyScan, MAX_RESPONSE_ERROR, ScanResult,
};
use crate::transfer_function::numerics::exponent_of::to_exponent;
use crate::transfer_function::numerics::mul_exp2::mul_exp2;
use crate::transfer_function::numerics::rescale::rescale_real;
use crate::transfer_function::numerics::scaled_coeffs::max_term_exponent;
use crate::transfer_function::numerics::tracked_coeffs::TrackedCoeffs;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::transfer_function::TransferFunction;
use num_complex::Complex64;
use std::cmp::Ordering;
use std::f64::consts::PI;

/// Largest `|Im(u)| / Re(u)` for a computed root, `u`, to be considered real.
///
/// This has to be larger than `√ε`, since a double root (where a curve touches but does not cross)
/// is typically computed as a complex conjugate pair that is separated by about that much.
const REAL_ROOT_RTOL: f64 = 1e-6;

/// Tolerance on the magnitude for a gain crossover at zero or maximum frequency.
const UNIT_MAGNITUDE_TOL: f64 = 1e-14;

/// Compute the gain margin.
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - Open-loop transfer function, `G`.
///
/// # Returns
///
/// Gain margin that is closest to 1 on a logarithmic scale, as an absolute value, or `∞` if there
/// are no phase crossovers.
///
/// # Errors
///
/// * [`RootsError`] if the phase crossover frequencies cannot be solved for.
pub(crate) fn gain_margin<B>(g: &TransferFunction<B>) -> Result<f64, RootsError>
where
    B: TransferFunctionBackend,
{
    Ok(FrequencyResponse::new(g)
        .at_phase_crossovers()?
        .into_iter()
        .map(|response| 1.0 / response.norm())
        .min_by(|a, b| a.ln().abs().total_cmp(&b.ln().abs()))
        .unwrap_or(f64::INFINITY))
}

/// Compute the phase margin.
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - Open-loop transfer function, `G`.
///
/// # Returns
///
/// Phase margin with the smallest absolute value \[rad\], in the interval `(-π, π]`, or `∞` if
/// there are no gain crossovers.
///
/// # Errors
///
/// * [`RootsError`] if the gain crossover frequencies cannot be solved for.
pub(crate) fn phase_margin<B>(g: &TransferFunction<B>) -> Result<f64, RootsError>
where
    B: TransferFunctionBackend,
{
    Ok(FrequencyResponse::new(g)
        .at_gain_crossovers()?
        .into_iter()
        .map(|response| {
            // π + ∠G, wrapped to [-π, π], is the same as ∠(-G).
            let margin = (-response).arg();

            // -π and π are equivalent.
            if margin <= -PI { PI } else { margin }
        })
        .min_by(|a, b| a.abs().total_cmp(&b.abs()))
        .unwrap_or(f64::INFINITY))
}

// -------------------
// Frequency response.
// -------------------

/// Frequency response of a transfer function, as a ratio of polynomials, `G = N(w) / D(w)`.
///
/// # Variables
///
/// In continuous time, the frequency response is found by substituting `s = jω`, which makes the
/// numerator and denominator polynomials in `ω`. In discrete time, substituting `z = e^(jωT)` does
/// not give polynomials in `ω`. To handle both in the same way, this uses a variable `w` that plays
/// the role of `s`, and a frequency `ν` that plays the role of `ω`:
///
/// | | Continuous time | Discrete time |
/// | --- | --- | --- |
/// | Definition of `w` | `w = s` | `z = (1 + w) / (1 - w)` |
/// | Frequency response | `w = jν` (same as `s = jω`) | `w = jν` (same as `z = e^(jωT)`) |
/// | Frequency | `ν = ω` | `ν = tan(ωT/2)` |
/// | Zero frequency | `ν = 0` | `ν = 0` |
/// | Maximum frequency | `ν = ∞` (`ω = ∞`) | `ν = ∞` (`ω = π/T`, the Nyquist frequency) |
///
/// The discrete-time definition of `w` is the bilinear transform, which maps the unit circle in the
/// z-plane to the imaginary axis in the w-plane.
///
/// # Crossovers
///
/// The squared magnitude, `Re(·)`, and `Im(·) / ν` of a polynomial at `w = jν` only have even
/// powers of `ν`, so they are polynomials in `u = ν²`. The crossovers are at the real, nonnegative
/// roots of such polynomials.
///
/// The expanded polynomials become inaccurate for high orders, and their coefficients can overflow
/// or underflow even if the margins are easy to compute. Therefore, their roots are only used as
/// hints for a [`FrequencyScan`], which evaluates the individual factors instead. If the roots
/// cannot be solved for, the scan has to find the crossovers without them. This is only an error if
/// the scan is not conclusive either (see [`FrequencyResponse::scan`]).
///
/// # Scaling
///
/// The coefficients of high-order polynomials can be so large or small that their products overflow
/// or underflow. To avoid this, the polynomials are stored in terms of a scaled variable, `v`, and
/// with their magnitudes factored out,
///
/// ```text
/// w = 2ᵃv,    N(w) / D(w) = 2ᵇ * num(v) / den(v)
/// ```
///
/// Here, `2ᵃ` is close to the geometric mean of the magnitudes of the zeros and poles, and the
/// largest coefficients of `num` and `den` have a magnitude between 1 and 2. Scaling by powers of
/// two does not introduce any rounding errors. The frequency `ν` is scaled in the same way as `w`,
/// so the polynomials in `u` are really in terms of `(ν / 2ᵃ)²`.
struct FrequencyResponse<'a, B: TransferFunctionBackend> {
    /// Transfer function.
    g: &'a TransferFunction<B>,

    /// Scaled numerator, `num(v)`.
    num: Polynomial,

    /// Scaled denominator, `den(v)`.
    den: Polynomial,

    /// Exponent of the scaling factor of the variable, `a`.
    variable_exponent: i32,

    /// Factors of the numerator and denominator, in terms of the unscaled variable, `w`.
    factors: FrequencyFactors,
}

impl<'a, B> FrequencyResponse<'a, B>
where
    B: TransferFunctionBackend,
{
    /// Constructor.
    ///
    /// # Arguments
    ///
    /// * `g` - Transfer function, `G`.
    ///
    /// # Returns
    ///
    /// Frequency response.
    fn new(g: &'a TransferFunction<B>) -> Self {
        // Factors of the numerator and denominator in terms of w.
        //  --> Note: Each representation provides these itself. This way, zeros and poles that are
        //      already known are transformed individually, which is much more accurate than
        //      transforming the expanded polynomials.
        let factors = g.backend.frequency_factors(Token);

        // Scale the variable, and multiply the factors together.
        let variable_exponent = mean_root_exponent(factors.num.iter().chain(&factors.den));
        let (num, _) = expand_scaled(&factors.num, variable_exponent);
        let (den, _) = expand_scaled(&factors.den, variable_exponent);

        // Return the result.
        Self {
            g,
            num,
            den,
            variable_exponent,
            factors,
        }
    }

    /// Evaluate the frequency response at all the gain crossovers.
    ///
    /// # Returns
    ///
    /// Values of the frequency response that have a magnitude of one. If the magnitude is one at
    /// every frequency, these include the values whose phase is closest to ±180°.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the gain crossover frequencies cannot be solved for.
    fn at_gain_crossovers(&self) -> Result<Vec<Complex64>, RootsError> {
        // The magnitude is one where |N|² - |D|² = 0. The roots of this polynomial are inaccurate for
        // high orders, so only use them as hints.
        let difference = self.magnitude_difference();
        let scan = FrequencyScan::new(self.g, &self.factors);
        let result = self.scan(&scan, Crossover::Gain, &difference)?;
        let mut responses = values(&result.crossovers);

        // Note: For high orders, the errors of the expanded polynomials can be so large that the
        // difference is negligible even though the magnitude is not one everywhere. If they are not
        // finite, only the scan can tell.
        let is_all_pass = if difference.is_finite() {
            difference.is_zero() && result.is_zero_everywhere
        } else {
            result.is_negligible_everywhere
        };
        if is_all_pass {
            // The magnitude is one everywhere. P = N·conj(D) has the same phase as G, so the phase
            // is closest to ±180° where Im(P) = 0, or where tan(∠P) = Im(P) / Re(P) is stationary.
            let (re, im_over_nu) = conjugate_product(&self.num, &self.den).split();

            // Numerator of d(Im(P) / Re(P))/dν, using d/dν = 2ν·d/du.
            let u = Polynomial::from_ascending(&[0.0, 1.0]);
            let stationary = (&im_over_nu + 2.0 * &u * im_over_nu.derivative()) * &re
                - 2.0 * u * &im_over_nu * re.derivative();

            // Evaluate the frequency response where Im(P) = 0. The scan only finds the frequencies
            // with a phase of ±180°, but those with a phase of 0° have the largest possible margin,
            // so nothing is lost if they cannot be solved for.
            let crossovers = self.scan(&scan, Crossover::Phase, &im_over_nu)?.crossovers;
            let has_crossover = !crossovers.is_empty();
            responses.extend(values(&crossovers));
            responses.extend(self.at_roots(&im_over_nu).unwrap_or_default());

            // Evaluate it where the phase is stationary. The margin is already zero if there is a
            // phase of ±180°, so it is only an error if this fails when there isn't.
            responses.extend(self.at_stationary_points(&stationary, has_crossover)?);
        }

        // Rounding errors can hide crossovers at the ends of the frequency range.
        responses.extend(
            self.at_endpoints()
                .into_iter()
                .filter(|response| (response.norm() - 1.0).abs() <= UNIT_MAGNITUDE_TOL),
        );

        // Return the result.
        Ok(responses)
    }

    /// Evaluate the frequency response at all the phase crossovers.
    ///
    /// # Returns
    ///
    /// Finite values of the frequency response that are on the negative real axis. If the frequency
    /// response is real at every frequency, these include the negative values whose magnitude is
    /// closest to one.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the phase crossover frequencies cannot be solved for.
    fn at_phase_crossovers(&self) -> Result<Vec<Complex64>, RootsError> {
        // Factors with only even powers of w are real on the imaginary axis. They don't affect
        // where G is real, so leave them out. This includes the factors of zeros and poles on the
        // imaginary axis, which would otherwise appear to be crossovers.
        let expand = |factors: &[FrequencyFactor]| {
            let factors: Vec<FrequencyFactor> = factors
                .iter()
                .filter(|factor| !is_even(&factor.polynomial))
                .cloned()
                .collect();
            expand_scaled(&factors, self.variable_exponent).0
        };
        let (num, den) = (expand(&self.factors.num), expand(&self.factors.den));

        // P = N·conj(D) has the same phase as G (up to the sign), so G is real where Im(P) = 0.
        let (_, im_over_nu) = conjugate_product(&num, &den).split();
        let scan = FrequencyScan::new(self.g, &self.factors);
        let result = self.scan(&scan, Crossover::Phase, &im_over_nu)?;
        let mut responses = values(&result.crossovers);
        let is_real =
            result.is_negligible_everywhere || (im_over_nu.is_zero() && result.is_zero_everywhere);
        if is_real {
            // G is real everywhere, so the magnitude is closest to one where |G| = 1 or where
            // d|G|²/du = 0.
            let (num, _) = conjugate_product(&self.num, &self.num).split();
            let (den, _) = conjugate_product(&self.den, &self.den).split();

            // Note: The leading terms cancel if both have the same degree, so the leading
            // coefficient can be a rounding error. It has to be removed, since it would introduce
            // an extremely large root that keeps the actual ones from being solved for.
            let mut stationary = TrackedCoeffs::from_product(&num.derivative(), &den);
            stationary.add_scaled(&TrackedCoeffs::from_product(&num, &den.derivative()), -1.0);
            let stationary = stationary.trim_leading();

            // Solve for the frequencies where |G| = 1.
            let difference = self.magnitude_difference();
            let crossovers = self.scan(&scan, Crossover::Gain, &difference)?.crossovers;
            let has_crossover = crossovers.iter().any(|sample| sample.value.re < 0.0);
            responses.extend(values(&crossovers));

            // The gain margin is already one if G = -1 somewhere, so it is only an error if the
            // stationary points cannot be solved for when it isn't.
            responses.extend(self.at_stationary_points(&stationary, has_crossover)?);
        }

        // G is always real at the ends of the frequency range.
        responses.extend(self.at_endpoints());

        // Only keep the negative real axis.
        responses.retain(|response| response.re < 0.0 && response.is_finite());

        // Return the result.
        Ok(responses)
    }

    /// Scan the frequency range for crossovers.
    ///
    /// # Arguments
    ///
    /// * `scan` - Scan.
    /// * `kind` - Type of crossover to find.
    /// * `p` - Polynomial in `u = ν²`, `p(u)`, whose real, nonnegative roots are at the crossovers.
    ///
    /// # Returns
    ///
    /// Result of the scan.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the roots of `p` cannot be computed, and the scan is not conclusive
    ///   without them (see [`ScanResult::is_conclusive`]).
    fn scan(
        &self,
        scan: &FrequencyScan,
        kind: Crossover,
        p: &Polynomial,
    ) -> Result<ScanResult, RootsError> {
        // The frequency response cannot be evaluated anywhere if a coefficient of any of the factors
        // is not finite (which includes those that were lost to underflow), unless it can be
        // evaluated in terms of z instead.
        let mut factors = self.factors.num.iter().chain(&self.factors.den);
        if self.factors.z_form.is_none() && !factors.all(|factor| factor.polynomial.is_finite()) {
            return Err(RootsError::NonFinite);
        }

        // The roots are only hints, so failing to solve for them is not an error by itself. The
        // coefficients of p are products of those of the numerator and denominator, so they can
        // overflow or underflow even if the frequency response itself is accurate.
        let (mut hints, error) = match self.frequencies(p) {
            Ok(hints) => (hints, None),
            Err(e) => (Vec::new(), Some(e)),
        };

        // Gain crossovers can also be far away from all the zeros and poles.
        if kind == Crossover::Gain {
            hints.extend(self.asymptotic_gain_crossovers());
        }

        // Find the crossovers.
        let result = scan.find(kind, &hints);

        // Only report the error if the scan could have missed crossovers because of it.
        match error {
            Some(e) if !result.is_conclusive => Err(e),
            _ => Ok(result),
        }
    }

    /// Compute the difference between the squared magnitudes of the numerator and denominator.
    ///
    /// # Returns
    ///
    /// Polynomial in `u`, `|N|² - |D|²`. This is the zero polynomial if the magnitude is one at
    /// every frequency to within the accuracy of the transfer function.
    fn magnitude_difference(&self) -> Polynomial {
        // Cancel the factors of N and D that have the same magnitude at every frequency. They don't
        // affect where |N| = |D|, except that a zero and pole at the same point on the imaginary
        // axis would otherwise appear to be a crossover (since N = D = 0 there).
        let mut den_factors = self.factors.den.clone();
        let mut num_factors = Vec::new();
        for p in &self.factors.num {
            let is_match = |q: &FrequencyFactor| has_same_magnitude(&p.polynomial, &q.polynomial);
            if let Some(i) = den_factors.iter().position(is_match) {
                den_factors.swap_remove(i);
            } else {
                num_factors.push(p.clone());
            }
        }

        // Multiply the remaining factors together.
        let (num, num_exponent) = expand_scaled(&num_factors, self.variable_exponent);
        let (den, den_exponent) = expand_scaled(&den_factors, self.variable_exponent);

        // Squared magnitude of the numerator, relative to the scale of the denominator. The ratio
        // of the magnitudes that were factored out is also squared.
        let mut difference = conjugate_product(&num, &num);
        let square_exponent = 2 * (num_exponent - den_exponent);
        difference.scale(square_exponent);

        // Subtract before rounding, so that the rounding errors of both terms are accounted for.
        difference.add_scaled(&conjugate_product(&den, &den), -1.0);

        // So far, only the rounding errors of the squares and their difference are accounted for.
        // The factors are not exact either, so if the magnitude is one everywhere, |N|² and |D|²
        // generally don't cancel to within those errors. The difference would then have arbitrary
        // roots, instead of being zero.
        let square_error = |factors: &[FrequencyFactor], p: &Polynomial, exponent: i32| {
            // An error of δ in N changes |N|² by up to about 2|N|δ.
            let error = error_scale(factors, self.variable_exponent, exponent);
            2.0 * p.abs_coeffs() * error
        };
        let mut errors =
            TrackedCoeffs::from_polynomial(&square_error(&num_factors, &num, num_exponent));
        errors.scale(square_exponent);
        let den_error = square_error(&den_factors, &den, den_exponent);
        errors.add_scaled(&TrackedCoeffs::from_polynomial(&den_error), 1.0);

        // Treat the difference as zero if all of it can be explained by the errors in the factors.
        //  --> Note: These errors are not used to round individual coefficients. A coefficient that
        //      is small compared to its error can still determine a crossover at a low frequency,
        //      so that could discard actual crossovers.
        errors.values.clone_from(&difference.values);
        errors.magnitudes.resize(errors.values.len(), 0.0);
        if errors.is_all_noise() {
            return Polynomial::zero();
        }

        // The squared magnitudes are real, so Im(|N|² - |D|²) = 0.
        difference.split().0
    }

    /// Evaluate the frequency response at the ends of the frequency range.
    ///
    /// # Returns
    ///
    /// Values at `ν = 0` and `ν = ∞`. These are not finite if there is a pole there.
    fn at_endpoints(&self) -> [Complex64; 2] {
        // Only the lowest power that is present in either polynomial matters at ν = 0, and only the
        // highest one matters at ν = ∞.
        //  --> Note: The lowest power is not always the constant term, since a zero and a pole at ν
        //      = 0 cancel. Similarly, the highest power is less than the order if a zero and a pole
        //      at ν = ∞ (z = -1) cancel.
        [End::Zero, End::Infinity].map(|end| {
            let num = leading_term(&self.factors.num, end);
            let den = leading_term(&self.factors.den, end);
            let value = match (num, den) {
                // The denominator is never zero everywhere.
                (_, None) => f64::NAN,

                // The transfer function is zero everywhere.
                (None, _) => 0.0,

                // G approaches a constant if the powers are equal. Otherwise, it approaches zero or
                // infinity, depending on which term dominates.
                (Some(num), Some(den)) => match (num.power.cmp(&den.power), end) {
                    (Ordering::Equal, _) => {
                        mul_exp2(num.mantissa / den.mantissa, num.exponent - den.exponent)
                    }
                    (Ordering::Greater, End::Zero) | (Ordering::Less, End::Infinity) => 0.0,
                    _ => f64::INFINITY,
                },
            };
            Complex64::new(value, 0.0)
        })
    }

    /// Find the frequencies where the asymptotes of the magnitude are equal to one.
    ///
    /// The magnitude approaches `c * νᵐ` at both ends of the frequency range. Far away from all the
    /// zeros and poles, this is accurate enough to locate a gain crossover, regardless of the order
    /// of the transfer function.
    ///
    /// # Returns
    ///
    /// Frequencies, `ν = c⁻¹ᐟᵐ`, for each asymptote that is not constant. These are not actual
    /// crossovers if they are close to the zeros and poles, and can overflow or underflow.
    fn asymptotic_gain_crossovers(&self) -> Vec<f64> {
        [End::Zero, End::Infinity]
            .into_iter()
            .filter_map(|end| {
                // There is no asymptote if the transfer function is zero everywhere, and no
                // crossover if the asymptote is constant.
                let num = leading_term(&self.factors.num, end)?;
                let den = leading_term(&self.factors.den, end)?;
                if num.power == den.power {
                    return None;
                }

                // Slope of the asymptote, m.
                #[allow(clippy::cast_precision_loss)]
                let slope = num.power as f64 - den.power as f64;

                // Solve cνᵐ = 1 for ν = 2^(-log₂(c) / m).
                Some((-(num.log2() - den.log2()) / slope).exp2())
            })
            .collect()
    }

    /// Evaluate the frequency response at its stationary points.
    ///
    /// # Arguments
    ///
    /// * `p` - Polynomial in `u`, `p(u)`, whose real, nonnegative roots are the stationary points.
    /// * `has_crossover` - Whether there is a crossover that already determines the margin, in which
    ///   case the stationary points are not essential.
    ///
    /// # Returns
    ///
    /// Frequency response at each stationary point (see [`Self::at_roots`]). This is empty if they
    /// cannot be solved for but are not essential.
    ///
    /// # Errors
    ///
    /// Any error from solving for the roots, if the stationary points are essential.
    fn at_stationary_points(
        &self,
        p: &Polynomial,
        has_crossover: bool,
    ) -> Result<Vec<Complex64>, RootsError> {
        match self.at_roots(p) {
            Err(_) if has_crossover => Ok(Vec::new()),
            result => result,
        }
    }

    /// Evaluate the frequency response at the real, nonnegative roots of a polynomial in `u = ν²`.
    ///
    /// # Arguments
    ///
    /// * `p` - Polynomial in `u`, `p(u)`.
    ///
    /// # Returns
    ///
    /// Values of the frequency response. Frequencies that are on a zero or a pole of the transfer
    /// function are skipped. This is empty if `p` is the zero polynomial.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the roots cannot be computed.
    fn at_roots(&self, p: &Polynomial) -> Result<Vec<Complex64>, RootsError> {
        // Evaluate the frequency response at each frequency.
        Ok(self
            .frequencies(p)?
            .into_iter()
            .map(|nu| self.factors.sample(nu))
            .filter(|sample| sample.error <= MAX_RESPONSE_ERROR)
            .map(|sample| sample.value)
            .collect())
    }

    /// Find the frequencies at the real, nonnegative roots of a polynomial in `u = ν²`.
    ///
    /// # Arguments
    ///
    /// * `p` - Polynomial in `u`, `p(u)`.
    ///
    /// # Returns
    ///
    /// Frequencies, `ν = 2ᵃ√u`, excluding zero frequency (which is handled by
    /// [`FrequencyResponse::at_endpoints`]). This is empty if `p` is the zero polynomial.
    ///
    /// # Errors
    ///
    /// * [`RootsError`] if the roots cannot be computed.
    fn frequencies(&self, p: &Polynomial) -> Result<Vec<f64>, RootsError> {
        // Every number is a root of the zero polynomial, so there are no distinct frequencies.
        if p.is_zero() {
            return Ok(Vec::new());
        }

        // Keep the real, nonnegative roots, and convert them to frequencies.
        Ok(p.roots()?
            .into_iter()
            .filter(|root| root.re >= 0.0 && root.im.abs() <= REAL_ROOT_RTOL * root.re)
            .map(|root| mul_exp2(root.re.sqrt(), self.variable_exponent))
            .filter(|nu| nu.is_normal())
            .collect())
    }
}

// -------------------
// Polynomial helpers.
// -------------------

impl TrackedCoeffs {
    /// Split a polynomial, `p(w)`, into `Re(p)` and `Im(p)` on the imaginary axis, `w = jν`.
    ///
    /// In continuous time, `w = jν` is the same as `s = jω`. See [`FrequencyResponse`] for its
    /// meaning in discrete time.
    ///
    /// # Returns
    ///
    /// * `re` - `Re(p(jν))`, as a polynomial in `u = ν²`.
    /// * `im_over_nu` - `Im(p(jν)) / ν`, as a polynomial in `u = ν²`.
    ///
    /// For example, `p(w) = a₀ + a₁w + a₂w² + a₃w³` gives `p(jν) = (a₀ - a₂ν²) + jν(a₁ - a₃ν²)`, so
    /// `re` is `a₀ - a₂u` and `im_over_nu` is `a₁ - a₃u`.
    fn split(self) -> (Polynomial, Polynomial) {
        // Coefficients of the powers of w.
        let coeffs = self.round();

        // Even powers are real, (jν)²ᵐ = (-1)ᵐuᵐ, and odd powers are imaginary,
        // (jν)²ᵐ⁺¹ = jν(-1)ᵐuᵐ. Either way, the sign alternates between successive coefficients.
        let part = |start: usize| {
            let coeffs = coeffs
                .iter()
                .skip(start)
                .step_by(2)
                .enumerate()
                .map(|(m, &c)| if m % 2 == 0 { c } else { -c })
                .collect();
            Polynomial::from_vec(coeffs)
        };

        // The even powers give Re(p), and the odd powers give Im(p) / ν.
        (part(0), part(1))
    }
}

/// Multiply a polynomial by the complex conjugate of another on the imaginary axis, `w = jν`.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(w)`.
/// * `q` - Second polynomial, `q(w)`.
///
/// # Returns
///
/// Coefficients of `p(w) * q(-w)`, which is equal to `p(w) * conj(q(w))` for `w = jν`. Coefficients
/// that are lost to underflow are NaN, so that they are reported by the root finder.
fn conjugate_product(p: &Polynomial, q: &Polynomial) -> TrackedCoeffs {
    // The odd powers of q(-w) have the opposite sign.
    let mut product = TrackedCoeffs::zeros(p.coeffs().len() + q.coeffs().len());
    let mut has_terms = vec![false; product.values.len()];
    for (i, &a) in p.coeffs().iter().enumerate() {
        for (j, &b) in q.coeffs().iter().enumerate() {
            product.add(i + j, if j % 2 == 0 { a * b } else { -a * b });
            has_terms[i + j] |= a != 0.0 && b != 0.0;
        }
    }

    // A coefficient that has nonzero terms, but whose terms all underflow, would incorrectly be
    // treated as zero.
    for (i, has_terms) in has_terms.into_iter().enumerate() {
        if has_terms && product.magnitudes[i] < f64::MIN_POSITIVE {
            product.values[i] = f64::NAN;
        }
    }

    // Return the result.
    product
}

/// Compute the exponent of the geometric mean of the magnitudes of the roots of polynomials.
///
/// # Arguments
///
/// * `factors` - Factors whose roots to include.
///
/// # Returns
///
/// Exponent of the largest power of two that does not exceed the geometric mean of the magnitudes
/// of all the nonzero roots, or 0 if there are no nonzero roots.
fn mean_root_exponent<'a>(factors: impl Iterator<Item = &'a FrequencyFactor>) -> i32 {
    // Sum of log₂|r| over the nonzero roots, and the number of nonzero roots.
    let mut sum = 0.0;
    let mut count = 0.0;
    for FrequencyFactor { polynomial: p, .. } in factors {
        // The product of the magnitudes of the nonzero roots is the ratio of the magnitudes of the
        // lowest and highest nonzero coefficients.
        let mut nonzero = p.coeffs().iter().skip_while(|&&c| c == 0.0);
        if let (Some(lowest), Some(highest)) = (nonzero.next(), p.coeffs().last()) {
            sum += lowest.abs().log2() - highest.abs().log2();

            // Each remaining coefficient corresponds to one more nonzero root.
            count += nonzero.fold(0.0, |count, _| count + 1.0);
        }
    }

    // The mean of the logarithms is the logarithm of the geometric mean.
    if count == 0.0 {
        0
    } else {
        to_exponent(sum / count)
    }
}

/// Scale the variable of a polynomial, and factor out the magnitude of its coefficients.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(w)`.
/// * `variable_exponent` - Exponent of the scaling factor of the variable, `a`.
///
/// # Returns
///
/// * `scaled` - Polynomial, `q(v)`, whose largest coefficient has a magnitude between 1 and 2.
/// * `exponent` - Exponent of the magnitude, `k`.
///
/// These satisfy `p(2ᵃv) = 2ᵏ * q(v)`. Coefficients that are not zero but underflow are NaN, so
/// that they are reported by the root finder.
fn scale_polynomial(p: &Polynomial, variable_exponent: i32) -> (Polynomial, i32) {
    // Exponent of the largest scaled coefficient, cᵢ2ᵃⁱ.
    let exponent = max_term_exponent(p.coeffs(), variable_exponent);

    // Combine both scaling factors before applying them, since they can be very large.
    let coeffs = p
        .coeffs()
        .iter()
        .zip(0..)
        .map(|(&c, i)| {
            let scaled = mul_exp2(c, i * variable_exponent - exponent);
            if c != 0.0 && scaled.abs() < f64::MIN_POSITIVE {
                f64::NAN
            } else {
                scaled
            }
        })
        .collect();

    // Return the result.
    (Polynomial::from_vec(coeffs), exponent)
}

/// Multiply polynomials together while scaling them such that the product does not overflow.
///
/// # Arguments
///
/// * `factors` - Factors to multiply.
/// * `variable_exponent` - Exponent of the scaling factor of the variable.
///
/// # Returns
///
/// Scaled product and the exponent of its magnitude. See [`scale_polynomial`].
fn expand_scaled(factors: &[FrequencyFactor], variable_exponent: i32) -> (Polynomial, i32) {
    // Scale each factor before including it, and keep track of the magnitudes separately.
    let (product, exponent) =
        factors
            .iter()
            .fold((Polynomial::one(), 0), |(product, exponent), factor| {
                let (scaled, factor_exponent) =
                    scale_polynomial(&factor.polynomial, variable_exponent);
                (product * scaled, exponent + factor_exponent)
            });

    // The product of the scaled factors can have a different magnitude. The variable is already
    // scaled.
    let (product, product_exponent) = scale_polynomial(&product, 0);
    (product, exponent + product_exponent)
}

/// Scale the variable of a polynomial, and divide the polynomial by a power of two.
///
/// Unlike [`scale_polynomial`], coefficients that underflow are not marked as NaN.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(w)`.
/// * `variable_exponent` - Exponent of the scaling factor of the variable, `a`.
/// * `exponent` - Exponent of the magnitude to divide by, `k`.
///
/// # Returns
///
/// Scaled polynomial, `p(2ᵃv) / 2ᵏ`.
fn scale_coeffs(p: &Polynomial, variable_exponent: i32, exponent: i32) -> Polynomial {
    // Combine both scaling factors before applying them, since they can be very large.
    let coeffs = p
        .coeffs()
        .iter()
        .zip(0..)
        .map(|(&c, i)| mul_exp2(c, i * variable_exponent - exponent))
        .collect();

    // Return the result.
    Polynomial::from_vec(coeffs)
}

/// Compute the scale of the errors in the coefficients of a product of factors.
///
/// # Arguments
///
/// * `factors` - Factors that were multiplied.
/// * `variable_exponent` - Exponent of the scaling factor of the variable.
/// * `exponent` - Exponent of the magnitude of the product, as returned by [`expand_scaled`].
///
/// # Returns
///
/// Polynomial whose coefficients are the scale of the errors in the scaled product that is returned
/// by [`expand_scaled`] (see [`FrequencyFactor::error_scale`]).
fn error_scale(factors: &[FrequencyFactor], variable_exponent: i32, exponent: i32) -> Polynomial {
    // Product of the factors with all of their coefficients replaced by their magnitudes. This is
    // the scale of the rounding errors that are introduced by the multiplication itself.
    let mut magnitude = Polynomial::one();

    // Scale of the errors that are caused by the errors in the individual factors.
    let mut error = Polynomial::zero();

    // Exponent of the magnitude that has been factored out so far.
    let mut factored_out = 0;

    // Include one factor at a time.
    for factor in factors {
        // Scale the factor in the same way as for the product itself.
        let (scaled, factor_exponent) = scale_polynomial(&factor.polynomial, variable_exponent);
        let scaled = scaled.abs_coeffs();

        // The errors have to be scaled by the same amount as the factor.
        let scaled_error = scale_coeffs(&factor.error_scale, variable_exponent, factor_exponent);

        // Product rule, δ(pq) = δp * q + p * δq.
        error = error * &scaled + &magnitude * scaled_error;
        magnitude = magnitude * scaled;
        factored_out += factor_exponent;
    }

    // Add both types of errors, and convert them to the final scale of the product.
    scale_coeffs(&(error + magnitude), 0, exponent - factored_out)
}

/// End of the frequency range.
#[derive(Clone, Copy)]
enum End {
    /// Zero frequency, `ν = 0`.
    Zero,

    /// Maximum frequency, `ν = ∞`.
    Infinity,
}

/// Term that dominates a polynomial at one end of the frequency range, `mantissa * 2ᵏ * wⁱ`.
struct LeadingTerm {
    /// Power of the variable, `i`.
    power: usize,

    /// Coefficient, divided by `2ᵏ`.
    mantissa: f64,

    /// Exponent of the factor that the coefficient was divided by, `k`.
    exponent: i32,
}

impl LeadingTerm {
    /// Compute the base-2 logarithm of the magnitude of the coefficient.
    ///
    /// # Returns
    ///
    /// Logarithm. This cannot overflow or underflow.
    fn log2(&self) -> f64 {
        self.mantissa.abs().log2() + f64::from(self.exponent)
    }
}

/// Find the term that dominates a product of factors at one end of the frequency range.
///
/// This does not expand the product, since the coefficient of that term could overflow or underflow.
///
/// # Arguments
///
/// * `factors` - Factors.
/// * `end` - End of the frequency range.
///
/// # Returns
///
/// Dominant term, or `None` if any of the factors is the zero polynomial.
fn leading_term(factors: &[FrequencyFactor], end: End) -> Option<LeadingTerm> {
    // The dominant term of the product is the product of the dominant terms.
    let one = LeadingTerm {
        power: 0,
        mantissa: 1.0,
        exponent: 0,
    };
    factors.iter().try_fold(one, |term, factor| {
        // Lowest or highest power with a nonzero coefficient.
        let coeffs = factor.polynomial.coeffs();
        let power = match end {
            End::Zero => coeffs.iter().position(|&c| c != 0.0)?,
            End::Infinity => coeffs.iter().rposition(|&c| c != 0.0)?,
        };

        // Factor out the magnitudes before multiplying.
        let (a, a_exponent) = rescale_real(term.mantissa);
        let (b, b_exponent) = rescale_real(coeffs[power]);
        Some(LeadingTerm {
            power: term.power + power,
            mantissa: a * b,
            exponent: term.exponent + a_exponent + b_exponent,
        })
    })
}

/// Check whether a polynomial is even.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(x)`.
///
/// # Returns
///
/// `true` if the polynomial only has even powers, `false` otherwise.
fn is_even(p: &Polynomial) -> bool {
    p.coeffs().iter().skip(1).step_by(2).all(|&c| c == 0.0)
}

/// Check whether two polynomials have the same magnitude everywhere on the imaginary axis because
/// they are equal or mirror images of each other, up to their sign.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(w)`.
/// * `q` - Second polynomial, `q(w)`.
///
/// # Returns
///
/// `true` if `p(w) = ±q(w)` or `p(w) = ±q(-w)`, `false` otherwise.
fn has_same_magnitude(p: &Polynomial, q: &Polynomial) -> bool {
    // Compare the coefficients, with the signs of the even and odd powers of q multiplied by the
    // specified factors.
    #[allow(clippy::float_cmp)] // Only exact matches are guaranteed to have the same magnitude.
    let is_equal = |even: f64, odd: f64| {
        let signs = [even, odd].into_iter().cycle();
        let mut pairs = p.coeffs().iter().zip(q.coeffs()).zip(signs);
        pairs.all(|((&a, &b), sign)| a == sign * b)
    };

    // Check all combinations of signs.
    p.degree() == q.degree()
        && [(1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)]
            .into_iter()
            .any(|(even, odd)| is_equal(even, odd))
}

/// Get the values of the frequency response.
///
/// # Arguments
///
/// * `samples` - Samples of the frequency response.
///
/// # Returns
///
/// Value of each sample.
fn values(samples: &[FrequencySample]) -> Vec<Complex64> {
    samples.iter().map(|sample| sample.value).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{c, dtf, tf};
    use crate::transfer_function::rational::rational::Rational;
    use crate::transfer_function::time_domain::TimeDomain;
    use crate::transfer_function::zpk::zpk::Zpk;
    use numtest::*;

    /// G(s) = 4 / (s + 1)³ has crossovers at ω = √3 (phase) and ω = √(4²ᐟ³ - 1) (gain).
    #[test]
    fn test_margins_triple_pole() {
        let g = tf(&[4.0], &[1.0, 3.0, 3.0, 1.0]);
        let omega = (16.0_f64.cbrt() - 1.0).sqrt();
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 2.0, 13);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI - 3.0 * omega.atan(), 13);

        // The closed loop is unstable with 4 times the gain, so both margins change sign.
        let g = g * 4.0;
        let omega = (256.0_f64.cbrt() - 1.0).sqrt();
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.5, 13);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI - 3.0 * omega.atan(), 13);
        assert!(phase_margin(&g).unwrap() < 0.0);
    }

    #[test]
    fn test_margins_no_crossovers() {
        for g in [
            tf(&[0.5], &[1.0, 1.0]),
            tf(&[0.0], &[1.0, 1.0]),
            dtf(&[0.1], &[1.0, 0.0]),
        ] {
            assert_eq!(phase_margin(&g), Ok(f64::INFINITY));
        }
        for g in [
            tf(&[0.5], &[1.0, 1.0]),
            tf(&[0.0], &[1.0, 1.0]),
            tf(&[1.0], &[1.0, 1.0, 0.0]),
        ] {
            assert_eq!(gain_margin(&g), Ok(f64::INFINITY));
        }
    }

    /// G(s) = K(s + 1)² / s³ is conditionally stable: the only phase crossover is at ω = 1, where
    /// |G| = 2K, and the closed loop is stable for K > 0.5.
    #[test]
    fn test_gain_margin_conditionally_stable() {
        let g = tf(&[2.0, 4.0, 2.0], &[1.0, 0.0, 0.0, 0.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.25, 14);
        assert!(phase_margin(&g).unwrap() > 0.0);
    }

    /// The response is only on the negative real axis at the ends of the frequency range.
    #[test]
    fn test_gain_margin_endpoints() {
        // 2 / (s - 1) is -2 at ω = 0.
        assert_equal_to_decimal!(gain_margin(&tf(&[2.0], &[1.0, -1.0])).unwrap(), 0.5, 15);

        // -0.5(s + 1) / (s + 2) approaches -0.5 as ω → ∞.
        let g = tf(&[-0.5, -0.5], &[1.0, 2.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 2.0, 15);

        // 1 / (z - 0.5) is -2/3 at the Nyquist frequency.
        let g = dtf(&[1.0], &[1.0, -0.5]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.5, 15);
    }

    /// The response of 1 / s² is on the negative real axis at every frequency.
    #[test]
    fn test_margins_double_integrator() {
        let g = tf(&[1.0], &[1.0, 0.0, 0.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0, 15);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), 0.0, 15);
    }

    /// The response of G(s) = s² / (s² - 1)² is -u / (u + 1)², which peaks at -1/4 for u = 1.
    #[test]
    fn test_gain_margin_real_response() {
        let g = tf(&[1.0, 0.0, 0.0], &[1.0, 0.0, -2.0, 0.0, 1.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 4.0, 14);
    }

    /// The magnitude is one at every frequency.
    #[test]
    fn test_phase_margin_all_pass() {
        assert_equal_to_decimal!(phase_margin(&tf(&[1.0], &[1.0])).unwrap(), PI, 15);
        assert_equal_to_decimal!(phase_margin(&tf(&[-1.0], &[1.0])).unwrap(), 0.0, 15);

        // The phase of (1 - s) / (1 + s) approaches -180° as ω → ∞.
        let g = tf(&[-1.0, 1.0], &[1.0, 1.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), 0.0, 15);

        // The phase of (1 - s)(s + 3) / ((1 + s)(3 - s)) is -2(atan(ω) - atan(ω/3)), which has a
        // minimum of -60° at ω = √3.
        let g = tf(&[-1.0, -2.0, 3.0], &[-1.0, 2.0, 3.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), 2.0 * PI / 3.0, 14);

        // 1 / z has a phase of -180° at the Nyquist frequency.
        let g = dtf(&[1.0], &[1.0, 0.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), 0.0, 15);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0, 15);
    }

    /// Construct a discrete-time transfer function with a magnitude of one at every frequency.
    ///
    /// # Arguments
    ///
    /// * `poles` - Real poles, `a`.
    ///
    /// # Returns
    ///
    /// Product of `(1 - az) / (z - a)` over all of the poles, as the expanded polynomials and as
    /// zeros, poles, and a gain.
    ///
    /// # Panics
    ///
    /// If the transfer function is not valid.
    fn discrete_all_pass(poles: &[f64]) -> (TransferFunction<Rational>, TransferFunction<Zpk>) {
        // Multiply the sections.
        let one = TransferFunction::from_gain(1.0, TimeDomain::Discrete { sample_time: 0.1 });
        let rational = poles
            .iter()
            .fold(one.unwrap(), |g, &a| g * dtf(&[-a, 1.0], &[1.0, -a]));

        // The zeros are at 1/a, since 1 - az = -a(z - 1/a).
        let zpk = TransferFunction::from_zpk_discrete(
            poles.iter().map(|a| c(1.0 / a, 0.0)).collect(),
            poles.iter().map(|&a| c(a, 0.0)).collect(),
            poles.iter().map(|a| -a).product(),
            0.1,
        );
        (rational, zpk.unwrap())
    }

    /// Rounding errors in the coefficients, zeros, and poles must not hide that the magnitude is
    /// one at every frequency.
    #[test]
    fn test_phase_margin_discrete_all_pass() {
        for poles in [
            // The phase crosses ±180° between zero frequency and the Nyquist frequency.
            vec![-0.33, 0.11, -0.88, -0.89],
            vec![0.7, -0.45, 0.31, 0.83, -0.62, 0.09],
            // Slow poles, for which 1 - a is much less accurate than a itself.
            vec![0.9991, 0.9987],
            vec![0.9991, 0.9987, 0.9996, 0.9993],
        ] {
            let (rational, zpk) = discrete_all_pass(&poles);
            assert_equal_to_decimal!(phase_margin(&rational).unwrap(), 0.0, 6);
            assert_equal_to_decimal!(phase_margin(&zpk).unwrap(), 0.0, 6);
        }

        // Each section has a phase of -θ - 2atan(a sin(θ) / (1 - a cos(θ))), which is 0 at zero
        // frequency and -180° at the Nyquist frequency. The phase of a single section only reaches
        // ±180° at the Nyquist frequency.
        let (rational, zpk) = discrete_all_pass(&[0.9991]);
        assert_equal_to_decimal!(phase_margin(&rational).unwrap(), 0.0, 12);
        assert_equal_to_decimal!(phase_margin(&zpk).unwrap(), 0.0, 12);
    }

    /// The magnitude being almost one everywhere is not the same as it being exactly one.
    #[test]
    fn test_phase_margin_almost_all_pass() {
        let (rational, zpk) = discrete_all_pass(&[-0.33, 0.11, -0.88, -0.89]);
        for gain in [1.0 - 1e-9, 1.0 + 1e-9] {
            assert_eq!(phase_margin(&(&rational * gain)), Ok(f64::INFINITY));
            assert_eq!(phase_margin(&(&zpk * gain)), Ok(f64::INFINITY));
        }
    }

    #[test]
    fn test_error_scale() {
        // (w - 1)(w + 2) = w² + w - 2, where the error of the first factor is larger than usual.
        let factors = [
            FrequencyFactor {
                polynomial: Polynomial::from_descending(&[1.0, -1.0]),
                error_scale: Polynomial::from_descending(&[1.0, 8.0]),
            },
            FrequencyFactor::from_accurate(Polynomial::from_descending(&[1.0, 2.0])),
        ];

        // (w + 8)(w + 2) + (w + 1)(w + 2) from the factors, and (w + 1)(w + 2) from their product.
        let expected = Polynomial::from_descending(&[3.0, 16.0, 20.0]);
        assert_eq!(error_scale(&factors, 0, 0), expected);

        // Scaling the variable by 2 and factoring out 4.
        let expected = Polynomial::from_descending(&[3.0, 8.0, 5.0]);
        assert_eq!(error_scale(&factors, 1, 2), expected);
    }

    /// Zeros and poles on the imaginary axis are not phase crossovers.
    #[test]
    fn test_gain_margin_axis_roots() {
        // (s² + 3) / (s + 1)² and its inverse.
        let g = tf(&[1.0, 0.0, 3.0], &[1.0, 2.0, 1.0]);
        assert_eq!(gain_margin(&g), Ok(f64::INFINITY));
        let g = tf(&[1.0, 2.0, 1.0], &[1.0, 0.0, 3.0]);
        assert_eq!(gain_margin(&g), Ok(f64::INFINITY));
    }

    /// G(z) = K / (z(z - 1)) reaches the stability limit at K = 1, where the closed-loop poles are
    /// at ±60° on the unit circle.
    #[test]
    fn test_margins_discrete() {
        let g = dtf(&[0.5], &[1.0, -1.0, 0.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 2.0, 14);

        // |z - 1| = 2 sin(θ/2) = 0.5 and ∠G = -θ - (90° + θ/2).
        let theta = 2.0 * 0.25_f64.asin();
        let expected = PI / 2.0 - 1.5 * theta;
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), expected, 14);
    }

    /// Poles that are slow relative to the sample rate are clustered near z = 1. The margins should
    /// be (almost) the same as those of the equivalent continuous-time system, `K / (s + 1)ⁿ`.
    #[test]
    fn test_margins_slow_discrete_poles() {
        /// Construct a discrete-time transfer function with repeated poles at `s = -1 rad/s`.
        ///
        /// # Arguments
        ///
        /// * `n` - Number of poles.
        /// * `dc_gain` - DC gain.
        /// * `sample_time` - Sample time, `T` \[s\].
        ///
        /// # Returns
        ///
        /// Transfer function.
        ///
        /// # Panics
        ///
        /// If the transfer function is not valid.
        fn slow(n: usize, dc_gain: f64, sample_time: f64) -> TransferFunction<Zpk> {
            let pole = (-sample_time).exp();
            let gain = (0..n).fold(dc_gain, |gain, _| gain * (1.0 - pole));
            let poles = vec![c(pole, 0.0); n];
            TransferFunction::from_zpk_discrete(vec![], poles, gain, sample_time).unwrap()
        }

        // The continuous-time gain crossover is at ω = √(2²ᐟ⁵ - 1). Each pole contributes a phase
        // of -atan(ω), and sampling adds up to half a sample of phase lead or lag per pole.
        let omega = (2.0_f64.powf(0.4) - 1.0).sqrt();
        let expected = PI - 5.0 * omega.atan();
        assert_equal_to_decimal!(phase_margin(&slow(5, 2.0, 1e-3)).unwrap(), expected, 2);

        // The response is -0.5 at ω = 0, which is the phase crossover closest to a magnitude of 1.
        assert_equal_to_decimal!(gain_margin(&slow(5, -0.5, 1e-3)).unwrap(), 2.0, 10);
        assert_equal_to_decimal!(gain_margin(&slow(4, -0.5, 1e-4)).unwrap(), 2.0, 10);
    }

    /// The computed frequencies of zeros and poles on the imaginary axis are less accurate when
    /// they are close together, but they still are not phase crossovers.
    #[test]
    fn test_gain_margin_close_axis_roots() {
        // Scale the gain such that the magnitude is one at 0.3 rad/s.
        let zeros = vec![c(0.0, 1.005), c(0.0, -1.005), c(-0.1, 0.0)];
        let poles = vec![c(0.0, 1.0), c(0.0, -1.0), c(0.0, 1.01), c(0.0, -1.01)];
        let g = TransferFunction::from_zpk_continuous(zeros, poles, 1.0).unwrap();
        let g = &g * (1.0 / g.magnitude(0.3));
        assert_eq!(gain_margin(&g), Ok(f64::INFINITY));
        assert_eq!(gain_margin(&g.to_rational().unwrap()), Ok(f64::INFINITY));
    }

    /// The phase next to the poles of an undamped oscillator that is sampled quickly is very close
    /// to ±180°, but it still does not cross it.
    #[test]
    fn test_gain_margin_undamped_discrete() {
        for theta in [1e-1_f64, 1e-3, 1e-5] {
            let poles = vec![c(theta.cos(), theta.sin()), c(theta.cos(), -theta.sin())];
            let g = TransferFunction::from_zpk_discrete(vec![], poles, 1e-9, 1e-3).unwrap();
            assert_eq!(gain_margin(&g), Ok(f64::INFINITY));
        }
    }

    /// Rounding the coefficients moves zeros and poles slightly off the unit circle. The phase then
    /// passes through ±180° within a tiny frequency range, which used to be a phase crossover.
    #[test]
    fn test_gain_margin_unit_circle_roots_rational() {
        // 0.1z / ((z² + az + 1)(z + b)), whose gain margin used to be on the order of 1e-15.
        for (a, b) in [(1.6, 0.8), (0.8, 0.4), (-0.8, -0.4), (-0.1, -0.05)] {
            let pair = Polynomial::from_descending(&[1.0, a, 1.0]);
            let den = pair * Polynomial::from_descending(&[1.0, b]);
            let g = TransferFunction::from_num_den_discrete(
                Polynomial::from_descending(&[0.1, 0.0]),
                den,
                0.1,
            );
            assert_eq!(gain_margin(&g.unwrap()), Ok(f64::INFINITY));

            // The same system in zero-pole-gain form.
            let im = (1.0 - 0.25 * a * a).sqrt();
            let poles = vec![c(-0.5 * a, im), c(-0.5 * a, -im), c(-b, 0.0)];
            let g = TransferFunction::from_zpk_discrete(vec![c(0.0, 0.0)], poles, 0.1, 0.1);
            assert_eq!(gain_margin(&g.unwrap()), Ok(f64::INFINITY));
        }

        // 0.1(z² + az + 1)(z + b) / z³, whose gain margin used to be on the order of 1e16.
        for (a, b) in [(-1.1, 0.75), (-0.5, 0.3)] {
            let pair = Polynomial::from_descending(&[1.0, a, 1.0]);
            let num = pair * Polynomial::from_descending(&[0.1, 0.1 * b]);
            let den = Polynomial::from_descending(&[1.0, 0.0, 0.0, 0.0]);
            let g = TransferFunction::from_num_den_discrete(num, den, 0.1).unwrap();
            assert_eq!(gain_margin(&g), Ok(f64::INFINITY));
        }
    }

    /// The frequency response can be inaccurate over a wide range of frequencies, instead of only
    /// at a zero or pole. The phase crossovers in that range must still be found.
    #[test]
    fn test_gain_margin_inaccurate_crossover() {
        // Poles at s = -1, -1.5, -2, and -2.5 with a DC gain of 2, sampled every 0.3 ms.
        let poles = [1.0, 1.5, 2.0, 2.5].map(|a: f64| c((-a * 3e-4).exp(), 0.0));
        let gain = poles.iter().fold(2.0, |gain, pole| gain * (1.0 - pole.re));
        let g = TransferFunction::from_zpk_discrete(vec![], poles.to_vec(), gain, 3e-4).unwrap();
        let expected = gain_margin(&g).unwrap();
        assert_equal_to_decimal!(expected, 2.248, 3);
        assert_equal_to_decimal!(gain_margin(&g.to_rational().unwrap()).unwrap(), expected, 2);
    }

    /// A zero and pole at the same point on the imaginary axis are not a gain crossover.
    #[test]
    fn test_phase_margin_shared_axis_roots() {
        // K(s² + 2) / ((s² + 2)(s + 1))
        let axis = vec![c(0.0, 2.0_f64.sqrt()), c(0.0, -(2.0_f64.sqrt()))];
        let poles = [axis.clone(), vec![c(-1.0, 0.0)]].concat();
        let g = TransferFunction::from_zpk_continuous(axis, poles, 1.0).unwrap();

        // With K = 0.5, the magnitude is less than one at every frequency.
        let low = &g * 0.5;
        assert_eq!(phase_margin(&low), Ok(f64::INFINITY));
        assert_eq!(phase_margin(&low.to_rational().unwrap()), Ok(f64::INFINITY));

        // With K = 2, the only crossover is at ω = √3, where the phase is -60°.
        let high = &g * 2.0;
        let expected = 2.0 * PI / 3.0;
        assert_equal_to_decimal!(phase_margin(&high).unwrap(), expected, 13);
        let high = high.to_rational().unwrap();
        assert_equal_to_decimal!(phase_margin(&high).unwrap(), expected, 13);
    }

    /// The magnitude is very steep next to an undamped pole, but its crossovers must still be
    /// found.
    #[test]
    fn test_phase_margin_steep_crossover() {
        // K / (s²(s + 1.4)(s + 2.7)(s² + 31²)) with a magnitude much less than one near ω = 31. The
        // crossovers on both sides of the pole have almost the same frequency, where the phase is
        // -180° - atan(31/1.4) - atan(31/2.7), plus another -180° above the pole.
        let poles = [
            (0.0, 0.0),
            (0.0, 0.0),
            (-1.4, 0.0),
            (-2.7, 0.0),
            (0.0, 31.0),
            (0.0, -31.0),
        ];
        let poles = poles.map(|(re, im)| c(re, im)).to_vec();
        let g = TransferFunction::from_zpk_continuous(vec![], poles, 57.0).unwrap();
        let expected = PI - (31.0_f64 / 1.4).atan() - (31.0_f64 / 2.7).atan();
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), expected, 6);
    }

    /// Find the margins of `G(z) = K / (zᴺ(z - 1))` from its exact magnitude and phase.
    ///
    /// The magnitude is `K / (2 sin(θ/2))` and the phase is `-90° - (N + 1/2)θ`, where `θ = ωT`.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of samples of delay, `N`.
    /// * `gain` - Gain, `K`.
    ///
    /// # Returns
    ///
    /// * `gain_margin` - Gain margin.
    /// * `phase_margin` - Phase margin \[rad\].
    fn delayed_integrator_margins(n: u32, gain: f64) -> (f64, f64) {
        // The phase is -180° - 360°k at θ = (π/2 + 2πk) / (N + 1/2), and also at the Nyquist
        // frequency if N is even.
        let slope = f64::from(n) + 0.5;
        let nyquist = (n % 2 == 0).then_some(2.0 / gain);
        let gain_margin = (0..n)
            .map(|k| (PI / 2.0 + 2.0 * PI * f64::from(k)) / slope)
            .filter(|&theta| theta < PI)
            .map(|theta| 2.0 * (theta / 2.0).sin() / gain)
            .chain(nyquist)
            .min_by(|a, b| a.ln().abs().total_cmp(&b.ln().abs()))
            .unwrap();

        // The magnitude is one at θ = 2 asin(K/2).
        let theta = 2.0 * (gain / 2.0).asin();
        let phase_margin = Complex64::cis(PI / 2.0 - slope * theta).arg();
        (gain_margin, phase_margin)
    }

    /// The expanded polynomials are very inaccurate for long delays, but the margins must not be.
    #[test]
    fn test_margins_long_delay_zpk() {
        for n in [1, 10, 46, 60, 100, 150] {
            let mut poles = vec![c(0.0, 0.0); n as usize];
            poles.push(c(1.0, 0.0));
            let g = TransferFunction::from_zpk_discrete(vec![], poles, 0.9, 1.0).unwrap();
            let (expected_gain, expected_phase) = delayed_integrator_margins(n, 0.9);
            assert_equal_to_decimal!(gain_margin(&g).unwrap(), expected_gain, 11);
            assert_equal_to_decimal!(phase_margin(&g).unwrap(), expected_phase, 11);
        }
    }

    /// The coefficients in terms of `z` are accurate, even though those in terms of `w` are not.
    #[test]
    fn test_margins_long_delay_rational() {
        for n in [1, 10, 60, 80] {
            let mut den = vec![1.0, -1.0];
            den.resize(n as usize + 2, 0.0);
            let g = dtf(&[0.9], &den);
            let (expected_gain, expected_phase) = delayed_integrator_margins(n, 0.9);
            assert_equal_to_decimal!(gain_margin(&g).unwrap(), expected_gain, 11);
            assert_equal_to_decimal!(phase_margin(&g).unwrap(), expected_phase, 11);
        }
    }

    /// `G(s) = 1.02 * 2ⁿᐟ² / (s + 1)ⁿ` has a single gain crossover close to ω = 1.
    #[test]
    fn test_margins_high_order() {
        for n in [20_u32, 44, 50, 80] {
            let order = f64::from(n);
            let gain = 1.02 * (order / 2.0).exp2();
            let poles = vec![c(-1.0, 0.0); n as usize];
            let g = TransferFunction::from_zpk_continuous(vec![], poles, gain).unwrap();

            // |G| = K / (1 + ω²)ⁿᐟ² and ∠G = -n atan(ω).
            let omega = (gain.powf(2.0 / order) - 1.0).sqrt();
            let expected = (-Complex64::cis(-order * omega.atan())).arg();
            assert_equal_to_decimal!(phase_margin(&g).unwrap(), expected, 11);

            // The phase is -180° - 360°k at ω = tan((2k + 1)π/n).
            let expected = (0..n / 4)
                .map(|k| (f64::from(2 * k + 1) * PI / order).cos().powf(-order) / gain)
                .min_by(|a, b| a.ln().abs().total_cmp(&b.ln().abs()))
                .unwrap();
            assert_equal_to_decimal!(gain_margin(&g).unwrap(), expected, 10);
        }
    }

    /// The squared magnitude overflows, but the crossover is easy to find from the individual
    /// factors. All of these used to be an error.
    #[test]
    fn test_margins_overflow() {
        // 1e200 / (s + 1) has a gain crossover at ω = 1e200, where the phase is -90°.
        let g = tf(&[1e200], &[1.0, 1.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI / 2.0, 13);
        assert_eq!(gain_margin(&g), Ok(f64::INFINITY));

        // 1e160 / (s + 1)³ has a gain crossover at ω ≈ 1e160¹ᐟ³, where the phase is -270°.
        let g = tf(&[1e160], &[1.0, 3.0, 3.0, 1.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), -PI / 2.0, 13);
        assert!((gain_margin(&g).unwrap() / 8e-160 - 1.0).abs() < 1e-12);
    }

    /// The coefficients of the expanded polynomials underflow, but the individual factors are fine.
    #[test]
    fn test_margins_underflow() {
        // K / (z³³⁰(z - a)) with a gain of less than 1 at DC, so there is no gain crossover. Beyond
        // about 320 samples of delay, the gain margin used to be an error.
        let (a, gain) = (0.999, 0.0008);
        let mut poles = vec![c(0.0, 0.0); 330];
        poles.push(c(a, 0.0));
        let g = TransferFunction::from_zpk_discrete(vec![], poles, gain, 0.001).unwrap();
        assert_eq!(phase_margin(&g), Ok(f64::INFINITY));

        // Solve Nθ + ∠(eʲᶿ - a) = π for the first phase crossover by bisection. The
        // magnitude decreases with θ, so that is where the margin is closest to one.
        let factor = |theta: f64| Complex64::cis(theta) - a;
        let delay = 330.0;
        let (mut low, mut high) = (0.0, PI / delay);
        for _ in 0..100 {
            let mid = f64::midpoint(low, high);
            if delay * mid + factor(mid).arg() < PI {
                low = mid;
            } else {
                high = mid;
            }
        }
        let expected = factor(low).norm() / gain;
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), expected, 10);

        // 1 / ((s + a)²⁰(s + b)²⁰) with a = 1e-8 and b = 1e8 has a magnitude of 1 at DC, and is
        // smaller than that everywhere else.
        let mut poles = vec![c(-1e-8, 0.0); 20];
        poles.extend([c(-1e8, 0.0); 20]);
        let g = TransferFunction::from_zpk_continuous(vec![], poles.clone(), 1.0).unwrap();
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI, 12);

        // With a gain of 2¹⁰, the crossover is at ω = a (the other poles are negligible there), and
        // each of the slow poles contributes -45°. The total is -900°, which is the same as -180°.
        let g = TransferFunction::from_zpk_continuous(vec![], poles, 1024.0).unwrap();
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), 0.0, 11);
    }

    /// Crossovers that only touch the threshold must be found even if there are no hints.
    #[test]
    fn test_phase_margin_touching_without_hints() {
        // The magnitude of 2s / (s + 1)² is 2ω / (1 + ω²), which has a maximum of 1 at ω = 1, where
        // the phase is 0°.
        let zeros = vec![c(0.0, 0.0)];
        let poles = vec![c(-1.0, 0.0); 2];
        let g = TransferFunction::from_zpk_continuous(zeros, poles, 2.0).unwrap();
        let response = FrequencyResponse::new(&g);
        let scan = FrequencyScan::new(&g, &response.factors);
        assert_eq!(scan.find(Crossover::Gain, &[]).crossovers.len(), 1);

        // NaN coefficients cannot be solved for, which is what an overflow leads to.
        let p = Polynomial::constant(f64::NAN);
        let result = response.scan(&scan, Crossover::Gain, &p).unwrap();
        assert_eq!(result.crossovers.len(), 1);

        // Note: The magnitude is flat around its maximum, so the frequency (and with it the phase)
        // can only be determined to about √ε.
        assert!((result.crossovers[0].value - 1.0).norm() < 1e-7);
    }

    /// The roots of the expanded polynomial are too inaccurate for high orders to be used as hints,
    /// even though solving for them does not fail. This used to give an infinite phase margin.
    #[test]
    fn test_phase_margin_touching_high_order() {
        for m in [1_u8, 14, 16, 20, 30] {
            // The magnitude of 2ᵐsᵐ / (s + 1)²ᵐ is (2ω / (1 + ω²))ᵐ, which has a maximum of 1 at
            // ω = 1, where the phase is 0°.
            let n = usize::from(m);
            let (zeros, poles) = (vec![c(0.0, 0.0); n], vec![c(-1.0, 0.0); 2 * n]);
            let gain = f64::from(m).exp2();
            let g = TransferFunction::from_zpk_continuous(zeros, poles, gain).unwrap();
            assert_equal_to_decimal!(phase_margin(&g).unwrap().abs(), PI, 5);

            // Note: For m = 30, the rounding errors of the expanded coefficients change the magnitude
            // by about 1e-5, so they do not determine whether it reaches 1.
            if m <= 20 {
                let margin = phase_margin(&g.to_rational().unwrap()).unwrap();
                assert_equal_to_decimal!(margin.abs(), PI, 3);
            }

            // Multiplying by ((s - 1) / (s + 1))² adds 180° at ω = 1, so the response passes
            // through -1.
            let all_pass = TransferFunction::from_zpk_continuous(
                vec![c(1.0, 0.0); 2],
                vec![c(-1.0, 0.0); 2],
                1.0,
            );
            let g = g * all_pass.unwrap();
            assert_equal_to_decimal!(phase_margin(&g).unwrap(), 0.0, 5);
            assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0, 12);
        }
    }

    /// The scan relies on the zeros and poles, so it is not conclusive if they are completely wrong.
    /// This used to give an infinite phase margin, even though there is a gain crossover.
    #[test]
    fn test_margins_inaccurate_poles() {
        // Poles at -1, and complex pairs with magnitudes of 1e29, 1e-29, and 3e-29.
        let mut poles = vec![c(-1.0, 0.0)];
        for a in [1e29, 1e-29, 3e-29] {
            let im = 0.75_f64.sqrt() * a;
            poles.extend([c(-0.5 * a, im), c(-0.5 * a, -im)]);
        }

        // The margins are known if the poles are.
        let g = TransferFunction::from_zpk_continuous(vec![], poles, 1.0).unwrap();
        assert_equal_to_decimal!(phase_margin(&g).unwrap().abs(), PI, 12);
        assert!(gain_margin(&g).unwrap().is_finite());

        // They are not if the poles cannot be solved for.
        let g = g.to_rational().unwrap();
        assert_eq!(g.is_stable(), Err(RootsError::NoConvergence));
        assert_eq!(phase_margin(&g), Err(RootsError::NoConvergence));
        assert_eq!(gain_margin(&g), Err(RootsError::NoConvergence));
    }

    /// It is still an error if the scan cannot find the crossovers by itself.
    #[test]
    fn test_margins_inconclusive() {
        // |r|² overflows, so the factors themselves are not finite.
        let poles = vec![c(-1e200, 1e200), c(-1e200, -1e200)];
        let g = TransferFunction::from_zpk_continuous(vec![], poles, 1.0).unwrap();
        assert_eq!(phase_margin(&g), Err(RootsError::NonFinite));
        assert_eq!(gain_margin(&g), Err(RootsError::NonFinite));
    }

    /// A zero and a pole that share the DC point (or the Nyquist frequency) cancel there.
    #[test]
    fn test_margins_cancellation_at_endpoints() {
        // 2s / (s(s - 1)) = 2 / (s - 1) is equal to -2 at DC.
        let g = tf(&[2.0, 0.0], &[1.0, -1.0, 0.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.5, 15);
        let zeros = vec![c(0.0, 0.0)];
        let poles = vec![c(0.0, 0.0), c(1.0, 0.0)];
        let g = TransferFunction::from_zpk_continuous(zeros, poles, 2.0).unwrap();
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.5, 15);

        // (z - 1) / ((z - 1)(z - 1.5)) = 1 / (z - 1.5) is equal to -2 at DC.
        let g = dtf(&[1.0, -1.0], &[1.0, -2.5, 1.5]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.5, 14);
        let zeros = vec![c(1.0, 0.0)];
        let poles = vec![c(1.0, 0.0), c(1.5, 0.0)];
        let g = TransferFunction::from_zpk_discrete(zeros, poles, 1.0, 0.1).unwrap();
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.5, 15);

        // (z + 1) / ((z + 1)(z + 0.5)) = 1 / (z + 0.5) is equal to -2 at the Nyquist frequency.
        let zeros = vec![c(-1.0, 0.0)];
        let poles = vec![c(-1.0, 0.0), c(-0.5, 0.0)];
        let g = TransferFunction::from_zpk_discrete(zeros, poles, 1.0, 0.1).unwrap();
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 0.5, 15);

        // s / (s(s + 1)) = 1 / (s + 1) has a gain crossover at DC.
        let g = tf(&[1.0, 0.0], &[1.0, 1.0, 0.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI, 15);
    }

    /// Rounding errors in the zeros and poles must not hide that the response is real everywhere.
    #[test]
    fn test_gain_margin_real_response_rounding() {
        // 1.5a / (s² - a) is equal to -1 at ω = √(a/2).
        for i in 1..200 {
            let a = 0.01 * f64::from(i);
            let g = tf(&[1.5 * a], &[1.0, 0.0, -a]);
            assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0, 12);
            assert_equal_to_decimal!(gain_margin(&g.to_zpk().unwrap()).unwrap(), 1.0, 12);

            // The poles are not exactly symmetric if they are rounded differently.
            let pole = a.sqrt();
            let g = tf(&[1.5 * a], &[1.0, pole - a / pole, -a]);
            assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0, 12);
        }

        // K(z - r)(z - 1/r) / z = K(2cos(ωT) - r - 1/r) is equal to -1 at ωT = π/2.
        let r = 0.06;
        let zeros = vec![c(r, 0.0), c(1.0 / r, 0.0)];
        let gain = 1.0 / (r + 1.0 / r);
        let g = TransferFunction::from_zpk_discrete(zeros, vec![c(0.0, 0.0)], gain, 0.1).unwrap();
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0, 12);
    }

    /// A small phase that is not caused by rounding errors must not be treated as zero.
    #[test]
    fn test_gain_margin_almost_real_response() {
        // 1.5 / (s² + 1e-9s - 1) is only real at DC.
        let g = tf(&[1.5], &[1.0, 1e-9, -1.0]);
        assert_equal_to_decimal!(gain_margin(&g).unwrap(), 1.0 / 1.5, 12);
    }

    /// The gain crossovers can be arbitrarily far away from all the zeros and poles.
    #[test]
    fn test_phase_margin_distant_crossover() {
        // 1e-18 / (s(s + 1)³) has a gain crossover at ω = 1e-18.
        let g = tf(&[1e-18], &[1.0, 3.0, 3.0, 1.0, 0.0]);
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI / 2.0, 14);
        let poles = vec![c(0.0, 0.0), c(-1.0, 0.0), c(-1.0, 0.0), c(-1.0, 0.0)];
        let g = TransferFunction::from_zpk_continuous(vec![], poles, 1e-18).unwrap();
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI / 2.0, 14);

        // 1e20(s + 1)³ / s⁴ has a gain crossover at ω = 1e20.
        let zeros = vec![c(-1.0, 0.0); 3];
        let g = TransferFunction::from_zpk_continuous(zeros, vec![c(0.0, 0.0); 4], 1e20).unwrap();
        assert_equal_to_decimal!(phase_margin(&g).unwrap(), PI / 2.0, 14);

        // Ks / ((s + p₁)...(s + p₅)) has gain crossovers at ω ≈ 1e-13, where the phase is 90°, and
        // at ω ≈ (1e13 * p₁...p₅)¹ᐟ⁴, where it is close to 180°.
        let poles = [1.0, 1.3, 1.6, 1.9, 2.2];
        let gain = 1e13 * poles.iter().product::<f64>();
        let poles = poles.iter().map(|&p| c(-p, 0.0)).collect();
        let g = TransferFunction::from_zpk_continuous(vec![c(0.0, 0.0)], poles, gain).unwrap();
        let crossovers = FrequencyResponse::new(&g).at_gain_crossovers().unwrap();
        assert_eq!(crossovers.len(), 2);
        assert!((crossovers[0] - c(0.0, 1.0)).norm() < 1e-11);
    }

    /// The leading terms of the derivative of the magnitude cancel, except for rounding errors.
    #[test]
    fn test_gain_margin_real_response_cancelled_leading_coeff() {
        let poles = [
            -0.757_364_982_836_295_6,
            -1.320_367_356_112_832,
            -0.927_811_093_908_656_6,
            -1.077_805_607_806_679_8,
            0.901_384_538_635_754_4,
            1.109_404_429_671_602_8,
        ];
        let g = TransferFunction::from_zpk_discrete(
            vec![c(0.0, 0.0); 3],
            poles.iter().map(|&p| c(p, 0.0)).collect(),
            13.803_025_796_990_736,
            0.1,
        )
        .unwrap();

        // The poles are in reciprocal pairs, so z³ / D(z) is real on the unit circle.
        let margin = gain_margin(&g).unwrap();
        assert_equal_to_decimal!(margin, 0.714_170_480_8, 8);
        assert_equal_to_decimal!(margin, gain_margin(&g.to_rational().unwrap()).unwrap(), 8);
    }

    /// The squared magnitude of a complex pole or zero can underflow, which must not be treated as
    /// a pole or zero at the origin.
    #[test]
    fn test_gain_margin_tiny_complex_poles() {
        // G(0) = -x / (2x²) = -1 / (2x)
        let g = |x: f64| {
            TransferFunction::from_zpk_continuous(vec![], vec![c(-x, x), c(-x, -x)], -x).unwrap()
        };
        assert_equal_to_decimal!(gain_margin(&g(1e-150)).unwrap() / 1e-150, 2.0, 14);
        assert_eq!(gain_margin(&g(1e-170)), Err(RootsError::NonFinite));

        // In discrete time, this affects poles close to z = 1.
        let poles = vec![c(1.0, 1e-170), c(1.0, -1e-170)];
        let g = TransferFunction::from_zpk_discrete(vec![], poles, -1.0, 0.1).unwrap();
        assert_eq!(gain_margin(&g), Err(RootsError::NonFinite));
    }
}
