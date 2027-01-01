use crate::transfer_function::frequency_response::frequency_factors::FrequencyFactor;
use crate::transfer_function::numerics::rescale::{rescale, rescale_real};
use crate::transfer_function::numerics::underflow::{checked_norm_sqr, is_lost_to_underflow};
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::rational::rational::Rational;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function::TransferFunction;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::zpk::Zpk;
use num_complex::Complex64;

impl TransferFunction<Zpk> {
    /// Convert to a ratio of polynomials.
    ///
    /// # Returns
    ///
    /// Equivalent transfer function, represented by [`Rational`].
    ///
    /// # Errors
    ///
    /// * [`TransferFunctionError::NonFinite`] if the polynomial coefficients overflow, or if the
    ///   lowest nonzero coefficient of either polynomial underflows. The latter would otherwise
    ///   move zeros or poles to the origin, which can make a stable system unstable.
    ///
    /// # Note
    ///
    /// This can lose a significant amount of accuracy for high-order systems.
    ///
    /// # Example
    ///
    /// ```
    /// use dynsys::{Complex64, Polynomial, TransferFunction};
    ///
    /// // 5(s + 1) / ((s + 2)(s + 3)) = (5s + 5) / (s² + 5s + 6)
    /// let g = TransferFunction::from_zpk_continuous(
    ///     vec![Complex64::new(-1.0, 0.0)],
    ///     vec![Complex64::new(-2.0, 0.0), Complex64::new(-3.0, 0.0)],
    ///     5.0,
    /// )?
    /// .to_rational()?;
    ///
    /// // Get the numerator and denominator.
    /// assert_eq!(g.num_ref(), &Polynomial::from_descending(&[5.0, 5.0]));
    /// assert_eq!(g.den_ref(), &Polynomial::from_descending(&[1.0, 5.0, 6.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_rational(&self) -> Result<TransferFunction<Rational>, TransferFunctionError> {
        TransferFunction::from_num_den(self.num(), self.den(), self.time_domain())
    }
}

impl TransferFunction<Rational> {
    /// Convert to zero-pole-gain form.
    ///
    /// # Returns
    ///
    /// Equivalent transfer function, represented by [`Zpk`]. If the transfer function is zero
    /// everywhere, this has no zeros and a gain of zero.
    ///
    /// # Errors
    ///
    /// See [`Polynomial::roots`].
    ///
    /// # Note
    ///
    /// The zeros and poles are subject to the limitations described in [`Polynomial::roots`]. In
    /// particular, repeated zeros and poles are not computed accurately.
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
    /// // Convert to zero-pole-gain form, which has a gain of 3 and a pole at -2.
    /// let zpk = g.to_zpk()?;
    ///
    /// // Get the gain of the zero-pole-gain form.
    /// assert_equal_to_decimal!(zpk.gain(), 3.0, 15);
    /// assert!((zpk.poles_ref()[0] + 2.0).norm() < 1e-14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_zpk(&self) -> Result<TransferFunction<Zpk>, RootsError> {
        // The zeros are undefined if the transfer function is zero everywhere, so leave them out.
        let zeros = if self.num_ref().is_zero() {
            Vec::new()
        } else {
            self.zeros()?
        };

        // Solve for the poles, and convert any error.
        TransferFunction::from_zpk(zeros, self.poles()?, self.gain(), self.time_domain()).map_err(
            |e| match e {
                // The computed roots are conjugate pairs unless the eigenvalue solver failed.
                TransferFunctionError::UnpairedComplexRoot => RootsError::NoConvergence,
                _ => RootsError::NonFinite,
            },
        )
    }
}

/// Expand a polynomial in factored form, `k(x - r₁)...(x - rₙ)`, and check for underflow.
///
/// The lowest nonzero coefficient is the product of the gain and all the nonzero roots (up to its
/// sign). If it underflows, some of the roots move to zero, or are at least very inaccurate. Unlike
/// an overflow, this would go unnoticed, since all of the coefficients are still finite.
///
/// # Arguments
///
/// * `gain` - Gain, `k`.
/// * `roots` - Roots (complex roots must be in exact conjugate pairs).
///
/// # Returns
///
/// Expanded polynomial. If its lowest nonzero coefficient is lost to underflow, that coefficient is
/// NaN, so that the result is not finite (as it is for an overflow).
pub(super) fn expand_factored(gain: f64, roots: &[Complex64]) -> Polynomial {
    // Expand the polynomial. There is nothing to lose if it is zero everywhere.
    let expanded = polynomial_from_roots(roots) * gain;
    if gain == 0.0 {
        return expanded;
    }

    // Magnitude of the product of the gain and all the nonzero roots, mantissa * 2ᵏ. The exponent
    // is kept separate, so this cannot overflow or underflow.
    let nonzero = roots.iter().filter(|&&root| root != Complex64::ZERO);
    let (mantissa, exponent) = nonzero.fold((gain.abs(), 0), |(mantissa, exponent), &root| {
        // Rescale each root before computing its magnitude, since that can underflow too.
        let (root, root_exponent) = rescale(root);
        let (mantissa, shift) = rescale_real(mantissa);
        (mantissa * root.norm(), exponent + root_exponent + shift)
    });

    // Each root at zero contributes a factor of x, so the lowest nonzero coefficient comes after as
    // many zero coefficients as there are roots at zero.
    let lowest = roots
        .iter()
        .filter(|&&root| root == Complex64::ZERO)
        .count();
    let mut coeffs = expanded.coeffs().to_vec();

    // Compare the actual coefficient to the product. It is too small if it underflowed.
    //  --> Note: This also detects a loss of accuracy due to a subnormal intermediate result. A
    //      subnormal coefficient by itself is fine, as long as it is accurate.
    if is_lost_to_underflow(coeffs[lowest].abs(), &[(mantissa, exponent)]) {
        coeffs[lowest] = f64::NAN;
    }

    // Return the result.
    Polynomial::from_vec(coeffs)
}

/// Construct the monic real polynomial with the specified root (and its conjugate, if any).
///
/// # Arguments
///
/// * `root` - Root, `r`.
///
/// # Returns
///
/// `x - r` for a real root, and `(x - r)(x - r*)` for a complex one. If the constant term is lost
/// to underflow, it is NaN (see [`expand_factored`]).
pub(super) fn real_factor(root: Complex64) -> Polynomial {
    if root.im == 0.0 {
        expand_factored(1.0, &[root])
    } else {
        expand_factored(1.0, &[root, root.conj()])
    }
}

/// Construct the monic polynomial with the specified roots.
///
/// # Arguments
///
/// * `roots` - Roots (complex roots must be in exact conjugate pairs).
///
/// # Returns
///
/// Monic polynomial with the specified roots.
///
/// # Note
///
/// The coefficients can underflow. This is not a problem if they are only used where the lost terms
/// are negligible, or if the roots are refined afterwards. Otherwise, use [`expand_factored`].
pub(super) fn polynomial_from_roots(roots: &[Complex64]) -> Polynomial {
    roots
        .iter()
        .filter(|root| root.im >= 0.0) // Each conjugate pair is handled by one of its roots.
        .fold(Polynomial::one(), |p, root| {
            // Real factor for the root (and its conjugate, if any).
            let factor = if root.im == 0.0 {
                Polynomial::from_descending(&[1.0, -root.re])
            } else {
                Polynomial::from_descending(&[1.0, -2.0 * root.re, root.norm_sqr()])
            };

            // Include the factor in the product.
            p * factor
        })
}

/// Construct the factors of a monic polynomial with the specified roots, in terms of the variable
/// that is used for the frequency response (see [`FrequencyFactors`]).
///
/// In discrete time, the bilinear transform is applied to each root separately. Expanding the
/// polynomial in `z` first would lose the information about poles close to `z = 1`, since its
/// coefficients cancel almost completely there. With the individual roots, the only cancellation is
/// in `1 - r`, which is computed (almost) exactly.
///
/// # Arguments
///
/// * `roots` - Roots, `r` (complex roots must be in exact conjugate pairs).
/// * `order` - Power of `1 - w` that the polynomial is multiplied by in discrete time. This must be
///   at least the number of roots.
/// * `time_domain` - Time domain.
///
/// # Returns
///
/// Factors with real coefficients, as polynomials in `w`. Their error scales include the effect of
/// rounding the roots. A nonzero coefficient that is lost to underflow is NaN.
///
/// [`FrequencyFactors`]: crate::transfer_function::frequency_response::frequency_factors::FrequencyFactors
pub(super) fn frequency_factors_from_roots(
    roots: &[Complex64],
    order: usize,
    time_domain: TimeDomain,
) -> Vec<FrequencyFactor> {
    /// Largest value of `2|1 - |r|²|` for a complex root to be considered on the unit circle.
    const UNIT_CIRCLE_TOL: f64 = 8.0 * f64::EPSILON;

    // Each conjugate pair is handled by one of its roots.
    let unique_roots = roots.iter().filter(|root| root.im >= 0.0);

    match time_domain {
        // The variable is w = s, so the factors are the same as those in s.
        TimeDomain::Continuous => unique_roots
            .map(|&root| {
                // Note: The constant term is NaN if it underflows, so that it is reported by the
                // root finder. It would otherwise look like there is a root at zero.
                FrequencyFactor::from_accurate(real_factor(root))
            })
            .collect(),

        // Substituting z = (1 + w) / (1 - w) and multiplying by 1 - w gives
        // (z - r)(1 - w) = (1 - r) + (1 + r)w.
        TimeDomain::Discrete { .. } => {
            let mut factors: Vec<FrequencyFactor> = unique_roots
                .map(|root| {
                    // Both of these are real for a real root.
                    let (a0, a1) = (1.0 - root, 1.0 + root);

                    // Scale of the errors in a₀ and a₁. The subtraction itself is accurate, but the
                    // rounding error in r stays the same even if 1 - r is much smaller than r.
                    let error = 1.0 + root.norm();

                    if root.im == 0.0 {
                        FrequencyFactor {
                            polynomial: Polynomial::from_ascending(&[a0.re, a1.re]),
                            error_scale: Polynomial::from_ascending(&[error, error]),
                        }
                    } else {
                        // Multiply by the complex conjugate, |a₀ + a₁w|² for real w.
                        let mut middle = 2.0 * (a0.re * a1.re + a0.im * a1.im);

                        // This is equal to 2(1 - |r|²), so it is zero for a root on the unit
                        // circle. The rounding errors in r itself mean that this is generally not
                        // exact.
                        if middle.abs() <= UNIT_CIRCLE_TOL {
                            middle = 0.0;
                        }

                        // An error of δ in both a₀ and a₁ changes |a₀|² by up to about 2|a₀|δ, the
                        // middle coefficient by 2(|a₀| + |a₁|)δ, and |a₁|² by 2|a₁|δ.
                        let (e0, e1) = (2.0 * a0.norm() * error, 2.0 * a1.norm() * error);

                        // Note: As in continuous time, a coefficient that underflows is NaN.
                        FrequencyFactor {
                            polynomial: Polynomial::from_ascending(&[
                                checked_norm_sqr(a0),
                                middle,
                                checked_norm_sqr(a1),
                            ]),
                            error_scale: Polynomial::from_ascending(&[e0, e0 + e1, e1]),
                        }
                    }
                })
                .collect();

            // Each root used up one factor of 1 - w, so include the remaining ones.
            factors.resize(
                factors.len() + order - roots.len(),
                FrequencyFactor::from_accurate(Polynomial::from_ascending(&[1.0, -1.0])),
            );
            factors
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;
    use numtest::*;

    #[test]
    fn test_to_rational() {
        // 3(s + 4) / ((s² + 2s + 5)(s + 1)) = (3s + 12) / (s³ + 3s² + 7s + 5)
        let g = TransferFunction::from_zpk_discrete(
            vec![c(-4.0, 0.0)],
            vec![c(-1.0, -2.0), c(-1.0, 0.0), c(-1.0, 2.0)],
            3.0,
            0.1,
        )
        .unwrap()
        .to_rational()
        .unwrap();
        assert_eq!(g.num_ref(), &Polynomial::from_descending(&[3.0, 12.0]));
        assert_eq!(
            g.den_ref(),
            &Polynomial::from_descending(&[1.0, 3.0, 7.0, 5.0])
        );
        assert_eq!(g.time_domain(), TimeDomain::Discrete { sample_time: 0.1 });
    }

    #[test]
    fn test_to_rational_overflow() {
        let g = TransferFunction::from_zpk_continuous(vec![], vec![c(1e200, 0.0); 2], 1.0).unwrap();
        assert_eq!(g.to_rational(), Err(TransferFunctionError::NonFinite));
    }

    /// Roots must not silently move to the origin because the constant term underflows.
    #[test]
    fn test_to_rational_underflow() {
        let pair = |a: f64| vec![c(-a, a), c(-a, -a)];
        let zpk = |zeros: Vec<_>, poles: Vec<_>, gain: f64| {
            TransferFunction::from_zpk_continuous(zeros, poles, gain).unwrap()
        };

        // The system is stable with a DC gain of 1e-300 / 2e-340 = 5e39, but |r|² = 2e-340 is not
        // representable. The denominator used to be s² + 2e-170s, which is unstable.
        let g = zpk(vec![], pair(1e-170), 1e-300);
        assert_eq!(g.is_stable(), Ok(true));
        assert_eq!(g.to_rational(), Err(TransferFunctionError::NonFinite));
        assert!(g.den().coeffs()[0].is_nan());

        // The same can happen for zeros, for the product of several factors, if there are also
        // poles at the origin, if the constant term is subnormal, and because of the gain.
        for g in [
            zpk(pair(1e-170), vec![], 1.0),
            zpk(vec![], vec![c(-1e-200, 0.0); 2], 1.0),
            zpk(
                vec![],
                vec![c(-1e-200, 0.0), c(0.0, 0.0), c(-1e-200, 0.0)],
                1.0,
            ),
            zpk(vec![], pair(1e-161), 1.0),
            zpk(vec![c(-1e-200, 0.0)], vec![c(-1.0, 0.0)], 1e-200),
        ] {
            assert_eq!(g.to_rational(), Err(TransferFunctionError::NonFinite));
        }

        // Small coefficients that are still accurate are not a problem.
        for g in [
            zpk(vec![], pair(1e-150), 1.0),
            zpk(vec![], vec![c(-1e-310, 0.0)], 1.0),
            zpk(vec![], vec![c(0.0, 0.0), c(-1.0, 0.0)], 1e-310),
            zpk(vec![c(-1e-200, 0.0); 2], vec![c(-1.0, 0.0)], 0.0),
        ] {
            assert!(g.to_rational().is_ok());
        }
    }

    /// Both forms should have the same frequency response, including after a round trip.
    #[test]
    fn test_round_trip() {
        let tf = TransferFunction::from_num_den_continuous(
            Polynomial::from_descending(&[2.0, 6.0, 10.0]),
            Polynomial::from_descending(&[4.0, 3.0, 7.0, 5.0, 1.0]),
        )
        .unwrap();
        let zpk = tf.to_zpk().unwrap();
        assert_equal_to_decimal!(zpk.gain(), 0.5, 15);
        assert_eq!((zpk.zeros_ref().len(), zpk.poles_ref().len()), (2, 4));
        let round_trip = zpk.to_rational().unwrap();
        for omega in [0.0, 0.1, 1.0, 10.0] {
            let expected = tf.frequency_response(omega);
            for actual in [
                zpk.frequency_response(omega),
                round_trip.frequency_response(omega),
            ] {
                assert!((actual - expected).norm() < 1e-13 * expected.norm());
            }
        }
    }

    #[test]
    fn test_zero_transfer_function() {
        let zpk = TransferFunction::from_num_den_continuous(
            Polynomial::zero(),
            Polynomial::from_descending(&[1.0, 2.0]),
        )
        .unwrap()
        .to_zpk()
        .unwrap();
        assert_eq!(zpk.zeros_ref(), []);
        assert_eq!(zpk.poles_ref().len(), 1);
        assert_equal_to_decimal!(zpk.gain(), 0.0, 15);
        assert!(zpk.to_rational().unwrap().num_ref().is_zero());
    }
}
