use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::c2d::discretization_method::DiscretizationMethod;
use crate::transfer_function::c2d::substitution::Substitution;
use crate::transfer_function::c2d::zero_order_hold::zero_order_hold;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function::TransferFunction;
use crate::transfer_function::transfer_function_error::TransferFunctionError;

/// Convert a continuous-time transfer function to discrete time.
///
/// This is also available as a method, [`TransferFunction::c2d`].
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - Continuous-time transfer function, `G(s)`.
/// * `sample_time` - Sample time, `T` \[s\].
/// * `method` - Discretization method.
///
/// # Returns
///
/// Discrete-time transfer function, `G(z)`, with the same representation.
///
/// # Errors
///
/// * [`TransferFunctionError::NotContinuous`] if `g` is already a discrete-time transfer function.
/// * [`TransferFunctionError::InvalidSampleTime`] if `sample_time` is not positive and finite.
/// * [`TransferFunctionError::InvalidPrewarpFrequency`] if the prewarp frequency is not between 0
///   and the Nyquist frequency.
/// * [`TransferFunctionError::Improper`] if `g` has more zeros than poles. This only applies to
///   [`DiscretizationMethod::ZeroOrderHold`].
/// * [`TransferFunctionError::NoConvergence`] if the zeros or poles have to be solved for, but the
///   solver does not converge. This only applies to [`DiscretizationMethod::ZeroOrderHold`].
/// * [`TransferFunctionError::NonFinite`] if the resulting transfer function, or an intermediate
///   result needed to compute it, overflows or is lost to underflow.
///
/// # Note
///
/// * Prefer [`Zpk`](crate::Zpk) if the poles are slow relative to the sample rate. All of the poles
///   are then close to `z = 1`, where the coefficients of a [`Rational`](crate::Rational) transfer
///   function do not determine them accurately.
/// * [`DiscretizationMethod::BackwardEuler`] and [`DiscretizationMethod::Tustin`] map one point in
///   the right half-plane to infinity (`s = 1/T` and `s = c`, respectively). If there is a pole at
///   exactly that point, the result can be improper.
/// * [`DiscretizationMethod::ZeroOrderHold`] solves for the zeros, and also for the poles of a
///   [`Rational`](crate::Rational) transfer function. These are subject to the limitations described
///   in [`Polynomial::roots`](crate::Polynomial::roots).
///
/// # Examples
///
/// ## Forward Euler Method
///
/// ```
/// use numtest::*;
///
/// use dynsys::{Complex64, DiscretizationMethod, TransferFunction, c2d};
///
/// // G(s) = 1 / (s + 1)
/// let pole = Complex64::new(-1.0, 0.0);
/// let g = TransferFunction::from_zpk_continuous(vec![], vec![pole], 1.0)?;
///
/// // The forward Euler method with T = 0.1 s gives G(z) = 0.1 / (z - 0.9).
/// let g_discrete = c2d(&g, 0.1, DiscretizationMethod::ForwardEuler)?;
///
/// // Check the gain and the pole.
/// assert_equal_to_decimal!(g_discrete.gain(), 0.1, 15);
/// assert_equal_to_decimal!(g_discrete.poles_ref()[0].re, 0.9, 15);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## Zero-Order Hold
///
/// ```
/// use numtest::*;
///
/// use dynsys::{Complex64, DiscretizationMethod, TransferFunction, c2d};
///
/// // Double integrator, G(s) = 1 / s²
/// let pole = Complex64::new(0.0, 0.0);
/// let g = TransferFunction::from_zpk_continuous(vec![], vec![pole, pole], 1.0)?;
///
/// // A zero-order hold with T = 0.1 s gives G(z) = (T²/2)(z + 1) / (z - 1)².
/// let g_discrete = c2d(&g, 0.1, DiscretizationMethod::ZeroOrderHold)?;
///
/// // Check the gain, the zero, and the poles.
/// assert_equal_to_decimal!(g_discrete.gain(), 0.005, 15);
/// assert_equal_to_decimal!(g_discrete.zeros_ref()[0].re, -1.0, 14);
/// assert_eq!(g_discrete.poles_ref(), [Complex64::new(1.0, 0.0); 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn c2d<B>(
    g: &TransferFunction<B>,
    sample_time: f64,
    method: DiscretizationMethod,
) -> Result<TransferFunction<B>, TransferFunctionError>
where
    B: TransferFunctionBackend,
{
    // The transfer function must be a function of s.
    if g.time_domain() != TimeDomain::Continuous {
        return Err(TransferFunctionError::NotContinuous);
    }

    // The sample time must be valid.
    TimeDomain::Discrete { sample_time }.validate()?;

    // Get the substitution for s. The zero-order hold is the only method that does not have one.
    let substitution = match method {
        DiscretizationMethod::ForwardEuler => Substitution::forward_euler(sample_time),
        DiscretizationMethod::BackwardEuler => Substitution::backward_euler(sample_time),
        DiscretizationMethod::Tustin { prewarp_frequency } => {
            Substitution::tustin(sample_time, prewarp_frequency)?
        }
        DiscretizationMethod::ZeroOrderHold => {
            // The poles have to be known, so this is always done in zero-pole-gain form.
            let discrete = zero_order_hold(&g.backend.to_zpk(Token)?, sample_time)?;
            return Ok(TransferFunction {
                backend: B::from_zpk(discrete, Token)?,
            });
        }
    };

    // Return the result.
    Ok(TransferFunction {
        backend: g.backend.substitute(&substitution, sample_time, Token)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::j;
    use crate::test_utils::{c, tf};
    use crate::transfer_function::polynomial::polynomial::Polynomial;
    use crate::transfer_function::rational::rational::Rational;
    use num_complex::Complex64;
    use numtest::*;

    /// Tustin's method without prewarping.
    const TUSTIN: DiscretizationMethod = DiscretizationMethod::Tustin {
        prewarp_frequency: None,
    };

    /// All of the methods that replace `s`.
    const METHODS: [DiscretizationMethod; 4] = [
        DiscretizationMethod::ForwardEuler,
        DiscretizationMethod::BackwardEuler,
        TUSTIN,
        DiscretizationMethod::Tustin {
            prewarp_frequency: Some(3.0),
        },
    ];

    /// Check that `G(z)` is equal to `G(s)` with `s` replaced by its approximation.
    ///
    /// # Arguments
    ///
    /// * `g` - Continuous-time transfer function, `G(s)`.
    /// * `method` - Discretization method.
    ///
    /// # Panics
    ///
    /// If the discrete-time transfer function is not as expected.
    fn check_substitution<B>(g: &TransferFunction<B>, method: DiscretizationMethod)
    where
        B: TransferFunctionBackend,
    {
        let sample_time = 0.2;
        let discrete = c2d(g, sample_time, method).unwrap();
        assert_eq!(discrete.time_domain(), TimeDomain::Discrete { sample_time });
        for z in [c(0.3, 0.4), c(-0.6, 1.1), c(2.0, 0.0), c(1.0, 0.1)] {
            let s = match method {
                DiscretizationMethod::ForwardEuler => (z - 1.0) / sample_time,
                DiscretizationMethod::BackwardEuler => (z - 1.0) / (sample_time * z),
                DiscretizationMethod::Tustin { prewarp_frequency } => {
                    let c = prewarp_frequency
                        .map_or(2.0 / sample_time, |w| w / (w * sample_time / 2.0).tan());
                    c * (z - 1.0) / (z + 1.0)
                }
                DiscretizationMethod::ZeroOrderHold => panic!("There is no substitution for s."),
            };
            let expected = g.eval(s);
            assert!((discrete.eval(z) - expected).norm() <= 1e-12 * expected.norm());
        }
    }

    #[test]
    fn test_c2d_substitution() {
        // Zeros, poles, and gain. These are strictly proper, biproper, and improper, and include
        // complex, repeated, and unstable poles.
        let systems: [(Vec<Complex64>, Vec<Complex64>, f64); 5] = [
            (vec![], vec![c(0.0, 0.0), c(0.0, 0.0)], 2.0),
            (vec![c(1.0, 0.0)], vec![-1.0 + 2.0 * j, -1.0 - 2.0 * j], 3.0),
            (vec![c(-4.0, 0.0)], vec![c(3.0, 0.0)], -0.5),
            (vec![3.0 * j, -3.0 * j], vec![c(-2.0, 0.0)], 1.5),
            (vec![], vec![], 7.0),
        ];
        for (zeros, poles, gain) in systems {
            let g = TransferFunction::from_zpk_continuous(zeros, poles, gain).unwrap();
            for method in METHODS {
                check_substitution(&g, method);
                check_substitution(&g.to_rational().unwrap(), method);
            }
        }
    }

    #[test]
    fn test_c2d_first_order() {
        // G(s) = 1 / (s + 1) with T = 0.1 s.
        let g = tf(&[1.0], &[1.0, 1.0]);
        let cases: [(DiscretizationMethod, &[f64], [f64; 2]); 3] = [
            // 0.1 / (z - 0.9)
            (DiscretizationMethod::ForwardEuler, &[0.1], [1.0, -0.9]),
            // 0.1z / (1.1z - 1)
            (
                DiscretizationMethod::BackwardEuler,
                &[0.1 / 1.1, 0.0],
                [1.0, -1.0 / 1.1],
            ),
            // (z + 1) / (21z - 19)
            (TUSTIN, &[1.0 / 21.0, 1.0 / 21.0], [1.0, -19.0 / 21.0]),
        ];
        for (method, num, den) in cases {
            let g = c2d(&g, 0.1, method).unwrap();
            let num = Polynomial::from_descending(num);
            assert_eq!(g.num_ref().degree(), num.degree());
            assert_arrays_equal_to_decimal!(g.num_ref().coeffs(), num.coeffs(), 15);
            assert_arrays_equal_to_decimal!(
                g.den_ref().coeffs(),
                Polynomial::from_descending(&den).coeffs(),
                15
            );
        }
    }

    /// Both representations should give the same result for a zero-order hold.
    #[test]
    fn test_c2d_zero_order_hold() {
        let method = DiscretizationMethod::ZeroOrderHold;

        // G(s) = 1 / (s + 1) gives (1 - e⁻ᵀ) / (z - e⁻ᵀ).
        let g = c2d(&tf(&[1.0], &[1.0, 1.0]), 0.1, method).unwrap();
        let pole = (-0.1_f64).exp();
        assert_arrays_equal_to_decimal!(g.num_ref().coeffs(), [1.0 - pole], 15);
        assert_arrays_equal_to_decimal!(g.den_ref().coeffs(), [-pole, 1.0], 15);

        // Higher-order system with a repeated pole and a complex pair.
        let g = tf(&[2.0, 1.0, 5.0], &[1.0, 4.0, 10.0, 12.0, 5.0]);
        let rational = c2d(&g, 0.5, method).unwrap();
        let zpk = c2d(&g.to_zpk().unwrap(), 0.5, method).unwrap();
        assert_eq!(
            rational.time_domain(),
            TimeDomain::Discrete { sample_time: 0.5 }
        );
        assert_equal_to_decimal!(rational.dc_gain(), 1.0, 12);
        for omega in [0.1, 1.0, 5.0] {
            let expected = zpk.frequency_response(omega);
            let error = (rational.frequency_response(omega) - expected).norm();
            assert!(error < 1e-12 * expected.norm());
        }

        // Improper and zero transfer functions.
        assert_eq!(
            c2d(&tf(&[1.0, 0.0], &[1.0]), 0.1, method),
            Err(TransferFunctionError::Improper)
        );
        let zero = c2d(&tf(&[0.0], &[1.0, 1.0]), 0.1, method).unwrap();
        assert!(zero.num_ref().is_zero());
    }

    /// The frequency response should be exact at the prewarp frequency.
    #[test]
    fn test_c2d_prewarp() {
        let g = tf(&[1.0, 2.0], &[1.0, 0.5, 9.0]);
        let omega = 3.0;
        let method = DiscretizationMethod::Tustin {
            prewarp_frequency: Some(omega),
        };
        let expected = g.frequency_response(omega);
        let error = |method| {
            let discrete = c2d(&g, 0.4, method).unwrap();
            (discrete.frequency_response(omega) - expected).norm()
        };
        assert!(error(method) < 1e-13);

        // This is not the case without prewarping.
        assert!(error(TUSTIN) > 1e-2);
    }

    #[test]
    fn test_c2d_stability() {
        // G(s) = 1 / (s + 30) is too fast for the forward Euler method with T = 0.1 s.
        let g = tf(&[1.0], &[1.0, 30.0]);
        let is_stable = |g, method| c2d(g, 0.1, method).unwrap().is_stable().unwrap();
        assert!(!is_stable(&g, DiscretizationMethod::ForwardEuler));
        assert!(is_stable(&g, DiscretizationMethod::BackwardEuler));
        assert!(is_stable(&g, TUSTIN));

        // G(s) = 1 / (s - 30) becomes stable with the backward Euler method.
        let g = tf(&[1.0], &[1.0, -30.0]);
        assert!(!is_stable(&g, DiscretizationMethod::ForwardEuler));
        assert!(is_stable(&g, DiscretizationMethod::BackwardEuler));
        assert!(!is_stable(&g, TUSTIN));
    }

    /// The DC gain should be preserved even if the poles are extremely slow.
    #[test]
    fn test_c2d_slow_poles() {
        let g =
            TransferFunction::from_zpk_continuous(vec![], vec![c(-1e-3, 0.0); 3], 2e-9).unwrap();
        for method in METHODS {
            let dc_gain = c2d(&g, 1e-3, method).unwrap().dc_gain();
            assert!((dc_gain - 2.0).abs() < 1e-8);
        }
    }

    /// A pole that is mapped to infinity leaves an improper transfer function.
    #[test]
    fn test_c2d_pole_at_infinity() {
        // G(s) = 1 / (s - 4) with c = 2/T = 4 gives G(z) = -(z + 1) / 8.
        let rational = c2d(&tf(&[1.0], &[1.0, -4.0]), 0.5, TUSTIN).unwrap();
        assert_eq!(rational.den_ref(), &Polynomial::one());
        assert_arrays_equal_to_decimal!(rational.num_ref().coeffs(), [-0.125, -0.125], 15);

        // Check the other representation.
        let g = TransferFunction::from_zpk_continuous(vec![], vec![c(4.0, 0.0)], 1.0).unwrap();
        let zpk = c2d(&g, 0.5, TUSTIN).unwrap();
        assert_eq!(zpk.poles_ref(), []);
        assert_eq!(zpk.zeros_ref(), [c(-1.0, 0.0)]);
        assert_equal_to_decimal!(zpk.gain(), -0.125, 15);
    }

    #[test]
    fn test_c2d_zero() {
        let g = tf(&[0.0], &[1.0, 1.0]);
        for method in METHODS {
            assert!(c2d(&g, 0.1, method).unwrap().num_ref().is_zero());
            let zpk = c2d(&g.to_zpk().unwrap(), 0.1, method).unwrap();
            assert_eq!(zpk.num(), Polynomial::zero());
        }
    }

    #[test]
    fn test_c2d_errors() {
        let g = tf(&[1.0], &[1.0, 1.0]);

        // Invalid sample times.
        for sample_time in [0.0, -0.1, f64::INFINITY, f64::NAN] {
            for method in METHODS {
                assert_eq!(
                    c2d(&g, sample_time, method),
                    Err(TransferFunctionError::InvalidSampleTime)
                );
            }
        }

        // Prewarp frequency above the Nyquist frequency.
        let method = DiscretizationMethod::Tustin {
            prewarp_frequency: Some(40.0),
        };
        assert_eq!(
            c2d(&g, 0.1, method),
            Err(TransferFunctionError::InvalidPrewarpFrequency)
        );

        // Already in discrete time.
        let time_domain = TimeDomain::Discrete { sample_time: 0.1 };
        let g = TransferFunction::<Rational>::from_gain(1.0, time_domain).unwrap();
        assert_eq!(
            c2d(&g, 0.1, TUSTIN),
            Err(TransferFunctionError::NotContinuous)
        );
    }
}
