use crate::transfer_function::numerics::underflow::{checked_product, checked_quotient};
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::solve_sum::{FactoredPolynomial, solve_sum};
use crate::transfer_function::zpk::zpk::Zpk;
use num_complex::Complex64;

/// Connect a transfer function in a negative feedback loop around another one.
///
/// # Arguments
///
/// * `g` - Transfer function in the forward path, `G`.
/// * `h` - Transfer function in the feedback path, `H`.
///
/// # Returns
///
/// Closed-loop transfer function, `G / (1 + GH)`.
///
/// # Errors
///
/// * [`TransferFunctionError::ZeroDenominator`] if `1 + GH = 0` everywhere (to within rounding
///   errors).
/// * [`TransferFunctionError::NonFinite`] if the result, or a polynomial needed to compute it, has
///   non-finite values, or if the gain of the result underflows.
/// * [`TransferFunctionError::NoConvergence`] if the closed-loop poles cannot be solved for.
pub(super) fn feedback(g: &Zpk, h: &Zpk) -> Result<Zpk, TransferFunctionError> {
    // The closed-loop zeros are the zeros of G and the poles of H.
    let zeros = concat(&g.zeros, &h.poles);

    // If either gain is zero, the closed-loop denominator is D_G D_H, so its roots are already
    // known exactly.
    if g.gain == 0.0 || h.gain == 0.0 {
        let poles = concat(&g.poles, &h.poles);
        return Ok(Zpk::from_parts(zeros, poles, g.gain, g.time_domain));
    }

    // If the product of the gains underflows, N_G N_H would silently disappear from the closed-loop
    // denominator.
    let gain = checked_product(g.gain, h.gain);
    if !gain.is_finite() {
        return Err(TransferFunctionError::NonFinite);
    }

    // The zeros are already known, so only the poles have to be solved for. They are the roots of
    // the closed-loop denominator, D_G D_H + N_G N_H, which is not necessarily monic.
    let solution = solve_sum(
        &FactoredPolynomial {
            gain: 1.0,
            roots: concat(&g.poles, &h.poles),
        },
        &FactoredPolynomial {
            gain,
            roots: concat(&g.zeros, &h.zeros),
        },
        g.time_domain,
    )?;

    // The closed loop is undefined if 1 + GH = 0 everywhere.
    let Some((poles, leading)) = solution else {
        return Err(TransferFunctionError::ZeroDenominator);
    };

    // Normalize the gain, since the closed-loop denominator is not necessarily monic.
    //  --> Note: A large leading coefficient can make the gain underflow, in which case the closed
    //      loop would be zero everywhere. The checked quotient is NaN instead, which is reported as
    //      an error.
    let gain = checked_quotient(g.gain, leading);

    // Return the result.
    Zpk::from_solved(zeros, poles, gain, g.time_domain)
}

/// Connect two transfer functions in parallel.
///
/// # Arguments
///
/// * `g` - First transfer function, `G`.
/// * `h` - Second transfer function, `H`.
///
/// # Returns
///
/// Sum of the transfer functions. If it is zero everywhere, it has no zeros and a gain of zero. If
/// only one of the transfer functions is zero everywhere, the zeros are known exactly.
///
/// # Panics
///
/// If the zeros of the sum cannot be computed.
pub(super) fn parallel(g: &Zpk, h: &Zpk) -> Zpk {
    // Keep shared poles as is, instead of duplicating all of them. Their order does not matter.
    let has_same_poles = has_same_roots(&g.poles, &h.poles);
    let poles = if has_same_poles {
        g.poles.clone()
    } else {
        concat(&g.poles, &h.poles)
    };

    // Terms of the numerator of the sum, which is N_G + N_H if the poles are shared, and
    // N_G D_H + N_H D_G otherwise.
    let term = |a: &Zpk, b: &Zpk| FactoredPolynomial {
        gain: a.gain,
        roots: if has_same_poles {
            a.zeros.clone()
        } else {
            concat(&a.zeros, &b.poles)
        },
    };

    // If one of the transfer functions is zero everywhere, the zeros are already known exactly. Any
    // poles that it adds must have matching zeros, so that the value of the sum does not change.
    let known = match (g.gain == 0.0, h.gain == 0.0) {
        (true, true) => Some((Vec::new(), 0.0)),
        (false, true) => Some((term(g, h).roots, g.gain)),
        (true, false) => Some((term(h, g).roots, h.gain)),
        (false, false) => None,
    };
    if let Some((zeros, gain)) = known {
        return Zpk::from_parts(zeros, poles, gain, g.time_domain);
    }

    // The poles are already known, so only the zeros have to be solved for. The sum has no zeros if
    // it is zero everywhere.
    //  --> Note: The operators cannot return an error, so a failure to solve for the zeros has to
    //      panic.
    solve_sum(&term(g, h), &term(h, g), g.time_domain)
        .map(Option::unwrap_or_default)
        .and_then(|(zeros, gain)| Zpk::from_solved(zeros, poles, gain, g.time_domain))
        .unwrap_or_else(|e| panic!("Failed to compute the zeros of the sum: {e}."))
}

/// Connect two transfer functions in series.
///
/// # Arguments
///
/// * `g` - First transfer function, `G`.
/// * `h` - Second transfer function, `H`.
///
/// # Returns
///
/// Product of the transfer functions.
///
/// # Panics
///
/// If the product has non-finite values, or if its gain underflows.
pub(super) fn series(g: &Zpk, h: &Zpk) -> Zpk {
    // Combine the zeros and poles without cancelling matching ones.
    //  --> Note: If the product of two nonzero gains underflows, the result would be zero
    //      everywhere, even if the zeros and poles make up for the small gain. The checked product
    //      is NaN in that case, so that it is reported in the same way as an overflow.
    Zpk::from_parts(
        concat(&g.zeros, &h.zeros),
        concat(&g.poles, &h.poles),
        checked_product(g.gain, h.gain),
        g.time_domain,
    )
}

/// Multiply a transfer function by a scalar.
///
/// # Arguments
///
/// * `g` - Transfer function, `G`.
/// * `k` - Scalar, `k`.
///
/// # Returns
///
/// Scaled transfer function.
///
/// # Panics
///
/// If `k` is not finite, the result has non-finite values, or its gain underflows.
pub(super) fn scale(g: &Zpk, k: f64) -> Zpk {
    // Note: As in `series`, the gain must not silently become zero.
    let gain = checked_product(g.gain, k);
    Zpk::from_parts(g.zeros.clone(), g.poles.clone(), gain, g.time_domain)
}

/// Concatenate two sets of roots.
///
/// # Arguments
///
/// * `a` - First set of roots.
/// * `b` - Second set of roots.
///
/// # Returns
///
/// Roots in `a`, followed by those in `b`.
fn concat(a: &[Complex64], b: &[Complex64]) -> Vec<Complex64> {
    [a, b].concat()
}

/// Check whether two sets of roots are the same, regardless of their order.
///
/// # Arguments
///
/// * `a` - First set of roots.
/// * `b` - Second set of roots.
///
/// # Returns
///
/// `true` if each root occurs the same number of times in both sets, `false` otherwise.
fn has_same_roots(a: &[Complex64], b: &[Complex64]) -> bool {
    // Match each root in a with a root in b that has not been matched yet.
    //  --> Note: The roots are not sorted instead, since that would tell 0 and -0 apart.
    let mut unmatched = b.to_vec();
    a.len() == b.len()
        && a.iter().all(|root| {
            let matching = unmatched.iter().position(|other| other == root);
            matching.map(|i| unmatched.swap_remove(i)).is_some()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer_function::time_domain::TimeDomain;
    use crate::transfer_function::transfer_function::TransferFunction;
    use numtest::*;

    /// Construct a continuous-time transfer function with real zeros and poles.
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
    fn zpk(zeros: &[f64], poles: &[f64], gain: f64) -> TransferFunction<Zpk> {
        let to_complex = |roots: &[f64]| roots.iter().map(|&r| Complex64::new(r, 0.0)).collect();
        TransferFunction::from_zpk_continuous(to_complex(zeros), to_complex(poles), gain).unwrap()
    }

    /// Construct a discrete-time transfer function with repeated real poles and no zeros.
    ///
    /// # Arguments
    ///
    /// * `pole` - Pole, `p`.
    /// * `n` - Multiplicity of the pole.
    /// * `dc_gain` - DC gain.
    ///
    /// # Returns
    ///
    /// Transfer function with a sample time of 1 ms.
    ///
    /// # Panics
    ///
    /// If the transfer function is not valid.
    fn repeated_pole(pole: f64, n: usize, dc_gain: f64) -> TransferFunction<Zpk> {
        let gain = (0..n).fold(dc_gain, |gain, _| gain * (1.0 - pole));
        let poles = vec![Complex64::new(pole, 0.0); n];
        TransferFunction::from_zpk_discrete(vec![], poles, gain, 1e-3).unwrap()
    }

    /// Poles that are slow relative to the sample rate are clustered near z = 1.
    #[test]
    fn test_feedback_slow_discrete_poles() {
        let unity = TransferFunction::from_gain(1.0, TimeDomain::Discrete { sample_time: 1e-3 });
        let unity = unity.unwrap();
        for (pole, n) in [((-1e-3_f64).exp(), 5), ((-1e-4_f64).exp(), 4)] {
            let g = repeated_pole(pole, n, 0.2);
            let closed_loop = g.feedback(&unity).unwrap();
            assert_eq!(closed_loop.is_stable(), Ok(true));
            assert_equal_to_decimal!(closed_loop.dc_gain(), 0.2 / 1.2, 10);

            // The closed-loop poles satisfy (z - p)ⁿ = -0.2(1 - p)ⁿ.
            let radius = (1.0 - pole) * 0.2_f64.powf(1.0 / f64::from(u32::try_from(n).unwrap()));
            for root in closed_loop.poles_ref() {
                assert!(((root - pole).norm() / radius - 1.0).abs() < 1e-10);
            }
        }
    }

    /// Time delays have poles at z = 0, which must not become less accurate because of the special
    /// treatment of poles near z = 1.
    #[test]
    fn test_feedback_delay() {
        let unity = TransferFunction::from_gain(1.0, TimeDomain::Discrete { sample_time: 1e-3 });

        // The closed-loop poles of 0.1 / z²⁰ satisfy z²⁰ = -0.1.
        let closed_loop = repeated_pole(0.0, 20, 0.1).feedback(&unity.unwrap());
        for root in closed_loop.unwrap().poles_ref() {
            assert_equal_to_decimal!(root.norm(), 0.1_f64.powf(0.05), 13);
        }
    }

    /// The zeros of a sum have the same sensitivity as the poles of a closed loop.
    #[test]
    fn test_add_slow_discrete_poles() {
        let g = repeated_pole((-1e-3_f64).exp(), 5, 0.2);
        let unity = TransferFunction::from_gain(1.0, g.time_domain()).unwrap();
        let sum = g + unity;
        assert_equal_to_decimal!(sum.dc_gain(), 1.2, 10);
    }

    /// Construct a discrete-time transfer function with slow poles and a time delay.
    ///
    /// # Arguments
    ///
    /// * `sample_time` - Sample time, `T` \[s\].
    /// * `delay` - Number of samples that the output is delayed by.
    ///
    /// # Returns
    ///
    /// Transfer function with a DC gain of 0.5, `delay` poles at `z = 0`, and poles at `e⁻ᵃᵀ` for
    /// `a = 1, 1.5, 2, 3, 5`.
    ///
    /// # Panics
    ///
    /// If the transfer function is not valid.
    fn slow_poles_with_delay(sample_time: f64, delay: usize) -> TransferFunction<Zpk> {
        let slow = [1.0, 1.5, 2.0, 3.0, 5.0].map(|a: f64| (-a * sample_time).exp());
        let gain = slow.iter().fold(0.5, |gain, pole| gain * (1.0 - pole));
        let mut poles = vec![Complex64::new(0.0, 0.0); delay];
        poles.extend(slow.map(|pole| Complex64::new(pole, 0.0)));
        TransferFunction::from_zpk_discrete(vec![], poles, gain, sample_time).unwrap()
    }

    /// If there are poles near both z = 0 and z = 1, neither expansion is accurate for all of them.
    #[test]
    fn test_feedback_slow_discrete_poles_with_delay() {
        for (sample_time, delay) in [(1e-3, 5), (1e-4, 1), (1e-4, 10), (1e-4, 30)] {
            let g = slow_poles_with_delay(sample_time, delay);
            let unity = TransferFunction::from_gain(1.0, g.time_domain()).unwrap();
            let closed_loop = g.feedback(&unity).unwrap();

            // |G| never exceeds its DC gain of 0.5, so the closed loop has to be stable.
            assert_eq!(closed_loop.is_stable(), Ok(true));
            assert_equal_to_decimal!(closed_loop.dc_gain(), 1.0 / 3.0, 10);

            // The closed-loop poles satisfy G(z) = -1.
            assert_eq!(closed_loop.poles_ref().len(), delay + 5);
            for &pole in closed_loop.poles_ref() {
                assert!((g.eval(pole) + 1.0).norm() < 1e-10);
            }

            // The closed loop is also accurate away from its poles, which would not be the case if
            // any of them were missing or duplicated.
            for omega in [0.1, 1.0, 10.0, 1e3] {
                let open_loop = g.frequency_response(omega);
                let expected = open_loop / (1.0 + open_loop);
                let actual = closed_loop.frequency_response(omega);
                assert!((actual / expected - 1.0).norm() < 1e-10);
            }
        }
    }

    /// The zeros of sums and differences are solved for in the same way as closed-loop poles.
    #[test]
    fn test_add_and_sub_slow_discrete_poles_with_delay() {
        let g = slow_poles_with_delay(1e-4, 10);
        let unity = TransferFunction::from_gain(1.0, g.time_domain()).unwrap();
        assert_equal_to_decimal!((&g + &unity).dc_gain(), 1.5, 10);
        assert_equal_to_decimal!((&g - &unity).dc_gain(), -0.5, 10);
    }

    #[test]
    fn test_add_and_sub() {
        // 1 / (s + 1) + 2 / (s + 3) = 3(s + 5/3) / ((s + 1)(s + 3))
        let g = zpk(&[], &[-1.0], 1.0);
        let h = zpk(&[], &[-3.0], 2.0);
        for sum in [
            &g + &h,
            &g + h.clone(),
            g.clone() + &h,
            g.clone() + h.clone(),
        ] {
            assert_eq!(sum.poles_ref(), zpk(&[], &[-1.0, -3.0], 1.0).poles_ref());
            assert_equal_to_decimal!(sum.gain(), 3.0, 15);
            assert_eq!(sum.zeros_ref().len(), 1);
            assert!((sum.zeros_ref()[0] + 5.0 / 3.0).norm() < 1e-14);
        }

        // 1 / (s + 1) - 2 / (s + 3) = -(s - 1) / ((s + 1)(s + 3))
        let difference = g - h;
        assert_equal_to_decimal!(difference.gain(), -1.0, 15);
        assert_eq!(difference.zeros_ref().len(), 1);
        assert!((difference.zeros_ref()[0] - 1.0).norm() < 1e-14);
    }

    /// The leading coefficients of a sum can cancel without doing so exactly in floating-point
    /// arithmetic, which must not introduce a zero close to infinity.
    #[test]
    fn test_add_and_sub_cancelled_leading_coeff() {
        // 0.1 / (s + 1) + 0.2 / (s + 2) - 0.3 / (s + 3)
        //     = 0.4(s + 1.5) / ((s + 1)(s + 2)(s + 3))
        let sum = zpk(&[], &[-1.0], 0.1) + zpk(&[], &[-2.0], 0.2) - zpk(&[], &[-3.0], 0.3);
        assert_eq!(sum.zeros_ref().len(), 1);
        assert!((sum.zeros_ref()[0] + 1.5).norm() < 1e-13);
        assert_equal_to_decimal!(sum.gain(), 0.4, 14);
    }

    /// The closed loop can have fewer poles than the open loop.
    #[test]
    fn test_feedback_cancelled_leading_coeffs() {
        let time_domain = TimeDomain::Discrete { sample_time: 0.1 };
        let minus_one = TransferFunction::<Zpk>::from_gain(-1.0, time_domain).unwrap();

        // Each case has D(z) = (z - p₁)(z - p₂) and N(z) = (z - z₁)(z - z₂) with p₁ + p₂ = z₁ + z₂,
        // so D(z) - N(z) = p₁p₂ - z₁z₂. This includes roots that are close to z = 1.
        for (zeros, poles, difference) in [
            ([0.54, 0.55], [0.69, 0.40], 0.276 - 0.297),
            ([0.9992, 0.9992], [0.9991, 0.9993], -1e-8),
        ] {
            let to_complex = |roots: [f64; 2]| roots.map(|r| Complex64::new(r, 0.0)).to_vec();
            let (zeros, poles) = (to_complex(zeros), to_complex(poles));
            let g = TransferFunction::from_zpk(zeros, poles, 1.0, time_domain).unwrap();
            let closed_loop = g.feedback(&minus_one).unwrap();
            assert_eq!(closed_loop.poles_ref(), []);
            assert_eq!(closed_loop.is_stable(), Ok(true));
            assert_equal_to_decimal!(closed_loop.gain() * difference, 1.0, 6);
        }
    }

    /// `1 + GH` can be zero everywhere without the coefficients cancelling exactly.
    #[test]
    fn test_feedback_zero_denominator_with_rounding_errors() {
        // G = 0.1 + 0.2 and H = -1/0.3
        let g = zpk(&[], &[], 0.1 + 0.2);
        let h = zpk(&[], &[], -1.0 / 0.3);
        assert_eq!(
            g.feedback(&h).unwrap_err(),
            TransferFunctionError::ZeroDenominator
        );
    }

    /// A small leading coefficient must be kept if it is not the result of cancellation.
    #[test]
    fn test_add_small_leading_coeff() {
        // 1e-20s / (s + 1) + 1 / (s + 1) = 1e-20(s + 1e20) / (s + 1)
        let sum = zpk(&[0.0], &[-1.0], 1e-20) + zpk(&[], &[-1.0], 1.0);
        assert_equal_to_decimal!(sum.gain() / 1e-20, 1.0, 15);
        assert_equal_to_decimal!(sum.zeros_ref()[0].re / -1e20, 1.0, 14);
    }

    /// The sum of two transfer functions with real zeros can have complex zeros.
    #[test]
    fn test_add_complex_zeros() {
        // s / (s + 1) + 1 / (s(s + 1)) = (s² + 1)(s + 1) / (s(s + 1)²)
        let g = zpk(&[0.0], &[-1.0], 1.0);
        let h = zpk(&[], &[0.0, -1.0], 1.0);
        let sum = &g + &h;
        assert_eq!(sum.zeros_ref().len(), 3);
        let s = Complex64::new(0.3, 1.7);
        assert!((sum.eval(s) - (g.eval(s) + h.eval(s))).norm() < 1e-14);
        assert!(sum.eval(Complex64::new(0.0, 1.0)).norm() < 1e-14);
    }

    #[test]
    fn test_add_same_poles() {
        let g = zpk(&[], &[-1.0], 1.0);
        assert_eq!(&g + &g, zpk(&[], &[-1.0], 2.0));
        assert_eq!(&g - &g, zpk(&[], &[-1.0], 0.0));
    }

    /// Shared poles must not be duplicated if they are in a different order, since an integrator
    /// would otherwise be cancelled by a zero at the origin.
    #[test]
    fn test_add_same_poles_reordered() {
        let g = zpk(&[], &[0.0, -1.0], 1.0);
        let h = zpk(&[], &[-1.0, -0.0], 1.0);
        let sum = &g + &h;
        assert_eq!(sum, zpk(&[], &[0.0, -1.0], 2.0));
        assert_eq!(sum.dc_gain(), f64::INFINITY);

        // The poles are not the same if they are repeated a different number of times.
        let g = zpk(&[], &[-1.0, -1.0, -2.0], 1.0);
        let h = zpk(&[], &[-1.0, -2.0, -2.0], 1.0);
        assert_eq!((g + h).poles_ref().len(), 6);
    }

    /// Adding zero must keep the zeros exactly.
    #[test]
    fn test_add_zero() {
        let zero = zpk(&[], &[], 0.0);

        // Solving for repeated zeros would move them.
        let g = zpk(&[-1.0; 6], &[-2.0; 6], 3.0);
        assert_eq!(&g + &zero, g);
        assert_eq!(&zero + &g, g);
        assert_eq!(&g - &zero, g);
        assert_eq!(&zero - &g, -&g);

        // Expanding the numerator would overflow.
        let g = zpk(&[-1e10; 32], &[-2e10; 32], 1.0);
        assert_eq!(&g + &zero, g);
        assert_eq!(&zero + &g, g);

        // The sum of two zeros has no zeros.
        assert_eq!(&zero + zpk(&[-1.0], &[-2.0], 0.0), zpk(&[], &[-2.0], 0.0));
    }

    /// The poles of a transfer function that is zero everywhere are kept, but must not change the
    /// value of the sum.
    #[test]
    fn test_add_zero_with_poles() {
        let g = zpk(&[-1.0], &[-2.0], 3.0);
        let zero = zpk(&[-5.0], &[-4.0], 0.0);
        assert_eq!(&g + &zero, zpk(&[-1.0, -4.0], &[-2.0, -4.0], 3.0));
        assert_eq!(&zero + &g, zpk(&[-1.0, -4.0], &[-4.0, -2.0], 3.0));

        // Shared poles are not duplicated.
        let zero = zpk(&[], &[-2.0], 0.0);
        assert_eq!(&g + &zero, g);
        assert_eq!(&zero + &g, g);
    }

    #[test]
    #[should_panic(expected = "Failed to compute the zeros of the sum: \
                               the transfer function has non-finite values.")]
    fn test_add_overflow() {
        let _ = zpk(&[], &[1e200, 1e200], 1.0) + zpk(&[], &[1.0], 1.0);
    }

    #[test]
    #[should_panic(expected = "Transfer functions have different time domains: \
                               Continuous and Discrete { sample_time: 0.1 }.")]
    fn test_add_mismatched_time_domains() {
        let _ = zpk(&[], &[], 1.0)
            + TransferFunction::from_zpk_discrete(vec![], vec![], 1.0, 0.1).unwrap();
    }

    /// Matching zeros and poles must not be cancelled.
    #[test]
    fn test_mul() {
        let g = zpk(&[1.0], &[-3.0], 2.0);
        let h = zpk(&[], &[1.0], 5.0);
        let expected = zpk(&[1.0], &[-3.0, 1.0], 10.0);
        assert_eq!(&g * &h, expected);
        assert_eq!(&g * h.clone(), expected);
        assert_eq!(g.clone() * &h, expected);
        assert_eq!(g * h, expected);
    }

    #[test]
    fn test_mul_scalar_and_neg() {
        let g = zpk(&[-2.0], &[-3.0], 2.0);
        let expected = zpk(&[-2.0], &[-3.0], 6.0);
        assert_eq!(&g * 3.0, expected);
        assert_eq!(g.clone() * 3.0, expected);
        assert_eq!(3.0 * &g, expected);
        assert_eq!(3.0 * g.clone(), expected);
        assert_eq!(-&g, zpk(&[-2.0], &[-3.0], -2.0));
        assert_eq!(-g, zpk(&[-2.0], &[-3.0], -2.0));
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_overflow() {
        let g = zpk(&[], &[-1.0], 1e200);
        let _ = &g * &g;
    }

    /// The product used to be zero everywhere, even though its DC gain should be 1.
    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_gain_underflow() {
        let g = zpk(&[], &[-1e-200], 1e-200);
        assert_equal_to_decimal!(g.dc_gain(), 1.0, 15);
        let _ = &g * &g;
    }

    /// The same applies to multiplying by a scalar.
    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_scalar_gain_underflow() {
        let _ = zpk(&[], &[-1e-200], 1e-200) * 1e-200;
    }

    /// A gain that is exactly zero is not an underflow, and small gains are fine if they are
    /// accurate.
    #[test]
    fn test_mul_zero_and_small_gain() {
        let g = zpk(&[], &[-1.0], 1e-150);
        assert_eq!((&g * 0.0).gain(), 0.0);
        assert_eq!((&g * zpk(&[], &[], 0.0)).gain(), 0.0);
        assert_eq!((&g * &g).gain(), 1e-150 * 1e-150);
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_scalar_infinite() {
        let _ = zpk(&[], &[0.0], 1.0) * f64::INFINITY;
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_scalar_nan() {
        let _ = f64::NAN * zpk(&[], &[0.0], 1.0);
    }

    #[test]
    #[should_panic(expected = "Transfer functions have different time domains: \
                               Continuous and Discrete { sample_time: 0.1 }.")]
    fn test_mul_mismatched_time_domains() {
        let _ = zpk(&[], &[], 1.0)
            * TransferFunction::from_zpk_discrete(vec![], vec![], 1.0, 0.1).unwrap();
    }

    /// The expanded closed-loop denominator is very inaccurate for high orders.
    #[test]
    fn test_feedback_high_order_continuous() {
        let unity = TransferFunction::from_gain(1.0, TimeDomain::Continuous).unwrap();
        for n in [20_u32, 100, 110, 120] {
            let closed_loop = zpk(&[], &vec![-1.0; n as usize], 1.0)
                .feedback(&unity)
                .unwrap();

            // The closed-loop poles satisfy (s + 1)ⁿ = -1, so they are on a unit circle around -1.
            assert_eq!(closed_loop.poles_ref().len(), n as usize);
            for pole in closed_loop.poles_ref() {
                assert!(((pole + 1.0).norm() - 1.0).abs() < 1e-13);
            }
            assert_eq!(closed_loop.is_stable(), Ok(true));
        }
    }

    /// The product of two nonzero gains must not silently become zero, since the closed-loop poles
    /// would then be the open-loop ones.
    #[test]
    fn test_feedback_gain_underflow() {
        let g = zpk(&[], &[-1e-200], 1e-200);
        assert_eq!(g.feedback(&g), Err(TransferFunctionError::NonFinite));
    }

    /// The gain of the closed loop must not silently become zero either. This used to return a
    /// transfer function that is zero everywhere.
    #[test]
    fn test_feedback_closed_loop_gain_underflow() {
        // With G = 1e-150(s + 1e200) / (s + 1) and H = -1e150, the closed-loop denominator is
        // (s + 1) - (s + 1e200) ≈ -1e200, so the closed-loop gain is about -1e-350.
        let g = zpk(&[-1e200], &[-1.0], 1e-150);
        let h = zpk(&[], &[], -1e150);
        assert_eq!(g.feedback(&h), Err(TransferFunctionError::NonFinite));

        // A small gain is fine if it is representable.
        let g = zpk(&[-1e100], &[-1.0], 1e-150);
        let closed_loop = g.feedback(&h).unwrap();
        assert_equal_to_decimal!(closed_loop.gain() / -1e-250, 1.0, 14);
        assert_equal_to_decimal!(closed_loop.dc_gain() / -1e-150, 1.0, 14);
    }

    /// The factored polynomials underflow close to the closed-loop poles, which must not make
    /// inaccurate poles appear to be exact.
    #[test]
    fn test_feedback_tiny_poles() {
        // G = 0.5 and H = 1, so G / (1 + GH) = 1/3. The closed loop has a double pole at -1e-170.
        let g = zpk(&[-1e-170], &[-1e-170], 0.5);
        let h = zpk(&[-1e-170], &[-1e-170], 1.0);
        let closed_loop = g.feedback(&h).unwrap();
        assert_eq!(closed_loop.is_stable(), Ok(true));
        assert_equal_to_decimal!(closed_loop.dc_gain(), 1.0 / 3.0, 14);
    }

    /// The zeros of a sum can be so close to a double zero of one of its terms that they cannot be
    /// told apart from it. Refining them must not replace them by completely different numbers.
    #[test]
    fn test_add_almost_double_zero() {
        // (s - 1)² + 1 / (s - 1e160) has zeros at 1 ± 1e-80 and 1e160.
        let sum = zpk(&[1.0, 1.0], &[], 1.0) + zpk(&[], &[1e160], 1.0);
        let mut zeros: Vec<f64> = sum.zeros_ref().iter().map(|zero| zero.re).collect();
        zeros.sort_by(f64::total_cmp);
        assert_equal_to_decimal!(zeros[0], 1.0, 14);
        assert_equal_to_decimal!(zeros[1], 1.0, 14);
        assert_equal_to_decimal!(zeros[2] / 1e160, 1.0, 14);
    }

    /// If the expanded sum underflows, its smallest roots are computed as zero. This used to go
    /// unnoticed if both terms had a pole at the origin, which cancelled the integrator.
    #[test]
    fn test_add_shared_integrator_underflow() {
        // a² / (s(s + a)) + a² / (s(s + 3a)) = 2a²s(s + 2a) / (s²(s + a)(s + 3a))
        for a in [1.0, 1e-110] {
            let g = zpk(&[], &[0.0, -a], a * a);
            let h = zpk(&[], &[0.0, -3.0 * a], a * a);
            let sum = &g + &h;

            // One of the zeros is at the origin, and the other one is at -2a.
            let mut zeros: Vec<f64> = sum.zeros_ref().iter().map(|zero| zero.re / a).collect();
            zeros.sort_by(f64::total_cmp);
            assert_eq!(zeros.len(), 2);
            assert_equal_to_decimal!(zeros[0], -2.0, 14);
            assert_eq!(zeros[1], 0.0);

            // The integrator is still there, so the magnitude is large at low frequencies.
            let omega = 0.01 * a;
            let expected = (g.frequency_response(omega) + h.frequency_response(omega)).norm();
            assert_equal_to_decimal!(sum.magnitude(omega) / expected, 1.0, 14);
        }
    }

    /// Closed-loop poles are solved for in the same way as the zeros of a sum.
    #[test]
    fn test_feedback_shared_zero_at_origin_underflow() {
        // With G = as / ((s + a)(s + 2a)) and H = as / (s(s + 3a)), the closed-loop denominator is
        // s((s + a)(s + 2a)(s + 3a) + a²s), whose lowest nonzero coefficient is 6a³.
        for a in [1.0, 1e-110] {
            let g = zpk(&[0.0], &[-a, -2.0 * a], a);
            let h = zpk(&[0.0], &[0.0, -3.0 * a], a);
            let closed_loop = g.feedback(&h).unwrap();

            // Only the shared root is at the origin.
            let is_zero = |pole: &&Complex64| **pole == Complex64::ZERO;
            assert_eq!(closed_loop.poles_ref().len(), 4);
            assert_eq!(closed_loop.poles_ref().iter().filter(is_zero).count(), 1);

            // Compare the closed loop to G / (1 + GH).
            for omega in [0.01 * a, a, 10.0 * a] {
                let (g, h) = (g.frequency_response(omega), h.frequency_response(omega));
                let expected = g / (1.0 + g * h);
                let actual = closed_loop.frequency_response(omega);
                assert!((actual / expected - 1.0).norm() < 1e-13);
            }
        }
    }
}
