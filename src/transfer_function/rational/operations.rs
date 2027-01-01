use crate::transfer_function::numerics::tracked_coeffs::TrackedCoeffs;
use crate::transfer_function::numerics::underflow::mark_lost_lowest_coeff;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::rational::rational::Rational;
use crate::transfer_function::transfer_function_error::TransferFunctionError;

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
/// * [`TransferFunctionError::NonFinite`] if the result has non-finite values, or if the lowest
///   nonzero coefficient of its numerator or denominator underflows.
pub(super) fn feedback(g: &Rational, h: &Rational) -> Result<Rational, TransferFunctionError> {
    // Computing (N_G D_H) / (D_G D_H + N_G N_H) directly does not introduce the duplicate poles and
    // zeros that would result from computing G / (1 + GH) one operation at a time.
    Rational::new(
        product(&g.num, &h.den),
        sum_products([(&g.den, &h.den), (&g.num, &h.num)]),
        g.time_domain,
    )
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
/// Sum of the transfer functions.
///
/// # Panics
///
/// If the sum has non-finite values, or if the lowest nonzero coefficient of its numerator or
/// denominator underflows.
pub(super) fn parallel(g: &Rational, h: &Rational) -> Rational {
    // Keep a shared denominator as is, instead of duplicating all of its poles.
    let (num, den) = if g.den == h.den {
        let one = Polynomial::one();
        let num = sum_products([(&g.num, &one), (&h.num, &one)]);
        (num, g.den.clone())
    } else {
        let num = sum_products([(&g.num, &h.den), (&h.num, &g.den)]);
        (num, product(&g.den, &h.den))
    };

    // Return the result.
    Rational::from_parts(num, den, g.time_domain)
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
/// If the product has non-finite values, or if the lowest nonzero coefficient of its numerator or
/// denominator underflows.
pub(super) fn series(g: &Rational, h: &Rational) -> Rational {
    // Multiply the numerators and denominators without cancelling common factors.
    Rational::from_parts(
        product(&g.num, &h.num),
        product(&g.den, &h.den),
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
/// If `k` is not finite, the result has non-finite values, or the lowest nonzero coefficient of its
/// numerator underflows.
pub(super) fn scale(g: &Rational, k: f64) -> Rational {
    // This has to be checked separately since the zero polynomial has no coefficients.
    assert!(k.is_finite(), "Transfer function has non-finite values.");

    // Return the result.
    let num = product(&g.num, &Polynomial::constant(k));
    Rational::from_parts(num, g.den.clone(), g.time_domain)
}

/// Multiply two polynomials, and check for underflow.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
///
/// # Returns
///
/// Product, `p(x) * q(x)`. If its lowest nonzero coefficient is lost to underflow, that coefficient
/// is NaN, so that it is reported in the same way as an overflow. For example, the product of
/// `s + 1e-200` with itself would otherwise be `s² + 2e-200s`, which has a root at the origin.
fn product(p: &Polynomial, q: &Polynomial) -> Polynomial {
    let mut product = TrackedCoeffs::from_product(p, q).values;
    mark_lost_lowest_coeff(&mut product, &[(p, q)]);
    Polynomial::from_vec(product)
}

/// Add two products of polynomials.
///
/// If the leading coefficients of the products cancel, the degree of the sum is lower than that of
/// the products. This accounts for the fact that they often don't cancel exactly in floating-point
/// arithmetic (see [`TrackedCoeffs::trim_leading`]).
///
/// # Arguments
///
/// * `products` - Pairs of polynomials, `(p₁, q₁)` and `(p₂, q₂)`.
///
/// # Returns
///
/// Sum of the products, `p₁q₁ + p₂q₂`, without any leading coefficients that are indistinguishable
/// from rounding errors. If the lowest nonzero coefficient is lost to underflow, that coefficient is
/// NaN (see [`product`]).
///
/// # Note
///
/// This assumes that the coefficients of the polynomials themselves are accurate to (almost)
/// machine precision. If they were computed with a lot of cancellation (e.g. by expanding roots
/// with different signs), their errors can be larger than that, and a leading coefficient that
/// should be zero might not be removed. [`Zpk`](crate::Zpk) does not have this limitation, since it
/// knows the individual roots.
fn sum_products(products: [(&Polynomial, &Polynomial); 2]) -> Polynomial {
    // Compute each product separately, so that two equal products with opposite signs cancel
    // exactly.
    let [mut sum, other] = products.map(|(p, q)| TrackedCoeffs::from_product(p, q));
    sum.add_scaled(&other, 1.0);

    // Check for underflow before removing any coefficients, since the lost one can be the leading
    // coefficient as well.
    mark_lost_lowest_coeff(&mut sum.values, &products);

    // Return the result.
    sum.trim_leading()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::tf;
    use crate::transfer_function::transfer_function::TransferFunction;
    use numtest::*;

    /// Construct a discrete-time gain of 1.
    ///
    /// # Arguments
    ///
    /// * `sample_time` - Sample time, `T` \[s\].
    ///
    /// # Returns
    ///
    /// Transfer function.
    ///
    /// # Panics
    ///
    /// If the sample time is not valid.
    fn discrete_one(sample_time: f64) -> TransferFunction<Rational> {
        TransferFunction::from_num_den_discrete(Polynomial::one(), Polynomial::one(), sample_time)
            .unwrap()
    }

    #[test]
    fn test_add() {
        // 1 / (s + 1) + 2 / (s + 3) = (3s + 5) / (s² + 4s + 3)
        let g = tf(&[1.0], &[1.0, 1.0]);
        let h = tf(&[2.0], &[1.0, 3.0]);
        let expected = tf(&[3.0, 5.0], &[1.0, 4.0, 3.0]);
        assert_eq!(&g + &h, expected);
        assert_eq!(&g + h.clone(), expected);
        assert_eq!(g.clone() + &h, expected);
        assert_eq!(g + h, expected);
    }

    #[test]
    fn test_add_same_denominator() {
        let g = tf(&[1.0], &[1.0, 1.0]);
        assert_eq!(&g + &g, tf(&[2.0], &[1.0, 1.0]));
    }

    #[test]
    fn test_sub() {
        // 1 / (s + 1) - 2 / (s + 3) = (-s + 1) / (s² + 4s + 3)
        let g = tf(&[1.0], &[1.0, 1.0]);
        let h = tf(&[2.0], &[1.0, 3.0]);
        assert_eq!(&g - &h, tf(&[-1.0, 1.0], &[1.0, 4.0, 3.0]));
        assert!((&g - &g).num_ref().is_zero());
    }

    /// The leading coefficients of a sum can cancel without doing so exactly in floating-point
    /// arithmetic, which must not introduce a zero close to infinity.
    #[test]
    fn test_add_and_sub_cancelled_leading_coeff() {
        // 0.1 / (s + 1) + 0.2 / (s + 2) - 0.3 / (s + 3)
        //     = (0.4s + 0.6) / ((s + 1)(s + 2)(s + 3))
        let sum = tf(&[0.1], &[1.0, 1.0]) + tf(&[0.2], &[1.0, 2.0]) - tf(&[0.3], &[1.0, 3.0]);
        assert_eq!(sum.num_ref().degree(), Some(1));
        assert_equal_to_decimal!(sum.gain(), 0.4, 14);
        assert!((sum.zeros().unwrap()[0] + 1.5).norm() < 1e-13);

        // The same applies if the denominators are shared.
        let g = |k: f64| tf(&[k, 1.0], &[1.0, 1.0]);
        let sum = g(0.1) + g(0.2) - g(0.3);
        assert_eq!(sum.num_ref(), &Polynomial::constant(1.0));
    }

    /// The closed loop can have fewer poles than the open loop.
    #[test]
    fn test_feedback_cancelled_leading_coeffs() {
        // D - N = (z - 0.69)(z - 0.40) - (z - 0.54)(z - 0.55) = 0.276 - 0.297 = -0.021
        let g = TransferFunction::from_num_den_discrete(
            Polynomial::from_roots(&[0.54, 0.55]),
            Polynomial::from_roots(&[0.69, 0.40]),
            0.1,
        );
        let closed_loop = g.unwrap().feedback(&-discrete_one(0.1)).unwrap();
        assert_eq!(closed_loop.poles().unwrap(), []);
        assert_eq!(closed_loop.is_stable(), Ok(true));
        assert_equal_to_decimal!(closed_loop.gain(), -1.0 / 0.021, 10);
    }

    /// `1 + GH` can be zero everywhere without the coefficients cancelling exactly.
    #[test]
    fn test_feedback_zero_denominator_with_rounding_errors() {
        // G = 0.1 + 0.2 and H = -1/0.3
        let g = tf(&[0.1 + 0.2], &[1.0]);
        let h = tf(&[-1.0 / 0.3], &[1.0]);
        assert_eq!(
            g.feedback(&h).unwrap_err(),
            TransferFunctionError::ZeroDenominator
        );
    }

    /// A small leading coefficient must be kept if it is not the result of cancellation.
    #[test]
    fn test_add_small_leading_coeff() {
        // 1e-20s / (s + 1) + 1 / (s + 1)
        let sum = tf(&[1e-20, 0.0], &[1.0, 1.0]) + tf(&[1.0], &[1.0, 1.0]);
        assert_eq!(sum, tf(&[1e-20, 1.0], &[1.0, 1.0]));
    }

    /// Common factors must not be cancelled.
    #[test]
    fn test_mul() {
        let g = tf(&[1.0, -1.0], &[1.0, 3.0]);
        let h = tf(&[2.0], &[1.0, -1.0]);
        assert_eq!(&g * &h, tf(&[2.0, -2.0], &[1.0, 2.0, -3.0]));
    }

    #[test]
    fn test_mul_scalar_and_neg() {
        let g = tf(&[1.0, 2.0], &[1.0, 3.0]);
        let expected = tf(&[2.0, 4.0], &[1.0, 3.0]);
        assert_eq!(&g * 2.0, expected);
        assert_eq!(g.clone() * 2.0, expected);
        assert_eq!(2.0 * &g, expected);
        assert_eq!(2.0 * g.clone(), expected);
        assert_eq!(-&g, &g * -1.0);
        assert_eq!(-g.clone(), g * -1.0);
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_add_overflow() {
        let g = tf(&[1e308], &[1.0, 1.0]);
        let _ = &g + &g;
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_sub_overflow() {
        let _ = tf(&[1e308], &[1.0, 1.0]) - tf(&[-1e308], &[1.0, 1.0]);
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_overflow() {
        let g = tf(&[1e200], &[1.0, 1.0]);
        let _ = &g * &g;
    }

    /// The denominator can overflow even if the numerator does not.
    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_denominator_overflow() {
        let g = tf(&[1.0], &[1.0, 1e200]);
        let _ = &g * &g;
    }

    /// The product used to be `0 / (s² + 2e-200s)`, which is zero everywhere and has a pole at the
    /// origin, even though both factors are stable with a DC gain of 1.
    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_underflow() {
        let g = tf(&[1e-200], &[1.0, 1e-200]);
        assert_eq!(g.is_stable(), Ok(true));
        let _ = &g * &g;
    }

    /// The denominator can underflow even if the numerator does not.
    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_denominator_underflow() {
        let g = tf(&[1.0], &[1.0, 1e-200]);
        let _ = &g * &g;
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_scalar_underflow() {
        let _ = tf(&[1.0, 1e-200], &[1.0, 1.0]) * 1e-200;
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_add_underflow() {
        let _ = tf(&[1.0], &[1.0, 1e-200]) + tf(&[1.0], &[1.0, 2e-200]);
    }

    #[test]
    fn test_feedback_underflow() {
        // The constant term of the closed-loop denominator is 2e-400.
        let g = tf(&[1e-200], &[1.0, 1e-200]);
        assert_eq!(g.feedback(&g), Err(TransferFunctionError::NonFinite));

        // D_G D_H underflows here, but it is negligible compared to N_G N_H.
        let g = tf(&[1.0], &[1.0, 1e-200]);
        let closed_loop = g.feedback(&g).unwrap();
        assert_eq!(closed_loop, tf(&[1.0, 1e-200], &[1.0, 2e-200, 1.0]));
    }

    /// Zero coefficients and small coefficients that are still accurate are not an underflow.
    #[test]
    fn test_mul_small_and_zero_coeffs() {
        let g = tf(&[1e-150], &[1.0, 1e-150, 0.0]);
        let product = &g * &g;
        assert_eq!(product.num_ref().coeffs(), [1e-150 * 1e-150]);
        assert_eq!(product.den_ref().coeffs()[..2], [0.0, 0.0]);
        assert!((&g * 0.0).num_ref().is_zero());
        assert!((&g * tf(&[], &[1.0])).num_ref().is_zero());
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_scalar_infinite() {
        let _ = tf(&[1.0], &[1.0, 0.0]) * f64::INFINITY;
    }

    #[test]
    #[should_panic(expected = "Transfer function has non-finite values.")]
    fn test_mul_scalar_nan_zero_transfer_function() {
        let _ = f64::NAN * tf(&[], &[1.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "Transfer functions have different time domains: \
                               Continuous and Discrete { sample_time: 0.1 }.")]
    fn test_add_continuous_and_discrete() {
        let _ = tf(&[1.0], &[1.0]) + discrete_one(0.1);
    }

    #[test]
    #[should_panic(expected = "Transfer functions have different time domains: \
                               Discrete { sample_time: 0.1 } and Discrete { sample_time: 0.2 }.")]
    fn test_mul_different_sample_times() {
        let _ = discrete_one(0.1) * discrete_one(0.2);
    }
}
