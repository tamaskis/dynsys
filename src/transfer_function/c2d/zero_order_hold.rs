use crate::transfer_function::c2d::exp_integral::exp_integral;
use crate::transfer_function::c2d::expm1::expm1;
use crate::transfer_function::numerics::scaled_complex::ScaledComplex;
use crate::transfer_function::numerics::tracked_coeffs::is_rounding_noise;
use crate::transfer_function::numerics::underflow::is_lost_to_underflow;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::zpk::Zpk;
use faer::Mat;
use num_complex::Complex64;

/// First-order section, `(s - z)/(s - p)` or `1/(s - p)`.
type Section = (Complex64, Option<Complex64>);

/// Convert a continuous-time transfer function to discrete time, assuming that its input is held
/// constant between samples.
///
/// # Algorithm
///
/// 1. Scale time such that the sample time is 1, which multiplies each zero and pole by `T`.
/// 2. Realize the transfer function as a series connection of first-order sections. This gives a
///    state-space model, `(A, B, C, D)`, in which `A` is lower triangular.
/// 3. Discretize the state-space model exactly.
/// 4. Solve for the zeros of the discretized model. The poles are known to be `e^(pT)`.
///
/// Everything is done in terms of `δ = z - 1` instead of `z`. All of the zeros and poles that are
/// slow relative to the sample rate are close to `z = 1`, so most of their accuracy would otherwise
/// be lost.
///
/// # Arguments
///
/// * `g` - Continuous-time transfer function, `G(s)`.
/// * `sample_time` - Sample time, `T` \[s\]. This must be positive and finite.
///
/// # Returns
///
/// Discrete-time transfer function, `G(z)`.
///
/// # Errors
///
/// * [`TransferFunctionError::Improper`] if there are more zeros than poles.
/// * [`TransferFunctionError::NonFinite`] if the transfer function, or an intermediate result,
///   overflows, or if the gain is lost to underflow.
/// * [`TransferFunctionError::NoConvergence`] if the zeros cannot be solved for.
pub(crate) fn zero_order_hold(g: &Zpk, sample_time: f64) -> Result<Zpk, TransferFunctionError> {
    // Time domain of the result.
    let time_domain = TimeDomain::Discrete { sample_time };

    // Map the poles.
    let scale = |roots: &[Complex64]| roots.iter().map(|r| r * sample_time).collect::<Vec<_>>();
    let scaled_poles = scale(&g.poles);
    let poles = scaled_poles.iter().map(|p| p.exp()).collect();

    // The response is zero everywhere if the gain is zero, regardless of the zeros.
    if g.gain == 0.0 {
        return Zpk::new(vec![], poles, 0.0, time_domain);
    }

    // The response of an improper transfer function to a step is not finite.
    if g.zeros.len() > g.poles.len() {
        return Err(TransferFunctionError::Improper);
    }

    // Split the transfer function into sections, and solve for the numerator in terms of δ.
    let (sections, shared) = split_sections(&scale(&g.zeros), scaled_poles);
    let numerator = delta_numerator(&sections);
    if !numerator.is_finite() {
        return Err(TransferFunctionError::NonFinite);
    }

    // The output can be zero at every sample even if it is not zero in between.
    let Some(leading) = numerator.leading_coeff() else {
        return Zpk::new(vec![], poles, 0.0, time_domain);
    };

    // Solve for the zeros, and convert them from δ to z. Those with a matching pole are mapped in
    // the same way as the pole.
    let mut zeros: Vec<Complex64> = numerator
        .roots()
        .map_err(TransferFunctionError::from_roots_error)?
        .iter()
        .map(|delta| delta + 1.0)
        .collect();
    zeros.extend(shared.iter().map(|root| root.exp()));

    // Each excess pole contributes a factor of T to the gain because of the scaling of time.
    let scaled_time = ScaledComplex::new(Complex64::new(sample_time, 0.0));
    let scaled_gain = (g.zeros.len()..g.poles.len()).fold(
        ScaledComplex::new(Complex64::new(g.gain, 0.0))
            * ScaledComplex::new(Complex64::new(leading, 0.0)),
        |gain, _| gain * scaled_time,
    );
    let mut gain = scaled_gain.relative_to(0).re;

    // Report an underflow in the same way as an overflow.
    if is_lost_to_underflow(gain, &[(scaled_gain.mantissa.re, scaled_gain.exponent)]) {
        gain = f64::NAN;
    }

    // Return the result.
    Zpk::from_solved(zeros, poles, gain, time_domain)
}

/// Split a transfer function into first-order sections.
///
/// # Arguments
///
/// * `zeros` - Zeros, `(z₁, ..., zₘ)`. There must be at most as many zeros as poles.
/// * `poles` - Poles, `(p₁, ..., pₙ)`.
///
/// # Returns
///
/// * `sections` - Pole and zero (if any) of each section.
/// * `shared` - Zeros that are exactly equal to a pole. Neither the zero nor the matching pole is
///   included in the sections.
fn split_sections(
    zeros: &[Complex64],
    mut poles: Vec<Complex64>,
) -> (Vec<Section>, Vec<Complex64>) {
    // Remove the zeros and poles that are exactly equal.
    let (shared, zeros): (Vec<Complex64>, Vec<Complex64>) = zeros.iter().partition(|&zero| {
        let matching = poles.iter().position(|pole| pole == zero);
        matching.map(|i| poles.swap_remove(i)).is_some()
    });

    // Combine each zero with the closest remaining pole, so that the sections are as close to 1 as
    // possible.
    let mut sections: Vec<Section> = Vec::with_capacity(poles.len());
    for zero in zeros {
        let distance = |pole: &Complex64| (pole - zero).norm();
        let closest =
            (0..poles.len()).min_by(|&i, &j| distance(&poles[i]).total_cmp(&distance(&poles[j])));
        if let Some(i) = closest {
            sections.push((poles.swap_remove(i), Some(zero)));
        }
    }

    // The remaining poles do not have a zero.
    sections.extend(poles.into_iter().map(|pole| (pole, None)));

    // Return the result.
    (sections, shared)
}

/// Compute the numerator of a discretized series connection of first-order sections.
///
/// # Arguments
///
/// * `sections` - Pole and zero (if any) of each section, scaled such that the sample time is 1.
///
/// # Returns
///
/// Numerator in terms of `δ = z - 1`, `N(δ)`, for which the denominator is the product of
/// `δ - (eᵖ - 1)` over all the poles, `p`. This has non-finite coefficients if an intermediate
/// result overflows.
#[allow(clippy::many_single_char_names)] // These are the standard names of the matrices.
fn delta_numerator(sections: &[Section]) -> Polynomial {
    // Number of states.
    let n = sections.len();

    // State-space model of the series connection, where the state of each section satisfies
    // x' = px + u. Its output is y = (p - z)x + u if it has a zero, or y = x otherwise. Sections are
    // appended one at a time, so C and D describe the input of the next one.
    let mut a = Mat::<Complex64>::zeros(n, n);
    let mut b = Mat::<Complex64>::zeros(n, 1);
    let mut c = vec![Complex64::ZERO; n];
    let mut d = Complex64::ONE;
    for (i, &(pole, zero)) in sections.iter().enumerate() {
        // The input of the section is the output of the previous ones.
        for j in 0..i {
            a[(i, j)] = c[j];
        }
        a[(i, i)] = pole;
        b[(i, 0)] = d;

        // Update the output.
        if let Some(zero) = zero {
            c[i] = pole - zero;
        } else {
            c.fill(Complex64::ZERO);
            c[i] = Complex64::ONE;
            d = Complex64::ZERO;
        }
    }

    // Discretize the model exactly, δx = Ψx + Γu, where Ψ = e^A - I = AF and Γ = FB.
    let integral = exp_integral(&a);
    let psi = &a * &integral;
    let gamma = &integral * &b;

    // Solve (δI - Ψ)x = Γu by forward substitution, since Ψ is lower triangular. Each state is
    // xᵢ = Xᵢ(δ)/((δ - δ₁)...(δ - δᵢ)), where
    //
    // Xᵢ(δ) = Γᵢ(δ - δ₁)...(δ - δᵢ₋₁) + Σⱼ Ψᵢⱼ Xⱼ(δ)(δ - δⱼ₊₁)...(δ - δᵢ₋₁)
    //
    // The products that do not depend on i are updated along the way.
    let mut states: Vec<Vec<Complex64>> = Vec::with_capacity(n);
    let mut denominator = vec![Complex64::ONE];
    for (i, &(pole, _)) in sections.iter().enumerate() {
        // Compute Xᵢ.
        let mut state: Vec<Complex64> = denominator.iter().map(|x| gamma[(i, 0)] * x).collect();
        for (j, other) in states.iter().enumerate() {
            add_scaled(&mut state, other, psi[(i, j)]);
        }

        // Include the factor δ - δᵢ in the products.
        let delta = expm1(pole);
        for product in states.iter_mut().chain([&mut denominator]) {
            multiply_by_factor(product, delta);
        }
        states.push(state);
    }

    // Combine the states into the output, y = Cx + Du.
    let mut numerator = vec![Complex64::ZERO; n + 1];
    add_scaled(&mut numerator, &denominator, d);
    for (state, &c) in states.iter().zip(&c) {
        add_scaled(&mut numerator, state, c);
    }

    // The imaginary parts cancel, since complex zeros and poles are in conjugate pairs.
    let mut numerator: Vec<f64> = numerator.iter().map(|x| x.re).collect();

    // Without a direct feedthrough, the leading coefficient is CFB. This is the step response after
    // one sample, which can be exactly zero (e.g. for an undamped oscillator). A rounding error
    // would introduce a spurious zero in that case.
    if d == Complex64::ZERO {
        numerator.truncate(n);
        let magnitude: f64 = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| c[i].norm() * integral[(i, j)].norm() * b[(j, 0)].norm())
            .sum();
        if let Some(leading) = numerator.last_mut()
            && is_rounding_noise(*leading, magnitude, n * n)
        {
            *leading = 0.0;
        }
    }

    // Return the result.
    Polynomial::from_vec(numerator)
}

/// Add a multiple of a polynomial to another polynomial.
///
/// # Arguments
///
/// * `p` - Coefficients of the polynomial to add to, `p(x)`, in ascending order. There must be at
///   least as many as in `q`. This is overwritten with `p(x) + k * q(x)`.
/// * `q` - Coefficients of the polynomial to add, `q(x)`, in ascending order.
/// * `k` - Scalar, `k`.
fn add_scaled(p: &mut [Complex64], q: &[Complex64], k: Complex64) {
    for (a, b) in p.iter_mut().zip(q) {
        *a += k * b;
    }
}

/// Multiply a polynomial by `x - r`.
///
/// # Arguments
///
/// * `p` - Coefficients of the polynomial, `p(x)`, in ascending order. This is overwritten with
///   `(x - r) * p(x)`.
/// * `root` - Root, `r`.
fn multiply_by_factor(p: &mut Vec<Complex64>, root: Complex64) {
    p.push(Complex64::ZERO);
    for i in (0..p.len()).rev() {
        p[i] = if i > 0 { p[i - 1] } else { Complex64::ZERO } - root * p[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::j;
    use crate::test_utils::c;
    use crate::transfer_function::transfer_function::TransferFunction;
    use numtest::*;
    use std::f64::consts::PI;

    /// Convert a transfer function to discrete time.
    ///
    /// # Arguments
    ///
    /// * `zeros` - Zeros.
    /// * `poles` - Poles.
    /// * `gain` - Gain, `k`.
    /// * `sample_time` - Sample time, `T` \[s\].
    ///
    /// # Returns
    ///
    /// Discrete-time transfer function, `G(z)`.
    ///
    /// # Panics
    ///
    /// If the transfer function is not valid or cannot be converted.
    fn zoh(
        zeros: &[Complex64],
        poles: &[Complex64],
        gain: f64,
        sample_time: f64,
    ) -> TransferFunction<Zpk> {
        let g = Zpk::new(zeros.to_vec(), poles.to_vec(), gain, TimeDomain::Continuous).unwrap();
        TransferFunction {
            backend: zero_order_hold(&g, sample_time).unwrap(),
        }
    }

    /// Chains of integrators have known zeros.
    #[test]
    fn test_zero_order_hold_integrators() {
        let origin = c(0.0, 0.0);
        let t: f64 = 1e-3;

        // 1/s gives T/(z - 1).
        let g = zoh(&[], &[origin], 1.0, t);
        assert_eq!(g.zeros_ref(), []);
        assert_eq!(g.poles_ref(), [c(1.0, 0.0)]);
        assert!((g.gain() / t - 1.0).abs() < 1e-15);

        // 1/s² gives (T²/2)(z + 1)/(z - 1)².
        let g = zoh(&[], &[origin; 2], 1.0, t);
        assert!((g.zeros_ref()[0] + 1.0).norm() < 1e-15);
        assert_eq!(g.poles_ref(), [c(1.0, 0.0); 2]);
        assert!((g.gain() / (t.powi(2) / 2.0) - 1.0).abs() < 1e-15);

        // 1/s³ gives (T³/6)(z² + 4z + 1)/(z - 1)³.
        let g = zoh(&[], &[origin; 3], 1.0, t);
        let sum: Complex64 = g.zeros_ref().iter().sum();
        let product: Complex64 = g.zeros_ref().iter().product();
        assert!((sum + 4.0).norm() < 1e-14);
        assert!((product - 1.0).norm() < 1e-14);
        assert!((g.gain() / (t.powi(3) / 6.0) - 1.0).abs() < 1e-14);
    }

    /// Compare to the partial fraction expansion of the step response.
    #[test]
    fn test_zero_order_hold_partial_fractions() {
        // Zeros, poles (distinct and nonzero), and sample time. These include complex, unstable,
        // fast, and slow poles, and as many zeros as poles.
        let systems = [
            (vec![], vec![c(-1.0, 0.0)], 0.1),
            (vec![c(-3.0, 0.0)], vec![c(-1.0, 0.0), c(-2.0, 0.0)], 0.5),
            (vec![c(2.0, 0.0)], vec![-1.0 + 2.0 * j, -1.0 - 2.0 * j], 0.3),
            (
                vec![3.0 * j, -3.0 * j],
                vec![c(-4.0, 0.0), c(1.0, 0.0)],
                0.2,
            ),
            (vec![], vec![c(-1e4, 0.0), c(-1.0, 0.0), c(-2.0, 0.0)], 0.1),
            (
                vec![c(-0.5, 1.0), c(-0.5, -1.0)],
                vec![-1.0 + 5.0 * j, -1.0 - 5.0 * j, c(-7.0, 0.0), c(0.3, 0.0)],
                0.25,
            ),
        ];
        for (zeros, poles, sample_time) in systems {
            let discrete = zoh(&zeros, &poles, 2.0, sample_time);
            let g = TransferFunction::from_zpk_continuous(zeros.clone(), poles.clone(), 2.0);
            let dc_gain = g.unwrap().dc_gain();
            for z in [c(0.3, 0.4), c(-1.0, 0.5), c(3.0, 0.0), c(1.0, 0.2)] {
                // G(s)/s = G(0)/s + Σ Rᵢ/(s - pᵢ) gives G(z) = G(0) + Σ Rᵢ(z - 1)/(z - e^(pᵢT)).
                let expected = poles.iter().enumerate().fold(
                    Complex64::new(dc_gain, 0.0),
                    |sum, (i, pole)| {
                        let num: Complex64 = zeros.iter().map(|zero| pole - zero).product();
                        let den: Complex64 = (0..poles.len())
                            .filter(|&k| k != i)
                            .map(|k| pole - poles[k])
                            .product();
                        let residue = 2.0 * num / (den * pole);
                        sum + residue * (z - 1.0) / (z - (pole * sample_time).exp())
                    },
                );
                let error = (discrete.eval(z) - expected).norm();
                assert!(error < 1e-12 * expected.norm(), "{poles:?}: {error}");
            }
        }
    }

    /// The result should stay accurate if all of the zeros and poles are close to `z = 1`.
    #[test]
    fn test_zero_order_hold_slow_poles() {
        let t = 1e-6;
        let poles = [c(-1.0, 0.0), c(-2.0, 0.0), c(-3.0, 0.0), c(-4.0, 0.0)];
        let g = zoh(&[c(-1.5, 0.0)], &poles, 16.0, t);
        assert!((g.dc_gain() - 1.0).abs() < 1e-9);

        // The zero of G(s) is mapped to approximately e^(-1.5T).
        let slowest = g.zeros_ref().iter().map(|zero| (zero - 1.0).norm());
        let slowest = slowest.fold(f64::INFINITY, f64::min);
        assert!((slowest / t - 1.5).abs() < 1e-5);
    }

    /// Repeated poles do not have a partial fraction expansion with simple terms.
    #[test]
    fn test_zero_order_hold_repeated_poles() {
        // 1/(s + 1)² has a step response of 1 - (1 + t)e⁻ᵗ.
        let t: f64 = 0.5;
        let g = zoh(&[], &[c(-1.0, 0.0); 2], 1.0, t);
        assert_equal_to_decimal!(g.gain(), 1.0 - (1.0 + t) * (-t).exp(), 15);
        assert_equal_to_decimal!(g.dc_gain(), 1.0, 14);
    }

    /// The zeros should not be affected by rounding errors if the output is zero at the samples.
    #[test]
    fn test_zero_order_hold_undamped_oscillator() {
        // s/(s² + 1) has a step response of sin(t), which is zero at every sample for T = π.
        let g = zoh(&[c(0.0, 0.0)], &[j, -j], 1.0, PI);
        assert!(g.eval(c(0.5, 0.0)).norm() < 1e-15);
        assert!(g.zeros_ref().iter().all(|zero| zero.norm() < 1e3));

        // 1/(s² + 1) gives (1 - cos(T))(z + 1)/(z² - 2cos(T)z + 1).
        let g = zoh(&[], &[j, -j], 1.0, 1.0);
        assert!((g.zeros_ref()[0] + 1.0).norm() < 1e-14);
        assert_equal_to_decimal!(g.gain(), 1.0 - 1.0_f64.cos(), 15);
    }

    /// Zeros and poles that cancel each other should still do so exactly.
    #[test]
    fn test_zero_order_hold_shared_roots() {
        let unstable = c(1.0, 0.0);
        let g = zoh(&[unstable], &[c(-1.0, 0.0), unstable], 1.0, 0.1);
        assert_eq!(g.zeros_ref(), [g.poles_ref()[1]]);
        assert_equal_to_decimal!(g.gain(), 1.0 - (-0.1_f64).exp(), 15);
    }

    #[test]
    fn test_zero_order_hold_static_gain() {
        let g = zoh(&[], &[], 3.0, 0.1);
        assert_eq!((g.zeros_ref().len(), g.poles_ref().len()), (0, 0));
        assert_equal_to_decimal!(g.gain(), 3.0, 15);

        // Zero gain.
        let g = zoh(&[c(-2.0, 0.0)], &[c(0.0, 0.0)], 0.0, 0.1);
        assert_eq!(g.poles_ref(), [c(1.0, 0.0)]);
        assert!(g.num().is_zero());
    }

    #[test]
    fn test_zero_order_hold_errors() {
        let convert = |zeros: &[f64], poles: &[f64], sample_time| {
            let roots = |x: &[f64]| x.iter().map(|&x| c(x, 0.0)).collect();
            let g = Zpk::new(roots(zeros), roots(poles), 1.0, TimeDomain::Continuous).unwrap();
            zero_order_hold(&g, sample_time).err()
        };
        assert_eq!(
            convert(&[-1.0], &[], 0.1),
            Some(TransferFunctionError::Improper)
        );

        // e¹⁰⁰⁰ overflows, and the gain of 1/s² underflows.
        for (poles, sample_time) in [([1e4, -1.0], 0.1), ([0.0, 0.0], 1e-200)] {
            assert_eq!(
                convert(&[], &poles, sample_time),
                Some(TransferFunctionError::NonFinite)
            );
        }
    }
}
