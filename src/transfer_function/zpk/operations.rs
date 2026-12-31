use crate::transfer_function::mul_exp2::{mul_exp2, mul_exp2_complex};
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::rescale::{rescale, rescale_real};
use crate::transfer_function::scaled_complex::ScaledComplex;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::tracked_coeffs::TrackedCoeffs;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::underflow::{checked_product, checked_quotient};
use crate::transfer_function::zpk::conversions::polynomial_from_roots;
use crate::transfer_function::zpk::zpk::{Zpk, solve_roots};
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
    //
    // Note: A large leading coefficient can make the gain underflow, in which case the closed loop
    // would be zero everywhere. The checked quotient is NaN instead, which is reported as an error.
    let gain = checked_quotient(g.gain, leading);

    // Return the result.
    Zpk::from_solved(zeros, poles, gain, g.time_domain)
}

/// Connect two transfer functions in parallel.
///
/// # Arguments
///
/// * `g` - First transfer function.
/// * `h` - Second transfer function.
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
    // Keep shared poles as is, instead of duplicating all of them.
    let has_same_poles = g.poles == h.poles;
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
    //
    // Note: The operators cannot return an error, so a failure to solve for the zeros has to panic.
    solve_sum(&term(g, h), &term(h, g), g.time_domain)
        .map(Option::unwrap_or_default)
        .and_then(|(zeros, gain)| Zpk::from_solved(zeros, poles, gain, g.time_domain))
        .unwrap_or_else(|e| panic!("Failed to compute the zeros of the sum: {e}."))
}

/// Connect two transfer functions in series.
///
/// # Arguments
///
/// * `g` - First transfer function.
/// * `h` - Second transfer function.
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
    //
    // Note: If the product of two nonzero gains underflows, the result would be zero everywhere, even
    // if the zeros and poles make up for the small gain. The checked product is NaN in that case, so
    // that it is reported in the same way as an overflow.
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
/// * `g` - Transfer function.
/// * `k` - Scalar.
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

// -----------------------------
// Sums of factored polynomials.
// -----------------------------

/// Computed roots of a polynomial, and its leading coefficient.
type SolvedRoots = (Vec<Complex64>, f64);

/// Polynomial in factored form, `p(x) = k(x - r₁)...(x - rₙ)`.
struct FactoredPolynomial {
    /// Gain, `k`.
    gain: f64,

    /// Roots, `(r₁, ..., rₙ)` (complex roots must be in exact conjugate pairs).
    roots: Vec<Complex64>,
}

impl FactoredPolynomial {
    /// Expand the polynomial in powers of `x - c`.
    ///
    /// # Arguments
    ///
    /// * `center` - Center of the expansion, `c`.
    ///
    /// # Returns
    ///
    /// Coefficients of the polynomial in `y = x - c`. Their magnitudes account for the rounding
    /// errors of the expansion, as well as those in the roots and gain themselves.
    fn expand(&self, center: f64) -> TrackedCoeffs {
        // The roots in y are r - c, which is computed (almost) exactly for roots close to c.
        let mut roots: Vec<Complex64> = self.roots.iter().map(|root| root - center).collect();

        // Always multiply the factors in the same order, so that two polynomials with the same
        // roots cancel exactly.
        roots.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));

        let expanded = polynomial_from_roots(&roots) * self.gain;

        // Product of y + |rᵢ - c| over all the roots. Its coefficients are the sums of the
        // magnitudes of the terms that are added by the expansion.
        let mut magnitude = Polynomial::constant(self.gain.abs());

        // Scale of the errors that are caused by the rounding errors in the roots.
        //
        // Note: The error in r - c is proportional to |r|, and can be much larger than what would
        // be expected from |r - c|. It has to be included for the sum of two polynomials to have
        // the same degree regardless of the center.
        let mut error = Polynomial::zero();
        for root in &self.roots {
            // Product rule, δ(pq) = δp * q + p * δq.
            let factor = Polynomial::from_ascending(&[(root - center).norm(), 1.0]);
            error = error * &factor + &magnitude * root.norm();
            magnitude = magnitude * factor;
        }

        // Add both types of errors. There is always one for each coefficient of the polynomial,
        // unless the polynomial is zero or the magnitude underflows.
        let mut magnitudes = (magnitude + error).coeffs().to_vec();
        magnitudes.resize(expanded.coeffs().len(), 0.0);

        // Return the result.
        TrackedCoeffs {
            values: expanded.coeffs().to_vec(),
            magnitudes,
        }
    }

    /// Evaluate the polynomial and its derivative without expanding the polynomial.
    ///
    /// # Arguments
    ///
    /// * `x` - Evaluation point, `x ∈ ℂ`.
    ///
    /// # Returns
    ///
    /// * `value` - Value of the polynomial, `p(x) ∈ ℂ`.
    /// * `derivative` - Value of the derivative, `p'(x) ∈ ℂ`.
    ///
    /// Neither of these can overflow or underflow.
    fn eval(&self, x: Complex64) -> (ScaledComplex, ScaledComplex) {
        // Including one more factor, (x - r), changes the product from v to v(x - r), and its
        // derivative from d to d(x - r) + v.
        //
        // Note: Unlike p(x) * Σ 1 / (x - rᵢ), this does not divide by zero if x is a root.
        let value = ScaledComplex::new(Complex64::new(self.gain, 0.0));
        let derivative = ScaledComplex::new(Complex64::ZERO);
        self.roots.iter().fold((value, derivative), |(v, d), root| {
            let factor = ScaledComplex::new(x - root);
            (v * factor, d * factor + v)
        })
    }
}

/// Solve for the roots of the sum of two polynomials in factored form.
///
/// In discrete time, slow poles (relative to the sample rate) are all close to `z = 1`. In powers
/// of `z`, the coefficients of such polynomials cancel almost completely near `z = 1`, so their
/// rounding errors can move the roots across the unit circle. Powers of `z - 1` don't have this
/// issue, but are in turn less accurate for roots close to `z = 0` (e.g. from time delays).
/// Therefore, this solves for the roots both ways, and starts from the more accurate result.
///
/// If there are roots close to both points, neither expansion is accurate for all of them. In
/// continuous time, the expansion is also inaccurate for high orders. In both cases, the remaining
/// errors are removed by refining the roots without expanding the polynomials (see
/// [`refine_roots`]).
///
/// If the leading coefficients of the polynomials cancel, the sum has fewer roots than they do.
/// Leading coefficients that are indistinguishable from rounding errors are treated as zero, since
/// they would otherwise introduce roots close to infinity.
///
/// Roots that are shared by both polynomials are also roots of the sum, so they are kept exactly
/// instead of being solved for (see [`split_shared_roots`]).
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
/// * `time_domain` - Time domain.
///
/// # Returns
///
/// * `roots` - Roots of `p(x) + q(x)`, in no particular order.
/// * `leading` - Leading coefficient of `p(x) + q(x)`.
///
/// This is [`None`] if the sum is zero everywhere (to within rounding errors).
///
/// # Errors
///
/// * [`TransferFunctionError::NonFinite`] if the (normalized) coefficients of the sum are not
///   finite.
/// * [`TransferFunctionError::NoConvergence`] if the eigenvalue solver does not converge.
fn solve_sum(
    p: &FactoredPolynomial,
    q: &FactoredPolynomial,
    time_domain: TimeDomain,
) -> Result<Option<SolvedRoots>, TransferFunctionError> {
    // Factor out the shared roots, p(x) + q(x) = c(x) * (p̃(x) + q̃(x)), and only solve for the
    // others.
    //
    // Note: This is not just an optimization. If the lowest coefficients of the expanded sum
    // underflow, some of its roots are incorrectly computed as zero. If zero is also a shared root,
    // p and q are both zero there, so it would not be possible to tell that those roots are wrong.
    let (p, q, shared) = split_shared_roots(p, q);
    let (p, q) = (&p, &q);

    // Solve for the roots using an expansion in powers of x - c.
    let solve = |center: f64| -> Result<Option<SolvedRoots>, TransferFunctionError> {
        // Expand the sum, and remove the leading coefficients that cancel.
        let mut sum = p.expand(center);
        sum.add_scaled(&q.expand(center), 1.0);
        let sum = sum.trim_leading();

        // Solve for the roots, unless the sum is zero everywhere.
        sum.leading_coeff()
            .map(|leading| {
                // Shift the roots back from x - c to x.
                let roots = solve_roots(&sum)?.iter().map(|y| y + center).collect();
                Ok((roots, leading))
            })
            .transpose()
    };

    // Expand in powers of s or z. In discrete time, also expand in powers of z - 1.
    let around_zero = solve(0.0);
    let around_one = match time_domain {
        TimeDomain::Continuous => Ok(None),
        TimeDomain::Discrete { .. } => solve(1.0),
    };

    // Choose between the solutions.
    let solution = match (around_zero, around_one) {
        (Ok(Some(a)), Ok(Some(b))) => {
            let use_b = if a.0.len() == b.0.len() {
                // Use the more accurate of the two solutions.
                sum_residual(p, q, &b.0) < sum_residual(p, q, &a.0)
            } else {
                // The leading coefficient does not depend on the center, but its rounding error
                // does. If it is significant for either center, it is not zero.
                b.0.len() > a.0.len()
            };
            Ok(Some(if use_b { b } else { a }))
        }

        // Only the second solution exists. If the first expansion is zero to within its rounding
        // errors, the second one can still be accurate enough to tell that the sum is not zero.
        (Err(_) | Ok(None), Ok(Some(b))) => Ok(Some(b)),

        // Only the first solution exists, or neither of them do.
        (a, _) => a,
    };

    // Remove the errors that are caused by the expansion, and include the shared roots again. These
    // do not affect the leading coefficient, since c(x) is monic.
    solution.map(|solved| {
        solved.map(|(roots, leading)| (concat(&refine_roots(p, q, roots), &shared), leading))
    })
}

/// Factor the shared roots out of two polynomials.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x) = c(x) * p̃(x)`.
/// * `q` - Second polynomial, `q(x) = c(x) * q̃(x)`.
///
/// # Returns
///
/// * `p_rest` - First polynomial without the shared roots, `p̃(x)`.
/// * `q_rest` - Second polynomial without the shared roots, `q̃(x)`.
/// * `shared` - Roots of `c(x)`, which are those that are exactly the same in both polynomials. A
///   repeated root is included as many times as it occurs in both of them.
fn split_shared_roots(
    p: &FactoredPolynomial,
    q: &FactoredPolynomial,
) -> (FactoredPolynomial, FactoredPolynomial, Vec<Complex64>) {
    // Match each root of p with a root of q that has not been matched yet.
    //
    // Note: Conjugate pairs are exact, so both roots of a pair are either matched or not.
    let mut q_roots = q.roots.clone();
    let (shared, p_roots) = p.roots.iter().partition(|&root| {
        let matching = q_roots.iter().position(|other| other == root);
        matching.map(|i| q_roots.remove(i)).is_some()
    });

    // The gains stay with the remaining factors.
    let p_rest = FactoredPolynomial {
        gain: p.gain,
        roots: p_roots,
    };
    let q_rest = FactoredPolynomial {
        gain: q.gain,
        roots: q_roots,
    };
    (p_rest, q_rest, shared)
}

/// Refine the computed roots of the sum of two polynomials, without expanding the polynomials.
///
/// This uses the Aberth method, which is Newton's method with an additional term that makes the
/// roots repel each other, so that no two of them converge to the same root. The polynomials are
/// only evaluated in factored form, which is accurate everywhere. The result is therefore not
/// limited by the rounding errors of the expanded coefficients.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
/// * `roots` - Approximate roots of `p(x) + q(x)`.
///
/// # Returns
///
/// Refined roots, with complex roots in exact conjugate pairs. If refining the roots does not make
/// them more accurate, this is `roots` as is.
///
/// # Note
///
/// If a root is shared by both polynomials, every approximate root that is equal to it is
/// considered exact, even if there are more of those than there should be. Shared roots should
/// therefore be factored out first (see [`split_shared_roots`]).
///
/// # References
///
/// * \[1\] O. Aberth, "Iteration Methods for Finding all Zeros of a Polynomial Simultaneously",
///   Mathematics of Computation, 1973.
fn refine_roots(
    p: &FactoredPolynomial,
    q: &FactoredPolynomial,
    roots: Vec<Complex64>,
) -> Vec<Complex64> {
    /// Maximum number of times to update each root. Typically, fewer than 20 are needed.
    const MAX_ITERATIONS: usize = 100;

    /// Rotation of the first update of each root.
    ///
    /// The updates of real roots are real, so two real roots could otherwise never become a complex
    /// conjugate pair. The reverse is also true, since the updates preserve conjugate symmetry.
    const FIRST_ROTATION: Complex64 = Complex64::new(1.0, 0.1);

    /// Largest backward error for which the refined roots are always considered plausible.
    const MAX_BACKWARD_ERROR: f64 = 1e-10;

    // The rounding error of evaluating a polynomial in factored form grows with its number of
    // factors.
    #[allow(clippy::cast_precision_loss)]
    let residual_tol = f64::EPSILON * p.roots.len().max(q.roots.len()) as f64;

    // Keep track of which roots still have to be refined.
    let mut refined = roots.clone();
    let mut is_converged = vec![false; refined.len()];

    // Refine the roots until all of them have converged.
    for iteration in 0..MAX_ITERATIONS {
        for i in 0..refined.len() {
            // Skip roots that have already converged. This includes any roots that were accurate to
            // begin with, which are therefore not changed.
            let x = refined[i];
            is_converged[i] = is_converged[i] || relative_residual(p, q, x) <= residual_tol;
            if is_converged[i] {
                continue;
            }

            // Repulsion from the other roots, Σ 1 / (x - xⱼ).
            //
            // Note: Roots that are equal to x are left out to avoid dividing by zero. They separate
            // by themselves, since the roots are updated one at a time.
            let repulsion: Complex64 = refined
                .iter()
                .filter(|&&other| other != x)
                .map(|other| {
                    // The reciprocal squares the magnitude, which can underflow.
                    //
                    // Note: The square can also overflow, but the repulsion is then negligible, and
                    // it is correctly computed as zero.
                    let difference = x - other;
                    if difference.norm_sqr() < f64::MIN_POSITIVE {
                        let (mantissa, exponent) = rescale(difference);
                        mul_exp2_complex(mantissa.inv(), -exponent)
                    } else {
                        difference.inv()
                    }
                })
                .sum();

            // Aberth update, f / (f' - f * Σ 1 / (x - xⱼ)), where f(x) = p(x) + q(x).
            //
            // Note: Both f and f' are divided by the same power of two, which cancels. It is based on
            // the larger of the two, since f' can be negligible far away from the roots.
            let ((p_value, p_derivative), (q_value, q_derivative)) = (p.eval(x), q.eval(x));
            let (f, df) = (p_value + q_value, p_derivative + q_derivative);
            let exponent = (f + df).exponent;
            let (f, df) = (f.relative_to(exponent), df.relative_to(exponent));
            let mut step = f / (df - f * repulsion);
            if iteration == 0 {
                step *= FIRST_ROTATION;
            }

            // The update is not defined at a stationary point, or if there is an overflow. Leave
            // the root as is, since moving the other roots can resolve this.
            if !step.is_finite() {
                continue;
            }

            // Update the root.
            refined[i] = x - step;
        }

        // Stop once all the roots have converged.
        if is_converged.iter().all(|&c| c) {
            break;
        }
    }

    // The roots were updated independently, so conjugate pairs no longer match exactly.
    let refined = symmetrize_conjugates(refined);

    // Only use the refined roots if they are more accurate.
    //
    // Note: The residual of any inaccurate root is close to 1, regardless of how inaccurate it is.
    // Therefore, also check that no root has moved far away from where it should be.
    let has_diverged = sum_backward_error(p, q, &refined)
        > f64::max(MAX_BACKWARD_ERROR, 2.0 * sum_backward_error(p, q, &roots));
    if !has_diverged && sum_residual(p, q, &refined) < sum_residual(p, q, &roots) {
        refined
    } else {
        roots
    }
}

/// Make approximate roots of a polynomial with real coefficients exactly symmetric about the real
/// axis.
///
/// # Arguments
///
/// * `roots` - Approximate roots.
///
/// # Returns
///
/// The same number of roots, in no particular order. Each root is either exactly real, or part of
/// an exact conjugate pair.
fn symmetrize_conjugates(mut roots: Vec<Complex64>) -> Vec<Complex64> {
    // Start with the roots that are the furthest from the real axis, since those are the easiest to
    // tell apart from real roots. They are taken from the end.
    roots.sort_by(|a, b| a.im.abs().total_cmp(&b.im.abs()));

    // Match each root with its conjugate.
    let mut symmetric = Vec::with_capacity(roots.len());
    while let Some(root) = roots.pop() {
        // Find the remaining root that is the closest to the conjugate of this one.
        let distance = |other: &Complex64| (other - root.conj()).norm();
        let closest =
            (0..roots.len()).min_by(|&i, &j| distance(&roots[i]).total_cmp(&distance(&roots[j])));

        match closest {
            // The other root is the conjugate of this one, so average them.
            Some(i) if distance(&roots[i]) < distance(&root) => {
                let mean = (root + roots.swap_remove(i).conj()) / 2.0;
                symmetric.extend([mean, mean.conj()]);
            }

            // This root is closer to its own conjugate than any other root is, so it is real.
            _ => symmetric.push(Complex64::new(root.re, 0.0)),
        }
    }

    // Return the result.
    symmetric
}

/// Measure how accurately a root of the sum of two polynomials has been solved for.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
/// * `x` - Computed root of `p(x) + q(x)`.
///
/// # Returns
///
/// Relative residual, `|p(x) + q(x)| / (|p(x)| + |q(x)|)`, not counting the part of the numerator
/// that can be caused by rounding `x`. This is 0 for an exact root and at most 1 (barring rounding
/// errors), or NaN if it cannot be computed.
fn relative_residual(p: &FactoredPolynomial, q: &FactoredPolynomial, x: Complex64) -> f64 {
    /// Relative rounding error of a computed root.
    const ROOT_RTOL: f64 = 2.0 * f64::EPSILON;

    // Note: The polynomials are evaluated in factored form, which is accurate for all roots.
    let ((p_value, p_derivative), (q_value, q_derivative)) = (p.eval(x), q.eval(x));

    // Divide the values by a common power of two, so that they are only zero at an actual root.
    let sum = p_value + q_value;
    let magnitude =
        p_value.relative_to(sum.exponent).norm() + q_value.relative_to(sum.exponent).norm();

    // A root that is shared by both polynomials is exact.
    if magnitude == 0.0 {
        return 0.0;
    }

    // Changing x by δ changes the sum by up to about δ(|p'(x)| + |q'(x)|).
    //
    // Note: This matters for a root of the sum that is extremely close to a root of p or q. The
    // closest floating-point number can then be the root of p or q itself, where the numerator and
    // the denominator are equal. Without this, such a root would appear to be completely wrong.
    let slope_exponent = (p_derivative + q_derivative).exponent;
    let slope = p_derivative.relative_to(slope_exponent).norm()
        + q_derivative.relative_to(slope_exponent).norm();
    let (x_norm, x_exponent) = rescale_real(x.norm());
    let rounding_error = mul_exp2(
        ROOT_RTOL * x_norm * slope,
        x_exponent + slope_exponent - sum.exponent,
    );

    // Note: Unlike `f64::max`, this comparison does not hide NaN.
    let residual = sum.mantissa.norm() - rounding_error;
    if residual <= 0.0 {
        0.0
    } else {
        residual / magnitude
    }
}

/// Compute the largest backward error of the roots of the sum of two polynomials.
///
/// Unlike [`relative_residual`], this is small for a computed root that is as close as possible to
/// one of multiple roots that are almost equal. However, it does not show whether a root that is
/// much smaller than the others is accurate.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
/// * `roots` - Computed roots of `p(x) + q(x)`.
///
/// # Returns
///
/// Largest value of `|p(x) + q(x)| / (P(|x|) + Q(|x|))` over all the roots, where `P` and `Q` are
/// `p` and `q` with `|k|(x + |r₁|)...(x + |rₙ|)` instead of `k(x - r₁)...(x - rₙ)`. This is at most
/// 1 (barring rounding errors).
fn sum_backward_error(p: &FactoredPolynomial, q: &FactoredPolynomial, roots: &[Complex64]) -> f64 {
    // Polynomials whose values are the largest possible magnitudes of p and q for a given |x|.
    let bound = |p: &FactoredPolynomial| FactoredPolynomial {
        gain: p.gain.abs(),
        roots: p.roots.iter().map(|r| Complex64::from(-r.norm())).collect(),
    };
    let (p_bound, q_bound) = (bound(p), bound(q));

    // Compute the error of each root.
    let error = |&x: &Complex64| {
        let magnitude = p_bound.eval(x.norm().into()).0 + q_bound.eval(x.norm().into()).0;
        let sum = p.eval(x).0 + q.eval(x).0;

        // The bound is only zero for an exact root at zero.
        if magnitude.mantissa == Complex64::ZERO {
            0.0
        } else {
            sum.relative_to(magnitude.exponent).norm() / magnitude.mantissa.norm()
        }
    };

    // Return the largest error.
    roots.iter().map(error).fold(0.0, f64::max)
}

/// Measure how accurately the roots of the sum of two polynomials have been solved for.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
/// * `roots` - Computed roots of `p(x) + q(x)`.
///
/// # Returns
///
/// Sum of the relative residuals of all the roots (see [`relative_residual`]). This is `∞` if it
/// cannot be computed.
fn sum_residual(p: &FactoredPolynomial, q: &FactoredPolynomial, roots: &[Complex64]) -> f64 {
    // Add up the residuals of the individual roots.
    let residual: f64 = roots.iter().map(|&x| relative_residual(p, q, x)).sum();

    // Overflow can result in NaN, which would not compare as larger than other residuals.
    if residual.is_nan() {
        f64::INFINITY
    } else {
        residual
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn test_eval_derivative() {
        // p(x) = 2(x - 1)(x + 3) = 2x² + 4x - 6, so p'(x) = 4x + 4.
        let p = FactoredPolynomial {
            gain: 2.0,
            roots: vec![Complex64::new(1.0, 0.0), Complex64::new(-3.0, 0.0)],
        };

        // This includes a root of the polynomial, x = 1.
        for x in [Complex64::new(1.0, 0.0), Complex64::new(0.5, 2.0)] {
            assert!((p.eval_derivative(x) - (4.0 * x + 4.0)).norm() < 1e-14);
        }
    }

    /// A root of the sum can be so close to a root of `p` that both round to the same number. It
    /// must then be considered exact, even though `p(x) + q(x) = q(x)` there.
    #[test]
    fn test_relative_residual_rounded_root() {
        // (x + 0.5)(x - 1) + 1e-20 has a root at x ≈ -0.5 + 6.7e-21.
        let p = FactoredPolynomial {
            gain: 1.0,
            roots: vec![Complex64::new(-0.5, 0.0), Complex64::new(1.0, 0.0)],
        };
        let q = FactoredPolynomial {
            gain: 1e-20,
            roots: vec![],
        };
        assert_eq!(relative_residual(&p, &q, Complex64::new(-0.5, 0.0)), 0.0);

        // The residual is still large if x is inaccurate by more than its rounding error.
        assert!(relative_residual(&p, &q, Complex64::new(-0.5 + 1e-14, 0.0)) > 0.9);
    }

    /// Refining the roots must be able to turn real roots into complex ones, and vice versa.
    #[test]
    fn test_refine_roots_real_and_complex() {
        // Each case has p(x) = x², q(x) = k, and poor approximations of the roots of x² + k.
        let real = [Complex64::new(0.4, 0.0), Complex64::new(-0.7, 0.0)];
        let complex = [Complex64::new(0.2, 0.6), Complex64::new(0.2, -0.6)];
        for (k, approximate, expected) in [
            (1.0, real, Complex64::new(0.0, 1.0)),
            (-1.0, complex, Complex64::new(1.0, 0.0)),
        ] {
            let p = FactoredPolynomial {
                gain: 1.0,
                roots: vec![Complex64::new(0.0, 0.0); 2],
            };
            let q = FactoredPolynomial {
                gain: k,
                roots: vec![],
            };

            // The roots are ±√(-k).
            let refined = refine_roots(&p, &q, approximate.to_vec());
            assert_eq!(refined.len(), 2);
            for root in [expected, -expected] {
                assert!(refined.iter().any(|r| (r - root).norm() < 1e-14));
            }
        }
    }

    /// Roots that are already exact must not be changed.
    #[test]
    fn test_refine_roots_exact() {
        // (x - 1)(x - 2) + 2(x - 1) = x(x - 1)
        let one = Complex64::new(1.0, 0.0);
        let p = FactoredPolynomial {
            gain: 1.0,
            roots: vec![one, 2.0 * one],
        };
        let q = FactoredPolynomial {
            gain: 2.0,
            roots: vec![one],
        };
        let roots = vec![one, 0.0 * one];
        assert_eq!(refine_roots(&p, &q, roots.clone()), roots);
    }

    #[test]
    fn test_symmetrize_conjugates() {
        // An approximate conjugate pair, and two real roots that are close to each other.
        let symmetric = symmetrize_conjugates(vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(0.5, 1e-9),
            Complex64::new(1.5, -2.5),
            Complex64::new(0.6, 1e-9),
        ]);
        assert_eq!(
            symmetric,
            [
                Complex64::new(1.25, -2.25),
                Complex64::new(1.25, 2.25),
                Complex64::new(0.6, 0.0),
                Complex64::new(0.5, 0.0),
            ]
        );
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

    impl FactoredPolynomial {
        /// Evaluate only the derivative of the polynomial, as an unscaled number.
        ///
        /// # Arguments
        ///
        /// * `x` - Evaluation point, `x ∈ ℂ`.
        ///
        /// # Returns
        ///
        /// Value of the derivative, `p'(x) ∈ ℂ`.
        fn eval_derivative(&self, x: Complex64) -> Complex64 {
            self.eval(x).1.relative_to(0)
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

    #[test]
    fn test_split_shared_roots() {
        // The pair and one of the zero roots are shared, but -1 and the other zero root are not.
        let (zero, one) = (Complex64::ZERO, Complex64::ONE);
        let (r, r_conj) = (Complex64::new(-2.0, 3.0), Complex64::new(-2.0, -3.0));
        let p = FactoredPolynomial {
            gain: 2.0,
            roots: vec![zero, r, r_conj, zero],
        };
        let q = FactoredPolynomial {
            gain: 5.0,
            roots: vec![r_conj, -one, zero, r],
        };
        let (p_rest, q_rest, shared) = split_shared_roots(&p, &q);
        assert_eq!((p_rest.gain, p_rest.roots), (2.0, vec![zero]));
        assert_eq!((q_rest.gain, q_rest.roots), (5.0, vec![-one]));
        assert_eq!(shared, [zero, r, r_conj]);
    }

    #[test]
    fn test_relative_residual_underflow() {
        // p(x) = (x + 1e-170)² and q(x) = 0.5p(x), so p(0) + q(0) = 1.5e-340 is not zero.
        let roots = vec![Complex64::new(-1e-170, 0.0); 2];
        let p = FactoredPolynomial {
            gain: 1.0,
            roots: roots.clone(),
        };
        let q = FactoredPolynomial { gain: 0.5, roots };
        assert_equal_to_decimal!(relative_residual(&p, &q, Complex64::ZERO), 1.0, 14);
        assert_eq!(relative_residual(&p, &q, p.roots[0]), 0.0);
    }
}
