use crate::transfer_function::numerics::compare_roots::compare_roots;
use crate::transfer_function::numerics::mul_exp2::{mul_exp2, mul_exp2_complex};
use crate::transfer_function::numerics::rescale::{rescale, rescale_real};
use crate::transfer_function::numerics::scaled_complex::ScaledComplex;
use crate::transfer_function::numerics::tracked_coeffs::TrackedCoeffs;
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::conversions::polynomial_from_roots;
use crate::transfer_function::zpk::zpk::solve_roots;
use num_complex::Complex64;

/// Computed roots of a polynomial, and its leading coefficient.
pub(super) type SolvedRoots = (Vec<Complex64>, f64);

/// Polynomial in factored form, `p(x) = k(x - r₁)...(x - rₙ)`.
pub(super) struct FactoredPolynomial {
    /// Gain, `k`.
    pub(super) gain: f64,

    /// Roots, `(r₁, ..., rₙ)` (complex roots must be in exact conjugate pairs).
    pub(super) roots: Vec<Complex64>,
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
        roots.sort_by(compare_roots);

        let expanded = polynomial_from_roots(&roots) * self.gain;

        // Product of y + |rᵢ - c| over all the roots. Its coefficients are the sums of the
        // magnitudes of the terms that are added by the expansion.
        let mut magnitude = Polynomial::constant(self.gain.abs());

        // Scale of the errors that are caused by the rounding errors in the roots.
        //  --> Note: The error in r - c is proportional to |r|, and can be much larger than what
        //      would be expected from |r - c|. It has to be included for the sum of two polynomials
        //      to have the same degree regardless of the center.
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
        //  --> Note: Unlike p(x) * Σ 1 / (x - rᵢ), this does not divide by zero if x is a root.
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
/// * [`TransferFunctionError::NoConvergence`] if the eigenvalue solver does not converge, or if any
///   of the roots are still inaccurate after refining them (see [`has_accurate_roots`]).
pub(super) fn solve_sum(
    p: &FactoredPolynomial,
    q: &FactoredPolynomial,
    time_domain: TimeDomain,
) -> Result<Option<SolvedRoots>, TransferFunctionError> {
    // Factor out the shared roots, p(x) + q(x) = c(x) * (p̃(x) + q̃(x)), and only solve for the
    // others.
    //  --> Note: This is not just an optimization. If the lowest coefficients of the expanded sum
    //      underflow, some of its roots are incorrectly computed as zero. If zero is also a shared
    //      root, p and q are both zero there, so it would not be possible to tell that those roots
    //      are wrong.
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

    // The sum can be zero everywhere.
    let Some((roots, leading)) = solution? else {
        return Ok(None);
    };

    // Remove the errors that are caused by the expansion. Roots that are still wrong must not be
    // returned as if they were valid.
    let roots = refine_roots(p, q, roots);
    if !has_accurate_roots(p, q, &roots) {
        return Err(TransferFunctionError::NoConvergence);
    }

    // Include the shared roots again. These do not affect the leading coefficient, since c(x) is
    // monic.
    Ok(Some(([roots, shared].concat(), leading)))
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
    //  --> Note: Conjugate pairs are exact, so both roots of a pair are either matched or not.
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
    /// Maximum number of times to update each root. Typically, fewer than 20 are needed, but it can
    /// take hundreds for orders above 250, where the initial approximations are poor.
    const MAX_ITERATIONS: usize = 1000;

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
            if is_converged[i] {
                continue;
            }
            let x = refined[i];
            let (p_eval, q_eval) = (p.eval(x), q.eval(x));
            is_converged[i] = residual_from_values(p_eval, q_eval, x) <= residual_tol;
            if is_converged[i] {
                continue;
            }

            // Repulsion from the other roots, Σ 1 / (x - xⱼ).
            //  --> Note: Roots that are equal to x are left out to avoid dividing by zero. They
            //      separate by themselves, since the roots are updated one at a time.
            let repulsion: Complex64 = refined
                .iter()
                .filter(|&&other| other != x)
                .map(|other| {
                    // The reciprocal squares the magnitude, which can underflow.
                    //  --> Note: The square can also overflow, but the repulsion is then
                    //      negligible, and it is correctly computed as zero.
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
            //  --> Note: Both f and f' are divided by the same power of two, which cancels. It is
            //      based on the larger of the two, since f' can be negligible far away from the
            //      roots.
            let ((p_value, p_derivative), (q_value, q_derivative)) = (p_eval, q_eval);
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
    //  --> Note: The residual of any inaccurate root is close to 1, regardless of how inaccurate it
    //      is. Therefore, also check that no root has moved far away from where it should be.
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
    // Note: The polynomials are evaluated in factored form, which is accurate for all roots.
    residual_from_values(p.eval(x), q.eval(x), x)
}

/// Compute the relative residual from polynomials that have already been evaluated.
///
/// # Arguments
///
/// * `p_eval` - Value and derivative of the first polynomial, `p(x)` and `p'(x)`.
/// * `q_eval` - Value and derivative of the second polynomial, `q(x)` and `q'(x)`.
/// * `x` - Computed root of `p(x) + q(x)`.
///
/// # Returns
///
/// Relative residual (see [`relative_residual`]).
fn residual_from_values(
    (p_value, p_derivative): (ScaledComplex, ScaledComplex),
    (q_value, q_derivative): (ScaledComplex, ScaledComplex),
    x: Complex64,
) -> f64 {
    /// Relative rounding error of a computed root.
    const ROOT_RTOL: f64 = 2.0 * f64::EPSILON;

    // Divide the values by a common power of two, so that they are only zero at an actual root.
    let sum = p_value + q_value;
    let magnitude =
        p_value.relative_to(sum.exponent).norm() + q_value.relative_to(sum.exponent).norm();

    // A root that is shared by both polynomials is exact.
    if magnitude == 0.0 {
        return 0.0;
    }

    // Changing x by δ changes the sum by up to about δ(|p'(x)| + |q'(x)|).
    //  --> Note: This matters for a root of the sum that is extremely close to a root of p or q.
    //      The closest floating-point number can then be the root of p or q itself, where the
    //      numerator and the denominator are equal. Without this, such a root would appear to be
    //      completely wrong.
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

/// Check that none of the computed roots of the sum of two polynomials are completely wrong.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
/// * `roots` - Computed roots of `p(x) + q(x)`.
///
/// # Returns
///
/// `false` if `p(x) + q(x)` is not close to zero at one of the roots, and a small relative error in
/// that root cannot explain it, `true` otherwise.
///
/// # Note
///
/// The residual is not sufficient by itself. It is close to 1 for a root that is almost equal to a
/// repeated root of `p` or `q`, even if that root is as accurate as it can be.
fn has_accurate_roots(p: &FactoredPolynomial, q: &FactoredPolynomial, roots: &[Complex64]) -> bool {
    /// Largest relative residual for which a root is always considered accurate.
    const MAX_RESIDUAL: f64 = 1e-2;

    /// Largest relative error of a root that is considered accurate.
    const MAX_ROOT_ERROR: f64 = 1e-6;

    // Check each of the roots.
    roots.iter().all(|&x| {
        if relative_residual(p, q, x) <= MAX_RESIDUAL {
            return true;
        }

        // Changing x by up to δ changes p(x) by at most |k|(|x - r₁| + δ)...(|x - rₙ| + δ) - |p(x)|.
        let delta = MAX_ROOT_ERROR * x.norm();
        let largest_change = |p: &FactoredPolynomial| {
            let gain = ScaledComplex::new(p.gain.abs().into());
            let bound = p.roots.iter().fold(gain, |bound, root| {
                bound * ScaledComplex::new(((x - root).norm() + delta).into())
            });
            let value = p.eval(x).0.relative_to(bound.exponent).norm();
            ScaledComplex {
                mantissa: (bound.mantissa.re - value).into(),
                exponent: bound.exponent,
            }
        };

        // Compare this to the actual value of the sum.
        let change = largest_change(p) + largest_change(q);
        let sum = p.eval(x).0 + q.eval(x).0;
        sum.relative_to(change.exponent).norm() <= change.mantissa.re
    })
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
    use numtest::*;
    use std::f64::consts::PI;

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

    /// Poor approximations can take more than 100 iterations to converge. Stopping too early used to
    /// give wrong closed-loop poles for orders of about 300.
    ///
    /// Note: Such high orders are not tested directly, since that is slow without optimizations.
    #[test]
    fn test_refine_roots_slow_convergence() {
        // (x + 1)⁶⁰ + 1 has roots on a unit circle around -1.
        let p = FactoredPolynomial {
            gain: 1.0,
            roots: vec![-Complex64::ONE; 60],
        };
        let q = FactoredPolynomial {
            gain: 1.0,
            roots: vec![],
        };

        // Start far away from all of them.
        let approximate: Vec<Complex64> = (0..60)
            .map(|i| Complex64::from_polar(1e3, (f64::from(i) + 0.5) * PI / 30.0))
            .collect();
        assert!(!has_accurate_roots(&p, &q, &approximate));
        let refined = refine_roots(&p, &q, approximate);
        assert!(has_accurate_roots(&p, &q, &refined));
        for root in refined {
            assert!(((root + 1.0).norm() - 1.0).abs() < 1e-13);
        }
    }

    /// Only roots that are completely wrong are inaccurate, not those that are almost equal to a
    /// repeated root of one of the polynomials.
    #[test]
    fn test_has_accurate_roots() {
        // (x - 1)² - 1e-40 has roots at 1 ± 1e-20, which both round to 1.
        let one = Complex64::ONE;
        let p = FactoredPolynomial {
            gain: 1.0,
            roots: vec![one; 2],
        };
        let q = FactoredPolynomial {
            gain: -1e-40,
            roots: vec![],
        };
        assert!(relative_residual(&p, &q, one) > 0.9);
        assert!(has_accurate_roots(&p, &q, &[one; 2]));

        // A single wrong root is enough.
        assert!(!has_accurate_roots(&p, &q, &[one, 1.1 * one]));
        assert!(!has_accurate_roots(&p, &q, &[one, Complex64::ZERO]));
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
}
