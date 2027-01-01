use crate::transfer_function::c2d::substitution::Substitution;
use crate::transfer_function::numerics::divide::divide;
use crate::transfer_function::numerics::scaled_complex::ScaledComplex;
use crate::transfer_function::numerics::underflow::is_lost_to_underflow;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function_error::TransferFunctionError;
use crate::transfer_function::zpk::zpk::Zpk;
use num_complex::Complex64;

/// Convert a continuous-time transfer function to discrete time.
///
/// # Arguments
///
/// * `g` - Continuous-time transfer function, `G(s)`.
/// * `substitution` - Substitution for `s`.
/// * `sample_time` - Sample time, `T` \[s\].
///
/// # Returns
///
/// Discrete-time transfer function, `G(z)`.
///
/// # Errors
///
/// * [`TransferFunctionError::InvalidSampleTime`] if the sample time is not positive and finite.
/// * [`TransferFunctionError::NonFinite`] if the zeros, poles, or gain overflow, or if the gain is
///   lost to underflow.
pub(crate) fn substitute_zpk(
    g: &Zpk,
    substitution: &Substitution,
    sample_time: f64,
) -> Result<Zpk, TransferFunctionError> {
    // Map the zeros and poles.
    let (mut zeros, zeros_factor) = map_roots(&g.zeros, substitution);
    let (mut poles, poles_factor) = map_roots(&g.poles, substitution);

    // The factors of 1 / (az + b) only cancel if there are as many zeros as poles. The remaining
    // ones are zeros or poles at z = -b (unless az + b = 1).
    if substitution.a != 0.0 {
        let root = Complex64::new(-substitution.b, 0.0);
        let (n_zeros, n_poles) = (g.zeros.len(), g.poles.len());
        zeros.extend(vec![root; n_poles.saturating_sub(n_zeros)]);
        poles.extend(vec![root; n_zeros.saturating_sub(n_poles)]);
    }

    // Compute the gain. The factors of each conjugate pair are conjugates too, so it is real.
    let scaled_gain = ScaledComplex::new(Complex64::new(g.gain, 0.0)) * zeros_factor / poles_factor;
    let mut gain = scaled_gain.relative_to(0).re;

    // Report an underflow in the same way as an overflow.
    if is_lost_to_underflow(gain, &[(scaled_gain.mantissa.re, scaled_gain.exponent)]) {
        gain = f64::NAN;
    }

    // Return the result.
    Zpk::new(zeros, poles, gain, TimeDomain::Discrete { sample_time })
}

/// Apply the substitution `s = c(z - 1) / (az + b)` to the factors of a monic polynomial.
///
/// Each factor becomes
///
/// ```text
///         (c - ar)z - (c + br)
/// s - r = ────────────────────
///                az + b
/// ```
///
/// # Arguments
///
/// * `roots` - Roots, `r`.
/// * `substitution` - Substitution for `s`.
///
/// # Returns
///
/// * `mapped` - Roots in terms of `z`, `(c + br) / (c - ar)`. Roots for which `c - ar = 0` are
///   mapped to infinity, so they are not included.
/// * `factor` - Product of the leading coefficients of the numerators above.
fn map_roots(roots: &[Complex64], substitution: &Substitution) -> (Vec<Complex64>, ScaledComplex) {
    // Coefficients of the substitution.
    let &Substitution { c, a, b } = substitution;

    // Mapped roots, and the product of the leading coefficients.
    let mut mapped = Vec::with_capacity(roots.len());
    let mut factor = ScaledComplex::new(Complex64::ONE);

    // Variables to store the coefficients of the numerator of each factor.
    let mut leading: Complex64;
    let mut constant: Complex64;

    // Map each root.
    for &root in roots {
        leading = c - a * root;
        constant = c + b * root;
        if leading == Complex64::ZERO {
            // The numerator is constant, so there is no root.
            factor = factor * ScaledComplex::new(-constant);
        } else {
            mapped.push(divide(constant, leading));
            factor = factor * ScaledComplex::new(leading);
        }
    }

    // Return the result.
    (mapped, factor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;

    #[test]
    fn test_map_roots() {
        // With c = 2, a root at 2 is mapped to infinity. Its factor is -(2 + 2) = -4.
        let substitution = Substitution {
            c: 2.0,
            a: 1.0,
            b: 1.0,
        };
        let (mapped, factor) = map_roots(&[c(2.0, 0.0), c(-2.0, 0.0), c(0.0, 0.0)], &substitution);
        assert_eq!(mapped, [c(0.0, 0.0), c(1.0, 0.0)]);

        // The other factors are 2 + 2 = 4 and 2 - 0 = 2.
        assert_eq!(factor.relative_to(0), c(-32.0, 0.0));
    }

    /// The gain should not overflow because of intermediate results.
    #[test]
    fn test_substitute_zpk_many_roots() {
        let roots = vec![c(-1.0, 0.0); 200];
        let g = Zpk::new(roots.clone(), roots, 3.0, TimeDomain::Continuous).unwrap();
        let substitution = Substitution {
            c: 2e6,
            a: 1.0,
            b: 1.0,
        };
        let g = substitute_zpk(&g, &substitution, 1e-6).unwrap();
        assert!((g.gain - 3.0).abs() < 1e-12);
    }

    /// A gain that underflows should not be lost silently.
    #[test]
    fn test_substitute_zpk_gain_underflow() {
        let poles = vec![c(-1.0, 0.0); 2];
        let g = Zpk::new(vec![], poles, 1.0, TimeDomain::Continuous).unwrap();
        let substitution = Substitution {
            c: 1e200,
            a: 1.0,
            b: 1.0,
        };
        assert_eq!(
            substitute_zpk(&g, &substitution, 2e-200),
            Err(TransferFunctionError::NonFinite)
        );
    }
}
