use crate::transfer_function::polynomial::display::{
    format_exponent, format_number, format_polynomial,
};
use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::zpk::conversions::expand_factored;
use num_complex::Complex64;

/// Format a product of a gain and the factors of a monic polynomial.
///
/// # Arguments
///
/// * `gain` - Gain.
/// * `roots` - Roots (complex roots must be in exact conjugate pairs).
/// * `variable` - Name of the variable.
/// * `precision` - Number of decimals of each number. Defaults to as many as are needed to
///   represent them exactly.
///
/// # Returns
///
/// Formatted product, e.g. `2s(s + 1)²(s² + 2s + 5)`. Each conjugate pair is a quadratic factor.
pub(super) fn format_factored(
    gain: f64,
    roots: &[Complex64],
    variable: &str,
    precision: Option<usize>,
) -> String {
    // Collect the distinct roots with their multiplicities. Each conjugate pair is handled by the
    // root with Im(root) > 0.
    let mut distinct: Vec<(Complex64, usize)> = Vec::new();
    for root in roots.iter().filter(|root| root.im >= 0.0) {
        match distinct.iter_mut().find(|(other, _)| other == root) {
            Some((_, multiplicity)) => *multiplicity += 1,
            None => distinct.push((*root, 1)),
        }
    }

    // By convention, the factor for a root at zero is first. The order of the others is kept.
    distinct.sort_by_key(|(root, _)| *root != Complex64::ZERO);

    // Only the gain is left if there are no factors, or if the product is zero.
    if distinct.is_empty() || gain == 0.0 {
        return format_number(gain, precision);
    }

    // Real polynomial with the specified root (and its conjugate, if any).
    //
    // Note: The constant term is NaN if it underflows. Leaving it out would show a root at zero.
    let factor = |root: Complex64| -> Polynomial {
        if root.im == 0.0 {
            expand_factored(1.0, &[root])
        } else {
            expand_factored(1.0, &[root, root.conj()])
        }
    };

    // Check if the gain can be left out.
    #[allow(clippy::float_cmp)] // Only a gain of exactly ±1 can be left out.
    let (is_one, is_minus_one) = (gain == 1.0, gain == -1.0);

    // A single factor by itself does not need parentheses.
    if let [(root, 1)] = distinct[..]
        && is_one
    {
        return format_polynomial(&factor(root), variable, precision);
    }

    // Leave out a gain of one.
    let mut result = if is_one {
        String::new()
    } else if is_minus_one {
        "-".to_string()
    } else {
        format_number(gain, precision)
    };

    // Add each factor. A root at zero does not need parentheses.
    for (root, multiplicity) in distinct {
        if root == Complex64::ZERO {
            result.push_str(variable);
        } else {
            result.push('(');
            result.push_str(&format_polynomial(&factor(root), variable, precision));
            result.push(')');
        }
        result.push_str(&format_exponent(multiplicity));
    }

    // Return the result.
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;

    #[test]
    fn test_format_factored() {
        let pair = [c(-1.0, 2.0), c(-1.0, -2.0)];
        for (gain, roots, expected) in [
            (1.0, &[][..], "1"),
            (-2.5, &[], "-2.5"),
            (0.0, &[c(-1.0, 0.0)], "0"),
            (1.0, &[c(-1.0, 0.0)], "s + 1"),
            (1.0, &[c(0.0, 0.0)], "s"),
            (1.0, &pair, "s² + 2s + 5"),
            (-1.0, &[c(3.0, 0.0)], "-(s - 3)"),
            (4.0, &[c(0.0, 0.0), c(0.0, 0.0)], "4s²"),
            (1.0, &[c(-1.0, 0.0), c(-1.0, 0.0)], "(s + 1)²"),
            (2.0, &[pair[1], c(0.0, 0.0), pair[0]], "2s(s² + 2s + 5)"),
        ] {
            assert_eq!(format_factored(gain, roots, "s", None), expected);
        }
    }

    /// A constant term that underflows must not look like a root at zero.
    #[test]
    fn test_format_factored_underflow() {
        let roots = [c(-1e-170, 1e-170), c(-1e-170, -1e-170)];
        let result = format_factored(1.0, &roots, "s", None);
        assert!(result.contains("NaN"), "{result}");
    }

    #[test]
    fn test_format_factored_precision() {
        let roots = [c(-1.0 / 3.0, 0.0), c(-2.0, 0.0)];
        let result = format_factored(2.0, &roots, "z", Some(2));
        assert_eq!(result, "2.00(z + 0.33)(z + 2.00)");
    }
}
