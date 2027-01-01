use crate::transfer_function::polynomial::polynomial::Polynomial;
use std::fmt::{self, Display, Formatter};

/// Smallest magnitude that is written without an exponent if no precision is specified.
const MIN_DECIMAL: f64 = 1e-5;

/// Smallest magnitude above which numbers are written with an exponent.
const MAX_DECIMAL: f64 = 1e16;

/// Formats the polynomial in descending order, e.g. `2x² - x + 0.5`.
///
/// If a precision is specified (e.g. `{:.3}`), it is the number of decimals of each coefficient.
impl Display for Polynomial {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&format_polynomial(self, "x", f.precision()))
    }
}

/// Format a polynomial in descending order.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(x)`.
/// * `variable` - Name of the variable.
/// * `precision` - Number of decimals of each coefficient. Defaults to as many as are needed to
///   represent the coefficients exactly.
///
/// # Returns
///
/// Formatted polynomial. Terms with a coefficient of zero are left out, unless the polynomial is
/// zero.
pub(crate) fn format_polynomial(
    p: &Polynomial,
    variable: &str,
    precision: Option<usize>,
) -> String {
    // The zero polynomial has no terms.
    if p.is_zero() {
        return format_number(0.0, precision);
    }

    // Add one term at a time, starting from the highest power.
    let mut result = String::new();
    for (power, &c) in p.coeffs().iter().enumerate().rev() {
        // Leave out terms that are zero.
        if c == 0.0 {
            continue;
        }

        // The sign of the first term is a prefix, while the others are operators.
        result.push_str(match (result.is_empty(), c < 0.0) {
            (true, true) => "-",
            (true, false) => "",
            (false, true) => " - ",
            (false, false) => " + ",
        });

        // Leave out coefficients of one, except for the constant term.
        #[allow(clippy::float_cmp)] // Only a coefficient of exactly one can be left out.
        let is_one = c.abs() == 1.0;
        if power == 0 || !is_one {
            result.push_str(&format_number(c.abs(), precision));
        }

        // The constant term does not include the variable.
        if power > 0 {
            result.push_str(variable);
            result.push_str(&format_exponent(power));
        }
    }

    // Return the result.
    result
}

/// Format a number.
///
/// # Arguments
///
/// * `x` - Number.
/// * `precision` - Number of decimals. Defaults to as many as are needed to represent the number
///   exactly.
///
/// # Returns
///
/// Formatted number. Very large numbers are written with an exponent (e.g. `1e20`), and so are very
/// small numbers if no precision is specified.
pub(crate) fn format_number(x: f64, precision: Option<usize>) -> String {
    // Infinite values are not affected by either format.
    let is_large = x.abs() >= MAX_DECIMAL;
    let is_small = x != 0.0 && x.abs() < MIN_DECIMAL;

    // Note: A specified precision also applies to small numbers, so that they are rounded to zero.
    match precision {
        Some(precision) if is_large => format!("{x:.precision$e}"),
        Some(precision) => format!("{x:.precision$}"),
        None if is_large || is_small => format!("{x:e}"),
        None => format!("{x}"),
    }
}

/// Format an exponent using superscript digits.
///
/// # Arguments
///
/// * `exponent` - Exponent.
///
/// # Returns
///
/// Formatted exponent (e.g. `¹²`), which is empty for an exponent of one.
pub(crate) fn format_exponent(exponent: usize) -> String {
    // An exponent of one is implied.
    if exponent == 1 {
        return String::new();
    }

    // Replace each digit by its superscript.
    exponent
        .to_string()
        .chars()
        .map(|digit| match digit {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            _ => '⁹',
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_display_polynomial() {
        for (coeffs, expected) in [
            (&[1.0, 3.0, 2.0][..], "x² + 3x + 2"),
            (&[-1.0, 0.0, -1.0, 1.0], "-x³ - x + 1"),
            (&[2.5, 0.0], "2.5x"),
            (&[1.0], "1"),
            (&[-4.0], "-4"),
            (&[], "0"),
            (&[1e20, -1e-7], "1e20x - 1e-7"),
            (&[f64::INFINITY, 0.0], "infx"),
        ] {
            assert_eq!(Polynomial::from_descending(coeffs).to_string(), expected);
        }
    }

    #[test]
    fn test_display_polynomial_precision() {
        let p = Polynomial::from_descending(&[1.0, -2.0 / 3.0, 1e20, 0.001]);
        assert_eq!(format!("{p:.2}"), "x³ - 0.67x² + 1.00e20x + 0.00");
        assert_eq!(format!("{:.1}", Polynomial::zero()), "0.0");
    }

    #[test]
    fn test_format_exponent() {
        assert_eq!(format_exponent(1), "");
        assert_eq!(format_exponent(1_234_567_890), "¹²³⁴⁵⁶⁷⁸⁹⁰");
    }
}
