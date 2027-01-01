use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function::TransferFunction;
use std::fmt::{self, Display, Formatter};

/// Formats the transfer function as a fraction, in terms of `s` (continuous time) or `z` (discrete
/// time).
///
/// The numerator and denominator are expanded for [`Rational`](crate::Rational), and factored for
/// [`Zpk`](crate::Zpk). The fraction is left out if the denominator is one, and the sample time is
/// included for discrete-time transfer functions. If a precision is specified (e.g. `{:.3}`), it is
/// the number of decimals of each number in the fraction.
///
/// # Example
///
/// ```
/// use dynsys::{Polynomial, TransferFunction};
///
/// // G(z) = (z + 3) / (z² + 2z + 5) with a sample time of 0.1 s
/// let g = TransferFunction::from_num_den_discrete(
///     Polynomial::from_descending(&[1.0, 3.0]),
///     Polynomial::from_descending(&[1.0, 2.0, 5.0]),
///     0.1,
/// )?;
///
/// // The fraction is followed by the sample time.
/// let expected = [
///     "   z + 3",
///     "───────────",
///     "z² + 2z + 5",
///     "",
///     "Sample time: 0.1 s",
/// ];
/// assert_eq!(g.to_string(), expected.join("\n"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl<B> Display for TransferFunction<B>
where
    B: TransferFunctionBackend,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        // Format the numerator and denominator in terms of the variable of the time domain.
        let time_domain = self.time_domain();
        let (num, den) = self
            .backend
            .format_fraction(time_domain.variable(), f.precision(), Token);

        // Write the fraction, or only the numerator if the denominator is one.
        if let Some(den) = den {
            // Center the numerator and denominator around the fraction bar.
            let num_width = num.chars().count();
            let den_width = den.chars().count();
            let width = num_width.max(den_width);
            writeln!(f, "{}{num}", " ".repeat((width - num_width) / 2))?;
            writeln!(f, "{}", "─".repeat(width))?;
            write!(f, "{}{den}", " ".repeat((width - den_width) / 2))?;
        } else {
            f.write_str(&num)?;
        }

        // Only discrete-time transfer functions have a sample time.
        if let TimeDomain::Discrete { sample_time } = time_domain {
            write!(f, "\n\nSample time: {sample_time} s")?;
        }

        // Return the result.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{c, dtf, tf};
    use crate::transfer_function::rational::rational::Rational;

    #[test]
    fn test_display_rational() {
        let g = tf(&[1.0, 3.0], &[1.0, 2.0, 5.0]);
        assert_eq!(g.to_string(), "   s + 3\n───────────\ns² + 2s + 5");

        // The denominator can also be the narrower one.
        let g = tf(&[1.0, 0.0, -4.0], &[1.0, 0.0]);
        assert_eq!(g.to_string(), "s² - 4\n──────\n  s");
    }

    #[test]
    fn test_display_zpk() {
        let g = TransferFunction::from_zpk_continuous(
            vec![c(-3.0, 0.0)],
            vec![c(0.0, 0.0), c(-1.0, 2.0), c(-1.0, -2.0)],
            10.0,
        )
        .unwrap();
        let expected = "  10(s + 3)\n──────────────\ns(s² + 2s + 5)";
        assert_eq!(g.to_string(), expected);
    }

    #[test]
    fn test_display_precision() {
        let g = tf(&[1.0], &[3.0, 1.0]);
        assert_eq!(format!("{g:.2}"), "  0.33\n────────\ns + 0.33");
        let g = g.to_zpk().unwrap();
        assert_eq!(format!("{g:.2}"), "  0.33\n────────\ns + 0.33");
    }

    /// The fraction is left out if the denominator is one, regardless of the precision.
    #[test]
    fn test_display_static_gain() {
        let g = TransferFunction::<Rational>::from_gain(2.5, TimeDomain::Continuous).unwrap();
        assert_eq!(g.to_string(), "2.5");
        assert_eq!(format!("{g:.2}"), "2.50");
        assert_eq!(g.to_zpk().unwrap().to_string(), "2.5");
        assert_eq!((g * 0.0).to_string(), "0");
    }

    #[test]
    fn test_display_discrete() {
        let g = dtf(&[1.0], &[1.0, -0.5]);
        let expected = "   1\n───────\nz - 0.5\n\nSample time: 0.1 s";
        assert_eq!(g.to_string(), expected);
        let expected = "z\n\nSample time: 0.1 s";
        assert_eq!(dtf(&[1.0, 0.0], &[1.0]).to_string(), expected);
    }
}
