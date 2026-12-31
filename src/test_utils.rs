use crate::transfer_function::polynomial::polynomial::Polynomial;
use crate::transfer_function::rational::rational::Rational;
use crate::transfer_function::transfer_function::TransferFunction;
use num_complex::Complex64;

/// Construct a complex number.
///
/// # Arguments
///
/// * `re` - Real part.
/// * `im` - Imaginary part.
///
/// # Returns
///
/// Complex number.
pub(crate) fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Construct a continuous-time transfer function.
///
/// # Arguments
///
/// * `num` - Numerator coefficients in descending order.
/// * `den` - Denominator coefficients in descending order.
///
/// # Returns
///
/// Transfer function.
///
/// # Panics
///
/// If the transfer function is not valid.
pub(crate) fn tf(num: &[f64], den: &[f64]) -> TransferFunction<Rational> {
    TransferFunction::from_num_den_continuous(
        Polynomial::from_descending(num),
        Polynomial::from_descending(den),
    )
    .unwrap()
}

/// Construct a discrete-time transfer function with a sample time of 0.1 s.
///
/// # Arguments
///
/// * `num` - Numerator coefficients in descending order.
/// * `den` - Denominator coefficients in descending order.
///
/// # Returns
///
/// Transfer function.
///
/// # Panics
///
/// If the transfer function is not valid.
pub(crate) fn dtf(num: &[f64], den: &[f64]) -> TransferFunction<Rational> {
    TransferFunction::from_num_den_discrete(
        Polynomial::from_descending(num),
        Polynomial::from_descending(den),
        0.1,
    )
    .unwrap()
}
