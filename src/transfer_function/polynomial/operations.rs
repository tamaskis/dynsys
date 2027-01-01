use crate::transfer_function::polynomial::polynomial::Polynomial;
use std::ops::{Add, Mul, Neg, Sub};

/// Add two polynomials.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
///
/// # Returns
///
/// Sum, `p(x) + q(x)`.
fn add(p: &Polynomial, q: &Polynomial) -> Polynomial {
    // Order the polynomials by their number of coefficients.
    let (long, short) = if p.coeffs().len() >= q.coeffs().len() {
        (p, q)
    } else {
        (q, p)
    };

    // Add the coefficients of the shorter polynomial to those of the longer one.
    let mut coeffs = long.coeffs().to_vec();
    for (a, &b) in coeffs.iter_mut().zip(short.coeffs()) {
        *a += b;
    }

    // Return the result.
    Polynomial::from_vec(coeffs)
}

/// Subtract one polynomial from another.
///
/// # Arguments
///
/// * `p` - Polynomial to subtract from, `p(x)`.
/// * `q` - Polynomial to subtract, `q(x)`.
///
/// # Returns
///
/// Difference, `p(x) - q(x)`.
fn sub(p: &Polynomial, q: &Polynomial) -> Polynomial {
    add(p, &-q)
}

/// Multiply two polynomials.
///
/// # Arguments
///
/// * `p` - First polynomial, `p(x)`.
/// * `q` - Second polynomial, `q(x)`.
///
/// # Returns
///
/// Product, `p(x) * q(x)`.
fn mul(p: &Polynomial, q: &Polynomial) -> Polynomial {
    // The number of coefficients below is only valid for nonzero polynomials.
    if p.is_zero() || q.is_zero() {
        return Polynomial::zero();
    }

    // The coefficient of xᵏ is the sum of aᵢbⱼ over all i + j = k.
    let mut coeffs = vec![0.0; p.coeffs().len() + q.coeffs().len() - 1];
    for (i, &a) in p.coeffs().iter().enumerate() {
        for (c, &b) in coeffs[i..].iter_mut().zip(q.coeffs()) {
            *c += a * b;
        }
    }

    // Return the result.
    Polynomial::from_vec(coeffs)
}

/// Multiply a polynomial by a scalar.
///
/// # Arguments
///
/// * `p` - Polynomial, `p(x)`.
/// * `k` - Scalar, `k`.
///
/// # Returns
///
/// Scaled polynomial, `k * p(x)`.
fn scale(p: &Polynomial, k: f64) -> Polynomial {
    Polynomial::from_vec(p.coeffs().iter().map(|&c| c * k).collect())
}

impl_binary_operator!(Polynomial, Add, add);
impl_binary_operator!(Polynomial, Sub, sub);
impl_binary_operator!(Polynomial, Mul, mul);
impl_scalar_operators!(Polynomial, scale);

#[cfg(test)]
mod tests {
    use super::*;

    /// Construct two polynomials of different degrees.
    ///
    /// # Returns
    ///
    /// * `p` - Polynomial, `p(x) = x² + 3x + 2`.
    /// * `q` - Polynomial, `q(x) = x - 1`.
    fn polynomials() -> (Polynomial, Polynomial) {
        (
            Polynomial::from_descending(&[1.0, 3.0, 2.0]),
            Polynomial::from_descending(&[1.0, -1.0]),
        )
    }

    #[test]
    fn test_add() {
        let (p, q) = polynomials();
        let expected = Polynomial::from_descending(&[1.0, 4.0, 1.0]);
        assert_eq!(&p + &q, expected);
        assert_eq!(&q + &p, expected);
        assert_eq!(&p + q.clone(), expected);
        assert_eq!(p.clone() + &q, expected);
        assert_eq!(p + q, expected);
    }

    #[test]
    fn test_sub() {
        let (p, q) = polynomials();
        assert_eq!(&p - &q, Polynomial::from_descending(&[1.0, 2.0, 3.0]));
        assert_eq!(&q - &p, Polynomial::from_descending(&[-1.0, -2.0, -3.0]));
    }

    #[test]
    fn test_sub_reduces_degree() {
        let p = Polynomial::from_descending(&[1.0, 3.0, 2.0]);
        let q = Polynomial::from_descending(&[1.0, 1.0, 2.0]);
        assert_eq!(&p - &q, Polynomial::from_descending(&[2.0, 0.0]));
        assert!((&p - &p).is_zero());
    }

    #[test]
    fn test_mul() {
        let (p, q) = polynomials();
        let expected = Polynomial::from_descending(&[1.0, 2.0, -1.0, -2.0]);
        assert_eq!(&p * &q, expected);
        assert_eq!(&q * &p, expected);
        assert_eq!(&p * Polynomial::one(), p);
        assert!((&p * Polynomial::zero()).is_zero());
        assert!((Polynomial::zero() * &p).is_zero());
    }

    #[test]
    fn test_mul_scalar() {
        let (p, _) = polynomials();
        assert_eq!(&p * 2.0, Polynomial::from_descending(&[2.0, 6.0, 4.0]));
        assert_eq!(2.0 * &p, &p * 2.0);
        assert_eq!(2.0 * p.clone(), &p * 2.0);
        assert!((p * 0.0).is_zero());
    }

    #[test]
    fn test_neg() {
        let (p, _) = polynomials();
        let expected = Polynomial::from_descending(&[-1.0, -3.0, -2.0]);
        assert_eq!(-&p, expected);
        assert_eq!(-p, expected);
    }
}
