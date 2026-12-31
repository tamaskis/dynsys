use crate::polynomial::polynomial::Polynomial;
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
    let (long, short) = if p.coeffs().len() >= q.coeffs().len() {
        (p, q)
    } else {
        (q, p)
    };
    let mut coeffs = long.coeffs().to_vec();
    for (a, &b) in coeffs.iter_mut().zip(short.coeffs()) {
        *a += b;
    }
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
    if p.is_zero() || q.is_zero() {
        return Polynomial::zero();
    }
    let mut coeffs = vec![0.0; p.coeffs().len() + q.coeffs().len() - 1];
    for (i, &a) in p.coeffs().iter().enumerate() {
        for (c, &b) in coeffs[i..].iter_mut().zip(q.coeffs()) {
            *c += a * b;
        }
    }
    Polynomial::from_vec(coeffs)
}

/// Implement a binary operator between polynomials for all combinations of owned and borrowed
/// operands.
///
/// # Arguments
///
/// * `$trait` - Operator trait to implement (e.g. `Add`).
/// * `$method` - Name of the trait's method (e.g. `add`). A function with the same name that takes
///   both polynomials by reference must be in scope, since it is used to perform the operation.
macro_rules! impl_binary_operator {
    ($trait:ident, $method:ident) => {
        impl $trait<&Polynomial> for &Polynomial {
            type Output = Polynomial;
            fn $method(self, rhs: &Polynomial) -> Polynomial {
                $method(self, rhs)
            }
        }
        impl $trait<Polynomial> for &Polynomial {
            type Output = Polynomial;
            fn $method(self, rhs: Polynomial) -> Polynomial {
                $method(self, &rhs)
            }
        }
        impl $trait<&Polynomial> for Polynomial {
            type Output = Polynomial;
            fn $method(self, rhs: &Polynomial) -> Polynomial {
                $method(&self, rhs)
            }
        }
        impl $trait<Polynomial> for Polynomial {
            type Output = Polynomial;
            fn $method(self, rhs: Polynomial) -> Polynomial {
                $method(&self, &rhs)
            }
        }
    };
}

impl_binary_operator!(Add, add);
impl_binary_operator!(Sub, sub);
impl_binary_operator!(Mul, mul);

// Polynomial * scalar.
impl Mul<f64> for &Polynomial {
    type Output = Polynomial;
    fn mul(self, rhs: f64) -> Polynomial {
        Polynomial::from_vec(self.coeffs().iter().map(|&c| c * rhs).collect())
    }
}
impl Mul<f64> for Polynomial {
    type Output = Polynomial;
    fn mul(self, rhs: f64) -> Polynomial {
        &self * rhs
    }
}

// Scalar * polynomial.
impl Mul<&Polynomial> for f64 {
    type Output = Polynomial;
    fn mul(self, rhs: &Polynomial) -> Polynomial {
        rhs * self
    }
}
impl Mul<Polynomial> for f64 {
    type Output = Polynomial;
    fn mul(self, rhs: Polynomial) -> Polynomial {
        &rhs * self
    }
}

// -Polynomial.
impl Neg for &Polynomial {
    type Output = Polynomial;
    fn neg(self) -> Polynomial {
        Polynomial::from_vec(self.coeffs().iter().map(|&c| -c).collect())
    }
}
impl Neg for Polynomial {
    type Output = Polynomial;
    fn neg(self) -> Polynomial {
        -&self
    }
}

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
