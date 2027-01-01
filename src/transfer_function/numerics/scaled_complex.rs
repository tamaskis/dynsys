use crate::transfer_function::numerics::divide::divide;
use crate::transfer_function::numerics::mul_exp2::mul_exp2_complex;
use crate::transfer_function::numerics::rescale::rescale;
use num_complex::Complex64;
use std::ops::{Add, Div, Mul};

/// Complex number, `m * 2ᵏ`, whose exponent is kept separate so that long products cannot overflow
/// or underflow.
#[derive(Clone, Copy)]
pub(crate) struct ScaledComplex {
    /// Mantissa, `m`.
    pub(crate) mantissa: Complex64,

    /// Exponent, `k`.
    pub(crate) exponent: i32,
}

impl ScaledComplex {
    /// Constructor.
    ///
    /// # Arguments
    ///
    /// * `z` - Complex number.
    ///
    /// # Returns
    ///
    /// Scaled number. The exponent is 0 unless the magnitude of `z` is extreme (see [`rescale`]).
    pub(crate) fn new(z: Complex64) -> Self {
        let (mantissa, exponent) = rescale(z);
        Self { mantissa, exponent }
    }

    /// Divide the number by a power of two.
    ///
    /// # Arguments
    ///
    /// * `exponent` - Exponent of the power of two, `n`.
    ///
    /// # Returns
    ///
    /// Quotient, `m * 2ᵏ / 2ⁿ`.
    pub(crate) fn relative_to(self, exponent: i32) -> Complex64 {
        mul_exp2_complex(self.mantissa, self.exponent - exponent)
    }
}

impl Mul for ScaledComplex {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let product = Self::new(self.mantissa * rhs.mantissa);
        Self {
            mantissa: product.mantissa,
            exponent: self.exponent + rhs.exponent + product.exponent,
        }
    }
}

impl Div for ScaledComplex {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let quotient = Self::new(divide(self.mantissa, rhs.mantissa));
        Self {
            mantissa: quotient.mantissa,
            exponent: self.exponent - rhs.exponent + quotient.exponent,
        }
    }
}

/// The exponent of the sum is the larger of the exponents of the nonzero terms.
impl Add for ScaledComplex {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        // The exponent of zero is arbitrary, so it must not affect the result.
        if self.mantissa == Complex64::ZERO {
            return rhs;
        }
        if rhs.mantissa == Complex64::ZERO {
            return self;
        }

        // A term that underflows because of this is negligible.
        let exponent = self.exponent.max(rhs.exponent);
        Self {
            mantissa: self.relative_to(exponent) + rhs.relative_to(exponent),
            exponent,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scaled_complex_product() {
        // (1e-200)³ * (1e200)³ = 1, even though the intermediate results are not representable.
        let (small, large) = (Complex64::new(0.0, 1e-200), Complex64::new(0.0, -1e200));
        let product = [small, small, small, large, large, large]
            .into_iter()
            .map(ScaledComplex::new)
            .fold(ScaledComplex::new(Complex64::ONE), |acc, z| acc * z);
        assert!((product.relative_to(0) - 1.0).norm() < 1e-14);
    }

    #[test]
    fn test_scaled_complex_quotient() {
        // 1 / (1e-200j)³ * (1e-200j)³ = 1, even though the intermediate results are not
        // representable.
        let (one, small) = (Complex64::ONE, Complex64::new(0.0, 1e-200));
        let (one, small) = (ScaledComplex::new(one), ScaledComplex::new(small));
        let quotient = one / small / small / small;
        let product = quotient * small * small * small;
        assert!((product.relative_to(0) - 1.0).norm() < 1e-14);
    }

    #[test]
    fn test_scaled_complex_sum() {
        // 1e-400 + 2e-400 = 3e-400
        let tiny = ScaledComplex::new(Complex64::new(1e-200, 0.0));
        let square = tiny * tiny;
        let sum = square + square * ScaledComplex::new(Complex64::new(2.0, 0.0));
        let ratio = sum.relative_to(sum.exponent) / square.relative_to(sum.exponent);
        assert!((ratio - 3.0).norm() < 1e-14);

        // Zero does not affect the exponent.
        let zero = tiny * ScaledComplex::new(Complex64::ZERO);
        for sum in [square + zero, zero + square] {
            assert_eq!(sum.exponent, square.exponent);
            assert_eq!(sum.mantissa, square.mantissa);
        }
    }
}
