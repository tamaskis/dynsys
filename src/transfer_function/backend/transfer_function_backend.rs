use crate::transfer_function::backend::backend_core::BackendCore;
use std::fmt::Debug;

/// Trait for the internal representation of a [`TransferFunction`](crate::TransferFunction).
///
/// The representation is selected at compile time:
///
/// * [`Rational`](crate::Rational): ratio of two polynomials
/// * [`Zpk`](crate::Zpk): zeros, poles, and gain
///
/// This trait is only needed for writing functions that accept any representation. It is sealed, so
/// it cannot be implemented outside of this crate.
///
/// # Example
///
/// ```
/// use dynsys::{Complex64, Polynomial, RootsError, TransferFunction, TransferFunctionBackend};
///
/// /// Check for a gain margin of at least 6 dB and a phase margin of at least 45°.
/// fn is_robust<B: TransferFunctionBackend>(g: &TransferFunction<B>) -> Result<bool, RootsError> {
///     Ok(g.gain_margin_db()? >= 6.0 && g.phase_margin_deg()? >= 45.0)
/// }
///
/// // G(s) = 10 / (s + 1)
/// let rational = TransferFunction::from_num_den_continuous(
///     Polynomial::constant(10.0),
///     Polynomial::from_descending(&[1.0, 1.0]),
/// )?;
/// let pole = Complex64::new(-1.0, 0.0);
/// let zpk = TransferFunction::from_zpk_continuous(vec![], vec![pole], 10.0)?;
///
/// // The same function accepts both representations.
/// assert!(is_robust(&rational)?);
/// assert!(is_robust(&zpk)?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait TransferFunctionBackend: BackendCore + Clone + Debug + PartialEq {}
