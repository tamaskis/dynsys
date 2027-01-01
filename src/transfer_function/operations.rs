use crate::transfer_function::backend::token::Token;
use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::transfer_function::TransferFunction;
use std::ops::{Add, Mul, Neg, Sub};

/// Add two transfer functions (i.e. connect them in parallel).
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - First transfer function, `G`.
/// * `h` - Second transfer function, `H`.
///
/// # Returns
///
/// Sum of the transfer functions, `g + h`.
///
/// # Panics
///
/// * If the transfer functions have different time domains.
/// * If the sum cannot be computed or has non-finite values.
fn add<B>(g: &TransferFunction<B>, h: &TransferFunction<B>) -> TransferFunction<B>
where
    B: TransferFunctionBackend,
{
    // The result is only defined if both transfer functions have the same time domain.
    g.time_domain().assert_same(h.time_domain());

    // Return the result.
    TransferFunction {
        backend: g.backend.parallel(&h.backend, Token),
    }
}

/// Subtract one transfer function from another.
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - Transfer function to subtract from, `G`.
/// * `h` - Transfer function to subtract, `H`.
///
/// # Returns
///
/// Difference of the transfer functions, `g - h`.
///
/// # Panics
///
/// See [`add`].
fn sub<B>(g: &TransferFunction<B>, h: &TransferFunction<B>) -> TransferFunction<B>
where
    B: TransferFunctionBackend,
{
    add(g, &-h)
}

/// Multiply two transfer functions (i.e. connect them in series).
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - First transfer function, `G`.
/// * `h` - Second transfer function, `H`.
///
/// # Returns
///
/// Product of the transfer functions, `g * h`.
///
/// # Panics
///
/// * If the transfer functions have different time domains.
/// * If the product has non-finite values.
fn mul<B>(g: &TransferFunction<B>, h: &TransferFunction<B>) -> TransferFunction<B>
where
    B: TransferFunctionBackend,
{
    // The result is only defined if both transfer functions have the same time domain.
    g.time_domain().assert_same(h.time_domain());

    // Return the result.
    TransferFunction {
        backend: g.backend.series(&h.backend, Token),
    }
}

/// Multiply a transfer function by a scalar.
///
/// # Type Parameters
///
/// * `B` - Representation. Must implement [`TransferFunctionBackend`].
///
/// # Arguments
///
/// * `g` - Transfer function, `G`.
/// * `k` - Scalar, `k`.
///
/// # Returns
///
/// Scaled transfer function, `k * g`.
///
/// # Panics
///
/// If `k` is not finite or the result has non-finite values.
fn scale<B>(g: &TransferFunction<B>, k: f64) -> TransferFunction<B>
where
    B: TransferFunctionBackend,
{
    TransferFunction {
        backend: g.backend.scale(k, Token),
    }
}

impl_binary_operator!(TransferFunction<B>, Add, add, B: TransferFunctionBackend);
impl_binary_operator!(TransferFunction<B>, Sub, sub, B: TransferFunctionBackend);
impl_binary_operator!(TransferFunction<B>, Mul, mul, B: TransferFunctionBackend);
impl_scalar_operators!(TransferFunction<B>, scale, B: TransferFunctionBackend);
