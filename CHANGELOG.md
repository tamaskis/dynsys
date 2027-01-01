# Changelog

## 0.2.0

1. Added the `c2d` function and the `TransferFunction::c2d` method for converting transfer functions from continuous to discrete time.
1. Added `DiscretizationMethod`, which supports the forward Euler, backward Euler, Tustin (with optional prewarping), and zero-order hold methods.
1. Added the `NotContinuous`, `InvalidPrewarpFrequency`, and `Improper` variants to `TransferFunctionError`. This is a breaking change for code that matches it exhaustively.

## 0.1.3

1. Fixed `Zpk` addition duplicating shared poles that are in a different order.
1. Fixed `Zpk` feedback and addition returning wrong poles or zeros for very high orders. `Zpk` feedback now returns `TransferFunctionError::NoConvergence`, and addition panics, if the roots are still inaccurate.
1. Fixed the phase margin being infinite for some high-order systems whose magnitude only touches 1.
1. Fixed `Rational` transfer functions evaluating to NaN at infinite frequency if they are improper.
1. Fixed `Polynomial::roots` returning `RootsError::NonFinite` for some polynomials with small roots.
1. Fixed huge complex zeros and poles being accepted as conjugate pairs even if they do not match.

## 0.1.2

1. Added `TransferFunction`, whose representation is selected at compile time using the `Rational` and `Zpk` backends. Both representations support series, parallel, and feedback connections. The sealed `TransferFunctionBackend` trait can be used to write functions that accept either of them.
1. Added `TimeDomain` and `TransferFunctionError`.
1. Added the `prelude` module.
1. Added the imaginary unit, `j`, so that complex numbers can be written as `1.0 + j * 2.0`.
1. Re-exported `num_complex::Complex64`.
1. Added the `gain_margin`, `gain_margin_db`, `phase_margin_rad`, and `phase_margin_deg` methods to `TransferFunction`.
1. Removed `#[non_exhaustive]` from `RootsError`, so it can now be matched exhaustively.
1. Improved the accuracy of `Polynomial::roots` for polynomials whose roots differ by many orders of magnitude.
1. `Polynomial::roots` now returns `RootsError::NoConvergence` instead of roots that are completely wrong.
1. Implemented `Display` for `Polynomial` and `TransferFunction`.

## 0.1.1

1. Added `Polynomial` for univariate polynomials with real coefficients, including arithmetic, evaluation, differentiation, division, and root finding.
1. Added `RootsError`.
1. Re-exported `num_complex::Complex`.
1. Increased the minimum supported Rust version from 1.85 to 1.90.

## 0.1.0

1. Initial release.
