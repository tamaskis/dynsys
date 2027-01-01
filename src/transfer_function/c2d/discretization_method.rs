/// Method used to convert a continuous-time transfer function to discrete time.
///
/// Use [`Self::ZeroOrderHold`] for a system whose input is held constant between samples, such as a
/// plant that is driven by a digital controller. Use [`Self::Tustin`] to implement a controller or
/// filter that was designed in continuous time.
///
/// The zero-order hold is exact at the samples. The other methods replace `s` by an approximation in
/// terms of `z`, where `T` is the sample time:
///
/// | Method | Substitution | Preserves stability | Preserves instability |
/// | --- | --- | --- | --- |
/// | [`Self::ForwardEuler`] | `s = (z - 1) / T` | Only for small `T` | Yes |
/// | [`Self::BackwardEuler`] | `s = (z - 1) / (Tz)` | Yes | Only for small `T` |
/// | [`Self::Tustin`] | `s = (2/T) (z - 1) / (z + 1)` | Yes | Yes |
/// | [`Self::ZeroOrderHold`] | None | Yes | Yes |
///
/// All of them preserve the DC gain. Compared to `G(s)`, the error of the frequency response is
/// `O(T)` for the Euler methods and the zero-order hold, and `O(T²)` for Tustin's method. For the
/// zero-order hold, this is the delay of about `T/2` that is caused by holding the input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiscretizationMethod {
    /// Forward Euler method (forward difference), `s = (z - 1) / T`.
    ///
    /// This can make a stable system unstable. A pole `p` is mapped to `1 + pT`, which is only
    /// inside the unit circle if `|1 + pT| < 1`.
    ForwardEuler,

    /// Backward Euler method (backward difference), `s = (z - 1) / (Tz)`.
    BackwardEuler,

    /// Tustin's method (bilinear transform), `s = c (z - 1) / (z + 1)`.
    Tustin {
        /// Angular frequency, `ω` \[rad/s\], at which the frequency response is preserved exactly.
        /// This must be between 0 and the Nyquist frequency, `π/T` (both exclusive).
        ///
        /// This results in `c = ω / tan(ωT/2)`. If this is [`None`], there is no prewarping, and
        /// `c = 2/T`.
        prewarp_frequency: Option<f64>,
    },

    /// Zero-order hold, where the input is held constant between samples.
    ///
    /// The output is the same as that of `G(s)` at every sample. A pole `p` is mapped to `e^(pT)`.
    /// There is no such simple relationship for the zeros, and there are usually additional ones, so
    /// they have to be solved for. They can be outside of the unit circle even if all the zeros of
    /// `G(s)` are in the left half-plane.
    ///
    /// This requires a proper transfer function.
    ZeroOrderHold,
}
