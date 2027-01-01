use crate::transfer_function::backend::transfer_function_backend::TransferFunctionBackend;
use crate::transfer_function::frequency_response::frequency_factors::FrequencyFactors;
use crate::transfer_function::frequency_response::frequency_sample::FrequencySample;
use crate::transfer_function::numerics::compare_roots::compare_roots;
use crate::transfer_function::polynomial::roots_error::RootsError;
use crate::transfer_function::time_domain::TimeDomain;
use crate::transfer_function::transfer_function::TransferFunction;
use num_complex::Complex64;
use std::f64::consts::{FRAC_PI_4, PI};

/// Largest total phase change, summed over all the zeros and poles, between adjacent samples.
const MAX_PHASE_STEP: f64 = FRAC_PI_4;

/// Smallest relative distance between samples that are added to limit the phase change.
///
/// The phase jumps at a zero or pole on the imaginary axis, so it cannot be resolved there.
const MIN_RELATIVE_STEP: f64 = 1e-14;

/// Number of octaves to sample below the smallest and above the largest zero or pole.
const EXTRA_OCTAVES: f64 = 40.0;

/// Largest residual, in addition to the error of the sample, for a curve to touch zero.
const TOUCHING_TOL: f64 = 1e-9;

/// Largest relative error of the frequency response for it to be evaluated near a touching point.
const TOUCHING_MAX_ERROR: f64 = 1e-6;

/// Largest relative error of the frequency response for it to be usable. The error is larger than
/// this on (or very close to) a zero or a pole on the imaginary axis.
pub(super) const MAX_RESPONSE_ERROR: f64 = 1e-3;

/// Largest residual that is considered to be negligible, regardless of the error of the sample.
///
/// The coefficients or roots of the transfer function can have rounding errors from before it was
/// constructed, which are not included in the error of the sample.
const NEGLIGIBLE_TOL: f64 = 1e-14;

/// Relative distance to a crossover below which a touching point is considered to be the same one.
const SAME_CROSSOVER_RTOL: f64 = 1e-4;

/// Type of crossover.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Crossover {
    /// Frequency where the magnitude is one.
    Gain,

    /// Frequency where the phase is ±180°.
    Phase,
}

impl Crossover {
    /// Compute how far a sample is from a crossover.
    ///
    /// # Arguments
    ///
    /// * `sample` - Sample.
    ///
    /// # Returns
    ///
    /// Signed number that is zero at a crossover, `ln|G|` or `Im(G) / |G|`. Its error is given by
    /// the error of the sample.
    fn residual(self, sample: &FrequencySample) -> f64 {
        match self {
            Self::Gain => sample.log_magnitude,
            Self::Phase => sample.direction.im,
        }
    }

    /// Check whether the sign of the residual is not affected by rounding errors.
    ///
    /// # Arguments
    ///
    /// * `sample` - Sample.
    ///
    /// # Returns
    ///
    /// `true` if the sign can be trusted, `false` otherwise.
    fn is_reliable(self, sample: &FrequencySample) -> bool {
        self.residual(sample).abs() > sample.error
    }

    /// Check whether a zero of the residual close to a sample can be a crossover.
    ///
    /// # Arguments
    ///
    /// * `sample` - Sample.
    ///
    /// # Returns
    ///
    /// `false` if the phase is closer to 0° than to ±180° for a phase crossover, `true` otherwise.
    fn is_on_correct_side(self, sample: &FrequencySample) -> bool {
        self == Self::Gain || sample.direction.re < 0.0
    }
}

/// Crossovers that were found by a [`FrequencyScan`].
pub(super) struct ScanResult {
    /// Samples at the crossovers.
    pub(super) crossovers: Vec<FrequencySample>,

    /// Whether the residual is zero to within its error at every sampled frequency.
    pub(super) is_zero_everywhere: bool,

    /// Whether the residual is negligible at every sampled frequency where it is known accurately.
    /// This is `false` if there are no such frequencies.
    pub(super) is_negligible_everywhere: bool,

    /// Whether the frequency range could be sampled well enough for the crossovers to be found
    /// without any hints. This requires the zeros and poles to be known, and at least one frequency
    /// where the frequency response is accurate.
    pub(super) is_conclusive: bool,
}

/// Result of a search around a local minimum of the magnitude of the residual.
enum LocalMinimum {
    /// Sample whose residual has the opposite sign.
    OppositeSign(FrequencySample),

    /// Sample that is closest to a crossover, if the sign does not change.
    Closest(FrequencySample),
}

/// Search for crossovers that evaluates the frequency response from its individual factors.
///
/// The roots of the expanded polynomials that determine the crossovers become inaccurate for high
/// orders. This only uses them as hints. The frequency range is sampled finely enough to resolve
/// the phase of every zero and pole, and the crossovers are bracketed by sign changes between the
/// samples.
pub(super) struct FrequencyScan<'a> {
    /// Factors of the frequency response.
    factors: &'a FrequencyFactors,

    /// Distinct zeros and poles in terms of `w`, and how many times each of them is repeated.
    roots: Vec<(Complex64, f64)>,

    /// Whether `roots` includes all of the zeros and poles.
    has_all_roots: bool,
}

impl<'a> FrequencyScan<'a> {
    /// Constructor.
    ///
    /// # Type Parameters
    ///
    /// * `B` - Representation. Must implement [`TransferFunctionBackend`].
    ///
    /// # Arguments
    ///
    /// * `g` - Transfer function, `G`.
    /// * `factors` - Factors of its frequency response.
    ///
    /// # Returns
    ///
    /// Scan.
    pub(super) fn new<B>(g: &TransferFunction<B>, factors: &'a FrequencyFactors) -> Self
    where
        B: TransferFunctionBackend,
    {
        // The zeros and poles only determine where to sample, so it is not an error if they cannot
        // be computed. However, the scan can then miss crossovers unless there are accurate hints.
        //  --> Note: The zeros are undefined if the transfer function is zero everywhere, but it
        //      also does not have any crossovers.
        let (zeros, poles) = (g.zeros(), g.poles());
        let has_all_roots =
            matches!(zeros, Ok(_) | Err(RootsError::ZeroPolynomial)) && poles.is_ok();
        let (zeros, poles) = (zeros.unwrap_or_default(), poles.unwrap_or_default());
        let excess = zeros.len().abs_diff(poles.len());
        let mut all: Vec<Complex64> = zeros.into_iter().chain(poles).collect();

        // Convert the zeros and poles from z to w. Each zero or pole that does not have a
        // counterpart also introduces a factor of 1 - w.
        if let TimeDomain::Discrete { .. } = g.time_domain() {
            for root in &mut all {
                *root = (*root - 1.0) / (*root + 1.0);
            }
            all.extend(vec![Complex64::ONE; excess]);
        }

        // Combine repeated roots. A root at z = -1 is infinite in terms of w, where it does not
        // affect the phase.
        all.retain(|root| root.is_finite());
        all.sort_by(compare_roots);
        let mut roots: Vec<(Complex64, f64)> = Vec::new();
        for root in all {
            match roots.last_mut() {
                Some((last, count)) if *last == root => *count += 1.0,
                _ => roots.push((root, 1.0)),
            }
        }

        // Return the result.
        Self {
            factors,
            roots,
            has_all_roots,
        }
    }

    /// Find crossovers.
    ///
    /// # Arguments
    ///
    /// * `kind` - Type of crossover to find.
    /// * `hints` - Approximate frequencies, `ν`, of crossovers. These help to find crossovers that
    ///   are very close together or that only touch the threshold, but they do not have to be
    ///   accurate or complete.
    ///
    /// # Returns
    ///
    /// Crossovers.
    pub(super) fn find(&self, kind: Crossover, hints: &[f64]) -> ScanResult {
        // Evaluate the frequency response over the entire frequency range.
        let mut samples: Vec<FrequencySample> = self
            .grid(hints)
            .into_iter()
            .map(|nu| self.factors.sample(nu))
            .collect();

        // Check whether the residual is negligible wherever it is known accurately.
        let mut accurate = samples
            .iter()
            .filter(|sample| sample.error <= TOUCHING_MAX_ERROR)
            .peekable();
        let has_accurate = accurate.peek().is_some();
        let is_negligible_everywhere = has_accurate
            && accurate
                .all(|sample| kind.residual(sample).abs() <= sample.error.max(NEGLIGIBLE_TOL));

        // Only use the samples for which the sign of the residual is known.
        samples.retain(|sample| kind.is_reliable(sample));
        let mut crossovers = Vec::new();

        // There is a crossover between samples with opposite signs.
        for pair in samples.windows(2) {
            crossovers.extend(self.bisect(kind, pair[0], pair[1]));
        }

        // There can also be two crossovers around a local minimum of the distance to zero.
        let mut touching: Vec<(f64, f64)> = hints.iter().map(|&nu| (nu, TOUCHING_TOL)).collect();
        for triple in samples.windows(3) {
            match self.search_local_minimum(kind, triple) {
                Some(LocalMinimum::OppositeSign(between)) => {
                    crossovers.extend(self.bisect(kind, triple[0], between));
                    crossovers.extend(self.bisect(kind, between, triple[2]));
                }

                // The residual could touch zero here. The hints do not always tell, since the
                // expanded polynomials are inaccurate for high orders.
                //  --> Note: Unlike a hint, this is the actual minimum, so the tolerance only has
                //      to account for rounding errors.
                Some(LocalMinimum::Closest(closest)) => touching.push((closest.nu, NEGLIGIBLE_TOL)),
                None => {}
            }
        }

        // The sign does not change where the residual only touches zero, so check the hints and
        // the local minima.
        for &(nu, tol) in touching.iter().filter(|(nu, _)| is_valid_frequency(*nu)) {
            let sample = self.factors.sample(nu);
            let is_touching = sample.error <= TOUCHING_MAX_ERROR
                && kind.residual(&sample).abs() <= tol + sample.error
                && kind.is_on_correct_side(&sample);
            let is_known = crossovers
                .iter()
                .any(|other| (other.nu - nu).abs() <= SAME_CROSSOVER_RTOL * nu);
            if is_touching && !is_known {
                crossovers.push(sample);
            }
        }

        // Return the result.
        ScanResult {
            crossovers,
            is_zero_everywhere: samples.is_empty(),
            is_negligible_everywhere,
            is_conclusive: self.has_all_roots && has_accurate,
        }
    }

    /// Choose the frequencies to sample.
    ///
    /// # Arguments
    ///
    /// * `hints` - Additional frequencies to include.
    ///
    /// # Returns
    ///
    /// Frequencies, `ν`, in ascending order.
    fn grid(&self, hints: &[f64]) -> Vec<f64> {
        // Frequencies where the contribution of each zero and pole changes.
        let mut points: Vec<f64> = self
            .roots
            .iter()
            .flat_map(|(root, _)| {
                let (damping, center) = (root.re.abs(), root.im.abs());
                [center, damping, center - damping, center + damping]
            })
            .filter(|&nu| is_valid_frequency(nu))
            .collect();

        // Sample every octave, including those far away from all the zeros and poles.
        let (low, high) = if points.is_empty() {
            (0.0, 0.0)
        } else {
            points
                .iter()
                .map(|nu| nu.log2().floor())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
                    (low.min(x), high.max(x))
                })
        };
        let mut octave = (low - EXTRA_OCTAVES).max(-1000.0);
        while octave <= (high + EXTRA_OCTAVES).min(1000.0) {
            points.push(octave.exp2());
            octave += 1.0;
        }

        // Include the hints, along with frequencies on both sides of them.
        for &nu in hints {
            points.extend([nu * (1.0 - 1e-6), nu, nu * (1.0 + 1e-6)]);
        }
        points.retain(|&nu| is_valid_frequency(nu));
        points.sort_by(f64::total_cmp);
        points.dedup();

        // Split the intervals until the phase change over each of them is small enough.
        let mut grid = Vec::with_capacity(points.len());
        let mut remaining: Vec<f64> = points.into_iter().rev().collect();
        while let Some(a) = remaining.pop() {
            grid.push(a);
            while let Some(&b) = remaining.last() {
                if b - a <= MIN_RELATIVE_STEP * b || self.phase_change(a, b) <= MAX_PHASE_STEP {
                    break;
                }

                // Use the geometric mean if the frequencies have different orders of magnitude.
                remaining.push(if b > 4.0 * a {
                    a.sqrt() * b.sqrt()
                } else {
                    a + 0.5 * (b - a)
                });
            }
        }
        grid
    }

    /// Compute a bound on the phase change over an interval.
    ///
    /// # Arguments
    ///
    /// * `a` - Lower end of the interval.
    /// * `b` - Upper end of the interval.
    ///
    /// # Returns
    ///
    /// Sum of the magnitudes of the phase changes of `jν - r` over all the zeros and poles, `r`.
    fn phase_change(&self, a: f64, b: f64) -> f64 {
        self.roots
            .iter()
            .map(|&(root, count)| {
                let change = if root.re == 0.0 {
                    // The phase jumps by 180° at the root, and is constant everywhere else.
                    if (a..=b).contains(&root.im) { PI } else { 0.0 }
                } else {
                    let phase = |nu: f64| ((nu - root.im) / root.re.abs()).atan();
                    phase(b) - phase(a)
                };
                count * change
            })
            .sum()
    }

    /// Find the crossover between two samples.
    ///
    /// # Arguments
    ///
    /// * `kind` - Type of crossover.
    /// * `a` - Lower sample. The sign of its residual must be reliable.
    /// * `b` - Upper sample. The sign of its residual must be reliable.
    ///
    /// # Returns
    ///
    /// Sample at the crossover, or `None` if the residual has the same sign at both ends, or if its
    /// sign change is not a crossover.
    fn bisect(
        &self,
        kind: Crossover,
        mut a: FrequencySample,
        mut b: FrequencySample,
    ) -> Option<FrequencySample> {
        // Check for a sign change.
        let is_positive = kind.residual(&a) > 0.0;
        if is_positive == (kind.residual(&b) > 0.0) {
            return None;
        }

        // Smallest interval for which the signs at both ends are reliable.
        let (mut reliable_a, mut reliable_b) = (a, b);
        let mut is_reliable = true;

        // Bisect the binary representations, which are in the same order as the numbers. This
        // takes at most 64 iterations, regardless of the size of the interval.
        loop {
            let (low, high) = (a.nu.to_bits(), b.nu.to_bits());
            if high - low <= 1 {
                break;
            }
            let mid = self.factors.sample(f64::from_bits(low + (high - low) / 2));

            // There is no residual exactly on a zero or a pole.
            let residual = kind.residual(&mid);
            if !residual.is_finite() {
                break;
            }

            // Note: The sign is still the best guess if it is not reliable.
            is_reliable &= kind.is_reliable(&mid);
            if (residual > 0.0) == is_positive {
                a = mid;
                if is_reliable {
                    reliable_a = mid;
                }
            } else {
                b = mid;
                if is_reliable {
                    reliable_b = mid;
                }
            }
        }

        // The imaginary part also changes sign at a phase of 0°, and where the phase jumps by 180°
        // at a zero or a pole. Neither of these are phase crossovers.
        if !(kind.is_on_correct_side(&reliable_a) && kind.is_on_correct_side(&reliable_b)) {
            return None;
        }

        // Use the end that is closest to the sign change.
        let mut crossover = if kind.residual(&a).abs() <= kind.residual(&b).abs() {
            a
        } else {
            b
        };

        // The check above misses a phase jump if rounding errors move the zero or pole slightly off
        // the imaginary axis, since the phase then passes through ±180° continuously.
        if kind == Crossover::Phase && self.is_on_axis_root(&crossover) {
            return None;
        }

        // The response is exactly on the negative real axis at a phase crossover, so any remaining
        // imaginary part is an error.
        if kind == Crossover::Phase {
            crossover.value = Complex64::new(-crossover.value.norm(), 0.0);
        }

        // Return the result.
        Some(crossover)
    }

    /// Check whether a sample is on a zero or a pole on the imaginary axis, to within rounding
    /// errors.
    ///
    /// The polynomials of a [`Rational`](crate::Rational) transfer function are generally not
    /// exactly zero at such a zero or pole, because their coefficients are rounded. The frequency
    /// response is then finite and nonzero there, but its value is meaningless.
    ///
    /// # Arguments
    ///
    /// * `sample` - Sample.
    ///
    /// # Returns
    ///
    /// `true` if the sample has a large error that mostly disappears a short distance away from it,
    /// `false` otherwise.
    ///
    /// # Note
    ///
    /// A large error is not sufficient by itself. If there are several poles that are slow relative
    /// to the sample rate, the error is large over a wide range of frequencies. The crossovers in
    /// that range are less accurate, but they do exist.
    fn is_on_axis_root(&self, sample: &FrequencySample) -> bool {
        /// Relative distance to the frequencies that the error is compared to.
        ///
        /// Rounding errors move a root with a multiplicity of `m` by about `ε¹ᐟᵐ`, so this is large
        /// enough for a triple root.
        const DISTANCE: f64 = 1e-4;

        /// Smallest factor by which the error has to decrease. Away from the zeros and poles, the
        /// error is almost the same at both frequencies.
        const MIN_DECREASE: f64 = 10.0;

        // Compare the error to those on both sides of the sample.
        sample.error > MAX_RESPONSE_ERROR
            && [1.0 - DISTANCE, 1.0 + DISTANCE].into_iter().any(|factor| {
                let nearby = self.factors.sample(sample.nu * factor);
                MIN_DECREASE * nearby.error < sample.error
            })
    }

    /// Search for a local minimum of the magnitude of the residual, or a sign change around it.
    ///
    /// # Arguments
    ///
    /// * `kind` - Type of crossover.
    /// * `triple` - Three samples in ascending order of frequency.
    ///
    /// # Returns
    ///
    /// Sample between the outer ones, or `None` if there is no local minimum.
    fn search_local_minimum(
        &self,
        kind: Crossover,
        triple: &[FrequencySample],
    ) -> Option<LocalMinimum> {
        /// Number of iterations, each of which reduces the interval by a factor of 1.5.
        const N_ITERATIONS: usize = 45;

        // Multiply the residual by its sign at the samples, such that it is positive.
        let sign = kind.residual(&triple[1]).signum();
        let distance = |sample: &FrequencySample| sign * kind.residual(sample);

        // Check for a local minimum.
        let middle = distance(&triple[1]);
        if !(middle <= distance(&triple[0]) && middle <= distance(&triple[2])) {
            return None;
        }

        // Ternary search. This stops as soon as the sign has changed.
        let (mut a, mut b) = (triple[0].nu, triple[2].nu);
        for _ in 0..N_ITERATIONS {
            let step = (b - a) / 3.0;
            let left = self.factors.sample(a + step);
            let right = self.factors.sample(b - step);
            for sample in [left, right] {
                if distance(&sample) < 0.0 && kind.is_reliable(&sample) {
                    return Some(LocalMinimum::OppositeSign(sample));
                }
            }
            if distance(&left) <= distance(&right) {
                b = right.nu;
            } else {
                a = left.nu;
            }
        }

        // The sign does not change, so return the minimum itself.
        let closest = self.factors.sample(a + 0.5 * (b - a));
        Some(LocalMinimum::Closest(closest))
    }
}

/// Check whether the frequency response can be sampled at a frequency.
///
/// # Arguments
///
/// * `nu` - Frequency, `ν`.
///
/// # Returns
///
/// `true` if the frequency is positive and finite, and not subnormal, `false` otherwise.
fn is_valid_frequency(nu: f64) -> bool {
    nu.is_normal() && nu > 0.0
}
