use num_complex::Complex64;
use std::cmp::Ordering;

/// Compare two roots by their real parts, and then by their imaginary parts.
///
/// This is a total order, so it can be used to sort roots such that equal ones are adjacent.
///
/// # Arguments
///
/// * `a` - First root.
/// * `b` - Second root.
///
/// # Returns
///
/// Ordering of `a` relative to `b`.
pub(crate) fn compare_roots(a: &Complex64, b: &Complex64) -> Ordering {
    a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::c;

    #[test]
    fn test_compare_roots() {
        let mut roots = [c(1.0, 2.0), c(-3.0, 5.0), c(1.0, -2.0), c(0.0, 0.0)];
        roots.sort_by(compare_roots);
        assert_eq!(
            roots,
            [c(-3.0, 5.0), c(0.0, 0.0), c(1.0, -2.0), c(1.0, 2.0)]
        );
    }
}
