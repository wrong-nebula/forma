//! Shared sorting helpers that collapse duplicate `core::slice::sort` monomorphizations
//! across `sculta-core` without adding external dependencies or changing sort order.

use std::cmp::Ordering;

/// Sort a 3-element `f64` array ascending using `f64::total_cmp` (3 compare-swaps, zero sort
/// table codegen).
#[inline]
pub(crate) fn sort3_f64(a: &mut [f64; 3]) {
    if a[0].total_cmp(&a[1]) == Ordering::Greater {
        a.swap(0, 1);
    }
    if a[1].total_cmp(&a[2]) == Ordering::Greater {
        a.swap(1, 2);
    }
    if a[0].total_cmp(&a[1]) == Ordering::Greater {
        a.swap(0, 1);
    }
}

/// Sort a tiny slice (`<= 4` items, e.g. `Bvh4` internal children) descending by `.1`
/// using `f64::total_cmp`, preserving relative order on ties.
#[inline]
pub(crate) fn sort_small_desc_u32_f64(s: &mut [(u32, f64)]) {
    for i in 1..s.len() {
        let mut j = i;
        while j > 0 && s[j].1.total_cmp(&s[j - 1].1) == Ordering::Greater {
            s.swap(j - 1, j);
            j -= 1;
        }
    }
}

/// Sort an `f64` slice ascending with a single shared `sort_unstable_by(f64::total_cmp)`
/// monomorphization instead of one per closure.
#[inline(never)]
pub(crate) fn sort_f64_asc(s: &mut [f64]) {
    s.sort_unstable_by(f64::total_cmp);
}

#[inline(never)]
fn sort_usize_by_dyn(s: &mut [usize], cmp: &mut dyn FnMut(&usize, &usize) -> Ordering) {
    s.sort_by(cmp);
}

/// Stable-sort a `usize` index slice through one shared dynamic-comparator monomorphization,
/// collapsing repeated `driftsort::<usize, Closure>` instantiations across UV/feature passes.
#[inline]
pub(crate) fn sort_usize_by(s: &mut [usize], mut cmp: impl FnMut(usize, usize) -> Ordering) {
    sort_usize_by_dyn(s, &mut |&a, &b| cmp(a, b));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort3_f64_handles_all_permutations_and_signed_zero() {
        let perms = [
            [1.0, 2.0, 3.0],
            [1.0, 3.0, 2.0],
            [2.0, 1.0, 3.0],
            [2.0, 3.0, 1.0],
            [3.0, 1.0, 2.0],
            [3.0, 2.0, 1.0],
        ];
        for mut p in perms {
            sort3_f64(&mut p);
            assert_eq!(p, [1.0, 2.0, 3.0]);
        }
        let mut zeros = [0.0_f64, -0.0_f64, -1.0_f64];
        sort3_f64(&mut zeros);
        assert_eq!(zeros[0], -1.0);
        assert!(zeros[1].is_sign_negative() && zeros[2].is_sign_positive());
    }

    #[test]
    fn sort_small_desc_preserves_order_and_ties() {
        let mut empty: [(u32, f64); 0] = [];
        sort_small_desc_u32_f64(&mut empty);

        let mut items = [(10, 1.5), (20, 4.0), (30, 1.5), (40, 2.5)];
        sort_small_desc_u32_f64(&mut items);
        assert_eq!(items, [(20, 4.0), (40, 2.5), (10, 1.5), (30, 1.5)]);
    }

    #[test]
    fn sort_f64_asc_and_usize_by_match_std() {
        let mut vals = [3.5, -2.0, 0.0, 1.25, -2.0];
        sort_f64_asc(&mut vals);
        assert_eq!(vals, [-2.0, -2.0, 0.0, 1.25, 3.5]);

        let keys = [2.0_f64, 5.0, 2.0, 1.0];
        let mut idx: Vec<usize> = (0..keys.len()).collect();
        sort_usize_by(&mut idx, |a, b| keys[b].total_cmp(&keys[a]));
        // Ties keep original order (0 before 2).
        assert_eq!(idx, vec![1, 0, 2, 3]);
    }
}
