//! Allocation-light LSD radix sorts for the packed integer keys used by the mesh kernel.
//!
//! Boolean cleanup sorts packed edge keys (`(lo << 32) | hi` and friends) several times per pass
//! over the whole mesh. Those keys only use a few bit ranges (vertex indices), so a radix sort that
//! skips bit ranges every key shares beats comparison sorting by a wide margin, and for plain `u64`
//! keys it produces exactly the same order as `sort_unstable`.

/// Below this length a comparison sort is faster than setting up radix buckets.
const RADIX_MIN_LEN: usize = 256;
const DIGIT_BITS: u32 = 11;
const BUCKETS: usize = 1 << DIGIT_BITS;

/// Sort `u64` keys ascending. Same result as `v.sort_unstable()`.
pub(crate) fn radix_sort_u64(v: &mut [u64]) {
    if v.len() < RADIX_MIN_LEN {
        v.sort_unstable();
        return;
    }
    radix_sort_by_key(v, |&x| x);
}

/// Stable LSD radix sort of `v` by a `u64` key. Elements with equal keys keep their input order.
pub(crate) fn radix_sort_by_key<T: Copy, F: Fn(&T) -> u64>(v: &mut [T], key: F) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let (mut or, mut and) = (0u64, !0u64);
    for x in v.iter() {
        let k = key(x);
        or |= k;
        and &= k;
    }
    // Bits that differ between at least two keys; digits made only of shared bits are skipped.
    let varying = or ^ and;
    if varying == 0 {
        return;
    }
    let mut buf: Vec<T> = v.to_vec();
    let mut counts = vec![0usize; BUCKETS];
    let mut in_v = true;
    let mut shift = varying.trailing_zeros();
    while shift < 64 {
        let (src, dst): (&[T], &mut [T]) = if in_v {
            (&*v, &mut buf[..])
        } else {
            (&buf[..], &mut *v)
        };
        counts.iter_mut().for_each(|c| *c = 0);
        for x in src {
            counts[((key(x) >> shift) as usize) & (BUCKETS - 1)] += 1;
        }
        let mut sum = 0;
        for c in counts.iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        for x in src {
            let d = ((key(x) >> shift) as usize) & (BUCKETS - 1);
            dst[counts[d]] = *x;
            counts[d] += 1;
        }
        in_v = !in_v;
        shift += DIGIT_BITS;
        if shift >= 64 {
            break;
        }
        let rest = varying >> shift;
        if rest == 0 {
            break;
        }
        shift += rest.trailing_zeros();
    }
    if !in_v {
        v.copy_from_slice(&buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn radix_matches_sort_unstable_for_packed_edge_keys() {
        let mut s = 7u64;
        for &(n, vbits) in &[
            (10usize, 4u32),
            (300, 9),
            (5_000, 14),
            (40_000, 20),
            (70_000, 31),
        ] {
            let mut keys: Vec<u64> = (0..n)
                .map(|_| {
                    let a = lcg(&mut s) >> (64 - vbits);
                    let b = lcg(&mut s) >> (64 - vbits);
                    let dir = lcg(&mut s) >> 63;
                    (a << 33) | (b << 1) | dir
                })
                .collect();
            let mut expect = keys.clone();
            expect.sort_unstable();
            radix_sort_u64(&mut keys);
            assert_eq!(keys, expect);
        }
        let mut full: Vec<u64> = (0..20_000).map(|_| lcg(&mut s)).collect();
        let mut expect = full.clone();
        expect.sort_unstable();
        radix_sort_u64(&mut full);
        assert_eq!(full, expect);
    }

    #[test]
    fn radix_by_key_is_stable() {
        let mut s = 3u64;
        let mut v: Vec<(u64, u32)> = (0..10_000u32).map(|i| (lcg(&mut s) % 97, i)).collect();
        let mut expect = v.clone();
        expect.sort_by_key(|p| p.0);
        radix_sort_by_key(&mut v, |p| p.0);
        assert_eq!(v, expect);
    }
}
