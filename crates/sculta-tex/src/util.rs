//! Small helpers shared by the crate: 3-vectors, smoothstep, union-find, gcd, 8-bit and PNG encoding.

use std::ops::{Add, Mul, Sub};

pub(crate) fn sub<T: Copy + Sub<Output = T>>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn dot<T: Copy + Add<Output = T> + Mul<Output = T>>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross<T: Copy + Sub<Output = T> + Mul<Output = T>>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Hermite step from 0 at `a` to 1 at `b`.
#[inline(always)]
pub(crate) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0..1 to a byte, rounded; NaN gives 0 (the cast saturates).
#[inline]
pub(crate) fn q8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

pub(crate) fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// An index of a union-find parent table.
pub(crate) trait UfIndex: Copy + PartialEq {
    fn ix(self) -> usize;
}
impl UfIndex for u32 {
    fn ix(self) -> usize {
        self as usize
    }
}
impl UfIndex for usize {
    fn ix(self) -> usize {
        self
    }
}

/// Root of `a` in the union-find table `p` (path halving).
pub(crate) fn uf_find<I: UfIndex>(p: &mut [I], mut a: I) -> I {
    while p[a.ix()] != a {
        p[a.ix()] = p[p[a.ix()].ix()];
        a = p[a.ix()];
    }
    a
}

/// An 8-bit PNG of `ch` channels (1 grey, 3 RGB, 4 RGBA).
pub(crate) fn png(w: u32, h: u32, ch: u8, data: &[u8]) -> Result<Vec<u8>, String> {
    use crate::codec::png::{encode, Color};
    let color = match ch {
        1 => Color::Gray,
        3 => Color::Rgb,
        4 => Color::Rgba,
        _ => return Err(format!("png: {ch} channels (1, 3 or 4)")),
    };
    encode(w, h, color, data)
}

/// A 16-bit grey PNG (`data`: one sample per pixel, rows top first).
pub(crate) fn png16(w: u32, h: u32, data: &[u16]) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_be_bytes()).collect();
    crate::codec::png::encode(w, h, crate::codec::png::Color::Gray16, &bytes)
}
