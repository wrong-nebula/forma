//! Transforms, PNG/JPEG encoding and the per-material images.
use super::extras::q_extra;
use super::Images;

pub(super) fn mul_p(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}
pub(super) fn mul_n(m: &[f32; 16], n: [f32; 3]) -> [f32; 3] {
    let v = [
        m[0] * n[0] + m[4] * n[1] + m[8] * n[2],
        m[1] * n[0] + m[5] * n[1] + m[9] * n[2],
        m[2] * n[0] + m[6] * n[1] + m[10] * n[2],
    ];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

pub(super) use crate::util::q8;

pub(super) fn png_bytes(w: u32, h: u32, ch: u8, data: &[u8]) -> Result<Vec<u8>, String> {
    crate::util::png(w, h, ch, data)
}

/// Above this many image bytes per material the bake warns (mobile/web budgets).
pub(super) const MAT_BYTES_WARN: usize = 2 << 20;

pub(super) fn jpeg_bytes(w: u32, h: u32, rgb: &[u8], q: u8) -> Result<Vec<u8>, String> {
    // no chroma subsampling at any quality: the 8 px edge swatches stay one colour
    crate::codec::jpeg::encode(w, h, rgb, q)
}

/// A PNG normal map above this many bytes is written as a JPEG of quality [`NORMAL_JPEG_Q`].
pub(super) const NORMAL_PNG_BUDGET: usize = 1 << 20;
/// Lowest JPEG quality of a normal map over the budget (blocks show as facets under light).
pub(super) const NORMAL_JPEG_Q: u8 = 95;

/// 8-bit maps of a material (atlas or single tile).
pub(super) struct Maps {
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) base: Vec<u8>,
    pub(super) orm: Vec<u8>,
    pub(super) nrm: Vec<u8>,
    /// Opacity (8 bits per pixel) when the `.ftex` sets `alpha`.
    pub(super) alpha: Option<Vec<u8>>,
    /// Emitted colour (sRGB, 3 floats per pixel, may exceed 1) when the `.ftex` sets `emit`.
    pub(super) emit: Option<Vec<f32>>,
    /// Extension outputs the `.ftex` sets: (index in `EXTRAS`, 3 bytes per pixel, see
    /// [`super::extras::q_extra`]).
    pub(super) extra: Vec<(usize, Vec<u8>)>,
}

impl Maps {
    pub(super) fn new(w: u32, h: u32, alpha: bool, emit: bool, extra: &[usize]) -> Maps {
        let n = (w * h) as usize * 3;
        let mut nrm = vec![128u8; n];
        for p in nrm.chunks_mut(3) {
            p[2] = 255;
        }
        Maps {
            w,
            h,
            base: vec![0; n],
            orm: vec![255; n],
            nrm,
            alpha: alpha.then(|| vec![255; n / 3]),
            emit: emit.then(|| vec![0.0; n]),
            extra: extra.iter().map(|&i| (i, vec![0; n])).collect(),
        }
    }
    /// Fills a `w` x `h` rectangle at (x, y) with a constant colour (sRGB), roughness and
    /// metalness, occlusion 1 and a flat normal (clipped to the image).
    pub(super) fn fill(&mut self, x: u32, y: u32, w: u32, h: u32, (c, r, m): ([f32; 3], f32, f32)) {
        for yy in y..(y + h).min(self.h) {
            for xx in x..(x + w).min(self.w) {
                let d = (yy as usize * self.w as usize + xx as usize) * 3;
                self.base[d..d + 3].copy_from_slice(&[q8(c[0]), q8(c[1]), q8(c[2])]);
                self.orm[d..d + 3].copy_from_slice(&[255, q8(r), q8(m)]);
                self.nrm[d..d + 3].copy_from_slice(&[128, 128, 255]);
                if let Some(a) = &mut self.alpha {
                    a[d / 3] = 255;
                }
                if let Some(e) = &mut self.emit {
                    e[d..d + 3].fill(0.0);
                }
                for (i, p) in &mut self.extra {
                    let x = crate::EXTRAS[*i].default;
                    p[d..d + 3].copy_from_slice(&q_extra(*i, [x; 3]));
                }
            }
        }
    }
    /// Pastes a cached cell (see [`super::cache`]) at (x, y) with a `pad` margin replicating
    /// its edges; the same bytes as [`Self::paste`] of its render.
    pub(super) fn paste_cell(&mut self, c: &super::cache::Cell, x: u32, y: u32, pad: u32) {
        let r = c.res as i64;
        for yy in -(pad as i64)..(r + pad as i64) {
            for xx in -(pad as i64)..(r + pad as i64) {
                let (dx, dy) = (x as i64 + xx, y as i64 + yy);
                if dx < 0 || dy < 0 || dx >= self.w as i64 || dy >= self.h as i64 {
                    continue;
                }
                let s = (yy.clamp(0, r - 1) * r + xx.clamp(0, r - 1)) as usize;
                let d = (dy as usize * self.w as usize + dx as usize) * 3;
                self.base[d..d + 3].copy_from_slice(&c.base[s * 3..s * 3 + 3]);
                self.orm[d..d + 3].copy_from_slice(&c.orm[s * 3..s * 3 + 3]);
                self.nrm[d..d + 3].copy_from_slice(&c.nrm[s * 3..s * 3 + 3]);
                if let Some(a) = &mut self.alpha {
                    a[d / 3] = c.alpha.as_ref().map_or(255, |p| p[s]);
                }
                if let Some(e) = &mut self.emit {
                    match &c.emit {
                        Some(p) => e[d..d + 3].copy_from_slice(&p[s * 3..s * 3 + 3]),
                        None => e[d..d + 3].fill(0.0),
                    }
                }
                for (i, p) in &mut self.extra {
                    match c.extra.iter().find(|x| x.0 == *i) {
                        Some((_, v)) => p[d..d + 3].copy_from_slice(&v[s * 3..s * 3 + 3]),
                        None => {
                            let x = crate::EXTRAS[*i].default;
                            p[d..d + 3].copy_from_slice(&q_extra(*i, [x; 3]));
                        }
                    }
                }
            }
        }
    }
    /// Pastes a rendered texture at (x, y) with a `pad` margin replicating its edges.
    pub(super) fn paste(&mut self, img: &Images, nrm: &[[f32; 3]], x: u32, y: u32, pad: u32) {
        let r = img.res as i64;
        for yy in -(pad as i64)..(r + pad as i64) {
            for xx in -(pad as i64)..(r + pad as i64) {
                let (dx, dy) = (x as i64 + xx, y as i64 + yy);
                if dx < 0 || dy < 0 || dx >= self.w as i64 || dy >= self.h as i64 {
                    continue;
                }
                let s = (yy.clamp(0, r - 1) * r + xx.clamp(0, r - 1)) as usize;
                let d = (dy as usize * self.w as usize + dx as usize) * 3;
                let b = img.base[s];
                self.base[d..d + 3].copy_from_slice(&[q8(b[0]), q8(b[1]), q8(b[2])]);
                self.orm[d..d + 3].copy_from_slice(&[255, q8(img.rough[s]), q8(img.metal[s])]);
                let n = nrm[s];
                self.nrm[d..d + 3].copy_from_slice(&[
                    q8(n[0] * 0.5 + 0.5),
                    q8(n[1] * 0.5 + 0.5),
                    q8(n[2] * 0.5 + 0.5),
                ]);
                if let Some(a) = &mut self.alpha {
                    a[d / 3] = q8(img.alpha.as_ref().map_or(1.0, |p| p[s]));
                }
                if let Some(e) = &mut self.emit {
                    let c = img.emit.as_ref().map_or([0.0; 3], |p| p[s]);
                    e[d..d + 3].copy_from_slice(&c);
                }
                for (i, p) in &mut self.extra {
                    let v = img
                        .extras
                        .iter()
                        .find(|x| x.0 == *i)
                        .map_or_else(|| [crate::EXTRAS[*i].default; 3], |x| x.1[s]);
                    p[d..d + 3].copy_from_slice(&q_extra(*i, v));
                }
            }
        }
    }
}
