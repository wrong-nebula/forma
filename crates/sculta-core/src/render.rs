//! Ultra-fast (<3 ms), zero-dependency pure-Rust headless software 3D preview renderer.
//!
//! Renders a 2x2 multi-view studio contact sheet (Front / Right / Top / Isometric 3/4)
//! with Z-buffered hemisphere+key+rim shading, per-face PBR base colors, sharp feature-edge
//! overlays, and a zero-dependency pure-Rust PNG encoder (for VLM visual inspection without
//! needing a GPU, X11/Wayland, or Blender).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::simd::F32x4;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

mod camera;
pub use camera::Camera;
use camera::Frame;

/// Critique render modes layered on top of the default studio renderer.
///
/// `Default` is the existing renderer and is not a CLI value; the other variants are
/// opt-in critique overlays that reuse the same projection, Z-buffer, SSAO, and PNG
/// encoding pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Default,
    Section,
    Wire,
    Scale,
}

impl RenderMode {
    /// Parse a CLI `--mode` value. `default` is deliberately rejected: default output is
    /// reached by omitting the flag entirely.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "section" => Ok(Self::Section),
            "wire" => Ok(Self::Wire),
            "scale" => Ok(Self::Scale),
            _ => Err(format!(
                "unknown render mode '{value}' (expected section|wire|scale)"
            )),
        }
    }
}

/// Synthetic op id for the render-only section cap so it never collides with script op ids.
const RENDER_SECTION_OP_ID: u32 = u32::MAX;

const WIRE_CLAY: [f32; 3] = [0.82, 0.82, 0.80];
const WIRE_EDGE: [u8; 3] = [32, 42, 58];
const WIRE_MIN_EDGE_PIXELS: f64 = 2.0;
const WIRE_MAX_TRIANGLES_PER_PIXEL: f64 = 0.05;

const SCALE_TICK: [u8; 3] = [37, 99, 235];
const SCALE_MAJOR_TICK_PX: i32 = 8;
const SCALE_MINOR_TICK_PX: i32 = 4;
const SCALE_MIN_TICK_SPACING_PX: f64 = 48.0;
const SCALE_MIN_MINOR_SPACING_PX: f64 = 12.0;
const SCALE_MINOR_DIVISIONS: f64 = 5.0;
const SCALE_PERSPECTIVE_ERR: &str =
    "render mode 'scale' requires an orthographic camera (ortho_height)";

thread_local! {
    static RENDER_POOL: RefCell<Framebuffer> = const {
        RefCell::new(Framebuffer {
            w: 0,
            h: 0,
            rgb: Vec::new(),
            zbuf: Vec::new(),
        })
    };
}

struct Framebuffer {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    zbuf: Vec<f32>,
}

impl Framebuffer {
    fn reset(&mut self, w: usize, h: usize) {
        self.w = w;
        self.h = h;
        let rgb_len = w * h * 3;
        if self.rgb.len() != rgb_len {
            self.rgb.resize(rgb_len, 0);
        }
        let inv_h = 1.0f32 / (h.max(1) as f32);
        // Subtle studio vertical gradient — fill 8 pixels (24 bytes) at a time for SIMD stores
        for (y, row) in self.rgb.chunks_exact_mut(w * 3).enumerate() {
            let t = y as f32 * inv_h;
            let r = (246.0 - 12.0 * t) as u8;
            let g = (248.0 - 11.0 * t) as u8;
            let b = (252.0 - 8.0 * t) as u8;
            let pat = [
                r, g, b, r, g, b, r, g, b, r, g, b,
                r, g, b, r, g, b, r, g, b, r, g, b,
            ];
            let mut chunks = row.chunks_exact_mut(24);
            for dst in &mut chunks {
                dst.copy_from_slice(&pat);
            }
            for dst in chunks.into_remainder().chunks_exact_mut(3) {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
        }
        let z_len = w * h;
        if self.zbuf.len() != z_len {
            self.zbuf.resize(z_len, 2.0);
        }
        // Valid projected depth is strictly in [0.0, 1.0]; 2.0 is finite sentinel for fast branchless SSAO.
        self.zbuf.fill(2.0);
    }

    #[inline]
    fn set_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.rgb[idx] = r;
        self.rgb[idx + 1] = g;
        self.rgb[idx + 2] = b;
    }

    #[inline]
    fn prep_inv_edx(edx: f32) -> (f32, i8) {
        if edx > 1e-12 {
            (1.0 / edx, 1)
        } else if edx < -1e-12 {
            (1.0 / edx, -1)
        } else {
            (0.0, 0)
        }
    }

    #[inline]
    fn scanline_dx_span(
        w0_row: f32,
        w1_row: f32,
        w2_row: f32,
        inv_e: [(f32, i8); 3],
        max_dx: usize,
    ) -> Option<(usize, usize)> {
        if max_dx < 8 {
            return Some((0, max_dx));
        }
        let mut lo = 0.0f32;
        let mut hi = max_dx as f32;
        for (w, (inv_edx, dir)) in [(w0_row, inv_e[0]), (w1_row, inv_e[1]), (w2_row, inv_e[2])] {
            if dir > 0 {
                lo = lo.max((-1e-4 - w) * inv_edx);
            } else if dir < 0 {
                hi = hi.min((-1e-4 - w) * inv_edx);
            } else if w < -1e-4 {
                return None;
            }
        }
        if lo > hi + 1.0 || hi < -1.0 || lo > max_dx as f32 + 1.0 {
            return None;
        }
        let s0 = (lo.floor() as i32 - 1).max(0) as usize;
        let s1 = (hi.ceil() as i32 + 1).min(max_dx as i32) as usize;
        (s0 <= s1).then_some((s0, s1))
    }

    fn raster_tri(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32), // (x0, y0, x1, y1)
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        // Precompute exact partial derivatives of w0, w1, w2 wrt px and py (Pineda half-space rasterizer)
        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let z0_s = p0[2];
        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = z0_s + w1_row * dz_dw1 + w2_row * dz_dw2;

        let c0 = color[0];
        let c1 = color[1];
        let c2 = color[2];
        let color4 = [c0, c1, c2, c0, c1, c2, c0, c1, c2, c0, c1, c2];
        let neg_eps = F32x4::splat(-1e-4);
        let e0_dx4 = F32x4::splat(e0_dx * 4.0);
        let e1_dx4 = F32x4::splat(e1_dx * 4.0);
        let e2_dx4 = F32x4::splat(e2_dx * 4.0);
        let dz_dx4 = F32x4::splat(dz_dx * 4.0);

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        let max_dx = x1u - x0u;
        let inv_e = [
            Self::prep_inv_edx(e0_dx),
            Self::prep_inv_edx(e1_dx),
            Self::prep_inv_edx(e2_dx),
        ];
        for y in y0..=y1 {
            if let Some((s0, s1)) = Self::scanline_dx_span(w0_row, w1_row, w2_row, inv_e, max_dx) {
                let row = y as usize * self.w;
                let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
                let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
                let dxf = s0 as f32;
                let mut dx = s0;
                let end = s1 + 1;
                if dx + 4 <= end {
                    let mut w0_v = F32x4::step_from(w0_row + dxf * e0_dx, e0_dx);
                    let mut w1_v = F32x4::step_from(w1_row + dxf * e1_dx, e1_dx);
                    let mut w2_v = F32x4::step_from(w2_row + dxf * e2_dx, e2_dx);
                    let mut z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
                    while dx + 4 <= end {
                        let inside = w0_v.ge(neg_eps).and(w1_v.ge(neg_eps)).and(w2_v.ge(neg_eps));
                        let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                        let pass = inside.and(z_v.lt(zcur));
                        let mask = pass.bitmask();
                        if mask == 0xF {
                            z_v.store_slice(&mut z_slice[dx..dx + 4]);
                            let ci = dx * 3;
                            rgb_slice[ci..ci + 12].copy_from_slice(&color4);
                        } else if mask != 0 {
                            F32x4::select(pass, z_v, zcur).store_slice(&mut z_slice[dx..dx + 4]);
                            for lane in 0..4 {
                                if (mask & (1 << lane)) != 0 {
                                    let ci = (dx + lane) * 3;
                                    rgb_slice[ci] = c0;
                                    rgb_slice[ci + 1] = c1;
                                    rgb_slice[ci + 2] = c2;
                                }
                            }
                        }
                        w0_v = w0_v + e0_dx4;
                        w1_v = w1_v + e1_dx4;
                        w2_v = w2_v + e2_dx4;
                        z_v = z_v + dz_dx4;
                        dx += 4;
                    }
                }
                if dx < end {
                    let tf = dx as f32;
                    let mut w0 = w0_row + tf * e0_dx;
                    let mut w1 = w1_row + tf * e1_dx;
                    let mut w2 = w2_row + tf * e2_dx;
                    let mut z = z_row + tf * dz_dx;
                    while dx < end {
                        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && z < z_slice[dx] {
                            z_slice[dx] = z;
                            let ci = dx * 3;
                            rgb_slice[ci] = c0;
                            rgb_slice[ci + 1] = c1;
                            rgb_slice[ci + 2] = c2;
                        }
                        w0 += e0_dx;
                        w1 += e1_dx;
                        w2 += e2_dx;
                        z += dz_dx;
                        dx += 1;
                    }
                }
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hot software triangle rasterizer taking per-vertex positions, colors, and viewport"
    )]
    fn raster_tri_gouraud(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let dr_dw1 = (c1[0] - c0[0]) * inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * inv_area_s;
        let dr_dx = e1_dx * dr_dw1 + e2_dx * dr_dw2;
        let dr_dy = e1_dy * dr_dw1 + e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * inv_area_s;
        let dg_dx = e1_dx * dg_dw1 + e2_dx * dg_dw2;
        let dg_dy = e1_dy * dg_dw1 + e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * inv_area_s;
        let db_dx = e1_dx * db_dw1 + e2_dx * db_dw2;
        let db_dy = e1_dy * db_dw1 + e2_dy * db_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut r_row = c0[0] + w1_row * dr_dw1 + w2_row * dr_dw2;
        let mut g_row = c0[1] + w1_row * dg_dw1 + w2_row * dg_dw2;
        let mut b_row = c0[2] + w1_row * db_dw1 + w2_row * db_dw2;

        let neg_eps = F32x4::splat(-1e-4);
        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let e0_dx4 = F32x4::splat(e0_dx * 4.0);
        let e1_dx4 = F32x4::splat(e1_dx * 4.0);
        let e2_dx4 = F32x4::splat(e2_dx * 4.0);
        let dz_dx4 = F32x4::splat(dz_dx * 4.0);
        let dr_dx4 = F32x4::splat(dr_dx * 4.0);
        let dg_dx4 = F32x4::splat(dg_dx * 4.0);
        let db_dx4 = F32x4::splat(db_dx * 4.0);

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        let max_dx = x1u - x0u;
        let inv_e = [
            Self::prep_inv_edx(e0_dx),
            Self::prep_inv_edx(e1_dx),
            Self::prep_inv_edx(e2_dx),
        ];
        for y in y0..=y1 {
            if let Some((s0, s1)) = Self::scanline_dx_span(w0_row, w1_row, w2_row, inv_e, max_dx) {
                let row = y as usize * self.w;
                let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
                let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
                let dxf = s0 as f32;
                let mut dx = s0;
                let end = s1 + 1;
                if dx + 4 <= end {
                    let mut w0_v = F32x4::step_from(w0_row + dxf * e0_dx, e0_dx);
                    let mut w1_v = F32x4::step_from(w1_row + dxf * e1_dx, e1_dx);
                    let mut w2_v = F32x4::step_from(w2_row + dxf * e2_dx, e2_dx);
                    let mut z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
                    let mut r_v = F32x4::step_from(r_row + dxf * dr_dx, dr_dx);
                    let mut g_v = F32x4::step_from(g_row + dxf * dg_dx, dg_dx);
                    let mut b_v = F32x4::step_from(b_row + dxf * db_dx, db_dx);
                    while dx + 4 <= end {
                        let inside = w0_v.ge(neg_eps).and(w1_v.ge(neg_eps)).and(w2_v.ge(neg_eps));
                        let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                        let pass = inside.and(z_v.lt(zcur));
                        let mask = pass.bitmask();
                        if mask != 0 {
                            if mask == 0xF {
                                z_v.store_slice(&mut z_slice[dx..dx + 4]);
                            } else {
                                F32x4::select(pass, z_v, zcur)
                                    .store_slice(&mut z_slice[dx..dx + 4]);
                            }
                            let ra = r_v.clamp(zero4, c255_4).to_array();
                            let ga = g_v.clamp(zero4, c255_4).to_array();
                            let ba = b_v.clamp(zero4, c255_4).to_array();
                            if mask == 0xF {
                                let ci = dx * 3;
                                rgb_slice[ci] = ra[0] as u8;
                                rgb_slice[ci + 1] = ga[0] as u8;
                                rgb_slice[ci + 2] = ba[0] as u8;
                                rgb_slice[ci + 3] = ra[1] as u8;
                                rgb_slice[ci + 4] = ga[1] as u8;
                                rgb_slice[ci + 5] = ba[1] as u8;
                                rgb_slice[ci + 6] = ra[2] as u8;
                                rgb_slice[ci + 7] = ga[2] as u8;
                                rgb_slice[ci + 8] = ba[2] as u8;
                                rgb_slice[ci + 9] = ra[3] as u8;
                                rgb_slice[ci + 10] = ga[3] as u8;
                                rgb_slice[ci + 11] = ba[3] as u8;
                            } else {
                                for lane in 0..4 {
                                    if (mask & (1 << lane)) != 0 {
                                        let ci = (dx + lane) * 3;
                                        rgb_slice[ci] = ra[lane] as u8;
                                        rgb_slice[ci + 1] = ga[lane] as u8;
                                        rgb_slice[ci + 2] = ba[lane] as u8;
                                    }
                                }
                            }
                        }
                        w0_v = w0_v + e0_dx4;
                        w1_v = w1_v + e1_dx4;
                        w2_v = w2_v + e2_dx4;
                        z_v = z_v + dz_dx4;
                        r_v = r_v + dr_dx4;
                        g_v = g_v + dg_dx4;
                        b_v = b_v + db_dx4;
                        dx += 4;
                    }
                }
                if dx < end {
                    let tf = dx as f32;
                    let mut w0 = w0_row + tf * e0_dx;
                    let mut w1 = w1_row + tf * e1_dx;
                    let mut w2 = w2_row + tf * e2_dx;
                    let mut z = z_row + tf * dz_dx;
                    let mut r = r_row + tf * dr_dx;
                    let mut g = g_row + tf * dg_dx;
                    let mut b = b_row + tf * db_dx;
                    while dx < end {
                        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && z < z_slice[dx] {
                            z_slice[dx] = z;
                            let ci = dx * 3;
                            rgb_slice[ci] = r.clamp(0.0, 255.0) as u8;
                            rgb_slice[ci + 1] = g.clamp(0.0, 255.0) as u8;
                            rgb_slice[ci + 2] = b.clamp(0.0, 255.0) as u8;
                        }
                        w0 += e0_dx;
                        w1 += e1_dx;
                        w2 += e2_dx;
                        z += dz_dx;
                        r += dr_dx;
                        g += dg_dx;
                        b += db_dx;
                        dx += 1;
                    }
                }
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
    }

    /// Alpha-blended Gouraud triangle rasterizer tested against opaque `zbuf` without writing depth.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot alpha-blended software triangle rasterizer taking per-vertex positions, colors, alpha, and viewport"
    )]
    fn raster_tri_blend(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        alpha: f32,
        vp: (i32, i32, i32, i32),
    ) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        let inv_a = 1.0 - a;
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let dr_dw1 = (c1[0] - c0[0]) * inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * inv_area_s;
        let dr_dx = e1_dx * dr_dw1 + e2_dx * dr_dw2;
        let dr_dy = e1_dy * dr_dw1 + e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * inv_area_s;
        let dg_dx = e1_dx * dg_dw1 + e2_dx * dg_dw2;
        let dg_dy = e1_dy * dg_dw1 + e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * inv_area_s;
        let db_dx = e1_dx * db_dw1 + e2_dx * db_dw2;
        let db_dy = e1_dy * db_dw1 + e2_dy * db_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut r_row = c0[0] + w1_row * dr_dw1 + w2_row * dr_dw2;
        let mut g_row = c0[1] + w1_row * dg_dw1 + w2_row * dg_dw2;
        let mut b_row = c0[2] + w1_row * db_dw1 + w2_row * db_dw2;

        let neg_eps = F32x4::splat(-1e-4);
        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let e0_dx4 = F32x4::splat(e0_dx * 4.0);
        let e1_dx4 = F32x4::splat(e1_dx * 4.0);
        let e2_dx4 = F32x4::splat(e2_dx * 4.0);
        let dz_dx4 = F32x4::splat(dz_dx * 4.0);
        let dr_dx4 = F32x4::splat(dr_dx * 4.0);
        let dg_dx4 = F32x4::splat(dg_dx * 4.0);
        let db_dx4 = F32x4::splat(db_dx * 4.0);

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        let max_dx = x1u - x0u;
        let inv_e = [
            Self::prep_inv_edx(e0_dx),
            Self::prep_inv_edx(e1_dx),
            Self::prep_inv_edx(e2_dx),
        ];
        for y in y0..=y1 {
            if let Some((s0, s1)) = Self::scanline_dx_span(w0_row, w1_row, w2_row, inv_e, max_dx) {
                let row = y as usize * self.w;
                let z_slice = &self.zbuf[row + x0u..=row + x1u];
                let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
                let dxf = s0 as f32;
                let mut dx = s0;
                let end = s1 + 1;
                if dx + 4 <= end {
                    let mut w0_v = F32x4::step_from(w0_row + dxf * e0_dx, e0_dx);
                    let mut w1_v = F32x4::step_from(w1_row + dxf * e1_dx, e1_dx);
                    let mut w2_v = F32x4::step_from(w2_row + dxf * e2_dx, e2_dx);
                    let mut z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
                    let mut r_v = F32x4::step_from(r_row + dxf * dr_dx, dr_dx);
                    let mut g_v = F32x4::step_from(g_row + dxf * dg_dx, dg_dx);
                    let mut b_v = F32x4::step_from(b_row + dxf * db_dx, db_dx);
                    while dx + 4 <= end {
                        let inside = w0_v.ge(neg_eps).and(w1_v.ge(neg_eps)).and(w2_v.ge(neg_eps));
                        let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                        let mask = inside.and(z_v.lt(zcur)).bitmask();
                        if mask != 0 {
                            let ra = r_v.clamp(zero4, c255_4).to_array();
                            let ga = g_v.clamp(zero4, c255_4).to_array();
                            let ba = b_v.clamp(zero4, c255_4).to_array();
                            for lane in 0..4 {
                                if (mask & (1 << lane)) != 0 {
                                    let ci = (dx + lane) * 3;
                                    let dr = rgb_slice[ci] as f32;
                                    let dg = rgb_slice[ci + 1] as f32;
                                    let db = rgb_slice[ci + 2] as f32;
                                    rgb_slice[ci] =
                                        (ra[lane] * a + dr * inv_a).clamp(0.0, 255.0) as u8;
                                    rgb_slice[ci + 1] =
                                        (ga[lane] * a + dg * inv_a).clamp(0.0, 255.0) as u8;
                                    rgb_slice[ci + 2] =
                                        (ba[lane] * a + db * inv_a).clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                        w0_v = w0_v + e0_dx4;
                        w1_v = w1_v + e1_dx4;
                        w2_v = w2_v + e2_dx4;
                        z_v = z_v + dz_dx4;
                        r_v = r_v + dr_dx4;
                        g_v = g_v + dg_dx4;
                        b_v = b_v + db_dx4;
                        dx += 4;
                    }
                }
                if dx < end {
                    let tf = dx as f32;
                    let mut w0 = w0_row + tf * e0_dx;
                    let mut w1 = w1_row + tf * e1_dx;
                    let mut w2 = w2_row + tf * e2_dx;
                    let mut z = z_row + tf * dz_dx;
                    let mut r = r_row + tf * dr_dx;
                    let mut g = g_row + tf * dg_dx;
                    let mut b = b_row + tf * db_dx;
                    while dx < end {
                        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && z < z_slice[dx] {
                            let ci = dx * 3;
                            let dr = rgb_slice[ci] as f32;
                            let dg = rgb_slice[ci + 1] as f32;
                            let db = rgb_slice[ci + 2] as f32;
                            rgb_slice[ci] =
                                (r.clamp(0.0, 255.0) * a + dr * inv_a).clamp(0.0, 255.0) as u8;
                            rgb_slice[ci + 1] =
                                (g.clamp(0.0, 255.0) * a + dg * inv_a).clamp(0.0, 255.0) as u8;
                            rgb_slice[ci + 2] =
                                (b.clamp(0.0, 255.0) * a + db * inv_a).clamp(0.0, 255.0) as u8;
                        }
                        w0 += e0_dx;
                        w1 += e1_dx;
                        w2 += e2_dx;
                        z += dz_dx;
                        r += dr_dx;
                        g += dg_dx;
                        b += db_dx;
                        dx += 1;
                    }
                }
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
    }

    fn draw_line_z(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        let max_steps = (self.w.max(self.h) * 2).max(2048) as i32;
        if steps <= 0 || steps > max_steps {
            return;
        }
        let inv = 1.0 / (steps as f32);
        for s in 0..=steps {
            let t = s as f32 * inv;
            let x = (p0[0] + dx * t).round() as i32;
            let y = (p0[1] + dy * t).round() as i32;
            if x < vp.0 || x >= vp.2 || y < vp.1 || y >= vp.3 {
                continue;
            }
            let z = p0[2] + (p1[2] - p0[2]) * t - 0.0025;
            let pi = y as usize * self.w + x as usize;
            if z <= self.zbuf[pi] + 0.001 {
                let ci = pi * 3;
                // Crisp dark blend
                self.rgb[ci] = ((self.rgb[ci] as u16 * 3 + color[0] as u16 * 5) / 8) as u8;
                self.rgb[ci + 1] = ((self.rgb[ci + 1] as u16 * 3 + color[1] as u16 * 5) / 8) as u8;
                self.rgb[ci + 2] = ((self.rgb[ci + 2] as u16 * 3 + color[2] as u16 * 5) / 8) as u8;
            }
        }
    }

    fn draw_label(&mut self, mut x: i32, y: i32, text: &str) {
        for ch in text.bytes() {
            let glyph: [u8; 5] = match ch {
                b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
                b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
                b'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
                b'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
                b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
                b'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
                b'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
                b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
                b'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
                b'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
                b'N' => [0b101, 0b111, 0b111, 0b101, 0b101],
                b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
                b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
                b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
                b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
                b'0' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'1' => [0b010, 0b110, 0b010, 0b010, 0b111],
                b'2' => [0b111, 0b001, 0b111, 0b100, 0b111],
                b'3' => [0b111, 0b001, 0b111, 0b001, 0b111],
                b'4' => [0b101, 0b101, 0b111, 0b001, 0b001],
                b'5' => [0b111, 0b100, 0b111, 0b001, 0b111],
                b'6' => [0b111, 0b100, 0b111, 0b101, 0b111],
                b'7' => [0b111, 0b001, 0b001, 0b001, 0b001],
                b'8' => [0b111, 0b101, 0b111, 0b101, 0b111],
                b'9' => [0b111, 0b101, 0b111, 0b001, 0b111],
                b'-' => [0b000, 0b000, 0b111, 0b000, 0b000],
                b'.' => [0b000, 0b000, 0b000, 0b000, 0b010],
                _ => [0; 5],
            };
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if (bits >> (2 - col)) & 1 != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set_px(x + col * 2 + dx, y + row as i32 * 2 + dy, 70, 82, 102);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

#[derive(Clone, Copy)]
struct OrthoCam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from camera toward scene
}

impl OrthoCam {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let right = fwd.cross(world_up).normalized();
        let up = right.cross(fwd).normalized();
        Self { right, up, fwd }
    }
}

fn project_view_bounds(verts: &[Vec3], cam: &OrthoCam) -> (f64, f64, f64, f64, f64, f64) {
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in verts {
        let u = p.dot(cam.right);
        let v = p.dot(cam.up);
        let d = p.dot(cam.fwd);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    (u_min, u_max, v_min, v_max, d_min, d_max)
}

type ViewSpec<'a> = (&'a str, OrthoCam, (i32, i32, i32, i32));

#[cfg(test)]
mod look_at_camera_tests {
    use super::*;
    use crate::primitives::make_box;

    fn camera() -> Camera {
        Camera { eye: [0., -5., 0.], target: [0.; 3], up: [0., 0., 1.],
            width: 200, height: 100, ortho_height: Some(4.), fov_y_degrees: None }
    }

    #[test]
    fn rectangular_camera_uses_vertical_span_or_vertical_fov() {
        let mut mesh = make_box(0.5, 0.5, 0.5, 0);
        for p in &mut mesh.verts { p.x += 1.0; }
        let mut c = camera();
        for (perspective, expected_x) in [(false, 125), (true, 110)] {
            if perspective { c.ortho_height = None; c.fov_y_degrees = Some(90.); }
            let png = render_camera_png_bytes(&mesh, &c).unwrap();
            assert_eq!(&png[16..24], &[0, 0, 0, 200, 0, 0, 0, 100]);
            RENDER_POOL.with(|pool| {
                let fb = pool.borrow();
                assert!(fb.zbuf[50 * fb.w + expected_x] < 2.);
                assert_eq!(fb.zbuf[50 * fb.w + 100], 2.);
            });
        }
        c.ortho_height = Some(4.);
        assert!(render_camera_png_bytes(&mesh, &c).is_err());
    }

    #[test]
    fn free_camera_clips_geometry_behind_the_eye() {
        let mesh = make_box(2., 2., 2., 0);
        let mut c = camera();
        c.eye = [0., 0., 0.];
        c.target = [0., 1., 0.];
        c.ortho_height = None;
        c.fov_y_degrees = Some(60.);
        let frame = Frame::new(&c, &mesh).unwrap();
        let cut = frame.clip(&mesh).unwrap();
        assert!(!cut.faces.is_empty());
        assert!(cut.verts.iter().all(|&p| frame.distance(p) >= frame.near - 1e-12));
        c.eye = [0., 4., 0.];
        c.target = [0., 5., 0.];
        render_camera_png_bytes(&mesh, &c).unwrap();
        RENDER_POOL.with(|p| assert!(p.borrow().zbuf.iter().all(|&d| d == 2.)));
    }

    #[test]
    fn iso_places_the_positive_x_marker_on_the_right() {
        // Looking from (+X, -Y, +Z), +X projects to the right.
        // Render unlike boxes so a horizontal reflection changes the result.
        let mut mesh = make_box(1.0, 1.0, 1.0, 0);
        let mut marker = make_box(0.3, 0.3, 0.3, 0);
        for p in &mut marker.verts {
            p.x += 3.0;
        }
        mesh.append_mesh(&marker);
        render_view_png_bytes(&mesh, 256, "iso").unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let mut count = [0; 2];
            for (i, &depth) in fb.zbuf.iter().enumerate() {
                if depth < 2.0 {
                    count[(i % fb.w >= fb.w / 2) as usize] += 1;
                }
            }
            assert!(count[1] > 100 && count[0] > 4 * count[1], "{count:?}");
        });
    }

    #[test]
    fn simd_ssao_matches_scalar_reference_bit_for_bit() {
        let mut mesh = crate::primitives::make_sphere(1.0, 24, 16, 0);
        let bar = make_box(2.4, 0.4, 0.4, 1);
        mesh.append_mesh(&bar);
        render_quad_png_bytes(&mesh, 256).unwrap();

        let (w, h, zbuf, base_rgb) = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            (fb.w, fb.h, fb.zbuf.clone(), vec![180u8; fb.rgb.len()])
        });
        let mut fb_simd = Framebuffer {
            w,
            h,
            rgb: base_rgb.clone(),
            zbuf: zbuf.clone(),
        };
        let mut fb_scalar = Framebuffer {
            w,
            h,
            rgb: base_rgb,
            zbuf,
        };
        let vp = (0, 0, w as i32, h as i32);
        apply_ssao_and_silhouettes(&mut fb_simd, vp);

        // Scalar reference pass across the entire viewport
        for y in 1..(h - 1) {
            let prev = &fb_scalar.zbuf[(y - 1) * w..y * w];
            let cur = &fb_scalar.zbuf[y * w..(y + 1) * w];
            let next = &fb_scalar.zbuf[(y + 1) * w..(y + 2) * w];
            let rgb_row = &mut fb_scalar.rgb[y * w * 3..(y + 1) * w * 3];
            for x in 1..(w - 1) {
                let z = cur[x];
                if z > 1.5 {
                    continue;
                }
                let ns = [
                    cur[x - 1],
                    cur[x + 1],
                    prev[x],
                    next[x],
                    prev[x - 1],
                    prev[x + 1],
                    next[x - 1],
                    next[x + 1],
                ];
                let max_n = ns.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let min_n = ns.into_iter().fold(f32::INFINITY, f32::min);
                let max_dz = z - min_n;
                let ci = x * 3;
                if max_n > 1.5 || max_dz > 0.045 {
                    rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                    rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                    rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                } else if max_dz > 0.0025 {
                    let mut occl = 0.0f32;
                    for nz in ns {
                        let dz = z - nz;
                        if dz > 0.0025 {
                            occl += dz;
                        }
                    }
                    let factor = 1.0 - (occl * 2.8).min(0.32);
                    rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                    rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                    rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                }
            }
        }
        assert_eq!(fb_simd.rgb, fb_scalar.rgb);
    }
}

fn render_views_to_png(
    mesh: &PolyMesh,
    size: usize,
    views: &[ViewSpec<'_>],
    draw_crosshairs: bool,
) -> Result<Vec<u8>, String> {
    render_framebuffer(mesh, size, size, views, draw_crosshairs, None)
}

/// Render one explicitly framed view. The camera's vertical span or field of
/// view stays fixed when the aspect ratio changes.
pub fn render_camera_png_bytes(mesh: &PolyMesh, camera: &Camera) -> Result<Vec<u8>, String> {
    let frame = Frame::new(camera, mesh)?;
    let clipped = frame.clip(mesh);
    let vp = (0, 0, camera.width as i32, camera.height as i32);
    render_framebuffer(clipped.as_ref().unwrap_or(mesh), camera.width, camera.height,
        &[("", frame.axes, vp)], false, Some(&frame))
}

struct RenderTri {
    verts: [usize; 3],
    face_n: Vec3,
    corner_n: [Vec3; 3],
    is_smooth: bool,
    base: [f32; 3],
    emissive: [f32; 3],
    alpha: f32,
    double_sided: bool,
}

/// View-independent render data extracted once per mesh (or once per sectioned view).
struct PreparedMesh {
    tris: Vec<RenderTri>,
    feature_edges: Vec<(usize, usize)>,
    translucent: Vec<bool>,
}

fn prepare_mesh(mesh: &PolyMesh) -> PreparedMesh {
    prepare_mesh_with_opacity(mesh, false)
}

/// `force_opaque` treats every face as opaque (wire clay mode), so translucent faces also
/// contribute feature edges and never enter the alpha-blended pass.
fn prepare_mesh_with_opacity(mesh: &PolyMesh, force_opaque: bool) -> PreparedMesh {
    let corner_normals = if mesh.smooth_angle_deg.is_some() {
        Some(mesh.compute_corner_normals_flat())
    } else {
        None
    };

    let mut tris: Vec<RenderTri> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut face_normals: Vec<Vec3> = Vec::with_capacity(mesh.faces.len());
    let mut translucent: Vec<bool> = Vec::with_capacity(mesh.faces.len());
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        face_normals.push(n);
        let (mut base_rgb, emissive_rgb, mut alpha, double_sided) =
            if let Some(mat) = mesh.materials.get(f.mat_id as usize) {
                let raw_a = mat.color[3].clamp(0.0, 1.0);
                let trans = mat.transmission.clamp(0.0, 1.0);
                // Show transmissive glass/water as translucent in the software preview too.
                let eff_a = if trans > 1e-4 && raw_a >= 0.995 {
                    (1.0 - 0.72 * trans).clamp(0.12, 0.95)
                } else {
                    raw_a
                };
                let em_s = mat.emissive_strength.max(0.0);
                (
                    [mat.color[0], mat.color[1], mat.color[2]],
                    [mat.emissive[0] * em_s, mat.emissive[1] * em_s, mat.emissive[2] * em_s],
                    eff_a,
                    mat.double_sided,
                )
            } else {
                ([0.66, 0.75, 0.86], [0.0, 0.0, 0.0], 1.0, false)
            };
        if !f.colors.is_empty() && f.colors.len() == f.verts.len() {
            let inv_n = 1.0 / (f.colors.len() as f32);
            let mut avg = [0.0f32; 4];
            for c in &f.colors {
                for k in 0..4 {
                    avg[k] += c[k].clamp(0.0, 1.0) * inv_n;
                }
            }
            if mesh.materials.get(f.mat_id as usize).is_some() {
                base_rgb = [base_rgb[0] * avg[0], base_rgb[1] * avg[1], base_rgb[2] * avg[2]];
                alpha = (alpha * avg[3]).clamp(0.0, 1.0);
            } else {
                base_rgb = [avg[0], avg[1], avg[2]];
                alpha = avg[3].clamp(0.0, 1.0);
            }
        }
        if force_opaque {
            alpha = 1.0;
        }
        let is_trans = alpha < 0.995;
        translucent.push(is_trans);
        let nv_f = f.verts.len();
        if !is_trans {
            for i in 0..nv_f {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % nv_f];
                if u != v {
                    let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                    edge_runs.push(((lo << 32) | hi, fi as u32));
                }
            }
        }
        if n.len_sq() <= 1e-18 {
            continue;
        }
        if let Some((ref all_cn, ref cn_offs)) = corner_normals {
            let cn = &all_cn[cn_offs[fi]..cn_offs[fi + 1]];
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                let n0 = cn[ca];
                let n1 = cn[cb];
                let n2 = cn[cc];
                let is_smooth = (n0 - n1).len_sq() > 1e-6
                    || (n0 - n2).len_sq() > 1e-6
                    || (n0 - n).len_sq() > 1e-6;
                tris.push(RenderTri {
                    verts: [f.verts[ca], f.verts[cb], f.verts[cc]],
                    face_n: n,
                    corner_n: [n0, n1, n2],
                    is_smooth,
                    base: base_rgb,
                    emissive: emissive_rgb,
                    alpha,
                    double_sided,
                });
            }
        } else {
            for tri in mesh.triangulate_face(fi) {
                tris.push(RenderTri {
                    verts: tri,
                    face_n: n,
                    corner_n: [n, n, n],
                    is_smooth: false,
                    base: base_rgb,
                    emissive: emissive_rgb,
                    alpha,
                    double_sided,
                });
            }
        }
    }

    // Collect crisp feature edges (respecting smooth_angle_deg so smooth curved surfaces stay clean)
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let edge_angle_deg = mesh.smooth_angle_deg.map(|a| a.clamp(22.0, 89.0)).unwrap_or(22.0);
    let cos_thresh = edge_angle_deg.to_radians().cos();
    let mut feature_edges: Vec<(usize, usize)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        let is_sharp = if ej - ei != 2 {
            true
        } else {
            let n0 = face_normals[edge_runs[ei].1 as usize];
            let n1 = face_normals[edge_runs[ei + 1].1 as usize];
            n0.len_sq() > 1e-18 && n1.len_sq() > 1e-18 && n0.dot(n1) < cos_thresh
        };
        if is_sharp {
            feature_edges.push(((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize));
        }
        ei = ej;
    }

    PreparedMesh {
        tris,
        feature_edges,
        translucent,
    }
}

/// Prepare render data for `mode`; only wire mode deviates from the default extraction.
fn prepare_for_mode(mesh: &PolyMesh, mode: RenderMode) -> PreparedMesh {
    if mode != RenderMode::Wire {
        return prepare_mesh(mesh);
    }
    let mut prepared = prepare_mesh_with_opacity(mesh, true);
    for t in &mut prepared.tris {
        t.base = WIRE_CLAY;
        t.emissive = [0.0, 0.0, 0.0];
    }
    prepared
}

/// Cut `mesh` on the current view's bounding-box depth mid-plane, keeping the far half so the
/// planar `bisect_cap` faces the camera.
fn section_cut(mesh: &PolyMesh, cam: &OrthoCam) -> Result<PolyMesh, String> {
    let (_, _, _, _, d_min, d_max) = project_view_bounds(&mesh.verts, cam);
    let d_mid = 0.5 * (d_min + d_max);
    let mut cut = crate::remesh::bisect_mesh(mesh, cam.fwd, d_mid, true, RENDER_SECTION_OP_ID)?;
    cut.smooth_angle_deg = mesh.smooth_angle_deg;
    cut.weighted_normals = mesh.weighted_normals;
    Ok(cut)
}

/// Deterministic hidden-line density policy: dense meshes stay readable by dropping the overlay.
fn wire_overlay_enabled(triangles: usize, covered_pixels: usize) -> bool {
    let density = triangles as f64 / covered_pixels.max(1) as f64;
    density <= WIRE_MAX_TRIANGLES_PER_PIXEL
}

fn projected_triangle_in_view(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    vp: (i32, i32, i32, i32),
) -> bool {
    let min_x = p0[0].min(p1[0]).min(p2[0]);
    let max_x = p0[0].max(p1[0]).max(p2[0]);
    let min_y = p0[1].min(p1[1]).min(p2[1]);
    let max_y = p0[1].max(p1[1]).max(p2[1]);
    max_x >= vp.0 as f32 && min_x <= vp.2 as f32 && max_y >= vp.1 as f32 && min_y <= vp.3 as f32
}

fn count_covered(fb: &Framebuffer, vp: (i32, i32, i32, i32)) -> usize {
    let x0 = vp.0.max(0) as usize;
    let x1 = (vp.2.max(0) as usize).min(fb.w);
    let y0 = vp.1.max(0) as usize;
    let y1 = (vp.3.max(0) as usize).min(fb.h);
    if x0 >= x1 || y0 >= y1 {
        return 0;
    }
    let mut covered = 0usize;
    for y in y0..y1 {
        let row = y * fb.w;
        covered += fb.zbuf[row + x0..row + x1].iter().filter(|&&z| z < 2.0).count();
    }
    covered
}

/// Affine map from a model coordinate along one view axis to a pixel coordinate.
#[derive(Clone, Copy)]
struct AxisMap {
    base: f64,
    origin: f64,
    ppu: f64,
}

impl AxisMap {
    fn px(&self, value: f64) -> f64 {
        self.base + (value - self.origin) * self.ppu
    }
}

struct ScaleTick {
    px: i32,
    value: f64,
    major: bool,
}

/// Smallest `{1, 2, 5} x 10^k` step whose pixel spacing is at least `SCALE_MIN_TICK_SPACING_PX`.
/// Returns the step and its base-10 exponent.
fn scale_step(pixels_per_unit: f64) -> (f64, i32) {
    if !(pixels_per_unit.is_finite() && pixels_per_unit > 0.0) {
        return (1.0, 0);
    }
    let target = SCALE_MIN_TICK_SPACING_PX / pixels_per_unit;
    let k0 = (target.log10().floor() as i32).clamp(-30, 30);
    for j in [k0 - 1, k0, k0 + 1] {
        for m in [1.0f64, 2.0, 5.0] {
            let step = m * 10f64.powi(j.clamp(-30, 30));
            if step >= target {
                return (step, j.clamp(-30, 30));
            }
        }
    }
    let exponent = (k0 + 2).clamp(-30, 30);
    (10f64.powi(exponent), exponent)
}

fn scale_decimals(exponent: i32) -> usize {
    if exponent < 0 {
        (-exponent) as usize
    } else {
        0
    }
}

fn scale_label(value: f64, decimals: usize) -> String {
    let text = format!("{value:.decimals$}");
    match text.strip_prefix('-') {
        Some(rest) if rest.chars().all(|c| c == '0' || c == '.') => rest.to_string(),
        _ => text,
    }
}

fn scale_ticks(axis: &AxisMap, step: f64, lo: i32, hi: i32, minor_ok: bool) -> Vec<ScaleTick> {
    let mut out = Vec::new();
    if !(axis.ppu.is_finite() && axis.ppu.abs() > 0.0) || !(step.is_finite() && step > 0.0) {
        return out;
    }
    let v_a = axis.origin + (lo as f64 - axis.base) / axis.ppu;
    let v_b = axis.origin + (hi as f64 - axis.base) / axis.ppu;
    let (v_lo, v_hi) = if v_a <= v_b { (v_a, v_b) } else { (v_b, v_a) };
    let (a, b) = (v_lo / step, v_hi / step);
    if !a.is_finite() || !b.is_finite() || a.abs() > 1e12 || b.abs() > 1e12 {
        return out;
    }
    let i_lo = a.ceil() as i64;
    let i_hi = b.floor() as i64;
    if i_hi < i_lo || i_hi - i_lo > 4096 {
        return out;
    }
    let minor_step = step / SCALE_MINOR_DIVISIONS;
    for i in i_lo..=i_hi {
        let value = i as f64 * step;
        let px = axis.px(value).round() as i32;
        if px >= lo && px < hi {
            out.push(ScaleTick {
                px,
                value,
                major: true,
            });
        }
        if !minor_ok {
            continue;
        }
        for j in 1..5 {
            let minor_value = value + j as f64 * minor_step;
            let minor_px = axis.px(minor_value).round() as i32;
            if minor_px >= lo && minor_px < hi {
                out.push(ScaleTick {
                    px: minor_px,
                    value: minor_value,
                    major: false,
                });
            }
        }
    }
    out
}

struct ScaleRuler {
    vp: (i32, i32, i32, i32),
    x_axis: AxisMap,
    y_axis: AxisMap,
}

fn draw_scale_ruler(
    fb: &mut Framebuffer,
    vp: (i32, i32, i32, i32),
    x_axis: &AxisMap,
    y_axis: &AxisMap,
) {
    let (x0, y0, x1, y1) = vp;
    if x1 - x0 < 64 || y1 - y0 < 64 {
        return;
    }
    let (step, exponent) = scale_step(x_axis.ppu.abs());
    let decimals = scale_decimals(exponent);
    let minor_ok =
        step / SCALE_MINOR_DIVISIONS * x_axis.ppu.abs() >= SCALE_MIN_MINOR_SPACING_PX;

    // Bottom ruler: ticks anchored on the viewport bottom edge, labels above them.
    for tick in scale_ticks(x_axis, step, x0, x1, minor_ok) {
        let len = if tick.major {
            SCALE_MAJOR_TICK_PX
        } else {
            SCALE_MINOR_TICK_PX
        };
        for dy in 0..len {
            fb.set_px(tick.px, y1 - 1 - dy, SCALE_TICK[0], SCALE_TICK[1], SCALE_TICK[2]);
        }
        if tick.major {
            let text = scale_label(tick.value, decimals);
            let width = text.len() as i32 * 8 - 2;
            let lx = tick.px - width / 2;
            let ly = y1 - SCALE_MAJOR_TICK_PX - 3 - 10;
            if lx >= x0 + 48 && lx + width < x1 && ly >= y0 {
                fb.draw_label(lx, ly, &text);
            }
        }
    }

    // Left ruler: ticks anchored on the viewport left edge, labels to their right.
    for tick in scale_ticks(y_axis, step, y0, y1, minor_ok) {
        let len = if tick.major {
            SCALE_MAJOR_TICK_PX
        } else {
            SCALE_MINOR_TICK_PX
        };
        for dx in 0..len {
            fb.set_px(x0 + dx, tick.px, SCALE_TICK[0], SCALE_TICK[1], SCALE_TICK[2]);
        }
        if tick.major {
            let text = scale_label(tick.value, decimals);
            let width = text.len() as i32 * 8 - 2;
            let lx = x0 + SCALE_MAJOR_TICK_PX + 3;
            let ly = tick.px - 5;
            if lx + width < x1 && ly >= y0 + 20 && ly + 10 < y1 - 24 {
                fb.draw_label(lx, ly, &text);
            }
        }
    }
}

fn render_framebuffer(
    mesh: &PolyMesh,
    width: usize,
    height: usize,
    views: &[ViewSpec<'_>],
    draw_crosshairs: bool,
    frame: Option<&Frame>,
) -> Result<Vec<u8>, String> {
    render_framebuffer_mode(
        mesh,
        width,
        height,
        views,
        draw_crosshairs,
        frame,
        RenderMode::Default,
        false,
    )
}

/// `section_applied` marks a caller that already cut `mesh` for the single explicit camera view.
#[expect(
    clippy::too_many_arguments,
    reason = "internal renderer threading mode, section state, and frame through one entry point"
)]
fn render_framebuffer_mode(
    mesh: &PolyMesh,
    width: usize,
    height: usize,
    views: &[ViewSpec<'_>],
    draw_crosshairs: bool,
    frame: Option<&Frame>,
    mode: RenderMode,
    section_applied: bool,
) -> Result<Vec<u8>, String> {
    if frame.is_none() && (mesh.faces.is_empty() || mesh.verts.is_empty()) {
        return Err("cannot render empty mesh".into());
    }
    if mode == RenderMode::Scale && frame.is_some_and(|f| f.perspective) {
        return Err(SCALE_PERSPECTIVE_ERR.into());
    }

    let cut_per_view = mode == RenderMode::Section && !section_applied;
    // Section cuts are view-dependent, so only the shared modes prepare once.
    let shared = if cut_per_view {
        None
    } else {
        Some(prepare_for_mode(mesh, mode))
    };

    RENDER_POOL.with(|pool| {
        let mut fb = pool.borrow_mut();
        fb.reset(width, height);

        // Reusable per-view projected vertex buffer (each vertex projected ONCE per view)
        let mut proj_verts: Vec<[f32; 3]> = Vec::new();
        let mut rulers: Vec<ScaleRuler> = Vec::new();

        for (label, cam, vp) in views {
            let cut = if cut_per_view {
                Some(section_cut(mesh, cam)?)
            } else {
                None
            };
            let view_mesh: &PolyMesh = cut.as_ref().unwrap_or(mesh);
            let owned_prepared;
            let prepared: &PreparedMesh = match &shared {
                Some(p) => p,
                None => {
                    owned_prepared = prepare_for_mode(view_mesh, mode);
                    &owned_prepared
                }
            };
            proj_verts.clear();
            proj_verts.resize(view_mesh.verts.len(), [0.0; 3]);

            let (ssao_vp, x_axis, y_axis) = if let Some(frame) = frame {
                for (dst, &p) in proj_verts.iter_mut().zip(&view_mesh.verts) {
                    let [x, y, d] = frame.project(p);
                    *dst = [x as f32, y as f32, frame.buffer_depth(d) as f32];
                }
                let (x_axis, y_axis) = if mode == RenderMode::Scale {
                    let [fx, fy, _] = frame.project(frame.eye);
                    let ppu = frame.pixels_per_unit().unwrap_or(0.0);
                    (
                        AxisMap {
                            base: fx,
                            origin: frame.eye.dot(frame.axes.right),
                            ppu,
                        },
                        AxisMap {
                            base: fy,
                            origin: frame.eye.dot(frame.axes.up),
                            ppu: -ppu,
                        },
                    )
                } else {
                    (AxisMap { base: 0.0, origin: 0.0, ppu: 0.0 }, AxisMap { base: 0.0, origin: 0.0, ppu: 0.0 })
                };
                (*vp, x_axis, y_axis)
            } else {
                let vpw = (vp.2 - vp.0) as f64;
                let vph = (vp.3 - vp.1) as f64;
                let (u_min, u_max, v_min, v_max, d_min, d_max) =
                    project_view_bounds(&view_mesh.verts, cam);
                let u_mid = 0.5 * (u_min + u_max);
                let v_mid = 0.5 * (v_min + v_max);
                let u_span = (u_max - u_min).max(1e-4);
                let v_span = (v_max - v_min).max(1e-4);
                let d_span = (d_max - d_min).max(1e-4);
                let inv_d_span = 1.0 / d_span;
                let label_pad = 22.0f64.min(vph * 0.12);
                let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
                let cx = vp.0 as f64 + 0.5 * vpw;
                let cy = vp.1 as f64 + 0.5 * label_pad + 0.5 * vph;

                for (dst, &p) in proj_verts.iter_mut().zip(&view_mesh.verts) {
                    let sx = cx + (p.dot(cam.right) - u_mid) * scale;
                    let sy = cy - (p.dot(cam.up) - v_mid) * scale;
                    let sz = (p.dot(cam.fwd) - d_min) * inv_d_span;
                    *dst = [sx as f32, sy as f32, sz as f32];
                }

                // Tight screen bounds derived directly from projected extents (zero per-triangle overhead!)
                let half_u = 0.5 * (u_max - u_min) * scale;
                let half_v = 0.5 * (v_max - v_min) * scale;
                (
                    (
                        ((cx - half_u).floor() as i32 - 2).max(vp.0),
                        ((cy - half_v).floor() as i32 - 2).max(vp.1),
                        ((cx + half_u).ceil() as i32 + 2).min(vp.2),
                        ((cy + half_v).ceil() as i32 + 2).min(vp.3),
                    ),
                    AxisMap {
                        base: cx,
                        origin: u_mid,
                        ppu: scale,
                    },
                    AxisMap {
                        base: cy,
                        origin: v_mid,
                        ppu: -scale,
                    },
                )
            };
            let key_dir = (cam.right * 0.45 + cam.up * 0.65 - cam.fwd * 0.62).normalized();
            let fill_dir = (-cam.right * 0.6 + cam.up * 0.3 - cam.fwd * 0.5).normalized();

            let mut translucent_indices: Vec<(f32, usize, bool)> = Vec::new();
            let mut rasterized_tris = 0usize;
            for (ti, t) in prepared.tris.iter().enumerate() {
                // Backface cull on outward-wound solids unless double_sided (cam.fwd points into scene)
                let view_dir = match frame {
                    Some(f) if f.perspective => {
                        (view_mesh.verts[t.verts[0]] - f.eye).normalized()
                    }
                    _ => cam.fwd,
                };
                let back_facing = t.face_n.dot(view_dir) > 0.05;
                if back_facing && !t.double_sided {
                    continue;
                }
                let p0 = proj_verts[t.verts[0]];
                let p1 = proj_verts[t.verts[1]];
                let p2 = proj_verts[t.verts[2]];
                if !projected_triangle_in_view(p0, p1, p2, *vp) {
                    continue;
                }
                if t.alpha < 0.995 {
                    let avg_z = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
                    translucent_indices.push((avg_z, ti, back_facing));
                    continue;
                }
                rasterized_tris += 1;
                let flip = if back_facing { -1.0 } else { 1.0 };
                if t.is_smooth {
                    let shade = |nv: Vec3| -> [f32; 3] {
                        let nv = nv * flip;
                        let ndotk = nv.dot(key_dir).max(0.0);
                        let ndotf = nv.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * nv.z;
                        let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                        [
                            ((t.base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                        ]
                    };
                    fb.raster_tri_gouraud(
                        p0,
                        p1,
                        p2,
                        shade(t.corner_n[0]),
                        shade(t.corner_n[1]),
                        shade(t.corner_n[2]),
                        *vp,
                    );
                } else {
                    let n = t.face_n * flip;
                    let ndotk = n.dot(key_dir).abs();
                    let ndotf = n.dot(fill_dir).max(0.0);
                    let hemi = 0.5 + 0.5 * n.z;
                    let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                    let col = [
                        ((t.base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0) as u8,
                        ((t.base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0) as u8,
                        ((t.base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0) as u8,
                    ];
                    fb.raster_tri(p0, p1, p2, col, *vp);
                }
            }

            if mode == RenderMode::Wire {
                // Density-gated hidden-line overlay (clay shading already applied in prepare).
                let covered = count_covered(&fb, *vp);
                if wire_overlay_enabled(rasterized_tris, covered) {
                    for &(a, b) in &prepared.feature_edges {
                        let pa = proj_verts[a];
                        let pb = proj_verts[b];
                        let dx = (pb[0] - pa[0]) as f64;
                        let dy = (pb[1] - pa[1]) as f64;
                        if (dx * dx + dy * dy).sqrt() < WIRE_MIN_EDGE_PIXELS {
                            continue;
                        }
                        fb.draw_line_z(pa, pb, WIRE_EDGE, *vp);
                    }
                }
            } else {
                // Crisp dark feature edges on opaque geometry
                for &(a, b) in &prepared.feature_edges {
                    fb.draw_line_z(proj_verts[a], proj_verts[b], [32, 42, 58], *vp);
                }
            }

            // Fast branchless 3x3 depth-discontinuity silhouette & screen-space cavity AO pass
            apply_ssao_and_silhouettes(&mut fb, ssao_vp);

            // Back-to-front alpha-blended translucent pass (tested against opaque zbuf)
            if !translucent_indices.is_empty() && prepared.translucent.iter().any(|&t| t) {
                translucent_indices.sort_unstable_by(|a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                for &(_, ti, back_facing) in &translucent_indices {
                    let t = &prepared.tris[ti];
                    let flip = if back_facing { -1.0 } else { 1.0 };
                    let p0 = proj_verts[t.verts[0]];
                    let p1 = proj_verts[t.verts[1]];
                    let p2 = proj_verts[t.verts[2]];
                    let shade = |nv: Vec3| -> [f32; 3] {
                        let nv = nv * flip;
                        let ndotk = nv.dot(key_dir).max(0.0);
                        let ndotf = nv.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * nv.z;
                        let lum = (0.28 + 0.16 * hemi + 0.48 * ndotk + 0.18 * ndotf) as f32;
                        [
                            ((t.base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                            ((t.base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                        ]
                    };
                    let (c0, c1, c2) = if t.is_smooth {
                        (shade(t.corner_n[0]), shade(t.corner_n[1]), shade(t.corner_n[2]))
                    } else {
                        let c = shade(t.face_n);
                        (c, c, c)
                    };
                    fb.raster_tri_blend(p0, p1, p2, c0, c1, c2, t.alpha, *vp);
                }
            }

            fb.draw_label(vp.0 + 8, vp.1 + 8, label);

            if mode == RenderMode::Scale {
                rulers.push(ScaleRuler {
                    vp: *vp,
                    x_axis,
                    y_axis,
                });
            }
        }

        if draw_crosshairs {
            for x in 0..width as i32 {
                fb.set_px(x, (height / 2) as i32, 196, 204, 218);
            }
            for y in 0..height as i32 {
                fb.set_px((width / 2) as i32, y, 196, 204, 218);
            }
        }
        for ruler in rulers {
            draw_scale_ruler(&mut fb, ruler.vp, &ruler.x_axis, &ruler.y_axis);
        }

        Ok(encode_png_rgb(width as u32, height as u32, &fb.rgb))
    })
}

/// Render a 2x2 multi-view orthographic + isometric contact sheet of `mesh` into a PNG file.
/// `size` is the total square width & height in pixels (e.g. `512` -> four 256x256 views).
pub fn render_quad_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_quad_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Render a 2x2 studio contact sheet directly to PNG bytes in memory (<3 ms for 512x512).
/// Each quadrant independently frames the mesh's exact 2D projected extents so elongated props stay readable.
pub fn render_quad_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let half = size / 2;
    let views: [ViewSpec<'_>; 4] = [
        ("F", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (0, 0, half as i32, half as i32)),
        ("R", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (half as i32, 0, size as i32, half as i32)),
        ("T", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (0, half as i32, half as i32, size as i32)),
        (
            "ISO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (half as i32, half as i32, size as i32, size as i32),
        ),
    ];
    render_views_to_png(mesh, size, &views, true)
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) directly to PNG bytes.
pub fn render_view_png_bytes(mesh: &PolyMesh, size: usize, view: &str) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let vp = (0, 0, size as i32, size as i32);
    match view.to_ascii_lowercase().as_str() {
        "quad" | "all" => render_quad_png_bytes(mesh, size),
        "front" | "f" => render_views_to_png(
            mesh,
            size,
            &[("FRONT", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "back" | "b" => render_views_to_png(
            mesh,
            size,
            &[("BACK", OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "right" | "r" => render_views_to_png(
            mesh,
            size,
            &[("RIGHT", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "left" | "l" => render_views_to_png(
            mesh,
            size,
            &[("LEFT", OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "top" | "t" => render_views_to_png(
            mesh,
            size,
            &[("TOP", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), vp)],
            false,
        ),
        "iso" | "hero" => render_views_to_png(
            mesh,
            size,
            &[("ISO", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), vp)],
            false,
        ),
        other => Err(format!(
            "unknown render view '{other}' (expected quad|front|back|right|left|top|iso)"
        )),
    }
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) to a PNG file.
pub fn render_view_png(mesh: &PolyMesh, path: &Path, size: usize, view: &str) -> Result<(), String> {
    let bytes = render_view_png_bytes(mesh, size, view)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Named-view camera specs plus the quad crosshair flag, mirroring [`render_view_png_bytes`].
fn view_specs_for(view: &str, size: usize) -> Result<(Vec<ViewSpec<'static>>, bool), String> {
    let half = size / 2;
    let vp = (0, 0, size as i32, size as i32);
    let front = OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z);
    let back = OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z);
    let right = OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z);
    let left = OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z);
    let top = OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
    let iso = OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z);
    Ok(match view.to_ascii_lowercase().as_str() {
        "quad" | "all" => (
            vec![
                ("F", front, (0, 0, half as i32, half as i32)),
                ("R", right, (half as i32, 0, size as i32, half as i32)),
                ("T", top, (0, half as i32, half as i32, size as i32)),
                ("ISO", iso, (half as i32, half as i32, size as i32, size as i32)),
            ],
            true,
        ),
        "front" | "f" => (vec![("FRONT", front, vp)], false),
        "back" | "b" => (vec![("BACK", back, vp)], false),
        "right" | "r" => (vec![("RIGHT", right, vp)], false),
        "left" | "l" => (vec![("LEFT", left, vp)], false),
        "top" | "t" => (vec![("TOP", top, vp)], false),
        "iso" | "hero" => (vec![("ISO", iso, vp)], false),
        other => {
            return Err(format!(
                "unknown render view '{other}' (expected quad|front|back|right|left|top|iso)"
            ))
        }
    })
}

/// Render a named view with an explicit [`RenderMode`].
///
/// `RenderMode::Default` delegates straight to [`render_view_png_bytes`], so default output
/// stays byte-identical and never routes through the mode styling code.
pub fn render_view_png_bytes_with_mode(
    mesh: &PolyMesh,
    size: usize,
    view: &str,
    mode: RenderMode,
) -> Result<Vec<u8>, String> {
    if mode == RenderMode::Default {
        return render_view_png_bytes(mesh, size, view);
    }
    let size = size.clamp(128, 2048);
    let (views, draw_crosshairs) = view_specs_for(view, size)?;
    render_framebuffer_mode(mesh, size, size, &views, draw_crosshairs, None, mode, false)
}

/// Render a named view with an explicit [`RenderMode`] to a PNG file.
pub fn render_view_png_with_mode(
    mesh: &PolyMesh,
    path: &Path,
    size: usize,
    view: &str,
    mode: RenderMode,
) -> Result<(), String> {
    if mode == RenderMode::Default {
        return render_view_png(mesh, path, size, view);
    }
    let bytes = render_view_png_bytes_with_mode(mesh, size, view, mode)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Render one explicitly framed camera view with an explicit [`RenderMode`].
///
/// `RenderMode::Default` delegates straight to [`render_camera_png_bytes`]. Section mode cuts
/// on the camera frame's forward axis at the original mesh's depth midpoint, keeping the far
/// half so the planar cap faces the camera.
pub fn render_camera_png_bytes_with_mode(
    mesh: &PolyMesh,
    camera: &Camera,
    mode: RenderMode,
) -> Result<Vec<u8>, String> {
    if mode == RenderMode::Default {
        return render_camera_png_bytes(mesh, camera);
    }
    let frame = Frame::new(camera, mesh)?;
    if mode == RenderMode::Scale && frame.perspective {
        return Err(SCALE_PERSPECTIVE_ERR.into());
    }
    let cut = if mode == RenderMode::Section {
        Some(section_cut(mesh, &frame.axes)?)
    } else {
        None
    };
    let view_mesh = cut.as_ref().unwrap_or(mesh);
    let clipped = frame.clip(view_mesh);
    let vp = (0, 0, camera.width as i32, camera.height as i32);
    render_framebuffer_mode(
        clipped.as_ref().unwrap_or(view_mesh),
        camera.width,
        camera.height,
        &[("", frame.axes, vp)],
        false,
        Some(&frame),
        mode,
        true,
    )
}

/// Fast 4-wide SIMD screen-space ambient occlusion (cavity darkening) + outer/step depth silhouette pass.
fn apply_ssao_and_silhouettes(fb: &mut Framebuffer, vp: (i32, i32, i32, i32)) {
    let x0 = (vp.0 + 1).max(1) as usize;
    let x1 = (vp.2 - 1).min(fb.w as i32 - 1) as usize;
    let y0 = (vp.1 + 1).max(1) as usize;
    let y1 = (vp.3 - 1).min(fb.h as i32 - 1) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let w = fb.w;
    let zbuf = &fb.zbuf;
    let v_1_5 = F32x4::splat(1.5);
    let v_045 = F32x4::splat(0.045);
    let v_0025 = F32x4::splat(0.0025);
    let v_zero = F32x4::splat(0.0);
    let v_one = F32x4::splat(1.0);
    let v_2_8 = F32x4::splat(2.8);
    let v_032 = F32x4::splat(0.32);

    for y in y0..y1 {
        let prev = &zbuf[(y - 1) * w..y * w];
        let cur = &zbuf[y * w..(y + 1) * w];
        let next = &zbuf[(y + 1) * w..(y + 2) * w];
        let rgb_row = &mut fb.rgb[y * w * 3..(y + 1) * w * 3];
        let mut x = x0;
        while x + 4 <= x1 {
            let z = F32x4::load_slice(&cur[x..x + 4]);
            let fg = v_1_5.ge(z);
            if !fg.any() {
                x += 4;
                continue;
            }
            let n0 = F32x4::load_slice(&cur[x - 1..x + 3]);
            let n1 = F32x4::load_slice(&cur[x + 1..x + 5]);
            let n2 = F32x4::load_slice(&prev[x..x + 4]);
            let n3 = F32x4::load_slice(&next[x..x + 4]);
            let n4 = F32x4::load_slice(&prev[x - 1..x + 3]);
            let n5 = F32x4::load_slice(&prev[x + 1..x + 5]);
            let n6 = F32x4::load_slice(&next[x - 1..x + 3]);
            let n7 = F32x4::load_slice(&next[x + 1..x + 5]);

            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            let sil_mask = fg.and(max_n.gt(v_1_5).or(max_dz.gt(v_045)));
            let ao_mask = fg.and(max_dz.gt(v_0025));
            let any_mask = sil_mask.or(ao_mask).bitmask();
            if any_mask == 0 {
                x += 4;
                continue;
            }
            let sil_bits = sil_mask.bitmask();
            let ao_only_bits = ao_mask.bitmask() & !sil_bits;
            let factors = if ao_only_bits != 0 {
                let mut occl = v_zero;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    occl = occl + F32x4::select(dz.gt(v_0025), dz, v_zero);
                }
                (v_one - (occl * v_2_8).min(v_032)).to_array()
            } else {
                [1.0; 4]
            };
            for (lane, &factor) in factors.iter().enumerate() {
                let bit = 1u8 << lane;
                if (sil_bits & bit) != 0 {
                    let ci = (x + lane) * 3;
                    rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                    rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                    rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                } else if (ao_only_bits & bit) != 0 {
                    let ci = (x + lane) * 3;
                    rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                    rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                    rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                }
            }
            x += 4;
        }
        while x < x1 {
            let z = cur[x];
            if z > 1.5 {
                x += 1;
                continue;
            }
            let n0 = cur[x - 1];
            let n1 = cur[x + 1];
            let n2 = prev[x];
            let n3 = next[x];
            let n4 = prev[x - 1];
            let n5 = prev[x + 1];
            let n6 = next[x - 1];
            let n7 = next[x + 1];
            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            if max_n > 1.5 || max_dz > 0.045 {
                let ci = x * 3;
                rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
            } else if max_dz > 0.0025 {
                let mut occl = 0.0f32;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    if dz > 0.0025 {
                        occl += dz;
                    }
                }
                let factor = 1.0 - (occl * 2.8).min(0.32);
                let ci = x * 3;
                rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
            }
            x += 1;
        }
    }
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

const FIXED_LEN_LUT: [(u16, u8, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        t[len] = (257 + li as u16, LEN_EXTRA[li], (len - LEN_BASE[li] as usize) as u8);
        len += 1;
    }
    t
};

#[inline(always)]
fn match_len_word(raw: &[u8], i: usize, dist: usize, max_len: usize) -> usize {
    let src = i - dist;
    let mut l = 3usize;
    if dist >= 8 {
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(
                raw[i + l..i + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            let b = u64::from_ne_bytes(
                raw[src + l..src + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            if a != b {
                let diff = a ^ b;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    } else if dist == 1 {
        let b0 = raw[i];
        let pat = u64::from_ne_bytes([b0; 8]);
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(
                raw[i + l..i + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            if a != pat {
                let diff = a ^ pat;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    }
    while l < max_len && raw[i + l] == raw[src + l] {
        l += 1;
    }
    l
}

#[inline(always)]
fn dist_code_fast(dist: usize) -> (u32, u8, u32) {
    // Exact O(1) RFC 1951 distance code via leading_zeros (for dist in 1..=32768)
    let d = (dist - 1) as u32;
    if d < 4 {
        (d, 0, 0)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (code, extra, rem)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }
    #[inline(always)]
    fn write_match(&mut self, len: usize, dist: usize) {
        let (sym, l_extra, l_rem) = FIXED_LEN_LUT[len];
        self.write_fixed_lit(sym);
        if l_extra > 0 {
            self.write_bits_lsb(l_rem as u32, l_extra);
        }
        let (di, d_extra, d_rem) = dist_code_fast(dist);
        self.write_bits_msb(di, 5);
        if d_extra > 0 {
            self.write_bits_lsb(d_rem, d_extra);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

/// Zero-dependency pure-Rust L1-streaming PNG encoder (2-row ring buffer = ~3 KB instead of 786 KB!).
/// Combines PNG Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE + incremental Adler-32 in one L1-hot pass.
fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let row_len = (w as usize) * 3;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new(raw_len / 6 + 64);
    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        // 1. Sub-filter scanline into L1-resident `cur_row`
        cur_row[0] = 1u8;
        let off = y * row_len;
        let src_row = &rgb[off..off + row_len];
        cur_row[1..4].copy_from_slice(&src_row[0..3]);
        for ((d, &cur), &left) in cur_row[4..]
            .iter_mut()
            .zip(&src_row[3..])
            .zip(&src_row[..row_len - 3])
        {
            *d = cur.wrapping_sub(left);
        }

        // 2. Incremental 8x-unrolled Adler-32 directly from L1 cache
        for chunk in cur_row.chunks(5552) {
            let mut iter = chunk.chunks_exact(8);
            for c in &mut iter {
                let b0 = c[0] as u32;
                let b1 = c[1] as u32;
                let b2 = c[2] as u32;
                let b3 = c[3] as u32;
                let b4 = c[4] as u32;
                let b5 = c[5] as u32;
                let b6 = c[6] as u32;
                let b7 = c[7] as u32;
                s2 += s1 * 8 + b0 * 8 + b1 * 7 + b2 * 6 + b3 * 5 + b4 * 4 + b5 * 3 + b6 * 2 + b7;
                s1 += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
            }
            for &b in iter.remainder() {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        // 3. Deflate `cur_row` directly from L1 cache (RLE dist=1 + prev-scanline dist=stride)
        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            if b0 == 0 && i >= 1 && cur_row[i - 1] == 0 && i + 3 <= stride && cur_row[i + 1] == 0 && cur_row[i + 2] == 0 {
                let mut end = i + 3;
                while end + 8 <= stride
                    && u64::from_ne_bytes(
                        cur_row[end..end + 8]
                            .try_into()
                            .expect("slice length is 8 bytes"),
                    ) == 0
                {
                    end += 8;
                }
                while end < stride && cur_row[end] == 0 {
                    end += 1;
                }
                let mut rem = end - i;
                while rem >= 258 {
                    bw.write_match(258, 1);
                    rem -= 258;
                }
                if rem >= 3 {
                    bw.write_match(rem, 1);
                } else {
                    for _ in 0..rem {
                        bw.write_fixed_lit(0);
                    }
                }
                i = end;
                continue;
            }
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                let b1 = cur_row[i + 1];
                let b2 = cur_row[i + 2];
                if i >= 1 && b0 == cur_row[i - 1] && b0 == b1 && b0 == b2 {
                    let l = match_len_word(&cur_row, i, 1, max_len);
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev && prev_row[i] == b0 && prev_row[i + 1] == b1 && prev_row[i + 2] == b2 {
                    let mut l = 3usize;
                    while l + 8 <= max_len {
                        let a = u64::from_ne_bytes(
                            cur_row[i + l..i + l + 8]
                                .try_into()
                                .expect("slice length is 8 bytes"),
                        );
                        let b = u64::from_ne_bytes(
                            prev_row[i + l..i + l + 8]
                                .try_into()
                                .expect("slice length is 8 bytes"),
                        );
                        if a != b {
                            let diff = a ^ b;
                            #[cfg(target_endian = "little")]
                            let eq = (diff.trailing_zeros() >> 3) as usize;
                            #[cfg(target_endian = "big")]
                            let eq = (diff.leading_zeros() >> 3) as usize;
                            l += eq;
                            break;
                        }
                        l += 8;
                    }
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256); // End of block
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type 2 = truecolor RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String
/// (using metres for dimension labels).
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    render_blueprint_svg_string_with_unit(mesh, title, crate::units::Unit::Meter)
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String,
/// labeling dimensions and volume with `unit`.
pub fn render_blueprint_svg_string_with_unit(
    mesh: &PolyMesh,
    title: &str,
    unit: crate::units::Unit,
) -> Result<String, String> {
    let unit_sym = unit.symbol();
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    let bb = mesh.aabb();
    let sz = bb.size();

    // Collect crisp feature edges in deterministic lexicographic order (dihedral > 22 deg or boundary)
    let face_normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_runs.push(((lo << 32) | hi, fi as u32));
            }
        }
    }
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    // Smooth manifold edges with their two face normals: drawn per view where they form the
    // outline (one face toward the viewer, one away), so spheres and cylinder sides show (#188).
    let mut smooth_edges: Vec<(Vec3, Vec3, Vec3, Vec3)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        if ej - ei != 2 || face_normals[edge_runs[ei].1 as usize].dot(face_normals[edge_runs[ei + 1].1 as usize]) < cos_thresh {
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        } else {
            smooth_edges.push((
                mesh.verts[u],
                mesh.verts[v],
                face_normals[edge_runs[ei].1 as usize],
                face_normals[edge_runs[ei + 1].1 as usize],
            ));
        }
        ei = ej;
    }

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 140 + 4096);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    ));

    type BlueprintView<'a> = (&'a str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>);
    let views: [BlueprintView<'_>; 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let (u_min, u_max, v_min, v_max, _, _) = project_view_bounds(&mesh.verts, cam);
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let avail_w = if dims.is_some() { vw - 120.0 } else { vw - 50.0 };
        let avail_h = if dims.is_some() { vh - 105.0 } else { vh - 60.0 };
        let scale = (avail_w.max(40.0) / u_span).min(avail_h.max(40.0) / v_span);
        let cx = vx + if dims.is_some() { 0.46 * vw } else { 0.5 * vw };
        let cy = vy + if dims.is_some() { 0.48 * vh } else { 0.52 * vh };

        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        ));
        svg.push('\n');

        // Dimensions span the whole projected model, not only the lines drawn (#188).
        let min_x = cx + (u_min - u_mid) * scale;
        let max_x = cx + (u_max - u_mid) * scale;
        let min_y = cy - (v_max - v_mid) * scale;
        let max_y = cy - (v_min - v_mid) * scale;

        let silhouette = smooth_edges.iter().filter_map(|&(a, b, n1, n2)| {
            let (s1, s2) = (n1.dot(cam.fwd), n2.dot(cam.fwd));
            ((s1 > 1e-9 && s2 <= 1e-9) || (s2 > 1e-9 && s1 <= 1e-9) || (s1 < -1e-9 && s2 >= -1e-9) || (s2 < -1e-9 && s1 >= -1e-9))
                .then_some((a, b))
        });
        let view_edges: Vec<(Vec3, Vec3)> = feature_edges.iter().copied().chain(silhouette).collect();

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        for &(a, b) in &view_edges {
            let x0 = cx + (a.dot(cam.right) - u_mid) * scale;
            let y0 = cy - (a.dot(cam.up) - v_mid) * scale;
            let x1 = cx + (b.dot(cam.right) - u_mid) * scale;
            let y1 = cy - (b.dot(cam.up) - v_mid) * scale;
            if (x1 - x0).hypot(y1 - y0) > 0.3 {
                svg.push_str(&format!(
                    r#"<line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}"/>"#
                ));
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                svg.push_str(&format!(
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} {unit_sym}</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                ));
                let dx = max_x + 24.0;
                svg.push_str(&format!(
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} {unit_sym}</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                ));
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if inv.watertight && inv.non_manifold_edges == 0 { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    let version = env!("CARGO_PKG_VERSION");
    svg.push_str(&format!(
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">SCULTA v{version} CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} {unit_sym}</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} {unit_sym}^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, inv.volume, inv.genus, inv.verts, inv.faces
    ));
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk (in metres).
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    write_blueprint_svg_with_unit(mesh, title, path, crate::units::Unit::Meter)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk,
/// labeling dimensions and volume with `unit`.
pub fn write_blueprint_svg_with_unit(
    mesh: &PolyMesh,
    title: &str,
    path: &Path,
    unit: crate::units::Unit,
) -> Result<(), String> {
    let svg = render_blueprint_svg_string_with_unit(mesh, title, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod camera_tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn iso_places_the_positive_x_marker_on_the_right() {
        // Looking from (+X, -Y, +Z), +X projects to the right.
        // Render unlike boxes so a horizontal reflection changes the result.
        let mut mesh = make_box(1.0, 1.0, 1.0, 0);
        let mut marker = make_box(0.3, 0.3, 0.3, 0);
        for p in &mut marker.verts {
            p.x += 3.0;
        }
        mesh.append_mesh(&marker);
        render_view_png_bytes(&mesh, 256, "iso").unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let mut count = [0; 2];
            for (i, &depth) in fb.zbuf.iter().enumerate() {
                if depth < 2.0 {
                    count[(i % fb.w >= fb.w / 2) as usize] += 1;
                }
            }
            assert!(count[1] > 100 && count[0] > 4 * count[1], "{count:?}");
        });
    }

    #[test]
    fn simd_ssao_matches_scalar_reference_bit_for_bit() {
        let mut mesh = crate::primitives::make_sphere(1.0, 24, 16, 0);
        let bar = make_box(2.4, 0.4, 0.4, 1);
        mesh.append_mesh(&bar);
        render_quad_png_bytes(&mesh, 256).unwrap();

        let (w, h, zbuf, base_rgb) = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            (fb.w, fb.h, fb.zbuf.clone(), vec![180u8; fb.rgb.len()])
        });
        let mut fb_simd = Framebuffer {
            w,
            h,
            rgb: base_rgb.clone(),
            zbuf: zbuf.clone(),
        };
        let mut fb_scalar = Framebuffer {
            w,
            h,
            rgb: base_rgb,
            zbuf,
        };
        let vp = (0, 0, w as i32, h as i32);
        apply_ssao_and_silhouettes(&mut fb_simd, vp);

        // Scalar reference pass across the entire viewport
        for y in 1..(h - 1) {
            let prev = &fb_scalar.zbuf[(y - 1) * w..y * w];
            let cur = &fb_scalar.zbuf[y * w..(y + 1) * w];
            let next = &fb_scalar.zbuf[(y + 1) * w..(y + 2) * w];
            let rgb_row = &mut fb_scalar.rgb[y * w * 3..(y + 1) * w * 3];
            for x in 1..(w - 1) {
                let z = cur[x];
                if z > 1.5 {
                    continue;
                }
                let ns = [
                    cur[x - 1],
                    cur[x + 1],
                    prev[x],
                    next[x],
                    prev[x - 1],
                    prev[x + 1],
                    next[x - 1],
                    next[x + 1],
                ];
                let max_n = ns.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let min_n = ns.into_iter().fold(f32::INFINITY, f32::min);
                let max_dz = z - min_n;
                let ci = x * 3;
                if max_n > 1.5 || max_dz > 0.045 {
                    rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                    rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                    rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                } else if max_dz > 0.0025 {
                    let mut occl = 0.0f32;
                    for nz in ns {
                        let dz = z - nz;
                        if dz > 0.0025 {
                            occl += dz;
                        }
                    }
                    let factor = 1.0 - (occl * 2.8).min(0.32);
                    rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                    rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                    rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                }
            }
        }
        assert_eq!(fb_simd.rgb, fb_scalar.rgb);
    }
}

#[cfg(test)]
mod render_mode_tests {
    use super::*;
    use crate::mesh::Material;
    use crate::primitives::{make_box, make_sphere};

    /// Closed hollow shell: outer box plus an inward-wound cavity box, so a section cut exposes
    /// both the planar cap ring and the interior cavity walls.
    fn hollow_box(outer: f64, inner: f64, op_id: u32) -> PolyMesh {
        let mut shell = make_box(outer, outer, outer, op_id);
        let mut cavity = make_box(inner, inner, inner, op_id);
        for f in &mut cavity.faces {
            f.verts.reverse();
        }
        shell.append_mesh(&cavity);
        shell
    }

    fn view_cam(view: &str) -> OrthoCam {
        match view {
            "front" => OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z),
            "top" => OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y),
            _ => OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
        }
    }

    fn ortho_camera() -> Camera {
        Camera {
            eye: [0.0, -6.0, 0.0],
            target: [0.0; 3],
            up: [0.0, 0.0, 1.0],
            width: 128,
            height: 128,
            ortho_height: Some(4.0),
            fov_y_degrees: None,
        }
    }

    fn depth_at(x: usize, y: usize) -> f32 {
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.zbuf[y * fb.w + x]
        })
    }

    fn center_depth() -> f32 {
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.zbuf[(fb.h / 2) * fb.w + fb.w / 2]
        })
    }

    fn covered_pixels() -> usize {
        RENDER_POOL.with(|pool| pool.borrow().zbuf.iter().filter(|&&z| z < 2.0).count())
    }

    /// Hidden-line overlay / silhouette pixels are blue-tinted and darker than clay shading.
    /// View labels are excluded using the viewports the render actually used.
    fn overlay_pixels(view: &str, size: usize) -> usize {
        let labels: Vec<(i32, i32, i32, i32)> = match view_specs_for(view, size) {
            Ok((specs, _)) => specs
                .iter()
                .map(|(label, _, vp)| {
                    let width = label.len() as i32 * 8 - 2;
                    (vp.0 + 8, vp.1 + 8, vp.0 + 8 + width, vp.1 + 18)
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.rgb
                .chunks_exact(3)
                .enumerate()
                .filter(|(index, p)| {
                    let x = (index % fb.w) as i32;
                    let y = (index / fb.w) as i32;
                    let in_label = labels
                        .iter()
                        .any(|&(x0, y0, x1, y1)| x >= x0 && x < x1 && y >= y0 && y < y1);
                    !in_label && p[0] < 160 && p[2] as i32 > p[0] as i32 + 6
                })
                .count()
        })
    }

    /// Blue-tinted pixels whose whole 7x7 neighbourhood is covered. The SSAO silhouette pass
    /// only tints depth discontinuities and its cavity branch darkens multiplicatively (keeping
    /// clay's `R >= B`), so any blue-tinted pixel found here came from `draw_line_z`.
    fn interior_overlay_pixels() -> usize {
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let mut count = 0usize;
            for y in 3..fb.h.saturating_sub(3) {
                for x in 3..fb.w.saturating_sub(3) {
                    let mut covered = true;
                    'scan: for dy in 0..7 {
                        for dx in 0..7 {
                            if fb.zbuf[(y + dy - 3) * fb.w + (x + dx - 3)] >= 2.0 {
                                covered = false;
                                break 'scan;
                            }
                        }
                    }
                    if !covered {
                        continue;
                    }
                    let i = (y * fb.w + x) * 3;
                    let (r, b) = (fb.rgb[i] as i32, fb.rgb[i + 2] as i32);
                    if r < 160 && b > r + 6 {
                        count += 1;
                    }
                }
            }
            count
        })
    }

    /// Dense fixture with many genuinely sharp edges, so the hidden-line density gate is what
    /// keeps the render readable (a smooth sphere has almost no feature edges to suppress).
    fn dense_creased_grid(n: usize, size: f64) -> PolyMesh {
        let mut mesh = PolyMesh::new();
        let cell = size / n as f64;
        for i in 0..n {
            for j in 0..n {
                let mut b = make_box(cell * 1.02, cell * 1.02, cell * 1.02, 0);
                for p in &mut b.verts {
                    p.x += (i as f64 + 0.5) * cell - size * 0.5;
                    p.z += (j as f64 + 0.5) * cell - size * 0.5;
                }
                mesh.append_mesh(&b);
            }
        }
        mesh
    }

    fn glyph_pixels(text: &str) -> usize {
        RENDER_POOL.with(|pool| {
            let mut fb = pool.borrow_mut();
            fb.reset(64, 16);
            fb.draw_label(0, 0, text);
            fb.rgb
                .chunks_exact(3)
                .filter(|p| p[0] == 70 && p[1] == 82 && p[2] == 102)
                .count()
        })
    }

    // ---------------------------------------------------------------- Task 1

    #[test]
    fn default_mode_is_byte_identical() {
        let mesh = make_box(2.0, 1.0, 0.5, 1);
        for view in ["front", "iso", "quad"] {
            let old = render_view_png_bytes(&mesh, 256, view).unwrap();
            let new = render_view_png_bytes_with_mode(&mesh, 256, view, RenderMode::Default).unwrap();
            assert_eq!(old, new, "{view}");
        }
    }

    #[test]
    fn default_camera_mode_is_byte_identical() {
        let mesh = make_box(1.0, 1.0, 1.0, 0);
        let camera = ortho_camera();
        let old = render_camera_png_bytes(&mesh, &camera).unwrap();
        let new = render_camera_png_bytes_with_mode(&mesh, &camera, RenderMode::Default).unwrap();
        assert_eq!(old, new);
    }

    #[test]
    fn render_mode_parse_accepts_only_critique_modes() {
        assert_eq!(RenderMode::parse("section"), Ok(RenderMode::Section));
        assert_eq!(RenderMode::parse("wire"), Ok(RenderMode::Wire));
        assert_eq!(RenderMode::parse("scale"), Ok(RenderMode::Scale));
        for bad in ["default", "Section", "clay", ""] {
            assert_eq!(
                RenderMode::parse(bad),
                Err(format!(
                    "unknown render mode '{bad}' (expected section|wire|scale)"
                )),
                "{bad}"
            );
        }
    }

    // ---------------------------------------------------------------- Task 2

    #[test]
    fn section_cut_keeps_the_far_half_and_caps_it() {
        let mesh = hollow_box(2.0, 1.2, 1);
        for view in ["front", "top", "iso"] {
            let cam = view_cam(view);
            let (_, _, _, _, d_min, d_max) = project_view_bounds(&mesh.verts, &cam);
            let d_mid = 0.5 * (d_min + d_max);
            let cut = section_cut(&mesh, &cam).unwrap();
            assert!(
                cut.verts.iter().all(|&p| p.dot(cam.fwd) >= d_mid - 1e-9),
                "{view}"
            );
            assert!(
                cut.faces
                    .iter()
                    .any(|face| face.tags.iter().any(|tag| tag == "bisect_cap")),
                "{view}"
            );
        }
    }

    #[test]
    fn section_cut_preserves_shading_settings() {
        let mut mesh = make_box(2.0, 2.0, 2.0, 1);
        mesh.smooth_angle_deg = None;
        mesh.weighted_normals = false;
        let cut = section_cut(&mesh, &view_cam("iso")).unwrap();
        assert_eq!(cut.smooth_angle_deg, None);
        assert!(!cut.weighted_normals);
    }

    #[test]
    fn section_front_removes_the_near_wall_and_reveals_the_cavity() {
        let mesh = hollow_box(2.0, 1.2, 1);
        render_view_png_bytes(&mesh, 256, "front").unwrap();
        let uncut = center_depth();
        let uncut_covered = covered_pixels();
        render_view_png_bytes_with_mode(&mesh, 256, "front", RenderMode::Section).unwrap();
        let cut = center_depth();
        let cut_covered = covered_pixels();
        assert!(uncut < 0.05, "uncut center depth {uncut}");
        assert!(cut > 0.5, "sectioned center depth {cut}");
        assert!(cut_covered > 0);
        assert!(
            cut_covered as f64 > 0.9 * uncut_covered as f64,
            "far half lost coverage: {cut_covered} vs {uncut_covered}"
        );
    }

    #[test]
    fn section_cap_is_the_nearest_surface() {
        let mesh = hollow_box(2.0, 1.2, 1);
        render_view_png_bytes_with_mode(&mesh, 256, "front", RenderMode::Section).unwrap();
        let cap_pixels = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.zbuf.iter().filter(|&&z| z < 0.05).count()
        });
        assert!(cap_pixels > 1000, "cap pixels {cap_pixels}");
        assert!(center_depth() > 0.5, "center must stay inside the cap hole");
    }

    #[test]
    fn section_cuts_each_quad_view_separately() {
        let mesh = hollow_box(2.0, 1.2, 1);
        let default = render_view_png_bytes(&mesh, 256, "quad").unwrap();
        let section =
            render_view_png_bytes_with_mode(&mesh, 256, "quad", RenderMode::Section).unwrap();
        assert_ne!(default, section);
        let half = 128usize;
        let front_center = depth_at(half / 2, half / 2 + 11);
        assert!(front_center > 0.5, "front quadrant depth {front_center}");
        let iso_center = depth_at(half + half / 2, half + half / 2 + 11);
        assert!(iso_center < 2.0, "iso quadrant must be covered");
    }

    #[test]
    fn section_camera_cuts_from_the_frame_axes() {
        let mesh = hollow_box(2.0, 1.2, 1);
        let camera = ortho_camera();
        render_camera_png_bytes_with_mode(&mesh, &camera, RenderMode::Section).unwrap();
        let z = center_depth();
        assert!(z > 0.5 && z < 2.0, "camera section center depth {z}");
    }

    // ---------------------------------------------------------------- Task 3

    #[test]
    fn wire_density_policy_is_deterministic() {
        assert!(wire_overlay_enabled(12, 20_000));
        assert!(wire_overlay_enabled(1, 100));
        assert!(!wire_overlay_enabled(6_144, 20_000));
        assert!(!wire_overlay_enabled(1_001, 20_000));
    }

    #[test]
    fn wire_low_poly_draws_the_overlay() {
        let mesh = make_box(2.0, 1.0, 0.5, 1);
        render_view_png_bytes_with_mode(&mesh, 256, "iso", RenderMode::Wire).unwrap();
        let overlay = overlay_pixels("iso", 256);
        assert!(overlay > 200, "wire overlay pixels {overlay}");
        // Interior creases can only be tinted by the hidden-line edge primitive.
        let interior = interior_overlay_pixels();
        assert!(interior > 50, "interior wire overlay pixels {interior}");
    }

    #[test]
    fn overlay_pixels_excludes_every_quad_view_label() {
        let mesh = make_box(2.0, 1.0, 0.5, 1);
        render_view_png_bytes_with_mode(&mesh, 512, "quad", RenderMode::Wire).unwrap();
        let (specs, _) = view_specs_for("quad", 512).unwrap();
        // Every view label matches the overlay colour predicate, so the helper must exclude all
        // four label rects — not just the top-left one.
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            for (label, _, vp) in &specs {
                let width = label.len() as i32 * 8 - 2;
                let mut counted = 0usize;
                for y in vp.1 + 8..vp.1 + 18 {
                    for x in vp.0 + 8..vp.0 + 8 + width {
                        let i = (y as usize * fb.w + x as usize) * 3;
                        let (r, b) = (fb.rgb[i] as i32, fb.rgb[i + 2] as i32);
                        if r < 160 && b > r + 6 {
                            counted += 1;
                        }
                    }
                }
                assert!(counted > 0, "{label}: label rect must contain predicate-matching pixels");
            }
        });
        assert!(overlay_pixels("quad", 512) > 200, "quad wire overlay pixels");
    }

    #[test]
    fn wire_dense_mesh_keeps_the_overlay_bounded() {
        let sphere = make_sphere(1.0, 64, 48, 3);
        render_view_png_bytes_with_mode(&sphere, 256, "front", RenderMode::Wire).unwrap();
        let total = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.w * fb.h
        });
        let fraction = overlay_pixels("front", 256) as f64 / total as f64;
        assert!(fraction < 0.08, "dense sphere overlay fraction {fraction}");

        let grid = dense_creased_grid(20, 2.0);
        let triangles = prepare_mesh(&grid).tris.len();
        render_view_png_bytes_with_mode(&grid, 256, "front", RenderMode::Wire).unwrap();
        let covered = covered_pixels();
        assert!(
            !wire_overlay_enabled(triangles, covered),
            "fixture must trip the density gate ({triangles} tris / {covered} px)"
        );
        let grid_fraction = overlay_pixels("front", 256) as f64 / total as f64;
        assert!(grid_fraction < 0.08, "dense grid overlay fraction {grid_fraction}");
        assert_eq!(interior_overlay_pixels(), 0, "dense grid drew interior edges");
    }

    #[test]
    fn wire_uses_opaque_clay_shading() {
        let mut mesh = make_box(2.0, 1.0, 0.5, 1);
        mesh.materials.push(Material {
            name: "red".into(),
            color: [1.0, 0.0, 0.0, 1.0],
            ..Material::default()
        });
        for f in &mut mesh.faces {
            f.mat_id = 0;
        }
        render_view_png_bytes(&mesh, 256, "front").unwrap();
        let default_spread = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.rgb
                .chunks_exact(3)
                .map(|p| p[0] as i32 - p[2] as i32)
                .max()
                .unwrap_or(0)
        });
        render_view_png_bytes_with_mode(&mesh, 256, "front", RenderMode::Wire).unwrap();
        let wire_spread = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            fb.rgb
                .chunks_exact(3)
                .filter(|p| p[0] < 250)
                .map(|p| p[0] as i32 - p[2] as i32)
                .max()
                .unwrap_or(0)
        });
        assert!(default_spread > 60, "default red spread {default_spread}");
        assert!(wire_spread < 40, "wire clay spread {wire_spread}");
    }

    #[test]
    fn wire_render_is_deterministic() {
        let mesh = make_sphere(1.0, 32, 24, 3);
        let a = render_view_png_bytes_with_mode(&mesh, 256, "iso", RenderMode::Wire).unwrap();
        let b = render_view_png_bytes_with_mode(&mesh, 256, "iso", RenderMode::Wire).unwrap();
        assert_eq!(a, b);
    }

    // ---------------------------------------------------------------- Task 4

    #[test]
    fn draw_label_glyphs_cover_digits_and_signs() {
        for (ch, expected) in [
            (b'0', 48usize),
            (b'1', 32),
            (b'2', 44),
            (b'3', 44),
            (b'4', 36),
            (b'5', 44),
            (b'6', 48),
            (b'7', 28),
            (b'8', 52),
            (b'9', 48),
            (b'-', 12),
            (b'.', 4),
        ] {
            let text = (ch as char).to_string();
            assert_eq!(glyph_pixels(&text), expected, "{text}");
        }
    }

    #[test]
    fn draw_label_letters_are_unchanged() {
        for (ch, expected) in [
            (b'A', 40usize),
            (b'F', 32),
            (b'R', 40),
            (b'O', 48),
            (b'N', 48),
            (b'T', 28),
        ] {
            let text = (ch as char).to_string();
            assert_eq!(glyph_pixels(&text), expected, "{text}");
        }
    }

    #[test]
    fn scale_step_picks_the_smallest_step_spanning_48_pixels() {
        assert_eq!(scale_step(100.0).0, 0.5);
        assert_eq!(scale_step(48.0).0, 1.0);
        assert_eq!(scale_step(24.0).0, 2.0);
        assert_eq!(scale_step(10.0).0, 5.0);
        assert_eq!(scale_step(1.0).0, 50.0);
        assert_eq!(scale_step(0.001).0, 50_000.0);
        assert_eq!(scale_step(100.0).1, -1);
        assert_eq!(scale_step(1.0).1, 1);
    }

    #[test]
    fn scale_quad_rulers_are_drawn_after_crosshairs() {
        let mesh = make_box(4.0, 2.0, 2.0, 1);
        render_view_png_bytes_with_mode(&mesh, 512, "quad", RenderMode::Scale).unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let is_tick = |i: usize| {
                fb.rgb[i] == SCALE_TICK[0]
                    && fb.rgb[i + 1] == SCALE_TICK[1]
                    && fb.rgb[i + 2] == SCALE_TICK[2]
            };
            let seam_row = (fb.h / 2) * fb.w;
            let seam_col = fb.w / 2;
            let row_ticks = (0..fb.w).filter(|&x| is_tick((seam_row + x) * 3)).count();
            let col_ticks = (0..fb.h).filter(|&y| is_tick((y * fb.w + seam_col) * 3)).count();
            assert!(
                col_ticks > 0,
                "rulers must survive the vertical quad crosshair: row={row_ticks} col={col_ticks}"
            );
        });
    }

    #[test]
    fn scale_labels_leave_the_axis_corner_clear() {
        let mesh = make_box(4.0, 2.0, 2.0, 1);
        render_view_png_bytes_with_mode(&mesh, 256, "front", RenderMode::Scale).unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let mut labels = 0usize;
            for y in fb.h.saturating_sub(24)..fb.h {
                for x in 0..48usize {
                    let i = (y * fb.w + x) * 3;
                    if fb.rgb[i] == 70 && fb.rgb[i + 1] == 82 && fb.rgb[i + 2] == 102 {
                        labels += 1;
                    }
                }
            }
            assert_eq!(labels, 0, "bottom and left ruler labels overlap at the axis corner");
        });
    }

    #[test]
    fn scale_ticks_map_known_model_coordinates_to_pixels() {
        let axis = AxisMap {
            base: 128.0,
            origin: 0.0,
            ppu: 50.0,
        };
        let (step, _) = scale_step(axis.ppu);
        let ticks = scale_ticks(&axis, step, 0, 256, false);
        let pixels: Vec<_> = ticks.iter().map(|tick| tick.px).collect();
        assert_eq!(pixels, vec![28, 78, 128, 178, 228]);
        assert_eq!(ticks[2].value, 0.0);
    }

    #[test]
    fn scale_rejects_perspective_cameras() {
        let mesh = make_box(1.0, 1.0, 1.0, 0);
        let mut camera = ortho_camera();
        camera.ortho_height = None;
        camera.fov_y_degrees = Some(60.0);
        let err = render_camera_png_bytes_with_mode(&mesh, &camera, RenderMode::Scale).unwrap_err();
        assert_eq!(
            err,
            "render mode 'scale' requires an orthographic camera (ortho_height)"
        );
    }

    #[test]
    fn scale_ruler_ticks_land_on_the_documented_formula() {
        let mesh = make_box(4.0, 2.0, 2.0, 1);
        let size = 256usize;
        let cam = view_cam("front");
        let (u_min, u_max, v_min, v_max, _, _) = project_view_bounds(&mesh.verts, &cam);
        let vpw = size as f64;
        let vph = size as f64;
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let label_pad = 22.0f64.min(vph * 0.12);
        let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
        let cx = 0.5 * vpw;
        let u_mid = 0.5 * (u_min + u_max);
        let (step, _) = scale_step(scale);

        render_view_png_bytes_with_mode(&mesh, size, "front", RenderMode::Scale).unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let row = fb.h - 1;
            let is_tick = |x: i32| -> bool {
                if x < 0 || x >= fb.w as i32 {
                    return false;
                }
                let i = (row * fb.w + x as usize) * 3;
                fb.rgb[i] == SCALE_TICK[0] && fb.rgb[i + 1] == SCALE_TICK[1] && fb.rgb[i + 2] == SCALE_TICK[2]
            };
            let v_lo = u_mid + (0.0 - cx) / scale;
            let v_hi = u_mid + (fb.w as f64 - cx) / scale;
            let mut i = (v_lo / step).ceil() as i64;
            let mut checked = 0usize;
            let mut prev: Option<i32> = None;
            while (i as f64) * step <= v_hi {
                let x = (cx + (i as f64 * step - u_mid) * scale).round() as i32;
                if x >= 0 && x < fb.w as i32 {
                    assert!(
                        (x - 1..=x + 1).any(is_tick),
                        "missing major tick at x={x} (value {})",
                        i as f64 * step
                    );
                    if let Some(p) = prev {
                        let mid = (p + x) / 2;
                        assert!(!is_tick(mid), "unexpected tick at midpoint x={mid}");
                    }
                    prev = Some(x);
                    checked += 1;
                }
                i += 1;
            }
            assert!(checked >= 2, "only {checked} major ticks in view");
        });
    }

    #[test]
    fn scale_render_is_deterministic() {
        let mesh = make_box(4.0, 2.0, 2.0, 1);
        let a = render_view_png_bytes_with_mode(&mesh, 256, "front", RenderMode::Scale).unwrap();
        let b = render_view_png_bytes_with_mode(&mesh, 256, "front", RenderMode::Scale).unwrap();
        assert_eq!(a, b);
    }
}
