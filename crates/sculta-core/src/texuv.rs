//! Metric texture coordinates (metres) for faces of textured materials
//! (`Material.tex`, see `contribute/sculta-tex.md`).
//!
//! Per face, in this order:
//! 1. explicit `uvs` (from `unwrap()`, or the metric `u` along / `v` around of a tube or
//!    sweep wall), scaled to metres by the mesh-wide 3D/UV area ratio (one factor per mesh
//!    keeps UV islands continuous);
//! 2. analytic `surface` (when the corners still lie on it): Plane → in-plane frame derived from
//!    `ref_dir`; Cylinder → `(angle·r, axial)`; Cone → `(angle·r(z), slant)`; Sphere →
//!    `(lon·R, lat·R)`; Torus → `(u·R, v·r)`. Angles are unwrapped around the face centroid, so a
//!    face never straddles the ±π seam;
//! 3. triplanar projection on the dominant normal axis.
//!
//! Orientation (Sculta is Z-up): `u × v` is always the outward normal (textures are never
//! mirrored) and `v` points "up" (+Z, else +Y, else +X). A +Z face has `u = +X, v = +Y`; a −Y
//! (front) face has `u = +X, v = +Z`. Coordinates are locked to the surface frame, so they follow
//! the part through rigid transforms.
//!
//! Horizontal analytic planes (normal within ~0.26° of ±Z) have no "up": their frame is the
//! plane's own `ref_dir` frame, which turns with the part. An unrotated primitive keeps
//! `v = +Y`; the same face turned by `a` about Z (`rotate`, copy `k` of `radial`, an `at=`
//! placement with a rotation) has its `u`/`v` turned by `a`, so a texture drawn upright on the
//! first copy appears turned by the copy angle on the others. Faces without analytic surface
//! (triplanar fallback) stay on the world axes.

use crate::analytic::AnalyticSurface;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::f64::consts::TAU;

#[inline]
fn up_score(d: Vec3) -> f64 {
    d.z + 1e-3 * d.y + 1e-6 * d.x
}

/// In-plane frame `(u, v)` for outward normal `n` and in-plane direction `r`: `v` is whichever of
/// `±r`, `±n×r` points most "up", and `u = v × n` (so `u × v = n`).
fn plane_frame(n: Vec3, r: Vec3) -> (Vec3, Vec3) {
    let s = n.cross(r);
    let v = [s, -r, -s].into_iter().fold(r, |b, c| if up_score(c) > up_score(b) { c } else { b });
    (v.cross(n), v)
}

/// `|normal.z|` above which a plane counts as horizontal (tilt under ~0.26°): below that tilt the
/// "most up" choice of [`plane_frame`] would be decided by its world-axis tie-break.
const HORIZONTAL_NZ: f64 = 1.0 - 1e-5;

/// Wraps an angle difference to `[-π, π]`.
#[inline]
fn wrap(a: f64) -> f64 {
    a - TAU * (a / TAU).round()
}

/// Mesh-wide factor turning explicit `Face::uvs` into model units: `sqrt(Σ 3D area / Σ UV area)`.
pub fn explicit_uv_scale(mesh: &PolyMesh) -> f64 {
    let (mut a3, mut a2) = (0.0f64, 0.0f64);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 || f.uvs.len() != n {
            continue;
        }
        let mut s = 0.0f64;
        for i in 0..n {
            let (p, q) = (f.uvs[i], f.uvs[(i + 1) % n]);
            s += p[0] as f64 * q[1] as f64 - q[0] as f64 * p[1] as f64;
        }
        a2 += 0.5 * s.abs();
        a3 += mesh.face_area(fi);
    }
    if a2 > 1e-18 && a3 > 0.0 { (a3 / a2).sqrt() } else { 1.0 }
}

/// Metric UVs (metres) of face `face_idx`, one per corner. `meters_per_unit` is the scene unit
/// scale ([`crate::units::Unit::meters_per_unit`]).
pub fn metric_uvs(mesh: &PolyMesh, face_idx: usize, meters_per_unit: f64) -> Vec<[f32; 2]> {
    let f = &mesh.faces[face_idx];
    let explicit = if f.uvs.len() == f.verts.len() { explicit_uv_scale(mesh) } else { 1.0 };
    metric_uvs_scaled(mesh, face_idx, meters_per_unit, explicit)
}

/// [`metric_uvs`] with the [`explicit_uv_scale`] factor precomputed (whole-mesh export loops).
pub fn metric_uvs_scaled(mesh: &PolyMesh, face_idx: usize, meters_per_unit: f64, explicit_scale: f64) -> Vec<[f32; 2]> {
    let f = &mesh.faces[face_idx];
    let pts: Vec<Vec3> = f.verts.iter().map(|&vi| mesh.verts[vi]).collect();
    let n_out = mesh.face_normal(face_idx);
    let k = meters_per_unit;
    let out = |uv: Vec<(f64, f64)>| uv.into_iter().map(|(u, v)| [(u * k) as f32, (v * k) as f32]).collect();

    if f.uvs.len() == f.verts.len() && !f.uvs.is_empty() {
        return out(f.uvs.iter().map(|uv| (uv[0] as f64 * explicit_scale, uv[1] as f64 * explicit_scale)).collect());
    }
    if let Some((surf, sr)) = f.surface.and_then(|sr| mesh.surfaces.get(sr.id as usize).map(|s| (*s, sr))) {
        if let Some(uv) = analytic_uvs(&surf, sr.same_sense, &pts, n_out) {
            return out(uv);
        }
    }
    // Triplanar: axis-aligned frame of the dominant normal axis, world origin.
    let (ax, ay, az) = (n_out.x.abs(), n_out.y.abs(), n_out.z.abs());
    let (axis, r) = if az >= ax && az >= ay {
        (Vec3::Z * n_out.z.signum(), Vec3::X)
    } else if ax >= ay {
        (Vec3::X * n_out.x.signum(), Vec3::Z)
    } else {
        (Vec3::Y * n_out.y.signum(), Vec3::Z)
    };
    let (u, v) = plane_frame(axis, r);
    out(pts.iter().map(|p| (p.dot(u), p.dot(v))).collect())
}

/// Surface parametrisation of the corners `pts`, or `None` when they no longer lie on `surf`
/// (stale reference after a non-tracked transform or deformation).
fn analytic_uvs(surf: &AnalyticSurface, same_sense: bool, pts: &[Vec3], n_out: Vec3) -> Option<Vec<(f64, f64)>> {
    if pts.is_empty() {
        return None;
    }
    let diam = pts.iter().map(|p| (*p - pts[0]).len()).fold(0.0, f64::max);
    let on = |tol: f64| pts.iter().all(|p| surf.signed_distance(*p).abs() <= tol);
    let (o, a, r) = match *surf {
        AnalyticSurface::Plane { origin, normal, ref_dir } => {
            let n = if same_sense { normal } else { -normal };
            if !on(1e-9 + 1e-4 * diam) || (n_out.len_sq() > 0.5 && n_out.dot(n) < 0.99) {
                return None;
            }
            // Horizontal faces have no "up" candidate: keep the analytic frame, which turns with
            // the part (a canonical `AnalyticSurface::plane` of normal ±Z gives `v = +Y`).
            let (u, v) = if normal.z.abs() > HORIZONTAL_NZ {
                let v = if normal.z > 0.0 { -ref_dir } else { ref_dir };
                (v.cross(n), v)
            } else {
                plane_frame(n, ref_dir)
            };
            return Some(pts.iter().map(|p| ((*p - origin).dot(u), (*p - origin).dot(v))).collect());
        }
        AnalyticSurface::Cylinder { origin, axis, ref_dir, .. }
        | AnalyticSurface::Cone { origin, axis, ref_dir, .. } => (origin, axis, ref_dir),
        AnalyticSurface::Sphere { center, axis, ref_dir, .. }
        | AnalyticSurface::Torus { center, axis, ref_dir, .. } => (center, axis, ref_dir),
    };
    // Revolution surfaces: (angle about the axis, axial coordinate, radial distance) per corner.
    let t = a.cross(r);
    let polar = |p: Vec3| {
        let d = p - o;
        let z = d.dot(a);
        let rad = d - a * z;
        (rad.dot(t).atan2(rad.dot(r)), z, rad.len())
    };
    let cen = polar(pts.iter().fold(Vec3::ZERO, |s, p| s + *p) / pts.len() as f64);
    let pc: Vec<(f64, f64, f64)> = pts
        .iter()
        .map(|&p| {
            let (th, z, rho) = polar(p);
            // Corners on the axis (cone apex, sphere poles) take the face's own angle.
            (if rho > 1e-9 * (1.0 + diam) { cen.0 + wrap(th - cen.0) } else { cen.0 }, z, rho)
        })
        .collect();
    // Keep `v` pointing up (flip both axes = half-turn), mirror `u` on inward-facing faces.
    let sv = if up_score(a) < 0.0 { -1.0 } else { 1.0 };
    let su = if same_sense { sv } else { -sv };
    // Chord sagitta of the coarsest analytic tessellation (16 segments) is ~2% of the radius.
    let uv: Vec<(f64, f64)> = match *surf {
        AnalyticSurface::Cylinder { radius, .. } => {
            if !on(0.03 * radius + 1e-9) {
                return None;
            }
            pc.iter().map(|&(th, z, _)| (th * radius * su, z * sv)).collect()
        }
        AnalyticSurface::Cone { base_radius, semi_angle, .. } => {
            let (ta, ca) = (semi_angle.tan(), semi_angle.cos().max(1e-9));
            let rmax = pc.iter().map(|c| c.2).fold(0.0, f64::max);
            if !on(0.03 * rmax + 1e-9) {
                return None;
            }
            pc.iter().map(|&(th, z, _)| (th * (base_radius + z * ta).max(0.0) * su, z / ca * sv)).collect()
        }
        AnalyticSurface::Sphere { radius, .. } => {
            if !on(0.03 * radius + 1e-9) {
                return None;
            }
            pc.iter().map(|&(th, z, rho)| (th * radius * su, z.atan2(rho) * radius * sv)).collect()
        }
        AnalyticSurface::Torus { major_radius, minor_radius, .. } => {
            if !on(0.03 * (major_radius + minor_radius) + 1e-9) {
                return None;
            }
            let phi_c = cen.1.atan2(cen.2 - major_radius);
            pc.iter()
                .map(|&(th, z, rho)| {
                    let phi = phi_c + wrap(z.atan2(rho - major_radius) - phi_c);
                    (th * major_radius * su, phi * minor_radius * sv)
                })
                .collect()
        }
        AnalyticSurface::Plane { .. } => return None,
    };
    Some(uv)
}

/// Unit 3D directions in which `u` and `v` grow on face `face_idx` with corner UVs `uv`
/// (solved on its largest fan triangle), or `None` for a degenerate face.
fn uv_axes(mesh: &PolyMesh, face_idx: usize, uv: &[[f32; 2]]) -> Option<(Vec3, Vec3)> {
    let f = &mesh.faces[face_idx];
    if f.verts.len() < 3 || uv.len() != f.verts.len() {
        return None;
    }
    let p = |i: usize| mesh.verts[f.verts[i]];
    let best = (1..f.verts.len() - 1).max_by(|&a, &b| {
        let ar = |i: usize| (p(i) - p(0)).cross(p(i + 1) - p(0)).len();
        ar(a).total_cmp(&ar(b))
    })?;
    let (e1, e2) = (p(best) - p(0), p(best + 1) - p(0));
    let (du1, dv1) = (
        (uv[best][0] - uv[0][0]) as f64,
        (uv[best][1] - uv[0][1]) as f64,
    );
    let (du2, dv2) = (
        (uv[best + 1][0] - uv[0][0]) as f64,
        (uv[best + 1][1] - uv[0][1]) as f64,
    );
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() < 1e-18 {
        return None;
    }
    let t = (e1 * dv2 - e2 * dv1) * (1.0 / det);
    let b = (e2 * du1 - e1 * du2) * (1.0 / det);
    (t.len() > 0.0 && b.len() > 0.0).then(|| (t.normalized(), b.normalized()))
}

/// Direction `along=` ("x" | "y" | "z", or "long" with the part's bounding-box size `ext`)
/// as a unit vector; `None` for "" or an unknown value.
pub fn grain_dir(grain: &str, ext: Vec3) -> Option<Vec3> {
    Some(match grain {
        "x" => Vec3::X,
        "y" => Vec3::Y,
        "z" => Vec3::Z,
        "long" if ext.x >= ext.y && ext.x >= ext.z => Vec3::X,
        "long" if ext.y >= ext.z => Vec3::Y,
        "long" => Vec3::Z,
        _ => return None,
    })
}

/// Turns the corner UVs of face `face_idx` a quarter, `(u, v) → (v, -u)` (a rotation: never
/// mirrored), when `g` runs closer to `v` than to `u` on that face, so the texture's `u` follows
/// `g`. End faces (`g` within ~25° of the normal) keep their frame.
pub fn orient_uvs(mesh: &PolyMesh, face_idx: usize, g: Vec3, uv: &mut [[f32; 2]]) {
    let n = mesh.face_normal(face_idx);
    if n.dot(g).abs() > 0.9 {
        return;
    }
    if let Some((tu, tv)) = uv_axes(mesh, face_idx, uv) {
        if tv.dot(g).abs() > tu.dot(g).abs() + 1e-6 {
            for c in uv.iter_mut() {
                *c = [c[1], -c[0]];
            }
        }
    }
}

/// Smooth strips (pleats, waves, faceted curves of planar faces): moves each face's UVs
/// rigidly so that they continue its neighbour's across their shared edge, instead of
/// restarting on every facet. Joins two faces only when they share an edge, a material group
/// and an instance, bend by less than ~40°, and need less than ~15° of turn (frames stay
/// upright); faces on revolution surfaces or with explicit UVs keep theirs. Starts from the
/// largest face of each strip.
pub fn unfold_smooth(mesh: &PolyMesh, uvs: &mut [Option<Vec<[f32; 2]>>], group: &[usize]) {
    use std::collections::HashMap;
    const MIN_COS_BEND: f64 = 0.766; // 40°
    const MAX_TURN: f32 = 0.26; // 15°
    let free = |fi: usize| {
        let f = &mesh.faces[fi];
        uvs[fi].is_some()
            && f.uvs.len() != f.verts.len()
            && f.surface.and_then(|s| mesh.surfaces.get(s.id as usize)).is_none_or(|s| matches!(s, AnalyticSurface::Plane { .. }))
    };
    let q = |p: Vec3| [(p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64, (p.z * 1e6).round() as i64];
    type EdgeKey = ([i64; 3], [i64; 3]);
    let mut edges: HashMap<EdgeKey, Vec<(usize, usize)>> = HashMap::new();
    let cand: Vec<usize> = (0..mesh.faces.len()).filter(|&fi| free(fi)).collect();
    if cand.len() < 2 {
        return;
    }
    for &fi in &cand {
        let n = mesh.faces[fi].verts.len();
        for c in 0..n {
            let (a, b) = (q(mesh.verts[mesh.faces[fi].verts[c]]), q(mesh.verts[mesh.faces[fi].verts[(c + 1) % n]]));
            edges.entry(if a < b { (a, b) } else { (b, a) }).or_default().push((fi, c));
        }
    }
    let mut order = cand;
    order.sort_by(|&a, &b| mesh.face_area(b).total_cmp(&mesh.face_area(a)));
    let mut done = vec![false; mesh.faces.len()];
    let normal: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| if free(fi) { mesh.face_normal(fi) } else { Vec3::ZERO }).collect();
    for root in order {
        if done[root] {
            continue;
        }
        done[root] = true;
        let mut stack = vec![root];
        while let Some(p) = stack.pop() {
            let pf = &mesh.faces[p];
            let n = pf.verts.len();
            for c in 0..n {
                let (ka, kb) = (q(mesh.verts[pf.verts[c]]), q(mesh.verts[pf.verts[(c + 1) % n]]));
                let key = if ka < kb { (ka, kb) } else { (kb, ka) };
                let Some(list) = edges.get(&key) else { continue };
                if list.len() != 2 {
                    continue; // border or non-manifold edge
                }
                for &(ch, cc) in list {
                    let cf = &mesh.faces[ch];
                    if done[ch] || group[ch] != group[p] || cf.inst != pf.inst || normal[ch].dot(normal[p]) < MIN_COS_BEND {
                        continue;
                    }
                    let m = cf.verts.len();
                    // parent corners c, c+1 sit on the child's corners cc+1, cc (opposite winding)
                    let (Some(pu), Some(u)) = (uvs[p].as_ref(), uvs[ch].as_ref()) else { continue };
                    let (pa, pb) = (pu[c], pu[(c + 1) % n]);
                    let (ca, cb) = {
                        if q(mesh.verts[cf.verts[cc]]) == ka { (u[cc], u[(cc + 1) % m]) } else { (u[(cc + 1) % m], u[cc]) }
                    };
                    let (dp, dc) = ([pb[0] - pa[0], pb[1] - pa[1]], [cb[0] - ca[0], cb[1] - ca[1]]);
                    let (lp, lc) = (dp[0].hypot(dp[1]), dc[0].hypot(dc[1]));
                    if lp < 1e-9 || (lp - lc).abs() > 0.01 * lp {
                        continue;
                    }
                    let mut t = dp[1].atan2(dp[0]) - dc[1].atan2(dc[0]);
                    t = (t + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
                    if t.abs() > MAX_TURN {
                        continue;
                    }
                    let (s, co) = t.sin_cos();
                    for uv in uvs[ch].iter_mut().flatten() {
                        let (x, y) = (uv[0] - ca[0], uv[1] - ca[1]);
                        *uv = [pa[0] + co * x - s * y, pa[1] + s * x + co * y];
                    }
                    done[ch] = true;
                    stack.push(ch);
                }
            }
        }
    }
}
