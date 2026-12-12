//! Hygiene utilities: canonicalization, SM_ naming, pivot shifting, scene merging,

use crate::PivotMode;
use sculta_core::boolean::{check_overlapping_components, connected_face_groups, OverlapCheck};
use sculta_core::math::{Aabb, Vec3};
use sculta_core::mesh::{Face, Material, Pivot, PolyMesh};

use std::collections::BTreeMap;
use std::sync::Arc;

#[inline]
pub fn canon_f32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        0.0
    } else {
        x
    }
}

pub fn aabb_vec3(pts: &[Vec3]) -> (Vec3, Vec3) {
    let mut bounds = Aabb::empty();
    for &p in pts {
        bounds.include(p);
    }
    (bounds.min, bounds.max)
}

pub fn aabb_f32(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            let v = canon_f32(p[k]);
            mn[k] = mn[k].min(v);
            mx[k] = mx[k].max(v);
        }
    }
    (
        [canon_f32(mn[0]), canon_f32(mn[1]), canon_f32(mn[2])],
        [canon_f32(mx[0]), canon_f32(mx[1]), canon_f32(mx[2])],
    )
}

#[inline]
pub fn zup_to_yup_pos(v: Vec3, scale: f64) -> [f32; 3] {
    [
        canon_f32((v.x * scale) as f32),
        canon_f32((v.z * scale) as f32),
        canon_f32((-v.y * scale) as f32),
    ]
}

#[inline]
pub fn zup_to_yup_dir(v: Vec3) -> [f32; 3] {
    let n = v.normalized();
    [
        canon_f32(n.x as f32),
        canon_f32(n.z as f32),
        canon_f32((-n.y) as f32),
    ]
}

pub(crate) fn sanitize_name(raw: &str) -> String {
    raw.replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_")
}

/// Sanitize an asset name and apply `name_prefix` (defaulting to `SM_` when `prefix_sm` is true
/// and `name_prefix` is `None`), avoiding double-prefixing.
pub fn normalize_asset_name(raw: &str, name_prefix: Option<&str>, prefix_sm: bool) -> String {
    let clean = sanitize_name(raw);
    let trimmed = clean.trim_matches('_');
    let base = if trimmed.is_empty() {
        "ScultaAsset"
    } else {
        trimmed
    };
    let prefix = match name_prefix {
        Some(p) => sanitize_name(p),
        None if prefix_sm => "SM_".to_string(),
        None => String::new(),
    };
    if !prefix.is_empty() && !base.starts_with(&prefix) {
        format!("{prefix}{base}")
    } else {
        base.to_string()
    }
}

/// Merge multiple named parts in Z-up space into one `PolyMesh`, preserving material tables,
/// per-part outward winding, shading configuration, and face tags deterministically.
pub(crate) fn merge_parts_zup(parts: &[(&str, &Arc<PolyMesh>)]) -> Result<PolyMesh, String> {
    if parts.is_empty() {
        return Err("cannot compile empty scene".into());
    }
    if parts.len() == 1 {
        return Ok((**parts[0].1).clone());
    }
    let mut out = PolyMesh::new();
    out.smooth_angle_deg = parts[0].1.smooth_angle_deg;
    out.weighted_normals = parts[0].1.weighted_normals;

    for &(_, mesh) in parts {
        let base_v = out.verts.len();
        let flip_part = mesh.signed_volume() < 0.0;
        out.verts.extend_from_slice(&mesh.verts);

        // Ensure default material slot exists if source has no materials while out does or vice versa
        let mut mat_remap: Vec<u16> = Vec::with_capacity(mesh.materials.len().max(1));
        if mesh.materials.is_empty() {
            let def_id = out.add_material(Material::default());
            mat_remap.push(def_id);
        } else {
            for m in &mesh.materials {
                mat_remap.push(out.add_material(m.clone()));
            }
        }

        for f in &mesh.faces {
            let mut new_verts = f.verts.clone();
            let mut new_uvs = f.uvs.clone();
            if flip_part {
                new_verts.reverse();
                if new_uvs.len() == new_verts.len() {
                    new_uvs.reverse();
                }
            }
            for vi in &mut new_verts {
                *vi += base_v;
            }
            let fi = out.add_face_with_tags(new_verts, f.op_id, None, &f.tags);
            let new_face: &mut Face = &mut out.faces[fi];
            new_face.mat_id = mat_remap[f.mat_id as usize];
            new_face.uvs = new_uvs;
        }
    }
    Ok(out)
}

/// Compute pivot shift in Z-up model units (`BottomCenter`, `Corner`, or `Origin`).
pub fn compute_pivot_offset_zup(mesh: &PolyMesh, mode: PivotMode) -> Vec3 {
    if mesh.verts.is_empty() {
        return Vec3::ZERO;
    }
    match mode {
        PivotMode::Origin => Vec3::ZERO,
        PivotMode::BottomCenter => -Pivot::Base.resolve(mesh),
        PivotMode::Corner => -mesh.aabb().min,
    }
}

pub fn shift_mesh_zup(mesh: &mut PolyMesh, delta: Vec3) {
    if delta.len_sq() == 0.0 {
        return;
    }
    for v in &mut mesh.verts {
        *v += delta;
    }
}

/// Concave-safe triangulation returning local corner triples `[c0, c1, c2]` into `mesh.faces[fi].verts`.
pub(crate) fn triangulate_corners_safe(mesh: &PolyMesh, fi: usize) -> Vec<[usize; 3]> {
    let fv = &mesh.faces[fi].verts;
    let k = fv.len();
    if k < 3 {
        return Vec::new();
    }
    if k == 3 {
        return vec![[0, 1, 2]];
    }
    if k == 4 {
        let n = mesh.face_normal(fi);
        let v = [
            mesh.verts[fv[0]],
            mesh.verts[fv[1]],
            mesh.verts[fv[2]],
            mesh.verts[fv[3]],
        ];
        // Check if any vertex is reflex (sign of corner cross against face normal < 0)
        let mut reflex = None;
        for i in 0..4 {
            let a = v[(i + 3) % 4];
            let b = v[i];
            let c = v[(i + 1) % 4];
            if (b - a).cross(c - b).dot(n) < -1e-12 {
                reflex = Some(i);
                break;
            }
        }
        if let Some(r) = reflex {
            let opp = (r + 2) % 4;
            let n1 = (r + 1) % 4;
            let n3 = (r + 3) % 4;
            return vec![[r, n1, opp], [r, opp, n3]];
        }
        // Convex quad: choose the shorter diagonal
        let d02 = (v[0] - v[2]).len_sq();
        let d13 = (v[1] - v[3]).len_sq();
        return if d02 <= d13 {
            vec![[0, 1, 2], [0, 2, 3]]
        } else {
            vec![[1, 2, 3], [1, 3, 0]]
        };
    }

    // Collinear-safe ear-clipping over local corners 0..k
    let normal = mesh.face_normal(fi);
    if normal.len_sq() > 1e-18 {
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = mesh.verts[fv[0]];
        let pts2d: Vec<[f64; 2]> = fv
            .iter()
            .map(|&vi| {
                let d = mesh.verts[vi] - origin;
                [d.dot(u_axis), d.dot(v_axis)]
            })
            .collect();
        let orient = |a: usize, b: usize, c: usize| -> f64 {
            (pts2d[b][0] - pts2d[a][0]) * (pts2d[c][1] - pts2d[a][1])
                - (pts2d[b][1] - pts2d[a][1]) * (pts2d[c][0] - pts2d[a][0])
        };
        let in_tri = |p: usize, a: usize, b: usize, c: usize| -> bool {
            let s0 = orient(a, b, p);
            let s1 = orient(b, c, p);
            let s2 = orient(c, a, p);
            s0 >= -1e-12 && s1 >= -1e-12 && s2 >= -1e-12
        };

        let mut poly: Vec<usize> = (0..k).collect();
        let mut out = Vec::with_capacity(k - 2);
        let mut guard = k * k + 8;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            // Pass 1: strictly convex ear; Pass 2: allow collinear ear (cross >= -1e-12)
            for tol in [1e-12, -1e-12] {
                for i in 0..m {
                    let prev = poly[(i + m - 1) % m];
                    let curr = poly[i];
                    let next = poly[(i + 1) % m];
                    let cr = orient(prev, curr, next);
                    if cr <= tol {
                        continue;
                    }
                    let any_in = poly.iter().copied().any(|vj| {
                        vj != prev
                            && vj != curr
                            && vj != next
                            && cr > 1e-12
                            && in_tri(vj, prev, curr, next)
                    });
                    if !any_in {
                        if cr > 1e-12 {
                            out.push([prev, curr, next]);
                        }
                        poly.remove(i);
                        clipped = true;
                        break;
                    }
                }
                if clipped {
                    break;
                }
            }
            if !clipped {
                return mesh.triangulate_face_corners(fi);
            }
        }
        if poly.len() == 3 && orient(poly[0], poly[1], poly[2]) > 1e-12 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        if !out.is_empty() {
            return out;
        }
    }
    mesh.triangulate_face_corners(fi)
}

/// A negative shell is a valid cavity only inside a positive shell it does not cross.
pub(crate) fn check_shell_winding(
    mesh: &PolyMesh,
    meters_per_unit: f64,
) -> Result<(), (&'static str, &'static str)> {
    let groups = connected_face_groups(mesh);
    let volume_eps = 1e-15 / meters_per_unit.powi(3);
    let mut shells = Vec::with_capacity(groups.len());
    for faces in groups {
        let mut bounds = Aabb::empty();
        let mut triangles = Vec::new();
        let origin = mesh.verts[mesh.faces[faces[0]].verts[0]];
        let mut volume6 = 0.0;
        for i in faces {
            let face = &mesh.faces[i];
            for &v in &face.verts {
                bounds.include(mesh.verts[v]);
            }
            for tri in triangulate_corners_safe(mesh, i) {
                let tri = tri.map(|j| face.verts[j]);
                let [a, b, c] = tri.map(|v| mesh.verts[v] - origin);
                volume6 += a.dot(b.cross(c));
                triangles.push(tri);
            }
        }
        shells.push(RenderShell {
            bounds,
            volume6,
            triangles,
        });
    }

    let mut budget = 5_000_000;
    for inner in shells.iter().filter(|s| s.volume6 <= volume_eps) {
        if inner.volume6 < -volume_eps {
            match find_parent_shell(inner, shells.iter(), &mesh.verts, &mut budget) {
                Ok(Some(outer)) if outer.volume6 > volume_eps => continue,
                Err(()) => {
                    return Err((
                        "RENDER_CONTAINMENT_UNVERIFIED",
                        "could not verify render shell containment within the work budget",
                    ))
                }
                _ => {}
            }
        }
        return Err((
            "RENDER_WINDING",
            "render mesh contains an inward-wound or zero-volume exterior shell",
        ));
    }
    Ok(())
}

struct RenderShell {
    bounds: Aabb,
    volume6: f64,
    triangles: Vec<[usize; 3]>,
}

fn find_parent_shell<'a>(
    inner: &RenderShell,
    shells: impl Iterator<Item = &'a RenderShell>,
    vertices: &[Vec3],
    budget: &mut usize,
) -> Result<Option<&'a RenderShell>, ()> {
    let mut parents = Vec::new();
    for outer in shells {
        *budget = budget.checked_sub(1).ok_or(())?;
        if outer.volume6.abs() > inner.volume6.abs()
            && outer.bounds.min.min(inner.bounds.min) == outer.bounds.min
            && outer.bounds.max.max(inner.bounds.max) == outer.bounds.max
        {
            parents.push(outer);
        }
    }
    parents.sort_by(|a, b| a.volume6.abs().total_cmp(&b.volume6.abs()));
    let point = vertices[inner.triangles[0][0]];
    for outer in parents {
        *budget = budget
            .checked_sub(outer.triangles.len() + inner.triangles.len())
            .ok_or(())?;
        // A closed shell subtends 4π steradians around an interior point.
        // Checking boundary intersection separately also rejects a shell that
        // starts inside but crosses a concave wall.
        let angle: f64 = outer
            .triangles
            .iter()
            .map(|&tri| {
                let [a, b, c] = tri.map(|index| vertices[index] - point);
                let denominator = a.len() * b.len() * c.len()
                    + a.dot(b) * c.len()
                    + b.dot(c) * a.len()
                    + c.dot(a) * b.len();
                2.0 * a.dot(b.cross(c)).atan2(denominator)
            })
            .sum();
        if angle.abs() <= 2.0 * std::f64::consts::PI {
            continue;
        }
        let mut mesh = PolyMesh::new();
        let mut remap = BTreeMap::new();
        for tri in inner.triangles.iter().chain(&outer.triangles) {
            let ids = tri.map(|index| {
                *remap
                    .entry(index)
                    .or_insert_with(|| mesh.add_vert(vertices[index]))
            });
            mesh.add_face(Vec::from(ids), 0, None);
        }
        // The core checks boundary crossings for either winding. Here the
        // inner shell is inward, so its solid-overlap shortcut does not apply.
        match check_overlapping_components(&mesh) {
            OverlapCheck::Clear => return Ok(Some(outer)),
            OverlapCheck::Overlap => return Ok(None),
            OverlapCheck::Unverified => return Err(()),
        }
    }
    Ok(None)
}

pub(crate) fn uv_orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Strict interior overlap check between two 2D triangles via Sutherland-Hodgman
/// polygon clipping (zero false positives on shared vertices/edges; catches coincident
/// and thin-sliver overlaps).
pub(crate) fn uv_tri2d_strict_overlap(
    mut a: [[f64; 2]; 3],
    mut b: [[f64; 2]; 3],
    min_area: f64,
) -> bool {
    let area_a = uv_orient2d(a[0], a[1], a[2]);
    if area_a.abs() <= 1e-12 {
        return false;
    }
    if area_a < 0.0 {
        a.swap(1, 2);
    }
    let area_b = uv_orient2d(b[0], b[1], b[2]);
    if area_b.abs() <= 1e-12 {
        return false;
    }
    if area_b < 0.0 {
        b.swap(1, 2);
    }

    let mut poly: Vec<[f64; 2]> = a.to_vec();
    let mut next: Vec<[f64; 2]> = Vec::with_capacity(8);
    for i in 0..3 {
        let p = b[i];
        let q = b[(i + 1) % 3];
        next.clear();
        if poly.is_empty() {
            break;
        }
        let m = poly.len();
        for j in 0..m {
            let cur = poly[j];
            let nxt = poly[(j + 1) % m];
            let d_cur = uv_orient2d(p, q, cur);
            let d_nxt = uv_orient2d(p, q, nxt);
            let in_cur = d_cur >= 0.0;
            let in_nxt = d_nxt >= 0.0;
            if in_cur && in_nxt {
                next.push(nxt);
            } else if in_cur && !in_nxt {
                let denom = d_cur - d_nxt;
                if denom.abs() > 1e-18 {
                    let t = d_cur / denom;
                    next.push([
                        cur[0] + (nxt[0] - cur[0]) * t,
                        cur[1] + (nxt[1] - cur[1]) * t,
                    ]);
                }
            } else if !in_cur && in_nxt {
                let denom = d_cur - d_nxt;
                if denom.abs() > 1e-18 {
                    let t = d_cur / denom;
                    next.push([
                        cur[0] + (nxt[0] - cur[0]) * t,
                        cur[1] + (nxt[1] - cur[1]) * t,
                    ]);
                }
                next.push(nxt);
            }
        }
        std::mem::swap(&mut poly, &mut next);
    }
    if poly.len() < 3 {
        return false;
    }
    let mut inter_area2 = 0.0;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        inter_area2 += p[0] * q[1] - q[0] * p[1];
    }
    (0.5 * inter_area2.abs()) > min_area
}
