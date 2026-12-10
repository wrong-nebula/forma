//! Instance splitting, world box UVs, re-welding, tangents, variant assignment. Port of
//! texturage/texlib/uv.py (same logic, validated on the shelf).
//!
//! Contract (relied on by bake.rs):
//! Per-corner geometry: pc = triangle corner positions (3 per triangle, world,
//! meters, Y-up), nc = corner normals. After UV generation, `compact` re-welds
//! identical vertices (pos+nrm+uv) into an indexed mesh.

use std::collections::HashMap;

type V3 = [f64; 3];
/// Result of `compact`: (pos, nrm, uv, idx).
pub type CompactMesh = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>);
/// Result of `compact2`: (pos, nrm, uv, uv1, idx).
pub type CompactMesh2 = (
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Vec<[f32; 2]>,
    Vec<u32>,
);

use crate::util::{cross, dot, sub, uf_find as find};
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn v64(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

/// Unit geometric normal of a triangle; falls back to the mean of the corner normals
/// if the triangle is degenerate (zero vector as a last resort).
fn tri_normal(tri: &[[f32; 3]], nc: Option<&[[f32; 3]]>) -> V3 {
    let (a, b, c) = (v64(tri[0]), v64(tri[1]), v64(tri[2]));
    let n = cross(sub(b, a), sub(c, a));
    let ln = norm(n);
    if ln > 1e-14 {
        return [n[0] / ln, n[1] / ln, n[2] / ln];
    }
    match nc {
        Some(nc) => {
            let mut m = [0.0; 3];
            for v in nc {
                for k in 0..3 {
                    m[k] += v[k] as f64 / 3.0;
                }
            }
            m
        }
        None => [0.0; 3],
    }
}

/// Dominant axis (first maximum of |n|, like numpy argmax) and positive side (n > 0).
fn dominant(n: V3) -> (usize, bool) {
    let mut ax = 0;
    for k in 1..3 {
        if n[k].abs() > n[ax].abs() {
            ax = k;
        }
    }
    (ax, n[ax] > 0.0)
}

/// Instance label per vertex (connected components over vertices coincident within `tol`,
/// union-find) -> (labels per original vertex, instance count). Instance order is
/// stable (by smallest vertex index).
pub fn split_instances(pos: &[[f32; 3]], idx: &[u32], tol: f32) -> (Vec<u32>, usize) {
    // Weld by quantized position (round(pos / tol)), like the Python.
    let tol = if tol > 0.0 { tol as f64 } else { 1e-5 };
    let mut weld: HashMap<[i64; 3], u32> = HashMap::with_capacity(pos.len());
    let mut wid = Vec::with_capacity(pos.len());
    for p in pos {
        let key = [
            (p[0] as f64 / tol).round() as i64,
            (p[1] as f64 / tol).round() as i64,
            (p[2] as f64 / tol).round() as i64,
        ];
        let next = weld.len() as u32;
        wid.push(*weld.entry(key).or_insert(next));
    }
    let mut parent: Vec<u32> = (0..weld.len() as u32).collect();
    let mut used = vec![false; weld.len()];
    for t in idx.chunks_exact(3) {
        let a = wid[t[0] as usize];
        let ra = find(&mut parent, a);
        for &v in &t[1..] {
            let rb = find(&mut parent, wid[v as usize]);
            if rb != ra {
                parent[rb as usize] = ra;
            }
        }
        used[a as usize] = true;
    }
    // Only components with at least one triangle are instances.
    let mut root_used = vec![false; weld.len()];
    for (w, &u) in used.iter().enumerate() {
        if u {
            let r = find(&mut parent, w as u32);
            root_used[r as usize] = true;
        }
    }
    let mut label_of_root: Vec<u32> = vec![u32::MAX; weld.len()];
    let mut n = 0u32;
    let mut labels = Vec::with_capacity(pos.len());
    for &w in &wid {
        let r = find(&mut parent, w) as usize;
        if root_used[r] && label_of_root[r] == u32::MAX {
            label_of_root[r] = n;
            n += 1;
        }
        // Orphan vertex (no triangle in its component): u32::MAX.
        labels.push(label_of_root[r]);
    }
    (labels, n as usize)
}

/// Robust per-corner face normals (cross product, falls back to nc if degenerate).
pub fn face_normals(pc: &[[f32; 3]], nc: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(pc.len());
    for (t, tri) in pc.chunks_exact(3).enumerate() {
        let n = tri_normal(tri, nc.get(t * 3..t * 3 + 3));
        let n = [n[0] as f32, n[1] as f32, n[2] as f32];
        out.extend_from_slice(&[n, n, n]);
    }
    out
}

/// World box UV: projection onto the plane of the face normal's dominant axis,
/// 1 UV unit = tile_m meters (continuous across parts, tileable texture expected).
pub fn uv_box_world(pc: &[[f32; 3]], nc: &[[f32; 3]], tile_m: f32) -> Vec<[f32; 2]> {
    let tile = if tile_m.abs() > 0.0 {
        tile_m as f64
    } else {
        1.0
    };
    let mut out = Vec::with_capacity(pc.len());
    for (t, tri) in pc.chunks_exact(3).enumerate() {
        let n = tri_normal(tri, nc.get(t * 3..t * 3 + 3));
        let (ax, _) = dominant(n);
        let s = if n[ax] < 0.0 { -1.0 } else { 1.0 };
        for p in tri {
            let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let (u, up) = match ax {
                0 => (-s * z, y),
                1 => (x, -s * z),
                _ => (s * x, y),
            };
            out.push([(u / tile) as f32, (-up / tile) as f32]);
        }
    }
    out
}

/// Re-welds identical corners (pos, nrm, uv within 1e-6) -> (pos, nrm, uv, idx).
pub fn compact(pc: &[[f32; 3]], nc: &[[f32; 3]], uvc: &[[f32; 2]]) -> CompactMesh {
    let (pos, nrm, uv, _, idx) = compact2(pc, nc, uvc, &[]);
    (pos, nrm, uv, idx)
}

/// [`compact`] with a second UV set `uv1` per corner (empty: none) that also splits vertices;
/// returns (pos, nrm, uv, uv1, idx).
pub fn compact2(
    pc: &[[f32; 3]],
    nc: &[[f32; 3]],
    uvc: &[[f32; 2]],
    uv1: &[[f32; 2]],
) -> CompactMesh2 {
    let n = pc.len().min(nc.len()).min(uvc.len());
    let q = |v: f32| (v as f64 * 1e6).round() as i64;
    let mut seen: HashMap<[i64; 10], u32> = HashMap::with_capacity(n);
    let (mut pos, mut nrm, mut uv, mut uvb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut idx = Vec::with_capacity(n);
    for i in 0..n {
        let (p, nn, t) = (pc[i], nc[i], uvc[i]);
        let t1 = uv1.get(i).copied();
        let w = t1.unwrap_or([0.0; 2]);
        let key = [
            q(p[0]),
            q(p[1]),
            q(p[2]),
            q(nn[0]),
            q(nn[1]),
            q(nn[2]),
            q(t[0]),
            q(t[1]),
            q(w[0]),
            q(w[1]),
        ];
        // first-appearance order (better index locality)
        let next = pos.len() as u32;
        let id = *seen.entry(key).or_insert_with(|| {
            pos.push(p);
            nrm.push(nn);
            uv.push(t);
            if let Some(t1) = t1 {
                uvb.push(t1);
            }
            next
        });
        idx.push(id);
    }
    (pos, nrm, uv, uvb, idx)
}

/// MikkTSpace tangents (w = ±1) for normal maps, as glTF viewers and Blender expect: per face
/// corner, the face's dP/du projected on the vertex normal, weighted by the corner angle
/// (measured in the normal's plane), summed per vertex. Vertices are already split by UV and
/// normal; UVs are never mirrored here, so MikkTSpace's split by orientation does not arise.
pub fn tangents(pos: &[[f32; 3]], nrm: &[[f32; 3]], uv: &[[f32; 2]], idx: &[u32]) -> Vec<[f32; 4]> {
    let nv = pos.len();
    let mut ta = vec![[0.0f64; 3]; nv];
    // signed weight of the corners: > 0 when the face keeps the UV orientation
    let mut orient = vec![0.0f64; nv];
    let p64 = |i: u32| {
        let p = pos[i as usize];
        [p[0] as f64, p[1] as f64, p[2] as f64]
    };
    let w64 = |i: u32| {
        let w = uv[i as usize];
        [w[0] as f64, w[1] as f64]
    };
    let n64 = |i: u32| {
        let n = nrm.get(i as usize).copied().unwrap_or([0.0, 0.0, 1.0]);
        let n = [n[0] as f64, n[1] as f64, n[2] as f64];
        let l = norm(n).max(1e-30);
        [n[0] / l, n[1] / l, n[2] / l]
    };
    let unit = |v: [f64; 3]| {
        let l = norm(v);
        (l > 1e-20).then(|| [v[0] / l, v[1] / l, v[2] / l])
    };
    let in_plane = |v: [f64; 3], n: [f64; 3]| {
        let d = dot(v, n);
        [v[0] - n[0] * d, v[1] - n[1] * d, v[2] - n[2] * d]
    };
    for t in idx.chunks_exact(3) {
        if t.iter()
            .any(|&i| i as usize >= nv || i as usize >= uv.len())
        {
            continue;
        }
        let (p0, p1, p2) = (p64(t[0]), p64(t[1]), p64(t[2]));
        let (w0, w1, w2) = (w64(t[0]), w64(t[1]), w64(t[2]));
        let (e1, e2) = (sub(p1, p0), sub(p2, p0));
        let d1 = [w1[0] - w0[0], w1[1] - w0[1]];
        let d2 = [w2[0] - w0[0], w2[1] - w0[1]];
        // glTF v points down: the orientation is that of (u, -v), as MikkTSpace sees (u, 1 - v)
        let area_st = -(d1[0] * d2[1] - d1[1] * d2[0]);
        let keeps = area_st > 0.0;
        // dP/du, scaled by the signed UV area (MikkTSpace's vOs before its normalisation)
        let os = [
            e1[0] * d2[1] - e2[0] * d1[1],
            e1[1] * d2[1] - e2[1] * d1[1],
            e1[2] * d2[1] - e2[2] * d1[1],
        ];
        let s = if (d1[0] * d2[1] - d1[1] * d2[0]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let Some(os) = unit([os[0] * s, os[1] * s, os[2] * s]) else {
            continue;
        };
        let ps = [p0, p1, p2];
        for k in 0..3 {
            let i = t[k];
            let n = n64(i);
            let (pa, pb) = (ps[(k + 1) % 3], ps[(k + 2) % 3]);
            let (Some(va), Some(vb)) = (
                unit(in_plane(sub(pa, ps[k]), n)),
                unit(in_plane(sub(pb, ps[k]), n)),
            ) else {
                continue;
            };
            let angle = dot(va, vb).clamp(-1.0, 1.0).acos();
            let Some(tc) = unit(in_plane(os, n)) else {
                continue;
            };
            for a in 0..3 {
                ta[i as usize][a] += tc[a] * angle;
            }
            orient[i as usize] += if keeps { angle } else { -angle };
        }
    }
    let mut out = Vec::with_capacity(nv);
    for i in 0..nv {
        let n = n64(i as u32);
        let t = unit(in_plane(ta[i], n)).unwrap_or_else(|| {
            // fallback: any vector perpendicular to the normal
            let alt = cross(
                n,
                if n[0].abs() < 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                },
            );
            unit(alt).unwrap_or([1.0, 0.0, 0.0])
        });
        let hand = if orient[i] < 0.0 { -1.0 } else { 1.0 };
        out.push([t[0] as f32, t[1] as f32, t[2] as f32, hand]);
    }
    out
}

/// Assigns a variant to each instance (0..n_var), avoiding the same one on close neighbors
/// (`neighbors` nearest centers); deterministic for a given seed.
pub fn assign_variants(
    centers: &[[f32; 3]],
    n_var: usize,
    seed: u32,
    neighbors: usize,
) -> Vec<usize> {
    let n = centers.len();
    let n_var = n_var.max(1);
    if n_var == 1 {
        return vec![0; n];
    }
    // Deterministic generator (splitmix64) seeded by (seed, n, n_var).
    let mut state =
        (seed as u64) ^ ((n as u64) << 32) ^ (n_var as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let dist2 = |a: usize, b: usize| -> f64 {
        (0..3)
            .map(|k| (centers[a][k] as f64 - centers[b][k] as f64).powi(2))
            .sum()
    };
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut count = vec![0usize; n_var];
    for i in 0..n {
        // nearest already-assigned neighbors (stable sort by distance)
        // (distance, index) keys: same order as a stable sort, but only the first ones sorted
        let mut done: Vec<(f64, usize)> = (0..i).map(|j| (dist2(i, j), j)).collect();
        let key = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if neighbors < done.len() {
            done.select_nth_unstable_by(neighbors, key);
            done.truncate(neighbors);
        }
        done.sort_unstable_by(key);
        let done: Vec<usize> = done.into_iter().map(|d| d.1).collect();
        let mut banned = vec![false; n_var];
        for &j in done.iter().take(neighbors) {
            banned[out[j]] = true;
        }
        let mut cands: Vec<usize> = (0..n_var).filter(|&v| !banned[v]).collect();
        if cands.is_empty() {
            cands = (0..n_var).collect();
        }
        let least = cands.iter().map(|&v| count[v]).min().unwrap();
        cands.retain(|&v| count[v] == least);
        let pick = cands[(next() % cands.len() as u64) as usize];
        out.push(pick);
        count[pick] += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    type Mesh = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>);

    /// 24-vertex box (4 per face, flat normals), CCW winding seen from outside.
    fn make_box(lo: [f32; 3], d: [f32; 3]) -> Mesh {
        let (mut pos, mut nrm, mut idx) = (Vec::new(), Vec::new(), Vec::new());
        for a in 0..3 {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            for s in [1.0f32, -1.0] {
                let base = pos.len() as u32;
                let mut quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
                if s < 0.0 {
                    quad.reverse();
                }
                for (fb, fc) in quad {
                    let mut p = lo;
                    p[a] += if s > 0.0 { d[a] } else { 0.0 };
                    p[b] += fb * d[b];
                    p[c] += fc * d[c];
                    let mut n = [0.0; 3];
                    n[a] = s;
                    pos.push(p);
                    nrm.push(n);
                }
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        (pos, nrm, idx)
    }

    /// Y-axis cylinder: smooth side + two fan caps.
    fn make_cyl(c: [f32; 3], r: f32, h: f32, seg: usize, phase: f32) -> Mesh {
        let (mut pos, mut nrm, mut idx) = (Vec::new(), Vec::new(), Vec::new());
        let ang = |i: usize| phase + std::f32::consts::TAU * (i % seg) as f32 / seg as f32;
        for i in 0..seg {
            let (s, co) = ang(i).sin_cos();
            pos.push([c[0] + r * s, c[1], c[2] + r * co]);
            nrm.push([s, 0.0, co]);
            pos.push([c[0] + r * s, c[1] + h, c[2] + r * co]);
            nrm.push([s, 0.0, co]);
        }
        for i in 0..seg {
            let (b0, t0) = (2 * i as u32, 2 * i as u32 + 1);
            let (b1, t1) = (2 * ((i + 1) % seg) as u32, 2 * ((i + 1) % seg) as u32 + 1);
            idx.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
        }
        for (y, ny) in [(c[1] + h, 1.0f32), (c[1], -1.0)] {
            let base = pos.len() as u32;
            pos.push([c[0], y, c[2]]);
            nrm.push([0.0, ny, 0.0]);
            for i in 0..seg {
                let (s, co) = ang(i).sin_cos();
                pos.push([c[0] + r * s, y, c[2] + r * co]);
                nrm.push([0.0, ny, 0.0]);
            }
            for i in 0..seg as u32 {
                let (a, b) = (base + 1 + i, base + 1 + (i + 1) % seg as u32);
                if ny > 0.0 {
                    idx.extend_from_slice(&[base, a, b]);
                } else {
                    idx.extend_from_slice(&[base, b, a]);
                }
            }
        }
        (pos, nrm, idx)
    }

    fn merge(parts: &[Mesh]) -> Mesh {
        let (mut pos, mut nrm, mut idx) = (Vec::new(), Vec::new(), Vec::new());
        for (p, n, i) in parts {
            let base = pos.len() as u32;
            pos.extend_from_slice(p);
            nrm.extend_from_slice(n);
            idx.extend(i.iter().map(|v| v + base));
        }
        (pos, nrm, idx)
    }

    fn corners(pos: &[[f32; 3]], nrm: &[[f32; 3]], idx: &[u32], labels: &[u32]) -> Mesh {
        (
            idx.iter().map(|&i| pos[i as usize]).collect(),
            idx.iter().map(|&i| nrm[i as usize]).collect(),
            idx.iter().map(|&i| labels[i as usize]).collect(),
        )
    }

    const LO: [[f32; 3]; 2] = [[0.5, 0.25, -1.0], [3.0, 0.0, 2.0]];
    const DIM: [[f32; 3]; 2] = [[1.0, 2.0, 3.0], [0.4, 0.7, 0.2]];

    fn two_boxes() -> Mesh {
        merge(&[make_box(LO[0], DIM[0]), make_box(LO[1], DIM[1])])
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn uvgen_split_instances() {
        let (pos, _, idx) = make_box([0.0; 3], [1.0; 3]);
        let (lab, n) = split_instances(&pos, &idx, 1e-5);
        assert_eq!(n, 1);
        assert!(lab.iter().all(|&l| l == 0));
        let (pos, _, idx) = two_boxes();
        let (lab, n) = split_instances(&pos, &idx, 1e-5);
        assert_eq!(n, 2);
        assert!(lab[..24].iter().all(|&l| l == 0) && lab[24..].iter().all(|&l| l == 1));
        // two boxes sharing a face = a single instance
        let (pos, _, idx) = merge(&[
            make_box([0.0; 3], [1.0; 3]),
            make_box([1.0, 0.0, 0.0], [1.0; 3]),
        ]);
        assert_eq!(split_instances(&pos, &idx, 1e-5).1, 1);
    }

    #[test]
    fn uvgen_face_normals() {
        let (pos, nrm, idx) = make_box([0.0; 3], [1.0, 2.0, 3.0]);
        let lab = vec![0; pos.len()];
        let (pc, nc, _) = corners(&pos, &nrm, &idx, &lab);
        let fnm = face_normals(&pc, &nc);
        assert_eq!(fnm.len(), pc.len());
        for (a, b) in fnm.iter().zip(&nc) {
            assert!((0..3).all(|k| close(a[k], b[k])), "{a:?} vs {b:?}");
        }
        // degenerate -> falls back to nc
        let p = [[0.0f32; 3]; 3];
        let n = [[0.0f32, 1.0, 0.0]; 3];
        assert_eq!(face_normals(&p, &n)[0], [0.0, 1.0, 0.0]);
    }

    #[test]
    fn uvgen_box_world() {
        let (pos, nrm, idx) = make_box([0.0; 3], [1.0, 2.0, 3.0]);
        let (pc, nc, _) = corners(&pos, &nrm, &idx, &vec![0; pos.len()]);
        let uv = uv_box_world(&pc, &nc, 0.5);
        for i in 0..pc.len() {
            let (p, n) = (pc[i], nc[i]);
            let want = if n[0] != 0.0 {
                [-n[0] * p[2] / 0.5, -p[1] / 0.5]
            } else if n[1] != 0.0 {
                [p[0] / 0.5, n[1] * p[2] / 0.5]
            } else {
                [n[2] * p[0] / 0.5, -p[1] / 0.5]
            };
            assert!(
                close(uv[i][0], want[0]) && close(uv[i][1], want[1]),
                "{p:?} {n:?}"
            );
        }
    }

    #[test]
    fn uvgen_compact() {
        let (pos, nrm, idx) = two_boxes();
        let (lab, _) = split_instances(&pos, &idx, 1e-5);
        let (pc, nc, _) = corners(&pos, &nrm, &idx, &lab);
        let uvc = uv_box_world(&pc, &nc, 0.37);
        let (p, nn, uv, ix) = compact(&pc, &nc, &uvc);
        assert_eq!(pc.len(), 72);
        assert_eq!((p.len(), nn.len(), uv.len(), ix.len()), (48, 48, 48, 72));
        for (c, &i) in ix.iter().enumerate() {
            let i = i as usize;
            assert_eq!((p[i], nn[i]), (pc[c], nc[c]));
            assert!(close(uv[i][0], uvc[c][0]) && close(uv[i][1], uvc[c][1]));
        }
        // first-appearance order
        assert_eq!(&ix[..6], &[0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn uvgen_tangents() {
        let (pos, nrm, idx) = merge(&[
            make_box(LO[0], DIM[0]),
            make_cyl([5.0, 0.0, 0.0], 0.3, 0.2, 32, 0.07),
        ]);
        let (lab, _) = split_instances(&pos, &idx, 1e-5);
        let (pc, nc, _) = corners(&pos, &nrm, &idx, &lab);
        let uvc = uv_box_world(&pc, &nc, 0.5);
        let (p, nn, uv, ix) = compact(&pc, &nc, &uvc);
        let tg = tangents(&p, &nn, &uv, &ix);
        assert_eq!(tg.len(), p.len());
        for (t, n) in tg.iter().zip(&nn) {
            let d = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
            let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            assert!(d.abs() < 1e-4, "non-orthogonal tangent: {d}");
            assert!((l - 1.0).abs() < 1e-4);
            assert_eq!(t[3].abs(), 1.0);
        }
        // box +Z face: u = +x so T = +X
        for i in 0..p.len() {
            if nn[i] == [0.0, 0.0, 1.0] {
                assert!(close(tg[i][0], 1.0), "{:?}", tg[i]);
            }
        }
        // world box UVs are never mirrored: w = +1 on every box face
        for i in 0..p.len() {
            if p[i][0] < 4.0 {
                assert_eq!(tg[i][3], 1.0, "{:?} {:?}", p[i], nn[i]);
            }
        }
        // mirroring u flips the handedness (w = -1) and the tangent
        let flip: Vec<[f32; 2]> = uv.iter().map(|q| [-q[0], q[1]]).collect();
        let tf = tangents(&p, &nn, &flip, &ix);
        for i in 0..p.len() {
            if p[i][0] < 4.0 {
                assert_eq!(tf[i][3], -1.0, "{:?} {:?}", p[i], nn[i]);
                assert!(close(tf[i][0], -tg[i][0]) && close(tf[i][2], -tg[i][2]));
            }
        }
    }

    /// Same tangents as the MikkTSpace ones Blender's glTF exporter writes (smooth surface,
    /// uneven corner angles: the area-weighted sum used before was up to 5° off).
    #[test]
    fn uvgen_tangents_match_mikktspace() {
        let r: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/mikk_ref.json")).unwrap();
        let v3 = |k: &str| -> Vec<[f32; 3]> {
            r[k].as_array()
                .unwrap()
                .iter()
                .map(|x| [0, 1, 2].map(|i| x[i].as_f64().unwrap() as f32))
                .collect()
        };
        let (p, n) = (v3("pos"), v3("nrm"));
        let uv: Vec<[f32; 2]> = r["uv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| [0, 1].map(|i| x[i].as_f64().unwrap() as f32))
            .collect();
        let idx: Vec<u32> = r["idx"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let tg = tangents(&p, &n, &uv, &idx);
        for (i, t) in tg.iter().enumerate() {
            let best = r["tangents"][i]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let w = c[3].as_f64().unwrap() as f32;
                    assert_eq!(t[3], w.signum(), "vertex {i}: handedness");
                    let d: f32 = (0..3).map(|k| t[k] * c[k].as_f64().unwrap() as f32).sum();
                    d.clamp(-1.0, 1.0).acos().to_degrees()
                })
                .fold(f32::MAX, f32::min);
            assert!(best < 0.5, "vertex {i}: {best}° from MikkTSpace");
        }
    }

    #[test]
    fn uvgen_assign_variants() {
        // 11 x 4 grid (like the 44 cans)
        let centers: Vec<[f32; 3]> = (0..44)
            .map(|i| [(i % 11) as f32 * 0.1, 0.0, (i / 11) as f32 * 0.1])
            .collect();
        let a = assign_variants(&centers, 6, 3, 2);
        assert_eq!(a, assign_variants(&centers, 6, 3, 2));
        assert_ne!(a, assign_variants(&centers, 6, 4, 2));
        assert!(a.iter().all(|&v| v < 6));
        // row: with n_var >= 3 and 2 neighbors, two adjacent instances always differ
        for n_var in 3..6 {
            for seed in 0..20 {
                let row: Vec<[f32; 3]> = (0..30).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();
                let v = assign_variants(&row, n_var, seed, 2);
                assert!(v.windows(2).all(|w| w[0] != w[1]), "{v:?}");
                assert!(v.windows(3).all(|w| w[0] != w[2]), "{v:?}");
                let mut count = vec![0; n_var];
                v.iter().for_each(|&x| count[x] += 1);
                assert!(count.iter().all(|&c| c > 0));
            }
        }
        assert_eq!(assign_variants(&centers, 1, 0, 6), vec![0; 44]);
        // large instance counts: a single variant is immediate
        let many: Vec<[f32; 3]> = (0..25_600).map(|i| [i as f32, 0.0, 0.0]).collect();
        let t = std::time::Instant::now();
        assert_eq!(assign_variants(&many, 1, 0, 6), vec![0; 25_600]);
        assert!(t.elapsed().as_secs_f32() < 0.5);
        assert!(assign_variants(&[], 4, 0, 6).is_empty());
    }
}
