//! Surface bakes: a texture reading the mesh inputs (`wpos`, `n`, `fid`, `iid`, `edge`, `curv`)
//! is laid out over the mesh itself. Each UV chart gets its own rectangle of one atlas at a
//! uniform density (pixels per metre); every texel knows the triangle under it, so a sample
//! gets its world position, normal, facet, instance and distance to the facet's sharp edges.
use crate::eval::MESH_W;
use crate::noise::{hash_u32, u01};
use std::collections::HashMap;

/// Margin around each chart's rectangle, filled from the nearest triangle (mip bleeding).
pub const PAD: u32 = 4;
/// Facet: connected triangles whose normals are within about 1 degree.
const FACET_COS: f32 = 0.9998;
/// An edge between two facets is sharp beyond this bend (cos 10 degrees).
const SHARP_COS: f32 = 0.985;
/// Most facets laid out one rectangle each (beyond: by UV chart).
const MAX_FACET_CHARTS: usize = 4096;
/// `edge` of a facet without sharp edges (smooth surfaces): far.
pub const NO_EDGE: f32 = 10.0;

/// One triangle of the surface, as the bake reads it.
#[derive(Clone, Copy, Debug)]
pub struct SurfTri {
    /// Corner positions and normals in the script frame (Z up), metres.
    pub p: [[f32; 3]; 3],
    pub n: [[f32; 3]; 3],
    /// Metric UVs of the corners (metres, glTF convention: v down).
    pub uv: [[f32; 2]; 3],
    /// Instance label and UV chart (global to the material).
    pub inst: u32,
    pub chart: u32,
}

/// Per triangle: atlas pixels -> barycentric weights, and what the samples interpolate.
struct Tri {
    /// b1 = inv[0]·(x, y, 1), b2 = inv[1]·(x, y, 1), b0 = 1 - b1 - b2.
    inv: [[f32; 3]; 2],
    p: [[f32; 3]; 3],
    n: [[f32; 3]; 3],
    /// User `uv`: metric UV / tile.
    uv: [[f32; 2]; 3],
    fid: f32,
    iid: f32,
    facet: u32,
    /// Curvature of the sharpest bend at the corners (1/m, convex > 0).
    bend: [f32; 3],
    /// Ambient occlusion at the corners (1 open), 1 when not baked.
    ao: [f32; 3],
}

/// Sharp edge of a facet: segment and bend (1 = 90 degrees convex, -1 concave).
#[derive(Clone, Copy)]
struct Seg {
    a: [f32; 3],
    b: [f32; 3],
    bend: f32,
}

/// The layout of a surface bake and what each texel samples.
pub struct Surface {
    /// Atlas side in pixels.
    pub res: u32,
    /// Pixels per metre, and per unit of the user `uv` (`tile` metres).
    pub density: f32,
    pub px_per_uv: f32,
    /// Triangle under each texel (`u32::MAX`: none).
    texel: Vec<u32>,
    tris: Vec<Tri>,
    segs: Vec<Vec<Seg>>,
    /// Area-weighted centre of each facet.
    centre: Vec<[f32; 3]>,
    /// Atlas UV (0..1) of each triangle corner.
    pub corner_uv: Vec<[[f32; 2]; 3]>,
    /// Texels claimed by two triangles (a chart whose UVs overlap themselves).
    pub overlap: usize,
    /// Charts laid out, after the splits (folded, overlapping or sparse charts cut).
    pub charts: usize,
    /// Each instance's own frame (centre, main axes as rows) and the frame of each triangle:
    /// `opos`/`onrm` follow the part wherever it is moved or turned.
    frames: Vec<Frame>,
    frame_of: Vec<u32>,
}

/// An instance's frame: centre, and its main axes (rows).
type Frame = ([f32; 3], [[f32; 3]; 3]);

/// Copies of a part share their atlas charts: the instances whose triangles match another's,
/// in order, in their own frames (up to a half-turn about an axis, for symmetric parts), are
/// left out. Returns the triangles to lay out and, per input triangle, the one it shares.
pub fn share_copies(tris: &[SurfTri]) -> (Vec<SurfTri>, Vec<usize>) {
    let (frames, of) = instance_frames(tris);
    let mut members: Vec<Vec<usize>> = vec![vec![]; frames.len()];
    // rank of each triangle within its instance
    let mut rank = vec![0usize; tris.len()];
    for (i, &f) in of.iter().enumerate() {
        rank[i] = members[f as usize].len();
        members[f as usize].push(i);
    }
    // size of each instance, for the tolerance
    let local = |f: usize, p: [f32; 3], flip: [f32; 3]| {
        let (o, e) = frames[f];
        let d = sub(p, o);
        [0, 1, 2].map(|k| dot(d, e[k]) * flip[k])
    };
    const FLIPS: [[f32; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ];
    let mut rep: Vec<usize> = (0..frames.len()).collect();
    let mut reps: Vec<usize> = vec![];
    for f in 0..frames.len() {
        let m = &members[f];
        let ext = m
            .iter()
            .flat_map(|&i| tris[i].p)
            .map(|p| {
                let q = local(f, p, [1.0; 3]);
                q[0].abs().max(q[1].abs()).max(q[2].abs())
            })
            .fold(0.0f32, f32::max);
        let tol = (ext * 1e-4).max(1e-7);
        let same = |r: usize| {
            let mr = &members[r];
            mr.len() == m.len()
                && FLIPS.iter().any(|&fl| {
                    m.iter().zip(mr).all(|(&i, &j)| {
                        (0..3).all(|c| {
                            let (a, b) =
                                (local(f, tris[i].p[c], fl), local(r, tris[j].p[c], [1.0; 3]));
                            (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
                        })
                    })
                })
        };
        match reps.iter().find(|&&r| same(r)) {
            Some(&r) => rep[f] = r,
            None => reps.push(f),
        }
    }
    let mut kept = vec![usize::MAX; tris.len()];
    let mut out = vec![];
    // the kept charts, numbered again from 0 (no empty chart left for the packer)
    let mut charts: HashMap<u32, u32> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        if rep[of[i] as usize] == of[i] as usize {
            kept[i] = out.len();
            let n = charts.len() as u32;
            let chart = *charts.entry(t.chart).or_insert(n);
            out.push(SurfTri { chart, ..*t });
        }
    }
    let map = (0..tris.len())
        .map(|i| {
            let f = of[i] as usize;
            let r = rep[f];
            if r == f {
                kept[i]
            } else {
                kept[members[r][rank[i]]]
            }
        })
        .collect();
    (out, map)
}

/// Eigenvectors (rows, by decreasing eigenvalue) of a symmetric 3x3 matrix (Jacobi).
fn eigen3(mut a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let (mut p, mut q, mut big) = (0, 1, 0.0f64);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            if a[i][j].abs() > big {
                (p, q, big) = (i, j, a[i][j].abs());
            }
        }
        if big < 1e-18 {
            break;
        }
        let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (c, s) = (th.cos(), th.sin());
        // a <- Jᵀ a J, v <- v J (columns of v are the eigenvectors)
        for row in a.iter_mut() {
            let (akp, akq) = (row[p], row[q]);
            row[p] = c * akp - s * akq;
            row[q] = s * akp + c * akq;
        }
        let (rp, rq) = (a[p], a[q]);
        for k in 0..3 {
            a[p][k] = c * rp[k] - s * rq[k];
            a[q][k] = s * rp[k] + c * rq[k];
        }
        for row in v.iter_mut() {
            let (vp, vq) = (row[p], row[q]);
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| {
        a[j][j]
            .partial_cmp(&a[i][i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.map(|i| [v[0][i], v[1][i], v[2][i]])
}

/// The frame of each instance: area-weighted centre, and the main axes of its surface (the
/// longest first), each pointing to the side where more of the surface lies (third moment),
/// right-handed. Copies of a part, moved or turned, get the same pattern in it.
fn instance_frames(tris: &[SurfTri]) -> (Vec<Frame>, Vec<u32>) {
    let mut ids: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let frame_of: Vec<u32> = tris
        .iter()
        .map(|t| {
            let n = ids.len();
            *ids.entry(t.inst).or_insert(n) as u32
        })
        .collect();
    let nf = ids.len();
    let tri_c = |t: &SurfTri| [0, 1, 2].map(|k| (t.p[0][k] + t.p[1][k] + t.p[2][k]) as f64 / 3.0);
    let tri_a = |t: &SurfTri| {
        0.5 * (dot(
            cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])),
            cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])),
        ))
        .sqrt() as f64
    };
    let mut area = vec![0.0f64; nf];
    let mut cen = vec![[0.0f64; 3]; nf];
    for (t, &f) in tris.iter().zip(&frame_of) {
        let (a, c) = (tri_a(t), tri_c(t));
        area[f as usize] += a;
        for k in 0..3 {
            cen[f as usize][k] += a * c[k];
        }
    }
    for f in 0..nf {
        let a = area[f].max(1e-30);
        cen[f] = cen[f].map(|x| x / a);
    }
    let mut cov = vec![[[0.0f64; 3]; 3]; nf];
    for (t, &f) in tris.iter().zip(&frame_of) {
        let a = tri_a(t);
        // the corners and the centre stand for the triangle
        let pts =
            [t.p[0], t.p[1], t.p[2]].map(|p| [0, 1, 2].map(|k| p[k] as f64 - cen[f as usize][k]));
        let c = tri_c(t).map(|x| x);
        let cc = [0, 1, 2].map(|k| c[k] - cen[f as usize][k]);
        for (q, w) in pts.iter().map(|q| (*q, 1.0 / 12.0)).chain([(cc, 0.75)]) {
            for i in 0..3 {
                for j in 0..3 {
                    cov[f as usize][i][j] += a * w * q[i] * q[j];
                }
            }
        }
    }
    let mut skew = vec![[[0.0f64; 3]; 3]; nf];
    let axes: Vec<[[f64; 3]; 3]> = cov.into_iter().map(eigen3).collect();
    for (t, &f) in tris.iter().zip(&frame_of) {
        let a = tri_a(t);
        let c = tri_c(t);
        let d = [0, 1, 2].map(|k| c[k] - cen[f as usize][k]);
        for (i, e) in axes[f as usize].iter().enumerate() {
            let x = d[0] * e[0] + d[1] * e[1] + d[2] * e[2];
            skew[f as usize][i][0] += a * x * x * x;
        }
    }
    let frames = (0..nf)
        .map(|f| {
            let mut e = axes[f];
            for i in 0..2 {
                if skew[f][i][0] < 0.0 {
                    e[i] = e[i].map(|x| -x);
                }
            }
            e[2] = [
                e[0][1] * e[1][2] - e[0][2] * e[1][1],
                e[0][2] * e[1][0] - e[0][0] * e[1][2],
                e[0][0] * e[1][1] - e[0][1] * e[1][0],
            ];
            (cen[f].map(|x| x as f32), e.map(|r| r.map(|x| x as f32)))
        })
        .collect();
    (frames, frame_of)
}

use crate::util::{cross, dot, sub, uf_find as find};

fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    if l > 1e-20 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Unit face normal, oriented like the corner normals.
fn face_normal(t: &SurfTri) -> [f32; 3] {
    let g = norm(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])));
    let v = [
        t.n[0][0] + t.n[1][0] + t.n[2][0],
        t.n[0][1] + t.n[1][1] + t.n[2][1],
        t.n[0][2] + t.n[1][2] + t.n[2][2],
    ];
    if dot(g, v) < 0.0 {
        [-g[0], -g[1], -g[2]]
    } else {
        g
    }
}

/// Curvature of the sharpest bend (1/m, convex > 0) over each triangle: the larger-magnitude
/// principal curvature of its shading normals (the shape operator solved on its two edges).
/// A cylinder of radius r reads 1/r on its side whatever its segments, a flat cap 0, a fillet
/// 1/its radius; flat-shaded facets read 0 (their sharp edges are `edge` / `curv`).
/// [`tri_bend`] at each triangle corner: of the triangles that share the corner (same position
/// and instance), the value of smallest magnitude, so a fillet fades to the flat beside it
/// within its own triangles and never spills over the flat ones.
fn corner_bend(tris: &[SurfTri]) -> Vec<[f32; 3]> {
    let tb = tri_bend(tris);
    let q = |v: f32| (v as f64 * 1e5).round() as i64;
    let key = |t: &SurfTri, p: [f32; 3]| (t.inst, [q(p[0]), q(p[1]), q(p[2])]);
    let mut at: HashMap<(u32, [i64; 3]), f32> = HashMap::new();
    for (t, &b) in tris.iter().zip(&tb) {
        for p in t.p {
            at.entry(key(t, p))
                .and_modify(|v| {
                    if b.abs() < v.abs() {
                        *v = b
                    }
                })
                .or_insert(b);
        }
    }
    tris.iter().map(|t| t.p.map(|p| at[&key(t, p)])).collect()
}

fn tri_bend(tris: &[SurfTri]) -> Vec<f32> {
    tris.iter()
        .map(|t| {
            let f = face_normal(t);
            let e1 = sub(t.p[1], t.p[0]);
            let l = dot(e1, e1).sqrt();
            if l < 1e-12 {
                return 0.0;
            }
            let u = [e1[0] / l, e1[1] / l, e1[2] / l];
            let v = cross(f, u);
            let to2 = |a: [f32; 3]| [dot(a, u), dot(a, v)];
            let (a, b) = (to2(e1), to2(sub(t.p[2], t.p[0])));
            let (da, db) = (to2(sub(t.n[1], t.n[0])), to2(sub(t.n[2], t.n[0])));
            // S [a b] = [da db]  =>  S = [da db] [a b]^-1
            let det = a[0] * b[1] - b[0] * a[1];
            if det.abs() < 1e-20 {
                return 0.0;
            }
            let inv = [[b[1] / det, -b[0] / det], [-a[1] / det, a[0] / det]];
            let s = |r: usize, c: usize| da[r] * inv[0][c] + db[r] * inv[1][c];
            let (sxx, syy, sxy) = (s(0, 0), s(1, 1), 0.5 * (s(0, 1) + s(1, 0)));
            let (m, d) = (
                0.5 * (sxx + syy),
                (0.25 * (sxx - syy).powi(2) + sxy * sxy).sqrt(),
            );
            let (k1, k2) = (m + d, m - d);
            if k1.abs() >= k2.abs() {
                k1
            } else {
                k2
            }
        })
        .collect()
}

/// Undirected edge: its two quantised end points, in order.
type EdgeKey = ([i64; 3], [i64; 3]);

/// Facet of each triangle, and the sharp edges of each facet.
fn facets(tris: &[SurfTri]) -> (Vec<u32>, Vec<Vec<Seg>>) {
    let q = |v: f32| (v as f64 * 1e5).round() as i64;
    let key = |p: [f32; 3]| [q(p[0]), q(p[1]), q(p[2])];
    let fnrm: Vec<[f32; 3]> = tris.iter().map(face_normal).collect();
    // triangles around each undirected edge
    let mut edges: HashMap<EdgeKey, Vec<(u32, u8)>> = HashMap::new();
    for (t, tr) in tris.iter().enumerate() {
        for e in 0..3u8 {
            let (a, b) = (key(tr.p[e as usize]), key(tr.p[(e as usize + 1) % 3]));
            let k = if a <= b { (a, b) } else { (b, a) };
            edges.entry(k).or_default().push((t as u32, e));
        }
    }
    let mut parent: Vec<u32> = (0..tris.len() as u32).collect();
    for around in edges.values() {
        for (i, &(a, _)) in around.iter().enumerate() {
            for &(b, _) in &around[i + 1..] {
                let (ta, tb) = (&tris[a as usize], &tris[b as usize]);
                if ta.inst == tb.inst && dot(fnrm[a as usize], fnrm[b as usize]) > FACET_COS {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra.max(rb) as usize] = ra.min(rb);
                }
            }
        }
    }
    let mut id = vec![u32::MAX; tris.len()];
    let mut nf = 0u32;
    let facet: Vec<u32> = (0..tris.len() as u32)
        .map(|t| {
            let r = find(&mut parent, t) as usize;
            if id[r] == u32::MAX {
                id[r] = nf;
                nf += 1;
            }
            id[r]
        })
        .collect();
    let mut segs: Vec<Vec<Seg>> = vec![vec![]; nf as usize];
    for around in edges.values() {
        for &(t, e) in around {
            let f = facet[t as usize];
            if around
                .iter()
                .any(|&(o, _)| o != t && facet[o as usize] == f)
            {
                continue; // inside the facet
            }
            let tr = &tris[t as usize];
            let (a, b) = (tr.p[e as usize], tr.p[(e as usize + 1) % 3]);
            let nb = around
                .iter()
                .filter(|&&(o, _)| o != t && tris[o as usize].inst == tr.inst)
                .map(|&(o, _)| o)
                .next();
            let bend = match nb {
                // open border: counts as a convex right angle
                None => 1.0,
                Some(o) => {
                    let c = dot(fnrm[t as usize], fnrm[o as usize]);
                    if c > SHARP_COS {
                        continue;
                    }
                    let to = &tris[o as usize].p;
                    let centre = [
                        (to[0][0] + to[1][0] + to[2][0]) / 3.0,
                        (to[0][1] + to[1][1] + to[2][1]) / 3.0,
                        (to[0][2] + to[1][2] + to[2][2]) / 3.0,
                    ];
                    let angle = c.clamp(-1.0, 1.0).acos() / std::f32::consts::FRAC_PI_2;
                    // the neighbour below this facet's plane: convex
                    if dot(fnrm[t as usize], sub(centre, a)) < 0.0 {
                        angle
                    } else {
                        -angle
                    }
                }
            };
            segs[f as usize].push(Seg { a, b, bend });
        }
    }
    (facet, segs)
}

/// Shading group of each triangle: connected across edges whose corner normals agree on both
/// sides (smooth shading), so a flat-shaded facet stands alone and a smooth patch stays whole.
fn shading_groups(tris: &[SurfTri]) -> (Vec<u32>, usize) {
    let q = |v: f32| (v as f64 * 1e5).round() as i64;
    let key = |p: [f32; 3]| [q(p[0]), q(p[1]), q(p[2])];
    let same = |a: [f32; 3], b: [f32; 3]| dot(a, b) > 0.9995;
    // per undirected edge: (triangle, normal at the lower end, normal at the upper end)
    type Side = (u32, [f32; 3], [f32; 3]);
    let mut edges: HashMap<EdgeKey, Vec<Side>> = HashMap::new();
    for (t, tr) in tris.iter().enumerate() {
        for e in 0..3 {
            let (i, j) = (e, (e + 1) % 3);
            let (a, b) = (key(tr.p[i]), key(tr.p[j]));
            let side = if a <= b {
                (t as u32, tr.n[i], tr.n[j])
            } else {
                (t as u32, tr.n[j], tr.n[i])
            };
            edges
                .entry(if a <= b { (a, b) } else { (b, a) })
                .or_default()
                .push(side);
        }
    }
    let mut parent: Vec<u32> = (0..tris.len() as u32).collect();
    for around in edges.values() {
        for (i, &(a, na0, na1)) in around.iter().enumerate() {
            for &(b, nb0, nb1) in &around[i + 1..] {
                if tris[a as usize].inst == tris[b as usize].inst
                    && same(na0, nb0)
                    && same(na1, nb1)
                {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra.max(rb) as usize] = ra.min(rb);
                }
            }
        }
    }
    let mut id = vec![u32::MAX; tris.len()];
    let mut n = 0u32;
    let g = (0..tris.len() as u32)
        .map(|t| {
            let r = find(&mut parent, t) as usize;
            if id[r] == u32::MAX {
                id[r] = n;
                n += 1;
            }
            id[r]
        })
        .collect();
    (g, n as usize)
}

/// `u` turned by the angle `a` (radians).
fn rot(a: f32, u: [f32; 2]) -> [f32; 2] {
    let (s, c) = a.sin_cos();
    [c * u[0] - s * u[1], s * u[0] + c * u[1]]
}

/// Per chart: the turn (1 degree steps) whose bounding rectangle is smallest, if it saves at
/// least 10 % (upright charts stay upright).
fn chart_turns(tris: &[SurfTri], nc: usize) -> Vec<f32> {
    let mut pts: Vec<Vec<[f32; 2]>> = vec![vec![]; nc];
    for t in tris {
        pts[t.chart as usize].extend(t.uv);
    }
    pts.iter()
        .map(|p| {
            let size = |a: f32| -> (f32, f32) {
                let mut b = [
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ];
                for &u in p {
                    let r = rot(a, u);
                    b = [
                        b[0].min(r[0]),
                        b[1].min(r[1]),
                        b[2].max(r[0]),
                        b[3].max(r[1]),
                    ];
                }
                ((b[2] - b[0]).max(0.0), (b[3] - b[1]).max(0.0))
            };
            let area = |a: f32| {
                let (w, h) = size(a);
                w * h
            };
            let a0 = area(0.0);
            let (best, ab) = (1..90)
                .map(|k| (k as f32).to_radians())
                .map(|a| (a, area(a)))
                .fold((0.0, a0), |m, x| if x.1 < m.1 { x } else { m });
            if ab < 0.9 * a0 {
                best
            } else {
                0.0
            }
        })
        .collect()
}

/// Charts that fill less than this share of their rectangle are cut by facing direction.
const MIN_CHART_FILL: f32 = 0.5;

/// Per chart: UV bounding box, UV area and triangle count.
fn chart_stats(tris: &[SurfTri]) -> (Vec<[f32; 4]>, Vec<f32>, Vec<u32>) {
    let nc = tris.iter().map(|t| t.chart as usize + 1).max().unwrap_or(0);
    let mut bb = vec![
        [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY
        ];
        nc
    ];
    let (mut area, mut n) = (vec![0.0f32; nc], vec![0u32; nc]);
    for t in tris {
        let c = t.chart as usize;
        for uv in t.uv {
            let b = &mut bb[c];
            *b = [
                b[0].min(uv[0]),
                b[1].min(uv[1]),
                b[2].max(uv[0]),
                b[3].max(uv[1]),
            ];
        }
        let (u, v, o) = (t.uv[1], t.uv[2], t.uv[0]);
        area[c] += 0.5 * ((u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])).abs();
        n[c] += 1;
    }
    (bb, area, n)
}

/// Charts renumbered from 0 by (old chart, part) key.
fn relabel(tris: Vec<SurfTri>, part: impl Fn(&SurfTri) -> u32) -> Vec<SurfTri> {
    let mut ids: HashMap<(u32, u32), u32> = HashMap::new();
    tris.into_iter()
        .map(|t| {
            let next = ids.len() as u32;
            let chart = *ids.entry((t.chart, part(&t))).or_insert(next);
            SurfTri { chart, ..t }
        })
        .collect()
}

/// Moves out of each chart the triangles whose UVs land on those of another part of it (a
/// projection over a surface that rolls back under itself, a seam welded across): both places
/// would read the same texels, a tint stepping along their outlines. Rasterised on a grid of
/// `OVERLAP_CELL` metres (coarser on big charts), in triangle order; a triangle that covers a
/// cell another holds goes to a new chart, again until none do.
fn split_overlapping_charts(mut tris: Vec<SurfTri>) -> Vec<SurfTri> {
    const OVERLAP_CELL: f32 = 0.002;
    for _ in 0..4 {
        let (bb, _, _) = chart_stats(&tris);
        let cell: Vec<f32> = bb
            .iter()
            .map(|b| OVERLAP_CELL.max((b[2] - b[0]).max(b[3] - b[1]) / 1024.0))
            .collect();
        let mut grid: HashMap<(u32, i32, i32), ()> = HashMap::new();
        let mut moved = vec![false; tris.len()];
        for (ti, t) in tris.iter().enumerate() {
            let c = t.chart as usize;
            let h = cell[c];
            let q = t.uv.map(|u| [u[0] / h, u[1] / h]);
            let (e1, e2) = (
                [q[1][0] - q[0][0], q[1][1] - q[0][1]],
                [q[2][0] - q[0][0], q[2][1] - q[0][1]],
            );
            let det = e1[0] * e2[1] - e2[0] * e1[1];
            if det.abs() < 1e-9 {
                continue;
            }
            let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor() as i32;
            let hi = |k: usize| {
                q.iter()
                    .map(|p| p[k])
                    .fold(f32::NEG_INFINITY, f32::max)
                    .ceil() as i32
            };
            let mut cells = vec![];
            let mut clash = false;
            'scan: for y in lo(1)..hi(1) {
                for x in lo(0)..hi(0) {
                    let (dx, dy) = (x as f32 + 0.5 - q[0][0], y as f32 + 0.5 - q[0][1]);
                    let b1 = (dx * e2[1] - dy * e2[0]) / det;
                    let b2 = (e1[0] * dy - e1[1] * dx) / det;
                    // strictly inside: a texel on a shared edge is not a clash
                    if b1 < 0.02 || b2 < 0.02 || b1 + b2 > 0.98 {
                        continue;
                    }
                    // interiors of a valid layout never meet
                    if grid.contains_key(&(t.chart, x, y)) {
                        clash = true;
                        break 'scan;
                    }
                    cells.push((t.chart, x, y));
                }
            }
            if clash {
                moved[ti] = true;
            } else {
                for k in cells {
                    grid.insert(k, ());
                }
            }
        }
        if !moved.contains(&true) {
            break;
        }
        let mut ids: HashMap<(u32, bool), u32> = HashMap::new();
        for (t, m) in tris.iter_mut().zip(moved) {
            let next = ids.len() as u32;
            t.chart = *ids.entry((t.chart, m)).or_insert(next);
        }
    }
    tris
}

/// Cuts the charts that fill little of their bounding rectangle, which waste the atlas: first
/// by facing direction (±x, ±y, ±z: a box unfolded into a cross), then in halves across their
/// longer side (a curved strip) until each fills half its rectangle or has few triangles.
fn split_sparse_charts(tris: Vec<SurfTri>) -> Vec<SurfTri> {
    let sparse = |tris: &[SurfTri], min_tris: u32| -> Vec<Option<[f32; 4]>> {
        let (bb, area, n) = chart_stats(tris);
        (0..bb.len())
            .map(|c| {
                let b = bb[c];
                let box_area = (b[2] - b[0]) * (b[3] - b[1]);
                (n[c] >= min_tris && box_area > 0.0 && area[c] < MIN_CHART_FILL * box_area)
                    .then_some(b)
            })
            .collect()
    };
    let sp = sparse(&tris, 1);
    let mut tris = relabel(tris, |t| match sp[t.chart as usize] {
        None => 0,
        Some(_) => {
            let n = face_normal(t);
            let k = (0..3)
                .max_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()))
                .unwrap_or(2);
            1 + 2 * k as u32 + (n[k] < 0.0) as u32
        }
    });
    for _ in 0..8 {
        let sp = sparse(&tris, 8);
        if sp.iter().all(Option::is_none) {
            break;
        }
        tris = relabel(tris, |t| match sp[t.chart as usize] {
            None => 0,
            Some(b) => {
                let k = if b[2] - b[0] >= b[3] - b[1] { 0 } else { 1 };
                let c = (t.uv[0][k] + t.uv[1][k] + t.uv[2][k]) / 3.0;
                1 + (c > 0.5 * (b[k] + b[k + 2])) as u32
            }
        });
    }
    tris
}

/// Packs `sizes` (w, h in pixels) into a `res` square, tallest first: origins, or None.
fn pack(sizes: &[(u32, u32)], res: u32) -> Option<Vec<(u32, u32)>> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| {
        (
            std::cmp::Reverse(sizes[i].1),
            std::cmp::Reverse(sizes[i].0),
            i,
        )
    });
    // skyline in columns of Q pixels: each chart goes where its bottom lands lowest
    const Q: u32 = 4;
    let cols = res.div_ceil(Q) as usize;
    let mut sky = vec![0u32; cols];
    let mut at = vec![(0, 0); sizes.len()];
    for i in order {
        let (w, h) = sizes[i];
        if w == 0 || h == 0 {
            continue;
        }
        let wc = w.div_ceil(Q) as usize;
        if wc > cols {
            return None;
        }
        let mut best: Option<(u32, usize)> = None;
        for x in 0..=cols - wc {
            let y = sky[x..x + wc].iter().copied().max().unwrap_or(0);
            if best.is_none_or(|b| y < b.0) {
                best = Some((y, x));
            }
        }
        let (y, x) = best?;
        if y + h > res {
            return None;
        }
        at[i] = (x as u32 * Q, y);
        for c in &mut sky[x..x + wc] {
            *c = y + h;
        }
    }
    Some(at)
}

impl Surface {
    /// Lays the charts of `tris` out in a `res` square atlas at the largest uniform density
    /// that fits, and rasterises them. `tile`: metres per unit of the user `uv`.
    pub fn build(tris: &[SurfTri], res: u32, tile: f32, seed: u32) -> Result<Surface, String> {
        Surface::build_ao(tris, res, tile, seed, false)
    }

    /// [`Surface::build`], baking the `ao` input too when `ao` (ray cast: only when read).
    pub fn build_ao(
        tris: &[SurfTri],
        res: u32,
        tile: f32,
        seed: u32,
        ao: bool,
    ) -> Result<Surface, String> {
        if tris.is_empty() {
            return Err("no triangle to texture".into());
        }
        let (facet, segs) = facets(tris);
        let bends = corner_bend(tris);
        let aos = if ao {
            // reach: a tenth of a metre, less on small objects (a quarter of their size)
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for t in tris {
                for p in t.p {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            let diag = dot(sub(hi, lo), sub(hi, lo)).sqrt();
            let geo: Vec<_> = tris.iter().map(|t| (t.p, t.n)).collect();
            crate::ao::corner_ao(&geo, (0.25 * diag).min(0.1), 48)
        } else {
            vec![[1.0; 3]; tris.len()]
        };
        // few flat-shaded facets (low poly): a rectangle per facet, so that a facet's colour
        // never bleeds into its neighbour's texels; smooth patches keep their UV chart whole
        let (group, ng) = shading_groups(tris);
        let mut ids: HashMap<(u32, u32), u32> = HashMap::new();
        let tris: Vec<SurfTri> = if ng <= MAX_FACET_CHARTS {
            tris.iter()
                .zip(&group)
                .map(|(t, &f)| {
                    let n = ids.len() as u32;
                    SurfTri {
                        chart: *ids.entry((t.chart, f)).or_insert(n),
                        ..*t
                    }
                })
                .collect()
        } else {
            tris.to_vec()
        };
        let tris = split_overlapping_charts(tris);
        let tris = split_sparse_charts(tris);
        let tris = &tris[..];
        let nc = tris.iter().map(|t| t.chart as usize + 1).max().unwrap_or(0);
        // each chart turned to its tightest rectangle (a diagonal strip packs flat); the
        // samples keep the chart's own UVs, only the layout turns
        let turn = chart_turns(tris, nc);
        let lay: Vec<[[f32; 2]; 3]> = tris
            .iter()
            .map(|t| t.uv.map(|u| rot(turn[t.chart as usize], u)))
            .collect();
        let mut bb = vec![
            [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ];
            nc
        ];
        for (t, l) in tris.iter().zip(&lay) {
            let b = &mut bb[t.chart as usize];
            for uv in l {
                *b = [
                    b[0].min(uv[0]),
                    b[1].min(uv[1]),
                    b[2].max(uv[0]),
                    b[3].max(uv[1]),
                ];
            }
        }
        let used: Vec<bool> = bb.iter().map(|b| b[0].is_finite()).collect();
        let area: f32 = bb
            .iter()
            .filter(|b| b[0].is_finite())
            .map(|b| (b[2] - b[0]).max(1e-6) * (b[3] - b[1]).max(1e-6))
            .sum();
        let sizes = |d: f32| -> Vec<(u32, u32)> {
            bb.iter()
                .zip(&used)
                .map(|(b, &u)| {
                    if !u {
                        return (0, 0);
                    }
                    let w = ((b[2] - b[0]) * d).ceil() as u32 + 1 + 2 * PAD;
                    let h = ((b[3] - b[1]) * d).ceil() as u32 + 1 + 2 * PAD;
                    (w, h)
                })
                .collect()
        };
        // largest density that fits: start from the area bound, shrink by 3 % steps
        let mut d = (res as f32 * res as f32 * 0.8 / area.max(1e-12)).sqrt();
        let origins = loop {
            if let Some(o) = pack(&sizes(d), res) {
                break o;
            }
            d *= 0.97;
            if d * bb.iter().filter(|b| b[0].is_finite()).count() as f32 <= 1e-6 {
                return Err(format!("{nc} charts do not fit a {res}px atlas"));
            }
        };
        let mut acc = vec![([0.0f64; 3], 0.0f64); segs.len()];
        for (t, &f) in tris.iter().zip(&facet) {
            let a = dot(
                cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])),
                face_normal(t),
            )
            .abs() as f64
                + 1e-12;
            let e = &mut acc[f as usize];
            for k in 0..3 {
                e.0[k] += a * (t.p[0][k] + t.p[1][k] + t.p[2][k]) as f64 / 3.0;
            }
            e.1 += a;
        }
        let centre: Vec<[f32; 3]> = acc
            .iter()
            .map(|(s, a)| [0, 1, 2].map(|k| (s[k] / a) as f32))
            .collect();
        let fseed = hash_u32(seed ^ 0x51ED_F1D5);
        let iseed = hash_u32(seed ^ 0x1D5E_ED77);
        let px_of = |ti: usize, k: usize| -> [f32; 2] {
            let c = tris[ti].chart as usize;
            let (b, o, u) = (bb[c], origins[c], lay[ti][k]);
            [
                o.0 as f32 + PAD as f32 + (u[0] - b[0]) * d,
                o.1 as f32 + PAD as f32 + (u[1] - b[1]) * d,
            ]
        };
        let mut texel = vec![u32::MAX; (res * res) as usize];
        let mut out = Vec::with_capacity(tris.len());
        let mut corner_uv = Vec::with_capacity(tris.len());
        let mut overlap = 0usize;
        for (ti, t) in tris.iter().enumerate() {
            let q = [px_of(ti, 0), px_of(ti, 1), px_of(ti, 2)];
            corner_uv.push(q.map(|p| [p[0] / res as f32, p[1] / res as f32]));
            // barycentric: solve [q1-q0, q2-q0] (b1, b2) = x - q0
            let (e1, e2) = (
                [q[1][0] - q[0][0], q[1][1] - q[0][1]],
                [q[2][0] - q[0][0], q[2][1] - q[0][1]],
            );
            let det = e1[0] * e2[1] - e2[0] * e1[1];
            let inv = if det.abs() < 1e-12 {
                [[0.0; 3]; 2]
            } else {
                let (a, b, c, dd) = (e2[1] / det, -e2[0] / det, -e1[1] / det, e1[0] / det);
                [
                    [a, b, -(a * q[0][0] + b * q[0][1])],
                    [c, dd, -(c * q[0][0] + dd * q[0][1])],
                ]
            };
            out.push(Tri {
                inv,
                p: t.p,
                n: t.n,
                uv: t.uv.map(|u| [u[0] / tile, u[1] / tile]),
                fid: u01(hash_u32(facet[ti] ^ fseed)),
                iid: u01(hash_u32(t.inst ^ iseed)),
                facet: facet[ti],
                bend: bends[ti],
                ao: aos[ti],
            });
            if det.abs() < 1e-12 {
                continue;
            }
            let x0 = q
                .iter()
                .map(|p| p[0])
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.0) as u32;
            let x1 = q
                .iter()
                .map(|p| p[0])
                .fold(0.0, f32::max)
                .ceil()
                .min(res as f32) as u32;
            let y0 = q
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.0) as u32;
            let y1 = q
                .iter()
                .map(|p| p[1])
                .fold(0.0, f32::max)
                .ceil()
                .min(res as f32) as u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                    let b1 = inv[0][0] * fx + inv[0][1] * fy + inv[0][2];
                    let b2 = inv[1][0] * fx + inv[1][1] * fy + inv[1][2];
                    if b1 < -1e-4 || b2 < -1e-4 || b1 + b2 > 1.0 + 1e-4 {
                        continue;
                    }
                    let cell = &mut texel[(y * res + x) as usize];
                    if *cell != u32::MAX && *cell != ti as u32 {
                        // a shared edge claims its texel twice: only another chart is an overlap
                        if tris[*cell as usize].chart != t.chart {
                            overlap += 1;
                        }
                        continue;
                    }
                    *cell = ti as u32;
                }
            }
        }
        // margin: each empty texel of a chart's rectangle takes its nearest triangle (rings),
        // until the rectangle is full: a gap left inside it (a notch between two arms of the
        // chart) would keep the clear colour, which filtering and mipmaps then bleed into the
        // texels around it, in steps that follow the triangles
        for (c, &(ox, oy)) in origins.iter().enumerate() {
            if !used[c] {
                continue;
            }
            let (w, h) = sizes(d)[c];
            for _ in 0..w.max(h).max(PAD + 1) {
                let mut fill = vec![];
                for y in oy..(oy + h).min(res) {
                    for x in ox..(ox + w).min(res) {
                        if texel[(y * res + x) as usize] != u32::MAX {
                            continue;
                        }
                        let nb = [
                            (-1i32, 0i32),
                            (1, 0),
                            (0, -1),
                            (0, 1),
                            (-1, -1),
                            (1, 1),
                            (-1, 1),
                            (1, -1),
                        ]
                        .iter()
                        .filter_map(|&(dx, dy)| {
                            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                            (nx >= ox as i32
                                && ny >= oy as i32
                                && nx < (ox + w).min(res) as i32
                                && ny < (oy + h).min(res) as i32)
                                .then(|| texel[(ny as u32 * res + nx as u32) as usize])
                        })
                        .find(|&t| t != u32::MAX && tris[t as usize].chart == c as u32);
                        if let Some(t) = nb {
                            fill.push(((y * res + x) as usize, t));
                        }
                    }
                }
                if fill.is_empty() {
                    break;
                }
                for (i, t) in fill {
                    texel[i] = t;
                }
            }
        }
        let (frames, frame_of) = instance_frames(tris);
        Ok(Surface {
            frames,
            frame_of,
            res,
            density: d,
            px_per_uv: d * tile,
            texel,
            tris: out,
            segs,
            centre,
            corner_uv,
            overlap,
            charts: nc,
        })
    }

    /// Sample at atlas pixel coordinates (x, y): user uv and mesh values, None off the charts.
    pub fn at(&self, x: f32, y: f32) -> Option<([f32; 2], [f32; MESH_W])> {
        let (ix, iy) = (x.floor() as i64, y.floor() as i64);
        if ix < 0 || iy < 0 || ix >= self.res as i64 || iy >= self.res as i64 {
            return None;
        }
        let ti = self.texel[(iy as u32 * self.res + ix as u32) as usize];
        if ti == u32::MAX {
            return None;
        }
        let t = &self.tris[ti as usize];
        let b1 = t.inv[0][0] * x + t.inv[0][1] * y + t.inv[0][2];
        let b2 = t.inv[1][0] * x + t.inv[1][1] * y + t.inv[1][2];
        // texels of the margin (and the rare hole between sliver triangles) borrow a nearby
        // triangle: clamp to it instead of extrapolating, which on a sliver throws the mesh
        // values (wpos...) far off and shows as a stray dash
        let w = [1.0 - b1 - b2, b1, b2].map(|v| v.max(0.0));
        let sw = (w[0] + w[1] + w[2]).max(1e-12);
        let w = w.map(|v| v / sw);
        let mix3 = |v: &[[f32; 3]; 3]| -> [f32; 3] {
            [0, 1, 2].map(|k| w[0] * v[0][k] + w[1] * v[1][k] + w[2] * v[2][k])
        };
        let p = mix3(&t.p);
        let n = norm(mix3(&t.n));
        let uv = [0, 1].map(|k| w[0] * t.uv[0][k] + w[1] * t.uv[1][k] + w[2] * t.uv[2][k]);
        let (mut edge, mut bend) = (NO_EDGE, 0.0);
        for s in &self.segs[t.facet as usize] {
            let ab = sub(s.b, s.a);
            let h = (dot(sub(p, s.a), ab) / dot(ab, ab).max(1e-20)).clamp(0.0, 1.0);
            let q = sub(
                p,
                [s.a[0] + ab[0] * h, s.a[1] + ab[1] * h, s.a[2] + ab[2] * h],
            );
            let dd = dot(q, q).sqrt();
            if dd < edge {
                edge = dd;
                bend = s.bend;
            }
        }
        let c = self.centre[t.facet as usize];
        let (fo, fe) = self.frames[self.frame_of[ti as usize] as usize];
        let po = sub(p, fo);
        let op = fe.map(|e| dot(po, e));
        let on = fe.map(|e| dot(n, e));
        let round = w[0] * t.bend[0] + w[1] * t.bend[1] + w[2] * t.bend[2];
        Some((
            uv,
            [
                p[0],
                p[1],
                p[2],
                n[0],
                n[1],
                n[2],
                t.fid,
                t.iid,
                edge,
                bend,
                c[0],
                c[1],
                c[2],
                round,
                w[0] * t.ao[0] + w[1] * t.ao[1] + w[2] * t.ao[2],
                op[0],
                op[1],
                op[2],
                on[0],
                on[1],
                on[2],
            ],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit square at z = 0 (two triangles, one facet) folded up along x = 1 into a vertical
    /// square (a second facet): a convex... concave right angle.
    fn fold() -> Vec<SurfTri> {
        let up = [0.0, 0.0, 1.0];
        let side = [-1.0, 0.0, 0.0];
        let t = |p: [[f32; 3]; 3], n: [f32; 3], uv: [[f32; 2]; 3], chart| SurfTri {
            p,
            n: [n; 3],
            uv,
            inst: 0,
            chart,
        };
        vec![
            t(
                [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]],
                up,
                [[0., 0.], [1., 0.], [1., 1.]],
                0,
            ),
            t(
                [[0., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                up,
                [[0., 0.], [1., 1.], [0., 1.]],
                0,
            ),
            t(
                [[1., 0., 0.], [1., 0., 1.], [1., 1., 1.]],
                side,
                [[0., 0.], [1., 0.], [1., 1.]],
                1,
            ),
            t(
                [[1., 0., 0.], [1., 1., 1.], [1., 1., 0.]],
                side,
                [[0., 0.], [1., 1.], [0., 1.]],
                1,
            ),
        ]
    }

    #[test]
    fn a_chart_folded_onto_itself_is_split() {
        // the wall's UVs repeat the floor's in the same chart (a projection rolled back):
        // the wall moves to a chart of its own, the floor keeps its own texels
        let mut tris = fold();
        for t in &mut tris {
            t.chart = 0;
        }
        let out = split_overlapping_charts(tris);
        assert_eq!(out[0].chart, out[1].chart);
        assert_eq!(out[2].chart, out[3].chart);
        assert_ne!(out[0].chart, out[2].chart);
        // an untouched layout keeps its charts
        let same = split_overlapping_charts(fold());
        assert!(same.iter().zip(fold()).all(|(a, b)| a.chart == b.chart));
    }

    #[test]
    fn surface_samples_position_facet_and_edges() {
        let s = Surface::build(&fold(), 64, 0.5, 1).unwrap();
        assert_eq!(s.overlap, 0);
        // every corner lands inside the atlas, each triangle on its own facet's rectangle
        assert!(s
            .corner_uv
            .iter()
            .flatten()
            .all(|u| (0.0..=1.0).contains(&u[0]) && (0.0..=1.0).contains(&u[1])));
        // sample the floor near (0.25, 0.5): position, normal, distance to the fold at x = 1
        let q = s.corner_uv[0];
        let at = |w: [f32; 3]| {
            let x = (w[0] * q[0][0] + w[1] * q[1][0] + w[2] * q[2][0]) * 64.0;
            let y = (w[0] * q[0][1] + w[1] * q[1][1] + w[2] * q[2][1]) * 64.0;
            s.at(x, y).unwrap()
        };
        let (uv, m) = at([0.5, 0.25, 0.25]); // p = (0.5, 0.25, 0)
        assert!((m[0] - 0.5).abs() < 1e-3 && (m[1] - 0.25).abs() < 1e-3 && m[2].abs() < 1e-6);
        assert!((uv[0] - 1.0).abs() < 1e-3, "uv = metric / tile: {uv:?}");
        assert_eq!([m[3], m[4], m[5]], [0.0, 0.0, 1.0]);
        // nearest sharp edge: the open border y = 0 at 0.25 (bend 1), before the fold at 0.5
        assert!((m[8] - 0.25).abs() < 1e-3, "edge {}", m[8]);
        // the fold is concave: the wall rises above the floor
        let (_, m) = at([0.1, 0.8, 0.1]); // p = (0.9, 0.1 ...): near x = 1
        let seg_fold = (1.0 - m[0]).abs();
        if (m[8] - seg_fold).abs() < 1e-3 && seg_fold < m[1] {
            assert!(m[9] < -0.9, "concave fold: {}", m[9]);
        }
        // both floor triangles share a facet: same fid and centre (0.5, 0.5, 0)
        let (_, a) = at([0.5, 0.25, 0.25]);
        let q1 = s.corner_uv[1];
        let (_, b) = s
            .at(
                (q1[0][0] + q1[1][0] + q1[2][0]) / 3.0 * 64.0,
                (q1[0][1] + q1[1][1] + q1[2][1]) / 3.0 * 64.0,
            )
            .unwrap();
        assert_eq!(a[6], b[6]);
        assert!((a[10] - 0.5).abs() < 1e-4 && (a[11] - 0.5).abs() < 1e-4 && a[12].abs() < 1e-6);
    }

    /// A smooth-shaded curve keeps its UV chart whole; flat shading splits it per facet.
    #[test]
    fn smooth_charts_stay_whole() {
        let strip = |smooth: bool| -> Vec<SurfTri> {
            let (k, r) = (64, 1.0f32);
            let at = |i: usize| {
                let a = std::f32::consts::PI * i as f32 / k as f32;
                ([r * a.cos(), r * a.sin()], a * r)
            };
            let mut out = vec![];
            for i in 0..k {
                let ((c0, s0), (c1, s1)) = (at(i), at(i + 1));
                let fa = std::f32::consts::PI * (i as f32 + 0.5) / k as f32;
                let (n0, n1, nf) = (
                    [c0[0], c0[1], 0.0],
                    [c1[0], c1[1], 0.0],
                    [fa.cos(), fa.sin(), 0.0],
                );
                let (n0, n1) = if smooth { (n0, n1) } else { (nf, nf) };
                let (p00, p10) = ([c0[0], c0[1], 0.0], [c1[0], c1[1], 0.0]);
                let (p01, p11) = ([c0[0], c0[1], 1.0], [c1[0], c1[1], 1.0]);
                out.push(SurfTri {
                    p: [p00, p10, p11],
                    n: [n0, n1, n1],
                    uv: [[s0, 0.0], [s1, 0.0], [s1, 1.0]],
                    inst: 0,
                    chart: 0,
                });
                out.push(SurfTri {
                    p: [p00, p11, p01],
                    n: [n0, n1, n0],
                    uv: [[s0, 0.0], [s1, 1.0], [s0, 1.0]],
                    inst: 0,
                    chart: 0,
                });
            }
            out
        };
        let smooth = Surface::build(&strip(true), 256, 1.0, 1).unwrap();
        let flat = Surface::build(&strip(false), 256, 1.0, 1).unwrap();
        assert_eq!(smooth.overlap + flat.overlap, 0);
        // one chart: about 0.8 of the atlas for a pi x 1 m strip
        assert!(
            smooth.density > 1.3 * flat.density,
            "{} {}",
            smooth.density,
            flat.density
        );
    }

    /// Diagonal strips (bevels unfolded at an angle) turn flat and pack in rows.
    #[test]
    fn diagonal_strips_pack_flat() {
        let mut tris = vec![];
        for c in 0..8u32 {
            let z = c as f32;
            // a 3 x 0.1 m strip running at 45 degrees in UV, flat in 3D
            let (d, w) = ([2.12f32, 2.12], [-0.0707f32, 0.0707]);
            let uv = [[0.0, 0.0], d, [d[0] + w[0], d[1] + w[1]], w];
            let p = [[0.0, 0.0, z], [3.0, 0.0, z], [3.0, 0.1, z], [0.0, 0.1, z]];
            for k in [[0, 1, 2], [0, 2, 3]] {
                tris.push(SurfTri {
                    p: k.map(|i| p[i]),
                    n: [[0.0, 0.0, 1.0]; 3],
                    uv: k.map(|i| uv[i]),
                    inst: 0,
                    chart: c,
                });
            }
        }
        let s = Surface::build(&tris, 256, 1.0, 1).unwrap();
        assert_eq!(s.overlap, 0);
        // upright, their 2.1 m boxes would hold the density under 40 px/m
        assert!(s.density > 60.0, "{}", s.density);
    }
}

#[cfg(test)]
mod bend_tests {
    use super::*;

    /// Triangles of a sphere of radius `r` with `seg` segments around.
    fn sphere(r: f32, seg: usize) -> Vec<SurfTri> {
        let m = sculta_core::primitives::make_sphere(r as f64, seg, seg / 2, 1);
        let mut out = vec![];
        for fi in 0..m.faces.len() {
            for [a, b, c] in m.triangulate_face(fi) {
                let p = [a, b, c].map(|v| {
                    let q = m.verts[v];
                    [q.x as f32, q.y as f32, q.z as f32]
                });
                let n = p.map(norm);
                out.push(SurfTri {
                    p,
                    n,
                    uv: [[0.0; 2]; 3],
                    inst: 0,
                    chart: 0,
                });
            }
        }
        out
    }

    #[test]
    fn bend_is_uniform_on_a_cylinder_and_zero_on_its_caps() {
        for seg in [16, 48] {
            let m = sculta_core::primitives::make_cylinder(0.15, 0.3, seg, 1);
            let mut tris = vec![];
            for fi in 0..m.faces.len() {
                for [a, b, c] in m.triangulate_face(fi) {
                    let p = [a, b, c].map(|v| {
                        let q = m.verts[v];
                        [q.x as f32, q.y as f32, q.z as f32]
                    });
                    let cap = p.iter().all(|q| (q[2] - p[0][2]).abs() < 1e-6);
                    let n = if cap {
                        [[0.0, 0.0, p[0][2].signum()]; 3]
                    } else {
                        p.map(|q| norm([q[0], q[1], 0.0]))
                    };
                    tris.push(SurfTri {
                        p,
                        n,
                        uv: [[0.0; 2]; 3],
                        inst: 0,
                        chart: 0,
                    });
                }
            }
            for (t, b) in tris.iter().zip(tri_bend(&tris)) {
                let cap = t.n[0][2].abs() > 0.5;
                let want = if cap { 0.0 } else { 1.0 / 0.15 };
                assert!(
                    (b - want).abs() < 0.1 * (1.0 / 0.15),
                    "seg {seg} cap {cap}: {b}"
                );
            }
        }
    }

    #[test]
    fn bend_reads_the_radius_whatever_the_tessellation() {
        for seg in [16, 48] {
            for r in [0.5f32, 0.05] {
                let all = tri_bend(&sphere(r, seg));
                let mean = all.iter().sum::<f32>() / all.len() as f32;
                assert!((mean * r - 1.0).abs() < 0.2, "seg {seg} r {r}: {mean}");
            }
        }
    }
}

#[cfg(test)]
mod frame_tests {
    use super::*;

    /// A part and a copy turned 90° about z and moved: the same point of each has the same
    /// `opos` and `onrm` (the pattern follows the part).
    #[test]
    fn instance_frames_follow_a_moved_turned_copy() {
        let v = [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.1],
        ];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let turn = |p: [f32; 3]| [1.0 - p[1], 0.5 + p[0], 0.3 + p[2]];
        let tri = |inst: u32, f: [usize; 3], m: &dyn Fn([f32; 3]) -> [f32; 3]| SurfTri {
            p: f.map(|i| m(v[i])),
            n: [[0.0, 0.0, 1.0]; 3],
            uv: [[0.0; 2]; 3],
            inst,
            chart: 0,
        };
        let mut tris: Vec<SurfTri> = faces.iter().map(|&f| tri(0, f, &|p| p)).collect();
        tris.extend(faces.iter().map(|&f| tri(1, f, &turn)));
        let (frames, of) = instance_frames(&tris);
        assert_eq!(frames.len(), 2);
        let local = |inst: usize, p: [f32; 3]| {
            let (o, e) = frames[of[inst * 4] as usize];
            e.map(|a| dot(sub(p, o), a))
        };
        for p in v {
            let (a, b) = (local(0, p), local(1, turn(p)));
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-4, "{p:?}: {a:?} vs {b:?}");
            }
        }
        // the axes are orthonormal, the longest first
        let e = frames[0].1;
        for a in e {
            assert!((dot(a, a) - 1.0).abs() < 1e-4);
        }
        assert!(dot(e[0], e[1]).abs() < 1e-4);
        assert!(e[0][0].abs() > 0.9, "{e:?}");
    }

    /// Copies (moved, turned) share the first one's triangles; another shape keeps its own.
    #[test]
    fn copies_share_their_charts() {
        let v = [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.1],
        ];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let tri = |inst: u32, f: [usize; 3], m: &dyn Fn([f32; 3]) -> [f32; 3]| SurfTri {
            p: f.map(|i| m(v[i])),
            n: [[0.0, 0.0, 1.0]; 3],
            uv: [[0.0; 2]; 3],
            inst,
            chart: inst,
        };
        let mut tris: Vec<SurfTri> = faces.iter().map(|&f| tri(0, f, &|p| p)).collect();
        tris.extend(
            faces
                .iter()
                .map(|&f| tri(1, f, &|p| [1.0 - p[1], 0.5 + p[0], p[2]])),
        );
        tris.extend(
            faces
                .iter()
                .map(|&f| tri(2, f, &|p| [p[0] * 2.0, p[1], p[2] + 3.0])),
        );
        let (laid, map) = share_copies(&tris);
        assert_eq!(
            laid.len(),
            8,
            "the turned copy shares, the stretched one does not"
        );
        assert_eq!(&map[4..8], &[0, 1, 2, 3]);
        assert_eq!(&map[8..12], &[4, 5, 6, 7]);
        // charts numbered again without gaps
        assert_eq!(laid.iter().map(|t| t.chart).max(), Some(1));
    }
}
