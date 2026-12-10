//! Ambient occlusion baked from the mesh: the share of the hemisphere above each vertex that
//! no triangle hides within a reach. Read as the mesh input `ao` (1 open, 0 enclosed): dirt in
//! hollows and crevices, dye pooled where parts meet.

use std::collections::HashMap;

type V = [f32; 3];

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> V {
    let l = dot(a, a).sqrt();
    if l < 1e-20 {
        [0.0, 0.0, 1.0]
    } else {
        [a[0] / l, a[1] / l, a[2] / l]
    }
}

/// A bounding volume hierarchy over triangles (median split on the longest axis).
struct Bvh {
    /// (min, max, first, count or child): a leaf when count > 0, else children at first, first+1
    nodes: Vec<(V, V, u32, u32)>,
    tris: Vec<[V; 3]>,
}

impl Bvh {
    fn new(tris: Vec<[V; 3]>) -> Bvh {
        let mut idx: Vec<u32> = (0..tris.len() as u32).collect();
        let cen: Vec<V> = tris
            .iter()
            .map(|t| [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0))
            .collect();
        let mut nodes = vec![([0.0; 3], [0.0; 3], 0, 0)];
        let mut stack = vec![(0usize, 0usize, idx.len())];
        while let Some((ni, a, b)) = stack.pop() {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for &i in &idx[a..b] {
                for p in &tris[i as usize] {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            if b - a <= 4 {
                nodes[ni] = (lo, hi, a as u32, (b - a) as u32);
                continue;
            }
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let ax = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let m = (a + b) / 2;
            idx[a..b].select_nth_unstable_by(m - a, |&x, &y| {
                cen[x as usize][ax].total_cmp(&cen[y as usize][ax])
            });
            let c = nodes.len();
            nodes.push(([0.0; 3], [0.0; 3], 0, 0));
            nodes.push(([0.0; 3], [0.0; 3], 0, 0));
            nodes[ni] = (lo, hi, c as u32, 0);
            stack.push((c, a, m));
            stack.push((c + 1, m, b));
        }
        let tris = idx.iter().map(|&i| tris[i as usize]).collect();
        Bvh { nodes, tris }
    }

    /// Whether the ray o + t d (0 < t < reach) meets a triangle.
    fn hits(&self, o: V, d: V, reach: f32) -> bool {
        let inv = d.map(|x| if x.abs() < 1e-12 { 1e12 } else { 1.0 / x });
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let (lo, hi, first, count) = self.nodes[ni as usize];
            let (mut t0, mut t1) = (0.0f32, reach);
            for k in 0..3 {
                let (a, b) = ((lo[k] - o[k]) * inv[k], (hi[k] - o[k]) * inv[k]);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
            if t0 > t1 {
                continue;
            }
            if count == 0 {
                stack.push(first);
                stack.push(first + 1);
                continue;
            }
            for t in &self.tris[first as usize..(first + count) as usize] {
                // Möller–Trumbore
                let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
                let pv = cross(d, e2);
                let det = dot(e1, pv);
                if det.abs() < 1e-14 {
                    continue;
                }
                let s = sub(o, t[0]);
                let u = dot(s, pv) / det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = cross(s, e1);
                let v = dot(d, q) / det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let h = dot(e2, q) / det;
                if h > 0.0 && h < reach {
                    return true;
                }
            }
        }
        false
    }
}

/// Fixed low-discrepancy cosine-weighted directions about +z (Fibonacci spiral).
fn hemisphere(n: usize) -> Vec<V> {
    let ga = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    (0..n)
        .map(|i| {
            let r = ((i as f32 + 0.5) / n as f32).sqrt();
            let a = i as f32 * ga;
            [r * a.cos(), r * a.sin(), (1.0 - r * r).max(0.0).sqrt()]
        })
        .collect()
}

/// Occlusion at each corner of `tris` (positions, shading normals): 1 open, 0 enclosed, from
/// `rays` rays per welded vertex within `reach` metres.
pub fn corner_ao(tris: &[([V; 3], [V; 3])], reach: f32, rays: usize) -> Vec<[f32; 3]> {
    let q = |v: f32| (v as f64 * 1e5).round() as i64;
    let key = |p: V| [q(p[0]), q(p[1]), q(p[2])];
    let mut ids: HashMap<[i64; 3], usize> = HashMap::new();
    let mut verts: Vec<(V, V)> = vec![];
    for (p, n) in tris {
        for c in 0..3 {
            let i = *ids.entry(key(p[c])).or_insert_with(|| {
                verts.push((p[c], [0.0; 3]));
                verts.len() - 1
            });
            for (a, b) in verts[i].1.iter_mut().zip(n[c]) {
                *a += b;
            }
        }
    }
    let bvh = Bvh::new(tris.iter().map(|t| t.0).collect());
    let dirs = hemisphere(rays.max(1));
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for (p, _) in &verts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let eps = (dot(sub(hi, lo), sub(hi, lo)).sqrt() * 1e-5).max(1e-6);
    let ao: Vec<f32> = verts
        .iter()
        .map(|&(p, n)| {
            let n = norm(n);
            let t = norm(if n[0].abs() < 0.9 {
                cross(n, [1.0, 0.0, 0.0])
            } else {
                cross(n, [0.0, 1.0, 0.0])
            });
            let b = cross(n, t);
            let o = [0, 1, 2].map(|k| p[k] + n[k] * eps * 4.0);
            let open = dirs
                .iter()
                .filter(|d| {
                    let w = [0, 1, 2].map(|k| t[k] * d[0] + b[k] * d[1] + n[k] * d[2]);
                    !bvh.hits(o, w, reach)
                })
                .count();
            open as f32 / dirs.len() as f32
        })
        .collect();
    tris.iter()
        .map(|(p, _)| p.map(|c| ao[ids[&key(c)]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(a: V, b: V, c: V, d: V, n: V) -> Vec<([V; 3], [V; 3])> {
        vec![([a, b, c], [n; 3]), ([a, c, d], [n; 3])]
    }

    #[test]
    fn a_corner_is_darker_than_an_open_floor() {
        // a 1 m floor with a wall rising along x = 0
        let mut t = quad(
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
        );
        t.extend(quad(
            [0., 0., 0.],
            [0., 1., 0.],
            [0., 1., 1.],
            [0., 0., 1.],
            [1., 0., 0.],
        ));
        let ao = corner_ao(&t, 0.5, 64);
        // floor corner at (1, 0, 0) is far from the wall: open
        assert!(ao[0][1] > 0.95, "{:?}", ao[0]);
        // the floor-wall corner at (0, 0, 0): its normal averages floor and wall, still
        // partly hidden
        assert!(ao[0][0] < 0.9, "{:?}", ao[0]);
    }
}
