//! Skeletal rigs: glTF node hierarchy, skins and animation clips, with CPU pose evaluation by
//! linear-blend skinning.
//!
//! A skinned [`PolyMesh`] carries a [`Skin`]: per-vertex joint indices and weights plus a shared
//! [`Rig`]. The joint matrix for joint `j` at a pose is
//! `skin.root * global(node_j) * inverse_bind_j * skin.bind_fix`, where `global` is the node's
//! transform in the source file's space. `root` maps that space into sculta's world and `bind_fix`
//! maps sculta's stored vertices back into the bind space, so rigid edits of the mesh (move, scale,
//! rotate, the Y-up to Z-up conversion) only update these two matrices.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use serde_json::Value;
use std::sync::Arc;

/// Row-major affine matrix acting on column vectors.
pub type Mat4 = [[f64; 4]; 4];

pub const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

pub fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut r = [[0.0; 4]; 4];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

pub fn mat_point(m: &Mat4, p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

/// Inverse of an affine matrix (`None` when singular).
pub fn mat_inverse(m: &Mat4) -> Option<Mat4> {
    let a = |r: usize, c: usize| m[r][c];
    let c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
    let c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
    let c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
    let det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
    if det.abs() < 1e-300 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let r = [
        [c00 * inv, (a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2)) * inv, (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)) * inv],
        [c01 * inv, (a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0)) * inv, (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)) * inv],
        [c02 * inv, (a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)) * inv, (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)) * inv],
    ];
    let t = [a(0, 3), a(1, 3), a(2, 3)];
    let mut out = IDENTITY;
    for i in 0..3 {
        out[i][..3].copy_from_slice(&r[i]);
        out[i][3] = -(r[i][0] * t[0] + r[i][1] * t[1] + r[i][2] * t[2]);
    }
    Some(out)
}

/// The affine matrix of a point map (sampled on the origin and the unit axes).
pub fn affine_of(f: impl Fn(Vec3) -> Vec3) -> Mat4 {
    let o = f(Vec3::ZERO);
    let cols = [f(Vec3::new(1.0, 0.0, 0.0)) - o, f(Vec3::new(0.0, 1.0, 0.0)) - o, f(Vec3::new(0.0, 0.0, 1.0)) - o];
    let mut m = IDENTITY;
    for (c, v) in cols.iter().enumerate() {
        m[0][c] = v.x;
        m[1][c] = v.y;
        m[2][c] = v.z;
    }
    m[0][3] = o.x;
    m[1][3] = o.y;
    m[2][3] = o.z;
    m
}

/// glTF is Y-up; sculta is Z-up: (x, y, z) -> (x, -z, y).
pub const YUP_TO_ZUP: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
/// sculta Z-up to glTF Y-up: (x, y, z) -> (x, z, -y).
pub const ZUP_TO_YUP: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// Column-major glTF matrix to [`Mat4`].
pub fn mat_from_gltf(c: &[f64]) -> Mat4 {
    let mut m = IDENTITY;
    for col in 0..4 {
        for row in 0..4 {
            m[row][col] = c[col * 4 + row];
        }
    }
    m
}

/// [`Mat4`] to column-major glTF order.
pub fn mat_to_gltf(m: &Mat4) -> [f64; 16] {
    let mut c = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            c[col * 4 + row] = m[row][col];
        }
    }
    c
}

fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-12 && l.is_finite() { [q[0] / l, q[1] / l, q[2] / l, q[3] / l] } else { [0.0, 0.0, 0.0, 1.0] }
}

/// Translation * rotation (x, y, z, w) * scale.
pub fn trs(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> Mat4 {
    let [x, y, z, w] = quat_normalize(q);
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let mut m = IDENTITY;
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j] * s[j];
        }
        m[i][3] = t[i];
    }
    m
}

/// Split an affine matrix (no shear) into translation, rotation and scale.
fn decompose(m: &Mat4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let t = [m[0][3], m[1][3], m[2][3]];
    let col = |c: usize| Vec3::new(m[0][c], m[1][c], m[2][c]);
    let mut s = [col(0).len(), col(1).len(), col(2).len()];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det < 0.0 {
        s[0] = -s[0];
    }
    let r = |i: usize, j: usize| if s[j].abs() > 1e-12 { m[i][j] / s[j] } else if i == j { 1.0 } else { 0.0 };
    let tr = r(0, 0) + r(1, 1) + r(2, 2);
    let q = if tr > 0.0 {
        let k = 0.5 / (tr + 1.0).sqrt();
        [(r(2, 1) - r(1, 2)) * k, (r(0, 2) - r(2, 0)) * k, (r(1, 0) - r(0, 1)) * k, 0.25 / k]
    } else if r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2) {
        let k = 2.0 * (1.0 + r(0, 0) - r(1, 1) - r(2, 2)).sqrt();
        [0.25 * k, (r(0, 1) + r(1, 0)) / k, (r(0, 2) + r(2, 0)) / k, (r(2, 1) - r(1, 2)) / k]
    } else if r(1, 1) > r(2, 2) {
        let k = 2.0 * (1.0 + r(1, 1) - r(0, 0) - r(2, 2)).sqrt();
        [(r(0, 1) + r(1, 0)) / k, 0.25 * k, (r(1, 2) + r(2, 1)) / k, (r(0, 2) - r(2, 0)) / k]
    } else {
        let k = 2.0 * (1.0 + r(2, 2) - r(0, 0) - r(1, 1)).sqrt();
        [(r(0, 2) + r(2, 0)) / k, (r(1, 2) + r(2, 1)) / k, 0.25 * k, (r(1, 0) - r(0, 1)) / k]
    };
    (t, quat_normalize(q), s)
}

/// Deepest node hierarchy accepted; deeper chains are detached (hostile-input guard).
pub const MAX_RIG_DEPTH: usize = 256;

#[derive(Debug, Clone)]
pub struct RigNode {
    pub name: String,
    pub parent: Option<usize>,
    pub t: [f64; 3],
    pub r: [f64; 4],
    pub s: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Path {
    Translation,
    Rotation,
    Scale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interp {
    Linear,
    Step,
    CubicSpline,
}

/// One animated property of one node. `values` holds `comps` floats per key, or three such
/// groups per key (in-tangent, value, out-tangent) for cubic splines.
#[derive(Debug, Clone)]
pub struct Channel {
    pub node: usize,
    pub path: Path,
    pub interp: Interp,
    pub times: Vec<f32>,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Clip {
    pub name: String,
    /// First key time; clip time 0 maps here.
    pub start: f64,
    pub duration: f64,
    pub channels: Vec<Channel>,
}

#[derive(Debug, Clone, Default)]
pub struct Rig {
    pub nodes: Vec<RigNode>,
    /// Joint table: node index and inverse bind matrix (in the source file's space).
    pub joints: Vec<(usize, Mat4)>,
    pub clips: Vec<Clip>,
    /// Node indices with parents before children.
    order: Vec<usize>,
}

impl Channel {
    fn comps(&self) -> usize {
        if self.path == Path::Rotation { 4 } else { 3 }
    }

    /// Value at absolute time `t` (clamped to the first/last key).
    fn sample(&self, t: f64) -> [f64; 4] {
        let n = self.times.len();
        let c = self.comps();
        let stride = if self.interp == Interp::CubicSpline { 3 * c } else { c };
        let base = if self.interp == Interp::CubicSpline { c } else { 0 };
        let val = |k: usize, off: usize| -> [f64; 4] {
            let mut v = [0.0, 0.0, 0.0, 0.0];
            for (i, slot) in v.iter_mut().enumerate().take(c) {
                *slot = self.values[k * stride + off + i] as f64;
            }
            v
        };
        let t = t as f32;
        let k1 = self.times.partition_point(|&x| x <= t);
        if k1 == 0 {
            return val(0, base);
        }
        if k1 >= n {
            return val(n - 1, base);
        }
        let k0 = k1 - 1;
        let (t0, t1) = (self.times[k0] as f64, self.times[k1] as f64);
        let dt = (t1 - t0).max(1e-9);
        let u = ((t as f64 - t0) / dt).clamp(0.0, 1.0);
        let (a, b) = (val(k0, base), val(k1, base));
        let out = match self.interp {
            Interp::Step => a,
            Interp::Linear if self.path == Path::Rotation => slerp(a, b, u),
            Interp::Linear => [0, 1, 2, 3].map(|i| a[i] + (b[i] - a[i]) * u),
            Interp::CubicSpline => {
                let (bo, ai) = (val(k0, 2 * c), val(k1, 0)); // out-tangent of k0, in-tangent of k1
                let (u2, u3) = (u * u, u * u * u);
                [0, 1, 2, 3].map(|i| {
                    (2.0 * u3 - 3.0 * u2 + 1.0) * a[i] + (u3 - 2.0 * u2 + u) * dt * bo[i] + (-2.0 * u3 + 3.0 * u2) * b[i] + (u3 - u2) * dt * ai[i]
                })
            }
        };
        if self.path == Path::Rotation { quat_normalize(out) } else { out }
    }
}

fn slerp(a: [f64; 4], b: [f64; 4], u: f64) -> [f64; 4] {
    let mut d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let b = if d < 0.0 {
        d = -d;
        b.map(|x| -x)
    } else {
        b
    };
    if d > 0.9995 {
        return quat_normalize([0, 1, 2, 3].map(|i| a[i] + (b[i] - a[i]) * u));
    }
    let th = d.clamp(-1.0, 1.0).acos();
    let s = th.sin();
    let (wa, wb) = (((1.0 - u) * th).sin() / s, (u * th).sin() / s);
    quat_normalize([0, 1, 2, 3].map(|i| a[i] * wa + b[i] * wb))
}

impl Rig {
    /// Joint-table entries bound to the node called `name`: the exact name, else the one node whose
    /// name matches ignoring case and any `prefix:` (so `RightForeArm` finds `mixamorig:RightForeArm`).
    pub fn joint_entries(&self, name: &str) -> Result<Vec<usize>, String> {
        let bare = |s: &str| s.rsplit(':').next().unwrap_or(s).to_lowercase();
        let jointed: Vec<usize> = {
            let mut v: Vec<usize> = self.joints.iter().map(|j| j.0).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let node = match jointed.iter().copied().find(|&n| self.nodes[n].name == name) {
            Some(n) => n,
            None => {
                let hits: Vec<usize> = jointed.iter().copied().filter(|&n| bare(&self.nodes[n].name) == bare(name)).collect();
                match hits[..] {
                    [n] => n,
                    [] => {
                        let mut names: Vec<&str> = jointed.iter().map(|&n| self.nodes[n].name.as_str()).collect();
                        names.truncate(40);
                        return Err(format!("no joint named '{name}' (joints: {})", names.join(", ")));
                    }
                    _ => return Err(format!("'{name}' matches several joints; give the full name")),
                }
            }
        };
        Ok((0..self.joints.len()).filter(|&j| self.joints[j].0 == node).collect())
    }

    /// Index of the clip named `name` (exact, then case-insensitive substring).
    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name).or_else(|| {
            let n = name.to_lowercase();
            self.clips.iter().position(|c| c.name.to_lowercase().contains(&n))
        })
    }

    /// Validate the hierarchy in linear time (break parent cycles, detach chains deeper than
    /// [`MAX_RIG_DEPTH`]) and order nodes parents-first for pose evaluation.
    pub(crate) fn finish(&mut self) {
        let n = self.nodes.len();
        for nd in &mut self.nodes {
            nd.parent = nd.parent.filter(|&p| p < n);
        }
        const TODO: usize = usize::MAX;
        const ON_PATH: usize = usize::MAX - 1;
        let mut depth = vec![TODO; n];
        let mut path: Vec<usize> = Vec::new();
        for start in 0..n {
            // Walk up until a node with a known depth, a root, or a node already on this path.
            let mut cur = start;
            while depth[cur] == TODO {
                depth[cur] = ON_PATH;
                path.push(cur);
                match self.nodes[cur].parent {
                    Some(p) if depth[p] == ON_PATH => {
                        self.nodes[cur].parent = None; // cycle: cut it here
                        break;
                    }
                    Some(p) => cur = p,
                    None => break,
                }
            }
            // Assign depths top-down along the path.
            while let Some(i) = path.pop() {
                let d = match self.nodes[i].parent {
                    Some(p) => depth[p] + 1,
                    None => 0,
                };
                if d > MAX_RIG_DEPTH {
                    self.nodes[i].parent = None;
                    depth[i] = 0;
                } else {
                    depth[i] = d;
                }
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| depth[i]);
        self.order = order;
    }

    /// Each node's global transform (source space) for a clip at clip time `t` (rest pose if `None`).
    pub fn globals(&self, clip: Option<&Clip>, t: f64) -> Vec<Mat4> {
        let mut local: Vec<([f64; 3], [f64; 4], [f64; 3])> = self.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        if let Some(c) = clip {
            for ch in &c.channels {
                let Some(l) = local.get_mut(ch.node) else { continue };
                let v = ch.sample(c.start + t);
                match ch.path {
                    Path::Translation => l.0 = [v[0], v[1], v[2]],
                    Path::Rotation => l.1 = v,
                    Path::Scale => l.2 = [v[0], v[1], v[2]],
                }
            }
        }
        let mut g = vec![IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let m = trs(local[i].0, local[i].1, local[i].2);
            g[i] = match self.nodes[i].parent {
                Some(p) => mat_mul(&g[p], &m),
                None => m,
            };
        }
        g
    }

    /// The node whose ground motion `in_place` cancels: one named "...hips", else the top joint.
    pub fn hips(&self) -> Option<usize> {
        self.nodes.iter().position(|n| n.name.to_lowercase().ends_with("hips")).or_else(|| {
            let is_joint = |i: usize| self.joints.iter().any(|j| j.0 == i);
            self.joints.iter().map(|j| j.0).find(|&n| self.nodes[n].parent.is_none_or(|p| !is_joint(p)))
        })
    }
}

/// Per-vertex skinning data attached to a [`PolyMesh`].
#[derive(Debug, Clone)]
pub struct Skin {
    pub rig: Arc<Rig>,
    pub root: Mat4,
    pub bind_fix: Mat4,
    /// Up to four joint-table indices per vertex; unused slots are joint 0 with weight 0.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

impl Skin {
    /// Keep skinning consistent after the mesh vertices were mapped by `m` (v' = m v).
    pub fn transform(&mut self, m: &Mat4) {
        if let Some(inv) = mat_inverse(m) {
            self.root = mat_mul(m, &self.root);
            self.bind_fix = mat_mul(&self.bind_fix, &inv);
        }
    }

    /// Joint matrices (sculta world) for a clip at clip time `t`.
    pub fn joint_matrices(&self, clip: Option<&Clip>, t: f64) -> Vec<Mat4> {
        let g = self.rig.globals(clip, t);
        self.rig
            .joints
            .iter()
            .map(|(node, ibm)| {
                let gn = g.get(*node).copied().unwrap_or(IDENTITY);
                mat_mul(&mat_mul(&self.root, &gn), &mat_mul(ibm, &self.bind_fix))
            })
            .collect()
    }

    /// World position of a node (sculta world) for a clip at clip time `t`.
    pub fn node_world(&self, node: usize, clip: Option<&Clip>, t: f64) -> Option<Vec3> {
        let g = self.rig.globals(clip, t);
        g.get(node).map(|m| mat_point(&mat_mul(&self.root, m), Vec3::ZERO))
    }
}

/// Bind the vertices inside the box `lo..hi` (the mesh's own, bind-pose coordinates) to joint
/// `name`: `amount` 1 binds them wholly to it, smaller values blend from their current weights.
/// Fixes skin artefacts such as a bag binding a forearm to the hip. Returns the vertices changed.
pub fn reweight(mesh: &mut PolyMesh, lo: Vec3, hi: Vec3, name: &str, amount: f32) -> Result<usize, String> {
    let n_verts = mesh.verts.len();
    let skin = mesh.skin.as_mut().ok_or("the part has no skin (load a rigged .glb)")?;
    if skin.joints.len() != n_verts {
        return Err("the skin does not match the mesh".into());
    }
    let entries = skin.rig.joint_entries(name)?;
    let t = amount.clamp(0.0, 1.0);
    let mut n = 0;
    for (vi, p) in mesh.verts.iter().enumerate() {
        if p.x < lo.x || p.y < lo.y || p.z < lo.z || p.x > hi.x || p.y > hi.y || p.z > hi.z {
            continue;
        }
        let cur = (skin.joints[vi], skin.weights[vi]);
        // With one joint entry per node (one skinned instance) this is that entry; otherwise prefer
        // the entry the vertex already uses, so it keeps its instance's bind matrix.
        let e = entries.iter().copied().find(|&e| (0..4).any(|k| cur.0[k] as usize == e && cur.1[k] > 0.0)).unwrap_or(entries[0]);
        let (j, w) = blend_influences(cur, ([e as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]), t);
        skin.joints[vi] = j;
        skin.weights[vi] = w;
        n += 1;
    }
    if n == 0 {
        return Err("the box contains no vertices".into());
    }
    Ok(n)
}

/// Merge two influence sets with weights `1 - t` and `t`, keep the strongest four, renormalise.
pub fn blend_influences(a: ([u16; 4], [f32; 4]), b: ([u16; 4], [f32; 4]), t: f32) -> ([u16; 4], [f32; 4]) {
    let mut acc: Vec<(u16, f32)> = Vec::with_capacity(8);
    for (set, k) in [(a, 1.0 - t), (b, t)] {
        for i in 0..4 {
            let w = set.1[i] * k;
            if w <= 0.0 {
                continue;
            }
            match acc.iter_mut().find(|e| e.0 == set.0[i]) {
                Some(e) => e.1 += w,
                None => acc.push((set.0[i], w)),
            }
        }
    }
    normalize_influences(acc)
}

/// Keep the strongest four influences and make the weights sum to one.
pub fn normalize_influences(mut acc: Vec<(u16, f32)>) -> ([u16; 4], [f32; 4]) {
    acc.retain(|e| e.1 > 0.0 && e.1.is_finite());
    acc.sort_by(|x, y| y.1.total_cmp(&x.1));
    acc.truncate(4);
    let sum: f32 = acc.iter().map(|e| e.1).sum();
    let (mut j, mut w) = ([0u16; 4], [0f32; 4]);
    if sum <= 0.0 {
        w[0] = 1.0;
        return (j, w);
    }
    for (i, e) in acc.iter().enumerate() {
        j[i] = e.0;
        w[i] = e.1 / sum;
    }
    (j, w)
}

/// A posed, static copy of `mesh` (no skin) for `clip` at clip time `t`. With `in_place`, the
/// hips' horizontal drift from clip time 0 is cancelled. Meshes without a valid skin are returned
/// unchanged (minus any stale skin).
pub fn posed(mesh: &PolyMesh, clip: Option<usize>, t: f64, in_place: bool) -> Result<PolyMesh, String> {
    let mut out = mesh.clone();
    out.skin = None;
    let Some(skin) = mesh.skin.as_ref().filter(|s| s.joints.len() == mesh.verts.len() && s.weights.len() == mesh.verts.len()) else {
        return Ok(out);
    };
    let clip = match clip {
        Some(i) => Some(skin.rig.clips.get(i).ok_or_else(|| format!("clip index {i} out of range"))?),
        None => None,
    };
    let jm = skin.joint_matrices(clip, t);
    for (vi, v) in out.verts.iter_mut().enumerate() {
        let (js, ws) = (skin.joints[vi], skin.weights[vi]);
        let mut p = Vec3::ZERO;
        let mut wsum = 0.0;
        for k in 0..4 {
            let w = ws[k] as f64;
            if w <= 0.0 {
                continue;
            }
            if let Some(m) = jm.get(js[k] as usize) {
                p += mat_point(m, *v) * w;
                wsum += w;
            }
        }
        if wsum > 0.0 {
            *v = p * (1.0 / wsum);
        }
    }
    if in_place && clip.is_some() {
        if let Some(h) = skin.rig.hips() {
            if let (Some(a), Some(b)) = (skin.node_world(h, clip, 0.0), skin.node_world(h, clip, t)) {
                out.translate(Vec3::new(a.x - b.x, a.y - b.y, 0.0));
            }
        }
    }
    Ok(out)
}

// ---- glTF reading ---------------------------------------------------------------------------

fn arr3(v: Option<&Value>, d: [f64; 3]) -> [f64; 3] {
    match v.and_then(|v| v.as_array()).filter(|a| a.len() == 3) {
        Some(a) => [0, 1, 2].map(|i| a[i].as_f64().filter(|x| x.is_finite()).unwrap_or(d[i])),
        None => d,
    }
}

/// Rest transform of a glTF node as (t, r, s).
pub(crate) fn node_trs(node: &Value) -> ([f64; 3], [f64; 4], [f64; 3]) {
    if let Some(a) = node.get("matrix").and_then(|v| v.as_array()).filter(|a| a.len() == 16) {
        let c: Vec<f64> = a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        return decompose(&mat_from_gltf(&c));
    }
    let r = match node.get("rotation").and_then(|v| v.as_array()).filter(|a| a.len() == 4) {
        Some(a) => quat_normalize([0, 1, 2, 3].map(|i| a[i].as_f64().unwrap_or(if i == 3 { 1.0 } else { 0.0 }))),
        None => [0.0, 0.0, 0.0, 1.0],
    };
    (arr3(node.get("translation"), [0.0; 3]), r, arr3(node.get("scale"), [1.0; 3]))
}

/// Read a float accessor of `comps` components (float or normalized integers).
pub(crate) fn read_floats(acc: &Value, buffer_views: &[Value], bin: &[u8], comps: usize) -> Result<Vec<f32>, String> {
    let ctype = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
    let size = match ctype {
        5126 => 4usize,
        5122 | 5123 => 2,
        5120 | 5121 => 1,
        other => return Err(format!("GLB unsupported float componentType {other}")),
    };
    let (data, stride, count) = crate::import::accessor_slice(acc, buffer_views, bin, size * comps)?;
    let mut out = Vec::with_capacity(count.saturating_mul(comps).min(bin.len()));
    for i in 0..count {
        for k in 0..comps {
            let b = &data[i * stride + k * size..];
            let v = match ctype {
                5126 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                5123 => u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0,
                5122 => (i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0).max(-1.0),
                5121 => b[0] as f32 / 255.0,
                _ => (b[0] as i8 as f32 / 127.0).max(-1.0),
            };
            if !v.is_finite() {
                return Err("GLB contains a non-finite animation or skin value".into());
            }
            out.push(v);
        }
    }
    Ok(out)
}

/// Read an unsigned integer `VEC4` accessor (`JOINTS_0`).
pub(crate) fn read_joints(acc: &Value, buffer_views: &[Value], bin: &[u8]) -> Result<Vec<[u16; 4]>, String> {
    let ctype = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5121);
    let size = match ctype {
        5121 => 1usize,
        5123 => 2,
        other => return Err(format!("GLB unsupported JOINTS componentType {other}")),
    };
    let (data, stride, count) = crate::import::accessor_slice(acc, buffer_views, bin, size * 4)?;
    Ok((0..count)
        .map(|i| {
            [0, 1, 2, 3].map(|k| {
                let b = &data[i * stride + k * size..];
                if size == 1 { b[0] as u16 } else { u16::from_le_bytes([b[0], b[1]]) }
            })
        })
        .collect())
}

/// Node hierarchy and animation clips of a glTF document (joints are added by the importer).
pub(crate) fn read_rig(gltf: &Value, accessors: &[Value], buffer_views: &[Value], bin: &[u8]) -> Result<Rig, String> {
    let empty = Vec::new();
    let nodes = gltf.get("nodes").and_then(|v| v.as_array()).unwrap_or(&empty);
    let mut rig = Rig::default();
    for (i, n) in nodes.iter().enumerate() {
        let (t, r, s) = node_trs(n);
        let name = n.get("name").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| format!("node{i}"));
        rig.nodes.push(RigNode { name, parent: None, t, r, s });
    }
    for (i, n) in nodes.iter().enumerate() {
        for c in n.get("children").and_then(|v| v.as_array()).into_iter().flatten() {
            if let Some(ci) = c.as_u64().map(|x| x as usize).filter(|&ci| ci < rig.nodes.len() && ci != i) {
                if rig.nodes[ci].parent.is_none() {
                    rig.nodes[ci].parent = Some(i);
                }
            }
        }
    }
    for (ai, a) in gltf.get("animations").and_then(|v| v.as_array()).into_iter().flatten().enumerate() {
        let samplers = a.get("samplers").and_then(|v| v.as_array()).unwrap_or(&empty);
        let mut clip = Clip { name: a.get("name").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| format!("clip{ai}")), start: 0.0, duration: 0.0, channels: Vec::new() };
        for ch in a.get("channels").and_then(|v| v.as_array()).into_iter().flatten() {
            let target = ch.get("target");
            let Some(node) = target.and_then(|t| t.get("node")).and_then(|v| v.as_u64()).map(|x| x as usize).filter(|&n| n < rig.nodes.len()) else { continue };
            let path = match target.and_then(|t| t.get("path")).and_then(|v| v.as_str()) {
                Some("translation") => Path::Translation,
                Some("rotation") => Path::Rotation,
                Some("scale") => Path::Scale,
                _ => continue, // morph weights are not supported
            };
            let Some(s) = ch.get("sampler").and_then(|v| v.as_u64()).and_then(|i| samplers.get(i as usize)) else { continue };
            let interp = match s.get("interpolation").and_then(|v| v.as_str()).unwrap_or("LINEAR") {
                "STEP" => Interp::Step,
                "CUBICSPLINE" => Interp::CubicSpline,
                _ => Interp::Linear,
            };
            let acc = |k: &str| s.get(k).and_then(|v| v.as_u64()).and_then(|i| accessors.get(i as usize));
            let (Some(ia), Some(oa)) = (acc("input"), acc("output")) else { continue };
            let times = read_floats(ia, buffer_views, bin, 1)?;
            let comps = if path == Path::Rotation { 4 } else { 3 };
            let values = read_floats(oa, buffer_views, bin, comps)?;
            let per_key = if interp == Interp::CubicSpline { 3 * comps } else { comps };
            if times.is_empty() || values.len() < times.len() * per_key || times.windows(2).any(|w| w[1] < w[0]) {
                continue;
            }
            clip.channels.push(Channel { node, path, interp, times, values });
        }
        if clip.channels.is_empty() {
            continue;
        }
        let lo = clip.channels.iter().map(|c| c.times[0] as f64).fold(f64::INFINITY, f64::min);
        let hi = clip.channels.iter().map(|c| *c.times.last().expect("channels have keys") as f64).fold(f64::NEG_INFINITY, f64::max);
        clip.start = lo;
        clip.duration = (hi - lo).max(0.0);
        rig.clips.push(clip);
    }
    rig.finish();
    Ok(rig)
}

// ---- glTF writing ---------------------------------------------------------------------------

/// JSON fragments for a skinned GLB, produced by [`write_gltf_rig`].
pub(crate) struct GltfRig {
    /// Extra attributes per primitive, e.g. `,"JOINTS_0":5,"WEIGHTS_0":6`.
    pub attrs: Vec<String>,
    /// Extra bufferViews and accessors, each item preceded by a comma.
    pub bviews: String,
    pub accs: String,
    /// Complete `"nodes":[...]` and `"scenes":[...]` values.
    pub nodes: String,
    pub scene_nodes: String,
    /// `,"skins":[...]` and `,"animations":[...]`.
    pub skins: String,
    pub anims: String,
}

fn fmt_f(x: f64) -> String {
    let v = x as f32;
    if v == v.trunc() && v.abs() < 1e7 { format!("{}", v as i64) } else { format!("{v}") }
}

/// Append the skin and animation data for exported primitives (`srcs[p][i]` = mesh vertex of
/// vertex `i` of primitive `p`) to `bin`, numbering new bufferViews from `bv0` and accessors from
/// `acc0`. `yup` and `scale` (metres per model unit) match the vertex conversion the writer applied.
#[expect(clippy::too_many_arguments, reason = "buffer offsets, axis, scale and mesh name all come from the GLB writer")]
pub(crate) fn write_gltf_rig(skin: &Skin, srcs: &[&[usize]], bin: &mut Vec<u8>, bv0: usize, acc0: usize, yup: bool, scale: f64, name: &str) -> GltfRig {
    let rig = &skin.rig;
    let n = rig.nodes.len();
    let (exp, exp_inv) = if yup { (ZUP_TO_YUP, YUP_TO_ZUP) } else { (IDENTITY, IDENTITY) };
    let uniform = |k: f64| [[k, 0.0, 0.0, 0.0], [0.0, k, 0.0, 0.0], [0.0, 0.0, k, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let (exp, exp_inv) = (mat_mul(&uniform(scale), &exp), mat_mul(&exp_inv, &uniform(1.0 / scale)));
    let wrapper = n; // node holding the sculta-world placement above the rig's roots
    let mesh_node = n + 1;

    // Joint table with duplicates merged; joints without a node hang off the wrapper.
    let mut table: Vec<(usize, Mat4)> = Vec::new();
    let mut seen: std::collections::HashMap<(usize, [u64; 16]), u16> = std::collections::HashMap::new();
    let remap: Vec<u16> = rig
        .joints
        .iter()
        .map(|(node, ibm)| {
            let node = if *node < n { *node } else { wrapper };
            let ibm = mat_mul(&mat_mul(ibm, &skin.bind_fix), &exp_inv);
            let key = (node, mat_to_gltf(&ibm).map(f64::to_bits));
            *seen.entry(key).or_insert_with(|| {
                table.push((node, ibm));
                (table.len() - 1) as u16
            })
        })
        .collect();

    let mut bviews = String::new();
    let mut accs = String::new();
    let (mut bv, mut acc) = (bv0, acc0);
    let mut add = |bytes: &[u8], target: Option<u32>, acc_json: String, bin: &mut Vec<u8>, bviews: &mut String, accs: &mut String| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let tgt = target.map(|t| format!(r#","target":{t}"#)).unwrap_or_default();
        bviews.push_str(&format!(r#",{{"buffer":0,"byteOffset":{},"byteLength":{}{tgt}}}"#, bin.len(), bytes.len()));
        bin.extend_from_slice(bytes);
        accs.push_str(&format!(r#",{{"bufferView":{bv},{acc_json}}}"#));
        bv += 1;
        acc += 1;
        acc - 1
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    // Vertex influences, one JOINTS_0/WEIGHTS_0 pair per primitive.
    let mut attrs = Vec::with_capacity(srcs.len());
    for src in srcs {
        let mut jb: Vec<u8> = Vec::with_capacity(src.len() * 8);
        let mut wv: Vec<f32> = Vec::with_capacity(src.len() * 4);
        for &vi in *src {
            let (j, w) = normalize_influences((0..4).map(|k| (remap.get(skin.joints[vi][k] as usize).copied().unwrap_or(0), skin.weights[vi][k])).collect());
            for jk in j {
                jb.extend_from_slice(&jk.to_le_bytes());
            }
            wv.extend_from_slice(&w);
        }
        let a_j = add(&jb, Some(34962), format!(r#""componentType":5123,"count":{},"type":"VEC4""#, src.len()), bin, &mut bviews, &mut accs);
        let a_w = add(&f32s(&wv), Some(34962), format!(r#""componentType":5126,"count":{},"type":"VEC4""#, src.len()), bin, &mut bviews, &mut accs);
        attrs.push(format!(r#","JOINTS_0":{a_j},"WEIGHTS_0":{a_w}"#));
    }
    let ibm: Vec<f32> = table.iter().flat_map(|e| mat_to_gltf(&e.1).map(|x| x as f32)).collect();
    let a_ibm = add(&f32s(&ibm), None, format!(r#""componentType":5126,"count":{},"type":"MAT4""#, table.len()), bin, &mut bviews, &mut accs);

    // Nodes: the rig as imported, a wrapper with the placement, and the skinned mesh at the root.
    // Escaped JSON string contents (without the quotes), control characters included.
    let json_str = |v: &str| {
        let q = serde_json::to_string(v).unwrap_or_else(|_| "\"\"".to_string());
        q[1..q.len() - 1].to_string()
    };
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (i, nd) in rig.nodes.iter().enumerate() {
        children[nd.parent.filter(|&p| p < n).unwrap_or(wrapper)].push(i);
    }
    let list = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let mut nodes: Vec<String> = Vec::with_capacity(n + 2);
    for (i, nd) in rig.nodes.iter().enumerate() {
        let mut s = format!(r#"{{"name":"{}""#, json_str(&nd.name));
        if nd.t != [0.0; 3] {
            s.push_str(&format!(r#","translation":[{}]"#, nd.t.map(fmt_f).join(",")));
        }
        if nd.r != [0.0, 0.0, 0.0, 1.0] {
            s.push_str(&format!(r#","rotation":[{}]"#, nd.r.map(fmt_f).join(",")));
        }
        if nd.s != [1.0; 3] {
            s.push_str(&format!(r#","scale":[{}]"#, nd.s.map(fmt_f).join(",")));
        }
        if !children[i].is_empty() {
            s.push_str(&format!(r#","children":[{}]"#, list(&children[i])));
        }
        s.push('}');
        nodes.push(s);
    }
    let place = mat_mul(&exp, &skin.root);
    let mut w = String::from(r#"{"name":"sculta_rig""#);
    if place != IDENTITY {
        w.push_str(&format!(r#","matrix":[{}]"#, mat_to_gltf(&place).map(fmt_f).join(",")));
    }
    if !children[wrapper].is_empty() {
        w.push_str(&format!(r#","children":[{}]"#, list(&children[wrapper])));
    }
    w.push('}');
    nodes.push(w);
    nodes.push(format!(r#"{{"name":{},"mesh":0,"skin":0}}"#, serde_json::json!(name)));
    let skins = format!(r#","skins":[{{"inverseBindMatrices":{a_ibm},"skeleton":{wrapper},"joints":[{}]}}]"#, list(&table.iter().map(|e| e.0).collect::<Vec<_>>()));

    // Animations: one sampler per channel.
    let mut anims: Vec<String> = Vec::new();
    for clip in &rig.clips {
        let (mut samplers, mut channels) = (Vec::new(), Vec::new());
        for ch in &clip.channels {
            let (lo, hi) = (ch.times[0], *ch.times.last().expect("channels have keys"));
            let a_in = add(&f32s(&ch.times), None, format!(r#""componentType":5126,"count":{},"type":"SCALAR","min":[{lo}],"max":[{hi}]"#, ch.times.len()), bin, &mut bviews, &mut accs);
            let (ty, comps, path) = match ch.path {
                Path::Translation => ("VEC3", 3, "translation"),
                Path::Rotation => ("VEC4", 4, "rotation"),
                Path::Scale => ("VEC3", 3, "scale"),
            };
            let per_key = if ch.interp == Interp::CubicSpline { 3 } else { 1 };
            let count = ch.times.len() * per_key;
            let a_out = add(&f32s(&ch.values[..count * comps]), None, format!(r#""componentType":5126,"count":{count},"type":"{ty}""#), bin, &mut bviews, &mut accs);
            let interp = match ch.interp {
                Interp::Linear => "LINEAR",
                Interp::Step => "STEP",
                Interp::CubicSpline => "CUBICSPLINE",
            };
            channels.push(format!(r#"{{"sampler":{},"target":{{"node":{},"path":"{path}"}}}}"#, samplers.len(), ch.node));
            samplers.push(format!(r#"{{"input":{a_in},"output":{a_out},"interpolation":"{interp}"}}"#));
        }
        anims.push(format!(r#"{{"name":"{}","samplers":[{}],"channels":[{}]}}"#, json_str(&clip.name), samplers.join(","), channels.join(",")));
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    GltfRig {
        attrs,
        bviews,
        accs,
        nodes: format!("[{}]", nodes.join(",")),
        scene_nodes: format!("[{wrapper},{mesh_node}]"),
        skins,
        anims: if anims.is_empty() { String::new() } else { format!(r#","animations":[{}]"#, anims.join(",")) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(parent: Option<usize>) -> RigNode {
        RigNode { name: String::new(), parent, t: [0.0, 1.0, 0.0], r: [0.0, 0.0, 0.0, 1.0], s: [1.0; 3] }
    }

    #[test]
    fn hostile_hierarchies_are_bounded_without_recursion() {
        // A 200k-long parent chain plus a 3-node cycle: no stack overflow, depth capped, cycle cut.
        let n: usize = 200_000;
        let mut rig = Rig { nodes: (0..n).map(|i| node(i.checked_sub(1))).collect(), ..Default::default() };
        rig.nodes.extend([node(Some(n + 2)), node(Some(n)), node(Some(n + 1))]);
        rig.finish();
        assert!(rig.nodes[n..].iter().any(|nd| nd.parent.is_none()), "cycle is cut");
        let g = rig.globals(None, 0.0);
        // Node 300 sits 300 levels down but the chain was detached at MAX_RIG_DEPTH.
        assert!(g[300][1][3] < MAX_RIG_DEPTH as f64 + 1.5);
        assert_eq!(g[100][1][3], 101.0); // each node is 1 above its parent; the root is at 1
    }
}
