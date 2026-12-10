//! Fur shells: copies of a material's surface stacked along its normals, each an alpha-tested
//! layer of the same base colour image. The image's alpha is the height (0..1) up to which a
//! texel holds hair: layer i of n keeps the texels whose alpha reaches i/n (`alphaCutoff`), so
//! one image serves every layer and hairs thin towards their tips.
//!
//! The layers move along normals averaged over the vertices that share a position, so a
//! faceted part gets closed shells (no gap along its sharp edges) while the part itself keeps
//! its own normals. Hairs lean towards `comb` (per vertex, uv axes) and droop down with height.
use super::{arr, gu, Glb, F32};
use serde_json::{json, Value};
use std::collections::HashMap;

/// Shell settings: layer count, hair length (metres), droop (0..2 of the length, downwards
/// at the tips).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shells {
    pub n: u32,
    pub len: f32,
    pub droop: f32,
}

/// Lean of the hairs at each uv (uv axes, length = lean at the tip in hair lengths).
pub type Comb<'a> = &'a (dyn Fn(&[[f32; 2]]) -> Vec<[f32; 2]> + Sync);

type V3 = [f32; 3];

fn add(a: &mut V3, b: V3, k: f32) {
    for i in 0..3 {
        a[i] += b[i] * k;
    }
}
use crate::util::{cross, dot, sub};
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l < 1e-20 {
        [0.0; 3]
    } else {
        a.map(|x| x / l)
    }
}

/// Per vertex: the normal averaged (area-weighted) over the faces around its position, and
/// the 3D lean of `comb` (uv axes mapped through each face's dP/du, dP/dv, averaged the same
/// way, in the tangent plane).
fn smooth_frame(
    pos: &[V3],
    nrm: &[V3],
    uv: &[[f32; 2]],
    idx: &[u32],
    comb: &[[f32; 2]],
) -> (Vec<V3>, Vec<V3>, Vec<usize>) {
    let nv = pos.len();
    // vertices at the same position form a group
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in pos {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let eps = (dot(sub(hi, lo), sub(hi, lo)).sqrt() * 1e-6).max(1e-9);
    let mut ids: HashMap<[i64; 3], usize> = HashMap::new();
    let group: Vec<usize> = pos
        .iter()
        .map(|p| {
            let k = p.map(|x| (x / eps).round() as i64);
            let n = ids.len();
            *ids.entry(k).or_insert(n)
        })
        .collect();
    let ng = ids.len();
    let mut gn = vec![[0.0f32; 3]; ng];
    let mut tu = vec![[0.0f32; 3]; nv];
    let mut tv = vec![[0.0f32; 3]; nv];
    for t in idx.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
        if a.max(b).max(c) >= nv {
            continue;
        }
        let (e1, e2) = (sub(pos[b], pos[a]), sub(pos[c], pos[a]));
        let fnrm = cross(e1, e2); // length = 2 × area
        for v in [a, b, c] {
            add(&mut gn[group[v]], fnrm, 1.0);
        }
        // dP/du, dP/dv of the face (uv may be absent or degenerate: skipped)
        let (du1, dv1) = (uv[b][0] - uv[a][0], uv[b][1] - uv[a][1]);
        let (du2, dv2) = (uv[c][0] - uv[a][0], uv[c][1] - uv[a][1]);
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-12 {
            continue;
        }
        let w = dot(fnrm, fnrm).sqrt();
        let pu = unit([0, 1, 2].map(|k| (e1[k] * dv2 - e2[k] * dv1) / det));
        let pv = unit([0, 1, 2].map(|k| (e2[k] * du1 - e1[k] * du2) / det));
        for v in [a, b, c] {
            add(&mut tu[v], pu, w);
            add(&mut tv[v], pv, w);
        }
    }
    let gn: Vec<V3> = gn.into_iter().map(unit).collect();
    let mut gc = vec![[0.0f32; 3]; ng];
    let mut cnt = vec![0.0f32; ng];
    for v in 0..nv {
        let c = comb.get(v).copied().unwrap_or([0.0; 2]);
        let mut l = [0.0f32; 3];
        add(&mut l, unit(tu[v]), c[0]);
        add(&mut l, unit(tv[v]), c[1]);
        add(&mut gc[group[v]], l, 1.0);
        cnt[group[v]] += 1.0;
    }
    let normal: Vec<V3> = (0..nv)
        .map(|v| {
            let g = gn[group[v]];
            if dot(g, g) > 0.5 {
                g
            } else {
                unit(nrm[v])
            }
        })
        .collect();
    let lean: Vec<V3> = (0..nv)
        .map(|v| {
            let g = group[v];
            let mut c = gc[g].map(|x| x / cnt[g].max(1.0));
            let n = normal[v];
            let k = -dot(c, n);
            add(&mut c, n, k);
            c
        })
        .collect();
    (normal, lean, group)
}

/// Per vertex: the height (mesh units) at which a layer moved along `normal` folds over. In a
/// concave crease the normals of an edge converge and the edge shrinks to nothing at
/// `h = |d|² / -((nb - na)·d)`; above that the layer is wound backwards. Shared by the
/// vertices of a position group, so the layers stay closed. Infinite where nothing converges.
fn fold_height(pos: &[V3], normal: &[V3], idx: &[u32], group: &[usize]) -> Vec<f32> {
    let nv = pos.len();
    let ng = group.iter().copied().max().map_or(0, |g| g + 1);
    let mut cap = vec![f32::INFINITY; ng];
    for t in idx.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (a as usize, b as usize);
            if a.max(b) >= nv {
                continue;
            }
            let d = sub(pos[b], pos[a]);
            let c = -dot(sub(normal[b], normal[a]), d);
            if c > 1e-12 {
                let h = dot(d, d) / c;
                for v in [a, b] {
                    cap[group[v]] = cap[group[v]].min(h);
                }
            }
        }
    }
    (0..nv).map(|v| cap[group[v]]).collect()
}

impl Glb {
    /// Adds `s.n` shell layers over every primitive of material `mat`. `world`: each mesh's
    /// world matrix (column-major); `comb`: lean per uv (None: straight). Returns the number
    /// of shell primitives added.
    pub fn add_shells(
        &mut self,
        mat: usize,
        s: Shells,
        world: &[[f32; 16]],
        comb: Option<Comb>,
    ) -> Result<usize, String> {
        let n = s.n.clamp(1, 64);
        // the layer materials: the same images, alpha-tested at their height, darker near the
        // roots (light reaches them through fewer hairs)
        let base = arr(&self.json, "materials")
            .get(mat)
            .cloned()
            .ok_or("shells: no such material")?;
        let name = base["name"].as_str().unwrap_or("fur").to_string();
        let mut mats = vec![];
        for i in 1..=n {
            let t = i as f32 / n as f32;
            let mut m = base.clone();
            let k = 0.45 + 0.55 * t;
            let f = m["pbrMetallicRoughness"]["baseColorFactor"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|x| x.as_f64().unwrap_or(1.0) as f32)
                        .collect::<Vec<_>>()
                })
                .unwrap_or(vec![1.0; 4]);
            m["name"] = json!(format!("{name}_shell{i}"));
            m["alphaMode"] = json!("MASK");
            // a little under t: the top layer still keeps the tips (alpha 1)
            m["alphaCutoff"] = json!((t - 0.5 / n as f32).max(0.02));
            m["doubleSided"] = json!(true);
            m["pbrMetallicRoughness"]["baseColorFactor"] =
                json!([f[0] * k, f[1] * k, f[2] * k, 1.0]);
            // the relief belongs to the skin underneath
            if let Some(o) = m.as_object_mut() {
                o.remove("normalTexture");
                o.remove("occlusionTexture");
            }
            let mats_arr = self.json["materials"]
                .as_array_mut()
                .ok_or("no materials")?;
            mats_arr.push(m);
            mats.push(mats_arr.len() - 1);
        }
        let mut added = 0;
        let meshes = arr(&self.json, "meshes").len();
        for mesh in 0..meshes {
            let prims: Vec<Value> = arr(&self.json["meshes"][mesh], "primitives").to_vec();
            let m = world.get(mesh).copied().unwrap_or([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]);
            // metres per mesh unit, and the world's down (glTF -Y) in mesh coordinates
            let col = |c: usize| {
                (m[4 * c] as f64)
                    .hypot(m[4 * c + 1] as f64)
                    .hypot(m[4 * c + 2] as f64)
            };
            let unit_m = ((col(0) + col(1) + col(2)) / 3.0).max(1e-9) as f32;
            let down = inverse3_dir(&m, [0.0, -1.0, 0.0]);
            for p in prims.iter().filter(|p| gu(p, "material") == Some(mat)) {
                let at = &p["attributes"];
                let (Some(pa), Some(na)) = (gu(at, "POSITION"), gu(at, "NORMAL")) else {
                    continue;
                };
                let v3 = |a: Vec<f32>| -> Vec<V3> {
                    a.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
                };
                let pos = v3(self.accessor_f32(pa).ok_or("shells: POSITION")?.0);
                let nrm = v3(self.accessor_f32(na).ok_or("shells: NORMAL")?.0);
                let uv: Vec<[f32; 2]> = gu(at, "TEXCOORD_0")
                    .and_then(|a| self.accessor_f32(a))
                    .map(|(a, _)| a.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
                    .unwrap_or_else(|| vec![[0.0; 2]; pos.len()]);
                let idx = match gu(p, "indices") {
                    Some(a) => self.indices(a).ok_or("shells: indices")?,
                    None => (0..pos.len() as u32).collect(),
                };
                let lean_uv = match comb {
                    Some(f) => f(&uv),
                    None => vec![[0.0; 2]; pos.len()],
                };
                let (normal, lean, group) = smooth_frame(&pos, &nrm, &uv, &idx, &lean_uv);
                // in a crease the hair is pressed down: no layer above half the fold height
                let fold = fold_height(&pos, &normal, &idx, &group);
                // the layers move along the averaged normals (closed over sharp edges) but shade
                // with the part's own: in a sharp crease the averaged normals of a face's corners
                // can point apart (one up, one down) and light the layer from behind
                let l = s.len / unit_m;
                for (i, &mi) in mats.iter().enumerate() {
                    let t = (i + 1) as f32 / n as f32;
                    let v: Vec<V3> = (0..pos.len())
                        .map(|k| {
                            let mut q = pos[k];
                            let h = l.min(0.5 * fold[k]);
                            add(&mut q, normal[k], h * t);
                            add(&mut q, lean[k], h * t * t);
                            add(&mut q, down, h * s.droop * t * t);
                            q
                        })
                        .collect();
                    // a triangle turned over by the offsets (a sliver, a tight crease) leaves
                    // this layer: a hair less, instead of a face lit from behind
                    let keep: Vec<u32> = idx
                        .chunks_exact(3)
                        .filter(|t| {
                            let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
                            if a.max(b).max(c) >= v.len() {
                                return false;
                            }
                            let g0 = cross(sub(pos[b], pos[a]), sub(pos[c], pos[a]));
                            let g = cross(sub(v[b], v[a]), sub(v[c], v[a]));
                            {
                                // nor tilted past the normals it shades with
                                let mut n = nrm[a];
                                add(&mut n, nrm[b], 1.0);
                                add(&mut n, nrm[c], 1.0);
                                dot(g, g0) > 0.0 && dot(g, n) > 0.0
                            }
                        })
                        .flatten()
                        .copied()
                        .collect();
                    let data = v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
                    let acc = self.add_accessor(F32, "VEC3", 3, data, true);
                    let mut q = p.clone();
                    q["attributes"]["POSITION"] = json!(acc);
                    if keep.len() != idx.len() {
                        let (ct, data): (u32, Vec<u8>) = if v.len() <= 65535 {
                            (
                                5123,
                                keep.iter()
                                    .flat_map(|&i| (i as u16).to_le_bytes())
                                    .collect(),
                            )
                        } else {
                            (5125, keep.iter().flat_map(|&i| i.to_le_bytes()).collect())
                        };
                        q["indices"] = json!(self.add_accessor(ct, "SCALAR", 1, data, false));
                    }
                    if let Some(a) = q["attributes"].as_object_mut() {
                        a.remove("TANGENT");
                    }
                    q["material"] = json!(mi);
                    self.json["meshes"][mesh]["primitives"]
                        .as_array_mut()
                        .ok_or("shells: primitives")?
                        .push(q);
                    added += 1;
                }
            }
        }
        Ok(added)
    }
}

/// A world direction in the coordinates of a mesh with world matrix `m` (unit length).
fn inverse3_dir(m: &[f32; 16], d: [f32; 3]) -> [f32; 3] {
    let a = |r: usize, c: usize| m[4 * c + r] as f64;
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
        - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    if det.abs() < 1e-12 {
        return d;
    }
    // inverse = adjugate / det
    let inv = |r: usize, c: usize| {
        let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
        let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
        (a(r1, c1) * a(r2, c2) - a(r1, c2) * a(r2, c1)) / det
    };
    let v = [0, 1, 2].map(|r| (0..3).map(|c| inv(r, c) * d[c] as f64).sum::<f64>());
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    v.map(|x| (x / l) as f32)
}
