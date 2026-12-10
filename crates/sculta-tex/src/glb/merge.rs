//! Opt-in merge of the parts that share a material into one mesh (fewer draw calls).
//!
//! Lossy for engines: a merged part is no longer a node, so it cannot be moved or animated on
//! its own. Each vertex keeps its part in `_SCULTA_PART` (float, index into the merged node's
//! `extras.sculta_parts`), which lists the part names and their `extras.sculta`.
use super::{arr, arr_mut, gu, mat_mul, node_local, Glb, F32, IDENT};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Draw calls (primitives of the nodes the scene shows) before and after a merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeReport {
    pub draws_before: usize,
    pub draws_after: usize,
}

/// One primitive of one node to merge.
struct Piece {
    node: usize,
    mesh: usize,
    prim: usize,
    world: [f64; 16],
}

impl Glb {
    /// World matrix of every node the default scene reaches (None: unreachable).
    fn node_world_matrices(&self) -> Vec<Option<[f64; 16]>> {
        let nodes = arr(&self.json, "nodes");
        let mut out = vec![None; nodes.len()];
        let mut stack: Vec<(usize, [f64; 16])> = self
            .scene_roots()
            .into_iter()
            .rev()
            .map(|r| (r, IDENT))
            .collect();
        while let Some((i, parent)) = stack.pop() {
            if i >= nodes.len() || out[i].is_some() {
                continue;
            }
            let w = mat_mul(&parent, &node_local(&nodes[i]));
            out[i] = Some(w);
            for c in arr(&nodes[i], "children").iter().rev() {
                if let Some(c) = c.as_u64() {
                    stack.push((c as usize, w));
                }
            }
        }
        out
    }

    fn scene_roots(&self) -> Vec<usize> {
        let scenes = arr(&self.json, "scenes");
        let s = scenes
            .get(gu(&self.json, "scene").unwrap_or(0))
            .or(scenes.first());
        s.map(|s| {
            arr(s, "nodes")
                .iter()
                .filter_map(|c| c.as_u64())
                .map(|c| c as usize)
                .collect()
        })
        .unwrap_or_default()
    }

    fn draw_calls(&self) -> usize {
        let world = self.node_world_matrices();
        arr(&self.json, "nodes")
            .iter()
            .enumerate()
            .filter(|(i, _)| world[*i].is_some())
            .filter_map(|(_, n)| gu(n, "mesh"))
            .map(|m| arr(&self.json["meshes"][m], "primitives").len())
            .sum()
    }

    /// Whether a primitive can join others of its material: triangles, no morph targets, an
    /// opaque or masked material without transmission (engines sort transparent objects per
    /// node).
    fn mergeable(&self, p: &Value) -> Option<(usize, Vec<String>)> {
        let mat = gu(p, "material")?;
        let m = &self.json["materials"][mat];
        let see_through = m["alphaMode"].as_str() == Some("BLEND")
            || m["extensions"].get("KHR_materials_transmission").is_some()
            || m["extensions"].get("KHR_materials_volume").is_some();
        if gu(p, "mode").unwrap_or(4) != 4 || p.get("targets").is_some() || see_through {
            return None;
        }
        let mut keys: Vec<String> = p["attributes"].as_object()?.keys().cloned().collect();
        keys.sort();
        Some((mat, keys))
    }

    /// Merges, per material, the primitives of the nodes the scene shows into one mesh and node
    /// (see the module doc). A node with children, a skin or morph weights stays as it is.
    pub fn merge_by_material(&mut self) -> Result<MergeReport, String> {
        let draws_before = self.draw_calls();
        let world = self.node_world_matrices();
        let nodes = arr(&self.json, "nodes").to_vec();
        let mut groups: BTreeMap<(usize, Vec<String>), Vec<Piece>> = BTreeMap::new();
        for (i, n) in nodes.iter().enumerate() {
            let (Some(w), Some(mesh)) = (world[i], gu(n, "mesh")) else {
                continue;
            };
            if n.get("skin").is_some()
                || n.get("weights").is_some()
                || !arr(n, "children").is_empty()
            {
                continue;
            }
            let prims = arr(&self.json["meshes"][mesh], "primitives");
            let keys: Option<Vec<_>> = prims.iter().map(|p| self.mergeable(p)).collect();
            let Some(keys) = keys else { continue };
            for (k, key) in keys.into_iter().enumerate() {
                groups.entry(key).or_default().push(Piece {
                    node: i,
                    mesh,
                    prim: k,
                    world: w,
                });
            }
        }
        groups.retain(|_, v| v.len() > 1);
        if groups.is_empty() {
            return Ok(MergeReport {
                draws_before,
                draws_after: draws_before,
            });
        }
        // a node leaves when all its primitives are merged
        let mut merged_prims: BTreeMap<usize, usize> = BTreeMap::new();
        for v in groups.values() {
            for p in v {
                *merged_prims.entry(p.node).or_default() += 1;
            }
        }
        let gone: Vec<bool> = (0..nodes.len())
            .map(|i| {
                merged_prims.get(&i).is_some_and(|&k| {
                    k == arr(
                        &self.json["meshes"][gu(&nodes[i], "mesh").unwrap()],
                        "primitives",
                    )
                    .len()
                })
            })
            .collect();
        let mut new_nodes = vec![];
        for ((mat, keys), pieces) in &groups {
            let mesh = self.merge_group(*mat, keys, pieces)?;
            let mname = self.json["materials"][*mat]["name"]
                .as_str()
                .unwrap_or("material")
                .to_string();
            let mut parts: Vec<Value> = vec![];
            for p in pieces {
                let n = &nodes[p.node];
                parts.push(
                    json!({"name": n["name"].clone(), "sculta": n["extras"]["sculta"].clone()}),
                );
            }
            new_nodes.push(json!({"name": format!("merged_{mname}"), "mesh": mesh, "extras": {"sculta_parts": parts}}));
        }
        // nodes of partly merged meshes keep their other primitives: give them a mesh of their own
        for (i, n) in nodes.iter().enumerate() {
            if gone[i] || !merged_prims.contains_key(&i) {
                continue;
            }
            let mesh = gu(n, "mesh").unwrap();
            let taken: Vec<usize> = groups
                .values()
                .flatten()
                .filter(|p| p.node == i)
                .map(|p| p.prim)
                .collect();
            let mut m = self.json["meshes"][mesh].clone();
            let kept: Vec<Value> = arr(&m, "primitives")
                .iter()
                .enumerate()
                .filter(|(k, _)| !taken.contains(k))
                .map(|(_, p)| p.clone())
                .collect();
            m["primitives"] = Value::Array(kept);
            let meshes = arr_mut(&mut self.json, "meshes");
            meshes.push(m);
            self.json["nodes"][i]["mesh"] = json!(meshes.len() - 1);
        }
        self.drop_nodes(&gone, new_nodes);
        self.drop_unused_meshes();
        Ok(MergeReport {
            draws_before,
            draws_after: self.draw_calls(),
        })
    }

    /// One mesh holding the pieces in world space; returns its index.
    fn merge_group(
        &mut self,
        mat: usize,
        keys: &[String],
        pieces: &[Piece],
    ) -> Result<usize, String> {
        let mut cols: BTreeMap<&str, (Vec<f32>, usize)> = BTreeMap::new();
        let (mut idx, mut part, mut base) = (Vec::<u32>::new(), Vec::<f32>::new(), 0u32);
        for (k, p) in pieces.iter().enumerate() {
            let prim = self.json["meshes"][p.mesh]["primitives"][p.prim].clone();
            let at = &prim["attributes"];
            let pa = gu(at, "POSITION").ok_or("merge: primitive without POSITION")?;
            let n = self.accessor_f32(pa).ok_or("merge: bad POSITION")?.0.len() / 3;
            let w = &p.world;
            let lin = |v: &[f32], t: f64| -> [f64; 3] {
                let v = [v[0] as f64, v[1] as f64, v[2] as f64];
                [0, 1, 2].map(|r| w[r] * v[0] + w[4 + r] * v[1] + w[8 + r] * v[2] + w[12 + r] * t)
            };
            let inv_t = normal_matrix(w);
            let det = det3(w);
            for key in keys {
                let (v, nc) = self
                    .accessor_f32(gu(at, key).ok_or("merge: bad attribute")?)
                    .ok_or("merge: bad accessor")?;
                let out = match key.as_str() {
                    "POSITION" => v
                        .chunks_exact(3)
                        .flat_map(|c| lin(c, 1.0).map(|x| x as f32))
                        .collect(),
                    "NORMAL" => v
                        .chunks_exact(3)
                        .flat_map(|c| unit(mul3(&inv_t, c)))
                        .collect(),
                    "TANGENT" => v
                        .chunks_exact(4)
                        .flat_map(|c| {
                            let t = unit(lin(c, 0.0));
                            [t[0], t[1], t[2], if det < 0.0 { -c[3] } else { c[3] }]
                        })
                        .collect(),
                    _ => v,
                };
                let e = cols.entry(key.as_str()).or_insert((vec![], nc));
                if e.1 != nc {
                    return Err(format!(
                        "merge: {key} has {nc} components here, {} elsewhere",
                        e.1
                    ));
                }
                e.0.extend(out);
            }
            let ix = match gu(&prim, "indices") {
                Some(a) => self.indices(a).ok_or("merge: bad indices")?,
                None => (0..n as u32).collect(),
            };
            // a mirroring transform reverses the winding
            for t in ix.chunks_exact(3) {
                let t = if det < 0.0 {
                    [t[0], t[2], t[1]]
                } else {
                    [t[0], t[1], t[2]]
                };
                idx.extend(t.map(|i| i + base));
            }
            part.extend(std::iter::repeat_n(k as f32, n));
            base += n as u32;
        }
        let mut attrs = serde_json::Map::new();
        for (key, (v, nc)) in cols {
            let ty = match nc {
                1 => "SCALAR",
                2 => "VEC2",
                3 => "VEC3",
                _ => "VEC4",
            };
            let data = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let a = self.add_accessor(F32, ty, nc, data, key == "POSITION");
            attrs.insert(key.to_string(), json!(a));
        }
        let pa = self.add_accessor(
            F32,
            "SCALAR",
            1,
            part.iter().flat_map(|x| x.to_le_bytes()).collect(),
            false,
        );
        attrs.insert("_SCULTA_PART".into(), json!(pa));
        let ia = if base <= 65535 {
            self.add_accessor(
                5123,
                "SCALAR",
                1,
                idx.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect(),
                false,
            )
        } else {
            self.add_accessor(
                5125,
                "SCALAR",
                1,
                idx.iter().flat_map(|&i| i.to_le_bytes()).collect(),
                false,
            )
        };
        let name = self.json["materials"][mat]["name"].clone();
        let meshes = arr_mut(&mut self.json, "meshes");
        meshes.push(json!({"name": name, "primitives": [{"attributes": attrs, "indices": ia, "material": mat, "mode": 4}]}));
        Ok(meshes.len() - 1)
    }

    /// Removes the `gone` nodes (remapping children and scenes) and adds `extra` as roots of
    /// every scene.
    fn drop_nodes(&mut self, gone: &[bool], extra: Vec<Value>) {
        let mut remap = vec![None; gone.len()];
        let mut kept = vec![];
        for (i, n) in arr(&self.json, "nodes").iter().enumerate() {
            if !gone[i] {
                remap[i] = Some(kept.len());
                kept.push(n.clone());
            }
        }
        let fix = |list: &Value| -> Value {
            Value::Array(
                list.as_array()
                    .map(|l| {
                        l.iter()
                            .filter_map(|c| {
                                c.as_u64()
                                    .and_then(|c| remap.get(c as usize).copied().flatten())
                            })
                            .map(|c| json!(c))
                            .collect()
                    })
                    .unwrap_or_default(),
            )
        };
        for n in &mut kept {
            if n.get("children").is_some() {
                n["children"] = fix(&n["children"]);
            }
        }
        let first_new = kept.len();
        let added = extra.len();
        kept.extend(extra);
        self.json["nodes"] = Value::Array(kept);
        for s in arr_mut(&mut self.json, "scenes") {
            let mut roots = fix(&s["nodes"]);
            if let Some(r) = roots.as_array_mut() {
                r.extend((first_new..first_new + added).map(|i| json!(i)));
            }
            s["nodes"] = roots;
        }
    }

    fn drop_unused_meshes(&mut self) {
        let used: Vec<usize> = arr(&self.json, "nodes")
            .iter()
            .filter_map(|n| gu(n, "mesh"))
            .collect();
        let mut remap = vec![None; arr(&self.json, "meshes").len()];
        let mut kept = vec![];
        for (i, m) in arr(&self.json, "meshes").iter().enumerate() {
            if used.contains(&i) {
                remap[i] = Some(kept.len());
                kept.push(m.clone());
            }
        }
        self.json["meshes"] = Value::Array(kept);
        for n in arr_mut(&mut self.json, "nodes") {
            if let Some(m) = gu(n, "mesh") {
                n["mesh"] = json!(remap[m]);
            }
        }
    }
}

fn det3(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2])
        + m[8] * (m[1] * m[6] - m[5] * m[2])
}

/// Inverse transpose of the upper 3x3 (column-major, as 9 values), for normals.
fn normal_matrix(m: &[f64; 16]) -> [f64; 9] {
    let (a, b, c) = ([m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]);
    // columns of the inverse transpose are the cross products of the other columns
    let cr = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let d = det3(m);
    let d = if d.abs() < 1e-30 { 1.0 } else { d };
    let (x, y, z) = (cr(b, c), cr(c, a), cr(a, b));
    [
        x[0] / d,
        x[1] / d,
        x[2] / d,
        y[0] / d,
        y[1] / d,
        y[2] / d,
        z[0] / d,
        z[1] / d,
        z[2] / d,
    ]
}

fn mul3(m: &[f64; 9], v: &[f32]) -> [f64; 3] {
    let v = [v[0] as f64, v[1] as f64, v[2] as f64];
    [0, 1, 2].map(|r| m[r] * v[0] + m[3 + r] * v[1] + m[6 + r] * v[2])
}

fn unit(v: [f64; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l < 1e-30 {
        [0.0, 0.0, 1.0]
    } else {
        [(v[0] / l) as f32, (v[1] / l) as f32, (v[2] / l) as f32]
    }
}
