//! GLB (binary glTF 2.0) reading / writing. Port of texturage/texlib/glb.py.
//!
//! Contract (relied on by bake.rs):
//! - load: decodes each accessor into an f32 array (N x ncomp, normalization applied if
//!   `normalized`, integer indices converted to exact f32 <= 2^24 — indices go through
//!   `indices()` as u32); keeps bufferViews not referenced by an accessor (images...)
//!   as raw bytes; the rest of the JSON is kept as is.
//! - to_bytes: fully rebuilds the binary buffer: one bufferView per used accessor,
//!   4-byte aligned, min/max recomputed for POSITION; drops accessors that became
//!   unused and renumbers; images in aligned bufferViews.
//!
//! Limits: a single embedded buffer, no sparse, no draco/meshopt (clear error otherwise).
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

mod merge;
mod shells;
pub use merge::MergeReport;
pub use shells::{Comb, Shells};

/// Primitive geometry: (positions, normals if present, indices).
pub type PrimGeom = (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<u32>);

pub const REPEAT: u32 = 10497;
pub const CLAMP_TO_EDGE: u32 = 33071;

const LINEAR: u32 = 9729;
const NEAREST: u32 = 9728;
const NEAREST_MIPMAP_LINEAR: u32 = 9986;
const LINEAR_MIPMAP_LINEAR: u32 = 9987;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;
const F32: u32 = 5126;
/// Largest accessor without a bufferView (implicit zeros) accepted, in bytes.
const MAX_ZERO_ACCESSOR: usize = 64 << 20;

/// A mesh primitive (indices into the JSON).
#[derive(Clone, Copy, Debug)]
pub struct PrimRef {
    pub mesh: usize,
    pub prim: usize,
    pub material: Option<usize>,
}

/// Accessor data: original components, little-endian, packed (no stride).
/// Keeping the original type makes the roundtrip exact (u32 > 2^24, normalized integers).
#[derive(Clone)]
struct Acc {
    ctype: u32,
    ncomp: usize,
    data: Vec<u8>,
    /// POSITION created by set_geometry: min/max to write.
    minmax: bool,
}

pub struct Glb {
    pub json: Value,
    /// Parallel to json["accessors"].
    accs: Vec<Acc>,
    /// bufferView (index into json["bufferViews"]) not referenced by an accessor -> bytes.
    blobs: BTreeMap<usize, Vec<u8>>,
}

fn comp_size(ctype: u32) -> Option<usize> {
    match ctype {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

fn type_ncomp(t: &str) -> Option<usize> {
    match t {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" | "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

/// Raw value of a component (b is exactly the size of the type).
fn read_comp(ctype: u32, b: &[u8]) -> f64 {
    match ctype {
        5120 => b[0] as i8 as f64,
        5121 => b[0] as f64,
        5122 => i16::from_le_bytes([b[0], b[1]]) as f64,
        5123 => u16::from_le_bytes([b[0], b[1]]) as f64,
        5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
    }
}

/// `x` is not a multiple of the power of two `a` (alignment check).
fn misaligned(x: usize, a: usize) -> bool {
    debug_assert!(a.is_power_of_two());
    x & (a - 1) != 0
}

fn rd32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

fn gu(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}

fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k)
        .and_then(Value::as_array)
        .map(|a| a.as_slice())
        .unwrap_or(&[])
}

fn arr_mut<'a>(v: &'a mut Value, k: &str) -> &'a mut Vec<Value> {
    let o = v.as_object_mut().expect("glTF: JSON object expected");
    let e = o.entry(k.to_string()).or_insert_with(|| json!([]));
    if !e.is_array() {
        *e = json!([]);
    }
    e.as_array_mut().unwrap()
}

/// Visits every JSON location that references an accessor (single source for
/// collecting used accessors and renumbering them).
fn visit_accessor_refs(g: &mut Value, f: &mut dyn FnMut(&mut Value)) {
    fn each(v: Option<&mut Value>, f: &mut dyn FnMut(&mut Value)) {
        if let Some(a) = v.and_then(Value::as_array_mut) {
            a.iter_mut().for_each(f);
        }
    }
    fn obj_vals(v: Option<&mut Value>, f: &mut dyn FnMut(&mut Value)) {
        if let Some(o) = v.and_then(Value::as_object_mut) {
            o.values_mut().for_each(f);
        }
    }
    each(g.get_mut("meshes"), &mut |m| {
        each(m.get_mut("primitives"), &mut |p| {
            obj_vals(p.get_mut("attributes"), f);
            if let Some(i) = p.get_mut("indices") {
                f(i);
            }
            each(p.get_mut("targets"), &mut |t| obj_vals(Some(t), f));
        });
    });
    each(g.get_mut("skins"), &mut |s| {
        if let Some(i) = s.get_mut("inverseBindMatrices") {
            f(i);
        }
    });
    each(g.get_mut("animations"), &mut |an| {
        each(an.get_mut("samplers"), &mut |s| {
            for k in ["input", "output"] {
                if let Some(i) = s.get_mut(k) {
                    f(i);
                }
            }
        });
    });
    each(g.get_mut("nodes"), &mut |n| {
        let inst = n
            .get_mut("extensions")
            .and_then(|e| e.get_mut("EXT_mesh_gpu_instancing"));
        obj_vals(inst.and_then(|e| e.get_mut("attributes")), f);
    });
}

pub(crate) const IDENT: [f64; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

/// a * b, column-major.
pub(crate) fn mat_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut c = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            c[col * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[col * 4 + k]).sum();
        }
    }
    c
}

fn floats(v: Option<&Value>, n: usize) -> Option<Vec<f64>> {
    let a = v?.as_array()?;
    if a.len() != n {
        return None;
    }
    a.iter().map(Value::as_f64).collect()
}

/// Local matrix of a node (matrix, else T * R * S), column-major.
pub(crate) fn node_local(n: &Value) -> [f64; 16] {
    if let Some(m) = floats(n.get("matrix"), 16) {
        let mut o = [0.0; 16];
        o.copy_from_slice(&m);
        return o;
    }
    let s = floats(n.get("scale"), 3).unwrap_or(vec![1.0; 3]);
    let q = floats(n.get("rotation"), 4).unwrap_or(vec![0.0, 0.0, 0.0, 1.0]);
    let t = floats(n.get("translation"), 3).unwrap_or(vec![0.0; 3]);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ],
        [
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        ],
        [
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let mut m = IDENT;
    for c in 0..3 {
        for row in 0..3 {
            m[c * 4 + row] = r[c][row] * s[c];
        }
        m[12 + c] = t[c];
    }
    m
}

impl Glb {
    pub fn load(path: &std::path::Path) -> Result<Glb, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Glb::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Glb, String> {
        if data.len() < 12 || &data[..4] != b"glTF" {
            return Err("not a GLB file (magic)".into());
        }
        let version = rd32(data, 4);
        if version != 2 {
            return Err(format!("unsupported GLB version {version}"));
        }
        let total = (rd32(data, 8) as usize).min(data.len());
        let (mut off, mut gltf, mut binary): (usize, Option<Value>, Option<&[u8]>) =
            (12, None, None);
        while off + 8 <= total {
            let clen = rd32(data, off) as usize;
            let ctype = rd32(data, off + 4);
            let end = off + 8 + clen;
            if end > data.len() {
                return Err("truncated GLB chunk".into());
            }
            let chunk = &data[off + 8..end];
            if ctype == CHUNK_JSON && gltf.is_none() {
                gltf = Some(
                    serde_json::from_slice(chunk).map_err(|e| format!("invalid glTF JSON: {e}"))?,
                );
            } else if ctype == CHUNK_BIN && binary.is_none() {
                binary = Some(chunk);
            }
            off = end + (4 - clen % 4) % 4;
        }
        let gltf = gltf.ok_or("missing JSON chunk")?;
        if !gltf.is_object() {
            return Err("glTF JSON: object expected at root".into());
        }
        let binary = binary.unwrap_or(&[]);
        let buffers = arr(&gltf, "buffers");
        if buffers.len() > 1 {
            return Err("multiple buffers not supported".into());
        }
        if buffers.iter().any(|b| b.get("uri").is_some()) {
            return Err("external buffer not supported (self-contained GLB expected)".into());
        }
        const COMPRESSED: [&str; 2] = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"];
        for ext in COMPRESSED {
            let on = |v: &Value| v.get("extensions").is_some_and(|e| e.get(ext).is_some());
            if arr(&gltf, "extensionsRequired")
                .iter()
                .any(|e| e.as_str() == Some(ext))
                || arr(&gltf, "bufferViews").iter().any(on)
                || arr(&gltf, "meshes")
                    .iter()
                    .any(|m| arr(m, "primitives").iter().any(on))
            {
                return Err(format!("compressed geometry ({ext}) not supported"));
            }
        }

        let views = arr(&gltf, "bufferViews");
        let mut used_views = BTreeSet::new();
        let mut accs = Vec::new();
        for (i, a) in arr(&gltf, "accessors").iter().enumerate() {
            if a.get("sparse").is_some() {
                return Err(format!("accessor {i}: sparse not supported"));
            }
            let ctype = gu(a, "componentType").unwrap_or(0) as u32;
            let cs =
                comp_size(ctype).ok_or(format!("accessor {i}: unknown componentType {ctype}"))?;
            let ncomp = a
                .get("type")
                .and_then(Value::as_str)
                .and_then(type_ncomp)
                .ok_or(format!("accessor {i}: unknown type"))?;
            let count = gu(a, "count").ok_or(format!("accessor {i}: missing count"))?;
            let item = cs * ncomp;
            let size = count
                .checked_mul(item)
                .ok_or(format!("accessor {i}: count too large"))?;
            let mut out = vec![0u8; 0];
            match gu(a, "bufferView") {
                // all zeros (glTF), but bounded: the count comes from an untrusted file
                None if size > MAX_ZERO_ACCESSOR => {
                    return Err(format!(
                        "accessor {i}: count too large without a bufferView"
                    ));
                }
                None => out = vec![0u8; size],
                Some(bvi) => {
                    let bv = views
                        .get(bvi)
                        .ok_or(format!("accessor {i}: bufferView {bvi} does not exist"))?;
                    used_views.insert(bvi);
                    let start =
                        gu(bv, "byteOffset").unwrap_or(0) + gu(a, "byteOffset").unwrap_or(0);
                    let stride = gu(bv, "byteStride").filter(|&s| s != 0).unwrap_or(item);
                    if count > 0 {
                        let need = (count - 1)
                            .checked_mul(stride)
                            .and_then(|x| x.checked_add(item))
                            .and_then(|x| x.checked_add(start))
                            .ok_or(format!("accessor {i}: overflow"))?;
                        if need > binary.len() || stride < item {
                            return Err(format!("accessor {i}: outside the binary buffer"));
                        }
                        if stride == item {
                            out = binary[start..start + size].to_vec();
                        } else {
                            out.reserve(size);
                            for k in 0..count {
                                out.extend_from_slice(
                                    &binary[start + k * stride..start + k * stride + item],
                                );
                            }
                        }
                    }
                }
            }
            accs.push(Acc {
                ctype,
                ncomp,
                data: out,
                minmax: false,
            });
        }
        let mut blobs = BTreeMap::new();
        for (i, bv) in views.iter().enumerate() {
            if !used_views.contains(&i) {
                let o = gu(bv, "byteOffset").unwrap_or(0);
                let l = gu(bv, "byteLength").unwrap_or(0);
                let end = o.checked_add(l).filter(|&e| e <= binary.len());
                let end = end.ok_or(format!("bufferView {i}: outside the binary buffer"))?;
                blobs.insert(i, binary[o..end].to_vec());
            }
        }
        Ok(Glb {
            json: gltf,
            accs,
            blobs,
        })
    }

    /// Accessor decoded as f32 (flat, `ncomp` values per element; normalization applied).
    pub fn accessor_f32(&self, acc: usize) -> Option<(Vec<f32>, usize)> {
        let a = self.accs.get(acc)?;
        let norm = self.json["accessors"][acc]["normalized"]
            .as_bool()
            .unwrap_or(false);
        let cs = comp_size(a.ctype)?;
        let it = a.data.chunks_exact(cs).map(|b| {
            let v = read_comp(a.ctype, b);
            let v = match (norm, a.ctype) {
                (true, 5120) => (v / 127.0).max(-1.0),
                (true, 5121) => v / 255.0,
                (true, 5122) => (v / 32767.0).max(-1.0),
                (true, 5123) => v / 65535.0,
                _ => v,
            };
            v as f32
        });
        Some((it.collect(), a.ncomp))
    }

    /// Integer accessor (indices) decoded as u32, lossless.
    pub fn indices(&self, acc: usize) -> Option<Vec<u32>> {
        let a = self.accs.get(acc)?;
        let cs = comp_size(a.ctype)?;
        Some(
            a.data
                .chunks_exact(cs)
                .map(|b| read_comp(a.ctype, b) as u32)
                .collect(),
        )
    }

    /// Bytes of a buffer view that no accessor uses (embedded image).
    pub fn blob(&self, view: usize) -> Option<&[u8]> {
        self.blobs.get(&view).map(Vec::as_slice)
    }

    /// Index of the material with this name.
    pub fn material_index(&self, name: &str) -> Option<usize> {
        arr(&self.json, "materials")
            .iter()
            .position(|m| m.get("name").and_then(Value::as_str) == Some(name))
    }

    /// Material names (in order).
    pub fn material_names(&self) -> Vec<String> {
        let name = |m: &Value| {
            m.get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        arr(&self.json, "materials").iter().map(name).collect()
    }

    /// All primitives of all meshes.
    pub fn primitives(&self) -> Vec<PrimRef> {
        let mut out = Vec::new();
        for (mesh, m) in arr(&self.json, "meshes").iter().enumerate() {
            for (prim, p) in arr(m, "primitives").iter().enumerate() {
                out.push(PrimRef {
                    mesh,
                    prim,
                    material: gu(p, "material"),
                });
            }
        }
        out
    }

    fn vec3(&self, acc: usize, what: &str) -> Result<Vec<[f32; 3]>, String> {
        let (v, n) = self
            .accessor_f32(acc)
            .ok_or(format!("{what}: accessor {acc} does not exist"))?;
        if n != 3 {
            return Err(format!("{what}: VEC3 expected"));
        }
        Ok(v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    }

    /// Primitive geometry: positions, normals (None if absent), indices
    /// (generated 0..n if non-indexed). Mesh-local coordinates.
    pub fn read_primitive(&self, p: PrimRef) -> Result<PrimGeom, String> {
        let prim = arr(&self.json, "meshes")
            .get(p.mesh)
            .and_then(|m| arr(m, "primitives").get(p.prim))
            .ok_or(format!("primitive {}/{} does not exist", p.mesh, p.prim))?;
        if gu(prim, "mode").unwrap_or(4) != 4 {
            return Err("only TRIANGLES primitives are supported".into());
        }
        let at = &prim["attributes"];
        let pos = self.vec3(
            gu(at, "POSITION").ok_or("primitive without POSITION")?,
            "POSITION",
        )?;
        let nrm = match gu(at, "NORMAL") {
            Some(i) => Some(self.vec3(i, "NORMAL")?),
            None => None,
        };
        let idx = match gu(prim, "indices") {
            Some(i) => self
                .indices(i)
                .ok_or(format!("indices: accessor {i} does not exist"))?,
            None => (0..pos.len() as u32).collect(),
        };
        if nrm.as_ref().is_some_and(|n| n.len() != pos.len()) {
            return Err("NORMAL and POSITION have different counts".into());
        }
        if idx.len() % 3 != 0 {
            return Err("index count not a multiple of 3".into());
        }
        if idx.iter().any(|&i| i as usize >= pos.len()) {
            return Err("index out of bounds".into());
        }
        Ok((pos, nrm, idx))
    }

    /// 4x4 world matrix (column-major, like glTF) of each mesh, composed from the
    /// scenes/nodes (TRS or matrix). If a mesh is referenced by several nodes, the first one.
    /// Identity if unreferenced.
    pub fn mesh_world_matrices(&self) -> Vec<[f32; 16]> {
        let nodes = arr(&self.json, "nodes");
        let mut out: Vec<Option<[f64; 16]>> = vec![None; arr(&self.json, "meshes").len()];
        let scenes = arr(&self.json, "scenes");
        let roots: Vec<usize> = if scenes.is_empty() {
            // no scene: nodes that are nobody's children
            let kids: BTreeSet<usize> = nodes
                .iter()
                .flat_map(|n| {
                    arr(n, "children")
                        .iter()
                        .filter_map(|c| c.as_u64().map(|c| c as usize))
                })
                .collect();
            (0..nodes.len()).filter(|i| !kids.contains(i)).collect()
        } else {
            let s = scenes
                .get(gu(&self.json, "scene").unwrap_or(0))
                .unwrap_or(&scenes[0]);
            arr(s, "nodes")
                .iter()
                .filter_map(|c| c.as_u64().map(|c| c as usize))
                .collect()
        };
        // depth-first traversal, document order; `seen` guards against cycles
        let mut seen = vec![false; nodes.len()];
        let mut stack: Vec<(usize, [f64; 16])> =
            roots.into_iter().rev().map(|r| (r, IDENT)).collect();
        while let Some((i, parent)) = stack.pop() {
            if i >= nodes.len() || seen[i] {
                continue;
            }
            seen[i] = true;
            let n = &nodes[i];
            let w = mat_mul(&parent, &node_local(n));
            if let Some(slot) = gu(n, "mesh").and_then(|m| out.get_mut(m)) {
                slot.get_or_insert(w);
            }
            for c in arr(n, "children").iter().rev() {
                if let Some(c) = c.as_u64() {
                    stack.push((c as usize, w));
                }
            }
        }
        out.iter()
            .map(|m| m.unwrap_or(IDENT).map(|x| x as f32))
            .collect()
    }

    fn add_accessor(
        &mut self,
        ctype: u32,
        ty: &str,
        ncomp: usize,
        data: Vec<u8>,
        minmax: bool,
    ) -> usize {
        // keep the private table aligned with the JSON even if it was modified externally
        let n = arr(&self.json, "accessors").len();
        self.accs.resize(
            n,
            Acc {
                ctype: F32,
                ncomp: 1,
                data: Vec::new(),
                minmax: false,
            },
        );
        let count = data.len() / (comp_size(ctype).unwrap() * ncomp);
        arr_mut(&mut self.json, "accessors")
            .push(json!({"componentType": ctype, "count": count, "type": ty}));
        self.accs.push(Acc {
            ctype,
            ncomp,
            data,
            minmax,
        });
        n
    }

    fn add_f32<const N: usize>(&mut self, v: &[[f32; N]], ty: &str, minmax: bool) -> usize {
        let data = v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        self.add_accessor(F32, ty, N, data, minmax)
    }

    /// Replaces the primitive's geometry (new POSITION, NORMAL, TEXCOORD_0,
    /// TANGENT (vec4) accessors, u32 indices or u16 if possible).
    ///
    /// The primitive's other attributes (COLOR_n, TEXCOORD_1, JOINTS...) and its morph
    /// targets are removed: they had the old vertex count. Panics if the
    /// primitive does not exist.
    pub fn set_geometry(
        &mut self,
        p: PrimRef,
        pos: &[[f32; 3]],
        nrm: &[[f32; 3]],
        idx: &[u32],
        uv: Option<&[[f32; 2]]>,
        tangent: Option<&[[f32; 4]]>,
    ) {
        let mut at = serde_json::Map::new();
        at.insert("POSITION".into(), json!(self.add_f32(pos, "VEC3", true)));
        at.insert("NORMAL".into(), json!(self.add_f32(nrm, "VEC3", false)));
        if let Some(uv) = uv {
            at.insert("TEXCOORD_0".into(), json!(self.add_f32(uv, "VEC2", false)));
        }
        if let Some(t) = tangent {
            at.insert("TANGENT".into(), json!(self.add_f32(t, "VEC4", false)));
        }
        // 65535 is the u16 "primitive restart" value: max allowed index is 65534.
        // An out-of-bounds index stays u32 (no truncation) so that `validate` sees it.
        let ia = if pos.len() <= 65535 && idx.iter().all(|&i| i < 65535) {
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
        let prim = self
            .json
            .get_mut("meshes")
            .and_then(|m| m.get_mut(p.mesh))
            .and_then(|m| m.get_mut("primitives"))
            .and_then(|ps| ps.get_mut(p.prim))
            .and_then(Value::as_object_mut)
            .unwrap_or_else(|| {
                panic!(
                    "set_geometry: primitive {}/{} does not exist",
                    p.mesh, p.prim
                )
            });
        prim.insert("attributes".into(), Value::Object(at));
        prim.insert("indices".into(), json!(ia));
        prim.insert("mode".into(), json!(4));
        prim.remove("targets");
    }

    /// Adds `TEXCOORD_1` to a primitive whose geometry was just set (same vertex count).
    /// Panics if the primitive does not exist.
    pub fn set_uv1(&mut self, p: PrimRef, uv: &[[f32; 2]]) {
        let a = self.add_f32(uv, "VEC2", false);
        self.json["meshes"][p.mesh]["primitives"][p.prim]["attributes"]["TEXCOORD_1"] = json!(a);
    }

    /// Adds an embedded image (mime "image/png" or "image/jpeg") -> image index. An image with
    /// the same bytes already added (same texture on two materials) is reused.
    pub fn add_image(&mut self, data: Vec<u8>, mime: &str, name: &str) -> usize {
        if let Some(i) = self.json["images"].as_array().and_then(|imgs| {
            imgs.iter().position(|im| {
                im["mimeType"] == mime
                    && im["bufferView"]
                        .as_u64()
                        .and_then(|bv| self.blobs.get(&(bv as usize)))
                        .is_some_and(|b| *b == data)
            })
        }) {
            // shared by several materials: named after all of them (`oak+walnut_orm`)
            let old = self.json["images"][i]["name"].as_str().unwrap_or("");
            if let (Some((a, k)), Some((b, _))) = (old.rsplit_once('_'), name.rsplit_once('_')) {
                if !a.split('+').any(|x| x == b) {
                    self.json["images"][i]["name"] = json!(format!("{a}+{b}_{k}"));
                }
            }
            return i;
        }
        let views = arr_mut(&mut self.json, "bufferViews");
        views.push(json!({"buffer": 0, "byteLength": data.len()}));
        let bv = views.len() - 1;
        self.blobs.insert(bv, data);
        let mut img = json!({"bufferView": bv, "mimeType": mime});
        if !name.is_empty() {
            img["name"] = json!(name);
        }
        let imgs = arr_mut(&mut self.json, "images");
        imgs.push(img);
        imgs.len() - 1
    }

    /// Adds a sampler (same wrap S/T, mag LINEAR, min LINEAR_MIPMAP_LINEAR) -> index.
    /// Reuses an identical existing sampler.
    pub fn add_sampler(&mut self, wrap: u32) -> usize {
        self.add_sampler_filtered(wrap, false)
    }

    /// [`Self::add_sampler`], with mag NEAREST and min NEAREST_MIPMAP_LINEAR when `nearest`
    /// (crisp texels up close: pixel art, flat low-poly colours).
    pub fn add_sampler_filtered(&mut self, wrap: u32, nearest: bool) -> usize {
        self.add_sampler_st(wrap, wrap, nearest)
    }

    /// [`Self::add_sampler_filtered`] with its own wrap along S (u) and T (v).
    pub fn add_sampler_st(&mut self, wrap_s: u32, wrap_t: u32, nearest: bool) -> usize {
        let (mag, min) = if nearest {
            (NEAREST, NEAREST_MIPMAP_LINEAR)
        } else {
            (LINEAR, LINEAR_MIPMAP_LINEAR)
        };
        let s = json!({"magFilter": mag, "minFilter": min, "wrapS": wrap_s, "wrapT": wrap_t});
        let samplers = arr_mut(&mut self.json, "samplers");
        if let Some(i) = samplers.iter().position(|x| *x == s) {
            return i;
        }
        samplers.push(s);
        samplers.len() - 1
    }

    pub fn add_texture(&mut self, image: usize, sampler: usize, name: &str) -> usize {
        let mut t = json!({"source": image, "sampler": sampler});
        if !name.is_empty() {
            t["name"] = json!(name);
        }
        let texs = arr_mut(&mut self.json, "textures");
        texs.push(t);
        texs.len() - 1
    }

    /// Wires the textures into the material: baseColorTexture, metallicRoughnessTexture
    /// (ORM: G=rough, B=metal; no occlusionTexture, AO is 1), normalTexture (index, texCoord);
    /// sets baseColorFactor to [1,1,1,a] (keeps alpha), metallicFactor=1, roughnessFactor=1.
    ///
    /// Only the factors covered by an actually provided texture are reset to 1.
    /// Panics if the material does not exist.
    pub fn set_pbr_textures(
        &mut self,
        mat: usize,
        base: Option<usize>,
        orm: Option<usize>,
        normal: Option<(usize, u32)>,
    ) {
        let m = self
            .json
            .get_mut("materials")
            .and_then(|m| m.get_mut(mat))
            .and_then(Value::as_object_mut)
            .unwrap_or_else(|| panic!("set_pbr_textures: material {mat} does not exist"));
        let pbr = m.entry("pbrMetallicRoughness").or_insert_with(|| json!({}));
        if !pbr.is_object() {
            *pbr = json!({});
        }
        if let Some(b) = base {
            let alpha = pbr["baseColorFactor"][3].as_f64().unwrap_or(1.0);
            pbr["baseColorTexture"] = json!({"index": b});
            pbr["baseColorFactor"] = json!([1.0, 1.0, 1.0, alpha]);
        }
        if let Some(o) = orm {
            pbr["metallicRoughnessTexture"] = json!({"index": o});
            pbr["metallicFactor"] = json!(1.0);
            pbr["roughnessFactor"] = json!(1.0);
        }
        if let Some((n, tc)) = normal {
            let info = if tc == 0 {
                json!({"index": n})
            } else {
                json!({"index": n, "texCoord": tc})
            };
            m.insert("normalTexture".into(), info);
        }
    }

    /// Sets the roughness and metalness factors of material `mat` (no ORM map: both constant).
    pub fn set_pbr_factors(&mut self, mat: usize, rough: f32, metal: f32) {
        if let Some(m) = self.json.get_mut("materials").and_then(|m| m.get_mut(mat)) {
            let pbr = &mut m["pbrMetallicRoughness"];
            pbr["roughnessFactor"] = json!(rough.clamp(0.0, 1.0));
            pbr["metallicFactor"] = json!(metal.clamp(0.0, 1.0));
        }
    }

    /// Sets the emissive strength of material `mat` (KHR_materials_emissive_strength, used, never
    /// required), multiplying the one the script set.
    pub fn scale_emissive_strength(&mut self, mat: usize, k: f32) {
        let Some(m) = self.json.get_mut("materials").and_then(|m| m.get_mut(mat)) else {
            return;
        };
        let ext = "KHR_materials_emissive_strength";
        let s = m["extensions"][ext]["emissiveStrength"]
            .as_f64()
            .unwrap_or(1.0) as f32;
        self.set_material_extension(mat, ext, json!({ "emissiveStrength": s * k }));
    }

    /// Sets the emissive texture of material `mat`; its `emissiveFactor` (from
    /// `mat(emissive=)`) becomes the multiplier, `[1, 1, 1]` when unset or black.
    pub fn set_emissive_texture(&mut self, mat: usize, tex: usize) {
        if let Some(m) = self
            .json
            .get_mut("materials")
            .and_then(|m| m.get_mut(mat))
            .and_then(Value::as_object_mut)
        {
            let lit = m
                .get("emissiveFactor")
                .and_then(Value::as_array)
                .is_some_and(|f| f.iter().any(|x| x.as_f64().unwrap_or(0.0) > 0.0));
            if !lit {
                m.insert("emissiveFactor".into(), json!([1.0, 1.0, 1.0]));
            }
            m.insert("emissiveTexture".into(), json!({"index": tex}));
        }
    }

    /// Sets `materials[mat].extensions[ext] = value` and lists `ext` in `extensionsUsed`.
    pub fn set_material_extension(&mut self, mat: usize, ext: &str, value: Value) {
        if let Some(m) = self
            .json
            .get_mut("materials")
            .and_then(|m| m.get_mut(mat))
            .and_then(Value::as_object_mut)
        {
            let e = m.entry("extensions").or_insert_with(|| json!({}));
            if !e.is_object() {
                *e = json!({});
            }
            e[ext] = value;
        }
        let used = arr_mut(&mut self.json, "extensionsUsed");
        if !used.iter().any(|x| x.as_str() == Some(ext)) {
            used.push(json!(ext));
        }
    }

    /// Makes the clear coat of material `mat` follow its normal map (same texture, scale and
    /// transform). Does nothing without both a clear coat and a normal map.
    pub fn coat_follows_normal(&mut self, mat: usize) -> bool {
        let Some(m) = self.json.get_mut("materials").and_then(|m| m.get_mut(mat)) else {
            return false;
        };
        let Some(n) = m.get("normalTexture").cloned() else {
            return false;
        };
        match m
            .get_mut("extensions")
            .and_then(|e| e.get_mut("KHR_materials_clearcoat"))
            .and_then(Value::as_object_mut)
        {
            Some(cc) => {
                cc.insert("clearcoatNormalTexture".into(), n);
                true
            }
            None => false,
        }
    }

    /// Repeats the normal map of material `mat` `k` times per UV unit
    /// (`KHR_texture_transform`, listed in `extensionsUsed` only: a viewer without it reads the
    /// map at the colour's scale).
    pub fn set_normal_scale(&mut self, mat: usize, k: f32) {
        let Some(n) = self
            .json
            .get_mut("materials")
            .and_then(|m| m.get_mut(mat))
            .and_then(|m| m.get_mut("normalTexture"))
            .and_then(Value::as_object_mut)
        else {
            return;
        };
        let ext = "KHR_texture_transform";
        n.insert(
            "extensions".into(),
            json!({ ext: { "scale": [k, k], "texCoord": 0 } }),
        );
        let used = arr_mut(&mut self.json, "extensionsUsed");
        if !used.iter().any(|x| x.as_str() == Some(ext)) {
            used.push(json!(ext));
        }
    }

    /// Sets `alphaMode: "BLEND"` on material `mat` (its base colour texture carries alpha).
    pub fn set_alpha_blend(&mut self, mat: usize) {
        if let Some(m) = self
            .json
            .get_mut("materials")
            .and_then(|m| m.get_mut(mat))
            .and_then(Value::as_object_mut)
        {
            m.insert("alphaMode".into(), json!("BLEND"));
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut g = self.json.clone();
        // 1) purge / renumber accessors
        let (mut used, mut bad) = (BTreeSet::new(), false);
        visit_accessor_refs(&mut g, &mut |v| match v.as_u64() {
            Some(i) => {
                used.insert(i as usize);
            }
            None => bad = true,
        });
        if bad {
            return Err("non-integer accessor reference".into());
        }
        let old_accs = arr(&self.json, "accessors");
        if let Some(&i) = used
            .iter()
            .find(|&&i| i >= self.accs.len() || i >= old_accs.len())
        {
            return Err(format!("accessor {i} referenced but has no data"));
        }
        let remap: BTreeMap<usize, usize> = used
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        visit_accessor_refs(&mut g, &mut |v| {
            *v = json!(remap[&(v.as_u64().unwrap() as usize)])
        });
        let (mut idx_acc, mut attr_acc, mut pos_acc) =
            (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for m in arr(&g, "meshes") {
            for p in arr(m, "primitives") {
                idx_acc.extend(gu(p, "indices"));
                pos_acc.extend(gu(&p["attributes"], "POSITION"));
                let objs = std::iter::once(&p["attributes"]).chain(arr(p, "targets"));
                for o in objs.filter_map(Value::as_object) {
                    attr_acc.extend(o.values().filter_map(|v| v.as_u64().map(|x| x as usize)));
                }
            }
        }

        // 2) rebuild the buffer: one bufferView per accessor, 4-byte aligned
        let mut binary: Vec<u8> = Vec::new();
        let mut views: Vec<Value> = Vec::new();
        let mut push = |raw: &[u8], target: Option<u32>| -> usize {
            binary.resize(binary.len().next_multiple_of(4), 0);
            let mut v = json!({"buffer": 0, "byteOffset": binary.len(), "byteLength": raw.len()});
            if let Some(t) = target {
                v["target"] = json!(t);
            }
            binary.extend_from_slice(raw);
            views.push(v);
            views.len() - 1
        };
        let mut new_accs = Vec::new();
        for (new, &old) in used.iter().enumerate() {
            let acc = &self.accs[old];
            let mut a = old_accs[old]
                .as_object()
                .cloned()
                .ok_or(format!("accessor {old}: object expected"))?;
            let had_minmax = a.contains_key("min") || a.contains_key("max") || acc.minmax;
            for k in ["bufferView", "byteOffset", "min", "max"] {
                a.remove(k);
            }
            let cs =
                comp_size(acc.ctype).ok_or(format!("accessor {old}: unknown componentType"))?;
            let count = acc.data.len() / (cs * acc.ncomp);
            if count == 0 {
                return Err(format!(
                    "accessor {old}: empty (count = 0 forbidden in glTF)"
                ));
            }
            a.insert("count".into(), json!(count));
            let target = if idx_acc.contains(&new) {
                Some(ELEMENT_ARRAY_BUFFER)
            } else if attr_acc.contains(&new) {
                Some(ARRAY_BUFFER)
            } else {
                None
            };
            a.insert("bufferView".into(), json!(push(&acc.data, target)));
            let is_float = acc.ctype == F32;
            if is_float
                && acc
                    .data
                    .chunks_exact(4)
                    .any(|b| !read_comp(F32, b).is_finite())
            {
                return Err(format!("accessor {old}: contains NaN/inf"));
            }
            if had_minmax || pos_acc.contains(&new) {
                // exact min/max: f32 converts to f64 losslessly, integers stay integers
                let (mut lo, mut hi) = (
                    vec![f64::INFINITY; acc.ncomp],
                    vec![f64::NEG_INFINITY; acc.ncomp],
                );
                for (k, b) in acc.data.chunks_exact(cs).enumerate() {
                    let v = read_comp(acc.ctype, b);
                    lo[k % acc.ncomp] = lo[k % acc.ncomp].min(v);
                    hi[k % acc.ncomp] = hi[k % acc.ncomp].max(v);
                }
                let num = |v: &f64| {
                    if is_float {
                        json!(*v)
                    } else {
                        json!(*v as i64)
                    }
                };
                a.insert("min".into(), Value::Array(lo.iter().map(num).collect()));
                a.insert("max".into(), Value::Array(hi.iter().map(num).collect()));
            }
            new_accs.push(Value::Object(a));
        }
        // 3) blobs (images...): aligned, renumbered bufferViews
        let mut bv_remap = BTreeMap::new();
        for (&old, blob) in &self.blobs {
            if blob.is_empty() {
                return Err(format!("bufferView {old}: empty"));
            }
            bv_remap.insert(old, push(blob, None));
        }
        binary.resize(binary.len().next_multiple_of(4), 0);
        for (i, img) in arr_mut(&mut g, "images").iter_mut().enumerate() {
            if let Some(bv) = gu(img, "bufferView") {
                let new = bv_remap
                    .get(&bv)
                    .ok_or(format!("image {i}: bufferView {bv} has no data"))?;
                img["bufferView"] = json!(new);
            }
        }
        let root = g
            .as_object_mut()
            .ok_or("glTF JSON: object expected at root")?;
        // glTF forbids empty arrays: remove keys that became empty
        let mut set = |k: &str, v: Vec<Value>| {
            if v.is_empty() {
                root.remove(k);
            } else {
                root.insert(k.into(), Value::Array(v));
            }
        };
        set("accessors", new_accs);
        set("bufferViews", views);
        set(
            "buffers",
            if binary.is_empty() {
                vec![]
            } else {
                vec![json!({"byteLength": binary.len()})]
            },
        );
        if root
            .get("images")
            .and_then(Value::as_array)
            .is_some_and(|a| a.is_empty())
        {
            root.remove("images");
        }

        let mut js = serde_json::to_vec(&g).map_err(|e| e.to_string())?;
        js.resize(js.len().next_multiple_of(4), b' ');
        let total = 12
            + 8
            + js.len()
            + if binary.is_empty() {
                0
            } else {
                8 + binary.len()
            };
        let total32 = u32::try_from(total).map_err(|_| "GLB > 4 GiB")?;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&total32.to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&js);
        if !binary.is_empty() {
            out.extend_from_slice(&(binary.len() as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&binary);
        }
        Ok(out)
    }

    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        let data = self.to_bytes()?;
        std::fs::write(path, data).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Structural validation of a written GLB file: headers, chunk lengths,
/// alignment (4 bytes), bufferViews inside the buffer, accessors inside their bufferView,
/// consistent count, exact min/max present for POSITION, indices < vertex count,
/// TEXCOORD/NORMAL/TANGENT with the same count as POSITION, referenced
/// textures/images/samplers exist. Returns the list of problems (empty = OK).
pub fn validate(path: &std::path::Path) -> Vec<String> {
    match std::fs::read(path) {
        Ok(d) => validate_bytes(&d),
        Err(e) => vec![format!("cannot read: {e}")],
    }
}

/// Accessor as seen by the validator (re-read from the file, independently of `Glb`).
struct VAcc {
    ctype: u32,
    ty: String,
    ncomp: usize,
    count: usize,
    normalized: bool,
    view: Option<usize>,
    has_min: bool,
    /// flat raw values; None if unreadable
    vals: Option<Vec<f64>>,
}

pub fn validate_bytes(data: &[u8]) -> Vec<String> {
    let mut errs: Vec<String> = Vec::new();
    macro_rules! e {
        ($($t:tt)*) => { errs.push(format!($($t)*)) };
    }
    // ---- container
    if data.len() < 12 || &data[..4] != b"glTF" {
        return vec!["magic: not a GLB file".into()];
    }
    if rd32(data, 4) != 2 {
        e!("version GLB {} != 2", rd32(data, 4));
    }
    let total = rd32(data, 8) as usize;
    if total != data.len() {
        e!("header length {total} != file size {}", data.len());
    }
    if misaligned(total, 4) {
        e!("total length not a multiple of 4");
    }
    let (mut off, mut n, mut jchunk, mut bin): (usize, usize, Option<&[u8]>, Option<&[u8]>) =
        (12, 0, None, None);
    while off < data.len() {
        if off + 8 > data.len() {
            e!("chunk header truncated at byte {off}");
            break;
        }
        let (clen, ctype) = (rd32(data, off) as usize, rd32(data, off + 4));
        let end = off + 8 + clen;
        if clen % 4 != 0 {
            e!("chunk {n}: length {clen} not a multiple of 4");
        }
        if end > data.len() {
            e!("chunk {n}: past the end of the file");
            break;
        }
        let body = &data[off + 8..end];
        match (n, ctype) {
            (0, CHUNK_JSON) => jchunk = Some(body),
            (0, _) => e!("first chunk is not JSON"),
            (1, CHUNK_BIN) => bin = Some(body),
            (_, CHUNK_JSON) | (_, CHUNK_BIN) => e!("chunk {n}: duplicate or misplaced JSON/BIN"),
            _ => {}
        }
        n += 1;
        off = end + (4 - clen % 4) % 4;
    }
    let Some(jchunk) = jchunk else {
        e!("missing JSON chunk");
        return errs;
    };
    if jchunk.is_empty() {
        e!("empty JSON chunk");
    }
    let trimmed = jchunk.iter().rposition(|&b| b != b' ').map_or(0, |p| p + 1);
    if jchunk[..trimmed]
        .last()
        .is_some_and(|b| b.is_ascii_whitespace() || *b == 0)
    {
        e!("JSON chunk: padding other than spaces");
    }
    let g: Value = match serde_json::from_slice(jchunk) {
        Ok(v) => v,
        Err(err) => {
            e!("invalid JSON: {err}");
            return errs;
        }
    };
    if !g.is_object() {
        e!("JSON: object expected at root");
        return errs;
    }
    if g["asset"]["version"].as_str() != Some("2.0") {
        e!("asset.version != \"2.0\"");
    }
    for k in [
        "accessors",
        "bufferViews",
        "buffers",
        "images",
        "materials",
        "meshes",
        "nodes",
        "samplers",
        "scenes",
        "textures",
    ] {
        if let Some(v) = g.get(k) {
            match v.as_array() {
                None => e!("{k}: array expected"),
                Some(a) if a.is_empty() => e!("{k}: empty array forbidden"),
                Some(a) if a.iter().any(|x| !x.is_object()) => e!("{k}: non-object element"),
                _ => {}
            }
        }
    }
    // ---- extensions
    let ext_used: BTreeSet<&str> = arr(&g, "extensionsUsed")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for x in arr(&g, "extensionsRequired")
        .iter()
        .filter_map(Value::as_str)
    {
        if !ext_used.contains(x) {
            e!("required extension {x} missing from extensionsUsed");
        }
    }
    let mut found = BTreeSet::new();
    fn scan<'a>(v: &'a Value, found: &mut BTreeSet<&'a str>) {
        match v {
            Value::Object(o) => {
                for (k, x) in o {
                    match x.as_object() {
                        Some(e) if k == "extensions" => {
                            found.extend(e.keys().map(String::as_str));
                            e.values().for_each(|y| scan(y, found));
                        }
                        _ if k == "extras" => {}
                        _ => scan(x, found),
                    }
                }
            }
            Value::Array(a) => a.iter().for_each(|x| scan(x, found)),
            _ => {}
        }
    }
    scan(&g, &mut found);
    for x in found {
        if !ext_used.contains(x) {
            e!("extension {x} used but missing from extensionsUsed");
        }
        if x == "KHR_draco_mesh_compression" || x == "EXT_meshopt_compression" {
            e!("extension {x}: compressed geometry cannot be checked");
        }
    }
    // ---- buffer
    let buffers = arr(&g, "buffers");
    if buffers.len() > 1 {
        e!("multiple buffers (a single embedded buffer expected)");
    }
    let blen = bin.map_or(0, |b| b.len());
    let mut buf_len = 0usize;
    if let Some(b) = buffers.first() {
        if b.get("uri").is_some() {
            e!("buffers[0]: external uri (self-contained GLB expected)");
        }
        match gu(b, "byteLength") {
            None | Some(0) => e!("buffers[0].byteLength missing or zero"),
            Some(l) => {
                buf_len = l;
                if bin.is_none() {
                    e!("buffers[0] without BIN chunk");
                } else if l > blen || blen - l > 3 {
                    e!("buffers[0].byteLength {l} inconsistent with the BIN chunk ({blen})");
                }
            }
        }
    } else if bin.is_some() {
        e!("BIN chunk without buffers[0]");
    }
    let binary = &bin.unwrap_or(&[])[..buf_len.min(blen)];
    if bin.is_some_and(|b| b[binary.len()..].iter().any(|&x| x != 0)) {
        e!("BIN chunk: non-zero padding");
    }
    // ---- bufferViews
    let views = arr(&g, "bufferViews");
    let mut view_ok = vec![true; views.len()];
    for (i, v) in views.iter().enumerate() {
        if gu(v, "buffer") != Some(0) || buffers.is_empty() {
            e!("bufferView {i}: buffer does not exist");
            view_ok[i] = false;
        }
        let (o, l) = (
            gu(v, "byteOffset").unwrap_or(0),
            gu(v, "byteLength").unwrap_or(0),
        );
        if l == 0 {
            e!("bufferView {i}: byteLength missing or zero");
            view_ok[i] = false;
        }
        if o.checked_add(l).is_none_or(|end| end > binary.len()) {
            e!("bufferView {i} exceeds the buffer");
            view_ok[i] = false;
        }
        if v.get("byteStride").is_some_and(|s| {
            !s.as_u64()
                .is_some_and(|s| (4..=252).contains(&s) && s % 4 == 0)
        }) {
            e!("bufferView {i}: invalid byteStride");
        }
        if v.get("target")
            .is_some_and(|t| !matches!(t.as_u64(), Some(34962 | 34963)))
        {
            e!("bufferView {i}: invalid target");
        }
    }
    // ---- accessors
    let jaccs = arr(&g, "accessors");
    let mut accs: Vec<VAcc> = Vec::with_capacity(jaccs.len());
    for (i, a) in jaccs.iter().enumerate() {
        let ctype = gu(a, "componentType").unwrap_or(0) as u32;
        let ty = a["type"].as_str().unwrap_or("").to_string();
        let count = gu(a, "count").unwrap_or(0);
        let normalized = a["normalized"].as_bool().unwrap_or(false);
        let view = gu(a, "bufferView");
        let mut va = VAcc {
            ctype,
            ncomp: 0,
            count,
            normalized,
            view,
            has_min: false,
            vals: None,
            ty,
        };
        let (cs, nc) = (comp_size(ctype), type_ncomp(&va.ty));
        if cs.is_none() {
            e!("accessor {i}: invalid componentType {ctype}");
        }
        if nc.is_none() {
            e!("accessor {i}: invalid type {:?}", va.ty);
        }
        if count == 0 {
            e!("accessor {i}: count missing or zero");
        }
        if normalized && matches!(ctype, 5125 | 5126) {
            e!("accessor {i}: normalized on a non-normalizable type");
        }
        if a.get("sparse").is_some() {
            e!("accessor {i}: sparse not checked by this validator");
        }
        let (Some(cs), Some(nc)) = (cs, nc) else {
            accs.push(va);
            continue;
        };
        va.ncomp = nc;
        let item = cs * nc;
        let aoff = gu(a, "byteOffset").unwrap_or(0);
        match view {
            None => {
                if a.get("byteOffset").is_some() {
                    e!("accessor {i}: byteOffset without bufferView");
                }
                if a.get("sparse").is_none() {
                    va.vals = Some(vec![0.0; count.saturating_mul(nc).min(1 << 28)]);
                }
            }
            Some(bvi) => match views.get(bvi) {
                None => e!("accessor {i}: bufferView {bvi} does not exist"),
                Some(_) if !view_ok[bvi] => e!("accessor {i}: invalid bufferView {bvi}"),
                Some(v) => {
                    let (voff, vlen) = (
                        gu(v, "byteOffset").unwrap_or(0),
                        gu(v, "byteLength").unwrap_or(0),
                    );
                    let stride = gu(v, "byteStride").unwrap_or(item);
                    if misaligned(aoff, cs) || misaligned(voff + aoff, cs) {
                        e!("accessor {i} not aligned to {cs} bytes");
                    }
                    if voff % 4 != 0 {
                        e!("accessor {i}: bufferView {bvi} not aligned to 4 bytes");
                    }
                    if stride < item || misaligned(stride, cs) {
                        e!(
                            "accessor {i}: byteStride {stride} incompatible with the element ({item} bytes)"
                        );
                    } else if count > 0 {
                        let need = (count - 1)
                            .checked_mul(stride)
                            .and_then(|x| x.checked_add(item))
                            .and_then(|x| x.checked_add(aoff));
                        if need.is_none_or(|n| n > vlen) {
                            e!("accessor {i} exceeds its bufferView");
                        } else {
                            let start = voff + aoff;
                            let mut vals = Vec::with_capacity(count * nc);
                            for k in 0..count {
                                let row = &binary[start + k * stride..start + k * stride + item];
                                vals.extend(row.chunks_exact(cs).map(|b| read_comp(ctype, b)));
                            }
                            va.vals = Some(vals);
                        }
                    }
                }
            },
        }
        if va
            .vals
            .as_ref()
            .is_some_and(|vals| vals.iter().any(|v| !v.is_finite()))
        {
            e!("accessor {i} contains NaN/inf");
        }
        // min/max: paired, of length ncomp, exact
        let (mn, mx) = (a.get("min"), a.get("max"));
        va.has_min = mn.is_some() && mx.is_some();
        if mn.is_some() != mx.is_some() {
            e!("accessor {i}: min and max must go together");
        }
        for (name, bound, is_min) in [("min", mn, true), ("max", mx, false)] {
            let Some(bound) = bound else { continue };
            let Some(b) = floats(Some(bound), nc) else {
                e!("accessor {i}: {name} does not have {nc} numbers");
                continue;
            };
            let Some(vals) = va.vals.as_ref().filter(|v| !v.is_empty()) else {
                continue;
            };
            for (c, &declared) in b.iter().enumerate() {
                let col = vals.iter().skip(c).step_by(nc).copied();
                let real = if is_min {
                    col.fold(f64::INFINITY, f64::min)
                } else {
                    col.fold(f64::NEG_INFINITY, f64::max)
                };
                let declared = if ctype == F32 {
                    declared as f32 as f64
                } else {
                    declared
                };
                if declared != real {
                    e!("accessor {i}: {name}[{c}] wrong (declared {declared}, actual {real})");
                }
            }
        }
        accs.push(va);
    }
    // ---- materials / textures / images / samplers
    let (mats, texs, imgs, samps) = (
        arr(&g, "materials"),
        arr(&g, "textures"),
        arr(&g, "images"),
        arr(&g, "samplers"),
    );
    // (material, required UV sets)
    let mut mat_texcoords: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); mats.len()];
    for (i, m) in mats.iter().enumerate() {
        let name = m["name"].as_str().unwrap_or("?");
        let pbr = &m["pbrMetallicRoughness"];
        let infos = [
            ("baseColorTexture", pbr.get("baseColorTexture")),
            (
                "metallicRoughnessTexture",
                pbr.get("metallicRoughnessTexture"),
            ),
            ("normalTexture", m.get("normalTexture")),
            ("occlusionTexture", m.get("occlusionTexture")),
            ("emissiveTexture", m.get("emissiveTexture")),
        ];
        for (k, info) in infos {
            let Some(info) = info else { continue };
            match gu(info, "index") {
                Some(t) if t < texs.len() => {}
                _ => e!("material {i} ({name}): {k} -> texture does not exist"),
            }
            mat_texcoords[i].insert(gu(info, "texCoord").unwrap_or(0));
        }
        let unit = |v: f64| (0.0..=1.0).contains(&v);
        if pbr
            .get("baseColorFactor")
            .is_some_and(|f| !floats(Some(f), 4).is_some_and(|f| f.iter().all(|&x| unit(x))))
        {
            e!("material {i} ({name}): invalid baseColorFactor");
        }
        for k in ["metallicFactor", "roughnessFactor"] {
            if pbr.get(k).is_some_and(|f| !f.as_f64().is_some_and(unit)) {
                e!("material {i} ({name}): {k} outside [0,1]");
            }
        }
        if m.get("emissiveFactor")
            .is_some_and(|f| !floats(Some(f), 3).is_some_and(|f| f.iter().all(|&x| unit(x))))
        {
            e!("material {i} ({name}): invalid emissiveFactor");
        }
        if m.get("alphaMode")
            .is_some_and(|a| !matches!(a.as_str(), Some("OPAQUE" | "MASK" | "BLEND")))
        {
            e!("material {i} ({name}): invalid alphaMode");
        }
    }
    for (i, t) in texs.iter().enumerate() {
        if t.get("source")
            .is_some_and(|s| s.as_u64().is_none_or(|s| (s as usize) >= imgs.len()))
        {
            e!("texture {i}: source image does not exist");
        }
        if t.get("sampler")
            .is_some_and(|s| s.as_u64().is_none_or(|s| (s as usize) >= samps.len()))
        {
            e!("texture {i}: sampler does not exist");
        }
    }
    for (i, s) in samps.iter().enumerate() {
        let bad = |k: &str, ok: &[u64]| {
            s.get(k)
                .is_some_and(|v| !v.as_u64().is_some_and(|v| ok.contains(&v)))
        };
        if bad("magFilter", &[9728, 9729])
            || bad("minFilter", &[9728, 9729, 9984, 9985, 9986, 9987])
        {
            e!("sampler {i}: invalid filter");
        }
        if bad("wrapS", &[33071, 33648, 10497]) || bad("wrapT", &[33071, 33648, 10497]) {
            e!("sampler {i}: invalid wrap");
        }
    }
    let mut image_views = BTreeSet::new();
    for (i, img) in imgs.iter().enumerate() {
        match (img.get("uri"), gu(img, "bufferView")) {
            (Some(_), Some(_)) => e!("image {i}: both uri and bufferView"),
            (None, None) => e!("image {i}: neither uri nor bufferView"),
            (Some(_), None) => {}
            (None, Some(bv)) => {
                let Some(v) = views.get(bv).filter(|_| view_ok[bv]) else {
                    e!("image {i}: bufferView {bv} missing or invalid");
                    continue;
                };
                image_views.insert(bv);
                if v.get("target").is_some() || v.get("byteStride").is_some() {
                    e!("image {i}: bufferView with target/byteStride");
                }
                let o = gu(v, "byteOffset").unwrap_or(0);
                let bytes = &binary[o..o + gu(v, "byteLength").unwrap_or(0)];
                match img["mimeType"].as_str() {
                    Some("image/png") => {
                        if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                            e!("image {i}: signature != image/png");
                        } else if let Err(err) = crate::codec::png::decode(bytes) {
                            e!("image {i}: unreadable PNG ({err})");
                        }
                    }
                    Some("image/jpeg") => {
                        if !bytes.starts_with(b"\xff\xd8\xff") {
                            e!("image {i}: signature != image/jpeg");
                        } else if !bytes.ends_with(b"\xff\xd9") {
                            e!("image {i}: JPEG without end marker");
                        } else if let Err(err) = crate::codec::jpeg::decode(bytes) {
                            e!("image {i}: unreadable JPEG ({err})");
                        }
                    }
                    Some(other) => e!("image {i}: unsupported mimeType {other}"),
                    None => e!("image {i}: missing mimeType (required with bufferView)"),
                }
            }
        }
    }
    // ---- meshes
    let meshes = arr(&g, "meshes");
    // usage of each bufferView: (indices, attribute accessors)
    let mut view_idx = vec![false; views.len()];
    let mut view_vtx: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); views.len()];
    for (mi, m) in meshes.iter().enumerate() {
        let prims = arr(m, "primitives");
        if prims.is_empty() {
            e!("mesh {mi}: no primitive");
        }
        for (pi, p) in prims.iter().enumerate() {
            let w = format!("mesh {mi} prim {pi}");
            let mode = match p.get("mode") {
                None => 4,
                Some(v) => v.as_u64().filter(|&x| x <= 6).unwrap_or_else(|| {
                    e!("{w}: invalid mode");
                    4
                }),
            };
            let Some(at) = p
                .get("attributes")
                .and_then(Value::as_object)
                .filter(|o| !o.is_empty())
            else {
                e!("{w}: attributes missing or empty");
                continue;
            };
            let mut nvert: Option<usize> = None;
            for (sem, v) in at {
                let Some(a) = v.as_u64().and_then(|x| accs.get(x as usize)) else {
                    e!("{w}: {sem} -> accessor does not exist");
                    continue;
                };
                let ai = v.as_u64().unwrap() as usize;
                match a.view {
                    Some(bv) if bv < views.len() => {
                        view_vtx[bv].insert(ai);
                    }
                    _ => {}
                }
                match nvert {
                    None => nvert = Some(a.count),
                    Some(n) if n != a.count => {
                        e!("{w}: {sem} has {} elements, expected {n}", a.count)
                    }
                    _ => {}
                }
                let f = a.ctype == F32;
                let un = a.normalized && matches!(a.ctype, 5121 | 5123);
                let base = sem.split('_').next().unwrap_or("");
                let indexed = sem
                    .split_once('_')
                    .is_some_and(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
                let ok = match (sem.as_str(), base) {
                    ("POSITION" | "NORMAL", _) => a.ty == "VEC3" && f,
                    ("TANGENT", _) => a.ty == "VEC4" && f,
                    (_, "TEXCOORD") if indexed => a.ty == "VEC2" && (f || un),
                    (_, "COLOR") if indexed => (a.ty == "VEC3" || a.ty == "VEC4") && (f || un),
                    (_, "JOINTS") if indexed => {
                        a.ty == "VEC4" && !a.normalized && matches!(a.ctype, 5121 | 5123)
                    }
                    (_, "WEIGHTS") if indexed => a.ty == "VEC4" && (f || un),
                    _ if sem.starts_with('_') => true,
                    _ => {
                        e!("{w}: unknown attribute semantic {sem}");
                        true
                    }
                };
                if !ok {
                    e!("{w}: {sem} has invalid type ({} / {})", a.ty, a.ctype);
                }
                if sem == "POSITION" && !a.has_min {
                    e!("{w}: POSITION without min/max");
                }
                if let Some(vals) = a
                    .vals
                    .as_ref()
                    .filter(|_| ok && (sem == "NORMAL" || sem == "TANGENT"))
                {
                    let mut worst = 0.0f64;
                    let mut bad_w = false;
                    for r in vals.chunks_exact(a.ncomp) {
                        let d = ((r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() - 1.0).abs();
                        // d NaN (already reported): max() ignores it
                        worst = worst.max(d);
                        bad_w |= sem == "TANGENT" && r[3] != 1.0 && r[3] != -1.0;
                    }
                    if worst > 5e-3 {
                        e!("{w}: {sem} not unit length (deviation {worst:.4})");
                    }
                    if bad_w {
                        e!("{w}: TANGENT.w != +-1");
                    }
                }
            }
            let Some(nvert) = at
                .get("POSITION")
                .and_then(Value::as_u64)
                .and_then(|x| accs.get(x as usize))
                .map(|a| a.count)
            else {
                e!("{w}: missing POSITION");
                continue;
            };
            let mut nelem = nvert;
            if let Some(iv) = p.get("indices") {
                match iv.as_u64().and_then(|x| accs.get(x as usize)) {
                    None => e!("{w}: indices -> accessor does not exist"),
                    Some(ia) => {
                        nelem = ia.count;
                        match ia.view {
                            Some(bv) if bv < views.len() => {
                                view_idx[bv] = true;
                                if views[bv].get("byteStride").is_some() {
                                    e!("{w}: index bufferView with byteStride");
                                }
                            }
                            Some(_) => {}
                            None => e!("{w}: indices without bufferView"),
                        }
                        if ia.ty != "SCALAR"
                            || !matches!(ia.ctype, 5121 | 5123 | 5125)
                            || ia.normalized
                        {
                            e!("{w}: indices have invalid type ({} / {})", ia.ty, ia.ctype);
                        } else if let Some(vals) = &ia.vals {
                            let mx = vals.iter().copied().fold(0.0, f64::max);
                            if mx >= nvert as f64 {
                                e!("{w}: index out of bounds ({mx} >= {nvert})");
                            }
                            let restart = match ia.ctype {
                                5121 => 255.0,
                                5123 => 65535.0,
                                _ => 4294967295.0,
                            };
                            if vals.contains(&restart) {
                                e!("{w}: index = restart value");
                            }
                        }
                    }
                }
            }
            let count_ok = match mode {
                1 => nelem % 2 == 0,
                2 | 3 => nelem >= 2,
                4 => nelem % 3 == 0,
                5 | 6 => nelem >= 3,
                _ => true,
            };
            if !count_ok || nelem == 0 {
                e!("{w}: element count {nelem} incompatible with mode {mode}");
            }
            for (ti, t) in arr(p, "targets").iter().enumerate() {
                for (sem, v) in t.as_object().into_iter().flatten() {
                    match v.as_u64().and_then(|x| accs.get(x as usize)) {
                        None => e!("{w}: target {ti} {sem} -> accessor does not exist"),
                        Some(a) if a.count != nvert => {
                            e!("{w}: target {ti} {sem} has a different size")
                        }
                        _ => {}
                    }
                }
            }
            if let Some(mv) = p.get("material") {
                match mv.as_u64().map(|x| x as usize).filter(|&x| x < mats.len()) {
                    None => e!("{w}: material does not exist"),
                    Some(mat) => {
                        for tc in &mat_texcoords[mat] {
                            if !at.contains_key(&format!("TEXCOORD_{tc}")) {
                                e!(
                                    "{w}: textured material ({}) without TEXCOORD_{tc}",
                                    mats[mat]["name"].as_str().unwrap_or("?")
                                );
                            }
                        }
                        if mats[mat].get("normalTexture").is_some() && !at.contains_key("NORMAL") {
                            e!("{w}: normalTexture without NORMAL");
                        }
                    }
                }
            }
        }
    }
    for (bv, v) in views.iter().enumerate() {
        let (is_idx, nvtx) = (view_idx[bv], view_vtx[bv].len());
        if is_idx && nvtx > 0 {
            e!("bufferView {bv}: used for both indices and attributes");
        }
        if image_views.contains(&bv) && (is_idx || nvtx > 0) {
            e!("bufferView {bv}: shared between an image and geometry");
        }
        match gu(v, "target") {
            Some(34963) if nvtx > 0 => {
                e!("bufferView {bv}: target ELEMENT_ARRAY_BUFFER on attributes")
            }
            Some(34962) if is_idx => e!("bufferView {bv}: target ARRAY_BUFFER on indices"),
            _ => {}
        }
        if nvtx > 1 && v.get("byteStride").is_none() {
            e!("bufferView {bv}: byteStride required (several attribute accessors)");
        }
    }
    // ---- nodes / scenes / skins / animations
    let nodes = arr(&g, "nodes");
    let mut parent: Vec<Option<usize>> = vec![None; nodes.len()];
    for (i, nd) in nodes.iter().enumerate() {
        for (k, len) in [
            ("mesh", meshes.len()),
            ("skin", arr(&g, "skins").len()),
            ("camera", arr(&g, "cameras").len()),
        ] {
            if nd
                .get(k)
                .is_some_and(|v| v.as_u64().is_none_or(|v| (v as usize) >= len))
            {
                e!("node {i}: {k} does not exist");
            }
        }
        for c in arr(nd, "children") {
            match c
                .as_u64()
                .map(|c| c as usize)
                .filter(|&c| c < nodes.len() && c != i)
            {
                None => e!("node {i}: invalid child"),
                Some(c) if parent[c].is_some() => e!("node {c}: multiple parents"),
                Some(c) => parent[c] = Some(i),
            }
        }
        if let Some(m) = nd.get("matrix") {
            if floats(Some(m), 16).is_none() {
                e!("node {i}: invalid matrix");
            }
            if ["translation", "rotation", "scale"]
                .iter()
                .any(|k| nd.get(*k).is_some())
            {
                e!("node {i}: both matrix and TRS");
            }
        }
        for (k, len) in [("translation", 3), ("scale", 3), ("rotation", 4)] {
            if let Some(v) = nd.get(k) {
                match floats(Some(v), len) {
                    None => e!("node {i}: invalid {k}"),
                    Some(q)
                        if k == "rotation"
                            && (q.iter().map(|x| x * x).sum::<f64>().sqrt() - 1.0).abs() > 5e-3 =>
                    {
                        e!("node {i}: rotation not unit length")
                    }
                    _ => {}
                }
            }
        }
    }
    for i in 0..nodes.len() {
        let (mut cur, mut steps) = (parent[i], 0);
        while let Some(pn) = cur {
            steps += 1;
            if steps > nodes.len() {
                e!("node {i}: cycle in the hierarchy");
                break;
            }
            cur = parent[pn];
        }
    }
    let scenes = arr(&g, "scenes");
    for (i, s) in scenes.iter().enumerate() {
        for r in arr(s, "nodes") {
            match r.as_u64().map(|r| r as usize).filter(|&r| r < nodes.len()) {
                None => e!("scene {i}: node does not exist"),
                Some(r) if parent[r].is_some() => e!("scene {i}: node {r} is not a root"),
                _ => {}
            }
        }
    }
    if g.get("scene")
        .is_some_and(|s| s.as_u64().is_none_or(|s| (s as usize) >= scenes.len()))
    {
        e!("scene: scene does not exist");
    }
    let acc_ok =
        |v: Option<&Value>| v.is_none_or(|v| v.as_u64().is_some_and(|x| (x as usize) < accs.len()));
    for (i, s) in arr(&g, "skins").iter().enumerate() {
        if !acc_ok(s.get("inverseBindMatrices")) {
            e!("skin {i}: inverseBindMatrices does not exist");
        }
        if arr(s, "joints")
            .iter()
            .any(|j| j.as_u64().is_none_or(|j| (j as usize) >= nodes.len()))
        {
            e!("skin {i}: joint does not exist");
        }
    }
    for (i, an) in arr(&g, "animations").iter().enumerate() {
        for s in arr(an, "samplers") {
            if s.get("input").is_none()
                || s.get("output").is_none()
                || !acc_ok(s.get("input"))
                || !acc_ok(s.get("output"))
            {
                e!("animation {i}: sampler accessor does not exist");
            }
        }
    }
    errs
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Reference GLB for the tests that need a real file (11 materials, 14 primitives).
    /// Not in the repository: set `SCULTA_TEX_TEST_GLB` and run with `--ignored`.
    fn src() -> PathBuf {
        PathBuf::from(
            std::env::var_os("SCULTA_TEX_TEST_GLB")
                .expect("SCULTA_TEX_TEST_GLB must point at the reference GLB"),
        )
    }

    fn out(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("sculta_tex_glbcheck");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// Minimal GLB from a JSON document and a BIN chunk.
    fn glb_bytes(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut j = serde_json::to_vec(json).unwrap();
        while j.len() % 4 != 0 {
            j.push(b' ');
        }
        let mut b = bin.to_vec();
        while b.len() % 4 != 0 {
            b.push(0);
        }
        let mut d = b"glTF".to_vec();
        d.extend(2u32.to_le_bytes());
        d.extend(((12 + 8 + j.len() + 8 + b.len()) as u32).to_le_bytes());
        d.extend((j.len() as u32).to_le_bytes());
        d.extend(CHUNK_JSON.to_le_bytes());
        d.extend(j);
        d.extend((b.len() as u32).to_le_bytes());
        d.extend(CHUNK_BIN.to_le_bytes());
        d.extend(b);
        d
    }

    #[test]
    fn glb_untrusted_accessors() {
        // one triangle, 3 positions but a single normal
        let mut bin = vec![];
        for v in [
            [0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            for x in v {
                bin.extend(x.to_le_bytes());
            }
        }
        let doc = |normal_count: usize, extra: Value| {
            let mut j = json!({
                "asset": {"version": "2.0"},
                "buffers": [{"byteLength": bin.len()}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 12}
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": F32, "count": 3, "type": "VEC3",
                     "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
                    {"bufferView": 1, "componentType": F32, "count": normal_count, "type": "VEC3"}
                ],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
                "nodes": [{"mesh": 0}],
                "scenes": [{"nodes": [0]}]
            });
            if !extra.is_null() {
                j["accessors"].as_array_mut().unwrap().push(extra);
            }
            glb_bytes(&j, &bin)
        };
        let g = Glb::from_bytes(&doc(1, Value::Null)).unwrap();
        let e = g.read_primitive(g.primitives()[0]).err().unwrap();
        assert!(e.contains("NORMAL"), "{e}");
        // an accessor without bufferView may not allocate gigabytes of zeros
        let huge = json!({"componentType": F32, "count": 1u64 << 34, "type": "VEC3"});
        let e = Glb::from_bytes(&doc(1, huge)).err().unwrap();
        assert!(e.contains("count too large"), "{e}");
        let small = json!({"componentType": F32, "count": 4, "type": "VEC3"});
        assert!(Glb::from_bytes(&doc(1, small)).is_ok());
    }

    fn vertex_counts(g: &Glb) -> Vec<(usize, usize)> {
        g.primitives()
            .iter()
            .map(|&p| {
                g.read_primitive(p)
                    .map(|(pos, _, idx)| (pos.len(), idx.len()))
                    .unwrap()
            })
            .collect()
    }

    #[test]
    #[ignore = "needs SCULTA_TEX_TEST_GLB"]
    fn glb_load_lists() {
        let g = Glb::load(&src()).unwrap();
        let names = g.material_names();
        assert_eq!(names.len(), 11);
        assert_eq!(names[0], "acier_laque");
        assert_eq!(g.material_index("bouteille"), Some(1));
        assert_eq!(g.material_index("missing"), None);
        let prims = g.primitives();
        assert_eq!(prims.len(), 14);
        assert_eq!(prims[2].material, Some(1));
        let (pos, nrm, idx) = g.read_primitive(prims[0]).unwrap();
        assert_eq!((pos.len(), idx.len()), (21144, 52836));
        assert_eq!(nrm.unwrap().len(), pos.len());
        // the original file passes the validator as is
        assert_eq!(validate(&src()), Vec::<String>::new());
    }

    #[test]
    #[ignore = "needs SCULTA_TEX_TEST_GLB"]
    fn glb_world_matrices() {
        let g = Glb::load(&src()).unwrap();
        let m = g.mesh_world_matrices();
        assert_eq!(m.len(), 14);
        // mesh 1: instanced (base_shelf untransformed, then translated shelf_n) -> the first
        assert_eq!(m[1], IDENT.map(|x| x as f32));
        // TRS: translation in 12..14, 90 deg rotation about Z maps X to Y
        let h = (0.5f64).sqrt();
        let l = node_local(
            &json!({"translation": [1.0, 2.0, 3.0], "rotation": [0.0, 0.0, h, h], "scale": [2.0, 1.0, 1.0]}),
        );
        assert_eq!(&l[12..15], &[1.0, 2.0, 3.0]);
        assert!(l[0].abs() < 1e-12 && (l[1] - 2.0).abs() < 1e-12);
        let t = node_local(&json!({"translation": [5.0, 0.0, 0.0]}));
        assert_eq!(mat_mul(&t, &l)[12], 6.0);
    }

    #[test]
    #[ignore = "needs SCULTA_TEX_TEST_GLB"]
    fn glb_roundtrip() {
        let g = Glb::load(&src()).unwrap();
        let bytes = g.to_bytes().unwrap();
        let g2 = Glb::from_bytes(&bytes).unwrap();
        assert_eq!(g.material_names(), g2.material_names());
        assert_eq!(vertex_counts(&g), vertex_counts(&g2));
        for (a, b) in g.primitives().into_iter().zip(g2.primitives()) {
            let (pa, na, ia) = g.read_primitive(a).unwrap();
            let (pb, nb, ib) = g2.read_primitive(b).unwrap();
            let bits = |v: &[[f32; 3]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&pa), bits(&pb));
            assert_eq!(bits(&na.unwrap()), bits(&nb.unwrap()));
            assert_eq!(ia, ib);
        }
        assert_eq!(g.json["nodes"], g2.json["nodes"]);
        assert_eq!(g.json["materials"], g2.json["materials"]);
        // idempotence: a second roundtrip gives the same bytes
        assert_eq!(g2.to_bytes().unwrap(), bytes);
        let path = out("roundtrip.glb");
        g2.save(&path).unwrap();
        assert_eq!(validate(&path), Vec::<String>::new());
    }

    fn tiny_png() -> Vec<u8> {
        let px: Vec<u8> = (0..48).map(|i| (i * 5) as u8).collect();
        crate::util::png(4, 4, 3, &px).unwrap()
    }

    fn textured() -> Glb {
        let mut g = Glb::load(&src()).unwrap();
        let p = g.primitives()[0];
        // the material is shared: all its primitives get UVs + tangents
        for q in g
            .primitives()
            .into_iter()
            .filter(|q| q.material == p.material)
        {
            let (pos, nrm, idx) = g.read_primitive(q).unwrap();
            let uv: Vec<[f32; 2]> = pos.iter().map(|v| [v[0], v[1]]).collect();
            // dummy but unit tangent, w = +1
            let tan = vec![[1.0f32, 0.0, 0.0, 1.0]; pos.len()];
            g.set_geometry(q, &pos, nrm.as_ref().unwrap(), &idx, Some(&uv), Some(&tan));
        }
        let s = g.add_sampler(REPEAT);
        assert_eq!(g.add_sampler(REPEAT), s);
        assert_ne!(g.add_sampler(CLAMP_TO_EDGE), s);
        let img = g.add_image(tiny_png(), "image/png", "base");
        let img2 = g.add_image(tiny_png(), "image/png", "orm");
        // one image for identical bytes, named after every material sharing it
        let mut h = Glb::from_bytes(&g.to_bytes().unwrap()).unwrap();
        let a = h.add_image(vec![1, 2, 3], "image/png", "oak_orm");
        assert_eq!(h.add_image(vec![1, 2, 3], "image/png", "walnut_orm"), a);
        assert_eq!(h.add_image(vec![1, 2, 3], "image/png", "oak_orm"), a);
        assert_eq!(h.json["images"][a]["name"], "oak+walnut_orm");
        let base = g.add_texture(img, s, "base");
        let orm = g.add_texture(img2, s, "orm");
        g.json["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"][3] = json!(0.5);
        g.set_pbr_textures(1, Some(base), None, None);
        assert_eq!(
            g.json["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"],
            json!([1.0, 1.0, 1.0, 0.5])
        );
        g.json["materials"][1] = Glb::load(&src()).unwrap().json["materials"][1].clone();
        g.set_pbr_textures(p.material.unwrap(), Some(base), Some(orm), Some((base, 0)));
        g
    }

    #[test]
    #[ignore = "needs SCULTA_TEX_TEST_GLB"]
    fn glb_textured() {
        let g = textured();
        let path = out("textured.glb");
        g.save(&path).unwrap();
        assert_eq!(validate(&path), Vec::<String>::new());
        let g2 = Glb::load(&path).unwrap();
        // per edited primitive: 3 old accessors purged, 5 new ones
        let k = g
            .primitives()
            .iter()
            .filter(|q| q.material == Some(0))
            .count();
        assert!(k > 1);
        assert_eq!(
            g2.json["accessors"].as_array().unwrap().len(),
            42 - 3 * k + 5 * k
        );
        assert_eq!(g2.json["images"].as_array().unwrap().len(), 2);
        assert_eq!(g2.blobs.values().next().unwrap(), &tiny_png());
        let m = &g2.json["materials"][0];
        assert_eq!(m["pbrMetallicRoughness"]["metallicFactor"], json!(1.0));
        // AO is always 1: no occlusionTexture
        assert!(m.get("occlusionTexture").is_none());
        assert!(m["normalTexture"]["index"].is_u64());
        let prim = &g2.json["meshes"][0]["primitives"][0];
        let acc = |k: &str| &g2.json["accessors"][prim["attributes"][k].as_u64().unwrap() as usize];
        assert_eq!(acc("TEXCOORD_0")["type"], "VEC2");
        assert_eq!(acc("TANGENT")["type"], "VEC4");
        assert!(acc("POSITION")["min"].is_array());
        assert_eq!(
            g2.json["accessors"][prim["indices"].as_u64().unwrap() as usize]["componentType"],
            5123
        );
        assert_eq!(vertex_counts(&g), vertex_counts(&g2));
        // idempotence after modification
        assert_eq!(g2.to_bytes().unwrap(), std::fs::read(&path).unwrap());
    }

    /// Self-contained GLB: two boxes with two materials, exported by sculta-core.
    fn core_glb() -> Vec<u8> {
        use sculta_core::mesh::{Material, PolyMesh};
        let mut m = PolyMesh::default();
        for k in 0..2u16 {
            let mut b = sculta_core::primitives::make_box(0.5, 0.4, 0.3, 1);
            b.translate(sculta_core::math::Vec3::new(k as f64 * 2.0, 0.0, 0.0));
            b.faces.iter_mut().for_each(|f| f.mat_id = k);
            m.append_mesh(&b);
        }
        m.materials = ["metal", "wood"]
            .map(|n| Material {
                name: n.into(),
                ..Material::default()
            })
            .to_vec();
        sculta_core::export::write_glb_bytes(&m, true).unwrap()
    }

    #[test]
    fn glb_core_export_load_roundtrip_validate() {
        let data = core_glb();
        assert_eq!(validate_bytes(&data), Vec::<String>::new());
        let g = Glb::from_bytes(&data).unwrap();
        let names = g.material_names();
        assert!(names.iter().any(|n| n == "metal") && names.iter().any(|n| n == "wood"));
        assert_eq!(g.material_index("missing"), None);
        let prims = g.primitives();
        assert!(!prims.is_empty());
        for &p in &prims {
            let (pos, nrm, idx) = g.read_primitive(p).unwrap();
            assert!(!pos.is_empty() && idx.len() % 3 == 0);
            assert_eq!(nrm.unwrap().len(), pos.len());
        }
        // roundtrip: same geometry and materials, then stable bytes
        let bytes = g.to_bytes().unwrap();
        let g2 = Glb::from_bytes(&bytes).unwrap();
        assert_eq!(g.material_names(), g2.material_names());
        assert_eq!(vertex_counts(&g), vertex_counts(&g2));
        assert_eq!(g.json["materials"], g2.json["materials"]);
        assert_eq!(g2.to_bytes().unwrap(), bytes);
        assert_eq!(validate_bytes(&bytes), Vec::<String>::new());

        // textured: UVs + tangents, a sampler, images, textures; still valid and stable
        let mut g = g2;
        for q in g.primitives() {
            let (pos, nrm, idx) = g.read_primitive(q).unwrap();
            let uv: Vec<[f32; 2]> = pos.iter().map(|v| [v[0], v[1]]).collect();
            let tan = vec![[1.0f32, 0.0, 0.0, 1.0]; pos.len()];
            g.set_geometry(q, &pos, nrm.as_ref().unwrap(), &idx, Some(&uv), Some(&tan));
        }
        let s = g.add_sampler(REPEAT);
        assert_eq!(g.add_sampler(REPEAT), s);
        let ib = g.add_image(tiny_png(), "image/png", "base");
        let base = g.add_texture(ib, s, "base");
        let io = g.add_image(tiny_png(), "image/png", "orm");
        let orm = g.add_texture(io, s, "orm");
        g.set_pbr_textures(0, Some(base), Some(orm), Some((base, 0)));
        g.set_alpha_blend(1);
        let good = g.to_bytes().unwrap();
        assert_eq!(validate_bytes(&good), Vec::<String>::new());
        let g3 = Glb::from_bytes(&good).unwrap();
        assert_eq!(g3.to_bytes().unwrap(), good);
        assert_eq!(g3.json["materials"][1]["alphaMode"], "BLEND");
        let m = &g3.json["materials"][0];
        // AO is always 1: no occlusionTexture
        assert!(m.get("occlusionTexture").is_none());
        let prim = &g3.json["meshes"][0]["primitives"][0];
        let acc = |k: &str| &g3.json["accessors"][prim["attributes"][k].as_u64().unwrap() as usize];
        assert_eq!(acc("TEXCOORD_0")["type"], "VEC2");
        assert_eq!(acc("TANGENT")["type"], "VEC4");

        // the validator detects broken data: NaN position, corrupted image, truncated file
        let bin0 = 20 + rd32(&good, 12) as usize + 8;
        let view_off = |bv: usize| {
            bin0 + g3.json["bufferViews"][bv]["byteOffset"]
                .as_u64()
                .unwrap_or(0) as usize
        };
        let has = |d: &[u8], what: &str| {
            let errs = validate_bytes(d);
            assert!(
                errs.iter().any(|x| x.contains(what)),
                "expected {what:?}, got {errs:?}"
            );
        };
        let pa = &g3.json["accessors"][prim["attributes"]["POSITION"].as_u64().unwrap() as usize];
        let o = view_off(pa["bufferView"].as_u64().unwrap() as usize)
            + pa["byteOffset"].as_u64().unwrap_or(0) as usize;
        let mut d = good.clone();
        d[o..o + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        has(&d, "NaN/inf");
        let mut d = good.clone();
        let o = view_off(g3.json["images"][0]["bufferView"].as_u64().unwrap() as usize);
        d[o] = 0;
        has(&d, "signature != image/png");
        has(&good[..good.len() - 4], "file size");
    }

    /// The validator must actually detect broken files.
    #[test]
    #[ignore = "needs SCULTA_TEX_TEST_GLB"]
    fn glb_validate_detects() {
        let good = textured().to_bytes().unwrap();
        assert!(validate_bytes(&good).is_empty());
        let has = |d: &[u8], what: &str| {
            let errs = validate_bytes(d);
            assert!(
                errs.iter().any(|x| x.contains(what)),
                "expected {what:?}, got {errs:?}"
            );
        };
        let bin0 = 20 + rd32(&good, 12) as usize + 8;
        let g = Glb::from_bytes(&good).unwrap();
        let view_off = |acc: usize| {
            let bv = g.json["accessors"][acc]["bufferView"].as_u64().unwrap() as usize;
            bin0 + g.json["bufferViews"][bv]["byteOffset"].as_u64().unwrap() as usize
        };
        let prim = &g.json["meshes"][0]["primitives"][0];
        let at = |k: &str| prim["attributes"][k].as_u64().unwrap() as usize;
        // modified position -> wrong max
        let mut d = good.clone();
        let o = view_off(at("POSITION"));
        d[o..o + 4].copy_from_slice(&1000f32.to_le_bytes());
        has(&d, "max[0] wrong");
        // NaN
        d[o..o + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        has(&d, "NaN/inf");
        // out-of-bounds index, then restart value
        let mut d = good.clone();
        let o = view_off(prim["indices"].as_u64().unwrap() as usize);
        d[o..o + 2].copy_from_slice(&60000u16.to_le_bytes());
        has(&d, "index out of bounds");
        d[o..o + 2].copy_from_slice(&65535u16.to_le_bytes());
        has(&d, "restart");
        // non-unit normal, tangent w = 0
        let mut d = good.clone();
        let o = view_off(at("NORMAL"));
        d[o..o + 12].copy_from_slice(&[0u8; 12]);
        has(&d, "NORMAL not unit length");
        let o = view_off(at("TANGENT"));
        d[o + 12..o + 16].copy_from_slice(&0f32.to_le_bytes());
        has(&d, "TANGENT.w");
        // corrupted image
        let mut d = good.clone();
        let bv = g.json["images"][0]["bufferView"].as_u64().unwrap() as usize;
        let o = bin0 + g.json["bufferViews"][bv]["byteOffset"].as_u64().unwrap() as usize;
        d[o] = 0;
        has(&d, "signature != image/png");
        // container: truncated file, wrong header length
        has(&good[..good.len() - 4], "file size");
        let mut d = good.clone();
        d[8..12].copy_from_slice(&((good.len() + 4) as u32).to_le_bytes());
        has(&d, "header length");
        // altered JSON: broken references, inconsistent attributes
        let rebuild = |edit: &dyn Fn(&mut Value)| {
            let mut j = g.json.clone();
            edit(&mut j);
            let mut js = serde_json::to_vec(&j).unwrap();
            js.resize(js.len().next_multiple_of(4), b' ');
            let bin = &good[bin0 - 8..];
            let mut d = b"glTF".to_vec();
            d.extend_from_slice(&2u32.to_le_bytes());
            d.extend_from_slice(&((20 + js.len() + bin.len()) as u32).to_le_bytes());
            d.extend_from_slice(&(js.len() as u32).to_le_bytes());
            d.extend_from_slice(&CHUNK_JSON.to_le_bytes());
            d.extend_from_slice(&js);
            d.extend_from_slice(bin);
            d
        };
        assert!(validate_bytes(&rebuild(&|_| {})).is_empty());
        has(
            &rebuild(&|j| j["textures"][0]["source"] = json!(9)),
            "source image does not exist",
        );
        has(
            &rebuild(&|j| j["textures"][0]["sampler"] = json!(9)),
            "sampler does not exist",
        );
        has(
            &rebuild(&|j| j["materials"][0]["normalTexture"]["index"] = json!(9)),
            "texture does not exist",
        );
        has(
            &rebuild(&|j| j["meshes"][0]["primitives"][0]["material"] = json!(99)),
            "material does not exist",
        );
        has(
            &rebuild(&|j| {
                drop(
                    j["meshes"][0]["primitives"][0]["attributes"]
                        .as_object_mut()
                        .unwrap()
                        .remove("TEXCOORD_0"),
                )
            }),
            "without TEXCOORD_0",
        );
        has(
            &rebuild(&|j| j["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(3)),
            "elements, expected",
        );
        has(
            &rebuild(&|j| {
                drop(
                    j["accessors"][at("POSITION")]
                        .as_object_mut()
                        .unwrap()
                        .remove("min"),
                )
            }),
            "POSITION without min/max",
        );
        has(
            &rebuild(&|j| j["accessors"][0]["count"] = json!(100_000_000)),
            "exceeds its bufferView",
        );
        has(
            &rebuild(&|j| j["bufferViews"][0]["byteLength"] = json!(1_000_000_000)),
            "exceeds the buffer",
        );
        has(
            &rebuild(&|j| {
                j["bufferViews"][3]["byteOffset"] =
                    json!(j["bufferViews"][3]["byteOffset"].as_u64().unwrap() + 1)
            }),
            "not aligned",
        );
        has(
            &rebuild(&|j| j["samplers"][0]["wrapS"] = json!(1)),
            "invalid wrap",
        );
        has(
            &rebuild(&|j| j["nodes"][0]["mesh"] = json!(99)),
            "mesh does not exist",
        );
        has(
            &rebuild(&|j| j["buffers"][0]["byteLength"] = json!(8)),
            "inconsistent with the BIN chunk",
        );
        // loading: clean errors, no panic
        assert!(Glb::from_bytes(b"nope").is_err());
        assert!(Glb::from_bytes(&good[..good.len() / 2]).is_err());
        assert!(Glb::from_bytes(&rebuild(
            &|j| j["accessors"][0]["count"] = json!(100_000_000)
        ))
        .is_err());
        assert!(Glb::from_bytes(&rebuild(
            &|j| j["extensionsRequired"] = json!(["KHR_draco_mesh_compression"])
        ))
        .is_err());
    }
}
