//! Pure-Rust glTF 2.0 rigged mesh loader, FK/LBS animation evaluator, skinning forensics,
//! and in-memory multi-frame BVH contact & clay-render diagnostics.
//!
//! Designed with zero external dependencies beyond `sculta-core`'s existing crate set so
//! animated characters, creatures, and attached props (weapons/equipment) can be audited
//! natively without temporary `.obj` exports or Blender subprocesses.

use crate::math::{Aabb, Vec3};
use crate::mesh::{Material, PolyMesh};
use crate::spatial::{classify_tri_bvh_detailed, ContactKind, IntersectionDetail, TriBvh};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

const MAX_RIG_GLB_BYTES: usize = 64 * 1024 * 1024;
const MAX_RIG_VERTS: usize = 500_000;
const MAX_RIG_TRIS: usize = 500_000;
const MAX_RIG_NODES: usize = 4_096;

pub type Mat4 = [[f64; 4]; 4];

#[inline]
fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

#[inline]
fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][0] * b[0][c]
                + a[r][1] * b[1][c]
                + a[r][2] * b[2][c]
                + a[r][3] * b[3][c];
        }
    }
    out
}

#[inline]
fn mat4_transform_pt(m: &Mat4, p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

#[inline]
fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-12 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Shortest-arc spherical linear interpolation for glTF `[x, y, z, w]` quaternions.
fn quat_slerp(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    let qa = quat_normalize(a);
    let mut qb = quat_normalize(b);
    let mut dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if dot < 0.0 {
        dot = -dot;
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
    }
    if dot > 0.9995 {
        return quat_normalize([
            qa[0] + (qb[0] - qa[0]) * t,
            qa[1] + (qb[1] - qa[1]) * t,
            qa[2] + (qb[2] - qa[2]) * t,
            qa[3] + (qb[3] - qa[3]) * t,
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_theta = theta.sin();
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    quat_normalize([
        qa[0] * wa + qb[0] * wb,
        qa[1] * wa + qb[1] * wb,
        qa[2] * wa + qb[2] * wb,
        qa[3] * wa + qb[3] * wb,
    ])
}

fn trs_matrix(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> Mat4 {
    let [qx, qy, qz, qw] = quat_normalize(q);
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    let r01 = 2.0 * (qx * qy - qz * qw);
    let r02 = 2.0 * (qx * qz + qy * qw);
    let r10 = 2.0 * (qx * qy + qz * qw);
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    let r12 = 2.0 * (qy * qz - qx * qw);
    let r20 = 2.0 * (qx * qz - qy * qw);
    let r21 = 2.0 * (qy * qz + qx * qw);
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    [
        [r00 * s[0], r01 * s[1], r02 * s[2], t[0]],
        [r10 * s[0], r11 * s[1], r12 * s[2], t[1]],
        [r20 * s[0], r21 * s[1], r22 * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

#[inline]
fn yup_to_zup(p: Vec3) -> Vec3 {
    Vec3::new(p.x, -p.z, p.y)
}

#[inline]
fn maybe_yup(p: Vec3, convert_yup: bool) -> Vec3 {
    if convert_yup { yup_to_zup(p) } else { p }
}

/// Scene-graph node decoded from a glTF 2.0 `.glb`.
#[derive(Debug, Clone)]
pub struct RigNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub rest_translation: [f64; 3],
    pub rest_rotation: [f64; 4],
    pub rest_scale: [f64; 3],
    pub rest_matrix: Option<Mat4>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

/// glTF 2.0 skin binding (`joints` + `inverseBindMatrices`).
#[derive(Debug, Clone)]
pub struct RigSkin {
    pub name: String,
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
    pub skeleton: Option<usize>,
}

/// Flattened triangle primitive belonging to one scene mesh node.
#[derive(Debug, Clone)]
pub struct RigPrimitive {
    pub node_idx: usize,
    pub skin_idx: Option<usize>,
    pub vert_start: usize,
    pub vert_count: usize,
    pub tri_start: usize,
    pub tri_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimTargetPath {
    Translation,
    Rotation,
    Scale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimInterpolation {
    Linear,
    Step,
    CubicSpline,
}

/// One animated TRS channel targeting a node in [`RiggedAsset::nodes`].
#[derive(Debug, Clone)]
pub struct AnimChannel {
    pub target_node: usize,
    pub path: AnimTargetPath,
    pub interpolation: AnimInterpolation,
    pub times: Vec<f64>,
    pub values: Vec<f64>,
}

/// Named animation clip decoded from a glTF 2.0 `.glb`.
#[derive(Debug, Clone)]
pub struct RigClip {
    pub name: String,
    pub duration: f64,
    pub keyframe_times: Vec<f64>,
    pub channels: Vec<AnimChannel>,
}

/// Complete rigged, skinned, and animated glTF 2.0 asset loaded in memory.
#[derive(Debug, Clone)]
pub struct RiggedAsset {
    pub name: String,
    pub nodes: Vec<RigNode>,
    pub topo_order: Vec<usize>,
    pub skins: Vec<RigSkin>,
    pub primitives: Vec<RigPrimitive>,
    /// Rest-pose vertex positions in native glTF space (preserving UV-split vertices).
    pub positions: Vec<Vec3>,
    /// Per-vertex skin joint indices into the primitive's `RigSkin::joints` (`[0; 4]` if unskinned).
    pub joints: Vec<[u16; 4]>,
    /// Per-vertex skin weights (`[0.0; 4]` if unskinned).
    pub weights: Vec<[f64; 4]>,
    /// Triangle index triples into `positions` (winding corrected for negative-det static nodes).
    pub triangles: Vec<[usize; 3]>,
    /// Maps each raw vertex index to its coincident-position welded vertex ID.
    pub weld_of: Vec<usize>,
    /// Coincident-position vertex groups (for UV-seam weight spread and welded 1-ring adjacency).
    pub weld_groups: Vec<Vec<usize>>,
    pub clips: Vec<RigClip>,
}

struct AccessorLayout<'a> {
    bytes: &'a [u8],
    count: usize,
    stride: usize,
    component_type: u64,
    normalized: bool,
    lanes: usize,
    comp_size: usize,
}

fn accessor_layout<'a>(
    accessors: &[Value],
    views: &[Value],
    bin: &'a [u8],
    acc_idx: usize,
    expected_lanes: usize,
) -> Result<AccessorLayout<'a>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("GLB accessor {acc_idx} out of bounds"))?;
    if acc.get("sparse").is_some() {
        return Err(format!("GLB sparse accessor {acc_idx} is unsupported"));
    }
    let bv_idx = acc
        .get("bufferView")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing bufferView"))?;
    let bv = views
        .get(bv_idx)
        .ok_or_else(|| format!("GLB bufferView {bv_idx} out of bounds"))?;
    if bv.get("buffer").and_then(Value::as_u64).unwrap_or(0) != 0 {
        return Err(format!("GLB external buffer in bufferView {bv_idx} is unsupported"));
    }
    let count = acc
        .get("count")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("GLB accessor {acc_idx} invalid count"))?;
    let component_type = acc
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing componentType"))?;
    let normalized = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
    let lanes = match acc.get("type").and_then(Value::as_str) {
        Some("SCALAR") => 1,
        Some("VEC2") => 2,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        Some("MAT4") => 16,
        other => return Err(format!("GLB accessor {acc_idx} unsupported type {other:?}")),
    };
    if expected_lanes > 0 && lanes != expected_lanes {
        return Err(format!(
            "GLB accessor {acc_idx} expected {expected_lanes} lanes, got {lanes}"
        ));
    }
    let comp_size = match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        other => return Err(format!("GLB accessor {acc_idx} unsupported componentType {other}")),
    };
    let elem_size = lanes
        .checked_mul(comp_size)
        .ok_or("GLB accessor element size overflow")?;
    let bv_off = bv
        .get("byteOffset")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let bv_len = bv
        .get("byteLength")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("GLB bufferView {bv_idx} missing byteLength"))?;
    let acc_off = acc
        .get("byteOffset")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let stride = bv
        .get("byteStride")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(elem_size);
    if stride < elem_size {
        return Err(format!("GLB accessor {acc_idx} byteStride smaller than element size"));
    }
    let view_end = bv_off
        .checked_add(bv_len)
        .ok_or("GLB bufferView length overflow")?;
    let view_bytes = bin
        .get(bv_off..view_end)
        .ok_or_else(|| format!("GLB bufferView {bv_idx} out of bounds"))?;
    if count > 0 {
        let span = (count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(elem_size))
            .and_then(|n| n.checked_add(acc_off));
        if span.is_none_or(|end| end > view_bytes.len()) {
            return Err(format!("GLB accessor {acc_idx} slice out of bounds"));
        }
    }
    Ok(AccessorLayout {
        bytes: &view_bytes[acc_off..],
        count,
        stride,
        component_type,
        normalized,
        lanes,
        comp_size,
    })
}

fn decode_component_f64(raw: &[u8], component_type: u64, normalized: bool) -> Result<f64, String> {
    let val = match component_type {
        5126 => f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        5120 => {
            let v = f64::from(raw[0] as i8);
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5121 => {
            let v = f64::from(raw[0]);
            if normalized { v / 255.0 } else { v }
        }
        5122 => {
            let v = f64::from(i16::from_le_bytes([raw[0], raw[1]]));
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        5123 => {
            let v = f64::from(u16::from_le_bytes([raw[0], raw[1]]));
            if normalized { v / 65535.0 } else { v }
        }
        5125 => f64::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        other => return Err(format!("GLB unsupported componentType {other}")),
    };
    if !val.is_finite() {
        return Err("GLB accessor contains non-finite value".into());
    }
    Ok(val)
}

fn read_f64_flat(
    accessors: &[Value],
    views: &[Value],
    bin: &[u8],
    acc_idx: usize,
    expected_lanes: usize,
    force_norm_ints: bool,
) -> Result<(usize, Vec<f64>), String> {
    let lay = accessor_layout(accessors, views, bin, acc_idx, expected_lanes)?;
    let norm = lay.normalized || (force_norm_ints && lay.component_type != 5126);
    let mut out = Vec::with_capacity(lay.count * lay.lanes);
    for i in 0..lay.count {
        let row = &lay.bytes[i * lay.stride..];
        for k in 0..lay.lanes {
            let raw = &row[k * lay.comp_size..];
            out.push(decode_component_f64(raw, lay.component_type, norm)?);
        }
    }
    Ok((lay.count, out))
}

fn read_joints_u16(
    accessors: &[Value],
    views: &[Value],
    bin: &[u8],
    acc_idx: usize,
) -> Result<Vec<[u16; 4]>, String> {
    let lay = accessor_layout(accessors, views, bin, acc_idx, 4)?;
    let mut out = Vec::with_capacity(lay.count);
    for i in 0..lay.count {
        let row = &lay.bytes[i * lay.stride..];
        let mut js = [0u16; 4];
        for (k, slot) in js.iter_mut().enumerate() {
            let raw = &row[k * lay.comp_size..];
            *slot = match lay.component_type {
                5121 => u16::from(raw[0]),
                5123 => u16::from_le_bytes([raw[0], raw[1]]),
                other => return Err(format!("GLB unsupported JOINTS_0 componentType {other}")),
            };
        }
        out.push(js);
    }
    Ok(out)
}

fn read_indices_usize(
    accessors: &[Value],
    views: &[Value],
    bin: &[u8],
    acc_idx: usize,
) -> Result<Vec<usize>, String> {
    let lay = accessor_layout(accessors, views, bin, acc_idx, 1)?;
    let mut out = Vec::with_capacity(lay.count);
    for i in 0..lay.count {
        let raw = &lay.bytes[i * lay.stride..];
        let idx = match lay.component_type {
            5121 => raw[0] as usize,
            5123 => u16::from_le_bytes([raw[0], raw[1]]) as usize,
            5125 => u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize,
            other => return Err(format!("GLB unsupported index componentType {other}")),
        };
        out.push(idx);
    }
    Ok(out)
}

fn decode_node_matrix(arr: &[Value]) -> Option<Mat4> {
    if arr.len() != 16 {
        return None;
    }
    let mut m = mat4_identity();
    for c in 0..4 {
        for r in 0..4 {
            let v = arr[c * 4 + r].as_f64()?;
            if !v.is_finite() {
                return None;
            }
            m[r][c] = v;
        }
    }
    Some(m)
}

fn mat4_det3(m: &Mat4) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn weld_quant_from_aabb(bb: &Aabb) -> f64 {
    if !bb.is_valid() {
        return 1e4;
    }
    let extent = bb.size().len();
    if !extent.is_finite() || extent <= 0.0 {
        return 1e4;
    }
    let scale = extent.clamp(1e-12, 10.0);
    (1e4 / scale).clamp(1e3, 1e10)
}

impl RiggedAsset {
    /// Load a rigged and/or animated glTF 2.0 `.glb` file from disk.
    pub fn from_glb_file(path: &Path) -> Result<Self, String> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut bytes = Vec::new();
        file.take(MAX_RIG_GLB_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        Self::from_glb_bytes(&bytes, name)
    }

    /// Parse a rigged and/or animated glTF 2.0 binary `.glb` from raw bytes.
    pub fn from_glb_bytes(bytes: &[u8], name: impl Into<String>) -> Result<Self, String> {
        if bytes.len() < 20 {
            return Err("GLB too short".into());
        }
        if bytes.len() > MAX_RIG_GLB_BYTES {
            return Err(format!("GLB exceeds max size ({MAX_RIG_GLB_BYTES} bytes)"));
        }
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != 0x4654_6C67 {
            return Err("GLB invalid magic header (expected 'glTF')".into());
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != 2 {
            return Err(format!("unsupported GLB version {version} (expected 2)"));
        }
        let mut off = 12usize;
        let mut json_slice: Option<&[u8]> = None;
        let mut bin_slice: Option<&[u8]> = None;
        while bytes.len().saturating_sub(off) >= 8 {
            let clen =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as usize;
            let ctype = u32::from_le_bytes([
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            off += 8;
            let end = off.checked_add(clen).ok_or("GLB chunk length overflow")?;
            if end > bytes.len() {
                return Err("GLB chunk length out of bounds".into());
            }
            let chunk = &bytes[off..end];
            if ctype == 0x4E4F_534A {
                json_slice = Some(chunk);
            } else if ctype == 0x004E_4942 {
                bin_slice = Some(chunk);
            }
            off = end;
        }
        let json_bytes = json_slice.ok_or("GLB missing JSON chunk")?;
        let bin = bin_slice.unwrap_or(&[]);
        let gltf: Value =
            serde_json::from_slice(json_bytes).map_err(|e| format!("GLB JSON parse: {e}"))?;

        let accessors = gltf
            .get("accessors")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let views = gltf
            .get("bufferViews")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let meshes_arr = gltf
            .get("meshes")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let nodes_arr = gltf
            .get("nodes")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if nodes_arr.len() > MAX_RIG_NODES {
            return Err(format!("GLB node count ({}) exceeds budget ({MAX_RIG_NODES})", nodes_arr.len()));
        }

        // 1. Parse nodes & parent-child topology
        let mut nodes: Vec<RigNode> = Vec::with_capacity(nodes_arr.len());
        for (idx, n) in nodes_arr.iter().enumerate() {
            let nname = n
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("node_{idx}"));
            let rest_matrix = n
                .get("matrix")
                .and_then(Value::as_array)
                .and_then(|a| decode_node_matrix(a));
            let rest_translation = n
                .get("translation")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(0.0),
                        a[2].as_f64().unwrap_or(0.0),
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            let rest_rotation = n
                .get("rotation")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 4)
                .map(|a| {
                    quat_normalize([
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(0.0),
                        a[2].as_f64().unwrap_or(0.0),
                        a[3].as_f64().unwrap_or(1.0),
                    ])
                })
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let rest_scale = n
                .get("scale")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(1.0),
                        a[1].as_f64().unwrap_or(1.0),
                        a[2].as_f64().unwrap_or(1.0),
                    ]
                })
                .unwrap_or([1.0, 1.0, 1.0]);
            let children: Vec<usize> = n
                .get("children")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
                        .filter(|&ci| ci < nodes_arr.len())
                        .collect()
                })
                .unwrap_or_default();
            let mesh = n
                .get("mesh")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok());
            let skin = n
                .get("skin")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok());
            nodes.push(RigNode {
                name: nname,
                parent: None,
                children,
                rest_translation,
                rest_rotation,
                rest_scale,
                rest_matrix,
                mesh,
                skin,
            });
        }
        for pi in 0..nodes.len() {
            let children = nodes[pi].children.clone();
            for ci in children {
                if nodes[ci].parent.is_none() {
                    nodes[ci].parent = Some(pi);
                }
            }
        }
        // Topological order from roots (with visited guard against malformed cycles)
        let mut topo_order = Vec::with_capacity(nodes.len());
        let mut visited = vec![false; nodes.len()];
        let mut stack: Vec<usize> = Vec::new();
        for ni in (0..nodes.len()).rev() {
            if nodes[ni].parent.is_none() {
                stack.push(ni);
            }
        }
        while let Some(ni) = stack.pop() {
            if visited[ni] {
                continue;
            }
            visited[ni] = true;
            topo_order.push(ni);
            for &ci in nodes[ni].children.iter().rev() {
                if !visited[ci] {
                    stack.push(ci);
                }
            }
        }
        for (ni, &seen) in visited.iter().enumerate() {
            if !seen {
                topo_order.push(ni);
            }
        }

        // 2. Parse skins
        let mut skins: Vec<RigSkin> = Vec::new();
        if let Some(skins_arr) = gltf.get("skins").and_then(Value::as_array) {
            for (si, s) in skins_arr.iter().enumerate() {
                let sname = s
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let joints: Vec<usize> = s
                    .get("joints")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("GLB skin {si} missing joints"))?
                    .iter()
                    .map(|v| {
                        let ji = v
                            .as_u64()
                            .and_then(|x| usize::try_from(x).ok())
                            .ok_or_else(|| format!("GLB skin {si} invalid joint index"))?;
                        if ji >= nodes.len() {
                            return Err(format!("GLB skin {si} joint {ji} out of bounds"));
                        }
                        Ok(ji)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let inverse_bind_matrices = if let Some(ibm_acc) = s
                    .get("inverseBindMatrices")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    let (cnt, flat) = read_f64_flat(accessors, views, bin, ibm_acc, 16, false)?;
                    if cnt < joints.len() {
                        return Err(format!(
                            "GLB skin {si} inverseBindMatrices count ({cnt}) < joints ({})",
                            joints.len()
                        ));
                    }
                    let mut mats = Vec::with_capacity(joints.len());
                    for j in 0..joints.len() {
                        let base = j * 16;
                        let mut m = mat4_identity();
                        for c in 0..4 {
                            for r in 0..4 {
                                m[r][c] = flat[base + c * 4 + r];
                            }
                        }
                        mats.push(m);
                    }
                    mats
                } else {
                    vec![mat4_identity(); joints.len()]
                };
                let skeleton = s
                    .get("skeleton")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&i| i < nodes.len());
                skins.push(RigSkin {
                    name: if sname.is_empty() { format!("skin_{si}") } else { sname },
                    joints,
                    inverse_bind_matrices,
                    skeleton,
                });
            }
        }

        // 3. Collect mesh primitives from active scene (or all nodes with meshes)
        let active_scene_idx = gltf.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        let scene_node_set: Option<HashSet<usize>> = gltf
            .get("scenes")
            .and_then(Value::as_array)
            .and_then(|arr| arr.get(active_scene_idx).or_else(|| arr.first()))
            .and_then(|sc| sc.get("nodes"))
            .and_then(Value::as_array)
            .map(|roots| {
                let mut set = HashSet::new();
                let mut st: Vec<usize> = roots
                    .iter()
                    .filter_map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
                    .filter(|&ri| ri < nodes.len())
                    .collect();
                while let Some(ni) = st.pop() {
                    if set.insert(ni) {
                        for &ci in &nodes[ni].children {
                            st.push(ci);
                        }
                    }
                }
                set
            });

        // Compute rest world transforms once to detect mirrored rigid nodes
        let mut rest_world = vec![mat4_identity(); nodes.len()];
        for &ni in &topo_order {
            let local = nodes[ni].rest_matrix.unwrap_or_else(|| {
                trs_matrix(
                    nodes[ni].rest_translation,
                    nodes[ni].rest_rotation,
                    nodes[ni].rest_scale,
                )
            });
            rest_world[ni] = match nodes[ni].parent {
                Some(p) => mat4_mul(&rest_world[p], &local),
                None => local,
            };
        }

        let mut primitives: Vec<RigPrimitive> = Vec::new();
        let mut positions: Vec<Vec3> = Vec::new();
        let mut joints_attr: Vec<[u16; 4]> = Vec::new();
        let mut weights_attr: Vec<[f64; 4]> = Vec::new();
        let mut triangles: Vec<[usize; 3]> = Vec::new();

        for &ni in &topo_order {
            if let Some(ref active) = scene_node_set {
                if !active.contains(&ni) {
                    continue;
                }
            }
            let Some(mesh_idx) = nodes[ni].mesh else {
                continue;
            };
            let Some(mobj) = meshes_arr.get(mesh_idx) else {
                continue;
            };
            let Some(prims) = mobj.get("primitives").and_then(Value::as_array) else {
                continue;
            };
            let skin_idx = nodes[ni].skin.filter(|&si| si < skins.len());
            let flip_winding = skin_idx.is_none() && mat4_det3(&rest_world[ni]) < 0.0;

            for prim in prims {
                let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
                if mode != 4 {
                    continue;
                }
                let Some(attrs) = prim.get("attributes") else {
                    continue;
                };
                let Some(pos_acc) = attrs
                    .get("POSITION")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                else {
                    continue;
                };
                let (vcount, pos_flat) = read_f64_flat(accessors, views, bin, pos_acc, 3, false)?;
                if positions.len() + vcount > MAX_RIG_VERTS {
                    return Err(format!("GLB vertex count exceeds budget ({MAX_RIG_VERTS})"));
                }
                let vert_start = positions.len();
                for k in 0..vcount {
                    positions.push(Vec3::new(
                        pos_flat[k * 3],
                        pos_flat[k * 3 + 1],
                        pos_flat[k * 3 + 2],
                    ));
                }

                let prim_skin = if let (Some(si), Some(j_acc), Some(w_acc)) = (
                    skin_idx,
                    attrs
                        .get("JOINTS_0")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok()),
                    attrs
                        .get("WEIGHTS_0")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok()),
                ) {
                    let js = read_joints_u16(accessors, views, bin, j_acc)?;
                    let (wcount, wflat) = read_f64_flat(accessors, views, bin, w_acc, 4, true)?;
                    if js.len() != vcount || wcount != vcount {
                        return Err("GLB JOINTS_0/WEIGHTS_0 count mismatch with POSITION".into());
                    }
                    let nj = skins[si].joints.len();
                    for k in 0..vcount {
                        let mut j4 = js[k];
                        let w4 = [
                            wflat[k * 4],
                            wflat[k * 4 + 1],
                            wflat[k * 4 + 2],
                            wflat[k * 4 + 3],
                        ];
                        for lane in 0..4 {
                            if usize::from(j4[lane]) >= nj {
                                if w4[lane] > 1e-6 {
                                    return Err(format!(
                                        "GLB vertex {} references out-of-range joint {} (skin has {} joints)",
                                        vert_start + k,
                                        j4[lane],
                                        nj
                                    ));
                                }
                                j4[lane] = 0;
                            }
                        }
                        joints_attr.push(j4);
                        weights_attr.push(w4);
                    }
                    Some(si)
                } else {
                    joints_attr.extend(std::iter::repeat_n([0u16; 4], vcount));
                    weights_attr.extend(std::iter::repeat_n([0.0f64; 4], vcount));
                    None
                };

                let local_indices: Vec<usize> = if let Some(idx_acc) = prim
                    .get("indices")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    read_indices_usize(accessors, views, bin, idx_acc)?
                } else {
                    (0..vcount).collect()
                };

                let tri_start = triangles.len();
                for chunk in local_indices.chunks_exact(3) {
                    if chunk[0] >= vcount || chunk[1] >= vcount || chunk[2] >= vcount {
                        return Err("GLB triangle index exceeds POSITION count".into());
                    }
                    if triangles.len() >= MAX_RIG_TRIS {
                        return Err(format!("GLB triangle count exceeds budget ({MAX_RIG_TRIS})"));
                    }
                    let a = vert_start + chunk[0];
                    let b = vert_start + chunk[1];
                    let c = vert_start + chunk[2];
                    if a != b && b != c && c != a {
                        triangles.push(if flip_winding { [a, c, b] } else { [a, b, c] });
                    }
                }
                primitives.push(RigPrimitive {
                    node_idx: ni,
                    skin_idx: prim_skin,
                    vert_start,
                    vert_count: vcount,
                    tri_start,
                    tri_count: triangles.len() - tri_start,
                });
            }
        }
        if positions.is_empty() || triangles.is_empty() {
            return Err("GLB contained no triangle meshes".into());
        }

        // 4. Coincident-position weld table (for UV-seam spread & welded 1-ring graph)
        let mut rest_bb = Aabb::empty();
        for &p in &positions {
            rest_bb.include(p);
        }
        let quant = weld_quant_from_aabb(&rest_bb);
        let mut weld_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(positions.len());
        let mut weld_of: Vec<usize> = Vec::with_capacity(positions.len());
        let mut weld_groups: Vec<Vec<usize>> = Vec::with_capacity(positions.len());
        for (vi, &p) in positions.iter().enumerate() {
            let key = (
                (p.x * quant).round() as i64,
                (p.y * quant).round() as i64,
                (p.z * quant).round() as i64,
            );
            let wi = *weld_map.entry(key).or_insert_with(|| {
                let id = weld_groups.len();
                weld_groups.push(Vec::new());
                id
            });
            weld_of.push(wi);
            weld_groups[wi].push(vi);
        }

        // 5. Parse animations
        let mut clips: Vec<RigClip> = Vec::new();
        if let Some(anims_arr) = gltf.get("animations").and_then(Value::as_array) {
            for (ai, anim) in anims_arr.iter().enumerate() {
                let cname = anim
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("clip_{ai}"));
                let samplers = anim
                    .get("samplers")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let ch_arr = anim
                    .get("channels")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let mut channels = Vec::with_capacity(ch_arr.len());
                let mut all_times: Vec<f64> = Vec::new();
                let mut duration = 0.0f64;

                for ch in ch_arr {
                    let Some(target) = ch.get("target") else {
                        continue;
                    };
                    let Some(target_node) = target
                        .get("node")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|&ni| ni < nodes.len())
                    else {
                        continue;
                    };
                    let path = match target.get("path").and_then(Value::as_str) {
                        Some("translation") => AnimTargetPath::Translation,
                        Some("rotation") => AnimTargetPath::Rotation,
                        Some("scale") => AnimTargetPath::Scale,
                        _ => continue,
                    };
                    let Some(samp_idx) = ch
                        .get("sampler")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        continue;
                    };
                    let Some(samp) = samplers.get(samp_idx) else {
                        continue;
                    };
                    let interp = match samp.get("interpolation").and_then(Value::as_str) {
                        Some("STEP") => AnimInterpolation::Step,
                        Some("CUBICSPLINE") => AnimInterpolation::CubicSpline,
                        _ => AnimInterpolation::Linear,
                    };
                    let Some(in_acc) = samp
                        .get("input")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        continue;
                    };
                    let Some(out_acc) = samp
                        .get("output")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        continue;
                    };
                    let (tcnt, times) = read_f64_flat(accessors, views, bin, in_acc, 1, false)?;
                    if tcnt == 0 {
                        continue;
                    }
                    let lanes = match path {
                        AnimTargetPath::Translation | AnimTargetPath::Scale => 3,
                        AnimTargetPath::Rotation => 4,
                    };
                    let (ocnt, values) =
                        read_f64_flat(accessors, views, bin, out_acc, lanes, path == AnimTargetPath::Rotation)?;
                    let expected_out = if interp == AnimInterpolation::CubicSpline {
                        tcnt * 3
                    } else {
                        tcnt
                    };
                    if ocnt < expected_out {
                        return Err(format!(
                            "GLB animation '{cname}' sampler output count ({ocnt}) < expected ({expected_out})"
                        ));
                    }
                    if let Some(&last_t) = times.last() {
                        duration = duration.max(last_t);
                    }
                    all_times.extend_from_slice(&times);
                    channels.push(AnimChannel {
                        target_node,
                        path,
                        interpolation: interp,
                        times,
                        values,
                    });
                }

                all_times.sort_by(f64::total_cmp);
                let mut keyframe_times: Vec<f64> = Vec::with_capacity(all_times.len());
                for t in all_times {
                    if keyframe_times.last().is_none_or(|&prev| (t - prev).abs() > 1e-5) {
                        keyframe_times.push(t);
                    }
                }
                if keyframe_times.is_empty() {
                    keyframe_times.push(0.0);
                }
                clips.push(RigClip {
                    name: cname,
                    duration,
                    keyframe_times,
                    channels,
                });
            }
        }

        Ok(Self {
            name: name.into(),
            nodes,
            topo_order,
            skins,
            primitives,
            positions,
            joints: joints_attr,
            weights: weights_attr,
            triangles,
            weld_of,
            weld_groups,
            clips,
        })
    }

    /// Evaluate all node world matrices at `(clip_idx, time_sec)`.
    /// When `clip_idx` is `None`, evaluates the rest pose.
    pub fn eval_world_matrices(&self, clip_idx: Option<usize>, time_sec: f64) -> Vec<Mat4> {
        let n = self.nodes.len();
        let mut trans: Vec<[f64; 3]> = self.nodes.iter().map(|nd| nd.rest_translation).collect();
        let mut rots: Vec<[f64; 4]> = self.nodes.iter().map(|nd| nd.rest_rotation).collect();
        let mut scales: Vec<[f64; 3]> = self.nodes.iter().map(|nd| nd.rest_scale).collect();
        let mut animated = vec![false; n];

        if let Some(ci) = clip_idx {
            if let Some(clip) = self.clips.get(ci) {
                for ch in &clip.channels {
                    animated[ch.target_node] = true;
                    match ch.path {
                        AnimTargetPath::Translation => {
                            trans[ch.target_node] = sample_vec3(ch, time_sec);
                        }
                        AnimTargetPath::Rotation => {
                            rots[ch.target_node] = sample_quat(ch, time_sec);
                        }
                        AnimTargetPath::Scale => {
                            scales[ch.target_node] = sample_vec3(ch, time_sec);
                        }
                    }
                }
            }
        }

        let mut world = vec![mat4_identity(); n];
        for &ni in &self.topo_order {
            let local = if !animated[ni] {
                self.nodes[ni]
                    .rest_matrix
                    .unwrap_or_else(|| trs_matrix(trans[ni], rots[ni], scales[ni]))
            } else {
                trs_matrix(trans[ni], rots[ni], scales[ni])
            };
            world[ni] = match self.nodes[ni].parent {
                Some(p) => mat4_mul(&world[p], &local),
                None => local,
            };
        }
        world
    }

    /// Evaluate an attached asset's world matrices in lockstep with a parent body asset:
    /// uses the attached asset's own matching clip if present, otherwise drives shared-name
    /// joints directly from `body_world`.
    pub fn eval_attached_world_matrices(
        &self,
        body_node_lookup: &HashMap<&str, usize>,
        body_world: &[Mat4],
        clip_name: Option<&str>,
        time_sec: f64,
    ) -> Vec<Mat4> {
        if let Some(cname) = clip_name {
            if let Some(ci) = self
                .clips
                .iter()
                .position(|c| c.name == cname || c.name.eq_ignore_ascii_case(cname))
            {
                return self.eval_world_matrices(Some(ci), time_sec);
            }
        }
        let mut world = vec![mat4_identity(); self.nodes.len()];
        for &ni in &self.topo_order {
            if let Some(&body_ni) = body_node_lookup.get(self.nodes[ni].name.as_str()) {
                world[ni] = body_world[body_ni];
            } else {
                let local = self.nodes[ni].rest_matrix.unwrap_or_else(|| {
                    trs_matrix(
                        self.nodes[ni].rest_translation,
                        self.nodes[ni].rest_rotation,
                        self.nodes[ni].rest_scale,
                    )
                });
                world[ni] = match self.nodes[ni].parent {
                    Some(p) => mat4_mul(&world[p], &local),
                    None => local,
                };
            }
        }
        world
    }

    /// Compute exact glTF 2.0 linear-blend-skinned (or rigid) vertex positions into `out`.
    pub fn skin_positions(&self, world: &[Mat4], convert_yup: bool, out: &mut Vec<Vec3>) {
        out.resize(self.positions.len(), Vec3::ZERO);
        let palettes: Vec<Vec<Mat4>> = self
            .skins
            .iter()
            .map(|skin| {
                skin.joints
                    .iter()
                    .zip(skin.inverse_bind_matrices.iter())
                    .map(|(&ji, ibm)| mat4_mul(&world[ji], ibm))
                    .collect()
            })
            .collect();

        for prim in &self.primitives {
            let range = prim.vert_start..(prim.vert_start + prim.vert_count);
            if let Some(si) = prim.skin_idx {
                let pal = &palettes[si];
                for vi in range {
                    let p = self.positions[vi];
                    let js = self.joints[vi];
                    let ws = self.weights[vi];
                    let wsum = ws[0] + ws[1] + ws[2] + ws[3];
                    let deformed = if wsum > 1e-12 {
                        let mut acc = Vec3::ZERO;
                        for k in 0..4 {
                            let w = ws[k];
                            if w != 0.0 {
                                acc += mat4_transform_pt(&pal[usize::from(js[k])], p) * w;
                            }
                        }
                        acc
                    } else {
                        mat4_transform_pt(&world[prim.node_idx], p)
                    };
                    out[vi] = maybe_yup(deformed, convert_yup);
                }
            } else {
                let wm = &world[prim.node_idx];
                for vi in range {
                    out[vi] = maybe_yup(mat4_transform_pt(wm, self.positions[vi]), convert_yup);
                }
            }
        }
    }

    /// Resolve a skinned vertex's `(node_idx, weight)` influences using its primitive's skin.
    fn vertex_node_weights(&self, prim: &RigPrimitive, vi: usize) -> SmallVec<[(usize, f64); 4]> {
        let mut out: SmallVec<[(usize, f64); 4]> = SmallVec::new();
        if let Some(si) = prim.skin_idx {
            let skin = &self.skins[si];
            let js = self.joints[vi];
            let ws = self.weights[vi];
            for k in 0..4 {
                let w = ws[k];
                if w > 1e-8 {
                    let ni = skin.joints[usize::from(js[k])];
                    if let Some(entry) = out.iter_mut().find(|(j, _)| *j == ni) {
                        entry.1 += w;
                    } else {
                        out.push((ni, w));
                    }
                }
            }
        } else {
            out.push((prim.node_idx, 1.0));
        }
        out
    }

    fn prim_for_vertex(&self, vi: usize) -> Option<&RigPrimitive> {
        self.primitives
            .iter()
            .find(|p| vi >= p.vert_start && vi < p.vert_start + p.vert_count)
    }

    fn dominant_node_for_vertex(&self, prim: &RigPrimitive, vi: usize) -> (usize, f64) {
        let nw = self.vertex_node_weights(prim, vi);
        nw.into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((prim.node_idx, 1.0))
    }
}

fn find_keyframe(times: &[f64], t: f64) -> (usize, usize, f64) {
    let n = times.len();
    if n <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    if t >= times[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let hi = times.partition_point(|&tk| tk <= t).min(n - 1);
    let lo = hi.saturating_sub(1);
    let dt = times[hi] - times[lo];
    let alpha = if dt > 1e-12 {
        ((t - times[lo]) / dt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (lo, hi, alpha)
}

fn sample_vec3(ch: &AnimChannel, t: f64) -> [f64; 3] {
    let (lo, hi, s) = find_keyframe(&ch.times, t);
    match ch.interpolation {
        AnimInterpolation::Step => [
            ch.values[lo * 3],
            ch.values[lo * 3 + 1],
            ch.values[lo * 3 + 2],
        ],
        AnimInterpolation::Linear => {
            if lo == hi {
                return [
                    ch.values[lo * 3],
                    ch.values[lo * 3 + 1],
                    ch.values[lo * 3 + 2],
                ];
            }
            let a = &ch.values[lo * 3..lo * 3 + 3];
            let b = &ch.values[hi * 3..hi * 3 + 3];
            [
                a[0] + (b[0] - a[0]) * s,
                a[1] + (b[1] - a[1]) * s,
                a[2] + (b[2] - a[2]) * s,
            ]
        }
        AnimInterpolation::CubicSpline => {
            let v0 = &ch.values[(lo * 3 + 1) * 3..(lo * 3 + 1) * 3 + 3];
            if lo == hi {
                return [v0[0], v0[1], v0[2]];
            }
            let b0 = &ch.values[(lo * 3 + 2) * 3..(lo * 3 + 2) * 3 + 3];
            let a1 = &ch.values[(hi * 3) * 3..(hi * 3) * 3 + 3];
            let v1 = &ch.values[(hi * 3 + 1) * 3..(hi * 3 + 1) * 3 + 3];
            let dt = ch.times[hi] - ch.times[lo];
            let s2 = s * s;
            let s3 = s2 * s;
            let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
            let h10 = (s3 - 2.0 * s2 + s) * dt;
            let h01 = -2.0 * s3 + 3.0 * s2;
            let h11 = (s3 - s2) * dt;
            [
                h00 * v0[0] + h10 * b0[0] + h01 * v1[0] + h11 * a1[0],
                h00 * v0[1] + h10 * b0[1] + h01 * v1[1] + h11 * a1[1],
                h00 * v0[2] + h10 * b0[2] + h01 * v1[2] + h11 * a1[2],
            ]
        }
    }
}

fn sample_quat(ch: &AnimChannel, t: f64) -> [f64; 4] {
    let (lo, hi, s) = find_keyframe(&ch.times, t);
    match ch.interpolation {
        AnimInterpolation::Step => quat_normalize([
            ch.values[lo * 4],
            ch.values[lo * 4 + 1],
            ch.values[lo * 4 + 2],
            ch.values[lo * 4 + 3],
        ]),
        AnimInterpolation::Linear => {
            let a = [
                ch.values[lo * 4],
                ch.values[lo * 4 + 1],
                ch.values[lo * 4 + 2],
                ch.values[lo * 4 + 3],
            ];
            if lo == hi {
                return quat_normalize(a);
            }
            let b = [
                ch.values[hi * 4],
                ch.values[hi * 4 + 1],
                ch.values[hi * 4 + 2],
                ch.values[hi * 4 + 3],
            ];
            quat_slerp(a, b, s)
        }
        AnimInterpolation::CubicSpline => {
            let v0 = &ch.values[(lo * 3 + 1) * 4..(lo * 3 + 1) * 4 + 4];
            if lo == hi {
                return quat_normalize([v0[0], v0[1], v0[2], v0[3]]);
            }
            let b0 = &ch.values[(lo * 3 + 2) * 4..(lo * 3 + 2) * 4 + 4];
            let a1 = &ch.values[(hi * 3) * 4..(hi * 3) * 4 + 4];
            let v1 = &ch.values[(hi * 3 + 1) * 4..(hi * 3 + 1) * 4 + 4];
            let dt = ch.times[hi] - ch.times[lo];
            let s2 = s * s;
            let s3 = s2 * s;
            let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
            let h10 = (s3 - 2.0 * s2 + s) * dt;
            let h01 = -2.0 * s3 + 3.0 * s2;
            let h11 = (s3 - s2) * dt;
            quat_normalize([
                h00 * v0[0] + h10 * b0[0] + h01 * v1[0] + h11 * a1[0],
                h00 * v0[1] + h10 * b0[1] + h01 * v1[1] + h11 * a1[1],
                h00 * v0[2] + h10 * b0[2] + h01 * v1[2] + h11 * a1[2],
                h00 * v0[3] + h10 * b0[3] + h01 * v1[3] + h11 * a1[3],
            ])
        }
    }
}

// ---------------------------------------------------------------------------
// Anatomical joint classification (standard Mixamo / Blender / humanoid / prop names)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
    Center,
}

/// Split a rig joint name into lowercase alphanumeric tokens on delimiters, CamelCase boundaries,
/// and letter/digit transitions (e.g. `LeftForeArm` -> `["left", "fore", "arm"]`,
/// `Forearm_R` -> `["forearm", "r"]`, `mixamorig:RightHandIndex1` -> `["mixamorig", "right", "hand", "index", "1"]`).
fn tokenize_joint_name(name: &str) -> SmallVec<[String; 8]> {
    let mut tokens: SmallVec<[String; 8]> = SmallVec::new();
    let chars: Vec<char> = name.chars().collect();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut SmallVec<[String; 8]>| {
        if !cur.is_empty() {
            out.push(std::mem::take(cur));
        }
    };
    for i in 0..chars.len() {
        let ch = chars[i];
        if !ch.is_ascii_alphanumeric() {
            flush(&mut cur, &mut tokens);
            continue;
        }
        if !cur.is_empty() {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).is_some_and(char::is_ascii_lowercase);
            let split = (prev.is_ascii_lowercase() && ch.is_ascii_uppercase())
                || (prev.is_ascii_uppercase() && ch.is_ascii_uppercase() && next_lower)
                || (prev.is_ascii_alphabetic() != ch.is_ascii_alphabetic());
            if split {
                flush(&mut cur, &mut tokens);
            }
        }
        cur.push(ch.to_ascii_lowercase());
    }
    flush(&mut cur, &mut tokens);
    tokens
}

fn detect_side(tokens: &[String]) -> Side {
    for tok in tokens {
        match tok.as_str() {
            "left" | "l" | "lf" | "lt" => return Side::Left,
            "right" | "r" | "rt" => return Side::Right,
            _ => {}
        }
    }
    Side::Center
}

fn classify_joint_groups(joint_name: &str) -> (&'static str, Option<&'static str>) {
    let tokens = tokenize_joint_name(joint_name);
    let has = |w: &str| tokens.iter().any(|t| t == w);
    let has_any = |ws: &[&str]| tokens.iter().any(|t| ws.contains(&t.as_str()));
    let side = detect_side(&tokens);

    // Back-mounted props / capes / tails belong to torso (not held weapon)
    let is_back_prop = has("backprop") || (has("back") && has("prop"));

    // Weapon / held prop bones inside body skeleton
    if !is_back_prop
        && has_any(&[
            "weapon", "weaponroot", "weapontip", "shield", "sword", "staff", "spear", "axe",
            "hammer", "maul", "blade", "scythe", "dagger", "bow", "gun", "lantern", "pillar",
            "mace", "club", "wand", "prop",
        ])
    {
        return ("weapon", None);
    }

    // Head / face / helmet / hair (whole tokens avoid false matches like "for-ear-m"!)
    if has_any(&[
        "head", "headtop", "jaw", "skull", "face", "eye", "eyes", "brow", "eyebrow", "chin",
        "ear", "ears", "horn", "horns", "helmet", "helm", "hat", "hair", "crown", "crest",
        "nose", "mouth", "lip", "lips",
    ]) {
        return ("head", None);
    }

    // Clavicle / collar / shoulder-girdle stays with torso (Mixamo LeftShoulder = clavicle)
    if is_back_prop
        || has_any(&[
            "clavicle", "collar", "scapula", "shoulder", "spine", "chest", "torso", "pelvis",
            "hips", "hip", "waist", "neck", "rib", "ribs", "abdomen", "belly", "cape", "cloak",
            "tail", "wing", "wings", "root",
        ])
    {
        return ("torso", None);
    }

    // Hands & fingers (before forearm / arm checks)
    if has_any(&[
        "hand", "hands", "finger", "fingers", "thumb", "index", "middle", "pinky", "palm",
        "knuckle", "claw", "claws",
    ]) || (has("ring") && side != Side::Center)
    {
        return match side {
            Side::Left => ("arm_l", Some("hd_l")),
            Side::Right | Side::Center => ("arm_r", Some("hd_r")),
        };
    }

    // Forearms / elbows / wrists (handles both `Forearm_R` and CamelCase `LeftForeArm` / `LowerArm_L`)
    if has_any(&["forearm", "lowerarm", "elbow", "wrist", "ulna", "radius"])
        || (has("arm") && has_any(&["fore", "lower", "lo"]))
    {
        return match side {
            Side::Left => ("arm_l", Some("fa_l")),
            Side::Right | Side::Center => ("arm_r", Some("fa_r")),
        };
    }

    // Upper arms
    if has_any(&["arm", "upperarm", "bicep", "biceps", "humerus"]) {
        return match side {
            Side::Left => ("arm_l", None),
            Side::Right | Side::Center => ("arm_r", None),
        };
    }

    // Legs & feet (biped + quadruped/centaur)
    if has_any(&[
        "thigh", "shin", "calf", "knee", "leg", "upleg", "upperleg", "lowerleg", "foot", "feet",
        "ankle", "toe", "toes", "heel", "hoof", "hooves", "paw", "paws",
    ]) {
        return ("legs", None);
    }

    ("other", None)
}

fn is_primary_head_joint(name: &str) -> bool {
    let tokens = tokenize_joint_name(name);
    let has_head = tokens.iter().any(|t| t == "head");
    let is_tip = tokens
        .iter()
        .any(|t| matches!(t.as_str(), "top" | "end" | "tip" | "headtop"));
    has_head && !is_tip
}

// ---------------------------------------------------------------------------
// Audit configuration & report structs
// ---------------------------------------------------------------------------

/// Configuration for [`audit_rig`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigAuditOptions {
    /// Convert glTF Y-up coordinates into Sculta Z-up `(x, -z, y)` (default `true`).
    pub convert_yup: bool,
    /// Optional subset of clip names to audit (empty = all clips in asset).
    pub clips: Vec<String>,
    /// Keyframe stride when sampling native keyframes (default `1` = every keyframe).
    pub sample_step: usize,
    /// Optional fixed sampling rate in FPS; overrides native keyframe sampling when set.
    pub sample_fps: Option<f64>,
    /// Also audit forearm (`fa_l`, `fa_r`) and hand (`hd_l`, `hd_r`) sub-bone BVH contacts.
    pub subbones: bool,
    /// Check every pair of non-empty groups instead of the default non-adjacent combat pairs.
    pub all_pairs: bool,
    /// Scale-relative grazing gap threshold (default `3e-4`).
    pub grazing_ratio: f64,
    /// Optional absolute `NEAR_GAP` threshold in model units.
    pub contact_tolerance: Option<f64>,
    /// Compute exact minimum disjoint clearance across frames for every checked pair.
    pub report_disjoint: bool,
    /// Explicit joint names to audit for non-rigid vertex drift (empty = auto-detect `Head` + attached props).
    pub rigid_joints: Vec<String>,
    /// Rigid-drift threshold in model units above which `clean` becomes `false` (default `0.002` = 2 mm on metre rigs).
    pub rigid_drift_warn: f64,
}

impl Default for RigAuditOptions {
    fn default() -> Self {
        Self {
            convert_yup: true,
            clips: Vec::new(),
            sample_step: 1,
            sample_fps: None,
            subbones: false,
            all_pairs: false,
            grazing_ratio: 3e-4,
            contact_tolerance: None,
            report_disjoint: false,
            rigid_joints: Vec::new(),
            rigid_drift_warn: 0.002,
        }
    }
}

/// Isolated vertex whose bone weights disagree sharply with its topological 1-ring neighborhood
/// on a non-adjacent skeleton joint (e.g. a stray Bone-Heat torso weight painted onto an
/// inner-elbow vertex, skipping direct parent-child hinge boundaries).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightOutlier {
    pub vertex_indices: Vec<usize>,
    pub rest_position: [f64; 3],
    pub dominant_joint: String,
    pub dominant_weight: f64,
    pub neighbor_dominant_joint: String,
    pub neighbor_dominant_weight: f64,
    pub cosine_similarity: f64,
}

/// Static skinning integrity & topological weight-outlier diagnostics for one asset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkinningAudit {
    pub vertex_count: usize,
    pub welded_vertex_count: usize,
    pub triangle_count: usize,
    pub joint_count: usize,
    pub clip_count: usize,
    pub has_skin: bool,
    pub unnormalized_verts: usize,
    pub zero_weight_verts: usize,
    pub max_weight_sum_err: f64,
    pub max_seam_weight_spread: f64,
    pub seam_mismatches: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_outliers: Vec<WeightOutlier>,
    pub group_tri_counts: BTreeMap<String, usize>,
}

/// Static skinning summary for an attached prop/weapon GLB.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachedSkinningSummary {
    pub name: String,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub has_skin: bool,
    pub dominant_joint: String,
    pub unnormalized_verts: usize,
    pub max_seam_weight_spread: f64,
    pub blended_verts: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_outliers: Vec<WeightOutlier>,
}

/// Non-rigid deformation drift measured against a target joint's exact rigid-body transform.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigidRegionReport {
    pub region: String,
    pub joint: String,
    pub vert_count: usize,
    pub max_drift: f64,
    pub worst_time: f64,
    pub max_internal_strain_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_vert: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bleed_joints: Vec<(String, f64)>,
}

/// Multi-frame BVH contact summary for one pair of anatomical groups / attached props within a clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairSweepSummary {
    pub a: String,
    pub b: String,
    pub intersecting_frames: usize,
    pub flush_frames: usize,
    pub near_gap_frames: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_clearance: Option<f64>,
    pub max_penetration_depth: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_detail: Option<IntersectionDetail>,
}

/// Per-clip deformation, rigid-part drift, and BVH collision sweep results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipAuditReport {
    pub name: String,
    pub duration: f64,
    pub frames_checked: usize,
    pub max_edge_strain_pct: f64,
    pub max_edge_stretch_abs: f64,
    pub worst_edge_time: f64,
    pub worst_edge_verts: [usize; 2],
    pub worst_edge_joints: [String; 2],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rigid_checks: Vec<RigidRegionReport>,
    pub pairs: Vec<PairSweepSummary>,
    pub total_intersecting_hits: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorstFrameRef {
    pub clip: String,
    pub time: f64,
    pub pair: String,
    pub penetration_depth: f64,
    pub colliding_tri_pairs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorstStrainRef {
    pub clip: String,
    pub time: f64,
    pub max_edge_strain_pct: f64,
}

/// Complete animated rig, skinning, deformation, and BVH contact audit report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigAuditReport {
    pub asset: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attached: Vec<String>,
    pub yup_converted: bool,
    pub clean: bool,
    pub skinning: SkinningAudit,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attached_skinning: Vec<AttachedSkinningSummary>,
    pub clips: Vec<ClipAuditReport>,
    pub total_frames_checked: usize,
    pub total_intersecting_hits: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_hit: Option<WorstFrameRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_strain: Option<WorstStrainRef>,
}

impl RigAuditReport {
    /// Compact human- and agent-readable summary text.
    pub fn summary_text(&self, elapsed_ms: f64) -> String {
        let status = if self.clean { "OK" } else { "ISSUES" };
        let mut lines = Vec::new();
        lines.push(format!(
            "{status} rig-audit [{elapsed_ms:.1}ms] asset={} V={} (welded={}) T={} joints={} clips={} frames={} hits={}",
            self.asset,
            self.skinning.vertex_count,
            self.skinning.welded_vertex_count,
            self.skinning.triangle_count,
            self.skinning.joint_count,
            self.clips.len(),
            self.total_frames_checked,
            self.total_intersecting_hits,
        ));
        lines.push(format!(
            "  skinning: unnorm={} zero_w={} seam_spread={:.2e} (mismatches={}) weight_outliers={}",
            self.skinning.unnormalized_verts,
            self.skinning.zero_weight_verts,
            self.skinning.max_seam_weight_spread,
            self.skinning.seam_mismatches,
            self.skinning.weight_outliers.len(),
        ));
        for out in self.skinning.weight_outliers.iter().take(6) {
            lines.push(format!(
                "  ! WEIGHT_OUTLIER verts={:?} pos=[{:.3},{:.3},{:.3}] vert={}({:.2}) vs ring={}({:.2}) cos={:.2}",
                out.vertex_indices,
                out.rest_position[0],
                out.rest_position[1],
                out.rest_position[2],
                out.dominant_joint,
                out.dominant_weight,
                out.neighbor_dominant_joint,
                out.neighbor_dominant_weight,
                out.cosine_similarity,
            ));
        }
        for att in &self.attached_skinning {
            lines.push(format!(
                "  attached({}): V={} T={} dom={} blended={} seam_spread={:.2e} outliers={}",
                att.name,
                att.vertex_count,
                att.triangle_count,
                att.dominant_joint,
                att.blended_verts,
                att.max_seam_weight_spread,
                att.weight_outliers.len(),
            ));
        }
        for clip in &self.clips {
            let mut hit_strs: Vec<String> = Vec::new();
            for p in &clip.pairs {
                if p.intersecting_frames > 0 {
                    hit_strs.push(format!(
                        "{}<->{}={}/{} (depth={:.4}@t={:.2}s)",
                        p.a,
                        p.b,
                        p.intersecting_frames,
                        clip.frames_checked,
                        p.max_penetration_depth,
                        p.worst_time.unwrap_or(0.0),
                    ));
                }
            }
            let rigid_str: Vec<String> = clip
                .rigid_checks
                .iter()
                .map(|r| {
                    format!(
                        "{}:{:.4}(strain={:.1}%)",
                        r.region, r.max_drift, r.max_internal_strain_pct
                    )
                })
                .collect();
            let hits_label = if hit_strs.is_empty() {
                "hits=0".to_string()
            } else {
                format!("HITS: {}", hit_strs.join(", "))
            };
            let rigid_label = if rigid_str.is_empty() {
                String::new()
            } else {
                format!(" rigid=[{}]", rigid_str.join(" "))
            };
            lines.push(format!(
                "  clip {:<14} f={:<3} dur={:.2}s strain={:.1}% ({}-{}){rigid_label} | {hits_label}",
                clip.name,
                clip.frames_checked,
                clip.duration,
                clip.max_edge_strain_pct,
                clip.worst_edge_joints[0],
                clip.worst_edge_joints[1],
            ));
        }
        lines.join("\n")
    }
}

// ---------------------------------------------------------------------------
// Static skinning audit & topological 1-ring outlier detector
// ---------------------------------------------------------------------------

fn sparse_dot(a: &[(usize, f64)], b: &[(usize, f64)]) -> f64 {
    let mut sum = 0.0;
    for &(ja, wa) in a {
        for &(jb, wb) in b {
            if ja == jb {
                sum += wa * wb;
            }
        }
    }
    sum
}

fn sparse_norm(a: &[(usize, f64)]) -> f64 {
    a.iter().map(|&(_, w)| w * w).sum::<f64>().sqrt()
}

fn sparse_cosine(a: &[(usize, f64)], b: &[(usize, f64)]) -> f64 {
    let na = sparse_norm(a);
    let nb = sparse_norm(b);
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    (sparse_dot(a, b) / (na * nb)).clamp(0.0, 1.0)
}

fn detect_weight_outliers(asset: &RiggedAsset, convert_yup: bool) -> Vec<WeightOutlier> {
    if asset.skins.is_empty() {
        return Vec::new();
    }
    let nw = asset.weld_groups.len();
    // 1. Average normalized joint weights per welded vertex
    let mut w_dist: Vec<SmallVec<[(usize, f64); 4]>> = vec![SmallVec::new(); nw];
    for prim in &asset.primitives {
        if prim.skin_idx.is_none() {
            continue;
        }
        for vi in prim.vert_start..(prim.vert_start + prim.vert_count) {
            let wi = asset.weld_of[vi];
            for (ni, w) in asset.vertex_node_weights(prim, vi) {
                if let Some(entry) = w_dist[wi].iter_mut().find(|(j, _)| *j == ni) {
                    entry.1 += w;
                } else {
                    w_dist[wi].push((ni, w));
                }
            }
        }
    }
    for (wi, dist) in w_dist.iter_mut().enumerate() {
        let cnt = asset.weld_groups[wi].len().max(1) as f64;
        for (_, w) in dist.iter_mut() {
            *w /= cnt;
        }
        let sum: f64 = dist.iter().map(|&(_, w)| w).sum();
        if sum > 1e-12 {
            for (_, w) in dist.iter_mut() {
                *w /= sum;
            }
        }
    }

    // 2. Build welded 1-ring adjacency graph
    let mut adj: Vec<SmallVec<[usize; 8]>> = vec![SmallVec::new(); nw];
    let mut add_edge = |u: usize, v: usize| {
        if u != v && !adj[u].contains(&v) {
            adj[u].push(v);
        }
    };
    for &[a, b, c] in &asset.triangles {
        let wa = asset.weld_of[a];
        let wb = asset.weld_of[b];
        let wc = asset.weld_of[c];
        add_edge(wa, wb);
        add_edge(wb, wa);
        add_edge(wb, wc);
        add_edge(wc, wb);
        add_edge(wc, wa);
        add_edge(wa, wc);
    }

    // 3. Flag isolated topological weight spikes whose dominant bone is nearly absent
    //    from a coherent 1-ring neighborhood.
    let mut outliers = Vec::new();
    for wi in 0..nw {
        let nbrs = &adj[wi];
        if nbrs.len() < 3 || w_dist[wi].is_empty() {
            continue;
        }
        let Some(&(v_dom_node, v_dom_w)) = w_dist[wi]
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };
        if v_dom_w < 0.35 {
            continue;
        }
        let mut ring_mean: SmallVec<[(usize, f64); 8]> = SmallVec::new();
        let mut valid_nbrs = 0usize;
        for &u in nbrs {
            if w_dist[u].is_empty() {
                continue;
            }
            valid_nbrs += 1;
            for &(j, w) in &w_dist[u] {
                if let Some(entry) = ring_mean.iter_mut().find(|(jj, _)| *jj == j) {
                    entry.1 += w;
                } else {
                    ring_mean.push((j, w));
                }
            }
        }
        if valid_nbrs < 3 {
            continue;
        }
        let inv_n = 1.0 / (valid_nbrs as f64);
        for (_, w) in &mut ring_mean {
            *w *= inv_n;
        }
        let ring_vdom_w = ring_mean
            .iter()
            .find(|&&(j, _)| j == v_dom_node)
            .map_or(0.0, |&(_, w)| w);
        if ring_vdom_w >= 0.25 {
            continue;
        }
        let cos_sim = sparse_cosine(&w_dist[wi], &ring_mean);
        if cos_sim >= 0.35 {
            continue;
        }
        // Verify that the 1-ring itself is coherent (rejects natural 3-way junctions).
        let coherent_cnt = nbrs
            .iter()
            .filter(|&&u| !w_dist[u].is_empty() && sparse_cosine(&w_dist[u], &ring_mean) >= 0.60)
            .count();
        if coherent_cnt * 3 < valid_nbrs * 2 {
            continue;
        }
        let (ring_dom_node, ring_dom_w) = ring_mean
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((v_dom_node, 0.0));
        if ring_dom_node == v_dom_node {
            continue;
        }
        // Skip direct parent-child joint boundaries (e.g. hard-painted Pelvis<->Thigh armor/hip
        // creases); real Bone-Heat bleeds come from non-adjacent / cross-branch joints.
        let direct_parent_child = asset.nodes[v_dom_node].parent == Some(ring_dom_node)
            || asset.nodes[ring_dom_node].parent == Some(v_dom_node);
        if direct_parent_child {
            continue;
        }
        let rep_vi = asset.weld_groups[wi][0];
        outliers.push(WeightOutlier {
            vertex_indices: asset.weld_groups[wi].clone(),
            rest_position: maybe_yup(asset.positions[rep_vi], convert_yup).to_array(),
            dominant_joint: asset.nodes[v_dom_node].name.clone(),
            dominant_weight: v_dom_w,
            neighbor_dominant_joint: asset.nodes[ring_dom_node].name.clone(),
            neighbor_dominant_weight: ring_dom_w,
            cosine_similarity: cos_sim,
        });
    }
    outliers.sort_by(|a, b| a.cosine_similarity.total_cmp(&b.cosine_similarity));
    outliers
}

fn compute_skinning_stats(
    asset: &RiggedAsset,
    convert_yup: bool,
) -> (usize, usize, f64, f64, usize, Vec<WeightOutlier>) {
    let mut unnormalized = 0usize;
    let mut zero_weight = 0usize;
    let mut max_sum_err = 0.0f64;

    for prim in &asset.primitives {
        if prim.skin_idx.is_none() {
            continue;
        }
        for &ws in &asset.weights[prim.vert_start..(prim.vert_start + prim.vert_count)] {
            let sum = ws[0] + ws[1] + ws[2] + ws[3];
            let err = (sum - 1.0).abs();
            max_sum_err = max_sum_err.max(err);
            if sum < 1e-6 {
                zero_weight += 1;
            } else if err > 1e-3 {
                unnormalized += 1;
            }
        }
    }

    // Coincident-position UV-seam weight spread
    let mut max_seam_spread = 0.0f64;
    let mut seam_mismatches = 0usize;
    if !asset.skins.is_empty() {
        for group in &asset.weld_groups {
            if group.len() < 2 {
                continue;
            }
            let Some(p0) = asset.prim_for_vertex(group[0]) else {
                continue;
            };
            if p0.skin_idx.is_none() {
                continue;
            }
            let w0 = asset.vertex_node_weights(p0, group[0]);
            let mut group_spread = 0.0f64;
            for &vi in &group[1..] {
                let Some(pi) = asset.prim_for_vertex(vi) else {
                    continue;
                };
                if pi.skin_idx.is_none() {
                    continue;
                }
                let wi = asset.vertex_node_weights(pi, vi);
                for &(j, v0) in &w0 {
                    let vi_w = wi.iter().find(|&&(jj, _)| jj == j).map_or(0.0, |&(_, w)| w);
                    group_spread = group_spread.max((v0 - vi_w).abs());
                }
                for &(j, vi_w) in &wi {
                    if !w0.iter().any(|&(jj, _)| jj == j) {
                        group_spread = group_spread.max(vi_w);
                    }
                }
            }
            if group_spread > 1e-3 {
                seam_mismatches += 1;
            }
            max_seam_spread = max_seam_spread.max(group_spread);
        }
    }

    let outliers = detect_weight_outliers(asset, convert_yup);
    (
        unnormalized,
        zero_weight,
        max_sum_err,
        max_seam_spread,
        seam_mismatches,
        outliers,
    )
}

fn partition_body_triangles(asset: &RiggedAsset) -> BTreeMap<String, Vec<[usize; 3]>> {
    let mut vert_prim_idx: Vec<usize> = vec![0; asset.positions.len()];
    for (pi, prim) in asset.primitives.iter().enumerate() {
        for slot in &mut vert_prim_idx[prim.vert_start..(prim.vert_start + prim.vert_count)] {
            *slot = pi;
        }
    }
    let mut groups: BTreeMap<String, Vec<[usize; 3]>> = BTreeMap::new();
    let mut tri_weights: SmallVec<[(usize, f64); 12]> = SmallVec::new();

    for &tri in &asset.triangles {
        tri_weights.clear();
        for &vi in &tri {
            let prim = &asset.primitives[vert_prim_idx[vi]];
            for (ni, w) in asset.vertex_node_weights(prim, vi) {
                if let Some(e) = tri_weights.iter_mut().find(|(j, _)| *j == ni) {
                    e.1 += w;
                } else {
                    tri_weights.push((ni, w));
                }
            }
        }
        let dom_node = tri_weights
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |&(ni, _)| ni);
        let jname = asset.nodes.get(dom_node).map_or("", |n| n.name.as_str());
        let (primary, subbone) = classify_joint_groups(jname);
        groups.entry(primary.to_string()).or_default().push(tri);
        if let Some(sb) = subbone {
            groups.entry(sb.to_string()).or_default().push(tri);
        }
    }
    groups
}

fn select_contact_pairs(
    body_groups: &BTreeMap<String, Vec<[usize; 3]>>,
    attached_names: &[String],
    include_subbones: bool,
    all_pairs: bool,
) -> Vec<(String, String)> {
    let mut all_names: Vec<String> = body_groups.keys().cloned().collect();
    for att in attached_names {
        if !all_names.contains(att) {
            all_names.push(att.clone());
        }
    }
    all_names.sort();

    if all_pairs {
        let mut pairs = Vec::new();
        for i in 0..all_names.len() {
            for j in (i + 1)..all_names.len() {
                let (a, b) = (&all_names[i], &all_names[j]);
                // Skip redundant subbone <-> its own parent arm group
                let redundant = (a == "arm_l" && (b == "fa_l" || b == "hd_l"))
                    || (b == "arm_l" && (a == "fa_l" || a == "hd_l"))
                    || (a == "arm_r" && (b == "fa_r" || b == "hd_r"))
                    || (b == "arm_r" && (a == "fa_r" || a == "hd_r"));
                if !redundant {
                    pairs.push((a.clone(), b.clone()));
                }
            }
        }
        return pairs;
    }

    let has = |k: &str| body_groups.get(k).is_some_and(|v| !v.is_empty());
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut add = |a: &str, b: &str| {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let key = (lo.to_string(), hi.to_string());
        if !pairs.contains(&key) {
            pairs.push(key);
        }
    };

    // Forearms & hands vs torso (avoids anatomically-adjacent shoulder-socket armpit noise on
    // UpperArm<->Torso; falls back to full arm_l/arm_r<->torso only on simplified 1-bone arms).
    if has("torso") {
        let has_left_sub = has("fa_l") || has("hd_l");
        if has_left_sub {
            if has("fa_l") {
                add("fa_l", "torso");
            }
            if has("hd_l") {
                add("hd_l", "torso");
            }
        } else if has("arm_l") {
            add("arm_l", "torso");
        }

        let has_right_sub = has("fa_r") || has("hd_r");
        if has_right_sub {
            if has("fa_r") {
                add("fa_r", "torso");
            }
            if has("hd_r") {
                add("hd_r", "torso");
            }
        } else if has("arm_r") {
            add("arm_r", "torso");
        }
    }

    // Standard non-adjacent combat / self-clipping pairs
    let body_defaults: &[(&str, &str)] = &[
        ("arm_l", "head"),
        ("arm_r", "head"),
        ("arm_l", "arm_r"),
        ("arm_l", "legs"),
        ("arm_r", "legs"),
        ("torso", "weapon"),
        ("head", "weapon"),
        ("legs", "weapon"),
    ];
    for &(a, b) in body_defaults {
        if has(a) && has(b) {
            add(a, b);
        }
    }
    if include_subbones {
        for sb in ["fa_l", "hd_l", "fa_r", "hd_r"] {
            if !has(sb) {
                continue;
            }
            for target in ["torso", "head", "legs"] {
                if has(target) {
                    add(sb, target);
                }
            }
        }
        for &(a, b) in &[("fa_l", "fa_r"), ("hd_l", "hd_r"), ("fa_l", "hd_r"), ("hd_l", "fa_r")] {
            if has(a) && has(b) {
                add(a, b);
            }
        }
    }
    // Attached weapons/props against body torso, head, legs, and other attached props
    for (idx, att) in attached_names.iter().enumerate() {
        for target in ["torso", "head", "legs", "other"] {
            if has(target) {
                add(target, att);
            }
        }
        for other_att in &attached_names[(idx + 1)..] {
            add(att, other_att);
        }
    }
    pairs
}

struct RigidCheckTarget {
    region: String,
    joint_name: String,
    asset_index: Option<usize>, // None = body, Some(i) = attached[i]
    skin_idx: Option<usize>,
    skin_joint_slot: Option<usize>,
    node_idx: usize,
    verts: Vec<usize>,
    internal_edges: Vec<(usize, usize, f64)>,
    bleed_joints: Vec<(String, f64)>,
}

fn build_rigid_targets(
    body: &RiggedAsset,
    attached: &[RiggedAsset],
    explicit_joints: &[String],
) -> Vec<RigidCheckTarget> {
    let mut targets = Vec::new();

    // 1. Body rigid joints (either explicit list or auto-detected primary Head joint)
    let mut body_joint_nodes: Vec<(String, usize)> = Vec::new();
    if explicit_joints.is_empty() {
        if let Some(ni) = body
            .nodes
            .iter()
            .position(|nd| is_primary_head_joint(&nd.name))
        {
            body_joint_nodes.push(("head".to_string(), ni));
        }
    } else {
        for req in explicit_joints {
            if let Some(ni) = body
                .nodes
                .iter()
                .position(|nd| nd.name.eq_ignore_ascii_case(req))
            {
                body_joint_nodes.push((body.nodes[ni].name.clone(), ni));
            }
        }
    }

    // Build body unique edges once
    let body_edges = unique_rest_edges(body);
    let body_min_strain = min_strain_edge_len(body);

    for (region, target_ni) in body_joint_nodes {
        // Find skin + slot containing target_ni
        let mut skin_slot = None;
        for (si, sk) in body.skins.iter().enumerate() {
            if let Some(slot) = sk.joints.iter().position(|&ji| ji == target_ni) {
                skin_slot = Some((si, slot));
                break;
            }
        }
        let mut verts = Vec::new();
        let mut vert_set = vec![false; body.positions.len()];
        let mut bleed_map: HashMap<usize, f64> = HashMap::new();
        for prim in &body.primitives {
            for (vi, flag) in vert_set
                .iter_mut()
                .enumerate()
                .skip(prim.vert_start)
                .take(prim.vert_count)
            {
                let (dom_ni, _) = body.dominant_node_for_vertex(prim, vi);
                if dom_ni == target_ni {
                    verts.push(vi);
                    *flag = true;
                    for (ni, w) in body.vertex_node_weights(prim, vi) {
                        if ni != target_ni && w > 1e-4 {
                            let entry = bleed_map.entry(ni).or_insert(0.0);
                            *entry = entry.max(w);
                        }
                    }
                }
            }
        }
        if verts.is_empty() {
            continue;
        }
        // Exclude 1-ring boundary vertices that directly connect to a non-target dominant vertex
        // (e.g. neck-to-head blend ring) when measuring rigid interior drift, if interior exists.
        let mut is_seam = vec![false; body.positions.len()];
        for &(u, v, _) in &body_edges {
            if vert_set[u] != vert_set[v] {
                is_seam[u] = true;
                is_seam[v] = true;
            }
        }
        let interior: Vec<usize> = verts.iter().copied().filter(|&vi| !is_seam[vi]).collect();
        let check_verts = if interior.len() >= 4 { interior } else { verts };
        let internal_edges: Vec<(usize, usize, f64)> = body_edges
            .iter()
            .copied()
            .filter(|&(u, v, d)| vert_set[u] && vert_set[v] && d >= body_min_strain)
            .collect();
        let mut bleed_joints: Vec<(String, f64)> = bleed_map
            .into_iter()
            .map(|(ni, w)| (body.nodes[ni].name.clone(), w))
            .collect();
        bleed_joints.sort_by(|a, b| b.1.total_cmp(&a.1));
        bleed_joints.truncate(4);
        targets.push(RigidCheckTarget {
            region,
            joint_name: body.nodes[target_ni].name.clone(),
            asset_index: None,
            skin_idx: skin_slot.map(|(si, _)| si),
            skin_joint_slot: skin_slot.map(|(_, sl)| sl),
            node_idx: target_ni,
            verts: check_verts,
            internal_edges,
            bleed_joints,
        });
    }

    // 2. Attached prop/weapon assets: partition by welded connected components so dual-wield
    //    or multi-prop GLBs (e.g. left dagger on Vfx_Hand_L + right dagger on WeaponRoot) are
    //    audited per rigid joint, while any bleed inside a single connected piece is still caught!
    for (ai, att) in attached.iter().enumerate() {
        let nw = att.weld_groups.len();
        if nw == 0 {
            continue;
        }
        let mut parent: Vec<usize> = (0..nw).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        let unite = |parent: &mut [usize], a: usize, b: usize| {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                parent[rb] = ra;
            }
        };
        for &[a, b, c] in &att.triangles {
            let wa = att.weld_of[a];
            let wb = att.weld_of[b];
            let wc = att.weld_of[c];
            unite(&mut parent, wa, wb);
            unite(&mut parent, wb, wc);
        }

        // Map each vertex to its primitive & dominant joint
        let mut vert_prim = vec![0usize; att.positions.len()];
        let mut vert_dom = vec![0usize; att.positions.len()];
        for (pi, prim) in att.primitives.iter().enumerate() {
            for vi in prim.vert_start..(prim.vert_start + prim.vert_count) {
                vert_prim[vi] = pi;
                vert_dom[vi] = att.dominant_node_for_vertex(prim, vi).0;
            }
        }

        // Group vertices by welded connected component, pick each component's majority joint,
        // then merge components sharing the same majority joint into one rigid check target.
        let mut comp_verts: HashMap<usize, Vec<usize>> = HashMap::new();
        for (vi, &weld) in att.weld_of.iter().enumerate().take(att.positions.len()) {
            let root = find(&mut parent, weld);
            comp_verts.entry(root).or_default().push(vi);
        }
        let mut by_joint: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for verts in comp_verts.into_values() {
            let mut jcounts: HashMap<usize, usize> = HashMap::new();
            for &vi in &verts {
                *jcounts.entry(vert_dom[vi]).or_insert(0) += 1;
            }
            if let Some((&dom_ni, _)) = jcounts.iter().max_by_key(|&(_, c)| *c) {
                by_joint.entry(dom_ni).or_default().extend(verts);
            }
        }

        let multi_part = by_joint.len() > 1;
        let att_edges = unique_rest_edges(att);
        let att_min_strain = min_strain_edge_len(att);
        for (dom_ni, verts) in by_joint {
            let mut skin_slot = None;
            for (si, sk) in att.skins.iter().enumerate() {
                if let Some(slot) = sk.joints.iter().position(|&ji| ji == dom_ni) {
                    skin_slot = Some((si, slot));
                    break;
                }
            }
            let mut in_group = vec![false; att.positions.len()];
            let mut bleed_map: HashMap<usize, f64> = HashMap::new();
            for &vi in &verts {
                in_group[vi] = true;
                let prim = &att.primitives[vert_prim[vi]];
                for (ni, w) in att.vertex_node_weights(prim, vi) {
                    if ni != dom_ni && w > 1e-4 {
                        let entry = bleed_map.entry(ni).or_insert(0.0);
                        *entry = entry.max(w);
                    }
                }
            }
            let mut bleed_joints: Vec<(String, f64)> = bleed_map
                .into_iter()
                .map(|(ni, w)| (att.nodes[ni].name.clone(), w))
                .collect();
            bleed_joints.sort_by(|a, b| b.1.total_cmp(&a.1));
            bleed_joints.truncate(4);
            let internal_edges: Vec<(usize, usize, f64)> = att_edges
                .iter()
                .copied()
                .filter(|&(u, v, d)| in_group[u] && in_group[v] && d >= att_min_strain)
                .collect();
            let jname = att.nodes[dom_ni].name.clone();
            let region = if multi_part {
                format!("{}:{jname}", att.name)
            } else {
                att.name.clone()
            };
            targets.push(RigidCheckTarget {
                region,
                joint_name: jname,
                asset_index: Some(ai),
                skin_idx: skin_slot.map(|(si, _)| si),
                skin_joint_slot: skin_slot.map(|(_, sl)| sl),
                node_idx: dom_ni,
                verts,
                internal_edges,
                bleed_joints,
            });
        }
    }

    targets
}

fn min_strain_edge_len(asset: &RiggedAsset) -> f64 {
    let mut bb = Aabb::empty();
    for &p in &asset.positions {
        bb.include(p);
    }
    let diag = if bb.is_valid() { bb.size().len() } else { 1.0 };
    // Ignore sub-millimeter degenerate sliver edges (< 0.1% of mesh diagonal) when computing %
    // strain so decimation slivers cannot drown out real mesh stretching.
    (diag * 1e-3).max(1e-5)
}

fn unique_rest_edges(asset: &RiggedAsset) -> Vec<(usize, usize, f64)> {
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(asset.triangles.len() * 2);
    let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(asset.triangles.len() * 2);
    for &[a, b, c] in &asset.triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            if seen.insert(key) {
                let d = (asset.positions[key.1] - asset.positions[key.0]).len();
                if d > 1e-6 {
                    edges.push((key.0, key.1, d));
                }
            }
        }
    }
    edges
}

fn sample_clip_times(clip: &RigClip, opts: &RigAuditOptions) -> Vec<f64> {
    if let Some(fps) = opts.sample_fps {
        if fps.is_finite() && fps > 0.0 && clip.duration > 1e-6 {
            let n = ((clip.duration * fps).ceil() as usize).max(1);
            let mut out = Vec::with_capacity(n + 1);
            for i in 0..=n {
                out.push(((i as f64) / fps).min(clip.duration));
            }
            return out;
        }
    }
    let step = opts.sample_step.max(1);
    let mut out: Vec<f64> = clip.keyframe_times.iter().copied().step_by(step).collect();
    if let Some(&last) = clip.keyframe_times.last() {
        if out.last().is_none_or(|&prev| (last - prev).abs() > 1e-5) {
            out.push(last);
        }
    }
    if out.is_empty() {
        out.push(0.0);
    }
    out
}

/// Run full static skinning + multi-clip deformation + rigid-drift + in-memory animated BVH audit.
pub fn audit_rig(
    body: &RiggedAsset,
    attached: &[RiggedAsset],
    opts: &RigAuditOptions,
) -> RigAuditReport {
    let (unnorm, zero_w, max_w_err, max_seam, seam_mis, body_outliers) =
        compute_skinning_stats(body, opts.convert_yup);
    let body_groups = partition_body_triangles(body);
    let group_tri_counts: BTreeMap<String, usize> = body_groups
        .iter()
        .map(|(k, v)| (k.clone(), v.len()))
        .collect();
    let joint_count = body
        .skins
        .iter()
        .map(|s| s.joints.len())
        .max()
        .unwrap_or(body.nodes.len());

    let skinning = SkinningAudit {
        vertex_count: body.positions.len(),
        welded_vertex_count: body.weld_groups.len(),
        triangle_count: body.triangles.len(),
        joint_count,
        clip_count: body.clips.len(),
        has_skin: !body.skins.is_empty(),
        unnormalized_verts: unnorm,
        zero_weight_verts: zero_w,
        max_weight_sum_err: max_w_err,
        max_seam_weight_spread: max_seam,
        seam_mismatches: seam_mis,
        weight_outliers: body_outliers,
        group_tri_counts,
    };

    let mut attached_skinning = Vec::with_capacity(attached.len());
    let mut attached_names = Vec::with_capacity(attached.len());
    for att in attached {
        let (a_unnorm, _, _, a_seam, _, a_outliers) =
            compute_skinning_stats(att, opts.convert_yup);
        let mut counts: HashMap<usize, usize> = HashMap::new();
        let mut blended = 0usize;
        for prim in &att.primitives {
            for vi in prim.vert_start..(prim.vert_start + prim.vert_count) {
                let nw = att.vertex_node_weights(prim, vi);
                if nw.len() > 1 {
                    blended += 1;
                }
                let (dom_ni, _) = att.dominant_node_for_vertex(prim, vi);
                *counts.entry(dom_ni).or_insert(0) += 1;
            }
        }
        let dom_name = counts
            .into_iter()
            .max_by_key(|&(_, c)| c)
            .and_then(|(ni, _)| att.nodes.get(ni))
            .map_or_else(|| "none".to_string(), |nd| nd.name.clone());
        attached_names.push(att.name.clone());
        attached_skinning.push(AttachedSkinningSummary {
            name: att.name.clone(),
            vertex_count: att.positions.len(),
            triangle_count: att.triangles.len(),
            has_skin: !att.skins.is_empty(),
            dominant_joint: dom_name,
            unnormalized_verts: a_unnorm,
            max_seam_weight_spread: a_seam,
            blended_verts: blended,
            weight_outliers: a_outliers,
        });
    }

    let pairs_to_check = select_contact_pairs(&body_groups, &attached_names, opts.subbones, opts.all_pairs);
    let active_groups: HashSet<&str> = pairs_to_check
        .iter()
        .flat_map(|(a, b)| [a.as_str(), b.as_str()])
        .collect();
    let body_min_strain = min_strain_edge_len(body);
    let body_edges: Vec<(usize, usize, f64)> = unique_rest_edges(body)
        .into_iter()
        .filter(|&(_, _, d)| d >= body_min_strain)
        .collect();
    let mut vert_dom_joint_name: Vec<String> = vec![String::new(); body.positions.len()];
    for prim in &body.primitives {
        for (vi, slot) in vert_dom_joint_name
            .iter_mut()
            .enumerate()
            .skip(prim.vert_start)
            .take(prim.vert_count)
        {
            let (dom_ni, _) = body.dominant_node_for_vertex(prim, vi);
            *slot = body.nodes[dom_ni].name.clone();
        }
    }
    let rigid_targets = build_rigid_targets(body, attached, &opts.rigid_joints);
    let body_node_lookup: HashMap<&str, usize> = body
        .nodes
        .iter()
        .enumerate()
        .map(|(i, nd)| (nd.name.as_str(), i))
        .collect();

    // Determine clips to audit (or single rest-pose pseudo-clip if GLB has 0 animations)
    let clip_indices: Vec<Option<usize>> = if body.clips.is_empty() {
        vec![None]
    } else if opts.clips.is_empty() {
        (0..body.clips.len()).map(Some).collect()
    } else {
        body.clips
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                opts.clips
                    .iter()
                    .any(|want| want == &c.name || want.eq_ignore_ascii_case(&c.name))
            })
            .map(|(i, _)| Some(i))
            .collect()
    };

    let mut body_posed: Vec<Vec3> = Vec::with_capacity(body.positions.len());
    let mut att_posed: Vec<Vec<Vec3>> = attached
        .iter()
        .map(|a| Vec::with_capacity(a.positions.len()))
        .collect();
    let mut clip_reports = Vec::with_capacity(clip_indices.len());
    let mut total_frames_checked = 0usize;
    let mut total_intersecting_hits = 0usize;
    let mut worst_hit: Option<WorstFrameRef> = None;
    let mut worst_strain: Option<WorstStrainRef> = None;
    let mut any_rigid_drift_violation = false;

    for clip_opt in clip_indices {
        let (clip_name, duration, sample_times) = match clip_opt {
            Some(ci) => {
                let c = &body.clips[ci];
                (c.name.clone(), c.duration, sample_clip_times(c, opts))
            }
            None => ("rest_pose".to_string(), 0.0, vec![0.0]),
        };

        let mut max_edge_strain_pct = 0.0f64;
        let mut max_edge_stretch_abs = 0.0f64;
        let mut worst_edge_time = 0.0f64;
        let mut worst_edge_verts = [0usize; 2];
        let mut worst_edge_joints = [String::new(), String::new()];

        let mut rigid_acc: Vec<RigidRegionReport> = rigid_targets
            .iter()
            .map(|rt| RigidRegionReport {
                region: rt.region.clone(),
                joint: rt.joint_name.clone(),
                vert_count: rt.verts.len(),
                max_drift: 0.0,
                worst_time: 0.0,
                max_internal_strain_pct: 0.0,
                worst_vert: None,
                bleed_joints: rt.bleed_joints.clone(),
            })
            .collect();

        let mut pair_acc: Vec<PairSweepSummary> = pairs_to_check
            .iter()
            .map(|(a, b)| PairSweepSummary {
                a: a.clone(),
                b: b.clone(),
                intersecting_frames: 0,
                flush_frames: 0,
                near_gap_frames: 0,
                min_clearance: None,
                max_penetration_depth: 0.0,
                worst_time: None,
                worst_detail: None,
            })
            .collect();

        let mut bvhs: HashMap<&str, TriBvh> = HashMap::with_capacity(body_groups.len() + attached.len());

        for &t in &sample_times {
            total_frames_checked += 1;
            let body_world = body.eval_world_matrices(clip_opt, t);
            body.skin_positions(&body_world, opts.convert_yup, &mut body_posed);

            let mut att_worlds: Vec<Vec<Mat4>> = Vec::with_capacity(attached.len());
            for (ai, att) in attached.iter().enumerate() {
                let aw = att.eval_attached_world_matrices(
                    &body_node_lookup,
                    &body_world,
                    clip_opt.map(|ci| body.clips[ci].name.as_str()),
                    t,
                );
                att.skin_positions(&aw, opts.convert_yup, &mut att_posed[ai]);
                att_worlds.push(aw);
            }

            // 1. Body edge strain
            for &(u, v, rest_len) in &body_edges {
                let cur_len = (body_posed[v] - body_posed[u]).len();
                let abs_d = (cur_len - rest_len).abs();
                let pct = (abs_d / rest_len) * 100.0;
                if pct > max_edge_strain_pct {
                    max_edge_strain_pct = pct;
                    max_edge_stretch_abs = abs_d;
                    worst_edge_time = t;
                    worst_edge_verts = [u, v];
                    worst_edge_joints = [
                        vert_dom_joint_name[u].clone(),
                        vert_dom_joint_name[v].clone(),
                    ];
                }
            }

            // 2. Rigid-joint non-rigid drift checks
            for (ri, rt) in rigid_targets.iter().enumerate() {
                let (asset_ref, world_ref, posed_ref) = match rt.asset_index {
                    None => (body, &body_world, &body_posed),
                    Some(ai) => (&attached[ai], &att_worlds[ai], &att_posed[ai]),
                };
                let rigid_m = match (rt.skin_idx, rt.skin_joint_slot) {
                    (Some(si), Some(slot)) => mat4_mul(
                        &world_ref[rt.node_idx],
                        &asset_ref.skins[si].inverse_bind_matrices[slot],
                    ),
                    _ => world_ref[rt.node_idx],
                };
                for &vi in &rt.verts {
                    let expected =
                        maybe_yup(mat4_transform_pt(&rigid_m, asset_ref.positions[vi]), opts.convert_yup);
                    let drift = (posed_ref[vi] - expected).len();
                    if drift > rigid_acc[ri].max_drift {
                        rigid_acc[ri].max_drift = drift;
                        rigid_acc[ri].worst_time = t;
                        rigid_acc[ri].worst_vert = Some(vi);
                    }
                }
                for &(u, v, rest_len) in &rt.internal_edges {
                    let cur_len = (posed_ref[v] - posed_ref[u]).len();
                    let pct = ((cur_len - rest_len).abs() / rest_len) * 100.0;
                    if pct > rigid_acc[ri].max_internal_strain_pct {
                        rigid_acc[ri].max_internal_strain_pct = pct;
                    }
                }
            }

            // 3. Build one TriBvh per active partition referenced in `pairs_to_check`
            bvhs.clear();
            for (gname, tris) in &body_groups {
                if !tris.is_empty() && active_groups.contains(gname.as_str()) {
                    bvhs.insert(gname.as_str(), TriBvh::from_indexed_tris(&body_posed, tris));
                }
            }
            for (ai, att) in attached.iter().enumerate() {
                if !att.triangles.is_empty() && active_groups.contains(att.name.as_str()) {
                    bvhs.insert(
                        att.name.as_str(),
                        TriBvh::from_indexed_tris(&att_posed[ai], &att.triangles),
                    );
                }
            }

            for (pi, (pa, pb)) in pairs_to_check.iter().enumerate() {
                let (Some(ba), Some(bb)) = (bvhs.get(pa.as_str()), bvhs.get(pb.as_str())) else {
                    continue;
                };
                if ba.is_empty() || bb.is_empty() {
                    continue;
                }
                let (kind, dist, detail) = classify_tri_bvh_detailed(
                    ba,
                    bb,
                    opts.grazing_ratio,
                    opts.contact_tolerance,
                    opts.report_disjoint,
                    None,
                );
                let acc = &mut pair_acc[pi];
                match kind {
                    ContactKind::Intersecting => {
                        acc.intersecting_frames += 1;
                        let depth = detail.as_ref().map_or(0.0, |d| d.penetration_depth);
                        let tri_pairs = detail.as_ref().map_or(0, |d| d.colliding_tri_pairs);
                        if acc.worst_detail.is_none()
                            || depth > acc.max_penetration_depth
                            || (depth == acc.max_penetration_depth
                                && tri_pairs
                                    > acc.worst_detail.as_ref().map_or(0, |d| d.colliding_tri_pairs))
                        {
                            acc.max_penetration_depth = depth;
                            acc.worst_time = Some(t);
                            acc.worst_detail = detail;
                        }
                        let better_global = worst_hit.as_ref().is_none_or(|w| {
                            depth > w.penetration_depth
                                || (depth == w.penetration_depth && tri_pairs > w.colliding_tri_pairs)
                        });
                        if better_global {
                            worst_hit = Some(WorstFrameRef {
                                clip: clip_name.clone(),
                                time: t,
                                pair: format!("{pa}<->{pb}"),
                                penetration_depth: depth,
                                colliding_tri_pairs: tri_pairs,
                            });
                        }
                    }
                    ContactKind::FlushContact => {
                        acc.flush_frames += 1;
                    }
                    ContactKind::NearGap => {
                        acc.near_gap_frames += 1;
                        acc.min_clearance = Some(acc.min_clearance.map_or(dist, |m| m.min(dist)));
                    }
                    ContactKind::Disjoint => {
                        if opts.report_disjoint && dist.is_finite() {
                            acc.min_clearance = Some(acc.min_clearance.map_or(dist, |m| m.min(dist)));
                        }
                    }
                }
            }
        }

        for r in &rigid_acc {
            if r.max_drift > opts.rigid_drift_warn {
                any_rigid_drift_violation = true;
            }
        }
        if worst_strain
            .as_ref()
            .is_none_or(|w| max_edge_strain_pct > w.max_edge_strain_pct)
        {
            worst_strain = Some(WorstStrainRef {
                clip: clip_name.clone(),
                time: worst_edge_time,
                max_edge_strain_pct,
            });
        }
        let clip_hits: usize = pair_acc.iter().map(|p| p.intersecting_frames).sum();
        total_intersecting_hits += clip_hits;

        clip_reports.push(ClipAuditReport {
            name: clip_name,
            duration,
            frames_checked: sample_times.len(),
            max_edge_strain_pct,
            max_edge_stretch_abs,
            worst_edge_time,
            worst_edge_verts,
            worst_edge_joints,
            rigid_checks: rigid_acc,
            pairs: pair_acc,
            total_intersecting_hits: clip_hits,
        });
    }

    let attached_has_issues = attached_skinning
        .iter()
        .any(|a| a.unnormalized_verts > 0 || !a.weight_outliers.is_empty());
    let clean = total_intersecting_hits == 0
        && skinning.unnormalized_verts == 0
        && skinning.zero_weight_verts == 0
        && skinning.weight_outliers.is_empty()
        && !attached_has_issues
        && !any_rigid_drift_violation;

    RigAuditReport {
        asset: body.name.clone(),
        attached: attached_names,
        yup_converted: opts.convert_yup,
        clean,
        skinning,
        attached_skinning,
        clips: clip_reports,
        total_frames_checked,
        total_intersecting_hits,
        worst_hit,
        worst_strain,
    }
}

// ---------------------------------------------------------------------------
// Direct in-memory diagnostic clay PNG renderer (zero temp OBJ files)
// ---------------------------------------------------------------------------

fn group_clay_color(group: &str) -> [f32; 4] {
    match group {
        "torso" => [0.46, 0.58, 0.74, 1.0],
        "head" => [0.90, 0.80, 0.60, 1.0],
        "arm_l" | "fa_l" | "hd_l" => [0.30, 0.72, 0.56, 1.0],
        "arm_r" | "fa_r" | "hd_r" => [0.88, 0.54, 0.30, 1.0],
        "legs" => [0.52, 0.48, 0.68, 1.0],
        "other" => [0.64, 0.66, 0.70, 1.0],
        _ => [0.78, 0.30, 0.42, 1.0], // weapon / attached props
    }
}

/// Build an in-memory color-coded posed [`PolyMesh`] (Z-up) for one animation timestamp,
/// highlighting any BVH-colliding triangles in bright crimson and any topological weight-outlier
/// triangles in bright yellow.
pub fn build_posed_diagnostic_mesh(
    body: &RiggedAsset,
    attached: &[RiggedAsset],
    clip_name: Option<&str>,
    time_sec: f64,
    opts: &RigAuditOptions,
    outliers: &[WeightOutlier],
) -> PolyMesh {
    let clip_opt = clip_name.and_then(|cn| {
        body.clips
            .iter()
            .position(|c| c.name == cn || c.name.eq_ignore_ascii_case(cn))
    });
    let body_world = body.eval_world_matrices(clip_opt, time_sec);
    let mut body_posed = Vec::with_capacity(body.positions.len());
    body.skin_positions(&body_world, opts.convert_yup, &mut body_posed);

    let body_node_lookup: HashMap<&str, usize> = body
        .nodes
        .iter()
        .enumerate()
        .map(|(i, nd)| (nd.name.as_str(), i))
        .collect();
    let mut att_posed: Vec<Vec<Vec3>> = Vec::with_capacity(attached.len());
    for att in attached {
        let aw = att.eval_attached_world_matrices(
            &body_node_lookup,
            &body_world,
            clip_opt.map(|ci| body.clips[ci].name.as_str()),
            time_sec,
        );
        let mut p = Vec::with_capacity(att.positions.len());
        att.skin_positions(&aw, opts.convert_yup, &mut p);
        att_posed.push(p);
    }

    let body_groups = partition_body_triangles(body);
    let attached_names: Vec<String> = attached.iter().map(|a| a.name.clone()).collect();
    let pairs = select_contact_pairs(&body_groups, &attached_names, opts.subbones, opts.all_pairs);

    // Run single-frame BVH to locate exact colliding triangles for red highlight
    let mut bvhs: HashMap<String, TriBvh> = HashMap::new();
    let mut hit_masks: HashMap<String, Vec<bool>> = HashMap::new();
    for (gname, tris) in &body_groups {
        if !tris.is_empty() {
            bvhs.insert(gname.clone(), TriBvh::from_indexed_tris(&body_posed, tris));
            hit_masks.insert(gname.clone(), vec![false; tris.len()]);
        }
    }
    for (ai, att) in attached.iter().enumerate() {
        if !att.triangles.is_empty() {
            bvhs.insert(
                att.name.clone(),
                TriBvh::from_indexed_tris(&att_posed[ai], &att.triangles),
            );
            hit_masks.insert(att.name.clone(), vec![false; att.triangles.len()]);
        }
    }
    for (pa, pb) in &pairs {
        let (Some(ba), Some(bb)) = (bvhs.get(pa), bvhs.get(pb)) else {
            continue;
        };
        let mut ma = Vec::new();
        let mut mb = Vec::new();
        let (kind, _, _) = classify_tri_bvh_detailed(
            ba,
            bb,
            opts.grazing_ratio,
            opts.contact_tolerance,
            false,
            Some((&mut ma, &mut mb)),
        );
        if kind == ContactKind::Intersecting {
            if let Some(dst) = hit_masks.get_mut(pa) {
                for (d, h) in dst.iter_mut().zip(ma.iter()) {
                    *d |= *h;
                }
            }
            if let Some(dst) = hit_masks.get_mut(pb) {
                for (d, h) in dst.iter_mut().zip(mb.iter()) {
                    *d |= *h;
                }
            }
        }
    }

    let mut outlier_verts = vec![false; body.positions.len()];
    for out in outliers {
        for &vi in &out.vertex_indices {
            if vi < outlier_verts.len() {
                outlier_verts[vi] = true;
            }
        }
    }

    // Build combined PolyMesh with distinct clay materials + red collision + yellow outlier materials
    let mut mesh = PolyMesh::new();
    let mat_collision = mesh.add_material(Material {
        name: "collision_hit".into(),
        color: [1.0, 0.12, 0.12, 1.0],
        metallic: 0.05,
        roughness: 0.45,
        ..Material::default()
    });
    let mat_outlier = mesh.add_material(Material {
        name: "weight_outlier".into(),
        color: [1.0, 0.92, 0.10, 1.0],
        metallic: 0.05,
        roughness: 0.45,
        ..Material::default()
    });

    // Propagate exact sub-bone hit triangles onto primary body triangles without duplicating faces
    let mut subbone_hit_tris: HashSet<[usize; 3]> = HashSet::new();
    for sb in ["fa_l", "hd_l", "fa_r", "hd_r"] {
        if let (Some(tris), Some(mask)) = (body_groups.get(sb), hit_masks.get(sb)) {
            for (&tri, &hit) in tris.iter().zip(mask.iter()) {
                if hit {
                    subbone_hit_tris.insert(tri);
                }
            }
        }
    }

    let body_base_v = mesh.verts.len();
    for &p in &body_posed {
        mesh.add_vert(p);
    }
    for (gname, tris) in &body_groups {
        // Sub-bones are subsets of arm_l/arm_r — avoid duplicating triangles in render mesh.
        if matches!(gname.as_str(), "fa_l" | "hd_l" | "fa_r" | "hd_r") {
            continue;
        }
        let mat_id = mesh.add_material(Material {
            name: gname.clone(),
            color: group_clay_color(gname),
            metallic: 0.08,
            roughness: 0.55,
            ..Material::default()
        });
        let mask = hit_masks.get(gname);
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            let fi = mesh.add_face(
                SmallVec::from_slice(&[body_base_v + a, body_base_v + b, body_base_v + c]),
                0,
                Some(gname),
            );
            let is_hit = mask.is_some_and(|m| m.get(ti).copied().unwrap_or(false))
                || subbone_hit_tris.contains(&[a, b, c]);
            let is_out = outlier_verts[a] || outlier_verts[b] || outlier_verts[c];
            mesh.faces[fi].mat_id = if is_hit {
                mat_collision
            } else if is_out {
                mat_outlier
            } else {
                mat_id
            };
        }
    }

    for (ai, att) in attached.iter().enumerate() {
        let base_v = mesh.verts.len();
        for &p in &att_posed[ai] {
            mesh.add_vert(p);
        }
        let mat_id = mesh.add_material(Material {
            name: att.name.clone(),
            color: group_clay_color(&att.name),
            metallic: 0.25,
            roughness: 0.42,
            ..Material::default()
        });
        let mask = hit_masks.get(&att.name);
        for (ti, &[a, b, c]) in att.triangles.iter().enumerate() {
            let fi = mesh.add_face(
                SmallVec::from_slice(&[base_v + a, base_v + b, base_v + c]),
                0,
                Some(&att.name),
            );
            let is_hit = mask.is_some_and(|m| m.get(ti).copied().unwrap_or(false));
            mesh.faces[fi].mat_id = if is_hit { mat_collision } else { mat_id };
        }
    }

    mesh
}

/// Camera & pose parameters for [`render_rig_pose_png`] / [`render_rig_pose_png_bytes`].
#[derive(Debug, Clone, Copy)]
pub struct RigRenderOptions<'a> {
    pub clip_name: Option<&'a str>,
    pub time_sec: f64,
    pub size: usize,
    pub view: &'a str,
}

/// Render a posed diagnostic clay PNG directly into PNG bytes (zero GPU, zero temp `.obj` files).
pub fn render_rig_pose_png_bytes(
    body: &RiggedAsset,
    attached: &[RiggedAsset],
    render_opts: &RigRenderOptions<'_>,
    audit_opts: &RigAuditOptions,
    outliers: &[WeightOutlier],
) -> Result<Vec<u8>, String> {
    let mesh = build_posed_diagnostic_mesh(
        body,
        attached,
        render_opts.clip_name,
        render_opts.time_sec,
        audit_opts,
        outliers,
    );
    crate::render::render_view_png_bytes(&mesh, render_opts.size, render_opts.view)
}

/// Render a posed diagnostic clay PNG directly to disk (zero GPU, zero temp `.obj` files).
pub fn render_rig_pose_png(
    body: &RiggedAsset,
    attached: &[RiggedAsset],
    render_opts: &RigRenderOptions<'_>,
    audit_opts: &RigAuditOptions,
    outliers: &[WeightOutlier],
    path: &Path,
) -> Result<(), String> {
    let mesh = build_posed_diagnostic_mesh(
        body,
        attached,
        render_opts.clip_name,
        render_opts.time_sec,
        audit_opts,
        outliers,
    );
    crate::render::render_view_png(&mesh, path, render_opts.size, render_opts.view)
}

#[cfg(test)]
mod unit_tests {
    use super::{classify_joint_groups, is_primary_head_joint};

    #[test]
    fn joint_classifier_avoids_substring_collisions() {
        assert_eq!(classify_joint_groups("Forearm_R"), ("arm_r", Some("fa_r")));
        assert_eq!(classify_joint_groups("LeftForeArm"), ("arm_l", Some("fa_l")));
        assert_eq!(classify_joint_groups("Elbow_L"), ("arm_l", Some("fa_l")));
        assert_eq!(classify_joint_groups("UpperArm_R"), ("arm_r", None));
        assert_eq!(classify_joint_groups("DEF-upper_arm.L"), ("arm_l", None));
        assert_eq!(classify_joint_groups("Hand_L"), ("arm_l", Some("hd_l")));
        assert_eq!(classify_joint_groups("mixamorig:RightHandRing1"), ("arm_r", Some("hd_r")));
        assert_eq!(classify_joint_groups("Clavicle_R"), ("torso", None));
        assert_eq!(classify_joint_groups("BackPropRoot"), ("torso", None));
        assert_eq!(classify_joint_groups("WeaponRoot"), ("weapon", None));
        assert_eq!(classify_joint_groups("BowRoot"), ("weapon", None));
        assert_eq!(classify_joint_groups("Ear_L"), ("head", None));
        assert_eq!(classify_joint_groups("Head"), ("head", None));
        assert_eq!(classify_joint_groups("HeadTop"), ("head", None));
        assert_eq!(classify_joint_groups("ArmorPlate_L"), ("other", None));
        assert_eq!(classify_joint_groups("FrontLeg_L"), ("legs", None));
        assert_eq!(classify_joint_groups("Hoof_R"), ("legs", None));

        assert!(is_primary_head_joint("Head"));
        assert!(is_primary_head_joint("mixamorig:Head"));
        assert!(is_primary_head_joint("DEF-head"));
        assert!(!is_primary_head_joint("HeadTop"));
        assert!(!is_primary_head_joint("Head_End"));
    }
}
