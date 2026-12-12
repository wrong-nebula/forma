//! Exact GLB 2.0 binary writer for UE5.4+ Interchange.
//!
//! - Keeps coordinates in meters, Y-up RH (glTF 2.0 mandated units; UE5 Interchange converts m -> cm).
//! - Uses split, tightly-packed per-attribute bufferViews (4-byte aligned inside BIN).
//! - Enforces glTF 2.0 §3.7.2.1 `u16` max-vertex rule (`positions.len() <= 65535`, max index `65534`).
//! - Emits canonical LOD0 materials (with `alphaMode: "BLEND"` when alpha < 1.0) in every LOD GLB
//!   and places `UBX_`/`UCX_` colliders as sibling nodes.

use crate::hygiene::{aabb_f32, canon_f32};
use crate::CompiledAsset;
use serde_json::json;
use std::collections::BTreeSet;
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[inline]
fn pad4_bin(bin: &mut Vec<u8>) {
    while (bin.len() & 3) != 0 {
        bin.push(0);
    }
}

fn append_floats<const N: usize>(bin: &mut Vec<u8>, data: &[[f32; N]]) -> (usize, usize) {
    pad4_bin(bin);
    let offset = bin.len();
    for &value in data.iter().flatten() {
        bin.extend_from_slice(&canon_f32(value).to_le_bytes());
    }
    (offset, bin.len() - offset)
}

fn append_indices(bin: &mut Vec<u8>, vert_count: usize, indices: &[u32]) -> (usize, usize, u32) {
    pad4_bin(bin);
    let off = bin.len();
    // glTF 2.0 §3.7.2.1: 0xFFFF is reserved primitive-restart, so max u16 index is 65534 (<= 65535 verts)
    let use_u16 = vert_count <= 65535 && indices.iter().all(|&i| i < 65535);
    let (ctype, blen) = if use_u16 {
        for &ix in indices {
            bin.extend_from_slice(&(ix as u16).to_le_bytes());
        }
        (5123u32, indices.len() * 2)
    } else {
        for &ix in indices {
            bin.extend_from_slice(&ix.to_le_bytes());
        }
        (5125u32, indices.len() * 4)
    };
    pad4_bin(bin);
    (off, blen, ctype)
}

pub fn emit_glb_bytes(
    asset: &CompiledAsset,
    lod_level: u8,
    include_colliders: bool,
) -> Result<Vec<u8>, String> {
    let lod = asset
        .lods
        .iter()
        .find(|l| l.level == lod_level)
        .ok_or_else(|| format!("CompiledAsset has no LOD{lod_level}"))?;
    let mut bin: Vec<u8> = Vec::with_capacity(4096);
    let mut bviews: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();

    let mut push_bv = |off: usize, blen: usize, target: u32| -> usize {
        let idx = bviews.len();
        bviews.push(format!(
            r#"{{"buffer":0,"byteOffset":{off},"byteLength":{blen},"target":{target}}}"#
        ));
        idx
    };

    // Pack render primitives
    let mut prim_jsons: Vec<String> = Vec::with_capacity(lod.primitives.len());
    for p in &lod.primitives {
        let (pmin, pmax) = aabb_f32(&p.positions);
        let (pos_off, pos_len) = append_floats(&mut bin, &p.positions);
        let pos_bv = push_bv(pos_off, pos_len, 34962);
        let pos_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
            p.positions.len(), pmin[0], pmin[1], pmin[2], pmax[0], pmax[1], pmax[2]
        ));

        let (nrm_off, nrm_len) = append_floats(&mut bin, &p.normals);
        let nrm_bv = push_bv(nrm_off, nrm_len, 34962);
        let nrm_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3"}}"#,
            p.normals.len()
        ));

        let mut attrs = format!(r#""POSITION":{pos_acc},"NORMAL":{nrm_acc}"#);

        if let Some(ref tans) = p.tangents {
            let (t_off, t_len) = append_floats(&mut bin, tans);
            let t_bv = push_bv(t_off, t_len, 34962);
            let t_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{t_bv},"componentType":5126,"count":{},"type":"VEC4"}}"#,
                tans.len()
            ));
            attrs.push_str(&format!(r#","TANGENT":{t_acc}"#));
        }

        let (uv0_off, uv0_len) = append_floats(&mut bin, &p.uv0);
        let uv0_bv = push_bv(uv0_off, uv0_len, 34962);
        let uv0_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{uv0_bv},"componentType":5126,"count":{},"type":"VEC2"}}"#,
            p.uv0.len()
        ));
        attrs.push_str(&format!(r#","TEXCOORD_0":{uv0_acc}"#));

        if let Some(ref u1) = p.uv1 {
            let (u1_off, u1_len) = append_floats(&mut bin, u1);
            let u1_bv = push_bv(u1_off, u1_len, 34962);
            let u1_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{u1_bv},"componentType":5126,"count":{},"type":"VEC2"}}"#,
                u1.len()
            ));
            attrs.push_str(&format!(r#","TEXCOORD_1":{u1_acc}"#));
        }

        let (idx_off, idx_len, idx_ctype) = append_indices(&mut bin, p.positions.len(), &p.indices);
        let idx_bv = push_bv(idx_off, idx_len, 34963);
        let idx_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
            p.indices.len()
        ));

        let mat_idx = p.mat_id as usize;
        prim_jsons.push(format!(
            r#"{{"attributes":{{{attrs}}},"indices":{idx_acc},"material":{mat_idx},"mode":4}}"#
        ));
    }

    let mut meshes_json: Vec<String> = vec![format!(
        r#"{{"name":"{}","primitives":[{}]}}"#,
        json_escape(&asset.name),
        prim_jsons.join(",")
    )];

    let mut nodes_json = vec![format!(
        r#"{{"mesh":0,"name":"{}"}}"#,
        json_escape(&asset.name)
    )];

    let mut scene_nodes: Vec<String> = vec!["0".into()];

    // Sibling UCX_/UBX_ collider nodes (POSITION + INDICES only, no materials)
    if include_colliders {
        for col in &asset.colliders {
            let (cmin, cmax) = aabb_f32(&col.positions);
            let (pos_off, pos_len) = append_floats(&mut bin, &col.positions);
            let pos_bv = push_bv(pos_off, pos_len, 34962);
            let pos_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
                col.positions.len(), cmin[0], cmin[1], cmin[2], cmax[0], cmax[1], cmax[2]
            ));

            let (idx_off, idx_len, idx_ctype) =
                append_indices(&mut bin, col.positions.len(), &col.indices);
            let idx_bv = push_bv(idx_off, idx_len, 34963);
            let idx_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
                col.indices.len()
            ));

            let mesh_idx = meshes_json.len();
            meshes_json.push(format!(
                r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc}}},"indices":{idx_acc},"mode":4}}]}}"#,
                json_escape(&col.name)
            ));
            let node_idx = nodes_json.len();
            nodes_json.push(format!(
                r#"{{"mesh":{mesh_idx},"name":"{}"}}"#,
                json_escape(&col.name)
            ));
            scene_nodes.push(node_idx.to_string());
        }
    }

    // Full canonical LOD0 material slot list (alphaMode: "BLEND" when alpha < 1.0)
    let mut used_extensions = BTreeSet::new();
    let mats_json: Vec<String> = asset
        .materials
        .iter()
        .map(|m| {
            let color = m.color.map(|value| canon_f32(value.clamp(0.0, 1.0)));
            let mut mat = json!({
                "name": m.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": color,
                    "metallicFactor": m.metallic.clamp(0.0, 1.0),
                    "roughnessFactor": m.roughness.clamp(0.0, 1.0),
                }
            });
            if color[3] < 1.0 {
                mat["alphaMode"] = json!("BLEND");
            }
            if m.double_sided {
                mat["doubleSided"] = json!(true);
            }
            let mut extensions = serde_json::Map::new();
            let emissive = m.emissive.map(|value| value.clamp(0.0, 1.0));
            if m.emissive_strength > 0.0 && emissive.iter().any(|value| *value > 0.0) {
                mat["emissiveFactor"] = json!(emissive);
                if m.emissive_strength != 1.0 {
                    extensions.insert(
                        "KHR_materials_emissive_strength".to_owned(),
                        json!({"emissiveStrength": m.emissive_strength}),
                    );
                }
            }
            if m.transmission > 0.0 {
                extensions.insert(
                    "KHR_materials_transmission".to_owned(),
                    json!({"transmissionFactor": m.transmission.min(1.0)}),
                );
            }
            let ior = m.ior.clamp(1.0, 3.0);
            if ior != 1.5 {
                extensions.insert("KHR_materials_ior".to_owned(), json!({"ior": ior}));
            }
            if !extensions.is_empty() {
                used_extensions.extend(extensions.keys().cloned());
                mat["extensions"] = json!(extensions);
            }
            mat.to_string()
        })
        .collect();
    let extensions_json = if used_extensions.is_empty() {
        String::new()
    } else {
        format!(",\"extensionsUsed\":{}", json!(used_extensions))
    };

    pad4_bin(&mut bin);
    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"sculta-ue {}"}},"scene":0,"scenes":[{{"nodes":[{}]}}],"nodes":[{}],"meshes":[{}],"materials":[{}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]{extensions_json}}}"#,
        env!("CARGO_PKG_VERSION"),
        scene_nodes.join(","),
        nodes_json.join(","),
        meshes_json.join(","),
        mats_json.join(","),
        bin.len(),
        bviews.join(","),
        accs.join(","),
    )
    .into_bytes();

    // GLB 2.0: JSON padded with 0x20 spaces, BIN padded with 0x00 bytes to 4B boundary
    while (json_bytes.len() & 3) != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    if total_len > u32::MAX as usize
        || json_bytes.len() > u32::MAX as usize
        || bin.len() > u32::MAX as usize
    {
        return Err("GLB exceeds 4 GiB u32 container limit".into());
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}
