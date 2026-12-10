//! End-to-end CLI tests for `sculta rig-audit` (JSON output, attached weapon GLB, clay PNG render,
//! and `--fail-on-hits` exit codes).

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

fn sculta_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sculta")
}

fn push_box(
    positions: &mut Vec<[f32; 3]>,
    joints: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u16>,
    center: [f32; 3],
    half: [f32; 3],
    joint: u8,
) {
    let base = positions.len() as u16;
    let [cx, cy, cz] = center;
    let [hx, hy, hz] = half;
    let corners = [
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ];
    for c in corners {
        positions.push(c);
        joints.push([joint, 0, 0, 0]);
        weights.push([1.0, 0.0, 0.0, 0.0]);
    }
    let tris: [[u16; 3]; 12] = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    for t in tris {
        indices.push(base + t[0]);
        indices.push(base + t[1]);
        indices.push(base + t[2]);
    }
}

fn build_glb(bin_chunks: &[(&[u8], Value)], mut root: Value) -> Vec<u8> {
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    for (bytes, mut acc) in bin_chunks.iter().cloned() {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let bv = views.len();
        views.push(json!({ "buffer": 0, "byteOffset": off, "byteLength": bytes.len() }));
        if let Some(obj) = acc.as_object_mut() {
            obj.insert("bufferView".into(), json!(bv));
        }
        accessors.push(acc);
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    if let Some(obj) = root.as_object_mut() {
        obj.insert("asset".into(), json!({ "version": "2.0" }));
        obj.insert("buffers".into(), json!([{ "byteLength": bin.len() }]));
        obj.insert("bufferViews".into(), Value::Array(views));
        obj.insert("accessors".into(), Value::Array(accessors));
    }
    let mut json_bytes = serde_json::to_vec(&root).expect("json");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    out
}

fn make_simple_rig(peak_x_shift: f32) -> (Vec<u8>, Vec<u8>) {
    let mut pos = Vec::new();
    let mut js = Vec::new();
    let mut ws = Vec::new();
    let mut idx = Vec::new();
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.0, 1.0, 0.0], [0.22, 0.30, 0.18], 0);
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.55, 1.0, 0.0], [0.10, 0.08, 0.08], 1);

    let pos_b: Vec<u8> = pos.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect();
    let j_b: Vec<u8> = js.iter().flat_map(|r| r.iter().copied()).collect();
    let w_b: Vec<u8> = ws.iter().flat_map(|w| w.iter().flat_map(|v| v.to_le_bytes())).collect();
    let i_b: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ibms: Vec<f32> = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.55, -1.0, 0.0, 1.0,
    ]
    .into();
    let ibm_b: Vec<u8> = ibms.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t_b: Vec<u8> = [0.0f32, 0.5, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let tr_b: Vec<u8> = [0.55f32, 0.0, 0.0, peak_x_shift, 0.0, 0.0, 0.55, 0.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let body = build_glb(
        &[
            (&pos_b, json!({ "componentType": 5126, "count": pos.len(), "type": "VEC3" })),
            (&j_b, json!({ "componentType": 5121, "count": js.len(), "type": "VEC4" })),
            (&w_b, json!({ "componentType": 5126, "count": ws.len(), "type": "VEC4" })),
            (&i_b, json!({ "componentType": 5123, "count": idx.len(), "type": "SCALAR" })),
            (&ibm_b, json!({ "componentType": 5126, "count": 2, "type": "MAT4" })),
            (&t_b, json!({ "componentType": 5126, "count": 3, "type": "SCALAR" })),
            (&tr_b, json!({ "componentType": 5126, "count": 3, "type": "VEC3" })),
        ],
        json!({
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Body", "mesh": 0, "skin": 0 },
                { "name": "SpineUpper", "translation": [0.0, 1.0, 0.0], "children": [2] },
                { "name": "Forearm_R", "translation": [0.55, 0.0, 0.0] },
            ],
            "skins": [{ "joints": [1, 2], "inverseBindMatrices": 4 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }, "indices": 3 }] }],
            "animations": [{
                "name": "swing",
                "samplers": [{ "input": 5, "interpolation": "LINEAR", "output": 6 }],
                "channels": [{ "sampler": 0, "target": { "node": 2, "path": "translation" } }]
            }]
        }),
    );

    // Attached weapon parented to Forearm_R by shared name
    let mut wpos = Vec::new();
    let mut wjs = Vec::new();
    let mut wws = Vec::new();
    let mut widx = Vec::new();
    push_box(&mut wpos, &mut wjs, &mut wws, &mut widx, [0.75, 1.0, 0.0], [0.10, 0.05, 0.05], 0);
    let wp_b: Vec<u8> = wpos.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect();
    let wj_b: Vec<u8> = wjs.iter().flat_map(|r| r.iter().copied()).collect();
    let ww_b: Vec<u8> = wws.iter().flat_map(|w| w.iter().flat_map(|v| v.to_le_bytes())).collect();
    let wi_b: Vec<u8> = widx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wibm_b: Vec<u8> = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.55, -1.0, 0.0, 1.0,
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();

    let weapon = build_glb(
        &[
            (&wp_b, json!({ "componentType": 5126, "count": wpos.len(), "type": "VEC3" })),
            (&wj_b, json!({ "componentType": 5121, "count": wjs.len(), "type": "VEC4" })),
            (&ww_b, json!({ "componentType": 5126, "count": wws.len(), "type": "VEC4" })),
            (&wi_b, json!({ "componentType": 5123, "count": widx.len(), "type": "SCALAR" })),
            (&wibm_b, json!({ "componentType": 5126, "count": 1, "type": "MAT4" })),
        ],
        json!({
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Weapon", "mesh": 0, "skin": 0 },
                { "name": "Forearm_R", "translation": [0.55, 1.0, 0.0] },
            ],
            "skins": [{ "joints": [1], "inverseBindMatrices": 4 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }, "indices": 3 }] }],
        }),
    );

    (body, weapon)
}

#[test]
fn cli_rig_audit_clean_and_colliding_with_render_and_exit_codes() {
    let dir = std::env::temp_dir().join(format!("sculta_rig_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cleanup = |p: &PathBuf| {
        let _ = std::fs::remove_dir_all(p);
    };

    // 1. Clean rig -> exit 0
    let (clean_body, clean_item) = make_simple_rig(0.75);
    let bp_ok = dir.join("ok_body.glb");
    let ip_ok = dir.join("ok_item.glb");
    std::fs::write(&bp_ok, clean_body).expect("write body");
    std::fs::write(&ip_ok, clean_item).expect("write item");

    let out_ok = Command::new(sculta_bin())
        .args([
            "rig-audit",
            "--json",
            "--subbones",
            "--fail-on-hits",
            "--attach",
        ])
        .arg(&ip_ok)
        .arg(&bp_ok)
        .output()
        .expect("run sculta rig-audit");
    assert_eq!(
        out_ok.status.code(),
        Some(0),
        "clean rig must exit 0; stderr={}",
        String::from_utf8_lossy(&out_ok.stderr)
    );
    let json_ok: Value = serde_json::from_slice(&out_ok.stdout).expect("json parse");
    assert_eq!(json_ok["ok"], true);
    assert_eq!(json_ok["clean"], true);
    assert_eq!(json_ok["total_intersecting_hits"], 0);

    // 2. Colliding rig -> exit 3 with --fail-on-hits + diagnostic PNG rendered
    let (hit_body, hit_item) = make_simple_rig(0.0);
    let bp_hit = dir.join("hit_body.glb");
    let ip_hit = dir.join("hit_item.glb");
    let png_hit = dir.join("hit_diag.png");
    std::fs::write(&bp_hit, hit_body).expect("write hit body");
    std::fs::write(&ip_hit, hit_item).expect("write hit item");

    let out_hit = Command::new(sculta_bin())
        .args([
            "rig-audit",
            "--json",
            "--subbones",
            "--fail-on-hits",
            "--size",
            "256",
            "--render",
        ])
        .arg(&png_hit)
        .arg("--attach")
        .arg(&ip_hit)
        .arg(&bp_hit)
        .output()
        .expect("run sculta rig-audit colliding");
    assert_eq!(
        out_hit.status.code(),
        Some(3),
        "colliding rig with --fail-on-hits must exit 3; stdout={}",
        String::from_utf8_lossy(&out_hit.stdout)
    );
    let json_hit: Value = serde_json::from_slice(&out_hit.stdout).expect("json parse");
    assert_eq!(json_hit["ok"], true);
    assert_eq!(json_hit["clean"], false);
    assert!(json_hit["total_intersecting_hits"].as_u64().unwrap_or(0) > 0);
    let png_bytes = std::fs::read(&png_hit).expect("read diagnostic png");
    assert_eq!(&png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    cleanup(&dir);
}
