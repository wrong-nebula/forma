//! Integration tests for pure-Rust glTF 2.0 rigged asset loading, FK/LBS animation evaluation,
//! topological weight-outlier detection, rigid-part drift forensics, animated BVH sweeps, and
//! in-memory diagnostic clay PNG rendering.

use sculta_core::{
    audit_rig, render_rig_pose_png_bytes, RigAuditOptions, RigRenderOptions, RiggedAsset,
};
use serde_json::{json, Value};

/// Append a box (8 vertices, 12 outward triangles) to vertex/index/skin arrays in glTF Y-up space.
fn push_box(
    positions: &mut Vec<[f32; 3]>,
    joints: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u16>,
    center: [f32; 3],
    half: [f32; 3],
    joint: u8,
) -> std::ops::Range<usize> {
    let base = positions.len();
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
    let b = base as u16;
    let tris: [[u16; 3]; 12] = [
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [3, 7, 6],
        [3, 6, 2], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    for t in tris {
        indices.push(b + t[0]);
        indices.push(b + t[1]);
        indices.push(b + t[2]);
    }
    base..positions.len()
}

/// Append a triangulated open/closed cylinder sleeve along +X (good for testing 1-ring adjacency).
#[expect(
    clippy::too_many_arguments,
    reason = "concise procedural test-mesh cylinder sleeve helper"
)]
fn push_sleeve_x(
    positions: &mut Vec<[f32; 3]>,
    joints: &mut Vec<[u8; 4]>,
    weights: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u16>,
    origin: [f32; 3],
    len: f32,
    radius: f32,
    rings: usize,
    segs: usize,
    joint: u8,
) -> std::ops::Range<usize> {
    let base = positions.len();
    for r in 0..=rings {
        let x = origin[0] + len * (r as f32 / rings as f32);
        for s in 0..segs {
            let ang = std::f32::consts::TAU * (s as f32 / segs as f32);
            positions.push([
                x,
                origin[1] + radius * ang.cos(),
                origin[2] + radius * ang.sin(),
            ]);
            joints.push([joint, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let sn = (s + 1) % segs;
            let a = (base + r * segs + s) as u16;
            let b = (base + r * segs + sn) as u16;
            let c = (base + (r + 1) * segs + sn) as u16;
            let d = (base + (r + 1) * segs + s) as u16;
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    base..positions.len()
}

struct GlbBuilder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl GlbBuilder {
    fn new() -> Self {
        Self {
            bin: Vec::new(),
            views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn push_bytes(&mut self, data: &[u8]) -> usize {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        let off = self.bin.len();
        self.bin.extend_from_slice(data);
        let bv = self.views.len();
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": data.len(),
        }));
        bv
    }

    fn add_f32_accessor(&mut self, data: &[f32], count: usize, ty: &str) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.push_bytes(&raw);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5126,
            "count": count,
            "type": ty,
        }));
        idx
    }

    fn add_u8x4_accessor(&mut self, data: &[[u8; 4]]) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for row in data {
            raw.extend_from_slice(row);
        }
        let bv = self.push_bytes(&raw);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5121,
            "count": data.len(),
            "type": "VEC4",
        }));
        idx
    }

    fn add_u16_indices(&mut self, data: &[u16]) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 2);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.push_bytes(&raw);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5123,
            "count": data.len(),
            "type": "SCALAR",
        }));
        idx
    }

    fn finish(mut self, mut root: Value) -> Vec<u8> {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        if let Some(obj) = root.as_object_mut() {
            obj.insert("asset".into(), json!({ "version": "2.0" }));
            obj.insert("buffers".into(), json!([{ "byteLength": self.bin.len() }]));
            obj.insert("bufferViews".into(), Value::Array(self.views));
            obj.insert("accessors".into(), Value::Array(self.accessors));
        }
        let mut json_bytes = serde_json::to_vec(&root).expect("json serialize");
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + self.bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&self.bin);
        glb
    }
}

fn col_major_translate_inv(t: [f32; 3]) -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        -t[0], -t[1], -t[2], 1.0,
    ]
}

fn quat_y(deg: f32) -> [f32; 4] {
    let half = deg.to_radians() * 0.5;
    [0.0, half.sin(), 0.0, half.cos()]
}

/// Build a paired synthetic humanoid `body.glb` + attached `weapon.glb` (0 animations in weapon).
/// `swing_peak_deg`: yaw of `UpperArm_R` around Y at `t = 0.5s` (`-35` clears torso; `+95` swings arm+weapon right through torso).
fn make_humanoid_pair(swing_peak_deg: f32) -> (Vec<u8>, Vec<u8>) {
    // Joint layout (indices in skin.joints):
    // 0: SpineUpper @ (0, 1.2, 0)
    // 1: Head       @ (0, 1.65, 0)  (child of SpineUpper, local t=(0, 0.45, 0))
    // 2: UpperArm_R @ (0.35, 1.4, 0) (child of SpineUpper, local t=(0.35, 0.2, 0))
    // 3: Forearm_R  @ (0.65, 1.4, 0) (child of UpperArm_R, local t=(0.30, 0, 0))
    // 4: WeaponRoot @ (0.95, 1.4, 0) (child of Forearm_R,  local t=(0.30, 0, 0))
    let rest_world = [
        [0.0, 1.2, 0.0],
        [0.0, 1.65, 0.0],
        [0.35, 1.4, 0.0],
        [0.65, 1.4, 0.0],
        [0.95, 1.4, 0.0],
    ];
    let mut ibms = Vec::with_capacity(5 * 16);
    for rw in rest_world {
        ibms.extend_from_slice(&col_major_translate_inv(rw));
    }

    // Body mesh: torso + head + right upper arm + right forearm
    let mut pos = Vec::new();
    let mut js = Vec::new();
    let mut ws = Vec::new();
    let mut idx = Vec::new();
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.0, 1.2, 0.0], [0.22, 0.30, 0.16], 0);
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.0, 1.68, 0.0], [0.12, 0.13, 0.12], 1);
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.50, 1.4, 0.0], [0.12, 0.06, 0.06], 2);
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.80, 1.4, 0.0], [0.13, 0.055, 0.055], 3);

    let mut gb = GlbBuilder::new();
    let pos_flat: Vec<f32> = pos.iter().flat_map(|p| p.iter().copied()).collect();
    let w_flat: Vec<f32> = ws.iter().flat_map(|w| w.iter().copied()).collect();
    let pos_acc = gb.add_f32_accessor(&pos_flat, pos.len(), "VEC3");
    let j_acc = gb.add_u8x4_accessor(&js);
    let w_acc = gb.add_f32_accessor(&w_flat, ws.len(), "VEC4");
    let idx_acc = gb.add_u16_indices(&idx);
    let ibm_acc = gb.add_f32_accessor(&ibms, 5, "MAT4");

    // Swing animation on UpperArm_R (node 3) and Forearm_R (node 4):
    // t = [0.0, 0.5, 1.0]
    let t_acc = gb.add_f32_accessor(&[0.0, 0.5, 1.0], 3, "SCALAR");
    let r_ua: Vec<f32> = [quat_y(0.0), quat_y(swing_peak_deg), quat_y(0.0)]
        .into_iter()
        .flatten()
        .collect();
    let r_ua_acc = gb.add_f32_accessor(&r_ua, 3, "VEC4");
    let r_fa: Vec<f32> = [quat_y(0.0), quat_y(swing_peak_deg * 0.95), quat_y(0.0)]
        .into_iter()
        .flatten()
        .collect();
    let r_fa_acc = gb.add_f32_accessor(&r_fa, 3, "VEC4");

    // Nodes: 0=BodyMesh, 1=SpineUpper, 2=Head, 3=UpperArm_R, 4=Forearm_R, 5=WeaponRoot
    let body_glb = gb.finish(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "BodyMesh", "mesh": 0, "skin": 0 },
            { "name": "SpineUpper", "translation": [0.0, 1.2, 0.0], "children": [2, 3] },
            { "name": "Head", "translation": [0.0, 0.45, 0.0] },
            { "name": "UpperArm_R", "translation": [0.35, 0.2, 0.0], "children": [4] },
            { "name": "Forearm_R", "translation": [0.30, 0.0, 0.0], "children": [5] },
            { "name": "WeaponRoot", "translation": [0.30, 0.0, 0.0] },
        ],
        "skins": [{
            "joints": [1, 2, 3, 4, 5],
            "inverseBindMatrices": ibm_acc,
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc },
                "indices": idx_acc,
            }]
        }],
        "animations": [{
            "name": "attack",
            "samplers": [
                { "input": t_acc, "interpolation": "LINEAR", "output": r_ua_acc },
                { "input": t_acc, "interpolation": "LINEAR", "output": r_fa_acc },
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 3, "path": "rotation" } },
                { "sampler": 1, "target": { "node": 4, "path": "rotation" } },
            ]
        }]
    }));

    // Attached weapon GLB (0 animations, skinned 100% to WeaponRoot)
    let mut wpos = Vec::new();
    let mut wjs = Vec::new();
    let mut wws = Vec::new();
    let mut widx = Vec::new();
    push_box(
        &mut wpos,
        &mut wjs,
        &mut wws,
        &mut widx,
        [1.15, 1.4, 0.0],
        [0.24, 0.04, 0.04],
        0,
    );
    let mut wb = GlbBuilder::new();
    let wp_flat: Vec<f32> = wpos.iter().flat_map(|p| p.iter().copied()).collect();
    let ww_flat: Vec<f32> = wws.iter().flat_map(|w| w.iter().copied()).collect();
    let wp_acc = wb.add_f32_accessor(&wp_flat, wpos.len(), "VEC3");
    let wj_acc = wb.add_u8x4_accessor(&wjs);
    let ww_acc = wb.add_f32_accessor(&ww_flat, wws.len(), "VEC4");
    let wi_acc = wb.add_u16_indices(&widx);
    let wibm_acc = wb.add_f32_accessor(&col_major_translate_inv([0.95, 1.4, 0.0]), 1, "MAT4");
    let weapon_glb = wb.finish(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "WeaponMesh", "mesh": 0, "skin": 0 },
            { "name": "WeaponRoot", "translation": [0.95, 1.4, 0.0] },
        ],
        "skins": [{
            "joints": [1],
            "inverseBindMatrices": wibm_acc,
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": wp_acc, "JOINTS_0": wj_acc, "WEIGHTS_0": ww_acc },
                "indices": wi_acc,
            }]
        }]
    }));

    (body_glb, weapon_glb)
}

#[test]
fn clean_rig_with_attached_weapon_passes_all_audits() {
    let (body_bytes, weapon_bytes) = make_humanoid_pair(-35.0);
    let body = RiggedAsset::from_glb_bytes(&body_bytes, "hero").expect("parse body");
    let weapon = RiggedAsset::from_glb_bytes(&weapon_bytes, "sword").expect("parse weapon");

    let opts = RigAuditOptions {
        subbones: true,
        report_disjoint: true,
        ..RigAuditOptions::default()
    };
    let rep = audit_rig(&body, &[weapon], &opts);
    assert!(
        rep.clean,
        "expected clean rig, got:\n{}\npairs={:#?}",
        rep.summary_text(0.0),
        rep.clips[0].pairs
    );
    assert_eq!(rep.total_intersecting_hits, 0);
    assert_eq!(rep.skinning.unnormalized_verts, 0);
    assert_eq!(rep.skinning.zero_weight_verts, 0);
    assert!(rep.skinning.weight_outliers.is_empty());
    assert_eq!(rep.clips.len(), 1);
    assert_eq!(rep.clips[0].frames_checked, 3);
    for rc in &rep.clips[0].rigid_checks {
        assert!(rc.max_drift < 1e-6, "rigid region {} drifted by {}", rc.region, rc.max_drift);
    }
    let weapon_pair = rep.clips[0]
        .pairs
        .iter()
        .find(|p| (p.a == "sword" && p.b == "torso") || (p.a == "torso" && p.b == "sword"))
        .expect("torso<->sword pair must be checked");
    assert_eq!(weapon_pair.intersecting_frames, 0);
    assert!(
        weapon_pair.min_clearance.is_some_and(|c| c > 0.2),
        "expected clear positive gap, got {:?}",
        weapon_pair.min_clearance
    );
}

#[test]
fn detects_animated_arm_and_weapon_torso_clipping_and_renders_png() {
    // Positive 120 deg Y rotation swings UpperArm_R/Forearm_R/sword right across the torso center!
    let (body_bytes, weapon_bytes) = make_humanoid_pair(120.0);
    let body = RiggedAsset::from_glb_bytes(&body_bytes, "hero").expect("parse body");
    let weapon = RiggedAsset::from_glb_bytes(&weapon_bytes, "sword").expect("parse weapon");

    let opts = RigAuditOptions {
        subbones: true,
        sample_fps: Some(10.0),
        ..RigAuditOptions::default()
    };
    let rep = audit_rig(&body, std::slice::from_ref(&weapon), &opts);
    assert!(!rep.clean, "swinging arm+sword through torso must fail audit");
    assert!(rep.total_intersecting_hits > 0);
    let wh = rep.worst_hit.as_ref().expect("worst_hit must be populated");
    assert_eq!(wh.clip, "attack");
    assert!(wh.penetration_depth > 0.0, "got depth {}", wh.penetration_depth);
    assert!(wh.colliding_tri_pairs > 0);

    // Must detect weapon <-> torso OR fa_r <-> torso collision
    let clip = &rep.clips[0];
    let has_torso_hit = clip.pairs.iter().any(|p| {
        p.intersecting_frames > 0 && (p.a == "torso" || p.b == "torso")
    });
    assert!(has_torso_hit, "expected torso collision in pairs: {:?}", clip.pairs);

    // Direct in-memory diagnostic clay PNG render (no temp .obj files!)
    let ropts = RigRenderOptions {
        clip_name: Some(&wh.clip),
        time_sec: wh.time,
        size: 256,
        view: "quad",
    };
    let png = render_rig_pose_png_bytes(&body, &[weapon], &ropts, &opts, &rep.skinning.weight_outliers)
        .expect("clay PNG render failed");
    assert!(png.len() > 1024);
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
}

#[test]
fn detects_topological_weight_outlier_seam_mismatch_and_head_bleed() {
    // 0: SpineUpper, 1: Head, 2: UpperArm_R, 3: Forearm_R
    let rest_world = [
        [0.0, 1.2, 0.0],
        [0.0, 1.65, 0.0],
        [0.35, 1.4, 0.0],
        [0.65, 1.4, 0.0],
    ];
    let mut ibms = Vec::new();
    for rw in rest_world {
        ibms.extend_from_slice(&col_major_translate_inv(rw));
    }

    let mut pos = Vec::new();
    let mut js = Vec::new();
    let mut ws = Vec::new();
    let mut idx = Vec::new();
    let head_range = push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.0, 1.68, 0.0], [0.12, 0.13, 0.12], 1);
    let arm_range = push_sleeve_x(
        &mut pos, &mut js, &mut ws, &mut idx,
        [0.65, 1.4, 0.0], 0.35, 0.06, 4, 8, 3,
    );

    // 1. Inject ONE isolated Bone-Heat elbow outlier in the middle of the Forearm_R sleeve:
    //    92% SpineUpper + 8% Forearm_R while 100% of its 1-ring neighbors are 100% Forearm_R.
    let spike_v = arm_range.start + 2 * 8 + 3;
    js[spike_v] = [0, 3, 0, 0];
    ws[spike_v] = [0.92, 0.08, 0.0, 0.0];

    // 2. Inject ONE Head vertex bled onto UpperArm_R (causes face contortion when arm swings!).
    let bleed_head_v = head_range.start;
    js[bleed_head_v] = [1, 2, 0, 0];
    ws[bleed_head_v] = [0.70, 0.30, 0.0, 0.0];

    // 3. Inject an intentional coincident UV-seam duplicate vertex with mismatched weights.
    let seam_base = arm_range.start;
    let dup_v = pos.len();
    pos.push(pos[seam_base]);
    js.push([3, 2, 0, 0]);
    ws.push([0.60, 0.40, 0.0, 0.0]);
    // Reference it in a non-degenerate triangle
    idx.extend_from_slice(&[dup_v as u16, (arm_range.start + 1) as u16, (arm_range.start + 9) as u16]);

    let mut gb = GlbBuilder::new();
    let pos_flat: Vec<f32> = pos.iter().flat_map(|p| p.iter().copied()).collect();
    let w_flat: Vec<f32> = ws.iter().flat_map(|w| w.iter().copied()).collect();
    let pos_acc = gb.add_f32_accessor(&pos_flat, pos.len(), "VEC3");
    let j_acc = gb.add_u8x4_accessor(&js);
    let w_acc = gb.add_f32_accessor(&w_flat, ws.len(), "VEC4");
    let idx_acc = gb.add_u16_indices(&idx);
    let ibm_acc = gb.add_f32_accessor(&ibms, 4, "MAT4");
    let t_acc = gb.add_f32_accessor(&[0.0, 0.5], 2, "SCALAR");
    let r_ua: Vec<f32> = [quat_y(0.0), quat_y(60.0)].into_iter().flatten().collect();
    let r_ua_acc = gb.add_f32_accessor(&r_ua, 2, "VEC4");

    let glb = gb.finish(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "BodyMesh", "mesh": 0, "skin": 0 },
            { "name": "SpineUpper", "translation": [0.0, 1.2, 0.0], "children": [2, 3] },
            { "name": "Head", "translation": [0.0, 0.45, 0.0] },
            { "name": "UpperArm_R", "translation": [0.35, 0.2, 0.0], "children": [4] },
            { "name": "Forearm_R", "translation": [0.30, 0.0, 0.0] },
        ],
        "skins": [{
            "joints": [1, 2, 3, 4],
            "inverseBindMatrices": ibm_acc,
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc },
                "indices": idx_acc,
            }]
        }],
        "animations": [{
            "name": "cast",
            "samplers": [{ "input": t_acc, "interpolation": "LINEAR", "output": r_ua_acc }],
            "channels": [{ "sampler": 0, "target": { "node": 3, "path": "rotation" } }]
        }]
    }));

    let asset = RiggedAsset::from_glb_bytes(&glb, "forensics_fixture").expect("parse fixture");
    let rep = audit_rig(&asset, &[], &RigAuditOptions::default());
    assert!(!rep.clean);

    // Verify topological 1-ring outlier detector caught the exact spike vertex!
    let spike = rep
        .skinning
        .weight_outliers
        .iter()
        .find(|o| o.vertex_indices.contains(&spike_v))
        .expect("1-ring outlier detector must catch injected SpineUpper elbow spike");
    assert_eq!(spike.dominant_joint, "SpineUpper");
    assert_eq!(spike.neighbor_dominant_joint, "Forearm_R");
    assert!(spike.cosine_similarity < 0.20);

    // Verify UV-seam weight spread caught the mismatched duplicate vertex!
    assert!(
        (rep.skinning.max_seam_weight_spread - 0.40).abs() < 1e-4,
        "expected ~0.40 seam spread, got {}",
        rep.skinning.max_seam_weight_spread
    );
    assert!(rep.skinning.seam_mismatches >= 1);

    // Verify Head rigid-drift check caught the face bleed onto UpperArm_R!
    let head_check = rep.clips[0]
        .rigid_checks
        .iter()
        .find(|r| r.region == "head")
        .expect("Head rigid check must be auto-enabled");
    assert!(
        head_check.max_drift > 0.05,
        "expected large head drift from UpperArm_R bleed, got {}",
        head_check.max_drift
    );
    assert!(
        head_check.bleed_joints.iter().any(|(j, _)| j == "UpperArm_R"),
        "bleed_joints should identify UpperArm_R: {:?}",
        head_check.bleed_joints
    );
}

#[test]
fn supports_step_linear_and_cubicspline_interpolation() {
    let mut pos = Vec::new();
    let mut js = Vec::new();
    let mut ws = Vec::new();
    let mut idx = Vec::new();
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.0, 0.0, 0.0], [0.1, 0.1, 0.1], 0);

    let mut gb = GlbBuilder::new();
    let pos_flat: Vec<f32> = pos.iter().flat_map(|p| p.iter().copied()).collect();
    let pos_acc = gb.add_f32_accessor(&pos_flat, pos.len(), "VEC3");
    let idx_acc = gb.add_u16_indices(&idx);
    let t_acc = gb.add_f32_accessor(&[0.0, 1.0], 2, "SCALAR");
    let step_acc = gb.add_f32_accessor(&[0.0, 0.0, 0.0, 2.0, 0.0, 0.0], 2, "VEC3");
    let rot_acc = gb.add_f32_accessor(
        &[0.0, 0.0, 0.0, 1.0, 0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2],
        2,
        "VEC4",
    );
    // CubicSpline scale: (in_t, val, out_t) at t=0 and t=1 -> constant velocity 1->3
    let cubic_acc = gb.add_f32_accessor(
        &[
            0.0, 0.0, 0.0,  1.0, 1.0, 1.0,  2.0, 2.0, 2.0,
            2.0, 2.0, 2.0,  3.0, 3.0, 3.0,  0.0, 0.0, 0.0,
        ],
        6,
        "VEC3",
    );

    let glb = gb.finish(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "Prop", "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos_acc }, "indices": idx_acc }] }],
        "animations": [{
            "name": "interp",
            "samplers": [
                { "input": t_acc, "interpolation": "STEP", "output": step_acc },
                { "input": t_acc, "interpolation": "LINEAR", "output": rot_acc },
                { "input": t_acc, "interpolation": "CUBICSPLINE", "output": cubic_acc },
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                { "sampler": 1, "target": { "node": 0, "path": "rotation" } },
                { "sampler": 2, "target": { "node": 0, "path": "scale" } },
            ]
        }]
    }));

    let asset = RiggedAsset::from_glb_bytes(&glb, "interp_test").expect("parse");
    let w_mid = asset.eval_world_matrices(Some(0), 0.5);
    // STEP holds t=0 translation (0.0) at t=0.5
    assert!((w_mid[0][0][3] - 0.0).abs() < 1e-6);
    // CUBICSPLINE scale at t=0.5 should be 2.0; LINEAR slerp 90 deg Y at t=0.5 is 45 deg -> cos(45)*2 = sqrt(2)
    let expected = 2.0 * std::f64::consts::FRAC_1_SQRT_2;
    assert!(
        (w_mid[0][0][0] - expected).abs() < 1e-5,
        "expected {expected}, got {}",
        w_mid[0][0][0]
    );
    // At t=1.0, STEP jumps to x=2.0
    let w_end = asset.eval_world_matrices(Some(0), 1.0);
    assert!((w_end[0][0][3] - 2.0).abs() < 1e-6);
}

#[test]
fn dual_wield_multi_joint_attached_prop_audits_each_rigid_component() {
    // Body has SpineUpper, UpperArm_L/Hand_L, UpperArm_R/WeaponRoot moving in opposite directions.
    let rest_world = [
        [0.0, 1.2, 0.0],   // 0: SpineUpper
        [-0.45, 1.4, 0.0], // 1: UpperArm_L
        [-0.85, 1.4, 0.0], // 2: Hand_L
        [0.45, 1.4, 0.0],  // 3: UpperArm_R
        [0.85, 1.4, 0.0],  // 4: WeaponRoot
    ];
    let mut ibms = Vec::with_capacity(5 * 16);
    for rw in rest_world {
        ibms.extend_from_slice(&col_major_translate_inv(rw));
    }

    let mut pos = Vec::new();
    let mut js = Vec::new();
    let mut ws = Vec::new();
    let mut idx = Vec::new();
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.0, 1.2, 0.0], [0.20, 0.28, 0.14], 0);
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [-0.62, 1.4, 0.0], [0.12, 0.05, 0.05], 1);
    push_box(&mut pos, &mut js, &mut ws, &mut idx, [0.62, 1.4, 0.0], [0.12, 0.05, 0.05], 3);

    let mut gb = GlbBuilder::new();
    let pos_flat: Vec<f32> = pos.iter().flat_map(|p| p.iter().copied()).collect();
    let w_flat: Vec<f32> = ws.iter().flat_map(|w| w.iter().copied()).collect();
    let pos_acc = gb.add_f32_accessor(&pos_flat, pos.len(), "VEC3");
    let j_acc = gb.add_u8x4_accessor(&js);
    let w_acc = gb.add_f32_accessor(&w_flat, ws.len(), "VEC4");
    let idx_acc = gb.add_u16_indices(&idx);
    let ibm_acc = gb.add_f32_accessor(&ibms, 5, "MAT4");
    let t_acc = gb.add_f32_accessor(&[0.0, 0.5], 2, "SCALAR");
    let rl: Vec<f32> = [quat_y(0.0), quat_y(30.0)].into_iter().flatten().collect();
    let rr: Vec<f32> = [quat_y(0.0), quat_y(-30.0)].into_iter().flatten().collect();
    let rl_acc = gb.add_f32_accessor(&rl, 2, "VEC4");
    let rr_acc = gb.add_f32_accessor(&rr, 2, "VEC4");

    let body_glb = gb.finish(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "Body", "mesh": 0, "skin": 0 },
            { "name": "SpineUpper", "translation": [0.0, 1.2, 0.0], "children": [2, 4] },
            { "name": "UpperArm_L", "translation": [-0.45, 0.2, 0.0], "children": [3] },
            { "name": "Hand_L", "translation": [-0.40, 0.0, 0.0] },
            { "name": "UpperArm_R", "translation": [0.45, 0.2, 0.0], "children": [5] },
            { "name": "WeaponRoot", "translation": [0.40, 0.0, 0.0] },
        ],
        "skins": [{ "joints": [1, 2, 3, 4, 5], "inverseBindMatrices": ibm_acc }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc }, "indices": idx_acc }] }],
        "animations": [{
            "name": "dual_slash",
            "samplers": [
                { "input": t_acc, "interpolation": "LINEAR", "output": rl_acc },
                { "input": t_acc, "interpolation": "LINEAR", "output": rr_acc },
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 2, "path": "rotation" } },
                { "sampler": 1, "target": { "node": 4, "path": "rotation" } },
            ]
        }]
    }));

    // Single attached GLB holding TWO disconnected rigid daggers on Hand_L (0) and WeaponRoot (1).
    let mut wpos = Vec::new();
    let mut wjs = Vec::new();
    let mut wws = Vec::new();
    let mut widx = Vec::new();
    push_box(&mut wpos, &mut wjs, &mut wws, &mut widx, [-1.05, 1.4, 0.0], [0.16, 0.03, 0.03], 0);
    push_box(&mut wpos, &mut wjs, &mut wws, &mut widx, [1.05, 1.4, 0.0], [0.16, 0.03, 0.03], 1);

    let mut wb = GlbBuilder::new();
    let wp_flat: Vec<f32> = wpos.iter().flat_map(|p| p.iter().copied()).collect();
    let ww_flat: Vec<f32> = wws.iter().flat_map(|w| w.iter().copied()).collect();
    let wp_acc = wb.add_f32_accessor(&wp_flat, wpos.len(), "VEC3");
    let wj_acc = wb.add_u8x4_accessor(&wjs);
    let ww_acc = wb.add_f32_accessor(&ww_flat, wws.len(), "VEC4");
    let wi_acc = wb.add_u16_indices(&widx);
    let mut wibms = Vec::new();
    wibms.extend_from_slice(&col_major_translate_inv([-0.85, 1.4, 0.0]));
    wibms.extend_from_slice(&col_major_translate_inv([0.85, 1.4, 0.0]));
    let wibm_acc = wb.add_f32_accessor(&wibms, 2, "MAT4");
    let daggers_glb = wb.finish(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 1, 2] }],
        "nodes": [
            { "name": "DaggersMesh", "mesh": 0, "skin": 0 },
            { "name": "Hand_L", "translation": [-0.85, 1.4, 0.0] },
            { "name": "WeaponRoot", "translation": [0.85, 1.4, 0.0] },
        ],
        "skins": [{ "joints": [1, 2], "inverseBindMatrices": wibm_acc }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": wp_acc, "JOINTS_0": wj_acc, "WEIGHTS_0": ww_acc }, "indices": wi_acc }] }]
    }));

    let body = RiggedAsset::from_glb_bytes(&body_glb, "assassin").expect("body");
    let daggers = RiggedAsset::from_glb_bytes(&daggers_glb, "daggers").expect("daggers");
    let rep = audit_rig(&body, &[daggers], &RigAuditOptions::default());
    assert!(rep.clean, "dual-wield clean rig should pass:\n{}", rep.summary_text(0.0));
    assert_eq!(rep.clips[0].rigid_checks.len(), 2, "expected 2 per-joint rigid checks for dual-wield prop");
    for rc in &rep.clips[0].rigid_checks {
        assert!(rc.max_drift < 1e-6, "rigid check {} drifted {}", rc.region, rc.max_drift);
        assert!(rc.region.starts_with("daggers:"));
    }
}
