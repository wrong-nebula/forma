//! Skinned import, pose evaluation, transforms, export round trip and skin-aware decimation.

use sculta_core::import::read_glb_bytes;
use sculta_core::math::Vec3;
use sculta_core::skin::posed;
use sculta_core::PolyMesh;

fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut j = json.as_bytes().to_vec();
    while j.len() % 4 != 0 {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::new();
    for v in [0x46546C67u32, 2, total as u32, j.len() as u32, 0x4E4F534A] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

/// A 1 x 2 x 1 bar (glTF Y-up) in three rings, skinned to Hips (bottom) and Spine (top, at y=1).
/// Clip "Bend": Spine turns 90 degrees about Z and Hips moves 2 m along +X over one second.
fn rigged_bar() -> Vec<u8> {
    let sq = [(-0.5f32, -0.5f32), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)];
    let mut pos: Vec<f32> = Vec::new();
    let mut joints: Vec<u8> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    for ring in 0..3 {
        for (x, z) in sq {
            pos.extend_from_slice(&[x, ring as f32, z]);
            joints.extend_from_slice(&[0, 1, 0, 0]);
            let w1 = ring as f32 * 0.5;
            weights.extend_from_slice(&[1.0 - w1, w1, 0.0, 0.0]);
        }
    }
    let mut idx: Vec<u16> = Vec::new();
    for ring in 0..2u16 {
        for k in 0..4u16 {
            let (a0, a1, b0, b1) = (ring * 4 + k, ring * 4 + (k + 1) % 4, ring * 4 + 4 + k, ring * 4 + 4 + (k + 1) % 4);
            idx.extend_from_slice(&[a0, b1, a1, a0, b0, b1]);
        }
    }
    idx.extend_from_slice(&[0, 1, 2, 0, 2, 3, 8, 10, 9, 8, 11, 10]);
    let ibm: [f32; 32] = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., //
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., -1., 0., 1.,
    ];
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let times = [0.0f32, 1.0];
    let rot = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, h, h];
    let tr = [0.0f32, 0.0, 0.0, 2.0, 0.0, 0.0];

    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut add = |bytes: Vec<u8>, bin: &mut Vec<u8>| {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        views.push(format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, bin.len(), bytes.len()));
        bin.extend_from_slice(&bytes);
    };
    let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    add(f(&pos), &mut bin); // 0
    add(joints.clone(), &mut bin); // 1
    add(f(&weights), &mut bin); // 2
    add(idx.iter().flat_map(|x| x.to_le_bytes()).collect(), &mut bin); // 3
    add(f(&ibm), &mut bin); // 4
    add(f(&times), &mut bin); // 5
    add(f(&rot), &mut bin); // 6
    add(f(&tr), &mut bin); // 7
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0,2]}}],
        "nodes":[{{"name":"Hips","children":[1]}},{{"name":"Spine","translation":[0,1,0]}},{{"name":"bar","mesh":0,"skin":0}}],
        "skins":[{{"joints":[0,1],"inverseBindMatrices":4}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}},"indices":3}}]}}],
        "animations":[{{"name":"Bend","samplers":[{{"input":5,"output":6}},{{"input":5,"output":7}}],
          "channels":[{{"sampler":0,"target":{{"node":1,"path":"rotation"}}}},{{"sampler":1,"target":{{"node":0,"path":"translation"}}}}]}}],
        "accessors":[
          {{"bufferView":0,"componentType":5126,"count":12,"type":"VEC3","min":[-0.5,0,-0.5],"max":[0.5,2,0.5]}},
          {{"bufferView":1,"componentType":5121,"count":12,"type":"VEC4"}},
          {{"bufferView":2,"componentType":5126,"count":12,"type":"VEC4"}},
          {{"bufferView":3,"componentType":5123,"count":{},"type":"SCALAR"}},
          {{"bufferView":4,"componentType":5126,"count":2,"type":"MAT4"}},
          {{"bufferView":5,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
          {{"bufferView":6,"componentType":5126,"count":2,"type":"VEC4"}},
          {{"bufferView":7,"componentType":5126,"count":2,"type":"VEC3"}}],
        "bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        idx.len(),
        views.join(","),
        bin.len()
    );
    glb(&json, &bin)
}

fn max_dist(a: &PolyMesh, b: &PolyMesh) -> f64 {
    assert_eq!(a.verts.len(), b.verts.len());
    a.verts.iter().zip(&b.verts).map(|(p, q)| (*p - *q).len()).fold(0.0, f64::max)
}

/// Stored vertex nearest a sculta-space point.
fn nearest(m: &PolyMesh, p: Vec3) -> usize {
    (0..m.verts.len()).min_by(|&a, &b| (m.verts[a] - p).len().total_cmp(&(m.verts[b] - p).len())).expect("the mesh has vertices")
}

#[test]
fn rest_pose_reproduces_the_mesh_and_clip_bends_it() {
    let m = read_glb_bytes(&rigged_bar()).unwrap();
    let skin = m.skin.as_ref().expect("rigged import keeps its skin");
    let rig = &skin.rig;
    assert_eq!(rig.clips.len(), 1);
    assert_eq!(rig.clips[0].name, "Bend");
    assert!((rig.clips[0].duration - 1.0).abs() < 1e-9);
    assert_eq!(rig.clip_index("bend"), Some(0));
    assert!(max_dist(&posed(&m, None, 0.0, false).unwrap(), &m) < 1e-9, "bind pose == stored mesh");
    assert!(max_dist(&posed(&m, Some(0), 0.0, false).unwrap(), &m) < 1e-9, "clip start == bind pose");

    // Top ring corner: glTF (0.5, 2, 0.5) is sculta (0.5, -0.5, 2). At t=1 the spine has turned
    // 90 degrees about glTF Z and the hips moved +2 X: glTF (1, 1.5, 0.5) = sculta (1, -0.5, 1.5).
    let vi = nearest(&m, Vec3::new(0.5, -0.5, 2.0));
    let p = posed(&m, Some(0), 1.0, false).unwrap().verts[vi];
    assert!((p - Vec3::new(1.0, -0.5, 1.5)).len() < 1e-6, "{p:?}");
    // Halfway in time: the slerp is at 45 degrees.
    let half = posed(&m, Some(0), 0.5, false).unwrap().verts[vi];
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let expect = Vec3::new(1.0 + 0.5 * c - 1.0 * c, -0.5, 1.0 + 0.5 * c + 1.0 * c);
    assert!((half - expect).len() < 1e-6, "{half:?} vs {expect:?}");
    // In place cancels the hips' ground motion, not the bend.
    let ip = posed(&m, Some(0), 1.0, true).unwrap().verts[vi];
    assert!((ip - Vec3::new(-1.0, -0.5, 1.5)).len() < 1e-6, "{ip:?}");
}

#[test]
fn rigid_transforms_keep_the_skin_consistent() {
    let m = read_glb_bytes(&rigged_bar()).unwrap();
    let mut t = m.clone();
    t.scale(Vec3::new(2.0, 2.0, 2.0));
    t.rotate_deg(0.0, 0.0, 30.0);
    t.translate(Vec3::new(1.0, -3.0, 0.5));
    assert!(max_dist(&posed(&t, None, 0.0, false).unwrap(), &t) < 1e-9);
    // Posing then transforming equals transforming then posing.
    let mut a = posed(&m, Some(0), 0.7, false).unwrap();
    a.scale(Vec3::new(2.0, 2.0, 2.0));
    a.rotate_deg(0.0, 0.0, 30.0);
    a.translate(Vec3::new(1.0, -3.0, 0.5));
    assert!(max_dist(&posed(&t, Some(0), 0.7, false).unwrap(), &a) < 1e-9);
}

/// Opt-in check on a real rigged asset: `SCULTA_RIG_GLB=path cargo test -- --nocapture real_asset`.
#[test]
fn real_asset_bind_pose_and_clip_bounds() {
    let Ok(path) = std::env::var("SCULTA_RIG_GLB") else { return };
    let m = read_glb_bytes(&std::fs::read(path).unwrap()).unwrap();
    let skin = m.skin.as_ref().expect("asset has a skin");
    let rest = posed(&m, None, 0.0, false).unwrap();
    println!("bind pose max deviation: {:.2e}", max_dist(&rest, &m));
    for (ci, c) in skin.rig.clips.iter().enumerate() {
        for t in [0.0, c.duration * 0.5] {
            let p = posed(&m, Some(ci), t, true).unwrap();
            let bb = p.aabb();
            println!("{} t={t:.2}: bbox {:?}..{:?}", c.name, bb.min.to_array().map(|x| (x * 100.0).round() / 100.0), bb.max.to_array().map(|x| (x * 100.0).round() / 100.0));
        }
    }
}

/// Max over `a`'s vertices of the distance to the nearest vertex of `b` (vertex order may differ).
fn cloud_dist(a: &PolyMesh, b: &PolyMesh) -> f64 {
    a.verts.iter().map(|p| b.verts.iter().map(|q| (*p - *q).len()).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max)
}

#[test]
fn skinned_export_round_trips_and_poses_identically() {
    use sculta_core::export::write_glb_bytes;
    let mut m = read_glb_bytes(&rigged_bar()).unwrap();
    m.scale(Vec3::new(1.5, 1.5, 1.5));
    m.rotate_deg(0.0, 0.0, 40.0);
    m.translate(Vec3::new(0.3, 0.2, 0.1));
    let back = read_glb_bytes(&write_glb_bytes(&m, true).unwrap()).unwrap();
    let skin = back.skin.as_ref().expect("export keeps the skin");
    assert_eq!(skin.rig.clips.len(), 1);
    assert!((skin.rig.clips[0].duration - 1.0).abs() < 1e-6);
    for t in [0.0, 0.25, 0.6, 1.0] {
        for in_place in [false, true] {
            let (a, b) = (posed(&m, Some(0), t, in_place).unwrap(), posed(&back, Some(0), t, in_place).unwrap());
            let d = cloud_dist(&a, &b).max(cloud_dist(&b, &a));
            assert!(d < 1e-5, "t={t} in_place={in_place}: {d}");
        }
    }
}

#[test]
fn blending_influences_keeps_four_and_renormalises() {
    use sculta_core::skin::blend_influences;
    let a = ([1u16, 2, 3, 0], [0.5f32, 0.3, 0.2, 0.0]);
    let b = ([4u16, 2, 5, 6], [0.4f32, 0.3, 0.2, 0.1]);
    let (j, w) = blend_influences(a, b, 0.5);
    assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(j[0], 2, "shared joint 2 adds up and ranks first: {j:?} {w:?}");
    assert!(w.windows(2).all(|p| p[0] >= p[1]));
}

/// Opt-in: decimate a real rigged asset, export, re-import, and check every clip still poses
/// close to the full-resolution mesh. `SCULTA_RIG_GLB=path cargo test -- --nocapture decimated`.
#[test]
fn real_asset_decimated_export_still_animates() {
    use sculta_core::export::write_glb_bytes;
    let Ok(path) = std::env::var("SCULTA_RIG_GLB") else { return };
    let m = read_glb_bytes(&std::fs::read(path).unwrap()).unwrap();
    let d = sculta_core::ops::decimate_mesh(&m, 0.5, Some(5000), 1).unwrap();
    let back = read_glb_bytes(&write_glb_bytes(&d, true).unwrap()).unwrap();
    assert!(back.skin.is_some());
    let n = back.skin.as_ref().unwrap().rig.clips.len();
    // Decimation itself moves vertices (optimal collapse points); posing must not add to that.
    let base = cloud_dist(&posed(&back, None, 0.0, false).unwrap(), &posed(&m, None, 0.0, false).unwrap());
    println!("bind pose: max vertex offset from decimation alone {base:.4} m");
    for ci in 0..n {
        let dur = back.skin.as_ref().unwrap().rig.clips[ci].duration;
        for k in 0..6 {
            let t = dur * k as f64 / 6.0;
            let (full, low) = (posed(&m, Some(ci), t, false).unwrap(), posed(&back, Some(ci), t, false).unwrap());
            let dist = cloud_dist(&low, &full);
            let (a, b) = (full.aabb(), low.aabb());
            let grow = (b.max - a.max).len().max((b.min - a.min).len());
            println!("clip {ci} t={t:.2}: max vertex offset {dist:.4} m, bbox change {grow:.4} m");
            assert!(dist < base + 0.02 && grow < 0.02, "clip {ci} t={t}: offset {dist} (bind {base}), bbox {grow}");
        }
    }
}

#[test]
fn scene_export_keeps_every_parts_textures_skin_and_clips() {
    use sculta_core::{Material, Texture};
    use std::sync::Arc;
    let bar = Arc::new(read_glb_bytes(&rigged_bar()).unwrap());
    let mut ball = sculta_core::primitives::make_sphere(0.5, 16, 8, 1);
    sculta_core::uv::unwrap_lscm(&mut ball, 45.0, 0.01).unwrap();
    let px = sculta_core::texture::Rgba { w: 4, h: 4, px: vec![200; 64] };
    let tex = Texture { name: "t".into(), mime: "image/png".into(), data: Arc::new(sculta_core::texture::encode(&px, "image/png", 90.0).unwrap()) };
    ball.assign_material(Material { name: "glow".into(), emissive: [1.0, 0.5, 0.25], emissive_strength: 2.0, base_color_tex: Some(tex), ..Default::default() }, None);
    ball.translate(Vec3::new(3.0, 0.0, 0.0));
    let ball = Arc::new(ball);
    let glb = sculta_core::export::write_scene_glb_bytes(&[("bar", &bar, [0.0; 3]), ("ball", &ball, [0.0; 3]), ("ball2", &ball, [0.0, 2.0, 0.0])], true).unwrap();

    let jl = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + jl]).unwrap();
    assert_eq!(doc["meshes"].as_array().unwrap().len(), 2, "the two ball nodes share one mesh");
    assert_eq!(doc["skins"].as_array().unwrap().len(), 1);
    assert_eq!(doc["animations"][0]["name"], "Bend");
    assert_eq!(doc["images"].as_array().unwrap().len(), 1);
    assert!(doc["extensionsUsed"].as_array().unwrap().iter().any(|e| e == "KHR_materials_emissive_strength"));

    let back = read_glb_bytes(&glb).unwrap();
    let tris = |m: &PolyMesh| (0..m.faces.len()).map(|f| m.triangulate_face(f).len()).sum::<usize>();
    assert_eq!(tris(&back), tris(&bar) + 2 * tris(&ball));
    // The textured balls keep their UVs; the bar has none, and none are invented for it.
    let with_uvs: Vec<_> = back.faces.iter().filter(|f| !f.uvs.is_empty()).collect();
    assert_eq!(with_uvs.len(), 2 * tris(&ball));
    assert!(with_uvs.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert!(back.materials.iter().any(|m| m.base_color_tex.is_some() && m.emissive[0] > 0.9));
    let skin = back.skin.as_ref().expect("the bar's skin survives the scene export");
    assert_eq!(skin.rig.clip_index("Bend"), Some(0));
    // The bar still bends; the balls ride their own nodes and stay put.
    let posed_back = posed(&back, Some(0), 1.0, false).unwrap();
    let bb = posed_back.aabb();
    assert!(bb.max.x > 3.4 && bb.max.y > 1.4, "balls kept their placement: {bb:?}");
    let vi = nearest(&back, Vec3::new(0.5, -0.5, 2.0));
    assert!((posed_back.verts[vi] - Vec3::new(1.0, -0.5, 1.5)).len() < 1e-6);
}

#[test]
fn reweight_binds_a_region_to_one_joint() {
    use sculta_core::skin::reweight;
    let m0 = read_glb_bytes(&rigged_bar()).unwrap();
    let top = nearest(&m0, Vec3::new(0.5, -0.5, 2.0));
    let mid = nearest(&m0, Vec3::new(0.5, -0.5, 1.0));
    let (lo, hi) = (Vec3::new(-1.0, -1.0, 1.9), Vec3::new(1.0, 1.0, 2.1));

    // The top ring follows the spine; bound wholly to the hips it only translates (+2 x at t=1).
    let mut m = m0.clone();
    assert_eq!(reweight(&mut m, lo, hi, "hips", 1.0).unwrap(), 4, "case and prefix are optional");
    let p = posed(&m, Some(0), 1.0, false).unwrap();
    assert!((p.verts[top] - Vec3::new(2.5, -0.5, 2.0)).len() < 1e-6, "{:?}", p.verts[top]);
    let before = posed(&m0, Some(0), 1.0, false).unwrap();
    assert!((p.verts[mid] - before.verts[mid]).len() < 1e-12, "vertices outside the box keep their weights");
    assert!(max_dist(&posed(&m, None, 0.0, false).unwrap(), &m) < 1e-9, "bind pose unchanged");
    // Survives export.
    let back = read_glb_bytes(&sculta_core::export::write_glb_bytes(&m, true).unwrap()).unwrap();
    let q = posed(&back, Some(0), 1.0, false).unwrap();
    assert!((q.verts[nearest(&back, Vec3::new(0.5, -0.5, 2.0))] - Vec3::new(2.5, -0.5, 2.0)).len() < 1e-5);

    // amount < 1 blends: the top ring was Spine 1.0, half way it is Hips 0.5 + Spine 0.5.
    let mut h = m0.clone();
    reweight(&mut h, lo, hi, "Hips", 0.5).unwrap();
    let s = h.skin.as_ref().unwrap();
    let w: f32 = s.weights[top].iter().sum();
    assert!((w - 1.0).abs() < 1e-6 && s.weights[top].iter().filter(|&&x| (x - 0.5).abs() < 1e-6).count() == 2, "{:?}", s.weights[top]);

    let mut e = m0;
    assert!(reweight(&mut e, lo, hi, "Neck", 1.0).unwrap_err().contains("Hips, Spine"), "lists the joints");
    assert!(reweight(&mut e, Vec3::splat(5.0), Vec3::splat(6.0), "Hips", 1.0).is_err(), "empty box");
    let mut plain = sculta_core::primitives::make_box(1.0, 1.0, 1.0, 1);
    assert!(reweight(&mut plain, lo, hi, "Hips", 1.0).unwrap_err().contains("no skin"));
}

/// An animated file with a GPU-instanced, unskinned mesh: each instance follows its node and
/// keeps its own instance offset.
#[test]
fn gpu_instances_in_an_animated_file_follow_their_node() {
    let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let pos = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let inst = [0.0f32, 0.0, 0.0, 10.0, 0.0, 0.0];
    let times = [0.0f32, 1.0];
    let tr = [0.0f32, 1.0, 0.0, 2.0, 1.0, 0.0];
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    for bytes in [f(&pos), f(&inst), f(&times), f(&tr)] {
        views.push(format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, bin.len(), bytes.len()));
        bin.extend_from_slice(&bytes);
    }
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
        "nodes":[{{"name":"Mover","translation":[0,1,0],"mesh":0,
          "extensions":{{"EXT_mesh_gpu_instancing":{{"attributes":{{"TRANSLATION":1}}}}}}}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
        "animations":[{{"name":"Slide","samplers":[{{"input":2,"output":3}}],
          "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}],
        "accessors":[
          {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
          {{"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}},
          {{"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
          {{"bufferView":3,"componentType":5126,"count":2,"type":"VEC3"}}],
        "bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        views.join(","),
        bin.len()
    );
    let m = read_glb_bytes(&glb(&json, &bin)).unwrap();
    assert_eq!(m.verts.len(), 6, "two instances of one triangle");
    assert!(m.skin.is_some(), "animated import keeps its rig");
    assert!(max_dist(&posed(&m, None, 0.0, false).unwrap(), &m) < 1e-9, "bind pose == stored mesh");
    // The node slides +2 along X; glTF X is sculta X, so every vertex, in both instances, moves +2 X.
    let p = posed(&m, Some(0), 1.0, false).unwrap();
    for (a, b) in m.verts.iter().zip(&p.verts) {
        assert!((*b - (*a + Vec3::new(2.0, 0.0, 0.0))).len() < 1e-6, "{a:?} -> {b:?}");
    }
    assert!(m.verts.iter().any(|v| v.x > 9.0), "the second instance keeps its +10 X offset");
}
