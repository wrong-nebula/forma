//! Texture passthrough: UVs, base/emissive textures and emissive factors survive
//! GLB import -> transform -> UV-aware decimate -> resize -> GLB export.

use sculta_core::export::write_glb_bytes;
use sculta_core::import::read_glb_bytes;
use sculta_core::math::Vec3;
use sculta_core::texture::{decode, encode, resize_mesh_textures, Rgba};
use sculta_core::{Material, PolyMesh, Texture};
use std::sync::Arc;

fn checker(n: u32) -> Rgba {
    let mut px = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let on = ((x / 8) + (y / 8)) % 2 == 0;
            px.extend_from_slice(if on { &[230, 120, 40, 255] } else { &[40, 60, 200, 255] });
        }
    }
    Rgba { w: n, h: n, px }
}

/// A UV-unwrapped sphere (has seams) with a PNG base texture and a WebP emissive texture.
fn textured_sphere() -> PolyMesh {
    let mut m = sculta_core::primitives::make_sphere(1.0, 32, 16, 1);
    sculta_core::uv::unwrap_lscm(&mut m, 45.0, 0.01).expect("unwrap the sphere");
    assert!(m.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    let base = Texture { name: "base".into(), mime: "image/png".into(), data: Arc::new(encode(&checker(64), "image/png", 90.0).expect("encode png")) };
    let emit = Texture { name: "emit".into(), mime: "image/webp".into(), data: Arc::new(encode(&checker(64), "image/webp", 90.0).expect("encode webp")) };
    m.assign_material(
        Material { name: "painted".into(), emissive: [1.0, 0.8, 0.5], base_color_tex: Some(base), emissive_tex: Some(emit), ..Default::default() },
        None,
    );
    m
}

#[test]
fn glb_round_trip_keeps_uvs_textures_and_emissive() {
    let m = textured_sphere();
    let back = read_glb_bytes(&write_glb_bytes(&m, true).unwrap()).unwrap();
    let tri_count: usize = (0..m.faces.len()).map(|fi| m.triangulate_face(fi).len()).sum();
    assert_eq!(back.faces.len(), tri_count);
    assert!(back.faces.iter().all(|f| f.uvs.len() == 3), "every face keeps per-corner UVs");
    let mat = &back.materials[0];
    // Stored as display sRGB, written as linear: equal up to rounding.
    assert!(mat.emissive.iter().zip([1.0, 0.8, 0.5]).all(|(a, b)| (a - b).abs() < 1e-5), "{:?}", mat.emissive);
    assert_eq!(mat.base_color_tex.as_ref().unwrap().mime, "image/png");
    assert_eq!(mat.emissive_tex.as_ref().unwrap().mime, "image/webp");
    assert_eq!(mat.base_color_tex, m.materials[0].base_color_tex, "image bytes pass through unchanged");
    // Same set of distinct (rounded) corner UVs on both sides.
    let key = |p: &PolyMesh| {
        let mut v: Vec<(i64, i64)> = p.faces.iter().flat_map(|f| f.uvs.iter().map(|uv| ((uv[0] * 1e4).round() as i64, (uv[1] * 1e4).round() as i64))).collect();
        v.sort();
        v.dedup();
        v
    };
    assert_eq!(key(&back), key(&m));
    assert!(back.smooth_angle_deg.is_some(), "imported glTF with normals stays smooth-shaded");
}

/// Every `TEXCOORD_0` value written to a GLB file, sorted.
fn glb_texcoords(glb: &[u8]) -> Vec<[f32; 2]> {
    let jl = u32::from_le_bytes(glb[12..16].try_into().expect("GLB header")) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + jl]).expect("GLB JSON");
    let bin = &glb[20 + jl + 8..];
    let mut out = Vec::new();
    for mesh in doc["meshes"].as_array().expect("meshes") {
        for prim in mesh["primitives"].as_array().expect("primitives") {
            let Some(a) = prim["attributes"]["TEXCOORD_0"].as_u64() else { continue };
            let acc = &doc["accessors"][a as usize];
            assert_eq!(acc["componentType"], 5126, "float UVs");
            let bv = &doc["bufferViews"][acc["bufferView"].as_u64().expect("bufferView") as usize];
            let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
            let stride = bv["byteStride"].as_u64().unwrap_or(8) as usize;
            for i in 0..acc["count"].as_u64().expect("count") as usize {
                let f = |k: usize| f32::from_le_bytes(bin[off + i * stride + 4 * k..][..4].try_into().expect("f32"));
                out.push([f(0), f(1)]);
            }
        }
    }
    out.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    out
}

#[test]
fn glb_uvs_are_written_v_down_and_survive_reimport_unflipped() {
    let m = textured_sphere(); // unwrap UVs are V-up
    let glb = write_glb_bytes(&m, true).unwrap();
    let file = glb_texcoords(&glb);
    assert!(!file.is_empty());
    // The file holds glTF's v-down values: every stored V-up corner appears as 1 - v.
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5;
    for f in &m.faces {
        for uv in &f.uvs {
            let want = [uv[0], 1.0 - uv[1]];
            assert!(file.iter().any(|&t| near(t, want)), "{uv:?} not written as {want:?}");
        }
    }
    // Import turns them back to V-up, so a second export writes the same file values
    // (a texture must not flip upside down on every load/save).
    let again = glb_texcoords(&write_glb_bytes(&read_glb_bytes(&glb).unwrap(), true).unwrap());
    assert_eq!(again.len(), file.len());
    assert!(again.iter().zip(&file).all(|(&a, &b)| near(a, b)));
}

#[test]
fn uv_decimation_keeps_uvs_inside_the_atlas_and_stays_watertight() {
    let m = read_glb_bytes(&write_glb_bytes(&textured_sphere(), true).unwrap()).unwrap();
    let before = m.faces.len();
    let d = sculta_core::ops::decimate_mesh(&m, 0.5, None, 2).unwrap();
    assert!(d.faces.len() <= before * 6 / 10, "reduced {} -> {}", before, d.faces.len());
    assert!(d.faces.iter().all(|f| f.uvs.len() == 3));
    let inv = sculta_core::MeshInvariants::compute(&d);
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    // UVs never leave the unwrapped [0,1] atlas (interpolated, not extrapolated).
    assert!(d.faces.iter().flat_map(|f| f.uvs.iter()).all(|uv| (-1e-4..=1.0001).contains(&uv[0]) && (-1e-4..=1.0001).contains(&uv[1])));
    assert_eq!(d.materials[0].base_color_tex, m.materials[0].base_color_tex);
    assert!(d.smooth_angle_deg.is_some());
}

#[test]
fn flip_winding_keeps_uvs_on_their_corners() {
    let mut m = textured_sphere();
    let before: Vec<Vec<(usize, [f32; 2])>> = m.faces.iter().map(|f| f.verts.iter().copied().zip(f.uvs.iter().copied()).collect()).collect();
    m.scale(Vec3::new(-1.0, 1.0, 1.0)); // odd negative scale flips winding
    for (f, b) in m.faces.iter().zip(before) {
        let mut now: Vec<(usize, [f32; 2])> = f.verts.iter().copied().zip(f.uvs.iter().copied()).collect();
        let mut was = b;
        now.sort_by_key(|e| e.0);
        was.sort_by_key(|e| e.0);
        assert_eq!(now, was);
    }
}

#[test]
fn resize_downscales_shared_textures_once() {
    let mut m = textured_sphere();
    // Share one image between both slots to check it is re-encoded once.
    let shared = m.materials[0].base_color_tex.clone();
    m.materials[0].emissive_tex = shared;
    let n = resize_mesh_textures(&mut m, 16, None, 85.0).unwrap();
    assert_eq!(n, 1);
    let base = m.materials[0].base_color_tex.as_ref().unwrap();
    assert!(Arc::ptr_eq(&base.data, &m.materials[0].emissive_tex.as_ref().unwrap().data));
    let img = decode(base).unwrap();
    assert_eq!((img.w, img.h), (16, 16));
    assert_eq!(base.mime, "image/png");
    // Forcing WebP re-encodes; already-small images are otherwise left alone.
    assert_eq!(resize_mesh_textures(&mut m, 1024, None, 85.0).unwrap(), 0);
    assert_eq!(resize_mesh_textures(&mut m, 1024, Some("webp"), 85.0).unwrap(), 1);
    assert_eq!(m.materials[0].base_color_tex.as_ref().unwrap().mime, "image/webp");
}

/// Build a GLB from a JSON string and a BIN payload.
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
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

#[test]
fn hostile_accessor_counts_are_rejected_without_allocating() {
    let tri: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut bin = tri;
    bin.extend_from_slice(&[0u8; 24]); // room for 3 UVs
    for (pos_count, uv_count) in [(u64::MAX / 2, 3u64), (3, u64::MAX / 2), (3, 1u64 << 61)] {
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}}}}]}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":24}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":{pos_count},"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":{uv_count},"type":"VEC2"}}],
            "buffers":[{{"byteLength":60}}]}}"#
        );
        assert!(read_glb_bytes(&glb(&json, &bin)).is_err(), "counts {pos_count}/{uv_count} must be rejected");
    }
}

#[test]
fn oversized_texture_headers_are_rejected_before_decoding() {
    // A valid PNG header (IHDR) claiming 100000x100000 RGBA pixels, with no image data.
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let crc = |chunk: &[u8]| {
        let mut c = 0xFFFF_FFFFu32;
        for &b in chunk {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    };
    // IHDR, then an empty IDAT so the header parse completes.
    for (tag, data) in [(&b"IHDR"[..], &ihdr[..]), (&b"IDAT"[..], &[][..])] {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut chunk = tag.to_vec();
        chunk.extend_from_slice(data);
        png.extend_from_slice(&chunk);
        png.extend_from_slice(&crc(&chunk).to_be_bytes());
    }
    let tex = Texture { name: "bomb".into(), mime: "image/png".into(), data: Arc::new(png) };
    let err = decode(&tex).unwrap_err();
    assert!(err.contains("decode budget"), "{err}");
}

#[test]
fn textured_material_without_base_color_factor_imports_white() {
    let glb = write_glb_bytes(&textured_sphere(), true).unwrap();
    let jl = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let mut doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + jl]).unwrap();
    doc["materials"][0]["pbrMetallicRoughness"].as_object_mut().unwrap().remove("baseColorFactor");
    let mut json = doc.to_string().into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let bin = &glb[20 + jl..];
    let mut out = Vec::new();
    out.extend_from_slice(&glb[..8]);
    out.extend_from_slice(&((12 + 8 + json.len() + bin.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(bin);
    let back = read_glb_bytes(&out).unwrap();
    assert_eq!(back.materials[0].color, [1.0; 4], "a missing factor must not tint the texture");
}

#[test]
fn paint_by_box_and_uv_copies_materials_and_survives_export() {
    use sculta_core::PaintSelect;
    let mut m = textured_sphere();
    let total = m.faces.len();
    // Upper half glows; textures stay on the copied material.
    let top = PaintSelect { bbox: Some((Vec3::new(-2.0, -2.0, 0.0), Vec3::new(2.0, 2.0, 2.0))), ..Default::default() };
    let n = m.paint(&top, None, Some(([1.0, 0.75, 0.25], 2.0)));
    assert!(n > total / 3 && n < total * 2 / 3, "painted {n} of {total}");
    assert_eq!(m.materials.len(), 2);
    let lit = &m.materials[1];
    assert_eq!((lit.emissive, lit.emissive_strength), ([1.0, 0.75, 0.25], 2.0));
    assert!(lit.emissive_tex.is_none() && lit.base_color_tex.is_some());
    assert!(m.faces.iter().filter(|f| f.mat_id == 1).all(|f| f.verts.iter().map(|&v| m.verts[v].z).sum::<f64>() > -1e-9));
    // A UV rectangle recolours only faces whose mean UV is inside it; the original material is untouched.
    let before = m.materials[0].clone();
    let n_uv = m.paint(&PaintSelect { uv: Some(([0.0, 0.0], [0.5, 0.5])), ..Default::default() }, Some([0.1, 0.9, 0.1]), None);
    assert!(n_uv > 0 && n_uv < total);
    assert_eq!(m.materials[0], before);
    assert!(m.materials.iter().any(|mt| mt.color[..3] == [0.1, 0.9, 0.1]));
    // Nothing selected changes nothing.
    let far = PaintSelect { bbox: Some((Vec3::new(5.0, 5.0, 5.0), Vec3::new(6.0, 6.0, 6.0))), ..Default::default() };
    assert_eq!(m.paint(&far, Some([1.0, 0.0, 0.0]), None), 0);
    // Painted materials export and import intact.
    let back = read_glb_bytes(&write_glb_bytes(&m, true).unwrap()).unwrap();
    assert!(back.materials.iter().any(|mt| {
        mt.emissive.iter().zip([1.0, 0.75, 0.25]).all(|(a, b)| (a - b).abs() < 1e-5) && mt.emissive_strength == 2.0 && mt.base_color_tex.is_some()
    }));
}

#[test]
fn make_lit_moves_an_unlit_emissive_texture_to_base_colour() {
    let mut m = sculta_core::primitives::make_sphere(1.0, 16, 8, 1);
    sculta_core::uv::unwrap_lscm(&mut m, 45.0, 0.01).unwrap();
    let tex = Texture { name: "atlas".into(), mime: "image/png".into(), data: Arc::new(encode(&checker(16), "image/png", 90.0).unwrap()) };
    m.assign_material(Material { name: "shaded".into(), color: [0.0, 0.0, 0.0, 1.0], emissive: [1.0, 1.0, 1.0], emissive_tex: Some(tex), ..Default::default() }, None);
    assert_eq!(m.make_lit(0.0, 0.9), 1);
    let mat = &m.materials[0];
    assert!(mat.base_color_tex.as_ref().is_some_and(|t| t.name == "atlas") && mat.emissive_tex.is_none());
    assert_eq!((mat.color, mat.emissive, mat.metallic, mat.roughness), ([1.0, 1.0, 1.0, 1.0], [0.0; 3], 0.0, 0.9));
    assert_eq!(m.make_lit(0.0, 0.9), 0, "already lit materials are left alone");
    // Survives export: base-colour texture, no emissive texture.
    let back = read_glb_bytes(&write_glb_bytes(&m, true).unwrap()).unwrap();
    assert!(back.materials.iter().all(|x| x.base_color_tex.is_some() && x.emissive_tex.is_none()));
}

#[test]
fn jpeg_textures_round_trip_and_refuse_transparency() {
    let mut m = textured_sphere();
    resize_mesh_textures(&mut m, 32, Some("jpeg"), 85.0).unwrap();
    let mat = &m.materials[0];
    assert!(mat.base_color_tex.as_ref().is_some_and(|t| t.mime == "image/jpeg"));
    let img = decode(mat.base_color_tex.as_ref().unwrap()).unwrap();
    assert_eq!((img.w, img.h), (32, 32));
    // Mean colour survives lossy coding of the checker.
    let mean = |px: &[u8], k: usize| px.chunks_exact(4).map(|p| p[k] as f64).sum::<f64>() / (px.len() / 4) as f64;
    let src = checker(32);
    for k in 0..3 {
        assert!((mean(&img.px, k) - mean(&src.px, k)).abs() < 6.0);
    }
    let back = read_glb_bytes(&write_glb_bytes(&m, true).unwrap()).unwrap();
    assert!(back.materials[0].base_color_tex.as_ref().is_some_and(|t| t.mime == "image/jpeg"));
    let mut clear = checker(8);
    clear.px[3] = 0;
    assert!(encode(&clear, "image/jpeg", 85.0).unwrap_err().contains("transparent"));
}
