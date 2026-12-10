//! Scene writer tests (tiny bakes: CI runs them unoptimised).

use super::*;
use crate::bake::{bake_glb, BakeOpts};
use sculta_core::mesh::{Material as CoreMat, PolyMesh, TexRef};

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sculta-tex-scene-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Worn edges: reads the mesh input `edge`, so the bake is a surface atlas.
const WORN: &str = "size 128\nbase = mix(#2f6b3a, #c8b080, 1 - smoothstep(0.0, 0.02, edge))\nrough = 0.4 + 0.4*edge";

fn bevelled_box(src: &str) -> PolyMesh {
    let mut m = sculta_core::ops::bevel_edges(
        &sculta_core::primitives::make_box(0.5, 0.3, 0.2, 1),
        &sculta_core::selector::EdgeSelector::All,
        0.02,
        1,
        2,
    )
    .unwrap();
    m.materials = vec![CoreMat {
        name: "painted wood".into(),
        tex: Some(Box::new(TexRef {
            src: src.into(),
            ..TexRef::default()
        })),
        ..CoreMat::default()
    }];
    for f in &mut m.faces {
        f.mat_id = 0;
    }
    m
}

fn baked(src: &str) -> Vec<u8> {
    let glb = sculta_core::export::write_glb_bytes(&bevelled_box(src), true).unwrap();
    let o = BakeOpts {
        auto_size: false,
        max_image: 128,
        max_size: 128,
        ..BakeOpts::default()
    };
    bake_glb(&glb, Path::new("."), &o).unwrap().0
}

/// `@...@` asset paths of a USD text.
fn assets(usda: &str) -> Vec<String> {
    usda.split('@')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

/// Checks the XML nesting of `x` and returns the `value` of every `filename` input.
fn mtlx_files(x: &str) -> Vec<String> {
    let mut stack: Vec<&str> = vec![];
    let mut files = vec![];
    let mut rest = &x[x.find("?>").unwrap() + 2..];
    while let Some(i) = rest.find('<') {
        rest = &rest[i..];
        if rest.starts_with("<!--") {
            rest = &rest[rest.find("-->").unwrap() + 3..];
            continue;
        }
        let e = rest.find('>').unwrap();
        let tag = &rest[1..e];
        rest = &rest[e + 1..];
        if let Some(t) = tag.strip_prefix('/') {
            assert_eq!(stack.pop(), Some(t), "{x}");
            continue;
        }
        let name = tag.split(' ').next().unwrap();
        if tag.contains("type=\"filename\"") {
            let v = tag.split("value=\"").nth(1).unwrap();
            files.push(v[..v.find('"').unwrap()].to_string());
        }
        if !tag.ends_with('/') {
            stack.push(name);
        }
    }
    assert!(stack.is_empty(), "unclosed {stack:?}");
    files
}

#[test]
fn scene_usd_and_mtlx_over_the_glb_images() {
    let glb = baked(WORN);
    let g = Glb::from_bytes(&glb).unwrap();
    let dir = tmp("worn");
    let sf = write_scene(&glb, &dir, "model", true, true).unwrap();
    let usda = std::fs::read_to_string(dir.join("model.usda")).unwrap();
    // one Mesh per primitive, bound, with st and no subdivision
    let prims = g.primitives().len();
    assert_eq!(sf.meshes, prims);
    assert_eq!(usda.matches("def Mesh ").count(), prims, "{usda}");
    for k in [
        "upAxis = \"Y\"",
        "metersPerUnit = 1",
        "defaultPrim = \"Root\"",
        "subdivisionScheme = \"none\"",
        "texCoord2f[] primvars:st = ",
        "rel material:binding = </Root/Materials/painted_wood>",
        "prepend apiSchemas = [\"MaterialBindingAPI\"]",
        "def Material \"painted_wood\"",
        "TexMetallicRoughness.outputs:g>",
        "TexMetallicRoughness.outputs:b>",
        "token inputs:wrapS = \"clamp\"",
    ] {
        assert!(usda.contains(k), "{k}\n{usda}");
    }
    // the images are the GLB's, byte for byte, and every USD asset path resolves
    let images = list(&g.json, "images");
    assert_eq!(sf.images.len(), images.len());
    for (im, p) in images.iter().zip(&sf.images) {
        let view = usize_of(&im["bufferView"]).unwrap();
        assert_eq!(std::fs::read(p).unwrap(), g.blob(view).unwrap());
    }
    let refs = assets(&usda);
    assert!(!refs.is_empty());
    for a in refs {
        assert!(dir.join(&a).is_file(), "{a}");
    }
    // st = (u, 1 - v) of TEXCOORD_0
    let at = &list(&list(&g.json, "meshes")[0], "primitives")[0]["attributes"];
    let (uv, _) = g
        .accessor_f32(usize_of(&at["TEXCOORD_0"]).unwrap())
        .unwrap();
    let first = format!("primvars:st = [{}", tuple(&[uv[0], 1.0 - uv[1]]));
    assert!(usda.contains(&first), "{first}");
    // one MaterialX document per material, well formed, every file next to it
    assert_eq!(sf.mtlx.len(), 1);
    let x = std::fs::read_to_string(&sf.mtlx[0]).unwrap();
    let files = mtlx_files(&x);
    assert!(files.len() >= 2, "{x}");
    for f in files {
        assert!(sf.mtlx[0].parent().unwrap().join(&f).is_file(), "{f}");
    }
    for k in [
        "<open_pbr_surface",
        "<standard_surface",
        "<extract name=\"roughness\"",
        "<extract name=\"metalness\"",
        "<input name=\"index\" type=\"integer\" value=\"1\" />",
        "<input name=\"index\" type=\"integer\" value=\"2\" />",
    ] {
        assert!(x.contains(k), "{k}\n{x}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Alpha mask, a second UV set, a texture transform and an untextured material.
#[test]
fn scene_alpha_uv_sets_transform_and_constants() {
    let mut g = Glb::from_bytes(&baked(WORN)).unwrap();
    let m = &mut g.json["materials"][0];
    m["alphaMode"] = json!("MASK");
    m["alphaCutoff"] = json!(0.25);
    m["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = json!({
        "KHR_texture_transform": { "offset": [0.0, 0.0], "scale": [4.0, 4.0], "texCoord": 1 }
    });
    let mats = g.json["materials"].as_array_mut().unwrap();
    mats.push(json!({
        "name": "painted wood",
        "pbrMetallicRoughness": { "baseColorFactor": [0.5, 0.25, 0.125, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.3 },
        "emissiveFactor": [1.0, 0.5, 0.0],
        "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 2.0 }, "KHR_materials_sheen": {} }
    }));
    g.json["meshes"][0]["primitives"][0]["material"] = json!(1);
    let glb = g.to_bytes().unwrap();
    let dir = tmp("alpha");
    let sf = write_scene(&glb, &dir, "s", true, true).unwrap();
    let usda = std::fs::read_to_string(dir.join("s.usda")).unwrap();
    // names deduplicated, the untextured material bound with constants
    assert!(usda.contains("def Material \"painted_wood_2\""), "{usda}");
    assert!(usda.contains("rel material:binding = </Root/Materials/painted_wood_2>"));
    for k in [
        "color3f inputs:diffuseColor = (0.5, 0.25, 0.125)",
        "float inputs:metallic = 1",
        "float inputs:roughness = 0.3",
        "color3f inputs:emissiveColor = (2, 1, 0)",
        // material 0: mask from the base alpha, st1, v-up transform (scale 4, t = 1 - 0 - 4)
        "float inputs:opacity.connect = </Root/Materials/painted_wood/TexBase.outputs:a>",
        "float inputs:opacityThreshold = 0.25",
        "string inputs:varname = \"st1\"",
        "float2 inputs:scale = (4, 4)",
        "float2 inputs:translation = (0, -3)",
    ] {
        assert!(usda.contains(k), "{k}\n{usda}");
    }
    assert!(
        sf.lines
            .iter()
            .any(|l| l.starts_with("WARN") && l.contains("KHR_materials_sheen")),
        "{:?}",
        sf.lines
    );
    let x = std::fs::read_to_string(dir.join("s_maps/painted_wood.mtlx")).unwrap();
    mtlx_files(&x);
    for k in [
        "<image name=\"base_image\" type=\"color4\">",
        "<ifgreatereq name=\"alpha_mask\"",
        "<texcoord name=\"base_image_uv\"",
        "<input name=\"in2\" type=\"vector2\" value=\"0, -3\" />",
        "geometry_opacity",
    ] {
        assert!(x.contains(k), "{k}\n{x}");
    }
    let c = std::fs::read_to_string(dir.join("s_maps/painted_wood_2.mtlx")).unwrap();
    assert!(
        c.contains("<input name=\"base_color\" type=\"color3\" value=\"0.5, 0.25, 0.125\" />"),
        "{c}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
