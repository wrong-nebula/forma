//! Procedural textures through the CLI: baked with feature `tex`, one warning line without.
use std::path::{Path, PathBuf};
use std::process::Command;

const SCRIPT: &str = r#"plank = box(2, 0.2, 0.02) | mat("wood", tex="size 64 tile\nbase = rgb(0.5,0.3,0.1)*(0.8+0.4*fbm(pos*4))")"#;

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sculta_tex_cli_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn sculta(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sculta")).current_dir(dir).args(args).output().expect("run sculta");
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[cfg(feature = "tex")]
fn glb_json(path: &Path) -> serde_json::Value {
    let glb = std::fs::read(path).expect("read glb");
    assert_eq!(&glb[0..4], b"glTF");
    let n = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + n]).expect("GLB JSON chunk")
}

#[cfg(feature = "tex")]
#[test]
fn eval_bakes_textures_into_the_glb() {
    let dir = tmp("bake");
    std::fs::write(dir.join("plank.sculta"), SCRIPT).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "plank.glb", "--render", "plank.png", "plank.sculta"]);
    assert!(ok, "{err}");
    assert!(err.contains("tex: 1 material baked"), "{err}");
    let j = glb_json(&dir.join("plank.glb"));
    // flat relief, constant roughness/metalness: factors, only the base colour is an image
    assert_eq!(j["images"].as_array().map(Vec::len), Some(1), "{j}");
    let at = &j["meshes"][0]["primitives"][0]["attributes"];
    assert!(at["TEXCOORD_0"].is_u64() && at["TANGENT"].is_u64(), "{at}");
    assert!(at.get("_INST").is_none() && !j.to_string().contains("sculta_tex"), "{j}");
    assert_eq!(j["samplers"][0]["wrapS"].as_u64(), Some(10497), "tileable texture repeats");
    assert!(j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"].is_u64());
    let png = std::fs::read(dir.join("plank.png")).expect("textured render");
    assert_eq!(&png[1..4], b"PNG");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn eval_resolves_ftex_files_and_per_instance_params() {
    let dir = tmp("files");
    std::fs::create_dir_all(dir.join("sub")).expect("sub dir");
    std::fs::write(dir.join("sub/case.ftex"), "size 64\nparam teinte = #888888\nparam label = \"0\"\nbase = mix(teinte, rgb(1), text(label, size=0.5))\n").expect("write ftex");
    std::fs::write(
        dir.join("sub/row.sculta"),
        "units(\"mm\")\n_seg = box(10, 10, 4)\nrow = box(40, 12, 2) | add(_seg, at=[(-12, 0, 3), (0, 0, 3), (12, 0, 3)])\n  | mat(\"case\", tex=\"case.ftex\", teinte=[\"#1a1a1a\", \"#b3121b\"], label=[0, 32, 15])\n",
    )
    .expect("write script");
    // Run from another directory: the .ftex path is relative to the script.
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "row.glb", "sub/row.sculta"]);
    assert!(ok, "{err}");
    assert!(err.contains("3 variants"), "one variant per (teinte, label) combination: {err}");
    let j = glb_json(&dir.join("row.glb"));
    assert_eq!(j["images"].as_array().map(Vec::len), Some(1));
    // --no-fs forbids .ftex files, with a clear error and exit code 1.
    let (ok, _, err) = sculta(&dir, &["eval", "--no-fs", "--out", "row2.glb", "sub/row.sculta"]);
    assert!(!ok && err.contains("file access is disabled"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn tex_subcommand_checks_renders_and_prints_the_spec() {
    let dir = tmp("sub");
    std::fs::write(dir.join("a.ftex"), "size 32 tile\nparam usure = 0.5 [0..1]\nbase = rgb(0.5)*(1-usure*fbm(pos*4))\n").expect("write ftex");
    let (ok, out, err) = sculta(&dir, &["tex", "a.ftex", "--check"]);
    assert!(ok && out.contains("OK a.ftex") && out.contains("param usure"), "{out}{err}");
    let (ok, out, err) = sculta(&dir, &["tex", "a.ftex", "--seeds", "1..2", "--out", "o", "--set", "usure=0.9", "--size", "16"]);
    assert!(ok, "{out}{err}");
    assert!(dir.join("o/s01/base.png").exists() && dir.join("o/s02/normal.png").exists() && dir.join("o/contact.png").exists());
    std::fs::write(dir.join("bad.ftex"), "base = fmb(pos)\n").expect("write ftex");
    let (ok, _, err) = sculta(&dir, &["tex", "bad.ftex", "--check"]);
    assert!(!ok && err.contains("fbm"), "{err}");
    let (ok, out, _) = sculta(&dir, &["tex", "--spec"]);
    assert!(ok && out.contains(".ftex") && out.contains("voronoi"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn tex_subcommand_writes_materialx_and_usd() {
    let dir = tmp("interop");
    std::fs::write(dir.join("felt.ftex"), "size 32 tile\nm = fbm(pos*3, oct=4)\nbase = #0d6a32*(0.86 + 0.28*m)\nheight = 0.5 + 0.1*m\n").expect("write ftex");
    std::fs::write(dir.join("wall.ftex"), "size 32 tile\nb = bricks(pos*4)\nbase = mix(#884422, #ddccbb, b.mask)\nrough = 0.5 + 0.2*fbm(pos)\n").expect("write ftex");
    let (ok, out, err) = sculta(&dir, &["tex", "felt.ftex", "--out", "f", "--size", "16", "--mtlx", "--usd"]);
    assert!(ok && !out.contains("WARN mtlx"), "{out}{err}");
    for f in ["albedo_delit.png", "normal.png", "roughness.png", "metallic.png", "ao.png", "height16.png", "material.mtlx", "material_procedural.mtlx", "material.usda"] {
        assert!(dir.join("f/s01").join(f).is_file(), "{f}: {out}");
    }
    let x = std::fs::read_to_string(dir.join("f/s01/material_procedural.mtlx")).expect("mtlx");
    assert!(x.contains("<noise2d ") && x.contains("<place2d ") && x.contains("<surfacematerial name=\"felt\"") && x.contains("felt_standard_surface"), "{x}");
    let (ok, out, err) = sculta(&dir, &["tex", "wall.ftex", "--out", "w", "--size", "16", "--mtlx"]);
    assert!(ok, "{out}{err}");
    assert_eq!(out.matches("WARN mtlx").count(), 1, "{out}");
    assert!(out.contains("no MaterialX equivalent for: bricks"), "{out}");
    assert!(!dir.join("w/s01/material.usda").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(not(feature = "tex"))]
#[test]
fn eval_warns_once_without_the_feature() {
    let dir = tmp("nofeat");
    std::fs::write(dir.join("plank.sculta"), SCRIPT).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "plank.glb", "plank.sculta"]);
    assert!(ok, "{err}");
    assert_eq!(err.matches("tex= ignored: built without feature \"tex\"").count(), 1, "{err}");
    assert!(dir.join("plank.glb").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn image_less_exports_use_the_average_texture_colour() {
    let dir = tmp("flat");
    let colour = |script: &str, name: &str| {
        std::fs::write(dir.join(format!("{name}.sculta")), script).expect("write script");
        let (ok, _, err) = sculta(&dir, &["eval", "--out", &format!("{name}.step"), &format!("{name}.sculta")]);
        assert!(ok, "{err}");
        let step = std::fs::read_to_string(dir.join(format!("{name}.step"))).expect("read step");
        step.lines().find(|l| l.contains("COLOUR_RGB")).map(|l| l.split_once('=').map_or("", |(_, r)| r).to_string()).expect("COLOUR_RGB")
    };
    let tex = colour(r#"p = box(2, 0.2, 0.02) | mat("wood", color=(1,0,0), tex="size 16\nbase = rgb(0.2,0.4,0.6)")"#, "tex");
    let flat = colour(r#"p = box(2, 0.2, 0.02) | mat("wood", color=(0.2,0.4,0.6))"#, "flat");
    let rgb = |s: &str| s.trim_end_matches(");").split(',').skip(1).map(|v| v.parse::<f64>().expect("float")).collect::<Vec<_>>();
    assert!(rgb(&tex).iter().zip(rgb(&flat)).all(|(a, b)| (a - b).abs() < 0.01), "{tex} vs {flat}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn ftex_files_honour_allow_import_dir() {
    let dir = tmp("root");
    std::fs::create_dir_all(dir.join("proj")).expect("proj dir");
    std::fs::write(dir.join("shared.ftex"), "size 16\nbase = rgb(0.5)\n").expect("write ftex");
    std::fs::write(dir.join("proj/p.sculta"), r#"p = box(1, 1, 1) | mat("m", tex="../shared.ftex")"#).expect("write script");
    let proj = dir.join("proj");
    let (ok, _, err) = sculta(&dir, &["eval", "--allow-import-dir", proj.to_str().expect("utf8"), "--out", "a.glb", "proj/p.sculta"]);
    assert!(!ok && err.contains("escapes allowed directory"), "{err}");
    let (ok, _, err) = sculta(&dir, &["eval", "--allow-import-dir", dir.to_str().expect("utf8"), "--out", "b.glb", "proj/p.sculta"]);
    assert!(ok, "{err}");
    // Inline sources need no file access.
    std::fs::write(dir.join("inline.sculta"), SCRIPT).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--no-fs", "--out", "c.step", "inline.sculta"]);
    assert!(ok, "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn preview_cam_takes_script_coordinates() {
    // mm script: --cam in script coordinates (Z up, mm) = --cam-gltf (Y up, m) with (x, z, -y)/1000
    let dir = tmp("cam");
    let script = format!("units(\"mm\")\n{}", SCRIPT.replace("box(2, 0.2, 0.02)", "box(2000, 200, 20)"));
    std::fs::write(dir.join("p.sculta"), script).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "p.glb", "p.sculta"]);
    assert!(ok, "{err}");
    assert_eq!(glb_json(&dir.join("p.glb"))["asset"]["extras"]["sculta_unit"], "mm");
    let shot = |cam: &[&str], png: &str| {
        let mut a = vec!["tex", "preview", "p.glb", png, "--size", "64x48"];
        a.extend(cam);
        let (ok, _, err) = sculta(&dir, &a);
        assert!(ok, "{err}");
        std::fs::read(dir.join(png)).expect("png")
    };
    let script_cam = shot(&["--cam", "500,-2000,800:0,0,0:40"], "a.png");
    assert_eq!(script_cam, shot(&["--cam-gltf", "0.5,0.8,2:0,0,0:40"], "b.png"));
    // the same numbers in metres would put the camera 1000x farther: another image
    assert_ne!(script_cam, shot(&["--cam", "500,-2000,800:0,0,0:40", "--unit", "m"], "c.png"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// What macOS Preview / Quick Look get wrong (checked against Preview's own renderer): its importer writes
/// occlusion as texture*strength, ignores COLOR_0 and TANGENT, and culls the back faces of
/// single-sided meshes. A baked Sculta GLB must not depend on any of these: occlusion
/// strength 1 (or absent), no COLOR_0 on textured primitives, triangles wound like their
/// normals (also through mirrors, negative scales, booleans, bevels, instances), no node
/// with a mirroring transform, and doubleSided only where the script asks for it.
#[cfg(feature = "tex")]
#[test]
fn baked_glb_needs_nothing_preview_gets_wrong() {
    use sculta_tex::glb::Glb;
    let dir = tmp("fidelity");
    let script = r#"units("mm")
T = "size 64 tile\nbase = rgb(0.5,0.3,0.1)*(0.8+0.4*fbm(pos*4))"
L = "size 64\nbase = rgb(1)*0.5*(0.8+0.4*fbm(uv*4))"
a = box(100, 50, 20) | mat("wood", tex=T, tile=100)
b = cyl(30, 40) | move(200, 0, 0) | scale(-1, 1, 1) | mat("wood", tex=T, tile=100)
c = sphere(25, segs=16, at=(0, 150, 0)) | mirror(x) | mat("label", tex=L)
d = box(80, 80, 30, at=(0, -200, 0)) | cut(cyl(20, 100, at=(0, -200, 0))) | bevel(top_rim, 4) | mat("plain", color=(0.2, 0.4, 0.8))
e = revolve([(0,0),(40,0),(40,10),(20,30),(0,30)], segs=32) | move(300, 200, 0) | mat("thin", color=(0.9, 0.9, 0.9), double_sided=true)
inst(box(10, 10, 10) | mat("wood", tex=T, tile=100), at=[(400, 0, 0), (450, 0, 0)], rot=[(0, 0, 30), (180, 0, 0)], scale=[1, 2], name="pegs")
f = box(20, 20, 20) | radial(6, r=60) | move(-300, 0, 0) | mat("label", tex=L)
"#;
    std::fs::write(dir.join("w.sculta"), script).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--scene", "--out", "w.glb", "w.sculta"]);
    assert!(ok, "{err}");
    assert!(err.contains("tex: 2 materials baked"), "{err}");
    let g = Glb::load(&dir.join("w.glb")).expect("load GLB");
    let mats = g.json["materials"].as_array().expect("materials");
    for m in mats {
        let name = m["name"].as_str().unwrap_or_default();
        let strength = m["occlusionTexture"].get("strength").and_then(|s| s.as_f64());
        assert!(strength.is_none_or(|s| s == 1.0), "{name}: occlusion strength {strength:?}");
        assert_eq!(m["doubleSided"].as_bool().unwrap_or(false), name == "thin", "{name}: doubleSided");
    }
    for n in g.json["nodes"].as_array().expect("nodes") {
        if let Some(s) = n["scale"].as_array() {
            let p: f64 = s.iter().map(|v| v.as_f64().unwrap_or(1.0)).product();
            assert!(p > 0.0, "mirroring node scale: {n}");
        }
        if let Some(m) = n["matrix"].as_array() {
            let m: Vec<f64> = m.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
            let det = m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);
            assert!(det > 0.0, "mirroring node matrix: {n}");
        }
    }
    let (mut tris, mut textured) = (0, 0);
    for p in g.primitives() {
        let prim = &g.json["meshes"][p.mesh]["primitives"][p.prim];
        let mat = &mats[p.material.expect("every primitive has a material")];
        if mat["pbrMetallicRoughness"].get("baseColorTexture").is_some() {
            textured += 1;
            assert!(prim["attributes"].get("COLOR_0").is_none(), "{}: COLOR_0 on a textured primitive", mat["name"]);
        }
        let (pos, nrm, idx) = g.read_primitive(p).expect("primitive");
        let nrm = nrm.expect("normals");
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        for t in idx.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| t[k] as usize);
            let (u, v) = (sub(pos[b], pos[a]), sub(pos[c], pos[a]));
            let fnorm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let area2 = fnorm.iter().map(|x| x * x).sum::<f32>().sqrt();
            if area2 < 1e-10 {
                continue;
            }
            let ns = [0, 1, 2].map(|k| nrm[a][k] + nrm[b][k] + nrm[c][k]);
            let d: f32 = (0..3).map(|k| fnorm[k] * ns[k]).sum();
            assert!(d > 0.0, "{}: triangle {t:?} wound against its normals", mat["name"]);
            tris += 1;
        }
    }
    assert!(textured >= 2 && tris > 500, "{textured} textured primitives, {tris} triangles");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn failed_bake_leaves_no_glb_behind() {
    let dir = tmp("bad_bake");
    std::fs::write(dir.join("bad.sculta"), r#"p = box(1, 1, 1) | mat("m", tex="missing.ftex")"#).expect("write script");
    let out = Command::new(env!("CARGO_BIN_EXE_sculta")).current_dir(&dir).args(["eval", "--out", "bad.glb", "bad.sculta"]).output().expect("run sculta");
    assert_eq!(out.status.code(), Some(1), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!dir.join("bad.glb").exists(), "the unbaked GLB must not stay on disk");
}

#[cfg(feature = "tex")]
#[test]
fn missing_ftex_error_names_given_and_resolved_paths() {
    let dir = tmp("missing_ftex");
    std::fs::create_dir_all(dir.join("sub")).expect("sub dir");
    std::fs::write(dir.join("sub/s.sculta"), r#"p = box(1, 1, 1) | mat("m", tex="tex/wood.ftex")"#).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "s.glb", "sub/s.sculta"]);
    assert!(!ok, "{err}");
    let resolved = Path::new("sub").join("tex/wood.ftex");
    assert!(err.contains("tex=\"tex/wood.ftex\": file not found at '") && err.contains(&resolved.display().to_string()), "{err}");
    assert!(err.contains("relative to the script's directory"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn help_starts_with_the_title() {
    let (ok, out, _) = sculta(&std::env::temp_dir(), &["--help"]);
    assert!(ok);
    assert!(out.starts_with("sculta "), "{out}");
    let (usage, examples) = (out.find("USAGE:").expect("usage"), out.find("KEY OPTIONS:").expect("options"));
    if let Some(t) = out.find("sculta tex <file.ftex>") {
        assert!(usage < t && t < examples, "{out}");
    }
}

/// `render --camera FILE` frames a textured scene too (it used to fall back to the quad view).
#[cfg(feature = "tex")]
#[test]
fn render_honours_the_camera_on_a_textured_scene() {
    let dir = tmp("camera");
    std::fs::write(dir.join("plank.sculta"), SCRIPT).expect("write script");
    std::fs::write(
        dir.join("cam.json"),
        r#"{"eye":[0.5,-2,1],"target":[0,0,0],"up":[0,0,1],"width":96,"height":64,"fov_y_degrees":35}"#,
    )
    .expect("write camera");
    let (ok, _, err) = sculta(&dir, &["render", "--camera", "cam.json", "--out", "cam.png", "plank.sculta"]);
    assert!(ok, "{err}");
    let png = std::fs::read(dir.join("cam.png")).expect("png");
    let wh = |b: &[u8], o: usize| u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    assert_eq!((wh(&png, 16), wh(&png, 20)), (96, 64), "the frame's size");
    std::fs::write(dir.join("ortho.json"), r#"{"eye":[0,-2,1],"target":[0,0,0],"up":[0,0,1],"width":64,"height":64,"ortho_height":1}"#)
        .expect("write camera");
    let (ok, _, err) = sculta(&dir, &["render", "--camera", "ortho.json", "--out", "o.png", "plank.sculta"]);
    assert!(!ok && err.contains("perspective only"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `eval --draft` caps every baked image at 512 px (aa 1) without a cap warning, says so on
/// the summary line, and leaves a later full bake untouched.
#[cfg(feature = "tex")]
#[test]
fn draft_bake_caps_images_and_says_so() {
    let dir = tmp("draft");
    let script = r#"T = "size 2048\naa 2\nbase = rgb(0.5,0.3,0.1)*(0.8+0.4*fbm(uv*8))"
a = box(1, 1, 0.1) | mat("big", tex=T)
"#;
    std::fs::write(dir.join("d.sculta"), script).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--draft", "--strict", "--scene", "--out", "d.glb", "d.sculta"]);
    assert!(ok, "{err}");
    assert!(err.contains("tex (draft"), "{err}");
    assert!(err.contains("atlas 512x512") && !err.contains("2048") && !err.contains("capped"), "{err}");
    let (ok, _, err) = sculta(&dir, &["eval", "--strict", "--scene", "--out", "f.glb", "d.sculta"]);
    assert!(ok, "{err}");
    assert!(!err.contains("draft") && err.contains("atlas 2048x2048"), "{err}");
}

/// `tex dump` writes the baked images under the material and slot that use them.
#[cfg(feature = "tex")]
#[test]
fn tex_dump_names_images_after_material_and_slot() {
    let dir = tmp("dump");
    std::fs::write(dir.join("plank.sculta"), SCRIPT).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "plank.glb", "plank.sculta"]);
    assert!(ok, "{err}");
    let (ok, out, err) = sculta(&dir, &["tex", "dump", "plank.glb", "--out", "imgs"]);
    assert!(ok, "{err}");
    assert!(out.contains("wood_base."), "{out}");
    let files: Vec<_> = std::fs::read_dir(dir.join("imgs")).expect("dump dir").collect();
    assert_eq!(files.len(), 1, "{out}");
    let (ok, _, err) = sculta(&dir, &["tex", "dump", "nothing.glb"]);
    assert!(!ok && err.contains("nothing.glb"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn eval_writes_scene_usd_and_mtlx_over_the_baked_images() {
    let dir = tmp("scene_usd");
    let script = "p = box(0.5, 0.3, 0.2) | bevel(all, 0.02) | mat(\"paint\", tex=\"size 128\\nbase = mix(#2f6b3a, #c8b080, 1 - smoothstep(0.0, 0.02, edge))\")\nq = box(0.2, 0.2, 0.2) | move(1, 0, 0) | mat(\"plain\", color=\"#ff0000\")\n";
    std::fs::write(dir.join("m.sculta"), script).expect("write script");
    let (ok, _, err) = sculta(&dir, &["eval", "--scene", "--out", "m.glb", "--usd", "--mtlx", "m.sculta"]);
    assert!(ok, "{err}");
    assert!(err.contains("usd: ") && err.contains("(2 meshes, 2 materials)"), "{err}");
    let usda = std::fs::read_to_string(dir.join("m.usda")).expect("usda");
    assert_eq!(usda.matches("def Mesh ").count(), 2, "{usda}");
    assert!(usda.contains("rel material:binding = </Root/Materials/paint>") && usda.contains("rel material:binding = </Root/Materials/plain>"), "{usda}");
    for a in usda.split('@').skip(1).step_by(2) {
        assert!(dir.join(a).is_file(), "{a}");
    }
    for f in ["paint.mtlx", "plain.mtlx"] {
        let x = std::fs::read_to_string(dir.join("m_maps").join(f)).expect("mtlx");
        for v in x.split("type=\"filename\" value=\"").skip(1) {
            let file = &v[..v.find('"').expect("quoted")];
            assert!(dir.join("m_maps").join(file).is_file(), "{file}");
        }
    }
    // the images are those the GLB embeds
    let j = glb_json(&dir.join("m.glb"));
    let n = std::fs::read_dir(dir.join("m_maps")).expect("maps").filter(|e| e.as_ref().is_ok_and(|e| e.path().extension().is_some_and(|x| x == "png" || x == "jpg"))).count();
    assert_eq!(Some(n), j["images"].as_array().map(Vec::len));
    // written from the GLB: without a .glb --out, a usage error
    let (ok, _, err) = sculta(&dir, &["eval", "--out", "m.obj", "--usd", "m.sculta"]);
    assert!(!ok && err.contains("--out model.glb"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tex")]
#[test]
fn lone_texture_reading_mesh_inputs_is_baked_on_a_reference_cube() {
    let dir = tmp("reference");
    std::fs::create_dir_all(dir.join("kit")).expect("kit dir");
    std::fs::write(dir.join("kit/worn.ftex"), "size 128\nparam tint = #2f5a3a\ne = 1 - smoothstep(0.004, 0.02, edge)\nbase = mix(tint, rgb(0.55, 0.38, 0.22), e*0.7)\n").expect("write ftex");
    let (ok, out, err) = sculta(&dir, &["tex", "kit/worn.ftex", "--out", "o", "--usd"]);
    assert!(ok, "{out}{err}");
    assert_eq!(out.matches("WARN tex: reads mesh inputs (edge)").count(), 1, "{out}");
    assert!(out.contains("reference beveled cube") && out.contains("sculta eval --out model.glb --usd --mtlx"), "{out}");
    for f in ["material.usda", "reference.glb", "reference.usda"] {
        assert!(dir.join("o/s01").join(f).is_file(), "{f}: {out}");
    }
    let usda = std::fs::read_to_string(dir.join("o/s01/reference.usda")).expect("usda");
    for a in usda.split('@').skip(1).step_by(2) {
        assert!(dir.join("o/s01").join(a).is_file(), "{a}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
