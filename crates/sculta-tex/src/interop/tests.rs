//! Writer and translation tests (small renders: CI runs them unoptimised).

use super::*;

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sculta-tex-interop-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Renders `src` at 16 px with both exports; returns (dir, log lines).
fn export(src: &str, name: &str) -> (std::path::PathBuf, Vec<String>) {
    export_with(src, name, None, 1)
}

/// [`export`] with `--tile` and a seed.
fn export_with(
    src: &str,
    name: &str,
    tile: Option<f32>,
    seed: u32,
) -> (std::path::PathBuf, Vec<String>) {
    let out = tmp(name);
    let ex = Export {
        mtlx: true,
        usd: true,
        name: name.into(),
        tile,
        ..Export::default()
    };
    let lines = crate::write_textures_with(src, &[seed], &[], 16, &out, &ex).unwrap();
    (out.join(format!("s{seed:02}")), lines)
}

/// Elements of an XML text: checks every opened element is closed in order, returns the
/// (tag, attributes) of each start tag.
fn elements(x: &str) -> Vec<(String, Vec<(String, String)>)> {
    let mut stack: Vec<String> = vec![];
    let mut out = vec![];
    let mut rest = x.trim_start();
    assert!(rest.starts_with("<?xml version=\"1.0\"?>"), "{x}");
    rest = &rest[rest.find("?>").unwrap() + 2..];
    while let Some(i) = rest.find('<') {
        assert!(
            rest[..i].trim().is_empty(),
            "text outside tags: {:?}",
            &rest[..i]
        );
        rest = &rest[i..];
        if rest.starts_with("<!--") {
            let e = rest.find("-->").expect("comment closed");
            assert!(!rest[4..e].contains("--"));
            rest = &rest[e + 3..];
            continue;
        }
        let e = rest.find('>').expect("tag closed");
        let tag = &rest[1..e];
        rest = &rest[e + 1..];
        if let Some(t) = tag.strip_prefix('/') {
            assert_eq!(stack.pop().as_deref(), Some(t), "mismatched </{t}>");
            continue;
        }
        let selfclose = tag.ends_with('/');
        let tag = tag.trim_end_matches('/').trim();
        let (name, mut attrs) = tag.split_once(' ').unwrap_or((tag, ""));
        let mut kv = vec![];
        while let Some(eq) = attrs.find("=\"") {
            let k = attrs[..eq].trim().to_string();
            let after = &attrs[eq + 2..];
            let q = after.find('"').expect("attribute closed");
            let v = &after[..q];
            assert!(
                !v.contains('<') && !v.contains('>') && !v.contains('"'),
                "unescaped {v}"
            );
            kv.push((k, v.to_string()));
            attrs = &after[q + 1..];
        }
        assert!(attrs.trim().is_empty(), "stray attribute text {attrs:?}");
        out.push((name.to_string(), kv));
        if !selfclose {
            stack.push(name.to_string());
        }
    }
    assert!(stack.is_empty(), "unclosed {stack:?}");
    out
}

fn attr<'a>(e: &'a (String, Vec<(String, String)>), k: &str) -> Option<&'a str> {
    e.1.iter().find(|a| a.0 == k).map(|a| a.1.as_str())
}

fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(|c: char| c.is_ascii_digit())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Structural checks shared by every document: well formed, names valid and unique per
/// scope, nodename / nodegraph references resolve, two materials.
fn check_mtlx(x: &str) -> Vec<(String, Vec<(String, String)>)> {
    let els = elements(x);
    assert_eq!(attr(&els[0], "version"), Some("1.39"));
    let names: Vec<&str> = els
        .iter()
        .filter(|e| e.0 != "input" && e.0 != "output" && e.0 != "materialx")
        .filter_map(|e| attr(e, "name"))
        .collect();
    for n in &names {
        assert!(valid_name(n), "{n}");
    }
    let mut u = names.clone();
    u.sort();
    u.dedup();
    assert_eq!(u.len(), names.len(), "duplicate names {names:?}");
    for e in &els {
        if let Some(n) = attr(e, "nodename") {
            assert!(names.contains(&n), "dangling nodename {n}");
        }
        if let Some(n) = attr(e, "nodegraph") {
            assert!(names.contains(&n), "dangling nodegraph {n}");
            let o = attr(e, "output").unwrap();
            assert!(
                els.iter()
                    .any(|f| f.0 == "output" && attr(f, "name") == Some(o)),
                "no output {o}"
            );
        }
    }
    let mats: Vec<_> = els.iter().filter(|e| e.0 == "surfacematerial").collect();
    assert_eq!(mats.len(), 2);
    assert!(
        els.iter().any(|e| e.0 == "open_pbr_surface")
            && els.iter().any(|e| e.0 == "standard_surface")
    );
    els
}

const PROC: &str = "size 16 tile\nparam tint = #808040\ns = fbm(pos*vec(4,8), oct=3)\nv = voronoi(pos*5)\nbase = tint*(0.8 + 0.4*s)*(1 - 0.3*v.f1)\nrough = mix(0.3, 0.6, smoothstep(0.1, 0.03, v.f1))\nheight = 0.5 + 0.1*s\n";

#[test]
fn writes_maps_and_well_formed_documents() {
    let (dir, lines) = export(PROC, "test mat");
    for f in [
        "albedo_delit.png",
        "normal.png",
        "roughness.png",
        "metallic.png",
        "ao.png",
        "height16.png",
        "material.mtlx",
        "material_procedural.mtlx",
        "material.usda",
    ] {
        assert!(dir.join(f).is_file(), "{f} missing: {lines:?}");
    }
    let h = std::fs::read(dir.join("height16.png")).unwrap();
    assert_eq!(h[24], 16, "16-bit depth");
    assert_eq!(crate::codec::png::header(&h), Some((16, 16, 0)));
    let x = std::fs::read_to_string(dir.join("material.mtlx")).unwrap();
    let els = check_mtlx(&x);
    assert!(
        x.contains("name=\"test_mat\"") && x.contains("name=\"test_mat_standard_surface\""),
        "{x}"
    );
    let files: Vec<&str> = els
        .iter()
        .filter(|e| attr(e, "type") == Some("filename"))
        .filter_map(|e| attr(e, "value"))
        .collect();
    for f in [
        "albedo_delit.png",
        "roughness.png",
        "metallic.png",
        "normal.png",
        "height16.png",
    ] {
        assert!(files.contains(&f), "{f} not read: {files:?}");
    }
    assert!(els.iter().any(|e| e.0 == "normalmap") && els.iter().any(|e| e.0 == "displacement"));
    assert!(els
        .iter()
        .any(|e| attr(e, "value") == Some("albedo_delit.png")
            && attr(e, "colorspace") == Some("srgb_texture")));
    // USD: the shader prims of hypbr's layout
    let u = std::fs::read_to_string(dir.join("material.usda")).unwrap();
    assert!(u.starts_with("#usda 1.0"));
    for p in [
        "PreviewSurface",
        "PrimvarReader",
        "TexAlbedo",
        "TexRoughness",
        "TexMetallic",
        "TexAO",
        "TexNormal",
        "TexHeight",
    ] {
        assert!(u.contains(&format!("def Shader \"{p}\"")), "{p}: {u}");
    }
    assert!(
        u.contains("float4 inputs:scale = (2, 2, 2, 1)")
            && u.contains("float4 inputs:bias = (-1, -1, -1, 0)")
    );
    assert_eq!(u.matches('{').count(), u.matches('}').count());
    assert!(u.contains("def Material \"test_mat\""));
}

#[test]
fn procedural_outputs_become_a_nodegraph() {
    let (dir, lines) = export(PROC, "proc");
    assert!(
        !lines.iter().any(|l| l.starts_with("WARN mtlx")),
        "{lines:?}"
    );
    let x = std::fs::read_to_string(dir.join("material_procedural.mtlx")).unwrap();
    let els = check_mtlx(&x);
    let cats: Vec<&str> = els.iter().map(|e| e.0.as_str()).collect();
    assert!(
        cats.contains(&"noise2d") && cats.contains(&"worleynoise2d"),
        "{cats:?}"
    );
    // base, rough and height are computed: no image of theirs; normal stays the baked map
    let files: Vec<&str> = els
        .iter()
        .filter(|e| attr(e, "type") == Some("filename"))
        .filter_map(|e| attr(e, "value"))
        .collect();
    assert_eq!(files, ["normal.png"], "{x}");
    assert!(cats.contains(&"srgb_texture_to_lin_rec709"));
    // the param is an interface input of the graph
    assert!(
        els.iter().any(|e| e.0 == "input"
            && attr(e, "name") == Some("tint")
            && attr(e, "value").is_some()),
        "{x}"
    );
    assert!(els.iter().any(|e| attr(e, "interfacename") == Some("tint")));
    // metal unset: a value, not an image
    assert!(els
        .iter()
        .any(|e| attr(e, "name") == Some("base_metalness") && attr(e, "value") == Some("0")));
}

#[test]
fn untranslatable_outputs_fall_back_with_one_warning() {
    let src = "size 16 tile\nb = bricks(pos*4)\nn = fbm(pos*3)\nbase = mix(#884422, #ddccbb, b.mask)*(0.9 + 0.1*n)\nrough = 0.4 + 0.2*n\nheight = creases(pos*2).h\n";
    let (dir, lines) = export(src, "fallback");
    let warns: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("WARN mtlx"))
        .collect();
    assert_eq!(warns.len(), 1, "{lines:?}");
    assert!(
        warns[0].contains("bricks")
            && warns[0].contains("creases")
            && warns[0].contains("base, height"),
        "{}",
        warns[0]
    );
    assert!(warns[0].contains("not the same look"));
    let x = std::fs::read_to_string(dir.join("material_procedural.mtlx")).unwrap();
    let els = check_mtlx(&x);
    let files: Vec<&str> = els
        .iter()
        .filter(|e| attr(e, "type") == Some("filename"))
        .filter_map(|e| attr(e, "value"))
        .collect();
    assert!(
        files.contains(&"albedo_delit.png")
            && files.contains(&"height16.png")
            && !files.contains(&"roughness.png"),
        "{files:?}"
    );
    assert!(
        els.iter().any(|e| e.0 == "noise2d"),
        "rough is still procedural"
    );
    assert!(!els
        .iter()
        .any(|e| e.0 == "image" && attr(e, "name").is_some_and(|n| n.starts_with("b_"))));
}

#[test]
fn nothing_procedural_writes_no_procedural_file() {
    let (dir, lines) = export("size 16\nbase = #ff0000\n", "flat");
    assert!(
        dir.join("material.mtlx").is_file() && !dir.join("material_procedural.mtlx").exists(),
        "{lines:?}"
    );
    check_mtlx(&std::fs::read_to_string(dir.join("material.mtlx")).unwrap());
}

#[test]
fn emission_and_opacity_are_wired() {
    let (dir, _) = export(
        "size 16\nn = noise(pos*4)\nbase = rgb(n)\nalpha = n\nemit = #ff8800*2\n",
        "glow",
    );
    assert!(dir.join("emission.png").is_file() && dir.join("opacity.png").is_file());
    let x = std::fs::read_to_string(dir.join("material.mtlx")).unwrap();
    let els = check_mtlx(&x);
    let lum = els
        .iter()
        .find(|e| attr(e, "name") == Some("emission_luminance"))
        .unwrap();
    assert_eq!(attr(lum, "value"), Some("2"));
    assert!(
        els.iter()
            .any(|e| attr(e, "name") == Some("geometry_opacity"))
            && els.iter().any(|e| attr(e, "name") == Some("opacity"))
    );
    let u = std::fs::read_to_string(dir.join("material.usda")).unwrap();
    assert!(u.contains("inputs:emissiveColor.connect") && u.contains("inputs:opacity.connect"));
    let p = std::fs::read_to_string(dir.join("material_procedural.mtlx")).unwrap();
    check_mtlx(&p);
    // value noise: four lattice values
    assert_eq!(p.matches("<cellnoise2d ").count(), 4, "{p}");
}

#[test]
fn translation_folds_constants_and_inlines_defs() {
    let prog = crate::parse("def f(x, k=2) = x*k\na = f(0.25)\nb = smoothstep(0.2, 0.1, 0.15)\nc = vec(1, 2).yx\nd = sum(i, 0..3, i)\n").unwrap();
    let t = Tr::run(&prog, &[]);
    let k = |n: &str| match t.get(n).unwrap().unwrap() {
        Val::Lit(v) => v,
        v => panic!("{n}: {v:?}"),
    };
    assert_eq!(k("a"), [0.5]);
    assert!((k("b")[0] - 0.5).abs() < 1e-6);
    assert_eq!(k("c"), [2.0, 1.0]);
    assert_eq!(k("d"), [3.0]);
    assert!(t.g.nodes.is_empty());
}

#[test]
fn fur_shell_alpha_is_not_opacity() {
    let (dir, _) = export(
        "size 16 tile\nshells 8 0.02 0.4\nbase = rgb(fbm(pos*2))\nalpha = fbm(pos*4)\n",
        "furry",
    );
    assert!(!dir.join("opacity.png").exists());
    for f in ["material.mtlx", "material_procedural.mtlx"] {
        let x = std::fs::read_to_string(dir.join(f)).unwrap();
        check_mtlx(&x);
        assert!(!x.contains("opacity"), "{f}: {x}");
    }
    assert!(!std::fs::read_to_string(dir.join("material.usda"))
        .unwrap()
        .contains("opacity"));
}

#[test]
fn mesh_inputs_get_their_own_warning() {
    // a painted wood worn on its edges: alone, `edge` is 0 everywhere, so the maps show every
    // texel worn; the warning must say the maps differ from the model, not "no equivalent"
    let src = "size 16\nparam tint = #2f5a3a\ne = 1 - smoothstep(0.004, 0.02, edge)\nbase = mix(tint, rgb(0.55, 0.38, 0.22), e*0.7)\nrough = 0.6 + 0.2*fbm(pos*3)\n";
    let (dir, lines) = export(src, "mesh_inputs");
    assert!(!lines.iter().any(|l| l.starts_with("WARN mtlx")), "{lines:?}");
    let warns: Vec<&String> = lines.iter().filter(|l| l.starts_with("WARN tex: reads mesh")).collect();
    assert_eq!(warns.len(), 1, "{lines:?}");
    for k in ["mesh inputs (edge)", "flat square", "reference beveled cube", "sculta eval --out model.glb --usd --mtlx"] {
        assert!(warns[0].contains(k), "{k}: {}", warns[0]);
    }
    // and the reference part: a beveled cube baked as a model would, with its scene files
    for f in ["reference.glb", "reference.usda", "reference_maps/mesh_inputs.mtlx"] {
        assert!(dir.join(f).is_file(), "{f}: {lines:?}");
    }
    let g = crate::glb::Glb::load(&dir.join("reference.glb")).unwrap();
    assert!(g.primitives().len() == 1 && g.json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].is_object());
    let usda = std::fs::read_to_string(dir.join("reference.usda")).unwrap();
    assert!(usda.contains("def Mesh ") && usda.contains("primvars:st"), "{usda}");
}

#[test]
fn mesh_input_names_skip_comments() {
    let src = "# n is the facet normal, edge the distance\nparam k = 2\nbase = rgb(fid)*curv*n.z\n";
    assert_eq!(scene::mesh_inputs_named(src), ["n", "fid", "curv"]);
}

/// The `uv_tile` default, the `place2d` reading it and the `image`s / procedural `uv` reading
/// the `place2d` of `x`.
fn uv_tile_of(x: &str) -> String {
    let els = check_mtlx(x);
    let iface = els
        .iter()
        .find(|e| e.0 == "input" && attr(e, "name") == Some(mtlx::UV_TILE))
        .expect("uv_tile input");
    assert_eq!(attr(iface, "type"), Some("vector2"));
    let i = els
        .iter()
        .position(|e| e.0 == "place2d")
        .expect("place2d node");
    let place = attr(&els[i], "name").unwrap();
    // its scale is the interface input, its texcoord the texcoord node
    let ins = &els[i + 1..i + 3];
    assert!(ins.iter().any(
        |e| attr(e, "name") == Some("scale") && attr(e, "interfacename") == Some(mtlx::UV_TILE)
    ));
    assert!(ins
        .iter()
        .any(|e| attr(e, "name") == Some("texcoord") && attr(e, "nodename").is_some()));
    // every image reads it
    for (k, e) in els.iter().enumerate() {
        if e.0 == "image" {
            let tc = els[k + 1..]
                .iter()
                .take_while(|f| f.0 == "input")
                .find(|f| attr(f, "name") == Some("texcoord"))
                .unwrap_or_else(|| panic!("image {:?} without texcoord", attr(e, "name")));
            assert_eq!(attr(tc, "nodename"), Some(place));
        }
    }
    assert_eq!(els.iter().filter(|e| e.0 == "texcoord").count(), 1);
    attr(iface, "value").unwrap().to_string()
}

/// `inputs:scale` of the UsdTransform2d, and every texture reads it.
fn usd_repeat_of(u: &str) -> String {
    let t = u
        .find("info:id = \"UsdTransform2d\"")
        .expect("UsdTransform2d");
    let rest = &u[t..];
    let s = rest.find("float2 inputs:scale = (").unwrap() + "float2 inputs:scale = (".len();
    let e = rest[s..].find(')').unwrap();
    let n_tex = u.matches("info:id = \"UsdUVTexture\"").count();
    assert!(n_tex >= 5);
    assert_eq!(u.matches("inputs:st.connect = <").count(), n_tex);
    assert_eq!(u.matches("UvTransform.outputs:result>").count(), n_tex);
    assert!(u.contains("float2 inputs:in.connect = </"));
    rest[s..s + e].to_string()
}

#[test]
fn texture_scale_is_explicit() {
    // a tiling texture: one repeat per 0.5 m by default (the GLB's `mat(tile=)` default)
    let (dir, _) = export(PROC, "scale_default");
    let x = std::fs::read_to_string(dir.join("material.mtlx")).unwrap();
    assert_eq!(uv_tile_of(&x), "0.5, 0.5");
    let p = std::fs::read_to_string(dir.join("material_procedural.mtlx")).unwrap();
    assert_eq!(uv_tile_of(&p), "0.5, 0.5");
    let u = std::fs::read_to_string(dir.join("material.usda")).unwrap();
    assert_eq!(usd_repeat_of(&u), "2, 2");
    // `height` without `depth`: the relief is 3 % of the repeat per unit of bump
    assert!(
        u.contains("float4 inputs:scale = (0.015, 0.015, 0.015, 1)"),
        "{u}"
    );
    // --tile 0.6: place2d divides by 0.6, UsdTransform2d multiplies by 1/0.6
    let (dir, _) = export_with(PROC, "scale_06", Some(0.6), 1);
    let x = std::fs::read_to_string(dir.join("material.mtlx")).unwrap();
    assert_eq!(uv_tile_of(&x), "0.6, 0.6");
    let u = std::fs::read_to_string(dir.join("material.usda")).unwrap();
    assert_eq!(usd_repeat_of(&u), "1.6666666, 1.6666666");
    // a texture that does not tile fills one UV square, whatever --tile says
    let (dir, _) = export_with(
        "size 16\nbase = rgb(uv.x, uv.y, 0.5)\n",
        "scale_none",
        Some(0.6),
        1,
    );
    let x = std::fs::read_to_string(dir.join("material.mtlx")).unwrap();
    assert_eq!(uv_tile_of(&x), "1, 1");
    let p = std::fs::read_to_string(dir.join("material_procedural.mtlx")).unwrap();
    assert_eq!(uv_tile_of(&p), "1, 1");
    let u = std::fs::read_to_string(dir.join("material.usda")).unwrap();
    assert_eq!(usd_repeat_of(&u), "1, 1");
}

/// Inputs of the nodes of category `cat`, in order.
fn nodes_of<'a>(t: &'a Tr, cat: &str) -> Vec<&'a mtlx::Node> {
    t.g.nodes.iter().filter(|n| n.cat == cat).collect()
}

fn input<'a>(n: &'a mtlx::Node, name: &str) -> &'a mtlx::Src {
    &n.inputs.iter().find(|i| i.name == name).unwrap().src
}

/// Literal `value` of input `name` of `n`.
fn value_of(n: &mtlx::Node, name: &str) -> String {
    match input(n, name) {
        mtlx::Src::Val(v) => v.clone(),
        s => panic!("{name}: {s:?}"),
    }
}

/// The offset literal added to the coordinate a noise node reads.
fn offset_of(t: &Tr, n: &mtlx::Node, pin: &str) -> String {
    let mtlx::Src::Node(a) = input(n, pin) else {
        panic!("{pin} is not a node")
    };
    let add = t.g.nodes.iter().find(|m| &m.name == a).unwrap();
    assert_eq!(add.cat, "add");
    value_of(add, "in2")
}

#[test]
fn noise_seed_is_a_coordinate_offset() {
    let prog = crate::parse("a = perlin(uv*4)\nb = perlin(uv*4)\nc = perlin(uv*4, 7)\nd = perlin(uv*4, seed=7)\nbase = rgb(a + b + c + d)\n").unwrap();
    let offsets = |seed: u32| -> Vec<String> {
        let t = Tr::run_with(&prog, &[], seed, 1.0);
        nodes_of(&t, "noise2d")
            .iter()
            .map(|n| offset_of(&t, n, "texcoord"))
            .collect()
    };
    let (o1, o2) = (offsets(1), offsets(2));
    assert_eq!(o1.len(), 4);
    // the offset is the call's `.ftex` seed (site 1 of texture seed 1), whole numbers
    let ts = translate::texture_seed(1);
    let s1 = crate::noise::hash_u32(ts ^ 1u32.wrapping_mul(0x85eb_ca6b));
    let k = translate::seed_offset(s1);
    assert_eq!(o1[0], mtlx::lit(&k[..2]));
    assert!(k
        .iter()
        .all(|v| v.fract() == 0.0 && (-256.0..256.0).contains(v)));
    // another site, another field; the same explicit seed, the same field (positional or named)
    assert_ne!(o1[0], o1[1]);
    assert_eq!(o1[2], o1[3]);
    // another texture seed moves every call
    for i in 0..4 {
        assert_ne!(o1[i], o2[i], "call {i}");
    }
    // voronoi takes its seed the same way
    let prog = crate::parse("base = rgb(voronoi(uv*5, 0.8).f1)\n").unwrap();
    let w = |seed: u32| {
        let t = Tr::run_with(&prog, &[], seed, 1.0);
        let n = nodes_of(&t, "worleynoise2d")[0];
        assert_eq!(value_of(n, "jitter"), "0.8");
        offset_of(&t, n, "texcoord")
    };
    assert_ne!(w(1), w(2));
}

#[test]
fn noise_remap_constants() {
    // measured spreads (std of the 512² bakes, see the translate module doc)
    let close = |a: f32, b: f32| (a - b).abs() < 0.005;
    assert!(close(translate::PERLIN2_AMP, 0.1531 / 0.3192));
    assert!(close(translate::PERLIN3_AMP, 0.1592 / 0.2727));
    assert!(close(translate::VALUE3_AMP, 0.1761 / 0.2727));
    assert!(close(
        translate::FBM2_AMP,
        0.80 * (0.1531 / std::f32::consts::FRAC_1_SQRT_2) / 0.3192
    ));
    assert!(close(
        translate::FBM3_AMP,
        0.80 * (0.1592 / std::f32::consts::FRAC_1_SQRT_2) / 0.2727
    ));
    let prog = crate::parse("a = perlin(uv*4)\nb = perlin(vec(uv*4, 0.5))\nc = fbm(uv*4, 3, 0.6, 2.5)\nd = noise(vec(uv, 0.5))\nbase = rgb(a, b, c*d)\n").unwrap();
    let t = Tr::run(&prog, &[]);
    let n2 = nodes_of(&t, "noise2d");
    let n3 = nodes_of(&t, "noise3d");
    // perlin: around 0.5
    assert_eq!(
        value_of(n2[0], "amplitude"),
        mtlx::lit(&[translate::PERLIN2_AMP])
    );
    assert_eq!(value_of(n2[0], "pivot"), "0.5");
    assert_eq!(
        value_of(n3[0], "amplitude"),
        mtlx::lit(&[translate::PERLIN3_AMP])
    );
    assert_eq!(
        value_of(n3[1], "amplitude"),
        mtlx::lit(&[translate::VALUE3_AMP])
    );
    // fbm: 3 octaves, amplitude gain^i * FBM2_AMP / sqrt(sum gain^2i), pivot 0.5 once
    let oct = &n2[1..];
    assert_eq!(oct.len(), 3);
    let norm = (1.0f32 + 0.36 + 0.1296).sqrt();
    for (i, n) in oct.iter().enumerate() {
        let a: f32 = value_of(n, "amplitude").parse().unwrap();
        assert!((a - translate::FBM2_AMP * 0.6f32.powi(i as i32) / norm).abs() < 1e-5);
        assert_eq!(value_of(n, "pivot"), if i == 0 { "0.5" } else { "0" });
    }
    // every noise is clamped to the .ftex range
    assert!(nodes_of(&t, "clamp").len() >= 4);
    assert!(nodes_of(&t, "fractal3d").is_empty());
}
