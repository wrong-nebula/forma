use super::atlas::plan_cells;
use super::charts::srgb_to_linear;
use super::material::plan_variants;
use super::*;

fn ring(n: usize, r: f32, phase: f32) -> Vec<[f32; 3]> {
    // centres on a circle, stored in an arbitrary (non-angular) order
    (0..n)
        .map(|i| {
            let k = (i * 7) % n;
            let a = phase + k as f32 * std::f32::consts::TAU / n as f32;
            [3.0 + r * a.cos(), 0.8, -2.0 - r * a.sin()]
        })
        .collect()
}

#[test]
fn apply_order_angle() {
    // 37 slots around (3, -2): the index follows the counter-clockwise angle seen from above, 0 on +X
    let c = ring(37, 0.4, 0.0);
    let (idx, ng) = instance_indices(&c, &parse_order("angle").unwrap(), 0.0);
    assert_eq!(ng, 37);
    for (i, &k) in idx.iter().enumerate() {
        assert_eq!(k, (i * 7) % 37);
    }
    // -Z (back of the scene) is at 90°, +Z at 270°
    let c = vec![
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    assert_eq!(
        instance_indices(&c, &parse_order("angle").unwrap(), 0.0).0,
        [0, 1, 2, 3]
    );
    assert_eq!(
        instance_indices(&c, &parse_order("-angle").unwrap(), 0.0).0,
        [0, 3, 2, 1]
    );
}

#[test]
fn apply_order_axes_and_default() {
    // grid of 3 columns (x) × 2 rows (z), with numerical noise
    let mut c = vec![];
    for (z, x) in [
        (1.0, 2.0),
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 2.0),
        (0.0, 1.0),
        (1.0, 1.0),
    ] {
        c.push([x + 1e-6 * z, 0.5, z - 1e-6 * x]);
    }
    let o = |s: &str| instance_indices(&c, &parse_order(s).unwrap(), 0.0).0;
    assert_eq!(o("xz"), [5, 0, 3, 2, 1, 4]); // rows by z, then x
    assert_eq!(o(""), [5, 0, 1, 4, 2, 3]); // x, then z
    assert_eq!(o("-x"), [1, 4, 5, 0, 2, 3]); // decreasing x, ties by z
    assert_eq!(o("x-z"), [2, 3, 0, 5, 4, 1]); // rows by decreasing z
    assert!(parse_order("w").is_err());
}

#[test]
fn apply_group_clustering() {
    // 3 stacks of tokens (same XZ within 5 mm, different heights) + 1 lone token
    let mut c = vec![];
    for (px, n) in [(0.30f32, 4usize), (0.10, 3), (0.20, 5)] {
        for k in 0..n {
            c.push([px + 0.002 * (k % 2) as f32, 0.01 * k as f32, 0.5]);
        }
    }
    c.push([0.0, 0.0, 0.5]);
    let (idx, ng) = instance_indices(&c, &parse_order("x").unwrap(), 0.02);
    assert_eq!(ng, 4);
    assert_eq!(&idx[..4], [3; 4]);
    assert_eq!(&idx[4..7], [1; 3]);
    assert_eq!(&idx[7..12], [2; 5]);
    assert_eq!(idx[12], 0);
    // no grouping: as many groups as instances
    assert_eq!(instance_indices(&c, &parse_order("x").unwrap(), 0.0).1, 13);
}

#[test]
fn apply_plan_variants() {
    let s = |v: &str| Value::Str(v.to_string());
    let per = vec![
        ("teinte".to_string(), vec![s("#111"), s("#b00")]),
        ("label".to_string(), vec![s("0"), s("32"), s("0"), s("32")]),
    ];
    // 6 instances with indices 0..5: only combinations (#111,0) and (#b00,32)
    let idx = [3, 0, 1, 2, 5, 4];
    let (var, vs) = plan_variants(&per, &idx, &[0; 6], 1);
    assert_eq!(vs.len(), 2);
    assert_eq!(var, [1, 0, 1, 0, 1, 0]);
    assert_eq!(vs[0].0[0], ("teinte".to_string(), s("#111")));
    // with 2 seeds: combinations multiply by the seeds in use
    let (var, vs) = plan_variants(&per, &idx, &[0, 0, 1, 1, 0, 0], 2);
    assert_eq!(vs.len(), 4);
    assert_eq!(
        var.iter().collect::<std::collections::HashSet<_>>().len(),
        4
    );
    // without per_instance: one variant per seed
    let (var, vs) = plan_variants(&[], &idx, &[0, 1, 2, 0, 1, 2], 3);
    assert_eq!((var, vs.len()), (vec![0, 1, 2, 0, 1, 2], 3));
}

// ---- bake_glb against real Sculta exports

use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh};
use sculta_core::primitives::{make_box, make_cylinder};

fn textured(mut m: PolyMesh, tex: TexRef) -> PolyMesh {
    m.materials = vec![Material {
        name: "wood".into(),
        tex: Some(Box::new(tex)),
        ..Material::default()
    }];
    for f in &mut m.faces {
        f.mat_id = 0;
    }
    m
}

fn tex(src: &str) -> TexRef {
    TexRef {
        src: src.into(),
        ..TexRef::default()
    }
}

const TILE: &str = "size 64 tile\nbase = rgb(0.5,0.3,0.1)*(0.8+0.4*fbm(pos*4))";
const LABEL: &str = "size 64\nparam teinte = #ff0000\nparam label = \"A\"\nbase = mix(teinte, rgb(1), text(label, size=0.5))";

fn bake(m: &PolyMesh) -> (Glb, Report) {
    let glb = sculta_core::export::write_glb_bytes(m, true).unwrap();
    assert!(
        String::from_utf8_lossy(&glb).contains("sculta_tex"),
        "core export carries the TexRef"
    );
    // exact header sizes: the automatic size has its own tests
    let (out, rep) = bake_glb(
        &glb,
        Path::new("."),
        &BakeOpts {
            auto_size: false,
            ..BakeOpts::default()
        },
    )
    .unwrap();
    let problems = crate::glb::validate_bytes(&out);
    assert!(problems.is_empty(), "{problems:?}");
    (Glb::from_bytes(&out).unwrap(), rep)
}

fn uvs(g: &Glb) -> Vec<[f32; 2]> {
    let at = &g.json["meshes"][0]["primitives"][0]["attributes"];
    let (v, n) = g
        .accessor_f32(at["TEXCOORD_0"].as_u64().unwrap() as usize)
        .unwrap();
    assert_eq!(n, 2);
    v.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

fn assert_clean(g: &Glb, images: usize) {
    let j = g.json.to_string();
    assert!(
        !j.contains("_INST")
            && !j.contains("sculta_tex")
            && g.json["materials"][0].get("extras").is_none(),
        "{j}"
    );
    assert_eq!(g.json["images"].as_array().unwrap().len(), images);
    let at = &g.json["meshes"][0]["primitives"][0]["attributes"];
    assert!(at.get("TANGENT").is_some() && at.get("TEXCOORD_0").is_some());
    let m = &g.json["materials"][0];
    assert_eq!(
        m["pbrMetallicRoughness"]["baseColorFactor"][0].as_f64(),
        Some(1.0)
    );
    assert!(m["pbrMetallicRoughness"]["baseColorTexture"]["index"].is_u64());
    // constant maps are factors: a flat .ftex writes no normal / ORM image
    let has = |k: &str| {
        g.json["images"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["name"].as_str().is_some_and(|n| n.ends_with(k)))
    };
    assert_eq!(m["normalTexture"]["index"].is_u64(), has("_normal"));
    assert_eq!(
        m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"].is_u64(),
        has("_orm")
    );
    assert!(m.get("occlusionTexture").is_none());
}

#[test]
fn bake_tile_repeats_in_metres() {
    // 2 x 1 x 0.5 m box, tile = 0.5 m: the top face spans 4 x 2 tiles.
    let m = textured(
        make_box(2.0, 1.0, 0.5, 1),
        TexRef {
            tile: 0.5,
            ..tex(TILE)
        },
    );
    let (g, rep) = bake(&m);
    assert_clean(&g, 1);
    assert_eq!(rep.materials, 1);
    assert_eq!(g.json["samplers"][0]["wrapS"].as_u64(), Some(REPEAT as u64));
    let uv = uvs(&g);
    let span = |k: usize| {
        uv.iter().map(|p| p[k]).fold(f32::MIN, f32::max)
            - uv.iter().map(|p| p[k]).fold(f32::MAX, f32::min)
    };
    assert!((span(0) - 4.0).abs() < 1e-4, "{}", span(0));
    assert!(
        rep.summary().starts_with("tex: 1 material baked"),
        "{}",
        rep.summary()
    );
}

#[test]
fn bake_detail_normal_map_repeats_on_texcoord_1() {
    // 2 x 1 x 0.5 m box: tile 0.5 m for the colour (TEXCOORD_0 spans 4), detail every 0.1 m
    // for the relief; an atlas reads it on TEXCOORD_1 (spans 20), a tile on scaled TEXCOORD_0.
    let detail = "size 32 tile\nbase = rgb(0.5)\nheight = fbm(pos*4)";
    for (src, layout) in [(TILE, ""), (LABEL, "main")] {
        let m = textured(
            make_box(2.0, 1.0, 0.5, 1),
            TexRef {
                tile: 0.5,
                detail: detail.into(),
                detail_tile: 0.1,
                layout: layout.into(),
                ..tex(src)
            },
        );
        let (g, rep) = bake(&m);
        assert_clean(&g, 2);
        assert!(rep.warnings.is_empty(), "{:?}", rep.warnings);
        assert!(
            rep.lines[0].contains("detail 32px = 0.1 m"),
            "{}",
            rep.lines[0]
        );
        let nt = &g.json["materials"][0]["normalTexture"];
        let at = &g.json["meshes"][0]["primitives"][0]["attributes"];
        if layout.is_empty() {
            // a tile texture: the detail repeats on TEXCOORD_0, 0.5 / 0.1 = 5 times per tile
            assert_eq!(nt["texCoord"].as_u64().unwrap_or(0), 0);
            assert!(at.get("TEXCOORD_1").is_none());
            let k = &nt["extensions"]["KHR_texture_transform"]["scale"];
            assert!((k[0].as_f64().unwrap() - 5.0).abs() < 1e-5, "{k}");
            assert!(g.json["extensionsUsed"]
                .as_array()
                .unwrap()
                .contains(&"KHR_texture_transform".into()));
            // the preview applies the scale
            let view = crate::preview::parse_cam("1.5,1.2,1.8:0,0,0:40").unwrap();
            let shot = |g: &Glb| {
                crate::preview::Scene::from_bytes(&g.to_bytes().unwrap())
                    .unwrap()
                    .render(64, 48, view)
            };
            let mut g1 = Glb::from_bytes(&g.to_bytes().unwrap()).unwrap();
            g1.json["materials"][0]["normalTexture"]
                .as_object_mut()
                .unwrap()
                .remove("extensions");
            assert_ne!(shot(&g), shot(&g1), "texture transform ignored");
            continue;
        }
        assert_eq!(nt["texCoord"].as_u64(), Some(1));
        let t = &g.json["textures"][nt["index"].as_u64().unwrap() as usize];
        let smp = &g.json["samplers"][t["sampler"].as_u64().unwrap() as usize];
        assert_eq!(smp["wrapS"].as_u64(), Some(REPEAT as u64));
        let at = &g.json["meshes"][0]["primitives"][0]["attributes"];
        let (v, _) = g
            .accessor_f32(at["TEXCOORD_1"].as_u64().unwrap() as usize)
            .unwrap();
        let us: Vec<f32> = v.chunks_exact(2).map(|c| c[0]).collect();
        let span =
            us.iter().fold(f32::MIN, |a, &b| a.max(b)) - us.iter().fold(f32::MAX, |a, &b| a.min(b));
        assert!((span - 20.0).abs() < 1e-3, "{span}");
        // the preview reads the normal map on TEXCOORD_1: forcing it onto TEXCOORD_0
        // changes the picture
        let view = crate::preview::parse_cam("1.5,1.2,1.8:0,0,0:40").unwrap();
        let shot = |g: &Glb| {
            crate::preview::Scene::from_bytes(&g.to_bytes().unwrap())
                .unwrap()
                .render(64, 48, view)
        };
        let mut g0 = Glb::from_bytes(&g.to_bytes().unwrap()).unwrap();
        g0.json["materials"][0]["normalTexture"]["texCoord"] = 0.into();
        assert_ne!(shot(&g), shot(&g0), "{layout}: TEXCOORD_1 ignored");
    }
    // on an atlas the texture's own relief gives way to the detail, with a warning (a single
    // tile blends both: detail_blends_into_a_tile_with_its_own_relief)
    let bumpy = format!("{LABEL}\nheight = fbm(pos*4)");
    let (_, rep) = bake(&textured(
        make_box(1.0, 1.0, 1.0, 1),
        TexRef {
            detail: detail.into(),
            layout: "main".into(),
            ..tex(&bumpy)
        },
    ));
    assert!(
        rep.warnings.iter().any(|w| w.contains("dropped: detail=")),
        "{:?}",
        rep.warnings
    );
    // a detail must tile and carry relief
    for (d, msg) in [
        ("size 32\nbase = rgb(0.5)\nheight = fbm(pos*4)", "must tile"),
        ("size 32 tile\nbase = rgb(0.5)", "no `height`"),
    ] {
        let m = textured(
            make_box(1.0, 1.0, 1.0, 1),
            TexRef {
                detail: d.into(),
                ..tex(TILE)
            },
        );
        let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
        let e = bake_glb(&glb, Path::new("."), &BakeOpts::default()).unwrap_err();
        assert!(e.contains(msg), "{e}");
    }
}

#[test]
fn bake_shift_offsets_each_instance() {
    // two separate 0.5 m cubes, tile 0.5 m: without shift both tops start on a tile
    // boundary; with shift each instance has its own fractional offset
    let two = |shift: bool| {
        let mut a = make_box(0.5, 0.5, 0.5, 1);
        let mut b = make_box(0.5, 0.5, 0.5, 1);
        b.translate(Vec3::new(2.0, 0.0, 0.0));
        a.append_mesh(&b);
        let (g, _) = bake(&textured(
            a,
            TexRef {
                tile: 0.5,
                shift,
                ..tex(TILE)
            },
        ));
        let fr: std::collections::BTreeSet<i32> = uvs(&g)
            .iter()
            .map(|p| ((p[0] - p[0].floor()) * 1000.0).round() as i32 % 1000)
            .collect();
        fr.len()
    };
    assert_eq!(two(false), 1);
    assert!(two(true) >= 2);
    // shift needs the single repeating tile: with variants it is reported as ignored
    let mut a = make_box(0.5, 0.5, 0.5, 1);
    let mut b = make_box(0.5, 0.5, 0.5, 1);
    b.translate(Vec3::new(2.0, 0.0, 0.0));
    a.append_mesh(&b);
    let (_, rep) = bake(&textured(
        a,
        TexRef {
            tile: 0.5,
            shift: true,
            variants: 2,
            ..tex(TILE)
        },
    ));
    assert!(
        rep.warnings.iter().any(|w| w.contains("shift= of")),
        "{:?}",
        rep.warnings
    );
}

fn bake_auto(m: &PolyMesh) -> Report {
    let glb = sculta_core::export::write_glb_bytes(m, true).unwrap();
    bake_glb(&glb, Path::new("."), &BakeOpts::default())
        .unwrap()
        .1
}

const SMALL_TEXT: &str = "size 256\nbase = rgb(text(\"AB\", size=0.02))";

#[test]
fn bake_auto_size_makes_small_text_legible() {
    // cap height 0.02 x 256 = 5 px: the header size is raised until it reaches 16 px
    let rep = bake_auto(&textured(make_box(0.1, 0.1, 0.1, 1), tex(SMALL_TEXT)));
    assert!(
        rep.lines[0].contains("(auto size 256->1024 ") && rep.lines[0].contains("text 20 px"),
        "{}",
        rep.lines[0]
    );
    assert!(rep.warnings.is_empty(), "{:?}", rep.warnings);
    // text sized by `fit`, per pixel: 0.4 x 0.05 of the cell minus the stroke
    let fit = "size 64\ng = grid(uv, 2, 2)\nbase = rgb(text(g.id + 1, at=g.center, fit=g.cell*vec(0.4, 0.05)))";
    let rep = bake_auto(&textured(make_box(0.1, 0.1, 0.1, 1), tex(fit)));
    assert!(
        rep.lines[0].contains("(auto size 64->1024 ") && rep.lines[0].contains("text 22 px"),
        "{}",
        rep.lines[0]
    );
    // a tile texture follows its text too; large legible text changes nothing
    let rep = bake_auto(&textured(
        make_box(0.1, 0.1, 0.1, 1),
        tex(&SMALL_TEXT.replace("256", "256 tile")),
    ));
    assert!(
        rep.lines[0].contains("tile 1024px") && rep.warnings.is_empty(),
        "{}",
        rep.lines[0]
    );
    let rep = bake_auto(&textured(
        make_box(0.1, 0.1, 0.1, 1),
        tex(&SMALL_TEXT.replace("0.02", "0.5")),
    ));
    assert!(
        rep.lines[0].contains("atlas 256x256, ") && rep.lines[0].contains("text 120 px"),
        "{}",
        rep.lines[0]
    );
}

#[test]
fn bake_warns_when_text_stays_too_small() {
    // `mat(size=)` is a forced choice: no increase, one warning for the material
    let rep = bake_auto(&textured(
        make_box(0.1, 0.1, 0.1, 1),
        TexRef {
            size: 256,
            ..tex(SMALL_TEXT)
        },
    ));
    assert!(
        rep.lines[0].contains("atlas 256x256, ") && rep.lines[0].contains("text 5 px"),
        "{}",
        rep.lines[0]
    );
    assert_eq!(
        rep.warnings,
        ["text in 'wood' is 5 px tall (min 12) — raise size= or text size"]
    );
    assert!(
        rep.summary().ends_with(
            "\nWARN tex: text in 'wood' is 5 px tall (min 12) — raise size= or text size"
        ),
        "{}",
        rep.summary()
    );
    // beyond the automatic limit (2048 px per cell) the warning remains
    let rep = bake_auto(&textured(
        make_box(0.1, 0.1, 0.1, 1),
        tex(&SMALL_TEXT.replace("0.02", "0.004")),
    ));
    assert!(
        rep.lines[0].contains("(auto size 256->2048 "),
        "{}",
        rep.lines[0]
    );
    assert_eq!(rep.warnings.len(), 1, "{:?}", rep.warnings);
}

#[test]
fn bake_ignores_text_masked_out_of_every_cell() {
    // labels drawn only on long faces (aspect >= 10): a cube shows none, so its tiny text
    // neither warns nor raises the size (the C-profile ends of a label rail)
    let masked = "size 256\nbase = rgb(text(\"AB\", size=0.02) * step(10, aspect))";
    let rep = bake_auto(&textured(make_box(0.1, 0.1, 0.1, 1), tex(masked)));
    assert!(rep.warnings.is_empty(), "{:?}", rep.warnings);
    assert!(!rep.lines[0].contains("text "), "{}", rep.lines[0]);
    // the same text shown on every face still warns at a forced size
    let shown = masked.replace("step(10, aspect)", "step(0.5, aspect)");
    let rep = bake_auto(&textured(
        make_box(0.1, 0.1, 0.1, 1),
        TexRef {
            size: 256,
            ..tex(&shown)
        },
    ));
    assert!(rep.lines[0].contains("text 5 px"), "{}", rep.lines[0]);
    assert_eq!(rep.warnings.len(), 1, "{:?}", rep.warnings);
    // masked by face kind (`step(e, x)` = x >= e): `step(0.5, face)*text(...)` (caps only) on a
    // sphere, whose single chart is a side, shows no text at a forced size; unmasked it warns
    let caps = "size 256\nbase = rgb(step(0.5, face)*text(\"AB\", size=0.02))";
    let sphere = || sculta_core::primitives::make_sphere(0.05, 24, 12, 1);
    for (src, warns) in [
        (caps.to_string(), 0),
        (caps.replace("step(0.5, face)*", ""), 1),
    ] {
        let rep = bake_auto(&textured(
            sphere(),
            TexRef {
                size: 256,
                ..tex(&src)
            },
        ));
        assert_eq!(rep.warnings.len(), warns, "{src}: {:?}", rep.warnings);
    }
    // a can label on the side only (`step(face, 0.5)`): legible, no warning from the caps
    let label = "size 256\nbase = rgb(step(face, 0.5)*text(\"AB\", size=0.3, aspect=aspect))";
    let can = make_cylinder(0.04, 0.12, 32, 1);
    let rep = bake_auto(&textured(can, tex(label)));
    assert!(
        rep.warnings.is_empty(),
        "{:?} {}",
        rep.warnings,
        rep.lines[0]
    );
}

#[test]
fn bake_auto_size_follows_the_physical_size() {
    // non-tile texture: 1 px/mm of the largest face, at least 256 px; tiles keep their size
    let line = |w: f64, src: &str| {
        bake_auto(&textured(make_box(w, 0.1, 0.1, 1), tex(src))).lines[0].clone()
    };
    assert!(
        line(0.07, LABEL).contains("(auto size 64->256 "),
        "{}",
        line(0.07, LABEL)
    );
    assert!(
        line(0.5, LABEL).contains("(auto size 64->512 "),
        "{}",
        line(0.5, LABEL)
    );
    assert!(
        line(0.5, TILE).contains("tile 64px = 0.5 m,"),
        "{}",
        line(0.5, TILE)
    );
    assert_eq!(auto_size(256, Some(0.02), 0.0, 2048), 1024);
    assert_eq!(auto_size(256, Some(0.02), 0.0, 512), 512);
    assert_eq!(auto_size(256, None, 3.0, 4096), 2048);
    assert_eq!(auto_size(1024, Some(0.5), 0.07, 2048), 1024);
}

#[test]
fn bake_untextured_glb_is_untouched() {
    let glb = sculta_core::export::write_glb_bytes(&make_box(1.0, 1.0, 1.0, 1), true).unwrap();
    let (out, rep) = bake_glb(&glb, Path::new("."), &BakeOpts::default()).unwrap();
    assert_eq!(out, glb);
    assert_eq!(rep.materials, 0);
}

/// Three separate boxes along X, optionally tagged as instances 3, 2, 1 (reverse order).
fn three_boxes(tagged: bool) -> PolyMesh {
    let mut all = PolyMesh::default();
    for k in 0..3u32 {
        let mut b = make_box(0.2, 0.2, 0.2, 1);
        b.translate(Vec3::new(k as f64, 0.0, 0.0));
        if tagged {
            b.faces.iter_mut().for_each(|f| f.inst = 3 - k);
        }
        all.append_mesh(&b);
    }
    all
}

/// Mean base colour (0..1) seen by the vertices near x = `x`.
fn tint_at(g: &Glb, x: f32) -> [f32; 3] {
    tint_where(g, |p, _| (p[0] - x).abs() < 0.2)
}

/// Mean base colour (0..1) seen by the vertices whose (position, normal) pass `keep`.
fn tint_where(g: &Glb, keep: impl Fn(&[f32], &[f32]) -> bool) -> [f32; 3] {
    tint_prim(g, 0, keep)
}

/// [`tint_where`] on primitive `prim` of the first mesh.
fn tint_prim(g: &Glb, prim: usize, keep: impl Fn(&[f32], &[f32]) -> bool) -> [f32; 3] {
    let at = &g.json["meshes"][0]["primitives"][prim]["attributes"];
    let (p, _) = g
        .accessor_f32(at["POSITION"].as_u64().unwrap() as usize)
        .unwrap();
    let (nrm, _) = g
        .accessor_f32(at["NORMAL"].as_u64().unwrap() as usize)
        .unwrap();
    let (uv, _) = g
        .accessor_f32(at["TEXCOORD_0"].as_u64().unwrap() as usize)
        .unwrap();
    let uv: Vec<[f32; 2]> = uv.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let img = &g.json["images"][0];
    let bytes = g
        .blob(img["bufferView"].as_u64().unwrap() as usize)
        .unwrap();
    let (w, h, px) = crate::codec::jpeg::decode(bytes).unwrap();
    let (mut acc, mut n) = ([0.0f32; 3], 0.0f32);
    for (i, t) in uv.iter().enumerate() {
        if keep(&p[i * 3..i * 3 + 3], &nrm[i * 3..i * 3 + 3]) {
            let (px_x, px_y) = (
                ((t[0] * w as f32) as usize).min(w - 1),
                ((t[1] * h as f32) as usize).min(h - 1),
            );
            for k in 0..3 {
                acc[k] += px[px_y * w + px_x][k] as f32 / 255.0;
            }
            n += 1.0;
        }
    }
    [acc[0] / n, acc[1] / n, acc[2] / n]
}

fn per_tints() -> TexRef {
    TexRef {
        per: vec![(
            "teinte".into(),
            vec![
                TexVal::Str("#ff0000".into()),
                TexVal::Str("#00ff00".into()),
                TexVal::Str("#0000ff".into()),
            ],
        )],
        ..tex("size 64\nparam teinte = #ffffff\nbase = teinte")
    }
}

#[test]
fn bake_per_instance_follows_inst_ids() {
    // inst 3, 2, 1 along +X: the box at x=0 is instance 3 -> blue, x=2 -> red.
    let (g, rep) = bake(&textured(three_boxes(true), per_tints()));
    assert_clean(&g, 1);
    assert!(
        rep.lines[0].contains("3 instances, 3 variants"),
        "{}",
        rep.lines[0]
    );
    assert_eq!(
        g.json["samplers"][0]["wrapS"].as_u64(),
        Some(CLAMP_TO_EDGE as u64)
    );
    let (a, c) = (tint_at(&g, 0.0), tint_at(&g, 2.0));
    assert!(a[2] > 0.8 && a[0] < 0.2, "x=0 is instance 3 (blue): {a:?}");
    assert!(c[0] > 0.8 && c[2] < 0.2, "x=2 is instance 1 (red): {c:?}");
}

#[test]
fn bake_per_instance_equal_values_share_a_cell() {
    // values red, green, red (+ an equal number and a constant param): 2 cells, not 3
    let mut t = per_tints();
    t.per[0].1[2] = TexVal::Str("#ff0000".into());
    t.per.push(("k".into(), vec![TexVal::Num(1.0)]));
    t.src = "size 64\nparam teinte = #ffffff\nparam k = 0\nbase = teinte*k".into();
    let (g, rep) = bake(&textured(three_boxes(true), t));
    assert!(
        rep.lines[0].contains("3 instances, 2 variants"),
        "{}",
        rep.lines[0]
    );
    let (a, c) = (tint_at(&g, 0.0), tint_at(&g, 2.0));
    assert!(a[0] > 0.8 && c[0] > 0.8, "{a:?} {c:?}");
}

#[test]
fn bake_untagged_components_follow_order() {
    // No ids: connected components, default order = x ascending; order "-x" reverses.
    let (g, _) = bake(&textured(three_boxes(false), per_tints()));
    let a = tint_at(&g, 0.0);
    assert!(a[0] > 0.8 && a[2] < 0.2, "x=0 is component 0 (red): {a:?}");
    let (g, _) = bake(&textured(
        three_boxes(false),
        TexRef {
            order: "-x".into(),
            ..per_tints()
        },
    ));
    let a = tint_at(&g, 0.0);
    assert!(
        a[2] > 0.8 && a[0] < 0.2,
        "x=0 is the last component (blue): {a:?}"
    );
}

#[test]
fn bake_mat_color_feeds_the_color_input() {
    // `mat(color=[...])` reaches the .ftex as `color`, per instance (inst 3, 2, 1 along +X)
    let per = |src: &str| TexRef {
        per: vec![(
            "color".into(),
            vec![
                TexVal::Str("#ff0000".into()),
                TexVal::Str("#00ff00".into()),
                TexVal::Str("#0000ff".into()),
            ],
        )],
        ..tex(src)
    };
    for src in [
        "size 64\nbase = color",
        "size 64\nparam color = #ffffff\nbase = color",
    ] {
        let (g, rep) = bake(&textured(three_boxes(true), per(src)));
        assert!(rep.warnings.is_empty(), "{:?}", rep.warnings);
        let (a, c) = (tint_at(&g, 0.0), tint_at(&g, 2.0));
        assert!(
            a[2] > 0.8 && a[0] < 0.2,
            "{src}: x=0 is instance 3 (blue): {a:?}"
        );
        assert!(
            c[0] > 0.8 && c[2] < 0.2,
            "{src}: x=2 is instance 1 (red): {c:?}"
        );
    }
    // a constant tints every instance; without color= the input is white
    let red = TexRef {
        set: vec![("color".into(), TexVal::Str("#ff0000".into()))],
        ..tex("size 64\nbase = color*0.5")
    };
    let (g, _) = bake(&textured(three_boxes(true), red));
    let a = tint_at(&g, 0.0);
    assert!((a[0] - 0.5).abs() < 0.02 && a[1] < 0.02, "{a:?}");
    let (g, _) = bake(&textured(
        three_boxes(true),
        tex("size 64\nbase = color*0.5"),
    ));
    let a = tint_at(&g, 0.0);
    assert!(
        (a[0] - 0.5).abs() < 0.02 && (a[0] - a[2]).abs() < 0.02,
        "{a:?}"
    );
    // a .ftex that does not take it: color= is ignored, with a warning
    let (_, rep) = bake(&textured(
        three_boxes(true),
        per("size 64\nbase = rgb(0.5)"),
    ));
    assert_eq!(rep.warnings.len(), 1, "{:?}", rep.warnings);
    assert!(
        rep.warnings[0].contains("color= of 'wood' ignored"),
        "{:?}",
        rep.warnings
    );
}

#[test]
fn bake_layout_all_fills_each_face() {
    // `layout="all"`: every face of the box maps the whole image, its UVs span the full cell.
    let all = TexRef {
        layout: "all".into(),
        ..tex(LABEL)
    };
    let (g, rep) = bake(&textured(make_box(2.0, 1.0, 0.5, 1), all));
    assert_clean(&g, 1);
    assert!(
        rep.lines[0].contains("image on 6 faces"),
        "{}",
        rep.lines[0]
    );
    let uv = uvs(&g);
    let (lo, hi) = uv
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[0]), h.max(p[0])));
    // one 64 px cell with 8 px padding, in a 128 px atlas: [8.5, 71.5] / 128
    assert!(
        (lo - 8.5 / 128.0).abs() < 1e-4 && (hi - 71.5 / 128.0).abs() < 1e-4,
        "{lo} {hi}"
    );
    assert_eq!(uv.len(), 24, "4 corners per face, all at cell corners");
}

#[test]
fn plan_cells_groups_by_face_and_aspect() {
    // one box: front/back 4:1, sides 2:1, top/bottom 2:1 (kinds 0 side, 1 top, 2 bottom)
    let ch = [
        (0, 0, 4.0),
        (0, 0, 2.0),
        (0, 0, 4.02),
        (0, 0, 1.98),
        (0, 1, 2.0),
        (0, 2, 2.0),
    ];
    let (of, cells) = plan_cells(&ch, 1, false, false);
    assert_eq!((of, cells), (vec![0; 6], vec![(0, 1, 1.0)]));
    let (of, cells) = plan_cells(&ch, 1, true, false);
    assert_eq!(
        (of, cells),
        (
            vec![0, 0, 0, 0, 1, 2],
            vec![(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)]
        )
    );
    let (of, cells) = plan_cells(&ch, 1, false, true);
    assert_eq!(of, [1, 0, 1, 0, 0, 0]);
    assert_eq!(cells, [(0, 1, 2.0), (0, 1, 4.02)]);
    let (of, cells) = plan_cells(&ch, 1, true, true);
    assert_eq!(of, [1, 0, 1, 0, 2, 3]);
    assert_eq!(cells.len(), 4);
    // two variants never share a cell; 6 formats keep 6 cells at their own aspect
    let many: Vec<(usize, u8, f32)> = (0..7)
        .map(|k| (k / 6, 0, 1.5f32.powi(k as i32 % 6)))
        .collect();
    let (of, cells) = plan_cells(&many, 2, false, true);
    assert_eq!(of, [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(cells[5], (0, 1, 1.5f32.powi(5)));
    // keycaps: 10 widths from 1u to 6.25u all keep their aspect within 15 %
    let keys: Vec<(usize, u8, f32)> = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.75, 3.0, 4.0, 6.25]
        .iter()
        .map(|&a| (0, 0, a))
        .collect();
    let (of, cells) = plan_cells(&keys, 1, false, true);
    assert!(cells.len() >= 8, "{cells:?}");
    assert!(keys
        .iter()
        .zip(&of)
        .all(|(k, &o)| (cells[o].2 / k.2 - 1.0).abs() < 0.15));
    // past MAX_ASPECTS formats the clusters widen instead of collapsing to one median
    let wide: Vec<(usize, u8, f32)> = (0..40).map(|k| (0, 0, 1.1f32.powi(k))).collect();
    let (of, cells) = plan_cells(&wide, 1, false, true);
    assert!(cells.len() > 4 && cells.len() <= super::atlas::MAX_ASPECTS);
    assert!(wide
        .iter()
        .zip(&of)
        .all(|(k, &o)| (cells[o].2 / k.2).ln().abs() < 0.7));
}

#[test]
fn bake_alpha_gives_rgba_png_and_blend() {
    // without alpha: JPEG base colour, no alphaMode
    let (g, _) = bake(&textured(bevelled_slab(), tex(LABEL)));
    let mat = &g.json["materials"][0];
    assert!(mat.get("alphaMode").is_none(), "{mat}");
    let bi = &g.json["images"][0];
    assert_eq!(bi["mimeType"], "image/jpeg");
    // with alpha: RGBA PNG carrying it, alphaMode BLEND (atlas and tile paths)
    for src in [
        "size 64\nbase = rgb(1,0,0)\nalpha = uv.x",
        "size 64 tile\nbase = rgb(1,0,0)\nalpha = 0.25",
    ] {
        let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
        let mat = &g.json["materials"][0];
        assert_eq!(mat["alphaMode"], "BLEND", "{src}: {mat}");
        let t = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            .as_u64()
            .unwrap() as usize;
        let img = &g.json["images"][g.json["textures"][t]["source"].as_u64().unwrap() as usize];
        assert_eq!(img["mimeType"], "image/png", "{src}");
        let b = g
            .blob(img["bufferView"].as_u64().unwrap() as usize)
            .unwrap();
        assert_eq!(crate::codec::png::header(b).map(|h| h.2), Some(6), "{src}");
        let (_, _, px) = crate::codec::png::decode(b).unwrap();
        let alphas: Vec<u8> = px.iter().map(|p| p[3]).collect();
        assert!(alphas.iter().any(|&a| a < 200), "{src}: alpha lost");
    }
}

#[test]
fn bake_emit_gives_an_emissive_texture() {
    // without emit: no emissive texture, no factor
    let (g, _) = bake(&textured(bevelled_slab(), tex(LABEL)));
    let mat = &g.json["materials"][0];
    assert!(mat.get("emissiveTexture").is_none() && mat.get("emissiveFactor").is_none());
    assert_eq!(g.json["images"].as_array().unwrap().len(), 1);
    let src = "size 64\nbase = rgb(0.1)\nemit = rgb(1,0.8,0)*text(\"7\", size=0.6)";
    for (factor, want) in [
        ([0.0; 3], [1.0, 1.0, 1.0]),
        ([0.5, 0.25, 0.0], [0.5, 0.25, 0.0]),
    ] {
        let mut m = textured(bevelled_slab(), tex(src));
        m.materials[0].emissive = factor;
        for tile in [false, true] {
            let mut m = m.clone();
            if tile {
                m.materials[0].tex = Some(Box::new(tex(&src.replace("size 64", "size 64 tile"))));
            }
            let (g, _) = bake(&m);
            let mat = &g.json["materials"][0];
            let f: Vec<f64> = mat["emissiveFactor"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            // the export stores mat(emissive=) in linear light
            for k in 0..3 {
                let w = if factor == [0.0; 3] {
                    want[k]
                } else {
                    srgb_to_linear(want[k])
                };
                assert!((f[k] - w as f64).abs() < 1e-4, "{mat}");
            }
            let t = mat["emissiveTexture"]["index"].as_u64().unwrap() as usize;
            let img = &g.json["images"][g.json["textures"][t]["source"].as_u64().unwrap() as usize];
            assert_eq!(img["mimeType"], "image/jpeg");
            let b = g
                .blob(img["bufferView"].as_u64().unwrap() as usize)
                .unwrap();
            let (_, _, px) = crate::codec::jpeg::decode(b).unwrap();
            // glyph lit (yellow), background dark
            assert!(px.iter().any(|p| p[0] > 200 && p[1] > 150 && p[2] < 80));
            assert!(px.iter().filter(|p| p[0] < 30).count() > px.len() / 2);
        }
    }
    // values above 1: the map is scaled to its brightest texel, the rest is the strength
    let (g, _) = bake(&textured(
        bevelled_slab(),
        tex("size 32\nbase = rgb(0.1)\nemit = rgb(1,0.5,0)*4*uv.x"),
    ));
    let k = &g.json["materials"][0]["extensions"]["KHR_materials_emissive_strength"];
    let k = k["emissiveStrength"].as_f64().unwrap();
    assert!(k > 3.5 && k <= 4.0, "{k}");
    // `mat(emissive_strength=)` without `emissive=` multiplies it
    let mut m = textured(
        bevelled_slab(),
        tex("size 32\nbase = rgb(0.1)\nemit = rgb(1,0.5,0)*2"),
    );
    m.materials[0].emissive_strength = 3.0;
    let (g, _) = bake(&m);
    let k = &g.json["materials"][0]["extensions"]["KHR_materials_emissive_strength"];
    assert!(
        (k["emissiveStrength"].as_f64().unwrap() - 6.0).abs() < 1e-4,
        "{k}"
    );
    // `emit` must be a colour or a grey level
    let e = crate::build("base = rgb(1)\nemit = vec(1,2)", 1)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("'emit' must be rgb"), "{e}");
}

#[test]
fn bake_many_variants_by_face_and_aspect_stays_within_max_image() {
    // the reported repro: 4096 bevelled boxes, variants=4096, a .ftex reading face and
    // aspect (12288+ cells, more than the 16384 cells of 16 px a 4096 px atlas holds)
    let one = sculta_core::ops::bevel_edges(
        &make_box(0.4, 0.2, 0.1, 1),
        &sculta_core::selector::EdgeSelector::OuterRim,
        0.01,
        1,
        2,
    )
    .unwrap();
    let mut m = PolyMesh::default();
    for k in 0..4096u32 {
        let mut b = one.clone();
        b.translate(Vec3::new((k % 64) as f64, (k / 64) as f64, 0.0));
        m.append_mesh(&b);
    }
    let src = "size 16\nbase = rgb(face*0.3, aspect*0.1, uv.x)";
    let (g, rep) = bake(&textured(
        m,
        TexRef {
            variants: 4096,
            ..tex(src)
        },
    ));
    for img in g.json["images"].as_array().unwrap() {
        let b = g
            .blob(img["bufferView"].as_u64().unwrap() as usize)
            .unwrap();
        let (w, h) = image_size(b);
        assert!(w <= MAX_IMAGE && h <= MAX_IMAGE, "{w}x{h}: {:?}", rep.lines);
    }
    assert!(
        rep.warnings
            .iter()
            .any(|w| w.contains("no split by aspect")),
        "{:?}",
        rep.warnings
    );
}

#[test]
fn fit_cells_never_exceeds_the_atlas_limit() {
    // max 256 px with 8 px padding: at most 8 x 8 = 64 cells of 16 px
    let fits = |cells: &[(usize, u8, f32)]| {
        let (c, r) = grid_of(cells.len());
        atlas_grid(c, r, 16, 8, 256).is_some_and(|g| g.2 <= 256 && g.3 <= 256)
    };
    // 20 variants x 3 face kinds x 2 aspects = 120 cells: aspect dropped, 60 by face fit
    let ch: Vec<(usize, u8, f32)> = (0..20)
        .flat_map(|v| (0..3u8).flat_map(move |k| [(v, k, 1.0), (v, k, 4.0)]))
        .collect();
    let (of, cells, f, a, folded) = fit_cells(&ch, 20, true, true, 8, 256);
    assert_eq!((cells.len(), f, a, folded), (60, true, false, None));
    assert!(fits(&cells) && of.iter().all(|&c| c < cells.len()));
    // 30 variants x 3 face kinds = 90: face dropped too, 30 cells
    let ch: Vec<(usize, u8, f32)> = (0..30)
        .flat_map(|v| (0..3u8).map(move |k| (v, k, 1.0)))
        .collect();
    let (_, cells, f, a, folded) = fit_cells(&ch, 30, true, true, 8, 256);
    assert_eq!((cells.len(), f, a, folded), (30, false, false, None));
    // 4096 variants: folded to 64, each chart keeps its variant modulo 64
    let ch: Vec<(usize, u8, f32)> = (0..4096).map(|v| (v, 0, 1.0)).collect();
    let (of, cells, f, a, folded) = fit_cells(&ch, 4096, true, true, 8, 256);
    assert_eq!((cells.len(), f, a, folded), (64, false, false, Some(64)));
    assert!(fits(&cells));
    assert!(ch.iter().zip(&of).all(|(c, &o)| cells[o].0 == c.0 % 64));
    // the real limit: the 4096-box repro (3 face kinds x 2+ aspects) stays within 4096 px
    let ch: Vec<(usize, u8, f32)> = (0..4096)
        .flat_map(|v| (0..3u8).flat_map(move |k| [(v, k, 1.0), (v, k, 3.0)]))
        .collect();
    let (_, cells, _, _, _) = fit_cells(&ch, 4096, true, true, 8, MAX_IMAGE);
    let (c, r) = grid_of(cells.len());
    let g = atlas_grid(c, r, 1024, 8, MAX_IMAGE).unwrap();
    assert!(g.2 <= MAX_IMAGE && g.3 <= MAX_IMAGE, "{g:?}");
}

#[test]
fn bake_face_input_picks_a_cell_per_face_kind() {
    // side red, top green, bottom blue (glTF Y-up: top normal = +Y)
    let src = "size 64\nbase = sel(face, #ff0000, #00ff00, #0000ff)";
    let (g, rep) = bake(&textured(make_box(2.0, 1.0, 0.5, 1), tex(src)));
    assert_clean(&g, 1);
    assert!(
        rep.lines[0].contains("1 variant (3 cells") && rep.lines[0].contains("on 6 faces"),
        "{}",
        rep.lines[0]
    );
    let (top, bottom, side) = (
        tint_where(&g, |_, n| n[1] > 0.9),
        tint_where(&g, |_, n| n[1] < -0.9),
        tint_where(&g, |_, n| n[1].abs() < 0.1),
    );
    assert!(top[1] > 0.8 && top[0] < 0.2, "{top:?}");
    assert!(bottom[2] > 0.8 && bottom[1] < 0.2, "{bottom:?}");
    assert!(side[0] > 0.8 && side[1] < 0.2, "{side:?}");
    // tileable: the three kinds still get their own cell (atlas instead of REPEAT)
    let (g, rep) = bake(&textured(
        make_box(2.0, 1.0, 0.5, 1),
        tex(&src.replace("64", "64 tile")),
    ));
    assert!(rep.lines[0].contains("3 cells"), "{}", rep.lines[0]);
    assert_eq!(
        g.json["samplers"][0]["wrapS"].as_u64(),
        Some(CLAMP_TO_EDGE as u64)
    );
    assert!(tint_where(&g, |_, n| n[1] > 0.9)[1] > 0.8);
    // cylinder (chip): the cap is not the side
    let (g, _) = bake(&textured(make_cylinder(0.5, 0.2, 32, 1), tex(src)));
    let (top, side) = (
        tint_where(&g, |_, n| n[1] > 0.9),
        tint_where(&g, |_, n| n[1].abs() < 0.1),
    );
    assert!(
        top[1] > 0.8 && top[0] < 0.2 && side[0] > 0.8 && side[1] < 0.2,
        "{top:?} {side:?}"
    );
    // `face=` given on the material: one constant cell
    let fixed = TexRef {
        set: vec![("face".into(), TexVal::Num(2.0))],
        ..tex(src)
    };
    let (g, rep) = bake(&textured(make_box(2.0, 1.0, 0.5, 1), fixed));
    assert!(!rep.lines[0].contains("cells"), "{}", rep.lines[0]);
    assert!(tint_where(&g, |_, n| n[1] > 0.9)[2] > 0.8);
}

#[test]
fn bake_cylinder_uv_frame_per_axis() {
    // Pins the SPEC: for cyl(axis=a) (rotations as in sculta-lang), the script direction
    // at u = 0 (seam), 0.25, 0.5, and the end where the image top (v = 0) is.
    // Script (Z up, front -Y) -> glTF: (x, y, z) -> (x, z, -y).
    let gl = |v: [f32; 3]| [v[0], v[2], -v[1]];
    let dot = |a: &[f32], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    type Dir = [f32; 3];
    let (px, nx, py, ny, pz, nz): (Dir, Dir, Dir, Dir, Dir, Dir) = (
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    );
    // (axis, rotation, u = 0, u = 0.25, u = 0.5, image top)
    for (axis, r, u0, u25, u50, top) in [
        ("z", [0.0, 0.0, 0.0], nx, ny, px, pz),
        ("x", [0.0, 90.0, 0.0], pz, ny, nz, px),
        ("y", [90.0, 0.0, 0.0], nx, pz, px, py),
    ] {
        let mut m = make_cylinder(0.17, 0.15, 32, 1);
        m.rotate_deg(r[0], r[1], r[2]);
        let (g, _) = bake(&textured(m, tex("size 64\nbase = rgb(uv.x, uv.y, 0)")));
        let at = |d: Dir| tint_where(&g, |_, n| dot(n, gl(d)) > 0.97);
        let (a, b) = (at(u25), at(u50));
        assert!((a[0] - 0.25).abs() < 0.03, "axis {axis}: u {a:?}");
        assert!((b[0] - 0.5).abs() < 0.03, "axis {axis}: u {b:?}");
        // just past the seam: u near 0 on the side of u = 0.25
        let s = [
            u0[0] + 0.36 * u25[0],
            u0[1] + 0.36 * u25[1],
            u0[2] + 0.36 * u25[2],
        ];
        let l = dot(&s, s).sqrt();
        let c = tint_where(&g, |_, n| dot(n, gl(s)) / l > 0.99);
        assert!(c[0] < 0.1, "axis {axis}: seam {c:?}");
        // image top (v = 0) at the `top` end of the axis
        let v = tint_where(&g, |p, n| dot(n, gl(u25)) > 0.97 && dot(p, gl(top)) > 0.0);
        assert!(v[1] < 0.05, "axis {axis}: v {v:?}");
    }
}

#[test]
fn bake_aspect_input_follows_each_face() {
    // 2 x 1 x 0.5 m box: front/back 4:1, left/right and top/bottom 2:1 -> two cells
    let src = TexRef {
        layout: "all".into(),
        ..tex("size 64\nbase = rgb(aspect/8, 0, 0)")
    };
    let (g, rep) = bake(&textured(make_box(2.0, 1.0, 0.5, 1), src));
    assert!(rep.lines[0].contains("(2 cells"), "{}", rep.lines[0]);
    let (front, side, top) = (
        tint_where(&g, |_, n| n[2].abs() > 0.9)[0],
        tint_where(&g, |_, n| n[0].abs() > 0.9)[0],
        tint_where(&g, |_, n| n[1] > 0.9)[0],
    );
    assert!(
        (front - 0.5).abs() < 0.03 && (side - 0.25).abs() < 0.03 && (top - 0.25).abs() < 0.03,
        "{front} {side} {top}"
    );
    // a `param aspect` of the .ftex stays an ordinary param
    let (_, rep) = bake(&textured(
        make_box(2.0, 1.0, 0.5, 1),
        tex("size 64\nparam aspect = 2\nbase = rgb(aspect/8)"),
    ));
    assert!(!rep.lines[0].contains("cells"), "{}", rep.lines[0]);
}

#[test]
fn bake_tile_variants_keep_metric_scale() {
    // 2 seed variants of a tileable texture on 3 boxes of 0.2 m, tile 0.4 m: each face shows
    // half a cell (32 of 64 px) per axis.
    let (g, rep) = bake(&textured(
        three_boxes(true),
        TexRef {
            variants: 2,
            tile: 0.4,
            ..tex(TILE)
        },
    ));
    assert_clean(&g, 1);
    assert!(
        rep.lines[0].contains("2 variants") && rep.lines[0].contains("0.4 m per cell"),
        "{}",
        rep.lines[0]
    );
    // 2 cells of 64 + 2 x 8 px: 160 px, in a 256 px wide atlas
    let (uv, w) = (uvs(&g), 256.0);
    let span = uv[..4].iter().map(|p| p[0]).fold(f32::MIN, f32::max)
        - uv[..4].iter().map(|p| p[0]).fold(f32::MAX, f32::min);
    assert!((span * w - 32.0).abs() < 0.6, "{}", span * w);
}

#[test]
fn bake_smooth_side_is_one_chart() {
    // Cylinder side (analytic UVs, 32 facets): one continuous chart, caps apart.
    let (_, rep) = bake(&textured(make_cylinder(0.5, 1.0, 32, 1), tex(LABEL)));
    assert!(
        rep.lines[0].contains("of 3 faces") || rep.lines[0].contains("of 4 faces"),
        "{}",
        rep.lines[0]
    );
}

/// Per triangle of the baked mesh: (3D area, atlas footprint in px, singular values of the
/// 3D -> atlas px map, largest then smallest, in px per metre).
fn mapping(g: &Glb) -> Vec<(f64, f64, f64, f64)> {
    let p = g.primitives()[0];
    let (pos, _, idx) = g.read_primitive(p).unwrap();
    let uv = uvs(g);
    let img = &g.json["images"][0];
    let (w, h) = image_size(
        g.blob(img["bufferView"].as_u64().unwrap() as usize)
            .unwrap(),
    );
    let (w, h) = (w as f64, h as f64);
    idx.chunks_exact(3)
        .map(|t| {
            let q = |i: u32| {
                let v = pos[i as usize];
                [v[0] as f64, v[1] as f64, v[2] as f64]
            };
            let px = |i: u32| [uv[i as usize][0] as f64 * w, uv[i as usize][1] as f64 * h];
            let (a, b, c) = (q(t[0]), q(t[1]), q(t[2]));
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            let x = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
            let (x2, cr) = (
                e2[0] * x[0] + e2[1] * x[1] + e2[2] * x[2],
                [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ],
            );
            let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            let y2 = area2 / l1;
            let (ua, ub, uc) = (px(t[0]), px(t[1]), px(t[2]));
            let d1 = [ub[0] - ua[0], ub[1] - ua[1]];
            let d2 = [uc[0] - ua[0], uc[1] - ua[1]];
            // M * [(l1, 0), (x2, y2)] = [d1, d2]
            let m = [
                [d1[0] / l1, (d2[0] - d1[0] / l1 * x2) / y2],
                [d1[1] / l1, (d2[1] - d1[1] / l1 * x2) / y2],
            ];
            let (p0, p1) = (
                m[0][0] * m[0][0] + m[1][0] * m[1][0],
                m[0][1] * m[0][1] + m[1][1] * m[1][1],
            );
            let r = m[0][0] * m[0][1] + m[1][0] * m[1][1];
            let (tr, det) = (p0 + p1, p0 * p1 - r * r);
            let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
            let (s1, s2) = ((tr / 2.0 + disc).sqrt(), (tr / 2.0 - disc).max(0.0).sqrt());
            let fp = [ua, ub, uc].iter().fold(0.0f64, |m, u| {
                m.max((u[0] - ua[0]).abs()).max((u[1] - ua[1]).abs())
            });
            (area2 / 2.0, fp, s1, s2)
        })
        .collect()
}

/// No face of a non-tile texture gets a degenerate or squeezed image: every triangle either
/// samples the edge swatch (footprint under 2.5 px, isotropic) or maps the image with the
/// anisotropy of the largest face within x1.5, and none collapses (smallest scale > 0).
fn assert_no_smear(g: &Glb, what: &str) -> Result<(), String> {
    let tris = mapping(g);
    let layout: Vec<_> = tris.iter().filter(|t| t.1 > 2.5).collect();
    let main = layout
        .iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or(format!("{what}: no face shows the image"))?;
    let ref_anis = main.2 / main.3;
    for t in &tris {
        if !(t.3 > 1e-6 * t.2 && t.3 > 0.0) {
            return Err(format!("{what}: degenerate mapping {t:?}"));
        }
        let anis = t.2 / t.3;
        if t.1 <= 2.5 {
            if anis > 1.01 {
                return Err(format!("{what}: edge face not isotropic {t:?}"));
            }
        } else if !(ref_anis / 1.5..=ref_anis * 1.5).contains(&anis) {
            return Err(format!(
                "{what}: image squeezed x{:.1} against the main face ({t:?})",
                anis / ref_anis
            ));
        }
    }
    Ok(())
}

fn non_tile_shapes() -> Vec<(&'static str, PolyMesh)> {
    let wedge = sculta_core::primitives::make_extrude_2d(
        &[
            (0.150, -0.01),
            (0.212, -0.015),
            (0.212, 0.015),
            (0.150, 0.01),
        ],
        0.0,
        0.02,
        1,
    )
    .unwrap();
    vec![
        ("slab", make_box(1.8, 0.9, 0.02, 1)),
        ("board", make_box(0.6, 0.02, 0.4, 1)),
        ("cube", make_box(0.1, 0.1, 0.1, 1)),
        ("chip", make_cylinder(0.03, 0.01, 8, 1)),
        ("can", make_cylinder(0.037, 0.11, 28, 1)),
        (
            "cone",
            sculta_core::primitives::make_cone(0.036, 0.018, 0.08, 8, 1),
        ),
        ("wedge", wedge),
        ("bevelled slab", bevelled_slab()),
    ]
}

/// 1.8 x 0.9 x 0.04 slab, outer rim bevelled, turned upside down: one bevel strip continues
/// the UVs of the face now on top.
fn bevelled_slab() -> PolyMesh {
    let mut m = sculta_core::ops::bevel_edges(
        &make_box(1.8, 0.9, 0.04, 1),
        &sculta_core::selector::EdgeSelector::OuterRim,
        0.014,
        1,
        2,
    )
    .unwrap();
    m.rotate_deg(180.0, 0.0, 0.0);
    m
}

#[test]
fn bake_non_tile_never_smears_the_image() {
    for (what, m) in non_tile_shapes() {
        let (g, rep) = bake(&textured(m, tex(LABEL)));
        assert_no_smear(&g, what).unwrap_or_else(|e| panic!("{e}\n{}", rep.lines[0]));
    }
    // `layout="all"` (the former behaviour) does squeeze it on a slab's sides and a chip's rim
    for what in ["slab", "chip"] {
        let m = non_tile_shapes()
            .into_iter()
            .find(|s| s.0 == what)
            .unwrap()
            .1;
        let all = TexRef {
            layout: "all".into(),
            ..tex(LABEL)
        };
        let (g, rep) = bake(&textured(m, all));
        assert!(
            assert_no_smear(&g, what).is_err(),
            "{what}: {}",
            rep.lines[0]
        );
        assert!(!rep.lines[0].contains("edge colour"), "{}", rep.lines[0]);
    }
}

#[test]
fn layout_main_keeps_the_faces_shaped_like_the_main_one() {
    let (g, rep) = bake(&textured(make_box(1.8, 0.9, 0.02, 1), tex(LABEL)));
    assert!(
        rep.lines[0].contains("image on 2 of 6 faces, edge colour on 4"),
        "{}",
        rep.lines[0]
    );
    // red label with a white "A": the sides take the border average, red
    let side = tint_where(&g, |_, n| n[1].abs() < 0.1);
    assert!(side[0] > 0.9 && side[1] < 0.1 && side[2] < 0.1, "{side:?}");
    // chip: caps show the image, the 8 rim facets the edge colour
    let (_, rep) = bake(&textured(make_cylinder(0.03, 0.01, 8, 1), tex(LABEL)));
    assert!(rep.lines[0].contains("edge colour on"), "{}", rep.lines[0]);
    // can (curved side larger than the caps): the label stays on the side
    let (g, rep) = bake(&textured(
        make_cylinder(0.037, 0.11, 28, 1),
        tex("size 64\nbase = mix(#0000ff, #00ff00, step(0.5, uv.x))"),
    ));
    assert!(rep.lines[0].contains("image on 1 of 3"), "{}", rep.lines[0]);
    let cap = tint_where(&g, |_, n| n[1] > 0.9);
    assert!(
        cap[1] > 0.3 && cap[2] > 0.3,
        "cap = border average of blue and green: {cap:?}"
    );
    // pure decision on chart stats
    let c = |inst, area, n: [f32; 3], kind, aspect| ChartStat {
        inst,
        area,
        n: [n[0] * area, n[1] * area, n[2] * area],
        kind,
        aspect,
    };
    let st = [
        c(0, 1.0, [0.0, 1.0, 0.0], 1, 2.0),   // top (main)
        c(0, 1.05, [0.0, -1.0, 0.0], 2, 2.1), // bottom, a bit larger: the top still wins
        c(0, 0.02, [0.0, 0.0, 1.0], 0, 90.0), // thin side
        c(0, 0.3, [0.0, 1.0, 0.0], 1, 6.0),   // parallel but other shape
        c(1, 0.5, [1.0, 0.0, 0.0], 0, 1.0),   // other instance: its own main
    ];
    assert_eq!(
        layout_charts(&st, Layout::Main),
        [true, true, false, false, true]
    );
    assert_eq!(layout_charts(&st, Layout::All), [true; 5]);
    assert_eq!(
        layout_charts(&st, parse_layout("top,sides").unwrap().unwrap()),
        [true, false, true, true, true]
    );
    assert_eq!(parse_layout("").unwrap(), None);
    assert!(parse_layout("front")
        .unwrap_err()
        .contains("top, bottom, sides"));
}

#[test]
fn layout_and_edge_options() {
    let slab = || make_box(1.8, 0.9, 0.02, 1);
    // edge= sets the colour of the faces left out
    let (g, _) = bake(&textured(
        slab(),
        TexRef {
            edge: "#00ff00".into(),
            ..tex(LABEL)
        },
    ));
    let side = tint_where(&g, |_, n| n[1].abs() < 0.1);
    assert!(side[1] > 0.9 && side[0] < 0.1, "{side:?}");
    // layout="sides": the top gets the edge colour, the 4 sides the image
    let (g, rep) = bake(&textured(
        slab(),
        TexRef {
            layout: "sides".into(),
            edge: "blue".into(),
            ..tex(LABEL)
        },
    ));
    assert!(rep.lines[0].contains("image on 4 of 6"), "{}", rep.lines[0]);
    let top = tint_where(&g, |_, n| n[1] > 0.9);
    assert!(top[2] > 0.7 && top[0] < 0.2, "{top:?} {}", rep.lines[0]);
    // a .ftex reading `face` draws every face itself
    let (_, rep) = bake(&textured(
        slab(),
        tex("size 64\nbase = sel(face, #ff0000, #00ff00, #0000ff)"),
    ));
    assert!(!rep.lines[0].contains("edge colour"), "{}", rep.lines[0]);
    // tileable: unchanged, layout/edge ignored with a warning
    let (_, rep) = bake(&textured(
        slab(),
        TexRef {
            tile: 0.5,
            layout: "top".into(),
            ..tex(TILE)
        },
    ));
    assert!(rep.lines[0].contains("tile 64px"), "{}", rep.lines[0]);
    assert!(rep.warnings[0].contains("ignored"), "{:?}", rep.warnings);
    // bad colour
    let m = textured(
        slab(),
        TexRef {
            edge: "#zz".into(),
            ..tex(LABEL)
        },
    );
    let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
    let e = bake_glb(&glb, Path::new("."), &BakeOpts::default()).unwrap_err();
    assert!(e.contains("edge=\"#zz\""), "{e}");
}

#[test]
fn baked_images_are_powers_of_two_with_valid_tangents() {
    for (what, m) in non_tile_shapes() {
        let (g, _) = bake(&textured(m, tex(LABEL)));
        assert!(g.json.get("extensionsRequired").is_none(), "{what}");
        for img in g.json["images"].as_array().unwrap() {
            let b = g
                .blob(img["bufferView"].as_u64().unwrap() as usize)
                .unwrap();
            let (w, h) = if img["mimeType"] == "image/png" {
                use crate::codec::png::has_chunk;
                assert!(
                    !has_chunk(b, b"gAMA") && !has_chunk(b, b"sRGB") && !has_chunk(b, b"iCCP"),
                    "{what}: linear data maps carry no colour-space chunk"
                );
                image_size(b)
            } else {
                image_size(b)
            };
            assert!(
                w.is_power_of_two() && h.is_power_of_two() && w <= MAX_IMAGE && h <= MAX_IMAGE,
                "{what}: {w}x{h}"
            );
        }
        let at = &g.json["meshes"][0]["primitives"][0]["attributes"];
        let (t, _) = g
            .accessor_f32(at["TANGENT"].as_u64().unwrap() as usize)
            .unwrap();
        let (n, _) = g
            .accessor_f32(at["NORMAL"].as_u64().unwrap() as usize)
            .unwrap();
        for (t, n) in t.chunks_exact(4).zip(n.chunks_exact(3)) {
            let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            let d = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
            assert!(
                (len - 1.0).abs() < 1e-3 && d.abs() < 1e-3 && t[3].abs() == 1.0,
                "{what}: tangent {t:?} normal {n:?}"
            );
        }
    }
    // grid sizes
    assert_eq!(
        atlas_grid(1, 1, 2048, 8, 4096),
        Some((2032, 2048, 2048, 2048))
    );
    assert_eq!(atlas_grid(1, 1, 64, 8, 4096), Some((64, 80, 128, 128)));
    assert_eq!(atlas_grid(7, 6, 256, 8, 4096), Some((256, 272, 2048, 2048)));
    assert_eq!(
        atlas_grid(14, 14, 256, 8, 4096),
        Some((256, 272, 4096, 4096))
    );
    assert_eq!(
        atlas_grid(2, 2, 2048, 8, 4096),
        Some((2032, 2048, 4096, 4096))
    );
    assert_eq!(
        atlas_grid(8, 8, 2048, 8, 4096),
        Some((496, 512, 4096, 4096))
    );
    // 128 x 128 cells of 16 px + 2 x 8 px padding fill 4096 px; one more does not fit
    assert!(atlas_grid(128, 128, 2048, 8, 4096).is_some());
    assert_eq!(atlas_grid(129, 128, 2048, 8, 4096), None);
    assert_eq!(pot_size(1000, 4096), 1024);
    assert_eq!(pot_size(8192, 4096), 4096);
    assert_eq!(pot_size(512, 1000), 512);
}

#[test]
fn bake_reports_ftex_errors_and_file_policy() {
    let m = textured(make_box(1.0, 1.0, 1.0, 1), tex("base = fmb(pos)"));
    let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
    let e = bake_glb(&glb, Path::new("."), &BakeOpts::default()).unwrap_err();
    assert!(e.contains("wood") && e.contains("fbm"), "{e}");
    let m = textured(make_box(1.0, 1.0, 1.0, 1), tex("missing.ftex"));
    let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
    let e = bake_glb(
        &glb,
        Path::new("."),
        &BakeOpts {
            allow_fs: false,
            ..BakeOpts::default()
        },
    )
    .unwrap_err();
    assert!(e.contains("file access is disabled"), "{e}");
    assert!(bake_glb(&glb, Path::new("."), &BakeOpts::default())
        .unwrap_err()
        .contains("missing.ftex"));
}

#[test]
fn ftex_files_honour_the_fs_root() {
    let dir = std::env::temp_dir().join(format!("sculta_tex_root_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("proj")).unwrap();
    std::fs::write(dir.join("a.ftex"), "size 16\nbase = rgb(0.5)").unwrap();
    let t = TexRef {
        src: "../a.ftex".into(),
        ..TexRef::default()
    };
    let opts = |root: &str| BakeOpts {
        fs_root: Some(dir.join(root)),
        ..BakeOpts::default()
    };
    let e = load_source(&t, &dir.join("proj"), &opts("proj")).unwrap_err();
    assert!(e.contains("escapes allowed directory"), "{e}");
    assert!(load_source(&t, &dir.join("proj"), &opts("")).is_ok());
    // the MCP's --root list confines them too, as it does load()/import()
    let roots = |r: &str| BakeOpts {
        fs_roots: vec![dir.join(r)],
        ..BakeOpts::default()
    };
    let e = load_source(&t, &dir.join("proj"), &roots("proj")).unwrap_err();
    assert!(e.contains("outside the allowed --root"), "{e}");
    assert!(load_source(&t, &dir.join("proj"), &roots("")).is_ok());
    // Inline sources need no file access.
    let inline = TexRef {
        src: "base = rgb(1)".into(),
        ..TexRef::default()
    };
    assert!(load_source(
        &inline,
        &dir,
        &BakeOpts {
            allow_fs: false,
            ..opts("proj")
        }
    )
    .is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn texref_json_shape_matches_core() {
    let t = TexRef {
        src: "a.ftex".into(),
        seed: 3,
        tile: 0.6,
        set: vec![("usure".into(), TexVal::Num(0.4))],
        per: vec![("teinte".into(), vec![TexVal::Str("#1a1a1a".into())])],
        ..TexRef::default()
    };
    let j = serde_json::json!({"src":"a.ftex","seed":3,"variants":1,"tile":0.6,"size":0,"order":"",
        "set":[["usure",{"Num":0.4}]],"per":[["teinte",[{"Str":"#1a1a1a"}]]]});
    assert_eq!(serde_json::from_value::<TexRef>(j).unwrap(), t);
}

#[test]
fn script_order_maps_z_up_axes() {
    // script y = glTF -z ; script z = glTF y
    let c = vec![[0.0, 0.0, -2.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]; // script y = 2, 1, 0
    assert_eq!(
        instance_indices(&c, &script_order("y").unwrap(), 0.0).0,
        [2, 1, 0]
    );
    assert_eq!(
        instance_indices(&c, &script_order("-y").unwrap(), 0.0).0,
        [0, 1, 2]
    );
    assert!(script_order("w").is_err());
}

/// Extension outputs: a constant is a factor, a varying output a lossless map; the GLB stays valid.
#[test]
fn bake_extension_outputs() {
    let src = "size 32 tile\nbase = rgb(0.5)\ncoat = 1\ncoat_rough = 0.1\nior = 1.45\n\
               sheen = #ff0000\nspecular = 0.5\naniso = 0.4\naniso_rot = 90\ntransmission = 0.8\nsubsurface = #ff0000";
    let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
    assert!(crate::glb::validate_bytes(&g.to_bytes().unwrap()).is_empty());
    let x = &g.json["materials"][0]["extensions"];
    assert_eq!(x["KHR_materials_clearcoat"]["clearcoatFactor"], 1.0);
    assert!(
        (x["KHR_materials_clearcoat"]["clearcoatRoughnessFactor"]
            .as_f64()
            .unwrap()
            - 0.1)
            .abs()
            < 1e-6
    );
    assert!((x["KHR_materials_ior"]["ior"].as_f64().unwrap() - 1.45).abs() < 1e-6);
    assert!(
        (x["KHR_materials_specular"]["specularFactor"]
            .as_f64()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-6
    );
    assert_eq!(x["KHR_materials_sheen"]["sheenColorFactor"][0], 1.0);
    let rot = x["KHR_materials_anisotropy"]["anisotropyRotation"]
        .as_f64()
        .unwrap();
    assert!((rot - std::f64::consts::FRAC_PI_2).abs() < 1e-5);
    // only the base image: every output but base is a factor
    assert_eq!(g.json["images"].as_array().unwrap().len(), 1);
    let used: Vec<&str> = g.json["extensionsUsed"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert_eq!(used.len(), 7, "{used:?}");
    let sss = &x["KHR_materials_diffuse_transmission"];
    assert_eq!(sss["diffuseTransmissionFactor"], 1.0);
    assert_eq!(sss["diffuseTransmissionColorFactor"][0], 1.0);
    assert_eq!(sss["diffuseTransmissionColorFactor"][1], 0.0);
    assert!(
        (x["KHR_materials_transmission"]["transmissionFactor"]
            .as_f64()
            .unwrap()
            - 0.8)
            .abs()
            < 1e-6
    );
    // extensions are optional: a viewer without them still shows the core material
    assert!(g.json.get("extensionsRequired").is_none());

    // a varying coat: clearcoat map (R = coat), roughness stays a factor
    let src = "size 32 tile\nbase = rgb(0.5)\ncoat = uv.x\ncoat_rough = 0.2";
    let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
    let cc = &g.json["materials"][0]["extensions"]["KHR_materials_clearcoat"];
    assert_eq!(cc["clearcoatFactor"], 1.0);
    assert!(
        cc["clearcoatTexture"]["index"].is_u64() && cc.get("clearcoatRoughnessTexture").is_none()
    );
    assert_eq!(g.json["images"].as_array().unwrap().len(), 2);
    assert_eq!(
        g.json["images"][1]["mimeType"], "image/png",
        "small maps stay lossless"
    );
    // a large noisy coat map goes JPEG
    let src =
        "size 1024 tile\nbase = rgb(0.5)\ncoat = 1\ncoat_rough = 0.1 + 0.5*hash(floor(uv*1024))";
    let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
    let ims = g.json["images"].as_array().unwrap();
    assert!(
        ims.iter().any(|i| i["mimeType"] == "image/jpeg"
            && i["name"].as_str().is_some_and(|n| n.ends_with("_coat"))),
        "{ims:?}"
    );
    // a large noisy roughness map of a dielectric goes JPEG as well
    let src = "size 1024 tile\nbase = rgb(0.5)\nrough = 0.2 + 0.6*hash(floor(uv*1024))";
    let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
    let ims = g.json["images"].as_array().unwrap();
    assert!(
        ims.iter().any(|i| i["mimeType"] == "image/jpeg"
            && i["name"].as_str().is_some_and(|n| n.ends_with("_orm"))),
        "{ims:?}"
    );
    // default values write nothing
    let (g, _) = bake(&textured(
        bevelled_slab(),
        tex("size 32\nbase = rgb(0.5)\ncoat = 0\nior = 1.5"),
    ));
    assert!(
        g.json["materials"][0].get("extensions").is_none()
            && g.json.get("extensionsUsed").is_none()
    );
}

/// Map weight: a dielectric's roughness is one grey channel; a heavy normal map falls back to
/// JPEG; a size above the cap warns.
#[test]
fn bake_keeps_lossless_maps_light() {
    fn img(g: &Glb, t: &serde_json::Value) -> (String, Vec<u8>) {
        let t = t["index"].as_u64().unwrap() as usize;
        let i = &g.json["images"][g.json["textures"][t]["source"].as_u64().unwrap() as usize];
        let b = g.blob(i["bufferView"].as_u64().unwrap() as usize).unwrap();
        (i["mimeType"].as_str().unwrap().to_string(), b.to_vec())
    }
    let (g, _) = bake(&textured(
        bevelled_slab(),
        tex("size 64 tile\nbase = rgb(0.5)\nrough = 0.3 + 0.5*fbm(pos*4)\nmetal = 0"),
    ));
    let p = &g.json["materials"][0]["pbrMetallicRoughness"];
    assert_eq!(p["metallicFactor"], 0.0);
    assert_eq!(p["roughnessFactor"], 1.0);
    let (mime, b) = img(&g, &p["metallicRoughnessTexture"]);
    assert_eq!(mime, "image/png");
    assert_eq!(crate::codec::png::header(&b).map(|h| h.2), Some(0));
    // white-noise relief at 1024 px: well over the PNG budget
    let (g, rep) = bake(&textured(
        bevelled_slab(),
        tex("size 1024 tile\nbase = rgb(0.5)\nheight = hash(floor(pos*1024))"),
    ));
    let (mime, _) = img(&g, &g.json["materials"][0]["normalTexture"]);
    assert_eq!(mime, "image/jpeg");
    assert!(rep.lines[0].contains("normal JPEG ("), "{}", rep.lines[0]);
    // above the cap
    let (_, rep) = bake(&textured(
        bevelled_slab(),
        TexRef {
            size: 4096,
            ..tex("size 64 tile\nbase = rgb(0.5)")
        },
    ));
    assert!(
        rep.warnings.iter().any(|w| w.contains("capped at 2048px")),
        "{:?}",
        rep.warnings
    );
}

/// `mat(roughness=, metallic=)` survive a .ftex that leaves rough / metal unset.
#[test]
fn bake_keeps_script_roughness_and_metalness() {
    // constant rough / metal: factors, no ORM image
    let factors = |g: &Glb| {
        let p = &g.json["materials"][0]["pbrMetallicRoughness"];
        assert!(p.get("metallicRoughnessTexture").is_none(), "{p}");
        (
            p["roughnessFactor"].as_f64().unwrap(),
            p["metallicFactor"].as_f64().unwrap(),
        )
    };
    let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3;
    let mut m = textured(bevelled_slab(), tex("size 32 tile\nbase = rgb(0.5)"));
    let f = factors(&bake(&m).0);
    assert!(close(f, (0.5, 0.0)), "ftex defaults: {f:?}");
    m.materials[0].roughness = 0.2;
    m.materials[0].metallic = 1.0;
    let f = factors(&bake(&m).0);
    assert!(close(f, (0.2, 1.0)), "script values: {f:?}");
    // a .ftex that sets them wins
    let mut m = textured(
        bevelled_slab(),
        tex("size 32 tile\nbase = rgb(0.5)\nrough = 0.9\nmetal = 0"),
    );
    m.materials[0].metallic = 1.0;
    let f = factors(&bake(&m).0);
    assert!(close(f, (0.9, 0.0)), "ftex values: {f:?}");
    // a varying roughness: a PNG ORM map, the unset metalness filled from the script, AO = 1
    let mut m = textured(
        bevelled_slab(),
        tex("size 32 tile\nbase = rgb(0.5)\nrough = uv.x"),
    );
    m.materials[0].metallic = 1.0;
    let g = bake(&m).0;
    let p = &g.json["materials"][0]["pbrMetallicRoughness"];
    let t = p["metallicRoughnessTexture"]["index"].as_u64().unwrap() as usize;
    let img = &g.json["images"][g.json["textures"][t]["source"].as_u64().unwrap() as usize];
    assert_eq!(img["mimeType"], "image/png");
    let b = g
        .blob(img["bufferView"].as_u64().unwrap() as usize)
        .unwrap();
    let (_, _, px) = crate::codec::png::decode(b).unwrap();
    assert!(px.iter().all(|c| c[0] == 255 && c[2] == 255));
    assert!(px.iter().any(|c| c[1] < 64) && px.iter().any(|c| c[1] > 192));
}

/// A .ftex reading mesh inputs is laid out over the surface: valid GLB, UVs in the atlas,
/// a colour per facet from its height.
#[test]
fn bake_surface_reads_mesh_inputs() {
    let src =
        "size 128\nbase = mix(#ff0000, #0000ff, fpos.z > 0)*(0.5 + 0.5*fid)\nrough = 0.4 + 0.2*n.z";
    let (g, rep) = bake(&textured(bevelled_slab(), tex(src)));
    assert!(
        rep.lines[0].contains("surface atlas 128px"),
        "{:?}",
        rep.lines
    );
    assert!(uvs(&g)
        .iter()
        .all(|u| (0.0..=1.0).contains(&u[0]) && (0.0..=1.0).contains(&u[1])));
    assert_eq!(g.json["images"].as_array().unwrap().len(), 2);
}

/// `merge`: opaque parts sharing a material become one mesh in world space, each vertex
/// keeping its part; a blended part stays a node; nothing is lost or moved.
#[test]
fn bake_merge_by_material_keeps_geometry_and_parts() {
    use sculta_core::instancing::{GlbSceneOptions, SceneExportNode, Trs};
    use std::sync::Arc;
    let wood = textured(make_box(1.0, 1.0, 1.0, 1), tex(TILE));
    let mut glass = make_box(1.0, 1.0, 1.0, 1);
    glass.materials = vec![Material {
        name: "glass".into(),
        color: [0.8, 0.9, 1.0, 0.2],
        ..Material::default()
    }];
    for f in &mut glass.faces {
        f.mat_id = 0;
    }
    let (a, b, c) = (Arc::new(wood.clone()), Arc::new(wood), Arc::new(glass));
    let nodes = [
        SceneExportNode {
            name: "a",
            group: None,
            mesh: &a,
            trs: Trs::from_translation(Vec3::new(3.0, 0.0, 0.0)),
        },
        SceneExportNode {
            name: "b",
            group: None,
            mesh: &b,
            trs: Trs::from_translation(Vec3::new(-3.0, 0.0, 0.0)),
        },
        SceneExportNode {
            name: "c",
            group: None,
            mesh: &c,
            trs: Trs::from_translation(Vec3::new(0.0, 0.0, 0.0)),
        },
    ];
    let glb = sculta_core::export::write_scene_glb_bytes_with_options(
        &nodes,
        sculta_core::units::Unit::Meter,
        GlbSceneOptions {
            deduplicate: false,
            ..GlbSceneOptions::default()
        },
    )
    .unwrap();
    let run = |merge: bool| {
        let (out, rep) = bake_glb(
            &glb,
            Path::new("."),
            &BakeOpts {
                merge,
                ..BakeOpts::default()
            },
        )
        .unwrap();
        assert!(crate::glb::validate_bytes(&out).is_empty());
        (Glb::from_bytes(&out).unwrap(), rep)
    };
    let (g0, _) = run(false);
    let (g, rep) = run(true);
    assert!(
        rep.lines.iter().any(|l| l.contains("3 -> 2 draw calls")),
        "{:?}",
        rep.lines
    );
    let arr = |v: &serde_json::Value, k: &str| v[k].as_array().cloned().unwrap_or_default();
    let names: Vec<String> = arr(&g.json, "nodes")
        .iter()
        .filter_map(|n| n["name"].as_str().map(String::from))
        .collect();
    assert_eq!(names, ["c", "merged_wood"]);
    let n = &g.json["nodes"][1];
    assert_eq!(n["extras"]["sculta_parts"][0]["name"], "a");
    let at = &g.json["meshes"][n["mesh"].as_u64().unwrap() as usize]["primitives"][0]["attributes"];
    let (pos, _) = g
        .accessor_f32(at["POSITION"].as_u64().unwrap() as usize)
        .unwrap();
    let (part, _) = g
        .accessor_f32(at["_SCULTA_PART"].as_u64().unwrap() as usize)
        .unwrap();
    assert_eq!(pos.len() / 3, part.len());
    // world space: part 0 around x = +3, part 1 around x = -3
    for (p, k) in pos.chunks_exact(3).zip(&part) {
        assert!(
            (p[0] - if *k == 0.0 { 3.0 } else { -3.0 }).abs() <= 0.5 + 1e-5,
            "{p:?} {k}"
        );
    }
    // same vertices as the two separate meshes
    let count = |g: &Glb| -> usize {
        arr(&g.json, "meshes")
            .iter()
            .flat_map(|m| arr(m, "primitives"))
            .map(|p| {
                g.json["accessors"][p["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
                    .as_u64()
                    .unwrap() as usize
            })
            .sum()
    };
    assert_eq!(count(&g), count(&g0));
}

/// `filter nearest`, `lossless`, `unlit` headers: crisp sampler, PNG base colour,
/// KHR_materials_unlit (used, not required); vertex colours dropped with a warning.
#[test]
fn bake_look_headers_and_vertex_colours() {
    let src =
        "size 32 tile\nfilter nearest\nlossless\nunlit\nbase = mix(#ff0000, #0000ff, uv.x > 0.5)";
    let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
    let m = &g.json["materials"][0];
    assert!(m["extensions"].get("KHR_materials_unlit").is_some());
    assert!(g.json.get("extensionsRequired").is_none());
    let t = &g.json["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        .as_u64()
        .unwrap() as usize];
    let smp = &g.json["samplers"][t["sampler"].as_u64().unwrap() as usize];
    assert_eq!(smp["magFilter"], 9728);
    assert_eq!(
        g.json["images"][t["source"].as_u64().unwrap() as usize]["mimeType"],
        "image/png"
    );
    // the preview shows the unlit colour as is
    let view = crate::preview::parse_cam("0,0.6,0.01:0,0,0:30").unwrap();
    let img = crate::preview::Scene::from_bytes(&g.to_bytes().unwrap())
        .unwrap()
        .render(32, 32, view);
    assert!(!img.is_empty());
    assert!(crate::build("size 16\nfilter blurry\nbase = rgb(1)", 1).is_err());

    // COLOR_0 on the input: a warning
    let glb =
        sculta_core::export::write_glb_bytes(&textured(bevelled_slab(), tex(TILE)), true).unwrap();
    let mut g = Glb::from_bytes(&glb).unwrap();
    let n = g.json["meshes"][0]["primitives"][0]["attributes"]["NORMAL"].clone();
    g.json["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = n;
    let (_, rep) = bake_glb(&g.to_bytes().unwrap(), Path::new("."), &BakeOpts::default()).unwrap();
    assert!(
        rep.warnings.iter().any(|w| w.contains("COLOR_0")),
        "{:?}",
        rep.warnings
    );
}

#[test]
fn bake_same_material_with_other_params_shares_one_atlas() {
    // two mat("touche") with the same .ftex: one sets teinte (box at x=0, no id), the other
    // lists it per instance (ids 1, 2 at x=1, 2) -> one material, one atlas, 3 cells
    let src = "size 64\nparam teinte = #ffffff\nbase = teinte";
    let one = TexRef {
        set: vec![("teinte".into(), TexVal::Str("#ff0000".into()))],
        ..tex(src)
    };
    let two = TexRef {
        per: vec![(
            "teinte".into(),
            vec![TexVal::Str("#00ff00".into()), TexVal::Str("#0000ff".into())],
        )],
        ..tex(src)
    };
    let mut m = three_boxes(false);
    m.materials = [one, two]
        .into_iter()
        .map(|t| Material {
            name: "touche".into(),
            tex: Some(Box::new(t)),
            ..Material::default()
        })
        .collect();
    let per_box = m.faces.len() / 3;
    for (i, f) in m.faces.iter_mut().enumerate() {
        let k = (i / per_box) as u32;
        f.mat_id = u16::from(k > 0);
        f.inst = k;
    }
    let (g, rep) = bake(&m);
    assert_clean(&g, 1);
    assert_eq!(g.json["materials"].as_array().unwrap().len(), 1);
    assert!(
        rep.lines[0].contains("3 instances, 3 variants"),
        "{}",
        rep.lines[0]
    );
    assert!(rep.lines[0].contains("2 materials 'touche' share one atlas"));
    let near = |x: f32| move |p: &[f32], _: &[f32]| (p[0] - x).abs() < 0.2;
    let (a, b, c) = (
        tint_prim(&g, 0, near(0.0)),
        tint_prim(&g, 1, near(1.0)),
        tint_prim(&g, 1, near(2.0)),
    );
    assert!(a[0] > 0.8 && a[1] < 0.2, "x=0 red: {a:?}");
    assert!(b[1] > 0.8 && b[0] < 0.2, "x=1 green: {b:?}");
    assert!(c[2] > 0.8 && c[0] < 0.2, "x=2 blue: {c:?}");
}

/// Positions of primitive `prim` of the first mesh.
fn prim_positions(g: &Glb, prim: usize) -> Vec<[f32; 3]> {
    let at = &g.json["meshes"][0]["primitives"][prim]["attributes"];
    let (p, _) = g
        .accessor_f32(at["POSITION"].as_u64().unwrap() as usize)
        .unwrap();
    p.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

#[test]
fn shells_close_over_sharp_edges_and_lean_with_comb() {
    let fur = |comb: &str| {
        let src = format!("size 64 tile\nshells 4 0.02\nbase = rgb(0.5)\nalpha = 1\n{comb}");
        bake(&textured(make_box(0.2, 0.2, 0.2, 1), tex(&src))).0
    };
    let g = fur("");
    let mats = g.json["materials"].as_array().unwrap();
    assert_eq!(mats.len(), 5, "skin + 4 layers");
    assert!(mats[0].get("alphaMode").is_none(), "the skin stays opaque");
    let cut: Vec<f64> = mats[1..]
        .iter()
        .map(|m| {
            assert_eq!(m["alphaMode"], "MASK");
            m["alphaCutoff"].as_f64().unwrap()
        })
        .collect();
    assert!(cut.windows(2).all(|w| w[0] < w[1]), "{cut:?}");
    let img = &mats[0]["pbrMetallicRoughness"]["baseColorTexture"]["index"];
    assert!(mats[1..]
        .iter()
        .all(|m| &m["pbrMetallicRoughness"]["baseColorTexture"]["index"] == img));
    // the layers shade with the skin's own normals: averaged ones point apart in a concave
    // crease and light the layer from behind (Preview, verifier: wound against its normals)
    let prims = g.json["meshes"][0]["primitives"].as_array().unwrap();
    let skin_n = &prims[0]["attributes"]["NORMAL"];
    assert!(prims[1..]
        .iter()
        .all(|p| &p["attributes"]["NORMAL"] == skin_n));
    // top layer: the copies of a corner (one per face) stay together, 2 cm out diagonally
    let top = prim_positions(&g, 4);
    let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-5);
    let skin = prim_positions(&g, 0);
    for (i, p) in skin.iter().enumerate() {
        for (j, q) in skin.iter().enumerate() {
            if near(*p, *q) {
                assert!(
                    near(top[i], top[j]),
                    "split corner {:?} / {:?}",
                    top[i],
                    top[j]
                );
            }
        }
    }
    let out = (0..3)
        .map(|k| (top[0][k] - skin[0][k]).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!((out - 0.02).abs() < 2e-3, "{out}");
    // comb along u leans the tips sideways, within the faces' planes
    let combed = prim_positions(&fur("comb = vec(1, 0)"), 4);
    let shift: f32 = combed
        .iter()
        .zip(&top)
        .map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt())
        .sum::<f32>()
        / top.len() as f32;
    assert!(shift > 0.005, "{shift}");
    let e = crate::build("size 64 tile\nbase = rgb(0.5)\ncomb = 1", 1)
        .err()
        .unwrap();
    assert!(e.to_string().contains("vec2"), "{e}");
}

#[test]
fn bake_cache_gives_the_same_bytes_and_report() {
    let dir = std::env::temp_dir().join(format!("sculta-tex-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let m = textured(
        make_box(1.0, 1.0, 0.5, 1),
        TexRef {
            tile: 0.25,
            ..tex(LABEL)
        },
    );
    let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
    let run = |cache: Option<&Path>| {
        let (out, rep) = bake_glb(
            &glb,
            Path::new("."),
            &BakeOpts {
                cache: cache.map(Path::to_path_buf),
                ..BakeOpts::default()
            },
        )
        .unwrap();
        // the summary minus its timing ("0.11 s")
        let sum = rep.summary();
        let w: Vec<&str> = sum.split(' ').collect();
        let sum: Vec<&str> = (0..w.len())
            .filter(|&i| !(w[i].parse::<f32>().is_ok() && w.get(i + 1) == Some(&"s")))
            .map(|i| w[i])
            .collect();
        (out, sum.join(" "), rep.warnings)
    };
    let fresh = run(None);
    let cold = run(Some(&dir));
    let cells = || std::fs::read_dir(&dir).unwrap().count();
    let stored = cells();
    assert!(stored >= 1, "the cold bake stores its cells");
    let warm = run(Some(&dir));
    assert_eq!(
        cells(),
        stored,
        "the warm bake reads, it does not store again"
    );
    assert!(
        fresh.0 == cold.0 && cold.0 == warm.0,
        "cached bytes differ from a fresh bake"
    );
    assert_eq!((&fresh.1, &fresh.2), (&warm.1, &warm.2));
    // a damaged cell is rendered again, never trusted
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        std::fs::write(e.path(), b"junk").unwrap();
    }
    assert!(run(Some(&dir)).0 == fresh.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bake_origin_starts_every_face_at_one_point() {
    // a unit cube centred on 0, tile 0.4 m from (0.15, 0.15, 0.15): every face plane lies 0.35 or
    // 0.65 m from it, so each UV falls on 1/8 + k/4 of a tile, whatever the face's own frame
    let (g, _) = bake(&textured(
        make_box(1.0, 1.0, 1.0, 1),
        TexRef {
            tile: 0.4,
            origin: Some([0.15, 0.15, 0.15]),
            ..tex(TILE)
        },
    ));
    for p in uvs(&g) {
        for c in p {
            let f = ((c - c.floor()) * 8.0).round() as i32 % 8;
            assert!(f % 2 == 1, "uv {c} off the grid of the origin");
        }
    }
}

#[test]
fn coat_bumpy_puts_the_relief_under_the_varnish() {
    // the coat follows the normal map: same texture as normalTexture
    let src =
        "size 32 tile\ncoat bumpy\nbase = rgb(0.5)\nheight = uv.x\ncoat = 1\ncoat_rough = 0.1";
    let (g, w) = bake(&textured(bevelled_slab(), tex(src)));
    let m = &g.json["materials"][0];
    let cc = &m["extensions"]["KHR_materials_clearcoat"];
    assert_eq!(cc["clearcoatNormalTexture"], m["normalTexture"], "{w:?}");
    // without it the coat lies smooth
    let (g, _) = bake(&textured(
        bevelled_slab(),
        tex(&src.replace("coat bumpy\n", "")),
    ));
    let cc = &g.json["materials"][0]["extensions"]["KHR_materials_clearcoat"];
    assert!(cc.get("clearcoatNormalTexture").is_none());
    // no relief: warned, nothing written
    let (g, w) = bake(&textured(
        bevelled_slab(),
        tex(&src.replace("height = uv.x\n", "")),
    ));
    assert!(
        w.warnings.iter().any(|s| s.contains("`coat bumpy`")),
        "{w:?}"
    );
    assert!(
        g.json["materials"][0]["extensions"]["KHR_materials_clearcoat"]
            .get("clearcoatNormalTexture")
            .is_none()
    );
}

#[test]
fn detail_blends_into_a_tile_with_its_own_relief() {
    // planks with joints (height) and a fine grain (detail): one normal map holds both
    let planks = "size 64 tile\nb = bricks(pos*vec(1,4), w=1, h=1, mortar=0.05)\nbase = rgb(0.6,0.4,0.2)\nheight = b.mask";
    let detail = "size 32 tile\nbase = rgb(0.5)\nheight = fbm(pos*vec(2,30))";
    let m = textured(
        make_box(2.0, 1.0, 0.5, 1),
        TexRef {
            tile: 0.5,
            detail: detail.into(),
            detail_tile: 0.1,
            ..tex(planks)
        },
    );
    let (g, rep) = bake(&m);
    assert_clean(&g, 2);
    assert!(rep.warnings.is_empty(), "{:?}", rep.warnings);
    let nt = &g.json["materials"][0]["normalTexture"];
    // no transform: the blended map covers the tile, 5 details across at 32 px each
    assert!(nt.get("extensions").is_none(), "{nt}");
    let t = &g.json["textures"][nt["index"].as_u64().unwrap() as usize];
    let img = &g.json["images"][t["source"].as_u64().unwrap() as usize];
    let b = g
        .blob(img["bufferView"].as_u64().unwrap() as usize)
        .unwrap();
    let (w, _, px) = crate::codec::png::decode(b).unwrap();
    assert!(w >= 160, "{w}");
    // the joints (tile relief) and the grain (detail) both bend the normals
    let flat = px
        .iter()
        .filter(|p| p[0].abs_diff(128) < 3 && p[1].abs_diff(128) < 3)
        .count();
    assert!(flat < px.len() / 2, "{flat}/{}", px.len());
}

#[test]
fn a_tile_that_reads_face_says_it_stretches() {
    let src = "size 32 tile\nbase = mix(rgb(0.5), rgb(0.2), face)";
    let (_, rep) = bake(&textured(bevelled_slab(), tex(src)));
    assert!(
        rep.warnings.iter().any(|w| w.contains("reads `face`")),
        "{:?}",
        rep.warnings
    );
}

/// `thickness`, `attenuation_color`, `attenuation_distance` export as KHR_materials_volume
/// (tinted glass, water); without transmission they warn.
#[test]
fn volume_outputs_export_khr_materials_volume() {
    let src = "size 32 tile\nbase = rgb(0.9)\ntransmission = 1\nthickness = 0.02\nattenuation_color = rgb(0.2, 0.6, 0.3)\nattenuation_distance = 0.05";
    let (g, r) = bake(&textured(bevelled_slab(), tex(src)));
    let v = &g.json["materials"][0]["extensions"]["KHR_materials_volume"];
    assert!(
        (v["thicknessFactor"].as_f64().unwrap() - 0.02).abs() < 1e-6,
        "{v}"
    );
    assert!((v["attenuationDistance"].as_f64().unwrap() - 0.05).abs() < 1e-6);
    let c = v["attenuationColor"].as_array().unwrap();
    assert!(c[1].as_f64().unwrap() > c[0].as_f64().unwrap(), "{v}");
    assert!(!format!("{r:?}").contains("need `transmission`"));
    // a varying thickness: a map in G, the factor scales it
    let src = "size 32 tile\nbase = rgb(0.9)\ntransmission = 1\nthickness = 0.05*uv.x";
    let (g, _) = bake(&textured(bevelled_slab(), tex(src)));
    let v = &g.json["materials"][0]["extensions"]["KHR_materials_volume"];
    assert!(v["thicknessTexture"]["index"].is_u64(), "{v}");
    // alone, volume has no effect: say so
    let (_, r) = bake(&textured(
        bevelled_slab(),
        tex("size 32 tile\nbase = rgb(0.9)\nthickness = 0.01"),
    ));
    assert!(format!("{r:?}").contains("need `transmission`"), "{r:?}");
}

/// Fur over a concave crease (an L section, hair longer than the arms are wide): no layer
/// keeps a triangle wound against the normals it shades with (Preview drops those faces).
#[test]
fn shells_keep_no_triangle_turned_over() {
    let l = sculta_core::primitives::make_extrude_2d(
        &[
            (0.0, 0.0),
            (0.03, 0.0),
            (0.03, 0.008),
            (0.008, 0.008),
            (0.008, 0.03),
            (0.0, 0.03),
        ],
        0.0,
        0.05,
        1,
    )
    .unwrap();
    let src = "size 64 tile\nshells 8 0.02 0.3\nbase = rgb(0.5)\nalpha = 1\ncomb = vec(0.5, 0.2)";
    let g = bake(&textured(l, tex(src))).0;
    let prims = g.json["meshes"][0]["primitives"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(prims.len(), 9, "skin + 8 layers");
    let skin_tris = g
        .indices(prims[0]["indices"].as_u64().unwrap() as usize)
        .unwrap()
        .len()
        / 3;
    for p in &prims[1..] {
        let at = &p["attributes"];
        let get = |k: &str| {
            let (a, _) = g.accessor_f32(at[k].as_u64().unwrap() as usize).unwrap();
            a.chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect::<Vec<_>>()
        };
        let (pos, nrm) = (get("POSITION"), get("NORMAL"));
        let idx = g.indices(p["indices"].as_u64().unwrap() as usize).unwrap();
        assert!(idx.len() / 3 * 2 > skin_tris, "most of the layer stays");
        for t in idx.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
            let g = crate::util::cross(
                crate::util::sub(pos[b], pos[a]),
                crate::util::sub(pos[c], pos[a]),
            );
            let n = [0, 1, 2].map(|k| nrm[a][k] + nrm[b][k] + nrm[c][k]);
            assert!(crate::util::dot(g, n) > 0.0, "triangle {t:?} turned over");
        }
    }
}

/// A heavy material names its heaviest image and a size that fits the budget.
#[test]
fn heavy_textures_name_the_image_and_a_size_that_fits() {
    let noisy = "size 2048 tile\nbase = rgb(noise(pos*700), noise(pos*650 + 3), noise(pos*600 + 7))\nrough = noise(pos*500)\nheight = noise(pos*800)";
    let rep = bake_auto(&textured(make_box(0.5, 0.5, 0.5, 1), tex(noisy)));
    let w = rep
        .warnings
        .iter()
        .find(|w| w.contains("KB (> 2048 KB)"))
        .unwrap_or_else(|| panic!("no weight warning: {:?}", rep.warnings));
    assert!(w.contains("at 2048px") && w.contains(" KB, "), "{w}");
    // the suggested size is smaller and a power of two
    let fit: u32 = w
        .split("`size ")
        .nth(1)
        .and_then(|t| t.split('`').next())
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| panic!("{w}"));
    assert!(fit < 2048 && fit.is_power_of_two(), "{w}");
}

/// Width and height of a PNG or JPEG.
fn image_size(b: &[u8]) -> (u32, u32) {
    if let Some((w, h, _)) = crate::codec::png::header(b) {
        return (w, h);
    }
    let (w, h, _) = crate::codec::jpeg::decode(b).unwrap();
    (w as u32, h as u32)
}

/// Same scene, same seed: byte-identical GLB, though the images are compressed in parallel
/// slices (the 3 MB of a 1024 px normal map span twelve).
#[test]
fn a_bake_is_byte_for_byte_repeatable() {
    let m = textured(
        bevelled_slab(),
        tex("size 1024 tile\nbase = mix(rgb(0.2), rgb(0.8), fbm(pos*8))\nheight = noise(pos*40)"),
    );
    let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
    let opts = BakeOpts {
        auto_size: false,
        cache: None,
        ..BakeOpts::default()
    };
    let (a, _) = bake_glb(&glb, Path::new("."), &opts).unwrap();
    let (b, _) = bake_glb(&glb, Path::new("."), &opts).unwrap();
    assert!(a.len() > 100_000, "{} bytes: the maps are missing", a.len());
    assert!(a == b, "two bakes of one scene differ");
}

/// `depth`: the relief is real (metres), so the same `depth` on a tile twice as long gives
/// half the `bump`, and it matches the `bump` it stands for.
#[test]
fn depth_sets_the_relief_from_the_tile_length() {
    fn normal(src: &str, tile: f32) -> Vec<u8> {
        let (g, _) = bake(&textured(
            make_box(1.0, 1.0, 0.1, 1),
            TexRef {
                tile,
                ..tex(src)
            },
        ));
        let t = g.json["materials"][0]["normalTexture"]["index"].as_u64().unwrap() as usize;
        let i = &g.json["images"][g.json["textures"][t]["source"].as_u64().unwrap() as usize];
        g.blob(i["bufferView"].as_u64().unwrap() as usize).unwrap().to_vec()
    }
    let src = |h: &str| format!("size 64 tile\n{h}\nbase = rgb(0.5)\nheight = fbm(pos*4)");
    // 0.3 mm over 0.5 m: bump = 0.0003 / (0.03 * 0.5) = 0.02
    let d = normal(&src("depth 0.3 mm"), 0.5);
    assert_eq!(d, normal(&src("bump 0.02"), 0.5));
    assert_eq!(normal(&src("depth 0.03 cm"), 1.0), normal(&src("bump 0.01"), 1.0));
    assert_ne!(d, normal(&src("bump 1"), 0.5));
    assert!(crate::build(&src("depth 0.3 in"), 1).is_err());
}
