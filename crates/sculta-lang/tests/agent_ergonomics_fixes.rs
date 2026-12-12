//! Regressions for agent-ergonomics fixes: nested comprehensions, `%`/`//`/`**`
//! operators, floor/ceil/round/min/max/clamp, line-start `//` comments,
//! clearance CONTACT vs INTERSECTING, and `load(union=true)`.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn eval(src: &str) -> sculta_core::Observation {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("script failed: {e}\n{src}"))
}

#[test]
fn nested_comprehension_grid() {
    let obs = eval(
        "part = box(22,22,1,z0=0) | cut(cyl(0.6,2), at=[(x*2-9,y*2-9,0.5) for x in range(4) for y in range(4)])",
    );
    assert!(obs.ok, "{}", obs.text);
    let inv = &obs.parts["part"];
    assert_eq!(inv.genus, 16, "16 holes: {}", obs.text);
}

#[test]
fn nested_comprehension_dependent_range() {
    // Inner range depends on the outer variable: 0+1+2+3 = 6 boxes plus the base.
    let obs = eval(
        "pts = [(x, y, 0) for x in range(4) for y in range(x)]\n\
         part = box(0.5,0.5,0.5) | add(box(0.5,0.5,0.5), at=pts)",
    );
    assert!(obs.ok, "{}", obs.text);
    assert!((obs.parts["part"].volume - 7.0 * 0.125).abs() < 1e-9, "{}", obs.text);
}

#[test]
fn modulo_floor_div_power_and_math_fns() {
    // a = 512, b = -4 (unary minus binds looser than **), c = 26, d = 2 (euclidean %)
    let obs = eval(
        "a = 2**3**2\n\
         b = -2**2\n\
         c = floor(1.7) + ceil(1.2) + round(2.5) + min(3,7) + max(3,7) + clamp(99,0,10)\n\
         d = -7 % 3\n\
         e = 7 // 2\n\
         part = box(a/64, e, d) | move(b, c, 0)",
    );
    assert!(obs.ok, "{}", obs.text);
    let inv = &obs.parts["part"];
    assert!((inv.size[0] - 8.0).abs() < 1e-9, "{}", obs.text);
    assert!((inv.size[1] - 3.0).abs() < 1e-9, "{}", obs.text);
    assert!((inv.size[2] - 2.0).abs() < 1e-9, "{}", obs.text);
    assert!((inv.bbox_min[0] - -8.0).abs() < 1e-9, "{}", obs.text);
    assert!((inv.bbox_min[1] - 24.5).abs() < 1e-9, "{}", obs.text);
}

#[test]
fn line_start_slash_comments_and_unicode() {
    let obs = eval("// lighthouse — test\n# hash — comment\npart = box(7 // 2, 1, 1)");
    assert!(obs.ok, "{}", obs.text);
    assert!((obs.parts["part"].size[0] - 3.0).abs() < 1e-9, "{}", obs.text);
}

#[test]
fn clearance_contact_vs_intersecting() {
    let obs = eval("a = box(1,1,1,z0=0)\nb = box(1,1,1,z0=1)\nclearance(a, b)");
    assert!(obs.text.contains("CONTACT"), "{}", obs.text);
    assert!(!obs.text.contains("INTERSECTING"), "{}", obs.text);

    let obs = eval("a = box(1,1,1,z0=0)\nb = box(1,1,1,z0=0.5)\nclearance(a, b)");
    assert!(obs.text.contains("INTERSECTING"), "{}", obs.text);

    // Enclosure + flush lid: the canonical mating-parts case.
    let obs = eval(
        "body = box(60,40,25,z0=0) | bevel(vertical,4,segs=3) | shell(2,open_top=true)\n\
         lid = box(60,40,4,z0=25) | bevel(vertical,4,segs=3)\n\
         clearance(body, lid)",
    );
    assert!(obs.text.contains("CONTACT"), "{}", obs.text);
}

#[test]
fn load_union_true_unions_overlapping_shells() {
    // Build a two-shell overlapping OBJ in a temp file, load it back.
    let dir = std::env::temp_dir().join("sculta_union_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("overlap.obj");
    let mut mesh = sculta_core::primitives::make_box(2.0, 2.0, 2.0, 0);
    let mut other = sculta_core::primitives::make_box(2.0, 2.0, 2.0, 0);
    other.translate(sculta_core::math::Vec3::new(1.0, 0.0, 0.0));
    mesh.append_mesh(&other);
    let obj = sculta_core::export::write_obj_bytes(&mesh).expect("obj export");
    std::fs::write(&path, obj).unwrap();
    let p = path.to_string_lossy().replace('\\', "/");

    // Without union: strict rejects overlapping shells in one part.
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    let err = eval_script(&mut s2, Dialect::Pipe, &format!("part = load(\"{p}\")"))
        .expect_err("overlapping shells must be rejected under strict");
    assert!(err.contains("overlap"), "{err}");

    // With union=true: one watertight solid, volume = 8 + 8 - 4 = 12.
    let obs = eval(&format!("part = load(\"{p}\", union=true)"));
    assert!(obs.ok, "{}", obs.text);
    assert!((obs.parts["part"].volume - 12.0).abs() < 1e-6, "{}", obs.text);
    assert_eq!(obs.parts["part"].components, 1, "{}", obs.text);
}

#[test]
fn spindle_torus_rejected_by_name() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let err = eval_script(&mut s, Dialect::Pipe, "part = torus(0.9, 0.985) | mirror(x)")
        .expect_err("spindle torus must be rejected before downstream booleans");
    assert!(err.contains("minor radius"), "{err}");
    // Horn torus (r == R) is rejected too (upstream validate_torus_radii).
    let mut s = Scene::new();
    let err = eval_script(&mut s, Dialect::Pipe, "part = torus(1, 1)")
        .expect_err("horn torus must be rejected");
    assert!(err.contains("minor radius"), "{err}");
}

#[test]
fn text3d_ascii_punctuation() {
    let obs = eval("part = text3d(\"HELLO, WORLD! 100% (OK?)\", height=7, depth=1)");
    assert!(obs.ok, "{}", obs.text);
    let mut s = Scene::new();
    let err = eval_script(&mut s, Dialect::Pipe, "part = text3d(\"café\", height=7, depth=1)")
        .expect_err("non-ASCII still rejected by name");
    assert!(err.contains("unsupported character"), "{err}");
}

#[test]
fn units_switch_after_build_warns() {
    let obs = eval("units(\"mm\")\na = box(10,10,10)\nunits(\"m\")\nb = box(1,1,1)");
    assert!(
        obs.text.contains("NOT rescaled") || obs.warnings.iter().any(|w| w.contains("NOT rescaled")),
        "{}",
        obs.text
    );
    // Setting units before building stays silent.
    let obs = eval("units(\"mm\")\na = box(10,10,10)");
    assert!(!obs.text.contains("NOT rescaled"), "{}", obs.text);
}

#[test]
fn lint_seating_overlap_is_info_not_warn() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(
        &mut s,
        Dialect::Pipe,
        "base = box(4,4,1,z0=0)\npost = cyl(0.5,2,z0=0.5)\nsign = text3d(\"HI\",height=1,depth=0.2) | move(0,0,3)",
    )
    .unwrap();
    let rep = s.lint(sculta_core::invariants::LintOptions::default());
    assert!(
        rep.findings.iter().all(|f| f.severity == sculta_core::invariants::LintSeverity::Info),
        "seating overlap + text shells are Info-only: {:?}",
        rep.findings
    );
    assert!(
        rep.findings.iter().any(|f| f.code == "PART_INTERSECTION"
            && f.severity == sculta_core::invariants::LintSeverity::Info),
        "{:?}",
        rep.findings
    );
}
