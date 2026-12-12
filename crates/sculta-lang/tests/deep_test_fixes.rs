//! Regressions from the 2026-12-08 deep-test round: silent no-op arguments
//! now error, len()/sum() helpers, UTF-8 BOM stripping.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn eval(src: &str) -> sculta_core::Observation {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("script failed: {e}\n{src}"))
}

#[test]
fn silent_noop_arguments_now_error() {
    for (src, needle) in [
        ("a = box(1,1,1) | bevel(all, -0.1)", "bevel: width must be finite and > 0"),
        ("a = box(1,1,1) | bevel(all, 0)", "bevel: width must be finite and > 0"),
        ("a = box(1,1,1) | remesh(-1)", "remesh: voxel_size must be >= 0"),
        ("a = sphere(1) | decimate(2)", "decimate: ratio must be finite and in (0, 1]"),
        ("a = sphere(1, segs=8, segs=64)", "duplicate keyword argument 'segs'"),
        ("a = box(1e-12,1,1)", "box requires dimensions > 1e-9"),
    ] {
        let mut s = Scene::new();
        let err = eval_script(&mut s, Dialect::Pipe, src).unwrap_err();
        assert!(err.contains(needle), "{src}: {err}");
    }
}

#[test]
fn len_sum_and_bom() {
    let obs = eval("a = box(len([1,2,3]), sum([1,2,3]), len('abcd'))");
    assert!(obs.ok, "{}", obs.text);
    let obs = eval("\u{feff}a = box(1,1,1)");
    assert!(obs.ok, "{}", obs.text);
}

#[test]
fn remesh_rejects_non_finite_voxel_size() {
    // NaN/inf previously slipped past `is_finite() && < 0` and meant auto.
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1)").unwrap();
    let mesh = s.merged_scene_mesh().expect("scene mesh");
    for vs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let err = sculta_core::remesh::remesh_voxel(&mesh, vs, 1).unwrap_err();
        assert!(err.contains("remesh: voxel_size must be >= 0"), "{vs}: {err}");
    }
    // 0 still selects the auto size.
    assert!(sculta_core::remesh::remesh_voxel(&mesh, 0.0, 1).is_ok());
}
