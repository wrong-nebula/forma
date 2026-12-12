//! #242: with strict mode off, an empty boolean result was reported only as ERR and an invalid
//! part. It now gets the same explanation strict mode gives, and so does an open or
//! non-manifold part.

use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

#[test]
fn issue_242_empty_result_is_explained() {
    let mut s = Scene::new();
    s.strict_manifold = false;
    eval_script(&mut s, Dialect::Pipe, "x = box(1, 1, 1) | intersect(box(1, 1, 1), at=(5, 0, 0))").unwrap();
    let obs = s.observe(0.0, None);
    let w = obs.warnings.join(" | ");
    assert!(w.contains("part 'x' is empty") && w.contains("do not overlap"), "{w}");
    assert!(!w.contains("invalid solid"), "{w}");
}

#[test]
fn open_part_warning_gives_the_bad_edges_strict_mode_names() {
    let dir = std::env::temp_dir().join(format!("sculta_open_part_warning_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let obj = dir.join("open_box.obj");
    let faces = "f 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n";
    let verts = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n";
    std::fs::write(&obj, format!("{verts}{faces}")).expect("write obj");
    let script = format!("cup = load({:?})", obj.to_str().expect("utf-8 temp path"));

    let mut strict = Scene::new();
    strict.strict_manifold = true;
    let err = eval_script(&mut strict, Dialect::Pipe, &script).unwrap_err();
    let diagnosis = err.split("); ").nth(1).and_then(|d| d.strip_suffix(" (auto-rolled back)"));
    let diagnosis = diagnosis.unwrap_or_else(|| panic!("no edge diagnosis in the strict error: {err}"));

    let mut relaxed = Scene::new();
    relaxed.strict_manifold = false;
    eval_script(&mut relaxed, Dialect::Pipe, &script).unwrap();
    let w = relaxed.observe(0.0, None).warnings.join(" | ");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(w.contains("part 'cup' invalid solid") && w.contains("B=4"), "{w}");
    assert!(w.contains(diagnosis), "strict mode says {diagnosis:?}, the warning says {w}");
}
