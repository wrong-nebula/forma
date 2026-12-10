//! `mat("name")` alone reuses the material defined earlier under that name; an undefined name
//! or a conflicting redefinition warns.

use sculta_core::{Material, Scene};
use sculta_lang::{eval_script, Dialect};

fn run(scene: &mut Scene, src: &str) -> Vec<String> {
    let obs = eval_script(scene, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{src}\n=> {e}"));
    assert!(obs.ok, "{}", obs.text);
    obs.warnings
}

fn mat_of(s: &Scene, part: &str) -> Material {
    let m = s.get_part(part).expect("part");
    assert_eq!(m.materials.len(), 1, "{part}: {:?}", m.materials);
    m.materials[0].clone()
}

#[test]
fn name_only_reuses_earlier_definition() {
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"chrome\", color=(0.9, 0.9, 0.95), metallic=0.7, roughness=0.2, emissive=(0.1, 0, 0))\n\
         b = sphere(1) | move(5, 0, 0) | mat(\"chrome\")\n\
         c = cyl(1, 2) | move(10, 0, 0) | material(name=\"chrome\")",
    );
    assert!(w.iter().all(|w| !w.contains("chrome")), "{w:?}");
    let a = mat_of(&s, "a");
    assert_eq!(a.metallic, 0.7);
    assert_eq!(mat_of(&s, "b"), a);
    assert_eq!(mat_of(&s, "c"), a);
}

#[test]
fn name_only_reuses_tex_definition() {
    let mut s = Scene::new();
    run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"wood\", color=(0.5, 0.3, 0.1), tex=\"oak.ftex\", seed=3, grain=2)\n\
         b = box(1, 1, 1) | move(3, 0, 0) | mat(\"wood\")",
    );
    let b = mat_of(&s, "b");
    assert_eq!(b, mat_of(&s, "a"));
    assert_eq!(b.tex.as_ref().map(|t| t.src.as_str()), Some("oak.ftex"));
}

#[test]
fn name_only_reuses_across_evals_of_one_scene() {
    let mut s = Scene::new();
    run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"red\", color=(1, 0, 0), roughness=0.9)",
    );
    let w = run(&mut s, "b = sphere(1) | move(4, 0, 0) | mat(\"red\")");
    assert!(w.is_empty(), "{w:?}");
    assert_eq!(mat_of(&s, "b"), mat_of(&s, "a"));
}

#[test]
fn name_only_undefined_warns_and_keeps_default() {
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"ghost\")\nb = box(1, 1, 1) | move(3, 0, 0) | mat(\"ghost\")",
    );
    let hits: Vec<_> = w
        .iter()
        .filter(|w| w.contains("mat 'ghost' has no definition; using default"))
        .collect();
    assert_eq!(hits.len(), 1, "warns once: {w:?}");
    let a = mat_of(&s, "a");
    assert_eq!(a.name, "ghost");
    assert_eq!(a.color, [0.78, 0.80, 0.84, 1.0]);
    assert_eq!((a.metallic, a.roughness), (0.0, 0.5));
}

#[test]
fn redefinition_with_other_params_warns_and_latest_wins() {
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"paint\", color=(1, 0, 0))\n\
         b = box(1, 1, 1) | move(3, 0, 0) | mat(\"paint\", color=(0, 0, 1))\n\
         c = box(1, 1, 1) | move(6, 0, 0) | mat(\"paint\")",
    );
    assert!(
        w.iter()
            .any(|w| w.contains("mat 'paint' redefined with different parameters")),
        "{w:?}"
    );
    assert_eq!(mat_of(&s, "a").color, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(mat_of(&s, "c"), mat_of(&s, "b"));
}

#[test]
fn identical_redefinition_and_unnamed_mats_do_not_warn() {
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"paint\", color=(1, 0, 0))\n\
         b = box(1, 1, 1) | move(3, 0, 0) | mat(\"paint\", color=(1, 0, 0))\n\
         c = box(1, 1, 1) | move(6, 0, 0) | mat(color=(0, 1, 0))\n\
         d = box(1, 1, 1) | move(9, 0, 0) | mat(color=(0, 0, 1))",
    );
    assert!(w.iter().all(|w| !w.contains("mat '")), "{w:?}");
}

#[test]
fn standalone_mat_declares_without_a_part() {
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "mat(\"oak\", color=(0.5, 0.3, 0.1), roughness=0.6, tex=\"oak.ftex\", tile=0.6, along=\"long\")\n\
         walnut = mat(\"walnut\", color=(0.3, 0.2, 0.1))\n\
         a = box(1, 1, 1) | mat(\"oak\")\n\
         b = box(1, 1, 1) | move(3, 0, 0) | mat(walnut)",
    );
    assert!(w.iter().all(|w| !w.contains("no definition")), "{w:?}");
    // declarations add no part
    assert!(s.get_part("walnut").is_err());
    let a = mat_of(&s, "a");
    assert_eq!(a.name, "oak");
    assert_eq!(a.roughness, 0.6);
    let t = a.tex.expect("tex kept");
    assert_eq!((t.src.as_str(), t.along.as_str()), ("oak.ftex", "long"));
    assert_eq!(mat_of(&s, "b").name, "walnut");
}

#[test]
fn along_is_checked() {
    let mut s = Scene::new();
    let e = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1, 1, 1) | mat(\"o\", tex=\"o.ftex\", along=\"w\")",
    );
    let msg = match e {
        Ok(o) => o.text,
        Err(e) => e,
    };
    assert!(msg.contains("along=") && msg.contains("long"), "{msg}");
}

#[test]
fn same_texture_with_other_params_does_not_warn() {
    // keycaps: one mat name, one .ftex, a label per group -> one shared atlas at bake time
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"key\", tex=\"key.ftex\", label=\"Esc\")\n\
         b = box(1, 1, 1) | move(3, 0, 0) | mat(\"key\", tex=\"key.ftex\", label=[\"F1\", \"F2\"])",
    );
    assert!(!w.iter().any(|w| w.contains("redefined")), "{w:?}");
}

#[test]
fn textured_mat_reused_by_name_takes_ftex_params() {
    // mat("key", label=...) without tex=: same .ftex, seed and settings, new params
    let mut s = Scene::new();
    let w = run(
        &mut s,
        "a = box(1, 1, 1) | mat(\"key\", tex=\"key.ftex\", seed=7, fs=2, label=\"Esc\")\n\
         b = box(1, 1, 1) | move(3, 0, 0) | mat(\"key\", label=[\"F1\", \"F2\"])",
    );
    assert!(!w.iter().any(|w| w.contains("redefined") || w.contains("no definition")), "{w:?}");
    let t = mat_of(&s, "b").tex.expect("textured");
    assert_eq!((t.src.as_str(), t.seed), ("key.ftex", 7));
    assert!(t.set.iter().any(|x| x.0 == "fs"), "keeps fs: {:?}", t.set);
    assert!(!t.set.iter().any(|x| x.0 == "label"), "{:?}", t.set);
    assert_eq!(t.per.iter().find(|x| x.0 == "label").map(|x| x.1.len()), Some(2));
    assert_eq!(mat_of(&s, "a").tex.unwrap().set.iter().filter(|x| x.0 == "label").count(), 1);
}
