//! `icosphere(r, subdiv=)` in Sculta-Pipe: levels, placement, determinism and validation.

use sculta_core::{MeshInvariants, Observation, Scene};
use sculta_lang::{eval_script, Dialect};

fn eval_strict(script: &str) -> (Scene, Observation) {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, script)
        .unwrap_or_else(|e| panic!("script failed:\n{script}\nerr: {e}"));
    assert!(obs.ok, "expected ok observation, got: {}", obs.text);
    (s, obs)
}

fn eval_err(script: &str) -> String {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, script).unwrap_err()
}

#[test]
fn icosphere_levels_and_invariants() {
    let (s, obs) = eval_strict("ico = icosphere(1)");
    assert!(obs.warnings.is_empty(), "unexpected warnings: {:?}", obs.warnings);
    let m = s.get_part("ico").unwrap();
    assert_eq!((m.verts.len(), m.faces.len()), (42, 80), "default subdiv=1");
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert_eq!(inv.genus, 0);

    let (s, _) = eval_strict("ico = icosphere(2, subdiv=0)");
    assert_eq!(s.get_part("ico").unwrap().faces.len(), 20);
    let (s, _) = eval_strict("ico = icosphere(2, level=2)");
    assert_eq!(s.get_part("ico").unwrap().faces.len(), 320);
    let (s, _) = eval_strict("ico = icosphere(2, subdiv=5)");
    assert_eq!(s.get_part("ico").unwrap().faces.len(), 20480);

    assert!(sculta_lang::SPEC_PIPE.contains("icosphere(r,subdiv=1)"));
}

#[test]
fn icosphere_placement_and_determinism() {
    let (s, _) = eval_strict("ico = icosphere(1, z0=2)");
    let bb = s.get_part("ico").unwrap().aabb();
    assert!((bb.min.z - 2.0).abs() < 1e-12, "z0 rests the bottom at 2: {bb:?}");

    let (s, _) = eval_strict("ico = icosphere(1, at=(1, 2, 3))");
    let c = s.get_part("ico").unwrap().aabb().center();
    assert!(
        (c.x - 1.0).abs() < 1e-12 && (c.y - 2.0).abs() < 1e-12 && (c.z - 3.0).abs() < 1e-12,
        "at= centers the icosphere: {c:?}"
    );

    let (a, _) = eval_strict("ico = icosphere(1.5, subdiv=2)");
    let (b, _) = eval_strict("ico = icosphere(1.5, subdiv=2)");
    assert_eq!(
        a.get_part("ico").unwrap().verts,
        b.get_part("ico").unwrap().verts
    );
    assert_eq!(
        a.get_part("ico").unwrap().faces.len(),
        b.get_part("ico").unwrap().faces.len()
    );
}

#[test]
fn icosphere_rejects_invalid_arguments() {
    let e = eval_err("ico = icosphere(1, subdiv=6)");
    assert!(e.contains("81920 faces"), "{e}");
    assert!(e.contains("exceeds max subdiv 5"), "{e}");

    let e = eval_err("ico = icosphere(1, subdiv=2.5)");
    assert!(e.contains("whole numbers"), "{e}");

    let e = eval_err("ico = icosphere(0)");
    assert!(e.contains("positive radius"), "{e}");

    let e = eval_err("ico = icosphere(1, 2, 3)");
    assert!(e.contains("at most 2 positional"), "{e}");
}
