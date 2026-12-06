//! A dense union left a 4-edge crack where two seam intersection points nearly coincided
//! (about 5e-5 of the part apart). The boolean now welds such cracks shut.

use forma_core::invariants::MeshInvariants;
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};

#[test]
fn dense_union_crack_is_welded_shut() {
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "x = sphere(1.60) | subsurf(1) | subsurf(1) | subsurf(1) | add(cyl(1.19,3.14), at=(-0.72,-1.00,-2.34))",
    )
    .unwrap();
    let inv = MeshInvariants::compute(s.get_part("x").unwrap());
    assert!(inv.watertight && inv.non_manifold_edges == 0, "{inv:?}");
}
