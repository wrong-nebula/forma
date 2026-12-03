//! `fillet=r` on booleans: rounding the seam where the two operands meet.

use forma_core::{MeshInvariants, Scene};
use forma_lang::{eval_script, Dialect};

fn eval_part(src: &str) -> Result<MeshInvariants, String> {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, src)?;
    Ok(MeshInvariants::compute(scene.get_part("p").map_err(|e| e.to_string())?))
}

#[test]
fn blends_a_boss_into_a_plate() {
    let sharp = eval_part("p = box(3, 2, 0.4, z0=0) | add(cyl(0.6, 1.0, z0=0.3))\n").unwrap();
    let round = eval_part("p = box(3, 2, 0.4, z0=0) | add(cyl(0.6, 1.0, z0=0.3), fillet=0.15)\n").unwrap();
    assert!(round.watertight && round.non_manifold_edges == 0 && round.genus == 0);
    // a concave fillet adds the material between the corner and the arc: (1 - pi/4) r^2 per unit seam length
    let expected = (1.0 - std::f64::consts::FRAC_PI_4) * 0.15 * 0.15 * 2.0 * std::f64::consts::PI * 0.65;
    let added = round.volume - sharp.volume;
    assert!(added > 0.0 && (added - expected).abs() < 0.25 * expected, "added {added}, expected ~{expected}");
    assert_eq!(round.size, sharp.size);
    assert!(round.tags.contains_key("fillet"));
}

#[test]
fn rounds_hole_rims_in_batches_and_as_chamfers() {
    let sharp = eval_part("p = box(3, 2, 0.4, z0=0) | cut(cyl(0.3, 1.0), at=[(-1,0,0.2), (1,0,0.2)])\n").unwrap();
    for segs in [1, 4] {
        let src = format!(
            "p = box(3, 2, 0.4, z0=0) | cut(cyl(0.3, 1.0), at=[(-1,0,0.2), (1,0,0.2)], fillet=0.05, segs={segs})\n"
        );
        let round = eval_part(&src).unwrap();
        assert!(round.watertight && round.genus == 2, "segs={segs}");
        assert!(round.volume < sharp.volume && round.volume > sharp.volume * 0.97, "segs={segs}");
    }
}

#[test]
fn blends_curved_and_box_shaped_joints() {
    for src in [
        "p = box(3, 2, 0.4, z0=0) | add(box(1, 0.8, 1.0, z0=0.3), fillet=0.12, segs=4)\n",
        "p = cyl(0.5, 3, axis=x) | add(cyl(0.35, 2, z0=0), fillet=0.1)\n",
        "p = cyl(1, 0.4, z0=0) | add(cone(0.6, 0.3, 1.0, z0=0.3), fillet=0.12)\n",
        "p = sphere(1) | cut(cyl(0.4, 3), fillet=0.1)\n",
    ] {
        let m = eval_part(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        assert!(m.watertight && m.non_manifold_edges == 0, "{src}");
    }
}

#[test]
fn reports_solids_that_share_no_seam() {
    let err = eval_part("p = box(1, 1, 1) | add(box(1, 1, 1, at=(5, 0, 0)), fillet=0.1)\n").unwrap_err();
    assert!(err.contains("share no sharp seam"), "{err}");
}
