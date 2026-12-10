//! Booleans and mirroring on UV-mapped meshes keep UVs and materials and stay watertight.

use sculta_core::boolean::{boolean_batch, BoolOp};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_core::texbool::{mirror_keep, textured_boolean, CapStyle};
use sculta_core::{Material, PolyMesh};

/// A UV-unwrapped sphere with one material, as an import would give it (welded, UVs per corner).
fn textured_sphere() -> PolyMesh {
    let mut m = sculta_core::primitives::make_sphere(1.0, 32, 16, 1);
    sculta_core::uv::unwrap_lscm(&mut m, 45.0, 0.01).expect("unwrap the sphere");
    m.assign_material(Material { name: "skin".into(), ..Default::default() }, None);
    m
}

fn box_at(lo: Vec3, hi: Vec3) -> PolyMesh {
    let s = hi - lo;
    let mut b = make_box(s.x, s.y, s.z, 9);
    let c = b.aabb().center();
    b.translate((lo + hi) * 0.5 - c);
    tool_lineages(b)
}

/// Lineage counters are per mesh: give tools their own range so caps are recognisable.
fn tool_lineages(mut t: PolyMesh) -> PolyMesh {
    for (i, f) in t.faces.iter_mut().enumerate() {
        f.lineage = (1 << 40) + i as u64;
    }
    t
}

fn solid(m: &PolyMesh) -> MeshInvariants {
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0, "not a closed solid: {}", inv.summary_line("m"));
    inv
}

/// Every face has a UV per corner; faces whose corners all sit on source vertices carry the
/// source corner UVs (the surface was not re-mapped); cap faces carry one flat atlas UV.
fn check_uvs(src: &PolyMesh, out: &PolyMesh) {
    use std::collections::HashMap;
    let key = |p: Vec3| [p.x, p.y, p.z].map(|c| (c * 1e6).round() as i64);
    let mut src_uv: HashMap<[i64; 3], Vec<[f32; 2]>> = HashMap::new();
    for f in &src.faces {
        for (k, &v) in f.verts.iter().enumerate() {
            src_uv.entry(key(src.verts[v])).or_default().push(f.uvs[k]);
        }
    }
    let lineages: std::collections::HashSet<u64> = src.faces.iter().map(|f| f.lineage).collect();
    for f in &out.faces {
        assert_eq!(f.uvs.len(), f.verts.len());
        if !lineages.contains(&f.lineage) {
            assert!(f.uvs.windows(2).all(|w| w[0] == w[1]), "cap faces get one flat atlas UV");
            continue;
        }
        for (k, &v) in f.verts.iter().enumerate() {
            if let Some(cands) = src_uv.get(&key(out.verts[v])) {
                let uv = f.uvs[k];
                assert!(cands.iter().any(|c| (c[0] - uv[0]).abs() < 1e-4 && (c[1] - uv[1]).abs() < 1e-4), "source corner lost its UV: {uv:?} vs {cands:?}");
            }
        }
    }
}

#[test]
fn box_intersect_and_cut_are_exact_and_keep_uvs() {
    let m = textured_sphere();
    let v0 = MeshInvariants::compute(&m).volume;
    // A half-space slab through vertices that lie exactly on the plane x = 0.
    let half = textured_boolean(&m, &[box_at(Vec3::new(0.0, -2.0, -2.0), Vec3::new(2.0, 2.0, 2.0))], BoolOp::Intersect, None, 2, &CapStyle::Nearest).unwrap();
    let inv = solid(&half);
    assert!((inv.volume - v0 / 2.0).abs() < 1e-9 * v0.max(1.0) + 1e-9, "half volume {} vs {}", inv.volume, v0 / 2.0);
    assert!((inv.bbox_min[0]).abs() < 1e-12);
    check_uvs(&m, &half);

    // A box corner inside the sphere: caps turn the box edges.
    let lo = Vec3::new(0.2, 0.1, 0.3);
    let corner = box_at(lo, Vec3::new(2.0, 2.0, 2.0));
    let cut = textured_boolean(&m, std::slice::from_ref(&corner), BoolOp::Difference, None, 3, &CapStyle::Color([0.9, 0.1, 0.1])).unwrap();
    let kept = textured_boolean(&m, &[corner], BoolOp::Intersect, None, 4, &CapStyle::Nearest).unwrap();
    let (vc, vk) = (solid(&cut).volume, solid(&kept).volume);
    assert!((vc + vk - v0).abs() < 1e-9, "cut {vc} + kept {vk} != {v0}");
    check_uvs(&m, &cut);
    check_uvs(&m, &kept);
    assert!(cut.materials.iter().any(|mt| mt.name == "cap" && mt.color[0] > 0.8), "cap=(r,g,b) adds a flat material");

    // With the default cap style a tool that has a material lends it to its caps.
    let mut steel = box_at(lo, Vec3::new(2.0, 2.0, 2.0));
    steel.assign_material(Material { name: "steel".into(), color: [0.1, 0.3, 0.9, 1.0], ..Default::default() }, None);
    let st = textured_boolean(&m, &[steel], BoolOp::Difference, None, 7, &CapStyle::Auto).unwrap();
    solid(&st);
    let caps: Vec<_> = st.faces.iter().filter(|f| f.lineage >= 1 << 40).collect();
    assert!(!caps.is_empty() && caps.iter().all(|f| st.materials[f.mat_id as usize].name == "steel"), "caps take the tool's material");

    // A box wholly inside: a cavity (cut) and the box itself (intersect), both exact.
    let inner = box_at(Vec3::splat(-0.3), Vec3::splat(0.3));
    let cavity = textured_boolean(&m, std::slice::from_ref(&inner), BoolOp::Difference, None, 5, &CapStyle::Nearest).unwrap();
    let core = textured_boolean(&m, &[inner], BoolOp::Intersect, None, 6, &CapStyle::Nearest).unwrap();
    assert!((solid(&cavity).volume - (v0 - 0.216)).abs() < 1e-9);
    assert!((solid(&core).volume - 0.216).abs() < 1e-12);
}

#[test]
fn general_tools_fall_back_to_csg_and_keep_uvs_and_lineage() {
    let m = textured_sphere();
    let mut tool = sculta_core::primitives::make_sphere(0.6, 16, 8, 9);
    tool.translate(Vec3::new(0.9, 0.0, 0.0));
    let tool = tool_lineages(tool);
    let out = textured_boolean(&m, &[tool], BoolOp::Union, None, 2, &CapStyle::Nearest).unwrap();
    solid(&out);
    check_uvs(&m, &out);
    // Untextured meshes take the regular boolean unchanged.
    let plain = sculta_core::primitives::make_sphere(1.0, 32, 16, 1);
    let b = box_at(Vec3::new(0.0, -2.0, -2.0), Vec3::new(2.0, 2.0, 2.0));
    let x = textured_boolean(&plain, std::slice::from_ref(&b), BoolOp::Difference, None, 2, &CapStyle::Nearest).unwrap();
    let y = boolean_batch(&plain, &[b], BoolOp::Difference, None, 2).unwrap();
    assert_eq!((x.verts.len(), x.faces.len()), (y.verts.len(), y.faces.len()));
}

#[test]
fn mirror_keep_welds_one_half_onto_the_other() {
    let mut m = textured_sphere();
    m.translate(Vec3::new(0.3, 0.0, 0.0));
    for neg in [true, false] {
        let out = mirror_keep(&m, 'x', neg, 2).unwrap();
        let inv = solid(&out);
        assert!((inv.bbox_min[0] + inv.bbox_max[0]).abs() < 1e-12, "symmetric about x = 0");
        let expect = if neg { 0.7 } else { 1.3 };
        assert!((inv.bbox_max[0] - expect).abs() < 1e-9, "kept the {} side", if neg { "negative" } else { "positive" });
        assert!(out.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
        let lineages: std::collections::HashSet<u64> = m.faces.iter().map(|f| f.lineage).collect();
        assert!(out.faces.iter().all(|f| lineages.contains(&f.lineage)), "faces keep their source lineage");
    }
    assert!(mirror_keep(&m, 'q', true, 2).is_err());
}
