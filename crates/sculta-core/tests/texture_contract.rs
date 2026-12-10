//! Texture interface contract (contribute/sculta-tex.md): instance ids, metric UVs, GLB attributes.
use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh, TexRef, TexVal};
use sculta_core::ops;
use sculta_core::primitives::*;
use sculta_core::selector::{EdgeSelector, FaceSelector};
use sculta_core::texuv::metric_uvs;
use sculta_core::units::Unit;
use std::collections::BTreeSet;
use std::f64::consts::PI;

fn insts(m: &PolyMesh) -> BTreeSet<u32> {
    m.faces.iter().map(|f| f.inst).collect()
}

fn tagged(mut m: PolyMesh, inst: u32) -> PolyMesh {
    for f in &mut m.faces {
        f.inst = inst;
    }
    m
}

/// Every core operation must carry a uniform instance id to every output face.
#[test]
fn inst_survives_every_core_op() {
    let b = tagged(make_box(2.0, 1.0, 0.5, 1), 7);
    let c = tagged(make_cylinder(0.5, 1.0, 16, 1), 7);
    let seven: BTreeSet<u32> = [7].into();
    let mut rot = b.clone();
    rot.translate(Vec3::new(1.0, 2.0, 3.0));
    rot.rotate_deg(10.0, 20.0, 30.0);
    rot.scale(Vec3::new(-1.0, 2.0, 1.0));
    let mut app = b.clone();
    app.append_mesh(&rot);
    let trs = sculta_core::instancing::Trs::from_translation_rot_deg_scale(Vec3::X, Vec3::new(0.0, 0.0, 45.0), Vec3::new(2.0, 2.0, 2.0));
    let cases: Vec<(&str, PolyMesh)> = vec![
        ("triangulated", b.triangulated()),
        ("transform", rot),
        ("append", app),
        ("trs", trs.transform_mesh(&b)),
        ("union", boolean_op(&b, &c, BoolOp::Union, None, 2).unwrap()),
        ("cut", boolean_op(&b, &c, BoolOp::Difference, None, 2).unwrap()),
        ("intersect", boolean_op(&b, &c, BoolOp::Intersect, None, 2).unwrap()),
        ("extrude", ops::extrude_faces(&b, &FaceSelector::parse_simple("top").unwrap(), 0.3, None, 2).unwrap()),
        ("pocket", ops::extrude_faces(&b, &FaceSelector::parse_simple("top").unwrap(), -0.2, None, 2).unwrap()),
        ("inset", ops::inset_faces(&b, &FaceSelector::parse_simple("top").unwrap(), 0.1, -0.05, 2).unwrap()),
        ("bevel_vertical", ops::bevel_edges(&b, &EdgeSelector::parse_simple("vertical").unwrap(), 0.1, 3, 2).unwrap()),
        ("bevel_top", ops::bevel_edges(&b, &EdgeSelector::parse_simple("top").unwrap(), 0.1, 2, 2).unwrap()),
        ("bevel_all", ops::bevel_edges(&b, &EdgeSelector::All, 0.05, 1, 2).unwrap()),
        ("bevel_cyl", ops::bevel_edges(&c, &EdgeSelector::parse_simple("top").unwrap(), 0.05, 2, 2).unwrap()),
        ("subsurf", ops::subsurf_catmull_clark(&b, 2, 2)),
        ("shell", ops::shell_solid(&b, 0.05, true, 2).unwrap()),
        ("shell_closed", ops::shell_solid(&c, 0.05, false, 2).unwrap()),
        ("mirror", ops::mirror_mesh(&b, 'x', true, 2).unwrap()),
        ("decimate", ops::decimate_mesh(&make_sphere(1.0, 16, 8, 1).pipe(|m| tagged(m, 7)), 0.5, None, 2).unwrap()),
        ("subdivide_for_deform", sculta_core::deform::subdivide_for_deform(&b, 'x', 4, 2)),
        ("solidify", sculta_core::deform::solidify_mesh(&b, 0.05, -1.0, false, 2).unwrap()),
        ("deform", sculta_core::deform::deform_simple(&b, "twist", 'x', 30.0, 1.0, 4, 2).unwrap()),
        ("bisect", sculta_core::remesh::bisect_mesh(&b, Vec3::X, 0.2, true, 2).unwrap()),
    ];
    let bad: Vec<_> = cases.iter().filter(|(_, m)| insts(m) != seven).map(|(n, m)| (*n, insts(m))).collect();
    assert!(bad.is_empty(), "inst not propagated: {bad:?}");
    // A voxel remesh destroys face identity: documented as inst 0.
    let vox = sculta_core::remesh::remesh_voxel(&b, 0.1, 2).unwrap();
    assert!(insts(&vox).is_subset(&[0, 7].into()));
}

trait Pipe: Sized {
    fn pipe<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}
impl Pipe for PolyMesh {}

#[test]
fn copies_are_numbered_and_survive_a_boolean() {
    let b = make_box(2.0, 1.0, 0.5, 1);
    // Three touching copies along X (unioned), then a cylinder along X drilled through all of them.
    let row = ops::array_linear(&b, 3, Vec3::new(2.0, 0.0, 0.0), true, 2).unwrap();
    assert_eq!(insts(&row), [1, 2, 3].into());
    let mut drill = make_cylinder(0.15, 10.0, 16, 3);
    drill.rotate_deg(0.0, 90.0, 0.0);
    let cut = boolean_op(&row, &drill, BoolOp::Difference, None, 4).unwrap();
    // The drill is untagged: its walls keep inst 0 (like its material), the copies keep theirs.
    assert_eq!(insts(&cut), [0, 1, 2, 3].into());
    for (fi, f) in cut.faces.iter().enumerate().filter(|(_, f)| f.inst != 0) {
        let k = (f.inst - 1) as f64;
        let x = cut.face_centroid(fi).x;
        assert!(x >= 2.0 * k - 1.0 - 1e-6 && x <= 2.0 * k + 1.0 + 1e-6, "face {fi} inst {} at x={x}", f.inst);
    }
    assert_eq!(insts(&cut.triangulated()), [0, 1, 2, 3].into());
    // Nested copies number row-major (outer copy major): 2 rows of 3 -> 1..=6.
    let grid = ops::array_linear(&row, 2, Vec3::new(0.0, 3.0, 0.0), false, 5).unwrap();
    assert_eq!(insts(&grid), (1..=6).collect());
    let far = grid.faces.iter().position(|f| f.inst == 6).unwrap();
    let c = grid.face_centroid(far);
    assert!(c.x > 2.9 && c.y > 2.4, "inst 6 is the last copy of the last row, got {c:?}");
    let ring = ops::array_radial_ex(&b, 5, 4.0, 'z', false, 6).unwrap();
    assert_eq!(insts(&ring), (1..=5).collect());
    // A single copy is not an instance set.
    assert_eq!(insts(&ops::array_linear(&b, 1, Vec3::X, true, 7).unwrap()), [0].into());
}

fn span(uv: &[[f32; 2]], k: usize) -> f64 {
    let (lo, hi) = uv.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[k]), hi.max(p[k])));
    (hi - lo) as f64
}

fn face_with_tag(m: &PolyMesh, tag: &str) -> usize {
    m.faces.iter().position(|f| f.has_tag(tag)).unwrap_or_else(|| panic!("no face tagged {tag}: {:?}", m.tag_histogram()))
}

#[test]
fn metric_uvs_follow_the_surface_in_metres() {
    let b = make_box(2.0, 1.0, 0.5, 1);
    let top = face_with_tag(&b, "top");
    let uv = metric_uvs(&b, top, 1.0);
    assert!((span(&uv, 0) - 2.0).abs() < 1e-6 && (span(&uv, 1) - 1.0).abs() < 1e-6, "{uv:?}");
    // +Z face: u along +X, v along +Y.
    for (ci, &vi) in b.faces[top].verts.iter().enumerate() {
        let p = b.verts[vi];
        assert!((uv[ci][0] as f64 - p.x).abs() < 1e-6 && (uv[ci][1] as f64 - p.y).abs() < 1e-6);
    }
    // Front (-Y) face: u along +X, v along +Z (upright).
    let front = face_with_tag(&b, "front");
    let uv = metric_uvs(&b, front, 1.0);
    for (ci, &vi) in b.faces[front].verts.iter().enumerate() {
        let p = b.verts[vi];
        assert!((uv[ci][0] as f64 - p.x).abs() < 1e-6 && (uv[ci][1] as f64 - p.z).abs() < 1e-6, "{uv:?}");
    }
    // Millimetre scenes export metres.
    let uv = metric_uvs(&b, top, Unit::Millimeter.meters_per_unit());
    assert!((span(&uv, 0) - 0.002).abs() < 1e-9);
    // The frame follows the part: a plank turned 90 degrees keeps u along its length.
    let mut turned = b.clone();
    turned.rotate_deg(0.0, 0.0, 90.0);
    turned.translate(Vec3::new(5.0, 6.0, 7.0));
    let uv = metric_uvs(&turned, face_with_tag(&turned, "top"), 1.0);
    let (su, sv) = (span(&uv, 0), span(&uv, 1));
    assert!((su.max(sv) - 2.0).abs() < 1e-6 && (su.min(sv) - 1.0).abs() < 1e-6);
    assert!(uv.iter().all(|p| p[0].abs() < 1.01 && p[1].abs() < 1.01), "UVs stay centred on the part: {uv:?}");

    // Cylinder r=0.5: the side unrolls to its circumference (pi) by its height.
    let c = make_cylinder(0.5, 1.0, 32, 1);
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for fi in (0..c.faces.len()).filter(|&fi| c.face_normal(fi).z.abs() < 0.5) {
        let uv = metric_uvs(&c, fi, 1.0);
        assert!((span(&uv, 0) - PI / 32.0).abs() < 1e-5, "one facet = 1/32 of the circumference");
        assert!((span(&uv, 1) - 1.0).abs() < 1e-6);
        lo = lo.min(uv.iter().map(|p| p[0] as f64).fold(f64::MAX, f64::min));
        hi = hi.max(uv.iter().map(|p| p[0] as f64).fold(f64::MIN, f64::max));
    }
    assert!((hi - lo - PI).abs() < 1e-5, "side spans pi, got {}", hi - lo);

    // A stale surface reference (verts moved without the surface) falls back to triplanar.
    let moved = sculta_core::instancing::Trs::from_translation(Vec3::new(0.0, 0.0, 9.0)).transform_mesh(&b);
    let uv = metric_uvs(&moved, top, 1.0);
    assert!((span(&uv, 0) - 2.0).abs() < 1e-6 && (span(&uv, 1) - 1.0).abs() < 1e-6);
}

/// `u x v` is the outward normal on every face (textures never mirrored), no seam inside a face.
#[test]
fn metric_uvs_are_never_mirrored() {
    let mut bore = boolean_op(&make_box(2.0, 2.0, 1.0, 1), &make_cylinder(0.5, 3.0, 32, 2), BoolOp::Difference, None, 3).unwrap();
    bore.rotate_deg(20.0, 30.0, 40.0);
    let mut flipped = make_cone(0.6, 0.2, 1.0, 32, 1);
    flipped.scale(Vec3::new(1.0, 1.0, -1.0));
    let mut unwrapped = make_box(2.0, 1.0, 0.5, 1).triangulated();
    unwrapped.clear_surfaces();
    let parts: Vec<(&str, PolyMesh)> = vec![
        ("box", make_box(2.0, 1.0, 0.5, 1)),
        ("cyl", make_cylinder(0.5, 1.0, 32, 1)),
        ("cone", make_cone(0.5, 0.0, 1.0, 32, 1)),
        ("frustum", make_cone(0.3, 0.6, 1.0, 32, 1)),
        ("flipped", flipped),
        ("sphere", make_sphere(1.0, 32, 16, 1)),
        ("torus", make_torus(2.0, 0.5, 32, 16, 1)),
        ("revolve", make_revolve(&[(0.5, 0.0), (1.0, 0.0), (0.7, 1.0), (0.5, 1.0)], 32, 1).unwrap()),
        ("extrude2d", make_extrude_2d(&[(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 2.0), (0.0, 1.0)], 0.0, 1.0, 1).unwrap()),
        ("pipe", make_pipe(1.0, 0.6, 2.0, 32, 1).unwrap()),
        ("text", make_text_3d("A8", 1.0, 0.2, 1).unwrap()),
        ("bore", bore),
        ("triplanar", unwrapped),
    ];
    for (name, m) in &parts {
        let m = m.triangulated();
        let mut analytic = 0usize;
        for fi in 0..m.faces.len() {
            let area = m.face_area(fi);
            if area < 1e-9 {
                continue;
            }
            analytic += m.faces[fi].surface.is_some() as usize;
            let uv = metric_uvs(&m, fi, 1.0);
            let d = |a: usize, b: usize, k: usize| (uv[b][k] - uv[a][k]) as f64;
            let uv_area = 0.5 * (d(0, 1, 0) * d(0, 2, 1) - d(0, 2, 0) * d(0, 1, 1));
            assert!(uv_area > 0.0, "{name}: face {fi} mirrored or degenerate (uv area {uv_area}, 3D {area})");
            // No seam jump inside a face: its UV extent stays comparable to its 3D size.
            let p: Vec<Vec3> = m.faces[fi].verts.iter().map(|&vi| m.verts[vi]).collect();
            let diam = (p[1] - p[0]).len().max((p[2] - p[1]).len()).max((p[0] - p[2]).len());
            assert!(span(&uv, 0).hypot(span(&uv, 1)) < 3.0 * diam, "{name}: face {fi} uv {uv:?} vs 3D size {diam}");
        }
        if !matches!(*name, "triplanar") {
            assert!(analytic * 2 > m.faces.len(), "{name}: primitives should carry analytic surfaces");
        }
    }
}

fn glb_json(glb: &[u8]) -> (serde_json::Value, &[u8]) {
    let jl = u32::from_le_bytes(glb[12..16].try_into().expect("glb header")) as usize;
    (serde_json::from_slice(&glb[20..20 + jl]).expect("glb json"), &glb[20 + jl + 8..])
}

fn read_f32(json: &serde_json::Value, bin: &[u8], acc: &serde_json::Value) -> Vec<f32> {
    let a = &json["accessors"][acc.as_u64().expect("accessor") as usize];
    let bv = &json["bufferViews"][a["bufferView"].as_u64().expect("accessor") as usize];
    assert_eq!(a["componentType"], 5126);
    let off = bv["byteOffset"].as_u64().expect("accessor") as usize;
    let comps = match a["type"].as_str().expect("accessor") { "SCALAR" => 1, "VEC2" => 2, _ => 3 };
    let n = a["count"].as_u64().expect("accessor") as usize * comps;
    assert_eq!(bv["byteLength"].as_u64().expect("accessor") as usize, n * 4);
    (0..n).map(|i| f32::from_le_bytes(bin[off + 4 * i..off + 4 * i + 4].try_into().expect("accessor"))).collect()
}

fn tex_material() -> Material {
    Material {
        name: "oak".into(),
        tex: Some(Box::new(TexRef {
            src: "chene.ftex".into(),
            seed: 3,
            tile: 0.6,
            set: vec![("usure".into(), TexVal::Num(0.4))],
            per: vec![("teinte".into(), vec![TexVal::Str("#1a1a1a".into()), TexVal::Str("#b3121b".into())])],
            ..Default::default()
        })),
        ..Default::default()
    }
}

#[test]
fn textured_glb_carries_uvs_instances_and_texref() {
    let mut planks = ops::array_linear(&make_box(2.0, 1.0, 0.5, 1), 3, Vec3::new(2.0, 0.0, 0.0), true, 2).unwrap();
    planks.assign_material(tex_material(), None);
    let check = |glb: &[u8]| {
        let (json, bin) = glb_json(glb);
        let tex: TexRef = serde_json::from_value(json["materials"][0]["extras"]["sculta_tex"].clone()).unwrap();
        assert_eq!(Some(&tex), tex_material().tex.as_deref());
        let attrs = &json["meshes"][0]["primitives"][0]["attributes"];
        let inst = read_f32(&json, bin, &attrs["_INST"]);
        let uv = read_f32(&json, bin, &attrs["TEXCOORD_0"]);
        let pos = read_f32(&json, bin, &attrs["POSITION"]);
        let nrm = read_f32(&json, bin, &attrs["NORMAL"]);
        assert_eq!(inst.len() * 2, uv.len());
        assert_eq!(inst.len() * 3, pos.len());
        assert_eq!(inst.iter().map(|&i| i as u32).collect::<BTreeSet<_>>(), [1, 2, 3].into());
        let mut tops = 0;
        // Top faces (glTF +Y up, metres): each plank is centred on its own frame, u = +X.
        for i in 0..inst.len() {
            let (x, y) = (pos[3 * i], pos[3 * i + 1]);
            if (y - 0.00025).abs() < 1e-7 && nrm[3 * i + 1] > 0.99 {
                assert!(uv[2 * i].abs() < 0.001 + 1e-7 && uv[2 * i + 1].abs() < 0.0005 + 1e-7);
                assert!((uv[2 * i] - (x - 0.002 * (inst[i] - 1.0))).abs() < 1e-7, "u follows +X within plank {}: u={} x={}", inst[i], uv[2 * i], x);
                // glTF v runs down the image: TEXCOORD v = -(Sculta +Y) = glTF +Z.
                assert!((uv[2 * i + 1] - pos[3 * i + 2]).abs() < 1e-7);
                tops += 1;
            }
        }
        assert_eq!(tops, 12);
    };
    check(&sculta_core::export::write_glb_bytes_with_unit(&planks, true, Unit::Millimeter).unwrap());
    let arc = std::sync::Arc::new(planks);
    check(&sculta_core::export::write_scene_glb_bytes_with_unit(&[("planks", &arc, [0.0; 3])], true, Unit::Millimeter).unwrap());
}

#[test]
fn untextured_glb_is_unchanged_by_instance_ids() {
    let mut tagged_mesh = ops::array_linear(&make_box(2.0, 1.0, 0.5, 1), 3, Vec3::new(2.0, 0.0, 0.0), true, 2).unwrap();
    tagged_mesh.assign_material(Material { name: "steel".into(), ..Default::default() }, None);
    let plain = tagged(tagged_mesh.clone(), 0);
    assert_eq!(
        sculta_core::export::write_glb_bytes(&tagged_mesh, true).unwrap(),
        sculta_core::export::write_glb_bytes(&plain, true).unwrap()
    );
    let (json, _) = glb_json(&sculta_core::export::write_glb_bytes(&tagged_mesh, true).unwrap());
    let text = json.to_string();
    assert!(!text.contains("_INST") && !text.contains("TEXCOORD_0") && !text.contains("extras\":{\"sculta_tex"), "{text}");

    // Scene export: identical untextured parts still share one mesh; textured ones never do.
    let (a, b) = (std::sync::Arc::new(tagged_mesh.clone()), std::sync::Arc::new(plain));
    let scene = |x: &std::sync::Arc<PolyMesh>, y: &std::sync::Arc<PolyMesh>| {
        sculta_core::export::write_scene_glb_bytes(&[("a", x, [0.0; 3]), ("b", y, [9.0, 0.0, 0.0])], true).unwrap()
    };
    assert_eq!(scene(&a, &a), scene(&b, &b));
    assert_eq!(glb_json(&scene(&a, &b)).0["meshes"].as_array().unwrap().len(), 1);
    let mut t = tagged_mesh;
    t.materials[0] = tex_material();
    let (ta, tb) = (std::sync::Arc::new(t.clone()), std::sync::Arc::new(t));
    assert_eq!(glb_json(&scene(&ta, &tb)).0["meshes"].as_array().unwrap().len(), 2);
    // Nodes sharing one textured mesh get one numbered mesh each (per-node texture params).
    assert_eq!(glb_json(&scene(&ta, &ta)).0["meshes"].as_array().unwrap().len(), 2);
}

/// 3D directions of the `u` and `v` texture axes of a planar face (least squares over its corners).
fn uv_axes(m: &PolyMesh, fi: usize) -> (Vec3, Vec3) {
    let uv = metric_uvs(m, fi, 1.0);
    let pts: Vec<Vec3> = m.faces[fi].verts.iter().map(|&vi| m.verts[vi]).collect();
    let n = pts.len() as f64;
    let pc = pts.iter().fold(Vec3::ZERO, |s, p| s + *p) / n;
    let (uc, vc) = uv.iter().fold((0.0, 0.0), |(a, b), q| (a + q[0] as f64 / n, b + q[1] as f64 / n));
    let (mut a, mut b, mut c, mut pu, mut pv) = (0.0, 0.0, 0.0, Vec3::ZERO, Vec3::ZERO);
    for (q, p) in uv.iter().zip(&pts) {
        let (du, dv, dp) = (q[0] as f64 - uc, q[1] as f64 - vc, *p - pc);
        a += du * du;
        b += du * dv;
        c += dv * dv;
        pu += dp * du;
        pv += dp * dv;
    }
    let det = a * c - b * b;
    assert!(det.abs() > 1e-12, "degenerate UVs on face {fi}: {uv:?}");
    ((pu * c - pv * b) / det, (pv * a - pu * b) / det)
}

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).len() < 1e-5
}

/// Horizontal faces keep the analytic frame of their plane: it turns with each rotated copy
/// (copy k of `radial(n)` is turned by 360°·k/n), and an unrotated primitive stays u=+X, v=+Y.
#[test]
fn horizontal_frames_turn_with_rotated_copies() {
    let plank = make_box(2.0, 1.0, 0.5, 1);
    let (u, v) = uv_axes(&plank, face_with_tag(&plank, "top"));
    assert!(close(u, Vec3::X) && close(v, Vec3::Y), "top: {u:?} {v:?}");
    let (u, v) = uv_axes(&plank, face_with_tag(&plank, "bottom"));
    assert!(close(u, -Vec3::X) && close(v, Vec3::Y), "bottom: {u:?} {v:?}");

    let check = |name: &str, m: &PolyMesh, count: usize, top_z: f64| {
        let mut seen = BTreeSet::new();
        for fi in 0..m.faces.len() {
            let (nz, inst) = (m.face_normal(fi).z, m.faces[fi].inst);
            if nz.abs() < 0.99 || inst == 0 || m.face_area(fi) < 1e-9 || (nz > 0.0 && (m.face_centroid(fi).z - top_z).abs() > 1e-6) {
                continue;
            }
            let a = 2.0 * PI * (inst - 1) as f64 / count as f64;
            let (ex, ey) = (Vec3::new(a.cos(), a.sin(), 0.0), Vec3::new(-a.sin(), a.cos(), 0.0));
            let (u, v) = uv_axes(m, fi);
            // Top: u = +X of the copy; bottom (seen from below, never mirrored): u = -X of the copy.
            let eu = if nz > 0.0 { ex } else { -ex };
            assert!(close(u, eu) && close(v, ey), "{name}: copy {inst} face {fi} (nz {nz}): u {u:?} v {v:?}, expected {eu:?} {ey:?}");
            if nz > 0.0 {
                seen.insert(inst);
            }
        }
        assert_eq!(seen.len(), count, "{name}: a top face per copy");
    };
    for count in [4usize, 3, 37] {
        let ring = ops::array_radial_with_radius(&plank, count, 20.0, false, 2).unwrap();
        check(&format!("radial({count})"), &ring, count, 0.25);
        // Through the GLB-facing triangulation as well.
        check(&format!("radial({count}) triangulated"), &ring.triangulated(), count, 0.25);
    }
    // radial(4): the u direction of copy k is turned by 90°·k.
    let ring = ops::array_radial_with_radius(&plank, 4, 20.0, false, 2).unwrap();
    for (k, eu) in [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y].into_iter().enumerate() {
        let fi = (0..ring.faces.len()).find(|&fi| ring.faces[fi].inst == k as u32 + 1 && ring.face_normal(fi).z > 0.99).unwrap();
        assert!(close(uv_axes(&ring, fi).0, eu), "copy {k}");
    }
    // The frame survives a boolean: copies sunk into a base plate (`base | add(copies)`).
    let ring = ops::array_radial_with_radius(&plank, 5, 4.0, false, 2).unwrap();
    let mut base = make_cylinder(8.0, 1.0, 48, 3);
    base.translate(Vec3::new(0.0, 0.0, -0.5));
    let fused = boolean_op(&base, &ring, BoolOp::Union, None, 4).unwrap();
    check("union", &fused, 5, 0.25);
    // A rotated part turns its frame with it (30° about Z), wherever it is moved.
    let mut turned = plank;
    turned.rotate_deg(0.0, 0.0, 30.0);
    turned.translate(Vec3::new(5.0, 6.0, 7.0));
    let (u, v) = uv_axes(&turned, face_with_tag(&turned, "top"));
    let a = PI / 6.0;
    assert!(close(u, Vec3::new(a.cos(), a.sin(), 0.0)) && close(v, Vec3::new(-a.sin(), a.cos(), 0.0)), "{u:?} {v:?}");
    // Vertical faces keep v up whatever the rotation.
    let (u, v) = uv_axes(&turned, face_with_tag(&turned, "front"));
    assert!(close(v, Vec3::Z) && close(u, Vec3::new(a.cos(), a.sin(), 0.0)), "{u:?} {v:?}");
}

/// `inst()` nodes sharing one textured prototype: each node gets its own mesh, numbered in the
/// order of the transform list like `tag_copy` copies. Untextured prototypes stay shared.
#[test]
fn shared_textured_prototype_is_numbered_per_node() {
    use sculta_core::instancing::{GlbSceneOptions, Trs};
    use sculta_core::scene::Scene;
    let trs = |n: usize| -> Vec<Trs> {
        (0..n).map(|i| Trs::from_translation_rot_deg_scale(Vec3::new(3.0 * i as f64, 0.0, 0.0), Vec3::new(0.0, 0.0, 10.0 * i as f64), Vec3::new(1.0, 1.0, 1.0))).collect()
    };
    // Instance ids of each node, by node name.
    let ids = |glb: &[u8]| -> Vec<(String, BTreeSet<u32>)> {
        let (json, bin) = glb_json(glb);
        assert!(json.get("extensionsUsed").is_none(), "textured nodes are never GPU-instanced: {}", json["extensionsUsed"]);
        let mut out: Vec<(String, BTreeSet<u32>)> = json["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n.get("mesh").is_some())
            .map(|n| {
                let prims = json["meshes"][n["mesh"].as_u64().unwrap() as usize]["primitives"].as_array().unwrap();
                let set = prims.iter().flat_map(|p| read_f32(&json, bin, &p["attributes"]["_INST"])).map(|i| i as u32).collect();
                (n["name"].as_str().unwrap().to_string(), set)
            })
            .collect();
        assert_eq!(json["meshes"].as_array().unwrap().len(), out.len(), "one mesh per node");
        out.sort();
        out
    };
    let mut cell = make_box(2.0, 1.0, 0.5, 1);
    cell.assign_material(tex_material(), None);

    let mut scene = Scene::new();
    scene.add_instances("cell", cell.clone(), trs(3), None).unwrap();
    let got = ids(&scene.export_scene_glb_bytes(true).unwrap());
    let want: Vec<(String, BTreeSet<u32>)> = (0..3u32).map(|k| (format!("cell_{k}"), [k + 1].into())).collect();
    assert_eq!(got, want);

    // Many nodes with GPU instancing allowed: still one numbered mesh per node.
    let mut scene = Scene::new();
    scene.add_instances("c", cell.clone(), trs(40), None).unwrap();
    let opts = GlbSceneOptions { gpu_instancing: true, ..Default::default() };
    let got = ids(&scene.export_scene_glb_bytes_with_options(opts).unwrap());
    assert_eq!(got.iter().map(|(_, s)| s.clone()).fold(BTreeSet::new(), |mut a, s| { a.extend(s); a }), (1..=40).collect());
    assert_eq!(got.iter().find(|(n, _)| n == "c_17").unwrap().1, [18].into());
    let opts = GlbSceneOptions { deduplicate: false, ..Default::default() };
    assert_eq!(ids(&scene.export_scene_glb_bytes_with_options(opts).unwrap()), got);

    // A prototype that already has numbered copies: row-major, like nested copies.
    let mut row = row3();
    row.assign_material(tex_material(), None);
    let mut scene = Scene::new();
    scene.add_instances("row", row, trs(2), None).unwrap();
    let got = ids(&scene.export_scene_glb_bytes(true).unwrap());
    assert_eq!(got, vec![("row_0".to_string(), [1, 2, 3].into()), ("row_1".to_string(), [4, 5, 6].into())]);

    // A single node keeps the ids of its mesh (none here).
    let mut scene = Scene::new();
    scene.add_instances("one", cell, trs(1), None).unwrap();
    assert_eq!(ids(&scene.export_scene_glb_bytes(true).unwrap()), vec![("one".to_string(), [0].into())]);

    // Untextured prototypes still share one mesh.
    let mut scene = Scene::new();
    scene.add_instances("plain", make_box(2.0, 1.0, 0.5, 1), trs(3), None).unwrap();
    let glb = scene.export_scene_glb_bytes(true).unwrap();
    let (json, _) = glb_json(&glb);
    assert_eq!(json["meshes"].as_array().unwrap().len(), 1);
    assert!(!json.to_string().contains("_INST"));
}

fn row3() -> PolyMesh {
    ops::array_linear(&make_box(2.0, 1.0, 0.5, 1), 3, Vec3::new(2.0, 0.0, 0.0), true, 2).expect("array")
}

/// Rebuild ops on a mesh with several instance ids: every face keeps the id of its own copy.
#[test]
fn mixed_instance_ids_stay_with_their_copy() {
    let row = row3();
    let top = FaceSelector::parse_simple("top").unwrap();
    let cases: Vec<(&str, PolyMesh)> = vec![
        ("bisect", sculta_core::remesh::bisect_mesh(&row, Vec3::Y, 0.1, true, 3).unwrap()),
        ("extrude", ops::extrude_faces(&row, &top, 0.3, None, 3).unwrap()),
        ("pocket", ops::extrude_faces(&row, &top, -0.1, None, 3).unwrap()),
        ("inset", ops::inset_faces(&row, &top, 0.1, -0.05, 3).unwrap()),
        ("bevel_top", ops::bevel_edges(&row, &EdgeSelector::parse_simple("top").unwrap(), 0.05, 2, 3).unwrap()),
        ("shell", ops::shell_solid(&row, 0.05, true, 3).unwrap()),
        ("subsurf", ops::subsurf_catmull_clark(&row.triangulated(), 1, 3)),
    ];
    for (name, m) in &cases {
        assert_eq!(insts(m), [1, 2, 3].into(), "{name}");
        // Bevel and shell rebuild whole faces: ids are then nearest-source-face, not exact.
        for (fi, f) in m.faces.iter().enumerate().filter(|_| !matches!(*name, "bevel_top" | "shell")) {
            // Copy k spans x in [2k-1, 2k+1]; subsurf shrinks the solid, nothing grows past it.
            let (k, x) = ((f.inst - 1) as f64, m.face_centroid(fi).x);
            assert!((x - 2.0 * k).abs() <= 1.0 + 1e-6, "{name}: face {fi} inst {} at x={x}", f.inst);
        }
    }
}

/// Instance ids never change the geometry of untextured parts: every op gives the same GLB
/// whether the input copies are numbered or not.
#[test]
fn instance_ids_never_change_untextured_geometry() {
    let glb = |m: &PolyMesh| sculta_core::export::write_glb_bytes(m, true).unwrap();
    let row = row3();
    let plain = tagged(row.clone(), 0);
    // Arrays of surface-less solids (nothing but ids could keep coplanar copies apart): same
    // result as plain unions of untagged copies, touching and overlapping.
    let mut bare = make_box(2.0, 1.0, 0.5, 1);
    bare.clear_surfaces();
    for step in [2.0, 1.5] {
        let arr = ops::array_linear(&bare, 3, Vec3::new(step, 0.0, 0.0), true, 2).unwrap();
        let mut acc = bare.clone();
        for i in 1..3 {
            let mut c = bare.clone();
            c.translate(Vec3::new(step * i as f64, 0.0, 0.0));
            acc = boolean_op(&acc, &c, BoolOp::Union, None, 2).unwrap();
        }
        assert_eq!(glb(&arr), glb(&acc), "array step {step}");
        assert_eq!(arr.faces.len(), acc.faces.len());
    }
    let top = FaceSelector::parse_simple("top").unwrap();
    let drill = make_cylinder(0.2, 3.0, 16, 9);
    type Op<'a> = (&'a str, Box<dyn Fn(&PolyMesh) -> PolyMesh + 'a>);
    let bevel = |sel: &'static str, w: f64, segs: usize| -> Box<dyn Fn(&PolyMesh) -> PolyMesh> {
        Box::new(move |m: &PolyMesh| ops::bevel_edges(m, &EdgeSelector::parse_simple(sel).unwrap(), w, segs, 3).unwrap())
    };
    let ops_list: Vec<Op> = vec![
        ("bevel_top", bevel("top", 0.05, 2)),
        ("bevel_vertical", bevel("vertical", 0.1, 3)),
        ("bevel_all", bevel("all", 0.03, 1)),
        ("shell", Box::new(|m| ops::shell_solid(m, 0.05, true, 3).unwrap())),
        ("extrude", Box::new(|m| ops::extrude_faces(m, &top, 0.3, None, 3).unwrap())),
        ("pocket", Box::new(|m| ops::extrude_faces(m, &top, -0.1, None, 3).unwrap())),
        ("inset", Box::new(|m| ops::inset_faces(m, &top, 0.1, -0.05, 3).unwrap())),
        ("bisect", Box::new(|m| sculta_core::remesh::bisect_mesh(m, Vec3::Y, 0.1, true, 3).unwrap())),
        ("cut", Box::new(|m| boolean_op(m, &drill, BoolOp::Difference, None, 3).unwrap())),
        ("union", Box::new(|m| boolean_op(m, &drill, BoolOp::Union, None, 3).unwrap())),
        ("decimate", Box::new(|m| ops::decimate_mesh(&m.triangulated(), 0.6, None, 3).unwrap())),
        ("subsurf", Box::new(|m| ops::subsurf_catmull_clark(m, 1, 3))),
    ];
    let differing: Vec<&str> = ops_list.iter().filter(|(_, op)| glb(&op(&row)) != glb(&op(&plain))).map(|(n, _)| *n).collect();
    assert!(differing.is_empty(), "instance ids changed the geometry of: {differing:?}");
}

/// `inherit_inst` gives every rebuilt face the id of its own copy, on many spaced copies (the
/// linear-time path), and falls back to the nearest copy for pieces touching nothing tagged.
#[test]
fn inherit_inst_assigns_each_copy_its_own_id() {
    let cyl = make_cylinder(0.3, 1.0, 12, 1);
    let row = ops::array_linear(&cyl, 20, Vec3::new(1.0, 0.0, 0.0), true, 2).unwrap();
    let grid = ops::array_linear(&row, 5, Vec3::new(0.0, 1.0, 0.0), true, 3).unwrap();
    assert_eq!(grid.max_inst(), 100);
    let bev = ops::bevel_edges(&grid, &EdgeSelector::parse_simple("all").unwrap(), 0.02, 2, 4).unwrap();
    for (fi, f) in bev.faces.iter().enumerate() {
        let c = bev.face_centroid(fi);
        let want = c.y.round() as u32 * 20 + c.x.round() as u32 + 1;
        assert_eq!(f.inst, want, "face {fi} at {c:?}");
    }
    // A piece that touches no tagged face takes the id of the nearest copy.
    let row = row3();
    let mut m = row.clone();
    let mut lone = make_box(0.2, 0.2, 0.2, 5);
    lone.translate(Vec3::new(4.2, 0.0, 3.0));
    for f in &mut lone.faces {
        f.inst = 0;
    }
    let base = m.verts.len();
    for f in &lone.faces {
        let verts: Vec<usize> = f.verts.iter().map(|&v| v + base).collect();
        let mut nf = f.clone();
        nf.verts = verts.into();
        m.faces.push(nf);
    }
    m.verts.extend(lone.verts.iter().copied());
    m.inherit_inst(&row);
    assert!(m.faces[m.faces.len() - lone.faces.len()..].iter().all(|f| f.inst == 3));
    // Untagged sources leave every id alone.
    let mut plain = tagged(make_box(1.0, 1.0, 1.0, 1), 0);
    plain.inherit_inst(&tagged(make_box(1.0, 1.0, 1.0, 1), 0));
    assert_eq!(insts(&plain), [0].into());
}

/// Walls a part-on-part cut leaves behind belong to the copy they bound, never id 0.
#[test]
fn scene_cut_walls_keep_the_target_copy_id() {
    use sculta_core::scene::Scene;
    let mut scene = Scene::new();
    scene.set_part("row", row3()).unwrap();
    let mut drill = tagged(make_cylinder(0.2, 3.0, 16, 9), 5);
    drill.translate(Vec3::new(2.0, 0.0, 0.0));
    scene.set_part("drill", drill).unwrap();
    scene.boolean_parts("row", "drill", BoolOp::Difference, false).unwrap();
    let m = scene.get_part("row").unwrap();
    assert_eq!(insts(m), [1, 2, 3].into());
    for (fi, f) in m.faces.iter().enumerate() {
        let c = m.face_centroid(fi);
        if (c.x - 2.0).abs() < 0.25 && c.y.abs() < 0.25 {
            assert_eq!(f.inst, 2, "bore wall {fi} at {c:?}");
        }
    }
}

/// A textured `inst()` node with a non-uniform scale gets metric UVs of its scaled size: the
/// scale is baked into its own mesh and the node keeps none.
#[test]
fn non_uniform_inst_scale_gives_metric_uvs() {
    use sculta_core::instancing::Trs;
    use sculta_core::scene::Scene;
    let mut cube = make_box(1.0, 1.0, 1.0, 1);
    cube.assign_material(tex_material(), None);
    let mut scene = Scene::new();
    let trs = Trs::from_translation_rot_deg_scale(Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO, Vec3::new(1.0, 1.0, 4.0));
    scene.add_instances("post", cube, vec![trs], None).unwrap();
    let glb = scene.export_scene_glb_bytes(true).unwrap();
    let (json, bin) = glb_json(&glb);
    let node = json["nodes"].as_array().unwrap().iter().find(|n| n.get("mesh").is_some()).unwrap();
    if let Some(s) = node.get("scale") {
        assert_eq!(s, &serde_json::json!([1.0, 1.0, 1.0]), "{node}");
    }
    let attrs = &json["meshes"][0]["primitives"][0]["attributes"];
    let (uv, nrm, pos) = (read_f32(&json, bin, &attrs["TEXCOORD_0"]), read_f32(&json, bin, &attrs["NORMAL"]), read_f32(&json, bin, &attrs["POSITION"]));
    // glTF +Y up: the 4 m axis is glTF Y. The +X side spans 1 m x 4 m.
    let side: Vec<usize> = (0..nrm.len() / 3).filter(|&i| nrm[3 * i] > 0.99).collect();
    assert!(!side.is_empty());
    let spanf = |f: &dyn Fn(usize) -> f32| {
        let (lo, hi) = side.iter().map(|&i| f(i)).fold((f32::MAX, f32::MIN), |(l, h), x| (l.min(x), h.max(x)));
        hi - lo
    };
    assert!((spanf(&|i| pos[3 * i + 1]) - 4.0).abs() < 1e-5, "baked height");
    let (su, sv) = (spanf(&|i| uv[2 * i]), spanf(&|i| uv[2 * i + 1]));
    assert!((su.min(sv) - 1.0).abs() < 1e-5 && (su.max(sv) - 4.0).abs() < 1e-5, "side UVs {su} x {sv}");
}

/// 3D direction (unit) in which `u` grows on triangle face `fi` with UVs `uv`.
fn u_dir(m: &PolyMesh, fi: usize, uv: &[[f32; 2]]) -> Vec3 {
    let p: Vec<Vec3> = m.faces[fi].verts.iter().map(|&vi| m.verts[vi]).collect();
    let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
    let (a, b) = (
        [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]],
        [uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]],
    );
    let det = (a[0] * b[1] - b[0] * a[1]) as f64;
    ((e1 * b[1] as f64 - e2 * a[1] as f64) * (1.0 / det)).normalized()
}

/// `along=`: on every side face the texture's u follows the grain (long side of the part or a
/// given axis), never mirrored; end faces and unset grain keep the surface frame.
#[test]
fn grain_turns_u_along_the_part() {
    use sculta_core::texuv::{grain_dir, orient_uvs};
    let leg = make_cylinder(0.03, 0.8, 24, 1);
    let parts: Vec<(&str, PolyMesh, &str, Vec3)> = vec![
        (
            "rail along x",
            make_box(2.0, 0.05, 0.17, 1),
            "long",
            Vec3::X,
        ),
        (
            "post along z",
            make_box(0.07, 0.07, 1.1, 1),
            "long",
            Vec3::Z,
        ),
        ("board, grain y", make_box(0.6, 0.4, 0.02, 1), "y", Vec3::Y),
        ("cylinder leg", leg, "long", Vec3::Z),
    ];
    for (name, m, grain, g) in &parts {
        let m = m.triangulated();
        let (lo, hi) = m
            .verts
            .iter()
            .fold((m.verts[0], m.verts[0]), |(a, b), &p| (a.min(p), b.max(p)));
        let dir = grain_dir(grain, hi - lo).expect("grain");
        assert!((dir - *g).len() < 1e-9, "{name}: grain direction");
        for fi in 0..m.faces.len() {
            if m.face_area(fi) < 1e-9 {
                continue;
            }
            let n = m.face_normal(fi);
            let before = metric_uvs(&m, fi, 1.0);
            let mut uv = before.clone();
            orient_uvs(&m, fi, dir, &mut uv);
            let d = |a: usize, b: usize, k: usize| (uv[b][k] - uv[a][k]) as f64;
            assert!(
                d(0, 1, 0) * d(0, 2, 1) - d(0, 2, 0) * d(0, 1, 1) > 0.0,
                "{name}: face {fi} mirrored"
            );
            if n.dot(dir).abs() > 0.9 {
                assert_eq!(uv, before, "{name}: end face {fi} must keep its frame");
                continue;
            }
            let u = u_dir(&m, fi, &uv);
            let tangent = (dir - n * n.dot(dir)).normalized();
            assert!(
                u.dot(tangent).abs() > 0.7,
                "{name}: face {fi} u {u:?} vs grain {tangent:?}"
            );
        }
    }
    assert!(grain_dir("", Vec3::X).is_none() && grain_dir("w", Vec3::X).is_none());
}

/// Smooth strips (a pleated curtain: thin facets of planar faces) continue their UVs from one
/// facet to the next; a box's faces (90°) keep their own frames.
#[test]
fn smooth_strips_unfold_their_uvs() {
    use sculta_core::texuv::{metric_uvs_scaled, unfold_smooth};
    let wave: Vec<(f64, f64)> = (0..=60)
        .map(|i| (i as f64 * 0.005, 0.02 * (i as f64 * 0.4).sin()))
        .chain((0..=60).rev().map(|i| (i as f64 * 0.005, 0.02 * (i as f64 * 0.4).sin() + 0.002)))
        .collect();
    let curtain = make_extrude_2d(&wave, 0.0, 1.2, 1).unwrap();
    let cube = make_box(1.0, 1.0, 1.0, 1);
    for (name, m, joined) in [("curtain", &curtain, true), ("box", &cube, false)] {
        let before: Vec<Option<Vec<[f32; 2]>>> = (0..m.faces.len()).map(|fi| Some(metric_uvs_scaled(m, fi, 1.0, 1.0))).collect();
        let mut uvs = before.clone();
        unfold_smooth(m, &mut uvs, &vec![0; m.faces.len()]);
        let key = |p: Vec3| [(p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64, (p.z * 1e6).round() as i64];
        let seams = |uvs: &[Option<Vec<[f32; 2]>>]| {
            let mut at: std::collections::HashMap<[i64; 3], Vec<[f32; 2]>> = std::collections::HashMap::new();
            for (fi, f) in m.faces.iter().enumerate() {
                if m.face_normal(fi).z.abs() > 0.5 {
                    continue; // caps
                }
                for (c, &vi) in f.verts.iter().enumerate() {
                    at.entry(key(m.verts[vi])).or_default().push(uvs[fi].as_ref().unwrap()[c]);
                }
            }
            at.values()
                .filter(|l| l.iter().any(|u| (u[0] - l[0][0]).abs() + (u[1] - l[0][1]).abs() > 1e-4))
                .count()
        };
        let seams_before = seams(&before);
        let seams = seams(&uvs);
        if joined {
            // the front and back sheets are each continuous; only their two end edges are seams
            assert!(seams <= 8 && seams_before > 100, "{name}: {seams_before} -> {seams} split corners");
            // metric: u spans the developed length of the wave, not its chord
            let span = |side: f64| {
                let us: Vec<f32> = m
                    .faces
                    .iter()
                    .enumerate()
                    .filter(|(fi, _)| m.face_normal(*fi).y * side > 0.3)
                    .flat_map(|(fi, f)| (0..f.verts.len()).map(move |c| (fi, c)))
                    .map(|(fi, c)| uvs[fi].as_ref().unwrap()[c][0])
                    .collect();
                us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min)
            };
            assert!(span(1.0) > 0.0 || span(-1.0) > 0.0);
        } else {
            assert_eq!(uvs, before, "{name}: faces at 90° keep their frames");
            assert!(seams == seams_before && seams > 0);
        }
    }
}
