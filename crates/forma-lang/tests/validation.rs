//! Input validation of both dialects: nothing the user typed may be dropped silently.
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};

fn pipe_err(src: &str) -> String {
    let mut s = Scene::new();
    s.strict_manifold = true;
    match eval_script(&mut s, Dialect::Pipe, src) {
        Ok(_) => panic!("expected an error for: {src}"),
        Err(e) => e,
    }
}

fn compact_err(src: &str) -> String {
    let mut s = Scene::new();
    s.strict_manifold = true;
    match eval_script(&mut s, Dialect::Compact, src) {
        Ok(_) => panic!("expected an error for: {src}"),
        Err(e) => e,
    }
}

#[test]
fn pipe_rejects_extra_positional_arguments() {
    for src in [
        "p = box(1,1,1,1,1)",
        "p = sphere(1,2,3,4,5)",
        "p = torus(2,0.5,16,9)",
        "p = box(1,1,1) | move(1,2,3,4)",
        "p = box(1,1,1) | scale(1,1,1,5)",
        "p = box(1,1,1) | rot(1,2,3,4)",
        "p = box(1,1,1) | shell(0.1, true, 0.3)",
        "p = box(1,1,1) | inset(top, 0.1, 0.2, 0.3)",
        "p = box(1,1,1) | subsurf(1,false,3)",
        "p = box(1,1,1) | decimate(0.5, 3, 4)",
        "p = box(1,1,1) | cut(box(0.5,0.5,2), box(0.2,0.2,3))",
        "p = move(box(1,1,1), 1, 2, 3, 4)",
    ] {
        let e = pipe_err(src);
        assert!(e.contains("positional argument"), "{src} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
    // The message names the command and lists what it accepts.
    let e = pipe_err("p = box(1,1,1) | shell(0.1, true, 0.3)");
    assert!(e.contains("shell()") && e.contains("at most 2") && e.contains("open_top"), "{e}");
}

#[test]
fn pipe_valid_forms_from_the_spec_evaluate() {
    for src in [
        "p = box(1,2,3)",
        "p = box(2)",
        "p = cyl(1,2,16)",
        "p = cyl(1,2,segs=6,axis=x)",
        "p = cone(1,0.5,2)",
        "p = sphere(1)",
        "p = torus(2,0.5)",
        "p = pipe(1,0.8,2)",
        "p = revolve([(0,0),(1,0),(0.5,1),(0,1)], segs=32)",
        "p = tube([(0,0,0),(1,0,0),(1,1,0)], r=0.08)",
        "p = extrude2d([(0,0),(1,0),(1,1),(0,1)], 0, 1)",
        "p = box(1,1,1) | move(1,2,3) | rot(0,0,45) | scale(2,2,2)",
        "p = box(1,1,1) | move((1,2,3))",
        "p = box(1,1,1) | shell(0.1, open_top=true)",
        "p = box(2,2,1) | inset(top, 0.2, depth=-0.2)",
        "p = box(2,2,1) | extrude(top, 0.5)",
        "p = box(1,1,1) | bevel(vertical, 0.1, segs=2)",
        "p = box(1,1,1) | mirror(x)",
        "p = box(1,1,1) | array(3, (2,0,0))",
        "p = box(1,1,1) | radial(4, r=2)",
        "p = box(1,1,1) | align(z, min, 0)",
        "p = box(2,2,2) | cut(cyl(0.5,3))",
        "p = cut(box(2,2,2), cyl(0.5,3))",
        "p = box(1,1,1) | subsurf(1)",
        "p = box(1,1,1) | mat(\"steel\", color=(0.5,0.5,0.5))",
        "p = text3d(\"AB-12\", height=0.5, depth=0.1)",
    ] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, src) {
            panic!("valid script rejected: {src} -> {e}");
        }
    }
}

#[test]
fn pipe_unknown_names_get_a_suggestion_and_the_accepted_list() {
    let e = pipe_err("p = bx(1,1,1)");
    assert!(e.contains("unknown function 'bx'") && e.contains("did you mean 'box'") && e.contains("accepted:"), "{e}");
    let e = pipe_err("p = box(1,1,1) | bevell(all, 0.1)");
    assert!(e.contains("unknown pipeline op 'bevell'") && e.contains("did you mean 'bevel'"), "{e}");
    assert!(e.contains("accepted:") && e.contains("bevel") && e.lines().count() == 1, "{e}");
    let e = pipe_err("p = box(1,1,1, foo=3)");
    assert!(e.contains("box()") && e.contains("unknown keyword argument 'foo'") && e.contains("valid:"), "{e}");
    let e = pipe_err("p = box(\"a\",1,1)");
    assert!(e.contains("box()") && e.contains("expected number"), "{e}");
    let e = pipe_err("p = cyl(1)");
    assert!(e.contains("cyl()") && e.contains("missing argument 'h'"), "{e}");
}

#[test]
fn pipe_surfaces_kernel_refusals_by_operation_name() {
    assert!(pipe_err("p = text3d(\"A\u{e7}\", height=0.5, depth=0.1)").contains("text3d: unsupported character"));
    assert!(pipe_err("p = revolve([(0,0),(1,0),(-0.5,1),(0,1)])").contains("negative radius"));
    assert!(pipe_err("p = box(2,2,1) | inset(top, 5)").contains("does not fit"));
    assert!(pipe_err("p = box(2,2,1) | inset(top, 0)").contains("inset: amount"));
    assert!(pipe_err("p = box(2,2,1) | extrude(top, -2)").contains("extrude:"));
    assert!(pipe_err("p = tube([(0,0,0),(1,0,0),(0,0.05,0)], r=0.2)").contains("tube:"));
    assert!(pipe_err("p = box(2,2,2) | cut(box(3,3,3))").contains("empty result"));
}

#[test]
fn pipe_radial_rejects_an_axis_that_is_not_a_letter() {
    // radial(axis=) used to read any value that is not a string, and "", as z. A bare x, y or z
    // that names a variable or part is that value, so the message says what it got.
    for (src, needle) in [
        ("p = box(1,1,1) | radial(4, r=2, axis=5)", "line 1: | radial(): invalid axis: got 5, not x, y or z"),
        ("p = box(1,1,1) | pattern_radial(4, r=2, axis=(1,0,0))", "pattern_radial(): invalid axis: got a list"),
        ("p = box(1,1,1) | radial(4, r=2, axis=true)", "radial(): invalid axis: got true"),
        ("p = box(1,1,1) | radial(4, r=2, axis=\"\")", "radial(): invalid axis '' (use x, y, z)"),
        (
            "z = 2\np = box(1,1,1) | radial(4, r=2, axis=z)",
            "line 2: | radial(): invalid axis: got 2, not x, y or z (quote the axis if a variable or part has that name)",
        ),
        ("x = box(1,1,1)\np = box(1,1,1) | radial(4, r=2, axis=x)", "radial(): invalid axis: got a mesh"),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
}

#[test]
fn pipe_deform_rejects_an_axis_that_is_not_a_letter() {
    // deform(axis=) did the same. Its 2nd positional argument is the axis, so deform("bend", 60)
    // used to drop the 60 and bend 45 degrees around z.
    for (src, needle) in [
        ("p = box(0.4,0.4,3) | deform(\"bend\", axis=5, angle=60)", "line 1: | deform(): invalid axis: got 5, not x, y or z"),
        ("p = box(0.4,0.4,3) | deform(\"bend\", 60)", "deform(): invalid axis: got 60"),
        ("p = box(0.4,0.4,3) | deform(\"twist\", axis=(1,0,0))", "deform(): invalid axis: got a list"),
        ("p = box(0.4,0.4,3) | deform(\"taper\", axis=\"\")", "deform(): invalid axis '' (use x, y, z)"),
        ("x = 1\np = box(0.4,0.4,3) | deform(\"bend\", axis=x)", "line 2: | deform(): invalid axis: got 1, not x, y or z"),
        ("p = box(2,0.4,0.4) | deform(\"curve\", path=[(0,0,0),(2,0,0)], axis=5)", "deform(): invalid axis: got 5"),
        ("p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], true)", "deform(): invalid axis: got true"),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
}

#[test]
fn pipe_deform_rejects_an_unknown_axis_letter() {
    // radial, mirror and align already refused a letter other than x, y or z; deform bent,
    // twisted, tapered and warped along z instead.
    for src in [
        "p = box(0.4,0.4,3) | deform(\"bend\", axis=\"q\", angle=60)",
        "p = box(0.4,0.4,3) | deform(\"twist\", \"q\", 90)",
        "p = box(0.4,0.4,3) | deform(\"taper\", axis=\"q\", factor=-0.5)",
        "p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], \"q\")",
        "p = box(2,0.4,0.4) | deform(\"curve\", path=[(0,0,0),(2,0,0)], axis=\"q\")",
    ] {
        let e = pipe_err(src);
        assert!(e.contains("line 1: | deform(): invalid deform axis 'q' (use x, y, z)"), "{src} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
}

#[test]
fn valid_radial_and_deform_axes_still_orient_the_part() {
    // radial(4, r=2) of a unit cube spans 5 x 5 across its axis and 1 along it. Twisting a
    // 0.4 x 0.4 bar 90 degrees turns its ends 45 degrees each way, so it is 0.4*sqrt(2) across
    // and keeps its length. A curve warp of such a bar along a straight path as long as the bar
    // leaves its size as it was. Axes take either case and, as in mirror and align, only their
    // first letter counts.
    let d = 0.4 * 2f64.sqrt();
    for (src, want) in [
        ("p = box(1,1,1) | radial(4, r=2)", [5.0, 5.0, 1.0]),
        ("p = box(1,1,1) | radial(4, r=2, axis=x)", [1.0, 5.0, 5.0]),
        ("p = box(1,1,1) | radial(4, r=2, axis=\"Y\")", [5.0, 1.0, 5.0]),
        ("p = box(1,1,1) | pattern_radial(4, 2, axis=\"xq\")", [1.0, 5.0, 5.0]),
        ("p = box(0.4,0.4,3) | deform(\"twist\", angle=90)", [d, d, 3.0]),
        ("p = box(3,0.4,0.4) | deform(\"twist\", axis=x, angle=90)", [3.0, d, d]),
        ("p = box(0.4,3,0.4) | deform(\"twist\", \"Y\", 90)", [d, 3.0, d]),
        ("p = box(3,0.4,0.4) | deform(\"twist\", axis=\"xq\", angle=90)", [3.0, d, d]),
        ("p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], \"x\")", [2.0, 0.4, 0.4]),
        ("p = box(0.4,2,0.4) | deform(\"curve\", path=[(0,0,0),(0,2,0)], axis=y)", [0.4, 2.0, 0.4]),
        ("p = box(0.4,0.4,2) | deform(\"curve\", path=[(0,0,0),(0,0,2)])", [0.4, 0.4, 2.0]),
    ] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, src) {
            panic!("valid script rejected: {src} -> {e}");
        }
        let got = forma_core::MeshInvariants::compute(s.get_part("p").unwrap()).size;
        assert!((0..3).all(|i| (got[i] - want[i]).abs() < 1e-9), "{src} -> size {got:?}, want {want:?}");
    }
}

#[test]
fn compact_rejects_trailing_tokens_and_bad_enums() {
    for (src, needle) in [
        ("new a box 1 1 1\nmov a 1 2 3 4", "mov: unexpected trailing token '4'"),
        ("new a box 1 1 1\nscl a 1 2 3 4", "scl: unexpected trailing token"),
        ("new a box 1 1 1\nshl a 0.1 open extra", "shl: unexpected trailing token 'extra'"),
        ("new a box 1 1 1\nshl a 0.1 opn", "shl: expected open or closed"),
        ("new a box 1 1 1\nins a top 0.1 0.1 9", "ins: unexpected trailing token"),
        ("new a box 1 1 1\nsubdiv a 1 2", "subdiv: unexpected trailing token"),
        ("new a box 1 1 1\nsubdiv a -1", "subdiv: n must be a whole number"),
        ("new a box 1 1 1\nbev a all 0.1 2.5", "bev: segs must be a whole number"),
        ("new a box 1 1 1\nmir a xyz", "mir: invalid axis 'xyz'"),
        ("new a box 1 1 1\nmir a x y", "mir: unexpected trailing token"),
        ("new a box 1 1 1\nz0 a 1 2", "z0: unexpected trailing token"),
        ("new a box 1 1 1\nundo now", "undo: unexpected trailing token"),
        ("new a box 1 1 1 9", "unexpected trailing token '9'"),
        ("frob a 1", "unknown command 'frob' (accepted:"),
        ("new a bx 1 1 1", "unknown primitive 'bx'"),
    ] {
        let e = compact_err(src);
        assert!(e.contains(needle), "{src:?} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Compact, "new a box 2 2 1\nmov a 1 2 3\nshl a 0.1 closed\nmir a x").unwrap();
}

#[test]
fn pipe_count_arguments_must_be_whole_and_non_negative() {
    for src in [
        "p = cyl(1,1,segs=-5)",
        "p = cyl(1,1,segs=12.5)",
        "p = cyl(1,1,12.5)",
        "p = box(1,1,1) | subsurf(-1)",
        "p = box(1,1,1) | subsurf(1.5)",
        "p = box(1,1,1) | array(2.5,(2,0,0))",
        "p = box(1,1,1) | radial(-2)",
        "p = box(1,1,1) | bevel(vertical, 0.1, segs=-3)",
        "p = box(1,1,1) | bevel(vertical, 0.1, segs=2.5)",
    ] {
        let e = pipe_err(src);
        assert!(e.contains("whole numbers"), "{src} -> {e}");
    }
}

#[test]
fn pipe_spec_kwargs_extrude2d_z0_and_readable_syntax_errors() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    // SPEC_PIPE short kwarg aliases must evaluate cleanly.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "b = thread(r0=0.3, r1=0.4, pitch=0.15, turns=4)\nsection(p=b, z=0.0)\ndel(tag=\"b\")",
    )
    .unwrap();
    assert!(s.part_names().is_empty());

    // extrude2d(z0=..., z1=...) respects extrusion bounds without double-shifting Z.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "e = extrude2d([(0,0),(1,0),(1,1),(0,1)], z0=5, z1=2)",
    )
    .unwrap();
    let bb = s.get_part("e").unwrap().aabb();
    assert!((bb.min.z - 2.0).abs() < 1e-9 && (bb.max.z - 5.0).abs() < 1e-9, "bbox={bb:?}");

    // Parser syntax errors use readable token descriptions, not internal enum names.
    let err = pipe_err("a = box(1, 1");
    assert!(err.contains("expected ')'") && err.contains("end of input"), "err={err}");
}
