//! Procedural-texture language surface: `mat(..., tex=)` kwargs → `TexRef`, instance ids on
//! language-level copies (`Face.inst`), the `tex` spec topic and the GBNF grammar.

use sculta_core::{PolyMesh, Scene, TexRef, TexVal};
use sculta_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE_GBNF};
use std::collections::{BTreeSet, HashMap};

fn eval(src: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{src}\n=> {e}"));
    assert!(obs.ok, "{}", obs.text);
    s
}

fn eval_err(src: &str) -> String {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).expect_err(src)
}

fn tex_of(s: &Scene, part: &str, mat: &str) -> TexRef {
    let m = s.get_part(part).expect("part");
    let mat = m.materials.iter().find(|m| m.name == mat).unwrap_or_else(|| panic!("no material {mat}"));
    *mat.tex.clone().unwrap_or_else(|| panic!("material {} has no tex", mat.name))
}

fn num(v: f64) -> TexVal {
    TexVal::Num(v)
}
fn st(v: &str) -> TexVal {
    TexVal::Str(v.to_string())
}

/// Every face must carry the id `expect(centroid)` (0 = untagged); returns the set of ids seen.
fn check_inst(m: &PolyMesh, expect: impl Fn(sculta_core::math::Vec3) -> u32) -> BTreeSet<u32> {
    let mut seen = BTreeSet::new();
    for (fi, f) in m.faces.iter().enumerate() {
        let c = m.face_centroid(fi);
        assert_eq!(f.inst, expect(c), "face {fi} at {c:?}");
        seen.insert(f.inst);
    }
    seen
}

#[test]
fn mat_tex_kwargs_build_texref() {
    let s = eval(
        "units(\"mm\")\n\
         ORDRE = [0, 32, 15]\n\
         p = box(30, 12, 4) | mat(\"case\", color=(0.6,0.1,0.1), roughness=0.3, tex=\"case.ftex\", seed=3, variants=2, tile=600, size=512, order=\"angle\",\n\
             usure=0.4, titre='Hi', teinte=[\"#1a1a1a\", (1, 0, 0.5)], label=ORDRE)",
    );
    let t = tex_of(&s, "p", "case");
    assert_eq!(t.src, "case.ftex");
    assert_eq!((t.seed, t.variants, t.size), (3, 2, 512));
    assert!((t.tile - 0.6).abs() < 1e-6, "tile is given in script units (mm) and stored in metres: {}", t.tile);
    assert_eq!(t.order, "angle");
    // color= also reaches the .ftex, as its input `color`
    assert_eq!(
        t.set,
        vec![("color".to_string(), st("#991a1a")), ("titre".to_string(), st("Hi")), ("usure".to_string(), num(0.4))]
    );
    assert_eq!(
        t.per,
        vec![
            ("label".to_string(), vec![num(0.0), num(32.0), num(15.0)]),
            ("teinte".to_string(), vec![st("#1a1a1a"), st("#ff0080")]),
        ]
    );
    // Regular material fields are untouched by the texture kwargs.
    let m = s.get_part("p").unwrap();
    let mat = m.materials.iter().find(|m| m.name == "case").unwrap();
    assert!((mat.roughness - 0.3).abs() < 1e-6 && (mat.color[0] - 0.6).abs() < 1e-6);
}

#[test]
fn mat_tex_color_list_is_per_instance() {
    // With tex=, color=[...] gives one colour per instance; the flat colour is the first one.
    let s = eval("p = box(1,1,1) | mat(\"m\", color=[(1,0,0), (0,0.5,1,0.5)], tex=\"a.ftex\")");
    let t = tex_of(&s, "p", "m");
    assert!(t.set.is_empty(), "{:?}", t.set);
    assert_eq!(t.per, vec![("color".to_string(), vec![st("#ff0000"), st("#0080ff")])]);
    let m = s.get_part("p").unwrap();
    assert_eq!(m.materials[0].color, [1.0, 0.0, 0.0, 1.0]);
    // positional colour, and no color= at all
    let s = eval("p = box(1,1,1) | mat(\"m\", (0,1,0), tex=\"a.ftex\")");
    assert_eq!(tex_of(&s, "p", "m").set, vec![("color".to_string(), st("#00ff00"))]);
    let s = eval("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\")");
    assert!(tex_of(&s, "p", "m").set.is_empty());
    // without tex= a list of colours stays an error
    assert!(eval_err("p = box(1,1,1) | mat(\"m\", color=[(1,0,0), (0,1,0)])").contains("expected RGB"));
}

#[test]
fn mat_tex_defaults_inline_source_and_functional_form() {
    // Inline source (contains '='): `\n` typed in the script separates .ftex lines.
    let s = eval("felt = box(1.6, 0.96, 0.003) | mat(\"tapis\", tex=\"size 1024\\nbase = rgb(0.05,0.35,0.12)\")");
    let t = tex_of(&s, "felt", "tapis");
    assert_eq!(t.src, "size 1024\nbase = rgb(0.05,0.35,0.12)");
    assert_eq!(t, TexRef { src: t.src.clone(), ..TexRef::default() });

    // A path keeps its backslashes; metres by default; functional mat(mesh, ...) form.
    let s = eval("b = box(1, 1, 1)\nplank = mat(b, \"oak\", tex='tex\\new.ftex', tile=0.6, on=true)");
    let t = tex_of(&s, "plank", "oak");
    assert_eq!(t.src, "tex\\new.ftex");
    assert!((t.tile - 0.6).abs() < 1e-6);
    assert_eq!(t.set, vec![("on".to_string(), num(1.0))]);

    // No tex= → no TexRef.
    let s = eval("p = box(1, 1, 1) | mat(\"plain\", color=(1,0,0))");
    assert!(s.get_part("p").unwrap().materials.iter().all(|m| m.tex.is_none()));
}

#[test]
fn mat_texture_kwarg_errors() {
    // Without tex=, unknown kwargs stay an error (texture kwargs included).
    let e = eval_err("p = box(1,1,1) | mat(\"m\", usure=0.4)");
    assert!(e.contains("unknown keyword argument 'usure'"), "{e}");
    let e = eval_err("p = box(1,1,1) | mat(\"m\", seed=3)");
    assert!(e.contains("unknown keyword argument 'seed'") && e.contains("tex"), "{e}");
    let e = eval_err("p = box(1,1,1) | mat(\"m\", colour=(1,0,0))");
    assert!(e.contains("did you mean 'color'"), "{e}");

    for (src, needle) in [
        ("mat(\"m\", tex=3)", "tex= expects a .ftex path or inline source"),
        ("mat(\"m\", tex=\"\")", "tex= expects"),
        ("mat(\"m\", tex=\"a.ftex\", tile=0)", "tile=0 must be a positive length"),
        ("mat(\"m\", tex=\"a.ftex\", seed=1.5)", "seed="),
        ("mat(\"m\", tex=\"a.ftex\", size=4)", "size=4 out of range"),
        ("mat(\"m\", tex=\"a.ftex\", variants=0)", "variants=0 out of range"),
        ("mat(\"m\", tex=\"a.ftex\", order=3)", "order= expects a string"),
        ("mat(\"m\", tex=\"a.ftex\", label=[])", "texture param 'label' is an empty list"),
        ("mat(\"m\", tex=\"a.ftex\", label=[[1,2]])", "texture param 'label' expects"),
        ("mat(\"m\", tex=\"a.ftex\", shape=box(1,1,1))", "texture param 'shape' expects"),
        ("mat(\"m\", tex=\"a.ftex\", layout=\"front\")", "layout=\"front\": use"),
        ("mat(\"m\", tex=\"a.ftex\", edge=3)", "edge= expects a colour"),
    ] {
        let e = eval_err(&format!("p = box(1,1,1) | {src}"));
        assert!(e.contains(needle), "{src}: {e}");
    }
}

#[test]
fn mat_detail_kwargs_are_not_params() {
    let s = eval("units(\"mm\")\np = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", detail=\"d.ftex\", detail_tile=80, usure=1)");
    let t = tex_of(&s, "p", "m");
    assert_eq!(t.detail, "d.ftex");
    assert!((t.detail_tile - 0.08).abs() < 1e-6, "detail_tile is in script units, stored in metres: {}", t.detail_tile);
    assert_eq!(t.set, vec![("usure".to_string(), num(1.0))]);
    assert!(!t.shift);
    assert!(tex_of(&eval("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", shift=1)"), "p", "m").shift);
    assert!(eval_err("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", detail_tile=0.1)").contains("needs detail="));
    assert!(eval_err("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", detail=\"d.ftex\", detail_tile=0)").contains("positive"));
}

#[test]
fn mat_tex_layout_and_edge_are_not_params() {
    let s = eval("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", layout=\"top, sides\", edge=(0, 1, 0), usure=1)");
    let t = tex_of(&s, "p", "m");
    assert_eq!((t.layout.as_str(), t.edge.as_str()), ("top, sides", "#00ff00"));
    assert_eq!(t.set, vec![("usure".to_string(), num(1.0))]);
    let s = eval("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", layout=\"all\", edge=\"#123456\")");
    assert_eq!(tex_of(&s, "p", "m").edge, "#123456");
}

#[test]
fn add_at_list_tags_copies_in_order() {
    let s = eval("p = box(1,1,1) | add(box(0.2,0.2,0.2), at=[(2,0,0),(4,0,0),(6,0,0)])");
    let m = s.get_part("p").unwrap();
    let seen = check_inst(m, |c| if c.x < 1.0 { 0 } else { (c.x / 2.0).round() as u32 });
    assert_eq!(seen, BTreeSet::from([0, 1, 2, 3]));

    // Copies fused with the base (overlapping booleans) keep their ids on their own faces.
    let s = eval("p = box(8,1,1) | add(box(0.4,0.4,0.4), at=[(-3,0,0.6),(0,0,0.6),(3,0,0.6)])");
    let m = s.get_part("p").unwrap();
    let mut seen = BTreeSet::new();
    for (fi, f) in m.faces.iter().enumerate() {
        let c = m.face_centroid(fi);
        if c.z > 0.5 + 1e-6 {
            assert_eq!(f.inst, ((c.x + 3.0) / 3.0).round() as u32 + 1, "boss face {fi} at {c:?}");
            seen.insert(f.inst);
        }
    }
    assert_eq!(seen, BTreeSet::from([1, 2, 3]));

    // cut(at=[...]) tools leave no instance ids; a single placement is not a copy set.
    let s = eval("p = box(8,1,1) | cut(cyl(0.2, 2), at=[(-2,0,0),(2,0,0)]) | add(box(0.2,0.2,0.2), at=(0,3,0))");
    assert_eq!(s.get_part("p").unwrap().max_inst(), 0);
}

#[test]
fn nested_copies_number_row_major() {
    // Inner: 2 copies along x (ids 1,2). Outer: 3 copies along y → id = outer*2 + inner + 1.
    let s = eval(
        "_row = box(0.2,0.2,0.2, at=[(0,0,0),(1,0,0)])\n\
         p = box(1,1,1) | add(_row, at=[(3,0,0),(3,2,0),(3,4,0)])",
    );
    let m = s.get_part("p").unwrap();
    let seen = check_inst(m, |c| {
        if c.x < 2.0 {
            0
        } else {
            let (outer, inner) = ((c.y / 2.0).round() as u32, (c.x - 3.0).round() as u32);
            outer * 2 + inner + 1
        }
    });
    assert_eq!(seen, (0..=6).collect::<BTreeSet<u32>>());
}

#[test]
fn add_list_gives_each_mesh_its_own_ids() {
    // Rows a (ids 1,2 along x at y=0) and b (ids 1,2 at y=2): add([a, b]) numbers like
    // add(a) | add(b): a keeps 1,2 and b continues with 3,4.
    let rows = "_a = box(0.2,0.2,0.2, at=[(3,0,0),(4,0,0)])\n_b = box(0.2,0.2,0.2, at=[(3,2,0),(4,2,0)])\n";
    let id = |c: sculta_core::math::Vec3| if c.x < 2.0 { 0 } else { (c.x - 3.0).round() as u32 + 1 + if c.y > 1.0 { 2 } else { 0 } };
    for body in ["p = box(1,1,1) | add([_a, _b])", "p = box(1,1,1) | add(_a) | add(_b)"] {
        let s = eval(&format!("{rows}{body}"));
        assert_eq!(check_inst(s.get_part("p").unwrap(), id), (0..=4).collect::<BTreeSet<u32>>(), "{body}");
    }
    // A list copied by at=[...]: each copy holds both meshes, ids a 1-2, b 3-4, then 5-8.
    let s = eval(&format!("{rows}p = box(1,1,1) | add([_a, _b], at=[(0,0,0),(0,4,0)])"));
    let seen = check_inst(s.get_part("p").unwrap(), |c| if c.x < 2.0 { 0 } else { if c.y > 3.0 { id(c - sculta_core::math::Vec3::new(0.0, 4.0, 0.0)) + 4 } else { id(c) } });
    assert_eq!(seen, (0..=8).collect::<BTreeSet<u32>>());
}

#[test]
fn compact_add_at_list_tags_copies() {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Compact, "new p box 1 1 1\nadd p box .2 .2 .2 @ 2 0 0, 4 0 0, 6 0 0").unwrap();
    let m = s.get_part("p").unwrap();
    let seen = check_inst(m, |c| if c.x < 1.0 { 0 } else { (c.x / 2.0).round() as u32 });
    assert_eq!(seen, BTreeSet::from([0, 1, 2, 3]));
}

#[test]
fn linear_and_radial_patterns_tag_copies_in_order() {
    let s = eval("p = box(0.2,0.2,0.2) | array(4, (2,0,0))");
    let m = s.get_part("p").unwrap();
    let seen = check_inst(m, |c| (c.x / 2.0).round() as u32 + 1);
    assert_eq!(seen, (1..=4).collect::<BTreeSet<u32>>());

    // 37 pockets of a roulette wheel: ids 1..37 in angular order (copy k at k*360/37 deg).
    let s = eval("p = box(0.2,0.2,0.2) | radial(37, r=5)");
    let m = s.get_part("p").unwrap();
    let step = std::f64::consts::TAU / 37.0;
    let seen = check_inst(m, |c| (c.y.atan2(c.x).rem_euclid(std::f64::consts::TAU) / step).round() as u32 % 37 + 1);
    assert_eq!(seen, (1..=37).collect::<BTreeSet<u32>>());
}

#[test]
fn tex_topic_is_served_and_listed() {
    let t = spec_topic("tex").unwrap();
    for needle in ["tex=", "seed=", "tile", "order=", "k % len", "row-major", "sculta tex --spec", "param"] {
        assert!(t.contains(needle), "tex topic should mention `{needle}`");
    }
    assert!(t.len() < 1700, "tex topic must stay compact (~350 o200k tokens), got {} bytes", t.len());
    assert!(sculta_lang::SPEC_PIPE.contains("tex(mat tex=)"), "base spec lists the tex topic");
    let err = spec_topic("nope").unwrap_err();
    assert!(err.contains("scene, tex"), "{err}");
}

// ---------------------------------------------------------------------------------------------
// Minimal GBNF interpreter (literals, char classes, groups, ? * +, alternation, rule refs): enough
// to check that texture scripts are derivable from grammar/sculta_pipe.gbnf.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum G {
    Lit(Vec<char>),
    Class(bool, Vec<(char, char)>),
    Ref(String),
    Seq(Vec<G>),
    Alt(Vec<G>),
    Rep(Box<G>, usize, usize),
}

struct GbnfParser {
    c: Vec<char>,
    i: usize,
}

impl GbnfParser {
    fn ws(&mut self) {
        while self.i < self.c.len() && self.c[self.i].is_whitespace() {
            self.i += 1;
        }
    }
    fn esc(&mut self) -> char {
        let ch = self.c[self.i];
        self.i += 1;
        if ch != '\\' {
            return ch;
        }
        let e = self.c[self.i];
        self.i += 1;
        match e {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            other => other,
        }
    }
    fn alt(&mut self) -> G {
        let mut alts = vec![self.seq()];
        loop {
            self.ws();
            if self.i < self.c.len() && self.c[self.i] == '|' {
                self.i += 1;
                alts.push(self.seq());
            } else {
                break;
            }
        }
        if alts.len() == 1 { alts.remove(0) } else { G::Alt(alts) }
    }
    fn seq(&mut self) -> G {
        let mut items = Vec::new();
        loop {
            self.ws();
            if self.i >= self.c.len() || matches!(self.c[self.i], '|' | ')') {
                break;
            }
            let mut item = match self.c[self.i] {
                '"' => {
                    self.i += 1;
                    let mut lit = Vec::new();
                    while self.c[self.i] != '"' {
                        lit.push(self.esc());
                    }
                    self.i += 1;
                    G::Lit(lit)
                }
                '[' => {
                    self.i += 1;
                    let neg = self.c[self.i] == '^';
                    if neg {
                        self.i += 1;
                    }
                    let mut ranges = Vec::new();
                    while self.c[self.i] != ']' {
                        let lo = self.esc();
                        if self.c[self.i] == '-' && self.c[self.i + 1] != ']' {
                            self.i += 1;
                            let hi = self.esc();
                            ranges.push((lo, hi));
                        } else {
                            ranges.push((lo, lo));
                        }
                    }
                    self.i += 1;
                    G::Class(neg, ranges)
                }
                '(' => {
                    self.i += 1;
                    let g = self.alt();
                    self.ws();
                    assert_eq!(self.c[self.i], ')');
                    self.i += 1;
                    g
                }
                _ => {
                    let start = self.i;
                    while self.i < self.c.len() && (self.c[self.i].is_ascii_alphanumeric() || self.c[self.i] == '-' || self.c[self.i] == '_') {
                        self.i += 1;
                    }
                    assert!(self.i > start, "unexpected GBNF char {:?}", self.c[self.i]);
                    G::Ref(self.c[start..self.i].iter().collect())
                }
            };
            while self.i < self.c.len() && matches!(self.c[self.i], '?' | '*' | '+') {
                let (lo, hi) = match self.c[self.i] {
                    '?' => (0, 1),
                    '*' => (0, usize::MAX),
                    _ => (1, usize::MAX),
                };
                self.i += 1;
                item = G::Rep(Box::new(item), lo, hi);
            }
            items.push(item);
        }
        if items.len() == 1 { items.remove(0) } else { G::Seq(items) }
    }
}

struct Gbnf {
    rules: HashMap<String, G>,
}

impl Gbnf {
    fn parse(src: &str) -> Self {
        // Join continuation lines (rule bodies spanning several lines), drop comment lines.
        let mut defs: Vec<String> = Vec::new();
        for line in src.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            if line.contains("::=") {
                defs.push(line.to_string());
            } else {
                defs.last_mut().expect("rule before continuation").push_str(line);
            }
        }
        let mut rules = HashMap::new();
        for d in defs {
            let (name, body) = d.split_once("::=").expect("rule");
            let mut p = GbnfParser { c: body.chars().collect(), i: 0 };
            let g = p.alt();
            p.ws();
            assert_eq!(p.i, p.c.len(), "trailing GBNF in rule {name}");
            rules.insert(name.trim().to_string(), g);
        }
        Self { rules }
    }

    fn m(&self, g: &G, s: &[char], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
        match g {
            G::Lit(l) => s[i..].starts_with(l) && k(i + l.len()),
            G::Class(neg, ranges) => {
                i < s.len() && (ranges.iter().any(|&(lo, hi)| lo <= s[i] && s[i] <= hi) != *neg) && k(i + 1)
            }
            G::Ref(name) => self.m(&self.rules[name], s, i, k),
            G::Alt(alts) => alts.iter().any(|a| self.m(a, s, i, k)),
            G::Seq(items) => self.seq(items, s, i, k),
            G::Rep(inner, lo, hi) => self.rep(inner, *lo, *hi, s, i, k),
        }
    }
    fn seq(&self, items: &[G], s: &[char], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
        match items.split_first() {
            None => k(i),
            Some((first, rest)) => self.m(first, s, i, &mut |j| self.seq(rest, s, j, k)),
        }
    }
    fn rep(&self, inner: &G, lo: usize, hi: usize, s: &[char], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
        // Greedy with backtracking; an iteration must consume input (no empty loops).
        if hi > 0 && self.m(inner, s, i, &mut |j| j > i && self.rep(inner, lo.saturating_sub(1), hi.saturating_sub(1), s, j, k)) {
            return true;
        }
        lo == 0 && k(i)
    }
    fn accepts(&self, src: &str) -> bool {
        let s: Vec<char> = src.chars().collect();
        self.m(&self.rules["root"], &s, 0, &mut |j| j == s.len())
    }
}

#[test]
fn gbnf_accepts_texture_scripts() {
    let g = Gbnf::parse(SPEC_PIPE_GBNF);
    // Sanity of the interpreter itself on pre-existing syntax.
    assert!(g.accepts("a = box(1, 2, 3) | bevel(all, 0.1)\nb = cyl(1, 2, at=[(i, 0, 0) for i in range(3)])"));
    assert!(!g.accepts("a = box(1, 2"));
    assert!(!g.accepts("a = \"unterminated"));

    let scripts = [
        "p = box(1,1,1) | mat(\"x\", tex=\"...\", teinte=[\"#111\",\"#b00\"], label=[0,32])",
        "felt = box(1.6, 0.96, 0.003) | mat(\"tapis\", tex=\"size 1024\\nbase = rgb(0.05,0.35,0.12)\")",
        "units(\"mm\")\nORDRE = [0, 32, 15]\ncase = box(30, 12, 4) | add(box(1,1,1), at=[(i*2, 0, 4) for i in range(37)])\n  | mat(\"case\", color=(0.6,0.1,0.1), tex=\"case.ftex\", seed=3, tile=600, order='angle', teinte=[(1,0,0), \"#b3121b\"], label=ORDRE)",
    ];
    for src in scripts {
        assert!(g.accepts(src), "GBNF rejects: {src}");
        // ...and the evaluator agrees with the grammar.
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{src}\n=> {e}"));
    }
}

#[test]
fn cut_tools_do_not_leak_instance_ids() {
    // Tagged tools (prim at=[...], radial) must not leave ids on the cut walls: a later copy set
    // of the part would otherwise get a stride > 1 and misaligned per-instance lists.
    for tool in ["cyl(0.2, 2, at=[(-2,0,0),(2,0,0)])", "cyl(0.1, 2) | radial(6, r=0.3)"] {
        let s = eval(&format!("_p = box(8,1,1) | cut({tool})\nq = box(1,1,1) | add(_p, at=[(0,3,0),(0,6,0),(0,9,0)])"));
        let m = s.get_part("q").unwrap();
        let seen = check_inst(m, |c| if c.y < 1.5 { 0 } else { (c.y / 3.0).round() as u32 });
        assert_eq!(seen, BTreeSet::from([0, 1, 2, 3]), "{tool}");
    }
    let s = eval("p = box(8,1,1) | intersect(box(1,1,1, at=[(-2,0,0),(2,0,0)]))");
    assert_eq!(s.get_part("p").unwrap().max_inst(), 0);
}

#[test]
fn cut_walls_keep_the_id_of_the_copy_they_bound() {
    // A cut through copy 2 of an array: the bore walls belong to copy 2, no face is left at 0.
    for src in [
        "p = box(1,1,1) | array(3, step=(2,0,0)) | cut(cyl(0.2, 3, at=(2,0,0)))",
        "p = box(1,1,1) | array(3, step=(2,0,0)) | intersect(box(5.5,0.8,0.8, at=(2,0,0)))",
    ] {
        let s = eval(src);
        let m = s.get_part("p").unwrap();
        let seen = check_inst(m, |c| (c.x / 2.0).round() as u32 + 1);
        assert_eq!(seen, BTreeSet::from([1, 2, 3]), "{src}");
    }
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Compact, "new p box 1 1 1\nadd p box 1 1 1 @ 2 0 0, 4 0 0\nsub p cyl .2 3 @ 2 0 0").unwrap();
    let m = s.get_part("p").unwrap();
    // Copies at x=2, 4 are ids 1, 2; the base box at x=0 stays untagged.
    let seen = check_inst(m, |c| if c.x < 1.0 { 0 } else { (c.x / 2.0).round() as u32 });
    assert_eq!(seen, BTreeSet::from([0, 1, 2]));
}

#[test]
fn added_copies_number_after_the_target_copies() {
    // The target already numbers 3 copies: added copies continue at 4, 5.
    let s = eval("p = box(1,1,1) | array(3, step=(2,0,0)) | add(box(0.5,0.5,0.5), at=[(0,3,0),(2,3,0)])");
    let m = s.get_part("p").unwrap();
    let seen = check_inst(m, |c| if c.y > 2.0 { (c.x / 2.0).round() as u32 + 4 } else { (c.x / 2.0).round() as u32 + 1 });
    assert_eq!(seen, BTreeSet::from([1, 2, 3, 4, 5]));
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Compact, "new p box 1 1 1\nadd p box 1 1 1 @ 2 0 0, 4 0 0\nadd p box .5 .5 .5 @ 0 3 0, 2 3 0").unwrap();
    let m = s.get_part("p").unwrap();
    let seen = check_inst(m, |c| if c.y > 2.0 { (c.x / 2.0).round() as u32 + 3 } else if c.x < 1.0 { 0 } else { (c.x / 2.0).round() as u32 });
    assert_eq!(seen, BTreeSet::from([0, 1, 2, 3, 4]));
}

#[test]
fn mat_tex_tuple_param_is_one_colour() {
    // A literal (r,g,b) tuple is one colour; a [..] list of numbers stays per instance.
    let s = eval("p = box(1,1,1) | mat(\"m\", tex=\"a.ftex\", tint=(0,0,1), wear=[0.2, 0.5, 0.8], edge_tint=(1, 0.5, 0, 1))");
    let t = tex_of(&s, "p", "m");
    assert_eq!(t.set, vec![("edge_tint".to_string(), st("#ff8000")), ("tint".to_string(), st("#0000ff"))]);
    assert_eq!(t.per, vec![("wear".to_string(), vec![num(0.2), num(0.5), num(0.8)])]);
}

/// docs/how-to/textures.md "UV frames of round faces": `axis=x` / `axis=y` are the upright part
/// turned by `rot(0, 90, 0)` / `rot(90, 0, 0)`, so their texture frame is that rotated frame.
#[test]
fn axis_x_y_round_faces_are_the_rotated_upright_frame() {
    for (axis, rot) in [("x", "0, 90, 0"), ("y", "90, 0, 0")] {
        for prim in ["cyl(1, 2, segs=16", "cone(1, 0.5, 2, segs=16"] {
            let s = eval(&format!("a = {prim}, axis=\"{axis}\")\nb = {prim}) | rot({rot})"));
            let (a, b) = (s.get_part("a").expect("a"), s.get_part("b").expect("b"));
            assert_eq!(a.surfaces.len(), b.surfaces.len(), "{prim} axis={axis}");
            for (sa, sb) in a.surfaces.iter().zip(&b.surfaces) {
                let (da, db) = (format!("{sa:?}"), format!("{sb:?}"));
                assert_eq!(da, db, "{prim} axis={axis}");
            }
        }
    }
}

#[test]
fn four_seams_joined_round_a_bag_keep_their_uvs_along_the_thread() {
    // four stitched seams, one per corner of a bag, joined in one list: the last one sits inside
    // the box of the first three but touches none of them; it was rebuilt by the boolean kernel
    // with every other seam, and the stitches drawn along `uv.x` ran around the thread instead
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "def piq(sx, sy) = tube([(sx*0.17, sy*(0.03 + 0.07*sin((0.02 + 0.22*i/27)*6)), 0.02 + 0.22*i/27) for i in range(28)], r=0.0009)\n\
         a = union([piq(-1, -1), piq(-1, 1), piq(1, -1), piq(1, 1)])",
    )
    .expect("seams build");
    let m = s.get_part("a").unwrap();
    let with_uvs = m.faces.iter().filter(|f| f.uvs.len() == f.verts.len()).count();
    assert!(with_uvs * 10 >= m.faces.len() * 9, "{with_uvs} of {} faces keep their UVs", m.faces.len());
}
