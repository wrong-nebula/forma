//! MaterialX 1.39 document: one nodegraph, an `open_pbr_surface` material and a
//! `standard_surface` fallback material sharing it, and a displacement shader.
//!
//! Texture coordinates: every image and the procedural `uv` read one `texcoord` -> `place2d`
//! whose `scale` is the nodegraph input `uv_tile`, in metres per repeat of the texture for a
//! mesh whose UVs are in metres (see [`super`]).

use super::xml::Xml;
use std::collections::{HashMap, HashSet};

/// Where a node input takes its value.
#[derive(Clone, Debug)]
pub enum Src {
    /// Literal, formatted as MaterialX writes it (`0.5`, `0.1, 0.2, 0.3`).
    Val(String),
    /// Output of another node of the graph.
    Node(String),
    /// Input of the nodegraph interface (a `.ftex` `param`).
    Iface(String),
}

#[derive(Clone, Debug)]
pub struct Input {
    pub name: &'static str,
    pub ty: &'static str,
    pub src: Src,
    /// `colorspace` attribute (image file names).
    pub colorspace: Option<&'static str>,
}

impl Input {
    pub fn new(name: &'static str, ty: &'static str, src: Src) -> Self {
        Input {
            name,
            ty,
            src,
            colorspace: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub cat: &'static str,
    pub ty: &'static str,
    pub inputs: Vec<Input>,
}

/// Interface input of the nodegraph: name, type, value, slider range.
#[derive(Clone, Debug)]
pub struct Iface {
    pub name: String,
    pub ty: &'static str,
    pub value: String,
    pub range: Option<(f32, f32)>,
}

/// Nodes in creation order (a node only reads earlier ones), interface, named outputs.
#[derive(Default, Debug)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub iface: Vec<Iface>,
    /// (output name, type, node name).
    pub outputs: Vec<(String, &'static str, String)>,
    /// Default of the `uv_tile` input: UV units per repeat (metres for metric UVs; 0 = 1).
    pub uv_tile: f32,
    /// The `place2d` node all the texture coordinates read, once created.
    placed: Option<String>,
    used: HashSet<String>,
}

/// Name of the nodegraph input holding the UV length of one texture repeat.
pub const UV_TILE: &str = "uv_tile";

/// Literal text of `v` (components separated by `, `).
pub fn lit(v: &[f32]) -> String {
    v.iter()
        .map(|x| {
            let x = if x.is_finite() { *x } else { 0.0 };
            format!("{x}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

impl Graph {
    /// An empty graph whose `uv_tile` input defaults to `uv_tile` (see [`Graph::uv`]).
    pub fn with_uv_tile(uv_tile: f32) -> Self {
        Graph {
            uv_tile,
            ..Graph::default()
        }
    }

    /// A name not used yet in the graph, from `hint` (already a valid identifier).
    pub fn fresh(&mut self, hint: &str) -> String {
        let mut name = hint.to_string();
        let mut k = 1;
        while self.used.contains(&name) {
            k += 1;
            name = format!("{hint}{k}");
        }
        self.used.insert(name.clone());
        name
    }

    /// The texture coordinate of the material: `texcoord` divided by the `uv_tile` input
    /// (`place2d`), created on first use. Images and the procedural graph all read it, so a
    /// change of `uv_tile` moves them together.
    pub fn uv(&mut self) -> String {
        if let Some(n) = &self.placed {
            return n.clone();
        }
        let t = if self.uv_tile > 0.0 {
            self.uv_tile
        } else {
            1.0
        };
        let iname = self.fresh(UV_TILE);
        self.iface.push(Iface {
            name: iname.clone(),
            ty: "vector2",
            value: lit(&[t, t]),
            range: None,
        });
        let tc = self.add(
            "uv_texcoord",
            "texcoord",
            "vector2",
            vec![Input::new("index", "integer", Src::Val("0".into()))],
        );
        let p = self.add(
            "uv_place2d",
            "place2d",
            "vector2",
            vec![
                Input::new("texcoord", "vector2", Src::Node(tc)),
                Input::new("scale", "vector2", Src::Iface(iname)),
            ],
        );
        self.placed = Some(p.clone());
        p
    }

    /// Adds a node, returns its name.
    pub fn add(
        &mut self,
        hint: &str,
        cat: &'static str,
        ty: &'static str,
        inputs: Vec<Input>,
    ) -> String {
        let name = self.fresh(hint);
        self.nodes.push(Node {
            name: name.clone(),
            cat,
            ty,
            inputs,
        });
        name
    }

    pub fn output(&mut self, name: &str, ty: &'static str, node: &str) {
        self.used.insert(name.to_string());
        self.outputs.push((name.to_string(), ty, node.to_string()));
    }

    /// Drops the nodes and interface inputs no output reads.
    pub fn prune(&mut self) {
        let index: HashMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.as_str(), i))
            .collect();
        let mut keep = vec![false; self.nodes.len()];
        let mut todo: Vec<usize> = self
            .outputs
            .iter()
            .filter_map(|o| index.get(o.2.as_str()).copied())
            .collect();
        let mut iface = HashSet::new();
        while let Some(i) = todo.pop() {
            if keep[i] {
                continue;
            }
            keep[i] = true;
            for inp in &self.nodes[i].inputs {
                match &inp.src {
                    Src::Node(n) => todo.extend(index.get(n.as_str()).copied()),
                    Src::Iface(n) => {
                        iface.insert(n.clone());
                    }
                    Src::Val(_) => {}
                }
            }
        }
        let mut k = keep.iter();
        self.nodes.retain(|_| *k.next().unwrap_or(&false));
        self.iface.retain(|f| iface.contains(&f.name));
    }

    /// Category of every node (tests, reports).
    pub fn categories(&self) -> Vec<&'static str> {
        self.nodes.iter().map(|n| n.cat).collect()
    }
}

/// Value of a shader input: a literal, or an output of the material nodegraph.
#[derive(Clone, Debug)]
pub enum Slot {
    Value(&'static str, String),
    Out(&'static str, String),
}

/// What the document holds. `emit`: colour and its luminance factor; `opacity`: the float for
/// OpenPBR and the colour3 for standard_surface; `disp`: displacement (height - 0.5) and scale.
pub struct Material {
    pub name: String,
    pub graph: Graph,
    pub base: Slot,
    pub rough: Slot,
    pub metal: Slot,
    pub normal: Option<Slot>,
    pub emit: Option<(Slot, f32)>,
    pub opacity: Option<(Slot, Slot)>,
    pub disp: Option<(Slot, f32)>,
    /// Lines written as comments at the top of the document.
    pub notes: Vec<String>,
}

fn write_input(x: &mut Xml, inp: &Input) {
    let mut a: Vec<(&str, &str)> = vec![("name", inp.name), ("type", inp.ty)];
    match &inp.src {
        Src::Val(v) => a.push(("value", v)),
        Src::Node(n) => a.push(("nodename", n)),
        Src::Iface(n) => a.push(("interfacename", n)),
    }
    if let Some(cs) = inp.colorspace {
        a.push(("colorspace", cs));
    }
    x.empty("input", &a);
}

fn slot_input(x: &mut Xml, name: &str, ty: &str, s: &Slot, ng: &str) {
    match s {
        Slot::Value(_, v) => x.empty("input", &[("name", name), ("type", ty), ("value", v)]),
        Slot::Out(_, o) => x.empty(
            "input",
            &[
                ("name", name),
                ("type", ty),
                ("nodegraph", ng),
                ("output", o),
            ],
        ),
    }
}

/// The MaterialX document of `m`: materials `<name>` (OpenPBR) and `<name>_standard_surface`.
pub fn document(m: &Material) -> String {
    let mut x = Xml::new();
    x.open(
        "materialx",
        &[("version", "1.39"), ("colorspace", "lin_rec709")],
    );
    for n in &m.notes {
        x.comment(n);
    }
    let ng = format!("NG_{}", m.name);
    let g = &m.graph;
    if !g.outputs.is_empty() {
        x.open("nodegraph", &[("name", &ng)]);
        for f in &g.iface {
            let (lo, hi) = f
                .range
                .map(|r| (format!("{}", r.0), format!("{}", r.1)))
                .unzip();
            let mut a = vec![
                ("name", f.name.as_str()),
                ("type", f.ty),
                ("value", f.value.as_str()),
            ];
            if let (Some(lo), Some(hi)) = (&lo, &hi) {
                a.push(("uimin", lo));
                a.push(("uimax", hi));
            }
            x.empty("input", &a);
        }
        for n in &g.nodes {
            x.open(n.cat, &[("name", &n.name), ("type", n.ty)]);
            for inp in &n.inputs {
                write_input(&mut x, inp);
            }
            x.close();
        }
        for (name, ty, node) in &g.outputs {
            x.empty(
                "output",
                &[("name", name), ("type", ty), ("nodename", node)],
            );
        }
        x.close();
    }
    // OpenPBR
    let sr = format!("SR_{}", m.name);
    x.open(
        "open_pbr_surface",
        &[("name", &sr), ("type", "surfaceshader")],
    );
    slot_input(&mut x, "base_color", "color3", &m.base, &ng);
    slot_input(&mut x, "base_metalness", "float", &m.metal, &ng);
    slot_input(&mut x, "specular_roughness", "float", &m.rough, &ng);
    if let Some(s) = &m.normal {
        slot_input(&mut x, "geometry_normal", "vector3", s, &ng);
    }
    if let Some((c, lum)) = &m.emit {
        slot_input(&mut x, "emission_color", "color3", c, &ng);
        let v = format!("{lum}");
        x.empty(
            "input",
            &[
                ("name", "emission_luminance"),
                ("type", "float"),
                ("value", &v),
            ],
        );
    }
    if let Some((f, _)) = &m.opacity {
        slot_input(&mut x, "geometry_opacity", "float", f, &ng);
    }
    x.close();
    // standard_surface fallback
    let ss = format!("SR_{}_standard_surface", m.name);
    x.open(
        "standard_surface",
        &[("name", &ss), ("type", "surfaceshader")],
    );
    slot_input(&mut x, "base_color", "color3", &m.base, &ng);
    x.empty(
        "input",
        &[("name", "base"), ("type", "float"), ("value", "1")],
    );
    slot_input(&mut x, "metalness", "float", &m.metal, &ng);
    slot_input(&mut x, "specular_roughness", "float", &m.rough, &ng);
    if let Some(s) = &m.normal {
        slot_input(&mut x, "normal", "vector3", s, &ng);
    }
    if let Some((c, lum)) = &m.emit {
        let v = format!("{lum}");
        x.empty(
            "input",
            &[("name", "emission"), ("type", "float"), ("value", &v)],
        );
        slot_input(&mut x, "emission_color", "color3", c, &ng);
    }
    if let Some((_, c)) = &m.opacity {
        slot_input(&mut x, "opacity", "color3", c, &ng);
    }
    x.close();
    let disp = format!("DISP_{}", m.name);
    if let Some((s, scale)) = &m.disp {
        x.open(
            "displacement",
            &[("name", &disp), ("type", "displacementshader")],
        );
        slot_input(&mut x, "displacement", "float", s, &ng);
        let v = format!("{scale}");
        x.empty(
            "input",
            &[("name", "scale"), ("type", "float"), ("value", &v)],
        );
        x.close();
    }
    for (mat, shader) in [
        (m.name.clone(), sr),
        (format!("{}_standard_surface", m.name), ss),
    ] {
        x.open("surfacematerial", &[("name", &mat), ("type", "material")]);
        x.empty(
            "input",
            &[
                ("name", "surfaceshader"),
                ("type", "surfaceshader"),
                ("nodename", &shader),
            ],
        );
        if m.disp.is_some() {
            x.empty(
                "input",
                &[
                    ("name", "displacementshader"),
                    ("type", "displacementshader"),
                    ("nodename", &disp),
                ],
            );
        }
        x.close();
    }
    x.finish()
}
