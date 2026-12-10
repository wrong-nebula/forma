//! Whole-scene OpenUSD and per-material MaterialX written from a baked GLB: the same meshes,
//! UVs and atlas images as the GLB, so the look is the model's own bake by construction (mesh
//! inputs such as `edge`, `fid` or `wpos` included, which a lone texture cannot know).
//!
//! `write_scene(glb, dir, stem, ..)` writes:
//!
//! - `<dir>/<stem>_maps/<material>_<slot>.<png|jpg>`: every image embedded in the GLB, byte
//!   for byte (the bake stores the base colour as JPEG when it has no alpha);
//! - `<dir>/<stem>.usda` (`usd`): one `Xform` per glTF node (its local matrix), one `Mesh` per
//!   primitive (points, triangles, vertex normals, `primvars:st` / `st1` with v flipped to the
//!   USD convention, no subdivision), bound to a `UsdPreviewSurface` material per glTF material;
//!   the GLB frame is kept (Y-up, metres);
//! - `<dir>/<stem>_maps/<material>.mtlx` (`mtlx`): OpenPBR + standard_surface over the same
//!   images (packed ORM split with `extract`), for the v-up `st` of the USD.
//!
//! glTF to UsdPreviewSurface: base colour (sRGB) times its factor, alpha as opacity when
//! `alphaMode` is BLEND or MASK (with `opacityThreshold`), roughness from G and metalness from B
//! of `metallicRoughnessTexture` times their factors, tangent-space normal (scale and bias),
//! occlusion from R, emission times its factor and `KHR_materials_emissive_strength`, clearcoat
//! and ior factors. `KHR_texture_transform` offset and scale become a `UsdTransform2d`. Other
//! material extensions are reported, not carried.

use super::mtlx::{self, Graph, Input, Material, Slot, Src};
use super::xml::ident;
use crate::glb::{node_local, Glb, PrimRef};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;

/// Unique identifiers from arbitrary names (`ident`, then `_2`, `_3`... on collisions).
#[derive(Default)]
struct Names(HashSet<String>);

impl Names {
    fn take(&mut self, s: &str) -> String {
        let base = ident(s);
        let mut name = base.clone();
        let mut k = 1;
        while self.0.contains(&name) {
            k += 1;
            name = format!("{base}_{k}");
        }
        self.0.insert(name.clone());
        name
    }
}

/// How a material slot reads its image.
#[derive(Clone, Debug)]
struct TexUse {
    /// File name in the maps folder.
    file: String,
    texcoord: u32,
    /// USD wrap tokens (`repeat`, `clamp`, `mirror`) for s and t.
    wrap: [&'static str; 2],
    /// `KHR_texture_transform`: offset and scale (glTF image space, v down).
    xf: Option<([f32; 2], [f32; 2])>,
}

impl TexUse {
    /// Primvar of its texture coordinates.
    fn primvar(&self) -> String {
        primvar(self.texcoord)
    }

    /// The transform in USD / MaterialX texture space (v up): scale and translation such that
    /// `st' = st * scale + translation` reads the same texel as glTF's `uv * scale + offset`.
    fn st_transform(&self) -> Option<([f32; 2], [f32; 2])> {
        self.xf.map(|(o, s)| (s, [o[0], 1.0 - o[1] - s[1]]))
    }
}

fn primvar(texcoord: u32) -> String {
    if texcoord == 0 {
        "st".into()
    } else {
        format!("st{texcoord}")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Alpha {
    Opaque,
    Blend,
    Mask(f32),
}

/// A glTF material as the writers read it (linear factors).
#[derive(Debug)]
struct Mat {
    name: String,
    base: Option<TexUse>,
    base_f: [f32; 4],
    orm: Option<TexUse>,
    rough_f: f32,
    metal_f: f32,
    normal: Option<TexUse>,
    normal_scale: f32,
    occ: Option<TexUse>,
    occ_strength: f32,
    emit: Option<TexUse>,
    /// `emissiveFactor` times `KHR_materials_emissive_strength`.
    emit_f: [f32; 3],
    alpha: Alpha,
    double_sided: bool,
    /// `KHR_materials_clearcoat` factor and roughness.
    clearcoat: Option<(f32, f32)>,
    ior: f32,
    /// Material extensions not carried.
    dropped: Vec<String>,
}

fn f32_of(v: &Value, d: f32) -> f32 {
    v.as_f64().map_or(d, |x| x as f32)
}

fn floats<const N: usize>(v: &Value, d: [f32; N]) -> [f32; N] {
    let mut o = d;
    if let Some(a) = v.as_array().filter(|a| a.len() == N) {
        for (o, x) in o.iter_mut().zip(a) {
            *o = f32_of(x, *o);
        }
    }
    o
}

fn usize_of(v: &Value) -> Option<usize> {
    v.as_u64().map(|x| x as usize)
}

fn list<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn wrap_token(mode: Option<u64>) -> &'static str {
    match mode {
        Some(33071) => "clamp",
        Some(33648) => "mirror",
        _ => "repeat",
    }
}

/// Image index read by a texture info (`{"index": t, ...}`).
fn texture_image(j: &Value, info: &Value) -> Option<usize> {
    let t = usize_of(info.get("index")?)?;
    usize_of(list(j, "textures").get(t)?.get("source")?)
}

/// The slot use of texture info `info`; `files[image]` is the written file name.
fn tex_use(
    j: &Value,
    info: &Value,
    files: &[Option<String>],
    notes: &mut Vec<String>,
) -> Option<TexUse> {
    let image = texture_image(j, info)?;
    let file = files.get(image)?.clone()?;
    let t = &list(j, "textures")[usize_of(&info["index"])?];
    let sampler = usize_of(&t["sampler"]).and_then(|s| list(j, "samplers").get(s));
    let wrap = |k: &str| wrap_token(sampler.and_then(|s| s[k].as_u64()));
    let mut texcoord = info["texCoord"].as_u64().unwrap_or(0) as u32;
    let x = &info["extensions"]["KHR_texture_transform"];
    let xf = if x.is_object() {
        if let Some(tc) = x["texCoord"].as_u64() {
            texcoord = tc as u32;
        }
        if f32_of(&x["rotation"], 0.0) != 0.0 {
            notes.push(format!(
                "{file}: KHR_texture_transform rotation not carried"
            ));
        }
        Some((
            floats(&x["offset"], [0.0; 2]),
            floats(&x["scale"], [1.0; 2]),
        ))
    } else {
        None
    };
    Some(TexUse {
        file,
        texcoord,
        wrap: [wrap("wrapS"), wrap("wrapT")],
        xf,
    })
}

const CARRIED: [&str; 3] = [
    "KHR_materials_emissive_strength",
    "KHR_materials_clearcoat",
    "KHR_materials_ior",
];

fn read_material(
    j: &Value,
    m: &Value,
    name: String,
    files: &[Option<String>],
    notes: &mut Vec<String>,
) -> Mat {
    let pbr = &m["pbrMetallicRoughness"];
    let mut tu = |info: &Value| tex_use(j, info, files, notes);
    let ext = &m["extensions"];
    let strength = f32_of(
        &ext["KHR_materials_emissive_strength"]["emissiveStrength"],
        1.0,
    );
    let ef = floats(&m["emissiveFactor"], [0.0; 3]);
    let cc = &ext["KHR_materials_clearcoat"];
    let alpha = match m["alphaMode"].as_str() {
        Some("BLEND") => Alpha::Blend,
        Some("MASK") => Alpha::Mask(f32_of(&m["alphaCutoff"], 0.5)),
        _ => Alpha::Opaque,
    };
    let mut dropped: Vec<String> = ext
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, _)| k.clone())
        .filter(|k| !CARRIED.contains(&k.as_str()))
        .collect();
    if cc.is_object()
        && [
            "clearcoatTexture",
            "clearcoatRoughnessTexture",
            "clearcoatNormalTexture",
        ]
        .iter()
        .any(|k| cc.get(*k).is_some())
    {
        dropped.push("KHR_materials_clearcoat textures".into());
    }
    Mat {
        name,
        base: tu(&pbr["baseColorTexture"]),
        base_f: floats(&pbr["baseColorFactor"], [1.0; 4]),
        orm: tu(&pbr["metallicRoughnessTexture"]),
        rough_f: f32_of(&pbr["roughnessFactor"], 1.0),
        metal_f: f32_of(&pbr["metallicFactor"], 1.0),
        normal: tu(&m["normalTexture"]),
        normal_scale: f32_of(&m["normalTexture"]["scale"], 1.0),
        occ: tu(&m["occlusionTexture"]),
        occ_strength: f32_of(&m["occlusionTexture"]["strength"], 1.0),
        emit: tu(&m["emissiveTexture"]),
        emit_f: ef.map(|x| x * strength),
        alpha,
        double_sided: m["doubleSided"].as_bool().unwrap_or(false),
        clearcoat: cc.is_object().then(|| {
            (
                f32_of(&cc["clearcoatFactor"], 0.0),
                f32_of(&cc["clearcoatRoughnessFactor"], 0.0),
            )
        }),
        ior: f32_of(&ext["KHR_materials_ior"]["ior"], 1.5),
        dropped,
    }
}

/// File names of the GLB images (`None`: not embedded), from the first material slot that
/// uses each one (`<material>_<slot>.<ext>`, as `sculta tex dump` names them).
fn image_files(j: &Value, mat_names: &[String]) -> Vec<Option<String>> {
    let images = list(j, "images");
    let mut base: Vec<Option<String>> = vec![None; images.len()];
    for (m, name) in list(j, "materials").iter().zip(mat_names) {
        let pbr = &m["pbrMetallicRoughness"];
        for (slot, t) in [
            ("base", &pbr["baseColorTexture"]),
            ("orm", &pbr["metallicRoughnessTexture"]),
            ("normal", &m["normalTexture"]),
            ("occlusion", &m["occlusionTexture"]),
            ("emissive", &m["emissiveTexture"]),
        ] {
            if let Some(b) = texture_image(j, t).and_then(|k| base.get_mut(k)) {
                b.get_or_insert(format!("{name}_{slot}"));
            }
        }
    }
    let mut names = Names::default();
    images
        .iter()
        .enumerate()
        .map(|(k, im)| {
            im.get("bufferView")?;
            let ext = if im["mimeType"].as_str() == Some("image/jpeg") {
                "jpg"
            } else {
                "png"
            };
            let stem = names.take(base[k].as_deref().unwrap_or(&format!("image{k}")));
            Some(format!("{stem}.{ext}"))
        })
        .collect()
}

fn num(x: f32) -> String {
    format!("{}", if x.is_finite() { x } else { 0.0 })
}

fn tuple(v: &[f32]) -> String {
    format!(
        "({})",
        v.iter().map(|&x| num(x)).collect::<Vec<_>>().join(", ")
    )
}

fn array<const N: usize>(v: &[[f32; N]]) -> String {
    let mut s = String::with_capacity(v.len() * N * 10);
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&tuple(x));
    }
    s.push(']');
    s
}

// ---------------------------------------------------------------------------------- USD

/// The `def Material` block of `m` at `path` (`maps`: folder of the images, relative to the
/// `.usda`).
fn usd_material(m: &Mat, path: &str, maps: &str) -> String {
    let mut body = String::new();
    let mut readers: Vec<u32> = vec![];
    let mut surf: Vec<String> = vec![];
    let mut tex = |body: &mut String,
                   node: &str,
                   t: &TexUse,
                   srgb: bool,
                   scale: [f32; 4],
                   bias: [f32; 4],
                   outs: &[(&str, &str)]| {
        if !readers.contains(&t.texcoord) {
            readers.push(t.texcoord);
            let _ = write!(
                body,
                "\n        def Shader \"Reader_{pv}\"\n        {{\n            uniform token info:id = \"UsdPrimvarReader_float2\"\n            string inputs:varname = \"{pv}\"\n            float2 outputs:result\n        }}\n",
                pv = t.primvar()
            );
        }
        let mut st = format!("{path}/Reader_{}.outputs:result", t.primvar());
        if let Some((s, tr)) = t.st_transform() {
            let _ = write!(
                body,
                "\n        def Shader \"{node}_Transform\"\n        {{\n            uniform token info:id = \"UsdTransform2d\"\n            float2 inputs:in.connect = <{st}>\n            float2 inputs:scale = {}\n            float2 inputs:translation = {}\n            float2 outputs:result\n        }}\n",
                tuple(&s),
                tuple(&tr)
            );
            st = format!("{path}/{node}_Transform.outputs:result");
        }
        let _ = write!(
            body,
            "\n        def Shader \"{node}\"\n        {{\n            uniform token info:id = \"UsdUVTexture\"\n            asset inputs:file = @./{maps}/{}@\n            token inputs:sourceColorSpace = \"{}\"\n",
            t.file,
            if srgb { "sRGB" } else { "raw" }
        );
        if scale != [1.0; 4] || bias != [0.0; 4] {
            let _ = write!(
                body,
                "            float4 inputs:scale = {}\n            float4 inputs:bias = {}\n",
                tuple(&scale),
                tuple(&bias)
            );
        }
        let _ = write!(
            body,
            "            token inputs:wrapS = \"{}\"\n            token inputs:wrapT = \"{}\"\n            float2 inputs:st.connect = <{st}>\n",
            t.wrap[0], t.wrap[1]
        );
        for (ty, o) in outs {
            let _ = writeln!(body, "            {ty} outputs:{o}");
        }
        body.push_str("        }\n");
    };
    let b = m.base_f;
    let opacity = m.alpha != Alpha::Opaque;
    match &m.base {
        Some(t) => {
            let mut outs = vec![("float3", "rgb")];
            if opacity {
                outs.push(("float", "a"));
            }
            tex(&mut body, "TexBase", t, true, b, [0.0; 4], &outs);
            surf.push(format!(
                "color3f inputs:diffuseColor.connect = <{path}/TexBase.outputs:rgb>"
            ));
            if opacity {
                surf.push(format!(
                    "float inputs:opacity.connect = <{path}/TexBase.outputs:a>"
                ));
            }
        }
        None => {
            surf.push(format!("color3f inputs:diffuseColor = {}", tuple(&b[..3])));
            if opacity {
                surf.push(format!("float inputs:opacity = {}", num(b[3])));
            }
        }
    }
    if let Alpha::Mask(c) = m.alpha {
        surf.push(format!("float inputs:opacityThreshold = {}", num(c)));
    }
    match &m.orm {
        Some(t) => {
            let scale = [1.0, m.rough_f, m.metal_f, 1.0];
            let outs = [("float", "g"), ("float", "b")];
            tex(
                &mut body,
                "TexMetallicRoughness",
                t,
                false,
                scale,
                [0.0; 4],
                &outs,
            );
            surf.push(format!(
                "float inputs:roughness.connect = <{path}/TexMetallicRoughness.outputs:g>"
            ));
            surf.push(format!(
                "float inputs:metallic.connect = <{path}/TexMetallicRoughness.outputs:b>"
            ));
        }
        None => {
            surf.push(format!("float inputs:roughness = {}", num(m.rough_f)));
            surf.push(format!("float inputs:metallic = {}", num(m.metal_f)));
        }
    }
    if let Some(t) = &m.normal {
        let k = m.normal_scale;
        let (scale, bias) = ([2.0 * k, 2.0 * k, 2.0, 1.0], [-k, -k, -1.0, 0.0]);
        tex(
            &mut body,
            "TexNormal",
            t,
            false,
            scale,
            bias,
            &[("float3", "rgb")],
        );
        surf.push(format!(
            "normal3f inputs:normal.connect = <{path}/TexNormal.outputs:rgb>"
        ));
    }
    if let Some(t) = &m.occ {
        // occlusion = 1 + strength * (r - 1)
        let k = m.occ_strength;
        let (scale, bias) = ([k, k, k, 1.0], [1.0 - k, 1.0 - k, 1.0 - k, 0.0]);
        tex(
            &mut body,
            "TexOcclusion",
            t,
            false,
            scale,
            bias,
            &[("float", "r")],
        );
        surf.push(format!(
            "float inputs:occlusion.connect = <{path}/TexOcclusion.outputs:r>"
        ));
    }
    let e = m.emit_f;
    match &m.emit {
        Some(t) => {
            tex(
                &mut body,
                "TexEmissive",
                t,
                true,
                [e[0], e[1], e[2], 1.0],
                [0.0; 4],
                &[("float3", "rgb")],
            );
            surf.push(format!(
                "color3f inputs:emissiveColor.connect = <{path}/TexEmissive.outputs:rgb>"
            ));
        }
        None if e != [0.0; 3] => surf.push(format!("color3f inputs:emissiveColor = {}", tuple(&e))),
        None => {}
    }
    if let Some((c, r)) = m.clearcoat {
        surf.push(format!("float inputs:clearcoat = {}", num(c)));
        surf.push(format!("float inputs:clearcoatRoughness = {}", num(r)));
    }
    surf.push(format!("float inputs:ior = {}", num(m.ior)));
    let mut s = format!(
        "        def Material \"{name}\"\n        {{\n            token outputs:surface.connect = <{path}/PreviewSurface.outputs:surface>\n\n            def Shader \"PreviewSurface\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n",
        name = m.name
    );
    for l in &surf {
        let _ = writeln!(s, "                {l}");
    }
    s.push_str("                token outputs:surface\n            }\n");
    // the shaders were written at material depth + 1: indent them one level more
    for l in body.lines() {
        if l.is_empty() {
            s.push('\n');
        } else {
            let _ = writeln!(s, "    {l}");
        }
    }
    s.push_str("        }\n");
    s
}

struct Ctx<'a> {
    g: &'a Glb,
    j: &'a Value,
    mats: &'a [Mat],
    /// USD path of each material.
    mat_paths: &'a [String],
    meshes: usize,
    notes: Vec<String>,
}

fn pad(depth: usize) -> String {
    "    ".repeat(depth)
}

fn matrix(m: &[f64; 16]) -> String {
    // glTF stores columns; USD writes rows of a row-vector matrix: the same 16 numbers in order
    let row = |r: usize| {
        let v: Vec<String> = (0..4).map(|c| format!("{}", m[r * 4 + c])).collect();
        format!("({})", v.join(", "))
    };
    format!("({}, {}, {}, {})", row(0), row(1), row(2), row(3))
}

/// Mesh prims of glTF mesh `mesh`, one per primitive; `names`: the sibling prim names.
fn usd_mesh(cx: &mut Ctx, out: &mut String, mesh: usize, depth: usize, names: &mut Names) {
    let p = pad(depth);
    let prims = list(&list(cx.j, "meshes")[mesh], "primitives");
    let mname = list(cx.j, "meshes")[mesh]["name"]
        .as_str()
        .unwrap_or("mesh")
        .to_string();
    for (k, prim) in prims.iter().enumerate() {
        let pr = PrimRef {
            mesh,
            prim: k,
            material: usize_of(&prim["material"]),
        };
        let (pos, nrm, idx) = match cx.g.read_primitive(pr) {
            Ok(x) => x,
            Err(e) => {
                cx.notes
                    .push(format!("mesh {mname} primitive {k} skipped: {e}"));
                continue;
            }
        };
        let name = names.take(&if prims.len() > 1 {
            format!("{mname}_{k}")
        } else {
            mname.clone()
        });
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in &pos {
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
        let bound = pr.material.filter(|&m| m < cx.mats.len());
        let api = if bound.is_some() {
            format!(" (\n{p}    prepend apiSchemas = [\"MaterialBindingAPI\"]\n{p})")
        } else {
            String::new()
        };
        let _ = write!(out, "\n{p}def Mesh \"{name}\"{api}\n{p}{{\n");
        let q = pad(depth + 1);
        let _ = writeln!(out, "{q}uniform token subdivisionScheme = \"none\"");
        let _ = writeln!(out, "{q}uniform token orientation = \"rightHanded\"");
        if let Some(m) = bound {
            let ds = if cx.mats[m].double_sided { 1 } else { 0 };
            let _ = writeln!(out, "{q}uniform bool doubleSided = {ds}");
            let _ = writeln!(out, "{q}rel material:binding = <{}>", cx.mat_paths[m]);
        }
        if !pos.is_empty() {
            let _ = writeln!(out, "{q}float3[] extent = [{}, {}]", tuple(&lo), tuple(&hi));
        }
        let counts = vec!["3"; idx.len() / 3].join(", ");
        let _ = writeln!(out, "{q}int[] faceVertexCounts = [{counts}]");
        let ids: Vec<String> = idx.iter().map(u32::to_string).collect();
        let _ = writeln!(out, "{q}int[] faceVertexIndices = [{}]", ids.join(", "));
        let _ = writeln!(out, "{q}point3f[] points = {}", array(&pos));
        if let Some(n) = nrm {
            let _ = write!(
                out,
                "{q}normal3f[] normals = {} (\n{q}    interpolation = \"vertex\"\n{q})\n",
                array(&n)
            );
        }
        for (key, acc) in prim["attributes"].as_object().into_iter().flatten() {
            let Some(set) = key
                .strip_prefix("TEXCOORD_")
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            let Some((v, 2)) = usize_of(acc).and_then(|a| cx.g.accessor_f32(a)) else {
                continue;
            };
            if v.len() / 2 != pos.len() {
                continue;
            }
            // glTF: v down from the image top; USD: t up from its bottom
            let st: Vec<[f32; 2]> = v.chunks_exact(2).map(|c| [c[0], 1.0 - c[1]]).collect();
            let _ = write!(
                out,
                "{q}texCoord2f[] primvars:{} = {} (\n{q}    interpolation = \"vertex\"\n{q})\n",
                primvar(set),
                array(&st)
            );
        }
        let _ = writeln!(out, "{p}}}");
        cx.meshes += 1;
    }
}

/// Instance matrices of `EXT_mesh_gpu_instancing` on node `n` (empty: none).
fn gpu_instances(g: &Glb, n: &Value) -> Vec<[f64; 16]> {
    let at = &n["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
    if !at.is_object() {
        return vec![];
    }
    let read = |k: &str, w: usize| -> Option<Vec<f32>> {
        let (v, c) = g.accessor_f32(usize_of(&at[k])?)?;
        (c == w).then_some(v)
    };
    let (t, r, s) = (
        read("TRANSLATION", 3),
        read("ROTATION", 4),
        read("SCALE", 3),
    );
    let count = [
        t.as_ref().map(|v| v.len() / 3),
        r.as_ref().map(|v| v.len() / 4),
        s.as_ref().map(|v| v.len() / 3),
    ]
    .into_iter()
    .flatten()
    .max()
    .unwrap_or(0);
    (0..count)
        .map(|i| {
            let mut o = json!({});
            if let Some(t) = &t {
                o["translation"] = json!(t.get(i * 3..i * 3 + 3).unwrap_or(&[0.0; 3]));
            }
            if let Some(r) = &r {
                o["rotation"] = json!(r.get(i * 4..i * 4 + 4).unwrap_or(&[0.0, 0.0, 0.0, 1.0]));
            }
            if let Some(s) = &s {
                o["scale"] = json!(s.get(i * 3..i * 3 + 3).unwrap_or(&[1.0; 3]));
            }
            node_local(&o)
        })
        .collect()
}

/// Xform of node `i` (its local matrix), its meshes and children; `names`: the sibling prim names.
fn usd_node(
    cx: &mut Ctx,
    out: &mut String,
    i: usize,
    depth: usize,
    seen: &mut [bool],
    names: &mut Names,
) {
    let nodes = list(cx.j, "nodes");
    if i >= nodes.len() || seen[i] {
        return;
    }
    seen[i] = true;
    let n = &nodes[i];
    let p = pad(depth);
    let q = pad(depth + 1);
    let name = names.take(n["name"].as_str().unwrap_or(&format!("node{i}")));
    let mut kids = Names::default();
    let _ = write!(out, "\n{p}def Xform \"{name}\"\n{p}{{\n");
    let _ = writeln!(
        out,
        "{q}matrix4d xformOp:transform = {}",
        matrix(&node_local(n))
    );
    let _ = writeln!(
        out,
        "{q}uniform token[] xformOpOrder = [\"xformOp:transform\"]"
    );
    if let Some(mesh) = usize_of(&n["mesh"]).filter(|&m| m < list(cx.j, "meshes").len()) {
        let inst = gpu_instances(cx.g, n);
        if inst.is_empty() {
            usd_mesh(cx, out, mesh, depth + 1, &mut kids);
        } else {
            for (k, m) in inst.iter().enumerate() {
                let r = pad(depth + 2);
                let iname = kids.take(&format!("instance{k}"));
                let _ = write!(out, "\n{q}def Xform \"{iname}\"\n{q}{{\n");
                let _ = writeln!(out, "{r}matrix4d xformOp:transform = {}", matrix(m));
                let _ = writeln!(
                    out,
                    "{r}uniform token[] xformOpOrder = [\"xformOp:transform\"]"
                );
                usd_mesh(cx, out, mesh, depth + 2, &mut Names::default());
                let _ = writeln!(out, "{q}}}");
            }
        }
    }
    for c in list(n, "children") {
        if let Some(c) = usize_of(c) {
            usd_node(cx, out, c, depth + 1, seen, &mut kids);
        }
    }
    let _ = writeln!(out, "{p}}}");
}

fn usd_document(
    g: &Glb,
    mats: &[Mat],
    maps: &str,
    notes: &mut Vec<String>,
) -> Result<(String, usize), String> {
    let j = &g.json;
    let up = if j["asset"]["extras"]["sculta_yup"].as_bool() == Some(false) {
        "Z"
    } else {
        "Y"
    };
    let mat_paths: Vec<String> = mats
        .iter()
        .map(|m| format!("/Root/Materials/{}", m.name))
        .collect();
    let mut s = format!(
        "#usda 1.0\n(\n    defaultPrim = \"Root\"\n    metersPerUnit = 1\n    upAxis = \"{up}\"\n)\n\ndef Xform \"Root\"\n{{\n    def Scope \"Materials\"\n    {{\n"
    );
    for (k, (m, path)) in mats.iter().zip(&mat_paths).enumerate() {
        if k > 0 {
            s.push('\n');
        }
        s.push_str(&usd_material(m, path, maps));
    }
    s.push_str("    }\n");
    let mut names = Names::default();
    names.take("Materials");
    let mut cx = Ctx {
        g,
        j,
        mats,
        mat_paths: &mat_paths,
        meshes: 0,
        notes: vec![],
    };
    let nodes = list(j, "nodes");
    let scenes = list(j, "scenes");
    let roots: Vec<usize> = match scenes
        .get(usize_of(&j["scene"]).unwrap_or(0))
        .or(scenes.first())
    {
        Some(sc) => list(sc, "nodes").iter().filter_map(usize_of).collect(),
        None => {
            let kids: HashSet<usize> = nodes
                .iter()
                .flat_map(|n| list(n, "children").iter().filter_map(usize_of))
                .collect();
            (0..nodes.len()).filter(|i| !kids.contains(i)).collect()
        }
    };
    let mut seen = vec![false; nodes.len()];
    for r in roots {
        usd_node(&mut cx, &mut s, r, 1, &mut seen, &mut names);
    }
    s.push_str("}\n");
    notes.append(&mut cx.notes);
    Ok((s, cx.meshes))
}

// ---------------------------------------------------------------------------- MaterialX

fn out(g: &mut Graph, name: &str, ty: &'static str, node: &str) -> Slot {
    g.output(name, ty, node);
    Slot::Out(ty, name.to_string())
}

fn mx_address(w: &str) -> &'static str {
    match w {
        "clamp" => "clamp",
        "mirror" => "mirror",
        _ => "periodic",
    }
}

/// `image` node reading `t` (texture coordinates set and transform included).
fn mx_image(g: &mut Graph, hint: &str, t: &TexUse, ty: &'static str, srgb: bool) -> String {
    let mut f = Input::new("file", "filename", Src::Val(t.file.clone()));
    if srgb {
        f.colorspace = Some("srgb_texture");
    }
    let mut inputs = vec![
        f,
        Input::new(
            "uaddressmode",
            "string",
            Src::Val(mx_address(t.wrap[0]).into()),
        ),
        Input::new(
            "vaddressmode",
            "string",
            Src::Val(mx_address(t.wrap[1]).into()),
        ),
    ];
    let xf = t.st_transform();
    if t.texcoord != 0 || xf.is_some() {
        let index = Input::new("index", "integer", Src::Val(t.texcoord.to_string()));
        let mut uv = g.add(&format!("{hint}_uv"), "texcoord", "vector2", vec![index]);
        if let Some((s, tr)) = xf {
            uv = g.add(
                &format!("{hint}_uv_scale"),
                "multiply",
                "vector2",
                vec![
                    Input::new("in1", "vector2", Src::Node(uv)),
                    Input::new("in2", "vector2", Src::Val(mtlx::lit(&s))),
                ],
            );
            uv = g.add(
                &format!("{hint}_uv_offset"),
                "add",
                "vector2",
                vec![
                    Input::new("in1", "vector2", Src::Node(uv)),
                    Input::new("in2", "vector2", Src::Val(mtlx::lit(&tr))),
                ],
            );
        }
        inputs.push(Input::new("texcoord", "vector2", Src::Node(uv)));
    }
    g.add(hint, "image", ty, inputs)
}

fn mx_extract(g: &mut Graph, hint: &str, from: &str, ty: &'static str, index: u32) -> String {
    g.add(
        hint,
        "extract",
        "float",
        vec![
            Input::new("in", ty, Src::Node(from.to_string())),
            Input::new("index", "integer", Src::Val(index.to_string())),
        ],
    )
}

/// `node * k` (`k` a literal of type `ty`), or `node` when `k` is all ones.
fn mx_scale(g: &mut Graph, hint: &str, node: String, ty: &'static str, k: &[f32]) -> String {
    if k.iter().all(|&x| x == 1.0) {
        return node;
    }
    g.add(
        hint,
        "multiply",
        ty,
        vec![
            Input::new("in1", ty, Src::Node(node)),
            Input::new("in2", ty, Src::Val(mtlx::lit(k))),
        ],
    )
}

fn mx_material(m: &Mat, glb_name: &str) -> Material {
    let mut g = Graph::default();
    let b = m.base_f;
    let opacity_on = m.alpha != Alpha::Opaque;
    let mut alpha: Option<Slot> = None;
    let base = match &m.base {
        Some(t) if opacity_on => {
            let img = mx_image(&mut g, "base_image", t, "color4", true);
            let rgb = g.add(
                "base_rgb",
                "convert",
                "color3",
                vec![Input::new("in", "color4", Src::Node(img.clone()))],
            );
            let a = mx_extract(&mut g, "base_alpha", &img, "color4", 3);
            let a = mx_scale(&mut g, "base_alpha_factor", a, "float", &b[3..]);
            alpha = Some(Slot::Out("float", a));
            let rgb = mx_scale(&mut g, "base_factor", rgb, "color3", &b[..3]);
            out(&mut g, "out_base", "color3", &rgb)
        }
        Some(t) => {
            let img = mx_image(&mut g, "base_image", t, "color3", true);
            let rgb = mx_scale(&mut g, "base_factor", img, "color3", &b[..3]);
            out(&mut g, "out_base", "color3", &rgb)
        }
        None => Slot::Value("color3", mtlx::lit(&b[..3])),
    };
    let (rough, metal) = match &m.orm {
        Some(t) => {
            let img = mx_image(&mut g, "orm_image", t, "vector3", false);
            let r = mx_extract(&mut g, "roughness", &img, "vector3", 1);
            let r = mx_scale(&mut g, "roughness_factor", r, "float", &[m.rough_f]);
            let mt = mx_extract(&mut g, "metalness", &img, "vector3", 2);
            let mt = mx_scale(&mut g, "metalness_factor", mt, "float", &[m.metal_f]);
            (
                out(&mut g, "out_roughness", "float", &r),
                out(&mut g, "out_metalness", "float", &mt),
            )
        }
        None => (
            Slot::Value("float", mtlx::lit(&[m.rough_f])),
            Slot::Value("float", mtlx::lit(&[m.metal_f])),
        ),
    };
    let normal = m.normal.as_ref().map(|t| {
        let img = mx_image(&mut g, "normal_image", t, "vector3", false);
        let mut inputs = vec![Input::new("in", "vector3", Src::Node(img))];
        if m.normal_scale != 1.0 {
            inputs.push(Input::new(
                "scale",
                "float",
                Src::Val(mtlx::lit(&[m.normal_scale])),
            ));
        }
        let n = g.add("normal_map", "normalmap", "vector3", inputs);
        out(&mut g, "out_normal", "vector3", &n)
    });
    let e = m.emit_f;
    let emit = match &m.emit {
        Some(t) => {
            let img = mx_image(&mut g, "emissive_image", t, "color3", true);
            let c = mx_scale(&mut g, "emissive_factor", img, "color3", &e);
            Some((out(&mut g, "out_emission", "color3", &c), 1.0))
        }
        None if e != [0.0; 3] => Some((Slot::Value("color3", mtlx::lit(&e)), 1.0)),
        None => None,
    };
    let opacity = if opacity_on {
        let a = alpha.unwrap_or_else(|| Slot::Value("float", mtlx::lit(&b[3..])));
        let a = match (m.alpha, a) {
            (Alpha::Mask(c), Slot::Out(_, node)) => Slot::Out(
                "float",
                g.add(
                    "alpha_mask",
                    "ifgreatereq",
                    "float",
                    vec![
                        Input::new("value1", "float", Src::Node(node)),
                        Input::new("value2", "float", Src::Val(mtlx::lit(&[c]))),
                        Input::new("in1", "float", Src::Val("1".into())),
                        Input::new("in2", "float", Src::Val("0".into())),
                    ],
                ),
            ),
            (Alpha::Mask(c), Slot::Value(_, v)) => {
                let x: f32 = v.parse().unwrap_or(1.0);
                Slot::Value("float", if x >= c { "1" } else { "0" }.into())
            }
            (_, a) => a,
        };
        Some(match a {
            Slot::Out(_, node) => {
                let c = g.add(
                    "opacity_color3",
                    "convert",
                    "color3",
                    vec![Input::new("in", "float", Src::Node(node.clone()))],
                );
                (
                    out(&mut g, "out_opacity", "float", &node),
                    out(&mut g, "out_opacity_color", "color3", &c),
                )
            }
            Slot::Value(_, v) => (
                Slot::Value("float", v.clone()),
                Slot::Value("color3", format!("{v}, {v}, {v}")),
            ),
        })
    } else {
        None
    };
    let mut notes = vec![format!(
        "Material {} of {glb_name}: the GLB's own baked images, read with v-up texture coordinates (the st primvar of the scene USD).",
        m.name
    )];
    if m.occ.is_some() {
        notes.push("The occlusion map is not read here (no occlusion input on these shaders); the USD uses it.".into());
    }
    Material {
        name: m.name.clone(),
        graph: g,
        base,
        rough,
        metal,
        normal,
        emit,
        opacity,
        disp: None,
        notes,
    }
}

// ------------------------------------------------------------------------------- entry

/// What [`write_scene`] wrote.
#[derive(Debug, Default)]
pub struct SceneFiles {
    pub usda: Option<std::path::PathBuf>,
    pub images: Vec<std::path::PathBuf>,
    pub mtlx: Vec<std::path::PathBuf>,
    /// Mesh prims of the USD (one per glTF primitive and instance).
    pub meshes: usize,
    /// Report lines (files, then `WARN` lines for what is not carried).
    pub lines: Vec<String>,
}

/// Writes the images of the baked GLB `glb` to `<dir>/<stem>_maps/`, then `<dir>/<stem>.usda`
/// (`usd`) and one `<dir>/<stem>_maps/<material>.mtlx` per material (`mtlx`). See the module
/// documentation.
pub fn write_scene(
    glb: &[u8],
    dir: &Path,
    stem: &str,
    usd: bool,
    mtlx: bool,
) -> Result<SceneFiles, String> {
    let g = Glb::from_bytes(glb)?;
    let j = &g.json;
    let maps_name = format!("{stem}_maps");
    let maps = dir.join(&maps_name);
    std::fs::create_dir_all(&maps).map_err(|e| format!("{}: {e}", maps.display()))?;
    let mut names = Names::default();
    let mat_names: Vec<String> = list(j, "materials")
        .iter()
        .enumerate()
        .map(|(k, m)| {
            names.take(
                m["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&format!("material{k}")),
            )
        })
        .collect();
    let files = image_files(j, &mat_names);
    let mut sf = SceneFiles::default();
    for (k, f) in files.iter().enumerate() {
        let Some(f) = f else { continue };
        let view = usize_of(&list(j, "images")[k]["bufferView"]);
        let Some(bytes) = view.and_then(|v| g.blob(v)) else {
            continue;
        };
        let p = maps.join(f);
        std::fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
        sf.images.push(p);
    }
    let mut notes = vec![];
    let mats: Vec<Mat> = list(j, "materials")
        .iter()
        .zip(&mat_names)
        .map(|(m, n)| read_material(j, m, n.clone(), &files, &mut notes))
        .collect();
    let glb_name = format!("{stem}.glb");
    if usd {
        let (text, n) = usd_document(&g, &mats, &maps_name, &mut notes)?;
        let p = dir.join(format!("{stem}.usda"));
        std::fs::write(&p, text).map_err(|e| format!("{}: {e}", p.display()))?;
        sf.lines.push(format!(
            "usd: {} ({n} meshes, {} materials)",
            p.display(),
            mats.len()
        ));
        sf.usda = Some(p);
        sf.meshes = n;
    }
    if mtlx {
        for m in &mats {
            let p = maps.join(format!("{}.mtlx", m.name));
            std::fs::write(&p, mtlx::document(&mx_material(m, &glb_name)))
                .map_err(|e| format!("{}: {e}", p.display()))?;
            sf.mtlx.push(p);
        }
        if !sf.mtlx.is_empty() {
            sf.lines.push(format!(
                "mtlx: {} material(s) in {}",
                sf.mtlx.len(),
                maps.display()
            ));
        }
    }
    sf.lines.push(format!(
        "maps: {} image(s) in {} (the GLB's own, byte for byte)",
        sf.images.len(),
        maps.display()
    ));
    for m in &mats {
        if !m.dropped.is_empty() {
            notes.push(format!(
                "material {}: {} not carried",
                m.name,
                m.dropped.join(", ")
            ));
        }
    }
    sf.lines
        .extend(notes.into_iter().map(|n| format!("WARN usd/mtlx: {n}")));
    Ok(sf)
}

// ------------------------------------------------------------------- reference part

/// Side of the reference cube a lone texture reading mesh inputs is baked on (metres).
pub const REFERENCE_SIDE: f64 = 0.4;
/// Width of its bevel (metres): every edge chamfered, so `edge`, `curv`, `fid` and `n` vary.
pub const REFERENCE_BEVEL: f64 = 0.02;

/// Smallest forced texture size of the reference bake (its atlas holds 26 charts).
const MIN_REFERENCE_SIZE: u32 = 128;

/// Mesh inputs named in `src` (outside `#` comment lines), in [`crate::eval::MESH`] order.
pub fn mesh_inputs_named(src: &str) -> Vec<&'static str> {
    let words: HashSet<&str> = src
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .flat_map(|l| l.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')))
        .collect();
    crate::eval::MESH
        .iter()
        .map(|m| m.0)
        .filter(|m| words.contains(m))
        .collect()
}

/// A lone texture reading mesh inputs (`sculta tex x.ftex --usd/--mtlx`): bakes it, as a model
/// would, on a reference beveled cube ([`REFERENCE_SIDE`], [`REFERENCE_BEVEL`]), and writes
/// `<dir>/reference.glb` plus its scene files ([`write_scene`], stem `reference`). `src` is
/// the `.ftex` text, `ex.source` its file (relative names resolve next to it); `size` 0 = the
/// header. Returns report lines; `warn`: also the warning line that says why.
pub fn reference(
    src: &str,
    seed: u32,
    set: &[(String, crate::Value)],
    size: u32,
    dir: &Path,
    ex: &super::Export,
    warn: bool,
) -> Result<Vec<String>, String> {
    use sculta_core::mesh::{Material as CoreMat, TexRef, TexVal};
    let (tex_src, base_dir) = match &ex.source {
        Some(f) => (
            f.file_name()
                .map_or(String::new(), |n| n.to_string_lossy().into_owned()),
            f.parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .to_path_buf(),
        ),
        None => (src.to_string(), std::path::PathBuf::from(".")),
    };
    let set = set
        .iter()
        .map(|(k, v)| {
            let v = match v {
                crate::Value::Num(x) => TexVal::Num(f64::from(*x)),
                v => TexVal::Str(v.text()),
            };
            (k.clone(), v)
        })
        .collect();
    let (a, w) = (REFERENCE_SIDE, REFERENCE_BEVEL);
    let mut m = sculta_core::ops::bevel_edges(
        &sculta_core::primitives::make_box(a, a, a, 1),
        &sculta_core::selector::EdgeSelector::All,
        w,
        1,
        2,
    )?;
    m.materials = vec![CoreMat {
        name: ex.name.clone(),
        tex: Some(Box::new(TexRef {
            src: tex_src,
            seed,
            // the atlas holds every chart of the cube: a forced preview size, often small, is
            // only a hint (0: the header)
            size: if size > 0 {
                size.max(MIN_REFERENCE_SIZE)
            } else {
                0
            },
            set,
            ..TexRef::default()
        })),
        ..CoreMat::default()
    }];
    for f in &mut m.faces {
        f.mat_id = 0;
    }
    let glb = sculta_core::export::write_glb_bytes(&m, true)?;
    let (baked, _) = crate::bake_glb(&glb, &base_dir, &crate::BakeOpts::default())?;
    let p = dir.join("reference.glb");
    std::fs::write(&p, &baked).map_err(|e| format!("{}: {e}", p.display()))?;
    let sf = write_scene(&baked, dir, "reference", ex.usd, ex.mtlx)?;
    let mut lines = vec![format!(
        "  reference: {} (baked on a {:.0} cm beveled cube)",
        p.display(),
        a * 100.0
    )];
    lines.extend(sf.lines.iter().map(|l| format!("  {l}")));
    if warn {
        let names = mesh_inputs_named(src);
        let names = if names.is_empty() {
            "mesh inputs".to_string()
        } else {
            format!("mesh inputs ({})", names.join(", "))
        };
        lines.push(format!(
            "WARN tex: reads {names}: material.* maps are rendered on a flat square (edge 0, one facet), so they differ from the model; reference.* is it rendered on a reference beveled cube ({:.0} cm, {:.0} cm bevel); the model's own bake is exact: export from the model with `sculta eval --out model.glb --usd --mtlx model.sculta`",
            a * 100.0,
            w * 100.0
        ));
    }
    Ok(lines)
}

#[cfg(test)]
mod tests;
