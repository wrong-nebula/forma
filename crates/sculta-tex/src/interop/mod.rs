//! Standard formats next to the baked maps of `sculta tex`: `.ftex` stays the short authoring
//! layer, the exchange goes through MaterialX (OpenPBR + standard_surface) and OpenUSD
//! (UsdPreviewSurface). Map names and layout follow hypbr's exporters:
//!
//! - `albedo_delit.png` (sRGB), `normal.png` (OpenGL +Y, tangent space), `roughness.png`,
//!   `metallic.png`, `ao.png` (white: a lone texture has no occlusion), `height16.png`
//!   (16-bit grey, 0.5 = rest), plus `emission.png` (sRGB, normalised by its strength) and
//!   `opacity.png` when the `.ftex` sets `emit` / `alpha`;
//! - `material.mtlx`: every output read from those images;
//! - `material_procedural.mtlx` (when an output translates, see [`translate`]): the outputs
//!   whose whole expression has a MaterialX equivalent become a nodegraph, the others keep
//!   their image. The normal always comes from `normal.png` (the baked relief);
//! - `material.usda`: UsdPreviewSurface over the images.
//!
//! Scale convention: the material is meant for a mesh whose UVs are in metres (1 UV unit =
//! 1 m, as `uv_box_world` lays them before the model's bake divides them by the tile). Every
//! image and the procedural graph read `texcoord` through one `place2d` whose `scale` is the
//! nodegraph input `uv_tile` = metres per repeat of the texture; USD puts a `UsdTransform2d`
//! of scale `1 / uv_tile` before every texture. Default: for a `tile` texture, the tile length
//! of the GLB bake (`mat(tile=)`, default [`crate::bake::DEFAULT_TILE_M`]), overridden by
//! `sculta tex --tile M`; a non-tiling texture fills one UV square (`uv_tile` 1), as in the GLB
//! where it fills each UV chart. So a 1 m square with UVs 0..1 shows as many repeats as the
//! GLB of a 1 m box with the same `mat(tile=)`.
//!
//! Displacement is `(height - 0.5) * scale`, scale = the `depth` header (metres) or else
//! `0.03 * bump * uv_tile` (the slope the normal map uses, over one repeat), as the GLB bake.

pub mod mtlx;
pub mod scene;
pub mod translate;
pub mod usd;
pub mod xml;

use crate::eval::Compiled;
use crate::output::Images;
use crate::util::q8;
use mtlx::{Graph, Input, Material, Slot, Src};
use std::path::Path;
use translate::{Missing, Tr, Val};

/// Which standard files `sculta tex` writes next to the baked maps.
#[derive(Clone, Debug, Default)]
pub struct Export {
    pub mtlx: bool,
    pub usd: bool,
    /// Material name (the `.ftex` file stem), made a valid identifier.
    pub name: String,
    /// The `.ftex` file, when there is one: a texture reading mesh inputs is also baked on a
    /// reference part from it (see [`scene::reference`]), its relative names resolving there.
    pub source: Option<std::path::PathBuf>,
    /// Metres per repeat of a `tile` texture (`--tile`; `None`: the GLB default).
    pub tile: Option<f32>,
}

impl Export {
    pub fn any(&self) -> bool {
        self.mtlx || self.usd
    }
}

/// What the files read besides the base maps.
struct Info {
    height: Option<f32>,
    /// Strength the emission map is normalised by (>= 1).
    emit: Option<f32>,
    opacity: bool,
    /// Default `uv_tile`: UV units (metres) per repeat.
    uv_tile: f32,
}

fn png(dir: &Path, file: &str, res: u32, ch: u8, data: &[u8]) -> Result<(), String> {
    let path = dir.join(file);
    crate::output::write_png(&path, res, res, ch, data)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes the hypbr-named maps of `img` to `dir` (`normal.png` is the one of `write_maps`).
fn write_maps(img: &Images, c: &Compiled, dir: &Path) -> Result<Info, String> {
    let res = img.res;
    let n = res as usize * res as usize;
    let rgb = |v: &[[f32; 3]], k: f32| -> Vec<u8> {
        v.iter()
            .flat_map(|c| [q8(c[0] / k), q8(c[1] / k), q8(c[2] / k)])
            .collect()
    };
    let grey = |v: &[f32]| -> Vec<u8> { v.iter().map(|&x| q8(x)).collect() };
    png(dir, "albedo_delit.png", res, 3, &rgb(&img.base, 1.0))?;
    png(dir, "roughness.png", res, 1, &grey(&img.rough))?;
    png(dir, "metallic.png", res, 1, &grey(&img.metal))?;
    png(dir, "ao.png", res, 1, &vec![255u8; n])?;
    let h16: Vec<u16> = img
        .height
        .iter()
        .map(|&h| (h.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16)
        .collect();
    let path = dir.join("height16.png");
    let bytes =
        crate::util::png16(res, res, &h16).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let emit = match &img.emit {
        Some(e) => {
            let k = e.iter().flatten().fold(1.0f32, |m, &v| m.max(v));
            png(dir, "emission.png", res, 3, &rgb(e, k))?;
            Some(k)
        }
        None => None,
    };
    if let Some(a) = img.alpha.as_ref().filter(|_| c.look.shells.is_none()) {
        png(dir, "opacity.png", res, 1, &grey(a))?;
    }
    let scale = if c.depth > 0.0 {
        c.depth
    } else {
        0.03 * c.bump
    };
    Ok(Info {
        height: c.height.is_some().then_some(scale),
        emit,
        // with fur shells, alpha is the hair height of the layers, not a transparency
        opacity: img.alpha.is_some() && c.look.shells.is_none(),
        uv_tile: 1.0,
    })
}

fn image(g: &mut Graph, hint: &str, file: &str, ty: &'static str, srgb: bool) -> String {
    let mut f = Input::new("file", "filename", Src::Val(file.into()));
    if srgb {
        f.colorspace = Some("srgb_texture");
    }
    let uv = Input::new("texcoord", "vector2", Src::Node(g.uv()));
    g.add(hint, "image", ty, vec![f, uv])
}

/// Graph output `out` of node `node`.
fn out(g: &mut Graph, out: &str, ty: &'static str, node: &str) -> Slot {
    g.output(out, ty, node);
    Slot::Out(ty, out.to_string())
}

fn base_img(g: &mut Graph) -> Slot {
    let n = image(g, "img_albedo", "albedo_delit.png", "color3", true);
    out(g, "out_albedo", "color3", &n)
}
fn rough_img(g: &mut Graph) -> Slot {
    let n = image(g, "img_roughness", "roughness.png", "float", false);
    out(g, "out_roughness", "float", &n)
}
fn metal_img(g: &mut Graph) -> Slot {
    let n = image(g, "img_metallic", "metallic.png", "float", false);
    out(g, "out_metallic", "float", &n)
}
fn normal_img(g: &mut Graph) -> Slot {
    let n = image(g, "img_normal", "normal.png", "vector3", false);
    let m = g.add(
        "nrm_map",
        "normalmap",
        "vector3",
        vec![Input::new("in", "vector3", Src::Node(n))],
    );
    out(g, "out_normal", "vector3", &m)
}
fn height_img(g: &mut Graph) -> Slot {
    let n = image(g, "img_height", "height16.png", "float", false);
    let d = g.add(
        "height_rest",
        "subtract",
        "float",
        vec![
            Input::new("in1", "float", Src::Node(n)),
            Input::new("in2", "float", Src::Val("0.5".into())),
        ],
    );
    out(g, "out_height", "float", &d)
}
fn emit_img(g: &mut Graph) -> Slot {
    let n = image(g, "img_emission", "emission.png", "color3", true);
    out(g, "out_emission", "color3", &n)
}
fn opacity_img(g: &mut Graph) -> (Slot, Slot) {
    let n = image(g, "img_opacity", "opacity.png", "float", false);
    let c = g.add(
        "opacity_color3",
        "convert",
        "color3",
        vec![Input::new("in", "float", Src::Node(n.clone()))],
    );
    (
        out(g, "out_opacity", "float", &n),
        out(g, "out_opacity_color", "color3", &c),
    )
}

/// Every output from the images (hypbr's layout, with OpenPBR added).
fn baked(name: &str, info: &Info) -> Material {
    let mut g = Graph::with_uv_tile(info.uv_tile);
    let base = base_img(&mut g);
    let rough = rough_img(&mut g);
    let metal = metal_img(&mut g);
    let normal = info.height.map(|_| normal_img(&mut g));
    let disp = info.height.map(|k| (height_img(&mut g), k));
    let emit = info.emit.map(|k| (emit_img(&mut g), k));
    let opacity = info.opacity.then(|| opacity_img(&mut g));
    Material {
        name: name.to_string(),
        graph: g,
        base,
        rough,
        metal,
        normal,
        emit,
        opacity,
        disp,
        notes: vec![],
    }
}

/// Procedural document: outputs that translate become graph nodes, the others images.
pub struct Procedural {
    pub material: Material,
    /// Outputs computed by the nodegraph (not constant, not images).
    pub graph_outputs: Vec<&'static str>,
    /// Outputs read from images, and the names that kept them from translating.
    pub image_outputs: Vec<&'static str>,
    pub missing: Missing,
}

fn slot(g: &mut Graph, v: Val, name: &str, ty: &'static str) -> Slot {
    match v {
        Val::Lit(x) => Slot::Value(ty, mtlx::lit(&x)),
        Val::Node { name: n, .. } => out(g, name, ty, &n),
        _ => Slot::Value(ty, "0".into()),
    }
}

/// Translates the outputs of `prog` (see [`translate`]); `info` tells which maps exist.
fn procedural(
    src: &str,
    set: &[(String, crate::Value)],
    name: &str,
    info: &Info,
    seed: u32,
) -> Result<Procedural, String> {
    let prog = crate::parse(src).map_err(|e| e.to_string())?;
    let mut tr = Tr::run_with(&prog, set, seed, info.uv_tile);
    let mut missing = Missing::new();
    let (mut graph_outputs, mut image_outputs) = (vec![], vec![]);
    // value of output `o` through `finish`, or None (missing names noted)
    let mut get = |tr: &mut Tr,
                   o: &'static str,
                   srgb: bool,
                   unit: bool,
                   offset: f32|
     -> Option<Option<Val>> {
        let r = tr.get(o)?;
        let r = r.and_then(|v| tr.finish(v, o, srgb, unit, offset));
        Some(match r {
            Ok(v) => {
                if matches!(v, Val::Node { .. }) {
                    graph_outputs.push(o);
                }
                Some(v)
            }
            Err(m) => {
                missing.extend(m);
                image_outputs.push(o);
                None
            }
        })
    };
    let base = get(&mut tr, "base", true, true, 0.0);
    let rough = get(&mut tr, "rough", false, true, 0.0);
    let metal = get(&mut tr, "metal", false, true, 0.0);
    let height = get(&mut tr, "height", false, true, -0.5);
    let alpha = if info.opacity {
        get(&mut tr, "alpha", false, true, 0.0)
    } else {
        None
    };
    let emit = get(&mut tr, "emit", true, false, 0.0);
    let g = &mut tr.g;
    let base = match base.flatten() {
        Some(v) => slot(g, v, "out_albedo", "color3"),
        None => base_img(g),
    };
    let rough = match rough {
        None => Slot::Value("float", "0.5".into()),
        Some(Some(v)) => slot(g, v, "out_roughness", "float"),
        Some(None) => rough_img(g),
    };
    let metal = match metal {
        None => Slot::Value("float", "0".into()),
        Some(Some(v)) => slot(g, v, "out_metallic", "float"),
        Some(None) => metal_img(g),
    };
    let normal = info.height.map(|_| normal_img(g));
    let disp = match (height, info.height) {
        (Some(Some(v)), Some(k)) => Some((slot(g, v, "out_height", "float"), k)),
        (Some(None), Some(k)) => Some((height_img(g), k)),
        _ => None,
    };
    let emit = match (emit, info.emit) {
        (Some(Some(v)), _) => Some((slot(g, v, "out_emission", "color3"), 1.0)),
        (Some(None), Some(k)) => Some((emit_img(g), k)),
        _ => None,
    };
    let opacity = match alpha {
        Some(Some(Val::Lit(a))) => Some((
            Slot::Value("float", mtlx::lit(&a)),
            Slot::Value("color3", mtlx::lit(&[a[0]; 3])),
        )),
        Some(Some(Val::Node { name: n, .. })) => {
            let c = g.add(
                "opacity_color3",
                "convert",
                "color3",
                vec![Input::new("in", "float", Src::Node(n.clone()))],
            );
            Some((
                out(g, "out_opacity", "float", &n),
                out(g, "out_opacity_color", "color3", &c),
            ))
        }
        Some(None) if info.opacity => Some(opacity_img(g)),
        _ => None,
    };
    g.prune();
    let mut notes = vec![format!(
        "Translation of {name}.ftex: same graph, standard MaterialX noises calibrated on the .ftex statistics (mean, spread, frequency); another random field, not a pixel match of the .ftex render."
    )];
    if !image_outputs.is_empty() {
        notes.push(format!("Baked to images: {}.", image_outputs.join(", ")));
    }
    Ok(Procedural {
        material: Material {
            name: name.to_string(),
            graph: std::mem::take(&mut tr.g),
            base,
            rough,
            metal,
            normal,
            emit,
            opacity,
            disp,
            notes,
        },
        graph_outputs,
        image_outputs,
        missing,
    })
}

/// Writes the maps and the files `ex` asks for to `dir` (`seed`: the `--seeds` value the maps
/// were rendered with); `warn`: report the outputs that do not translate (one line). Returns
/// log lines.
#[expect(
    clippy::too_many_arguments,
    reason = "the render inputs and the export options of one seed"
)]
pub(crate) fn write(
    src: &str,
    set: &[(String, crate::Value)],
    seed: u32,
    c: &Compiled,
    img: &Images,
    dir: &Path,
    ex: &Export,
    warn: bool,
) -> Result<Vec<String>, String> {
    let name = xml::ident(&ex.name);
    let mut info = write_maps(img, c, dir)?;
    if c.tile {
        info.uv_tile = ex.tile.unwrap_or(crate::bake::DEFAULT_TILE_M);
        if c.depth <= 0.0 {
            info.height = info.height.map(|k| k * info.uv_tile);
        }
    }
    let mut lines = vec![];
    let put = |file: &str, text: &str| -> Result<String, String> {
        let p = dir.join(file);
        std::fs::write(&p, text).map_err(|e| format!("{}: {e}", p.display()))?;
        Ok(p.display().to_string())
    };
    if ex.mtlx {
        let p = put("material.mtlx", &mtlx::document(&baked(&name, &info)))?;
        lines.push(format!("  mtlx: {p} (images)"));
        let pr = procedural(src, set, &name, &info, seed)?;
        if pr.graph_outputs.is_empty() {
            let _ = std::fs::remove_file(dir.join("material_procedural.mtlx"));
        } else {
            let p = put("material_procedural.mtlx", &mtlx::document(&pr.material))?;
            lines.push(format!(
                "  mtlx: {p} (nodegraph: {}{})",
                pr.graph_outputs.join(", "),
                if pr.image_outputs.is_empty() {
                    String::new()
                } else {
                    format!("; images: {}", pr.image_outputs.join(", "))
                }
            ));
        }
        if warn {
            lines.extend(missing_warnings(&pr.image_outputs, &pr.missing));
        }
    }
    if ex.usd {
        let o = usd::UsdOpts {
            height: info.height,
            emit: info.emit,
            opacity: info.opacity,
            uv_repeat: 1.0 / info.uv_tile,
        };
        let p = put("material.usda", &usd::document(&name, &o))?;
        lines.push(format!("  usd: {p}"));
    }
    Ok(lines)
}

/// The warnings for outputs kept as images: functions with no MaterialX equivalent. Mesh
/// inputs (`edge`, `wpos`, `fid`...), which a lone texture cannot know, get their own warning
/// with the reference part (see [`scene::reference`]).
fn missing_warnings(image_outputs: &[&str], missing: &translate::Missing) -> Vec<String> {
    let is_mesh = |m: &str| crate::eval::MESH.iter().any(|(n, _, _)| *n == m);
    let other: Vec<&String> = missing.iter().filter(|m| !is_mesh(m)).collect();
    let join = |v: &[&String]| v.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
    let mut out = vec![];
    if !other.is_empty() {
        out.push(format!(
            "WARN mtlx: {} kept as baked images, no MaterialX equivalent for: {} (translated outputs use standard MaterialX noise: same graph, not the same look)",
            image_outputs.join(", "),
            join(&other)
        ));
    }
    out
}

#[cfg(test)]
mod tests;
