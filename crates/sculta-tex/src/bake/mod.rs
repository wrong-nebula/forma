//! GLB baking: turns the textured materials of a Sculta GLB (`extras.sculta_tex`, metric
//! `TEXCOORD_0`, `_INST`) into embedded PBR images. Port of forma-tex `apply`.
use crate::glb::{Glb, PrimRef, CLAMP_TO_EDGE, REPEAT};
use crate::output::{self, Images};
use crate::parse::Value;
use crate::uvgen;
use sculta_core::{TexRef, TexVal};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

mod atlas;
pub mod cache;
mod charts;
mod encode;
mod extras;
mod material;
mod order;
mod palette;
#[cfg(test)]
mod tests;
pub use {atlas::MAX_IMAGE, order::*};
use {
    atlas::{atlas_grid, fit_cells, grid_of, pot_size},
    charts::{chart_info, charts, layout_charts, parse_layout, read_geo, ChartStat, Geo, Layout},
    encode::{
        jpeg_bytes, mul_n, mul_p, png_bytes, q8, Maps, MAT_BYTES_WARN, NORMAL_JPEG_Q,
        NORMAL_PNG_BUDGET,
    },
    material::bake_material,
};

/// Options of [`bake_glb`].
#[derive(Clone, Debug)]
pub struct BakeOpts {
    /// JPEG quality of the base colour image (1..=100).
    pub jpeg_quality: u8,
    /// The GLB is Y-up (Sculta default export); overridden by `asset.extras.sculta_yup` when
    /// present. `order=` axes are script axes (Z-up).
    pub yup: bool,
    /// Allow `tex="file.ftex"` sources (read under `base_dir`); inline sources always work.
    pub allow_fs: bool,
    /// Upper bound of the per-variant texture size in pixels (previews, tests).
    pub max_size: u32,
    /// Largest side of a baked image (atlases included): 2048 by default (web, mobile), up to
    /// [`MAX_IMAGE`]. Text that would not stay legible may raise one atlas, with a warning.
    pub max_image: u32,
    /// A normal map heavier than this as PNG is written as a fine JPEG (bytes; 1 MiB).
    pub normal_png_budget: usize,
    /// Merge the opaque parts that share a material into one mesh (fewer draw calls; a merged
    /// part can no longer be moved or animated on its own). Off by default.
    pub merge: bool,
    /// When set, `.ftex` files must resolve (after canonicalisation) inside this directory,
    /// like `load()` with `--allow-import-dir` (`Scene::fs_import_root`).
    pub fs_root: Option<std::path::PathBuf>,
    /// The MCP's `--root` folders (`Scene::fs_import_roots`): with any set, `.ftex` files must
    /// lie in one of them (or in `fs_root`), as for every other file a script reads.
    pub fs_roots: Vec<std::path::PathBuf>,
    /// Raise the `.ftex` header size (never a `mat(size=)`) so that text is legible and small
    /// labelled objects get enough pixels, see [`auto_size`].
    pub auto_size: bool,
    /// Directory of the persistent bake cache ([`cache`]); `None`: every bake renders.
    /// Off by default; [`Self::with_env_max`] turns it on (see [`cache::default_dir`]).
    pub cache: Option<std::path::PathBuf>,
    /// Iteration bake (`eval --draft`, `SCULTA_TEX_DRAFT=1`): images capped at
    /// [`DRAFT_MAX_IMAGE`], one sample per pixel (`aa 1`), no cap warnings. About ten times
    /// faster on large fur; the cache keeps draft and final cells apart. Off by default.
    pub draft: bool,
}

/// Largest image side of a draft bake ([`BakeOpts::draft`]).
pub const DRAFT_MAX_IMAGE: u32 = 512;

/// Cap height in texture pixels the automatic size aims for, and below which the bake warns.
pub const TEXT_PX_TARGET: f32 = 16.0;
pub const TEXT_PX_MIN: f32 = 12.0;
/// Default largest image side ([`BakeOpts::max_image`]).
pub const DEFAULT_MAX_IMAGE: u32 = 2048;
/// Metres per repeat of a tiling texture when `mat(tile=)` is not given.
pub const DEFAULT_TILE_M: f32 = 0.5;

impl BakeOpts {
    /// `SCULTA_TEX_MAX` (e.g. 1024 for mobile, 4096 for close-ups) sets [`Self::max_image`]
    /// and [`Self::max_size`]; `SCULTA_TEX_NORMAL_PNG_KB` sets [`Self::normal_png_budget`]
    /// (0: normal maps always JPEG); `SCULTA_TEX_MERGE=1` sets [`Self::merge`]; `SCULTA_TEX_DRAFT=1` sets [`Self::draft`];
    /// `SCULTA_TEX_CACHE` (a directory, or `off`) sets [`Self::cache`], on by default. An
    /// invalid value is ignored.
    pub fn with_env_max(mut self) -> Self {
        self.cache = cache::default_dir();
        if let Ok(v) = std::env::var("SCULTA_TEX_MERGE") {
            self.merge = matches!(v.trim(), "1" | "true" | "yes");
        }
        if let Some(kb) = std::env::var("SCULTA_TEX_NORMAL_PNG_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            self.normal_png_budget = kb.saturating_mul(1024);
        }
        if let Ok(v) = std::env::var("SCULTA_TEX_DRAFT") {
            if matches!(v.trim(), "1" | "true" | "yes") {
                self = self.drafted();
            }
        }
        if let Some(m) = std::env::var("SCULTA_TEX_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|m| (16..=MAX_IMAGE).contains(m))
        {
            let m = if self.draft {
                m.min(DRAFT_MAX_IMAGE)
            } else {
                m
            };
            self.max_image = m;
            self.max_size = m;
        }
        self
    }

    /// The same options as a draft bake ([`Self::draft`]).
    pub fn drafted(mut self) -> Self {
        self.draft = true;
        self.max_size = self.max_size.min(DRAFT_MAX_IMAGE);
        self.max_image = self.max_image.min(DRAFT_MAX_IMAGE);
        self
    }
}

/// Largest per-cell size the automatic increase reaches.
pub const AUTO_SIZE_MAX: u32 = 2048;
/// Texture pixels per metre of the largest face showing a non-tile texture (1 px/mm).
const PX_PER_M: f32 = 1000.0;

/// Size (power of two, `size..=limit`, never below `size`) such that the smallest text, drawn
/// `text` of the image side tall, is at least [`TEXT_PX_TARGET`] pixels, and such that a face
/// `extent` metres long gets [`PX_PER_M`] (within 256..=2048). `None` / 0 = not applicable.
pub fn auto_size(size: u32, text: Option<f32>, extent: f32, limit: u32) -> u32 {
    let mut need = 0.0f32;
    if let Some(f) = text.filter(|f| *f > 0.0) {
        // 0.5 px of slack: a text already at 15.9 px does not double the texture
        need = (TEXT_PX_TARGET - 0.5) / f;
    }
    if extent > 0.0 {
        need = need.max((extent * PX_PER_M).clamp(256.0, 2048.0));
    }
    let mut s = size;
    while (s as f32) < need && s * 2 <= limit {
        s *= 2;
    }
    s
}

/// Probes the smallest text of compiled variants (cap height / image side) with a small render.
pub(crate) fn text_fraction(cs: &[crate::Compiled]) -> Option<f32> {
    crate::par::map(cs.len(), |i| {
        let c = &cs[i];
        if !c.has_text {
            return None;
        }
        crate::render(c, 96, 1);
        c.text_px(1)
    })
    .into_iter()
    .flatten()
    .reduce(f32::min)
}

pub(crate) fn text_warning(name: &str, px: f32) -> Option<String> {
    (px < TEXT_PX_MIN).then(|| {
        format!(
            "text in '{name}' is {px:.0} px tall (min {TEXT_PX_MIN:.0}) — raise size= or text size"
        )
    })
}

impl Default for BakeOpts {
    fn default() -> Self {
        BakeOpts {
            jpeg_quality: 90,
            yup: true,
            allow_fs: true,
            max_size: DEFAULT_MAX_IMAGE,
            max_image: DEFAULT_MAX_IMAGE,
            normal_png_budget: NORMAL_PNG_BUDGET,
            merge: false,
            fs_root: None,
            fs_roots: Vec::new(),
            auto_size: true,
            cache: None,
            draft: false,
        }
    }
}

/// What [`bake_glb`] did: one line per textured material.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Number of materials that received textures.
    pub materials: usize,
    /// Total size of the embedded images in bytes.
    pub image_bytes: usize,
    /// Wall time in seconds.
    pub seconds: f32,
    /// One human-readable line per material.
    pub lines: Vec<String>,
    /// One line per material whose smallest text stays under [`TEXT_PX_MIN`] pixels.
    pub warnings: Vec<String>,
}

impl Report {
    /// One-line summary (`tex: 2 materials baked, 310 KB, 0.42 s (oak: ...; felt: ...)`),
    /// followed by one `WARN tex: ...` line per warning.
    pub fn summary(&self) -> String {
        let mut s = format!(
            "tex: {} material{} baked, {} KB, {:.2} s ({})",
            self.materials,
            if self.materials == 1 { "" } else { "s" },
            self.image_bytes / 1024,
            self.seconds,
            self.lines.join("; ")
        );
        for w in &self.warnings {
            s.push_str("\nWARN tex: ");
            s.push_str(w);
        }
        s
    }
}

/// `.ftex` source of a [`TexRef`]: inline when `src` contains `=`, else a `.ftex` file
/// resolved against `base_dir`, subject to `opts.allow_fs`, `opts.fs_root` and `opts.fs_roots`.
pub fn load_source(tex: &TexRef, base_dir: &Path, opts: &BakeOpts) -> Result<String, String> {
    if tex.src.contains('=') {
        return Ok(tex.src.clone());
    }
    if !opts.allow_fs {
        return Err(format!(
            "tex=\"{}\": file access is disabled, use an inline source",
            tex.src
        ));
    }
    if !tex.src.to_ascii_lowercase().ends_with(".ftex") {
        return Err(format!(
            "tex=\"{}\": expected a .ftex path or an inline source (containing '=')",
            tex.src
        ));
    }
    // the same confinement as `load()`/`import()` (CLI --allow-import-dir, MCP --root)
    let path = sculta_core::scene::resolve_confined_path(
        &base_dir.join(&tex.src),
        true,
        opts.fs_root.as_deref(),
        &opts.fs_roots,
    )
    .map_err(|e| format!("tex=\"{}\": {e}", tex.src))?;
    std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
}

fn tex_value(v: &TexVal) -> Value {
    match v {
        TexVal::Num(x) => Value::Num(*x as f32),
        TexVal::Str(s) => Value::Str(s.clone()),
    }
}

/// Constant overrides (`TexRef.set`) as `.ftex` param values.
pub fn tex_set(tex: &TexRef) -> Vec<(String, Value)> {
    tex.set
        .iter()
        .map(|(k, v)| (k.clone(), tex_value(v)))
        .collect()
}

/// `order=` of a script (Z-up axes) as an [`Order`] in the Y-up frame used by [`instance_indices`]:
/// script `y` is glTF `-z`, script `z` is glTF `y`. `angle` is counter-clockwise seen from above.
pub fn script_order(s: &str) -> Result<Order, String> {
    let t = s.trim();
    if matches!(t, "" | "angle" | "-angle" | "default") {
        return parse_order(t);
    }
    let mut out = String::new();
    let mut neg = false;
    for ch in t.chars() {
        match ch {
            '-' => neg = true,
            '+' => neg = false,
            'x' | 'y' | 'z' => {
                let (axis, flip) = match ch {
                    'x' => ('x', false),
                    'y' => ('z', true),
                    _ => ('y', false),
                };
                if neg != flip {
                    out.push('-');
                }
                out.push(axis);
                neg = false;
            }
            _ => {
                return Err(format!(
                    "order=\"{s}\": unknown (use angle, -angle, x, -x, y, z, xz, x-y...)"
                ))
            }
        }
    }
    let mut o = parse_order(&out).map_err(|_| format!("order=\"{s}\": no axis"))?;
    o.text = t.to_string();
    Ok(o)
}

/// Bakes every material carrying `extras.sculta_tex` (a [`TexRef`]) of a Sculta GLB:
/// compiles its `.ftex` (file under `base_dir` or inline), renders the variants, rewrites
/// `TEXCOORD_0`, adds `TANGENT`, embeds base (JPEG; RGBA PNG and `alphaMode: "BLEND"` when the
/// `.ftex` sets `alpha`) + ORM + normal (PNG) images, strips `_INST` and the extras. A GLB without textured material is returned unchanged (same bytes).
///
/// - tileable `.ftex`, one variant: `uv = metric uv / tile`, sampler `REPEAT`;
/// - several variants (`variants=`, per-instance params): atlas, one cell per variant; each UV
///   chart of an instance shows a random window of its cell at the metric scale (`tile` metres
///   per cell, shrunk uniformly when the chart is larger);
/// - non-tileable `.ftex`: the whole image fills each UV chart that shows it (`mat(layout=)`, see
///   [`layout_charts`]: by default the main chart of each instance and the charts shaped like it,
///   every chart when the `.ftex` reads `face`); the other charts sample a constant swatch in the
///   cell's padding: border average of the image (or `edge=`), flat normal;
/// - `.ftex` reading the inputs `face` / `aspect`: one atlas cell per (variant, face kind,
///   aspect cluster) in use, see `plan_cells`; each chart takes the cell of its kind and aspect.
/// - images: power-of-two sides, at most [`MAX_IMAGE`] (Quick Look / RealityKit), no extension.
///
/// Instances: `_INST` ids (param index = id - 1); faces without id are split in connected
/// components numbered by `order`.
pub fn bake_glb(
    glb_bytes: &[u8],
    base_dir: &Path,
    opts: &BakeOpts,
) -> Result<(Vec<u8>, Report), String> {
    // the renders of the bake run nested in its parallel loops: keep them all on the
    // large-stack render pool
    crate::on_render_pool(|| bake_glb_here(glb_bytes, base_dir, opts))
}

fn bake_glb_here(
    glb_bytes: &[u8],
    base_dir: &Path,
    opts: &BakeOpts,
) -> Result<(Vec<u8>, Report), String> {
    let t0 = Instant::now();
    let mut glb = Glb::from_bytes(glb_bytes)?;
    let mut todo: Vec<(usize, String, TexRef)> = vec![];
    for (mi, m) in glb.json["materials"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let Some(t) = m.get("extras").and_then(|e| e.get("sculta_tex")) else {
            continue;
        };
        let name = m["name"].as_str().unwrap_or("material").to_string();
        let tex: TexRef = serde_json::from_value(t.clone())
            .map_err(|e| format!("material '{name}': invalid extras.sculta_tex ({e})"))?;
        todo.push((mi, name, tex));
    }
    if todo.is_empty() {
        return Ok((glb_bytes.to_vec(), Report::default()));
    }
    let world = glb.mesh_world_matrices();
    let mut report = Report::default();
    let groups = share_groups(&glb.json, &todo);
    let mut dropped: Vec<usize> = vec![];
    for (gi, (mi, name, tex)) in todo.iter().enumerate() {
        let (mi, name, tex) = (*mi, name.clone(), tex.clone());
        let Some(members) = groups.get(&gi) else {
            continue; // baked with the first material of its group
        };
        // primitives of every member, retargeted to this material
        let mut parts = material::Parts::default();
        let mut prims: Vec<PrimRef> = vec![];
        for (q, &g) in members.iter().enumerate() {
            let mq = todo[g].0;
            for p in glb
                .primitives()
                .into_iter()
                .filter(|p| p.material == Some(mq))
            {
                glb.json["meshes"][p.mesh]["primitives"][p.prim]["material"] =
                    serde_json::json!(mi);
                prims.push(PrimRef {
                    material: Some(mi),
                    ..p
                });
                parts.of.push(q);
            }
            if members.len() > 1 {
                parts.texs.push(todo[g].2.clone());
            }
            if q > 0 {
                dropped.push(mq);
            }
        }
        if let Some(m) = glb.json["materials"][mi].as_object_mut() {
            let empty = m
                .get_mut("extras")
                .and_then(|e| e.as_object_mut())
                .is_some_and(|e| {
                    e.remove("sculta_tex");
                    e.is_empty()
                });
            if empty {
                m.remove("extras");
            }
        }
        if prims.is_empty() {
            continue;
        }
        let (mut line, warn) = bake_material(
            &mut glb,
            &world,
            mi,
            &name,
            &tex,
            &prims,
            &parts,
            base_dir,
            opts,
            &mut report.image_bytes,
        )
        .map_err(|e| format!("material '{name}': {e}"))?;
        report.materials += 1;
        if members.len() > 1 {
            line.push_str(&format!(
                " [{} materials '{name}' share one atlas]",
                members.len()
            ));
        }
        report.lines.push(line);
        report.warnings.extend(warn);
    }
    drop_materials(&mut glb.json, &dropped);
    if opts.merge {
        let m = glb.merge_by_material()?;
        report.lines.push(format!(
            "merged by material: {} -> {} draw calls (merged parts are no longer nodes)",
            m.draws_before, m.draws_after
        ));
    }
    let out = glb.to_bytes()?;
    report.seconds = t0.elapsed().as_secs_f32();
    Ok((out, report))
}

/// Groups the textured materials that can share one bake: same name, same glTF settings, same
/// texture settings and the same params set (values may differ: they become per-instance lists).
/// Key: index in `todo` of each group's first material; value: indices of its members.
fn share_groups(
    json: &serde_json::Value,
    todo: &[(usize, String, TexRef)],
) -> HashMap<usize, Vec<usize>> {
    let key = |(mi, name, tex): &(usize, String, TexRef)| {
        let mut m = json["materials"][*mi].clone();
        if let Some(o) = m.as_object_mut() {
            o.remove("extras");
        }
        let mut t = tex.clone();
        let mut names: Vec<String> = t.set.drain(..).map(|x| x.0).collect();
        names.extend(t.per.drain(..).map(|x| x.0));
        names.sort();
        (
            name.clone(),
            m.to_string(),
            serde_json::to_string(&t).unwrap_or_default(),
            names,
        )
    };
    let keys: Vec<_> = todo.iter().map(key).collect();
    let mut out: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..todo.len() {
        match (0..i).find(|&j| keys[j] == keys[i] && out.contains_key(&j)) {
            Some(j) => out.get_mut(&j).map(|v| v.push(i)).unwrap_or(()),
            None => {
                out.insert(i, vec![i]);
            }
        }
    }
    out
}

/// Removes the materials no primitive uses any more and renumbers the references.
fn drop_materials(json: &mut serde_json::Value, dropped: &[usize]) {
    if dropped.is_empty() {
        return;
    }
    let Some(mats) = json["materials"].as_array_mut() else {
        return;
    };
    let n = mats.len();
    let mut new = vec![usize::MAX; n];
    let mut k = 0;
    for (i, slot) in new.iter_mut().enumerate() {
        if !dropped.contains(&i) {
            *slot = k;
            k += 1;
        }
    }
    let mut i = 0;
    mats.retain(|_| {
        i += 1;
        !dropped.contains(&(i - 1))
    });
    if let Some(meshes) = json["meshes"].as_array_mut() {
        for p in meshes
            .iter_mut()
            .filter_map(|m| m["primitives"].as_array_mut())
            .flatten()
        {
            if let Some(mi) = p["material"].as_u64() {
                p["material"] = serde_json::json!(new[mi as usize]);
            }
        }
    }
}

/// Normal map of `mat(detail=)`: a tileable `.ftex` whose `height` is fine relief repeated every
/// `detail_tile` metres on `TEXCOORD_1`. It takes the seed and the params it declares of the
/// material. Returns (RGB bytes, side in pixels, metres per tile).
fn bake_detail(
    tex: &TexRef,
    base_dir: &Path,
    opts: &BakeOpts,
    set: &[(String, Value)],
    max_size: u32,
) -> Result<(Vec<u8>, u32, f32), String> {
    let r = TexRef {
        src: tex.detail.clone(),
        ..TexRef::default()
    };
    let src = load_source(&r, base_dir, opts).map_err(|e| format!("detail=: {e}"))?;
    let prog = crate::parse(&src).map_err(|e| format!("detail=: {e}"))?;
    let own: Vec<(String, Value)> = set
        .iter()
        .filter(|(k, _)| prog.params.iter().any(|q| &q.name == k))
        .cloned()
        .collect();
    let c = crate::compile_with(&prog, tex.seed, &own).map_err(|e| format!("detail=: {e}"))?;
    if !c.tile {
        return Err("detail=: the .ftex must tile (header `size N tile`)".into());
    }
    if c.height.is_none() {
        return Err("detail=: the .ftex sets no `height` (a detail is relief only)".into());
    }
    let size = pot_size(c.size.clamp(16, max_size), max_size);
    let img = crate::render(&c, size, c.aa);
    let rgb = output::normals(&img)
        .iter()
        .flat_map(|n| {
            [
                q8(n[0] * 0.5 + 0.5),
                q8(n[1] * 0.5 + 0.5),
                q8(n[2] * 0.5 + 0.5),
            ]
        })
        .collect();
    let tile = if tex.detail_tile > 0.0 {
        tex.detail_tile
    } else {
        0.1
    };
    Ok((rgb, size, tile))
}
