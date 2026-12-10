//! sculta-tex: procedural textures for Sculta (opt-in crate, see `contribute/sculta-tex.md`).
//!
//! - `.ftex` language: a material in a few lines, rendered on CPU ([`build`], [`render`], [`SPEC`]);
//! - [`bake_glb`]: bakes the `mat(tex=...)` materials of a Sculta GLB into embedded PBR images;
//! - [`average_color`]: flat colour of a texture for formats without images (STEP, 3MF);
//! - [`preview`]: textured software renderer (IBL, shadows, ACES);
//! - [`check`] / [`write_textures`]: authoring helpers (`sculta tex`);
//! - [`interop`]: MaterialX / OpenUSD files next to the baked maps ([`write_textures_with`]).
//!
//! Ported from the standalone forma-tex crate.
pub mod ao;
pub mod bake;
pub mod brick;
mod codec;
#[expect(
    clippy::unwrap_used,
    reason = "ported from forma-tex: compiler invariants"
)]
pub mod eval;
pub mod font;
#[expect(
    clippy::unwrap_used,
    reason = "ported from forma-tex: checked invariants"
)]
pub mod glb;
pub mod interop;
pub mod library;
pub mod natural;
pub mod noise;
pub mod output;
mod par;
pub mod parse;
#[expect(
    clippy::unwrap_used,
    reason = "ported from forma-tex: checked invariants"
)]
pub mod preview;
pub mod surface;
mod util;
#[expect(
    clippy::unwrap_used,
    reason = "ported from forma-tex: checked invariants"
)]
pub mod uvgen;

use eval::{ev, ev_text, BlurPass, Buf, Compiled, Ctx, Lazy, Ty, N, V};
use output::Images;
use std::cell::Cell;
use std::path::Path;

pub use bake::{bake_glb, BakeOpts, Report};
pub use eval::{builtins, compile, compile_with, extra, Extra, EXTRAS};
pub use parse::{parse, Error};
pub use parse::{Param, Value};
pub use sculta_core::{TexRef, TexVal};

/// The `.ftex` language reference (compact, for LLM prompts and `sculta tex --spec`).
pub const SPEC: &str = include_str!("../SPEC.md");
/// Rarely needed details of [`SPEC`]: shape and text options, placement and UVs on Sculta parts.
pub const SPEC_MORE: &str = include_str!("../SPEC_MORE.md");
/// Recipes for natural materials (leather, rock, bark, marble, sand, grass), on demand.
pub const SPEC_NATURE: &str = include_str!("../SPEC_NATURE.md");
/// Topic `tex-mesh`: mesh inputs, low poly, look headers, layers, export settings.
pub const SPEC_MESH: &str = include_str!("../SPEC_MESH.md");

/// Compiles a `.ftex` source for one seed.
pub fn build(src: &str, seed: u32) -> Result<Compiled, Error> {
    compile(&parse(src)?, seed)
}

/// Compiles with overridden `param` values.
pub fn build_with(src: &str, seed: u32, set: &[(String, Value)]) -> Result<Compiled, Error> {
    compile_with(&parse(src)?, seed, set)
}

/// Per-pixel variable values, and the smallest text each one shows (see `Ctx::ink`).
struct Slots {
    v: Vec<Cell<V>>,
    text: Vec<Cell<f32>>,
    ink: Cell<f32>,
    /// Pass that last computed each on-demand slot, and the current pass.
    done: Vec<Cell<u32>>,
    pass: u32,
    /// Mesh inputs of the current sample (surface bakes).
    mesh: [f32; eval::MESH_W],
}

impl Slots {
    fn new(n: usize) -> Self {
        Slots {
            v: vec![Cell::new(eval::Z); n],
            text: vec![Cell::new(f32::INFINITY); n],
            ink: Cell::new(f32::INFINITY),
            done: vec![Cell::new(0); n],
            pass: 0,
            mesh: [0.0; eval::MESH_W],
        }
    }

    /// Starts an evaluation pass: on-demand slots of the previous one are stale.
    fn next_pass(&mut self) {
        self.pass = self.pass.wrapping_add(1);
        if self.pass == 0 {
            for d in &self.done {
                d.set(0);
            }
            self.pass = 1;
        }
    }

    fn get(&self, s: u16) -> V {
        self.v[s as usize].get()
    }

    fn ctx<'a>(
        &'a self,
        c: &'a Compiled,
        uv: [f32; 2],
        px: [u32; 2],
        res: u32,
        blurs: &'a [Buf],
    ) -> Ctx<'a> {
        Ctx {
            uv,
            px,
            slots: &self.v,
            blurs,
            res,
            tile: c.wrap,
            mesh: &self.mesh,
            ink: &self.ink,
            taint: &self.text,
            lazy: Some(Lazy {
                c,
                done: &self.done,
                pass: self.pass,
            }),
        }
    }

    /// Smallest text shown by the given slots.
    fn text_of(&self, slots: impl IntoIterator<Item = u16>) -> f32 {
        slots
            .into_iter()
            .map(|s| self.text[s as usize].get())
            .fold(f32::INFINITY, f32::min)
    }
}

fn run(
    c: &Compiled,
    slots: &mut Slots,
    uv: [f32; 2],
    px: [u32; 2],
    res: u32,
    blurs: &[Buf],
    need: Option<&[bool]>,
) {
    // a pass runs the statements before it that it reads; the outputs run them all
    let upto = need.map_or(c.stmts.len(), |n| n.len());
    let skip = |k: usize, slot: u16| c.lazy[slot as usize] || need.is_some_and(|n| !n[k]);
    // plain pass; `text()` notes in `ink` whether it drew anything at this sample
    slots.ink.set(f32::INFINITY);
    slots.next_pass();
    for (k, (slot, node)) in c.stmts[..upto].iter().enumerate() {
        if skip(k, *slot) {
            continue;
        }
        let v = ev(node, &slots.ctx(c, uv, px, res, blurs));
        slots.v[*slot as usize].set(v);
    }
    for t in &slots.text {
        t.set(f32::INFINITY);
    }
    if slots.ink.get() == f32::INFINITY && !c.blur_text.iter().any(|&b| b) {
        return;
    }
    // some text has ink here: run again, tracking which variables show it (rarer, slower)
    slots.next_pass();
    for (k, ((slot, node), &text)) in c.stmts[..upto].iter().zip(&c.stmt_text).enumerate() {
        if skip(k, *slot) {
            continue;
        }
        let cx = slots.ctx(c, uv, px, res, blurs);
        let v = if text {
            slots.ink.set(f32::INFINITY);
            ev_text(node, &cx)
        } else {
            ev(node, &cx)
        };
        slots.v[*slot as usize].set(v);
        slots.text[*slot as usize].set(if text { slots.ink.get() } else { f32::INFINITY });
    }
}

/// Runs `f` on a thread with a large stack (see `par`): the evaluator recurses deeper than
/// the default stack of a thread holds in unoptimised builds.
pub(crate) fn on_render_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    par::on_large_stack(f)
}

/// Full render at resolution `res` (blur passes, then the supersampled main pass), on a pool
/// of large-stack threads (see `render_pool`).
pub fn render(c: &Compiled, res: u32, aa: u32) -> Images {
    on_render_pool(|| render_here(c, res, aa, None))
}

/// Largest `emit` value kept (the bake writes values above 1 as an emissive strength).
pub const MAX_EMIT: f32 = 100.0;

/// Render of a texture reading the mesh inputs over the atlas of `surf` (see [`surface`]):
/// each sample takes the user `uv` and mesh values of the triangle under it; texels off the
/// charts stay 0. The relief keeps its strength per user `uv` unit whatever the atlas size.
pub fn render_surface(c: &Compiled, surf: &surface::Surface, aa: u32) -> Images {
    let mut img = on_render_pool(|| render_here(c, surf.res, aa, Some(surf)));
    img.bump *= surf.px_per_uv / surf.res as f32;
    img
}

/// Values of `slot` at each uv (`comb` per vertex: see [`Compiled::comb`]). The passes
/// (`blur`, `grad`, `dist`, `shadow`) it may read are rendered at `res`.
pub fn sample(c: &Compiled, slot: u16, uvs: &[[f32; 2]], res: u32) -> Vec<V> {
    on_render_pool(|| {
        let bufs = passes(c, res);
        crate::par::map_init(
            uvs.len(),
            || Slots::new(c.nslots),
            |slots: &mut Slots, i| {
                let uv = uvs[i];
                let px = [
                    (uv[0] * res as f32).max(0.0) as u32,
                    (uv[1] * res as f32).max(0.0) as u32,
                ];
                run(c, slots, uv, px, res, &bufs, None);
                slots.get(slot)
            },
        )
    })
}

fn render_here(c: &Compiled, res: u32, aa: u32, surf: Option<&surface::Surface>) -> Images {
    let bufs = passes(c, res);
    render_rest(c, res, aa, surf, bufs)
}

/// The buffers of the passes (`blur`, `grad`, `dist`, `shadow`) of `c`, at `res`.
fn passes(c: &Compiled, res: u32) -> Vec<Buf> {
    let r = res as usize;
    let mut bufs: Vec<Buf> = Vec::new();
    // passes that read the same variable (`grad(h)` and `shadow(h)`) evaluate it once
    let slot_of = |bp: &BlurPass, text: bool| match bp.node {
        N::Slot(k) if !text => Some((k, bp.w)),
        _ => None,
    };
    let keys: Vec<_> = c
        .blurs
        .iter()
        .zip(&c.blur_text)
        .map(|(bp, &t)| slot_of(bp, t))
        .collect();
    let mut kept: Vec<((u16, u8), Vec<f32>)> = Vec::new();
    for (i, (bp, &bp_text)) in c.blurs.iter().zip(&c.blur_text).enumerate() {
        let ch = bp.w as usize;
        let key = keys[i];
        let hit = key.and_then(|k| kept.iter().position(|e| e.0 == k));
        let (mut data, text) = if let Some(j) = hit {
            (kept[j].1.clone(), f32::INFINITY)
        } else {
            raw_pass(c, i, bp, bp_text, res, &bufs)
        };
        if let Some(k) = key {
            if hit.is_none() && keys[i + 1..].contains(&key) {
                kept.push((k, data.clone()));
            }
            // drop a copy no later pass needs
            kept.retain(|e| keys[i + 1..].contains(&Some(e.0)));
        }
        let ch = if let Some(s) = bp.shadow {
            data = noise::shadow(&data, r, s, c.wrap);
            1
        } else if bp.grad {
            data = noise::gradient(&data, r, res as f32, c.wrap);
            2
        } else if bp.dist {
            data = noise::distance(&data, r, c.wrap);
            1
        } else {
            noise::blur(&mut data, r, ch, bp.radius * res as f32, c.wrap);
            ch
        };
        bufs.push(Buf {
            res: r,
            ch,
            data,
            text,
        });
    }
    bufs
}

/// The input of pass `bp` evaluated over the image (inf and NaN as 0), and the text size it read.
fn raw_pass(
    c: &Compiled,
    i: usize,
    bp: &BlurPass,
    bp_text: bool,
    res: u32,
    bufs: &[Buf],
) -> (Vec<f32>, f32) {
    let r = res as usize;
    let ch = bp.w as usize;
    let rows: Vec<(Vec<f32>, f32)> = crate::par::map(r, |y| {
        let mut slots = Slots::new(c.nslots);
        let mut row = Vec::with_capacity(r * ch);
        let mut text = f32::INFINITY;
        for x in 0..r {
            let uv = [(x as f32 + 0.5) / res as f32, (y as f32 + 0.5) / res as f32];
            run(
                c,
                &mut slots,
                uv,
                [x as u32, y as u32],
                res,
                bufs,
                Some(&c.pass_need[i]),
            );
            let cx = slots.ctx(c, uv, [x as u32, y as u32], res, bufs);
            let v = if bp_text {
                slots.ink.set(f32::INFINITY);
                let v = ev_text(&bp.node, &cx);
                text = text.min(slots.ink.get());
                v
            } else {
                ev(&bp.node, &cx)
            };
            row.extend_from_slice(&v[..ch]);
        }
        (row, text)
    });
    let text = rows.iter().map(|r| r.1).fold(f32::INFINITY, f32::min);
    // an inf or NaN pixel would spread over the whole blur: it counts as 0, like the outputs
    let data: Vec<f32> = rows
        .into_iter()
        .flat_map(|r| r.0)
        .map(|v| if v.is_finite() { v } else { 0.0 })
        .collect();
    (data, text)
}

fn render_rest(
    c: &Compiled,
    res: u32,
    aa: u32,
    surf: Option<&surface::Surface>,
    bufs: Vec<Buf>,
) -> Images {
    let r = res as usize;

    let aa = aa.max(1);
    let inv = 1.0 / (aa * aa) as f32;
    let nx = c.extras.len();
    type Px = ([f32; 10], Vec<[f32; 3]>);
    let rows: Vec<Vec<Px>> = crate::par::map(r, |y| {
        let mut slots = Slots::new(c.nslots);
        let outputs: Vec<u16> = [
            Some(c.base.0),
            c.rough,
            c.metal,
            c.height,
            c.alpha,
            c.emit.map(|e| e.0),
        ]
        .into_iter()
        .flatten()
        .chain(c.extras.iter().map(|e| e.1))
        .collect();
        let mut text = f32::INFINITY;
        let mut out = Vec::with_capacity(r);
        for x in 0..r {
            let mut acc = [0.0f32; 10];
            let mut accx = vec![[0.0f32; 3]; nx];
            for sy in 0..aa {
                for sx in 0..aa {
                    let mut uv = [
                        (x as f32 + (sx as f32 + 0.5) / aa as f32) / res as f32,
                        (y as f32 + (sy as f32 + 0.5) / aa as f32) / res as f32,
                    ];
                    // surface bake: the user uv and the mesh values of the triangle here,
                    // anti-aliasing widths per user uv unit
                    let mut rres = res;
                    if let Some(s) = surf {
                        match s.at(uv[0] * res as f32, uv[1] * res as f32) {
                            None => continue,
                            Some((u, m)) => {
                                uv = u;
                                slots.mesh = m;
                                rres = s.px_per_uv.round().max(1.0) as u32;
                            }
                        }
                    }
                    run(c, &mut slots, uv, [x as u32, y as u32], rres, &bufs, None);
                    // only text that reaches an output map counts for legibility
                    text = text.min(slots.text_of(outputs.iter().copied()));
                    let rgb = |(s, t): (u16, Ty)| {
                        let b = slots.get(s);
                        if t == Ty::F {
                            [b[0], b[0], b[0]]
                        } else {
                            [b[0], b[1], b[2]]
                        }
                    };
                    let [br, bg, bb] = rgb(c.base);
                    let [er, eg, eb] = c.emit.map(rgb).unwrap_or([0.0; 3]);
                    let g = |s: Option<u16>, d: f32| s.map(|s| slots.get(s)[0]).unwrap_or(d);
                    let vals = [
                        br,
                        bg,
                        bb,
                        g(c.rough, 0.5),
                        g(c.metal, 0.0),
                        g(c.height, 0.5),
                        g(c.alpha, 1.0),
                        er,
                        eg,
                        eb,
                    ];
                    for k in 0..10 {
                        acc[k] += vals[k];
                    }
                    for (a, &e) in accx.iter_mut().zip(&c.extras) {
                        let v = rgb((e.1, e.2));
                        for k in 0..3 {
                            a[k] += v[k];
                        }
                    }
                }
            }
            for a in acc.iter_mut().chain(accx.iter_mut().flatten()) {
                *a = if a.is_finite() { *a * inv } else { 0.0 };
            }
            out.push((acc, accx));
        }
        c.record_text(text);
        out
    });
    let (px, pxx): (Vec<[f32; 10]>, Vec<Vec<[f32; 3]>>) = rows.into_iter().flatten().unzip();
    let extras = c
        .extras
        .iter()
        .enumerate()
        .map(|(k, e)| {
            let (lo, hi) = EXTRAS[e.0].range;
            let plane = pxx.iter().map(|p| p[k].map(|v| v.clamp(lo, hi))).collect();
            (e.0, plane)
        })
        .collect();
    Images {
        extras,
        res,
        base: px.iter().map(|p| [p[0], p[1], p[2]]).collect(),
        alpha: c.alpha.map(|_| px.iter().map(|p| p[6]).collect()),
        emit: c.emit.map(|_| {
            px.iter()
                .map(|p| {
                    // above 1: brighter than the colour (glTF emissive strength)
                    [
                        p[7].clamp(0.0, MAX_EMIT),
                        p[8].clamp(0.0, MAX_EMIT),
                        p[9].clamp(0.0, MAX_EMIT),
                    ]
                })
                .collect()
        }),
        rough: px.iter().map(|p| p[3]).collect(),
        metal: px.iter().map(|p| p[4]).collect(),
        height: px.iter().map(|p| p[5]).collect(),
        tile: c.tile,
        wrap: c.wrap,
        bump: c.bump,
    }
}

/// What [`check`] reports about a `.ftex` source.
#[derive(Clone, Debug)]
pub struct Info {
    pub statements: usize,
    pub size: u32,
    pub tile: bool,
    pub aa: u32,
    /// `(name, kind: "num"|"color"|"str", default as text)` of each `param`.
    pub params: Vec<(String, &'static str, String)>,
    /// Likely mistakes that still compile, see [`Compiled::warnings`].
    pub warnings: Vec<String>,
}

impl std::fmt::Display for Info {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "{} statements, size {}{}, aa {}",
            self.statements,
            self.size,
            if self.tile { " tile" } else { "" },
            self.aa
        )?;
        for (n, k, d) in &self.params {
            write!(f, "\n  param {n} ({k}) = {d}")?;
        }
        for w in &self.warnings {
            write!(f, "\n  WARN {w}")?;
        }
        Ok(())
    }
}

/// Compiles without rendering; errors carry the line number and a fix hint.
pub fn check(src: &str) -> Result<Info, String> {
    check_with(src, 1, &[])
}

/// [`check`] for a given seed and param overrides.
pub fn check_with(src: &str, seed: u32, set: &[(String, Value)]) -> Result<Info, String> {
    let prog = parse(src).map_err(|e| e.to_string())?;
    let c = compile_with(&prog, seed, set).map_err(|e| e.to_string())?;
    Ok(Info {
        statements: c.stmts.len(),
        size: c.size,
        tile: c.tile,
        aa: c.aa,
        params: prog
            .params
            .iter()
            .map(|q| (q.name.clone(), q.def.kind(), q.def.text()))
            .collect(),
        warnings: c.warnings,
    })
}

/// Renders the seeds of a `.ftex` source to `<out>/sNN/{base,orm,normal}.png` plus a lit
/// `<out>/contact.png` sheet (`size` 0 = the `.ftex` header). Returns one log line per file set.
pub fn write_textures(
    src: &str,
    seeds: &[u32],
    set: &[(String, Value)],
    size: u32,
    out: &Path,
) -> Result<Vec<String>, String> {
    write_textures_with(src, seeds, set, size, out, &interop::Export::default())
}

/// [`write_textures`], plus the standard files `ex` asks for in each seed directory
/// (MaterialX, OpenUSD and their hypbr-named maps, see [`interop`]).
pub fn write_textures_with(
    src: &str,
    seeds: &[u32],
    set: &[(String, Value)],
    size: u32,
    out: &Path,
    ex: &interop::Export,
) -> Result<Vec<String>, String> {
    let mut lines = vec![];
    let mut done = vec![];
    for &s in seeds {
        let t = std::time::Instant::now();
        let c = build_with(src, s, set).map_err(|e| e.to_string())?;
        // `--size` is a forced choice; the header is a minimum raised until text is legible
        let res = if size > 0 {
            size.clamp(16, 8192)
        } else {
            bake::auto_size(
                c.size,
                bake::text_fraction(std::slice::from_ref(&c)),
                0.0,
                bake::AUTO_SIZE_MAX.max(c.size),
            )
        };
        if s == seeds[0] {
            lines.extend(c.warnings.iter().map(|w| format!("WARN {w}")));
        }
        let img = render(&c, res, c.aa);
        let px = c.text_px(res);
        let nrm = output::normals(&img);
        let dir = out.join(format!("s{s:02}"));
        output::write_maps(&img, &nrm, &dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let text = px.map(|p| format!(", text {p:.0} px")).unwrap_or_default();
        lines.push(format!(
            "seed {s}: {res}px{text} in {:.2} s -> {}",
            t.elapsed().as_secs_f32(),
            dir.display()
        ));
        lines.extend(
            px.and_then(|p| bake::text_warning(&format!("seed {s}"), p))
                .map(|w| format!("WARN tex: {w}")),
        );
        if ex.any() {
            lines.extend(interop::write(
                src,
                set,
                s,
                &c,
                &img,
                &dir,
                ex,
                s == seeds[0],
            )?);
            if c.uses_mesh {
                let first = s == seeds[0];
                // the flat maps are written: a failed reference bake is a warning, not an error
                match interop::scene::reference(src, s, set, size, &dir, ex, first) {
                    Ok(l) => lines.extend(l),
                    Err(e) => lines.push(format!("WARN tex: reference part not baked: {e}")),
                }
            }
        }
        if done.is_empty() {
            lines.extend(aspect_warning(&c, set));
        }
        done.push((s, img, nrm));
    }
    let items: Vec<(u32, &Images, &[[f32; 3]])> =
        done.iter().map(|(s, i, n)| (*s, i, n.as_slice())).collect();
    let cs = out.join("contact.png");
    output::contact_sheet(&items, &cs).map_err(|e| format!("{}: {e}", cs.display()))?;
    lines.push(format!("contact sheet: {}", cs.display()));
    Ok(lines)
}

/// A standalone render reads `aspect` as 1 (square image) unless it is set: say so when the
/// script uses it, since on a face of the model it is width/height (`tile` ignores it).
fn aspect_warning(c: &Compiled, set: &[(String, Value)]) -> Option<String> {
    (c.uses_aspect && !c.tile && !set.iter().any(|(k, _)| k == "aspect")).then(|| {
        "WARN tex: reads `aspect`, 1 here (square image); on its face it is width/height: \
         preview with --set aspect=W/H"
            .to_string()
    })
}

/// Mean colour `[r, g, b, 1]` (display sRGB, averaged in linear light) of a texture rendered at
/// 64 px with its seed, constant params and first per-instance values: the flat colour to use
/// where images cannot be exported (STEP, 3MF, OBJ...). `.ftex` files are read under the same
/// policy as [`bake_glb`] (`opts.allow_fs`, `opts.fs_root`).
pub fn average_color(tex: &TexRef, base_dir: &Path, opts: &BakeOpts) -> Result<[f32; 4], String> {
    let src = bake::load_source(tex, base_dir, opts)?;
    let mut set = bake::tex_set(tex);
    for (k, l) in &tex.per {
        if let Some(v) = l.first() {
            set.push((
                k.clone(),
                match v {
                    TexVal::Num(x) => Value::Num(*x as f32),
                    TexVal::Str(s) => Value::Str(s.clone()),
                },
            ));
        }
    }
    let c = build_with(&src, tex.seed, &set).map_err(|e| e.to_string())?;
    let img = render(&c, 64, 1);
    let lin = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let srgb = |v: f32| {
        if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    let n = img.base.len().max(1) as f32;
    let mut acc = [0.0f32; 3];
    for p in &img.base {
        for k in 0..3 {
            acc[k] += lin(p[k]);
        }
    }
    Ok([srgb(acc[0] / n), srgb(acc[1] / n), srgb(acc[2] / n), 1.0])
}

/// Gives every textured material of `scene` the [`average_color`] of its texture (alpha kept):
/// the flat colour for image-less exports (STEP, 3MF, OBJ, STL...). Call it on a copy of the
/// scene; the first `.ftex` error aborts.
pub fn flatten_colors(
    scene: &mut sculta_core::Scene,
    base_dir: &Path,
    opts: &BakeOpts,
) -> Result<(), String> {
    let mut err = None;
    scene.map_materials(|m| {
        if let (Some(t), None) = (m.tex.as_deref(), &err) {
            match average_color(t, base_dir, opts) {
                Ok(c) => m.color = [c[0], c[1], c[2], m.color[3]],
                Err(e) => err = Some(format!("material '{}': {e}", m.name)),
            }
        }
    });
    err.map_or(Ok(()), Err)
}

/// Renders a (baked) GLB with the textured software renderer and returns RGB8 pixels
/// (`w * h * 3`). The GLB is Y-up in metres, as exported by Sculta.
pub fn preview(
    glb: &[u8],
    w: u32,
    h: u32,
    view: preview::View,
    opts: &preview::RenderOpts,
) -> Result<Vec<u8>, String> {
    Ok(preview::Scene::from_bytes(glb)?.render_with(w, h, view, opts))
}

/// [`preview`] written as a PNG file.
pub fn preview_png(
    glb: &[u8],
    out_png: &Path,
    w: u32,
    h: u32,
    view: preview::View,
    opts: &preview::RenderOpts,
) -> Result<(), String> {
    let rgb = preview(glb, w, h, view, opts)?;
    preview::write_png(out_png, w, h, &rgb)
}

/// True when the GLB carries at least one unbaked textured material (`extras.sculta_tex`).
pub fn has_tex(glb: &[u8]) -> bool {
    let n = (glb.len().min(
        20 + u32::from_le_bytes([
            *glb.get(12).unwrap_or(&0),
            *glb.get(13).unwrap_or(&0),
            *glb.get(14).unwrap_or(&0),
            *glb.get(15).unwrap_or(&0),
        ]) as usize,
    ))
    .max(20);
    glb.get(20..n)
        .is_some_and(|j| j.windows(10).any(|w| w == b"sculta_tex"))
}

fn png_rgb(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    util::png(w, h, 3, rgb)
}

/// Textured preview of a (baked, Y-up) GLB as PNG bytes, `size` x `size`, for the Sculta view
/// names `quad` (2x2: iso, front, right, top), `front`, `back`, `right`, `left`, `top`, `iso`.
pub fn preview_view_png(glb: &[u8], size: u32, view: &str) -> Result<Vec<u8>, String> {
    let orbit = |azimuth: f32, elevation: f32| preview::View::Orbit {
        azimuth,
        elevation,
        target: None,
        dist: None,
    };
    let named = |v: &str| {
        Ok(match v {
            "front" | "f" => orbit(0.0, 0.0),
            "back" | "b" => orbit(180.0, 0.0),
            "right" | "r" => orbit(90.0, 0.0),
            "left" | "l" => orbit(-90.0, 0.0),
            "top" | "t" => orbit(0.0, 90.0),
            "iso" | "hero" => orbit(35.0, 28.0),
            other => {
                return Err(format!(
                    "unknown view '{other}' (quad, front, back, right, left, top, iso)"
                ))
            }
        })
    };
    let size = size.clamp(16, 8192);
    let scene = preview::Scene::from_bytes(glb)?;
    let opts = preview::RenderOpts::default();
    if !matches!(view, "quad" | "all") {
        return png_rgb(
            size,
            size,
            &scene.render_with(size, size, named(view)?, &opts),
        );
    }
    let half = (size / 2).max(8);
    let (w, mut out) = (half as usize * 2, vec![0u8; (half as usize * 2).pow(2) * 3]);
    for (k, v) in ["iso", "front", "right", "top"].iter().enumerate() {
        let tile = scene.render_with(half, half, named(v)?, &opts);
        let (ox, oy) = ((k % 2) * half as usize, (k / 2) * half as usize);
        for y in 0..half as usize {
            let (src, dst) = (y * half as usize * 3, ((oy + y) * w + ox) * 3);
            out[dst..dst + half as usize * 3].copy_from_slice(&tile[src..src + half as usize * 3]);
        }
    }
    png_rgb(half * 2, half * 2, &out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_reports_params_and_errors() {
        let info = check("size 128 tile\nparam usure = 0.5 [0..1]\nbase = rgb(usure)").unwrap();
        assert_eq!((info.size, info.tile, info.params.len()), (128, true, 1));
        assert!(
            info.to_string().contains("param usure (num) = 0.5"),
            "{info}"
        );
        let e = check("base = fmb(pos)").unwrap_err();
        assert!(e.contains("fbm") && e.contains('1'), "{e}");
    }

    #[test]
    fn average_color_of_inline_texture() {
        let t = TexRef {
            src: "size 64\nbase = rgb(0.2, 0.4, 0.6)".into(),
            ..TexRef::default()
        };
        let c = average_color(&t, Path::new("."), &BakeOpts::default()).unwrap();
        assert!(
            (c[0] - 0.2).abs() < 0.01
                && (c[1] - 0.4).abs() < 0.01
                && (c[2] - 0.6).abs() < 0.01
                && c[3] == 1.0,
            "{c:?}"
        );
    }

    #[test]
    fn spec_is_compact() {
        // size: tests/spec_budget.rs
        assert!(SPEC.contains("fbm") && SPEC.contains("mat("));
        // every built-in (from the registry) is documented, as `name(` or in a list of names
        let words = |t: &str| -> Vec<String> {
            t.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .map(str::to_string)
                .collect()
        };
        let (a, b, c) = (words(SPEC), words(SPEC_MORE), words(SPEC_MESH));
        for f in builtins() {
            assert!(
                a.iter().chain(&b).chain(&c).any(|w| w == f),
                "SPEC lacks `{f}`"
            );
            // and named in SPEC.md itself, the page agents read, if only in its list of what
            // `tex-more` / `tex-mesh` explain
            assert!(a.iter().any(|w| w == f), "SPEC.md does not name `{f}`");
        }
    }

    #[test]
    fn bake_then_preview() {
        let mut m = sculta_core::primitives::make_box(1.0, 0.6, 0.3, 1);
        m.materials = vec![sculta_core::Material {
            name: "oak".into(),
            tex: Some(Box::new(TexRef {
                src: "size 64 tile\nbase = rgb(0.9,0.1,0.1)".into(),
                ..TexRef::default()
            })),
            ..sculta_core::Material::default()
        }];
        m.faces.iter_mut().for_each(|f| f.mat_id = 0);
        let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
        assert!(has_tex(&glb));
        let (baked, _) = bake_glb(&glb, Path::new("."), &BakeOpts::default()).unwrap();
        assert!(!has_tex(&baked));
        let rgb = preview(
            &baked,
            96,
            96,
            preview::View::Overview,
            &preview::RenderOpts::default(),
        )
        .unwrap();
        // the red texture shows at the image centre
        let c = &rgb[(48 * 96 + 48) * 3..][..3];
        assert!(c[0] > 100 && c[0] > c[1].saturating_mul(2), "{c:?}");
        for v in ["quad", "front", "top", "iso"] {
            let png = preview_view_png(&baked, 64, v).unwrap();
            assert_eq!(&png[1..4], b"PNG");
        }
        assert!(preview_view_png(&baked, 64, "nope").is_err());
    }

    #[test]
    fn preview_cuts_mask_texels_out() {
        // a red box, alpha 0.3 (cut out at 0.5) or 0.7 (kept): the centre of the view
        let centre_red = |alpha: f32| {
            let mut m = sculta_core::primitives::make_box(1.0, 1.0, 1.0, 1);
            m.materials = vec![sculta_core::Material {
                name: "cut".into(),
                tex: Some(Box::new(TexRef {
                    src: format!("size 64 tile\nbase = rgb(0.9,0.1,0.1)\nalpha = {alpha}"),
                    ..TexRef::default()
                })),
                ..sculta_core::Material::default()
            }];
            m.faces.iter_mut().for_each(|f| f.mat_id = 0);
            let glb = sculta_core::export::write_glb_bytes(&m, true).unwrap();
            let (baked, _) = bake_glb(&glb, Path::new("."), &BakeOpts::default()).unwrap();
            let mut g = glb::Glb::from_bytes(&baked).unwrap();
            g.json["materials"][0]["alphaMode"] = serde_json::json!("MASK");
            g.json["materials"][0]["alphaCutoff"] = serde_json::json!(0.5);
            let rgb = preview(
                &g.to_bytes().unwrap(),
                64,
                64,
                preview::View::Overview,
                &preview::RenderOpts::default(),
            )
            .unwrap();
            let c = &rgb[(32 * 64 + 32) * 3..][..3];
            c[0] > 80 && c[0] > c[1].saturating_mul(2)
        };
        assert!(centre_red(0.7), "kept");
        assert!(!centre_red(0.3), "cut out");
    }

    #[test]
    fn write_textures_writes_maps_and_contact_sheet() {
        let dir = std::env::temp_dir().join(format!("sculta_tex_test_{}", std::process::id()));
        let lines =
            write_textures("size 32\nbase = rgb(rand(0,1))", &[1, 2], &[], 0, &dir).unwrap();
        assert_eq!(lines.len(), 3);
        assert!(dir.join("s02/base.png").exists() && dir.join("contact.png").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_textures_warns_once_when_aspect_is_left_at_one() {
        let dir = std::env::temp_dir().join(format!("sculta_tex_aspect_{}", std::process::id()));
        let src = "size 32\nbase = rgb(uv.x*aspect)";
        let warn = |set: &[(String, Value)], src: &str| {
            let l = write_textures(src, &[1, 2], set, 0, &dir).unwrap();
            l.iter()
                .filter(|l| l.starts_with("WARN") && l.contains("aspect"))
                .count()
        };
        assert_eq!(warn(&[], src), 1);
        // set by --set, unused, or a tile texture (aspect ignored): no warning
        assert_eq!(warn(&[("aspect".into(), Value::Num(3.0))], src), 0);
        assert_eq!(warn(&[], "size 32\nbase = rgb(uv.x)"), 0);
        assert_eq!(warn(&[], "size 32 tile\nbase = rgb(uv.x*aspect)"), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
