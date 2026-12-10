//! Baking one material: variants, atlas cells, images, glTF wiring.
use super::cache;
use super::extras::{self, constant};
use super::palette;
use super::{
    atlas_grid, auto_size, bake_detail, chart_info, charts, fit_cells, grid_of, instance_indices,
    jpeg_bytes, layout_charts, load_source, output, parse_layout, png_bytes, pot_size, q8,
    read_geo, script_order, tex_set, tex_value, text_fraction, text_warning, uvgen, BakeOpts,
    ChartStat, Geo, Glb, HashMap, Layout, Maps, Path, PrimRef, TexRef, Value, AUTO_SIZE_MAX,
    CLAMP_TO_EDGE, MAT_BYTES_WARN, MAX_IMAGE, NORMAL_JPEG_Q, REPEAT, TEXT_PX_MIN,
};
use crate::surface::{SurfTri, Surface};
use serde_json::json;

#[expect(clippy::too_many_arguments, reason = "internal step of bake_glb")]
pub(super) fn bake_material(
    glb: &mut Glb,
    world: &[[f32; 16]],
    mi: usize,
    name: &str,
    tex: &TexRef,
    prims: &[PrimRef],
    parts: &Parts,
    base_dir: &Path,
    opts: &BakeOpts,
    image_bytes: &mut usize,
) -> Result<(String, Vec<String>), String> {
    // materials sharing this one's `.ftex` (see `share_groups`): the params they all set alike
    // stay constant, the others become per-instance lists once instances are numbered
    let common;
    let tex = if parts.texs.len() > 1 {
        common = common_part(&parts.texs);
        &common
    } else {
        tex
    };
    let src = load_source(tex, base_dir, opts)?;
    let order = script_order(&tex.order)?;
    let set = tex_set(tex);
    let mut per: Vec<(String, Vec<Value>)> = tex
        .per
        .iter()
        .map(|(k, l)| (k.clone(), l.iter().map(tex_value).collect()))
        .collect();
    let seed = tex.seed;
    let tile_m = if tex.tile > 0.0 {
        tex.tile
    } else {
        super::DEFAULT_TILE_M
    };
    let tile_len = tile_m;
    let build_set = |s: u32, set: &[(String, Value)]| {
        let mut c = crate::build_with(&src, s, set).map_err(|e| e.to_string())?;
        if opts.draft {
            c.aa = 1;
        }
        // `depth`: real relief whatever the tile (bump 1 = 3 % of the tile)
        if c.depth > 0.0 {
            c.bump = c.depth / (0.03 * tile_len);
        }
        Ok::<_, String>(c)
    };
    let c0 = build_set(seed, &set)?;
    // extension outputs (`coat`, `sheen`...): a plane each in the maps
    let xs: Vec<usize> = c0.extras.iter().map(|e| e.0).collect();
    let max_size = opts.max_size.clamp(16, MAX_IMAGE);
    let mut max_image = opts.max_image.clamp(16, MAX_IMAGE);
    let mut size = (if tex.size > 0 { tex.size } else { c0.size }).clamp(16, max_size);
    // `mat(size=)` is a forced choice; the `.ftex` header is a minimum.
    let auto = opts.auto_size && tex.size == 0;
    let auto_limit = AUTO_SIZE_MAX.min(max_size);
    let header = size;
    let grown = |size: u32| {
        if size != header {
            format!(
                " (auto size {header}->{size} for small text or 1 px/mm; `mat(size={header})` keeps it)"
            )
        } else {
            String::new()
        }
    };

    // --- geometry and instances (labels are global to the material)
    let mut geo: Vec<Geo> = vec![];
    let mut centers: Vec<[f32; 3]> = vec![];
    // Param index of tagged instances (`inst - 1`); None = untagged component, numbered by `order`.
    let mut fixed: Vec<Option<usize>> = vec![];
    // part (sharing material) of each instance
    let mut inst_part: Vec<usize> = vec![];
    for (pi, &p) in prims.iter().enumerate() {
        let part = parts.of.get(pi).copied().unwrap_or(0);
        let (mut g, pos, idx, inst) = read_geo(glb, p, world)?;
        let nt = idx.len() / 3;
        let tri_inst: Vec<u32> = (0..nt).map(|t| inst[idx[t * 3] as usize]).collect();
        let free: Vec<u32> = (0..nt)
            .filter(|&t| tri_inst[t] == 0)
            .flat_map(|t| [idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]])
            .collect();
        let (comp, _) = uvgen::split_instances(&pos, &free, 1e-5);
        let mut tagged: HashMap<u32, u32> = HashMap::new();
        let mut comps: HashMap<u32, u32> = HashMap::new();
        let mut acc: Vec<([f64; 3], f64)> = vec![];
        let base = centers.len() as u32;
        for t in 0..nt {
            let next = base + acc.len() as u32;
            let l = if tri_inst[t] > 0 {
                *tagged.entry(tri_inst[t]).or_insert_with(|| {
                    fixed.push(Some(tri_inst[t] as usize - 1));
                    next
                })
            } else {
                *comps.entry(comp[idx[t * 3] as usize]).or_insert_with(|| {
                    fixed.push(None);
                    next
                })
            };
            if l == next {
                acc.push(([0.0; 3], 0.0));
                inst_part.push(part);
            }
            let a = &mut acc[(l - base) as usize];
            for c in t * 3..t * 3 + 3 {
                g.lab.push(l);
                for d in 0..3 {
                    a.0[d] += g.pcw[c][d] as f64;
                }
                a.1 += 1.0;
            }
        }
        centers.extend(
            acc.iter()
                .map(|(s, c)| [(s[0] / c) as f32, (s[1] / c) as f32, (s[2] / c) as f32]),
        );
        geo.push(g);
    }
    let nv0: usize = geo.iter().map(|g| g.nv).sum();
    let n_inst = centers.len();
    // `instance_indices` and `order` work in the Y-up glTF frame.
    let is_yup = glb.json["asset"]["extras"]["sculta_yup"]
        .as_bool()
        .unwrap_or(opts.yup);
    let yup = |c: &[f32; 3]| if is_yup { *c } else { [c[0], c[2], -c[1]] };
    let centers: Vec<[f32; 3]> = centers.iter().map(yup).collect();
    let mut inst_idx: Vec<usize> = fixed.iter().map(|f| f.unwrap_or(0)).collect();
    let n_parts = parts.texs.len().max(1);
    for q in 0..n_parts {
        let free: Vec<usize> = (0..n_inst)
            .filter(|&i| fixed[i].is_none() && inst_part[i] == q)
            .collect();
        let free_centers: Vec<[f32; 3]> = free.iter().map(|&i| centers[i]).collect();
        let (free_idx, _) = instance_indices(&free_centers, &order, 0.0);
        for (&i, &k) in free.iter().zip(&free_idx) {
            inst_idx[i] = k;
        }
    }
    if parts.texs.len() > 1 {
        per = merge_parts(&parts.texs, &tex.set, &inst_part, &mut inst_idx);
    }
    let n_seed = (tex.variants.max(1) as usize).clamp(1, n_inst.max(1));
    let seed_var = uvgen::assign_variants(&centers, n_seed, seed, 6);
    let (var, variants) = plan_variants(&per, &inst_idx, &seed_var, n_seed);
    let n_var = variants.len();

    // Inputs `face` / `aspect` the .ftex reads and the material does not set itself.
    let free_input = |n: &str| !tex.set.iter().any(|x| x.0 == n) && !per.iter().any(|x| x.0 == n);
    let by_face = c0.uses_face && free_input("face");
    let by_aspect = c0.uses_aspect && !c0.tile && free_input("aspect");
    // Faces that show the image of a non-tile texture; the others get the edge colour.
    let layout = parse_layout(&tex.layout)?;
    let edge_rgb = if tex.edge.is_empty() {
        None
    } else {
        Some(crate::parse::parse_color(&tex.edge).ok_or_else(|| {
            format!(
                "edge=\"{}\": not a colour (use \"#rrggbb\" or a name)",
                tex.edge
            )
        })?)
    };
    let mut warn: Vec<String> = c0.warnings.iter().map(|w| format!("{name}: {w}")).collect();
    // vertex colours do not survive the new geometry: say so rather than drop them silently
    if prims.iter().any(|p| {
        glb.json["meshes"][p.mesh]["primitives"][p.prim]["attributes"]
            .get("COLOR_0")
            .is_some()
    }) {
        warn.push(format!(
            "'{name}': vertex colours (COLOR_0) dropped: a textured material takes its colours \
             from the texture"
        ));
    }
    if tex.size > max_size && !opts.draft {
        warn.push(format!(
            "'{name}': size={} capped at {max_size}px (SCULTA_TEX_MAX=4096 raises the cap)",
            tex.size
        ));
    }
    if tex.size > 0 && !tex.size.is_power_of_two() {
        warn.push(format!(
            "size={} of '{name}' rounds up to {} (images are powers of two)",
            tex.size,
            tex.size.next_power_of_two()
        ));
    }
    if !c0.uses_color && !free_input("color") {
        warn.push(format!(
            "color= of '{name}' ignored: the .ftex neither reads `color` nor declares `param color`"
        ));
    }
    if c0.tile && (layout.is_some() || edge_rgb.is_some()) {
        warn.push(format!(
            "layout=/edge= of '{name}' ignored: the texture tiles (they apply to non-tile textures)"
        ));
    }
    let one_tile = c0.tile && n_var <= 1 && !by_face;
    if c0.tile && by_face {
        warn.push(format!(
            "'{name}' tiles but reads `face`: each face gets its own copy of the tile, stretched to the face (no metric repeat). To keep the metric repeat, drop `face` and give each kind of face its own tiling mat: `| mat(\"side\", ...) | mat(\"top\", tex=..., tile=..., faces=\"top\")` (faces=top|bottom|sides, by normal)"
        ));
    }
    if tex.shift && !one_tile {
        warn.push(format!(
            "shift= of '{name}' ignored: it offsets a single repeating tile (a tiling texture, variants=1, no per-face input)"
        ));
    }
    if tex.origin.is_some() && !one_tile {
        warn.push(format!(
            "origin= of '{name}' ignored: it places a single repeating tile (a tiling texture, variants=1, no per-face input)"
        ));
    }
    let mode = if c0.tile {
        Layout::All
    } else {
        layout.unwrap_or(if by_face { Layout::All } else { Layout::Main })
    };

    pub(super) type Baked = (
        Maps,
        Vec<Vec<[f32; 2]>>,
        u32,
        String,
        Option<f32>,
        Vec<Option<[f32; 3]>>,
        extras::Flat,
    );
    let (mut maps, uvs, wrap, info, text_px, consts, flat): Baked = if c0.uses_mesh {
        if n_var > 1 {
            return Err(
                "a .ftex reading mesh inputs (wpos, n, fid, iid, edge, curv) bakes one \
                        set of params per material: give each its own material name \
                        (mat(\"wood_b\", tex=\"wood.ftex\", tint=...)), or vary it per instance with iid"
                    .into(),
            );
        }
        // triangles in the script frame (Z up), metres
        let fr = |c: [f32; 3]| if is_yup { [c[0], -c[2], c[1]] } else { c };
        let mut tris: Vec<SurfTri> = vec![];
        let mut first_chart = 0u32;
        for g in &geo {
            let (chart, nc) = charts(g);
            for (t, &ch) in chart.iter().enumerate() {
                tris.push(SurfTri {
                    p: [0, 1, 2].map(|k| fr(g.pcw[t * 3 + k])),
                    n: [0, 1, 2].map(|k| fr(g.ncw[t * 3 + k])),
                    uv: [0, 1, 2].map(|k| g.uvc[t * 3 + k]),
                    inst: g.lab[t * 3],
                    chart: first_chart + ch,
                });
            }
            first_chart += nc as u32;
        }
        // the header size is the atlas side (no automatic increase: the charts share it)
        let res = pot_size(size, max_size);
        // copies of a part share their charts when the texture reads nothing that tells them
        // apart (wpos, n, iid...): the atlas holds each distinct part once
        let (laid, shared) = if c0.uses_world {
            (tris.clone(), (0..tris.len()).collect())
        } else {
            crate::surface::share_copies(&tris)
        };
        if laid.len() < tris.len() {
            let n = |v: &[SurfTri]| {
                v.iter()
                    .map(|t| t.inst)
                    .collect::<std::collections::HashSet<_>>()
                    .len()
            };
            warn.push(format!(
                "'{name}': {} copies share the charts of {} part(s) (the texture reads no world input)",
                n(&tris),
                n(&laid)
            ));
        }
        let surf = Surface::build_ao(&laid, res, tile_m, seed, c0.uses_ao)?;
        if surf.overlap > 0 {
            warn.push(format!(
                "'{name}': {} texels are claimed by two UV charts (overlapping UVs)",
                surf.overlap
            ));
        }
        let mut img = crate::render_surface(&c0, &surf, c0.aa);
        // texels off the charts: the mean of the others (neutral distant mip levels)
        let off: Vec<bool> = (0..res * res)
            .map(|i| {
                surf.at((i % res) as f32 + 0.5, (i / res) as f32 + 0.5)
                    .is_none()
            })
            .collect();
        let on = off.iter().filter(|o| !**o).count().max(1) as f32;
        let mut mean = [0.0f32; 3];
        for (p, _) in img.base.iter().zip(&off).filter(|x| !*x.1) {
            for k in 0..3 {
                mean[k] += p[k] / on;
            }
        }
        for (p, _) in img.base.iter_mut().zip(&off).filter(|x| *x.1) {
            *p = mean;
        }
        let n = output::normals(&img);
        let mut m = Maps::new(res, res, c0.alpha.is_some(), c0.emit.is_some(), &xs);
        m.paste(&img, &n, 0, 0, 0);
        let mut k = 0usize;
        let uvs = geo
            .iter()
            .map(|g| {
                let nt = g.pc.len() / 3;
                let v: Vec<[f32; 2]> = (k..k + nt)
                    .flat_map(|t| surf.corner_uv[shared[t]])
                    .collect();
                k += nt;
                v
            })
            .collect();
        (
            m,
            uvs,
            CLAMP_TO_EDGE,
            format!(
                "surface atlas {res}px, {:.0} px/m, {} charts",
                surf.density, surf.charts
            ),
            c0.text_px(res),
            xs.iter().map(|&i| constant(&[&c0], i)).collect(),
            extras::flat(&[&c0]),
        )
    } else if one_tile {
        if auto {
            size = auto_size(
                size,
                text_fraction(std::slice::from_ref(&c0)),
                0.0,
                auto_limit,
            );
        }
        // power of two: REPEAT textures and Quick Look / RealityKit
        size = pot_size(size, max_size);
        let cell = cache::cell(&c0, size, c0.aa, &xs, opts.cache.as_deref());
        let mut m = Maps::new(size, size, c0.alpha.is_some(), c0.emit.is_some(), &xs);
        m.paste_cell(&cell, 0, 0, 0);
        // `shift=1`: each instance shows the tile from its own random offset, keyed like the
        // variants (tagged instances by their list index, free ones by position order)
        let off = |l: u32| -> [f32; 2] {
            if !tex.shift {
                return [0.0; 2];
            }
            let l = l as usize;
            let key = inst_idx[l] as u32 | u32::from(fixed[l].is_some()) << 31;
            let h = crate::noise::hash_u32(seed ^ key.wrapping_mul(0x9E37_79B1) ^ 0x5A1F);
            [
                crate::noise::u01(h),
                crate::noise::u01(crate::noise::hash_u32(h ^ 1)),
            ]
        };
        // `origin=`: every face's UVs start at that world point (its UV, by the face's own
        // affine map), so joints line up across faces and parts
        let start = |g: &Geo| -> Vec<[f32; 2]> {
            let Some(o) = tex.origin else {
                return vec![[0.0; 2]; g.uvc.len() / 3];
            };
            let o = if is_yup { [o[0], o[2], -o[1]] } else { o };
            let (chart, nc) = charts(g);
            let mut at: Vec<Option<[f32; 2]>> = vec![None; nc];
            for (t, &c) in chart.iter().enumerate() {
                if at[c as usize].is_none() {
                    at[c as usize] = uv_at(&g.pcw[t * 3..t * 3 + 3], &g.uvc[t * 3..t * 3 + 3], o);
                }
            }
            chart
                .iter()
                .map(|&c| at[c as usize].unwrap_or([0.0; 2]))
                .collect()
        };
        let uvs = geo
            .iter()
            .map(|g| {
                let st = start(g);
                g.uvc
                    .iter()
                    .zip(&g.lab)
                    .enumerate()
                    .map(|(k, (uv, &l))| {
                        let (o, s) = (off(l), st[k / 3]);
                        [
                            (uv[0] - s[0]) / tile_m + o[0],
                            (uv[1] - s[1]) / tile_m + o[1],
                        ]
                    })
                    .collect()
            })
            .collect();
        (
            m,
            uvs,
            REPEAT,
            format!("tile {size}px = {tile_m} m{}", grown(size)),
            c0.text_px(size),
            xs.iter().map(|&i| constant(&[&c0], i)).collect(),
            extras::flat(&[&c0]),
        )
    } else {
        // charts of every primitive: (chart per triangle, metric UV box per chart, first chart index)
        let up = if is_yup { 1 } else { 2 };
        let mut per_geo: Vec<(Vec<u32>, Vec<[f32; 4]>, usize)> = vec![];
        let mut all: Vec<(usize, u8, f32)> = vec![];
        let mut stats: Vec<ChartStat> = vec![];
        for g in &geo {
            let (chart, nc) = charts(g);
            let (bb, kind, va) = chart_info(g, &chart, nc, up);
            let mut variant = vec![0usize; nc];
            let mut inst = vec![0u32; nc];
            for (t, &ch) in chart.iter().enumerate() {
                variant[ch as usize] = var[g.lab[t * 3] as usize];
                inst[ch as usize] = g.lab[t * 3];
            }
            let off = all.len();
            all.extend((0..nc).map(|k| {
                (
                    variant[k],
                    kind[k],
                    (bb[k][2] - bb[k][0]) / (bb[k][3] - bb[k][1]),
                )
            }));
            stats.extend((0..nc).map(|k| ChartStat {
                inst: inst[k],
                area: va[k].1,
                n: va[k].0,
                kind: kind[k],
                aspect: all[off + k].2,
            }));
            per_geo.push((chart, bb, off));
        }
        let n_charts = all.len();
        let shows = layout_charts(&stats, mode);
        let n_edge = shows.iter().filter(|s| !**s).count();
        // Cells are planned for the charts showing the image; the edge charts of an instance take
        // the swatch of the cell of its largest such chart (or of its largest chart).
        let mut anchor: HashMap<u32, usize> = HashMap::new();
        for (i, c) in stats.iter().enumerate() {
            let a = anchor.entry(c.inst).or_insert(i);
            let b = (shows[*a], stats[*a].area);
            if (shows[i], c.area) > b {
                *a = i;
            }
        }
        let planned: Vec<usize> = (0..n_charts)
            .filter(|&i| shows[i] || anchor[&stats[i].inst] == i)
            .collect();
        let sub: Vec<(usize, u8, f32)> = planned.iter().map(|&i| all[i]).collect();
        let pad = 8u32;
        let (want_face, want_aspect) = (by_face, by_aspect);
        let (sub_cell, cells, by_face, by_aspect, folded) =
            fit_cells(&sub, n_var, by_face, by_aspect, pad, MAX_IMAGE);
        if let Some(cap) = folded {
            warn.push(format!(
                "'{name}': {n_var} variants do not fit a {MAX_IMAGE}px atlas; \
                 {cap} kept (the others reuse them), no split by face/aspect"
            ));
        } else if (want_face, want_aspect) != (by_face, by_aspect) {
            warn.push(format!(
                "'{name}': {n_var} variants split by {} do not fit a {MAX_IMAGE}px atlas; \
                 no split by {}",
                if want_face && want_aspect {
                    "face/aspect"
                } else if want_face {
                    "face"
                } else {
                    "aspect"
                },
                if want_face && !by_face {
                    "face/aspect"
                } else {
                    "aspect"
                },
            ));
        }
        let mut cell_of = vec![usize::MAX; n_charts];
        for (&i, &c) in planned.iter().zip(&sub_cell) {
            cell_of[i] = c;
        }
        for i in 0..n_charts {
            if cell_of[i] == usize::MAX {
                cell_of[i] = cell_of[anchor[&stats[i].inst]];
            }
        }
        let n_cells = cells.len();
        // atlas: grid of square cells, one per cell, power-of-two sides
        let (cols, rows) = grid_of(n_cells);
        let compiled: Result<Vec<crate::Compiled>, String> = crate::par::map(cells.len(), |i| {
            let (v, kind, aspect) = cells[i];
            let (over, sv) = &variants[v];
            let mut s = set.clone();
            s.extend(over.iter().cloned());
            if by_face {
                s.push(("face".into(), Value::Num(kind as f32)));
            }
            if by_aspect {
                s.push(("aspect".into(), Value::Num(aspect)));
            }
            build_set(seed.wrapping_add(*sv), &s)
        })
        .into_iter()
        .collect();
        let compiled = compiled?;
        if auto {
            // a non-tile texture also follows the size of the largest face showing it
            let extent = if c0.tile {
                0.0
            } else {
                per_geo
                    .iter()
                    .flat_map(|g| g.1.iter().enumerate().map(move |(k, b)| (g.2 + k, b)))
                    .filter(|(i, _)| shows[*i])
                    .map(|(_, b)| (b[2] - b[0]).max(b[3] - b[1]))
                    .fold(0.0, f32::max)
            };
            let text = text_fraction(&compiled);
            let mut want = auto_size(size, text, extent, auto_limit);
            // legible text may raise this atlas above `max_image` (never above MAX_IMAGE)
            let need = (cols * want).next_power_of_two().min(MAX_IMAGE);
            // ... only when its text would stay under TEXT_PX_MIN within the cap and is legible
            // at the wanted cell size (many cells of a fixed size shrink to fit the cap too)
            let capped = atlas_grid(cols, rows, want, pad, max_image).map_or(0.0, |g| g.0 as f32);
            if text.is_some_and(|f| f * capped < TEXT_PX_MIN && f * want as f32 >= TEXT_PX_MIN)
                && need > max_image
            {
                warn.push(format!(
                    "'{name}': atlas raised to {need}px (> {max_image}) to keep its text legible"
                ));
                max_image = need;
            }
            // the automatic increase never makes the atlas exceed its limit
            while want > size && cols * want > max_image {
                want /= 2;
            }
            size = want;
        }
        let size0 = size;
        let (content, cell_px, aw, ah) = match atlas_grid(cols, rows, size, pad, max_image) {
            Some(g) => g,
            None => {
                let g = atlas_grid(cols, rows, size, pad, MAX_IMAGE).ok_or_else(|| {
                    format!("'{name}': {n_cells} cells do not fit a {MAX_IMAGE}px atlas")
                })?;
                warn.push(format!(
                    "'{name}': {n_cells} cells need a {}px atlas (> {max_image})",
                    g.2.max(g.3)
                ));
                g
            }
        };
        size = content;
        // cells whose programs fold to the same tree (an input or parameter they do not read)
        // are rendered once
        let mut first: HashMap<String, usize> = HashMap::new();
        let src: Vec<usize> = compiled
            .iter()
            .enumerate()
            .map(|(i, c)| *first.entry(c.render_key()).or_insert(i))
            .collect();
        let uniq: Vec<usize> = (0..compiled.len()).filter(|&i| src[i] == i).collect();
        let done: Vec<cache::Cell> = crate::par::map(uniq.len(), |k| {
            let c = &compiled[uniq[k]];
            cache::cell(c, size, c.aa, &xs, opts.cache.as_deref())
        });
        let at: HashMap<usize, usize> = uniq.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let imgs: Vec<&cache::Cell> = src.iter().map(|i| &done[at[i]]).collect();
        let text_px = compiled
            .iter()
            .filter_map(|c| c.text_px(size))
            .reduce(f32::min);
        // Edge swatch of each cell: its border average (or `edge=`), flat normal, painted in the
        // top-left corner of the cell's padding.
        let swatch: Vec<([f32; 3], f32, f32)> = imgs
            .iter()
            .map(|cell| {
                let (c, r, mt) = cell.swatch;
                (edge_rgb.unwrap_or(c), r, mt)
            })
            .collect();
        let mut m = Maps::new(aw, ah, c0.alpha.is_some(), c0.emit.is_some(), &xs);
        // unused atlas area: mean swatch (keeps distant mip levels neutral)
        let k = swatch.len().max(1) as f32;
        let mean = swatch.iter().fold(([0.0f32; 3], 0.0f32, 0.0f32), |a, s| {
            (
                [
                    a.0[0] + s.0[0] / k,
                    a.0[1] + s.0[1] / k,
                    a.0[2] + s.0[2] / k,
                ],
                a.1 + s.1 / k,
                a.2 + s.2 / k,
            )
        });
        m.fill(0, 0, aw, ah, mean);
        for (v, cell) in imgs.into_iter().enumerate() {
            let (cx, cy) = (v as u32 % cols, v as u32 / cols);
            m.paste_cell(cell, cx * cell_px + pad, cy * cell_px + pad, pad);
            if n_edge > 0 {
                m.fill(cx * cell_px, cy * cell_px, pad, pad, swatch[v]);
            }
        }
        let half = 0.5 / size as f32;
        let uvs = geo
            .iter()
            .zip(&per_geo)
            .map(|(g, (chart, bb, off))| {
                g.uvc
                    .iter()
                    .enumerate()
                    .map(|(c, uv)| {
                        let (l, ch) = (g.lab[c], chart[c / 3]);
                        let b = bb[ch as usize];
                        let (w, h) = ((b[2] - b[0]).max(1e-9), (b[3] - b[1]).max(1e-9));
                        let cell = cell_of[off + ch as usize] as u32;
                        if !shows[off + ch as usize] {
                            // edge chart: isotropic, 2 px across, centred in the swatch
                            let k = 2.0 / w.max(h);
                            let (x0, y0) = (
                                (cell % cols * cell_px) as f32 + pad as f32 * 0.5,
                                (cell / cols * cell_px) as f32 + pad as f32 * 0.5,
                            );
                            return [
                                (x0 + (uv[0] - 0.5 * (b[0] + b[2])) * k) / aw as f32,
                                (y0 + (uv[1] - 0.5 * (b[1] + b[3])) * k) / ah as f32,
                            ];
                        }
                        let mut u = [(uv[0] - b[0]) / w, (uv[1] - b[1]) / h];
                        if c0.tile {
                            // window proportional to the real size, stable random offset per chart
                            let span = tile_m.max(w).max(h);
                            let (fx, fy) = (w / span, h / span);
                            let hsh = crate::noise::hash_u32(
                                l.wrapping_mul(7919) ^ ch.wrapping_mul(104_729) ^ seed,
                            );
                            let (ox, oy) = (
                                crate::noise::u01(hsh) * (1.0 - fx),
                                crate::noise::u01(crate::noise::hash_u32(hsh)) * (1.0 - fy),
                            );
                            u = [ox + u[0] * fx, oy + u[1] * fy];
                        }
                        let (x0, y0) = (
                            (cell % cols * cell_px + pad) as f32,
                            (cell / cols * cell_px + pad) as f32,
                        );
                        let (uu, vv) = (u[0].clamp(half, 1.0 - half), u[1].clamp(half, 1.0 - half));
                        [
                            (x0 + uu * size as f32) / aw as f32,
                            (y0 + vv * size as f32) / ah as f32,
                        ]
                    })
                    .collect()
            })
            .collect();
        let info = format!(
            "{n_inst} instance{}, {n_var} variant{}{}, atlas {aw}x{ah}{}{}, {}",
            if n_inst == 1 { "" } else { "s" },
            if n_var == 1 { "" } else { "s" },
            if by_face || by_aspect {
                format!(" ({n_cells} cells by face/aspect)")
            } else {
                String::new()
            },
            grown(size0),
            // the content shrinks by the padding when the cell is the power of two
            if size + 2 * pad < size0 {
                format!(" (size {size0}->{size})")
            } else {
                String::new()
            },
            if c0.tile {
                format!("{tile_m} m per cell")
            } else if n_edge > 0 {
                format!(
                    "image on {} of {n_charts} faces, edge colour on {n_edge}",
                    n_charts - n_edge
                )
            } else {
                format!("image on {n_charts} faces")
            }
        );
        let all: Vec<&crate::Compiled> = compiled.iter().collect();
        let consts = xs.iter().map(|&i| constant(&all, i)).collect();
        let flat = extras::flat(&all);
        (m, uvs, CLAMP_TO_EDGE, info, text_px, consts, flat)
    };

    // --- detail: its normal map replaces the texture's own. A tile texture repeats it on
    // TEXCOORD_0 (KHR_texture_transform scale: TEXCOORD_1 is the lightmap in engines); an
    // atlas reads it on metric TEXCOORD_1
    let mut detail = if tex.detail.is_empty() {
        None
    } else {
        Some(bake_detail(tex, base_dir, opts, &set, max_size)?)
    };
    // a single repeating tile with its own relief: the detail is blended into it (one normal
    // map, the tile's joints and the detail's grain both show); an atlas keeps the detail alone
    let mut composed: Option<(Vec<u8>, u32, u32)> = None;
    if let (Some((rgb, ds, dt)), true) = (&detail, c0.height.is_some()) {
        if one_tile && !c0.uses_mesh {
            composed = Some(compose_normals(
                &maps.nrm,
                maps.w,
                maps.h,
                rgb,
                *ds,
                tile_m / dt,
                max_size,
            ));
            detail = None;
        } else {
            warn.push(format!(
                "height of '{name}' dropped: detail= supplies the only normal map (glTF has one per material; a single repeating tile blends both)"
            ));
        }
    }
    // --- geometry: weld + tangents (drops `_INST`); tangents follow the normal map's UVs
    let detail_uv1 = detail.is_some() && (c0.uses_mesh || !one_tile);
    let mut nv1 = 0;
    for (g, uv) in geo.iter().zip(&uvs) {
        let uv1: Vec<[f32; 2]> = match &detail {
            Some((_, _, dt)) if detail_uv1 => {
                g.uvc.iter().map(|u| [u[0] / dt, u[1] / dt]).collect()
            }
            _ => vec![],
        };
        let (pos, nrm, uv, uv1, idx) = uvgen::compact2(&g.pc, &g.nc, uv, &uv1);
        let tan = uvgen::tangents(&pos, &nrm, if detail_uv1 { &uv1 } else { &uv }, &idx);
        nv1 += pos.len();
        glb.set_geometry(g.p, &pos, &nrm, &idx, Some(&uv), Some(&tan));
        if detail_uv1 {
            glb.set_uv1(g.p, &uv1);
        }
    }
    // roughness / metalness the .ftex leaves unset: the script's `mat(roughness=, metallic=)`
    // when it sets one, else the .ftex defaults (0.5, 0)
    let pbr = &glb.json["materials"][mi]["pbrMetallicRoughness"];
    let dflt = sculta_core::Material::default();
    let factor = |k: &str, core: f32, ftex: f32| match pbr[k].as_f64() {
        Some(v) if (v as f32 - core).abs() > 1e-6 => v as f32,
        _ => ftex,
    };
    let rough_k = flat
        .0
        .map(|v| v.unwrap_or_else(|| factor("roughnessFactor", dflt.roughness, 0.5)));
    let metal_k = flat
        .1
        .map(|v| v.unwrap_or_else(|| factor("metallicFactor", dflt.metallic, 0.0)));
    for (k, ch) in [(rough_k, 1), (metal_k, 2)] {
        if let Some(v) = k {
            let b = q8(v);
            maps.orm.chunks_exact_mut(3).for_each(|p| p[ch] = b);
        }
    }
    // constant maps are not written: factors instead (rough/metal), no normal map (flat height)
    let orm_map = rough_k.is_none() || metal_k.is_none();
    // a dielectric with varying roughness: one grey channel (roughness), metallicFactor 0
    let rough_only = orm_map && metal_k == Some(0.0);
    let normal_map = detail.is_some() || composed.is_some() || flat.2.is_none();
    // --- images + material
    let q = opts.jpeg_quality.clamp(1, 100);
    // base colour JPEG (RGBA PNG with `alpha`: JPEG has no alpha, blended material); ORM and
    // normals PNG: JPEG bends the normals and leaks metalness into dielectrics (both go JPEG
    // only past a size budget, see below)
    let (b, (o, n)) = crate::par::join(
        || match &maps.alpha {
            None if c0.look.lossless => png_bytes(maps.w, maps.h, 3, &maps.base),
            None => jpeg_bytes(maps.w, maps.h, &maps.base, q),
            Some(a) => {
                let rgba: Vec<u8> = maps
                    .base
                    .chunks_exact(3)
                    .zip(a)
                    .flat_map(|(c, &a)| [c[0], c[1], c[2], a])
                    .collect();
                png_bytes(maps.w, maps.h, 4, &rgba)
            }
        },
        || {
            crate::par::join(
                || {
                    if rough_only {
                        let g: Vec<u8> = maps.orm.chunks_exact(3).map(|p| p[1]).collect();
                        png_bytes(maps.w, maps.h, 1, &g).map(Some)
                    } else {
                        orm_map
                            .then(|| png_bytes(maps.w, maps.h, 3, &maps.orm))
                            .transpose()
                    }
                },
                || match (&detail, &composed) {
                    (_, Some((rgb, w, h))) => png_bytes(*w, *h, 3, rgb).map(Some),
                    (Some((rgb, ds, _)), None) => png_bytes(*ds, *ds, 3, rgb).map(Some),
                    (None, None) if normal_map => png_bytes(maps.w, maps.h, 3, &maps.nrm).map(Some),
                    (None, None) => Ok(None),
                },
            )
        },
    );
    let (mut b, mut o, mut n) = (b?, o?, n?);
    let mut relief = String::new();
    // weight: a large fur base colour (RGBA, alpha = hair height) becomes 256 colours, its
    // alpha snapped to the layer steps so every hair stays in the same shells
    if let (Some(a), Some([shells, ..]), false) = (&maps.alpha, c0.look.shells, c0.look.lossless) {
        if b.len() > super::extras::EXT_PNG_BUDGET {
            if let Some(p) = palette::shell_png(maps.w, maps.h, &maps.base, a, shells)? {
                if p.len() < b.len() {
                    relief = format!(", base 256 colours ({} KB as RGBA)", b.len() / 1024);
                    b = p;
                }
            }
        }
    }
    // weight: a lossless normal map over the budget falls back to a fine JPEG (4:4:4, q >= 95),
    // which keeps the relief closer than a half-size PNG would (fabric weaves vanish at half size)
    let mut n_mime = "image/png";
    if detail.is_none() && n.as_ref().is_some_and(|n| n.len() > opts.normal_png_budget) {
        let png_kb = n.as_ref().map_or(0, Vec::len) / 1024;
        let j = match &composed {
            Some((rgb, w, h)) => jpeg_bytes(*w, *h, rgb, q.max(NORMAL_JPEG_Q))?,
            None => jpeg_bytes(maps.w, maps.h, &maps.nrm, q.max(NORMAL_JPEG_Q))?,
        };
        relief += &format!(", normal JPEG ({png_kb} KB as PNG)");
        n = Some(j);
        n_mime = "image/jpeg";
    }
    // a large roughness-only map (grey, metallicFactor 0: nothing to leak into) goes JPEG too
    let mut o_mime = "image/png";
    if rough_only && !c0.look.lossless {
        if let Some(png) = o
            .as_ref()
            .filter(|o| o.len() > super::extras::EXT_PNG_BUDGET)
        {
            let g: Vec<u8> = maps.orm.chunks_exact(3).flat_map(|p| [p[1]; 3]).collect();
            let j = jpeg_bytes(maps.w, maps.h, &g, q.max(NORMAL_JPEG_Q))?;
            if j.len() < png.len() {
                o = Some(j);
                o_mime = "image/jpeg";
            }
        }
    }
    // `emit`: emissive colour, encoded like the opaque base colour; values above 1 scale the
    // map down and become the emissive strength
    let (e, glow) = match &maps.emit {
        Some(e) => {
            // the strength follows the 99.5th percentile: one hot texel must not darken the rest
            let mut v: Vec<f32> = e.iter().copied().filter(|v| *v > 0.0).collect();
            let top = if v.is_empty() {
                1.0
            } else {
                let k = (v.len() - 1) * 995 / 1000;
                v.select_nth_unstable_by(k, f32::total_cmp);
                v[k].max(1.0)
            };
            let px: Vec<u8> = e.iter().map(|&v| q8(v / top)).collect();
            (Some(jpeg_bytes(maps.w, maps.h, &px, q)?), top)
        }
        None => (None, 1.0),
    };
    let bytes = b.len()
        + o.as_ref().map_or(0, Vec::len)
        + n.as_ref().map_or(0, Vec::len)
        + e.as_ref().map_or(0, Vec::len);
    *image_bytes += bytes;
    if bytes > MAT_BYTES_WARN {
        // which image weighs, and the size that fits: the bytes follow the pixel count
        let mut parts: Vec<(&str, usize)> = [
            ("base", b.len()),
            ("orm", o.as_ref().map_or(0, Vec::len)),
            ("normal", n.as_ref().map_or(0, Vec::len)),
            ("emit", e.as_ref().map_or(0, Vec::len)),
        ]
        .into_iter()
        .filter(|x| x.1 > 0)
        .collect();
        parts.sort_by_key(|x| std::cmp::Reverse(x.1));
        let list = parts
            .iter()
            .map(|(k, v)| format!("{k} {} KB", v / 1024))
            .collect::<Vec<_>>()
            .join(", ");
        let mut fit = maps.w.max(maps.h);
        while fit > 64
            && bytes as f64 * (fit as f64 / maps.w.max(maps.h) as f64).powi(2)
                > MAT_BYTES_WARN as f64
        {
            fit /= 2;
        }
        warn.push(format!(
            "textures of '{name}' are {} KB (> {} KB): {list} at {}px; `size {fit}` in the .ftex or `mat(size={fit})` fits, or cap all with SCULTA_TEX_MAX={fit}, or share one mat() across parts",
            bytes / 1024,
            MAT_BYTES_WARN / 1024,
            maps.w.max(maps.h)
        ));
    }
    // `tile x` / `tile y`: the other axis clamps (no seam where the image does not repeat)
    let ax = |w: bool| {
        if wrap == REPEAT && !w {
            CLAMP_TO_EDGE
        } else {
            wrap
        }
    };
    let s = glb.add_sampler_st(ax(c0.wrap[0]), ax(c0.wrap[1]), c0.look.nearest);
    let base_mime = if maps.alpha.is_some() || c0.look.lossless {
        "image/png"
    } else {
        "image/jpeg"
    };
    let ib = glb.add_image(b, base_mime, &format!("{name}_base"));
    let tb = glb.add_texture(ib, s, &format!("{name}_base"));
    let to = o.map(|o| {
        let io = glb.add_image(o, o_mime, &format!("{name}_orm"));
        glb.add_texture(io, s, &format!("{name}_orm"))
    });
    let tn = n.map(|n| {
        let inn = glb.add_image(n, n_mime, &format!("{name}_normal"));
        let (sn, tc) = match detail {
            Some(_) => (
                glb.add_sampler_filtered(REPEAT, c0.look.nearest),
                if detail_uv1 { 1 } else { 0 },
            ),
            None => (s, 0),
        };
        (glb.add_texture(inn, sn, &format!("{name}_normal")), tc)
    });
    glb.set_pbr_textures(mi, Some(tb), to, tn);
    if let Some((_, _, dt)) = &detail {
        if !detail_uv1 {
            glb.set_normal_scale(mi, tile_m / dt);
        }
    }
    if !orm_map {
        glb.set_pbr_factors(mi, rough_k.unwrap_or(0.5), metal_k.unwrap_or(0.0));
    } else if rough_only {
        glb.set_pbr_factors(mi, 1.0, 0.0);
    }
    // with fur shells the skin stays opaque: its alpha is the hair height of the layers
    if maps.alpha.is_some() && c0.look.shells.is_none() {
        glb.set_alpha_blend(mi);
    }
    if c0.look.unlit {
        glb.set_material_extension(mi, "KHR_materials_unlit", json!({}));
    }
    if let Some(e) = e {
        let ie = glb.add_image(e, "image/jpeg", &format!("{name}_emit"));
        let te = glb.add_texture(ie, s, &format!("{name}_emit"));
        glb.set_emissive_texture(mi, te);
        if glow > 1.0 {
            glb.scale_emissive_strength(mi, glow);
        }
    }
    let (xb, xw) = extras::wire(glb, mi, name, &maps, &consts, s)?;
    if c0.look.coat_bumpy && !glb.coat_follows_normal(mi) {
        warn.push(format!(
            "`coat bumpy` of '{name}' ignored: it needs a coat (`coat = …` > 0) and a relief (`height` or `normal`)"
        ));
    }
    let mut fur = String::new();
    if c0.comb.is_some() && c0.look.shells.is_none() {
        warn.push(format!(
            "comb of '{name}' ignored: it leans fur shells (header `shells N LEN`)"
        ));
    }
    if let Some([n, um, pct]) = c0.look.shells {
        let sh = crate::glb::Shells {
            n,
            len: um as f32 * 1e-6,
            droop: pct as f32 / 100.0,
        };
        // `comb`: read at each vertex's uv (wrapped into the tile)
        let comb = c0.comb.map(|slot| {
            let c0 = &c0;
            move |uvs: &[[f32; 2]]| -> Vec<[f32; 2]> {
                let w: Vec<[f32; 2]> = uvs.iter().map(|u| u.map(|x| x.rem_euclid(1.0))).collect();
                crate::sample(c0, slot, &w, 256)
                    .into_iter()
                    .map(|v| {
                        [v[0], v[1]].map(|x| {
                            if x.is_finite() {
                                x.clamp(-2.0, 2.0)
                            } else {
                                0.0
                            }
                        })
                    })
                    .collect()
            }
        });
        let k = glb.add_shells(mi, sh, world, comb.as_ref().map(|f| f as crate::glb::Comb))?;
        fur = format!(", {n} fur shells ({k} draws)");
    }
    *image_bytes += xb;
    warn.extend(xw);
    let text = text_px
        .map(|p| format!(", text {p:.0} px"))
        .unwrap_or_default();
    Ok((
        format!(
            "{name}: {info}{text}{}{relief}{fur}, verts {nv0}->{nv1}, {} KB",
            detail
                .as_ref()
                .map(|(_, ds, dt)| format!(", detail {ds}px = {dt} m"))
                .unwrap_or_default(),
            bytes / 1024
        ),
        {
            warn.extend(text_px.and_then(|p| text_warning(name, p)));
            warn
        },
    ))
}

/// Materials baked as one (same name, settings and `.ftex`, see `share_groups`): the
/// `TexRef` of each and the part each primitive comes from. Empty = a single material.
#[derive(Default)]
pub(super) struct Parts {
    pub texs: Vec<TexRef>,
    pub of: Vec<usize>,
}

/// The first part with only the params every part sets to the same value.
fn common_part(texs: &[TexRef]) -> TexRef {
    let mut t = texs[0].clone();
    t.per.clear();
    t.set.retain(|(k, v)| {
        texs.iter()
            .all(|o| o.set.iter().any(|(k2, v2)| k2 == k && v2 == v))
    });
    t
}

/// Numbers the instances of all parts one after the other (`inst_idx` becomes global) and
/// returns, for every param the parts do not share, the list of its value per global instance:
/// a part's constant, or element `j % len` of its own list.
fn merge_parts(
    texs: &[TexRef],
    common: &[(String, sculta_core::TexVal)],
    inst_part: &[usize],
    inst_idx: &mut [usize],
) -> Vec<(String, Vec<Value>)> {
    let mut count = vec![0usize; texs.len()];
    for (&q, &k) in inst_part.iter().zip(inst_idx.iter()) {
        count[q] = count[q].max(k + 1);
    }
    let base: Vec<usize> = count
        .iter()
        .scan(0, |b, &n| {
            let o = *b;
            *b += n;
            Some(o)
        })
        .collect();
    for (k, &q) in inst_idx.iter_mut().zip(inst_part) {
        *k += base[q];
    }
    let mut keys: Vec<&String> = texs[0]
        .set
        .iter()
        .map(|x| &x.0)
        .chain(texs[0].per.iter().map(|x| &x.0))
        .filter(|k| !common.iter().any(|c| &c.0 == *k))
        .collect();
    keys.dedup();
    keys.iter()
        .map(|&key| {
            let vals = texs
                .iter()
                .zip(&count)
                .flat_map(|(t, &n)| {
                    let one = t.set.iter().find(|x| &x.0 == key).map(|x| tex_value(&x.1));
                    let list: Vec<Value> = t
                        .per
                        .iter()
                        .find(|x| &x.0 == key)
                        .map(|x| x.1.iter().map(tex_value).collect())
                        .unwrap_or_default();
                    (0..n).map(move |j| match &one {
                        Some(v) => v.clone(),
                        None if !list.is_empty() => list[j % list.len()].clone(),
                        None => Value::Num(0.0),
                    })
                })
                .collect();
            (key.clone(), vals)
        })
        .collect()
}

/// Assigns instances to variants. Without `per_instance`: one variant per seed. With it: one
/// variant per distinct combination of values (× seed when `variants` > 1). Returns (variant
/// per instance, list of variants).
pub(super) type VariantPlan = (Vec<usize>, Vec<(Vec<(String, Value)>, u32)>);
pub(super) fn plan_variants(
    per: &[(String, Vec<Value>)],
    inst_idx: &[usize],
    seed_var: &[usize],
    n_seed: usize,
) -> VariantPlan {
    let per: Vec<&(String, Vec<Value>)> = per.iter().filter(|p| !p.1.is_empty()).collect();
    if per.is_empty() {
        return (
            seed_var.to_vec(),
            (0..n_seed as u32).map(|v| (vec![], v)).collect(),
        );
    }
    let mut by_index: Vec<usize> = (0..inst_idx.len()).collect();
    by_index.sort_by_key(|&i| inst_idx[i]);
    let mut variants: Vec<(Vec<(String, Value)>, u32)> = vec![];
    let mut var = vec![0usize; inst_idx.len()];
    for i in by_index {
        let over: Vec<(String, Value)> = per
            .iter()
            .map(|(k, l)| (k.clone(), l[inst_idx[i] % l.len()].clone()))
            .collect();
        let key = (over, seed_var[i] as u32);
        var[i] = variants.iter().position(|v| *v == key).unwrap_or_else(|| {
            variants.push(key);
            variants.len() - 1
        });
    }
    (var, variants)
}

/// UV of the point `o` by the affine map of a triangle (corners `p`, UVs `uv`), `o` projected
/// on the triangle's plane; `None` for a degenerate triangle.
fn uv_at(p: &[[f32; 3]], uv: &[[f32; 2]], o: [f32; 3]) -> Option<[f32; 2]> {
    let d = |a: [f32; 3], b: [f32; 3]| {
        [
            (a[0] - b[0]) as f64,
            (a[1] - b[1]) as f64,
            (a[2] - b[2]) as f64,
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (e1, e2, q) = (d(p[1], p[0]), d(p[2], p[0]), d(o, p[0]));
    // least squares: [e1 e2] (a, b) = q
    let (a11, a12, a22) = (dot(e1, e1), dot(e1, e2), dot(e2, e2));
    let (b1, b2) = (dot(e1, q), dot(e2, q));
    let det = a11 * a22 - a12 * a12;
    if det.abs() < 1e-18 {
        return None;
    }
    let (a, b) = ((b1 * a22 - b2 * a12) / det, (a11 * b2 - a12 * b1) / det);
    Some([0, 1].map(|k| {
        (uv[0][k] as f64 + a * (uv[1][k] - uv[0][k]) as f64 + b * (uv[2][k] - uv[0][k]) as f64)
            as f32
    }))
}

/// The tile's normal map `nrm` (`w` x `h`) with a detail normal map (`ds` square, repeated
/// `k` times across the tile, rounded so it stays seamless) blended in by reoriented normal
/// mapping: the detail's grain follows the tile's slopes instead of replacing them. The result
/// is large enough to keep the detail's pixels (capped at `max_size`).
fn compose_normals(
    nrm: &[u8],
    w: u32,
    h: u32,
    det: &[u8],
    ds: u32,
    k: f32,
    max_size: u32,
) -> (Vec<u8>, u32, u32) {
    let k = k.round().max(1.0);
    let cw = (w.max((ds as f32 * k) as u32)).min(max_size.max(w));
    let ch = ((h as u64 * cw as u64) / w.max(1) as u64).max(1) as u32;
    let dec = |p: &[u8]| {
        [
            p[0] as f32 / 127.5 - 1.0,
            p[1] as f32 / 127.5 - 1.0,
            p[2] as f32 / 127.5 - 1.0,
        ]
    };
    // bilinear read of a wrapped `sw` x `sh` normal map at texel coordinates (x, y)
    let read = |img: &[u8], sw: u32, sh: u32, x: f32, y: f32| -> [f32; 3] {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let at = |i: i64, j: i64| {
            let (i, j) = (
                i.rem_euclid(sw as i64) as usize,
                j.rem_euclid(sh as i64) as usize,
            );
            dec(&img[(j * sw as usize + i) * 3..][..3])
        };
        let (a, b) = (at(x0 as i64, y0 as i64), at(x0 as i64 + 1, y0 as i64));
        let (c, d) = (
            at(x0 as i64, y0 as i64 + 1),
            at(x0 as i64 + 1, y0 as i64 + 1),
        );
        let mut o = [0.0; 3];
        for m in 0..3 {
            o[m] =
                (a[m] * (1.0 - fx) + b[m] * fx) * (1.0 - fy) + (c[m] * (1.0 - fx) + d[m] * fx) * fy;
        }
        o
    };
    let mut out = Vec::with_capacity((cw * ch * 3) as usize);
    for y in 0..ch {
        for x in 0..cw {
            let (u, v) = ((x as f32 + 0.5) / cw as f32, (y as f32 + 0.5) / ch as f32);
            let n1 = read(nrm, w, h, u * w as f32 - 0.5, v * h as f32 - 0.5);
            let n2 = read(
                det,
                ds,
                ds,
                u * k * ds as f32 - 0.5,
                v * k * ds as f32 - 0.5,
            );
            // RNM: t = n1 + (0,0,1), u = n2 * (-1,-1,1), r = t * dot(t,u) / t.z - u
            let t = [n1[0], n1[1], n1[2] + 1.0];
            let uu = [-n2[0], -n2[1], n2[2]];
            let d = t[0] * uu[0] + t[1] * uu[1] + t[2] * uu[2];
            let tz = t[2].max(1e-4);
            let r = [
                t[0] * d / tz - uu[0],
                t[1] * d / tz - uu[1],
                t[2] * d / tz - uu[2],
            ];
            let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-6);
            out.extend(r.iter().map(|c| q8(c / l * 0.5 + 0.5)));
        }
    }
    (out, cw, ch)
}
