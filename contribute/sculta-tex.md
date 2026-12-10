# sculta-tex — procedural textures (design + as-built notes)

Status: implemented on `feat/textures`. User guide: [`docs/how-to/textures.md`](../docs/how-to/textures.md). Language: [`crates/sculta-tex/SPEC.md`](../crates/sculta-tex/SPEC.md).
Lines marked **Deviation** differ from the initial contract.

Goal: `prompt → compact .ftex → textured GLB` with a few tokens per material, deterministic, fast,
consistent with Sculta geometry. Follows CONTRIBUTING rule 4: the texture engine lives in an
opt-in crate (`crates/sculta-tex`, a workspace member excluded from `default-members`); the core only
carries plain data. CLI/MCP link it behind the cargo feature `tex` (off by default).

## Language (sculta-lang)

```
units("mm")
case = box(30, 12, 4) | add(_seg, at=[(...) for i in range(37)])
  | mat("case", color=(0.6,0.1,0.1), tex="case.ftex", tint=["#1a1a1a","#b3121b"], label=ORDER)
plank = box(600, 60, 20) | mat("oak", tex="oak.ftex", seed=3, tile=600, wear=0.4)
felt  = box(1000, 600, 3) | mat("table_layout", tex="size 1024\nbase = rgb(0.05,0.35,0.12)")
```

`mat()` texture kwargs: `tex=` (path to `.ftex`, relative to the script directory, or inline
source when it contains `=`; inline `\n` is a line break), `seed=` (int, default 1), `variants=`
(1..4096, seed variants spread over instances), `tile=` (length of one tile), `size=` (px, 16..8192),
`order=` (instance order when no instance ids: `"angle"|"-angle"|"x"|"-x"|"y"|"z"|"xz"…`),
`layout=` (`"main"|"all"|"top,bottom,sides"`, checked by the lang) and `edge=` (colour string or
`(r,g,b)` → `"#rrggbb"`), stored in `TexRef.layout` / `TexRef.edge`. **Deviation:** the faces
option is `layout=`, not `faces=`: `mat(faces=)` already selects the tagged faces that receive the
material.
Any OTHER kwarg of a `mat()` that has `tex=` is a texture param: scalar (number, string, bool→0/1)
→ `TexRef.set`; list → `TexRef.per` (per instance; `(r,g,b)` items become `"#rrggbb"`). Names sorted.
Without `tex=`, unknown kwargs stay an error as before.

- **Deviation:** `tile=` is in **script units** (after `units()`), not metres; the lang layer
  converts to metres (`TexRef.tile`, `0` = default 0.5 m). `tile <= 0` is an error.

## Core data (sculta-core)

- `Material.tex: Option<Box<TexRef>>`, `TexRef { src, seed, variants, tile (m), size, order, set, per, layout, edge }`
  (`layout`/`edge`: `serde(default)`, skipped when empty, so older JSON and untextured output are unchanged),
  `TexVal::{Num(f64), Str(String)}`. The core never interprets them (serde only).
- `Face.inst: u32` (1-based, 0 = none). Copies are tagged with `PolyMesh::tag_copy(k, stride)`:
  `inst = k*stride + max(inst,1)`, `stride = max(src.max_inst(),1)` → ids `1..n`, row-major when
  nested. A single copy stays untagged. Helpers: `max_inst`, `inherit_inst`.
  Tagged by: `add(.., at=[..])`, `at=[..]` on primitives, `array`/`pattern_linear`, `radial`/`pattern_radial`.
  `inst()` nodes sharing one textured prototype: the GLB scene export gives each node its own mesh,
  numbered like copies (`_INST = k*stride + max(inst,1)`, k = position in the transform list); a
  single node keeps its ids; untextured prototypes stay shared.
- Propagation: like `mat_id` through booleans, triangulation, bevel, shell/solidify, subsurf, remesh,
  deform, import, transforms, merges. **Deviation:** rebuilt faces (bevel strips, shell rims, caps)
  take the id of the nearest source face (`inherit_inst`); cut/intersect tools have their ids cleared
  so they never leak onto walls; textured parts are never structurally deduplicated in scene export
  (instancing.rs), since UVs and params are per part (explicit `inst()` sharing is split per node, above).

## Texture coordinates (`sculta-core/src/texuv.rs`)

Metric UVs, computed at GLB export for faces of textured materials only:
1. face has `surface` and its corners still lie on it → Plane (frame from `ref_dir`), Cylinder
   `(angle·r, axial)`, Cone, Sphere, Torus; angles unwrapped around the face centroid.
2. else explicit `uvs` → scaled to model units. **Deviation:** one mesh-wide factor
   `sqrt(Σ3D area / ΣUV area)` (keeps UV islands continuous), not per face.
3. else triplanar on the dominant normal axis.

**Deviation / addition:** orientation is fixed so textures are never mirrored: `u × v` = outward
normal, `v` points up (+Z, else +Y, else +X); a front (−Y) face has `u=+X, v=+Z`. Horizontal planes
(|n.z| > 1−1e-5) have no "up": they keep the analytic plane's `ref_dir` frame, so an unrotated primitive
has `u=+X, v=+Y` on top and the frame turns with the part (copy k of `radial(n)` by 360°·k/n, `rot`,
rotated `at=`): an upright decal on copy 0 reads radially on every copy. Triplanar fallback faces stay
on world axes. Coordinates follow the part through rigid transforms.

Export (`export.rs`): `TEXCOORD_0 = (u, -v)` in metres (`-v` because glTF images are top-down),
custom `_INST` attribute (FLOAT, per vertex; vertices split on instance boundaries), material
`extras.sculta_tex` = serialized `TexRef`. The material dedup key includes `tex`. Materials without
`tex` export as before; the only addition to every GLB is `asset.extras.sculta_unit`
(the script unit, read back by `tex preview --cam`).

## Baking (`crates/sculta-tex`, port of forma-tex)

**Deviation:** signature is `bake_glb(glb: &[u8], base_dir: &Path, &BakeOpts) -> Result<(Vec<u8>, Report), String>`
(`BakeOpts { jpeg_quality=90, yup=true, allow_fs=true, max_size=4096 }`); `has_tex(&glb)` is the cheap pre-check.
Per material with `extras.sculta_tex`: compile the `.ftex` (file under `base_dir` or inline), group
corners by `_INST` (untagged faces → connected components numbered by `order`; default x, then depth,
then height), render one variant per distinct (seed, per-instance values) combination, rewrite
`TEXCOORD_0`, add `TANGENT`, embed base (JPEG) + ORM + normal (PNG), strip `_INST` and `extras`.
- tileable `.ftex`, one variant: `uv = metric/tile`, sampler REPEAT, no atlas.
- several variants: atlas, one cell per variant; each UV chart (instance faces sharing corners, normals
  < 40° apart, so a 45° bevel strip never joins a face) shows a random window of its cell at metric scale (`tile` per cell; shrunk if larger).
- non-tileable `.ftex`: the whole image fills each chart that *shows* it (`layout_charts`); the
  others sample an 8x8 px constant swatch painted in the top-left padding corner of their
  instance's cell (border average of the cell image in linear light, or `edge=`; mean rough/metal,
  occlusion 1, flat normal), mapped isotropically 2 px across its centre (valid tangents, mip 0..2
  inside the swatch). Default `layout` (`Main`): per instance, main chart = largest area (charts
  within 10 % of it: top kind, then side, then bottom); a chart shows the image if it is the main
  one or has its shape: UV aspect within x1.5 and both flat (`|Σa·n|/Σa ≥ 0.9`) and parallel
  (normals within 30°, either sense) or both curved. Slab: top + bottom; chip: caps; can: side;
  board: front + back; cube: top + bottom. `.ftex` reading `face` (not set by the material)
  defaults to `All` (the author draws sides); `top`/`bottom`/`sides` select face kinds. Cells
  are planned only for showing charts (plus one anchor chart per instance without any). Test
  `bake_non_tile_never_smears_the_image`: every triangle samples the swatch isotropically or
  maps the image with the anisotropy of the largest face within x1.5 (fails with `layout="all"`).
  Tileable textures are unaffected (byte-identical bake).
- Images: power-of-two sides, at most 4096 px (`MAX_IMAGE`; Apple Quick Look / RealityKit,
  mobile GPUs): a tile is rendered at the next power of two of its size; an atlas is a grid of
  `content + 2·8 px` cells padded to powers of two, or of exact power-of-two cells (content
  = cell − 16 px, from 128 px) when that atlas is smaller (a single 2048 cell stays 2048, not 4096);
  unused atlas area is filled with the mean swatch. Base colour JPEG (sRGB, always 4:4:4 so the swatches stay one colour),
  ORM / normal PNG without colour-space chunks (linear), unit tangents (w = ±1), no
  `extensionsRequired`.
- built-in inputs `face` (chart kind from its mean normal: 0 side, 1 top, 2 bottom) and `aspect`
  (chart metric width/height; non-tile only), detected at compile (`uses_face`/`uses_aspect`, unless
  shadowed by a variable/param or set by the material): the atlas gets one cell per (variant, face kind,
  aspect cluster) in use (`plan_cells`: sorted aspects split where one exceeds the cluster start by 15 %,
  cell aspect = cluster median; > 4 clusters in a (variant, kind) group → one median cell). Cost grows
  with cells: charts left out by `layout` (a slab's thin edges by default) get none.
- `text(..., fit_ref="s")`: `fit` scales as if the text were `s` (uniform digit sizes).
- Without `tex` in the GLB the bytes are returned unchanged.

Other API: `check`/`check_with`, `write_textures` (the `sculta tex` loop), `preview_view_png`
(textured software preview: IBL + shadows + ACES), `SPEC` (language text), `average_color(&TexRef, base_dir, &BakeOpts)`,
`flatten_colors(&mut Scene, base_dir, &BakeOpts)`. `BakeOpts { allow_fs, fs_root }` is the `.ftex`
file policy (`--no-fs`, `--allow-import-dir`); inline sources never touch the filesystem.

## CLI / MCP

`sculta` built with `--features tex`: `eval --out x.glb` bakes the file after export; `--render` is
textured (preview capped at 1024 px textures); `--no-fs` disables reading `.ftex` files.
`sculta tex <f.ftex> [--seeds 1..4|1,4,7] [--out DIR] [--size N] [--set k=v] [--check]` and
`sculta tex --spec`. Every other export format (STEP, 3MF, OBJ, STL...) gets, for each textured
material, the average base colour of its texture in place of `color=` (always, even when `color=` was
given; alpha is kept; a bad `.ftex` fails the export like a GLB bake). `.ftex` files honour
`--allow-import-dir` like `load()`. Without the feature: stderr `tex= ignored: built without feature "tex"`, flat colours
(a hint line is also in `sculta --help` only when the feature is on).
MCP: same for `export` (`.glb` baked in place, `.png` textured, other formats flat-averaged on a copy of
the session scene; sources relative to the server cwd). `sculta-server` and `sculta-wasm` do not link
`sculta-tex`: scripts with `tex=` evaluate normally, add the warning to `warnings`, and export `color=`.
`inspect({topic:"tex"})`: short syntax (always) + full `.ftex` spec (feature on). **Deviation:** the
topic enum adds `tex` to the base schema, costing +7 `o200k` tokens (not 0). The npm/WASM package does
not link `sculta-tex`.
