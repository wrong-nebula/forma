# Procedural textures (`.ftex`)

Prompt, compact `.ftex` (a few lines), textured GLB. One material can drive many instances, each with its own variant. Opt-in: the default `sculta` binary has no texture engine.

## Build

```sh
cargo build --release -p sculta-cli --features tex     # sculta
cargo build --release -p sculta-mcp --features tex     # sculta-mcp (optional)
```

Without the feature, `tex=` is accepted but ignored: one warning (`tex= ignored: built without feature "tex"`) and the flat `color=` is exported. The npm/WASM package does not bake textures.

## Use in a script

```
units("mm")
plank = box(600, 90, 20) | mat("oak", tex="oak.ftex", seed=3, tile=600)
felt  = box(900, 500, 3) | mat("felt", tex="size 512 tile\nbase = rgb(0.05,0.35,0.12)*(0.8+0.4*fbm(pos*40))", tile=100)
```

```sh
sculta eval --strict --out scene.glb --render scene.png --scene script.sculta
```

- `tex=` is a path to a `.ftex` (relative to the script's directory, or the cwd for stdin) or an inline source. A string containing `=` is inline; `\n` or `;` separate lines. Run from `~/proj`, `sculta eval --out a.glb models/a.sculta` reads `tex="wood.ftex"` from `~/proj/models/wood.ftex`; a missing file fails before the bake with both paths: `tex="wood.ftex": file not found at 'models/wood.ftex'`. MCP resolves against the server's cwd.
- `mat("oak")` with only a name (or `faces=`) reuses the last `mat("oak", ...)` of the script, `tex=` and params included: define a textured material once and assign it by name. An undefined name warns and stays default grey.
- `tile=` is the length of one texture tile in **script units** (after `units()`), default 0.5 m. Only for `.ftex` with the `tile` header. A `.ftex` without `tile` (labels, decals, a betting layout) fills the main face of each instance, see [Where a non-tile image goes](#where-a-non-tile-image-goes).
- `seed=` (default 1), `variants=` (seed variants spread over instances), `size=` (px, 16..8192, overrides the `.ftex` header), `order=` (see below).
- UVs are automatic: metric, never mirrored; vertical faces are upright (`v` up). Horizontal faces use their own frame, which turns with the part: copy `k` of `radial(n)` (or any copy rotated about Z) shows the texture turned by its angle, so one upright design on copy 0 reads radially on every copy, with no per-copy `rot` list. Explicit `unwrap()` UVs are kept.
- Output: `.glb` gets baked base colour (JPEG, sRGB), ORM and normal maps (PNG, linear) plus tangents; images have power-of-two sides (at most 2048 px by default, see [What the GLB holds](#what-the-glb-holds)) and the file requires no glTF extension (opens in macOS Preview / Quick Look). `--render` and MCP `export` PNG previews are textured too. `--no-fs` forbids reading `.ftex` files (inline only).
- Other formats (`.step`, `.3mf`, `.stl`, `.obj`) carry the average colour of the texture (builds without `tex`: the flat `color=`).

## Where a non-tile image goes

A tileable texture (wood, leather, metal) repeats at metric scale on every face. A non-tile image is drawn for one face: by default it goes on the **main face** of each instance (the largest; a top face wins among faces within 10 % of it) and on the faces shaped like it: parallel (either side) with an aspect within x1.5 (the bottom of a slab, the other cap of a chip). The other faces (a slab's thin sides, a chip's rim facets, the caps of a can whose label wraps the side) get a plain colour instead of a squeezed copy of the image: the average of the image's border, with its mean roughness and a flat normal.

```
tapis = box(1800, 900, 20) | mat("table_layout", tex="table_layout.ftex")                    # layout on top, green edges
tapis = box(1800, 900, 20) | mat("table_layout", tex="table_layout.ftex", edge="#0d6a32")    # edge colour forced
dice  = box(16, 16, 16) | mat("die", tex="face.ftex", layout="all")             # image on all 6 faces
sign  = box(600, 20, 400) | mat("sign", tex="sign.ftex", layout="sides")       # every vertical face
```

- `layout=`: `"main"` (default), `"all"` (former behaviour: the whole image on every face), or a comma list of `"top"`, `"bottom"`, `"sides"` (face kind from the normal).
- `edge=`: `"#rrggbb"`, a colour name or `(r,g,b)`; the colour of the faces left out.
- A `.ftex` that reads `face` draws each kind of face itself, so it defaults to `"all"` (the chips of the roulette example).
- `layout=` / `edge=` do nothing on a `tile` texture (a warning says so). They are not `.ftex` params. (`faces=` keeps its meaning: which tagged faces receive the material.)
- The bake line reports `image on 2 of 6 faces, edge colour on 4`.

### Image orientation

`uv` runs 0..1 over the image, `uv.y = 0` at its top. Vertical faces are upright (top of the image up); top faces have `u` along +X and `v` along +Y, turned with the copy. Round faces of `cyl`, `cone`, `sphere` and `torus` (and revolved profiles) wrap the image once around the axis: `u` turns counter-clockwise seen from above, starting at the seam on the part's -X side, so the front (-Y) is at `u = 0.25`, +X at 0.5 and the back (+Y) at 0.75; the top of the image is up (on a torus, `v` goes around the tube). To centre a can label on the front: `text("COLA", at=vec(0.25, 0.5), size=0.3, aspect=aspect)`. The frame turns with the part (`rot`, `radial` copies), so a can turned by 90° about Z shows `u = 0.25` on +X.

#### UV frames of round faces

Where `u` lands on an unrotated primitive, and where the top of the image (`uv.y = 0`) points. `axis=x` is the upright part turned by `rot(0, 90, 0)`, `axis=y` by `rot(90, 0, 0)`; `sphere` and `torus` have no `axis=` (turn them with `rot`, the frame follows).

| Primitive | u = 0 (seam) | u = 0.25 | u = 0.5 | u = 0.75 | Image top |
|---|---|---|---|---|---|
| `cyl`, `cone` (`axis=z`, default), `sphere`, `torus` | -X | -Y (front) | +X | +Y | +Z |
| `cyl`, `cone` with `axis=x` | +Z | -Y (front) | -Z | +Y | +X |
| `cyl`, `cone` with `axis=y` | -X | +Z | +X | -Z | +Y |

So on a horizontal reel `cyl(..., axis=x)` the front reads `u = 0.25` with the image turned a quarter-turn (top toward +X) and `u` growing downward; draw the symbols rotated by -90° in the `.ftex`, or build the reel upright and `rot(0, 90, 0)` it. On a torus `v` goes around the tube.

## Per-instance parameters

Any `mat()` kwarg that is not a regular material kwarg (`color`, `roughness`, ...) sets a `.ftex` `param`. A scalar is constant; a list gives one value per instance (element `k % len`). Strings may be `"#rrggbb"`, a colour name, or text; `(r,g,b)` items in a list become colours.

```
cap = box(8, 8, 3) | add(box(8, 8, 3), at=[(i*10, 0, 0) for i in range(3)])
  | mat("cap", tex="cap.ftex", tile=8, tint=["#1a1a1a", "#b3121b"], label=[0, 32, 15], wear=0.4)
```

(`cap.ftex` declares `param tint = #888888`, `param label = "0"`, `param wear = 0.5 [0..1]`.) Instances with identical values share one rendered variant.

### How instance ids are assigned

Copies made by these ops get ids 1..n in their given order (instance k uses list element `(k-1) % len`):

- `add(shape, at=[...])` and `at=[...]` on primitives
- `array(n, step)` / `pattern_linear`
- `radial(n, ...)` / `pattern_radial`
- `inst(...)` (scene nodes sharing one mesh): node k of the transform list counts as copy k; each node gets its own numbered mesh in the GLB.

Nested copies are numbered row-major (outer index major). Ids survive booleans, bevel, shell, subsurf, transforms and merges; cut/intersect tools do not leak their ids onto the result.

Faces with no id (a single solid, or several separate solids): connected components, numbered by `order=`: default x then y then z; `"x"`, `"-x"`, `"y"`, `"z"`, `"xz"` (last axis is the major key), or `"angle"` (counter-clockwise from +X seen from above, `"-angle"` clockwise). Axes are script axes (Z-up).

## Tint: `color`

`color=` of a textured `mat()` reaches the `.ftex` as the built-in input `color` (rgb, white when not given), so one file serves several tints; a list gives one colour per instance, like any param.

```
crate = box(400, 300, 250, at=[(i*450, 0, 0) for i in range(3)])
  | mat("crate", color=[(0.6,0.1,0.1), (0.1,0.3,0.6)], tex="size 512 tile\nbase = color*(0.7+0.5*fbm(pos*vec(2,40)))", tile=400)
```

A `param color = #c0392b` in the file receives it too (and keeps its default when `color=` is absent). When the `.ftex` reads neither, the bake warns `color= of 'm' ignored`.

## Per-face inputs: `face`, `aspect`

A non-`tile` `.ftex` fills each face (UV chart) that shows it. Two built-in inputs let one file adapt per face (reading `face` puts the image on every face, see above):

- `face`: 0 side, 1 top, 2 bottom (from the face normal). One `chip.ftex` can draw the stripes of the rim and the disc of the top: `f = min(face, 1)` then `mix(side, top, f)`. No `==`: use `step(0.5, face)`.
- `aspect`: measured width/height of the face (not with `tile`). Draw in `q = uv*vec(aspect, 1)` to stay unstretched, and pass `text(..., aspect=aspect)` when the text uses `p=uv`. A cereal box gets its front (0.68), sides (0.25) and top each laid out right.

Each (variant, face kind, aspect cluster) in use renders its own atlas cell: aspects within 15 % share one cell, and more than 4 clusters in a group fall back to one median aspect (read `face` too to split groups). The bake line reports `N cells by face/aspect`. A `param aspect` / `param face` in the file, or a `mat()` kwarg of that name, replaces the input. Faces left out by `layout` (a felt slab's thin edges, by default) get no cell.

`text(..., fit=vec(w,h), fit_ref="00")` scales every string as `"00"` would fit, so 7 and 36 get the same digit height.

## Author a texture

```sh
sculta tex oak.ftex --check                          # compile only; errors carry the line
sculta tex oak.ftex --seeds 1..4 --out dir           # dir/s01/{base,orm,normal}.png + dir/contact.png
sculta tex oak.ftex --seeds 1,4,7 --size 512 --set wear=0.8
sculta tex --spec                                    # full .ftex language reference
```

In `.ftex` loops (`sum(i, a..b, expr)`, `prod`, `min`, `max`) the range excludes `b`: `0..3` gives i = 0, 1, 2. `--seeds` takes `a..b` (here `b` included: `1..4` = seeds 1 to 4) or a comma list (default `1`), `--out` defaults to `./out`, `--size` is 16..8192, `--set name=value` is repeatable. Language reference: [`crates/sculta-tex/SPEC.md`](../../crates/sculta-tex/SPEC.md).

## Preview a baked GLB

```sh
sculta eval --scene --out scene.glb scene.sculta
sculta tex preview scene.glb shot.png --size 1400x900 --cam 1050,-1100,1750:-500,150,780:52
sculta render --scene --camera cam.json --out shot.png scene.sculta
```

`--cam eye:target[:fov]` takes **script coordinates**: Z up, script units (here mm), the numbers of the `.sculta`; fov in degrees, default 40. The GLB records its script unit (`asset.extras.sculta_unit`); for a GLB without it pass `--unit mm` (default m). `sculta render --camera cam.json` takes the same JSON frame as for untextured scenes (`eye`, `target` in script coordinates, `width`, `height`, `fov_y_degrees`; perspective only). `--cam-gltf` keeps glTF coordinates: Y up, metres, script `(x, y, z)` = glTF `(x, z, -y)`. Without a camera: `--view overview|34`, or `--mat name [--dist m]` for a close-up.

## What the GLB holds

- **Maps.** Base colour is a JPEG (a PNG with `alpha`). Roughness/metalness and normal maps are PNG: JPEG bends normals and leaks metalness into wood. A constant roughness or metalness becomes a material factor with no image, a flat relief writes no normal map, and a non-metal's varying roughness is a one-channel grey PNG. A normal map heavier than 1 MB as PNG falls back to a JPEG of quality 95 without chroma subsampling, which stays closer to the relief than a half-size PNG.
- **Fur.** With `shells`, a base colour heavier than 512 KB as RGBA PNG becomes a 256-colour PNG (palette with alpha). Its alpha is snapped to the middle of its layer step first, so every hair stays in the same shells; the colours come from k-means within each step (armchair: 11.9 MB → 3.2 MB, mean error 2/255). `filter lossless` keeps the RGBA PNG.
- **Light.** `emit` above 1 becomes `KHR_materials_emissive_strength`; `transmission`, `coat`, `sheen`, `specular`, `ior` and `aniso` outputs become their `KHR_materials_*` extensions. They are listed in `extensionsUsed` only, so a viewer without them still shows the core material. Tangents are MikkTSpace, like Blender's.
- **Detail.** `detail=` on a tile texture repeats on `TEXCOORD_0` through `KHR_texture_transform`; on an atlas it reads `TEXCOORD_1`.
- **Blender 3.0.** Its glTF importer ignores `KHR_materials_sheen` (set the Principled BSDF's Sheen by hand, about 1 with tint 0.6 for fur) and imports `MASK` as Alpha Clip, which Eevee honours but Cycles reads as a fraction, so fur shells turn see-through: put a Math node `Greater Than` (threshold = the material's clip value) before the BSDF's Alpha. Raise Light Paths > Max Bounces > Transparent well above the shell count (the armchair used 256), or the inner layers render black.
- **Repetition.** A tile repeats every `tile` units. To hide it on large parts: a long period (`tile=0.9` with 2048 px keeps 0.44 mm per pixel; fur stays light thanks to the palette above), a low-frequency field that varies the pattern's size or density inside the tile (`g = smoothstep(0.3, 0.7, fbm(pos*2))`), and `shift=1`, which starts each separate part and each instance at its own random offset in the tile. To remove it, drop `tile` and draw the large pattern on `wpos` (`rosettes(wpos*14)`, `fbm(wpos*5)`): the texture is baked into one surface atlas per material, where each spot falls once and continues across faces; fine detail such as `strands(pos*420)` stays in metres on each region of the atlas, and fur `shells` work the same. The atlas costs more than a tile (a leopard armchair: about 10 MB at 2048 px).
- **Viewers light differently.** A material only says how it reflects; what a mirror shows is the viewer's environment. macOS Preview and Quick Look always light with one fixed studio dome (`RKObjectMode3.hdr` in `/usr/lib/usd/usd/hdx/resources/textures`: mostly dark grey with a few soft boxes, no headlight), and nothing in a glTF file can change it. Polished chrome (metal 1, rough 0.03) therefore looks dark grey with white streaks there; the same file shows the sky in a viewer lit by an outdoor environment (Blender, Godot, three.js). Raising roughness or lowering metalness to look brighter in Preview would make it wrong everywhere else; judge reflections in a renderer whose environment you choose.
- **Settings** (environment of `sculta eval` and the MCP server):

| Variable | Effect |
|---|---|
| `SCULTA_TEX_MAX=1024` | Largest image side (default 2048; 4096 for close-ups). Text that would not stay legible may raise one atlas, with a warning. |
| `SCULTA_TEX_NORMAL_PNG_KB=1024` | Size above which a normal map is written as JPEG (0: always JPEG). |
| `SCULTA_TEX_CACHE=off` | Where `eval --out`, `render` and the MCP keep baked cells (default: the user cache, `~/Library/Caches/sculta/tex` or `~/.cache/sculta/tex`; a path moves it, `off` disables). The key is the compiled texture, its params, the size and the build, so a second export of an unchanged scene skips the bake (armchair: 9.0 s → 0.5 s, same bytes). Kept under 1 GiB, least recently used first. |
| `SCULTA_TEX_MERGE=1` | Merges the opaque parts that share a material into one mesh, for fewer draw calls (777 machine: 71 → 12). A merged part is no longer a node, so an engine cannot move or animate it on its own; each vertex keeps its part in `_SCULTA_PART`, an index into the merged node's `extras.sculta_parts`. Off by default. |

## MCP and spec topics

`inspect({ topic: "tex" })` returns the `mat(tex=...)` syntax and, in a `tex` build, the full `.ftex` reference (0 base-prompt tokens). `export` to `.glb` bakes in place and reports `tex: N material baked`; `.png` is a textured preview. CLI: `sculta spec --topic tex`. `.ftex` paths in MCP resolve against the server's cwd.

## Related

- [Reference: Language, units, and formats](../reference/language-and-formats.md)
- [Design notes](../../contribute/sculta-tex.md)
