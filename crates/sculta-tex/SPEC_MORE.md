# .ftex: details (shapes, text, placement on parts)

## Language details
- `^` with a negative base needs an integer exponent. Inputs default to 1 in `sculta tex` (`--set face=0`).
- `emit` is multiplied by `mat(emissive=)`. `clamp(x)` = 0..1, `clamp(x, lo, hi)`.
- `sel` clamps its index and takes any type; `blur` r in uv (1 = width); `grad(d)`: `dot(grad(d), vec(-1,-1))` lights a bevel.
- `bricks` `jitter` shifts vertical joints. `grid` `.id` = j*nx+i, `.line` includes the frame. `wood`: p in board widths, counts per board, `diffuse=1` even pores. `weave`: warp along y, `.warp` 1 on top, satin = a ends, step b. `hash(floor(w.t))` varies per wood ring. `irregular`: rings `fract(irregular(length(p)*9))`.
- Imports: `use "wood"` (`flatsawn(p)`), `"weave"` (`twill(p)`).

## Shapes
Shapes → signed distance (p units, < 0 in, up = -y): `circle(p, r)`, `rect(p, size, r=0)`, `ellipse(p, size)` (both centred, full size), `star(p, r, n=5, inner=0.5)` (point up), `poly(p, v1, …)` (3..64 const vec2), `seg(p, a, b)`, `bez(p, a, b, c)` (control b, unsigned), `textd(…)` (text args, to ink); n inner k soft constant. `min`/`max` union/inter., `smin(a, b, k=0.05)`, `rot(p, deg)` (CCW), `radial(p, n)` (repeats a shape drawn up n×). Masks: `fill(d, soft=auto)`, `stroke(d, w)` (band w wide), `bevel(d, w)` (0 edge → 1 at w), `glow(d, r)` (1 inside → 0 at r); auto = 1 px when p, d scale by constants.

## Text
`text(s, at=vec(0.5,0.5), size=0.2, rot=0, align=0, aspect=1, weight=0.12, p=uv)` → mask; `s` string, param or int; `at` centre (may vary per pixel); `size` cap height; `rot` deg CCW; `align` -1/1; `aspect` face (or cell) w/h; `weight` stroke/size; `fit=vec(w,h)` shrinks into the box (fills it without `size`); `fit_ref="00"` scales as that string. `text(sel(g.i,"A","B"), at=g.center, fit=g.cell*0.8)`. Glyphs: ASCII, accents, `€ ©`, arrows, `⇧ ⌘`…
Non-square face: `q = uv*vec(aspect,1)`, `grid(q, …)`, `text(…, p=q)`.

## In Sculta
`mat(name, color=(r,g,b) | [..], tex="f.ftex" | source, seed=1, variants=1, tile=0.5, size=px, order="angle", layout="main", edge="#hex", along="long", <param>=v | [per instance])`, baked by `tex` builds; UVs metric, upright, never mirrored. `mat(...)` alone declares, `mat("name", <param>=…)` reuses. Same name+.ftex: one atlas.
- `detail="d.ftex", detail_tile=0.1`: tiling .ftex, its `height` is the normal map, every `detail_tile` units. `along="x|y|z|long"`: image x along that axis on sides. `shift=1`: random tile offset per part or instance; `origin=(x,y,z)`: every face's tiles start there (joints line up).
- `size` header is a minimum, raised until text ≥ 16 px and largest face 1 px/mm; `mat(size=)` forces. Warns: text < 12 px, > 2 MB per material. ≤ 2048 px (`SCULTA_TEX_MAX`).
- `tile`: repeats every `tile` units (`layout`, `edge` ignored). `variants=N` or lists: a variant per instance (`add(at=[…])` copy, array, radial; else separate solid).
- No `tile` (labels): image on each instance's main face (largest, a top wins within 10%) and faces like it (parallel, aspect ×1.5); tops u → +X, v → +Y; round faces: u CCW from above from a seam at -X, front (-Y) at 0.25, top up; `cyl(axis=x)`: seam +Z, 0.25 front, 0.5 bottom, top → +X; `axis=y`: seam -X, 0.25 top, top → +Y. Other faces: `edge="#hex"` (default image border mean). `layout="all|top|bottom|sides"` (comma list); reading `face` → `all`.
- Lists: instance k (copy order, else `order`: default x, depth, height; `"x"`, `"-y"`, `"xy"` last axis major, `"angle"` CCW from +X) takes item k % len.

## Errors
Line + fix (`did you mean 'fbm'?`). `sculta tex f.ftex --check`; `--seeds 1..4 --out dir`.
