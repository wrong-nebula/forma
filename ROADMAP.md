# Forma Roadmap

A quick look at what works today, what's up next, and where to jump in. See [`CONTRIBUTING.md`](CONTRIBUTING.md) to get started.

## Works Today (`v0.4.4`)

- **Watertight pure-Rust mesh kernel:** booleans (with multi-hole batching), bevels, shell, crease-aware Catmull-Clark `subsurf`, voxel `remesh`, QEM `decimate`, `pipe`, `loft`, `sweep`, `thread`, `text3d`, and linear/radial patterns.
- **`Forma-Pipe` & strict safety:** semantic selectors, relational placement (`on`, `align`), `clearance()` / `section()` queries, transactional rollback, strict-by-default manifold checks, and GBNF grammar.
- **Zero-GPU visuals & I/O:** ~4 ms 4-view studio PNG renderer, vector SVG blueprints, `.glb`/`.obj`/`.stl` import, and `.glb`/`.step`/`.3mf`/`.stl`/`.obj`/`.svg`/`.blend` export.
- **Distribution:** ~1.7–1.8 MB native CLI/MCP, ~0.8 MB WASM npm package (`forma-3d`), and opt-in `forma-server`.

## Up Next

| Track | Focus | Notes / Blueprint | Milestone |
|---|---|---|---|
| **Core & Craftsmanship** | Curved-tool fuzzing, bevel clamping, `--critique` lint, `assert` spatial contracts, `def` macros, cutaway/wire previews | [`contribute/craftsmanship.md`](contribute/craftsmanship.md) | [Milestone #1](https://github.com/wrong-nebula/forma/milestone/1) |
| **3D Printing (`forma-print`)** | Opt-in crate: DFM checks, 16+ printer profiles, visual heatmaps, auto-orient, multi-color AMS/MMU `.3mf`, splitting & nesting | [`contribute/forma-print.md`](contribute/forma-print.md) | [Milestone #2](https://github.com/wrong-nebula/forma/milestone/2) |
| **FEM Workbench (`forma-fem`)** | Opt-in crate (v0.1 shipped): linear static study — material library, fixed/roller fixtures, force/pressure/gravity on selectors, voxel C3D8I-style hexes, PCG solver, von Mises/displacement/FOS plots, VTK. Next: conforming boundary, modal & thermal studies, MCP | [`contribute/forma-fem.md`](contribute/forma-fem.md) | — |
| **Unreal Engine (`forma-ue`)** | Opt-in crate: `UCX_`/`UBX_` collision hulls, lightmap UV2, auto-LODs, pure-Rust `.usda` (OpenUSD) | [`contribute/forma-ue.md`](contribute/forma-ue.md) | [Milestone #3](https://github.com/wrong-nebula/forma/milestone/3) |

*Later / Deferred:* Curvature-aligned quad retopology (`forma-retopo`) — feasibility note in [`contribute/retopo.md`](contribute/retopo.md).

## Separate Companion Apps (Out of Core Scope)

To keep Forma's modeling kernel fast and tiny, these are planned as separate companion apps/addons that consume Forma's `.glb` output rather than living in core:

- **Headless PBR / EEVEE-style renderer** (a dedicated headless rendering app inspired by Blender's renderer and EEVEE).
- **Character rigging, skinning, shape keys, animation retargeting, and map baking.**
