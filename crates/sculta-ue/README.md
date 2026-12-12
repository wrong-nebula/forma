# sculta-ue

Compile Sculta-Pipe models into Unreal Engine static mesh assets. The standalone crate targets the UE 5.4–5.6 editor import contract and uses the workspace's existing Rust dependencies.

```sh
cargo build --locked --release -p sculta-ue
target/release/sculta-ue export --out SM_Crate.glb --usd SM_Crate.usda --manifest kit.json <<'SCULTA'
units("cm")
crate = box(120, 80, 100, z0=0) | bevel(vertical, 4, segs=4) | mat("paint", color=(0.4, 0.6, 0.8))
SCULTA
target/release/sculta-ue verify SM_Crate.glb --profile classic --strict --json
```

Export merges named parts into one multi-material asset by default and preserves their authored shading. Use `--last-part` to export the last assigned part. `--pivot bottom-center` grounds the asset at its horizontal centre, `corner` anchors the minimum corner, and `origin` preserves the authored origin. `--uv0 box` uses a 100 cm repeat by default. Set `--uv-period-cm` to change the physical repeat or use `--uv0 lscm` or `--uv0 preserve`.

Scene-wide `smooth(angle)` or `flat()` supplies the shading default for parts that use Sculta's built-in settings. The Unreal pivot comes from the add-on's `--pivot` option and is baked into the mesh and collision coordinates.

| Profile | LOD ratios | Lightmap UV1 | Collision hull limit |
|---|---|---|---|
| `classic` (default) | 1.0, 0.50, 0.25, 0.12 | 128 px | 32 |
| `nanite` | 1.0 | Optional | 32 |
| `mobile` | 1.0, 0.40, 0.15 | 64 px | 8 |

The compiler skips reduction for small meshes. Lightmap charts use a four-texel gutter. If the atlas cannot fit the charts, increase `--lightmap-res` to 128, 256, or 512. Nanite rejects translucent materials and requires the import pipeline to enable Nanite.

- **GLB** uses right-handed Y-up metres. Editor Interchange converts to centimetres. Enable import collision according to mesh name to pick up `UBX_` and `UCX_` nodes. A plain GLB contains LOD0. Use `--split-lods` to write the lower LODs and a kit manifest for assembly in Unreal.
- **USDA** uses right-handed Z-up centimetres. Enable Interpret LODs in the USD Stage importer. Each LOD variant contains a mesh named after the variant. Separate guide meshes use OpenUSD Physics schemas for collision.
- **Verification** covers the formats produced by this exporter. Pass `--profile` for profile-specific gates. Use `--no-collision` when verifying an asset exported without collision and `--strict` to make studio budget warnings fail verification. The kit manifest lists relative output paths, SHA-256 hashes, physical extents, pivot mode, material slots and LODs. Manifest bounds are in right-handed Z-up centimetres, the same coordinate system as the USDA output.

For authored lightmaps, disable **Generate Lightmap UVs**. After import and LOD assembly, set the Static Mesh **Light Map Coordinate Index** to **1** and **Light Map Resolution** to the export resolution. The kit manifest records both in `lightmap`. Set **Use Full Precision UVs** per LOD to preserve closely spaced UVs. For GLB, disable **Recompute Normals** and **Recompute Tangents** to use the exported shading basis. Match **Build Nanite** to the selected profile. When using authored GLB collision, enable **One Convex Hull Per UCX** and set Interchange's fallback collision to **None** so missing authored collision is visible.

To assemble split GLB LODs, import each file as a Static Mesh. Match each lower LOD's material slots by name and assign the corresponding LOD0 material objects before calling `StaticMeshEditorSubsystem.set_lod_from_static_mesh` with slot reuse enabled. Unreal matches material objects by identity, so separately imported copies can create duplicate slots.

GLB retains authored emission, transmission, IOR, and two-sided material flags. USDA supplies emission and IOR through `UsdPreviewSurface` and approximates transmission as `alpha × (1 − transmission)`. The material also stores the authored alpha and transmission as custom attributes. USDA sidedness applies to the entire LOD mesh when any of its material slots requests two-sided rendering.

## Tests

```sh
cargo test --locked --release -p sculta-ue
cargo clippy --locked -p sculta-ue --all-targets -- -D warnings
```
