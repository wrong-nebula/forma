//! Independent binary GLB 2.0 & OpenUSD ASCII (`.usda`) preflight validator (`sculta-ue verify`).
//!
//! - Parses `.glb` binary chunks, JSON scene graph, accessors, materials, and geometry buffers directly.
//! - Reads the emitted OpenUSD ASCII mesh, LOD variant, material and physics properties.
//! - Validates numeric finiteness, counts, normals, UV0, lightmap UV1 (`[0,1]^2` + Sutherland-Hodgman
//!   overlap), MikkTSpace tangent orthogonality, material alpha/Nanite policy, closed outward-wound
//!   convex collision hulls, root identity scale, physical extents, and modular grid alignment.

use crate::hygiene::{aabb_f32, check_shell_winding, uv_orient2d, uv_tri2d_strict_overlap};
use crate::{DiagLevel, Diagnostic, ExportProfile};
use sculta_core::math::Vec3;
use sculta_core::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub format: String,
    pub meshes: usize,
    pub render_tris: usize,
    pub colliders: usize,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyOptions {
    pub profile: Option<ExportProfile>,
    pub strict: bool,
    pub require_collision: bool,
    pub max_hulls: usize,
    pub max_hull_verts: usize,
    pub max_materials: usize,
    pub grid_cm: Option<f32>,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            profile: None,
            strict: false,
            require_collision: false,
            max_hulls: 32,
            max_hull_verts: 16,
            max_materials: 4,
            grid_cm: None,
        }
    }
}

impl VerifyOptions {
    pub fn for_profile(profile: ExportProfile) -> Self {
        let (max_hulls, max_materials) = match profile {
            ExportProfile::Mobile => (8, 2),
            ExportProfile::Classic | ExportProfile::Nanite => (32, 4),
        };
        Self {
            profile: Some(profile),
            strict: false,
            require_collision: true,
            max_hulls,
            max_hull_verts: 16,
            max_materials,
            grid_cm: None,
        }
    }
}

fn push_err(diags: &mut Vec<Diagnostic>, code: &str, msg: impl Into<String>) {
    diags.push(Diagnostic {
        level: DiagLevel::Error,
        code: code.into(),
        message: msg.into(),
    });
}

fn push_warn(diags: &mut Vec<Diagnostic>, code: &str, msg: impl Into<String>) {
    diags.push(Diagnostic {
        level: DiagLevel::Warn,
        code: code.into(),
        message: msg.into(),
    });
}

fn push_policy(diags: &mut Vec<Diagnostic>, strict: bool, code: &str, msg: impl Into<String>) {
    if strict {
        push_err(diags, code, msg);
    } else {
        push_warn(diags, code, msg);
    }
}

// ============================================================================
// Shared Tier 1 Geometry, Hull, UV & Studio Policy Checks
// ============================================================================

fn position_key(p: [f32; 3]) -> [u32; 3] {
    p.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn check_collider(
    name: &str,
    pos: &[[f32; 3]],
    inds: &[u32],
    metres_per_unit: f64,
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    if inds.len() % 3 != 0 || inds.iter().any(|&i| i as usize >= pos.len()) {
        push_err(
            diags,
            "COLLIDER_IDX_OOB",
            format!("{name}: invalid collider indices"),
        );
        return;
    }
    if pos.len() > opts.max_hull_verts {
        push_err(
            diags,
            "CHAOS_HULL_VERTS",
            format!(
                "{name}: {} verts > {} max_hull_verts",
                pos.len(),
                opts.max_hull_verts
            ),
        );
    }

    // Weld exact duplicates from split-face collider buffers before counting edges.
    let mut points = Vec::new();
    let mut ids = BTreeMap::new();
    let remap: Vec<_> = pos
        .iter()
        .map(|&p| {
            *ids.entry(position_key(p)).or_insert_with(|| {
                points.push(Vec3::from_array(p.map(f64::from)) * metres_per_unit);
                points.len() - 1
            })
        })
        .collect();
    let tris: Vec<_> = inds
        .chunks_exact(3)
        .map(|t| {
            [
                remap[t[0] as usize],
                remap[t[1] as usize],
                remap[t[2] as usize],
            ]
        })
        .collect();
    if let Err((code, message)) = crate::collision::verify_hull_geometry(&points, &tris) {
        push_err(diags, code, format!("{name}: {message}"));
        return;
    }
    let (min, max) = aabb_f32(pos);
    let min_ext = (0..3)
        .map(|axis| f64::from(max[axis] - min[axis]) * metres_per_unit)
        .fold(f64::INFINITY, f64::min);
    if min_ext < 0.008 {
        push_policy(
            diags,
            opts.strict,
            "COLLIDER_SLIVER",
            format!("{name}: minimum extent {min_ext:.4}m < 0.008m risks Chaos culling"),
        );
    }
}

type UvCorners<'a> = (&'a [[f32; 2]], Option<&'a [u32]>);

fn check_render_prim_geometry_m(
    name: &str,
    positions: &[[f32; 3]],
    indices: &[u32],
    normals: &[[f32; 3]],
    uv0: Option<UvCorners<'_>>,
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    if normals.iter().any(|n| {
        n.iter().any(|x| !x.is_finite())
            || (n.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() > 1e-3
    }) {
        push_err(
            diags,
            "BAD_NORMAL",
            format!("{name}: non-finite or non-unit normal"),
        );
    }
    if uv0.is_some_and(|(uv, _)| uv.iter().flatten().any(|x| !x.is_finite())) {
        push_err(
            diags,
            "UV0_NON_FINITE",
            format!("{name}: non-finite UV0 coordinate"),
        );
    }
    let mut degenerate = 0;
    let mut degenerate_uv = 0;
    for (i, tri) in indices.chunks_exact(3).enumerate() {
        let ids = [tri[0], tri[1], tri[2]];
        let [a, b, c] = ids.map(|ix| Vec3::from_array(positions[ix as usize].map(f64::from)));
        if (b - a).cross(c - a).len_sq() <= 1e-24 {
            degenerate += 1;
        } else if let Some((uv, uv_indices)) = uv0 {
            let corners = [3 * i, 3 * i + 1, 3 * i + 2];
            let [a, b, c] = match uv_indices {
                Some(uv_ids) => corners.map(|ix| uv[uv_ids[ix] as usize].map(f64::from)),
                None => corners.map(|ix| uv[ix].map(f64::from)),
            };
            if uv_orient2d(a, b, c).abs() <= 1e-12 {
                degenerate_uv += 1;
            }
        }
    }
    if degenerate > 0 {
        push_err(
            diags,
            "GEOM_DEGENERATE_TRI",
            format!("{name}: {degenerate} zero-area triangles"),
        );
    }
    if degenerate_uv > 0 {
        push_policy(
            diags,
            opts.strict,
            "UV0_DEGENERATE",
            format!("{name}: {degenerate_uv} triangles have zero UV0 area"),
        );
    }
}

/// Weld the attribute-split vertices in an emitted mesh and check its edge incidences.
fn check_render_mesh_topology_m(
    name: &str,
    primitives: &[(&[[f32; 3]], &[u32])],
    diags: &mut Vec<Diagnostic>,
) {
    let mut mesh = PolyMesh::new();
    let mut ids = BTreeMap::new();
    let mut edges = BTreeMap::<_, [usize; 2]>::new();
    for &(positions, indices) in primitives {
        let vertices: Vec<_> = positions
            .iter()
            .map(|&p| {
                *ids.entry(position_key(p))
                    .or_insert_with(|| mesh.add_vert(Vec3::from_array(p.map(f64::from))))
            })
            .collect();
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| vertices[i as usize]);
            mesh.add_face(vec![a, b, c], 0, None);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u != v {
                    edges.entry((u.min(v), u.max(v))).or_default()[usize::from(u > v)] += 1;
                }
            }
        }
    }
    let mut open = 0;
    let mut winding = 0;
    for &[fwd, rev] in edges.values() {
        if fwd + rev == 1 {
            open += 1;
        } else if fwd != rev {
            winding += 1;
        }
    }
    if open != 0 {
        push_err(
            diags,
            "RENDER_NOT_CLOSED",
            format!("{name}: {open} open boundary edges"),
        );
    }
    if winding != 0 {
        push_err(
            diags,
            "RENDER_WINDING",
            format!("{name}: {winding} inconsistently wound edges"),
        );
    }
    if open == 0 && winding == 0 {
        if let Err((code, message)) = check_shell_winding(&mesh, 1.0) {
            push_err(diags, code, format!("{name}: {message}"));
        }
    }
}

fn is_grid_aligned(val_cm: f32, grid_cm: f32) -> bool {
    let steps = (val_cm / grid_cm).round();
    (val_cm - steps * grid_cm).abs() <= 0.1
}

/// Check physical extent (`[1 cm, 100 m]`) and optional horizontal modular grid alignment.
/// `horiz_min_cm` and `horiz_size_cm` are the 2 horizontal ground-plane axes in cm.
pub(crate) fn check_extent_and_grid_cm(
    label: &str,
    size_cm: [f32; 3],
    horiz_min_cm: [f32; 2],
    horiz_size_cm: [f32; 2],
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    let max_dim = size_cm[0].max(size_cm[1]).max(size_cm[2]);
    if max_dim.is_finite() && (max_dim < 1.0 || max_dim > 10_000.0) {
        push_policy(
            diags,
            opts.strict,
            "EXTENT_SUSPICIOUS",
            format!("{label}: max dimension {max_dim:.2} cm outside [1 cm, 100 m]"),
        );
    }
    if let Some(grid) = opts.grid_cm {
        if grid.is_finite() && grid > 0.0 {
            let aligned = is_grid_aligned(horiz_min_cm[0], grid)
                && is_grid_aligned(horiz_min_cm[1], grid)
                && is_grid_aligned(horiz_size_cm[0], grid)
                && is_grid_aligned(horiz_size_cm[1], grid);
            if !aligned {
                push_policy(
                    diags,
                    opts.strict,
                    "GRID_SNAP_MISMATCH",
                    format!(
                        "{label}: horizontal bounds min=({:.2}, {:.2})cm size=({:.2}, {:.2})cm not snapped to {grid} cm grid",
                        horiz_min_cm[0], horiz_min_cm[1], horiz_size_cm[0], horiz_size_cm[1]
                    ),
                );
            }
        }
    }
}

pub(crate) fn check_studio_budgets(
    mat_count: usize,
    colliders: usize,
    render_tris: usize,
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    if opts.require_collision && colliders == 0 {
        push_err(
            diags,
            "MISSING_COLLISION",
            "collision required by policy, but asset contains no valid colliders",
        );
    }
    if colliders > opts.max_hulls {
        push_err(
            diags,
            "CHAOS_HULL_COUNT",
            format!(
                "{} collision hulls > {} max_hulls",
                colliders, opts.max_hulls
            ),
        );
    }
    if mat_count > opts.max_materials {
        push_policy(
            diags,
            opts.strict,
            "MATERIAL_BUDGET",
            format!(
                "{mat_count} material slots > {} max_materials",
                opts.max_materials
            ),
        );
    }
    if opts.profile == Some(ExportProfile::Mobile) {
        if mat_count > 2 {
            push_policy(
                diags,
                opts.strict,
                "MOBILE_MATERIAL_BUDGET",
                format!("Mobile profile recommends <= 2 material slots (got {mat_count})"),
            );
        }
        if colliders > 8 {
            push_policy(
                diags,
                opts.strict,
                "MOBILE_HULL_BUDGET",
                format!("Mobile profile recommends <= 8 collision hulls (got {colliders})"),
            );
        }
        if render_tris > 10_000 {
            push_policy(
                diags,
                opts.strict,
                "MOBILE_TRI_BUDGET",
                format!("Mobile profile recommends <= 10,000 triangles (got {render_tris})"),
            );
        }
    }
}

// ============================================================================
// GLB 2.0 Independent Parser & Verifier
// ============================================================================

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbDocument {
    asset: GlbAsset,
    buffers: Vec<GlbBuffer>,
    buffer_views: Vec<GlbView>,
    accessors: Vec<GlbAccessor>,
    meshes: Vec<GlbMesh>,
    #[serde(default)]
    nodes: Vec<GlbNode>,
    #[serde(default)]
    scenes: Vec<GlbScene>,
    #[serde(default)]
    scene: usize,
    #[serde(default)]
    materials: Vec<GlbMaterial>,
}

#[derive(Deserialize)]
struct GlbAsset {
    version: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbBuffer {
    byte_length: usize,
    uri: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbView {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbAccessor {
    buffer_view: usize,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    shape: String,
    #[serde(default)]
    normalized: bool,
    min: Option<[f32; 3]>,
    max: Option<[f32; 3]>,
}

#[derive(Deserialize)]
struct GlbScene {
    nodes: Vec<usize>,
}

#[derive(Deserialize)]
struct GlbNode {
    #[serde(default)]
    name: String,
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    scale: Option<[f32; 3]>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    matrix: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct GlbMesh {
    #[serde(default)]
    name: String,
    primitives: Vec<GlbPrimitive>,
}

#[derive(Deserialize)]
struct GlbPrimitive {
    attributes: BTreeMap<String, usize>,
    indices: usize,
    mode: Option<u32>,
    material: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbMaterial {
    name: String,
    alpha_mode: Option<String>,
    pbr_metallic_roughness: Option<GlbPbr>,
    #[serde(default)]
    extensions: GlbExtensions,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbPbr {
    base_color_factor: Option<[f32; 4]>,
    metallic_factor: Option<f32>,
    roughness_factor: Option<f32>,
}

#[derive(Default, Deserialize)]
struct GlbExtensions {
    #[serde(rename = "KHR_materials_transmission")]
    transmission: Option<GlbTransmission>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GlbTransmission {
    #[serde(default)]
    transmission_factor: f32,
}

fn glb_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_glb(bytes: &[u8]) -> Result<(GlbDocument, &[u8]), (&'static str, String)> {
    let err = |code, message: &str| (code, message.to_string());
    let header = bytes
        .get(..20)
        .ok_or_else(|| err("GLB_TOO_SMALL", "missing GLB header"))?;
    if &header[..4] != b"glTF" {
        return Err(err("GLB_BAD_MAGIC", "header magic is not glTF"));
    }
    if glb_u32(&header[4..]) != 2 {
        return Err(err("GLB_BAD_VERSION", "expected GLB version 2"));
    }
    if glb_u32(&header[8..]) as usize != bytes.len() {
        return Err(err(
            "GLB_LEN_MISMATCH",
            "header length does not match file size",
        ));
    }
    if &header[16..] != b"JSON" {
        return Err(err("GLB_BAD_JSON_CHUNK", "first chunk must be JSON"));
    }
    let json_len = glb_u32(&header[12..]) as usize;
    let Some((json, rest)) = bytes[20..].split_at_checked(json_len) else {
        return Err(err("GLB_TRUNCATED", "truncated JSON chunk"));
    };
    let Some((bin_header, bin)) = rest.split_at_checked(8) else {
        return Err(err("GLB_TRUNCATED", "missing BIN chunk"));
    };
    if json_len % 4 != 0 || bin.len() % 4 != 0 {
        return Err(err(
            "GLB_CHUNK_UNALIGNED",
            "GLB chunks must be 4-byte aligned",
        ));
    }
    if &bin_header[4..] != b"BIN\0" || glb_u32(bin_header) as usize != bin.len() {
        return Err(err("GLB_BAD_BIN_CHUNK", "expected one complete BIN chunk"));
    }
    let doc = serde_json::from_slice(json).map_err(|e| ("GLB_INVALID_JSON", e.to_string()))?;
    Ok((doc, bin))
}

impl GlbDocument {
    fn data<'a>(
        &self,
        bin: &'a [u8],
        acc: &GlbAccessor,
        shape: &str,
        width: usize,
        align: usize,
    ) -> Result<&'a [u8], &'static str> {
        if acc.shape != shape || acc.count == 0 || acc.normalized {
            return Err("unexpected accessor shape, count or normalization");
        }
        let view = self
            .buffer_views
            .get(acc.buffer_view)
            .ok_or("missing bufferView")?;
        if view.buffer != 0
            || view.byte_stride.is_some()
            || view.byte_offset % 4 != 0
            || acc.byte_offset % align != 0
        {
            return Err("expected aligned, tightly packed data in buffer 0");
        }
        let size = acc
            .count
            .checked_mul(width)
            .ok_or("accessor size overflow")?;
        let view = bin
            .get(view.byte_offset..)
            .and_then(|s| s.get(..view.byte_length))
            .ok_or("bufferView exceeds BIN bounds")?;
        view.get(acc.byte_offset..)
            .and_then(|s| s.get(..size))
            .ok_or("accessor exceeds bufferView bounds")
    }

    fn vectors<const N: usize>(
        &self,
        bin: &[u8],
        index: usize,
    ) -> Result<Vec<[f32; N]>, &'static str> {
        let acc = self.accessors.get(index).ok_or("missing accessor")?;
        if acc.component_type != 5126 {
            return Err("expected FLOAT accessor");
        }
        let shape = ["VEC2", "VEC3", "VEC4"][N - 2];
        let data = self.data(bin, acc, shape, 4 * N, 4)?;
        Ok(data
            .chunks_exact(N * 4)
            .map(|v| std::array::from_fn(|k| f32::from_bits(glb_u32(&v[k * 4..]))))
            .collect())
    }

    fn indices(&self, bin: &[u8], index: usize) -> Result<(Vec<u32>, bool), &'static str> {
        let acc = self.accessors.get(index).ok_or("missing index accessor")?;
        let (width, restart) = match acc.component_type {
            5123 => (2, u16::MAX as u32),
            5125 => (4, u32::MAX),
            _ => return Err("expected UNSIGNED_SHORT or UNSIGNED_INT indices"),
        };
        let indices: Vec<_> = self
            .data(bin, acc, "SCALAR", width, width)?
            .chunks_exact(width)
            .map(|s| {
                if width == 2 {
                    u16::from_le_bytes([s[0], s[1]]) as u32
                } else {
                    glb_u32(s)
                }
            })
            .collect();
        let has_restart = indices.contains(&restart);
        Ok((indices, has_restart))
    }
}

fn glb_attribute<const N: usize>(
    doc: &GlbDocument,
    bin: &[u8],
    index: Option<&usize>,
    label: &str,
    count: usize,
    diags: &mut Vec<Diagnostic>,
) -> Option<Vec<[f32; N]>> {
    match doc.vectors(bin, *index?) {
        Ok(values) if values.len() == count => Some(values),
        Ok(_) => {
            push_err(
                diags,
                "GLB_ATTR_LEN_MISMATCH",
                format!("{label} count != POSITION count"),
            );
            None
        }
        Err(e) => {
            push_err(diags, "GLB_BAD_ACCESSOR", format!("{label}: {e}"));
            None
        }
    }
}

fn glb_collider(name: &str) -> bool {
    name.starts_with("UCX_") || name.starts_with("UBX_")
}

fn glb_scene<'a>(
    doc: &'a GlbDocument,
    diags: &mut Vec<Diagnostic>,
) -> (Vec<bool>, Option<&'a str>) {
    let mut reachable = vec![false; doc.meshes.len()];
    let mut render_name = None;
    let Some(scene) = doc.scenes.get(doc.scene) else {
        push_err(
            diags,
            "GLB_BAD_SCENE",
            "missing or out-of-bounds default scene",
        );
        return (reachable, None);
    };
    let mut seen = vec![false; doc.nodes.len()];
    let mut stack = scene.nodes.clone();
    while let Some(index) = stack.pop() {
        let Some(node) = doc.nodes.get(index) else {
            push_err(diags, "GLB_BAD_NODE", format!("out-of-bounds node {index}"));
            continue;
        };
        if std::mem::replace(&mut seen[index], true) {
            push_err(
                diags,
                "GLB_NODE_CYCLE",
                format!("node {index} referenced more than once"),
            );
            continue;
        }
        if node.matrix.is_some()
            || node
                .rotation
                .is_some_and(|q| (q.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() > 1e-3)
        {
            push_err(
                diags,
                "GLB_BAD_TRANSFORM",
                format!("node {index}: expected TRS with unit quaternion"),
            );
        }
        if node
            .scale
            .is_some_and(|s| s.iter().any(|x| (x - 1.0).abs() > 1e-4))
        {
            push_err(
                diags,
                "GLB_NON_IDENTITY_SCALE",
                format!("node {index}: expected unit scale"),
            );
        }
        if let Some(mesh_index) = node.mesh {
            if let Some(mesh) = doc.meshes.get(mesh_index) {
                reachable[mesh_index] = true;
                if node.name != mesh.name {
                    push_err(
                        diags,
                        "GLB_MESH_NAME_MISMATCH",
                        format!("node {:?} references mesh {:?}", node.name, mesh.name),
                    );
                }
                if !glb_collider(&mesh.name) {
                    render_name.get_or_insert(mesh.name.as_str());
                }
                if node
                    .translation
                    .is_some_and(|t| t.iter().any(|x| x.abs() > 1e-4))
                    || node
                        .rotation
                        .is_some_and(|r| r[..3].iter().any(|x| x.abs() > 1e-4))
                {
                    push_err(
                        diags,
                        "GLB_ROOT_TRANSFORM",
                        format!("mesh node {index} must bake its pivot into vertices"),
                    );
                }
            } else {
                push_err(
                    diags,
                    "GLB_BAD_MESH_REF",
                    format!("node {index} references missing mesh {mesh_index}"),
                );
            }
        }
        stack.extend(node.children.iter().rev());
    }
    (reachable, render_name)
}

fn glb_is_translucent(mat: &GlbMaterial, diags: &mut Vec<Diagnostic>) -> bool {
    let mode = mat.alpha_mode.as_deref().unwrap_or("OPAQUE");
    if !matches!(mode, "OPAQUE" | "MASK" | "BLEND") {
        push_err(
            diags,
            "GLB_BAD_MATERIAL",
            format!("{}: invalid alphaMode {mode}", mat.name),
        );
    }
    let mut alpha = 1.0;
    if let Some(pbr) = &mat.pbr_metallic_roughness {
        let color = pbr.base_color_factor.unwrap_or([1.0; 4]);
        for (label, values) in [
            ("baseColorFactor", color.as_slice()),
            ("metallicFactor", pbr.metallic_factor.as_slice()),
            ("roughnessFactor", pbr.roughness_factor.as_slice()),
        ] {
            if values.iter().any(|v| !(0.0..=1.0).contains(v)) {
                push_err(
                    diags,
                    "GLB_BAD_MATERIAL",
                    format!("{}: {label} out of [0,1]", mat.name),
                );
            }
        }
        alpha = color[3];
        if alpha < 1.0 && mode == "OPAQUE" {
            push_err(
                diags,
                "GLB_ALPHA_MODE_MISMATCH",
                format!("{}: alpha {alpha} requires BLEND or MASK", mat.name),
            );
        }
    }
    alpha < 1.0
        || mode == "BLEND"
        || mat
            .extensions
            .transmission
            .as_ref()
            .is_some_and(|t| t.transmission_factor > 0.0)
}

pub fn verify_glb_bytes(bytes: &[u8]) -> VerifyReport {
    verify_glb_with_options(bytes, &VerifyOptions::default())
}

pub fn verify_glb_with_options(bytes: &[u8], opts: &VerifyOptions) -> VerifyReport {
    let mut report = VerifyReport {
        ok: false,
        format: "glb".into(),
        meshes: 0,
        render_tris: 0,
        colliders: 0,
        diagnostics: Vec::new(),
    };
    let diags = &mut report.diagnostics;
    let (doc, bin) = match read_glb(bytes) {
        Ok(parsed) => parsed,
        Err((code, msg)) => {
            push_err(diags, code, msg);
            return report;
        }
    };
    if doc.asset.version != "2.0" {
        push_err(diags, "GLB_ASSET_VERSION", "asset.version must be 2.0");
    }
    let bin = match doc.buffers.as_slice() {
        [buffer] if buffer.uri.is_none() && (1..=bin.len()).contains(&buffer.byte_length) => {
            &bin[..buffer.byte_length]
        }
        _ => {
            push_err(
                diags,
                "GLB_BUFFER_OOB",
                "expected one nonempty buffer within the BIN chunk",
            );
            return report;
        }
    };
    let (reachable, render_name) = glb_scene(&doc, diags);
    let translucent: Vec<_> = doc
        .materials
        .iter()
        .map(|m| glb_is_translucent(m, diags))
        .collect();
    let mut render_min = [f32::INFINITY; 3];
    let mut render_max = [f32::NEG_INFINITY; 3];
    report.meshes = doc.meshes.len();

    for (index, mesh) in doc.meshes.iter().enumerate() {
        let name = &mesh.name;
        if !reachable[index] {
            push_err(
                diags,
                "GLB_ORPHAN_MESH",
                format!("{name}: mesh is outside the active scene"),
            );
        }
        let collider = glb_collider(name);
        if collider {
            report.colliders += 1;
            if let Some(render) = render_name {
                let prefix = format!("{}{render}_", &name[..4]);
                if !name.starts_with(&prefix) {
                    push_policy(
                        diags,
                        opts.strict,
                        "COLLIDER_NAME_MISMATCH",
                        format!("{name}: expected prefix {prefix}"),
                    );
                }
            }
        }
        let Some(first) = mesh.primitives.first() else {
            push_err(
                diags,
                "GLB_EMPTY_MESH",
                format!("{name}: mesh has no primitives"),
            );
            continue;
        };
        let mut uv1_points = Vec::new();
        let mut uv1_indices = Vec::new();
        let mut geometry = Vec::new();
        for prim in &mesh.primitives {
            if prim.mode.unwrap_or(4) != 4 {
                push_err(diags, "GLB_BAD_MODE", format!("{name}: expected TRIANGLES"));
                continue;
            }
            match prim.material {
                Some(_) if collider => push_err(diags, "GLB_COLLIDER_HAS_MATERIAL", name),
                Some(i) if i >= translucent.len() => {
                    push_err(
                        diags,
                        "GLB_BAD_MATERIAL",
                        format!("{name}: material index {i} out of bounds"),
                    );
                }
                Some(i) if opts.profile == Some(ExportProfile::Nanite) && translucent[i] => {
                    push_err(
                        diags,
                        "NANITE_TRANSLUCENT",
                        format!("{name}: translucent material slot {i}"),
                    );
                }
                None if !collider && !doc.materials.is_empty() => {
                    push_err(diags, "GLB_MISSING_MATERIAL", name)
                }
                _ => {}
            }
            let positions = prim
                .attributes
                .get("POSITION")
                .ok_or("missing POSITION")
                .and_then(|&i| doc.vectors::<3>(bin, i).map(|v| (i, v)));
            let ((pos_accessor, pos), (indices, restart)) =
                match (positions, doc.indices(bin, prim.indices)) {
                    (Ok(pos), Ok(indices)) => (pos, indices),
                    (Err(e), _) | (_, Err(e)) => {
                        push_err(diags, "GLB_BAD_ACCESSOR", format!("{name}: {e}"));
                        continue;
                    }
                };
            if indices.len() % 3 != 0 {
                push_err(
                    diags,
                    "GLB_BAD_INDICES",
                    format!("{name}: index count must be divisible by 3"),
                );
                continue;
            }
            if restart {
                push_err(
                    diags,
                    "GLB_PRIMITIVE_RESTART",
                    format!("{name}: reserved index value"),
                );
            }
            if let Some(&ix) = indices.iter().find(|&&ix| ix as usize >= pos.len()) {
                push_err(
                    diags,
                    "GLB_IDX_OOB",
                    format!("{name}: index {ix} >= {}", pos.len()),
                );
                continue;
            }
            if pos.iter().flatten().any(|x| !x.is_finite()) {
                push_err(diags, "GLB_NAN_POS", format!("{name}: non-finite position"));
                continue;
            }
            let (min, max) = aabb_f32(&pos);
            let acc = &doc.accessors[pos_accessor];
            match (acc.min, acc.max) {
                (Some(lo), Some(hi)) => {
                    if (0..3)
                        .any(|k| (lo[k] - min[k]).abs() > 1e-4 || (hi[k] - max[k]).abs() > 1e-4)
                    {
                        push_err(
                            diags,
                            "GLB_BAD_BOUNDS",
                            format!("{name}: POSITION min/max mismatch"),
                        );
                    }
                }
                _ => push_err(
                    diags,
                    "GLB_MISSING_BOUNDS",
                    format!("{name}: POSITION min/max required"),
                ),
            }
            if collider {
                check_collider(name, &pos, &indices, 1.0, opts, diags);
                continue;
            }
            report.render_tris += indices.len() / 3;
            for k in 0..3 {
                render_min[k] = render_min[k].min(min[k]);
                render_max[k] = render_max[k].max(max[k]);
            }
            let attrs = &prim.attributes;
            for (attr, code) in [
                ("NORMAL", "GLB_NORMAL_MISSING"),
                ("TEXCOORD_0", "GLB_UV0_MISSING"),
            ] {
                if !attrs.contains_key(attr) {
                    push_err(diags, code, format!("{name}: missing {attr}"));
                }
            }
            for attr in ["TANGENT", "TEXCOORD_1"] {
                if attrs.contains_key(attr) != first.attributes.contains_key(attr) {
                    push_err(
                        diags,
                        "GLB_INCONSISTENT_ATTR",
                        format!("{name}: inconsistent {attr} across primitives"),
                    );
                }
            }
            let count = pos.len();
            let normals =
                glb_attribute::<3>(&doc, bin, attrs.get("NORMAL"), "NORMAL", count, diags);
            let uv0 = glb_attribute::<2>(
                &doc,
                bin,
                attrs.get("TEXCOORD_0"),
                "TEXCOORD_0",
                count,
                diags,
            );
            check_render_prim_geometry_m(
                name,
                &pos,
                &indices,
                normals.as_deref().unwrap_or_default(),
                uv0.as_deref().map(|uv| (uv, Some(indices.as_slice()))),
                opts,
                diags,
            );
            let tangents =
                glb_attribute::<4>(&doc, bin, attrs.get("TANGENT"), "TANGENT", count, diags);
            if let (Some(normals), Some(tangents)) = (&normals, tangents) {
                for (n, t) in normals.iter().zip(tangents) {
                    let dot = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
                    let len = t[..3].iter().map(|v| v * v).sum::<f32>().sqrt();
                    if t.iter().any(|v| !v.is_finite())
                        || dot.abs() > 1e-3
                        || (len - 1.0).abs() > 1e-3
                        || (t[3].abs() - 1.0).abs() > 1e-3
                    {
                        push_err(
                            diags,
                            "GLB_BAD_TANGENT",
                            format!("{name}: invalid tangent frame"),
                        );
                        break;
                    }
                }
            }
            if let Some(uv1) = glb_attribute::<2>(
                &doc,
                bin,
                attrs.get("TEXCOORD_1"),
                "TEXCOORD_1",
                count,
                diags,
            ) {
                let base = uv1_points.len() as u32;
                uv1_points.extend(uv1);
                uv1_indices.extend(indices.iter().map(|ix| base + ix));
            }
            geometry.push((pos, indices));
        }
        if !collider {
            if geometry.len() == mesh.primitives.len() {
                let refs: Vec<_> = geometry
                    .iter()
                    .map(|(p, i)| (p.as_slice(), i.as_slice()))
                    .collect();
                check_render_mesh_topology_m(name, &refs, diags);
            }
            if first.attributes.contains_key("TEXCOORD_1") {
                check_uv1_layout(name, &uv1_points, &uv1_indices, opts, diags);
            } else if matches!(
                opts.profile,
                Some(ExportProfile::Classic | ExportProfile::Mobile)
            ) {
                push_err(
                    diags,
                    "UV1_MISSING",
                    format!("{name}: Classic/Mobile requires lightmap UVs"),
                );
            }
        }
    }
    if render_min[0].is_finite() {
        let size = std::array::from_fn(|k| (render_max[k] - render_min[k]) * 100.0);
        check_extent_and_grid_cm(
            render_name.unwrap_or("render"),
            size,
            [render_min[0] * 100.0, render_min[2] * 100.0],
            [size[0], size[2]],
            opts,
            diags,
        );
    } else {
        push_err(diags, "GLB_NO_RENDER_MESH", "missing render geometry");
    }
    check_studio_budgets(
        doc.materials.len(),
        report.colliders,
        report.render_tris,
        opts,
        diags,
    );
    report.ok = !diags.iter().any(|d| d.level == DiagLevel::Error);
    report
}

// ============================================================================
// Independent OpenUSD ASCII (`.usda`) Parser & Verifier
// ============================================================================

#[derive(Default)]
struct UsdAttr {
    value_str: Option<String>,
    value_f64: Option<f64>,
    value_bool: Option<bool>,
    vec2s: Vec<[f32; 2]>,
    vec3s: Vec<[f32; 3]>,
    ints: Vec<u32>,
    floats: Vec<f32>,
    interpolation: Option<String>,
}

#[derive(Default)]
struct UsdPrim {
    prim_type: String,
    name: String,
    path: String,
    lod_variant: Option<String>,
    api_schemas: Vec<String>,
    attrs: BTreeMap<String, UsdAttr>,
    rels: BTreeMap<String, String>,
    children: Vec<UsdPrim>,
}

#[derive(Default)]
struct UsdMeta {
    default_prim: Option<String>,
    up_axis: Option<String>,
    meters_per_unit: Option<f64>,
    api_schemas: Vec<String>,
    interpolation: Option<String>,
}

struct UsdStage {
    meta: UsdMeta,
    root_prims: Vec<UsdPrim>,
}

// Read the small ASCII grammar used by the emitter. Tokens borrow the input,
// so large point/index arrays never allocate one string per number.
struct UsdReader<'a>(&'a str);

impl<'a> UsdReader<'a> {
    fn trim(&mut self) {
        loop {
            self.0 = self.0.trim_start();
            if !self.0.starts_with('#') {
                break;
            }
            self.0 = self.0.split_once('\n').map_or("", |(_, tail)| tail);
        }
    }

    fn take(&mut self, prefix: char) -> bool {
        self.trim();
        if let Some(rest) = self.0.strip_prefix(prefix) {
            self.0 = rest;
            return true;
        }
        false
    }

    fn expect(&mut self, prefix: char) -> Result<(), String> {
        self.take(prefix)
            .then_some(())
            .ok_or_else(|| format!("expected '{prefix}'"))
    }

    fn word(&mut self) -> Result<&'a str, String> {
        self.trim();
        let len = self
            .0
            .find(|c: char| c.is_whitespace() || "{}()[]=,\"<>#".contains(c))
            .unwrap_or(self.0.len());
        if len == 0 {
            return Err("expected identifier or number".into());
        }
        let (word, tail) = self.0.split_at(len);
        self.0 = tail;
        Ok(word)
    }

    fn quoted(&mut self, open: char, close: char) -> Result<&'a str, String> {
        self.expect(open)?;
        let (value, tail) = self
            .0
            .split_once(close)
            .ok_or_else(|| format!("missing '{close}'"))?;
        self.0 = tail;
        Ok(value)
    }

    fn string(&mut self) -> Result<String, String> {
        Ok(self.quoted('"', '"')?.to_owned())
    }

    fn number<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        let token = self.word()?;
        token
            .parse()
            .map_err(|_| format!("invalid number '{token}'"))
    }

    fn list<T>(
        &mut self,
        end: char,
        read: impl Fn(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let mut values = Vec::new();
        while !self.take(end) {
            values.push(read(self)?);
            if !self.take(',') {
                self.expect(end)?;
                break;
            }
        }
        Ok(values)
    }

    fn tuple(&mut self) -> Result<Vec<f32>, String> {
        self.expect('(')?;
        self.list(')', Self::number)
    }

    fn vector<const N: usize>(&mut self) -> Result<[f32; N], String> {
        self.expect('(')?;
        let mut values = [0.0; N];
        for (i, value) in values.iter_mut().enumerate() {
            if i > 0 {
                self.expect(',')?;
            }
            *value = self.number()?;
        }
        self.expect(')')?;
        Ok(values)
    }

    fn metadata(&mut self) -> Result<UsdMeta, String> {
        let mut meta = UsdMeta::default();
        if !self.take('(') {
            return Ok(meta);
        }
        while !self.take(')') {
            let mut key = self.word()?;
            if key == "prepend" {
                key = self.word()?;
            }
            self.expect('=')?;
            match key {
                "defaultPrim" => meta.default_prim = Some(self.string()?),
                "upAxis" => meta.up_axis = Some(self.string()?),
                "metersPerUnit" => meta.meters_per_unit = Some(self.number()?),
                "interpolation" => meta.interpolation = Some(self.string()?),
                "apiSchemas" => {
                    self.expect('[')?;
                    meta.api_schemas = self.list(']', Self::string)?;
                }
                "doc" | "kind" | "variantSets" => {
                    self.quoted('"', '"')?;
                }
                "variants" => {
                    self.expect('{')?;
                    if self.word()? != "string" || self.word()? != "LOD" {
                        return Err("expected the LOD variant selection".into());
                    }
                    self.expect('=')?;
                    self.quoted('"', '"')?;
                    self.expect('}')?;
                }
                _ => return Err(format!("unsupported USDA metadata '{key}'")),
            }
        }
        Ok(meta)
    }

    fn property(&mut self, ty: &str) -> Result<UsdAttr, String> {
        let mut attr = UsdAttr::default();
        self.trim();
        if self.take('[') {
            match ty {
                "point3f" | "normal3f" | "float3" | "color3f" => {
                    attr.vec3s = self.list(']', Self::vector)?
                }
                "texCoord2f" | "float2" => attr.vec2s = self.list(']', Self::vector)?,
                "int" => attr.ints = self.list(']', Self::number)?,
                "float" => attr.floats = self.list(']', Self::number)?,
                "token" => {
                    self.list(']', |r| r.quoted('"', '"'))?;
                }
                _ => return Err(format!("unsupported USDA array type '{ty}'")),
            }
        } else {
            match ty {
                "token" | "string" if self.0.starts_with('<') => {
                    self.quoted('<', '>')?;
                }
                "token" | "string" => attr.value_str = Some(self.string()?),
                "float" | "double" => attr.value_f64 = Some(self.number()?),
                "bool" => {
                    attr.value_bool = Some(match self.word()? {
                        "true" | "1" => true,
                        "false" | "0" => false,
                        _ => return Err("expected a boolean".into()),
                    });
                }
                "float3" | "double3" | "color3f" => attr.vec3s.push(self.vector()?),
                "quatf" | "quatd" => attr.floats = self.tuple()?,
                _ => return Err(format!("unsupported USDA property type '{ty}'")),
            }
        }
        attr.interpolation = self.metadata()?.interpolation;
        Ok(attr)
    }

    fn prim(&mut self, parent: &str, lod: Option<&str>, depth: usize) -> Result<UsdPrim, String> {
        if depth > 6 {
            return Err("unexpected USDA prim nesting".into());
        }
        let prim_type = self.word()?.to_owned();
        let name = self.string()?;
        let api_schemas = self.metadata()?.api_schemas;
        let mut prim = UsdPrim {
            prim_type,
            path: format!("{parent}/{name}"),
            name,
            api_schemas,
            lod_variant: lod.map(str::to_owned),
            ..UsdPrim::default()
        };
        self.body(&mut prim, lod, depth)?;
        Ok(prim)
    }

    fn body(&mut self, prim: &mut UsdPrim, lod: Option<&str>, depth: usize) -> Result<(), String> {
        self.expect('{')?;
        while !self.take('}') {
            match self.word()? {
                "def" => prim.children.push(self.prim(&prim.path, lod, depth + 1)?),
                "variantSet" if depth == 0 && lod.is_none() => {
                    if self.quoted('"', '"')? != "LOD" {
                        return Err("only the LOD variant set is supported".into());
                    }
                    self.expect('=')?;
                    self.expect('{')?;
                    while !self.take('}') {
                        let variant = self.quoted('"', '"')?;
                        self.body(prim, Some(variant), depth)?;
                    }
                }
                "rel" => {
                    let name = self.word()?.to_owned();
                    self.expect('=')?;
                    let path = self.quoted('<', '>')?;
                    prim.rels.insert(name, path.to_owned());
                }
                ty => {
                    let ty = if matches!(ty, "custom" | "uniform") {
                        self.word()?
                    } else {
                        ty
                    };
                    if self.take('[') {
                        self.expect(']')?;
                    }
                    let name = self.word()?.to_owned();
                    if self.take('=') {
                        prim.attrs.insert(name, self.property(ty)?);
                    }
                }
            }
        }
        Ok(())
    }
}

fn parse_usda_stage(usda: &str) -> Result<UsdStage, String> {
    let (header, body) = usda.split_once('\n').ok_or("missing USDA stage")?;
    if header.trim() != "#usda 1.0" {
        return Err("missing #usda 1.0 header".into());
    }
    let mut reader = UsdReader(body);
    let meta = reader.metadata()?;
    let mut root_prims = Vec::new();
    reader.trim();
    while !reader.0.is_empty() {
        if reader.word()? != "def" {
            return Err("expected top-level prim definition".into());
        }
        root_prims.push(reader.prim("", None, 0)?);
        reader.trim();
    }
    Ok(UsdStage { meta, root_prims })
}

fn collect_prims<'a>(prim: &'a UsdPrim, out: &mut Vec<&'a UsdPrim>) {
    out.push(prim);
    for c in &prim.children {
        collect_prims(c, out);
    }
}

fn check_usda_xform_scale(prim: &UsdPrim, diags: &mut Vec<Diagnostic>) {
    if let Some(scale) = prim.attrs.get("xformOp:scale") {
        if let Some(s) = scale.vec3s.first() {
            if !s.iter().all(|v| v.is_finite())
                || (s[0] - 1.0).abs() > 1e-4
                || (s[1] - 1.0).abs() > 1e-4
                || (s[2] - 1.0).abs() > 1e-4
            {
                push_err(
                    diags,
                    "USD_NON_IDENTITY_SCALE",
                    format!("{}: non-identity xformOp:scale {:?}", prim.name, s),
                );
            }
        }
    }
    if let Some(t) = prim.attrs.get("xformOp:translate") {
        if let Some(v) = t.vec3s.first() {
            if v.iter().any(|x| !x.is_finite()) {
                push_err(
                    diags,
                    "USD_BAD_TRANSFORM",
                    format!("{}: non-finite translate", prim.name),
                );
            }
        }
    }
    if let Some(o) = prim.attrs.get("xformOp:orient") {
        let q = &o.floats;
        if q.len() != 4 || q.iter().any(|x| !x.is_finite()) {
            push_err(
                diags,
                "USD_BAD_TRANSFORM",
                format!("{}: invalid xformOp:orient", prim.name),
            );
        } else {
            let len = ((q[0] as f64).powi(2)
                + (q[1] as f64).powi(2)
                + (q[2] as f64).powi(2)
                + (q[3] as f64).powi(2))
            .sqrt();
            if (len - 1.0).abs() > 1e-3 {
                push_err(
                    diags,
                    "USD_BAD_TRANSFORM",
                    format!("{}: non-unit xformOp:orient (len={len:.5})", prim.name),
                );
            }
        }
    }
}

fn usd_uv_corners(
    prim: &UsdPrim,
    key: &str,
    points: usize,
    corners: &[u32],
    diags: &mut Vec<Diagnostic>,
) -> Option<Vec<[f32; 2]>> {
    let uv = prim.attrs.get(key)?;
    let (face_varying, count) = match uv.interpolation.as_deref().unwrap_or("vertex") {
        "faceVarying" => (true, corners.len()),
        "vertex" => (false, points),
        _ => {
            push_err(
                diags,
                "USD_BAD_PRIMVAR",
                format!("{}: unsupported {key} interpolation", prim.name),
            );
            return None;
        }
    };
    let indices = prim.attrs.get(&format!("{key}:indices"));
    if let Some(indices) = indices {
        if indices.ints.len() != count || indices.ints.iter().any(|&i| i as usize >= uv.vec2s.len())
        {
            push_err(
                diags,
                "USD_BAD_PRIMVAR",
                format!("{}: invalid {key}:indices", prim.name),
            );
            return None;
        }
    } else if uv.vec2s.len() != count {
        push_err(
            diags,
            "USD_ATTR_LEN_MISMATCH",
            format!("{}: {key} count mismatch", prim.name),
        );
        return None;
    }
    Some(
        corners
            .iter()
            .enumerate()
            .map(|(i, &vertex)| {
                let index = if face_varying { i } else { vertex as usize };
                uv.vec2s[indices.map_or(index, |a| a.ints[index] as usize)]
            })
            .collect(),
    )
}

pub fn verify_usda_str(usda: &str) -> VerifyReport {
    verify_usda_with_options(usda, &VerifyOptions::default())
}

pub fn verify_usda_with_options(usda: &str, opts: &VerifyOptions) -> VerifyReport {
    let mut diags = Vec::new();
    let stage = match parse_usda_stage(usda) {
        Ok(s) => s,
        Err(e) => {
            let code = if e.contains("#usda 1.0") {
                "USD_BAD_HEADER"
            } else if e.contains("unbalanced") || e.contains("unterminated") {
                "USD_UNBALANCED_BRACES"
            } else {
                "USD_SYNTAX_ERROR"
            };
            push_err(&mut diags, code, e);
            return VerifyReport {
                ok: false,
                format: "usda".into(),
                meshes: 0,
                render_tris: 0,
                colliders: 0,
                diagnostics: diags,
            };
        }
    };

    if stage.meta.up_axis.as_deref() != Some("Z") {
        push_err(&mut diags, "USD_BAD_UPAXIS", "missing or non-'Z' upAxis");
    }
    if !stage
        .meta
        .meters_per_unit
        .is_some_and(|m| (m - 0.01).abs() <= 1e-5)
    {
        push_err(
            &mut diags,
            "USD_BAD_UNITS",
            "missing or non-0.01 metersPerUnit",
        );
    }
    match stage.meta.default_prim {
        Some(ref dp) if stage.root_prims.iter().any(|p| p.name == *dp) => {}
        Some(ref dp) => push_err(
            &mut diags,
            "USD_BAD_DEFAULT_PRIM",
            format!("defaultPrim '{dp}' not found at root"),
        ),
        None => push_err(
            &mut diags,
            "USD_BAD_DEFAULT_PRIM",
            "missing stage defaultPrim",
        ),
    }

    let mut all_prims = Vec::new();
    for rp in &stage.root_prims {
        collect_prims(rp, &mut all_prims);
    }

    // Validate materials and collect translucent material paths
    let mut mat_translucent: BTreeMap<String, bool> = BTreeMap::new();
    for p in &all_prims {
        if p.prim_type == "Xform" {
            check_usda_xform_scale(p, &mut diags);
        }
        if p.prim_type == "Material" {
            let mut found_surface = false;
            let mut translucent = false;
            if let Some(attr) = p.attrs.get("sculta:transmission") {
                match attr.value_f64 {
                    Some(transmission) if transmission > 0.0 && transmission <= 1.0 => {
                        translucent = true;
                        diags.push(Diagnostic {
                            level: DiagLevel::Info,
                            code: "USD_TRANSMISSION_APPROXIMATED".into(),
                            message: format!(
                                "{}: UsdPreviewSurface approximates transmission with opacity",
                                p.name
                            ),
                        });
                    }
                    Some(0.0) => {}
                    _ => push_err(
                        &mut diags,
                        "USD_BAD_MATERIAL",
                        format!("{}: sculta:transmission out of [0,1]", p.name),
                    ),
                }
            }
            for ch in &p.children {
                if ch.prim_type == "Shader"
                    && ch.attrs.get("info:id").and_then(|a| a.value_str.as_deref())
                        == Some("UsdPreviewSurface")
                {
                    found_surface = true;
                    if let Some(dc) = ch.attrs.get("inputs:diffuseColor") {
                        if let Some(c) = dc.vec3s.first() {
                            if c.iter()
                                .any(|v| !v.is_finite() || *v < -1e-4 || *v > 1.0001)
                            {
                                push_err(
                                    &mut diags,
                                    "USD_BAD_MATERIAL",
                                    format!("{}: inputs:diffuseColor out of [0,1]", p.name),
                                );
                            }
                        }
                    }
                    for sname in ["inputs:metallic", "inputs:roughness", "inputs:opacity"] {
                        if let Some(a) = ch.attrs.get(sname) {
                            match a.value_f64 {
                                Some(v) if v.is_finite() && (-1e-4..=1.0001).contains(&v) => {
                                    if sname == "inputs:opacity" && v < 1.0 {
                                        translucent = true;
                                    }
                                }
                                _ => push_err(
                                    &mut diags,
                                    "USD_BAD_MATERIAL",
                                    format!("{}: {sname} out of [0,1]", p.name),
                                ),
                            }
                        }
                    }
                }
            }
            if !found_surface {
                push_err(
                    &mut diags,
                    "USD_BAD_MATERIAL",
                    format!("{}: Material missing UsdPreviewSurface shader", p.name),
                );
            }
            mat_translucent.insert(p.path.clone(), translucent);
        }
    }

    let mut meshes = 0usize;
    let mut colliders = 0usize;
    let mut lod0_tris: Option<usize> = None;
    let mut single_tris = 0usize;
    let mut render_mesh_count = 0usize;
    let mut render_min_cm = [f32::INFINITY; 3];
    let mut render_max_cm = [f32::NEG_INFINITY; 3];

    for p in &all_prims {
        if p.prim_type != "Mesh" {
            continue;
        }
        let disp_name = match p.lod_variant.as_deref() {
            Some(v) => format!("{v}/{}", p.name),
            None => p.name.clone(),
        };
        meshes += 1;
        check_usda_xform_scale(p, &mut diags);

        let has_coll_api = p.api_schemas.iter().any(|s| s == "PhysicsCollisionAPI");
        let has_mesh_coll_api = p.api_schemas.iter().any(|s| s == "PhysicsMeshCollisionAPI");
        let has_mat_api = p.api_schemas.iter().any(|s| s == "MaterialBindingAPI");
        let has_purpose_guide =
            p.attrs.get("purpose").and_then(|a| a.value_str.as_deref()) == Some("guide");
        let has_st = p.attrs.contains_key("primvars:st");
        let has_subsets = p.children.iter().any(|c| c.prim_type == "GeomSubset");
        let has_render_hints = has_mat_api || has_st || has_subsets || p.lod_variant.is_some();

        // Name-independent collider classification via USD Physics APIs & purpose="guide".
        // Also catches bare UCX_/UBX_ meshes that mistakenly omitted Physics APIs.
        let is_legacy_named = p.name.starts_with("UCX_") || p.name.starts_with("UBX_");
        let is_collider = has_purpose_guide
            || (has_mesh_coll_api && !has_render_hints)
            || (is_legacy_named && !has_render_hints);

        if p.attrs
            .get("subdivisionScheme")
            .and_then(|a| a.value_str.as_deref())
            != Some("none")
        {
            push_err(
                &mut diags,
                "USD_SUBDIV_MISSING",
                format!("{}: missing subdivisionScheme = \"none\"", p.name),
            );
        }
        if p.attrs
            .get("orientation")
            .and_then(|a| a.value_str.as_deref())
            != Some("rightHanded")
        {
            push_err(
                &mut diags,
                "USD_ORIENT_MISSING",
                format!("{}: missing orientation = \"rightHanded\"", p.name),
            );
        }

        let pts = p
            .attrs
            .get("points")
            .map(|a| a.vec3s.as_slice())
            .unwrap_or(&[]);
        let counts = p
            .attrs
            .get("faceVertexCounts")
            .map(|a| a.ints.as_slice())
            .unwrap_or(&[]);
        let inds = p
            .attrs
            .get("faceVertexIndices")
            .map(|a| a.ints.as_slice())
            .unwrap_or(&[]);

        let bad_counts = counts.is_empty() || counts.iter().any(|&c| c != 3);
        let pts_finite = !pts.is_empty()
            && pts
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite());
        let inds_in_bounds = !inds.is_empty()
            && counts.len().checked_mul(3) == Some(inds.len())
            && inds.iter().all(|&ix| (ix as usize) < pts.len());
        if bad_counts || !pts_finite || !inds_in_bounds {
            push_err(
                &mut diags,
                "USD_BAD_TOPOLOGY",
                format!("{}: invalid points/counts/indices", p.name),
            );
            continue;
        }

        // Verify extent matches points AABB in cm
        match p.attrs.get("extent").map(|a| a.vec3s.as_slice()) {
            Some([emin, emax]) => {
                let (mn, mx) = aabb_f32(pts);
                for k in 0..3 {
                    if !emin[k].is_finite()
                        || !emax[k].is_finite()
                        || (emin[k] - mn[k]).abs() > 1e-2
                        || (emax[k] - mx[k]).abs() > 1e-2
                    {
                        push_err(
                            &mut diags,
                            "USD_EXTENT_MISMATCH",
                            format!("{}: extent does not match points AABB", p.name),
                        );
                        break;
                    }
                }
            }
            _ => push_err(
                &mut diags,
                "USD_EXTENT_MISSING",
                format!("{}: missing extent bounds", p.name),
            ),
        }

        if is_collider {
            colliders += 1;
            if p.lod_variant.is_some() {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_IN_LOD",
                    format!("{}: collider must live outside variantSet \"LOD\"", p.name),
                );
            }
            if !has_coll_api || !has_mesh_coll_api {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_API",
                    format!(
                        "{}: collider requires PhysicsCollisionAPI and PhysicsMeshCollisionAPI",
                        p.name
                    ),
                );
            }
            if !has_purpose_guide {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_PURPOSE",
                    format!("{}: missing purpose = \"guide\"", p.name),
                );
            }
            if p.attrs
                .get("physics:collisionEnabled")
                .and_then(|a| a.value_bool)
                != Some(true)
            {
                push_err(
                    &mut diags,
                    "USD_COLLISION_DISABLED",
                    format!(
                        "{}: PhysicsCollisionAPI requires physics:collisionEnabled = true|1",
                        p.name
                    ),
                );
            }
            let approx = p
                .attrs
                .get("physics:approximation")
                .and_then(|a| a.value_str.as_deref());
            if !matches!(approx, Some("none" | "convexHull" | "boundingCube")) {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_APPROX",
                    format!("{}: collider physics:approximation must be \"none\", \"convexHull\", or \"boundingCube\"", p.name),
                );
            }
            check_collider(&p.name, pts, inds, 0.01, opts, &mut diags);
            continue;
        }

        // Unreal uses PhysicsCollisionAPI on the render mesh to collect guide collision.
        render_mesh_count += 1;
        if has_coll_api
            && p.attrs
                .get("physics:collisionEnabled")
                .and_then(|a| a.value_bool)
                != Some(true)
        {
            push_err(
                &mut diags,
                "USD_COLLISION_DISABLED",
                format!(
                    "{}: PhysicsCollisionAPI requires physics:collisionEnabled = true|1",
                    p.name
                ),
            );
        }
        if has_mesh_coll_api {
            push_err(
                &mut diags,
                "USD_COLLIDER_API",
                format!(
                    "{}: PhysicsMeshCollisionAPI belongs on the guide mesh",
                    p.name
                ),
            );
        }

        let is_primary_lod = match p.lod_variant.as_deref() {
            Some("LOD0") => {
                lod0_tris = Some(lod0_tris.unwrap_or(0) + counts.len());
                true
            }
            Some(_) => false,
            None => {
                single_tris += counts.len();
                true
            }
        };
        if is_primary_lod {
            for pt in pts {
                for k in 0..3 {
                    render_min_cm[k] = render_min_cm[k].min(pt[k]);
                    render_max_cm[k] = render_max_cm[k].max(pt[k]);
                }
            }
        }

        let pts_m: Vec<[f32; 3]> = pts
            .iter()
            .map(|v| [v[0] * 0.01, v[1] * 0.01, v[2] * 0.01])
            .collect();
        check_render_mesh_topology_m(&disp_name, &[(&pts_m, inds)], &mut diags);

        let normals = if let Some(attr) = p.attrs.get("normals") {
            let expected = match attr.interpolation.as_deref().unwrap_or("vertex") {
                "faceVarying" => inds.len(),
                "vertex" => pts.len(),
                _ => 0,
            };
            if attr.vec3s.len() != expected || expected == 0 {
                push_err(
                    &mut diags,
                    "USD_ATTR_LEN_MISMATCH",
                    format!("{disp_name}: invalid normals"),
                );
            }
            attr.vec3s.as_slice()
        } else {
            push_err(
                &mut diags,
                "USD_NORMAL_MISSING",
                format!("{disp_name}: missing normals"),
            );
            &[]
        };
        if !p.attrs.contains_key("primvars:st") {
            push_err(
                &mut diags,
                "USD_UV0_MISSING",
                format!("{disp_name}: missing primvars:st"),
            );
        }
        let uv0 = usd_uv_corners(p, "primvars:st", pts.len(), inds, &mut diags);
        check_render_prim_geometry_m(
            &disp_name,
            &pts_m,
            inds,
            normals,
            uv0.as_deref().map(|uv| (uv, None)),
            opts,
            &mut diags,
        );

        if let Some(uv1) = usd_uv_corners(p, "primvars:st1", pts.len(), inds, &mut diags) {
            let corners: Vec<u32> = (0..inds.len() as u32).collect();
            check_uv1_layout(&disp_name, &uv1, &corners, opts, &mut diags);
        } else if !p.attrs.contains_key("primvars:st1")
            && matches!(
                opts.profile,
                Some(ExportProfile::Classic | ExportProfile::Mobile)
            )
        {
            push_err(
                &mut diags,
                "UV1_MISSING",
                format!("{disp_name}: Classic/Mobile requires primvars:st1"),
            );
        }

        // Validate GeomSubsets & material bindings
        let mat_subsets: Vec<&UsdPrim> = p
            .children
            .iter()
            .filter(|c| {
                c.prim_type == "GeomSubset"
                    && c.attrs
                        .get("familyName")
                        .and_then(|a| a.value_str.as_deref())
                        == Some("materialBind")
            })
            .collect();
        if !mat_subsets.is_empty() {
            let ftype = p
                .attrs
                .get("subsetFamily:materialBind:familyType")
                .and_then(|a| a.value_str.as_deref());
            if !matches!(ftype, Some("partition" | "nonOverlapping")) {
                push_err(
                    &mut diags,
                    "USD_SUBSET_FAMILY_TYPE",
                    format!("{}: GeomSubsets require subsetFamily:materialBind:familyType = \"partition\" or \"nonOverlapping\"", p.name),
                );
            }
            let mut seen_faces = BTreeSet::new();
            for sub in &mat_subsets {
                if sub
                    .attrs
                    .get("elementType")
                    .and_then(|a| a.value_str.as_deref())
                    != Some("face")
                {
                    push_err(
                        &mut diags,
                        "USD_BAD_SUBSET",
                        format!(
                            "{}: GeomSubset {} elementType must be \"face\"",
                            p.name, sub.name
                        ),
                    );
                }
                if let Some(sub_inds) = sub.attrs.get("indices") {
                    for &fi in &sub_inds.ints {
                        if (fi as usize) >= counts.len() {
                            push_err(
                                &mut diags,
                                "USD_BAD_SUBSET",
                                format!(
                                    "{}: GeomSubset {} face index {fi} out of bounds",
                                    p.name, sub.name
                                ),
                            );
                            break;
                        }
                        if !seen_faces.insert(fi) {
                            push_err(
                                &mut diags,
                                "USD_BAD_SUBSET",
                                format!("{}: GeomSubset {} overlaps face {fi}", p.name, sub.name),
                            );
                            break;
                        }
                    }
                }
            }
            if ftype == Some("partition") && seen_faces.len() != counts.len() {
                push_err(
                    &mut diags,
                    "USD_BAD_SUBSET",
                    format!(
                        "{}: materialBind partition covers {} of {} faces",
                        p.name,
                        seen_faces.len(),
                        counts.len()
                    ),
                );
            }
        }
        let owners = if mat_subsets.is_empty() {
            vec![*p]
        } else {
            mat_subsets
        };
        for owner in owners {
            let target = owner.rels.get("material:binding");
            match target.and_then(|path| mat_translucent.get(path)) {
                Some(true) if opts.profile == Some(ExportProfile::Nanite) => {
                    push_err(
                        &mut diags,
                        "NANITE_TRANSLUCENT",
                        format!("{}: Nanite rejects translucent material {target:?}", p.name),
                    );
                }
                Some(_) => {}
                None if owner.prim_type == "GeomSubset"
                    || target.is_some()
                    || !mat_translucent.is_empty() =>
                {
                    push_err(
                        &mut diags,
                        "USD_BAD_MATERIAL_BINDING",
                        format!(
                            "{}: missing or unresolved material:binding {target:?}",
                            owner.path
                        ),
                    );
                }
                None => {}
            }
        }
    }

    if meshes == 0 {
        push_err(&mut diags, "USD_NO_MESHES", "no def Mesh prims found");
    } else if render_mesh_count == 0 {
        push_err(
            &mut diags,
            "USD_NO_RENDER_MESH",
            "USDA contains colliders only and no render mesh",
        );
    }

    let render_tris = lod0_tris.unwrap_or(single_tris);
    if render_min_cm[0].is_finite() {
        let size_cm = [
            render_max_cm[0] - render_min_cm[0],
            render_max_cm[1] - render_min_cm[1],
            render_max_cm[2] - render_min_cm[2],
        ];
        // USD Z-up horizontal ground plane is (X, Y)
        check_extent_and_grid_cm(
            stage.meta.default_prim.as_deref().unwrap_or("render"),
            size_cm,
            [render_min_cm[0], render_min_cm[1]],
            [size_cm[0], size_cm[1]],
            opts,
            &mut diags,
        );
    }
    check_studio_budgets(
        mat_translucent.len(),
        colliders,
        render_tris,
        opts,
        &mut diags,
    );

    let ok = !diags.iter().any(|d| d.level == DiagLevel::Error);
    VerifyReport {
        ok,
        format: "usda".into(),
        meshes,
        render_tris,
        colliders,
        diagnostics: diags,
    }
}

// ============================================================================
// Lightmap UV1 Layout & Sutherland-Hodgman Overlap Checker
// ============================================================================

fn check_uv1_layout(
    mname: &str,
    uvs: &[[f32; 2]],
    inds: &[u32],
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    let mut oob = false;
    let mut degen = 0usize;
    let mut subtexel = 0usize;
    let mut tris: Vec<([f64; 4], [[f64; 2]; 3])> = Vec::with_capacity(inds.len() / 3);
    for tri in inds.chunks_exact(3) {
        let a = uvs[tri[0] as usize];
        let b = uvs[tri[1] as usize];
        let c = uvs[tri[2] as usize];
        let mut tri_finite = true;
        for p in [a, b, c] {
            if !p[0].is_finite() || !p[1].is_finite() {
                oob = true;
                tri_finite = false;
            } else if p[0] < -1e-4 || p[0] > 1.0001 || p[1] < -1e-4 || p[1] > 1.0001 {
                oob = true;
            }
        }
        if !tri_finite {
            continue;
        }
        let t2 = [
            [a[0] as f64, a[1] as f64],
            [b[0] as f64, b[1] as f64],
            [c[0] as f64, c[1] as f64],
        ];
        let area = 0.5 * uv_orient2d(t2[0], t2[1], t2[2]).abs();
        if area <= 1e-11 {
            degen += 1;
            continue;
        }
        if area < 1e-7 {
            subtexel += 1;
        }
        let minx = t2[0][0].min(t2[1][0]).min(t2[2][0]);
        let maxx = t2[0][0].max(t2[1][0]).max(t2[2][0]);
        let miny = t2[0][1].min(t2[1][1]).min(t2[2][1]);
        let maxy = t2[0][1].max(t2[1][1]).max(t2[2][1]);
        tris.push(([minx, miny, maxx, maxy], t2));
    }
    if oob {
        push_err(
            diags,
            "UV1_OUT_OF_BOUNDS",
            format!("{mname}: UV1 leaves [0,1] lightmap bounds"),
        );
    }
    if degen > 0 {
        push_err(
            diags,
            "UV1_DEGENERATE",
            format!("{mname}: {degen} degenerate/zero-area UV1 triangles"),
        );
    }
    if subtexel > 0 {
        push_policy(
            diags,
            opts.strict,
            "UV1_SUBTEXEL",
            format!("{mname}: {subtexel} UV1 triangles have near-zero area"),
        );
    }
    // Test each pair in the first grid cell shared by both bounding boxes.
    // This avoids storing every pair visited by the broadphase.
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); 256];
    let mut first_cells = Vec::with_capacity(tris.len());
    for (ti, (bb, _)) in tris.iter().enumerate() {
        let x0 = ((bb[0] * 16.0).floor() as isize).clamp(0, 15) as usize;
        let x1 = ((bb[2] * 16.0).floor() as isize).clamp(0, 15) as usize;
        let y0 = ((bb[1] * 16.0).floor() as isize).clamp(0, 15) as usize;
        let y1 = ((bb[3] * 16.0).floor() as isize).clamp(0, 15) as usize;
        first_cells.push((x0, y0));
        for gy in y0..=y1 {
            for gx in x0..=x1 {
                cells[gy * 16 + gx].push(ti);
            }
        }
    }
    let mut overlaps = 0usize;
    for (cell_index, cell) in cells.iter().enumerate() {
        for (ii, &i) in cell.iter().enumerate() {
            let (ix, iy) = first_cells[i];
            for &j in &cell[ii + 1..] {
                let (jx, jy) = first_cells[j];
                if iy.max(jy) * 16 + ix.max(jx) != cell_index {
                    continue;
                }
                let (ba, ta) = &tris[i];
                let (bb, tb) = &tris[j];
                if ba[2] < bb[0] || bb[2] < ba[0] || ba[3] < bb[1] || bb[3] < ba[1] {
                    continue;
                }
                if uv_tri2d_strict_overlap(*ta, *tb, 1e-8) {
                    overlaps += 1;
                    if overlaps >= 8 {
                        break;
                    }
                }
            }
            if overlaps >= 8 {
                break;
            }
        }
        if overlaps >= 8 {
            break;
        }
    }
    if overlaps > 0 {
        push_err(
            diags,
            "UV1_OVERLAP",
            format!("{mname}: detected {overlaps}+ overlapping UV1 triangles"),
        );
    }
}
