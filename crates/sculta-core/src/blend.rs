//! Polygonal mesh transport for the host Blender process.

use crate::export_opts::{prepare_mesh, ExportSettings};
use crate::instancing::{SceneExportNode, Trs};
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::units::Unit;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Serialize)]
struct Mesh<'a> {
    vertices: Vec<[f64; 3]>,
    faces: Vec<Face<'a>>,
    materials: &'a [Material],
    smooth_angle: Option<f64>,
    weighted_normals: bool,
}

#[derive(Serialize)]
struct Face<'a> {
    vertices: &'a [usize],
    material: u16,
    uv: &'a [[f32; 2]],
    colors: &'a [[f32; 4]],
}

impl<'a> From<&'a PolyMesh> for Mesh<'a> {
    fn from(mesh: &'a PolyMesh) -> Self {
        Self {
            vertices: mesh.verts.iter().map(|p| [p.x, p.y, p.z]).collect(),
            faces: mesh
                .faces
                .iter()
                .map(|face| Face {
                    vertices: &face.verts,
                    material: face.mat_id,
                    uv: &face.uvs,
                    colors: &face.colors,
                })
                .collect(),
            materials: &mesh.materials,
            smooth_angle: mesh.smooth_angle_deg.filter(|angle| *angle > 0.0),
            weighted_normals: mesh.weighted_normals,
        }
    }
}

#[derive(Serialize)]
struct Object<'a> {
    name: &'a str,
    group: Option<&'a str>,
    mesh: usize,
    translation: [f64; 3],
    rotation: [f64; 4],
    scale: [f64; 3],
}

#[derive(Serialize)]
struct BlendSource<'a> {
    meters_per_unit: f64,
    meshes: Vec<Mesh<'a>>,
    objects: Vec<Object<'a>>,
}

struct BlendNode<'a> {
    name: &'a str,
    group: Option<&'a str>,
    mesh: &'a PolyMesh,
    trs: Trs,
}

pub(crate) fn scene_source_bytes<'a>(
    nodes: &[SceneExportNode<'a>],
    unit: Unit,
) -> Result<Vec<u8>, String> {
    source_bytes(
        nodes.iter().map(|node| BlendNode {
            name: node.name,
            group: node.group,
            mesh: node.mesh,
            trs: node.trs,
        }),
        unit,
    )
}

pub(crate) fn part_source_bytes(
    mesh: &PolyMesh,
    name: &str,
    unit: Unit,
    settings: &ExportSettings,
) -> Result<Vec<u8>, String> {
    let prepared = prepare_mesh(mesh, settings);
    let (mesh, pivot) = prepared
        .as_ref()
        .map_or((mesh, Vec3::ZERO), |(mesh, pivot)| (mesh, *pivot));
    source_bytes(
        [BlendNode {
            name,
            group: None,
            mesh,
            trs: Trs::from_translation(pivot),
        }],
        unit,
    )
}

fn source_bytes<'a>(
    nodes: impl IntoIterator<Item = BlendNode<'a>>,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    let mut source = BlendSource {
        meters_per_unit: unit.meters_per_unit(),
        meshes: Vec::new(),
        objects: Vec::new(),
    };
    let mut mesh_indices = HashMap::new();
    for node in nodes {
        if node.mesh.faces.is_empty() {
            continue;
        }
        let mesh = *mesh_indices
            .entry(std::ptr::from_ref(node.mesh))
            .or_insert_with(|| {
                let index = source.meshes.len();
                source.meshes.push(node.mesh.into());
                index
            });
        source.objects.push(Object {
            name: node.name,
            group: node.group,
            mesh,
            translation: node.trs.translation,
            rotation: node.trs.rotation,
            scale: node.trs.scale,
        });
    }
    if source.objects.is_empty() {
        return Err("scene had no non-empty meshes to export to Blender".into());
    }
    serde_json::to_vec(&source).map_err(|e| e.to_string())
}
