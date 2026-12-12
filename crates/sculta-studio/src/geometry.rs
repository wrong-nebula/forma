//! Script evaluation on the worker thread and conversion of Sculta meshes into viewport vertices.

use crate::view::Vertex;
use sculta_core::{PolyMesh, Scene};
use sculta_lang::{eval_script, Dialect};

/// Dihedral angle above which an edge is drawn as an outline.
const FEATURE_EDGE_DEG: f64 = 28.0;
const SMOOTH_ANGLE_DEG: f64 = 35.0;
const EDGE_COLOR: [f32; 3] = [0.03, 0.035, 0.045];
const DEFAULT_COLOR: [f32; 3] = [0.78, 0.80, 0.84];

pub struct EvalRequest {
    pub id: u64,
    pub src: String,
    pub strict: bool,
    pub smooth: bool,
}

pub struct PartGeo {
    pub name: String,
    pub tris: Vec<Vertex>,
    pub lines: Vec<Vertex>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

pub struct EvalOutput {
    pub id: u64,
    /// Sculta's compact diagnostics (`WT`, `NM`, `vol`, `bbox`, ...).
    pub report: String,
    pub error: Option<String>,
    pub parts: Vec<PartGeo>,
    /// Name of the part Sculta would export by default.
    pub last: String,
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

fn srgb_to_linear(c: f32) -> f32 {
    c.clamp(0.0, 1.0).powf(2.2)
}

fn part_geometry(name: &str, mesh: &PolyMesh, smooth: bool) -> PartGeo {
    let mut mesh = mesh.clone();
    if smooth && mesh.smooth_angle_deg.is_none() {
        mesh.smooth_angle_deg = Some(SMOOTH_ANGLE_DEG);
        mesh.weighted_normals = true;
    }
    let p3 = |i: usize| {
        let v = mesh.verts[i];
        [v.x as f32, v.y as f32, v.z as f32]
    };

    let normals = mesh.compute_corner_normals();
    let mut tris = Vec::with_capacity(mesh.faces.len() * 6);
    for (fi, face) in mesh.faces.iter().enumerate() {
        let base = mesh.materials.get(face.mat_id as usize).map_or(DEFAULT_COLOR, |m| [m.color[0], m.color[1], m.color[2]]);
        let color = base.map(srgb_to_linear);
        for tri in mesh.triangulate_face_corners(fi) {
            for ci in tri {
                let n = normals[fi][ci];
                tris.push(Vertex { pos: p3(face.verts[ci]), normal: [n.x as f32, n.y as f32, n.z as f32], color });
            }
        }
    }

    let mut lines = Vec::new();
    let threshold = FEATURE_EDGE_DEG.to_radians();
    for (&(u, v), faces) in &mesh.build_adjacency().edge_faces {
        if faces.len() != 2 || mesh.dihedral_angle(faces[0], faces[1]) >= threshold {
            lines.push(Vertex::outline(p3(u), EDGE_COLOR));
            lines.push(Vertex::outline(p3(v), EDGE_COLOR));
        }
    }

    let bb = mesh.aabb();
    PartGeo {
        name: name.to_string(),
        tris,
        lines,
        min: [bb.min.x as f32, bb.min.y as f32, bb.min.z as f32],
        max: [bb.max.x as f32, bb.max.y as f32, bb.max.z as f32],
    }
}

pub fn evaluate(req: &EvalRequest) -> EvalOutput {
    let mut out = EvalOutput { id: req.id, report: String::new(), error: None, parts: Vec::new(), last: String::new(), bounds: None };
    let run = std::panic::catch_unwind(|| {
        let mut scene = Scene::new();
        scene.strict_manifold = req.strict;
        let obs = eval_script(&mut scene, Dialect::Pipe, &req.src)?;
        let parts: Vec<PartGeo> = scene
            .part_names()
            .iter()
            .filter_map(|n| scene.get_part(n).ok().map(|m| part_geometry(n, m, req.smooth)))
            .collect();
        Ok::<_, String>((obs.text, parts, scene.last_part_name().unwrap_or_default().to_string()))
    });
    match run {
        Ok(Ok((report, parts, last))) => {
            for p in parts.iter().filter(|p| p.min[0] <= p.max[0]) {
                out.bounds = Some(match out.bounds {
                    None => (p.min, p.max),
                    Some((lo, hi)) => (
                        [lo[0].min(p.min[0]), lo[1].min(p.min[1]), lo[2].min(p.min[2])],
                        [hi[0].max(p.max[0]), hi[1].max(p.max[1]), hi[2].max(p.max[2])],
                    ),
                });
            }
            out.report = report;
            out.parts = parts;
            out.last = last;
        }
        Ok(Err(e)) => out.error = Some(e),
        Err(_) => out.error = Some("the modelling kernel panicked on this script".into()),
    }
    out
}

/// Ground grid on z = 0 sized to the scene, plus X (red), Y (green) and Z (blue) axes.
pub fn grid(min: [f32; 3], max: [f32; 3]) -> Vec<Vertex> {
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]).max(1e-3);
    let step = 10f32.powf((extent / 4.0).log10().floor());
    let lo = [((min[0] - extent * 0.5) / step).floor() as i32, ((min[1] - extent * 0.5) / step).floor() as i32];
    let hi = [((max[0] + extent * 0.5) / step).ceil() as i32, ((max[1] + extent * 0.5) / step).ceil() as i32];
    let (x0, x1, y0, y1) = (lo[0] as f32 * step, hi[0] as f32 * step, lo[1] as f32 * step, hi[1] as f32 * step);
    let minor = [0.13, 0.14, 0.16];
    let major = [0.21, 0.22, 0.25];
    let mut v = Vec::new();
    for i in lo[0]..=hi[0] {
        if i != 0 {
            let c = if i % 10 == 0 { major } else { minor };
            v.push(Vertex::unlit([i as f32 * step, y0, 0.0], c));
            v.push(Vertex::unlit([i as f32 * step, y1, 0.0], c));
        }
    }
    for j in lo[1]..=hi[1] {
        if j != 0 {
            let c = if j % 10 == 0 { major } else { minor };
            v.push(Vertex::unlit([x0, j as f32 * step, 0.0], c));
            v.push(Vertex::unlit([x1, j as f32 * step, 0.0], c));
        }
    }
    let reach = extent * 0.75;
    for (dir, color) in [([1.0, 0.0, 0.0], [0.70, 0.22, 0.22]), ([0.0, 1.0, 0.0], [0.25, 0.60, 0.25]), ([0.0, 0.0, 1.0], [0.28, 0.40, 0.85])] {
        let span = if dir[0] != 0.0 { (x0, x1) } else if dir[1] != 0.0 { (y0, y1) } else { (0.0, reach) };
        v.push(Vertex::unlit([dir[0] * span.0, dir[1] * span.0, dir[2] * span.0], color));
        v.push(Vertex::unlit([dir[0] * span.1, dir[1] * span.1, dir[2] * span.1], color));
    }
    v
}
