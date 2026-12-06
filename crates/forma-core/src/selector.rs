//! Persistent semantic & geometric selectors for faces and edges.
//!
//! Solves the Topological Naming Problem for LLM modeling: agents address geometry by
//! semantic tags, creation lineage, surface normals, dihedral angles, or spatial predicates
//! instead of ephemeral integer indices.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FaceSelector {
    All,
    Top,
    Bottom,
    Front,
    Back,
    Left,
    Right,
    Sides,
    Normal { dir: Vec3, tol_deg: f64 },
    Tag(String),
    Op(u32),
    MaxZ,
    MinZ,
    MaxX,
    MinX,
    MaxY,
    MinY,
    CoordGt { axis: char, val: f64 },
    CoordLt { axis: char, val: f64 },
    And(Box<FaceSelector>, Box<FaceSelector>),
    Or(Box<FaceSelector>, Box<FaceSelector>),
    Not(Box<FaceSelector>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EdgeSelector {
    All,
    Vertical,
    Horizontal,
    TopRim,
    BottomRim,
    OuterRim,
    Sharp { min_deg: f64 },
    Boundary,
    OnFaces(FaceSelector),
    Between(FaceSelector, FaceSelector),
    And(Box<EdgeSelector>, Box<EdgeSelector>),
    Or(Box<EdgeSelector>, Box<EdgeSelector>),
    Not(Box<EdgeSelector>),
}

impl FaceSelector {
    pub fn parse_simple(s: &str) -> Result<Self, String> {
        let s = s.trim();
        match s.to_lowercase().as_str() {
            "all" | "*" => Ok(Self::All),
            "top" | "+z" => Ok(Self::Top),
            "bottom" | "bot" | "-z" => Ok(Self::Bottom),
            "front" | "-y" => Ok(Self::Front),
            "back" | "+y" => Ok(Self::Back),
            "left" | "-x" => Ok(Self::Left),
            "right" | "+x" => Ok(Self::Right),
            "sides" | "side" => Ok(Self::Sides),
            "max_z" => Ok(Self::MaxZ),
            "min_z" => Ok(Self::MinZ),
            "max_x" => Ok(Self::MaxX),
            "min_x" => Ok(Self::MinX),
            "max_y" => Ok(Self::MaxY),
            "min_y" => Ok(Self::MinY),
            _ => {
                if let Some(t) = s.strip_prefix("tag:") {
                    Ok(Self::Tag(t.to_string()))
                } else if let Some(rest) = s.strip_prefix("z>") {
                    rest.trim().parse::<f64>().map(|val| Self::CoordGt { axis: 'z', val }).map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("z<") {
                    rest.trim().parse::<f64>().map(|val| Self::CoordLt { axis: 'z', val }).map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("x>") {
                    rest.trim().parse::<f64>().map(|val| Self::CoordGt { axis: 'x', val }).map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("x<") {
                    rest.trim().parse::<f64>().map(|val| Self::CoordLt { axis: 'x', val }).map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("y>") {
                    rest.trim().parse::<f64>().map(|val| Self::CoordGt { axis: 'y', val }).map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("y<") {
                    rest.trim().parse::<f64>().map(|val| Self::CoordLt { axis: 'y', val }).map_err(|e| e.to_string())
                } else {
                    // Fallback: treat bare identifier as a semantic tag
                    Ok(Self::Tag(s.to_string()))
                }
            }
        }
    }

    fn tol_for_size(span: Vec3) -> Vec3 {
        let diag = span.len().max(1e-9);
        Vec3::new(
            (1e-3 * span.x).max(1e-6 * diag),
            (1e-3 * span.y).max(1e-6 * diag),
            (1e-3 * span.z).max(1e-6 * diag),
        )
    }

    pub fn select(&self, mesh: &PolyMesh) -> Vec<usize> {
        let bb = mesh.aabb();
        let tol = Self::tol_for_size(bb.size());
        (0..mesh.faces.len())
            .filter(|&fi| self.matches(mesh, fi, bb.min, bb.max, tol))
            .collect()
    }

    fn matches(&self, mesh: &PolyMesh, fi: usize, bmin: Vec3, bmax: Vec3, tol: Vec3) -> bool {
        match self {
            Self::All => true,
            Self::Top => mesh.face_normal(fi).z > 0.7,
            Self::Bottom => mesh.face_normal(fi).z < -0.7,
            Self::Front => mesh.face_normal(fi).y < -0.7,
            Self::Back => mesh.face_normal(fi).y > 0.7,
            Self::Left => mesh.face_normal(fi).x < -0.7,
            Self::Right => mesh.face_normal(fi).x > 0.7,
            Self::Sides => mesh.face_normal(fi).z.abs() < 0.3,
            Self::Normal { dir, tol_deg } => {
                let n = mesh.face_normal(fi);
                let d = dir.normalized();
                n.dot(d) >= tol_deg.to_radians().cos()
            }
            Self::Tag(t) => mesh.faces[fi].has_tag(t),
            Self::Op(id) => mesh.faces[fi].op_id == *id,
            Self::MaxZ => (mesh.face_centroid(fi).z - bmax.z).abs() < tol.z,
            Self::MinZ => (mesh.face_centroid(fi).z - bmin.z).abs() < tol.z,
            Self::MaxX => (mesh.face_centroid(fi).x - bmax.x).abs() < tol.x,
            Self::MinX => (mesh.face_centroid(fi).x - bmin.x).abs() < tol.x,
            Self::MaxY => (mesh.face_centroid(fi).y - bmax.y).abs() < tol.y,
            Self::MinY => (mesh.face_centroid(fi).y - bmin.y).abs() < tol.y,
            Self::CoordGt { axis, val } => {
                let c = mesh.face_centroid(fi);
                match axis.to_ascii_lowercase() {
                    'x' => c.x > *val,
                    'y' => c.y > *val,
                    _ => c.z > *val,
                }
            }
            Self::CoordLt { axis, val } => {
                let c = mesh.face_centroid(fi);
                match axis.to_ascii_lowercase() {
                    'x' => c.x < *val,
                    'y' => c.y < *val,
                    _ => c.z < *val,
                }
            }
            Self::And(a, b) => a.matches(mesh, fi, bmin, bmax, tol) && b.matches(mesh, fi, bmin, bmax, tol),
            Self::Or(a, b) => a.matches(mesh, fi, bmin, bmax, tol) || b.matches(mesh, fi, bmin, bmax, tol),
            Self::Not(a) => !a.matches(mesh, fi, bmin, bmax, tol),
        }
    }
}

impl EdgeSelector {
    pub fn parse_simple(s: &str) -> Result<Self, String> {
        let s = s.trim();
        match s.to_lowercase().as_str() {
            "all" | "*" => Ok(Self::All),
            "vertical" | "vert" => Ok(Self::Vertical),
            "horizontal" | "horiz" => Ok(Self::Horizontal),
            "top_rim" | "top" | "top_edges" => Ok(Self::TopRim),
            "bottom_rim" | "bottom" | "bot_rim" => Ok(Self::BottomRim),
            "outer_rim" | "rim" | "rims" | "top_and_bottom" => Ok(Self::OuterRim),
            "sharp" => Ok(Self::Sharp { min_deg: 35.0 }),
            "boundary" => Ok(Self::Boundary),
            _ => {
                if let Some(rest) = s.strip_prefix("sharp:") {
                    rest.parse::<f64>().map(|min_deg| Self::Sharp { min_deg }).map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("dihedral>") {
                    rest.parse::<f64>().map(|min_deg| Self::Sharp { min_deg }).map_err(|e| e.to_string())
                } else {
                    Err(format!("unknown edge selector '{s}' (valid: all, vertical, horizontal, top_rim, bottom_rim, outer_rim, sharp, sharp:<deg>, boundary)"))
                }
            }
        }
    }

    pub fn select(&self, mesh: &PolyMesh) -> Vec<(usize, usize)> {
        let adj = mesh.build_adjacency();
        let bb = mesh.aabb();
        let span = bb.size();
        let diag = span.len().max(1e-9);
        let eps = (1e-3 * span.z).max(1e-6 * diag);
        let face_tol = FaceSelector::tol_for_size(span);
        let mut out: Vec<(usize, usize)> = adj
            .edge_faces
            .keys()
            .copied()
            .filter(|&(u, v)| {
                let faces = &adj.edge_faces[&(u, v)];
                self.matches(mesh, u, v, faces, bb.min, bb.max, eps, face_tol)
            })
            .collect();
        out.sort_unstable();
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal edge-selector predicate receiving precomputed mesh bounds"
    )]
    fn matches(
        &self,
        mesh: &PolyMesh,
        u: usize,
        v: usize,
        faces: &[usize],
        bmin: Vec3,
        bmax: Vec3,
        eps: f64,
        face_tol: Vec3,
    ) -> bool {
        let pu = mesh.verts[u];
        let pv = mesh.verts[v];
        let d = pv - pu;
        let len = d.len();
        if len < 1e-12 {
            return false;
        }
        match self {
            Self::All => true,
            Self::Vertical => {
                if d.z.abs() <= 0.7 * len {
                    false
                } else if faces.len() == 2 {
                    mesh.dihedral_angle(faces[0], faces[1]).to_degrees() >= 20.0
                } else {
                    true
                }
            }
            Self::Horizontal => d.z.abs() < 0.2 * len,
            Self::TopRim => {
                (pu.z - bmax.z).abs() < eps
                    && (pv.z - bmax.z).abs() < eps
                    && (faces.len() != 2
                        || mesh.dihedral_angle(faces[0], faces[1]).to_degrees() >= 2.0)
            }
            Self::BottomRim => {
                (pu.z - bmin.z).abs() < eps
                    && (pv.z - bmin.z).abs() < eps
                    && (faces.len() != 2
                        || mesh.dihedral_angle(faces[0], faces[1]).to_degrees() >= 2.0)
            }
            Self::OuterRim => {
                (((pu.z - bmax.z).abs() < eps && (pv.z - bmax.z).abs() < eps)
                    || ((pu.z - bmin.z).abs() < eps && (pv.z - bmin.z).abs() < eps))
                    && (faces.len() != 2
                        || mesh.dihedral_angle(faces[0], faces[1]).to_degrees() >= 2.0)
            }
            Self::Sharp { min_deg } => {
                if faces.len() == 2 {
                    mesh.dihedral_angle(faces[0], faces[1]).to_degrees() >= *min_deg
                } else {
                    false
                }
            }
            Self::Boundary => faces.len() == 1,
            Self::OnFaces(fs) => {
                faces.iter().any(|&fi| fs.matches(mesh, fi, bmin, bmax, face_tol))
            }
            Self::Between(a, b) => {
                faces.iter().any(|&fi| a.matches(mesh, fi, bmin, bmax, face_tol))
                    && faces.iter().any(|&fi| b.matches(mesh, fi, bmin, bmax, face_tol))
            }
            Self::And(a, b) => {
                a.matches(mesh, u, v, faces, bmin, bmax, eps, face_tol)
                    && b.matches(mesh, u, v, faces, bmin, bmax, eps, face_tol)
            }
            Self::Or(a, b) => {
                a.matches(mesh, u, v, faces, bmin, bmax, eps, face_tol)
                    || b.matches(mesh, u, v, faces, bmin, bmax, eps, face_tol)
            }
            Self::Not(a) => !a.matches(mesh, u, v, faces, bmin, bmax, eps, face_tol),
        }
    }
}
