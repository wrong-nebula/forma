//! Spatial constraint & geometric inspection queries for LLM agents:
//! - `clearance(a, b)`: exact 3D minimum surface distance + collision/overlap detection
//! - `section_z(mesh, z)`: exact 2D horizontal cross-section area, perimeter, loop count, and bounds
//! - `align_mesh` & `place_on_mesh`: relational placement eliminating manual offset arithmetic.

use crate::bvh4::Bvh4;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Localized geometry diagnostics emitted when two meshes volumetrically interpenetrate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntersectionDetail {
    /// Number of overlapping triangle pairs where one triangle strictly pierces the other.
    pub colliding_tri_pairs: usize,
    /// Number of distinct triangles in mesh A participating in the intersection.
    pub colliding_tris_a: usize,
    /// Number of distinct triangles in mesh B participating in the intersection.
    pub colliding_tris_b: usize,
    /// Estimated maximum volumetric penetration depth in model units.
    pub penetration_depth: f64,
    /// Mean position of detected piercing/contained contact points.
    pub contact_centroid: [f64; 3],
    /// Tight AABB minimum enclosing detected contact points.
    pub contact_bbox_min: [f64; 3],
    /// Tight AABB maximum enclosing detected contact points.
    pub contact_bbox_max: [f64; 3],
    /// Bounded sample (up to 16) of piercing `(tri_idx_a, tri_idx_b)` triangle pairs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_pairs: Vec<[usize; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub min_distance: f64,
    pub intersecting: bool,
    #[serde(default)]
    pub flush_contact: bool,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<IntersectionDetail>,
}

impl ClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        if self.intersecting {
            if let Some(ref d) = self.detail {
                format!(
                    "clearance({a_name}, {b_name}): INTERSECTING (min_dist=0.0000, depth={:.4}, pairs={}, centroid=[{:.3},{:.3},{:.3}], aabb_gap=[{:.3},{:.3},{:.3}])",
                    d.penetration_depth,
                    d.colliding_tri_pairs,
                    d.contact_centroid[0],
                    d.contact_centroid[1],
                    d.contact_centroid[2],
                    self.aabb_gap[0],
                    self.aabb_gap[1],
                    self.aabb_gap[2],
                )
            } else {
                format!(
                    "clearance({a_name}, {b_name}): INTERSECTING (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                    self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
                )
            }
        } else if self.flush_contact {
            format!(
                "clearance({a_name}, {b_name}): CONTACT (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}): CLEAR min_dist={:.4} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionReport {
    pub z: f64,
    pub area: f64,
    pub perimeter: f64,
    pub loops: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
    pub size: [f64; 2],
}

impl SectionReport {
    pub fn summary(&self, name: &str) -> String {
        format!(
            "section({name}, z={:.3}): loops={} area={:.4} perim={:.4} xy=[{:.3},{:.3}]..[{:.3},{:.3}] size=[{:.3},{:.3}]",
            self.z,
            self.loops,
            self.area,
            self.perimeter,
            self.bbox_min[0], self.bbox_min[1],
            self.bbox_max[0], self.bbox_max[1],
            self.size[0], self.size[1],
        )
    }
}

struct FastTri {
    v: [Vec3; 3],
    aabb: Aabb,
}

fn mesh_tris(m: &PolyMesh) -> Vec<FastTri> {
    let mut out = Vec::with_capacity(m.faces.len() * 2);
    for fi in 0..m.faces.len() {
        for [a, b, c] in m.triangulate_face(fi) {
            let va = m.verts[a];
            let vb = m.verts[b];
            let vc = m.verts[c];
            out.push(FastTri {
                v: [va, vb, vc],
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
            });
        }
    }
    out
}

#[inline]
fn aabb_dist_sq(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
#[inline]
pub(crate) fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Closest pair of points between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
fn closest_pts_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len_sq();
    let e = d2.len_sq();
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-14 && e <= 1e-14 {
        (0.0, 0.0)
    } else if a <= 1e-14 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-14 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-14 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// A transverse segment can pierce the interior of a face with every vertex
/// and edge pair still a positive distance apart. Coplanar contact is already
/// covered by the vertex/face and edge/edge distance tests below.
fn piercing_point(edges: &[Vec3; 3], face: &[Vec3; 3]) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let heights = edges.map(|p| (p - face[0]).dot(normal));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a == b || a.min(b) > 0.0 || a.max(b) < 0.0 {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let inside = (0..3).all(|k| {
            let edge = face[(k + 1) % 3] - face[k];
            edge.cross(p - face[k]).dot(normal) >= 0.0
        });
        if inside {
            return Some(p);
        }
    }
    None
}

#[inline]
fn tri_tri_closest(t1: &[Vec3; 3], t2: &[Vec3; 3]) -> (f64, Vec3, Vec3) {
    let mut best_d2 = f64::INFINITY;
    let mut best_a = t1[0];
    let mut best_b = t2[0];

    // Vertex-to-triangle checks (6)
    for &p in t1 {
        let q = closest_pt_on_tri(p, t2[0], t2[1], t2[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    for &q in t2 {
        let p = closest_pt_on_tri(q, t1[0], t1[1], t1[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    // Edge-to-edge checks (9)
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            let (p, q) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = (p - q).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = p;
                best_b = q;
            }
        }
    }
    (best_d2, best_a, best_b)
}

fn point_inside_tris(tris: &[FastTri], p: Vec3) -> bool {
    point_inside_triangles(tris.iter().map(|t| t.v), p)
}

pub(crate) fn point_inside_triangles(tris: impl Iterator<Item = [Vec3; 3]>, p: Vec3) -> bool {
    let mut sum = 0.0;
    for [a, b, c] in tris {
        let (a, b, c) = (a - p, b - p, c - p);
        let la = a.len();
        let lb = b.len();
        let lc = c.len();
        let det = a.dot(b.cross(c));
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        sum += 2.0 * det.atan2(denom);
    }
    (sum / (4.0 * PI)).abs() > 0.5
}

/// Compact 4-wide SIMD AABB-BVH for O(log N) closest-surface, point-distance, and overlap queries.
struct SpatialBvh(Bvh4);

impl SpatialBvh {
    fn build(tris: &[FastTri]) -> Self {
        Self(Bvh4::build(
            tris.len(),
            |i| tris[i].aabb,
            |i| tris[i].aabb.min + tris[i].aabb.max,
        ))
    }

    /// Branch-and-bound closest triangle search against `ta`, updating `best` in place.
    /// Returns `true` if exact contact (`d2 == 0.0`) is found.
    fn closest_to_tri(&self, tris_b: &[FastTri], ta: &FastTri, best: &mut (f64, Vec3, Vec3)) -> bool {
        let mut best_d2 = best.0;
        self.0.traverse_closest(&ta.aabb, &mut best_d2, false, |leaf, cur_best_d2| {
            for &bi in leaf {
                let tb = &tris_b[bi as usize];
                let lb = aabb_dist_sq(&ta.aabb, &tb.aabb);
                if lb >= *cur_best_d2 {
                    continue;
                }
                if lb == 0.0 {
                    if let Some(p) =
                        piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v))
                    {
                        *best = (0.0, p, p);
                        *cur_best_d2 = 0.0;
                        return true;
                    }
                }
                let cand = tri_tri_closest(&ta.v, &tb.v);
                if cand.0 < *cur_best_d2 {
                    *best = cand;
                    *cur_best_d2 = cand.0;
                    if *cur_best_d2 == 0.0 {
                        return true;
                    }
                }
            }
            false
        })
    }

    fn query_overlap(&self, q: &Aabb, out: &mut Vec<u32>) {
        self.0.query_aabb(q, 0.0, out);
    }

    /// Returns `true` if point `p` is within `<= max_d2` squared distance of any triangle in `tris`.
    fn point_within_dist_sq(&self, tris: &[FastTri], p: Vec3, max_d2: f64) -> bool {
        let pbb = Aabb { min: p, max: p };
        let mut limit = max_d2;
        self.0.traverse_closest(&pbb, &mut limit, true, |leaf, _| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) > max_d2 {
                    continue;
                }
                let q = closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]);
                if (p - q).len_sq() <= max_d2 {
                    return true;
                }
            }
            false
        })
    }

    /// Exact Euclidean distance from point `p` to the closest triangle in `tris`.
    fn closest_point_dist(&self, tris: &[FastTri], p: Vec3) -> f64 {
        let pbb = Aabb { min: p, max: p };
        let mut best_d2 = f64::INFINITY;
        self.0.traverse_closest(&pbb, &mut best_d2, false, |leaf, cur_best_d2| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) >= *cur_best_d2 {
                    continue;
                }
                let q = closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]);
                let d2 = (p - q).len_sq();
                if d2 < *cur_best_d2 {
                    *cur_best_d2 = d2;
                    if *cur_best_d2 == 0.0 {
                        return true;
                    }
                }
            }
            false
        });
        if best_d2.is_finite() { best_d2.sqrt() } else { 0.0 }
    }
}

/// Prebuilt triangle soup + 4-wide SIMD BVH cache for fast repeated pairwise contact queries
/// (e.g. animated multi-part collision sweeps across frames without rebuilding BVHs per pair).
pub(crate) struct TriBvh {
    tris: Vec<FastTri>,
    bvh: SpatialBvh,
    aabb: Aabb,
    /// One sample vertex per connected component (for O(components) full-containment checks).
    component_samples: Vec<Vec3>,
}

impl TriBvh {
    pub(crate) fn from_indexed_tris(verts: &[Vec3], tri_indices: &[[usize; 3]]) -> Self {
        use crate::invariants::{dsu_find, dsu_union};
        let mut tris = Vec::with_capacity(tri_indices.len());
        let mut aabb = Aabb::empty();
        let mut parent: Vec<u32> = (0..verts.len() as u32).collect();
        for &[ia, ib, ic] in tri_indices {
            if ia >= verts.len() || ib >= verts.len() || ic >= verts.len() {
                continue;
            }
            let va = verts[ia];
            let vb = verts[ib];
            let vc = verts[ic];
            let tbb = Aabb {
                min: va.min(vb).min(vc),
                max: va.max(vb).max(vc),
            };
            aabb.include(tbb.min);
            aabb.include(tbb.max);
            tris.push(FastTri { v: [va, vb, vc], aabb: tbb });
            dsu_union(&mut parent, ia as u32, ib as u32);
            dsu_union(&mut parent, ib as u32, ic as u32);
        }
        let mut seen = vec![false; verts.len()];
        let mut component_samples = Vec::new();
        for &[ia, _, _] in tri_indices {
            if ia >= verts.len() {
                continue;
            }
            let r = dsu_find(&mut parent, ia as u32) as usize;
            if !std::mem::replace(&mut seen[r], true) {
                component_samples.push(verts[ia]);
            }
        }
        let bvh = SpatialBvh::build(&tris);
        Self {
            tris,
            bvh,
            aabb,
            component_samples,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }
}

fn closest_surfaces_with_bvh(
    a: &[FastTri],
    b: &[FastTri],
    bvh_b: Option<&SpatialBvh>,
    bounds_b: &Aabb,
) -> (f64, Vec3, Vec3) {
    if a.is_empty() || b.is_empty() {
        return (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    }
    if let Some(bvh) = bvh_b {
        // Order triangles of `a` by lower-bound distance to `bounds_b` so the tightest bound is found immediately.
        let mut order: Vec<(f64, u32)> = Vec::with_capacity(a.len());
        for (i, ta) in a.iter().enumerate() {
            order.push((aabb_dist_sq(&ta.aabb, bounds_b), i as u32));
        }
        order.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
        for &(lb, ai) in &order {
            if lb >= best.0 {
                break;
            }
            if bvh.closest_to_tri(b, &a[ai as usize], &mut best) {
                return best;
            }
        }
        return best;
    }
    let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    for ta in a {
        if aabb_dist_sq(&ta.aabb, bounds_b) >= best.0 {
            continue;
        }
        for tb in b {
            let lower_bound = aabb_dist_sq(&ta.aabb, &tb.aabb);
            if lower_bound >= best.0 {
                continue;
            }
            if lower_bound == 0.0 {
                if let Some(p) = piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v)) {
                    return (0.0, p, p);
                }
            }
            let candidate = tri_tri_closest(&ta.v, &tb.v);
            if candidate.0 < best.0 {
                best = candidate;
                if best.0 == 0.0 {
                    return best;
                }
            }
        }
    }
    best
}

/// With disjoint surfaces, containment is constant on each connected component.
/// Sample each used component once, including smaller islands after the first.
fn has_contained_component(mesh: &PolyMesh, other: &[FastTri], bounds: &Aabb) -> bool {
    use crate::invariants::{dsu_find, dsu_union};
    let mut parents: Vec<u32> = (0..mesh.verts.len() as u32).collect();
    for face in &mesh.faces {
        for pair in face.verts.windows(2) {
            dsu_union(&mut parents, pair[0] as u32, pair[1] as u32);
        }
    }
    let mut checked = vec![false; parents.len()];
    for face in &mesh.faces {
        let Some(&vertex) = face.verts.first() else { continue };
        let id = dsu_find(&mut parents, vertex as u32) as usize;
        if !std::mem::replace(&mut checked[id], true) {
            let p = mesh.verts[vertex];
            if bounds.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other, p) {
                return true;
            }
        }
    }
    false
}

/// Minimum surface distance with flush-contact vs. volumetric-intersection detection,
/// consistent with `classify_pair_contact` (`lint`).
pub fn clearance(a: &PolyMesh, b: &PolyMesh) -> ClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, pa, pb) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let scale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = 1e-12 * scale;
    let contact_eps2 = contact_eps * contact_eps;
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    let aabb_strictly_overlaps = ov_x > flush_eps && ov_y > flush_eps && ov_z > flush_eps;
    let contained = d2.is_finite()
        && aabb_strictly_overlaps
        && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba));
    let touching = d2 < contact_eps2;

    let (intersecting, flush_contact, detail) = if contained {
        let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
        let bvh_a = SpatialBvh::build(&tris_a);
        let d = compute_intersection_detail(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale, None);
        (true, false, Some(d))
    } else if !touching {
        (false, false, None)
    } else if !aabb_strictly_overlaps {
        // AABBs overlap by <= 1e-4*scale along at least one axis: flush mating contact.
        (false, true, None)
    } else {
        let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
        let bvh_a = SpatialBvh::build(&tris_a);
        if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
            let d = compute_intersection_detail(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale, None);
            (true, false, Some(d))
        } else {
            (false, true, None)
        }
    };

    ClearanceReport {
        min_distance: if intersecting || flush_contact { 0.0 } else { d2.sqrt() },
        intersecting,
        flush_contact,
        closest_a: pa.to_array(),
        closest_b: pb.to_array(),
        aabb_gap: gap,
        detail,
    }
}

/// Pairwise assembly contact classification for Layer A deterministic critique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactKind {
    Intersecting,
    FlushContact,
    NearGap,
    Disjoint,
}

impl ContactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Intersecting => "INTERSECTING",
            Self::FlushContact => "CONTACT",
            Self::NearGap => "NEAR_GAP",
            Self::Disjoint => "DISJOINT",
        }
    }
}

/// Pairwise contact entry between two named parts in a scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartContact {
    pub a: String,
    pub b: String,
    pub kind: ContactKind,
    pub min_distance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<IntersectionDetail>,
}

struct PierceHit {
    point: Vec3,
    witness: Vec3,
    inward_end: Vec3,
    inward_height: f64,
}

/// Returns piercing point, inward-side witness, and inward edge endpoint if any edge of `edges`
/// strictly pierces the interior of `face` (rejecting coplanar or boundary-edge grazes).
fn strict_piercing_hit(edges: &[Vec3; 3], face: &[Vec3; 3], eps: f64, nudge: f64) -> Option<PierceHit> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let nlen = normal.len();
    if nlen < 1e-14 {
        return None;
    }
    let n_hat = normal * (1.0 / nlen);
    let heights = edges.map(|p| (p - face[0]).dot(n_hat));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a.min(b) > -eps || a.max(b) < eps {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let strictly_inside = (0..3).all(|k| {
            let e = face[(k + 1) % 3] - face[k];
            let elen = e.len();
            elen > 1e-14 && e.cross(p - face[k]).dot(n_hat) > eps * elen
        });
        if strictly_inside {
            // Step from `p` along the piercing segment into the inward (-n_hat) half-space of `face`.
            let (inward_end, inward_height) = if a < 0.0 {
                (edges[i], -a)
            } else {
                (edges[j], -b)
            };
            let dir = inward_end - p;
            let dlen = dir.len();
            if dlen > 1e-12 {
                let step = nudge.min(0.5 * dlen);
                return Some(PierceHit {
                    point: p,
                    witness: p + dir * (step / dlen),
                    inward_end,
                    inward_height,
                });
            }
        }
    }
    None
}

/// Returns an inward-side witness point along an edge of `edges` if that edge strictly pierces
/// the interior of `face` (rejecting coplanar or boundary-edge grazes such as a flush pin in a bore).
fn strict_piercing_witness(edges: &[Vec3; 3], face: &[Vec3; 3], eps: f64, nudge: f64) -> Option<Vec3> {
    strict_piercing_hit(edges, face, eps, nudge).map(|h| h.witness)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper sharing prebuilt triangle soups, BVHs, bounds, and optional hit mask"
)]
fn compute_intersection_detail(
    tris_a: &[FastTri],
    tris_b: &[FastTri],
    bvh_a: &SpatialBvh,
    bvh_b: &SpatialBvh,
    bba: &Aabb,
    bbb: &Aabb,
    scale: f64,
    mut hit_mask_out: Option<(&mut Vec<bool>, &mut Vec<bool>)>,
) -> IntersectionDetail {
    let eps = (1e-4 * scale).max(1e-9);
    let nudge = (2e-4 * scale).max(1e-7);

    let mut hit_a = vec![false; tris_a.len()];
    let mut hit_b = vec![false; tris_b.len()];
    let mut colliding_tri_pairs = 0usize;
    let mut sample_pairs: Vec<[usize; 2]> = Vec::with_capacity(16);
    let mut centroid_sum = Vec3::ZERO;
    let mut centroid_count = 0usize;
    let mut contact_bb = Aabb::empty();
    let mut cand_inward_a: Vec<(f64, Vec3)> = Vec::with_capacity(64);
    let mut cand_inward_b: Vec<(f64, Vec3)> = Vec::with_capacity(64);
    let mut max_pierce_height = 0.0f64;
    let dedup_tol_sq = (1e-4 * scale).max(1e-8).powi(2);

    let push_unique = |list: &mut Vec<(f64, Vec3)>, height: f64, p: Vec3| {
        if let Some(existing) = list.iter_mut().find(|(_, q)| (*q - p).len_sq() <= dedup_tol_sq) {
            if height > existing.0 {
                existing.0 = height;
            }
        } else if list.len() < 64 {
            list.push((height, p));
        }
    };

    let mut cands: Vec<u32> = Vec::with_capacity(32);
    for (ai, ta) in tris_a.iter().enumerate() {
        if aabb_dist_sq(&ta.aabb, bbb) > 0.0 {
            continue;
        }
        bvh_b.query_overlap(&ta.aabb, &mut cands);
        for &bi_u32 in &cands {
            let bi = bi_u32 as usize;
            let tb = &tris_b[bi];
            if aabb_dist_sq(&ta.aabb, &tb.aabb) > 0.0 {
                continue;
            }
            let hit_ab = strict_piercing_hit(&ta.v, &tb.v, eps, nudge);
            let hit_ba = strict_piercing_hit(&tb.v, &ta.v, eps, nudge);
            if hit_ab.is_some() || hit_ba.is_some() {
                colliding_tri_pairs += 1;
                hit_a[ai] = true;
                hit_b[bi] = true;
                if sample_pairs.len() < 16 {
                    sample_pairs.push([ai, bi]);
                }
                if let Some(h) = hit_ab {
                    centroid_sum += h.point;
                    centroid_count += 1;
                    contact_bb.include(h.point);
                    max_pierce_height = max_pierce_height.max(h.inward_height);
                    push_unique(&mut cand_inward_a, h.inward_height, h.inward_end);
                }
                if let Some(h) = hit_ba {
                    centroid_sum += h.point;
                    centroid_count += 1;
                    contact_bb.include(h.point);
                    max_pierce_height = max_pierce_height.max(h.inward_height);
                    push_unique(&mut cand_inward_b, h.inward_height, h.inward_end);
                }
            }
        }
    }

    cand_inward_a.sort_by(|x, y| y.0.total_cmp(&x.0));
    cand_inward_b.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut penetration_depth = 0.0f64;
    for &(_, p) in cand_inward_a.iter().take(24) {
        if !bbb.overlaps(&Aabb { min: p, max: p }, 0.0) {
            continue;
        }
        // O(log N) BVH lower-bound prune before O(N) winding-number inside test:
        // exact because any point closer than current `penetration_depth` cannot improve max depth.
        let d = bvh_b.closest_point_dist(tris_b, p);
        if d > penetration_depth && point_inside_tris(tris_b, p) {
            penetration_depth = d;
        }
    }
    for &(_, p) in cand_inward_b.iter().take(24) {
        if !bba.overlaps(&Aabb { min: p, max: p }, 0.0) {
            continue;
        }
        let d = bvh_a.closest_point_dist(tris_a, p);
        if d > penetration_depth && point_inside_tris(tris_a, p) {
            penetration_depth = d;
        }
    }

    // Overlap-region centroid sampling: catches exact depth for coplanar-sided overlaps
    // (e.g. two identical-footprint boxes overlapping along Z), full-containment shells,
    // and deeply embedded tips whose interior vertices lie deeper than the piercing ring.
    let overlap_bb = Aabb {
        min: bba.min.max(bbb.min),
        max: bba.max.min(bbb.max),
    };
    let min_clear = eps * 0.25;
    let need_interior_mask = colliding_tri_pairs == 0;
    let sample_cap = if need_interior_mask { 48usize } else { 24usize };
    let mut sample_centroids = |src: &[FastTri],
                                src_hits: &mut [bool],
                                dst: &[FastTri],
                                dst_bvh: &SpatialBvh,
                                dst_bb: &Aabb| {
        let mut ov_indices: Vec<usize> = Vec::new();
        for (ti, t) in src.iter().enumerate() {
            if aabb_dist_sq(&t.aabb, &overlap_bb) == 0.0 {
                ov_indices.push(ti);
            }
        }
        if ov_indices.is_empty() {
            return;
        }
        let step = (ov_indices.len() / sample_cap).max(1);
        for &ti in ov_indices.iter().step_by(step).take(sample_cap) {
            let t = &src[ti];
            let c = (t.v[0] + t.v[1] + t.v[2]) * (1.0 / 3.0);
            let n = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
            let nl = n.len();
            if nl < 1e-14 {
                continue;
            }
            let p_in = c - n * (nudge / nl);
            if !dst_bb.overlaps(&Aabb { min: p_in, max: p_in }, 0.0) {
                continue;
            }
            let d_raw = dst_bvh.closest_point_dist(dst, p_in);
            if d_raw <= min_clear {
                continue;
            }
            let d = d_raw + nudge;
            // When piercing pairs already localized the hit, skip O(N) winding test unless
            // this centroid can strictly beat our current maximum penetration depth.
            if !need_interior_mask && d <= penetration_depth {
                continue;
            }
            if point_inside_tris(dst, p_in) {
                src_hits[ti] = true;
                if need_interior_mask {
                    centroid_sum += c;
                    centroid_count += 1;
                    contact_bb.include(c);
                }
                penetration_depth = penetration_depth.max(d);
            }
        }
    };
    if overlap_bb.is_valid() {
        sample_centroids(tris_a, &mut hit_a, tris_b, bvh_b, bbb);
        sample_centroids(tris_b, &mut hit_b, tris_a, bvh_a, bba);
    }

    // Through-piercing fallback (when both endpoints of every piercing edge poked out the far side).
    if penetration_depth == 0.0 && contact_bb.is_valid() {
        let mid = contact_bb.center();
        if bbb.overlaps(&Aabb { min: mid, max: mid }, 0.0) && point_inside_tris(tris_b, mid) {
            penetration_depth = penetration_depth.max(bvh_b.closest_point_dist(tris_b, mid));
        }
        if bba.overlaps(&Aabb { min: mid, max: mid }, 0.0) && point_inside_tris(tris_a, mid) {
            penetration_depth = penetration_depth.max(bvh_a.closest_point_dist(tris_a, mid));
        }
        if penetration_depth == 0.0 && overlap_bb.is_valid() {
            let ov = overlap_bb.size();
            let min_ov = ov.x.min(ov.y).min(ov.z);
            penetration_depth = if max_pierce_height > 0.0 {
                max_pierce_height.min(min_ov)
            } else {
                min_ov
            };
        }
    }

    let colliding_tris_a = hit_a.iter().filter(|&&h| h).count();
    let colliding_tris_b = hit_b.iter().filter(|&&h| h).count();
    if let Some((out_a, out_b)) = hit_mask_out.as_mut() {
        **out_a = hit_a;
        **out_b = hit_b;
    }

    let (contact_centroid, contact_bbox_min, contact_bbox_max) = if centroid_count > 0 && contact_bb.is_valid() {
        (
            (centroid_sum * (1.0 / centroid_count as f64)).to_array(),
            contact_bb.min.to_array(),
            contact_bb.max.to_array(),
        )
    } else if overlap_bb.is_valid() {
        (
            overlap_bb.center().to_array(),
            overlap_bb.min.to_array(),
            overlap_bb.max.to_array(),
        )
    } else {
        ([0.0; 3], [0.0; 3], [0.0; 3])
    };

    IntersectionDetail {
        colliding_tri_pairs,
        colliding_tris_a,
        colliding_tris_b,
        penetration_depth,
        contact_centroid,
        contact_bbox_min,
        contact_bbox_max,
        sample_pairs,
    }
}

fn has_deep_penetration(
    tris_a: &[FastTri],
    tris_b: &[FastTri],
    bvh_a: &SpatialBvh,
    bvh_b: &SpatialBvh,
    bba: &Aabb,
    bbb: &Aabb,
    scale: f64,
) -> bool {
    let eps = (1e-4 * scale).max(1e-9);
    let nudge = (2e-4 * scale).max(1e-7);
    let min_clear_sq = (eps * 0.25) * (eps * 0.25);
    let is_strictly_inside = |p: Vec3, dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        if !dst_bb.overlaps(&Aabb { min: p, max: p }, 0.0)
            || dst_bvh.point_within_dist_sq(dst, p, min_clear_sq)
        {
            return false;
        }
        point_inside_tris(dst, p)
    };

    // 1. BVH-accelerated overlap: only test triangle pairs whose AABBs actually touch.
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    for ta in tris_a {
        if aabb_dist_sq(&ta.aabb, bbb) > 0.0 {
            continue;
        }
        bvh_b.query_overlap(&ta.aabb, &mut cands);
        for &bi in &cands {
            let tb = &tris_b[bi as usize];
            if aabb_dist_sq(&ta.aabb, &tb.aabb) > 0.0 {
                continue;
            }
            if let Some(q) = strict_piercing_witness(&ta.v, &tb.v, eps, nudge) {
                if is_strictly_inside(q, tris_b, bvh_b, bbb) {
                    return true;
                }
            }
            if let Some(q) = strict_piercing_witness(&tb.v, &ta.v, eps, nudge) {
                if is_strictly_inside(q, tris_a, bvh_a, bba) {
                    return true;
                }
            }
        }
    }
    // 2. Check whether any inward-nudged face centroid of A is strictly inside B (catches full containment).
    let check_centroids = |src: &[FastTri], dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        for t in src {
            if aabb_dist_sq(&t.aabb, dst_bb) > 0.0 {
                continue;
            }
            let c = (t.v[0] + t.v[1] + t.v[2]) * (1.0 / 3.0);
            let n = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
            let nl = n.len();
            if nl < 1e-14 {
                continue;
            }
            let p_in = c - n * (nudge / nl);
            if is_strictly_inside(p_in, dst, dst_bvh, dst_bb) {
                return true;
            }
        }
        false
    };
    check_centroids(tris_a, tris_b, bvh_b, bbb) || check_centroids(tris_b, tris_a, bvh_a, bba)
}

/// Classify pairwise contact between `a` and `b` using scale-invariant grazing ratio
/// (`0 < min_dist < grazing_ratio * pair_diag`, or an absolute `abs_tolerance` in model units)
/// and deep-penetration vs flush-contact disambiguation.
pub fn classify_contact(
    a: &PolyMesh,
    b: &PolyMesh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
) -> (ContactKind, f64) {
    let (kind, dist, _) = classify_contact_impl(a, b, grazing_ratio, abs_tolerance, false);
    (kind, dist)
}

/// Classify pairwise contact between `a` and `b`, additionally returning localized
/// [`IntersectionDetail`] (colliding triangle pairs, penetration depth, contact centroid/AABB)
/// whenever the classification is [`ContactKind::Intersecting`].
pub fn classify_contact_detailed(
    a: &PolyMesh,
    b: &PolyMesh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
) -> (ContactKind, f64, Option<IntersectionDetail>) {
    classify_contact_impl(a, b, grazing_ratio, abs_tolerance, true)
}

fn classify_contact_impl(
    a: &PolyMesh,
    b: &PolyMesh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
    want_detail: bool,
) -> (ContactKind, f64, Option<IntersectionDetail>) {
    let bba = a.aabb();
    let bbb = b.aabb();
    if !bba.is_valid() || !bbb.is_valid() {
        return (ContactKind::Disjoint, f64::INFINITY, None);
    }
    let mut union_bb = bba;
    union_bb.include(bbb.min);
    union_bb.include(bbb.max);
    let scale = union_bb.size().len().max(1e-9);
    let grazing_max = abs_tolerance.map_or(grazing_ratio * scale, |t| t.max(1e-12));

    // Fast AABB lower bound reject
    let bb_d2 = aabb_dist_sq(&bba, &bbb);
    if bb_d2 > grazing_max * grazing_max {
        return (ContactKind::Disjoint, bb_d2.sqrt(), None);
    }

    // Build triangles and BVH once and reuse across clearance + deep-penetration checks
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, _, _) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let cscale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = (1e-5 * cscale).min(1e-5);
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    let aabb_strictly_overlaps = ov_x > flush_eps && ov_y > flush_eps && ov_z > flush_eps;
    let contained = d2.is_finite()
        && aabb_strictly_overlaps
        && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba));
    let intersecting = d2 < contact_eps * contact_eps || contained;

    if !intersecting {
        let min_dist = d2.sqrt();
        if min_dist > 0.0 && min_dist < grazing_max {
            return (ContactKind::NearGap, min_dist, None);
        }
        return (ContactKind::Disjoint, min_dist, None);
    }

    // Disambiguate flush mating contact vs volumetric interpenetration:
    // if AABBs overlap by <= 1e-4*scale along any axis, the parts only touch along a plane.
    if !aabb_strictly_overlaps {
        return (ContactKind::FlushContact, 0.0, None);
    }

    let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
    let bvh_a = SpatialBvh::build(&tris_a);
    if contained || has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
        let detail = want_detail.then(|| {
            compute_intersection_detail(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale, None)
        });
        (ContactKind::Intersecting, 0.0, detail)
    } else {
        (ContactKind::FlushContact, 0.0, None)
    }
}

/// Fast pairwise contact classification on prebuilt [`TriBvh`] caches (zero BVH rebuilds per pair),
/// optionally returning exact disjoint distance and per-triangle hit masks for visualization.
pub(crate) fn classify_tri_bvh_detailed(
    a: &TriBvh,
    b: &TriBvh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
    exact_disjoint_dist: bool,
    hit_mask_out: Option<(&mut Vec<bool>, &mut Vec<bool>)>,
) -> (ContactKind, f64, Option<IntersectionDetail>) {
    let bba = a.aabb;
    let bbb = b.aabb;
    if !bba.is_valid() || !bbb.is_valid() || a.tris.is_empty() || b.tris.is_empty() {
        return (ContactKind::Disjoint, f64::INFINITY, None);
    }
    let mut union_bb = bba;
    union_bb.include(bbb.min);
    union_bb.include(bbb.max);
    let scale = union_bb.size().len().max(1e-9);
    let grazing_max = abs_tolerance.map_or(grazing_ratio * scale, |t| t.max(1e-12));

    let bb_d2 = aabb_dist_sq(&bba, &bbb);
    if !exact_disjoint_dist && bb_d2 > grazing_max * grazing_max {
        return (ContactKind::Disjoint, bb_d2.sqrt(), None);
    }

    let (d2, _, _) = closest_surfaces_with_bvh(&a.tris, &b.tris, Some(&b.bvh), &bbb);
    let cscale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = (1e-5 * cscale).min(1e-5);
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    let aabb_strictly_overlaps = ov_x > flush_eps && ov_y > flush_eps && ov_z > flush_eps;
    let contained = d2.is_finite()
        && aabb_strictly_overlaps
        && (a.component_samples.iter().any(|&p| bbb.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(&b.tris, p))
            || b.component_samples.iter().any(|&p| bba.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(&a.tris, p)));
    let intersecting = d2 < contact_eps * contact_eps || contained;

    if !intersecting {
        let min_dist = d2.sqrt();
        if min_dist > 0.0 && min_dist < grazing_max {
            return (ContactKind::NearGap, min_dist, None);
        }
        return (ContactKind::Disjoint, min_dist, None);
    }

    if !aabb_strictly_overlaps {
        return (ContactKind::FlushContact, 0.0, None);
    }

    if contained || has_deep_penetration(&a.tris, &b.tris, &a.bvh, &b.bvh, &bba, &bbb, scale) {
        let detail = compute_intersection_detail(
            &a.tris,
            &b.tris,
            &a.bvh,
            &b.bvh,
            &bba,
            &bbb,
            scale,
            hit_mask_out,
        );
        (ContactKind::Intersecting, 0.0, Some(detail))
    } else {
        (ContactKind::FlushContact, 0.0, None)
    }
}

/// Exact 2D horizontal cross-section query at elevation `Z = z`.
pub fn section_z(mesh: &PolyMesh, z: f64) -> SectionReport {
    // Use exact half-open [z, +inf) vertex classification so horizontal faces at exact z
    // do not double-count cross-section edges.
    let mesh_bb = mesh.aabb();
    let mesh_scale = if mesh_bb.is_valid() {
        (mesh_bb.max.x - mesh_bb.min.x)
            .hypot(mesh_bb.max.y - mesh_bb.min.y)
            .max(1e-12)
    } else {
        1.0
    };
    let min_seg_len = (mesh_scale * 1e-9).max(f64::EPSILON * 1e3);
    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            // Strictly above (>= 0) vs strictly below (< 0)
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts: [(f64, f64); 2] = [(0.0, 0.0); 2];
            let mut k = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 {
                let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                if len > min_seg_len {
                    // Orient segment so interior of solid is to the LEFT (CCW outer, CW hole)
                    let n = (v[1] - v[0]).cross(v[2] - v[0]);
                    let seg_dx = pts[1].0 - pts[0].0;
                    let seg_dy = pts[1].1 - pts[0].1;
                    // Outward 2D normal of CCW segment (dx, dy) is (dy, -dx)
                    let oriented = if seg_dy * n.x - seg_dx * n.y >= 0.0 {
                        (pts[0], pts[1])
                    } else {
                        (pts[1], pts[0])
                    };
                    for &(x, y) in &[oriented.0, oriented.1] {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                    segs.push(oriented);
                }
            }
        }
    }

    if segs.is_empty() {
        return SectionReport {
            z,
            area: 0.0,
            perimeter: 0.0,
            loops: 0,
            bbox_min: [0.0, 0.0],
            bbox_max: [0.0, 0.0],
            size: [0.0, 0.0],
        };
    }

    let mut area2 = 0.0f64;
    let mut perimeter = 0.0f64;
    for &(a, b) in &segs {
        area2 += a.0 * b.1 - b.0 * a.1;
        perimeter += (b.0 - a.0).hypot(b.1 - a.1);
    }

    // Count connected closed loops via endpoint adjacency
    let diag = (max_x - min_x).hypot(max_y - min_y).max(mesh_scale);
    let min_len = segs
        .iter()
        .map(|&(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
        .fold(f64::INFINITY, f64::min);
    let close_tol = (diag * 1e-5).min(min_len * 0.25).max(diag * 1e-9);
    let tol2 = close_tol * close_tol;
    let match_tol = (diag * 1e-4).max(close_tol * 4.0);
    let match_tol2 = match_tol * match_tol;

    let mut used = vec![false; segs.len()];
    let mut loops = 0usize;
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        loops += 1;
        used[start] = true;
        let mut cur = segs[start].1;
        let origin = segs[start].0;
        let mut steps = 1usize;
        for _ in 0..segs.len() {
            if steps >= 2 && (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < tol2 {
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = match_tol2;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let d2 = (segs[j].0 .0 - cur.0).powi(2) + (segs[j].0 .1 - cur.1).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    next_idx = Some(j);
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].1;
                steps += 1;
            } else {
                break;
            }
        }
    }

    SectionReport {
        z,
        area: 0.5 * area2.abs(),
        perimeter,
        loops,
        bbox_min: [min_x, min_y],
        bbox_max: [max_x, max_y],
        size: [max_x - min_x, max_y - min_y],
    }
}

/// Align `mesh`'s `min`, `center`, or `max` coordinate along `axis` ('x'|'y'|'z') to `target`.
pub fn align_mesh(mesh: &mut PolyMesh, axis: char, mode: &str, target: f64) -> Result<(), String> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Ok(());
    }
    let (mn, mx) = match axis.to_ascii_lowercase() {
        'x' => (bb.min.x, bb.max.x),
        'y' => (bb.min.y, bb.max.y),
        'z' => (bb.min.z, bb.max.z),
        _ => return Err(format!("invalid align axis '{axis}' (use x, y, z)")),
    };
    let cur = match mode.to_lowercase().as_str() {
        "min" | "bottom" | "left" | "front" | "lo" => mn,
        "max" | "top" | "right" | "back" | "hi" => mx,
        "center" | "mid" | "middle" => 0.5 * (mn + mx),
        _ => return Err(format!("invalid align mode '{mode}' (use min, center, max)")),
    };
    let delta = target - cur;
    match axis.to_ascii_lowercase() {
        'x' => mesh.translate(Vec3::new(delta, 0.0, 0.0)),
        'y' => mesh.translate(Vec3::new(0.0, delta, 0.0)),
        _ => mesh.translate(Vec3::new(0.0, 0.0, delta)),
    }
    Ok(())
}

/// Place `mesh` directly on top of `base` (`mesh.min.z = base.max.z + gap`).
pub fn place_on_mesh(mesh: &mut PolyMesh, base: &PolyMesh, gap: f64) {
    let bb_base = base.aabb();
    let bb_m = mesh.aabb();
    if bb_base.is_valid() && bb_m.is_valid() {
        mesh.translate(Vec3::new(0.0, 0.0, (bb_base.max.z + gap) - bb_m.min.z));
    }
}
