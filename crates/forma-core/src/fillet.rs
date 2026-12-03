//! Blend fillets along the seam of a boolean: the curve where the surface of `a` meets the
//! surface of `b` in the result (`plate | add(boss, fillet=0.1)`).
//!
//! The seam of a union is always concave and that of a difference or intersection always
//! convex, so one construction serves both: sweep a closed ring along the seam whose
//! cross-section is the region between the sharp corner and a tangent arc, then union the ring
//! into the solid (concave) or subtract it (convex). The ring's side walls continue the first and
//! last arc chords straight through the tangent points, so it crosses the two surfaces
//! transversally and the ordinary boolean stays in its robust regime.

use crate::boolean::{boolean_op, BoolOp};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::smallvec;
use std::collections::HashMap;

/// Seam edges flatter than this are treated as tangent contact, not as an edge to round.
const MIN_DIHEDRAL_DEG: f64 = 8.0;

fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Triangle soup with per-triangle bounds for point-to-surface distance queries.
struct Surface {
    tris: Vec<([Vec3; 3], Vec3, Vec3)>,
}

impl Surface {
    fn new(m: &PolyMesh) -> Self {
        let mut tris = Vec::new();
        for fi in 0..m.faces.len() {
            for [a, b, c] in m.triangulate_face(fi) {
                let t = [m.verts[a], m.verts[b], m.verts[c]];
                tris.push((t, t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2])));
            }
        }
        Self { tris }
    }

    fn within(&self, p: Vec3, tol: f64) -> bool {
        let tol2 = tol * tol;
        self.tris.iter().any(|(t, lo, hi)| {
            p.x >= lo.x - tol
                && p.x <= hi.x + tol
                && p.y >= lo.y - tol
                && p.y <= hi.y + tol
                && p.z >= lo.z - tol
                && p.z <= hi.z + tol
                && (closest_on_tri(p, t[0], t[1], t[2]) - p).len_sq() <= tol2
        })
    }
}

/// One seam edge, oriented along its loop.
struct SeamEdge {
    from: usize,
    to: usize,
    dir: Vec3,
    /// Unit directions pointing away from the edge within each of its two faces.
    d: [Vec3; 2],
    convex: bool,
}

/// Cross-section of the ring for one seam edge, as offsets from the edge line.
/// Returns `segs + 2` points: the two extended wall ends, the inner arc points and a point
/// behind the corner.
fn section(e: &SeamEdge, radius: f64, segs: usize, wall_ext: f64) -> Option<Vec<Vec3>> {
    let (d1, d2) = (e.d[0], e.d[1]);
    let cos_t = d1.dot(d2).clamp(-1.0, 1.0);
    let theta = cos_t.acos();
    let bis = (d1 + d2).normalized();
    if bis.len_sq() < 1e-12 || theta < 1e-3 {
        return None;
    }
    let half = theta * 0.5;
    let tangent_len = radius / half.tan();
    let center = bis * (radius / half.sin());
    let a = d1 * tangent_len;
    let b = d2 * tangent_len;
    // arc from a to b about `center`, on the corner's side
    let ra = a - center;
    let rb = b - center;
    let sweep = (ra.dot(rb) / (radius * radius)).clamp(-1.0, 1.0).acos();
    let mut arc = Vec::with_capacity(segs + 1);
    for s in 0..=segs {
        let t = s as f64 / segs as f64;
        let p = if sweep < 1e-9 {
            ra.lerp(rb, t)
        } else {
            (ra * ((1.0 - t) * sweep).sin() + rb * (t * sweep).sin()) * (1.0 / sweep.sin())
        };
        arc.push(center + p);
    }
    let mut out = Vec::with_capacity(segs + 2);
    // walls: the end chords continued through the tangent points, past the surfaces
    let wall = |end: Vec3, inner: Vec3| end + (end - inner) * 0.75 + (end - inner).normalized() * (wall_ext * radius);
    out.push(wall(arc[0], arc[1]));
    out.extend_from_slice(&arc[1..segs]);
    out.push(wall(arc[segs], arc[segs - 1]));
    out.push(bis * (-0.35 * tangent_len.min(radius * 4.0)));
    Some(out)
}

/// Collect the seam of `result` (edges lying on both input surfaces) as oriented closed loops.
fn seam_loops(result: &PolyMesh, a: &PolyMesh, b: &PolyMesh, radius: f64) -> Result<Vec<Vec<SeamEdge>>, String> {
    let bb = result.aabb();
    // the boolean welds seam vertices, which moves them slightly off the input surfaces
    let tol = bb.size().len() * 2e-4 + 1e-9;
    let (sa, sb) = (Surface::new(a), Surface::new(b));
    let min_dihedral = MIN_DIHEDRAL_DEG.to_radians();

    // undirected seam edges with their two faces
    let mut edges: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (&(u, v), faces) in &result.build_adjacency().edge_faces {
        if faces.len() != 2 || result.dihedral_angle(faces[0], faces[1]) < min_dihedral {
            continue;
        }
        let mid = (result.verts[u] + result.verts[v]) * 0.5;
        if sa.within(mid, tol) && sb.within(mid, tol) {
            edges.push((u, v, faces[0], faces[1]));
        }
    }
    if edges.is_empty() {
        return Err("fillet: the two solids share no sharp seam to round".into());
    }
    edges.sort_unstable();

    let mut at_vert: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &(u, v, _, _)) in edges.iter().enumerate() {
        at_vert.entry(u).or_default().push(i);
        at_vert.entry(v).or_default().push(i);
    }
    if at_vert.values().any(|v| v.len() > 2) {
        return Err("fillet: the seam branches; only simple closed seams can be rounded".into());
    }
    // Booleans can leave a sliver on the seam whose micro-edge fails the tests above. Bridge such
    // gaps by pairing each loose end with the nearest other one.
    let gap = (radius * 0.05).max(tol * 4.0);
    let mut ends: Vec<usize> = at_vert.iter().filter(|(_, es)| es.len() == 1).map(|(&v, _)| v).collect();
    ends.sort_unstable();
    let mut jump: HashMap<usize, usize> = HashMap::new();
    while let Some(v) = ends.pop() {
        let nearest = ends
            .iter()
            .enumerate()
            .map(|(i, &w)| (i, (result.verts[w] - result.verts[v]).len()))
            .min_by(|x, y| x.1.total_cmp(&y.1));
        match nearest {
            Some((i, d)) if d <= gap => {
                let w = ends.swap_remove(i);
                jump.insert(v, w);
                jump.insert(w, v);
            }
            _ => return Err("fillet: the seam is open; only simple closed seams can be rounded".into()),
        }
    }

    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();
    for start in 0..edges.len() {
        if used[start] {
            continue;
        }
        let mut lp: Vec<SeamEdge> = Vec::new();
        let (mut ei, mut from) = (start, edges[start].0);
        loop {
            used[ei] = true;
            let (u, v, f0, f1) = edges[ei];
            let to = if from == u { v } else { u };
            let (p, q) = (result.verts[from], result.verts[to]);
            let dir = (q - p).normalized();
            let mid = (p + q) * 0.5;
            let in_face = |fi: usize| {
                let n = result.face_normal(fi);
                let d = n.cross(dir).normalized();
                if d.dot(result.face_centroid(fi) - mid) < 0.0 { d * -1.0 } else { d }
            };
            let (mut d0, mut d1) = (in_face(f0), in_face(f1));
            let convex = result.face_normal(f0).dot(d1) < 0.0;
            // keep "side 0 / side 1" consistent along the loop so consecutive sections line up
            if let Some(prev) = lp.last() {
                if d0.dot(prev.d[0]) + d1.dot(prev.d[1]) < d1.dot(prev.d[0]) + d0.dot(prev.d[1]) {
                    std::mem::swap(&mut d0, &mut d1);
                }
            }
            lp.push(SeamEdge { from, to, dir, d: [d0, d1], convex });
            // continue through this vertex, or across a bridged gap from its partner
            let (next, next_from) = match at_vert[&to].iter().copied().find(|&k| k != ei) {
                Some(k) => (k, to),
                None => {
                    let w = jump[&to];
                    (at_vert[&w][0], w)
                }
            };
            if used[next] {
                break;
            }
            ei = next;
            from = next_from;
        }
        loops.push(lp);
    }
    Ok(loops)
}

/// Sweep the fillet cross-section around one seam loop, mitring it at every seam vertex.
fn ring(
    result: &PolyMesh,
    lp: &[SeamEdge],
    radius: f64,
    segs: usize,
    wall_ext: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let n = lp.len();
    let sections: Vec<Vec<Vec3>> = lp
        .iter()
        .map(|e| section(e, radius, segs, wall_ext))
        .collect::<Option<_>>()
        .ok_or("fillet: degenerate seam edge")?;
    let m = segs + 2;

    let mut mesh = PolyMesh::new();
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(n);
    for i in 0..n {
        // vertex shared by edge `prev` (arriving) and edge `i` (leaving)
        let prev = (i + n - 1) % n;
        let v = result.verts[lp[i].from];
        let plane_n = (lp[prev].dir + lp[i].dir).normalized();
        if plane_n.len_sq() < 1e-12 {
            return Err("fillet: the seam doubles back on itself".into());
        }
        let mitre = |off: Vec3, dir: Vec3| {
            let p = v + off;
            p + dir * ((v - p).dot(plane_n) / dir.dot(plane_n))
        };
        let mut r = Vec::with_capacity(m);
        for k in 0..m {
            let p = (mitre(sections[prev][k], lp[prev].dir) + mitre(sections[i][k], lp[i].dir)) * 0.5;
            if !p.is_finite() {
                return Err("fillet: degenerate seam corner".into());
            }
            r.push(mesh.add_vert(p));
        }
        rings.push(r);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        for k in 0..m {
            let l = (k + 1) % m;
            // quads between mitred sections are not planar in general
            mesh.add_face(smallvec![rings[i][k], rings[j][k], rings[j][l]], op_id, Some("fillet"));
            mesh.add_face(smallvec![rings[i][k], rings[j][l], rings[i][l]], op_id, Some("fillet"));
        }
    }
    mesh.ensure_outward_winding();
    Ok(mesh)
}

/// How far the ring's walls reach past the tangent points (in radii) and a radius scale. The
/// boolean occasionally trips on one particular ring; a marginally different one then succeeds.
const ATTEMPTS: &[(f64, f64)] = &[(0.25, 1.0), (0.5, 1.0), (0.25, 1.004), (0.1, 0.996), (0.6, 1.008)];

fn is_closed_manifold(m: &PolyMesh) -> bool {
    let inv = crate::MeshInvariants::compute(m);
    inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0
}

/// Round the seam where `a` and `b` meet in `result` (the outcome of a boolean of the two) with
/// radius `radius`, approximated by `segs` flat strips (`segs = 1` is a chamfer).
pub fn fillet_seam(
    result: &PolyMesh,
    a: &PolyMesh,
    b: &PolyMesh,
    radius: f64,
    segs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if radius <= 1e-7 {
        return Ok(result.clone());
    }
    let segs = segs.clamp(1, 16);
    let mut out = result.clone();
    for lp in seam_loops(result, a, b, radius)? {
        // sections closer together than a sliver of the radius only produce degenerate strips
        let min_len = radius * 0.05;
        let lp: Vec<SeamEdge> = lp
            .into_iter()
            .filter(|e| (result.verts[e.to] - result.verts[e.from]).len() >= min_len)
            .collect();
        if lp.len() < 3 {
            continue;
        }
        let convex = lp.iter().filter(|e| e.convex).count();
        if convex != 0 && convex != lp.len() {
            return Err("fillet: the seam mixes convex and concave edges".into());
        }
        let op = if convex == 0 { BoolOp::Union } else { BoolOp::Difference };
        let mut done = None;
        for &(wall_ext, scale) in ATTEMPTS {
            let tool = ring(result, &lp, radius * scale, segs, wall_ext, op_id)?;
            if let Ok(m) = boolean_op(&out, &tool, op, Some("fillet"), op_id) {
                if is_closed_manifold(&m) {
                    done = Some(m);
                    break;
                }
            }
        }
        out = done.ok_or_else(|| {
            format!("fillet: radius {radius} could not be applied cleanly to this seam; try a smaller radius or fewer segs")
        })?;
    }
    Ok(out)
}
