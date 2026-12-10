//! Primitive geometry, UV charts, `layout=` and colour helpers.
use super::{mul_n, mul_p, uvgen, Glb, HashMap, Images, PrimRef};

/// Corner geometry of one primitive of a textured material.
pub(super) struct Geo {
    pub(super) p: PrimRef,
    /// Local positions / normals per corner (3 per triangle).
    pub(super) pc: Vec<[f32; 3]>,
    pub(super) nc: Vec<[f32; 3]>,
    /// World positions / normals per corner.
    pub(super) pcw: Vec<[f32; 3]>,
    pub(super) ncw: Vec<[f32; 3]>,
    /// Metric UVs per corner, glTF convention (v down).
    pub(super) uvc: Vec<[f32; 2]>,
    /// Global instance label per corner.
    pub(super) lab: Vec<u32>,
    pub(super) nv: usize,
}

/// (corner geometry, vertex positions, indices, instance id per vertex)
pub(super) type RawGeo = (Geo, Vec<[f32; 3]>, Vec<u32>, Vec<u32>);

pub(super) fn read_geo(glb: &Glb, p: PrimRef, world: &[[f32; 16]]) -> Result<RawGeo, String> {
    let (pos, nrm, idx) = glb.read_primitive(p)?;
    let at = &glb.json["meshes"][p.mesh]["primitives"][p.prim]["attributes"];
    let acc = |name: &str, ncomp: usize| -> Option<Vec<f32>> {
        let i = at.get(name)?.as_u64()? as usize;
        let (v, n) = glb.accessor_f32(i)?;
        (n == ncomp && v.len() == pos.len() * ncomp).then_some(v)
    };
    let pc: Vec<[f32; 3]> = idx.iter().map(|&i| pos[i as usize]).collect();
    let nc: Vec<[f32; 3]> = match &nrm {
        Some(n) => idx.iter().map(|&i| n[i as usize]).collect(),
        None => uvgen::face_normals(&pc, &vec![[0.0, 1.0, 0.0]; pc.len()]),
    };
    let m = world.get(p.mesh).copied().unwrap_or([
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]);
    let pcw: Vec<[f32; 3]> = pc.iter().map(|&q| mul_p(&m, q)).collect();
    let ncw: Vec<[f32; 3]> = nc.iter().map(|&q| mul_n(&m, q)).collect();
    let uvc: Vec<[f32; 2]> = match acc("TEXCOORD_0", 2) {
        Some(uv) => idx
            .iter()
            .map(|&i| [uv[i as usize * 2], uv[i as usize * 2 + 1]])
            .collect(),
        // Not a Sculta export: world box projection, 1 UV unit = 1 m.
        None => uvgen::uv_box_world(&pcw, &ncw, 1.0),
    };
    let inst: Vec<u32> = match acc("_INST", 1) {
        Some(v) => v.iter().map(|x| x.max(0.0).round() as u32).collect(),
        None => vec![0; pos.len()],
    };
    Ok((
        Geo {
            p,
            pc,
            nc,
            pcw,
            ncw,
            uvc,
            lab: vec![],
            nv: pos.len(),
        },
        pos,
        idx,
        inst,
    ))
}

/// Largest angle between the face normals of two triangles of one chart (cos 40 degrees): smooth
/// sides of 9+ segments stay one chart; a 45 degree bevel strip whose UVs happen to continue a
/// face's never joins it (it would widen that face's UV box and squeeze its image).
pub(super) const CHART_COS: f32 = 0.766;

/// UV chart of each triangle: triangles of one instance that share a corner (same position and
/// UV) and whose face normals are less than 40 degrees apart. Returns (chart per triangle, count).
pub(super) fn charts(g: &Geo) -> (Vec<u32>, usize) {
    let nt = g.pc.len() / 3;
    let fnrm: Vec<[f32; 3]> = uvgen::face_normals(&g.pc, &g.nc)
        .chunks_exact(3)
        .map(|c| c[0])
        .collect();
    let mut parent: Vec<u32> = (0..nt as u32).collect();
    use crate::util::uf_find as find;
    let q = |v: f32| (v as f64 * 1e5).round() as i64;
    let mut seen: HashMap<([i64; 5], u32), Vec<u32>> = HashMap::with_capacity(g.pc.len());
    for c in 0..nt * 3 {
        let (p, uv, t) = (g.pc[c], g.uvc[c], (c / 3) as u32);
        let bucket = seen
            .entry(([q(p[0]), q(p[1]), q(p[2]), q(uv[0]), q(uv[1])], g.lab[c]))
            .or_default();
        for &o in bucket.iter() {
            let (a, b) = (fnrm[t as usize], fnrm[o as usize]);
            if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > CHART_COS {
                let (ra, rb) = (find(&mut parent, t), find(&mut parent, o));
                parent[ra.max(rb) as usize] = ra.min(rb);
            }
        }
        if !bucket.contains(&t) {
            bucket.push(t);
        }
    }
    let mut id = vec![u32::MAX; nt];
    let mut n = 0u32;
    let out = (0..nt as u32)
        .map(|t| {
            let r = find(&mut parent, t) as usize;
            if id[r] == u32::MAX {
                id[r] = n;
                n += 1;
            }
            id[r]
        })
        .collect();
    (out, n as usize)
}

/// Per chart: metric UV bounding box `[u0, v0, u1, v1]`, face kind, the `.ftex` input `face`
/// (0 side, 1 top, 2 bottom: area-weighted world normal within 60 degrees of the axis `up`), and
/// `(Σ area-weighted normal, area)` in world units (twice the area, as both sums).
pub(super) type ChartInfo = (Vec<[f32; 4]>, Vec<u8>, Vec<([f32; 3], f32)>);
pub(super) fn chart_info(g: &Geo, chart: &[u32], nc: usize, up: usize) -> ChartInfo {
    let mut bb = vec![
        [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY
        ];
        nc
    ];
    let mut acc = vec![(0.0f32, 0.0f32); nc];
    let mut vec_area = vec![([0.0f32; 3], 0.0f32); nc];
    for (t, &ch) in chart.iter().enumerate() {
        let b = &mut bb[ch as usize];
        for uv in &g.uvc[t * 3..t * 3 + 3] {
            *b = [
                b[0].min(uv[0]),
                b[1].min(uv[1]),
                b[2].max(uv[0]),
                b[3].max(uv[1]),
            ];
        }
        let (p, q, r) = (g.pcw[t * 3], g.pcw[t * 3 + 1], g.pcw[t * 3 + 2]);
        let (e, f) = (
            [q[0] - p[0], q[1] - p[1], q[2] - p[2]],
            [r[0] - p[0], r[1] - p[1], r[2] - p[2]],
        );
        // geometric normal (length = 2 x area), oriented like the vertex normal
        let n = [
            e[1] * f[2] - e[2] * f[1],
            e[2] * f[0] - e[0] * f[2],
            e[0] * f[1] - e[1] * f[0],
        ];
        let v = g.ncw[t * 3];
        let sign = if n[0] * v[0] + n[1] * v[1] + n[2] * v[2] < 0.0 {
            -1.0
        } else {
            1.0
        };
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let a = &mut acc[ch as usize];
        a.0 += sign * n[up];
        a.1 += len;
        let va = &mut vec_area[ch as usize];
        for (v, x) in va.0.iter_mut().zip(n) {
            *v += sign * x;
        }
        va.1 += len;
    }
    let kind = acc
        .iter()
        .map(|&(u, a)| {
            if u > 0.5 * a {
                1
            } else if u < -0.5 * a {
                2
            } else {
                0
            }
        })
        .collect();
    (bb, kind, vec_area)
}

/// Faces of a non-tile texture that show its image (`mat(layout=)`); the others get the edge
/// colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Layout {
    /// Every chart (tileable textures, `.ftex` reading `face`, `layout="all"`).
    All,
    /// The main chart of each instance and the charts shaped like it, see [`layout_charts`].
    Main,
    /// Charts of the given face kinds (bit `1 << kind`: 0 side, 1 top, 2 bottom).
    Kinds(u8),
}

/// `layout=` value: `None` = automatic (`""` / `"auto"`).
pub(super) fn parse_layout(s: &str) -> Result<Option<Layout>, String> {
    let s = s.trim();
    let mut mask = 0u8;
    match s {
        "" | "auto" => return Ok(None),
        "main" => return Ok(Some(Layout::Main)),
        "all" => return Ok(Some(Layout::All)),
        _ => {
            for p in s.split(',') {
                mask |= match p.trim() {
                    "sides" | "side" => 1,
                    "top" => 2,
                    "bottom" => 4,
                    _ => {
                        return Err(format!(
                            "layout=\"{s}\": use main, all, or a list of top, bottom, sides"
                        ))
                    }
                };
            }
        }
    }
    Ok(Some(Layout::Kinds(mask)))
}

/// One UV chart, for [`layout_charts`].
#[derive(Clone, Copy, Debug)]
pub(super) struct ChartStat {
    pub(super) inst: u32,
    /// Area (any unit) and the sum of its area-weighted unit normals (same unit).
    pub(super) area: f32,
    pub(super) n: [f32; 3],
    pub(super) kind: u8,
    /// Metric UV width / height.
    pub(super) aspect: f32,
}

/// A chart is flat when its normals agree: `|Σ a·n| / Σ a` above this (a cylinder side, a
/// sphere, a chip rim drawn as one chart are curved).
pub(super) const FLAT: f32 = 0.9;
/// Parallel charts: normals within 30 degrees (either sense).
pub(super) const PARALLEL_COS: f32 = 0.866;
/// Largest ratio between the UV aspect of a chart and the main chart's for both to show the
/// image: past it the same image would be squeezed differently.
pub(super) const SAME_SHAPE: f32 = 1.5;

/// Whether each chart shows the image of a non-tile texture (`true`) or the edge colour.
///
/// `Main`: per instance, the main chart is the largest; among charts within 10 % of the largest
/// area, a top beats a side, which beats a bottom (then the first wins). A chart shows the image when it is the main chart or has the same shape: its UV
/// aspect within x1.5 of the main one, and both flat and parallel (normals within 30 degrees,
/// either sense: the top and the bottom of a slab) or both curved. A slab's thin sides, a chip's
/// rim facets, the caps of a can whose label wraps its side get the edge colour.
pub(super) fn layout_charts(st: &[ChartStat], mode: Layout) -> Vec<bool> {
    match mode {
        Layout::All => return vec![true; st.len()],
        Layout::Kinds(mask) => return st.iter().map(|c| mask & (1 << c.kind) != 0).collect(),
        Layout::Main => {}
    }
    let rank = |k: u8| match k {
        1 => 0,
        0 => 1,
        _ => 2,
    };
    let mut largest: HashMap<u32, f32> = HashMap::new();
    for c in st {
        let a = largest.entry(c.inst).or_insert(0.0);
        *a = a.max(c.area);
    }
    let mut main: HashMap<u32, usize> = HashMap::new();
    for (i, c) in st.iter().enumerate() {
        if c.area < 0.9 * largest[&c.inst] {
            continue;
        }
        let m = main.entry(c.inst).or_insert(i);
        let b = &st[*m];
        if (rank(c.kind), -c.area) < (rank(b.kind), -b.area) {
            *m = i;
        }
    }
    let unit = |c: &ChartStat| {
        let l = (c.n[0] * c.n[0] + c.n[1] * c.n[1] + c.n[2] * c.n[2]).sqrt();
        let flat = c.area > 0.0 && l >= FLAT * c.area;
        (
            flat,
            [
                c.n[0] / l.max(1e-30),
                c.n[1] / l.max(1e-30),
                c.n[2] / l.max(1e-30),
            ],
        )
    };
    let aspect = |c: &ChartStat| {
        if c.aspect.is_finite() && c.aspect > 0.0 {
            c.aspect
        } else {
            1.0
        }
    };
    st.iter()
        .enumerate()
        .map(|(i, c)| {
            let m = main[&c.inst];
            if i == m {
                return true;
            }
            let b = &st[m];
            let r = aspect(c) / aspect(b);
            if r.max(1.0 / r) > SAME_SHAPE {
                return false;
            }
            let ((fc, nc), (fb, nb)) = (unit(c), unit(b));
            match (fc, fb) {
                (true, true) => {
                    (nc[0] * nb[0] + nc[1] * nb[1] + nc[2] * nb[2]).abs() >= PARALLEL_COS
                }
                (false, false) => true,
                _ => false,
            }
        })
        .collect()
}

/// Average of the outer ring of a rendered texture (1/64 of its side, at least 1 px): base colour
/// (sRGB, averaged in linear), roughness, metalness. The default colour of edge faces.
pub(super) fn border_average(img: &Images) -> ([f32; 3], f32, f32) {
    let r = img.res as usize;
    let w = (r / 64).max(1);
    let (mut c, mut ro, mut me, mut n) = ([0.0f64; 3], 0.0f64, 0.0f64, 0.0f64);
    for y in 0..r {
        for x in 0..r {
            if x >= w && y >= w && x + w < r && y + w < r {
                continue;
            }
            let i = y * r + x;
            for (acc, x) in c.iter_mut().zip(img.base[i]) {
                *acc += srgb_to_linear(x) as f64;
            }
            ro += img.rough[i] as f64;
            me += img.metal[i] as f64;
            n += 1.0;
        }
    }
    let n = n.max(1.0);
    (
        [
            linear_to_srgb((c[0] / n) as f32),
            linear_to_srgb((c[1] / n) as f32),
            linear_to_srgb((c[2] / n) as f32),
        ],
        (ro / n) as f32,
        (me / n) as f32,
    )
}

pub(super) use sculta_core::export::{linear_to_srgb, srgb_to_linear};
