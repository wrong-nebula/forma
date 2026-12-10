//! Instance order of a material (`order=`) and the ids it gives.

/// Instance order of a material (GLB Y-up):
/// - default: sort by x, then z, then y (within a tolerance);
/// - `"x"`, `"-z"`, `"xz"`...: signed axes; the LAST axis is the primary key
///   (`"xz"` = rows by increasing z, then increasing x within each row);
/// - `"angle"`: θ = atan2(-(z - cz), x - cx) wrapped to [0, 2π), (cx, cz) = mean of the
///   centres; 0 on +X, increasing counter-clockwise seen from above. `"-angle"`: clockwise.
#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    pub text: String,
    kind: OrderKind,
}

impl Default for Order {
    fn default() -> Order {
        Order {
            text: "x,z,y (default)".into(),
            kind: OrderKind::Default,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub(super) enum OrderKind {
    #[default]
    Default,
    Angle(bool),
    Axes(Vec<(usize, f64)>),
}

pub fn parse_order(s: &str) -> Result<Order, String> {
    let t = s.trim();
    let kind = match t {
        "" | "default" => OrderKind::Default,
        "angle" => OrderKind::Angle(false),
        "-angle" => OrderKind::Angle(true),
        _ => {
            let mut axes = vec![];
            let mut sign = 1.0;
            for ch in t.chars() {
                match ch {
                    '-' => sign = -1.0,
                    '+' => sign = 1.0,
                    'x' | 'y' | 'z' => {
                        axes.push(((ch as u8 - b'x') as usize, sign));
                        sign = 1.0;
                    }
                    _ => {
                        return Err(format!(
                            "unknown order '{s}' (angle, -angle, x, -x, y, z, xz, x-z...)"
                        ));
                    }
                }
            }
            if axes.is_empty() {
                return Err(format!("order '{s}': no axis"));
            }
            OrderKind::Axes(axes)
        }
    };
    Ok(Order {
        text: if kind == OrderKind::Default {
            "x,z,y (default)".into()
        } else {
            t.to_string()
        },
        kind,
    })
}

/// Integer rank of each value: sorted values closer than `tol` share the same rank
/// (stable sort key, robust to numerical noise).
pub(super) fn axis_ranks(vals: &[f64], tol: f64) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut out = vec![0.0; vals.len()];
    let mut rank = 0.0;
    for w in 0..idx.len() {
        if w > 0 && vals[idx[w]] - vals[idx[w - 1]] > tol {
            rank += 1.0;
        }
        out[idx[w]] = rank;
    }
    out
}

/// Index of each instance by `order`, after grouping instances whose centres are closer than
/// `group` metres in XZ (single linkage). Returns (index per instance, number of groups);
/// without grouping, each instance is its own group.
pub fn instance_indices(centers: &[[f32; 3]], order: &Order, group: f32) -> (Vec<usize>, usize) {
    let n = centers.len();
    // --- groups (union-find)
    let mut parent: Vec<usize> = (0..n).collect();
    use crate::util::uf_find as find;
    if group > 0.0 {
        let g2 = (group as f64).powi(2);
        for i in 0..n {
            for j in 0..i {
                let (dx, dz) = (
                    (centers[i][0] - centers[j][0]) as f64,
                    (centers[i][2] - centers[j][2]) as f64,
                );
                if dx * dx + dz * dz <= g2 {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let mut gid = vec![usize::MAX; n];
    let mut gof = vec![0usize; n];
    let mut sums: Vec<([f64; 3], f64)> = vec![];
    for i in 0..n {
        let r = find(&mut parent, i);
        if gid[r] == usize::MAX {
            gid[r] = sums.len();
            sums.push(([0.0; 3], 0.0));
        }
        gof[i] = gid[r];
        let s = &mut sums[gid[r]];
        for (acc, c) in s.0.iter_mut().zip(centers[i]) {
            *acc += c as f64;
        }
        s.1 += 1.0;
    }
    let gc: Vec<[f64; 3]> = sums
        .iter()
        .map(|(s, c)| [s[0] / c, s[1] / c, s[2] / c])
        .collect();
    let ng = gc.len();
    // --- sort keys
    let mut diag = 0.0f64;
    for d in 0..3 {
        let (lo, hi) = gc
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), c| (l.min(c[d]), h.max(c[d])));
        if ng > 0 {
            diag += (hi - lo).powi(2);
        }
    }
    let tol = (1e-3 * diag.sqrt()).max(1e-5);
    let ranks: Vec<Vec<f64>> = (0..3)
        .map(|d| axis_ranks(&gc.iter().map(|c| c[d]).collect::<Vec<_>>(), tol))
        .collect();
    let mut keys: Vec<Vec<f64>> = vec![vec![]; ng];
    match &order.kind {
        OrderKind::Default => {}
        OrderKind::Angle(cw) => {
            let (cx, cz) = gc.iter().fold((0.0, 0.0), |(x, z), c| {
                (x + c[0] / ng as f64, z + c[2] / ng as f64)
            });
            for (k, c) in keys.iter_mut().zip(&gc) {
                let dz = if *cw { c[2] - cz } else { cz - c[2] };
                // small margin: an instance exactly on +X keeps index 0
                k.push((dz.atan2(c[0] - cx) + 1e-4).rem_euclid(std::f64::consts::TAU));
            }
        }
        OrderKind::Axes(axes) => {
            for (g, k) in keys.iter_mut().enumerate() {
                k.extend(axes.iter().rev().map(|&(a, sg)| sg * ranks[a][g]));
            }
        }
    }
    for (g, k) in keys.iter_mut().enumerate() {
        k.extend([ranks[0][g], ranks[2][g], ranks[1][g]]);
    }
    let mut sorted: Vec<usize> = (0..ng).collect();
    sorted.sort_by(|&a, &b| {
        keys[a]
            .iter()
            .zip(&keys[b])
            .map(|(x, y)| x.total_cmp(y))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut index = vec![0usize; ng];
    for (i, &g) in sorted.iter().enumerate() {
        index[g] = i;
    }
    (gof.iter().map(|&g| index[g]).collect(), ng)
}
