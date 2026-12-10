//! Atlas grid: image size, cell size and which cell each chart takes.

/// Largest image side of a baked material (Apple Quick Look / RealityKit and most mobile GPUs).
pub const MAX_IMAGE: u32 = 4096;

/// Atlas of `cols` x `rows` square cells for a requested cell size `size`: returns
/// `(content px, cell px, width, height)`, width and height powers of two at most `max`. Each cell
/// is its content plus a `pad` margin; when the cell can be exactly the power of two
/// (content = cell - 2 pad, from 128 px), the smaller atlas wins, ties to the larger content. The
/// cell size is halved until the atlas fits; `None` when even 16 px cells do not fit.
pub(super) fn atlas_grid(
    cols: u32,
    rows: u32,
    size: u32,
    pad: u32,
    max: u32,
) -> Option<(u32, u32, u32, u32)> {
    let mut s = size.max(16).next_power_of_two();
    loop {
        let mut best: Option<(u64, u32, u32, u32, u32)> = None;
        for (content, cell) in [(s, s + 2 * pad), (s.saturating_sub(2 * pad), s)] {
            if content < 16 || (cell == s && s < 128) {
                continue;
            }
            let (w, h) = (
                (cols * cell).next_power_of_two(),
                (rows * cell).next_power_of_two(),
            );
            if w > max || h > max {
                continue;
            }
            let area = w as u64 * h as u64;
            if best.is_none_or(|b| area < b.0 || (area == b.0 && content > b.1)) {
                best = Some((area, content, cell, w, h));
            }
        }
        if let Some((_, content, cell, w, h)) = best {
            return Some((content, cell, w, h));
        }
        if s <= 16 {
            return None;
        }
        s /= 2;
    }
}

/// Grid `(cols, rows)` of an atlas of `n` cells: as square as possible.
pub(super) fn grid_of(n: usize) -> (u32, u32) {
    let cols = (n as f32).sqrt().ceil().max(1.0) as u32;
    (cols, (n as u32).div_ceil(cols).max(1))
}

/// Cells of the charts that fit an atlas of sides at most `max` (cells of 16 px at least): plans
/// with [`plan_cells`]; when the cells do not fit, drops the split by aspect, then by face, then
/// folds the variants modulo the largest count that fits. Returns (cell per chart, cells,
/// by_face, by_aspect, variants kept when folded).
pub(super) type FitPlan = (Vec<usize>, Vec<(usize, u8, f32)>, bool, bool, Option<usize>);
pub(super) fn fit_cells(
    charts: &[(usize, u8, f32)],
    n_var: usize,
    mut by_face: bool,
    mut by_aspect: bool,
    pad: u32,
    max: u32,
) -> FitPlan {
    let fits = |n: usize| {
        let (c, r) = grid_of(n);
        atlas_grid(c, r, 16, pad, max).is_some()
    };
    loop {
        let (of, cells) = plan_cells(charts, n_var, by_face, by_aspect);
        if fits(cells.len()) {
            return (of, cells, by_face, by_aspect, None);
        }
        if by_aspect {
            by_aspect = false;
        } else if by_face {
            by_face = false;
        } else {
            break;
        }
    }
    let side = (max / (16 + 2 * pad)).max(1) as usize;
    let mut cap = (side * side).min(n_var.max(1));
    while cap > 1 && !fits(cap) {
        cap -= 1;
    }
    let folded: Vec<(usize, u8, f32)> = charts.iter().map(|&(v, k, a)| (v % cap, k, a)).collect();
    let (of, cells) = plan_cells(&folded, cap, false, false);
    (of, cells, false, false, Some(cap))
}

/// Power of two nearest above `size`, at most the largest power of two <= `max`.
pub(super) fn pot_size(size: u32, max: u32) -> u32 {
    let cap = 1u32 << (31 - max.max(1).leading_zeros());
    size.max(1).next_power_of_two().min(cap)
}

/// Atlas cell `(variant, face kind, aspect)` of each chart, given `(variant, face kind, aspect)`
/// per chart. Plain `.ftex`: one cell per variant. With `by_face` the charts of a variant are
/// split by face kind; with `by_aspect`, by aspect too: clusters of aspects within 15 % take
/// their median (so the front, side and top of a box each get theirs); past [`MAX_ASPECTS`]
/// clusters the tolerance widens until they fit, so every format keeps a close aspect. Only cells that occur are listed. Returns (cell per chart, cells).
/// Most aspect clusters per (variant, face kind).
pub(super) const MAX_ASPECTS: usize = 16;
pub(super) type CellPlan = (Vec<usize>, Vec<(usize, u8, f32)>);
pub(super) fn plan_cells(
    charts: &[(usize, u8, f32)],
    n_var: usize,
    by_face: bool,
    by_aspect: bool,
) -> CellPlan {
    if !by_face && !by_aspect {
        return (
            charts.iter().map(|c| c.0).collect(),
            (0..n_var).map(|v| (v, 1, 1.0)).collect(),
        );
    }
    let mut groups: std::collections::BTreeMap<(usize, u8), Vec<(f32, usize)>> = Default::default();
    for (i, &(v, kind, a)) in charts.iter().enumerate() {
        let a = if a.is_finite() && a > 0.0 { a } else { 1.0 };
        groups
            .entry((v, if by_face { kind } else { 1 }))
            .or_default()
            .push((a, i));
    }
    let (mut cell_of, mut cells) = (vec![0; charts.len()], vec![]);
    for ((v, kind), mut g) in groups {
        g.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut starts = vec![0];
        if by_aspect {
            // widen the clusters until there are at most MAX_ASPECTS of them
            let mut tol = 1.15f32;
            loop {
                starts = vec![0];
                for i in 1..g.len() {
                    if g[i].0 > g[starts[starts.len() - 1]].0 * tol {
                        starts.push(i);
                    }
                }
                if starts.len() <= MAX_ASPECTS {
                    break;
                }
                tol *= 1.15;
            }
        }
        for (k, &lo) in starts.iter().enumerate() {
            let hi = starts.get(k + 1).copied().unwrap_or(g.len());
            for &(_, i) in &g[lo..hi] {
                cell_of[i] = cells.len();
            }
            cells.push((v, kind, if by_aspect { g[(lo + hi) / 2].0 } else { 1.0 }));
        }
    }
    (cell_of, cells)
}
