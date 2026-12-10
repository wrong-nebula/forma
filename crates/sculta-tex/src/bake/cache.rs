//! Persistent bake cache: the 8-bit maps of a rendered texture cell, on disk, keyed by the
//! compiled program (sources, parameters and seed all fold into it), the size, the
//! antialiasing, the extension outputs kept and the engine build. A second export or preview
//! of an unchanged `.ftex` reads its maps back instead of rendering them again.
//!
//! The cached values are what the atlas keeps of a render (the same 8-bit quantisation, the
//! same normals), so a cached bake writes the same bytes as a fresh one.
use super::charts::border_average;
use super::encode::q8;
use super::extras::q_extra;
use crate::output::{self, Images};
use crate::Compiled;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A rendered cell as the atlas keeps it: 3 bytes per pixel for colour, ORM, normal and each
/// extension output; 1 for alpha; emitted colour as floats (it may exceed 1).
pub(super) struct Cell {
    pub(super) res: u32,
    pub(super) base: Vec<u8>,
    pub(super) orm: Vec<u8>,
    pub(super) nrm: Vec<u8>,
    pub(super) alpha: Option<Vec<u8>>,
    pub(super) emit: Option<Vec<f32>>,
    pub(super) extra: Vec<(usize, Vec<u8>)>,
    /// Border average (colour, roughness, metalness): the edge swatch of the cell.
    pub(super) swatch: ([f32; 3], f32, f32),
    /// Smallest text drawn, as a fraction of the image side.
    pub(super) text: Option<f32>,
}

impl Cell {
    fn from_render(c: &Compiled, img: &Images, xs: &[usize]) -> Cell {
        let n = output::normals(img);
        let px = img.base.len();
        let mut base = Vec::with_capacity(px * 3);
        let mut orm = Vec::with_capacity(px * 3);
        let mut nrm = Vec::with_capacity(px * 3);
        for (s, v) in n.iter().enumerate().take(px) {
            let b = img.base[s];
            base.extend_from_slice(&[q8(b[0]), q8(b[1]), q8(b[2])]);
            orm.extend_from_slice(&[255, q8(img.rough[s]), q8(img.metal[s])]);
            nrm.extend_from_slice(&[
                q8(v[0] * 0.5 + 0.5),
                q8(v[1] * 0.5 + 0.5),
                q8(v[2] * 0.5 + 0.5),
            ]);
        }
        let extra = xs
            .iter()
            .map(|&i| {
                let plane = img.extras.iter().find(|x| x.0 == i);
                let d = crate::EXTRAS[i].default;
                let v = (0..px)
                    .flat_map(|s| q_extra(i, plane.map_or([d; 3], |x| x.1[s])))
                    .collect();
                (i, v)
            })
            .collect();
        Cell {
            res: img.res,
            base,
            orm,
            nrm,
            alpha: img
                .alpha
                .as_ref()
                .map(|a| a.iter().map(|&v| q8(v)).collect()),
            emit: img
                .emit
                .as_ref()
                .map(|e| e.iter().flatten().copied().collect()),
            extra,
            swatch: border_average(img),
            text: c.text_px(1),
        }
    }

    fn write(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        put_u32(w, self.res)?;
        for x in [&self.base, &self.orm, &self.nrm] {
            put_bytes(w, x)?;
        }
        put_opt(w, self.alpha.as_deref())?;
        match &self.emit {
            None => w.write_all(&[0])?,
            Some(e) => {
                w.write_all(&[1])?;
                put_u32(w, e.len() as u32)?;
                for v in e {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        put_u32(w, self.extra.len() as u32)?;
        for (i, p) in &self.extra {
            put_u32(w, *i as u32)?;
            put_bytes(w, p)?;
        }
        let (c, r, m) = self.swatch;
        for v in [c[0], c[1], c[2], r, m, self.text.unwrap_or(f32::INFINITY)] {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    fn read(r: &mut impl Read) -> std::io::Result<Cell> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let res = get_u32(r)?;
        let (base, orm, nrm) = (get_bytes(r)?, get_bytes(r)?, get_bytes(r)?);
        let alpha = get_opt(r)?;
        let emit = match get_u8(r)? {
            0 => None,
            _ => {
                let n = get_u32(r)? as usize;
                Some((0..n).map(|_| get_f32(r)).collect::<Result<_, _>>()?)
            }
        };
        let n = get_u32(r)? as usize;
        let mut extra = Vec::with_capacity(n);
        for _ in 0..n {
            extra.push((get_u32(r)? as usize, get_bytes(r)?));
        }
        let mut f = [0f32; 6];
        for v in &mut f {
            *v = get_f32(r)?;
        }
        let px = (res as usize).pow(2);
        if base.len() != px * 3 || orm.len() != px * 3 || nrm.len() != px * 3 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        Ok(Cell {
            res,
            base,
            orm,
            nrm,
            alpha,
            emit,
            extra,
            swatch: ([f[0], f[1], f[2]], f[3], f[4]),
            text: f[5].is_finite().then_some(f[5]),
        })
    }
}

const MAGIC: &[u8; 8] = b"SCTXC001";

fn put_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_bytes(w: &mut impl Write, b: &[u8]) -> std::io::Result<()> {
    put_u32(w, b.len() as u32)?;
    w.write_all(b)
}
fn put_opt(w: &mut impl Write, b: Option<&[u8]>) -> std::io::Result<()> {
    match b {
        None => w.write_all(&[0]),
        Some(b) => {
            w.write_all(&[1])?;
            put_bytes(w, b)
        }
    }
}
fn get_u8(r: &mut impl Read) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn get_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn get_f32(r: &mut impl Read) -> std::io::Result<f32> {
    Ok(f32::from_bits(get_u32(r)?))
}
fn get_bytes(r: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let n = get_u32(r)? as usize;
    // a cell is at most 4096 x 4096 x 3 bytes
    if n > 4096 * 4096 * 3 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn get_opt(r: &mut impl Read) -> std::io::Result<Option<Vec<u8>>> {
    Ok(match get_u8(r)? {
        0 => None,
        _ => Some(get_bytes(r)?),
    })
}

/// Identity of the running engine build: a rebuilt binary never reads an older cache.
fn build_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let exe = std::env::current_exe().ok();
        let meta = exe.as_ref().and_then(|e| std::fs::metadata(e).ok());
        let stamp = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        format!(
            "{}:{}:{stamp}",
            env!("CARGO_PKG_VERSION"),
            meta.map_or(0, |m| m.len())
        )
    })
}

fn key(c: &Compiled, size: u32, aa: u32, xs: &[usize]) -> String {
    let text = c.render_key();
    let h = |salt: u64| {
        let mut s = std::collections::hash_map::DefaultHasher::new();
        salt.hash(&mut s);
        (build_id(), &text, size, aa, xs).hash(&mut s);
        s.finish()
    };
    format!("{:016x}{:016x}", h(0x5c17), h(0xa11ce))
}

/// The cell of `c` at `size`: read from `dir` when a previous bake stored it, else rendered
/// (and stored). Records the text size the render found in `c` either way.
pub(super) fn cell(c: &Compiled, size: u32, aa: u32, xs: &[usize], dir: Option<&Path>) -> Cell {
    let path = dir.map(|d| d.join(format!("{}.cell", key(c, size, aa, xs))));
    if let Some(p) = &path {
        if let Some(cell) = load(p).filter(|x| x.res == size) {
            if let Some(t) = cell.text {
                c.record_text(t);
            }
            return cell;
        }
    }
    let img = crate::render(c, size, aa);
    let cell = Cell::from_render(c, &img, xs);
    if let Some(p) = &path {
        // a cache that cannot be written only costs the next bake its time
        let _ = store(p, &cell);
    }
    cell
}

fn load(p: &Path) -> Option<Cell> {
    let z = std::fs::read(p).ok()?;
    let data = crate::codec::deflate::unzlib(&z, z.len() * 3).ok()?;
    let cell = Cell::read(&mut &data[..]).ok()?;
    // refresh the age: pruning removes the cells not used for longest
    let _ = std::fs::File::options()
        .append(true)
        .open(p)
        .and_then(|f| f.set_modified(std::time::SystemTime::now()));
    Some(cell)
}

fn store(p: &Path, cell: &Cell) -> std::io::Result<()> {
    let dir = p.parent().ok_or(std::io::ErrorKind::NotFound)?;
    std::fs::create_dir_all(dir)?;
    // write then rename: a concurrent bake never reads a half-written cell
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    let mut data = Vec::new();
    cell.write(&mut data)?;
    std::fs::write(&tmp, crate::codec::deflate::zlib(&data))?;
    std::fs::rename(&tmp, p)?;
    prune(dir, CACHE_MAX_BYTES);
    Ok(())
}

/// Largest size of the cache directory; past it the least recently used cells go.
pub const CACHE_MAX_BYTES: u64 = 1 << 30;

fn prune(dir: &Path, max: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "cell"))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    if total <= max {
        return;
    }
    files.sort();
    for (_, len, p) in files {
        if total <= max * 3 / 4 {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= len;
        }
    }
}

/// Default cache directory: `SCULTA_TEX_CACHE` (a path, or `off`), else the user cache
/// directory (`$XDG_CACHE_HOME`, `~/Library/Caches` on macOS, `~/.cache`) under `sculta/tex`.
pub fn default_dir() -> Option<PathBuf> {
    match std::env::var("SCULTA_TEX_CACHE") {
        Ok(v) if matches!(v.trim(), "off" | "0" | "no" | "false" | "") => return None,
        Ok(v) => return Some(PathBuf::from(v.trim())),
        Err(_) => {}
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            let home = PathBuf::from(std::env::var_os("HOME")?);
            Some(if cfg!(target_os = "macos") {
                home.join("Library/Caches")
            } else {
                home.join(".cache")
            })
        })?;
    Some(base.join("sculta").join("tex"))
}
