//! PNG (8-bit, or 16-bit grey; not interlaced) writer and reader over [`super::deflate`].

use super::deflate::{crc32, unzlib, zlib};

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

/// Pixel layout of an image to write.
pub(crate) enum Color<'a> {
    Gray,
    /// 16-bit grey, 2 bytes per pixel, big-endian.
    Gray16,
    Rgb,
    Rgba,
    /// One byte per pixel indexing `plte` (RGB triples); `trns` gives the alphas of the first
    /// entries.
    Indexed {
        plte: &'a [u8],
        trns: &'a [u8],
    },
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    out.extend(tag);
    out.extend(data);
    out.extend(crc32(crc32(0, tag), data).to_be_bytes());
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = (
        (p - a as i16).abs(),
        (p - b as i16).abs(),
        (p - c as i16).abs(),
    );
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Filters a row (`prev` the row above, zeros for the first) into `out` with filter `f`.
fn filter(f: u8, row: &[u8], prev: &[u8], bpp: usize, out: &mut Vec<u8>) {
    out.push(f);
    for x in 0..row.len() {
        let a = if x >= bpp { row[x - bpp] } else { 0 };
        let c = if x >= bpp { prev[x - bpp] } else { 0 };
        let b = prev[x];
        out.push(row[x].wrapping_sub(match f {
            0 => 0,
            1 => a,
            2 => b,
            3 => ((a as u16 + b as u16) / 2) as u8,
            _ => paeth(a, b, c),
        }));
    }
}

/// PNG file of a `w`×`h` image; `data` holds the rows, top first, in the layout of `color`.
pub(crate) fn encode(w: u32, h: u32, color: Color, data: &[u8]) -> Result<Vec<u8>, String> {
    let (ct, bpp, depth) = match color {
        Color::Gray => (0, 1, 8),
        Color::Gray16 => (0, 2, 16),
        Color::Rgb => (2, 3, 8),
        Color::Rgba => (6, 4, 8),
        Color::Indexed { .. } => (3, 1, 8),
    };
    let stride = w as usize * bpp;
    if w == 0 || h == 0 || data.len() != stride * h as usize {
        return Err("png: zero dimensions or data size mismatch".into());
    }
    // filter per row: the one with the smallest sum of absolute differences
    let zero = vec![0u8; stride];
    // rows filtered in parallel (each reads only the row above in the source)
    let raw = crate::par::map(h as usize, |y| {
        let row = &data[y * stride..(y + 1) * stride];
        let prev = if y == 0 {
            &zero[..]
        } else {
            &data[(y - 1) * stride..y * stride]
        };
        let mut tmp = Vec::with_capacity(stride + 1);
        let mut best = (u64::MAX, 0);
        for f in 0..5 {
            tmp.clear();
            filter(f, row, prev, bpp, &mut tmp);
            let cost: u64 = tmp[1..]
                .iter()
                .map(|&v| (v as i8).unsigned_abs() as u64)
                .sum();
            if cost < best.0 {
                best = (cost, f);
            }
        }
        tmp.clear();
        filter(best.1, row, prev, bpp, &mut tmp);
        tmp
    })
    .concat();
    let mut out = SIGNATURE.to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([depth, ct, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    if let Color::Indexed { plte, trns } = color {
        chunk(&mut out, b"PLTE", plte);
        if !trns.is_empty() {
            chunk(&mut out, b"tRNS", trns);
        }
    }
    chunk(&mut out, b"IDAT", &zlib(&raw));
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Width, height and colour type (0 grey, 2 RGB, 3 palette, 4 grey + alpha, 6 RGBA) of a PNG.
#[cfg(test)]
pub(crate) fn header(bytes: &[u8]) -> Option<(u32, u32, u8)> {
    let d = bytes
        .get(16..26)
        .filter(|_| bytes.starts_with(&SIGNATURE))?;
    let be = |s: &[u8]| u32::from_be_bytes([s[0], s[1], s[2], s[3]]);
    Some((be(&d[0..4]), be(&d[4..8]), d[9]))
}

/// The PNG has a chunk of type `tag`.
#[cfg(test)]
pub(crate) fn has_chunk(bytes: &[u8], tag: &[u8; 4]) -> bool {
    let mut pos = 8;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        if &bytes[pos + 4..pos + 8] == tag {
            return true;
        }
        pos += 12 + len as usize;
    }
    false
}

/// Pixels of a PNG as RGBA8: grey, grey + alpha, RGB, RGBA (8 or 16 bits, cut to 8) and
/// palette images (with `tRNS` alphas), not interlaced.
pub(crate) fn decode(bytes: &[u8]) -> Result<(usize, usize, Vec<[u8; 4]>), String> {
    if !bytes.starts_with(&SIGNATURE) {
        return Err("png: bad signature".into());
    }
    let (mut w, mut h, mut depth, mut ct) = (0usize, 0usize, 0u8, 0u8);
    let (mut plte, mut trns, mut idat) = (&[][..], &[][..], Vec::new());
    let mut pos = 8;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let tag = &bytes[pos + 4..pos + 8];
        let data = bytes
            .get(pos + 8..pos + 8 + len)
            .ok_or("png: chunk past the end of the file")?;
        let crc = &bytes[pos + 8 + len..(pos + 12 + len).min(bytes.len())];
        if crc != crc32(crc32(0, tag), data).to_be_bytes() {
            return Err(format!("png: bad CRC in {}", String::from_utf8_lossy(tag)));
        }
        match tag {
            b"IHDR" if len == 13 => {
                w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
                (depth, ct) = (data[8], data[9]);
                if data[12] != 0 {
                    return Err("png: interlaced images are not supported".into());
                }
            }
            b"PLTE" => plte = data,
            b"tRNS" => trns = data,
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    if w == 0 || h == 0 {
        return Err("png: missing IHDR".into());
    }
    let ch = match (ct, depth) {
        (0 | 3, 8) | (0, 16) => 1,
        (2, 8 | 16) => 3,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => {
            return Err(format!(
                "png: colour type {ct} at {depth} bits is not supported"
            ))
        }
    };
    let bpp = ch * depth as usize / 8;
    let stride = w.checked_mul(bpp).ok_or("png: image too large")?;
    let raw = unzlib(&idat, (stride + 1).saturating_mul(h))?;
    if raw.len() < (stride + 1) * h {
        return Err("png: missing image data".into());
    }
    let mut px = Vec::with_capacity(w * h);
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    for y in 0..h {
        let line = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let f = line[0];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] } else { 0 };
            let c = if x >= bpp { prev[x - bpp] } else { 0 };
            let b = prev[x];
            cur[x] = line[1 + x].wrapping_add(match f {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                4 => paeth(a, b, c),
                _ => return Err(format!("png: unknown filter {f}")),
            });
        }
        // 16-bit samples keep their high byte
        let step = depth as usize / 8;
        let s = |i: usize| cur[i * step];
        for (x, &index) in cur.iter().enumerate().take(w) {
            let k = x * ch;
            px.push(match ct {
                0 => [s(k), s(k), s(k), 255],
                2 => [s(k), s(k + 1), s(k + 2), 255],
                3 => {
                    let i = index as usize;
                    let c = plte
                        .get(i * 3..i * 3 + 3)
                        .ok_or("png: index outside the palette")?;
                    [c[0], c[1], c[2], trns.get(i).copied().unwrap_or(255)]
                }
                4 => [s(k), s(k), s(k), s(k + 1)],
                _ => [s(k), s(k + 1), s(k + 2), s(k + 3)],
            });
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok((w, h, px))
}

#[cfg(test)]
mod tests {
    use super::{decode, encode, Color};

    #[test]
    fn round_trips_every_layout() {
        let (w, h) = (37u32, 23u32);
        let n = (w * h) as usize;
        let byte = |i: usize, k: usize| ((i * 7 + k * 31) ^ (i / 37 * 13)) as u8;
        for (ch, color) in [(1, Color::Gray), (3, Color::Rgb), (4, Color::Rgba)] {
            let data: Vec<u8> = (0..n * ch).map(|i| byte(i / ch, i % ch)).collect();
            let (dw, dh, px) = decode(&encode(w, h, color, &data).unwrap()).unwrap();
            assert_eq!((dw, dh), (w as usize, h as usize));
            for (i, p) in px.iter().enumerate() {
                let want = match ch {
                    1 => [data[i]; 3]
                        .iter()
                        .copied()
                        .chain([255])
                        .collect::<Vec<_>>(),
                    3 => data[i * 3..i * 3 + 3]
                        .iter()
                        .copied()
                        .chain([255])
                        .collect(),
                    _ => data[i * 4..i * 4 + 4].to_vec(),
                };
                assert_eq!(&p[..], &want[..], "{ch} channels, pixel {i}");
            }
        }
        let plte: Vec<u8> = (0..16 * 3).map(|i| (i * 5) as u8).collect();
        let trns = [0, 128, 255];
        let idx: Vec<u8> = (0..n).map(|i| (i % 16) as u8).collect();
        let png = encode(
            w,
            h,
            Color::Indexed {
                plte: &plte,
                trns: &trns,
            },
            &idx,
        )
        .unwrap();
        let (_, _, px) = decode(&png).unwrap();
        for (i, p) in px.iter().enumerate() {
            let k = i % 16;
            let a = trns.get(k).copied().unwrap_or(255);
            assert_eq!(*p, [plte[k * 3], plte[k * 3 + 1], plte[k * 3 + 2], a]);
        }
    }

    #[test]
    fn reads_a_png_written_elsewhere_and_rejects_damage() {
        // 2×2 RGB built by hand, rows filtered None then Sub
        let mut raw = vec![];
        raw.extend([0, 255, 0, 0, 0, 255, 0]);
        raw.extend([1, 0, 0, 255, 255, 1, 1]);
        let mut png = super::SIGNATURE.to_vec();
        super::chunk(&mut png, b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0]);
        super::chunk(&mut png, b"IDAT", &super::zlib(&raw));
        super::chunk(&mut png, b"IEND", &[]);
        let (_, _, px) = decode(&png).unwrap();
        assert_eq!(
            px,
            [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 1, 0, 255]
            ]
        );
        let mut bad = png.clone();
        bad[20] ^= 1;
        assert!(decode(&bad).is_err());
        assert!(decode(b"not a png").is_err());
    }
}
