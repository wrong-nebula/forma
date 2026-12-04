//! Texture image codecs: decode embedded PNG/JPEG/WebP to RGBA8, downscale, and re-encode.
//!
//! Decoding needs the `textures` feature (pure Rust). Lossy WebP encoding needs `webp-lossy`
//! (libwebp); without it WebP output is lossless.

use crate::mesh::{PolyMesh, Texture};
use std::collections::HashMap;
use std::sync::Arc;

/// An 8-bit RGBA image.
#[derive(Debug, Clone)]
pub struct Rgba {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}

impl Rgba {
    /// Bilinear sample with wrap-around (glTF default `REPEAT`); returns linear-ish 0..1 RGBA.
    pub fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        let (w, h) = (self.w as i64, self.h as i64);
        let fx = (u - u.floor()) * self.w as f32 - 0.5;
        let fy = (v - v.floor()) * self.h as f32 - 0.5;
        let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let at = |x: i64, y: i64| -> [f32; 4] {
            let (x, y) = (x.rem_euclid(w) as usize, y.rem_euclid(h) as usize);
            let o = (y * self.w as usize + x) * 4;
            let p = &self.px[o..o + 4];
            [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]
        };
        let (a, b, c, d) = (at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1));
        let mut out = [0.0; 4];
        for k in 0..4 {
            let top = a[k] + (b[k] - a[k]) * tx;
            let bot = c[k] + (d[k] - c[k]) * tx;
            out[k] = (top + (bot - top) * ty) / 255.0;
        }
        out
    }
}

/// Largest decoded texture accepted (RGBA8 bytes), checked from the header before allocating.
pub const MAX_DECODED_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(feature = "textures")]
fn check_dims(w: u64, h: u64) -> Result<(), String> {
    match w.checked_mul(h).and_then(|n| n.checked_mul(4)) {
        Some(n) if n > 0 && n <= MAX_DECODED_BYTES => Ok(()),
        _ => Err(format!("texture {w}x{h} exceeds the {} MB decode budget", MAX_DECODED_BYTES >> 20)),
    }
}

/// Decode a texture's encoded bytes to RGBA8.
#[cfg(feature = "textures")]
pub fn decode(tex: &Texture) -> Result<Rgba, String> {
    decode_bytes(&tex.data, &tex.mime)
}

#[cfg(feature = "textures")]
fn decode_bytes(bytes: &[u8], mime: &str) -> Result<Rgba, String> {
    let mime = if mime.starts_with("image/") { mime } else { crate::import::sniff_image_mime(bytes) };
    match mime {
        "image/png" => {
            let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
            dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = dec.read_info().map_err(|e| format!("PNG decode: {e}"))?;
            check_dims(reader.info().width as u64, reader.info().height as u64)?;
            let mut buf = vec![0u8; reader.output_buffer_size().ok_or("PNG too large")?];
            let info = reader.next_frame(&mut buf).map_err(|e| format!("PNG decode: {e}"))?;
            let n = (info.width * info.height) as usize;
            let px = match info.color_type {
                png::ColorType::Rgba => buf[..n * 4].to_vec(),
                png::ColorType::Rgb => buf[..n * 3].chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
                png::ColorType::GrayscaleAlpha => buf[..n * 2].chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
                png::ColorType::Grayscale => buf[..n].iter().flat_map(|&g| [g, g, g, 255]).collect(),
                png::ColorType::Indexed => return Err("PNG palette was not expanded".into()),
            };
            Ok(Rgba { w: info.width, h: info.height, px })
        }
        "image/jpeg" => {
            use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
            let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
            let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
            dec.decode_headers().map_err(|e| format!("JPEG decode: {e:?}"))?;
            let (hw, hh) = dec.dimensions().ok_or("JPEG decode: missing dimensions")?;
            check_dims(hw as u64, hh as u64)?;
            let px = dec.decode().map_err(|e| format!("JPEG decode: {e:?}"))?;
            let (w, h) = dec.dimensions().ok_or("JPEG decode: missing dimensions")?;
            Ok(Rgba { w: w as u32, h: h as u32, px })
        }
        "image/webp" => {
            let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| format!("WebP decode: {e}"))?;
            let (w, h) = dec.dimensions();
            check_dims(w as u64, h as u64)?;
            let alpha = dec.has_alpha();
            let mut buf = vec![0u8; dec.output_buffer_size().ok_or("WebP too large")?];
            dec.read_image(&mut buf).map_err(|e| format!("WebP decode: {e}"))?;
            let px = if alpha { buf } else { buf.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect() };
            Ok(Rgba { w, h, px })
        }
        other => Err(format!("unsupported texture type '{other}'")),
    }
}

#[cfg(not(feature = "textures"))]
pub fn decode(_tex: &Texture) -> Result<Rgba, String> {
    Err("texture decoding requires the `textures` feature".into())
}

/// Area-average downscale so the longer side is at most `max` (never upscales).
pub fn downscale(img: &Rgba, max: u32) -> Rgba {
    let long = img.w.max(img.h);
    if long <= max || max == 0 {
        return img.clone();
    }
    let s = max as f64 / long as f64;
    let (nw, nh) = (((img.w as f64 * s).round() as u32).max(1), ((img.h as f64 * s).round() as u32).max(1));
    let (sx, sy) = (img.w as f64 / nw as f64, img.h as f64 / nh as f64);
    let mut px = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
        for x in 0..nw {
            let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
            let mut acc = [0.0f64; 4];
            let mut wsum = 0.0;
            for iy in (y0.floor() as u32)..(y1.ceil() as u32).min(img.h) {
                let wy = (y1.min(iy as f64 + 1.0) - y0.max(iy as f64)).max(0.0);
                for ix in (x0.floor() as u32)..(x1.ceil() as u32).min(img.w) {
                    let wx = (x1.min(ix as f64 + 1.0) - x0.max(ix as f64)).max(0.0);
                    let w = wx * wy;
                    let o = ((iy * img.w + ix) * 4) as usize;
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a += img.px[o + k] as f64 * w;
                    }
                    wsum += w;
                }
            }
            let o = ((y * nw + x) * 4) as usize;
            for k in 0..4 {
                px[o + k] = (acc[k] / wsum.max(1e-12)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Rgba { w: nw, h: nh, px }
}

/// Encode RGBA8 as `image/webp` (lossy at `quality` 0..100 with `webp-lossy`, else lossless) or `image/png`.
#[cfg(feature = "textures")]
pub fn encode(img: &Rgba, mime: &str, quality: f32) -> Result<Vec<u8>, String> {
    let opaque = img.px.chunks_exact(4).all(|p| p[3] == 255);
    match mime {
        "image/webp" => {
            #[cfg(feature = "webp-lossy")]
            {
                let mem = if opaque {
                    let rgb: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
                    webp::Encoder::from_rgb(&rgb, img.w, img.h).encode(quality.clamp(0.0, 100.0))
                } else {
                    webp::Encoder::from_rgba(&img.px, img.w, img.h).encode(quality.clamp(0.0, 100.0))
                };
                Ok(mem.to_vec())
            }
            #[cfg(not(feature = "webp-lossy"))]
            {
                let _ = quality;
                let mut out = Vec::new();
                let (data, ct) = if opaque {
                    (img.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(), image_webp::ColorType::Rgb8)
                } else {
                    (img.px.clone(), image_webp::ColorType::Rgba8)
                };
                image_webp::WebPEncoder::new(&mut out)
                    .encode(&data, img.w, img.h, ct)
                    .map_err(|e| format!("WebP encode: {e}"))?;
                Ok(out)
            }
        }
        "image/png" => Ok(encode_png(img)),
        "image/jpeg" => {
            if !opaque {
                return Err("JPEG has no alpha channel and this texture is transparent (use png or webp)".into());
            }
            let rgb: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            let (w, h) = (u16::try_from(img.w), u16::try_from(img.h));
            let (Ok(w), Ok(h)) = (w, h) else { return Err(format!("JPEG is limited to 65535 px per side, texture is {}x{}", img.w, img.h)) };
            let mut out = Vec::new();
            jpeg_encoder::Encoder::new(&mut out, quality.clamp(1.0, 100.0) as u8)
                .encode(&rgb, w, h, jpeg_encoder::ColorType::Rgb)
                .map_err(|e| format!("JPEG encode: {e}"))?;
            Ok(out)
        }
        other => Err(format!("cannot encode texture as '{other}' (use webp, png or jpeg)")),
    }
}

#[cfg(feature = "textures")]
fn encode_png(img: &Rgba) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, img.w, img.h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().expect("PNG header to Vec");
        wr.write_image_data(&img.px).expect("PNG data to Vec");
    }
    out
}

#[cfg(not(feature = "textures"))]
pub fn encode(_img: &Rgba, _mime: &str, _quality: f32) -> Result<Vec<u8>, String> {
    Err("texture encoding requires the `textures` feature".into())
}

/// Resize every texture on `mesh` whose longer side exceeds `max` (shared images are processed once).
/// `format` forces re-encoding to `webp`/`png`/`jpeg`; `None` keeps each image's format (JPEG becomes WebP).
/// Returns how many images were re-encoded.
pub fn resize_mesh_textures(mesh: &mut PolyMesh, max: u32, format: Option<&str>, quality: f32) -> Result<usize, String> {
    let target_mime = match format {
        None => None,
        Some("webp") => Some("image/webp"),
        Some("png") => Some("image/png"),
        Some("jpeg" | "jpg") => Some("image/jpeg"),
        Some(other) => return Err(format!("unknown texture format '{other}' (webp|png|jpeg)")),
    };
    let mut done: HashMap<usize, Option<Texture>> = HashMap::new();
    let mut changed = 0usize;
    for mat in &mut mesh.materials {
        for slot in [&mut mat.base_color_tex, &mut mat.emissive_tex] {
            let Some(tex) = slot.as_ref() else { continue };
            let key = Arc::as_ptr(&tex.data) as usize;
            if let std::collections::hash_map::Entry::Vacant(slot_entry) = done.entry(key) {
                let img = decode(tex)?;
                let out_mime = target_mime.unwrap_or(if tex.mime == "image/png" { "image/png" } else { "image/webp" });
                let needs = img.w.max(img.h) > max || out_mime != tex.mime;
                let replacement = if needs {
                    let small = downscale(&img, max);
                    let bytes = encode(&small, out_mime, quality)?;
                    changed += 1;
                    Some(Texture { name: tex.name.clone(), mime: out_mime.to_string(), data: Arc::new(bytes) })
                } else {
                    None
                };
                slot_entry.insert(replacement);
            }
            if let Some(Some(new_tex)) = done.get(&key) {
                *slot = Some(new_tex.clone());
            }
        }
    }
    Ok(changed)
}
