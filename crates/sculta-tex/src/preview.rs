//! Headless 3D preview of a GLB: software rasterizer (CPU, parallel rows) -> PNG.
//!
//! Purpose: visually check texturing (orientation, scale, seams) without a 3D engine.
//!
//! - perspective camera (35° vertical fov, or free with `View::LookAt`), full-frame
//!   z-buffer, `ss`×`ss` supersampling (2 by default) resolved with a Mitchell filter;
//! - perspective-correct UVs, trilinear textures (box-filtered mips) with
//!   REPEAT / CLAMP_TO_EDGE / MIRRORED_REPEAT read from the sampler;
//! - baseColorFactor × baseColorTexture (sRGB -> linear), ORM (G = roughness, B = metal,
//!   R = occlusion on ambient), tangent-space normal map (TANGENT.w = sign),
//!   widened roughness (Toksvig + curvature) against specular shimmer;
//! - PBR lighting: directional key light (Lambert + GGX) with a PCF shadow map,
//!   prefiltered procedural "studio" environment (split-sum: GGX radiance per roughness
//!   level, convolved irradiance, Karis env BRDF), screen AO + texture AO;
//! - shadow-catcher floor blended into the background (dark, light or environment);
//! - per-sample ACES (Hill) tone mapping, exposure in EV, dithered sRGB output;
//! - BLEND materials: a single transparent layer (the nearest) blended over the opaque one;
//! - every node instance is drawn (a mesh referenced by N nodes = N copies).
//!
//! Diagnostics: `SCULTA_PREVIEW_TIMING=1` prints pass durations, `SCULTA_PREVIEW_DEBUG=shadow`
//! or `=ao` replaces shading with key-light visibility or screen AO.
//!
//! - MASK materials: texels under `alphaCutoff` are cut out, from the view and the shadows;
//!
//! Limitations: TEXCOORD_0 and _1 only, no KHR_texture_transform, triangles only, no inter-object reflections (IBL only).
use crate::glb::{Glb, CLAMP_TO_EDGE, REPEAT};
use serde_json::Value;
use std::path::Path;

/// Viewpoint. The GLB is Y-up, in metres; the scene's "front" is +Z.
#[derive(Clone, Copy, Debug)]
pub enum View {
    /// Whole scene framed (bbox) in front-right 3/4: azimuth +28°, elevation 12°.
    Overview,
    /// Close-up: the camera looks at `target` from `dist` metres, slightly 3/4
    /// (azimuth +18°, elevation 8°).
    Closeup { target: [f32; 3], dist: f32 },
    /// Whole scene in front-left 3/4, looking further down: azimuth −35°, elevation 25°.
    Auto34,
    /// Free view: angles in degrees (azimuth 0 = front, positive = towards +X), `target`
    /// and `dist` optional (None = bbox centre / automatic framing).
    Orbit {
        azimuth: f32,
        elevation: f32,
        target: Option<[f32; 3]>,
        dist: Option<f32>,
    },
    /// Placed camera: eye and target in metres (Y-up world), vertical fov in degrees.
    LookAt {
        eye: [f32; 3],
        target: [f32; 3],
        fov: f32,
    },
}

const FOV_DEG: f32 = 35.0;

type V3 = [f32; 3];
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn vmul(a: V3, b: V3) -> V3 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}
fn norm(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 1e-20 {
        mul(a, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}
fn mix(a: V3, b: V3, t: f32) -> V3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
use sculta_core::export::{linear_to_srgb as lin_to_srgb, srgb_to_linear as srgb_to_lin};

// ---------------------------------------------------------------- textures

struct Tex {
    /// Mip chain: (width, height, RGBA f32 texels).
    mips: Vec<(usize, usize, Vec<[f32; 4]>)>,
    wrap: [u32; 2],
}

fn wrap_i(i: i64, n: usize, mode: u32) -> usize {
    let n = n as i64;
    (match mode {
        CLAMP_TO_EDGE => i.clamp(0, n - 1),
        33648 => {
            let p = i.rem_euclid(2 * n);
            if p < n {
                p
            } else {
                2 * n - 1 - p
            }
        }
        _ => i.rem_euclid(n),
    }) as usize
}

impl Tex {
    fn bilinear(&self, level: usize, u: f32, v: f32) -> [f32; 4] {
        let (w, h, px) = &self.mips[level];
        let x = u * *w as f32 - 0.5;
        let y = v * *h as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (xa, xb) = (
            wrap_i(x0 as i64, *w, self.wrap[0]),
            wrap_i(x0 as i64 + 1, *w, self.wrap[0]),
        );
        let (ya, yb) = (
            wrap_i(y0 as i64, *h, self.wrap[1]),
            wrap_i(y0 as i64 + 1, *h, self.wrap[1]),
        );
        let (a, b, c, d) = (
            px[ya * w + xa],
            px[ya * w + xb],
            px[yb * w + xa],
            px[yb * w + xb],
        );
        let mut o = [0.0; 4];
        for k in 0..4 {
            o[k] =
                (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy;
        }
        o
    }

    /// Trilinear. `du`, `dv`: UV derivatives per screen subpixel, in x and y.
    fn sample(&self, uv: [f32; 2], dx: [f32; 2], dy: [f32; 2]) -> [f32; 4] {
        if !(uv[0].is_finite() && uv[1].is_finite()) {
            return [1.0, 0.0, 1.0, 1.0];
        }
        let (w, h) = (self.mips[0].0 as f32, self.mips[0].1 as f32);
        let lx = (dx[0] * w).hypot(dx[1] * h);
        let ly = (dy[0] * w).hypot(dy[1] * h);
        let (hi, lo) = (lx.max(ly).max(1e-8), lx.min(ly).max(1e-8));
        // anisotropy tolerated up to 4x (3x3 supersampling absorbs the rest)
        let lod = hi
            .min(lo * 4.0)
            .log2()
            .clamp(0.0, (self.mips.len() - 1) as f32);
        let l0 = lod.floor() as usize;
        let f = lod - l0 as f32;
        let a = self.bilinear(l0, uv[0], uv[1]);
        if f < 1e-3 || l0 + 1 >= self.mips.len() {
            return a;
        }
        let b = self.bilinear(l0 + 1, uv[0], uv[1]);
        [
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f,
            a[3] + (b[3] - a[3]) * f,
        ]
    }
}

/// Decodes PNG or JPEG to RGBA8.
fn decode_image(bytes: &[u8]) -> Result<(usize, usize, Vec<[u8; 4]>), String> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        crate::codec::png::decode(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        crate::codec::jpeg::decode(bytes)
    } else {
        Err("image is neither PNG nor JPEG".into())
    }
}

fn build_tex(w: usize, h: usize, px: &[[u8; 4]], srgb: bool, wrap: [u32; 2]) -> Tex {
    let lut: Vec<f32> = (0..256)
        .map(|i| {
            if srgb {
                srgb_to_lin(i as f32 / 255.0)
            } else {
                i as f32 / 255.0
            }
        })
        .collect();
    let l0: Vec<[f32; 4]> = px
        .iter()
        .map(|p| {
            [
                lut[p[0] as usize],
                lut[p[1] as usize],
                lut[p[2] as usize],
                p[3] as f32 / 255.0,
            ]
        })
        .collect();
    let mut mips = vec![(w, h, l0)];
    loop {
        let (w, h, src) = mips.last().unwrap();
        let (w, h) = (*w, *h);
        if w == 1 && h == 1 {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut dst = Vec::with_capacity(nw * nh);
        for y in 0..nh {
            for x in 0..nw {
                let (x0, y0) = ((2 * x).min(w - 1), (2 * y).min(h - 1));
                let (x1, y1) = ((2 * x + 1).min(w - 1), (2 * y + 1).min(h - 1));
                let (a, b, c, d) = (
                    src[y0 * w + x0],
                    src[y0 * w + x1],
                    src[y1 * w + x0],
                    src[y1 * w + x1],
                );
                dst.push([0, 1, 2, 3].map(|k| (a[k] + b[k] + c[k] + d[k]) * 0.25));
            }
        }
        mips.push((nw, nh, dst));
    }
    Tex { mips, wrap }
}

// ---------------------------------------------------------------- scene

/// Texture used by a material: (texture index, UV set: 0 = TEXCOORD_0, 1 = TEXCOORD_1).
type TexUse = (usize, usize);

struct Mat {
    name: String,
    base: [f32; 4],
    metal: f32,
    rough: f32,
    emissive: V3,
    emissive_tex: Option<TexUse>,
    base_tex: Option<TexUse>,
    orm_tex: Option<TexUse>,
    normal_tex: Option<TexUse>,
    /// `KHR_texture_transform` scale of the normal map (a detail repeating on TEXCOORD_0).
    normal_uv: f32,
    /// `KHR_materials_emissive_strength`.
    emit_k: f32,
    /// `KHR_materials_unlit`.
    unlit: bool,
    occlusion: bool,
    normal_scale: f32,
    blend: bool,
    /// `alphaMode: MASK`: the alpha below which a texel is cut out.
    cutoff: Option<f32>,
    transmission: f32,
    ext: MatExt,
}

/// glTF material extensions the preview shades: clearcoat, specular/ior, sheen.
#[derive(Default)]
struct MatExt {
    coat: f32,
    coat_rough: f32,
    /// Clearcoat (R) and its roughness (G) maps.
    coat_tex: Option<TexUse>,
    coat_rough_tex: Option<TexUse>,
    /// Reflectance of the dielectric at normal incidence: ((ior-1)/(ior+1))² × specular.
    f0: f32,
    spec_tex: Option<TexUse>,
    /// Linear sheen colour and roughness, and their map (RGB colour, A roughness).
    sheen: V3,
    sheen_rough: f32,
    sheen_tex: Option<TexUse>,
    sheen_rough_tex: Option<TexUse>,
}

#[derive(Clone, Copy)]
struct Vert {
    p: V3,
    n: V3,
    /// TEXCOORD_0 and TEXCOORD_1 (= TEXCOORD_0 when absent).
    uv: [[f32; 2]; 2],
    t: [f32; 4],
}

struct WTri {
    v: [Vert; 3],
    mat: u32,
    has_t: bool,
}

/// Loaded scene, ready to be rendered from several views.
pub struct Scene {
    tris: Vec<WTri>,
    mats: Vec<Mat>,
    texs: Vec<Tex>,
    /// Internal material of the shadow-catcher floor.
    floor_mat: u32,
    /// World bounding box (min, max).
    pub bbox: (V3, V3),
    /// Frame of the script that exported the GLB (`asset.extras` of Sculta GLBs): metres per
    /// script unit (`sculta_unit`, None when absent) and whether the file is Y-up
    /// (`sculta_yup`, default true).
    pub script_unit: Option<f32>,
    pub script_yup: bool,
}

fn fnum(v: &Value, d: f32) -> f32 {
    v.as_f64().map(|x| x as f32).unwrap_or(d)
}

type M4 = [f64; 16];
use crate::glb::{mat_mul, node_local, IDENT};
use crate::util::{cross, dot, smoothstep, sub};

/// Node visits when flattening the scene graph (instances included).
const MAX_NODE_VISITS: usize = 1_000_000;

/// All instances (world matrix, mesh index) of the default scene.
fn instances(json: &Value) -> Vec<(M4, usize)> {
    let empty = Vec::new();
    let nodes = json["nodes"].as_array().unwrap_or(&empty);
    let ids = |v: &Value| -> Vec<usize> {
        v.as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|c| c.as_u64().map(|c| c as usize))
                    .collect()
            })
            .unwrap_or_default()
    };
    let roots: Vec<usize> = match json["scenes"].as_array().filter(|s| !s.is_empty()) {
        Some(s) => ids(&s
            .get(json["scene"].as_u64().unwrap_or(0) as usize)
            .unwrap_or(&s[0])["nodes"]),
        None => {
            let kids: std::collections::BTreeSet<usize> =
                nodes.iter().flat_map(|n| ids(&n["children"])).collect();
            (0..nodes.len()).filter(|i| !kids.contains(i)).collect()
        }
    };
    let mut out = Vec::new();
    let mut stack: Vec<(usize, M4, usize)> = roots.into_iter().map(|r| (r, IDENT, 0)).collect();
    // a node DAG (children shared between parents) can expand exponentially: bounded visits
    let mut visits = 0usize;
    while let Some((i, parent, depth)) = stack.pop() {
        visits += 1;
        if visits > MAX_NODE_VISITS {
            break;
        }
        if i >= nodes.len() || depth > 64 {
            continue;
        }
        let w = mat_mul(&parent, &node_local(&nodes[i]));
        if let Some(m) = nodes[i]["mesh"].as_u64() {
            out.push((w, m as usize));
        }
        for c in ids(&nodes[i]["children"]) {
            stack.push((c, w, depth + 1));
        }
    }
    out
}

/// Raw BIN chunk of the file (embedded images are not exposed by `Glb`).
fn bin_chunk(data: &[u8]) -> Option<&[u8]> {
    let mut o = 12;
    while o + 8 <= data.len() {
        let len = u32::from_le_bytes(data[o..o + 4].try_into().ok()?) as usize;
        let ty = u32::from_le_bytes(data[o + 4..o + 8].try_into().ok()?);
        let end = (o + 8).checked_add(len).filter(|&e| e <= data.len())?;
        if ty == 0x004E_4942 {
            return Some(&data[o + 8..end]);
        }
        o = end;
    }
    None
}

impl Scene {
    /// A MASK material keeps the point of weights `w` (barycentric, true) of triangle `v`.
    fn kept(&self, mat: u32, v: &[Vert; 3], w: [f32; 3]) -> bool {
        let m = &self.mats[mat as usize];
        let Some(cut) = m.cutoff else { return true };
        let mut a = m.base[3];
        if let Some((i, k)) = m.base_tex {
            let uv =
                [0, 1].map(|c| w[0] * v[0].uv[k][c] + w[1] * v[1].uv[k][c] + w[2] * v[2].uv[k][c]);
            a *= self.texs[i].bilinear(0, uv[0], uv[1])[3];
        }
        a >= cut
    }

    pub fn load(glb_path: &Path) -> Result<Scene, String> {
        let raw = std::fs::read(glb_path).map_err(|e| format!("{}: {e}", glb_path.display()))?;
        Scene::from_bytes(&raw)
    }

    /// Same as [`Scene::load`] from GLB bytes in memory.
    pub fn from_bytes(raw: &[u8]) -> Result<Scene, String> {
        let glb = Glb::from_bytes(raw)?;
        let bin = bin_chunk(raw).unwrap_or(&[]);
        let j = &glb.json;
        let empty = Vec::new();
        let arr = |k: &str| j[k].as_array().unwrap_or(&empty);

        // --- materials; role (sRGB or not) of each texture
        let mut tex_srgb: Vec<Option<bool>> = vec![None; arr("textures").len()];
        let mut mats = Vec::new();
        for m in arr("materials") {
            let pbr = &m["pbrMetallicRoughness"];
            let mut tex = |v: &Value, srgb: bool| -> Option<TexUse> {
                let i = v["index"].as_u64()? as usize;
                let slot = tex_srgb.get_mut(i)?;
                slot.get_or_insert(srgb);
                Some((i, usize::from(v["texCoord"].as_u64() == Some(1))))
            };
            let f = |v: &Value, k: usize, d: f32| fnum(&v[k], d);
            let bf = &pbr["baseColorFactor"];
            let orm_tex = tex(&pbr["metallicRoughnessTexture"], false);
            mats.push(Mat {
                name: m["name"].as_str().unwrap_or("").to_string(),
                base: [f(bf, 0, 1.0), f(bf, 1, 1.0), f(bf, 2, 1.0), f(bf, 3, 1.0)],
                metal: fnum(&pbr["metallicFactor"], 1.0),
                rough: fnum(&pbr["roughnessFactor"], 1.0),
                emissive: [
                    f(&m["emissiveFactor"], 0, 0.0),
                    f(&m["emissiveFactor"], 1, 0.0),
                    f(&m["emissiveFactor"], 2, 0.0),
                ],
                emissive_tex: tex(&m["emissiveTexture"], true),
                base_tex: tex(&pbr["baseColorTexture"], true),
                occlusion: orm_tex.is_some()
                    && m["occlusionTexture"]["index"].as_u64().map(|i| i as usize)
                        == orm_tex.map(|t| t.0),
                orm_tex,
                normal_tex: tex(&m["normalTexture"], false),
                normal_uv: fnum(
                    &m["normalTexture"]["extensions"]["KHR_texture_transform"]["scale"][0],
                    1.0,
                ),
                emit_k: fnum(
                    &m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
                    1.0,
                ),
                unlit: m["extensions"].get("KHR_materials_unlit").is_some(),
                normal_scale: fnum(&m["normalTexture"]["scale"], 1.0),
                blend: m["alphaMode"].as_str() == Some("BLEND"),
                cutoff: (m["alphaMode"].as_str() == Some("MASK"))
                    .then(|| fnum(&m["alphaCutoff"], 0.5)),
                transmission: fnum(
                    &m["extensions"]["KHR_materials_transmission"]["transmissionFactor"],
                    0.0,
                ),
                ext: {
                    let x = &m["extensions"];
                    let (cc, sp, sh) = (
                        &x["KHR_materials_clearcoat"],
                        &x["KHR_materials_specular"],
                        &x["KHR_materials_sheen"],
                    );
                    let ior = fnum(&x["KHR_materials_ior"]["ior"], 1.5).max(1.0);
                    let sc = &sh["sheenColorFactor"];
                    MatExt {
                        coat: fnum(&cc["clearcoatFactor"], 0.0),
                        coat_rough: fnum(&cc["clearcoatRoughnessFactor"], 0.0),
                        coat_tex: tex(&cc["clearcoatTexture"], false),
                        coat_rough_tex: tex(&cc["clearcoatRoughnessTexture"], false),
                        f0: ((ior - 1.0) / (ior + 1.0)).powi(2) * fnum(&sp["specularFactor"], 1.0),
                        spec_tex: tex(&sp["specularTexture"], false),
                        sheen: [f(sc, 0, 0.0), f(sc, 1, 0.0), f(sc, 2, 0.0)],
                        sheen_rough: fnum(&sh["sheenRoughnessFactor"], 0.0),
                        sheen_tex: tex(&sh["sheenColorTexture"], true),
                        sheen_rough_tex: tex(&sh["sheenRoughnessTexture"], false),
                    }
                },
            });
        }
        let default_mat = mats.len() as u32;
        mats.push(Mat {
            name: String::new(),
            base: [0.8, 0.8, 0.8, 1.0],
            metal: 0.0,
            rough: 0.6,
            emissive: [0.0; 3],
            emissive_tex: None,
            base_tex: None,
            orm_tex: None,
            normal_tex: None,
            normal_uv: 1.0,
            emit_k: 1.0,
            unlit: false,
            occlusion: false,
            normal_scale: 1.0,
            blend: false,
            cutoff: None,
            transmission: 0.0,
            ext: MatExt {
                f0: 0.04,
                ..MatExt::default()
            },
        });
        let floor_mat = mats.len() as u32;
        mats.push(Mat {
            name: "\u{0}floor".into(),
            base: [0.5, 0.5, 0.5, 1.0],
            metal: 0.0,
            rough: 1.0,
            emissive: [0.0; 3],
            emissive_tex: None,
            base_tex: None,
            orm_tex: None,
            normal_tex: None,
            normal_uv: 1.0,
            emit_k: 1.0,
            unlit: false,
            occlusion: false,
            normal_scale: 1.0,
            blend: false,
            cutoff: None,
            transmission: 0.0,
            ext: MatExt {
                f0: 0.04,
                ..MatExt::default()
            },
        });

        // --- textures (decoded in parallel)
        let textures = arr("textures");
        let texs: Vec<Tex> = crate::par::map(textures.len(), |i| -> Result<Tex, String> {
            let t = &textures[i];
            let Some(srgb) = tex_srgb[i] else {
                return Ok(build_tex(1, 1, &[[255; 4]], false, [REPEAT; 2]));
                // unused
            };
            let img = &j["images"][t["source"].as_u64().unwrap_or(u64::MAX) as usize];
            let bv = &j["bufferViews"][img["bufferView"].as_u64().ok_or(format!(
                "texture {i}: image without bufferView (external URI not supported)"
            ))? as usize];
            let o = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
            let l = bv["byteLength"].as_u64().unwrap_or(0) as usize;
            let bytes = bin
                .get(o..o + l)
                .ok_or(format!("texture {i}: bufferView out of buffer bounds"))?;
            let (w, h, px) = decode_image(bytes).map_err(|e| format!("texture {i}: {e}"))?;
            let s = &j["samplers"][t["sampler"].as_u64().unwrap_or(u64::MAX) as usize];
            let wrap = [
                s["wrapS"].as_u64().unwrap_or(REPEAT as u64) as u32,
                s["wrapT"].as_u64().unwrap_or(REPEAT as u64) as u32,
            ];
            Ok(build_tex(w, h, &px, srgb, wrap))
        })
        .into_iter()
        .collect::<Result<_, _>>()?;

        // --- geometry, per node instance
        let prims = glb.primitives();
        let mut tris = Vec::new();
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for (m, mesh) in instances(j) {
            let l = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]].map(|x| x as f32);
            let xf = |p: V3| {
                [
                    l[0] * p[0] + l[3] * p[1] + l[6] * p[2],
                    l[1] * p[0] + l[4] * p[1] + l[7] * p[2],
                    l[2] * p[0] + l[5] * p[1] + l[8] * p[2],
                ]
            };
            // normals: cofactors (= inverse transpose up to a scale factor)
            let (c0, c1, c2) = ([l[0], l[1], l[2]], [l[3], l[4], l[5]], [l[6], l[7], l[8]]);
            let (k0, k1, k2) = (cross(c1, c2), cross(c2, c0), cross(c0, c1));
            let det = dot(c0, k0);
            let xn = |n: V3| {
                norm(mul(
                    [
                        k0[0] * n[0] + k1[0] * n[1] + k2[0] * n[2],
                        k0[1] * n[0] + k1[1] * n[1] + k2[1] * n[2],
                        k0[2] * n[0] + k1[2] * n[1] + k2[2] * n[2],
                    ],
                    det.signum(),
                ))
            };
            let tr = [m[12] as f32, m[13] as f32, m[14] as f32];
            for p in prims.iter().filter(|p| p.mesh == mesh) {
                let Ok((pos, nrm, idx)) = glb.read_primitive(*p) else {
                    continue;
                };
                let at = &j["meshes"][p.mesh]["primitives"][p.prim]["attributes"];
                let attr = |k: &str, n: usize| {
                    at[k]
                        .as_u64()
                        .and_then(|a| glb.accessor_f32(a as usize))
                        .filter(|(v, c)| *c == n && v.len() == pos.len() * n)
                        .map(|(v, _)| v)
                };
                let uv = attr("TEXCOORD_0", 2);
                let uv1 = attr("TEXCOORD_1", 2);
                let tan = attr("TANGENT", 4);
                let pw: Vec<V3> = pos.iter().map(|&q| add(xf(q), tr)).collect();
                for q in &pw {
                    for k in 0..3 {
                        lo[k] = lo[k].min(q[k]);
                        hi[k] = hi[k].max(q[k]);
                    }
                }
                let mat = p
                    .material
                    .map(|x| x as u32)
                    .filter(|&x| x < default_mat)
                    .unwrap_or(default_mat);
                for t in idx.chunks_exact(3) {
                    let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
                    let face = norm(mul(cross(sub(pw[b], pw[a]), sub(pw[c], pw[a])), 1.0));
                    let vert = |i: usize| Vert {
                        p: pw[i],
                        n: nrm.as_ref().map(|n| xn(n[i])).unwrap_or(face),
                        uv: {
                            let at = |u: &Vec<f32>| [u[2 * i], u[2 * i + 1]];
                            let u0 = uv.as_ref().map(at).unwrap_or([0.0; 2]);
                            [u0, uv1.as_ref().map(at).unwrap_or(u0)]
                        },
                        t: tan
                            .as_ref()
                            .map(|t| {
                                let d = norm(xf([t[4 * i], t[4 * i + 1], t[4 * i + 2]]));
                                [d[0], d[1], d[2], t[4 * i + 3] * det.signum()]
                            })
                            .unwrap_or([1.0, 0.0, 0.0, 1.0]),
                    };
                    tris.push(WTri {
                        v: [vert(a), vert(b), vert(c)],
                        mat,
                        has_t: tan.is_some(),
                    });
                }
            }
        }
        if tris.is_empty() {
            return Err("no triangles to draw".into());
        }
        let extras = &j["asset"]["extras"];
        Ok(Scene {
            tris,
            mats,
            texs,
            floor_mat,
            bbox: (lo, hi),
            script_unit: extras["sculta_unit"]
                .as_str()
                .and_then(|u| sculta_core::units::Unit::parse(u).ok())
                .map(|u| u.meters_per_unit() as f32),
            script_yup: extras["sculta_yup"].as_bool().unwrap_or(true),
        })
    }

    /// World bounding box (min, max) of the triangles using material `name`.
    pub fn material_bbox(&self, name: &str) -> Option<(V3, V3)> {
        let (mut lo, mut hi, mut any) = ([f32::MAX; 3], [f32::MIN; 3], false);
        for t in self
            .tris
            .iter()
            .filter(|t| self.mats[t.mat as usize].name == name)
        {
            any = true;
            for v in &t.v {
                for k in 0..3 {
                    lo[k] = lo[k].min(v.p[k]);
                    hi[k] = hi[k].max(v.p[k]);
                }
            }
        }
        any.then_some((lo, hi))
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Renders the view to RGB8 (w*h*3 bytes, rows top to bottom), default options.
    pub fn render(&self, w: u32, h: u32, view: View) -> Vec<u8> {
        self.render_with(w, h, view, &RenderOpts::default())
    }

    /// Renders the view to RGB8 with the given options. Steps (all full-frame, in parallel):
    /// 1. visibility at the supersampled resolution (triangle id + 1/z, opaque layer and
    ///    BLEND layer); 2. key-light shadow map, framed on the visible points;
    /// 3. screen-space ambient occlusion; 4. per-sample shading + tone mapping;
    /// 5. downsampling (Mitchell filter) then dithered sRGB.
    pub fn render_with(&self, w: u32, h: u32, view: View, o: &RenderOpts) -> Vec<u8> {
        let timing = std::env::var_os("SCULTA_PREVIEW_TIMING").is_some();
        let t0 = std::time::Instant::now();
        let lap = |what: &str| {
            if timing {
                eprintln!("  {what:<14} {:>7.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
        };
        let ss = o.ss.clamp(1, 4);
        let (w, h) = (w.max(1) as usize, h.max(1) as usize);
        let (ws, hs) = (w * ss, h * ss);
        let cam = Camera::new(self.bbox, view, w as f32 / h as f32);
        let env = Env::new(cam.hr, cam.hb);
        lap("environment");
        let (lo, hi) = self.bbox;
        let diag = dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-3);

        // --- "shadow-catcher" floor: large square under the scene, blended into the background
        let floor: Vec<WTri> = if o.floor {
            let c = mul(add(lo, hi), 0.5);
            let e = (hi[0] - lo[0]).max(hi[2] - lo[2]).max(diag * 0.5) * 4.0;
            let y = lo[1];
            let p = [
                [c[0] - e, y, c[2] - e],
                [c[0] + e, y, c[2] - e],
                [c[0] + e, y, c[2] + e],
                [c[0] - e, y, c[2] + e],
            ];
            let v = |p: V3| Vert {
                p,
                n: [0.0, 1.0, 0.0],
                uv: [[0.0; 2]; 2],
                t: [1.0, 0.0, 0.0, 1.0],
            };
            vec![
                WTri {
                    v: [v(p[0]), v(p[2]), v(p[1])],
                    mat: self.floor_mat,
                    has_t: false,
                },
                WTri {
                    v: [v(p[0]), v(p[3]), v(p[2])],
                    mat: self.floor_mat,
                    has_t: false,
                },
            ]
        } else {
            Vec::new()
        };

        // --- projection + near-plane clipping
        let (sw, sh) = (ws as f64, hs as f64);
        let nt = self.tris.len();
        let projected: Vec<(RTri, STri)> = crate::par::map(nt + floor.len(), |i| {
            let t = if i < nt {
                &self.tris[i]
            } else {
                &floor[i - nt]
            };
            let cv: Vec<(V3, Vert)> = t.v.iter().map(|v| (cam.to_cam(v.p), *v)).collect();
            let mut poly: Vec<(V3, Vert)> = Vec::with_capacity(4);
            for i in 0..3 {
                let (a, b) = (&cv[i], &cv[(i + 1) % 3]);
                let (ia, ib) = (a.0[2] >= cam.near, b.0[2] >= cam.near);
                if ia {
                    poly.push(*a);
                }
                if ia != ib {
                    let s = (cam.near - a.0[2]) / (b.0[2] - a.0[2]);
                    let l = |x: f32, y: f32| x + (y - x) * s;
                    let l3 = |x: V3, y: V3| mix(x, y, s);
                    let v = Vert {
                        p: l3(a.1.p, b.1.p),
                        n: l3(a.1.n, b.1.n),
                        uv: [0, 1].map(|k| {
                            [l(a.1.uv[k][0], b.1.uv[k][0]), l(a.1.uv[k][1], b.1.uv[k][1])]
                        }),
                        t: [
                            l(a.1.t[0], b.1.t[0]),
                            l(a.1.t[1], b.1.t[1]),
                            l(a.1.t[2], b.1.t[2]),
                            a.1.t[3],
                        ],
                    };
                    poly.push((l3(a.0, b.0), v));
                }
            }
            let mut out = Vec::new();
            for k in 1..poly.len().saturating_sub(1) {
                let c = [poly[0], poly[k], poly[k + 1]];
                let s = c.map(|(p, _)| {
                    let iz = 1.0 / p[2] as f64;
                    [
                        (0.5 + 0.5 * p[0] as f64 * iz / (cam.tan * cam.aspect) as f64) * sw,
                        (0.5 - 0.5 * p[1] as f64 * iz / cam.tan as f64) * sh,
                    ]
                });
                let Some(r) = RTri::new(s, c.map(|(p, _)| 1.0 / p[2])) else {
                    continue;
                };
                // face normal in camera space, facing the viewer (for AO)
                let mut nc = norm(cross(sub(c[1].0, c[0].0), sub(c[2].0, c[0].0)));
                if dot(nc, c[0].0) > 0.0 {
                    nc = mul(nc, -1.0);
                }
                out.push((
                    r,
                    STri {
                        v: c.map(|(_, v)| v),
                        mat: t.mat,
                        has_t: t.has_t,
                        nc,
                    },
                ));
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();
        let (rtris, stris): (Vec<RTri>, Vec<STri>) = projected.into_iter().unzip();
        lap("projection");

        // --- visibility: opaque layer + nearest transparent layer
        let n = ws * hs;
        let mut zo = vec![0.0f32; n];
        let mut to = vec![NONE; n];
        let is_blend = |i: usize| self.mats[stris[i].mat as usize].blend;
        let any_mask = self.mats.iter().any(|m| m.cutoff.is_some());
        // MASK: perspective-correct weights from the screen ones (k = 1/w)
        let keep = |i: usize, b: [f64; 3]| {
            let (t, r) = (&stris[i], &rtris[i]);
            if self.mats[t.mat as usize].cutoff.is_none() {
                return true;
            }
            let q = [0, 1, 2].map(|j| b[j] * r.k[j] as f64);
            let s = (q[0] + q[1] + q[2]).max(1e-30);
            self.kept(t.mat, &t.v, q.map(|x| (x / s) as f32))
        };
        let keep: Option<&KeepFn> = if any_mask { Some(&keep) } else { None };
        raster(&rtris, &|i| !is_blend(i), keep, ws, hs, &mut zo, &mut to);
        let any_blend = (0..stris.len()).any(is_blend);
        let (mut zt, mut tt) = if any_blend {
            (vec![0.0f32; n], vec![NONE; n])
        } else {
            (Vec::new(), Vec::new())
        };
        if any_blend {
            raster(&rtris, &is_blend, keep, ws, hs, &mut zt, &mut tt);
        }
        lap("visibility");

        // --- key-light shadow map, framed on what is visible
        let pen = (0.0025 * diag).max(1e-4); // penumbra radius (m)
        let kept = |t: &WTri, w: [f32; 3]| self.kept(t.mat, &t.v, w);
        let shadow = Shadow::build(
            &self.tris, self.bbox, cam.key, &cam, &zo, ws, hs, pen, &kept,
        );
        lap("shadow");

        // --- screen ambient occlusion
        let ao = ssao(
            &zo,
            &to,
            &stris,
            &cam,
            ws,
            hs,
            (0.05 * diag).min(cam.dist * 0.2),
        );
        lap("ao");

        // --- per-sample shading (colour after tone mapping, linear display space)
        let expo = BASE_EXPOSURE * 2f32.powf(o.exposure);
        let ctx = Ctx {
            cam: &cam,
            env: &env,
            shadow: shadow.as_ref(),
        };
        let fc = mul(add(lo, hi), 0.5);
        let fext = 0.5 * (hi[0] - lo[0]).hypot(hi[2] - lo[2]).max(1e-3);
        let dbg = match std::env::var("SCULTA_PREVIEW_DEBUG").as_deref() {
            Ok("shadow") => 1,
            Ok("ao") => 2,
            _ => 0,
        };
        let mut col = vec![[0.0f32; 3]; n];
        crate::par::rows(&mut col, ws, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let k = y * ws + x;
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let noise = ign(x as f32, y as f32);
                let bgc = || background(o.bg, &cam, &env, expo, px / sw, py / sh);
                let mut c;
                let ti = to[k];
                if ti == NONE {
                    c = bgc();
                } else if stris[ti as usize].mat == self.floor_mat {
                    // floor: the background darkened by cast shadow and occlusion
                    let p = cam.unproject(px / sw, py / sh, 1.0 / zo[k]);
                    let up = [0.0, 1.0, 0.0];
                    let vis = shadow.as_ref().map_or(1.0, |s| s.lit(p, up, noise));
                    let a = ao[k];
                    let mut f = (1.0 - 0.6 * (1.0 - vis)) * a * a;
                    let r = (p[0] - fc[0]).hypot(p[2] - fc[2]) / fext;
                    f = f + (1.0 - f) * smoothstep(1.0, 2.6, r);
                    c = mul(bgc(), f);
                } else {
                    let (hc, _) = self.shade(
                        &stris[ti as usize],
                        &rtris[ti as usize],
                        px,
                        py,
                        &ctx,
                        ao[k],
                        noise,
                    );
                    c = aces(mul(hc, expo));
                    if dbg == 1 {
                        let p = cam.unproject(px / sw, py / sh, 1.0 / zo[k]);
                        let ng = stris[ti as usize].v[0].n;
                        c = [srgb_to_lin(shadow.as_ref().map_or(1.0, |s| s.lit(p, ng, noise))); 3];
                    } else if dbg == 2 {
                        c = [srgb_to_lin(ao[k]); 3];
                    }
                }
                if any_blend && tt[k] != NONE && zt[k] > zo[k] {
                    // transparent layer blended after tone mapping (approx.)
                    let t = tt[k] as usize;
                    let (hc, a) = self.shade(&stris[t], &rtris[t], px, py, &ctx, 1.0, noise);
                    c = add(mul(c, 1.0 - a), aces(mul(hc, expo)));
                }
                *out = c;
            }
        });
        drop((zo, to, zt, tt, ao));
        lap("shading");

        // --- downsampling: separable Mitchell filter (radius 2 output pixels), dithered sRGB
        let out = resolve(&col, ws, hs, w, h, ss);
        lap("downsample");
        out
    }

    /// Linear HDR colour (premultiplied by alpha for BLEND) and alpha.
    #[expect(clippy::too_many_arguments, reason = "ported from forma-tex")]
    fn shade(
        &self,
        t: &STri,
        rt: &RTri,
        px: f64,
        py: f64,
        ctx: &Ctx,
        ssao: f32,
        noise: f32,
    ) -> (V3, f32) {
        let m = &self.mats[t.mat as usize];
        let cam = ctx.cam;
        // perspective-correct weights at (px,py); also at (px+1,py) and (px,py+1) for LOD
        let weights = |x: f64, y: f64| -> [f32; 3] {
            let b0 = rt.e[0][0] * x + rt.e[0][1] * y + rt.e[0][2];
            let b1 = rt.e[1][0] * x + rt.e[1][1] * y + rt.e[1][2];
            let b2 = 1.0 - b0 - b1;
            let q = [
                b0 * rt.k[0] as f64,
                b1 * rt.k[1] as f64,
                b2 * rt.k[2] as f64,
            ];
            let s = q[0] + q[1] + q[2];
            let s = if s.abs() < 1e-30 { 1e-30 } else { s };
            [(q[0] / s) as f32, (q[1] / s) as f32, (q[2] / s) as f32]
        };
        let uv_at = |q: [f32; 3], k: usize| {
            [
                q[0] * t.v[0].uv[k][0] + q[1] * t.v[1].uv[k][0] + q[2] * t.v[2].uv[k][0],
                q[0] * t.v[0].uv[k][1] + q[1] * t.v[1].uv[k][1] + q[2] * t.v[2].uv[k][1],
            ]
        };
        let i3 = |q: [f32; 3], f: &dyn Fn(&Vert) -> V3| {
            add(
                add(mul(f(&t.v[0]), q[0]), mul(f(&t.v[1]), q[1])),
                mul(f(&t.v[2]), q[2]),
            )
        };
        let q = weights(px, py);
        let (qx, qy) = (weights(px + 1.0, py), weights(px, py + 1.0));
        // texture sample on UV set k, with its screen derivatives for the LOD
        let sample_k = |(i, k): TexUse, s: f32| {
            let uv = uv_at(q, k).map(|u| u * s);
            let (ux, uy) = (uv_at(qx, k).map(|u| u * s), uv_at(qy, k).map(|u| u * s));
            self.texs[i].sample(
                uv,
                [ux[0] - uv[0], ux[1] - uv[1]],
                [uy[0] - uv[0], uy[1] - uv[1]],
            )
        };
        let sample = |tu: TexUse| sample_k(tu, 1.0);
        let pos = i3(q, &|v| v.p);
        let mut ng = norm(i3(q, &|v| v.n));
        let vdir = norm(sub(cam.eye, pos));
        // specular anti-aliasing: change of the interpolated normal from one sample to its neighbour
        let (nx, ny) = (norm(i3(qx, &|v| v.n)), norm(i3(qy, &|v| v.n)));
        let curv = dot(sub(nx, ng), sub(nx, ng)) + dot(sub(ny, ng), sub(ny, ng));

        let mut base = [m.base[0], m.base[1], m.base[2]];
        let mut alpha = m.base[3];
        if let Some(tu) = m.base_tex {
            let c = sample(tu);
            base = vmul(base, [c[0], c[1], c[2]]);
            alpha *= c[3];
        }
        let (mut rough, mut metal, mut ao) = (m.rough, m.metal, 1.0);
        if let Some(tu) = m.orm_tex {
            let c = sample(tu);
            rough *= c[1];
            metal *= c[2];
            if m.occlusion {
                ao = c[0];
            }
        }
        // double-sided: normal towards the viewer
        if dot(ng, vdir) < 0.0 {
            ng = mul(ng, -1.0);
        }
        let mut n = ng;
        let mut var = (0.5 * curv).min(0.18);
        if let (Some(tu), true) = (m.normal_tex, t.has_t) {
            let c = sample_k(tu, m.normal_uv);
            let raw = [c[0] * 2.0 - 1.0, c[1] * 2.0 - 1.0, c[2] * 2.0 - 1.0];
            // Toksvig: a shortened averaged (mip) normal = unresolved relief -> rougher
            // (tolerance: a flat normal stored in 8 bits is only ~0.992 long)
            let len = dot(raw, raw).sqrt().clamp(1e-3, 1.0);
            var += ((1.0 - len) / len - 0.012).clamp(0.0, 0.25);
            let tn = [raw[0] * m.normal_scale, raw[1] * m.normal_scale, raw[2]];
            let tg = i3(q, &|v| [v.t[0], v.t[1], v.t[2]]);
            let tg = norm(sub(tg, mul(ng, dot(ng, tg))));
            let bt = mul(cross(ng, tg), t.v[0].t[3]);
            n = norm(add(add(mul(tg, tn[0]), mul(bt, tn[1])), mul(ng, tn[2])));
            if dot(n, vdir) < 0.0 {
                // perturbed normal facing away from the eye: pull it back towards the visible tangent plane
                n = norm(add(n, mul(vdir, -dot(n, vdir) + 0.01)));
            }
        }
        let rough = rough.clamp(0.03, 1.0);
        let metal = metal.clamp(0.0, 1.0);
        let a2 = (rough.powi(4) + var).min(1.0);
        let rough = a2.sqrt().sqrt(); // widened "perceptual" roughness
        let nv = dot(n, vdir).clamp(1e-3, 1.0);
        let x = &m.ext;
        let mut f0d = x.f0;
        if let Some(tu) = x.spec_tex {
            f0d *= sample(tu)[3];
        }
        let f0 = mix([f0d.min(1.0); 3], base, metal);
        let diff = mul(base, 1.0 - metal);
        let mut sheen = x.sheen;
        let mut sheen_rough = x.sheen_rough;
        if let Some(tu) = x.sheen_tex {
            let c = sample(tu);
            sheen = vmul(sheen, [c[0], c[1], c[2]]);
        }
        if let Some(tu) = x.sheen_rough_tex {
            sheen_rough *= sample(tu)[3];
        }
        let mut coat = x.coat;
        let mut coat_rough = x.coat_rough;
        if let Some(tu) = x.coat_tex {
            coat *= sample(tu)[0];
        }
        if let Some(tu) = x.coat_rough_tex {
            coat_rough *= sample(tu)[1];
        }

        let mut col = mul(m.emissive, m.emit_k);
        if let Some(tu) = m.emissive_tex {
            let c = sample(tu);
            col = vmul(col, [c[0], c[1], c[2]]);
        }
        // directional key light: Lambert + GGX, cast shadow
        let l = cam.key;
        let nl = dot(n, l);
        if nl > 0.0 && dot(ng, l) > -0.05 {
            let vis = ctx.shadow.map_or(1.0, |s| s.lit(pos, ng, noise));
            if vis > 0.0 {
                let hv = norm(add(l, vdir));
                let (nh, vh) = (dot(n, hv).max(0.0), dot(vdir, hv).max(0.0));
                let d = a2 / (std::f32::consts::PI * ((nh * nh) * (a2 - 1.0) + 1.0).powi(2));
                let k = (rough + 1.0) * (rough + 1.0) / 8.0;
                let g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
                let f = add(f0, mul(sub([1.0; 3], f0), (1.0 - vh).powi(5)));
                let s = (d * g / (4.0 * nl * nv)).min(40.0) * KEY_SPEC;
                let brdf = add(mul(diff, std::f32::consts::FRAC_1_PI), mul(f, s));
                col = add(col, mul(vmul(brdf, KEY_COL), nl * vis));
            }
        }
        // environment lighting (split-sum): irradiance + prefiltered radiance × env BRDF
        let ao_t = (ao * ssao).clamp(0.0, 1.0);
        let r = sub(mul(n, 2.0 * dot(n, vdir)), vdir);
        let rr = [
            -rough + 1.0,
            -0.0275 * rough + 0.0425,
            -0.572 * rough + 1.04,
            0.022 * rough - 0.04,
        ];
        let a004 = (rr[0] * rr[0]).min((2.0f32).powf(-9.28 * nv)) * rr[0] + rr[1];
        let (ea, eb) = (-1.04 * a004 + rr[2], 1.04 * a004 + rr[3]);
        // specular occlusion (Lagarde) and horizon (reflection below the geometric surface)
        let so = ((nv + ao_t).powf((-16.0 * a2.sqrt() - 1.0).exp2()) - 1.0 + ao_t).clamp(0.0, 1.0);
        let hz = (1.0 + 1.3 * dot(r, ng)).clamp(0.0, 1.0);
        let spec = mul(
            vmul(add(mul(f0, ea), [eb; 3]), ctx.env.spec(r, rough)),
            so * hz * hz,
        );
        let dif = mul(vmul(diff, ctx.env.irr(n)), ao_t);
        col = add(col, add(dif, spec));
        // sheen (cloth): a soft rim, stronger at grazing angles and for smooth fibres
        if sheen.iter().any(|&c| c > 0.0) {
            let rim = (1.0 - nv).powf(1.0 + 3.0 * (1.0 - sheen_rough)) * (0.6 + 0.4 * sheen_rough);
            let lit = add(ctx.env.irr(n), mul(KEY_COL, nl.max(0.0) * 0.5));
            col = add(col, mul(vmul(sheen, lit), rim * ao_t));
        }
        // clearcoat: a smooth dielectric layer (F0 0.04) over everything, on the geometric normal
        if coat > 0.0 {
            let cn = ng;
            let cnv = dot(cn, vdir).clamp(1e-3, 1.0);
            let fc = coat * (0.04 + 0.96 * (1.0 - cnv).powi(5));
            let cr = coat_rough.clamp(0.03, 1.0);
            let ca2 = cr.powi(4);
            let rc = sub(mul(cn, 2.0 * cnv), vdir);
            let mut layer = mul(ctx.env.spec(rc, cr), fc * so);
            let cnl = dot(cn, l);
            if cnl > 0.0 {
                let vis = ctx.shadow.map_or(1.0, |s| s.lit(pos, ng, noise));
                let hv = norm(add(l, vdir));
                let nh = dot(cn, hv).max(0.0);
                let d = ca2 / (std::f32::consts::PI * ((nh * nh) * (ca2 - 1.0) + 1.0).powi(2));
                let s = (d * 0.25 / cnv.max(0.2)).min(40.0) * KEY_SPEC * coat * 0.04;
                layer = add(layer, mul(KEY_COL, s * cnl * vis));
            }
            col = add(mul(col, 1.0 - fc), layer);
        }

        // KHR_materials_unlit: the base colour as is (glTF: no lighting)
        if m.unlit {
            col = base;
        }
        if m.blend {
            let a = (alpha * (1.0 - 0.5 * m.transmission)).clamp(0.0, 1.0);
            // diffuse attenuated by alpha, specular kept (glass reflections)
            return (mul(col, a.max(0.35)), a);
        }
        (col, 1.0)
    }
}

/// Preview render options.
#[derive(Clone, Copy, Debug)]
pub struct RenderOpts {
    /// Supersampling per axis (1 to 4).
    pub ss: usize,
    /// Exposure in EV (0 = neutral).
    pub exposure: f32,
    pub bg: Background,
    /// Shadow-catcher floor under the scene.
    pub floor: bool,
}

impl Default for RenderOpts {
    fn default() -> Self {
        RenderOpts {
            ss: 2,
            exposure: 0.0,
            bg: Background::Dark,
            floor: true,
        }
    }
}

/// Image background.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Background {
    /// Soft dark gradient (casino room).
    Dark,
    /// Light warm grey (studio).
    Light,
    /// The lighting environment itself, slightly blurred.
    Env,
}

impl Background {
    pub fn parse(s: &str) -> Option<Background> {
        match s {
            "dark" => Some(Background::Dark),
            "light" => Some(Background::Light),
            "env" => Some(Background::Env),
            _ => None,
        }
    }
}

const NONE: u32 = u32::MAX;
const BASE_EXPOSURE: f32 = 1.35;
/// Key light (radiance × π, linear) and weight of its analytic specular
/// (the sharp softbox reflection already comes from the environment).
const KEY_COL: V3 = [3.1, 2.92, 2.62];
const KEY_SPEC: f32 = 0.6;
/// Light directions in the "studio" frame (x = camera right, y = up,
/// z = towards the camera), rotated with the view azimuth.
const KEY_L: V3 = [-0.8, 0.72, 0.32];
const FILL_L: V3 = [0.85, 0.65, 0.45];
const RIM_L: V3 = [0.35, 1.1, -0.85];

struct Ctx<'a> {
    cam: &'a Camera,
    env: &'a Env,
    shadow: Option<&'a Shadow>,
}

struct STri {
    v: [Vert; 3],
    mat: u32,
    has_t: bool,
    /// Face normal in camera space (towards the viewer).
    nc: V3,
}

/// Triangle ready to rasterize: screen barycentric planes `b_i = e[i]·(x, y, 1)` and
/// depth key `k` interpolated linearly in screen space (largest wins).
#[derive(Clone, Copy)]
struct RTri {
    e: [[f64; 3]; 3],
    k: [f32; 3],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl RTri {
    fn new(s: [[f64; 2]; 3], k: [f32; 3]) -> Option<RTri> {
        let area =
            (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[1][1] - s[0][1]) * (s[2][0] - s[0][0]);
        if area.abs() < 1e-12 || !area.is_finite() {
            return None;
        }
        let mut e = [[0.0f64; 3]; 3];
        for (i, ei) in e.iter_mut().enumerate() {
            let (p, q) = (s[(i + 1) % 3], s[(i + 2) % 3]);
            *ei = [
                (p[1] - q[1]) / area,
                (q[0] - p[0]) / area,
                (p[0] * q[1] - q[0] * p[1]) / area,
            ];
        }
        let (xs, ys) = (s.map(|p| p[0]), s.map(|p| p[1]));
        Some(RTri {
            e,
            k,
            x0: xs.iter().cloned().fold(f64::MAX, f64::min),
            x1: xs.iter().cloned().fold(f64::MIN, f64::max),
            y0: ys.iter().cloned().fold(f64::MAX, f64::min),
            y1: ys.iter().cloned().fold(f64::MIN, f64::max),
        })
    }
}

const BAND_ROWS: usize = 16;

/// Full-frame `w`×`h` z-buffer (max key), in parallel over row bands.
/// `sel` selects the triangles to draw.
/// Per-fragment test of [`raster`]: (triangle, screen barycentric weights) -> drawn.
type KeepFn<'a> = dyn Fn(usize, [f64; 3]) -> bool + Sync + 'a;

fn raster(
    tris: &[RTri],
    sel: &(dyn Fn(usize) -> bool + Sync),
    keep: Option<&KeepFn>,
    w: usize,
    h: usize,
    zb: &mut [f32],
    ib: &mut [u32],
) {
    let nb = h.div_ceil(BAND_ROWS);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (i, t) in tris.iter().enumerate() {
        if t.x1 < 0.0 || t.x0 > w as f64 || t.y1 < 0.0 || t.y0 > h as f64 || !sel(i) {
            continue;
        }
        let b0 = (t.y0.max(0.0) as usize) / BAND_ROWS;
        let b1 = (t.y1.min(h as f64 - 1.0).max(0.0) as usize) / BAND_ROWS;
        for bin in bins.iter_mut().take(b1.min(nb - 1) + 1).skip(b0) {
            bin.push(i as u32);
        }
    }
    let bands = zb
        .chunks_mut(w * BAND_ROWS)
        .zip(ib.chunks_mut(w * BAND_ROWS))
        .zip(bins.iter())
        .enumerate();
    crate::par::each(bands, |(bi, ((z, id), bin))| {
        let ybase = bi * BAND_ROWS;
        let rows = z.len() / w;
        for &ti in bin {
            let t = &tris[ti as usize];
            let xa = t.x0.floor().max(0.0) as usize;
            let xb = t.x1.ceil().min(w as f64 - 1.0).max(0.0) as usize;
            let ya = (t.y0.floor().max(0.0) as usize).max(ybase);
            let yb = (t.y1.ceil().max(0.0) as usize).min(ybase + rows - 1);
            for y in ya..=yb {
                let py = y as f64 + 0.5;
                let row = (y - ybase) * w;
                // x bounds of the row: intersection of the three half-planes
                let (mut lo, mut hi) = (xa as f64, xb as f64 + 1.0);
                for e in &t.e {
                    let (a, c) = (e[0], e[1] * py + e[2]);
                    if a.abs() < 1e-15 {
                        if c < -1e-9 {
                            hi = lo - 1.0;
                        }
                    } else {
                        let x = (-1e-9 - c) / a - 0.5; // b >= -1e-9 at centre x+0.5
                        if a > 0.0 {
                            lo = lo.max(x.floor());
                        } else {
                            hi = hi.min(x.ceil() + 1.0);
                        }
                    }
                }
                let (lo, hi) = (lo.max(xa as f64) as usize, hi.min(xb as f64 + 1.0));
                if hi <= lo as f64 {
                    continue;
                }
                for x in lo..hi as usize {
                    let px = x as f64 + 0.5;
                    let b0 = t.e[0][0] * px + t.e[0][1] * py + t.e[0][2];
                    let b1 = t.e[1][0] * px + t.e[1][1] * py + t.e[1][2];
                    let b2 = 1.0 - b0 - b1;
                    if b0 < -1e-9 || b1 < -1e-9 || b2 < -1e-9 {
                        continue;
                    }
                    let key = (b0 * t.k[0] as f64 + b1 * t.k[1] as f64 + b2 * t.k[2] as f64) as f32;
                    let k = row + x;
                    if key > z[k] && keep.is_none_or(|f| f(ti as usize, [b0, b1, b2])) {
                        z[k] = key;
                        id[k] = ti;
                    }
                }
            }
        }
    });
}

/// Interleaved gradient noise (Jimenez): per-sample rotation, erased by downsampling.
fn ign(x: f32, y: f32) -> f32 {
    let f = 0.067_110_56 * x + 0.005_837_15 * y;
    let f = 52.982_918 * (f - f.floor());
    f - f.floor()
}

// ---------------------------------------------------------------- ambient occlusion

/// Screen-space AO (SAO-style): spiral of samples in a disc of radius `radius`
/// (metres) around each sample, then a 4×4 bilateral blur that erases the pattern.
fn ssao(
    zo: &[f32],
    to: &[u32],
    stris: &[STri],
    cam: &Camera,
    w: usize,
    h: usize,
    radius: f32,
) -> Vec<f32> {
    const NS: usize = 16;
    const BAYER: [f32; 16] = [
        0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0,
    ];
    let fpx = h as f32 / (2.0 * cam.tan); // focal length in pixels
    let r2 = radius * radius;
    let cpos = |x: f32, y: f32, z: f32| {
        [
            ((x / w as f32) * 2.0 - 1.0) * cam.tan * cam.aspect * z,
            (1.0 - (y / h as f32) * 2.0) * cam.tan * z,
            z,
        ]
    };
    let mut raw = vec![1.0f32; w * h];
    crate::par::rows(&mut raw, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let k = y * w + x;
            if to[k] == NONE {
                continue;
            }
            let z = 1.0 / zo[k];
            let rpx = (radius * fpx / z).min(h as f32 * 0.2);
            if rpx < 1.5 {
                continue;
            }
            let p = cpos(x as f32 + 0.5, y as f32 + 0.5, z);
            let nrm = stris[to[k] as usize].nc;
            let j = BAYER[(y & 3) * 4 + (x & 3)] / 16.0;
            let phi = j * std::f32::consts::TAU;
            let mut occ = 0.0;
            for i in 0..NS {
                let a = (i as f32 + 0.5 + j * 0.5) / NS as f32;
                let ang = phi + i as f32 * 2.4; // golden angle
                let rr = a * a * rpx; // denser near the centre: fine contacts + large cavities
                let sx = x as f32 + 0.5 + ang.cos() * rr;
                let sy = y as f32 + 0.5 + ang.sin() * rr;
                if sx < 0.0 || sy < 0.0 || sx >= w as f32 || sy >= h as f32 {
                    continue;
                }
                let kk = sy as usize * w + sx as usize;
                if to[kk] == NONE {
                    continue;
                }
                let q = cpos(sx, sy, 1.0 / zo[kk]);
                let v = sub(q, p);
                let vv = dot(v, v);
                if vv > r2 || vv < 1e-12 {
                    continue;
                }
                occ += (dot(v, nrm) / vv.sqrt() - 0.08).max(0.0) * (1.0 - vv / r2);
            }
            *o = (1.0 - 4.5 * occ / NS as f32).clamp(0.0, 1.0);
        }
    });
    // 4×4 bilateral blur (weights by relative depth difference)
    let mut out = vec![1.0f32; w * h];
    crate::par::rows(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let k = y * w + x;
            if to[k] == NONE {
                continue;
            }
            let z = zo[k];
            let (mut s, mut ws) = (0.0, 0.0);
            for dy in -2i32..2 {
                let yy = y as i32 + dy;
                if yy < 0 || yy >= h as i32 {
                    continue;
                }
                for dx in -2i32..2 {
                    let xx = x as i32 + dx;
                    if xx < 0 || xx >= w as i32 {
                        continue;
                    }
                    let kk = yy as usize * w + xx as usize;
                    if to[kk] == NONE {
                        continue;
                    }
                    let d = (zo[kk] - z).abs() / z;
                    let wt = (1.0 - d * 40.0).max(0.0);
                    s += raw[kk] * wt;
                    ws += wt;
                }
            }
            *o = if ws > 0.0 { s / ws } else { raw[k] };
        }
    });
    out
}

// ---------------------------------------------------------------- shadows

/// Orthographic key-light shadow map, PCF with a rotated Poisson disc.
struct Shadow {
    /// Towards the light; projection plane axes.
    l: V3,
    ax: V3,
    ay: V3,
    u0: f32,
    v0: f32,
    /// Texels per metre.
    scale: f32,
    w: usize,
    h: usize,
    dmin: f32,
    z: Vec<f32>,
    /// PCF kernel radius in texels.
    rad: f32,
}

const POISSON: [[f32; 2]; 12] = [
    [-0.326, -0.406],
    [-0.840, -0.074],
    [-0.696, 0.457],
    [-0.203, 0.621],
    [0.962, -0.195],
    [0.473, -0.480],
    [0.519, 0.767],
    [0.185, -0.893],
    [0.507, 0.064],
    [0.896, 0.412],
    [-0.322, -0.933],
    [-0.792, -0.598],
];

impl Shadow {
    #[expect(clippy::too_many_arguments, reason = "ported from forma-tex")]
    fn build(
        tris: &[WTri],
        bbox: (V3, V3),
        l: V3,
        cam: &Camera,
        zo: &[f32],
        ws: usize,
        hs: usize,
        pen: f32,
        kept: &(dyn Fn(&WTri, [f32; 3]) -> bool + Sync),
    ) -> Option<Shadow> {
        const RES: f32 = 3072.0;
        let up = if l[1].abs() > 0.95 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let ax = norm(cross(up, l));
        let ay = cross(l, ax);
        // casters window (scene bbox)
        let (mut cu0, mut cu1, mut cv0, mut cv1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        let mut dmin = f32::MAX;
        for i in 0..8 {
            let c = [
                if i & 1 == 0 { bbox.0[0] } else { bbox.1[0] },
                if i & 2 == 0 { bbox.0[1] } else { bbox.1[1] },
                if i & 4 == 0 { bbox.0[2] } else { bbox.1[2] },
            ];
            let (u, v, d) = (dot(c, ax), dot(c, ay), dot(c, l));
            (cu0, cu1, cv0, cv1) = (cu0.min(u), cu1.max(u), cv0.min(v), cv1.max(v));
            dmin = dmin.min(d);
        }
        // visible points window (one sample in 4 per axis is enough)
        let step = 4;
        let vis = crate::par::map(hs.div_ceil(step), |yi| {
            let y = yi * step;
            let mut b = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for x in (0..ws).step_by(step) {
                let iz = zo[y * ws + x];
                if iz <= 0.0 {
                    continue;
                }
                let p = cam.unproject(
                    (x as f64 + 0.5) / ws as f64,
                    (y as f64 + 0.5) / hs as f64,
                    1.0 / iz,
                );
                let (u, v) = (dot(p, ax), dot(p, ay));
                b = (b.0.min(u), b.1.max(u), b.2.min(v), b.3.max(v));
            }
            b
        })
        .into_iter()
        .fold((f32::MAX, f32::MIN, f32::MAX, f32::MIN), |a, b| {
            (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3))
        });
        let m = pen * 2.0;
        let u0 = (vis.0 - m).max(cu0 - m);
        let u1 = (vis.1 + m).min(cu1 + m);
        let v0 = (vis.2 - m).max(cv0 - m);
        let v1 = (vis.3 + m).min(cv1 + m);
        if !(u1 > u0 && v1 > v0) {
            return None;
        }
        let scale = (RES / (u1 - u0).max(v1 - v0)).min(40_000.0);
        let (w, h) = (
            ((u1 - u0) * scale).ceil() as usize + 1,
            ((v1 - v0) * scale).ceil() as usize + 1,
        );
        let dmin = dmin - 1.0;
        let (rt, src): (Vec<RTri>, Vec<usize>) = crate::par::map(tris.len(), |i| {
            let t = &tris[i];
            let s = t.v.map(|v| {
                [
                    ((dot(v.p, ax) - u0) * scale) as f64,
                    ((v1 - dot(v.p, ay)) * scale) as f64,
                ]
            });
            RTri::new(s, t.v.map(|v| dot(v.p, l) - dmin)).map(|r| (r, i))
        })
        .into_iter()
        .flatten()
        .unzip();
        let mut z = vec![0.0f32; w * h];
        let mut ids = vec![NONE; w * h];
        // orthographic: the screen weights are the true ones
        let keep = |i: usize, b: [f64; 3]| kept(&tris[src[i]], b.map(|x| x as f32));
        raster(&rt, &|_| true, Some(&keep), w, h, &mut z, &mut ids);
        Some(Shadow {
            l,
            ax,
            ay,
            u0,
            v0: v1,
            scale,
            w,
            h,
            dmin,
            z,
            rad: (pen * scale).max(1.5),
        })
    }

    /// Lit fraction (0..1) at point `p` with geometric normal `n`.
    fn lit(&self, p: V3, n: V3, noise: f32) -> f32 {
        let texel = 1.0 / self.scale;
        // bias: offset along the normal (proportional to slope) + towards the light
        let nl = dot(n, self.l).clamp(0.0, 1.0);
        let off = texel * (0.6 + self.rad * 0.5) * (1.0 - nl * nl).sqrt().max(0.25);
        let q = add(add(p, mul(n, off)), mul(self.l, texel * 1.0));
        let (x, y) = (
            (dot(q, self.ax) - self.u0) * self.scale,
            (self.v0 - dot(q, self.ay)) * self.scale,
        );
        let d = dot(q, self.l) - self.dmin;
        let (sa, ca) = (noise * std::f32::consts::TAU).sin_cos();
        let mut lit = 0.0;
        for o in &POISSON {
            let ox = (o[0] * ca - o[1] * sa) * self.rad;
            let oy = (o[0] * sa + o[1] * ca) * self.rad;
            let (sx, sy) = (x + ox, y + oy);
            if sx < 0.0 || sy < 0.0 || sx >= self.w as f32 || sy >= self.h as f32 {
                lit += 1.0;
                continue;
            }
            let zz = self.z[sy as usize * self.w + sx as usize];
            if zz <= d {
                lit += 1.0;
            }
        }
        lit / POISSON.len() as f32
    }
}

// ---------------------------------------------------------------- environment

/// Latitude-longitude map (studio frame): u = azimuth, v = angle from the zenith.
struct LatLong {
    w: usize,
    h: usize,
    px: Vec<V3>,
}

fn dir_uv(d: V3) -> (f32, f32) {
    let u = d[0].atan2(d[2]) / std::f32::consts::TAU + 0.5;
    let v = d[1].clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
    (u, v)
}

fn uv_dir(u: f32, v: f32) -> V3 {
    let (sp, cp) = ((u - 0.5) * std::f32::consts::TAU).sin_cos();
    let (st, ct) = (v * std::f32::consts::PI).sin_cos();
    [st * sp, ct, st * cp]
}

impl LatLong {
    /// Evaluates `f` at texel centres, supersampled `s`×`s`.
    fn new(w: usize, h: usize, s: usize, f: &(dyn Fn(V3) -> V3 + Sync)) -> LatLong {
        let px = crate::par::map(w * h, |i| {
            let (x, y) = (i % w, i / w);
            let mut c = [0.0; 3];
            for sy in 0..s {
                for sx in 0..s {
                    let u = (x as f32 + (sx as f32 + 0.5) / s as f32) / w as f32;
                    let v = (y as f32 + (sy as f32 + 0.5) / s as f32) / h as f32;
                    c = add(c, f(uv_dir(u, v)));
                }
            }
            mul(c, 1.0 / (s * s) as f32)
        });
        LatLong { w, h, px }
    }

    fn half(&self) -> LatLong {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (x0, y0) = ((2 * x).min(self.w - 1), (2 * y).min(self.h - 1));
                let (x1, y1) = ((2 * x + 1).min(self.w - 1), (2 * y + 1).min(self.h - 1));
                let s = add(
                    add(self.px[y0 * self.w + x0], self.px[y0 * self.w + x1]),
                    add(self.px[y1 * self.w + x0], self.px[y1 * self.w + x1]),
                );
                px.push(mul(s, 0.25));
            }
        }
        LatLong { w, h, px }
    }

    fn sample(&self, d: V3) -> V3 {
        let (u, v) = dir_uv(d);
        let x = u * self.w as f32 - 0.5;
        let y = (v * self.h as f32 - 0.5).clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let xa = (x0 as i64).rem_euclid(self.w as i64) as usize;
        let xb = (xa + 1) % self.w;
        let ya = y0 as usize;
        let yb = (ya + 1).min(self.h - 1);
        let p = |x: usize, y: usize| self.px[y * self.w + x];
        mix(
            mix(p(xa, ya), p(xb, ya), fx),
            mix(p(xa, yb), p(xb, yb), fx),
            fy,
        )
    }
}

/// Rectangular light panel centred on direction `c` (half-sizes as tangents).
fn panel(l: V3, c: V3, hu: f32, hv: f32, soft: f32) -> f32 {
    let c = norm(c);
    let cd = dot(l, c);
    if cd <= 0.05 {
        return 0.0;
    }
    let up = if c[1].abs() > 0.95 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let cu = norm(cross(up, c));
    let cv = cross(c, cu);
    let (u, v) = (dot(l, cu) / cd, dot(l, cv) / cd);
    let m = (1.0 - smoothstep(hu - soft, hu + soft, u.abs()))
        * (1.0 - smoothstep(hv - soft, hv + soft, v.abs()));
    // slight falloff towards the edges, like a real softbox
    m * (1.0 - 0.3 * (u / hu).powi(2) - 0.15 * (v / hv).powi(2)).max(0.3)
}

/// Procedural studio (linear HDR radiance) in the studio frame. `key` = false: version
/// for diffuse irradiance, without the main softbox (the shadowed analytic key light
/// handles it) and with dimmed fill panels, to keep shadows readable.
fn sky(l: V3, key: bool) -> V3 {
    let y = l[1];
    let zen = [0.022, 0.023, 0.028];
    let hor = [0.11, 0.10, 0.09];
    let gnd = [0.012, 0.011, 0.010];
    let gh = [0.045, 0.040, 0.034];
    let up = mix(hor, zen, smoothstep(0.0, 0.5, y));
    let dn = mix(gh, gnd, smoothstep(0.0, 0.3, -y));
    let mut c = mix(dn, up, smoothstep(-0.025, 0.025, y));
    let k = if key { 1.0 } else { 0.3 };
    let mut add_p = |m: f32, col: V3| {
        if m > 0.0 {
            c = add(c, mul(col, m * k));
        }
    };
    if key {
        add_p(panel(l, KEY_L, 0.42, 0.30, 0.03), [20.0, 18.5, 16.0]);
    }
    add_p(panel(l, FILL_L, 0.45, 0.30, 0.06), [1.3, 1.5, 1.9]);
    add_p(panel(l, RIM_L, 0.30, 0.22, 0.03), [2.0, 2.1, 2.3]);
    // long thin zenith strip (streak reflection on chrome)
    add_p(
        panel(l, [0.0, 1.0, -0.12], 0.06, 0.9, 0.012),
        [7.0, 7.0, 7.3],
    );
    // two vertical tubes on the sides, above the horizon
    add_p(
        panel(l, [-0.95, 0.45, -0.3], 0.035, 0.3, 0.01),
        [4.0, 3.8, 3.5],
    );
    add_p(
        panel(l, [0.9, 0.45, -0.45], 0.035, 0.3, 0.01),
        [3.2, 3.4, 3.8],
    );
    c
}

/// Roughness of the prefiltered levels.
const ENV_RS: [f32; 7] = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0];

/// Prefiltered environment lighting (split-sum).
struct Env {
    /// Horizontal studio frame: camera right, towards the camera.
    hr: V3,
    hb: V3,
    spec: Vec<LatLong>,
    /// Irradiance / π (multiply by albedo).
    irr: LatLong,
}

fn radical_inverse(mut b: u32) -> f32 {
    b = b.reverse_bits();
    b as f32 * 2.328_306_4e-10
}

impl Env {
    fn new(hr: V3, hb: V3) -> Env {
        let base = LatLong::new(512, 256, 2, &|d| sky(d, true));
        let mut mips = vec![base];
        while mips.last().unwrap().h > 4 {
            let m = mips.last().unwrap().half();
            mips.push(m);
        }
        let texel0 = 4.0 * std::f32::consts::PI / (512.0 * 256.0);
        let mut spec = Vec::with_capacity(ENV_RS.len());
        for &r in &ENV_RS[1..] {
            let (w, h) = if r <= 0.1 {
                (256, 128)
            } else if r <= 0.2 {
                (128, 64)
            } else {
                (64, 32)
            };
            let a2 = (r * r) * (r * r);
            const NS: u32 = 128;
            let lvl = LatLong::new(w, h, 1, &|nrm| {
                // GGX importance sampling, N = V = R, mips filtered by pdf
                let up = if nrm[1].abs() > 0.99 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let tx = norm(cross(up, nrm));
                let ty = cross(nrm, tx);
                let (mut acc, mut wsum) = ([0.0; 3], 0.0);
                for i in 0..NS {
                    let (e1, e2) = ((i as f32 + 0.5) / NS as f32, radical_inverse(i));
                    let ct = ((1.0 - e2) / (1.0 + (a2 - 1.0) * e2)).sqrt();
                    let st = (1.0 - ct * ct).max(0.0).sqrt();
                    let (sp, cp) = (e1 * std::f32::consts::TAU).sin_cos();
                    let hh = add(add(mul(tx, st * cp), mul(ty, st * sp)), mul(nrm, ct));
                    let ld = sub(mul(hh, 2.0 * dot(nrm, hh)), nrm);
                    let nl = dot(nrm, ld);
                    if nl <= 0.0 {
                        continue;
                    }
                    let d = a2 / (std::f32::consts::PI * (ct * ct * (a2 - 1.0) + 1.0).powi(2));
                    let pdf = d / 4.0;
                    let lod = (0.5 * (1.0 / (NS as f32 * pdf * texel0)).log2() + 1.0)
                        .clamp(0.0, (mips.len() - 1) as f32);
                    let l0 = lod.floor() as usize;
                    let f = lod - l0 as f32;
                    let mut c = mips[l0].sample(ld);
                    if f > 0.0 && l0 + 1 < mips.len() {
                        c = mix(c, mips[l0 + 1].sample(ld), f);
                    }
                    acc = add(acc, mul(c, nl));
                    wsum += nl;
                }
                mul(acc, 1.0 / wsum.max(1e-6))
            });
            spec.push(lvl);
        }
        spec.insert(0, mips.swap_remove(0));
        // irradiance: direct integration of a small map without the main softbox
        let src = LatLong::new(64, 32, 4, &|d| sky(d, false));
        let dirs: Vec<(V3, f32)> = (0..src.w * src.h)
            .map(|i| {
                let (x, y) = (i % src.w, i / src.w);
                let v = (y as f32 + 0.5) / src.h as f32;
                let d = uv_dir((x as f32 + 0.5) / src.w as f32, v);
                let dw = (std::f32::consts::TAU / src.w as f32)
                    * (std::f32::consts::PI / src.h as f32)
                    * (v * std::f32::consts::PI).sin();
                (d, dw)
            })
            .collect();
        let irr = LatLong::new(32, 16, 1, &|nrm| {
            let mut e = [0.0; 3];
            for (i, (d, dw)) in dirs.iter().enumerate() {
                let c = dot(nrm, *d);
                if c > 0.0 {
                    e = add(e, mul(src.px[i], c * dw));
                }
            }
            mul(e, std::f32::consts::FRAC_1_PI)
        });
        Env { hr, hb, spec, irr }
    }

    fn local(&self, d: V3) -> V3 {
        [dot(d, self.hr), d[1], dot(d, self.hb)]
    }

    /// Prefiltered radiance in direction `d` (world) for roughness `r`.
    fn spec(&self, d: V3, r: f32) -> V3 {
        let l = self.local(d);
        let r = r.clamp(0.0, 1.0);
        let i = ENV_RS
            .iter()
            .rposition(|&x| x <= r)
            .unwrap_or(0)
            .min(ENV_RS.len() - 2);
        let f = ((r - ENV_RS[i]) / (ENV_RS[i + 1] - ENV_RS[i])).clamp(0.0, 1.0);
        let a = self.spec[i].sample(l);
        if f < 1e-3 {
            return a;
        }
        mix(a, self.spec[i + 1].sample(l), f)
    }

    fn irr(&self, n: V3) -> V3 {
        self.irr.sample(self.local(n))
    }
}

/// Background colour (linear, after tone mapping) at normalized (x, y).
fn background(bg: Background, cam: &Camera, env: &Env, expo: f32, x: f64, y: f64) -> V3 {
    let (x, y) = (x as f32, y as f32);
    match bg {
        Background::Dark => {
            // dark vertical gradient + soft vignette
            let top = [0.016, 0.018, 0.026];
            let bot = [0.004, 0.0042, 0.0055];
            let c = mix(top, bot, smoothstep(0.0, 1.0, y));
            let (dx, dy) = (x - 0.5, y - 0.45);
            let v = 1.0 + 0.35 * (1.0 - smoothstep(0.0, 0.6, (dx * dx + dy * dy).sqrt()));
            mul(c, v)
        }
        Background::Light => {
            let c = mix(
                [0.80, 0.79, 0.76],
                [0.62, 0.61, 0.59],
                smoothstep(0.0, 1.0, y),
            );
            c.map(srgb_to_lin)
        }
        Background::Env => {
            let d = cam.ray(x as f64, y as f64);
            aces(mul(env.spec(d, 0.2), expo))
        }
    }
}

/// Mitchell-Netravali filter (B = C = 1/3), support [-2, 2].
fn mitchell(x: f32) -> f32 {
    let x = x.abs();
    let (b, c) = (1.0 / 3.0, 1.0 / 3.0);
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b))
            / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

/// Downsamples the supersampled (linear) image to sRGB RGB8, triangular dithering.
fn resolve(col: &[[f32; 3]], ws: usize, hs: usize, w: usize, h: usize, ss: usize) -> Vec<u8> {
    // weights: (offset in samples from o*ss, weight), normalized
    let taps: Vec<(i64, f32)> = if ss == 1 {
        vec![(0, 1.0)]
    } else {
        let r = 2 * ss as i64;
        let t: Vec<(i64, f32)> = (-r..r + ss as i64)
            .map(|k| (k, mitchell((k as f32 + 0.5) / ss as f32 - 0.5)))
            .filter(|(_, w)| w.abs() > 1e-6)
            .collect();
        let s: f32 = t.iter().map(|t| t.1).sum();
        t.into_iter().map(|(k, w)| (k, w / s)).collect()
    };
    // horizontal pass: ws×hs -> w×hs
    let mut tmp = vec![[0.0f32; 3]; w * hs];
    crate::par::rows(&mut tmp, w, |y, row| {
        let src = &col[y * ws..(y + 1) * ws];
        for (x, o) in row.iter_mut().enumerate() {
            let mut a = [0.0; 3];
            for &(k, wt) in &taps {
                let sx = (x as i64 * ss as i64 + k).clamp(0, ws as i64 - 1) as usize;
                a = add(a, mul(src[sx], wt));
            }
            *o = a;
        }
    });
    // vertical pass + encoding
    let mut out = vec![0u8; w * h * 3];
    crate::par::rows(&mut out, w * 3, |y, row| {
        for x in 0..w {
            let mut a = [0.0; 3];
            for &(k, wt) in &taps {
                let sy = (y as i64 * ss as i64 + k).clamp(0, hs as i64 - 1) as usize;
                a = add(a, mul(tmp[sy * w + x], wt));
            }
            // triangular ±1 LSB dithering against banding in the dark gradient
            let n = ign(x as f32, y as f32) + ign(x as f32 + 37.0, y as f32 + 11.0) - 1.0;
            for k in 0..3 {
                row[x * 3 + k] = (lin_to_srgb(a[k]) * 255.0 + 0.5 + n).clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}

struct Camera {
    eye: V3,
    r: V3,
    u: V3,
    f: V3,
    tan: f32,
    aspect: f32,
    near: f32,
    dist: f32,
    /// Direction towards the key light (world).
    key: V3,
    /// Horizontal studio frame (right, towards the camera).
    hr: V3,
    hb: V3,
}

impl Camera {
    fn new(bbox: (V3, V3), view: View, aspect: f32) -> Camera {
        let center = mul(add(bbox.0, bbox.1), 0.5);
        let (back, target, dist, fov) = match view {
            View::LookAt { eye, target, fov } => {
                let d = sub(eye, target);
                let l = dot(d, d).sqrt().max(1e-4);
                (mul(d, 1.0 / l), target, Some(l), fov)
            }
            _ => {
                let (az, el, target, dist) = match view {
                    View::Overview => (28.0, 12.0, None, None),
                    View::Auto34 => (-35.0, 25.0, None, None),
                    View::Closeup { target, dist } => (18.0, 8.0, Some(target), Some(dist)),
                    View::Orbit {
                        azimuth,
                        elevation,
                        target,
                        dist,
                    } => (azimuth, elevation, target, dist),
                    View::LookAt { .. } => unreachable!(),
                };
                let (az, el) = (f32::to_radians(az), f32::to_radians(el));
                let back = [az.sin() * el.cos(), el.sin(), az.cos() * el.cos()]; // target -> camera
                (back, target.unwrap_or(center), dist, FOV_DEG)
            }
        };
        let tan = (fov.clamp(1.0, 170.0).to_radians() * 0.5).tan();
        let f = mul(back, -1.0);
        let r = if f[1].abs() > 0.999 {
            [1.0, 0.0, 0.0]
        } else {
            norm(cross(f, [0.0, 1.0, 0.0]))
        };
        let u = cross(r, f);
        let dist = dist.unwrap_or_else(|| {
            // smallest distance keeping the 8 bbox corners in view (+6% margin)
            let mut d = 0.0f32;
            for i in 0..8 {
                let c = [
                    if i & 1 == 0 { bbox.0[0] } else { bbox.1[0] },
                    if i & 2 == 0 { bbox.0[1] } else { bbox.1[1] },
                    if i & 4 == 0 { bbox.0[2] } else { bbox.1[2] },
                ];
                let p = sub(c, target);
                let toward = dot(p, back);
                d = d
                    .max(dot(p, r).abs() / (tan * aspect) + toward)
                    .max(dot(p, u).abs() / tan + toward);
            }
            d * 1.06
        });
        let dist = dist.max(1e-3);
        let eye = add(target, mul(back, dist));
        // studio frame: rotates with the view azimuth, to keep the light
        // "top-left-front" whatever the view
        let hb = {
            let b = [back[0], 0.0, back[2]];
            if dot(b, b) > 1e-6 {
                norm(b)
            } else {
                norm(cross([0.0, 1.0, 0.0], r))
            }
        };
        let hr = norm(cross([0.0, 1.0, 0.0], hb));
        let hr = if dot(hr, r) < 0.0 { mul(hr, -1.0) } else { hr };
        let key = norm(add(
            add(mul(hr, KEY_L[0]), [0.0, KEY_L[1], 0.0]),
            mul(hb, KEY_L[2]),
        ));
        Camera {
            eye,
            r,
            u,
            f,
            tan,
            aspect,
            near: (dist * 0.01).clamp(1e-4, 0.05),
            dist,
            key,
            hr,
            hb,
        }
    }
    fn to_cam(&self, p: V3) -> V3 {
        let d = sub(p, self.eye);
        [dot(d, self.r), dot(d, self.u), dot(d, self.f)]
    }
    /// World point at normalized screen position (x, y) and camera depth `z`.
    fn unproject(&self, x: f64, y: f64, z: f32) -> V3 {
        let cx = (x as f32 * 2.0 - 1.0) * self.tan * self.aspect * z;
        let cy = (1.0 - y as f32 * 2.0) * self.tan * z;
        add(
            add(self.eye, mul(self.r, cx)),
            add(mul(self.u, cy), mul(self.f, z)),
        )
    }
    /// View ray direction at normalized (x, y).
    fn ray(&self, x: f64, y: f64) -> V3 {
        norm(sub(self.unproject(x, y, 1.0), self.eye))
    }
}

/// ACES tone mapping (S. Hill's fit: RRT + ODT, input/output matrices).
fn aces(c: V3) -> V3 {
    let i = [
        0.59719 * c[0] + 0.35458 * c[1] + 0.04823 * c[2],
        0.07600 * c[0] + 0.90834 * c[1] + 0.01566 * c[2],
        0.02840 * c[0] + 0.13383 * c[1] + 0.83777 * c[2],
    ]
    .map(|v| {
        let v = v.max(0.0);
        (v * (v + 0.024_578_6) - 0.000_090_537) / (v * (0.983_729 * v + 0.432_951) + 0.238_081)
    });
    [
        1.60475 * i[0] - 0.53108 * i[1] - 0.07367 * i[2],
        -0.10208 * i[0] + 1.10813 * i[1] - 0.00605 * i[2],
        -0.00327 * i[0] - 0.07276 * i[1] + 1.07602 * i[2],
    ]
    .map(|v| v.clamp(0.0, 1.0))
}

/// Writes an RGB8 PNG.
pub fn write_png(path: &Path, w: u32, h: u32, rgb: &[u8]) -> Result<(), String> {
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let png = crate::util::png(w, h, 3, rgb)?;
    std::fs::write(path, png).map_err(|e| format!("{}: {e}", path.display()))
}

/// Syntax of `forma-tex preview` (options after the two paths).
pub const CLI_USAGE: &str = "sculta tex preview <scene.glb> <out.png> [--size 1200x900] [--view overview|34] [--mat name [--dist m]] [--cam ex,ey,ez:tx,ty,tz[:fov] [--unit mm] | --cam-gltf ex,ey,ez:tx,ty,tz[:fov]] [--ss 1|2|3] [--exposure EV] [--bg dark|light|env] [--floor on|off]\n\
  --cam       eye:target[:fov] in script coordinates (Z up, script units, as in the .sculta; unit read from the GLB, else --unit, else m)\n\
  --cam-gltf  eye:target[:fov] in glTF coordinates (Y up, metres)";

fn parse_v3(s: &str) -> Option<V3> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse().ok())
        .collect::<Option<_>>()?;
    (v.len() == 3 && v.iter().all(|x| x.is_finite())).then(|| [v[0], v[1], v[2]])
}

/// `--cam ex,ey,ez:tx,ty,tz[:fov]` in script coordinates (Z up, `meters_per_unit` metres per
/// unit) -> `View::LookAt` in the frame of a GLB that is Y-up (`yup`, script y = glTF -z) or not.
pub fn parse_cam_script(s: &str, meters_per_unit: f32, yup: bool) -> Result<View, String> {
    let to_gltf = |p: V3| {
        let p = [
            p[0] * meters_per_unit,
            p[1] * meters_per_unit,
            p[2] * meters_per_unit,
        ];
        if yup {
            [p[0], p[2], -p[1]]
        } else {
            p
        }
    };
    match parse_cam(s).map_err(|e| e.replace("(metres, degrees)", "(script units, degrees)"))? {
        View::LookAt { eye, target, fov } => Ok(View::LookAt {
            eye: to_gltf(eye),
            target: to_gltf(target),
            fov,
        }),
        v => Ok(v),
    }
}

/// A look-at view from script coordinates (Z up, script units) as the CLI's `--camera`
/// frame gives them; `fov` in degrees.
pub fn look_at_script(eye: V3, target: V3, fov: f32, meters_per_unit: f32) -> Result<View, String> {
    let g = |p: V3| {
        [
            p[0] * meters_per_unit,
            p[2] * meters_per_unit,
            -p[1] * meters_per_unit,
        ]
    };
    let (eye, target) = (g(eye), g(target));
    if !(fov > 1.0 && fov < 170.0) || dot(sub(eye, target), sub(eye, target)) < 1e-12 {
        return Err(format!(
            "camera: eye must differ from target and fov lie in 1..170 (got {fov})"
        ));
    }
    Ok(View::LookAt { eye, target, fov })
}

/// `--cam-gltf ex,ey,ez:tx,ty,tz[:fov]` (glTF: Y up, metres) -> `View::LookAt` (fov 40° by
/// default).
pub fn parse_cam(s: &str) -> Result<View, String> {
    let err = || format!("--cam {s}: expected ex,ey,ez:tx,ty,tz[:fov] (metres, degrees)");
    let p: Vec<&str> = s.split(':').collect();
    if !(2..=3).contains(&p.len()) {
        return Err(err());
    }
    let eye = parse_v3(p[0]).ok_or_else(err)?;
    let target = parse_v3(p[1]).ok_or_else(err)?;
    let fov = match p.get(2) {
        Some(f) => f
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|f| *f > 1.0 && *f < 170.0)
            .ok_or_else(err)?,
        None => 40.0,
    };
    if dot(sub(eye, target), sub(eye, target)) < 1e-8 {
        return Err(err());
    }
    Ok(View::LookAt { eye, target, fov })
}

/// `preview` subcommand: `args` = arguments after "preview".
/// View priority: `--cam` > `--mat` > `--view`.
pub fn cli(args: &[String]) -> Result<(), String> {
    let flag = |name: &str| -> Option<&str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    };
    let mut pos = vec![];
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
        } else {
            pos.push(args[i].as_str());
            i += 1;
        }
    }
    let usage = || format!("usage: {CLI_USAGE}");
    let (inp, outp) = (
        *pos.first().ok_or_else(usage)?,
        *pos.get(1).ok_or_else(usage)?,
    );
    let (w, h) = match flag("--size") {
        Some(s) => s
            .split_once('x')
            .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
            .filter(|&(a, b)| a > 0 && b > 0 && a <= 16384 && b <= 16384)
            .ok_or(format!("--size {s}: expected WxH, e.g. 1600x1000"))?,
        None => (1200, 900),
    };
    let mut o = RenderOpts::default();
    if let Some(s) = flag("--ss") {
        o.ss = s
            .parse()
            .ok()
            .filter(|n| (1..=4).contains(n))
            .ok_or(format!("--ss {s}: 1, 2, 3 or 4"))?;
    }
    if let Some(s) = flag("--exposure") {
        o.exposure = s
            .parse()
            .ok()
            .filter(|x: &f32| x.is_finite())
            .ok_or(format!("--exposure {s}: expected a number (EV)"))?;
    }
    if let Some(s) = flag("--bg") {
        o.bg = Background::parse(s).ok_or(format!("--bg {s}: dark, light or env"))?;
    }
    if let Some(s) = flag("--floor") {
        o.floor = match s {
            "on" | "1" | "oui" => true,
            "off" | "0" | "non" => false,
            _ => return Err(format!("--floor {s}: on or off")),
        };
    }
    let t = std::time::Instant::now();
    let sc = Scene::load(Path::new(inp))?;
    let t_load = t.elapsed();
    let view = if let Some(c) = flag("--cam-gltf") {
        parse_cam(c)?
    } else if let Some(c) = flag("--cam") {
        let k = match (flag("--unit"), sc.script_unit) {
            (Some(u), _) => sculta_core::units::Unit::parse(u)
                .map_err(|e| format!("--unit: {e}"))?
                .meters_per_unit() as f32,
            (None, Some(k)) => k,
            (None, None) => {
                eprintln!("NOTE: {inp} records no script unit: --cam taken in metres (set --unit mm, or use --cam-gltf)");
                1.0
            }
        };
        parse_cam_script(c, k, sc.script_yup)?
    } else if let Some(m) = flag("--mat") {
        let (a, b) = sc
            .material_bbox(m)
            .ok_or(format!("preview: material '{m}' not found"))?;
        let c = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, b[2]];
        let d: f32 = match flag("--dist") {
            Some(x) => x
                .parse()
                .ok()
                .filter(|d: &f32| *d > 0.0)
                .ok_or(format!("--dist {x}: expected a distance in metres"))?,
            None => 0.45,
        };
        View::Closeup { target: c, dist: d }
    } else {
        match flag("--view") {
            Some("34") | Some("auto34") => View::Auto34,
            Some("overview") | None => View::Overview,
            Some(v) => return Err(format!("--view {v}: overview or 34")),
        }
    };
    let t = std::time::Instant::now();
    let img = sc.render_with(w, h, view, &o);
    let t_render = t.elapsed();
    write_png(Path::new(outp), w, h, &img)?;
    println!(
        "{outp}: {w}x{h} ss{} ({} triangles) load {:.2} s, render {:.2} s",
        o.ss,
        sc.triangle_count(),
        t_load.as_secs_f32(),
        t_render.as_secs_f32()
    );
    Ok(())
}

#[cfg(test)]
/// Loads `glb_path`, renders `view` at `w`×`h` and writes it as PNG to `out_png`
/// (the parent directory is created). For several views of the same file, prefer
/// `Scene::load` then `Scene::render` (textures are decoded only once).
pub fn render_glb(
    glb_path: &Path,
    out_png: &Path,
    w: u32,
    h: u32,
    view: View,
) -> Result<(), String> {
    let scene = Scene::load(glb_path)?;
    let rgb = scene.render(w, h, view);
    write_png(out_png, w, h, &rgb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn cam_in_script_coordinates() {
        // script (Z up, mm) -> glTF (Y up, m): (x, y, z) mm -> (x, z, -y) / 1000
        let la = |v: View| match v {
            View::LookAt { eye, target, fov } => (eye, target, fov),
            v => panic!("{v:?}"),
        };
        let (e, t, f) = la(parse_cam_script("1000,-2000,500:0,300,0:30", 1e-3, true).unwrap());
        assert_eq!((e, t, f), ([1.0, 0.5, 2.0], [0.0, 0.0, -0.3], 30.0));
        let (e, _, f) = la(parse_cam_script("1,2,3:0,0,0", 2.0, false).unwrap());
        assert_eq!((e, f), ([2.0, 4.0, 6.0], 40.0));
        assert!(parse_cam_script("1,2:0,0,0", 1.0, true)
            .unwrap_err()
            .contains("script units"));
        // the GLB records the script unit; the same view either way renders the same image
        let mut m = sculta_core::primitives::make_box(400.0, 200.0, 100.0, 1);
        m.materials = vec![sculta_core::Material::default()];
        let unit = sculta_core::units::Unit::Millimeter;
        let glb = sculta_core::export::write_glb_bytes_with_unit(&m, true, unit).unwrap();
        let sc = Scene::from_bytes(&glb).unwrap();
        assert_eq!((sc.script_unit, sc.script_yup), (Some(1e-3), true));
        let k = sc.script_unit.unwrap();
        let a = sc.render(
            48,
            32,
            parse_cam_script("600,-900,700:0,0,0:35", k, true).unwrap(),
        );
        let b = sc.render(48, 32, parse_cam("0.6,0.7,0.9:0,0,0:35").unwrap());
        let d = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max();
        assert!(d <= Some(2), "{d:?}");
    }

    #[test]
    fn preview_node_dag_bounded() {
        // node i has node i+1 twice as child: 2^40 paths, the walk must stop early
        let n = 40;
        let nodes: Vec<Value> = (0..n)
            .map(|i| {
                if i + 1 < n {
                    serde_json::json!({"mesh": 0, "children": [i + 1, i + 1]})
                } else {
                    serde_json::json!({"mesh": 0})
                }
            })
            .collect();
        let doc = serde_json::json!({"nodes": nodes, "scenes": [{"nodes": [0]}]});
        let t = Instant::now();
        let inst = instances(&doc);
        assert!(inst.len() <= MAX_NODE_VISITS);
        // 2^40 paths would never end: a loose bound, the suite may share a busy machine
        assert!(t.elapsed().as_secs_f32() < 30.0);
    }
}
