//! Extension outputs (`coat`, `specular`, `ior`, `sheen`, `aniso`, `transmission`, `subsurface`): 8-bit planes, constants
//! detected across the programs of a material, and their glTF `KHR_materials_*` wiring (a
//! constant becomes a factor, a varying output a lossless map, JPEG past [`EXT_PNG_BUDGET`]).
use super::encode::{jpeg_bytes, png_bytes, q8, Maps};

/// A PNG extension map above this many bytes is written as a JPEG of quality [`EXT_JPEG_Q`].
pub(super) const EXT_PNG_BUDGET: usize = 512 << 10;
const EXT_JPEG_Q: u8 = 92;
use super::Glb;
use crate::eval::Ty;
use crate::{extra, Compiled, EXTRAS};
use serde_json::{json, Map, Value};

/// 8-bit encoding of extension output `i`: a colour as is (sRGB), a float over its range.
pub(super) fn q_extra(i: usize, v: [f32; 3]) -> [u8; 3] {
    let x = &EXTRAS[i];
    if x.color {
        [q8(v[0]), q8(v[1]), q8(v[2])]
    } else {
        [q8((v[0] - x.range.0) / (x.range.1 - x.range.0)); 3]
    }
}

/// Inverse of [`q_extra`] for a float output.
fn dq(i: usize, b: u8) -> f32 {
    let (lo, hi) = EXTRAS[i].range;
    lo + (hi - lo) * b as f32 / 255.0
}

/// Value of extension output `i` when every program sets it to the same constant.
pub(super) fn constant(cs: &[&Compiled], i: usize) -> Option<[f32; 3]> {
    let x = &EXTRAS[i];
    let mut out: Option<[f32; 3]> = None;
    for c in cs {
        let &(_, slot, ty) = c.extras.iter().find(|e| e.0 == i)?;
        let v = c.const_slot(slot)?;
        let v = if ty == Ty::F {
            [v[0]; 3]
        } else {
            [v[0], v[1], v[2]]
        };
        let v = v.map(|y| y.clamp(x.range.0, x.range.1));
        if out.is_some_and(|o| o != v) {
            return None;
        }
        out = Some(v);
    }
    out
}

/// An extension output over the material: absent (default), one value, or a map (plane).
enum Val<'a> {
    Fixed([f32; 3]),
    Map(&'a [u8]),
}

use sculta_core::export::srgb_to_linear as srgb_lin;

/// Writes the extensions of material `mi` from the planes of `maps` (`consts`: the constant
/// value of each plane, if any). Returns (bytes of the images added, warnings).
pub(super) fn wire(
    glb: &mut Glb,
    mi: usize,
    name: &str,
    maps: &Maps,
    consts: &[Option<[f32; 3]>],
    sampler: usize,
) -> Result<(usize, Vec<String>), String> {
    let (w, h) = (maps.w, maps.h);
    let val = |i: usize| -> Val {
        match maps.extra.iter().position(|p| p.0 == i) {
            None => Val::Fixed([EXTRAS[i].default; 3]),
            Some(k) => match consts.get(k).copied().flatten() {
                Some(v) => Val::Fixed(v),
                None => Val::Map(&maps.extra[k].1),
            },
        }
    };
    let set = |i: usize| maps.extra.iter().any(|p| p.0 == i);
    let (mut bytes, mut warn) = (0usize, vec![]);
    let mut image = |glb: &mut Glb, ch: u8, data: Vec<u8>, what: &str| -> Result<usize, String> {
        let mut img = (png_bytes(w, h, ch, &data)?, "image/png");
        // a large scalar map (coat, transmission, subsurface) goes JPEG like a normal map;
        // directions (aniso) and alpha-packed maps stay lossless
        if ch == 3 && what != "aniso" && img.0.len() > EXT_PNG_BUDGET {
            let j = jpeg_bytes(w, h, &data, EXT_JPEG_Q)?;
            if j.len() < img.0.len() {
                img = (j, "image/jpeg");
            }
        }
        bytes += img.0.len();
        let im = glb.add_image(img.0, img.1, &format!("{name}_{what}"));
        Ok(glb.add_texture(im, sampler, &format!("{name}_{what}")))
    };
    // factor of a float output, or 1 and the texture's index
    fn put(e: &mut Map<String, Value>, v: &Val, factor: &str, tex: &str, t: Option<usize>) {
        match (v, t) {
            (Val::Fixed(x), _) => {
                e.insert(factor.into(), json!(x[0]));
            }
            (Val::Map(_), Some(t)) => {
                e.insert(factor.into(), json!(1.0));
                e.insert(tex.into(), json!({ "index": t }));
            }
            (Val::Map(_), None) => {}
        }
    }
    let byte = |v: &Val, i: usize, k: usize| -> u8 {
        match v {
            Val::Map(p) => p[k * 3],
            Val::Fixed(x) => q_extra(i, *x)[0],
        }
    };
    let n = (w * h) as usize;

    // clearcoat: R = coat, G = coat roughness
    let (ic, icr) = (extra("coat"), extra("coat_rough"));
    let (c, cr) = (val(ic), val(icr));
    if set(ic) && !matches!(c, Val::Fixed(x) if x[0] == 0.0) {
        let t = if matches!(c, Val::Map(_)) || matches!(cr, Val::Map(_)) {
            let data = (0..n)
                .flat_map(|k| [byte(&c, ic, k), byte(&cr, icr, k), 0])
                .collect();
            Some(image(glb, 3, data, "coat")?)
        } else {
            None
        };
        let mut e = Map::new();
        put(&mut e, &c, "clearcoatFactor", "clearcoatTexture", t);
        put(
            &mut e,
            &cr,
            "clearcoatRoughnessFactor",
            "clearcoatRoughnessTexture",
            t,
        );
        glb.set_material_extension(mi, "KHR_materials_clearcoat", Value::Object(e));
    }
    // specular: strength of the dielectric reflection (A channel)
    let is = extra("specular");
    let sp = val(is);
    if set(is) && !matches!(sp, Val::Fixed(x) if x[0] == 1.0) {
        let t = match sp {
            Val::Map(_) => {
                let data = (0..n)
                    .flat_map(|k| [255, 255, 255, byte(&sp, is, k)])
                    .collect();
                Some(image(glb, 4, data, "specular")?)
            }
            Val::Fixed(_) => None,
        };
        let mut e = Map::new();
        put(&mut e, &sp, "specularFactor", "specularTexture", t);
        glb.set_material_extension(mi, "KHR_materials_specular", Value::Object(e));
    }
    // ior: a material constant in glTF
    let ii = extra("ior");
    if set(ii) {
        let v = match val(ii) {
            Val::Fixed(x) => x[0],
            Val::Map(p) => {
                let m = p.iter().step_by(3).map(|&b| dq(ii, b)).sum::<f32>() / n.max(1) as f32;
                warn.push(format!(
                    "{name}: ior varies over the texture; its mean {m:.2} is used"
                ));
                m
            }
        };
        if (v - 1.5).abs() > 1e-6 {
            glb.set_material_extension(mi, "KHR_materials_ior", json!({ "ior": v }));
        }
    }
    // sheen: RGB = colour (sRGB), A = roughness
    let (ish, isr) = (extra("sheen"), extra("sheen_rough"));
    let (sh, sr) = (val(ish), val(isr));
    if set(ish) && !matches!(sh, Val::Fixed(x) if x == [0.0; 3]) {
        let t = if matches!(sh, Val::Map(_)) || matches!(sr, Val::Map(_)) {
            let data = (0..n)
                .flat_map(|k| {
                    let c = match sh {
                        Val::Map(p) => [p[k * 3], p[k * 3 + 1], p[k * 3 + 2]],
                        Val::Fixed(x) => q_extra(ish, x),
                    };
                    [c[0], c[1], c[2], byte(&sr, isr, k)]
                })
                .collect();
            Some(image(glb, 4, data, "sheen")?)
        } else {
            None
        };
        let mut e = Map::new();
        match (&sh, t) {
            (Val::Fixed(x), _) => {
                e.insert("sheenColorFactor".into(), json!(x.map(srgb_lin)));
            }
            (Val::Map(_), Some(t)) => {
                e.insert("sheenColorFactor".into(), json!([1.0, 1.0, 1.0]));
                e.insert("sheenColorTexture".into(), json!({ "index": t }));
            }
            (Val::Map(_), None) => {}
        }
        put(
            &mut e,
            &sr,
            "sheenRoughnessFactor",
            "sheenRoughnessTexture",
            t,
        );
        glb.set_material_extension(mi, "KHR_materials_sheen", Value::Object(e));
    }
    // anisotropy: RG = direction in tangent space, B = strength
    let (ia, iar) = (extra("aniso"), extra("aniso_rot"));
    let (a, ar) = (val(ia), val(iar));
    if set(ia) && !matches!(a, Val::Fixed(x) if x[0] == 0.0) {
        let e = match (&a, &ar) {
            (Val::Fixed(s), Val::Fixed(r)) => json!({
                "anisotropyStrength": s[0],
                "anisotropyRotation": r[0].to_radians(),
            }),
            _ => {
                let data = (0..n)
                    .flat_map(|k| {
                        let r = match ar {
                            Val::Map(p) => dq(iar, p[k * 3]),
                            Val::Fixed(x) => x[0],
                        }
                        .to_radians();
                        [
                            q8(r.cos() * 0.5 + 0.5),
                            q8(r.sin() * 0.5 + 0.5),
                            byte(&a, ia, k),
                        ]
                    })
                    .collect();
                let t = image(glb, 3, data, "aniso")?;
                json!({ "anisotropyStrength": 1.0, "anisotropyTexture": { "index": t } })
            }
        };
        glb.set_material_extension(mi, "KHR_materials_anisotropy", e);
    }
    // transmission: light through a thin surface (glass), R channel
    let it = extra("transmission");
    let tr = val(it);
    if set(it) && !matches!(tr, Val::Fixed(x) if x[0] == 0.0) {
        let t = match tr {
            Val::Map(_) => {
                let data = (0..n).flat_map(|k| [byte(&tr, it, k), 0, 0]).collect();
                Some(image(glb, 3, data, "transmission")?)
            }
            Val::Fixed(_) => None,
        };
        let mut e = Map::new();
        put(&mut e, &tr, "transmissionFactor", "transmissionTexture", t);
        glb.set_material_extension(mi, "KHR_materials_transmission", Value::Object(e));
    }
    // volume: the body under a transmissive surface absorbs light over its thickness
    // (KHR_materials_volume); colour and distance are material constants in glTF
    let (ith, iac, iad) = (
        extra("thickness"),
        extra("attenuation_color"),
        extra("attenuation_distance"),
    );
    if set(ith) || set(iac) || set(iad) {
        let mean = |i: usize, v: Val, what: &str, warn: &mut Vec<String>| -> [f32; 3] {
            match v {
                Val::Fixed(x) => x,
                Val::Map(p) => {
                    let mut m = [0.0f32; 3];
                    for px in p.chunks(3) {
                        for c in 0..3 {
                            m[c] += dq(i, px[c]);
                        }
                    }
                    let m = m.map(|x| x / n.max(1) as f32);
                    warn.push(format!(
                        "{name}: {what} varies over the texture; its mean is used"
                    ));
                    m
                }
            }
        };
        let mut e = Map::new();
        let th = val(ith);
        if set(ith) {
            let t = match th {
                Val::Map(_) => {
                    // thicknessTexture reads G
                    let data = (0..n).flat_map(|k| [0, byte(&th, ith, k), 0]).collect();
                    Some(image(glb, 3, data, "thickness")?)
                }
                Val::Fixed(_) => None,
            };
            match t {
                Some(t) => {
                    e.insert("thicknessFactor".into(), json!(EXTRAS[ith].range.1));
                    e.insert("thicknessTexture".into(), json!({ "index": t }));
                }
                None => {
                    e.insert(
                        "thicknessFactor".into(),
                        json!(mean(ith, th, "thickness", &mut warn)[0]),
                    );
                }
            }
        }
        if set(iac) {
            let c = mean(iac, val(iac), "attenuation_color", &mut warn);
            e.insert("attenuationColor".into(), json!(c.map(srgb_lin)));
        }
        if set(iad) {
            let d = mean(iad, val(iad), "attenuation_distance", &mut warn)[0];
            if d > 0.0 {
                e.insert("attenuationDistance".into(), json!(d));
            }
        }
        if !set(extra("transmission")) && !set(extra("subsurface")) {
            warn.push(format!(
                "{name}: thickness/attenuation need `transmission` (or `subsurface`) to show"
            ));
        }
        glb.set_material_extension(mi, "KHR_materials_volume", Value::Object(e));
    }
    // subsurface: diffuse light through the surface, tinted (factor 1 × colour)
    let is = extra("subsurface");
    let ss = val(is);
    if set(is) && !matches!(ss, Val::Fixed(x) if x == [0.0; 3]) {
        let mut e = Map::new();
        e.insert("diffuseTransmissionFactor".into(), json!(1.0));
        match ss {
            Val::Fixed(x) => {
                e.insert(
                    "diffuseTransmissionColorFactor".into(),
                    json!(x.map(srgb_lin)),
                );
            }
            Val::Map(p) => {
                let t = image(glb, 3, p.to_vec(), "subsurface")?;
                e.insert(
                    "diffuseTransmissionColorTexture".into(),
                    json!({ "index": t }),
                );
            }
        }
        glb.set_material_extension(mi, "KHR_materials_diffuse_transmission", Value::Object(e));
    }
    Ok((bytes, warn))
}

/// Core output over the programs of a material: `Some(None)` unset, `Some(Some(v))` one
/// constant `v` everywhere, `None` varying (a map).
pub(super) fn core_const(
    cs: &[&Compiled],
    slot: impl Fn(&Compiled) -> Option<u16>,
) -> Option<Option<f32>> {
    let mut out: Option<Option<f32>> = None;
    for c in cs {
        let v = match slot(c) {
            None => None,
            Some(s) => Some(c.const_slot(s)?[0]),
        };
        if out.is_some_and(|o| o != v) {
            return None;
        }
        out = Some(v);
    }
    out
}

/// What the maps of a material need: (roughness, metalness, height) as [`core_const`] gives them.
pub(super) type Flat = (
    Option<Option<f32>>,
    Option<Option<f32>>,
    Option<Option<f32>>,
);

pub(super) fn flat(cs: &[&Compiled]) -> Flat {
    (
        core_const(cs, |c| c.rough),
        core_const(cs, |c| c.metal),
        core_const(cs, |c| c.height),
    )
}
