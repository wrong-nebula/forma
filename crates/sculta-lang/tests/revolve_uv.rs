//! Texture coordinates of a dense `revolve` are continuous from band to band and metric, like a
//! sphere's: a curved profile does not turn the texture into thin repeated strips.
use sculta_core::texuv::metric_uvs;
use sculta_core::{PolyMesh, Scene};
use sculta_lang::{eval_script, Dialect};

fn part(script: &str, name: &str) -> PolyMesh {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap_or_else(|e| panic!("{e}"));
    assert!(obs.ok, "{}", obs.text);
    PolyMesh::clone(s.get_part(name).expect("part"))
}

/// Largest gap between the UVs two wall faces give to the same vertex (seam
/// excluded: corners whose u differ by about the circumference), and the largest u difference
/// between corners of one face on the same meridian (shear).
fn seams_and_shear(m: &PolyMesh) -> (f64, f64) {
    let mut at: std::collections::HashMap<usize, Vec<[f32; 2]>> = std::collections::HashMap::new();
    let mut shear = 0.0f64;
    for fi in 0..m.faces.len() {
        let uv = metric_uvs(m, fi, 1.0);
        // walls only: a flat ring keeps its own planar frame, as caps always did
        if m.face_normal(fi).z.abs() < 0.999 {
            for (k, &v) in m.faces[fi].verts.iter().enumerate() {
                at.entry(v).or_default().push(uv[k]);
            }
        }
        // no shear: the corners of one wall face that sit on the same meridian share their u
        let c: Vec<(f64, f32)> = m.faces[fi]
            .verts
            .iter()
            .zip(&uv)
            .map(|(&v, t)| (m.verts[v].y.atan2(m.verts[v].x), t[0]))
            .collect();
        if m.face_normal(fi).z.abs() < 0.999 {
            for p in &c {
                for q in &c {
                    if (p.0 - q.0).abs() < 1e-6 {
                        shear = shear.max((p.1 - q.1).abs() as f64);
                    }
                }
            }
        }
    }
    let mut gap = 0.0f64;
    for uvs in at.values() {
        for p in uvs {
            for q in uvs {
                let du = (p[0] - q[0]).abs() as f64;
                if du < 0.3 {
                    gap = gap.max((p[1] - q[1]).abs() as f64);
                }
            }
        }
    }
    (gap, shear)
}

#[test]
fn dense_revolve_uvs_are_continuous_and_metric_like_a_sphere() {
    // the profile is written out point by point (33 points)
    let pts: Vec<String> = (1..32)
        .map(|k| {
            let t = std::f64::consts::PI * k as f64 / 32.0;
            format!("({:.6},{:.6})", 0.09 * t.sin(), 0.06 * (1.0 - t.cos()))
        })
        .collect();
    let rev = part(
        &format!("a = revolve([(0,0),{},(0,0.12)], segs=64)", pts.join(",")),
        "a",
    );
    let sph = part("b = sphere(0.09, segs=64, rings=32)", "b");
    let (g_rev, s_rev) = seams_and_shear(&rev);
    assert!(s_rev < 1e-5, "shear {s_rev}");
    let (g_sph, _) = seams_and_shear(&sph);
    assert!(g_rev < 1e-4, "band-to-band v gap {g_rev} (sphere {g_sph})");
    let pts: Vec<String> = (1..16)
        .map(|k| {
            let t = std::f64::consts::PI * k as f64 / 16.0;
            format!("({:.6},{:.6})", 0.05 + 0.04 * t.sin(), 0.006 * k as f64)
        })
        .collect();
    let mid = part(
        &format!(
            "c = revolve([(0.05,0),{},(0.05,0.096),(0.04,0.096),(0.04,0),(0.05,0)], segs=64)",
            pts.join(",")
        ),
        "c",
    );
    let (g_mid, s_mid) = seams_and_shear(&mid);
    assert!(g_mid < 1e-4 && s_mid < 1e-5, "gap {g_mid} shear {s_mid}");
}
