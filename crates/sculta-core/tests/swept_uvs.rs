//! Tube and sweep walls carry metric UVs: `u` the length along the path, `v` the perimeter
//! around the section, continuous across path segments (stitches, stripes along a strap).
use sculta_core::math::Vec3;
use sculta_core::primitives::{make_sweep, make_tube};
use sculta_core::texuv::metric_uvs;

#[test]
fn tube_and_sweep_walls_run_their_uvs_along_the_path() {
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.3, 0.0, 0.0), Vec3::new(0.3, 0.4, 0.0)];
    let t = make_tube(&path, 0.01, 16, false, 1).unwrap();
    let us: Vec<f32> = (0..t.faces.len())
        .filter(|&fi| t.faces[fi].uvs.len() == t.faces[fi].verts.len())
        .flat_map(|fi| metric_uvs(&t, fi, 1.0))
        .map(|uv| uv[0])
        .collect();
    let max = us.iter().copied().fold(f32::MIN, f32::max);
    assert!((max - 0.7).abs() < 0.02, "u runs the 0.7 m path: {max}");
    let s = make_sweep(&[(-0.02, -0.002), (0.02, -0.002), (0.02, 0.002), (-0.02, 0.002)], &path, false, 1).unwrap();
    let vs: Vec<f32> = (0..s.faces.len())
        .filter(|&fi| s.faces[fi].uvs.len() == s.faces[fi].verts.len())
        .flat_map(|fi| metric_uvs(&s, fi, 1.0))
        .map(|uv| uv[1])
        .collect();
    let vmax = vs.iter().copied().fold(f32::MIN, f32::max);
    assert!((vmax - 0.088).abs() < 0.005, "v runs the 88 mm section: {vmax}");
}
