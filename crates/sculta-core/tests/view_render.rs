//! Single-view renderer: framing, sun shadows on the ground, emissive and textured materials.

use sculta_core::math::Vec3;
use sculta_core::view::{orbit_framing, render_view, Projection, ViewOpts};
use sculta_core::Material;

fn px(img: &sculta_core::texture::Rgba, x: u32, y: u32) -> [u8; 3] {
    let o = ((y * img.w + x) * 4) as usize;
    [img.px[o], img.px[o + 1], img.px[o + 2]]
}

fn luma(p: [u8; 3]) -> f64 {
    0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
}

fn cube() -> sculta_core::PolyMesh {
    let mut m = sculta_core::primitives::make_box(1.0, 1.0, 1.0, 1);
    m.translate(Vec3::new(0.0, 0.0, 0.5));
    m
}

#[test]
fn sun_from_the_west_casts_a_shadow_east_of_the_cube() {
    let m = cube();
    let opts = ViewOpts {
        projection: Projection::Ortho,
        yaw_deg: 0.0,
        pitch_deg: 90.0, // straight down: image x = world x, image up = world +y
        width: 128,
        height: 128,
        ortho_scale: Some(6.0),
        target: Some(Vec3::ZERO),
        sun_dir: Some(Vec3::new(-1.0, 0.0, 1.0)),
        ground: Some([0.6, 0.6, 0.6]),
        supersample: 1,
        ..Default::default()
    };
    let (img, warnings) = render_view(&[&m], &opts).unwrap();
    assert!(warnings.is_empty());
    assert_eq!((img.w, img.h), (128, 128));
    // 1 world unit = 128/6 px. Shadow falls on +x (east), lit ground on -x (west).
    let east = luma(px(&img, 64 + 16, 64));
    let west = luma(px(&img, 64 - 16, 64));
    assert!(east + 20.0 < west, "shadow east {east} vs lit west {west}");
}

#[test]
fn framing_fits_the_mesh_and_emissive_glows() {
    let mut m = cube();
    m.assign_material(Material { name: "lamp".into(), color: [0.0, 0.0, 0.0, 1.0], emissive: [1.0, 0.5, 0.1], ..Default::default() }, None);
    for projection in [Projection::Ortho, Projection::Persp] {
        let opts = ViewOpts { projection, width: 96, height: 64, supersample: 1, shadows: false, ..Default::default() };
        let (img, _) = render_view(&[&m], &opts).unwrap();
        assert_eq!((img.w, img.h), (96, 64));
        // Black albedo: whatever is orange in the centre is emission.
        let c = px(&img, 48, 32);
        assert!(c[0] > c[2] + 60, "{projection:?} centre {c:?} should glow orange");
        // Auto framing leaves sky around the object.
        let corner = px(&img, 1, 1);
        assert!(corner[2] > corner[0], "{projection:?} corner {corner:?} should be sky");
    }
}

#[test]
fn orbit_framing_is_constant_over_the_turntable() {
    let m = cube();
    let o = orbit_framing(&[&m], &ViewOpts::default());
    let scale = o.ortho_scale.unwrap();
    // The widest view of a unit cube is its diagonal; every frame uses one scale and target.
    assert!(scale >= 2f64.sqrt() && scale < 3.0, "scale {scale}");
    assert_eq!(o.target, Some(Vec3::new(0.0, 0.0, 0.5)));
}
