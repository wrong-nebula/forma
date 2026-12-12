use sculta_core::render::{render_camera_png_bytes_with_mode, Camera, RenderMode};
use sculta_core::{Scene, SceneError};
use std::fs;
use std::path::Path;

pub fn validate_mode(path: &Path, mode: RenderMode) -> Result<(), String> {
    if mode != RenderMode::Scale {
        return Ok(());
    }
    let camera: Camera = serde_json::from_slice(
        &fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("camera {}: {e}", path.display()))?;
    // Mirror `Frame::new`'s projection match so an unusable camera fails as a usage error
    // instead of surfacing later as `render failed`.
    let ortho_ok = matches!(camera.ortho_height, Some(h) if h.is_finite() && h > 0.0);
    if !ortho_ok || camera.fov_y_degrees.is_some() {
        return Err("render mode 'scale' requires an orthographic camera (ortho_height)".into());
    }
    Ok(())
}

pub fn render(
    scene: &Scene,
    all: bool,
    path: &Path,
    png: &Path,
    mode: RenderMode,
) -> Result<(), SceneError> {
    let camera: Camera = serde_json::from_slice(
        &fs::read(path)
            .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", path.display())))?,
    )
    .map_err(|e| SceneError::OpFailed(format!("camera {}: {e}", path.display())))?;
    let mesh = if all {
        scene.merged_scene_mesh()?
    } else {
        scene.merged_mesh(None)?
    };
    let image = render_camera_png_bytes_with_mode(&mesh, &camera, mode).map_err(SceneError::OpFailed)?;
    fs::write(png, image).map_err(|e| SceneError::OpFailed(format!("write {}: {e}", png.display())))
}
