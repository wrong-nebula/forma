use std::io::Write;
use std::process::{Command, Stdio};

fn run_sculta(args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let bin = env!("CARGO_BIN_EXE_sculta");
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta binary");
    if let Some(mut stdin) = child.stdin.take() {
        match stdin.write_all(stdin_data.as_bytes()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            Err(e) => panic!("write stdin to sculta: {e}"),
        }
    }
    let out = child.wait_with_output().expect("wait for sculta process");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn png_dimensions(bytes: &[u8]) -> (u32, u32) {
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "PNG signature");
    assert_eq!(&bytes[12..16], b"IHDR");
    (
        u32::from_be_bytes(bytes[16..20].try_into().expect("PNG width")),
        u32::from_be_bytes(bytes[20..24].try_into().expect("PNG height")),
    )
}

#[test]
fn render_modes_succeed_and_stay_deterministic() {
    let dir = std::env::temp_dir().join(format!("sculta_render_modes_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = "p = box(2,2,2) | shell(0.2,open_top=false)\n";

    for mode in ["section", "wire", "scale"] {
        let render = dir.join(format!("render_{mode}.png"));
        let render_path = render.to_str().unwrap();
        let (code, _, stderr) = run_sculta(
            &["render", "--mode", mode, "--view", "front", "--out", render_path, "-"],
            script,
        );
        assert_eq!(code, 0, "{mode}: stderr={stderr}");
        assert_eq!(png_dimensions(&std::fs::read(&render).unwrap()), (512, 512));

        let eval = dir.join(format!("eval_{mode}.png"));
        let eval_path = eval.to_str().unwrap();
        let (code, _, stderr) = run_sculta(
            &["eval", "--render", eval_path, "--mode", mode, "--view", "front", "-"],
            script,
        );
        assert_eq!(code, 0, "{mode}: stderr={stderr}");
        assert_eq!(png_dimensions(&std::fs::read(&eval).unwrap()), (512, 512));
    }

    let camera = dir.join("ortho.json");
    std::fs::write(
        &camera,
        r#"{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":256,"height":256,"ortho_height":4}"#,
    )
    .unwrap();
    for mode in ["section", "scale"] {
        let out = dir.join(format!("camera_{mode}.png"));
        let (code, _, stderr) = run_sculta(
            &[
                "render",
                "--camera",
                camera.to_str().unwrap(),
                "--mode",
                mode,
                "--out",
                out.to_str().unwrap(),
                "-",
            ],
            script,
        );
        assert_eq!(code, 0, "{mode}: stderr={stderr}");
        assert_eq!(png_dimensions(&std::fs::read(&out).unwrap()), (256, 256));
    }

    let first = dir.join("first.png");
    let second = dir.join("second.png");    for path in [&first, &second] {
        let (code, _, stderr) = run_sculta(
            &["render", "--mode", "wire", "--out", path.to_str().unwrap(), "-"],
            script,
        );
        assert_eq!(code, 0, "stderr={stderr}");
    }
    assert_eq!(std::fs::read(&first).unwrap(), std::fs::read(&second).unwrap());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn render_mode_usage_errors_exit_two() {
    let dir = std::env::temp_dir().join(format!("sculta_render_mode_errors_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = "p = box(2,2,2)\n";
    let png = dir.join("out.png");
    let svg = dir.join("out.svg");
    let camera = dir.join("perspective.json");
    let invalid_camera = dir.join("invalid.json");
    let zero_ortho = dir.join("zero_ortho.json");
    let both_projections = dir.join("both_projections.json");
    std::fs::write(
        &camera,
        r#"{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":256,"height":256,"fov_y_degrees":60}"#,
    )
    .unwrap();
    std::fs::write(
        &invalid_camera,
        r#"{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":256,"height":256}"#,
    )
    .unwrap();
    std::fs::write(
        &zero_ortho,
        r#"{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":256,"height":256,"ortho_height":0}"#,
    )
    .unwrap();
    std::fs::write(
        &both_projections,
        r#"{"eye":[3,-4,2],"target":[0,0,0],"up":[0,0,1],"width":256,"height":256,"ortho_height":4,"fov_y_degrees":60}"#,
    )
    .unwrap();

    for args in [
        vec!["render", "--mode", "bogus", "--out", png.to_str().unwrap(), "-"],
        vec!["render", "--mode", "--out", png.to_str().unwrap(), "-"],
        vec!["eval", "--mode", "wire", "-"],
        vec!["draw", "--mode", "section", "--out", svg.to_str().unwrap(), "-"],
        vec![
            "render",
            "--camera",
            camera.to_str().unwrap(),
            "--mode",
            "scale",
            "--out",
            png.to_str().unwrap(),
            "-",
        ],
        vec![
            "render",
            "--camera",
            invalid_camera.to_str().unwrap(),
            "--mode",
            "scale",
            "--out",
            png.to_str().unwrap(),
            "-",
        ],
        vec![
            "render",
            "--camera",
            zero_ortho.to_str().unwrap(),
            "--mode",
            "scale",
            "--out",
            png.to_str().unwrap(),
            "-",
        ],
        vec![
            "render",
            "--camera",
            both_projections.to_str().unwrap(),
            "--mode",
            "scale",
            "--out",
            png.to_str().unwrap(),
            "-",
        ],
    ] {
        let (code, _, stderr) = run_sculta(&args, script);
        assert_eq!(code, 2, "{args:?}: stderr={stderr}");
        assert!(stderr.contains("--mode"), "{args:?}: stderr={stderr}");
    }

    let jpg = dir.join("out.jpg");
    let (code, _, stderr) = run_sculta(
        &["render", "--mode", "wire", "--out", jpg.to_str().unwrap(), "-"],
        script,
    );
    assert_eq!(code, 2, "stderr={stderr}");
    assert!(stderr.contains("--out expects a .png path"), "stderr={stderr}");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn render_mode_output_failure_exits_one() {
    let missing = std::env::temp_dir()
        .join(format!("sculta_render_mode_missing_{}", std::process::id()))
        .join("out.png");
    let (code, _, stderr) = run_sculta(
        &["render", "--mode", "section", "--out", missing.to_str().unwrap(), "-"],
        "p = box(2,2,2)\n",
    );
    assert_eq!(code, 1, "stderr={stderr}");
    assert!(stderr.contains("render failed"), "stderr={stderr}");
}
