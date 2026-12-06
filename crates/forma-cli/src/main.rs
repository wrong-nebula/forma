//! forma: Unix-composable headless 3D modeling CLI for AI agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--json] [--scene] [--out FILE] [--render PNG] [--draw SVG] [file|-]
//!   forma render [--scene] [--no-fs] [--allow-import-dir DIR] [--size 512] [--view quad|front|back|right|left|top|iso] --out preview.png [file|-]
//!   forma draw [--scene] [--no-fs] [--allow-import-dir DIR] --out blueprint.svg [file|-]
//!   forma inspect [--unit m|cm|mm|um|in|ft] [--yup|--no-yup] [--json] <file.(glb|obj|stl)>
//!   forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]
//!   forma version | --version | -V

use forma_core::{LintOptions, MeshInvariants, Scene, Unit};
use forma_lang::{
    eval_script, is_invariant_violation_err, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE,
    SPEC_PIPE_GBNF,
};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{self, Command};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "forma {VERSION} — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\
         \n\
         USAGE:\n\
           forma eval [--scene] [--out FILE] [--render PNG] [--view VIEW] [--size 512] [--draw SVG] [--unit UNIT] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--critique] [--raw-box] [--json] [--dialect pipe|compact] [file|-]\n\
           forma lint [--unit UNIT] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--raw-box] [--json] [--dialect pipe|compact] [file|-]\n\
           forma render [--scene] [--no-fs] [--allow-import-dir DIR] [--size 512] [--view quad|front|back|right|left|top|iso] --out preview.png [file|-]\n\
           forma draw [--scene] [--no-fs] [--allow-import-dir DIR] --out blueprint.svg [file|-]\n\
           forma inspect [--unit m|cm|mm|um|in|ft] [--yup|--no-yup] [--json] <file.(glb|obj|stl)>\n\
           forma spec [--dialect pipe|compact] [--topic deform|curves|uv|remesh|scene|render] [--gbnf]\n\
           forma version | --version | -V\n\
           forma --help\n\
         \n\
         KEY OPTIONS:\n\
           --scene               Export/render/draw ALL named parts together\n\
                                 (default without --scene exports ONLY the last-modified part)\n\
           --out, -o FILE        Export mesh (.glb, .obj, .stl, .3mf, .step, .blend)\n\
           --render PNG          Render studio preview PNG (combine with --scene for full assembly)\n\
           --view VIEW           Preview angle: quad|front|back|right|left|top|iso (default: quad)\n\
           --size PX             Preview PNG size in pixels (default: 512)\n\
           --draw SVG            Emit 3-view orthographic blueprint SVG (combine with --scene for full assembly)\n\
           --unit, -u UNIT       Model unit: m|cm|mm|um|in|ft (default: m)\n\
           --strict/--no-strict  Enforce watertight manifold geometry (default: --strict)\n\
           --critique            Run deterministic craftsmanship lint & assembly contact checks\n\
           --json                Emit machine-readable JSON observation to stdout\n\
         \n\
         EXAMPLES:\n\
           forma eval --scene --out scene.glb --render preview.png scene.forma\n\
           forma spec --topic deform     # also: curves, uv, remesh, scene\n\
         \n\
         VIEW RENDER (any of these flags switches --render from the 4-view sheet to one camera):\n\
           --camera ortho|persp  --yaw 45  --pitch 55  --size 768  --fit 1.1 | --ortho-scale S  --fov 35\n\
           --target x,y,z  --sun camera-left|x,y,z  --sun-color r,g,b  --sun-strength 4.5  --sun-angle 5\n\
           --sky r,g,b  --sky-strength 0.9  --ground r,g,b  --ground-z Z  --no-shadows  --ss 2  --exposure 0\n\
           --parts a,b,c (render these parts together; default: the exported part)\n\
           --turntable out.mp4|frames_dir  --frames 120  --fps 30 (360 deg orbit; camera and sun turn together)\n\
           \n\
         RIGGED PARTS (skinned / animated glTF):\n\
           --clip-list  print each rigged part's clips and durations\n\
           --clip NAME  play this clip (exact or case-insensitive substring; default the first clip)\n\
           --time T     pose a --render still at T seconds into the clip\n\
           --anim out.mp4|frames_dir  --loops 1  --fps 30  render the clip in place with fixed framing\n\
           --in-place   cancel the hips' ground motion (root motion) during playback\n\
         \n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, I/O, or export error\n\
           2  Invalid CLI usage or flag\n\
           3  Strict manifold/invariant check failed"
    );
}

fn parse_num(flag: &str, val: &str) -> f64 {
    val.trim().parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or_else(|| {
        eprintln!("ERR: {flag} expects a number, got '{val}'");
        process::exit(2);
    })
}

/// Animation playback options for `render_views`.
#[derive(Default)]
struct AnimOpts {
    clip: Option<String>,
    time: Option<f64>,
    out: Option<PathBuf>,
    loops: usize,
    in_place: bool,
}

/// Streams rendered frames to ffmpeg (H.264) or, for a directory or without ffmpeg, to PNG files.
struct FrameSink {
    ffmpeg: Option<std::process::Child>,
    dir: PathBuf,
    n: usize,
}

impl FrameSink {
    fn is_video(out: &std::path::Path) -> bool {
        matches!(out.extension().and_then(|e| e.to_str()), Some("mp4" | "mov" | "mkv" | "webm"))
    }

    fn open(out: &std::path::Path, w: u32, h: u32, fps: u32) -> Result<Self, String> {
        let mut dir = out.to_path_buf();
        let ffmpeg = if Self::is_video(out) {
            let bin = std::env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".into());
            Command::new(&bin)
                .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
                .args(["-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
                .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"])
                .arg(out)
                .stdin(std::process::Stdio::piped())
                .spawn()
                .map_err(|e| {
                    dir = out.with_extension("frames");
                    eprintln!("WARN: cannot start {bin} ({e}); writing PNG frames to {} instead", dir.display());
                })
                .ok()
        } else {
            None
        };
        if ffmpeg.is_none() {
            std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        Ok(Self { ffmpeg, dir, n: 0 })
    }

    fn push(&mut self, img: &forma_core::texture::Rgba) -> Result<(), String> {
        match self.ffmpeg.as_mut() {
            Some(child) => {
                let rgb: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
                use std::io::Write;
                child.stdin.as_mut().ok_or("ffmpeg pipe closed")?.write_all(&rgb).map_err(|e| format!("ffmpeg pipe: {e}"))?;
            }
            None => {
                let f = self.dir.join(format!("{:04}.png", self.n));
                std::fs::write(&f, forma_core::view::png_bytes(img)).map_err(|e| format!("write {}: {e}", f.display()))?;
            }
        }
        self.n += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        if let Some(mut child) = self.ffmpeg.take() {
            drop(child.stdin.take());
            let status = child.wait().map_err(|e| format!("ffmpeg: {e}"))?;
            if !status.success() {
                return Err(format!("ffmpeg exited with {status}"));
            }
        }
        Ok(())
    }
}

/// Print each rigged part's animation clips.
fn print_clips(scene: &Scene) {
    let mut any = false;
    for name in scene.part_names() {
        let Ok(m) = scene.get_part(&name) else { continue };
        let Some(skin) = m.skin.as_ref() else { continue };
        any = true;
        let joints: std::collections::BTreeSet<usize> = skin.rig.joints.iter().map(|j| j.0).collect();
        println!("clips: {name}: {} joints, {} clips", joints.len(), skin.rig.clips.len());
        for c in &skin.rig.clips {
            println!("  - {} {:.2}s ({} channels)", c.name, c.duration, c.channels.len());
        }
    }
    if !any {
        println!("clips: no rigged or animated parts");
    }
}

/// Single-camera render, 360 degree turntable and/or clip playback of the chosen parts.
#[expect(clippy::too_many_arguments, reason = "one entry point for the CLI's render flags")]
fn render_views(
    scene: &Scene,
    parts: Option<&[String]>,
    opts: &forma_core::view::ViewOpts,
    png: Option<&PathBuf>,
    turntable: Option<&PathBuf>,
    frames: usize,
    fps: u32,
    anim: &AnimOpts,
) -> Result<(), String> {
    use forma_core::math::Vec3;
    use forma_core::view::{orbit_framing, png_bytes, render_view};
    use forma_core::PolyMesh;
    let owned: Vec<std::sync::Arc<PolyMesh>> = match parts {
        Some(names) => names
            .iter()
            .map(|n| scene.get_part(n).map(std::sync::Arc::clone).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?,
        None => vec![std::sync::Arc::new(scene.merged_mesh(None).map_err(|e| e.to_string())?)],
    };
    // The clip each part plays: the named one, else its first clip when playback was asked for.
    let animate = anim.clip.is_some() || anim.time.is_some() || anim.out.is_some();
    let clips: Vec<Option<usize>> = owned
        .iter()
        .map(|m| {
            let rig = &m.skin.as_ref()?.rig;
            match &anim.clip {
                Some(n) => rig.clip_index(n),
                None if animate && !rig.clips.is_empty() => Some(0),
                None => None,
            }
        })
        .collect();
    let duration = owned
        .iter()
        .zip(&clips)
        .filter_map(|(m, c)| Some(m.skin.as_ref()?.rig.clips[(*c)?].duration))
        .fold(None, |a: Option<f64>, d| Some(a.map_or(d, |a| a.max(d))));
    if animate && duration.is_none() {
        return Err(match &anim.clip {
            Some(n) => format!("no rendered part has a clip matching '{n}' (see --clip-list)"),
            None => "no rendered part has an animation clip (see --clip-list)".into(),
        });
    }
    let pose_at = |t: f64| -> Result<Vec<PolyMesh>, String> {
        owned.iter().zip(&clips).map(|(m, c)| forma_core::skin::posed(m, *c, t, anim.in_place)).collect()
    };
    // One loop of the clip at the frame rate (the last key equals the first in a looping clip).
    let per_loop = duration.map_or(1, |d| ((d * fps as f64).round() as usize).max(1));
    let loop_frames: Vec<Vec<PolyMesh>> = if duration.is_some() {
        (0..per_loop).map(|k| pose_at(k as f64 / fps as f64)).collect::<Result<_, _>>()?
    } else {
        vec![owned.iter().map(|m| (**m).clone()).collect()]
    };
    // A fixed ground and framing over the whole clip, so nothing bobs or zooms between frames.
    let (mut lo, mut hi) = (Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY), Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY));
    for m in loop_frames.iter().flatten() {
        for &v in &m.verts {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mut base = opts.clone();
    if duration.is_some() && base.ground_z.is_none() && lo.z.is_finite() {
        base.ground_z = Some(lo.z);
    }
    let mut warned = false;
    let mut report = |w: &[String]| {
        if !warned {
            for line in w {
                eprintln!("WARN: {line}");
            }
            warned = true;
        }
    };

    if let Some(path) = png {
        let still: Vec<PolyMesh> = if duration.is_some() { pose_at(anim.time.unwrap_or(0.0))? } else { loop_frames[0].clone() };
        let meshes: Vec<&PolyMesh> = still.iter().collect();
        let (img, w) = render_view(&meshes, &base)?;
        report(&w);
        std::fs::write(path, png_bytes(&img)).map_err(|e| format!("write {}: {e}", path.display()))?;
    }

    if let Some(out) = &anim.out {
        #[expect(clippy::redundant_clone, reason = "false positive: `base` frames the turntable below")]
        let mut v = base.clone();
        if v.ortho_scale.is_none() && v.target.is_none() && lo.x.is_finite() {
            v.bounds = Some((lo, hi));
        }
        if FrameSink::is_video(out) {
            v.width += v.width % 2;
            v.height += v.height % 2;
        }
        let mut sink = FrameSink::open(out, v.width, v.height, fps)?;
        for i in 0..per_loop * anim.loops.clamp(1, 1000) {
            let meshes: Vec<&PolyMesh> = loop_frames[i % per_loop].iter().collect();
            let (img, w) = render_view(&meshes, &v)?;
            report(&w);
            sink.push(&img)?;
        }
        sink.finish()?;
    }

    let Some(out) = turntable else { return Ok(()) };
    let frames = frames.clamp(1, 3600);
    let all: Vec<&PolyMesh> = loop_frames.iter().flatten().collect();
    let mut tt = orbit_framing(&all, &base);
    if FrameSink::is_video(out) {
        // yuv420p needs even dimensions.
        tt.width += tt.width % 2;
        tt.height += tt.height % 2;
    }
    let mut sink = FrameSink::open(out, tt.width, tt.height, fps)?;
    for i in 0..frames {
        let mut v = tt.clone();
        let turn = 360.0 * i as f64 / frames as f64;
        v.yaw_deg = tt.yaw_deg + turn;
        // An explicit sun turns with the camera too (camera-left already follows the yaw).
        // Yaw turns the camera clockwise seen from above, so rotate the sun by -turn about Z.
        if let Some(d) = tt.sun_dir {
            let (s, c) = (-turn.to_radians()).sin_cos();
            v.sun_dir = Some(Vec3::new(d.x * c - d.y * s, d.x * s + d.y * c, d.z));
        }
        // A clip keeps looping under the orbit.
        let meshes: Vec<&PolyMesh> = loop_frames[i % loop_frames.len()].iter().collect();
        let (img, w) = render_view(&meshes, &v)?;
        report(&w);
        sink.push(&img)?;
    }
    sink.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma {VERSION}");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--dialect" | "-d" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --dialect requires value (pipe|compact)");
                            process::exit(2);
                        }
                        dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--topic" | "-t" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --topic requires value (deform|curves|uv|remesh|scene)");
                            process::exit(2);
                        }
                        topic = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--gbnf" => {
                        gbnf = true;
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                    arg if topic.is_none() => {
                        topic = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected argument '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "inspect" => {
            let mut unit = Unit::default();
            let mut as_json = false;
            let mut yup: Option<bool> = None;
            let mut mesh_file: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--unit" | "-u" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                            process::exit(2);
                        }
                        unit = Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--yup" => {
                        yup = Some(true);
                        i += 1;
                    }
                    "--no-yup" => {
                        yup = Some(false);
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `forma inspect`. Run `forma --help`.");
                        process::exit(2);
                    }
                    arg if mesh_file.is_none() => {
                        mesh_file = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected extra argument '{arg}' for `forma inspect`");
                        process::exit(2);
                    }
                }
            }
            let Some(path_str) = mesh_file else {
                eprintln!("ERR: `forma inspect` requires a mesh file (.glb, .obj, or .stl)");
                process::exit(2);
            };
            let path = PathBuf::from(&path_str);
            let t0 = std::time::Instant::now();
            match forma_core::import::import_mesh_with_opts(&path, yup) {
                Ok(mesh) => {
                    let inv = MeshInvariants::compute(&mesh);
                    let feats = forma_core::features::extract_features(&mesh);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("mesh");
                    let text = format!(
                        "OK [{ms:.2}ms]\n{}\n{}",
                        inv.summary_line(name),
                        feats.summary(name, unit)
                    );
                    if as_json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "ok": true,
                                "elapsed_ms": ms,
                                "part": name,
                                "unit": unit.symbol(),
                                "invariants": inv,
                                "features": feats,
                                "text": text,
                            })
                        );
                    } else {
                        println!("{text}");
                    }
                }
                Err(e) => {
                    if as_json {
                        println!("{}", serde_json::json!({ "ok": false, "error": e }));
                    } else {
                        eprintln!("ERR: {e}");
                    }
                    process::exit(1);
                }
            }
            return;
        }
        "eval" | "lint" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_lint_cmd = args[0] == "lint";
    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut strict = true;
    let mut allow_fs_import = true;
    let mut fs_import_root: Option<PathBuf> = None;
    let mut critique = is_lint_cmd;
    let mut include_raw_box = false;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: Option<usize> = None;
    let mut render_view: String = "quad".into();
    let mut view: Option<forma_core::view::ViewOpts> = None;
    let mut parts: Option<Vec<String>> = None;
    let mut turntable: Option<PathBuf> = None;
    let mut frames: usize = 120;
    let mut fps: u32 = 30;
    let mut anim = AnimOpts { loops: 1, ..Default::default() };
    let mut clip_list = false;
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --size '{}': expected positive integer", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--view" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--parts" if i + 1 < args.len() => {
                parts = Some(args[i + 1].split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect());
                i += 2;
            }
            "--turntable" if i + 1 < args.len() => {
                turntable = Some(PathBuf::from(&args[i + 1]));
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--frames" if i + 1 < args.len() => {
                frames = parse_num(&args[i], &args[i + 1]) as usize;
                i += 2;
            }
            "--fps" if i + 1 < args.len() => {
                fps = parse_num(&args[i], &args[i + 1]).max(1.0) as u32;
                i += 2;
            }
            "--clip" if i + 1 < args.len() => {
                anim.clip = Some(args[i + 1].clone());
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--time" if i + 1 < args.len() => {
                anim.time = Some(parse_num(&args[i], &args[i + 1]));
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--anim" if i + 1 < args.len() => {
                anim.out = Some(PathBuf::from(&args[i + 1]));
                view.get_or_insert_with(Default::default);
                i += 2;
            }
            "--loops" if i + 1 < args.len() => {
                anim.loops = parse_num(&args[i], &args[i + 1]).max(1.0) as usize;
                i += 2;
            }
            "--in-place" => {
                anim.in_place = true;
                i += 1;
            }
            "--clip-list" => {
                clip_list = true;
                i += 1;
            }
            "--no-shadows" => {
                view.get_or_insert_with(Default::default).shadows = false;
                i += 1;
            }
            flag @ ("--camera" | "--yaw" | "--pitch" | "--fit" | "--ortho-scale" | "--fov" | "--target" | "--sun"
            | "--sun-color" | "--sun-strength" | "--sun-angle" | "--sky" | "--sky-strength" | "--ground"
            | "--ground-z" | "--ss" | "--exposure" | "--width" | "--height") => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: {flag} requires a value");
                    process::exit(2);
                }
                let (v, val) = (view.get_or_insert_with(Default::default), args[i + 1].as_str());
                if let Err(e) = v.set_opt(flag.trim_start_matches("--"), val) {
                    eprintln!("ERR: --{e}");
                    process::exit(2);
                }
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                allow_fs_import = false;
                i += 1;
            }
            "--allow-import-dir" | "--fs-root" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: {} requires a directory path", args[i]);
                    process::exit(2);
                }
                fs_import_root = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--critique" => {
                critique = true;
                i += 1;
            }
            "--raw-box" => {
                include_raw_box = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                let hint = if arg.contains(char::is_whitespace) { " (several flags joined into one argument? check your shell quoting)" } else { "" };
                eprintln!("ERR: unknown or malformed flag '{arg}'{hint}; see forma --help");
                process::exit(2);
            }
            arg => {
                if let Some(prev) = &in_file {
                    eprintln!("ERR: more than one input file ('{prev}' and '{arg}')");
                    process::exit(2);
                }
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    if is_render_cmd && render_path.is_none() {
        eprintln!("ERR: `forma render` requires `--out preview.png`");
        process::exit(2);
    }
    if is_draw_cmd && draw_path.is_none() {
        eprintln!("ERR: `forma draw` requires `--out blueprint.svg`");
        process::exit(2);
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.allow_fs_import = allow_fs_import;
    scene.fs_import_root = fs_import_root;
    if let Some(u) = unit {
        scene.unit = u;
    }

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            let total_objs = scene.part_names().len() + scene.total_instance_count();
            let wrote_any = out_path.is_some() || render_path.is_some() || draw_path.is_some();
            if !export_scene && wrote_any && total_objs > 1 {
                let last = scene.last_part_name().unwrap_or("last");
                eprintln!(
                    "NOTE: scene has {total_objs} objects, but exported/rendered only the last part ('{last}') because --scene was not set. Pass --scene to export/render all {total_objs} objects together."
                );
            }
            if let Some(ref out) = out_path {
                if export_scene {
                    if let Err(e) = scene.export_scene_path(out) {
                        eprintln!("ERR: scene export failed: {e}");
                        process::exit(1);
                    }
                } else if let Err(e) = scene.export(out, None) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(mut v) = view.take() {
                if let Some(sz) = render_size {
                    v.width = sz as u32;
                    v.height = sz as u32;
                }
                // --scene renders every named part, as the 4-view sheet does.
                let parts = parts.take().or_else(|| export_scene.then(|| scene.part_names()));
                if let Err(e) = render_views(&scene, parts.as_deref(), &v, render_path.as_ref(), turntable.as_ref(), frames, fps, &anim) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            } else if let Some(ref png) = render_path {
                let res = if export_scene {
                    scene.render_preview_scene_view(png, render_size.unwrap_or(512), &render_view)
                } else {
                    scene.render_preview_view(png, None, render_size.unwrap_or(512), &render_view)
                };
                if let Err(e) = res {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                let res = if export_scene {
                    scene.export_blueprint_svg_scene(svg)
                } else {
                    scene.export_blueprint_svg(svg, None)
                };
                if let Err(e) = res {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            let lint_report = if critique {
                let opts = LintOptions {
                    include_raw_box,
                    ..Default::default()
                };
                Some(scene.lint(opts))
            } else {
                None
            };
            if is_lint_cmd {
                let rep = lint_report.expect("is_lint_cmd forces critique = true");
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string(&rep)
                            .expect("LintReport serialization is infallible")
                    );
                } else {
                    println!("{}", rep.full_text());
                }
            } else if as_json {
                if let Some(rep) = lint_report {
                    let mut val = serde_json::to_value(&obs)
                        .expect("Observation serialization is infallible");
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "lint".into(),
                            serde_json::to_value(&rep)
                                .expect("LintReport serialization is infallible"),
                        );
                    }
                    println!("{}", val);
                } else {
                    println!(
                        "{}",
                        serde_json::to_string(&obs)
                            .expect("Observation serialization is infallible")
                    );
                }
            } else {
                println!("{}", obs.text);
                if let Some(rep) = lint_report {
                    if let Some(crit) = rep.critique_text() {
                        println!("{crit}");
                    }
                }
            }
            if clip_list {
                print_clips(&scene);
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            if strict && is_invariant_violation_err(&e) {
                process::exit(3);
            }
            process::exit(1);
        }
    }
}
