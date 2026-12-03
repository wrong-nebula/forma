//! forma: Unix-composable headless 3D modeling CLI for LLM agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--strict] [--json] [--out FILE] [SCRIPT_FILE | -]
//!   forma spec [--dialect pipe|compact]
//!   forma version

use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{self, Command};

fn print_help() {
    println!(
        "forma 0.4.1 — ultra-fast, headless, watertight, LLM-native 3D modeling engine\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--strict|--no-strict] [--json] [--out path.(glb|obj|stl|3mf|step|blend|FCMacro|FCStd)] [--exact] [--render preview.png] [--draw blueprint.svg] [file|-]\n\
           forma render [--size 512] --out preview.png [file|-]\n\
           forma draw --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--gbnf]\n\
           forma --help\n\
         \n\
         Reads modeling commands from file or stdin, runs automatic topological invariant checks,\n\
         emits compact spatial/topological diagnostics to stdout, and exports deterministically.\n\
         \n\
         EXACT CAD (true cylinders/cones/fillets instead of facets, Forma-Pipe only):\n\
           --out part.FCMacro        standalone FreeCAD Python macro (also .py)\n\
           --out part.FCStd          FreeCAD document, built by running the macro in freecadcmd\n\
           --exact --out part.step   analytic STEP (also .brep, .iges) via freecadcmd\n\
           Set FREECAD_BIN if freecadcmd is not on PATH."
    );
}

fn export_with_blend_bridge(scene: &Scene, out: &PathBuf) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if ext == "blend" {
        let tmp_glb = out.with_extension("tmp_forma.glb");
        scene.export(&tmp_glb, None).map_err(|e| e.to_string())?;
        let blender = std::env::var("BLENDER_BIN")
            .unwrap_or_else(|_| "/Applications/Blender.app/Contents/MacOS/Blender".into());
        let py = format!(
            "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
             bpy.ops.import_scene.gltf(filepath={:?}); \
             bpy.ops.wm.save_as_mainfile(filepath={:?})",
            tmp_glb.to_string_lossy(),
            out.to_string_lossy()
        );
        let status = Command::new(&blender)
            .args(["--background", "--factory-startup", "--python-expr", &py])
            .output()
            .map_err(|e| format!("failed to invoke blender bridge ({blender}): {e}"))?;
        let _ = std::fs::remove_file(&tmp_glb);
        if !status.status.success() {
            return Err(format!(
                "blender .blend bridge failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        Ok(())
    } else {
        scene.export(out, None).map(|_| ()).map_err(|e| e.to_string())
    }
}

/// Exact-geometry export through FreeCAD. Returns report lines for the caller to print.
/// `.fcmacro`/`.py` only write the macro; other formats run it in headless FreeCAD.
fn export_freecad(src: &str, dialect: Dialect, out: &PathBuf, ext: &str) -> Result<Vec<String>, String> {
    if dialect != Dialect::Pipe {
        return Err("exact FreeCAD export supports the pipe dialect only".into());
    }
    let script = forma_lang::freecad::pipe_to_freecad(&mut Scene::new(), src)?;
    let mut report = Vec::new();
    let fallbacks = forma_lang::freecad::mesh_fallback_count(&script);
    if fallbacks > 0 {
        report.push(format!("freecad: {fallbacks} step(s) have no exact CAD equivalent and stay tessellated"));
    }
    if ext == "fcmacro" || ext == "py" {
        std::fs::write(out, script).map_err(|e| e.to_string())?;
        return Ok(report);
    }

    let tmp = out.with_extension("tmp_forma.py");
    std::fs::write(&tmp, script).map_err(|e| e.to_string())?;
    let abs_out = std::env::current_dir().map(|d| d.join(out)).unwrap_or_else(|_| out.clone());
    let _ = std::fs::remove_file(&abs_out);
    let bins: Vec<String> = match std::env::var("FREECAD_BIN") {
        Ok(b) => vec![b],
        Err(_) => vec!["freecadcmd".into(), "FreeCADCmd".into()],
    };
    let mut run = None;
    for bin in &bins {
        match Command::new(bin)
            .arg(&tmp)
            .env("FORMA_FREECAD_OUT", &abs_out)
            .stdin(process::Stdio::null())
            .output()
        {
            Ok(o) => {
                run = Some(o);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("failed to run {bin}: {e}"));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    let run = run.ok_or_else(|| {
        format!(
            "FreeCAD not found (tried {}); set FREECAD_BIN, or write --out part.FCMacro and run it in FreeCAD",
            bins.join(", ")
        )
    })?;
    let stdout = String::from_utf8_lossy(&run.stdout);
    let mut done = false;
    for l in stdout.lines() {
        if let Some(rest) = l.strip_prefix("FORMA part=") {
            report.push(format!("freecad: {rest}"));
        } else if l.trim() == "FORMA done" {
            done = true;
        }
    }
    if !done || !abs_out.exists() {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let detail: Vec<&str> = stdout
            .lines()
            .chain(stderr.lines())
            .filter(|l| !l.starts_with("FORMA ") && !l.trim().is_empty())
            .collect();
        // FreeCAD reports a failed macro on one "Exception while processing file" line
        let errors: Vec<&str> = detail.iter().copied().filter(|l| l.contains("Exception") || l.contains("Error")).collect();
        let detail = if errors.is_empty() { detail } else { errors };
        let tail = detail[detail.len().saturating_sub(4)..].join(" | ");
        return Err(format!("FreeCAD could not rebuild the model exactly: {tail}"));
    }
    Ok(report)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma 0.4.1");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                if (args[i] == "--dialect" || args[i] == "-d") && i + 1 < args.len() {
                    dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                    i += 2;
                } else if (args[i] == "--topic" || args[i] == "-t") && i + 1 < args.len() {
                    topic = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--gbnf" {
                    gbnf = true;
                    i += 1;
                } else if !args[i].starts_with('-') && topic.is_none() {
                    topic = Some(args[i].clone());
                    i += 1;
                } else {
                    i += 1;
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
        "eval" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut strict = true;
    let mut as_json = false;
    let mut export_scene = false;
    let mut exact = false;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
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
                render_size = args[i + 1].parse().unwrap_or(512);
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
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            "--exact" => {
                exact = true;
                i += 1;
            }
            arg => {
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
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

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            let mut cad_report: Vec<String> = Vec::new();
            if let Some(ref out) = out_path {
                let ext = out
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_lowercase())
                    .unwrap_or_default();
                let via_freecad = matches!(ext.as_str(), "fcmacro" | "py" | "fcstd")
                    || (exact && matches!(ext.as_str(), "step" | "stp" | "brep" | "brp" | "iges" | "igs"));
                if exact && !via_freecad {
                    eprintln!("ERR: --exact applies to .step, .brep and .iges output");
                    process::exit(2);
                }
                if via_freecad {
                    match export_freecad(&src, dialect, out, &ext) {
                        Ok(lines) => cad_report = lines,
                        Err(e) => {
                            eprintln!("ERR: export failed: {e}");
                            process::exit(1);
                        }
                    }
                } else if export_scene {
                    match scene.export_scene_glb_bytes(true) {
                        Ok(bytes) => {
                            if let Err(e) = std::fs::write(out, bytes) {
                                eprintln!("ERR: scene export failed: {e}");
                                process::exit(1);
                            }
                        }
                        Err(e) => {
                            eprintln!("ERR: scene export failed: {e}");
                            process::exit(1);
                        }
                    }
                } else if let Err(e) = export_with_blend_bridge(&scene, out) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref png) = render_path {
                if let Err(e) = scene.render_preview(png, None, render_size) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                if let Err(e) = scene.export_blueprint_svg(svg, None) {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            if as_json {
                let mut v = serde_json::to_value(&obs).unwrap();
                if !cad_report.is_empty() {
                    v["freecad"] = serde_json::json!(cad_report);
                }
                println!("{v}");
            } else {
                println!("{}", obs.text);
                for l in &cad_report {
                    println!("{l}");
                }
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
            process::exit(1);
        }
    }
}
