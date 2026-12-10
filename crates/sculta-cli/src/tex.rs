//! `tex` feature: procedural textures (`mat(tex=...)`) through the opt-in `sculta-tex` crate.
use sculta_core::Scene;
use std::path::{Path, PathBuf};

/// File policy of `.ftex` sources: `--no-fs` / `--allow-import-dir`, as for `load()`.
#[derive(Clone, Copy)]
pub struct Fs<'a> {
    pub allow: bool,
    pub root: Option<&'a Path>,
    /// `--draft`: fast iteration bake (`BakeOpts::draft`).
    pub draft: bool,
}

fn opts(fs: Fs) -> sculta_tex::BakeOpts {
    let o = sculta_tex::BakeOpts { allow_fs: fs.allow, fs_root: fs.root.map(Path::to_path_buf), ..sculta_tex::BakeOpts::default().with_env_max() };
    if fs.draft {
        o.drafted()
    } else {
        o
    }
}

/// Every `.ftex` file named by a `mat(tex=)` must exist, `base_dir` being the script's directory
/// (cwd for stdin): the error gives the path as written and the one looked for.
pub fn check_sources(scene: &Scene, base_dir: &Path) -> Result<(), String> {
    for t in scene.materials().filter_map(|m| m.tex.as_deref()) {
        if t.src.contains('=') || !t.src.to_ascii_lowercase().ends_with(".ftex") {
            continue;
        }
        let path = base_dir.join(&t.src);
        if !path.is_file() {
            return Err(format!(
                "tex=\"{}\": file not found at '{}' (.ftex paths are relative to the script's directory, the current one for stdin)",
                t.src,
                path.display()
            ));
        }
    }
    Ok(())
}

/// Bakes the textured materials of the GLB at `path` in place. `Ok(None)` when it has none.
pub fn bake_file(path: &Path, base_dir: &Path, fs: Fs) -> Result<Option<String>, String> {
    let glb = std::fs::read(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    if !sculta_tex::has_tex(&glb) {
        return Ok(None);
    }
    let (baked, report) = sculta_tex::bake_glb(&glb, base_dir, &opts(fs))?;
    std::fs::write(path, baked).map_err(|e| format!("cannot write '{}': {e}", path.display()))?;
    let line = report.summary();
    Ok(Some(if fs.draft { line.replacen("tex:", "tex (draft: <=512 px, aa 1; drop --draft for the final GLB):", 1) } else { line }))
}

/// `--usd` / `--mtlx` of `sculta eval`: `<stem>.usda` and `<stem>_maps/` (images, `.mtlx`) next
/// to the GLB at `glb`, written from it (see `sculta_tex::interop::scene`). Returns report lines.
pub fn scene_files(glb: &Path, usd: bool, mtlx: bool) -> Result<Vec<String>, String> {
    let bytes = std::fs::read(glb).map_err(|e| format!("cannot read '{}': {e}", glb.display()))?;
    let dir = glb.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let stem = glb.file_stem().map_or("scene".into(), |s| s.to_string_lossy().into_owned());
    Ok(sculta_tex::interop::scene::write_scene(&bytes, dir, &stem, usd, mtlx)?.lines)
}

/// Textured preview of the scene (or its last part) written to `png`: framed by `view`
/// (`quad`, `iso`...) or by the upstream `--camera` JSON frame (eye, target in script units,
/// width, height, fov_y_degrees).
#[expect(clippy::too_many_arguments, reason = "mirrors the render flags of `sculta eval`")]
pub fn render(
    scene: &Scene,
    whole_scene: bool,
    png: &Path,
    size: usize,
    view: &str,
    camera: Option<&Path>,
    base_dir: &Path,
    fs: Fs,
) -> Result<(), String> {
    let glb = if whole_scene { scene.export_scene_glb_bytes(true) } else { scene.export_part_glb_bytes(None) }.map_err(|e| e.to_string())?;
    let mut o = opts(fs);
    o.max_size = 1024;
    let (baked, _) = sculta_tex::bake_glb(&glb, base_dir, &o)?;
    if let Some(path) = camera {
        let text = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let cam: sculta_core::render::Camera =
            serde_json::from_slice(&text).map_err(|e| format!("camera {}: {e}", path.display()))?;
        if cam.ortho_height.is_some() {
            return Err(format!("camera {}: the textured preview is perspective only, give fov_y_degrees", path.display()));
        }
        if !(1..=4096).contains(&cam.width) || !(1..=4096).contains(&cam.height) {
            return Err(format!("camera {}: width and height must each be in 1..=4096", path.display()));
        }
        let f = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32];
        let v = sculta_tex::preview::look_at_script(
            f(cam.eye),
            f(cam.target),
            cam.fov_y_degrees.unwrap_or(40.0) as f32,
            scene.unit.meters_per_unit() as f32,
        )?;
        let opts = sculta_tex::preview::RenderOpts::default();
        return sculta_tex::preview_png(&baked, png, cam.width as u32, cam.height as u32, v, &opts);
    }
    let bytes = sculta_tex::preview_view_png(&baked, size as u32, view)?;
    std::fs::write(png, bytes).map_err(|e| format!("cannot write '{}': {e}", png.display()))
}

/// Copy of the scene for image-less formats (STEP, 3MF, OBJ, STL...): every textured material
/// takes the average base colour of its texture instead of its `color=` placeholder.
pub fn flat_scene(scene: &Scene, base_dir: &Path, fs: Fs) -> Result<Scene, String> {
    let mut flat = scene.clone();
    sculta_tex::flatten_colors(&mut flat, base_dir, &opts(fs))?;
    Ok(flat)
}

const USAGE: &str = "sculta tex <file.ftex> [--seeds 1..4 | 1,4,7] [--out DIR] [--size N] [--set name=value]... [--check] [--mtlx] [--usd] [--tile M]\n\
                     sculta tex --spec [more|mesh]   print the .ftex language reference (more: shapes, text, placement; mesh: mesh inputs, looks, layers)\n\
                     sculta tex preview <baked.glb> <out.png> [--size WxH] [--cam ex,ey,ez:tx,ty,tz[:fov] [--unit mm] | --cam-gltf ...] [--ss N] [--exposure EV] [--bg dark|light|env] [--floor on|off]\n\
                     sculta tex dump <baked.glb> [--out DIR]   write every baked image as <material>_<slot>.<ext> (default out: ./dump)\n\
                     \x20 --cam      eye:target[:fov] in script coordinates (Z up, script units as in the .sculta; unit read from the GLB)\n\
                     \x20 --cam-gltf eye:target[:fov] in glTF coordinates (Y up, metres)\n\
                     \x20 --check   compile only (errors carry the line number), write nothing\n\
                     \x20 output    <out>/sNN/{base,orm,normal}.png + <out>/contact.png (default out: ./out)\n\
                     \x20 --mtlx    also <out>/sNN/material.mtlx (MaterialX 1.39: OpenPBR + standard_surface over hypbr-named maps\n\
                     \x20           albedo_delit, normal, roughness, metallic, ao, height16) and material_procedural.mtlx, where the\n\
                     \x20           outputs with a MaterialX equivalent are a nodegraph (same graph, standard noise: not the same look)\n\
                     \x20 --usd     also <out>/sNN/material.usda (UsdPreviewSurface over the same maps)\n\
                     \x20 --tile M  metres per repeat of a `tile` texture in those files (default 0.5, as `mat(tile=)`): they expect\n\
                     \x20           UVs in metres (MaterialX input uv_tile, USD UsdTransform2d scale 1/M)\n\
                     \x20 mesh inputs (edge, fid, n...): with --mtlx/--usd, also <out>/sNN/reference.{glb,usda} and\n\
                     \x20           reference_maps/: the texture baked on a reference beveled cube; a model's exact\n\
                     \x20           bake: sculta eval --out model.glb --usd --mtlx model.sculta";

fn seeds(s: &str) -> Option<Vec<u32>> {
    if let Some((a, b)) = s.split_once("..") {
        let (a, b): (u32, u32) = (a.parse().ok()?, b.parse().ok()?);
        return (a <= b && b - a < 1000).then(|| (a..=b).collect());
    }
    s.split(',').map(|x| x.trim().parse().ok()).collect()
}

/// `sculta tex ...`; `args` = arguments after `tex`. Returns the process exit code.
pub fn subcommand(args: &[String]) -> i32 {
    match run(args) {
        Ok(()) => 0,
        Err((code, msg)) => {
            eprintln!("ERR: {msg}");
            code
        }
    }
}

fn run(args: &[String]) -> Result<(), (i32, String)> {
    if args.first().map(String::as_str) == Some("preview") {
        return sculta_tex::preview::cli(&args[1..]).map_err(|e| (1, e));
    }
    if args.first().map(String::as_str) == Some("dump") {
        return dump(&args[1..]).map_err(|e| (1, e));
    }
    let usage = |m: &str| (2, format!("{m}\n{USAGE}"));
    let (mut file, mut sd, mut out, mut size, mut check) = (None, vec![1u32], PathBuf::from("out"), 0u32, false);
    let mut set: Vec<(String, sculta_tex::Value)> = vec![];
    let mut ex = sculta_tex::interop::Export::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || {
            i += 1;
            args.get(i).cloned().ok_or_else(|| usage(&format!("{a} requires a value")))
        };
        match a {
            "--spec" => {
                let spec = match args.get(i + 1).map(String::as_str) {
                    Some("more") => sculta_tex::SPEC_MORE,
                    Some("mesh") => sculta_tex::SPEC_MESH,
                    Some("nature") => sculta_tex::SPEC_NATURE,
                    _ => sculta_tex::SPEC,
                };
                println!("{spec}");
                return Ok(());
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--seeds" | "--seed" => sd = seeds(&val()?).filter(|s| !s.is_empty()).ok_or_else(|| usage("--seeds expects e.g. 1..10 or 1,4,7"))?,
            "--out" | "-o" => out = PathBuf::from(val()?),
            "--size" => size = val()?.parse().ok().filter(|n| (16..=8192).contains(n)).ok_or_else(|| usage("--size expects 16..8192"))?,
            "--set" => {
                let v = val()?;
                let (k, x) = v.split_once('=').ok_or_else(|| usage("--set expects name=value"))?;
                set.push((k.trim().to_string(), sculta_tex::Value::Str(x.trim().to_string())));
            }
            "--check" => check = true,
            "--mtlx" => ex.mtlx = true,
            "--usd" => ex.usd = true,
            "--tile" => ex.tile = Some(val()?.parse().ok().filter(|m: &f32| *m > 0.0 && m.is_finite()).ok_or_else(|| usage("--tile expects metres per repeat, e.g. 0.6"))?),
            _ if a.starts_with('-') => return Err(usage(&format!("unknown flag '{a}'"))),
            _ => file = Some(a.to_string()),
        }
        i += 1;
    }
    let file = file.ok_or_else(|| usage("missing .ftex file"))?;
    let src = std::fs::read_to_string(&file).map_err(|e| (1, format!("cannot read '{file}': {e}")))?;
    let info = sculta_tex::check_with(&src, sd[0], &set).map_err(|e| (1, format!("{file}: {e}")))?;
    if check {
        println!("OK {file}: {info}");
        return Ok(());
    }
    ex.source = Some(PathBuf::from(&file));
    ex.name = Path::new(&file).file_stem().map_or("material".into(), |s| s.to_string_lossy().into_owned());
    for l in sculta_tex::write_textures_with(&src, &sd, &set, size, &out, &ex).map_err(|e| (1, format!("{file}: {e}")))? {
        println!("{l}");
    }
    Ok(())
}

/// `sculta tex dump <baked.glb> [--out DIR]`: every image the GLB embeds, named after the
/// material and slot that use it (an image used twice is written once, under its first use).
fn dump(args: &[String]) -> Result<(), String> {
    let (mut glb, mut out) = (None, PathBuf::from("dump"));
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out = PathBuf::from(args.get(i).ok_or("--out requires a value")?);
            }
            a if glb.is_none() && !a.starts_with("--") => glb = Some(PathBuf::from(a)),
            a => return Err(format!("dump: unexpected argument {a}\n{USAGE}")),
        }
        i += 1;
    }
    let glb = glb.ok_or_else(|| format!("dump: missing <baked.glb>\n{USAGE}"))?;
    let g = sculta_tex::glb::Glb::load(&glb)?;
    let j = &g.json;
    let texture_image = |t: &serde_json::Value| -> Option<usize> {
        let ti = t.get("index")?.as_u64()? as usize;
        j["textures"].get(ti)?.get("source")?.as_u64().map(|x| x as usize)
    };
    let clean = |s: &str| -> String {
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect()
    };
    // image -> name, from the first material slot that uses it
    let mut names: Vec<Option<String>> = vec![None; j["images"].as_array().map_or(0, Vec::len)];
    let mut name_slot = |img: Option<usize>, name: String| {
        if let Some(n) = img.and_then(|k| names.get_mut(k)) {
            n.get_or_insert(name);
        }
    };
    for (mi, m) in j["materials"].as_array().into_iter().flatten().enumerate() {
        let mat = clean(m["name"].as_str().unwrap_or(&format!("mat{mi}")));
        let pbr = &m["pbrMetallicRoughness"];
        for (slot, t) in [
            ("base", &pbr["baseColorTexture"]),
            ("orm", &pbr["metallicRoughnessTexture"]),
            ("normal", &m["normalTexture"]),
            ("occlusion", &m["occlusionTexture"]),
            ("emissive", &m["emissiveTexture"]),
        ] {
            name_slot(texture_image(t), format!("{mat}_{slot}"));
        }
        for (ext, e) in m["extensions"].as_object().into_iter().flatten() {
            for (k, t) in e.as_object().into_iter().flatten() {
                if k.ends_with("Texture") {
                    let short = ext.trim_start_matches("KHR_materials_");
                    name_slot(texture_image(t), format!("{mat}_{short}_{}", k.trim_end_matches("Texture")));
                }
            }
        }
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut n = 0;
    for (k, im) in j["images"].as_array().into_iter().flatten().enumerate() {
        let Some(view) = im["bufferView"].as_u64() else { continue };
        let Some(bytes) = g.blob(view as usize) else { continue };
        let ext = if im["mimeType"].as_str() == Some("image/jpeg") { "jpg" } else { "png" };
        let name = names[k].clone().unwrap_or_else(|| format!("image{k}"));
        let path = out.join(format!("{name}.{ext}"));
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("{} ({} KB)", path.display(), bytes.len() / 1024);
        n += 1;
    }
    if n == 0 {
        return Err(format!("{}: no embedded image", glb.display()));
    }
    Ok(())
}
