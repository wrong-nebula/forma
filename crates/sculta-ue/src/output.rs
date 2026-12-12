use crate::verify::{self, VerifyOptions, VerifyReport};
use crate::{glb, usda, CompiledAsset};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct AssetFile {
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub lod: Option<u8>,
}

pub fn verify_file_with_options(
    path: &Path,
    options: &VerifyOptions,
) -> Result<VerifyReport, String> {
    let read_error = |error| format!("read {}: {error}", path.display());
    match extension(path).as_str() {
        "glb" => Ok(verify::verify_glb_with_options(
            &fs::read(path).map_err(read_error)?,
            options,
        )),
        "usda" | "usd" => Ok(verify::verify_usda_with_options(
            &fs::read_to_string(path).map_err(read_error)?,
            options,
        )),
        ext => Err(format!(
            "unsupported extension '.{ext}' (use .glb or ASCII .usda)"
        )),
    }
}

pub fn prepare_asset(
    asset: &CompiledAsset,
    path: &Path,
    split_lods: bool,
) -> Result<Vec<AssetFile>, String> {
    let (bytes, lod) = match extension(path).as_str() {
        "glb" => (glb::emit_glb_bytes(asset, 0, true)?, Some(0)),
        "usda" | "usd" => (usda::emit_usda_string(asset)?.into_bytes(), None),
        ext => {
            return Err(format!(
                "unsupported extension '.{ext}' (use .glb or .usda)"
            ))
        }
    };
    let mut files = vec![AssetFile {
        path: path.to_owned(),
        bytes,
        lod,
    }];
    if split_lods && lod.is_some() {
        let stem = path.file_stem().ok_or("GLB path has no filename")?;
        for lod in &asset.lods {
            let mut filename = stem.to_os_string();
            filename.push(format!("_LOD{}.glb", lod.level));
            let path = path.with_file_name(filename);
            let bytes = if lod.level == 0 {
                files[0].bytes.clone()
            } else {
                glb::emit_glb_bytes(asset, lod.level, false)?
            };
            files.push(AssetFile {
                path,
                bytes,
                lod: Some(lod.level),
            });
        }
    }
    Ok(files)
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct StagedFile {
    destination: PathBuf,
    temporary: PathBuf,
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temporary);
    }
}

fn stage(destination: PathBuf, bytes: &[u8]) -> std::io::Result<StagedFile> {
    let (mut file, temporary): (File, PathBuf) = loop {
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            destination.with_file_name(format!(".sculta-ue-{}-{id}.tmp", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            result => break (result?, path),
        }
    };
    let staged = StagedFile {
        destination,
        temporary,
    };
    file.write_all(bytes)?;
    Ok(staged)
}

/// Stage every output before replacing any destination. Each replacement is atomic.
/// Callers place the manifest last so readers detect a complete batch via its file hashes.
pub fn publish_files(files: &[AssetFile], protected_input: Option<&Path>) -> Result<(), String> {
    let input = protected_input
        .map(fs::canonicalize)
        .transpose()
        .map_err(|error| format!("resolve input: {error}"))?;
    let mut destinations = BTreeSet::new();
    let mut staged = Vec::with_capacity(files.len());
    for file in files {
        let path = &file.path;
        let fail = |error| format!("write {}: {error}", path.display());
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = path
            .file_name()
            .ok_or_else(|| format!("invalid output path {}", path.display()))?;
        fs::create_dir_all(parent).map_err(fail)?;
        let destination = fs::canonicalize(parent).map_err(fail)?.join(name);
        let key = fs::canonicalize(&destination).unwrap_or_else(|_| destination.clone());
        if input.as_ref() == Some(&key) || !destinations.insert(key) {
            return Err(format!("conflicting output path {}", path.display()));
        }
        if let Ok(metadata) = fs::symlink_metadata(&destination) {
            if !metadata.is_file() {
                return Err(format!("output must be a regular file: {}", path.display()));
            }
        }
        staged.push(stage(destination, &file.bytes).map_err(fail)?);
    }
    for file in &staged {
        fs::rename(&file.temporary, &file.destination)
            .map_err(|error| format!("replace {}: {error}", file.destination.display()))?;
    }
    Ok(())
}
