use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};

pub fn dir() -> PathBuf {
    let d = dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("localai").join("models");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn list() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir())
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().map_or(false, |x| x.eq_ignore_ascii_case("gguf")))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Import a .gguf into the library. Symlink by default (zero extra disk), or copy.
pub fn import(src: &Path, copy: bool) -> Result<PathBuf> {
    let name = src.file_name().ok_or_else(|| anyhow!("bad file name"))?;
    import_as(src, &name.to_string_lossy(), copy)
}

pub fn import_as(src: &Path, name: &str, copy: bool) -> Result<PathBuf> {
    let dst = dir().join(name);
    if dst.exists() || dst.symlink_metadata().is_ok() {
        return Ok(dst);
    }
    if copy {
        std::fs::copy(src, &dst)?;
    } else {
        let abs = std::fs::canonicalize(src)?;
        std::os::unix::fs::symlink(abs, &dst)?;
    }
    Ok(dst)
}

pub fn remove(p: &Path) -> Result<()> {
    std::fs::remove_file(p)?; // removes the link or the copy, never the original
    Ok(())
}

pub fn label(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------- scanning ----------

fn walk(d: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        if p.is_dir() {
            if depth > 0 {
                walk(&p, depth - 1, out);
            }
        } else {
            out.push(p);
        }
    }
}

fn ollama_roots() -> Vec<PathBuf> {
    let mut r = vec![];
    if let Ok(p) = std::env::var("OLLAMA_MODELS") {
        r.push(PathBuf::from(p));
    }
    if let Some(h) = dirs::home_dir() {
        r.push(h.join(".ollama/models"));
    }
    for p in ["/var/lib/ollama", "/var/lib/ollama/.ollama/models", "/var/lib/ollama/models", "/usr/share/ollama/.ollama/models"] {
        r.push(PathBuf::from(p));
    }
    r
}

/// (library name, path to the GGUF blob) for every Ollama model on disk.
pub fn ollama_models() -> Vec<(String, PathBuf)> {
    let mut found = vec![];
    for root in ollama_roots() {
        let mdir = root.join("manifests");
        let mut files = vec![];
        walk(&mdir, 8, &mut files);
        for m in files {
            let Ok(txt) = std::fs::read_to_string(&m) else { continue };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else { continue };
            let Some(layers) = v["layers"].as_array() else { continue };
            let Some(digest) = layers
                .iter()
                .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")
                .and_then(|l| l["digest"].as_str())
            else {
                continue;
            };
            let blob = root.join("blobs").join(digest.replace(':', "-"));
            if !blob.exists() {
                continue;
            }
            let Ok(rel) = m.strip_prefix(&mdir) else { continue };
            let parts: Vec<String> = rel
                .components()
                .skip(1) // registry host
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .filter(|c| c != "library")
                .collect();
            found.push((format!("{}.gguf", parts.join("-")), blob));
        }
    }
    found
}

/// Import Ollama models + any .gguf in common spots. Returns how many were new.
pub fn scan(copy: bool) -> usize {
    let mut n = 0;
    let fresh = |name: &str| dir().join(name).symlink_metadata().is_err();

    for (name, blob) in ollama_models() {
        if fresh(&name) && import_as(&blob, &name, copy).is_ok() {
            n += 1;
        }
    }
    if let Some(h) = dirs::home_dir() {
        let mut files = vec![];
        for d in ["Downloads", ".lmstudio/models", ".cache/lm-studio/models", "models"] {
            walk(&h.join(d), 5, &mut files);
        }
        for f in files {
            if f.extension().map_or(false, |x| x.eq_ignore_ascii_case("gguf")) {
                let name = f.file_name().unwrap().to_string_lossy().into_owned();
                if fresh(&name) && import_as(&f, &name, copy).is_ok() {
                    n += 1;
                }
            }
        }
    }
    n
}
