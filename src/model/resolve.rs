//! Resolve a model spec to a local directory.
//!
//! Accepts a local path or an HF repo id (`org/model`, optionally
//! `:rev` or `@rev`). Repo ids are downloaded once into
//! `~/.cache/lobotomy/<org>--<model>/<rev>/`; everything after that is local.

use std::collections::HashSet;
use std::fs;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde_json::Value;

const HF_API: &str = "https://huggingface.co/api/models";
const HF_RESOLVE: &str = "https://huggingface.co";
const READY_MARKER: &str = ".lobotomy-ready";

pub fn is_repo_id(spec: &str) -> bool {
    if Path::new(spec).exists() {
        return false;
    }
    let base = split_revision(spec).0;
    let mut parts = base.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(a), Some(b), None) => {
            !a.is_empty()
                && !b.is_empty()
                && a.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
                && b.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
        }
        _ => false,
    }
}

/// Split `org/model[:rev]` / `org/model@rev`.
pub fn split_revision(spec: &str) -> (String, Option<String>) {
    for sep in ['@', ':'] {
        if let Some(idx) = spec.rfind(sep) {
            let (head, tail) = spec.split_at(idx);
            let rev = &tail[1..];
            if head.contains('/') && !rev.is_empty() {
                return (head.to_string(), Some(rev.to_string()));
            }
        }
    }
    (spec.to_string(), None)
}

pub fn cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("LOBOTOMY_CACHE") {
        return PathBuf::from(dir);
    }
    let base = std::env::var("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("lobotomy")
}

fn slug(repo: &str) -> String {
    repo.replace('/', "--")
}

/// Return a local directory holding `config.json` + `*.safetensors`.
pub fn resolve_source(spec: &str, revision: Option<&str>, offline: bool) -> Result<PathBuf> {
    let p = PathBuf::from(spec);
    if p.exists() {
        return p.canonicalize().context("canonicalize model path");
    }
    if !is_repo_id(spec) {
        bail!("model not found: {spec:?} (pass a path or a repo id like Qwen/Qwen2.5-0.5B)");
    }
    let (repo, rev_from_spec) = split_revision(spec);
    let rev = revision
        .map(str::to_string)
        .or(rev_from_spec)
        .unwrap_or_else(|| "main".to_string());
    let dir = cache_root().join(slug(&repo)).join(rev.replace('/', "_"));
    let cached = cache_complete(&dir) || (offline && validate_shards(&dir));
    if cached {
        return Ok(dir);
    }
    if offline {
        let state = if dir.exists() {
            "is incomplete"
        } else {
            "is not cached"
        };
        bail!("offline and repo {repo}@{rev} {state} at {}", dir.display());
    }
    fs::create_dir_all(&dir).with_context(|| format!("create cache dir {}", dir.display()))?;
    download_repo(&repo, &rev, &dir)?;
    if !validate_shards(&dir) {
        bail!(
            "repo {repo}@{rev} did not produce a complete set of safetensors shards in {}",
            dir.display()
        );
    }
    Ok(dir)
}

/// A cache is reusable only when the download finished and the advertised
/// shards are all present. Older caches without the marker are revalidated
/// (and, if needed, completed) on the next online run.
fn cache_complete(dir: &Path) -> bool {
    dir.join("config.json").exists() && dir.join(READY_MARKER).exists() && validate_shards(dir)
}

fn validate_shards(dir: &Path) -> bool {
    let index = dir.join("model.safetensors.index.json");
    if let Ok(text) = fs::read_to_string(&index) {
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            if let Some(map) = value["weight_map"].as_object() {
                let mut shards = HashSet::new();
                for name in map.values().filter_map(Value::as_str) {
                    shards.insert(name);
                }
                if !shards.is_empty() {
                    return shards.iter().all(|name| dir.join(name).exists());
                }
            }
        }
    }
    dir.join("model.safetensors").exists() || has_safetensors(dir)
}

fn has_safetensors(dir: &Path) -> bool {
    fs::read_dir(dir)
        .map(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .map(|x| x == "safetensors")
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const READ_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_RETRIES: u32 = 3;
const DOWNLOAD_CHUNK: usize = 128 * 1024;

fn auth_header() -> Option<String> {
    std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(CONNECT_TIMEOUT)
        .timeout_read(READ_TIMEOUT)
        .build()
}

fn authorized_get(agent: &ureq::Agent, url: &str) -> ureq::Request {
    let mut request = agent.get(url);
    if let Some(token) = auth_header() {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    request
}

#[derive(Debug)]
struct HttpError {
    message: String,
    retryable: bool,
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for HttpError {}

fn http_error(url: &str, error: ureq::Error) -> anyhow::Error {
    let retryable = match &error {
        ureq::Error::Status(code, _) => *code == 408 || *code == 429 || *code >= 500,
        _ => true,
    };
    anyhow::Error::new(HttpError {
        message: format!("GET {url}: {error}"),
        retryable,
    })
}

fn is_retryable(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<HttpError>()
        .map(|error| error.retryable)
        .unwrap_or(true)
}

fn with_retries<T>(mut op: impl FnMut() -> Result<T>) -> Result<T> {
    let mut delay = Duration::from_millis(500);
    let mut last_error = None;
    for attempt in 0..=MAX_RETRIES {
        match op() {
            Ok(value) => return Ok(value),
            Err(error) => {
                let retryable = is_retryable(&error);
                last_error = Some(error);
                if !retryable || attempt == MAX_RETRIES {
                    break;
                }
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_secs(8));
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("request failed")))
}

fn get_bytes(url: &str) -> Result<Vec<u8>> {
    with_retries(|| {
        let agent = agent();
        let response = authorized_get(&agent, url)
            .call()
            .map_err(|error| http_error(url, error))?;
        let mut buf = Vec::new();
        response
            .into_reader()
            .read_to_end(&mut buf)
            .with_context(|| format!("read body of {url}"))?;
        Ok(buf)
    })
}

fn part_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    dest.with_file_name(format!(".{name}.part"))
}

fn human_bytes(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GiB", value / (1024.0 * 1024.0 * 1024.0))
    } else if value >= 1024.0 * 1024.0 {
        format!("{:.1} MiB", value / (1024.0 * 1024.0))
    } else if value >= 1024.0 {
        format!("{:.1} KiB", value / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn report_progress(dest: &Path, done: u64, total: Option<u64>) {
    let name = dest
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    match total.filter(|value| *value > 0) {
        Some(total) => {
            let percent = (done.min(total).saturating_mul(100) / total).min(100);
            eprintln!(
                "  {name}: {} / {} ({percent}%)",
                human_bytes(done),
                human_bytes(total)
            );
        }
        None => eprintln!("  {name}: {}", human_bytes(done)),
    }
}

fn download_file(url: &str, dest: &Path) -> Result<()> {
    let part = part_path(dest);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    with_retries(|| download_attempt(url, dest, &part))
}

fn download_attempt(url: &str, dest: &Path, part: &Path) -> Result<()> {
    let existing = fs::metadata(part).map(|meta| meta.len()).unwrap_or(0);
    let agent = agent();
    let mut request = authorized_get(&agent, url);
    if existing > 0 {
        request = request.set("Range", &format!("bytes={existing}-"));
    }
    let response = match request.call() {
        Ok(response) => response,
        Err(ureq::Error::Status(416, _)) => {
            let _ = fs::remove_file(part);
            bail!(
                "partial download of {} is no longer usable; retrying",
                dest.display()
            );
        }
        Err(error) => return Err(http_error(url, error)),
    };
    let status = response.status();
    let mut offset = existing;
    if status != 206 {
        // The server ignored the range or this is a fresh request.
        offset = 0;
        fs::write(part, b"").with_context(|| format!("reset {}", part.display()))?;
    }
    let content_length = response
        .header("Content-Length")
        .and_then(|value| value.parse::<u64>().ok());
    let total = content_length.map(|length| offset + length);
    let mut reader = response.into_reader();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(part)
        .with_context(|| format!("open {}", part.display()))?;
    let mut buffer = vec![0u8; DOWNLOAD_CHUNK];
    let mut done = offset;
    let mut last_report = Instant::now();
    loop {
        let read = reader
            .read(&mut buffer)
            .with_context(|| format!("read body of {url}"))?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .with_context(|| format!("write {}", part.display()))?;
        done += read as u64;
        if last_report.elapsed() >= Duration::from_secs(2) {
            report_progress(dest, done, total);
            last_report = Instant::now();
        }
    }
    file.flush()?;
    if let Some(expected) = content_length {
        let received = done.saturating_sub(offset);
        if received != expected {
            bail!(
                "short download for {}: received {} of {} bytes",
                dest.display(),
                received,
                expected
            );
        }
    }
    fs::rename(part, dest).with_context(|| format!("finalize {}", dest.display()))?;
    report_progress(dest, done, Some(done));
    Ok(())
}

fn download_repo(repo: &str, rev: &str, dir: &Path) -> Result<()> {
    eprintln!("lobotomy: resolving {repo}@{rev} …");
    let api_url = format!("{HF_API}/{repo}/revision/{rev}");
    let body = get_bytes(&api_url).with_context(|| format!("query HF API for {repo}"))?;
    let info: Value = serde_json::from_slice(&body).context("parse HF model info")?;
    let siblings = info["siblings"]
        .as_array()
        .context("HF model info has no siblings list")?;
    let mut wanted: Vec<String> = Vec::new();
    for s in siblings {
        let Some(name) = s["rfilename"].as_str() else {
            continue;
        };
        let keep = name == "config.json"
            || name == "model.safetensors.index.json"
            || name.ends_with(".safetensors")
            || name.starts_with("tokenizer")
            || name == "special_tokens_map.json"
            || name == "generation_config.json";
        if keep && !name.contains("..") {
            wanted.push(name.to_string());
        }
    }
    if wanted.is_empty() {
        bail!("repo {repo}@{rev} exposes no safetensors/config files");
    }
    for name in wanted {
        let dest = dir.join(&name);
        if dest.exists() {
            continue;
        }
        eprintln!("  fetching {name}");
        let url = format!("{HF_RESOLVE}/{repo}/resolve/{rev}/{name}");
        download_file(&url, &dest).with_context(|| format!("download {name}"))?;
    }
    if !validate_shards(dir) {
        bail!("download for {repo}@{rev} is incomplete; rerun to resume the remaining shards");
    }
    fs::write(dir.join(READY_MARKER), b"ready\n")
        .with_context(|| format!("write {}", dir.join(READY_MARKER).display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_shards_requires_every_indexed_file() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001.safetensors","b":"model-00002.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(tmp.path().join("model-00001.safetensors"), b"x").unwrap();
        assert!(!validate_shards(tmp.path()));
        std::fs::write(tmp.path().join("model-00002.safetensors"), b"y").unwrap();
        assert!(validate_shards(tmp.path()));
    }

    #[test]
    fn unsharded_model_validation_checks_the_model_file() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(!validate_shards(tmp.path()));
        std::fs::write(tmp.path().join("model.safetensors"), b"x").unwrap();
        assert!(validate_shards(tmp.path()));
    }

    #[test]
    fn cache_complete_requires_the_ready_marker() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("config.json"), b"{}").unwrap();
        std::fs::write(tmp.path().join("model.safetensors"), b"x").unwrap();
        assert!(!cache_complete(tmp.path()));
        std::fs::write(tmp.path().join(READY_MARKER), b"ready\n").unwrap();
        assert!(cache_complete(tmp.path()));
    }
}
