//! Resolve a model spec to a local directory.
//!
//! Accepts a local path or an HF repo id (`org/model`, optionally
//! `:rev` or `@rev`). Repo ids are downloaded once into
//! `~/.cache/lobotomy/<org>--<model>/<rev>/`; everything after that is local.
//!
//! Missing files are fetched concurrently over a small shared connection pool.
//! Large files are split into byte-range chunks so a single unsharded
//! `model.safetensors` gets the same parallelism as a sharded repo. Chunked
//! downloads write into a preallocated `.part` file and track completed
//! chunks in a `.part.state` sidecar, so an interrupted run resumes only the
//! chunks that did not finish.

use std::collections::{HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const HF_ORIGIN: &str = "https://huggingface.co";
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
const READ_BUFFER: usize = 512 * 1024;

/// Tunables for one download. Production uses the defaults; tests shrink the
/// chunk sizes so range splitting can be exercised on tiny fixtures.
#[derive(Debug, Clone, Copy)]
struct DownloadTuning {
    max_connections: usize,
    chunk_threshold: u64,
    chunk_size: u64,
    show_progress: bool,
}

impl Default for DownloadTuning {
    fn default() -> Self {
        Self {
            max_connections: 8,
            chunk_threshold: 64 * 1024 * 1024,
            chunk_size: 64 * 1024 * 1024,
            show_progress: true,
        }
    }
}

fn api_url(origin: &str, repo: &str, rev: &str) -> String {
    format!("{origin}/api/models/{repo}/revision/{rev}?blobs=true")
}

fn resolve_url(origin: &str, repo: &str, rev: &str, name: &str) -> String {
    format!("{origin}/{repo}/resolve/{rev}/{name}")
}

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

fn non_retryable(message: String) -> anyhow::Error {
    anyhow::Error::new(HttpError {
        message,
        retryable: false,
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

fn get_bytes(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>> {
    with_retries(|| {
        let response = authorized_get(agent, url)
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

/// Parse a `Content-Range: bytes <start>-<end>/<total>` header.
fn parse_content_range(value: &str) -> Option<(u64, u64, u64)> {
    let rest = value.strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    Some((start.parse().ok()?, end.parse().ok()?, total.parse().ok()?))
}

fn part_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    dest.with_file_name(format!(".{name}.part"))
}

fn state_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    dest.with_file_name(format!(".{name}.part.state"))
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

// ---------------------------------------------------------------------------
// Progress tracking and terminal progress bar
// ---------------------------------------------------------------------------

struct FileProgress {
    done: AtomicU64,
    total: AtomicU64,
    finished: AtomicBool,
}

struct Progress {
    files: Mutex<Vec<Arc<FileProgress>>>,
}

#[derive(Clone, Copy)]
struct ProgressSnapshot {
    done: u64,
    total: u64,
    finished: usize,
    files: usize,
}

impl Progress {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            files: Mutex::new(Vec::new()),
        })
    }

    fn add_file(&self) -> Arc<FileProgress> {
        let file = Arc::new(FileProgress {
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
            finished: AtomicBool::new(false),
        });
        self.files.lock().unwrap().push(file.clone());
        file
    }

    fn snapshot(&self) -> ProgressSnapshot {
        let files = self.files.lock().unwrap();
        let mut snapshot = ProgressSnapshot {
            done: 0,
            total: 0,
            finished: 0,
            files: files.len(),
        };
        for file in files.iter() {
            snapshot.done += file.done.load(Ordering::Relaxed);
            snapshot.total += file.total.load(Ordering::Relaxed);
            if file.finished.load(Ordering::Relaxed) {
                snapshot.finished += 1;
            }
        }
        snapshot
    }
}

const MAX_PROGRESS_WIDTH: usize = 72;
const MIN_BAR_WIDTH: usize = 4;
const MAX_BAR_WIDTH: usize = 32;

fn render_bar(fraction: f64, width: usize) -> String {
    let filled = ((fraction * width as f64).round() as usize).min(width);
    format!("{}{}", "#".repeat(filled), "-".repeat(width - filled))
}

/// Build one progress line no wider than `max_width` columns.
///
/// The bar is pure ASCII so terminals that render Unicode block glyphs as
/// double-width cannot make the line wrap, and trailing fields are dropped on
/// narrow terminals instead of letting the line wrap onto another row (a
/// wrapped line breaks `\r`-based redrawing and leaves a trail of rows).
fn progress_line(snapshot: ProgressSnapshot, rate: f64, max_width: usize) -> String {
    let rate_text = format!("{}/s", human_bytes(rate.max(0.0) as u64));
    let files_text = format!("{}/{} files", snapshot.finished, snapshot.files);
    if snapshot.total == 0 {
        let full = format!(
            "  downloading… {}  {rate_text}  ({files_text})",
            human_bytes(snapshot.done)
        );
        if full.chars().count() <= max_width {
            return full;
        }
        return format!("  downloading… {}  {rate_text}", human_bytes(snapshot.done));
    }
    let done = snapshot.done.min(snapshot.total);
    let fraction = done as f64 / snapshot.total as f64;
    let percent = (fraction * 100.0).round() as u64;
    let amounts = format!("{} / {}", human_bytes(done), human_bytes(snapshot.total));
    let suffixes = [
        format!(" {percent:>3}%  {amounts}  {rate_text}  ({files_text})"),
        format!(" {percent:>3}%  {amounts}  {rate_text}"),
        format!(" {percent:>3}%  {amounts}"),
        format!(" {percent:>3}%"),
    ];
    let suffix = suffixes
        .iter()
        .find(|suffix| 4 + MIN_BAR_WIDTH + suffix.chars().count() <= max_width)
        .unwrap_or(&suffixes[suffixes.len() - 1]);
    let bar_width = max_width
        .saturating_sub(4 + suffix.chars().count())
        .clamp(MIN_BAR_WIDTH, MAX_BAR_WIDTH);
    format!("  [{}]{suffix}", render_bar(fraction, bar_width))
}

fn draw_progress(
    out: &mut impl Write,
    progress: &Progress,
    tty: bool,
    rate: f64,
    finish: bool,
) -> std::io::Result<()> {
    let snapshot = progress.snapshot();
    let max_width = if tty {
        // Keep a column of slack and a conservative ceiling so a slightly
        // mis-reported terminal size (or a sidebar) cannot force a wrap.
        crossterm::terminal::size()
            .map(|(cols, _)| cols as usize)
            .unwrap_or(80)
            .saturating_sub(1)
            .min(MAX_PROGRESS_WIDTH)
    } else {
        MAX_PROGRESS_WIDTH
    };
    let line = progress_line(snapshot, rate, max_width);
    if tty {
        if finish {
            write!(out, "\r{line}\x1b[K\n")?;
        } else {
            write!(out, "\r{line}\x1b[K")?;
        }
    } else {
        writeln!(out, "{line}")?;
    }
    out.flush()
}

struct Reporter {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Reporter {
    fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn start_reporter(progress: Arc<Progress>) -> Reporter {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let tty = std::io::stderr().is_terminal();
    let handle = std::thread::spawn(move || {
        let mut out = std::io::stderr();
        let mut last_tick = Instant::now();
        let mut last_done = 0u64;
        let mut rate = 0f64;
        let mut last_plain: Option<Instant> = None;
        if tty {
            let _ = draw_progress(&mut out, &progress, true, 0.0, false);
        }
        loop {
            let stopping = flag.load(Ordering::Relaxed);
            let now = Instant::now();
            let snapshot = progress.snapshot();
            let elapsed = now.duration_since(last_tick).as_secs_f64();
            if elapsed >= 0.1 {
                let instant = snapshot.done.saturating_sub(last_done) as f64 / elapsed;
                rate = if rate == 0.0 {
                    instant
                } else {
                    rate * 0.75 + instant * 0.25
                };
                last_tick = now;
                last_done = snapshot.done;
            }
            if stopping {
                let _ = draw_progress(&mut out, &progress, tty, rate, true);
                break;
            }
            if tty {
                let _ = draw_progress(&mut out, &progress, true, rate, false);
                std::thread::sleep(Duration::from_millis(100));
            } else {
                let due = last_plain
                    .map(|at| at.elapsed() >= Duration::from_secs(10))
                    .unwrap_or(true);
                if due {
                    let _ = draw_progress(&mut out, &progress, false, rate, false);
                    last_plain = Some(now);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    });
    Reporter {
        stop,
        handle: Some(handle),
    }
}

// ---------------------------------------------------------------------------
// Chunk state
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct ChunkStateFile {
    size: u64,
    chunk_size: u64,
    done: Vec<usize>,
}

struct ChunkTracker {
    path: PathBuf,
    size: u64,
    chunk_size: u64,
    done: HashSet<usize>,
}

impl ChunkTracker {
    fn write(&self) -> Result<()> {
        let mut done: Vec<usize> = self.done.iter().copied().collect();
        done.sort_unstable();
        let payload = serde_json::to_vec(&ChunkStateFile {
            size: self.size,
            chunk_size: self.chunk_size,
            done,
        })?;
        let mut tmp = self.path.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        fs::write(&tmp, payload)?;
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}

fn load_chunk_tracker(
    state: &Path,
    part: &Path,
    total: u64,
    chunk_size: u64,
) -> Option<ChunkTracker> {
    let part_len = fs::metadata(part).ok()?.len();
    if part_len != total {
        return None;
    }
    let text = fs::read_to_string(state).ok()?;
    let parsed: ChunkStateFile = serde_json::from_str(&text).ok()?;
    if parsed.size != total || parsed.chunk_size != chunk_size {
        return None;
    }
    let n_chunks = total.div_ceil(chunk_size);
    let done: HashSet<usize> = parsed
        .done
        .into_iter()
        .filter(|&index| (index as u64) < n_chunks)
        .collect();
    Some(ChunkTracker {
        path: state.to_path_buf(),
        size: total,
        chunk_size,
        done,
    })
}

fn chunk_len(total: u64, chunk_size: u64, index: usize) -> u64 {
    let offset = index as u64 * chunk_size;
    total.saturating_sub(offset).min(chunk_size)
}

fn preallocate_part(part: &Path, total: u64) -> Result<()> {
    if let Some(parent) = part.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(part)
        .with_context(|| format!("create {}", part.display()))?;
    file.set_len(total)
        .with_context(|| format!("size {}", part.display()))?;
    Ok(())
}

struct ChunkPlan {
    name: String,
    url: String,
    dest: PathBuf,
    part: PathBuf,
    size: u64,
    state_path: PathBuf,
    tracker: Mutex<ChunkTracker>,
    cancelled: AtomicBool,
    range_unsupported: AtomicBool,
    progress: Arc<FileProgress>,
}

fn record_chunk(plan: &ChunkPlan, index: usize) -> Result<()> {
    let mut tracker = plan.tracker.lock().unwrap();
    tracker.done.insert(index);
    tracker.write()
}

enum Job {
    Whole {
        name: String,
        url: String,
        dest: PathBuf,
        progress: Arc<FileProgress>,
    },
    Chunk {
        plan: Arc<ChunkPlan>,
        index: usize,
        offset: u64,
        len: u64,
    },
}

// ---------------------------------------------------------------------------
// Network transfers
// ---------------------------------------------------------------------------

/// Single-stream download with whole-file resume. Used for small files and as
/// the fallback when a server ignores byte ranges.
fn download_whole(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    progress: &FileProgress,
) -> Result<()> {
    let part = part_path(dest);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    with_retries(|| download_attempt(agent, url, dest, &part, progress))
}

fn download_attempt(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    part: &Path,
    progress: &FileProgress,
) -> Result<()> {
    let existing = fs::metadata(part).map(|meta| meta.len()).unwrap_or(0);
    let mut request = authorized_get(agent, url).set("Accept-Encoding", "identity");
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
    let content_length = response
        .header("Content-Length")
        .and_then(|value| value.parse::<u64>().ok());
    let header_range = response
        .header("Content-Range")
        .and_then(parse_content_range);
    let mut offset = existing;
    progress.done.store(offset, Ordering::Relaxed);
    if status != 206 {
        // The server ignored the range or this is a fresh request.
        offset = 0;
        progress.done.store(0, Ordering::Relaxed);
        fs::write(part, b"").with_context(|| format!("reset {}", part.display()))?;
        if let Some(length) = content_length {
            progress.total.store(length, Ordering::Relaxed);
        }
    } else if let Some((start, _end, total)) = header_range {
        if existing > 0 && start != existing {
            bail!(
                "unexpected range start for {}: asked for {existing}, got {start}",
                dest.display()
            );
        }
        progress.total.store(total, Ordering::Relaxed);
    } else if let Some(length) = content_length {
        progress.total.store(offset + length, Ordering::Relaxed);
    }
    let total = content_length.map(|length| offset + length);
    let mut reader = response.into_reader();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(part)
        .with_context(|| format!("open {}", part.display()))?;
    let mut buffer = vec![0u8; READ_BUFFER];
    let mut done = offset;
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
        progress.done.store(done, Ordering::Relaxed);
    }
    file.flush()?;
    if let Some(expected) = total {
        if done != expected {
            bail!(
                "short download for {}: received {} of {} bytes",
                dest.display(),
                done,
                expected
            );
        }
    }
    fs::rename(part, dest).with_context(|| format!("finalize {}", dest.display()))?;
    if progress.total.load(Ordering::Relaxed) == 0 {
        progress.total.store(done, Ordering::Relaxed);
    }
    progress.done.store(done, Ordering::Relaxed);
    Ok(())
}

fn download_chunk(agent: &ureq::Agent, plan: &ChunkPlan, offset: u64, len: u64) -> Result<()> {
    let end = offset + len - 1;
    let request = authorized_get(agent, &plan.url)
        .set("Range", &format!("bytes={offset}-{end}"))
        .set("Accept-Encoding", "identity");
    let response = match request.call() {
        Ok(response) => response,
        Err(ureq::Error::Status(416, _)) => {
            return Err(non_retryable(format!(
                "range {offset}-{end} of {} is not satisfiable",
                plan.dest.display()
            )));
        }
        Err(error) => return Err(http_error(&plan.url, error)),
    };
    if response.status() != 206 {
        plan.range_unsupported.store(true, Ordering::Relaxed);
        return Err(non_retryable(format!(
            "{} ignored the Range header at byte {offset}",
            plan.url
        )));
    }
    if let Some((start, _end, _total)) = response
        .header("Content-Range")
        .and_then(parse_content_range)
    {
        if start != offset {
            bail!(
                "unexpected range start for {}: asked for {offset}, got {start}",
                plan.dest.display()
            );
        }
    }
    let mut file = OpenOptions::new()
        .write(true)
        .open(&plan.part)
        .with_context(|| format!("open {}", plan.part.display()))?;
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("seek {}", plan.part.display()))?;
    let mut reader = response.into_reader();
    let mut buffer = vec![0u8; READ_BUFFER];
    let mut received = 0u64;
    let mut counted = 0u64;
    let transfer = (|| -> Result<()> {
        loop {
            let read = reader
                .read(&mut buffer)
                .with_context(|| format!("read body of {}", plan.url))?;
            if read == 0 {
                break;
            }
            file.write_all(&buffer[..read])
                .with_context(|| format!("write {}", plan.part.display()))?;
            received += read as u64;
            counted += read as u64;
            plan.progress.done.fetch_add(read as u64, Ordering::Relaxed);
        }
        Ok(())
    })();
    if let Err(error) = transfer {
        plan.progress.done.fetch_sub(counted, Ordering::Relaxed);
        return Err(error);
    }
    if received != len {
        plan.progress.done.fetch_sub(counted, Ordering::Relaxed);
        bail!(
            "short range download for {}: received {received} of {len} bytes",
            plan.dest.display()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Repo download orchestration
// ---------------------------------------------------------------------------

fn download_repo(repo: &str, rev: &str, dir: &Path) -> Result<()> {
    download_repo_at(HF_ORIGIN, repo, rev, dir, DownloadTuning::default())
}

fn download_repo_at(
    origin: &str,
    repo: &str,
    rev: &str,
    dir: &Path,
    tuning: DownloadTuning,
) -> Result<()> {
    eprintln!("lobotomy: resolving {repo}@{rev} …");
    let agent = agent();
    let body = get_bytes(&agent, &api_url(origin, repo, rev))
        .with_context(|| format!("query HF API for {repo}"))?;
    let info: Value = serde_json::from_slice(&body).context("parse HF model info")?;
    let siblings = info["siblings"]
        .as_array()
        .context("HF model info has no siblings list")?;
    let mut wanted: Vec<(String, Option<u64>)> = Vec::new();
    let mut seen = HashSet::new();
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
        if keep && !name.contains("..") && seen.insert(name.to_string()) {
            let size = s["lfs"]["size"].as_u64().or_else(|| s["size"].as_u64());
            wanted.push((name.to_string(), size));
        }
    }
    if wanted.is_empty() {
        bail!("repo {repo}@{rev} exposes no safetensors/config files");
    }

    let progress = Progress::new();
    let mut jobs: Vec<Job> = Vec::new();
    let mut chunk_plans: Vec<Arc<ChunkPlan>> = Vec::new();

    for (name, size) in wanted {
        let dest = dir.join(&name);
        if dest.exists() {
            continue;
        }
        let url = resolve_url(origin, repo, rev, &name);
        let part = part_path(&dest);
        let state = state_path(&dest);
        let file_progress = progress.add_file();
        if let Some(total) = size {
            file_progress.total.store(total, Ordering::Relaxed);
        }

        let chunkable = tuning.chunk_size > 0
            && size
                .map(|total| total >= tuning.chunk_threshold)
                .unwrap_or(false);

        if let Some(total) = size.filter(|_| chunkable) {
            let loaded = load_chunk_tracker(&state, &part, total, tuning.chunk_size);
            let part_len = fs::metadata(&part).map(|meta| meta.len()).unwrap_or(0);
            // A `.part` without matching state is a download started by an
            // older lobotomy version; finish it with whole-file resume
            // instead of discarding the bytes already downloaded.
            let legacy_partial = loaded.is_none() && part_len > 0 && part_len < total;
            if !legacy_partial {
                let tracker = match loaded {
                    Some(tracker) => tracker,
                    None => {
                        preallocate_part(&part, total)
                            .with_context(|| format!("prepare {}", part.display()))?;
                        let tracker = ChunkTracker {
                            path: state.clone(),
                            size: total,
                            chunk_size: tuning.chunk_size,
                            done: HashSet::new(),
                        };
                        tracker
                            .write()
                            .with_context(|| format!("write {}", state.display()))?;
                        tracker
                    }
                };
                let done_bytes: u64 = tracker
                    .done
                    .iter()
                    .map(|&index| chunk_len(total, tuning.chunk_size, index))
                    .sum();
                file_progress.done.store(done_bytes, Ordering::Relaxed);
                let n_chunks = total.div_ceil(tuning.chunk_size) as usize;
                let missing: Vec<usize> = (0..n_chunks)
                    .filter(|index| !tracker.done.contains(index))
                    .collect();
                let plan = Arc::new(ChunkPlan {
                    name,
                    url,
                    dest,
                    part,
                    size: total,
                    state_path: state,
                    tracker: Mutex::new(tracker),
                    cancelled: AtomicBool::new(false),
                    range_unsupported: AtomicBool::new(false),
                    progress: file_progress,
                });
                for index in missing {
                    let offset = index as u64 * tuning.chunk_size;
                    let len = chunk_len(total, tuning.chunk_size, index);
                    jobs.push(Job::Chunk {
                        plan: plan.clone(),
                        index,
                        offset,
                        len,
                    });
                }
                chunk_plans.push(plan);
                continue;
            }
        }
        jobs.push(Job::Whole {
            name,
            url,
            dest,
            progress: file_progress,
        });
    }

    let reporter = if tuning.show_progress && !jobs.is_empty() {
        Some(start_reporter(progress.clone()))
    } else {
        None
    };

    let errors: Mutex<Vec<anyhow::Error>> = Mutex::new(Vec::new());
    if !jobs.is_empty() {
        let queue: Mutex<VecDeque<usize>> = Mutex::new((0..jobs.len()).collect());
        let workers = tuning.max_connections.clamp(1, jobs.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let Some(job_index) = queue.lock().unwrap().pop_front() else {
                        break;
                    };
                    match &jobs[job_index] {
                        Job::Whole {
                            name,
                            url,
                            dest,
                            progress,
                        } => match download_whole(&agent, url, dest, progress) {
                            Ok(()) => progress.finished.store(true, Ordering::Relaxed),
                            Err(error) => errors
                                .lock()
                                .unwrap()
                                .push(error.context(format!("download {name}"))),
                        },
                        Job::Chunk {
                            plan,
                            index,
                            offset,
                            len,
                        } => {
                            if plan.cancelled.load(Ordering::Relaxed) {
                                continue;
                            }
                            match with_retries(|| download_chunk(&agent, plan, *offset, *len)) {
                                Ok(()) => {
                                    if let Err(error) = record_chunk(plan, *index) {
                                        plan.cancelled.store(true, Ordering::Relaxed);
                                        errors.lock().unwrap().push(error.context(format!(
                                            "save download state for {}",
                                            plan.name
                                        )));
                                    }
                                }
                                Err(error) => {
                                    plan.cancelled.store(true, Ordering::Relaxed);
                                    if !plan.range_unsupported.load(Ordering::Relaxed) {
                                        errors.lock().unwrap().push(error.context(format!(
                                            "download {} (bytes {offset}..{})",
                                            plan.name,
                                            offset + len
                                        )));
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        // Servers that ignore Range get a single-stream retry per affected file.
        for plan in &chunk_plans {
            if !plan.range_unsupported.load(Ordering::Relaxed) {
                continue;
            }
            let _ = fs::remove_file(&plan.part);
            let _ = fs::remove_file(&plan.state_path);
            plan.progress.done.store(0, Ordering::Relaxed);
            plan.progress.total.store(plan.size, Ordering::Relaxed);
            match download_whole(&agent, &plan.url, &plan.dest, &plan.progress) {
                Ok(()) => plan.progress.finished.store(true, Ordering::Relaxed),
                Err(error) => errors
                    .lock()
                    .unwrap()
                    .push(error.context(format!("download {}", plan.name))),
            }
        }
    }

    // Promote fully-chunked files from `.part` to their final name.
    for plan in &chunk_plans {
        if plan.cancelled.load(Ordering::Relaxed) || plan.range_unsupported.load(Ordering::Relaxed)
        {
            continue;
        }
        let complete = {
            let tracker = plan.tracker.lock().unwrap();
            tracker.done.len() as u64 == plan.size.div_ceil(tracker.chunk_size)
        };
        if !complete {
            continue;
        }
        match fs::rename(&plan.part, &plan.dest) {
            Ok(()) => {
                let _ = fs::remove_file(&plan.state_path);
                plan.progress.done.store(plan.size, Ordering::Relaxed);
                plan.progress.finished.store(true, Ordering::Relaxed);
            }
            Err(error) => errors.lock().unwrap().push(
                anyhow::Error::new(error).context(format!("finalize {}", plan.dest.display())),
            ),
        }
    }

    if let Some(reporter) = reporter {
        reporter.stop();
    }

    let mut errors = errors.into_inner().unwrap();
    if !errors.is_empty() {
        let first = errors.remove(0);
        if errors.is_empty() {
            return Err(first);
        }
        return Err(first.context(format!(
            "{} downloads failed; first failure",
            errors.len() + 1
        )));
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
    use std::collections::HashMap;
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::atomic::AtomicUsize;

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

    // -- local HTTP test server ---------------------------------------------

    #[derive(Clone)]
    struct TestOptions {
        support_ranges: bool,
        delay: Duration,
        fail_first_500: usize,
        truncate_first_at: Option<u64>,
    }

    impl Default for TestOptions {
        fn default() -> Self {
            Self {
                support_ranges: true,
                delay: Duration::ZERO,
                fail_first_500: 0,
                truncate_first_at: None,
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedRequest {
        path: String,
        range: Option<(u64, Option<u64>)>,
        status: u16,
    }

    struct ServerMetrics {
        active: AtomicUsize,
        max_active: AtomicUsize,
        requests: Mutex<Vec<RecordedRequest>>,
        fail_500_left: Mutex<usize>,
        truncate_left: Mutex<Option<u64>>,
    }

    struct TestServer {
        origin: String,
        metrics: Arc<ServerMetrics>,
        shutdown: Arc<AtomicBool>,
        join: Option<std::thread::JoinHandle<()>>,
    }

    impl TestServer {
        fn start(files: HashMap<String, Vec<u8>>, options: TestOptions) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let metrics = Arc::new(ServerMetrics {
                active: AtomicUsize::new(0),
                max_active: AtomicUsize::new(0),
                requests: Mutex::new(Vec::new()),
                fail_500_left: Mutex::new(options.fail_first_500),
                truncate_left: Mutex::new(options.truncate_first_at),
            });
            let shutdown = Arc::new(AtomicBool::new(false));
            let files = Arc::new(files);
            let metrics_thread = metrics.clone();
            let shutdown_thread = shutdown.clone();
            let join = std::thread::spawn(move || {
                while !shutdown_thread.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let files = files.clone();
                            let metrics = metrics_thread.clone();
                            let options = options.clone();
                            std::thread::spawn(move || {
                                handle_connection(stream, &files, &metrics, &options);
                            });
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                origin: format!("http://{addr}"),
                metrics,
                shutdown,
                join: Some(join),
            }
        }

        fn requests(&self) -> Vec<RecordedRequest> {
            self.metrics.requests.lock().unwrap().clone()
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }

    struct ActiveGuard<'a>(&'a AtomicUsize);

    impl Drop for ActiveGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn record(metrics: &ServerMetrics, path: &str, range: Option<(u64, Option<u64>)>, status: u16) {
        metrics.requests.lock().unwrap().push(RecordedRequest {
            path: path.to_string(),
            range,
            status,
        });
    }

    fn parse_range_header(value: &str) -> Option<(u64, Option<u64>)> {
        let rest = value.trim().strip_prefix("bytes=")?;
        let (start, end) = rest.split_once('-')?;
        let start = start.parse().ok()?;
        let end = if end.is_empty() {
            None
        } else {
            Some(end.parse().ok()?)
        };
        Some((start, end))
    }

    fn write_response(
        stream: &mut TcpStream,
        status: u16,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> std::io::Result<()> {
        let reason = match status {
            200 => "OK",
            206 => "Partial Content",
            404 => "Not Found",
            416 => "Range Not Satisfiable",
            500 => "Internal Server Error",
            _ => "Unknown",
        };
        let mut head = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
        stream.flush()
    }

    fn handle_connection(
        mut stream: TcpStream,
        files: &HashMap<String, Vec<u8>>,
        metrics: &ServerMetrics,
        options: &TestOptions,
    ) {
        let mut head = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => return,
                Ok(read) => {
                    head.extend_from_slice(&buf[..read]);
                    if head.windows(4).any(|window| window == b"\r\n\r\n") || head.len() > 64 * 1024
                    {
                        break;
                    }
                }
                Err(_) => return,
            }
        }
        let text = String::from_utf8_lossy(&head);
        let mut lines = text.split("\r\n");
        let Some(request_line) = lines.next() else {
            return;
        };
        let mut parts = request_line.split_whitespace();
        let _method = parts.next().unwrap_or("GET");
        let target = parts.next().unwrap_or("/");
        let mut range_header: Option<String> = None;
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("range") {
                    range_header = Some(value.trim().to_string());
                }
            }
        }
        let path = target.split('?').next().unwrap_or("/").to_string();

        if path.starts_with("/api/models/") {
            let siblings: Vec<Value> = files
                .iter()
                .map(|(name, bytes)| serde_json::json!({ "rfilename": name, "size": bytes.len() }))
                .collect();
            let body = serde_json::to_vec(&serde_json::json!({ "siblings": siblings })).unwrap();
            let _ = write_response(
                &mut stream,
                200,
                &[("Content-Type", "application/json")],
                &body,
            );
            return;
        }

        let name = path.rsplit('/').next().unwrap_or("");
        let Some(body) = files.get(name) else {
            record(metrics, &path, None, 404);
            let _ = write_response(&mut stream, 404, &[], b"");
            return;
        };
        let size = body.len() as u64;
        let range = range_header.as_deref().and_then(parse_range_header);

        let active = metrics.active.fetch_add(1, Ordering::SeqCst) + 1;
        metrics.max_active.fetch_max(active, Ordering::SeqCst);
        let _active = ActiveGuard(&metrics.active);
        if !options.delay.is_zero() {
            std::thread::sleep(options.delay);
        }

        let fail_500 = {
            let mut left = metrics.fail_500_left.lock().unwrap();
            if *left > 0 {
                *left -= 1;
                true
            } else {
                false
            }
        };
        if fail_500 {
            record(metrics, &path, range, 500);
            let _ = write_response(&mut stream, 500, &[], b"");
            return;
        }

        if options.support_ranges {
            if let Some((start, end_opt)) = range {
                if start >= size {
                    record(metrics, &path, Some((start, end_opt)), 416);
                    let header = format!("bytes */{size}");
                    let _ = write_response(&mut stream, 416, &[("Content-Range", &header)], b"");
                    return;
                }
                let end = end_opt.unwrap_or(size - 1).min(size - 1);
                let chunk = &body[start as usize..=end as usize];
                let content_range = format!("bytes {start}-{end}/{size}");
                record(metrics, &path, Some((start, end_opt)), 206);
                let truncate = {
                    let mut left = metrics.truncate_left.lock().unwrap();
                    if *left == Some(start) {
                        *left = None;
                        true
                    } else {
                        false
                    }
                };
                if truncate {
                    let head = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: {content_range}\r\nConnection: close\r\n\r\n",
                        chunk.len()
                    );
                    if stream.write_all(head.as_bytes()).is_ok() {
                        let _ = stream.write_all(&chunk[..chunk.len() / 2]);
                        let _ = stream.flush();
                        let _ = stream.shutdown(Shutdown::Both);
                    }
                    return;
                }
                let headers = [
                    ("Content-Range", content_range.as_str()),
                    ("Accept-Ranges", "bytes"),
                ];
                let _ = write_response(&mut stream, 206, &headers, chunk);
                return;
            }
        }

        record(metrics, &path, range, 200);
        let ranges = if options.support_ranges {
            "bytes"
        } else {
            "none"
        };
        let _ = write_response(&mut stream, 200, &[("Accept-Ranges", ranges)], body);
    }

    fn test_tuning(
        max_connections: usize,
        chunk_threshold: u64,
        chunk_size: u64,
    ) -> DownloadTuning {
        DownloadTuning {
            max_connections,
            chunk_threshold,
            chunk_size,
            show_progress: false,
        }
    }

    fn pattern(len: usize, seed: u32) -> Vec<u8> {
        (0..len as u32)
            .map(|value| (value.wrapping_mul(31).wrapping_add(seed) % 251) as u8)
            .collect()
    }

    #[test]
    fn downloads_files_in_parallel_and_matches_bytes() {
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        for index in 0..4u32 {
            files.insert(
                format!("model-0000{index}.safetensors"),
                pattern(4096, index),
            );
        }
        let server = TestServer::start(
            files.clone(),
            TestOptions {
                delay: Duration::from_millis(60),
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let tuning = test_tuning(4, 1024 * 1024, 1024 * 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        for (name, bytes) in &files {
            assert_eq!(
                std::fs::read(dir.path().join(name)).unwrap(),
                *bytes,
                "{name}"
            );
        }
        assert!(
            server.metrics.max_active.load(Ordering::SeqCst) >= 2,
            "files were not downloaded concurrently"
        );
        assert!(dir.path().join(READY_MARKER).exists());
    }

    #[test]
    fn downloads_large_file_in_parallel_chunks() {
        let bytes = pattern(10_000, 7);
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        files.insert("model.safetensors".to_string(), bytes.clone());
        let server = TestServer::start(
            files,
            TestOptions {
                delay: Duration::from_millis(40),
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let tuning = test_tuning(4, 1024, 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("model.safetensors")).unwrap(),
            bytes
        );
        assert!(
            server.metrics.max_active.load(Ordering::SeqCst) >= 2,
            "chunks were not downloaded concurrently"
        );
        let mut ranges: Vec<(u64, u64)> = server
            .requests()
            .into_iter()
            .filter(|request| request.path.ends_with("model.safetensors"))
            .filter_map(|request| {
                request
                    .range
                    .map(|(start, end)| (start, end.expect("chunk ranges must be closed")))
            })
            .collect();
        ranges.sort_unstable();
        let mut next = 0;
        for (start, end) in ranges {
            assert_eq!(start, next, "chunk ranges must tile the file exactly");
            next = end + 1;
        }
        assert_eq!(next, bytes.len() as u64);
        let dest = dir.path().join("model.safetensors");
        assert!(!part_path(&dest).exists());
        assert!(!state_path(&dest).exists());
    }

    #[test]
    fn resume_skips_completed_chunks() {
        let bytes = pattern(10_000, 11);
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        files.insert("model.safetensors".to_string(), bytes.clone());
        let server = TestServer::start(files, TestOptions::default());
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.safetensors");
        let part = part_path(&dest);
        let state = state_path(&dest);
        let total = bytes.len() as u64;
        let chunk_size = 1024u64;
        preallocate_part(&part, total).unwrap();
        let start = (3 * chunk_size) as usize;
        let end = start + chunk_size as usize;
        {
            let mut file = OpenOptions::new().write(true).open(&part).unwrap();
            file.seek(SeekFrom::Start(start as u64)).unwrap();
            file.write_all(&bytes[start..end]).unwrap();
        }
        let tracker = ChunkTracker {
            path: state,
            size: total,
            chunk_size,
            done: HashSet::from([3usize]),
        };
        tracker.write().unwrap();

        let tuning = test_tuning(2, 1024, 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), bytes);

        let requested: Vec<(u64, Option<u64>)> = server
            .requests()
            .into_iter()
            .filter(|request| request.path.ends_with("model.safetensors"))
            .filter_map(|request| request.range)
            .collect();
        assert!(
            requested.iter().all(|(start, _)| *start != 3 * chunk_size),
            "completed chunk 3 must not be refetched: {requested:?}"
        );
        assert_eq!(requested.len() as u64, total.div_ceil(chunk_size) - 1);
    }

    #[test]
    fn legacy_partial_part_finishes_with_whole_file_range() {
        let bytes = pattern(6000, 23);
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        files.insert("model.safetensors".to_string(), bytes.clone());
        let server = TestServer::start(files, TestOptions::default());
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.safetensors");
        fs::write(part_path(&dest), &bytes[..1500]).unwrap();

        let tuning = test_tuning(4, 1024, 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), bytes);

        let ranges: Vec<(u64, Option<u64>)> = server
            .requests()
            .into_iter()
            .filter(|request| request.path.ends_with("model.safetensors"))
            .filter_map(|request| request.range)
            .collect();
        assert_eq!(ranges, vec![(1500, None)]);
    }

    #[test]
    fn retries_truncated_chunk() {
        let bytes = pattern(5000, 5);
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        files.insert("model.safetensors".to_string(), bytes.clone());
        let server = TestServer::start(
            files,
            TestOptions {
                truncate_first_at: Some(0),
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let tuning = test_tuning(3, 1024, 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("model.safetensors")).unwrap(),
            bytes
        );
        let first_chunk: Vec<RecordedRequest> = server
            .requests()
            .into_iter()
            .filter(|request| request.range == Some((0, Some(1023))))
            .collect();
        assert_eq!(
            first_chunk.len(),
            2,
            "truncated range must be retried exactly once: {first_chunk:?}"
        );
    }

    #[test]
    fn retries_server_error() {
        let bytes = pattern(3000, 3);
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        files.insert("model.safetensors".to_string(), bytes.clone());
        let server = TestServer::start(
            files,
            TestOptions {
                fail_first_500: 1,
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let tuning = test_tuning(2, 1024, 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("model.safetensors")).unwrap(),
            bytes
        );
        assert!(server
            .requests()
            .iter()
            .any(|request| request.status == 500));
    }

    #[test]
    fn falls_back_to_single_stream_without_range_support() {
        let bytes = pattern(5000, 17);
        let mut files = HashMap::new();
        files.insert("config.json".to_string(), b"{}".to_vec());
        files.insert("model.safetensors".to_string(), bytes.clone());
        let server = TestServer::start(
            files,
            TestOptions {
                support_ranges: false,
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let tuning = test_tuning(4, 1024, 1024);
        download_repo_at(&server.origin, "org/model", "main", dir.path(), tuning).unwrap();
        let dest = dir.path().join("model.safetensors");
        assert_eq!(std::fs::read(&dest).unwrap(), bytes);
        assert!(!part_path(&dest).exists());
        assert!(!state_path(&dest).exists());
        let requests = server.requests();
        assert!(requests
            .iter()
            .any(|request| request.range.is_some() && request.status == 200));
        assert!(requests
            .iter()
            .any(|request| request.range.is_none() && request.status == 200));
    }

    #[test]
    fn progress_line_never_exceeds_width_and_is_ascii() {
        let snapshot = ProgressSnapshot {
            done: 123 * 1024 * 1024,
            total: 949 * 1024 * 1024,
            finished: 2,
            files: 5,
        };
        for width in [20usize, 24, 30, 40, 60, 72, 100] {
            let line = progress_line(snapshot, 10.5 * 1024.0 * 1024.0, width);
            assert!(
                line.chars().count() <= width,
                "width {width}: {line:?} is {} chars",
                line.chars().count()
            );
            assert!(line.is_ascii(), "non-ASCII progress glyph in {line:?}");
        }
        let unknown = ProgressSnapshot {
            done: 1024,
            total: 0,
            finished: 0,
            files: 1,
        };
        let line = progress_line(unknown, 0.0, 72);
        assert!(line.chars().count() <= 72);
    }
}
