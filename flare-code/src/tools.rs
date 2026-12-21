/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Worker workspace tools (`read`, `edit`, `write`, `shell`), PTY-to-`Append` background output
//! streaming, and disk-backed verbatim code pin hydration.

use std::{
    collections::HashMap,
    fs::{self, File},
    future::Future,
    io::{Read, Write},
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant, SystemTime},
};

use portable_pty::{CommandBuilder, PtySize, native_pty_system};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use crate::{
    proto::AppendChunk,
    safety::{SafetyAction, has_git_component, is_within_repo, resolve_target_path},
    workspace::MergeConflict,
};

/// Default maximum lines returned by one `read` call.
pub const DEFAULT_READ_MAX_LINES: usize = 2_000;
/// Maximum formatted text bytes returned by one `read` call (`64 KiB`).
pub const DEFAULT_READ_MAX_BYTES: usize = 64 * 1024;
/// Default maximum raw image file size (`16 MiB`, safely under the `32 MiB` gRPC frame ceiling
/// after base64 expansion).
pub const DEFAULT_MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Hard client cap on raw image bytes before base64 encoding (`22 MiB` raw ≈ `29.3 MiB` base64).
pub const MAX_CLIENT_IMAGE_BYTES: usize = 22 * 1024 * 1024;
/// Default `shell` timeout in seconds.
pub const DEFAULT_SHELL_TIMEOUT_SECS: u64 = 120;
/// Maximum permitted `shell` timeout in seconds.
pub const MAX_SHELL_TIMEOUT_SECS: u64 = 600;
/// Live head streaming budget before spilling full `shell` output to a session log (`24 KiB`).
pub const SHELL_LIVE_HEAD_BUDGET: usize = 24 * 1024;
/// Tail bytes included in the tool result after a `shell` spill (`8 KiB`).
pub const SHELL_SPILL_TAIL_BYTES: usize = 8 * 1024;
/// Flush threshold for incremental `Append` chunks during `shell` execution (`4 KiB`).
pub const SHELL_FLUSH_CHUNK_BYTES: usize = 4 * 1024;
/// Flush interval for incremental `Append` chunks during `shell` execution.
pub const SHELL_FLUSH_INTERVAL: Duration = Duration::from_millis(250);

/// Context lines added above and below each conflict-marker span during auto-pinning.
pub const CONFLICT_PIN_CONTEXT_LINES: usize = 5;

const BINARY_PROBE_BYTES: usize = 8 * 1024;

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Authorization hook invoked before executing shell commands or out-of-repo file operations.
pub trait ActionAuthorizer: Send + Sync {
    fn authorize<'a>(
        &'a self,
        action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>>;
}

/// Authorizer that permits all actions without prompting (used for `--allow-unsafe` and unit tests).
pub struct AllowAllAuthorizer;

impl ActionAuthorizer for AllowAllAuthorizer {
    fn authorize<'a>(
        &'a self,
        _action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
}

/// Authorizer that denies all screened actions (used for safety tests).
pub struct DenyAllAuthorizer;

impl ActionAuthorizer for DenyAllAuthorizer {
    fn authorize<'a>(
        &'a self,
        action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async move { Err(format!("action denied: {action:?}")) })
    }
}

/// Structured output returned by executing one worker tool call.
#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub content: String,
    pub image_urls: Vec<String>,
    pub is_error: bool,
    pub summary: String,
    pub diff: Option<String>,
    pub spill_log_path: Option<String>,
    pub elapsed_ms: u64,
    pub inspected_paths: Vec<String>,
}

/// Reference to a repository line range returned by a worker for disk-backed hydration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodePin {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub note: String,
}

/// Reference to an in-repo image file returned by a worker for disk-backed hydration back into
/// the main thread's tool result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagePin {
    pub path: String,
    pub note: String,
}

/// Disk-verified image pin carrying the validated MIME type, optional pixel dimensions, byte size,
/// and base64 `data:` URL hydrated verbatim from disk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedImagePin {
    pub path: String,
    pub note: String,
    pub mime_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub byte_len: usize,
    pub data_url: String,
}

/// Result of validating and hydrating a worker's `image_pins` against live in-repo image files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydratedImagePinsResult {
    pub pins: Vec<HydratedImagePin>,
    pub dropped: usize,
}

/// Computes the effective raw image byte cap from a server-advertised `max_image_bytes` value.
pub fn effective_max_image_bytes(server_max_bytes: u64) -> usize {
    if server_max_bytes == 0 {
        DEFAULT_MAX_IMAGE_BYTES
    } else {
        usize::try_from(server_max_bytes)
            .unwrap_or(MAX_CLIENT_IMAGE_BYTES)
            .min(MAX_CLIENT_IMAGE_BYTES)
    }
}

/// Validates every requested [`ImagePin`] against live in-repo image files (excluding `.git/` and
/// out-of-repo paths), sniffs PNG/JPEG/WebP/GIF headers, enforces `max_image_bytes`, and hydrates
/// base64 `data:` URLs verbatim from disk.
pub fn hydrate_image_pins(
    repo_root: &Path,
    requested: &[ImagePin],
    max_image_bytes: usize,
) -> HydratedImagePinsResult {
    hydrate_image_pins_in_workspace(repo_root, None, requested, max_image_bytes)
}

/// Hydrates requested [`ImagePin`] references against an optional worker overlay `upper_dir` first
/// (so screenshots written to gitignored paths such as `tests/shots/*.png` inside the transaction
/// expand cleanly to the main thread without committing them to git), falling back to `repo_root`.
pub fn hydrate_image_pins_in_workspace(
    repo_root: &Path,
    upper_dir: Option<&Path>,
    requested: &[ImagePin],
    max_image_bytes: usize,
) -> HydratedImagePinsResult {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let canonical_upper =
        upper_dir.map(|dir| fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
    let mut out = HydratedImagePinsResult::default();
    let mut seen_paths = std::collections::HashSet::new();

    for pin in requested {
        let raw_path = pin.path.trim();
        if raw_path.is_empty() {
            out.dropped += 1;
            continue;
        }
        let target = Path::new(raw_path);
        if has_git_component(&canonical_root, target).unwrap_or(true)
            || !is_within_repo(&canonical_root, target).unwrap_or(false)
        {
            out.dropped += 1;
            continue;
        }
        let Ok((_, resolved)) = resolve_target_path(&canonical_root, target) else {
            out.dropped += 1;
            continue;
        };
        let display = format_display_path(&canonical_root, &resolved);
        if !seen_paths.insert(display.clone()) {
            continue;
        }
        let load_path = if let (Some(upper), Ok(rel)) =
            (canonical_upper.as_deref(), resolved.strip_prefix(&canonical_root))
        {
            match resolve_target_path(upper, rel) {
                Ok((_, upper_resolved))
                    if upper_resolved.starts_with(upper) && upper_resolved.is_file() =>
                {
                    upper_resolved
                }
                _ => resolved,
            }
        } else {
            resolved
        };
        match load_hydrated_image(&display, &load_path, pin.note.trim(), max_image_bytes) {
            Ok(hydrated) => out.pins.push(hydrated),
            Err(_) => out.dropped += 1,
        }
    }

    out
}

/// Disk-verified code pin carrying exact verbatim numbered `L<n>:` lines from `repo_root`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedPin {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub note: String,
    pub snippet: String,
}

/// Result of validating and hydrating a worker's `pins` against live UTF-8 in-repo files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydratedPinsResult {
    pub pins: Vec<HydratedPin>,
    pub dropped: usize,
}

/// Validates every requested [`CodePin`] against live UTF-8 in-repo files (excluding `.git/` and
/// out-of-repo paths) and hydrates exact numbered `L<n>:` lines from disk verbatim, with no
/// count, line, or byte budget: a pin's requested `end_line` is clamped only to the file's own
/// line count.
pub fn hydrate_pins(repo_root: &Path, requested: &[CodePin]) -> HydratedPinsResult {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let mut out = HydratedPinsResult::default();

    for pin in requested {
        let raw_path = pin.path.trim();
        if raw_path.is_empty() {
            out.dropped += 1;
            continue;
        }
        let target = Path::new(raw_path);
        if has_git_component(&canonical_root, target).unwrap_or(true)
            || !is_within_repo(&canonical_root, target).unwrap_or(false)
        {
            out.dropped += 1;
            continue;
        }
        let Ok((_, resolved)) = resolve_target_path(&canonical_root, target) else {
            out.dropped += 1;
            continue;
        };
        let Ok(bytes) = fs::read(&resolved) else {
            out.dropped += 1;
            continue;
        };
        let probe = bytes.len().min(BINARY_PROBE_BYTES);
        if bytes[..probe].contains(&0) {
            out.dropped += 1;
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            out.dropped += 1;
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            out.dropped += 1;
            continue;
        }

        let start = pin.start_line.max(1);
        if start > lines.len() {
            out.dropped += 1;
            continue;
        }
        let end = pin.end_line.max(start).min(lines.len());

        let mut snippet = String::new();
        let mut actual_end = start.saturating_sub(1);
        for (offset, line) in lines[start - 1..end].iter().enumerate() {
            let line_no = start + offset;
            snippet.push_str(&format!("L{line_no}: {line}\n"));
            actual_end = line_no;
        }

        let display = format_display_path(&canonical_root, &resolved);
        out.pins.push(HydratedPin {
            path: display,
            start_line: start,
            end_line: actual_end,
            note: pin.note.trim().to_owned(),
            snippet,
        });
    }

    out
}

/// Auto-hydrates verbatim disk pins spanning `±CONFLICT_PIN_CONTEXT_LINES` around every conflict
/// marker block reported in `conflicts`.
pub fn hydrate_conflict_pins(repo_root: &Path, conflicts: &[MergeConflict]) -> Vec<HydratedPin> {
    let mut requested = Vec::new();
    for conflict in conflicts {
        if conflict.conflict_spans.is_empty() {
            continue;
        }
        // Merge overlapping/adjacent expanded spans within the same file.
        let mut expanded: Vec<(usize, usize)> = conflict
            .conflict_spans
            .iter()
            .map(|span| {
                (
                    span.start_line.saturating_sub(CONFLICT_PIN_CONTEXT_LINES).max(1),
                    span.end_line.saturating_add(CONFLICT_PIN_CONTEXT_LINES),
                )
            })
            .collect();
        expanded.sort_by_key(|&(s, e)| (s, e));
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in expanded {
            if let Some((_, prev_e)) = merged.last_mut()
                && s <= prev_e.saturating_add(1)
            {
                *prev_e = (*prev_e).max(e);
            } else {
                merged.push((s, e));
            }
        }
        for (s, e) in merged {
            requested.push(CodePin {
                path: conflict.rel_path.clone(),
                start_line: s,
                end_line: e,
                note: format!("merge conflict: {}", conflict.reason),
            });
        }
    }
    hydrate_pins(repo_root, &requested).pins
}

#[derive(Clone, Debug)]
struct CachedFile {
    modified: Option<SystemTime>,
    len: u64,
    bytes: Vec<u8>,
}

/// Formats a byte count using binary units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_binary_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else if (bytes as f64) < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{:.2} GiB", bytes as f64 / GIB)
    }
}

/// Optional rootless Linux `overlayfs` redirection for an isolated worker workspace.
#[derive(Clone, Debug)]
pub struct OverlayMountSpec {
    pub lower_dir: PathBuf,
    pub upper_dir: PathBuf,
    pub work_dir: PathBuf,
    pub merged_dir: PathBuf,
    /// When true (`explore` forks), bind-mount `lower_dir` read-only inside the private mount
    /// namespace so shell commands cannot mutate source files while keeping `target/` writable
    /// inside an isolated per-worker overlay for test/check builds.
    pub read_only: bool,
}

/// Stateful workspace tool executor maintaining spill log paths and an in-memory file cache.
pub struct ToolExecutor {
    repo_root: PathBuf,
    session_log_dir: PathBuf,
    spill_log_paths: Vec<String>,
    file_cache: HashMap<PathBuf, CachedFile>,
    overlay: Option<OverlayMountSpec>,
    max_image_bytes: usize,
}

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    #[serde(default)]
    start_line: Option<i64>,
    #[serde(default)]
    end_line: Option<i64>,
}

#[derive(Deserialize)]
struct ViewImageArgs {
    path: String,
}

#[derive(Deserialize)]
struct EditArgs {
    path: String,
    target: String,
    replacement: String,
}

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct ShellArgs {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    timeout_seconds: Option<i64>,
}

/// Optional live streaming sinks attached to a `shell` invocation.
#[derive(Default)]
pub struct ShellStreamHooks {
    pub append_tx: Option<mpsc::Sender<AppendChunk>>,
    pub display_tx: Option<mpsc::UnboundedSender<String>>,
    pub cancel: Option<watch::Receiver<bool>>,
}

impl ToolExecutor {
    pub fn new(repo_root: PathBuf, session_log_dir: PathBuf) -> Self {
        let canonical = fs::canonicalize(&repo_root).unwrap_or(repo_root);
        Self {
            repo_root: canonical,
            session_log_dir,
            spill_log_paths: Vec::new(),
            file_cache: HashMap::new(),
            overlay: None,
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
        }
    }

    /// Creates a tool executor backed by a rootless Linux `overlayfs` mount spec so all
    /// in-repository mutations land strictly in `overlay.upper_dir` and `shell` runs inside the
    /// merged view without touching `repo_root`.
    pub fn new_overlay(
        repo_root: PathBuf,
        overlay: OverlayMountSpec,
        session_log_dir: PathBuf,
    ) -> Self {
        let canonical = fs::canonicalize(&repo_root).unwrap_or(repo_root);
        Self {
            repo_root: canonical,
            session_log_dir,
            spill_log_paths: Vec::new(),
            file_cache: HashMap::new(),
            overlay: Some(overlay),
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
        }
    }

    /// Configures the maximum raw image size accepted by `view_image`.
    pub fn with_max_image_bytes(mut self, max_image_bytes: usize) -> Self {
        self.max_image_bytes = max_image_bytes.clamp(1, MAX_CLIENT_IMAGE_BYTES);
        self
    }

    fn map_read_path(&self, resolved: &Path) -> Result<PathBuf, std::io::Error> {
        let Some(ov) = &self.overlay else {
            return Ok(resolved.to_path_buf());
        };
        let Ok(rel) = resolved.strip_prefix(&self.repo_root) else {
            return Ok(resolved.to_path_buf());
        };
        let upper = ov.upper_dir.join(rel);
        if is_overlay_whiteout_file(&upper) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "file deleted in worker workspace",
            ));
        }
        if upper.exists() {
            Ok(upper)
        } else {
            Ok(resolved.to_path_buf())
        }
    }

    fn map_write_path(&self, resolved: &Path) -> Result<PathBuf, std::io::Error> {
        let Some(ov) = &self.overlay else {
            return Ok(resolved.to_path_buf());
        };
        let Ok(rel) = resolved.strip_prefix(&self.repo_root) else {
            return Ok(resolved.to_path_buf());
        };
        let upper = ov.upper_dir.join(rel);
        if is_overlay_whiteout_file(&upper) {
            let _ = fs::remove_file(&upper);
        }
        if let Some(parent) = upper.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(upper)
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn session_log_dir(&self) -> &Path {
        &self.session_log_dir
    }

    pub fn spill_log_paths(&self) -> &[String] {
        &self.spill_log_paths
    }

    pub fn register_spill_log(&mut self, path: String) {
        if !self.spill_log_paths.contains(&path) {
            self.spill_log_paths.push(path);
        }
    }

    /// Clears cached file bytes (called after external disk rollbacks such as `/rewind`).
    pub fn clear_caches(&mut self) {
        self.file_cache.clear();
    }

    /// Dispatches only read-only worker tools (`read`, `view_image`, and `shell`) for `explore` workers.
    pub async fn execute_readonly_json(
        &mut self,
        call_id: &str,
        name: &str,
        arguments_json: &str,
        authorizer: &dyn ActionAuthorizer,
        shell_hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        match name {
            "read" | "view_image" | "shell" => {
                self.execute_json(call_id, name, arguments_json, authorizer, shell_hooks)
                    .await
            }
            other => err_outcome(
                other,
                format!("tool {other:?} is not permitted in explore workers (allowed: read, view_image, shell)"),
            ),
        }
    }

    fn refresh_file_cache(&mut self, abs_path: &Path, bytes: &[u8]) {
        if let Ok(meta) = fs::metadata(abs_path) {
            self.file_cache.insert(
                abs_path.to_path_buf(),
                CachedFile {
                    modified: meta.modified().ok(),
                    len: meta.len(),
                    bytes: bytes.to_vec(),
                },
            );
        } else {
            self.file_cache.remove(abs_path);
        }
    }

    /// Dispatches a JSON worker tool call by name (`read`, `view_image`, `edit`, `write`, `shell`).
    pub async fn execute_json(
        &mut self,
        call_id: &str,
        name: &str,
        arguments_json: &str,
        authorizer: &dyn ActionAuthorizer,
        shell_hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        let started = Instant::now();
        let mut outcome = match name {
            "read" => match serde_json::from_str::<ReadArgs>(arguments_json) {
                Ok(args) => self.read(&args.path, args.start_line, args.end_line, authorizer).await,
                Err(err) => err_outcome("read", format!("invalid read arguments: {err}")),
            },
            "view_image" => match serde_json::from_str::<ViewImageArgs>(arguments_json) {
                Ok(args) => self.view_image(&args.path, authorizer).await,
                Err(err) => err_outcome("view_image", format!("invalid view_image arguments: {err}")),
            },
            "edit" => match serde_json::from_str::<EditArgs>(arguments_json) {
                Ok(args) => {
                    self.edit(&args.path, &args.target, &args.replacement, authorizer)
                        .await
                }
                Err(err) => err_outcome("edit", format!("invalid edit arguments: {err}")),
            },
            "write" => match serde_json::from_str::<WriteArgs>(arguments_json) {
                Ok(args) => self.write(&args.path, &args.content, authorizer).await,
                Err(err) => err_outcome("write", format!("invalid write arguments: {err}")),
            },
            "shell" => match serde_json::from_str::<ShellArgs>(arguments_json) {
                Ok(args) => {
                    self.shell(
                        call_id,
                        &args.command,
                        args.cwd.as_deref(),
                        args.timeout_seconds,
                        authorizer,
                        shell_hooks,
                    )
                    .await
                }
                Err(err) => err_outcome("shell", format!("invalid shell arguments: {err}")),
            },
            other => err_outcome(other, format!("unknown worker tool {other:?}")),
        };
        outcome.elapsed_ms = started.elapsed().as_millis() as u64;
        outcome
    }

    fn is_registered_spill_log(&self, resolved: &Path) -> bool {
        self.spill_log_paths.iter().any(|logged| {
            let logged_path = Path::new(logged);
            logged_path == resolved
                || fs::canonicalize(logged_path)
                    .ok()
                    .is_some_and(|canon| canon == resolved)
        })
    }

    fn read_cached_bytes(&mut self, path: &Path) -> Result<Vec<u8>, std::io::Error> {
        let meta = fs::metadata(path)?;
        let modified = meta.modified().ok();
        let len = meta.len();
        if let Some(cached) = self.file_cache.get(path)
            && cached.len == len
            && cached.modified == modified
        {
            return Ok(cached.bytes.clone());
        }
        let bytes = fs::read(path)?;
        self.file_cache.insert(
            path.to_path_buf(),
            CachedFile {
                modified,
                len,
                bytes: bytes.clone(),
            },
        );
        Ok(bytes)
    }

    /// Reads numbered lines from a UTF-8 text file, enforcing 2,000-line and `64 KiB` caps.
    pub async fn read(
        &mut self,
        path: &str,
        start_line: Option<i64>,
        end_line: Option<i64>,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Read", "path must not be empty");
        }
        let target = Path::new(trimmed);
        let (_, resolved) = match resolve_target_path(&self.repo_root, target) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Read {trimmed}"), err.to_string()),
        };
        let within = is_within_repo(&self.repo_root, target).unwrap_or(false);
        if !within && !self.is_registered_spill_log(&resolved) {
            let action = SafetyAction::ExternalFileOp {
                op: "read".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Read {trimmed} (denied)"), reason);
            }
        }

        let start = match start_line {
            Some(v) if v < 1 => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("start_line must be >= 1, got {v}"),
                );
            }
            Some(v) => v as usize,
            None => 1,
        };
        let requested_end = match end_line {
            Some(v) if v < 1 => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("end_line must be >= 1, got {v}"),
                );
            }
            Some(v) if (v as usize) < start => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("end_line ({v}) must be >= start_line ({start})"),
                );
            }
            Some(v) => v as usize,
            None => start.saturating_add(DEFAULT_READ_MAX_LINES - 1),
        };

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let bytes = match self.read_cached_bytes(&read_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };

        let probe_len = bytes.len().min(BINARY_PROBE_BYTES);
        if bytes[..probe_len].contains(&0) {
            let size = format_binary_size(bytes.len() as u64);
            return err_outcome(
                &format!("Read {trimmed} (binary, {size})"),
                format!("binary file '{trimmed}' ({size}) cannot be read as text"),
            );
        }

        if bytes.is_empty() {
            let display = format_display_path(&self.repo_root, &resolved);
            return ToolOutcome {
                content: format!("[{trimmed}: empty file (0 B)]"),
                image_urls: Vec::new(),
                is_error: false,
                summary: format!("{trimmed} (empty)"),
                diff: None,
                spill_log_path: None,
                elapsed_ms: 0,
                inspected_paths: vec![display],
            };
        }

        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        if start > total_lines {
            return err_outcome(
                &format!("Read {trimmed}"),
                format!("start_line {start} exceeds file length ({total_lines} lines)"),
            );
        }

        let capped_end = requested_end
            .min(start.saturating_add(DEFAULT_READ_MAX_LINES - 1))
            .min(total_lines);

        let mut body = String::new();
        let mut actual_end = start - 1;
        for (idx, line) in lines[start - 1..capped_end].iter().enumerate() {
            let line_no = start + idx;
            let formatted = format!("L{line_no}: {line}\n");
            if !body.is_empty() && body.len() + formatted.len() > DEFAULT_READ_MAX_BYTES {
                break;
            }
            if body.is_empty() && formatted.len() > DEFAULT_READ_MAX_BYTES {
                let cut =
                    floor_char_boundary(&formatted, DEFAULT_READ_MAX_BYTES.saturating_sub(32));
                body.push_str(&formatted[..cut]);
                body.push_str("... [line truncated]\n");
                actual_end = line_no;
                break;
            }
            body.push_str(&formatted);
            actual_end = line_no;
        }

        let truncated = start > 1 || actual_end < total_lines;
        let line_count = actual_end.saturating_sub(start) + 1;
        let content = if truncated {
            format!("[{trimmed}: lines {start}-{actual_end} of {total_lines}]\n{body}")
        } else {
            body
        };

        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content,
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed}:{start}-{actual_end} ({line_count} lines)"),
            diff: None,
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
        }
    }

    /// Loads a local PNG, JPEG, WebP, or GIF image (overlay-aware inside `modify`/`race` workers)
    /// and returns it as a multimodal `data:` URL alongside format, dimension, and size metadata.
    pub async fn view_image(
        &mut self,
        path: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("View", "path must not be empty");
        }
        let target = Path::new(trimmed);
        if has_git_component(&self.repo_root, target).unwrap_or(true) {
            return err_outcome(
                &format!("View {trimmed} (rejected)"),
                "refusing to read image files inside .git/ internals",
            );
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("View {trimmed}"), err.to_string()),
        };
        let within = is_within_repo(&self.repo_root, target).unwrap_or(false);
        if !within {
            let action = SafetyAction::ExternalFileOp {
                op: "view_image".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("View {trimmed} (denied)"), reason);
            }
        }

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => return err_outcome(&format!("View {trimmed}"), err.to_string()),
        };
        let display = format_display_path(&self.repo_root, &resolved);
        match load_hydrated_image(&display, &read_path, "", self.max_image_bytes) {
            Ok(img) => {
                let dims = match (img.width, img.height) {
                    (Some(w), Some(h)) => format!("{w}x{h}, "),
                    _ => String::new(),
                };
                let size = format_binary_size(img.byte_len as u64);
                ToolOutcome {
                    content: format!(
                        "[image {display}: {}, {dims}{size}]",
                        img.mime_type
                    ),
                    image_urls: vec![img.data_url],
                    is_error: false,
                    summary: format!("{trimmed} ({dims}{size})"),
                    diff: None,
                    spill_log_path: None,
                    elapsed_ms: 0,
                    inspected_paths: vec![display],
                }
            }
            Err(err) => err_outcome(&format!("View {trimmed}"), err),
        }
    }

    /// Replaces one exact occurrence of `target` with `replacement`, writes atomically, and
    /// returns a compact unified diff and updated line span.
    pub async fn edit(
        &mut self,
        path: &str,
        target: &str,
        replacement: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Edit", "path must not be empty");
        }
        if target.is_empty() {
            return err_outcome(&format!("Edit {trimmed}"), "target text must not be empty");
        }
        let target_path = Path::new(trimmed);
        if has_git_component(&self.repo_root, target_path).unwrap_or(true) {
            return err_outcome(
                &format!("Edit {trimmed} (rejected)"),
                "refusing to edit files inside .git/ internals",
            );
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target_path) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Edit {trimmed}"), err.to_string()),
        };
        if !is_within_repo(&self.repo_root, target_path).unwrap_or(false) {
            let action = SafetyAction::ExternalFileOp {
                op: "edit".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Edit {trimmed} (denied)"), reason);
            }
        }

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let bytes = match self.read_cached_bytes(&read_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let content = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("file '{trimmed}' is not valid UTF-8"),
                );
            }
        };

        let matches: Vec<usize> = content.match_indices(target).map(|(idx, _)| idx).collect();
        if matches.is_empty() {
            let hints = nearest_candidate_lines(&content, target, 3);
            let mut msg = format!("target not found in {trimmed}.");
            if !hints.is_empty() {
                msg.push_str("\nNearest candidate lines:\n");
                for (line_no, line) in hints {
                    msg.push_str(&format!("  L{line_no}: {line}\n"));
                }
            }
            return err_outcome(&format!("Edit {trimmed} (0 matches)"), msg);
        }
        if matches.len() >= 2 {
            let line_nums: Vec<String> = matches
                .iter()
                .map(|&idx| (1 + content[..idx].bytes().filter(|&b| b == b'\n').count()).to_string())
                .collect();
            return err_outcome(
                &format!("Edit {trimmed} ({} matches)", matches.len()),
                format!(
                    "target matched {} times in {trimmed} at lines {}; include more surrounding context",
                    matches.len(),
                    line_nums.join(", ")
                ),
            );
        }

        let offset = matches[0];
        let mut updated = String::with_capacity(content.len() - target.len() + replacement.len());
        updated.push_str(&content[..offset]);
        updated.push_str(replacement);
        updated.push_str(&content[offset + target.len()..]);

        let write_path = match self.map_write_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to prepare write path for {trimmed}: {err}"),
                );
            }
        };
        if let Err(err) = atomic_write_file(&write_path, updated.as_bytes()) {
            return err_outcome(
                &format!("Edit {trimmed}"),
                format!("failed to write {trimmed}: {err}"),
            );
        }

        let (diff, added, removed, new_start, new_end) =
            build_unified_diff(trimmed, &content, &updated);
        self.refresh_file_cache(&write_path, updated.as_bytes());

        let header = format!(
            "[{trimmed}: updated lines {new_start}-{new_end} (+{added} -{removed})]\n{diff}"
        );
        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content: header,
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed} (+{added} -{removed})"),
            diff: Some(diff),
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
        }
    }

    /// Creates or overwrites a UTF-8 file atomically, creating missing parent directories.
    pub async fn write(
        &mut self,
        path: &str,
        content: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Write", "path must not be empty");
        }
        let target_path = Path::new(trimmed);
        if has_git_component(&self.repo_root, target_path).unwrap_or(true) {
            return err_outcome(
                &format!("Write {trimmed} (rejected)"),
                "refusing to write files inside .git/ internals",
            );
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target_path) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Write {trimmed}"), err.to_string()),
        };
        if !is_within_repo(&self.repo_root, target_path).unwrap_or(false) {
            let action = SafetyAction::ExternalFileOp {
                op: "write".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Write {trimmed} (denied)"), reason);
            }
        }

        let write_path = match self.map_write_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Write {trimmed}"),
                    format!("failed to prepare write path for {trimmed}: {err}"),
                );
            }
        };
        if let Some(parent) = write_path.parent()
            && let Err(err) = fs::create_dir_all(parent)
        {
            return err_outcome(
                &format!("Write {trimmed}"),
                format!("failed to create parent directory {}: {err}", parent.display()),
            );
        }
        if let Err(err) = atomic_write_file(&write_path, content.as_bytes()) {
            return err_outcome(
                &format!("Write {trimmed}"),
                format!("failed to write {trimmed}: {err}"),
            );
        }

        let lines = content.lines().count();
        self.refresh_file_cache(&write_path, content.as_bytes());
        let size = format_binary_size(content.len() as u64);
        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content: format!("wrote {trimmed} ({lines} lines, {size})"),
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed} ({lines} lines, {size})"),
            diff: None,
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
        }
    }

    /// Runs a shell command in a PTY (`bash -c` when available, `/bin/sh -c` fallback on Unix)
    /// with ANSI stripping, live `Append` head streaming (`24 KiB` head), and automatic session
    /// spill log + `8 KiB` tail on large output.
    pub async fn shell(
        &mut self,
        call_id: &str,
        command: &str,
        cwd: Option<&str>,
        timeout_seconds: Option<i64>,
        authorizer: &dyn ActionAuthorizer,
        hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        let cmd_trimmed = command.trim();
        if cmd_trimmed.is_empty() {
            return err_outcome("Run", "command must not be empty");
        }
        let cwd_display = cwd.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(".");
        let (_, resolved_cwd) = match resolve_target_path(&self.repo_root, Path::new(cwd_display)) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Run {cmd_trimmed}"), err.to_string()),
        };
        let cwd_exists = self
            .map_read_path(&resolved_cwd)
            .is_ok_and(|mapped| mapped.is_dir());
        if !cwd_exists {
            return err_outcome(
                &format!("Run {cmd_trimmed}"),
                format!("working directory does not exist: {cwd_display}"),
            );
        }

        let action = SafetyAction::ShellCommand {
            command: cmd_trimmed.to_owned(),
            cwd: cwd_display.to_owned(),
            repo_root: self.repo_root.to_string_lossy().into_owned(),
        };
        if let Err(reason) = authorizer.authorize(action).await {
            return err_outcome(&format!("Run {cmd_trimmed} (denied)"), reason);
        }

        let timeout_secs = match timeout_seconds {
            Some(v) => (v.clamp(1, MAX_SHELL_TIMEOUT_SECS as i64)) as u64,
            None => DEFAULT_SHELL_TIMEOUT_SECS,
        };

        let log_dir = self.session_log_dir.clone();
        let safe_call_id = sanitize_filename(call_id);
        let command_owned = cmd_trimmed.to_owned();
        let cwd_owned = resolved_cwd;
        let overlay_spec = self.overlay.clone();
        let repo_root_owned = self.repo_root.clone();

        let run_result = tokio::task::spawn_blocking(move || {
            run_pty_command(
                &safe_call_id,
                &command_owned,
                &cwd_owned,
                &repo_root_owned,
                overlay_spec.as_ref(),
                Duration::from_secs(timeout_secs),
                &log_dir,
                hooks,
            )
        })
        .await;

        match run_result {
            Ok(Ok(result)) => {
                if let Some(spill) = &result.spill_log_path {
                    self.register_spill_log(spill.clone());
                }
                let status_label = if result.timed_out {
                    format!("timed out after {timeout_secs}s")
                } else if result.cancelled {
                    "cancelled".to_owned()
                } else {
                    format!("exit {}", result.exit_code)
                };
                ToolOutcome {
                    content: result.content,
                    image_urls: Vec::new(),
                    is_error: result.exit_code != 0 || result.timed_out || result.cancelled,
                    summary: format!("{} ({status_label})", clamp_chars(cmd_trimmed, 60)),
                    diff: None,
                    spill_log_path: result.spill_log_path,
                    elapsed_ms: 0,
                    inspected_paths: Vec::new(),
                }
            }
            Ok(Err(err)) => err_outcome(&format!("Run {}", clamp_chars(cmd_trimmed, 60)), err),
            Err(join_err) => err_outcome(
                &format!("Run {}", clamp_chars(cmd_trimmed, 60)),
                format!("shell task failed: {join_err}"),
            ),
        }
    }
}

struct PtyRunOutput {
    content: String,
    exit_code: i32,
    timed_out: bool,
    cancelled: bool,
    spill_log_path: Option<String>,
}

fn is_overlay_whiteout_file(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        fs::symlink_metadata(path).is_ok_and(|meta| {
            const S_IFMT: u32 = 0o170000;
            const S_IFCHR: u32 = 0o020000;
            (meta.mode() & S_IFMT) == S_IFCHR && meta.rdev() == 0
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// Resolves the preferred Unix interactive shell executable (`bash` when present, falling back to
/// `/bin/sh`).
#[cfg(unix)]
fn preferred_unix_shell() -> &'static str {
    if Path::new("/bin/bash").is_file() {
        "/bin/bash"
    } else if Path::new("/usr/bin/bash").is_file() {
        "/usr/bin/bash"
    } else {
        "/bin/sh"
    }
}

fn kill_pty_process_group(child: &mut dyn portable_pty::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.process_id() {
        // PTY children start their own session (`pgid == pid`), so signalling `-pid` tears down
        // wrapper shells and subprocesses together instead of leaving an orphan holding a mount.
        let _ = std::process::Command::new("/bin/kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    let _ = child.kill();
}

#[allow(clippy::too_many_arguments)]
fn run_pty_command(
    safe_call_id: &str,
    command: &str,
    cwd: &Path,
    repo_root: &Path,
    overlay: Option<&OverlayMountSpec>,
    timeout: Duration,
    session_log_dir: &Path,
    hooks: ShellStreamHooks,
) -> Result<PtyRunOutput, String> {
    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize {
            rows: 24,
            cols: 120,
            pixel_width: 0,
            pixel_height: 0,
        })
        .map_err(|err| format!("failed to allocate PTY: {err}"))?;

    let mut cmd = if let Some(ov) = overlay {
        // Mount the overlay at `merged_dir`, then bind-mount it directly over `lower_dir`
        // (`repo_root`) inside the private mount namespace so even absolute paths to `repo_root`
        // cannot read or mutate the live repository.
        let target_cwd = match cwd.strip_prefix(repo_root) {
            Ok(rel) if !rel.as_os_str().is_empty() => ov.lower_dir.join(rel),
            Ok(_) => ov.lower_dir.clone(),
            Err(_) => cwd.to_path_buf(),
        };
        #[cfg(unix)]
        let shell_bin = preferred_unix_shell();
        #[cfg(not(unix))]
        let shell_bin = "/bin/sh";

        // Retry transient `EBUSY` (exit 32) from asynchronous kernel `ovl_put_super` teardown on
        // back-to-back overlay mounts, and synchronously `umount` before leaving the namespace so
        // `upperdir`/`workdir` locks are released before the next tool call starts.
        let ov_mount_fn = "ov_mount() { \
_i=0; while :; do \
_err=$(mount -t overlay overlay -o \"$1\" \"$2\" 2>&1) && return 0; \
_rc=$?; _i=$((_i + 1)); \
if [ \"$_rc\" -ne 32 ] || [ \"$_i\" -ge 40 ]; then printf '%s\\n' \"$_err\" >&2; return \"$_rc\"; fi; \
sleep 0.05; \
done; }; ";

        let mut c = CommandBuilder::new("unshare");
        c.arg("--user");
        c.arg("--map-root-user");
        c.arg("--mount");
        c.arg("/bin/sh");
        c.arg("-c");
        if ov.read_only {
            c.arg(format!(
                "{ov_mount_fn}\
mount --bind \"$1\" \"$1\" && mount -o remount,ro,bind \"$1\" || exit $?; \
_ov_t=0; \
if [ -d \"$1/target\" ]; then \
  ov_mount \"userxattr,lowerdir=$1/target,upperdir=$2/target,workdir=$3/target\" \"$4/target\" || exit $?; \
  mount --bind \"$4/target\" \"$1/target\" || {{ umount \"$4/target\" 2>/dev/null; exit 1; }}; \
  _ov_t=1; \
else \
  export CARGO_TARGET_DIR=\"${{CARGO_TARGET_DIR:-$2/cargo-target}}\"; \
fi; \
export PYTHONDONTWRITEBYTECODE=1; \
(cd \"$5\" && {shell_bin} -c \"$6\"); \
_rc=$?; \
if [ \"$_ov_t\" -eq 1 ]; then \
  umount \"$1/target\" 2>/dev/null || umount -l \"$1/target\" 2>/dev/null || true; \
  umount \"$4/target\" 2>/dev/null || umount -l \"$4/target\" 2>/dev/null || true; \
fi; \
exit \"$_rc\""
            ));
        } else {
            c.arg(format!(
                "{ov_mount_fn}\
ov_mount \"userxattr,lowerdir=$1,upperdir=$2,workdir=$3\" \"$4\" || exit $?; \
mount --bind \"$4\" \"$1\" || {{ umount \"$4\" 2>/dev/null; exit 1; }}; \
(cd \"$5\" && {shell_bin} -c \"$6\"); \
_rc=$?; \
umount \"$1\" 2>/dev/null || umount -l \"$1\" 2>/dev/null || true; \
umount \"$4\" 2>/dev/null || umount -l \"$4\" 2>/dev/null || true; \
exit \"$_rc\""
            ));
        }
        c.arg("--");
        c.arg(ov.lower_dir.to_string_lossy().as_ref());
        c.arg(ov.upper_dir.to_string_lossy().as_ref());
        c.arg(ov.work_dir.to_string_lossy().as_ref());
        c.arg(ov.merged_dir.to_string_lossy().as_ref());
        c.arg(target_cwd.to_string_lossy().as_ref());
        c.arg(command);
        c.cwd("/");
        c
    } else {
        #[cfg(unix)]
        {
            let mut c = CommandBuilder::new(preferred_unix_shell());
            c.arg("-c");
            c.arg(command);
            c.cwd(cwd);
            c
        }
        #[cfg(windows)]
        {
            let mut c = CommandBuilder::new("powershell");
            c.arg("-NoProfile");
            c.arg("-Command");
            c.arg(command);
            c.cwd(cwd);
            c
        }
    };
    cmd.env("TERM", "xterm-256color");
    cmd.env("PAGER", "cat");

    let mut child = pair
        .slave
        .spawn_command(cmd)
        .map_err(|err| format!("failed to spawn command in PTY: {err}"))?;
    drop(pair.slave);

    let mut reader = pair
        .master
        .try_clone_reader()
        .map_err(|err| format!("failed to clone PTY reader: {err}"))?;

    let (chunk_tx, chunk_rx) = std_mpsc::channel::<Vec<u8>>();
    let reader_handle = std::thread::Builder::new()
        .name("flare-code-pty-reader".into())
        .spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if chunk_tx.send(buf[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) if err.raw_os_error() == Some(5) => break,
                    Err(_) => break,
                }
            }
        })
        .map_err(|err| format!("failed to start PTY reader thread: {err}"))?;

    let deadline = Instant::now() + timeout;
    let mut exit_code: Option<i32> = None;
    let mut timed_out = false;
    let mut cancelled = false;
    let mut child_exit_at: Option<Instant> = None;

    let mut raw_all_before_spill: Vec<u8> = Vec::new();
    let mut spill_file: Option<(PathBuf, File)> = None;
    let mut head_emitted = String::new();
    let mut pending_flush = String::new();
    let mut last_flush = Instant::now();
    let mut spilled = false;
    let mut total_sanitized_bytes: usize = 0;
    let mut tail_ring = String::new();

    let flush_pending = |pending: &mut String,
                         append_tx: &Option<mpsc::Sender<AppendChunk>>,
                         last: &mut Instant| {
        if pending.is_empty() {
            return;
        }
        let chunk = std::mem::take(pending);
        if let Some(tx) = append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: chunk,
                flush_prefill: true,
            });
        }
        *last = Instant::now();
    };

    loop {
        if hooks.cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            cancelled = true;
            kill_pty_process_group(&mut *child);
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            kill_pty_process_group(&mut *child);
            break;
        }

        if exit_code.is_none()
            && let Ok(Some(status)) = child.try_wait()
        {
            exit_code = Some(status.exit_code() as i32);
            child_exit_at = Some(Instant::now());
        }

        match chunk_rx.recv_timeout(Duration::from_millis(25)) {
            Ok(raw_bytes) => {
                let raw_lossy = String::from_utf8_lossy(&raw_bytes);
                let clean = strip_ansi(&raw_lossy);
                if !clean.is_empty()
                    && let Some(tx) = &hooks.display_tx
                {
                    let _ = tx.send(clean.clone());
                }

                if spilled {
                    if let Some((_, file)) = spill_file.as_mut() {
                        let _ = file.write_all(&raw_bytes);
                    }
                } else {
                    raw_all_before_spill.extend_from_slice(&raw_bytes);
                }

                total_sanitized_bytes = total_sanitized_bytes.saturating_add(clean.len());
                append_tail_bounded(&mut tail_ring, &clean, SHELL_SPILL_TAIL_BYTES);

                if !spilled {
                    if head_emitted.len() + pending_flush.len() + clean.len()
                        <= SHELL_LIVE_HEAD_BUDGET
                    {
                        pending_flush.push_str(&clean);
                        if pending_flush.len() >= SHELL_FLUSH_CHUNK_BYTES
                            || last_flush.elapsed() >= SHELL_FLUSH_INTERVAL
                        {
                            head_emitted.push_str(&pending_flush);
                            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                        }
                    } else {
                        let remaining_head = SHELL_LIVE_HEAD_BUDGET
                            .saturating_sub(head_emitted.len() + pending_flush.len());
                        let cut = floor_char_boundary(&clean, remaining_head);
                        if cut > 0 {
                            pending_flush.push_str(&clean[..cut]);
                        }
                        if !pending_flush.is_empty() {
                            head_emitted.push_str(&pending_flush);
                            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                        }
                        spilled = true;
                        let spill_path = open_spill_log(session_log_dir, safe_call_id)?;
                        let mut file = File::create(&spill_path).map_err(|err| {
                            format!("failed to create spill log {}: {err}", spill_path.display())
                        })?;
                        file.write_all(&raw_all_before_spill).map_err(|err| {
                            format!("failed to write spill log {}: {err}", spill_path.display())
                        })?;
                        raw_all_before_spill.clear();
                        spill_file = Some((spill_path, file));
                    }
                }
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                if !spilled
                    && !pending_flush.is_empty()
                    && last_flush.elapsed() >= SHELL_FLUSH_INTERVAL
                {
                    head_emitted.push_str(&pending_flush);
                    flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                }
                if let Some(exited) = child_exit_at
                    && exited.elapsed() >= Duration::from_millis(120)
                {
                    break;
                }
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                if exit_code.is_none()
                    && let Ok(status) = child.wait()
                {
                    exit_code = Some(status.exit_code() as i32);
                }
                break;
            }
        }
    }

    while let Ok(raw_bytes) = chunk_rx.try_recv() {
        let clean = strip_ansi(&String::from_utf8_lossy(&raw_bytes));
        if !clean.is_empty()
            && let Some(tx) = &hooks.display_tx
        {
            let _ = tx.send(clean.clone());
        }
        total_sanitized_bytes = total_sanitized_bytes.saturating_add(clean.len());
        append_tail_bounded(&mut tail_ring, &clean, SHELL_SPILL_TAIL_BYTES);
        if spilled {
            if let Some((_, file)) = spill_file.as_mut() {
                let _ = file.write_all(&raw_bytes);
            }
        } else if head_emitted.len() + pending_flush.len() + clean.len() <= SHELL_LIVE_HEAD_BUDGET
        {
            pending_flush.push_str(&clean);
        } else {
            raw_all_before_spill.extend_from_slice(&raw_bytes);
            let remaining_head = SHELL_LIVE_HEAD_BUDGET
                .saturating_sub(head_emitted.len() + pending_flush.len());
            let cut = floor_char_boundary(&clean, remaining_head);
            if cut > 0 {
                pending_flush.push_str(&clean[..cut]);
            }
            head_emitted.push_str(&pending_flush);
            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
            spilled = true;
            let spill_path = open_spill_log(session_log_dir, safe_call_id)?;
            let mut file = File::create(&spill_path).map_err(|err| {
                format!("failed to create spill log {}: {err}", spill_path.display())
            })?;
            let _ = file.write_all(&raw_all_before_spill);
            raw_all_before_spill.clear();
            spill_file = Some((spill_path, file));
        }
    }

    if exit_code.is_none() {
        exit_code = child.try_wait().ok().flatten().map(|s| s.exit_code() as i32);
    }
    drop(pair.master);
    if !timed_out && !cancelled {
        let _ = reader_handle.join();
    }

    let final_exit = exit_code.unwrap_or(if timed_out { 124 } else { 130 });
    let status_trailer = if timed_out {
        format!(
            "\n[timed out after {}s; exit code: {final_exit}]",
            timeout.as_secs()
        )
    } else if cancelled {
        format!("\n[cancelled; exit code: {final_exit}]")
    } else {
        format!("\n[exit code: {final_exit}]")
    };

    let (content, spill_log_path) = if spilled {
        let (path, mut file) = spill_file.expect("spill file opened when spilled");
        let _ = file.flush();
        let path_str = path.to_string_lossy().into_owned();
        let omitted = total_sanitized_bytes.saturating_sub(head_emitted.len() + tail_ring.len());
        let footer = format!(
            "\n[... {omitted} bytes omitted, full log at {path_str} ...]\n{tail_ring}{status_trailer}"
        );
        if let Some(tx) = &hooks.append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: footer.clone(),
                flush_prefill: false,
            });
        }
        (format!("{head_emitted}{footer}"), Some(path_str))
    } else {
        let final_chunk = format!("{pending_flush}{status_trailer}");
        if let Some(tx) = &hooks.append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: final_chunk.clone(),
                flush_prefill: false,
            });
        }
        (format!("{head_emitted}{final_chunk}"), None)
    };

    Ok(PtyRunOutput {
        content,
        exit_code: final_exit,
        timed_out,
        cancelled,
        spill_log_path,
    })
}

fn open_spill_log(session_log_dir: &Path, safe_call_id: &str) -> Result<PathBuf, String> {
    fs::create_dir_all(session_log_dir).map_err(|err| {
        format!(
            "failed to create session log directory {}: {err}",
            session_log_dir.display()
        )
    })?;
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(session_log_dir.join(format!("{safe_call_id}-{seq}.log")))
}

fn sanitize_filename(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "call".to_owned()
    } else {
        cleaned
    }
}

fn append_tail_bounded(tail: &mut String, addition: &str, limit: usize) {
    tail.push_str(addition);
    if tail.len() > limit {
        let excess = tail.len() - limit;
        let cut = ceil_char_boundary(tail, excess);
        tail.drain(..cut);
    }
}

/// Strips ANSI CSI/OSC/ESC control sequences and normalizes CRLF line endings.
pub fn strip_ansi(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'[' => {
                    i += 1;
                    while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                }
                b']' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                b'(' | b')' | b'*' | b'+' => {
                    i = (i + 2).min(bytes.len());
                }
                _ => {
                    i += 1;
                }
            }
        } else if bytes[i] == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            } else {
                out.push(b'\n');
                i += 1;
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn format_display_path(repo_root: &Path, abs: &Path) -> String {
    if let Ok(rel) = abs.strip_prefix(repo_root) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() { ".".to_owned() } else { s }
    } else {
        abs.to_string_lossy().replace('\\', "/")
    }
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".flare-code-tmp-{}-{seq}", std::process::id()));
    let existing_perms = fs::metadata(path).ok().map(|m| m.permissions());
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        if let Some(perms) = existing_perms {
            let _ = fs::set_permissions(&tmp_path, perms);
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn nearest_candidate_lines(content: &str, target: &str, limit: usize) -> Vec<(usize, String)> {
    let probe = target
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_else(|| target.trim());
    if probe.is_empty() {
        return Vec::new();
    }
    let probe_lower = probe.to_ascii_lowercase();
    let probe_tokens: Vec<&str> = probe_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .collect();

    let mut scored: Vec<(usize, usize, String)> = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let mut score = 0usize;
        if lower == probe_lower {
            score += 100;
        } else if lower.contains(&probe_lower) || probe_lower.contains(&lower) {
            score += 50;
        }
        for tok in &probe_tokens {
            if lower.contains(tok) {
                score += tok.len().min(12);
            }
        }
        if score > 0 {
            scored.push((score, idx + 1, clamp_chars(line, 120)));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, line_no, text)| (line_no, text))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Computes a minimal line-level Myers edit script over `a` and `b`, returning `None` if edit
/// distance exceeds `max_d` so large generated rewrites fall back cleanly without excess memory.
fn myers_diff_lines(a: &[&str], b: &[&str], max_d: usize) -> Option<Vec<DiffOp>> {
    let n = a.len();
    let m = b.len();
    let limit = (n + m).min(max_d);
    let offset = limit as isize;
    let mut v = vec![0usize; 2 * limit + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();

    for d in 0..=limit {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x = if k == -d_i || (k != d_i && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x >= n && y >= m {
                // Backtrack through `trace` to reconstruct the exact edit script.
                let mut ops = Vec::new();
                let mut bx = n;
                let mut by = m;
                for step in (0..=d).rev() {
                    let prev_v = &trace[step];
                    let bk = bx as isize - by as isize;
                    let step_i = step as isize;
                    let prev_k = if step == 0 {
                        0
                    } else if bk == -step_i
                        || (bk != step_i
                            && prev_v[(bk - 1 + offset) as usize]
                                < prev_v[(bk + 1 + offset) as usize])
                    {
                        bk + 1
                    } else {
                        bk - 1
                    };
                    let prev_x = if step == 0 {
                        0
                    } else {
                        prev_v[(prev_k + offset) as usize]
                    };
                    let prev_y = (prev_x as isize - prev_k) as usize;
                    while bx > prev_x && by > prev_y {
                        bx -= 1;
                        by -= 1;
                        ops.push(DiffOp::Equal(bx, by));
                    }
                    if step > 0 {
                        if bx == prev_x {
                            by -= 1;
                            ops.push(DiffOp::Insert(by));
                        } else {
                            bx -= 1;
                            ops.push(DiffOp::Delete(bx));
                        }
                    }
                }
                ops.reverse();
                return Some(ops);
            }
            k += 2;
        }
    }
    None
}

/// Builds a real multi-hunk unified diff with 3 lines of context per hunk.
pub(crate) fn build_unified_diff(
    display_path: &str,
    old_text: &str,
    new_text: &str,
) -> (String, usize, usize, usize, usize) {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < old_lines.len() - prefix
        && suffix < new_lines.len() - prefix
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_change_end = old_lines.len() - suffix;
    let new_change_end = new_lines.len() - suffix;

    if prefix == old_change_end && prefix == new_change_end {
        return (String::new(), 0, 0, 1, 1);
    }

    let old_mid = &old_lines[prefix..old_change_end];
    let new_mid = &new_lines[prefix..new_change_end];

    let mut full_ops: Vec<DiffOp> = Vec::with_capacity(old_lines.len() + new_lines.len());
    for i in 0..prefix {
        full_ops.push(DiffOp::Equal(i, i));
    }
    if let Some(mid_ops) = myers_diff_lines(old_mid, new_mid, 4096) {
        for op in mid_ops {
            full_ops.push(match op {
                DiffOp::Equal(oi, ni) => DiffOp::Equal(prefix + oi, prefix + ni),
                DiffOp::Delete(oi) => DiffOp::Delete(prefix + oi),
                DiffOp::Insert(ni) => DiffOp::Insert(prefix + ni),
            });
        }
    } else {
        for oi in prefix..old_change_end {
            full_ops.push(DiffOp::Delete(oi));
        }
        for ni in prefix..new_change_end {
            full_ops.push(DiffOp::Insert(ni));
        }
    }
    for s in 0..suffix {
        full_ops.push(DiffOp::Equal(old_change_end + s, new_change_end + s));
    }

    let ctx = 3usize;
    let change_indices: Vec<usize> = full_ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, DiffOp::Equal(_, _))).then_some(i))
        .collect();

    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for idx in change_indices {
        let start = idx.saturating_sub(ctx);
        let end = (idx + ctx + 1).min(full_ops.len());
        if let Some(last) = hunks.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            hunks.push((start, end));
        }
    }

    let mut diff = String::new();
    diff.push_str(&format!("--- a/{display_path}\n+++ b/{display_path}\n"));
    let mut total_added = 0usize;
    let mut total_removed = 0usize;

    for (h_start, h_end) in hunks {
        let mut old_start_idx: Option<usize> = None;
        let mut new_start_idx: Option<usize> = None;
        let mut old_count = 0usize;
        let mut new_count = 0usize;

        for op in &full_ops[h_start..h_end] {
            match *op {
                DiffOp::Equal(oi, ni) => {
                    old_start_idx.get_or_insert(oi);
                    new_start_idx.get_or_insert(ni);
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(oi) => {
                    old_start_idx.get_or_insert(oi);
                    old_count += 1;
                }
                DiffOp::Insert(ni) => {
                    new_start_idx.get_or_insert(ni);
                    new_count += 1;
                }
            }
        }
        let hunk_old_start = match old_start_idx {
            Some(oi) => oi + 1,
            None => 0,
        };
        let hunk_new_start = match new_start_idx {
            Some(ni) => ni + 1,
            None => 0,
        };
        diff.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            hunk_old_start, old_count, hunk_new_start, new_count
        ));
        for op in &full_ops[h_start..h_end] {
            match *op {
                DiffOp::Equal(oi, _) => {
                    diff.push(' ');
                    diff.push_str(old_lines[oi]);
                    diff.push('\n');
                }
                DiffOp::Delete(oi) => {
                    total_removed += 1;
                    diff.push('-');
                    diff.push_str(old_lines[oi]);
                    diff.push('\n');
                }
                DiffOp::Insert(ni) => {
                    total_added += 1;
                    diff.push('+');
                    diff.push_str(new_lines[ni]);
                    diff.push('\n');
                }
            }
        }
    }

    let updated_start = (prefix + 1).min(new_lines.len().max(1));
    let updated_end = new_change_end.max(updated_start);
    (diff, total_added, total_removed, updated_start, updated_end)
}

fn err_outcome(summary: &str, message: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        content: message.into(),
        image_urls: Vec::new(),
        is_error: true,
        summary: summary.to_owned(),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: Vec::new(),
    }
}

fn load_hydrated_image(
    display_path: &str,
    disk_path: &Path,
    note: &str,
    max_image_bytes: usize,
) -> Result<HydratedImagePin, String> {
    let meta = fs::metadata(disk_path)
        .map_err(|err| format!("failed to stat image {display_path}: {err}"))?;
    if !meta.is_file() {
        return Err(format!("{display_path} is not a regular file"));
    }
    let byte_len = usize::try_from(meta.len())
        .map_err(|_| format!("image {display_path} exceeds addressable size"))?;
    if byte_len == 0 {
        return Err(format!("image {display_path} is empty (0 B)"));
    }
    if byte_len > max_image_bytes {
        return Err(format!(
            "image {display_path} exceeds size limit ({} > {})",
            format_binary_size(byte_len as u64),
            format_binary_size(max_image_bytes as u64)
        ));
    }
    let bytes =
        fs::read(disk_path).map_err(|err| format!("failed to read image {display_path}: {err}"))?;
    if bytes.len() > max_image_bytes {
        return Err(format!(
            "image {display_path} exceeds size limit ({} > {})",
            format_binary_size(bytes.len() as u64),
            format_binary_size(max_image_bytes as u64)
        ));
    }
    let Some((mime_type, dims)) = sniff_image_format(&bytes) else {
        return Err(format!(
            "unsupported image format for {display_path}; expected PNG, JPEG, WebP, or GIF"
        ));
    };
    let encoded = encode_base64(&bytes);
    let data_url = format!("data:{mime_type};base64,{encoded}");
    Ok(HydratedImagePin {
        path: display_path.to_owned(),
        note: note.to_owned(),
        mime_type: mime_type.to_owned(),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        byte_len: bytes.len(),
        data_url,
    })
}

fn sniff_image_format(bytes: &[u8]) -> Option<(&'static str, Option<(u32, u32)>)> {
    // PNG: 8-byte signature followed by IHDR chunk carrying big-endian width/height at [16..24].
    if bytes.len() >= 8 && bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let dims = if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
            let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            (w > 0 && h > 0).then_some((w, h))
        } else {
            None
        };
        return Some(("image/png", dims));
    }
    // JPEG: SOI marker 0xFF 0xD8 0xFF.
    if bytes.len() >= 3 && bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(("image/jpeg", parse_jpeg_dimensions(bytes)));
    }
    // GIF87a / GIF89a: little-endian u16 width/height at [6..10].
    if bytes.len() >= 10 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        let w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        return Some(("image/gif", (w > 0 && h > 0).then_some((w, h))));
    }
    // WebP: RIFF....WEBP.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(("image/webp", parse_webp_dimensions(bytes)));
    }
    None
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 4 <= bytes.len() {
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        // Standalone markers with no payload length.
        if matches!(marker, 0xD8 | 0xD9 | 0x01 | 0xD0..=0xD7) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        if matches!(
            marker,
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD | 0xCE | 0xCF
        ) && seg_len >= 7
        {
            let h = u32::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
            let w = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            return (w > 0 && h > 0).then_some((w, h));
        }
        i += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 30 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" => {
            let w = 1 + (u32::from(bytes[24]) | (u32::from(bytes[25]) << 8) | (u32::from(bytes[26]) << 16));
            let h = 1 + (u32::from(bytes[27]) | (u32::from(bytes[28]) << 8) | (u32::from(bytes[29]) << 16));
            Some((w, h))
        }
        b"VP8 " if bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A => {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            (w > 0 && h > 0).then_some((w, h))
        }
        b"VP8L" if bytes.len() >= 25 && bytes[20] == 0x2F => {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = 1 + (bits & 0x3FFF);
            let h = 1 + ((bits >> 14) & 0x3FFF);
            Some((w, h))
        }
        _ => None,
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in chunks.by_ref() {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index < s.len() && !s.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn clamp_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::ConflictSpan;
    use tempfile::TempDir;

    fn make_executor() -> (TempDir, TempDir, ToolExecutor) {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        (repo, logs, exec)
    }

    #[tokio::test]
    async fn read_handles_ranges_2000_line_cap_64k_byte_cap_and_binary_rejection() {
        let (repo, _logs, mut exec) = make_executor();
        let many_lines: String = (1..=2200).map(|i| format!("line-{i}\n")).collect();
        fs::write(repo.path().join("many.txt"), &many_lines).unwrap();

        let res = exec.read("many.txt", None, None, &AllowAllAuthorizer).await;
        assert!(!res.is_error);
        assert!(res.content.starts_with("[many.txt: lines 1-2000 of 2200]\n"));
        assert!(res.content.contains("L1: line-1\n"));
        assert!(res.content.contains("L2000: line-2000\n"));
        assert!(!res.content.contains("L2001: line-2001"));

        let slice = exec
            .read("many.txt", Some(10), Some(12), &AllowAllAuthorizer)
            .await;
        assert!(!slice.is_error);
        assert!(slice.content.starts_with("[many.txt: lines 10-12 of 2200]\n"));
        assert!(slice.content.contains("L10: line-10\nL11: line-11\nL12: line-12\n"));

        let wide_lines: String = (1..=200)
            .map(|i| format!("row-{i:03}-{}\n", "x".repeat(600)))
            .collect();
        fs::write(repo.path().join("wide.txt"), &wide_lines).unwrap();
        let capped = exec.read("wide.txt", None, None, &AllowAllAuthorizer).await;
        assert!(!capped.is_error);
        assert!(capped.content.len() <= DEFAULT_READ_MAX_BYTES + 128);
        assert!(capped.content.starts_with("[wide.txt: lines 1-"));

        fs::write(repo.path().join("blob.bin"), b"\x7fELF\x00\x01\x02\x03").unwrap();
        let bin = exec.read("blob.bin", None, None, &AllowAllAuthorizer).await;
        assert!(bin.is_error);
        assert!(bin.content.contains("binary file"));
    }

    #[tokio::test]
    async fn edit_and_write_enforce_uniqueness_diffs_sequential_edits_and_git_rejection() {
        let (repo, _logs, mut exec) = make_executor();
        let w = exec
            .write(
                "src/lib.rs",
                "pub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    1\n}\n",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!w.is_error);

        let multi = exec
            .edit("src/lib.rs", "    1", "    2", &AllowAllAuthorizer)
            .await;
        assert!(multi.is_error);
        assert!(multi.content.contains("2") && multi.content.contains("6"));

        let zero = exec
            .edit("src/lib.rs", "pub fn alpha() -> u64", "x", &AllowAllAuthorizer)
            .await;
        assert!(zero.is_error);
        assert!(zero.content.contains("L1:"));

        let e1 = exec
            .edit(
                "src/lib.rs",
                "pub fn alpha() -> i32 {\n    1\n}",
                "pub fn alpha() -> i32 {\n    42\n}",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!e1.is_error, "{}", e1.content);
        let diff = e1.diff.as_deref().unwrap();
        assert!(diff.contains("-    1\n") && diff.contains("+    42\n"));

        let e2 = exec
            .edit(
                "src/lib.rs",
                "\npub fn beta() -> i32 {\n    1\n}\n",
                "",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!e2.is_error, "{}", e2.content);
        assert!(e2.summary.contains("(+0 -4)"), "got {}", e2.summary);
        assert_eq!(
            fs::read_to_string(repo.path().join("src/lib.rs")).unwrap(),
            "pub fn alpha() -> i32 {\n    42\n}\n"
        );

        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "[core]\n").unwrap();
        let bad_edit = exec
            .edit(".git/config", "[core]", "[hacked]", &AllowAllAuthorizer)
            .await;
        assert!(bad_edit.is_error);
        assert!(bad_edit.content.contains(".git/"));
        let bad_write = exec
            .write(".git/hooks/post-checkout", "#!/bin/sh\n", &AllowAllAuthorizer)
            .await;
        assert!(bad_write.is_error);
        assert!(bad_write.content.contains(".git/"));
    }

    #[tokio::test]
    async fn shell_supports_bashisms_strips_ansi_enforces_timeout_and_spills_with_append() {
        let (_repo, _logs, mut exec) = make_executor();

        #[cfg(unix)]
        if preferred_unix_shell().ends_with("bash") {
            let bashism = exec
                .shell(
                    "call-bash",
                    "set -o pipefail; [[ 'flare' == fl* ]] && echo bash-ok",
                    None,
                    Some(10),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(!bashism.is_error, "{}", bashism.content);
            assert!(bashism.content.contains("bash-ok"));
        }

        let color = exec
            .shell(
                "call-ansi",
                r#"printf '\033[31mhello\033[0m world\n'"#,
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!color.is_error, "{}", color.content);
        assert!(color.content.contains("hello world"));
        assert!(!color.content.contains('\x1b'));
        assert!(color.content.contains("[exit code: 0]"));

        let timed = exec
            .shell(
                "call-timeout",
                "sleep 10",
                None,
                Some(1),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(timed.is_error);
        assert!(timed.content.contains("timed out"));

        let (append_tx, mut append_rx) = mpsc::channel(64);
        let spill = exec
            .shell(
                "call-big",
                "awk 'BEGIN { for (i = 1; i <= 1000; i++) printf(\"line-%04d %050d\\n\", i, i) }'",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    append_tx: Some(append_tx),
                    display_tx: None,
                    cancel: None,
                },
            )
            .await;
        assert!(!spill.is_error, "{}", spill.content);
        let log_path = spill
            .spill_log_path
            .as_deref()
            .expect("large output must spill to session log");
        assert!(Path::new(log_path).exists());
        assert!(exec.spill_log_paths().iter().any(|p| p == log_path));
        assert!(spill.content.contains("bytes omitted, full log at"));
        assert!(spill.content.contains("line-1000"));

        let mut streamed = String::new();
        let mut chunk_count = 0usize;
        while let Some(chunk) = append_rx.recv().await {
            streamed.push_str(&chunk.text);
            chunk_count += 1;
        }
        assert!(chunk_count >= 2, "expected multiple incremental Append chunks");
        assert_eq!(streamed, spill.content);

        let read_spill = exec
            .read(log_path, Some(1), Some(5), &DenyAllAuthorizer)
            .await;
        assert!(!read_spill.is_error, "{}", read_spill.content);
        assert!(read_spill.content.contains("L1: line-0001"));
    }

    #[test]
    fn hydrate_pins_enforces_in_repo_utf8_bounds_and_auto_pins_conflicts() {
        let repo = TempDir::new().unwrap();
        let lines: String = (1..=60).map(|i| format!("fn line_{i}() {{}}\n")).collect();
        fs::write(repo.path().join("src.rs"), &lines).unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(repo.path().join("bin.dat"), b"\x00\x01\x02").unwrap();

        let res = hydrate_pins(
            repo.path(),
            &[
                CodePin {
                    path: "src.rs".into(),
                    start_line: 2,
                    end_line: 55, // honored verbatim
                    note: "core fn".into(),
                },
                CodePin {
                    path: ".git/HEAD".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
                CodePin {
                    path: "../outside.txt".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
                CodePin {
                    path: "bin.dat".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
            ],
        );
        assert_eq!(res.pins.len(), 1);
        assert_eq!(res.dropped, 3);
        assert_eq!(res.pins[0].start_line, 2);
        assert_eq!(res.pins[0].end_line, 55);
        assert!(res.pins[0].snippet.contains("L2: fn line_2() {}\n"));
        assert!(res.pins[0].snippet.contains("L42: fn line_42() {}\n"));
        assert!(res.pins[0].snippet.ends_with("L55: fn line_55() {}\n"));
        assert!(!res.pins[0].snippet.contains("L56:"));

        let conflict_pins = hydrate_conflict_pins(
            repo.path(),
            &[MergeConflict {
                rel_path: "src.rs".into(),
                reason: "overlap".into(),
                conflict_spans: vec![ConflictSpan {
                    start_line: 20,
                    end_line: 24,
                }],
            }],
        );
        assert_eq!(conflict_pins.len(), 1);
        assert_eq!(conflict_pins[0].start_line, 15);
        assert_eq!(conflict_pins[0].end_line, 29);
        assert!(conflict_pins[0].snippet.contains("L15: fn line_15() {}\n"));
        assert!(conflict_pins[0].snippet.contains("L29: fn line_29() {}\n"));
    }

    #[test]
    fn build_unified_diff_emits_separate_hunks_for_distant_edits() {
        let old_lines: Vec<String> = (1..=200).map(|i| format!("line {i}")).collect();
        let mut new_lines = old_lines.clone();
        new_lines[4] = "line 5 MODIFIED".into();
        new_lines[194] = "line 195 MODIFIED".into();
        let old_text = format!("{}\n", old_lines.join("\n"));
        let new_text = format!("{}\n", new_lines.join("\n"));

        let (diff, added, removed, _, _) = build_unified_diff("big.rs", &old_text, &new_text);
        assert_eq!(added, 2);
        assert_eq!(removed, 2);
        let hunk_count = diff.lines().filter(|l| l.starts_with("@@ ")).count();
        assert_eq!(hunk_count, 2, "distant edits must emit 2 separate hunks:\n{diff}");
        assert!(!diff.contains("line 100"), "unchanged interior lines must not appear in diff:\n{diff}");
        assert!(diff.contains("-line 5\n+line 5 MODIFIED\n"));
        assert!(diff.contains("-line 195\n+line 195 MODIFIED\n"));
    }

    fn minimal_png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        out.extend_from_slice(&0u32.to_be_bytes()); // dummy CRC for header sniff tests
        out
    }

    #[tokio::test]
    async fn view_image_and_hydrate_image_pins_validate_format_size_git_and_external_paths() {
        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        let png = minimal_png_bytes(12, 34);
        fs::write(repo.path().join("shot.png"), &png).unwrap();
        fs::write(repo.path().join("notes.txt"), b"not an image").unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/secret.png"), &png).unwrap();
        let ext_path = outside.path().join("external.png");
        fs::write(&ext_path, &png).unwrap();

        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf())
            .with_max_image_bytes(1024);

        // In-repo PNG loads cleanly via both direct and read-only dispatch.
        let ok = exec
            .execute_readonly_json(
                "c1",
                "view_image",
                r#"{"path":"shot.png"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!ok.is_error, "in-repo PNG should load without prompt: {}", ok.content);
        assert!(ok.content.contains("image/png") && ok.content.contains("12x34"));
        assert_eq!(ok.image_urls.len(), 1);
        assert!(ok.image_urls[0].starts_with("data:image/png;base64,"));

        // Non-image, .git/, and external paths (when denied) fail closed.
        let bad_fmt = exec.view_image("notes.txt", &AllowAllAuthorizer).await;
        assert!(bad_fmt.is_error && bad_fmt.image_urls.is_empty());

        let git_err = exec.view_image(".git/secret.png", &AllowAllAuthorizer).await;
        assert!(git_err.is_error && git_err.content.contains(".git/"));

        let ext_denied = exec
            .view_image(ext_path.to_str().unwrap(), &DenyAllAuthorizer)
            .await;
        assert!(ext_denied.is_error && ext_denied.image_urls.is_empty());

        let ext_allowed = exec
            .view_image(ext_path.to_str().unwrap(), &AllowAllAuthorizer)
            .await;
        assert!(!ext_allowed.is_error && ext_allowed.image_urls.len() == 1);

        // Size limit rejects oversized images.
        let mut tiny = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf())
            .with_max_image_bytes(16);
        let too_big = tiny.view_image("shot.png", &AllowAllAuthorizer).await;
        assert!(too_big.is_error && too_big.content.contains("exceeds size limit"));

        // hydrate_image_pins keeps valid unique in-repo images and drops invalid/external/.git/non-images.
        let hydrated = hydrate_image_pins(
            repo.path(),
            &[
                ImagePin {
                    path: "shot.png".into(),
                    note: "main view".into(),
                },
                ImagePin {
                    path: "./shot.png".into(),
                    note: "duplicate".into(),
                },
                ImagePin {
                    path: "notes.txt".into(),
                    note: "not image".into(),
                },
                ImagePin {
                    path: ".git/secret.png".into(),
                    note: "git".into(),
                },
                ImagePin {
                    path: ext_path.to_string_lossy().into_owned(),
                    note: "outside".into(),
                },
            ],
            1024,
        );
        assert_eq!(hydrated.pins.len(), 1);
        assert_eq!(hydrated.dropped, 3);
        assert_eq!(hydrated.pins[0].path, "shot.png");
        assert_eq!(hydrated.pins[0].width, Some(12));
        assert_eq!(hydrated.pins[0].height, Some(34));
        assert_eq!(hydrated.pins[0].data_url, ok.image_urls[0]);

        // Overlay-only images (e.g. gitignored `tests/shots/*.png` written in a worker) hydrate
        // from `upper_dir` while falling back to `repo_root` for untouched files.
        let upper = TempDir::new().unwrap();
        fs::create_dir_all(upper.path().join("tests/shots")).unwrap();
        fs::write(upper.path().join("tests/shots/midgame.png"), &png).unwrap();
        let overlay_hydrated = hydrate_image_pins_in_workspace(
            repo.path(),
            Some(upper.path()),
            &[
                ImagePin {
                    path: "tests/shots/midgame.png".into(),
                    note: "overlay-only gitignored capture".into(),
                },
                ImagePin {
                    path: "shot.png".into(),
                    note: "existing host image".into(),
                },
            ],
            1024,
        );
        assert_eq!(overlay_hydrated.dropped, 0);
        assert_eq!(overlay_hydrated.pins.len(), 2);
        assert_eq!(overlay_hydrated.pins[0].path, "tests/shots/midgame.png");
        assert_eq!(overlay_hydrated.pins[1].path, "shot.png");

        // RFC 4648 base64 sanity vectors.
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }
}
