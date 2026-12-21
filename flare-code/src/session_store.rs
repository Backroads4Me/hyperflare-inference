/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Client-side session metadata storage and non-invasive Git working-tree snapshots.

use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::Write,
    path::{Component, Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("invalid session id {0:?}")]
    InvalidSessionId(String),
    #[error("session {0:?} not found")]
    NotFound(String),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("git tree restore error: {0}")]
    Git(String),
}

/// Public alias for [`StoreError`].
pub type SessionStoreError = StoreError;

/// Turn-boundary checkpoint persisted inside [`SessionRecord`] for atomic `/rewind`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnCheckpoint {
    pub turn_index: usize,
    pub continuation_id: String,
    pub git_tree_oid: Option<String>,
    pub summary: String,
    pub created_unix_ms: u64,
    pub transcript_len: usize,
}

/// Persisted assistant tool call inside [`StoredMessage`] for clean session rebuilds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Fallback transcript entry persisted for recovery when an ephemeral continuation expires.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<StoredToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_urls: Vec<String>,
}

/// Persistent client session record stored outside the workspace under XDG data storage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub continuation_id: String,
    pub git_tree_oid: Option<String>,
    pub model_id: String,
    /// SHA-256 fingerprint of message 0 (system prompt) and the static session tool catalog used
    /// when `continuation_id` was created. When absent or mismatched on resume/rewind, the
    /// continuation is rebuilt from `transcript_fallback` so tool schemas and system instructions
    /// stay in sync across client upgrades and capability changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_fingerprint: Option<String>,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    pub title: String,
    #[serde(default)]
    pub transcript_fallback: Vec<StoredMessage>,
    #[serde(default)]
    pub checkpoints: Vec<TurnCheckpoint>,
}

/// Returns the current UNIX timestamp in milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Generates a unique, sortable, filesystem-safe session identifier.
pub fn generate_session_id() -> String {
    let ms = now_unix_ms();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut hasher = Sha256::new();
    hasher.update(ms.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    format!(
        "s-{ms:013x}-{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    )
}

/// Computes the 16-hex-character repository hash key used to partition session and log directories.
pub fn repo_hash(repo_root: &Path) -> String {
    let canonical = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Resolves the default user data base directory (`$XDG_DATA_HOME/flare-code/sessions` or
/// `~/.local/share/flare-code/sessions`).
pub fn default_sessions_base_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("flare-code").join("sessions");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("flare-code")
            .join("sessions");
    }
    std::env::temp_dir().join("flare-code").join("sessions")
}

/// Atomic file-backed store for [`SessionRecord`]s scoped to one repository.
#[derive(Clone, Debug)]
pub struct SessionStore {
    repo_dir: PathBuf,
}

impl SessionStore {
    pub fn for_repo(repo_root: &Path) -> Self {
        Self::with_base_dir(default_sessions_base_dir(), repo_root)
    }

    pub fn with_base_dir(base_dir: PathBuf, repo_root: &Path) -> Self {
        let hash = repo_hash(repo_root);
        Self {
            repo_dir: base_dir.join(hash),
        }
    }

    pub fn repo_dir(&self) -> &Path {
        &self.repo_dir
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.repo_dir.join("logs")
    }

    fn validate_session_id(session_id: &str) -> Result<(), StoreError> {
        if session_id.is_empty()
            || session_id.len() > 128
            || !session_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(StoreError::InvalidSessionId(session_id.to_owned()));
        }
        Ok(())
    }

    fn record_path(&self, session_id: &str) -> Result<PathBuf, StoreError> {
        Self::validate_session_id(session_id)?;
        Ok(self.repo_dir.join(format!("{session_id}.json")))
    }

    /// Atomically persists `record` using a sibling temporary file and rename.
    pub fn save_session(&self, record: &SessionRecord) -> Result<PathBuf, StoreError> {
        let final_path = self.record_path(&record.session_id)?;
        fs::create_dir_all(&self.repo_dir).map_err(|source| StoreError::Io {
            path: self.repo_dir.clone(),
            source,
        })?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".tmp-{}-{}-{seq}.json",
            record.session_id,
            std::process::id()
        );
        let tmp_path = self.repo_dir.join(tmp_name);
        let payload = serde_json::to_vec_pretty(record)?;
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&payload)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::rename(&tmp_path, &final_path)?;
            Ok(())
        })();
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(StoreError::Io {
                path: final_path,
                source,
            });
        }
        Ok(final_path)
    }

    /// Loads one persisted [`SessionRecord`] by `session_id`.
    pub fn load_session(&self, session_id: &str) -> Result<SessionRecord, StoreError> {
        let path = self.record_path(session_id)?;
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound(session_id.to_owned()));
            }
            Err(source) => return Err(StoreError::Io { path, source }),
        };
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Lists persisted sessions for this repository sorted newest-first by `updated_unix_ms`.
    pub fn list_sessions(&self) -> Result<Vec<SessionRecord>, StoreError> {
        let entries = match fs::read_dir(&self.repo_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(source) => {
                return Err(StoreError::Io {
                    path: self.repo_dir.clone(),
                    source,
                });
            }
        };
        let mut sessions = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || !name.ends_with(".json") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path)
                && let Ok(record) = serde_json::from_slice::<SessionRecord>(&bytes)
            {
                sessions.push(record);
            }
        }
        sessions.sort_by(|a, b| {
            b.updated_unix_ms
                .cmp(&a.updated_unix_ms)
                .then_with(|| b.session_id.cmp(&a.session_id))
        });
        Ok(sessions)
    }
}

struct TempIndexGuard(PathBuf);

impl Drop for TempIndexGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let mut lock = self.0.as_os_str().to_os_string();
        lock.push(".lock");
        let _ = fs::remove_file(PathBuf::from(lock));
    }
}

/// Captures a Git tree OID representing the current working tree using a private temporary
/// `GIT_INDEX_FILE` so the repository's `.git/index` is never modified.
pub fn capture_git_tree_oid(repo_root: &Path) -> Option<String> {
    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .ok()?;
    if !check.status.success() || String::from_utf8_lossy(&check.stdout).trim() != "true" {
        return None;
    }

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = std::env::temp_dir().join(format!(
        "flare-code-git-index-{}-{}-{seq}",
        std::process::id(),
        now_unix_ms()
    ));
    let _guard = TempIndexGuard(tmp_index.clone());

    let add_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["add", "-A"])
        .output()
        .ok()?;
    if !add_out.status.success() {
        return None;
    }

    let tree_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .arg("write-tree")
        .output()
        .ok()?;
    if !tree_out.status.success() {
        return None;
    }

    let oid = String::from_utf8_lossy(&tree_out.stdout).trim().to_owned();
    if is_valid_git_oid(&oid) {
        Some(oid)
    } else {
        None
    }
}

fn is_valid_git_oid(oid: &str) -> bool {
    (oid.len() == 40 || oid.len() == 64) && oid.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_protected_workspace_path(rel: &str) -> bool {
    let path = Path::new(rel);
    for (idx, component) in path.components().enumerate() {
        match component {
            Component::Normal(seg) => {
                if seg.eq_ignore_ascii_case(".git") {
                    return true;
                }
                if idx == 0 && seg == "target" {
                    return true;
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return true,
            Component::CurDir => {}
        }
    }
    false
}

fn prune_empty_parent_dirs(repo_root: &Path, start_dir: Option<&Path>) {
    let mut cur = start_dir;
    while let Some(dir) = cur {
        if dir == repo_root {
            break;
        }
        let Ok(rel) = dir.strip_prefix(repo_root) else {
            break;
        };
        if is_protected_workspace_path(&rel.to_string_lossy()) {
            break;
        }
        match fs::remove_dir(dir) {
            Ok(()) => cur = dir.parent(),
            Err(_) => break,
        }
    }
}

fn collect_visible_workspace_files(repo_root: &Path) -> Vec<String> {
    let mut files = BTreeSet::new();
    let mut builder = WalkBuilder::new(repo_root);
    builder
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .require_git(false)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            if name == ".git" {
                return false;
            }
            if name == "target" && entry.file_type().is_some_and(|ft| ft.is_dir()) {
                return false;
            }
            true
        });

    for entry in builder.build().flatten() {
        if !entry
            .file_type()
            .is_some_and(|ft| ft.is_file() || ft.is_symlink())
        {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(repo_root) else {
            continue;
        };
        let mut parts = Vec::new();
        let mut valid = true;
        for component in rel.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(seg) => {
                    if let Some(s) = seg.to_str() {
                        parts.push(s);
                    } else {
                        valid = false;
                        break;
                    }
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if valid && !parts.is_empty() {
            files.insert(parts.join("/"));
        }
    }
    files.into_iter().collect()
}

/// Atomically restores workspace files under `repo_root` to match `target_oid` using a private
/// temporary `GIT_INDEX_FILE`.
///
/// Files present in `target_oid` are checked out forcibly, non-ignored workspace files created
/// after `target_oid` are removed (pruning empty parent directories), `.git/` and ignored build
/// directories such as `target/` remain untouched, and the repository's real `.git/index` is
/// never modified.
pub fn restore_git_tree_oid(repo_root: &Path, target_oid: &str) -> Result<(), SessionStoreError> {
    if !is_valid_git_oid(target_oid) {
        return Err(StoreError::Git(format!("invalid git tree OID {target_oid:?}")));
    }

    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .map_err(|err| StoreError::Git(format!("failed to execute git: {err}")))?;
    if !check.status.success() || String::from_utf8_lossy(&check.stdout).trim() != "true" {
        return Err(StoreError::Git(format!(
            "{} is not inside a git working tree",
            repo_root.display()
        )));
    }

    let kind_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["cat-file", "-t", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git cat-file failed: {err}")))?;
    if !kind_out.status.success() || String::from_utf8_lossy(&kind_out.stdout).trim() != "tree" {
        return Err(StoreError::Git(format!(
            "git object {target_oid} is not a valid tree"
        )));
    }

    let ls_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-tree", "-r", "-z", "--name-only", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git ls-tree failed: {err}")))?;
    if !ls_out.status.success() {
        return Err(StoreError::Git(format!(
            "git ls-tree failed: {}",
            String::from_utf8_lossy(&ls_out.stderr).trim()
        )));
    }

    let mut target_files = BTreeSet::new();
    for entry in ls_out.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let rel = String::from_utf8_lossy(entry).replace('\\', "/");
        if !rel.is_empty() {
            target_files.insert(rel);
        }
    }

    // Remove non-ignored workspace files that do not exist in target_oid before checkout so
    // directory/file type replacements cannot collide, while never touching .git/ or target/.
    let current_files = collect_visible_workspace_files(repo_root);
    for rel in current_files {
        if target_files.contains(&rel) || is_protected_workspace_path(&rel) {
            continue;
        }
        let abs = repo_root.join(&rel);
        match fs::remove_file(&abs) {
            Ok(()) => prune_empty_parent_dirs(repo_root, abs.parent()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(StoreError::Io { path: abs, source });
            }
        }
    }

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = std::env::temp_dir().join(format!(
        "flare-code-git-restore-{}-{}-{seq}",
        std::process::id(),
        now_unix_ms()
    ));
    let _guard = TempIndexGuard(tmp_index.clone());

    let read_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["read-tree", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git read-tree failed: {err}")))?;
    if !read_out.status.success() {
        return Err(StoreError::Git(format!(
            "git read-tree {target_oid} failed: {}",
            String::from_utf8_lossy(&read_out.stderr).trim()
        )));
    }

    if !target_files.is_empty() {
        let checkout_out = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["checkout-index", "-a", "-f"])
            .output()
            .map_err(|err| StoreError::Git(format!("git checkout-index failed: {err}")))?;
        if !checkout_out.status.success() {
            return Err(StoreError::Git(format!(
                "git checkout-index failed: {}",
                String::from_utf8_lossy(&checkout_out.stderr).trim()
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn atomic_save_load_and_list_sessions_sorted_newest_first() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = SessionStore::with_base_dir(base.path().to_path_buf(), repo.path());

        let first = SessionRecord {
            session_id: "sess-1".into(),
            continuation_id: "cont-1".into(),
            git_tree_oid: Some("a".repeat(40)),
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            created_unix_ms: 1000,
            updated_unix_ms: 1000,
            title: "First task".into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: "hello".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            }],
            checkpoints: vec![TurnCheckpoint {
                turn_index: 0,
                continuation_id: "cont-1".into(),
                git_tree_oid: Some("a".repeat(40)),
                summary: "session start".into(),
                created_unix_ms: 1000,
                transcript_len: 0,
            }],
        };
        let second = SessionRecord {
            session_id: "sess-2".into(),
            continuation_id: "cont-2".into(),
            git_tree_oid: None,
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            created_unix_ms: 2000,
            updated_unix_ms: 2500,
            title: "Second task".into(),
            transcript_fallback: Vec::new(),
            checkpoints: Vec::new(),
        };

        store.save_session(&first).unwrap();
        store.save_session(&second).unwrap();

        let loaded = store.load_session("sess-1").unwrap();
        assert_eq!(loaded, first);

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].session_id, "sess-2");
        assert_eq!(listed[1].session_id, "sess-1");

        assert!(matches!(
            store.load_session("../escape"),
            Err(StoreError::InvalidSessionId(_))
        ));
    }

    #[test]
    fn capture_git_tree_oid_preserves_real_git_index_bytes() {
        let repo = TempDir::new().unwrap();
        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test"]);
        run_git(&["config", "user.email", "test@example.com"]);
        fs::write(repo.path().join("tracked.txt"), "v1\n").unwrap();
        run_git(&["add", "tracked.txt"]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // Stage one partial edit in the real index, and also leave an untracked file on disk.
        fs::write(repo.path().join("tracked.txt"), "v2-staged\n").unwrap();
        run_git(&["add", "tracked.txt"]);
        fs::write(repo.path().join("untracked.txt"), "dirty-worktree\n").unwrap();

        let index_path = repo.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        let oid1 = capture_git_tree_oid(repo.path()).expect("capture working tree OID");
        let index_after = fs::read(&index_path).unwrap();
        assert_eq!(index_before, index_after, ".git/index must remain untouched");

        // Modifying the untracked file changes the captured working-tree OID.
        fs::write(repo.path().join("untracked.txt"), "dirty-worktree-2\n").unwrap();
        let oid2 = capture_git_tree_oid(repo.path()).expect("capture updated tree OID");
        assert_ne!(oid1, oid2);
        assert_eq!(index_before, fs::read(&index_path).unwrap());
    }

    #[test]
    fn restore_git_tree_oid_rolls_back_edits_deletes_new_files_and_preserves_index_and_target() {
        let repo = TempDir::new().unwrap();
        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test"]);
        run_git(&["config", "user.email", "test@example.com"]);
        fs::write(repo.path().join(".gitignore"), "target/\n").unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();
        run_git(&["add", ".gitignore", "src/lib.rs"]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // Leave a staged change in real .git/index and an ignored build artifact in target/.
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 2 }\n").unwrap();
        run_git(&["add", "src/lib.rs"]);
        fs::create_dir_all(repo.path().join("target/release")).unwrap();
        fs::write(repo.path().join("target/release/keep.bin"), b"artifact-v1").unwrap();

        let index_path = repo.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        // Snapshot working tree at v2.
        let oid_v2 = capture_git_tree_oid(repo.path()).expect("capture v2 tree");

        // Now edit existing file, delete nothing, create new files in nested dirs, and add target artifact.
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 999 }\n").unwrap();
        fs::create_dir_all(repo.path().join("src/created")).unwrap();
        fs::write(repo.path().join("src/created/temp.rs"), "pub fn extra() {}\n").unwrap();
        fs::write(repo.path().join("target/release/newer.bin"), b"artifact-v2").unwrap();

        restore_git_tree_oid(repo.path(), &oid_v2).expect("restore v2 tree");

        assert_eq!(
            fs::read_to_string(repo.path().join("src/lib.rs")).unwrap(),
            "pub fn v() -> i32 { 2 }\n"
        );
        assert!(!repo.path().join("src/created/temp.rs").exists());
        assert!(!repo.path().join("src/created").exists());
        assert_eq!(
            fs::read(repo.path().join("target/release/keep.bin")).unwrap(),
            b"artifact-v1"
        );
        assert_eq!(
            fs::read(repo.path().join("target/release/newer.bin")).unwrap(),
            b"artifact-v2"
        );
        assert_eq!(
            index_before,
            fs::read(&index_path).unwrap(),
            "real .git/index must remain byte-for-byte untouched across restore"
        );
        assert_eq!(capture_git_tree_oid(repo.path()).as_deref(), Some(oid_v2.as_str()));
    }
}
