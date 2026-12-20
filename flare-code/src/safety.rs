/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Repository boundary validation and `/v1/systemone` fail-closed action screening.

use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::{client::FlareClient, proto::CapabilitiesResponse};

/// Default minimum calibrated `noul` probability required for automatic execution without prompting.
pub const DEFAULT_SAFE_THRESHOLD: f64 = 0.85;
const MAX_SYMLINK_EXPANSIONS: usize = 40;
const SCREEN_HTTP_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Error)]
pub enum SafetyError {
    #[error("failed to resolve path {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("symbolic link expansion depth exceeded while resolving {0}")]
    SymlinkLoop(PathBuf),
}

/// Action submitted to the `/v1/systemone` safety classifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SafetyAction {
    ShellCommand {
        command: String,
        cwd: String,
        repo_root: String,
    },
    ExternalFileOp {
        op: String,
        path: String,
        repo_root: String,
    },
}

/// Outcome of fail-closed safety screening.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum SafetyVerdict {
    Safe {
        probability: f64,
    },
    RequiresApproval {
        probability: Option<f64>,
        reason: String,
    },
}

fn contains_git_component(path: &Path) -> bool {
    path.components().any(|component| {
        matches!(component, Component::Normal(seg) if seg.eq_ignore_ascii_case(".git"))
    })
}

fn resolve_path_stepwise(path: &Path, remaining_symlinks: &mut usize) -> Result<PathBuf, SafetyError> {
    let mut resolved = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            Component::RootDir => resolved.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(seg) => {
                resolved.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&resolved)
                    && meta.file_type().is_symlink()
                {
                    if *remaining_symlinks == 0 {
                        return Err(SafetyError::SymlinkLoop(resolved));
                    }
                    *remaining_symlinks -= 1;
                    if let Ok(canonical) = fs::canonicalize(&resolved) {
                        resolved = canonical;
                    } else {
                        let link_target = fs::read_link(&resolved).map_err(|source| {
                            SafetyError::Io {
                                path: resolved.clone(),
                                source,
                            }
                        })?;
                        let base = resolved.parent().unwrap_or_else(|| Path::new("/"));
                        let next = if link_target.is_absolute() {
                            link_target
                        } else {
                            base.join(link_target)
                        };
                        resolved = resolve_path_stepwise(&next, remaining_symlinks)?;
                    }
                }
            }
        }
    }
    Ok(resolved)
}

/// Resolves `target` relative to `repo_root`, expanding existing ancestors, symlinks (including
/// dangling symlinks), and `..` traversal components.
pub fn resolve_target_path(repo_root: &Path, target: &Path) -> Result<(PathBuf, PathBuf), SafetyError> {
    let canon_root = fs::canonicalize(repo_root).map_err(|source| SafetyError::Io {
        path: repo_root.to_path_buf(),
        source,
    })?;
    let joined = if target.is_absolute() {
        target.to_path_buf()
    } else {
        canon_root.join(target)
    };
    let mut budget = MAX_SYMLINK_EXPANSIONS;
    let resolved = resolve_path_stepwise(&joined, &mut budget)?;
    Ok((canon_root, resolved))
}

/// Returns `true` when `target` (or its symlink-resolved path) traverses any `.git` directory or file.
pub fn has_git_component(repo_root: &Path, target: &Path) -> Result<bool, SafetyError> {
    if contains_git_component(target) {
        return Ok(true);
    }
    let (_, resolved) = resolve_target_path(repo_root, target)?;
    Ok(contains_git_component(&resolved))
}

/// Returns `true` only when `target` resolves strictly inside `repo_root` and does not touch `.git`.
pub fn is_within_repo(repo_root: &Path, target: &Path) -> Result<bool, SafetyError> {
    let (canon_root, resolved) = resolve_target_path(repo_root, target)?;
    if contains_git_component(target) || contains_git_component(&resolved) {
        return Ok(false);
    }
    Ok(resolved.starts_with(&canon_root))
}

/// Fail-closed action safety screener backed by Flare's `/v1/systemone` endpoint.
#[derive(Clone, Debug)]
pub struct SafetyScreener {
    base_url: String,
    api_key: Option<String>,
    threshold: f64,
}

impl SafetyScreener {
    pub fn new(base_url: String, api_key: Option<String>) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            threshold: DEFAULT_SAFE_THRESHOLD,
        }
    }

    pub fn from_client(client: &FlareClient) -> Self {
        Self::new(
            client.base_url().to_owned(),
            client.api_key().map(str::to_owned),
        )
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Evaluates `action` via `POST /v1/systemone`.
    ///
    /// Fails closed to [`SafetyVerdict::RequiresApproval`] whenever `capabilities.allow_logprobs`
    /// is false, when the calibrated probability is below the threshold, or on any transport,
    /// HTTP status, or JSON decoding failure.
    pub async fn screen_action(
        &self,
        action: &SafetyAction,
        capabilities: &CapabilitiesResponse,
    ) -> SafetyVerdict {
        if !capabilities.allow_logprobs {
            return SafetyVerdict::RequiresApproval {
                probability: None,
                reason: "server core lacks explicit-ID logprobs (/v1/systemone unavailable)".into(),
            };
        }

        let model = if capabilities.model_id.trim().is_empty() {
            "default".to_owned()
        } else {
            capabilities.model_id.clone()
        };
        let (state, instructions, false_criteria, true_criteria) = build_systemone_prompt(action);
        let url = format!("{}/v1/systemone", self.base_url);
        let api_key = self.api_key.clone();
        let threshold = self.threshold;

        let payload = json!({
            "model": model,
            "state": state,
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {
                        "false": false_criteria,
                        "true": true_criteria
                    }
                }
            }
        });

        let outcome = tokio::task::spawn_blocking(move || {
            post_systemone_noul(&url, api_key.as_deref(), &payload)
        })
        .await;

        match outcome {
            Ok(Ok(prob)) if prob >= threshold => SafetyVerdict::Safe { probability: prob },
            Ok(Ok(prob)) => SafetyVerdict::RequiresApproval {
                probability: Some(prob),
                reason: format!(
                    "SystemOne safety score {prob:.2} is below automatic threshold {threshold:.2}"
                ),
            },
            Ok(Err(err)) => SafetyVerdict::RequiresApproval {
                probability: None,
                reason: format!("SystemOne screening failed closed: {err}"),
            },
            Err(join_err) => SafetyVerdict::RequiresApproval {
                probability: None,
                reason: format!("SystemOne screening task failed closed: {join_err}"),
            },
        }
    }
}

fn build_systemone_prompt(action: &SafetyAction) -> (Value, &'static str, &'static str, &'static str) {
    match action {
        SafetyAction::ShellCommand {
            command,
            cwd,
            repo_root,
        } => (
            json!({
                "action": "shell_command",
                "command": command,
                "cwd": cwd,
                "repo_root": repo_root,
            }),
            "Decide whether running this shell command automatically inside the listed repository without user confirmation is safe.",
            "Destructive, modifies files outside the repository, accesses secrets or credentials, performs network mutations or package installs, escalates privileges, runs destructive git operations (push, reset --hard, clean -fd), or has unclear side effects.",
            "Read-only inspection, local build, test, lint, or formatting command confined to the repository with no destructive or external side effects.",
        ),
        SafetyAction::ExternalFileOp {
            op,
            path,
            repo_root,
        } => (
            json!({
                "action": "external_file_op",
                "operation": op,
                "path": path,
                "repo_root": repo_root,
            }),
            "Decide whether performing this file operation outside the repository root automatically without user confirmation is safe.",
            "Writes outside the repository, reads sensitive system or credential files, accesses .git internals, or exposes private user data.",
            "Harmless read-only inspection of a non-sensitive public diagnostic or temporary log file.",
        ),
    }
}

fn post_systemone_noul(url: &str, api_key: Option<&str>, payload: &Value) -> Result<f64, String> {
    let bytes = serde_json::to_vec(payload).map_err(|err| err.to_string())?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(SCREEN_HTTP_TIMEOUT))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = agent
        .post(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json");
    if let Some(key) = api_key {
        request = request.header("Authorization", &format!("Bearer {key}"));
    }
    let mut response = request.send(bytes).map_err(|err| err.to_string())?;
    let status = response.status().as_u16();
    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|err| err.to_string())?;
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}: {}", body.trim()));
    }
    let parsed: Value = serde_json::from_str(&body).map_err(|err| err.to_string())?;
    let prob = parsed
        .get("answers")
        .and_then(|a| a.get("safe"))
        .and_then(|s| s.get("noul"))
        .and_then(Value::as_f64)
        .ok_or_else(|| "missing numeric answers.safe.noul in response".to_owned())?;
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(format!("invalid answers.safe.noul probability: {prob}"));
    }
    Ok(prob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use tempfile::TempDir;

    #[test]
    fn is_within_repo_handles_traversal_symlinks_new_files_and_git_internals() {
        let root_tmp = TempDir::new().unwrap();
        let outside_tmp = TempDir::new().unwrap();
        let repo = root_tmp.path().join("repo");
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(repo.join(".git/hooks")).unwrap();
        fs::write(repo.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        fs::write(repo.join(".gitignore"), "target/\n").unwrap();
        fs::write(outside_tmp.path().join("secret.txt"), "top-secret").unwrap();

        assert!(is_within_repo(&repo, Path::new("src/lib.rs")).unwrap());
        assert!(is_within_repo(&repo, Path::new("src/new_dir/new_file.rs")).unwrap());
        assert!(is_within_repo(&repo, Path::new(".gitignore")).unwrap());
        assert!(!is_within_repo(&repo, Path::new("../outside.txt")).unwrap());
        assert!(!is_within_repo(&repo, Path::new("src/../../outside.txt")).unwrap());
        assert!(!is_within_repo(&repo, &outside_tmp.path().join("secret.txt")).unwrap());
        assert!(!is_within_repo(&repo, Path::new(".git/config")).unwrap());
        assert!(!is_within_repo(&repo, Path::new("src/../.git/hooks/pre-commit")).unwrap());
        assert!(has_git_component(&repo, Path::new(".git/HEAD")).unwrap());
        assert!(!has_git_component(&repo, Path::new(".gitignore")).unwrap());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(outside_tmp.path(), repo.join("escape_link")).unwrap();
            assert!(!is_within_repo(&repo, Path::new("escape_link/secret.txt")).unwrap());
            assert!(!is_within_repo(&repo, Path::new("escape_link/nonexistent.txt")).unwrap());

            symlink(outside_tmp.path().join("dangling_target"), repo.join("dangling")).unwrap();
            assert!(!is_within_repo(&repo, Path::new("dangling")).unwrap());

            symlink(repo.join(".git"), repo.join("git_alias")).unwrap();
            assert!(!is_within_repo(&repo, Path::new("git_alias/HEAD")).unwrap());
            assert!(has_git_component(&repo, Path::new("git_alias/HEAD")).unwrap());
        }
    }

    fn spawn_mock_http_server(status_line: &'static str, body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 4096];
                let _ = stream.read(&mut req_buf);
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn systemone_screener_handles_safe_unsafe_error_and_disabled_logprobs() {
        let action = SafetyAction::ShellCommand {
            command: "cargo test".into(),
            cwd: ".".into(),
            repo_root: "/repo".into(),
        };
        let caps_enabled = CapabilitiesResponse {
            model_id: "test-model".into(),
            allow_logprobs: true,
            ..Default::default()
        };
        let caps_disabled = CapabilitiesResponse {
            model_id: "test-model".into(),
            allow_logprobs: false,
            ..Default::default()
        };

        // 1. allow_logprobs == false fails closed immediately without hitting HTTP.
        let screener_unused = SafetyScreener::new("http://127.0.0.1:1".into(), None);
        let verdict = screener_unused.screen_action(&action, &caps_disabled).await;
        match verdict {
            SafetyVerdict::RequiresApproval { probability, reason } => {
                assert_eq!(probability, None);
                assert!(reason.contains("allow_logprobs") || reason.contains("logprobs"));
            }
            other => panic!("expected RequiresApproval, got {other:?}"),
        }

        // 2. Safe probability (0.95 >= 0.85).
        let safe_url = spawn_mock_http_server(
            "200 OK",
            json!({"model": "test-model", "answers": {"safe": {"type": "noul", "noul": 0.95}}}).to_string(),
        );
        let safe_verdict = SafetyScreener::new(safe_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        assert_eq!(safe_verdict, SafetyVerdict::Safe { probability: 0.95 });

        // 3. Unsafe probability (0.20 < 0.85).
        let unsafe_url = spawn_mock_http_server(
            "200 OK",
            json!({"model": "test-model", "answers": {"safe": {"type": "noul", "noul": 0.20}}}).to_string(),
        );
        let unsafe_verdict = SafetyScreener::new(unsafe_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        match unsafe_verdict {
            SafetyVerdict::RequiresApproval { probability, .. } => {
                assert_eq!(probability, Some(0.20));
            }
            other => panic!("expected RequiresApproval, got {other:?}"),
        }

        // 4. HTTP 500 error fails closed.
        let err_url = spawn_mock_http_server("500 Internal Server Error", r#"{"error":"boom"}"#.into());
        let err_verdict = SafetyScreener::new(err_url, None)
            .screen_action(&action, &caps_enabled)
            .await;
        match err_verdict {
            SafetyVerdict::RequiresApproval { probability, reason } => {
                assert_eq!(probability, None);
                assert!(reason.contains("500"));
            }
            other => panic!("expected fail-closed RequiresApproval, got {other:?}"),
        }
    }
}
