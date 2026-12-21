/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Structured orchestration helpers for `explore`, `modify`, and `race` forked workers,
//! disk-hydrated `pins`, unified diff formatting, and `85%` context compaction.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::grammar::{
    build_compaction_answer_constraint, build_compaction_schema, build_worker_return_constraint,
    build_worker_return_schema,
};
use crate::{
    tools::{CodePin, HydratedImagePin, HydratedPin, ImagePin, format_binary_size},
    workspace::{MergeConflict, WorkspaceDiff},
};

/// Default parallel attempts for `race(task)` when `attempts` is omitted. This is a default,
/// not a ceiling: an explicit `attempts` argument is honored up to the loaded core's
/// `max_concurrency`.
pub const DEFAULT_RACE_ATTEMPTS: u32 = 3;
/// Default context occupancy ratio (`last_prompt_tokens / max_model_len`) triggering compaction.
pub const DEFAULT_COMPACTION_THRESHOLD: f64 = 0.85;
/// Maximum mid-stream loop-guard restarts allowed in a single user turn.
pub const MAX_LOOP_BREAKS_PER_TURN: usize = 2;
/// Minimum clean reasoning character count required to keep reasoning across a loop-guard restart
/// with `continue_final_message = "content"`.
pub const MIN_KEPT_REASONING_CHARS: usize = 64;

/// High-level semantic fork mode displayed in TUI cards and events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForkKind {
    Explore,
    Modify,
    Race,
}

impl ForkKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Explore => "Explore",
            Self::Modify => "Modify",
            Self::Race => "Race",
        }
    }
}

/// Structured JSON payload produced by every worker at completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerReturn {
    pub success: bool,
    pub summary: String,
    #[serde(default)]
    pub pins: Vec<CodePin>,
    #[serde(default)]
    pub image_pins: Vec<ImagePin>,
}

/// Complete outcome of executing one `explore(question)` call or `/btw <question>` command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreResult {
    pub question: String,
    pub success: bool,
    pub summary: String,
    pub pins: Vec<HydratedPin>,
    pub dropped_pins: usize,
    #[serde(default)]
    pub image_pins: Vec<HydratedImagePin>,
    #[serde(default)]
    pub dropped_image_pins: usize,
    pub deleted_continuations: usize,
    pub formatted: String,
}

/// Parses `{"question": "..."}` arguments for `explore`.
pub fn parse_explore_args(arguments_json: &str) -> Result<String, String> {
    #[derive(Deserialize)]
    struct ExploreArgs {
        question: String,
    }
    let parsed: ExploreArgs = serde_json::from_str(arguments_json)
        .map_err(|err| format!("invalid explore arguments: {err}"))?;
    let trimmed = parsed.question.trim();
    if trimmed.is_empty() {
        return Err("explore question must not be empty".into());
    }
    Ok(trimmed.to_owned())
}

/// Parses `{"task": "...", "persist_all": true | false | null}` arguments for `modify`.
pub fn parse_modify_args(arguments_json: &str) -> Result<(String, bool), String> {
    #[derive(Deserialize)]
    struct ModifyArgs {
        task: String,
        #[serde(default)]
        persist_all: Option<bool>,
    }
    let parsed: ModifyArgs = serde_json::from_str(arguments_json)
        .map_err(|err| format!("invalid modify arguments: {err}"))?;
    let trimmed = parsed.task.trim();
    if trimmed.is_empty() {
        return Err("modify task must not be empty".into());
    }
    Ok((trimmed.to_owned(), parsed.persist_all.unwrap_or(false)))
}

/// Parses `{"task": "...", "attempts": <integer >= 1> | null}` arguments for `race`.
pub fn parse_race_args(arguments_json: &str) -> Result<(String, Option<u32>), String> {
    #[derive(Deserialize)]
    struct RaceArgs {
        task: String,
        #[serde(default)]
        attempts: Option<i64>,
    }
    let parsed: RaceArgs = serde_json::from_str(arguments_json)
        .map_err(|err| format!("invalid race arguments: {err}"))?;
    let trimmed = parsed.task.trim();
    if trimmed.is_empty() {
        return Err("race task must not be empty".into());
    }
    let attempts = match parsed.attempts {
        None => None,
        Some(n) if n < 1 => return Err("race attempts must be at least 1".into()),
        Some(n) => Some(n as u32),
    };
    Ok((trimmed.to_owned(), attempts))
}

/// Parses a worker's final `{success, summary, pins}` JSON response.
pub fn parse_worker_return_json(raw: &str) -> Option<WorkerReturn> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let json_slice = if trimmed.starts_with("```") {
        trimmed
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim()
    } else {
        trimmed
    };
    let val: Value = serde_json::from_str(json_slice).ok()?;
    let success = val.get("success")?.as_bool()?;
    let summary = val.get("summary")?.as_str()?.trim().to_owned();
    let pins = val
        .get("pins")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let obj = item.as_object()?;
                    let path = obj.get("path")?.as_str()?.trim().to_owned();
                    let start_line = obj.get("start_line")?.as_u64()? as usize;
                    let end_line = obj.get("end_line")?.as_u64()? as usize;
                    let note = obj
                        .get("note")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_owned();
                    if path.is_empty() {
                        return None;
                    }
                    Some(CodePin {
                        path,
                        start_line,
                        end_line,
                        note,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let image_pins = val
        .get("image_pins")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let obj = item.as_object()?;
                    let path = obj.get("path")?.as_str()?.trim().to_owned();
                    let note = obj
                        .get("note")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_owned();
                    if path.is_empty() {
                        return None;
                    }
                    Some(ImagePin { path, note })
                })
                .collect()
        })
        .unwrap_or_default();
    Some(WorkerReturn {
        success,
        summary,
        pins,
        image_pins,
    })
}

/// Formats disk-verified [`HydratedImagePin`] entries as a companion index for the attached
/// multimodal image parts returned in the parent tool result.
pub fn format_image_pins_block(image_pins: &[HydratedImagePin], dropped: usize) -> String {
    if image_pins.is_empty() && dropped == 0 {
        return String::new();
    }
    let mut out = String::new();
    if !image_pins.is_empty() {
        out.push_str("\n\nImage pins (attached visually in order from disk):");
        for (idx, pin) in image_pins.iter().enumerate() {
            let dims = match (pin.width, pin.height) {
                (Some(w), Some(h)) => format!("{w}x{h}, "),
                _ => String::new(),
            };
            let size = format_binary_size(pin.byte_len as u64);
            if pin.note.is_empty() {
                out.push_str(&format!(
                    "\n[image {}] {} ({}, {dims}{size})",
                    idx + 1,
                    pin.path,
                    pin.mime_type
                ));
            } else {
                out.push_str(&format!(
                    "\n[image {}] {} ({}, {dims}{size}) — {}",
                    idx + 1,
                    pin.path,
                    pin.mime_type,
                    pin.note
                ));
            }
        }
    }
    if dropped > 0 {
        out.push_str(&format!(
            "\n[dropped {dropped} invalid/out-of-repo/oversized image pin reference(s)]"
        ));
    }
    out
}

/// Formats disk-verified [`HydratedPin`] entries into exact numbered `L<n>:` blocks.
pub fn format_pins_block(pins: &[HydratedPin], dropped: usize) -> String {
    if pins.is_empty() && dropped == 0 {
        return String::new();
    }
    let mut out = String::new();
    if !pins.is_empty() {
        out.push_str("\n\nPins (verbatim from disk):");
        for pin in pins {
            if pin.note.is_empty() {
                out.push_str(&format!("\n--- {}:{}-{} ---\n", pin.path, pin.start_line, pin.end_line));
            } else {
                out.push_str(&format!(
                    "\n--- {}:{}-{} ({}) ---\n",
                    pin.path, pin.start_line, pin.end_line, pin.note
                ));
            }
            out.push_str(&pin.snippet);
        }
    }
    if dropped > 0 {
        out.push_str(&format!(
            "\n[dropped {dropped} invalid/out-of-repo pin reference(s)]"
        ));
    }
    out
}

/// Formats one `explore` worker outcome returned to the main trunk.
pub fn format_explore_output(
    success: bool,
    summary: &str,
    pins: &[HydratedPin],
    dropped_pins: usize,
) -> String {
    format_explore_output_with_images(success, summary, pins, dropped_pins, &[], 0)
}

/// Formats one `explore` worker outcome returned to the main trunk, including companion metadata
/// for any disk-hydrated visual `image_pins`.
pub fn format_explore_output_with_images(
    success: bool,
    summary: &str,
    pins: &[HydratedPin],
    dropped_pins: usize,
    image_pins: &[HydratedImagePin],
    dropped_image_pins: usize,
) -> String {
    let mut out = format!(
        "success: {success}\nSummary: {}",
        summary.trim()
    );
    out.push_str(&format_pins_block(pins, dropped_pins));
    out.push_str(&format_image_pins_block(image_pins, dropped_image_pins));
    out
}

/// Maximum diff lines inlined verbatim into the parent trunk tool result.
pub const MAX_INLINE_DIFF_LINES: usize = 160;
/// Maximum diff bytes inlined verbatim into the parent trunk tool result (`12 KiB`).
pub const MAX_INLINE_DIFF_BYTES: usize = 12 * 1024;

/// Formats a unified diff block for the parent trunk, always listing every changed file and
/// inlining the diff up to [`MAX_INLINE_DIFF_LINES`] / [`MAX_INLINE_DIFF_BYTES`] so large
/// greenfield creations do not bloat trunk context.
pub fn format_diff_section(diff: &WorkspaceDiff) -> String {
    if diff.is_empty() {
        return "\n\nDiff: (no repository changes)".to_owned();
    }
    let file_list: Vec<String> = diff
        .files
        .iter()
        .map(|f| format!("{} (+{} -{})", f.rel_path, f.added_lines, f.removed_lines))
        .collect();
    let header = format!(
        "\n\nChanged files ({}, +{} -{}): {}",
        diff.files.len(),
        diff.total_added,
        diff.total_removed,
        file_list.join(", ")
    );
    let total_lines = diff.combined_diff.lines().count();
    if total_lines <= MAX_INLINE_DIFF_LINES && diff.combined_diff.len() <= MAX_INLINE_DIFF_BYTES {
        return format!("{header}\n```diff\n{}```", diff.combined_diff);
    }

    let mut preview = String::new();
    let mut kept_lines = 0usize;
    for line in diff.combined_diff.lines() {
        if kept_lines >= MAX_INLINE_DIFF_LINES
            || (!preview.is_empty() && preview.len() + line.len() + 1 > MAX_INLINE_DIFF_BYTES)
        {
            break;
        }
        preview.push_str(line);
        preview.push('\n');
        kept_lines += 1;
    }
    let omitted = total_lines.saturating_sub(kept_lines);
    format!(
        "{header}\n```diff\n{preview}... [truncated {omitted} remaining diff line(s); full files are on disk]\n```"
    )
}

/// Formats merge conflicts and auto-pinned conflict regions returned to the main trunk.
pub fn format_conflicts_section(
    conflicts: &[MergeConflict],
    conflict_pins: &[HydratedPin],
) -> String {
    if conflicts.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n\nConflicts (standard conflict markers written to disk):");
    for conflict in conflicts {
        let spans: Vec<String> = conflict
            .conflict_spans
            .iter()
            .map(|s| format!("L{}-L{}", s.start_line, s.end_line))
            .collect();
        if spans.is_empty() {
            out.push_str(&format!("\n- {}: {}", conflict.rel_path, conflict.reason));
        } else {
            out.push_str(&format!(
                "\n- {} ({}): {}",
                conflict.rel_path,
                spans.join(", "),
                conflict.reason
            ));
        }
    }
    if !conflict_pins.is_empty() {
        out.push_str(&format_pins_block(conflict_pins, 0));
    }
    out
}

/// One touched-file entry emitted by `85%` context anchor compaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionTouchedFile {
    pub path: String,
    pub note: String,
}

/// Structured handoff payload produced by schema-constrained context compaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionSummary {
    pub goal: String,
    pub completed_edits: Vec<String>,
    pub open_issues: Vec<String>,
    pub touched_files: Vec<CompactionTouchedFile>,
}

/// Parses a structured compaction JSON answer, filters `touched_files` against verified repo paths,
/// and formats a concise handoff prompt for the fresh anchored continuation.
pub fn format_compaction_handoff(raw: &str, touched_files: &BTreeSet<String>) -> String {
    let trimmed = raw.trim();
    let candidate = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|rest| rest.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);
    if let Ok(mut parsed) = serde_json::from_str::<CompactionSummary>(candidate) {
        parsed
            .touched_files
            .retain(|item| touched_files.contains(&item.path));
        let mut out = String::from("Compacted session context:\n");
        out.push_str(&format!("Goal: {}\n", parsed.goal.trim()));
        if !parsed.completed_edits.is_empty() {
            out.push_str("Completed edits:\n");
            for item in &parsed.completed_edits {
                out.push_str(&format!("- {}\n", item.trim()));
            }
        }
        if !parsed.open_issues.is_empty() {
            out.push_str("Open issues:\n");
            for item in &parsed.open_issues {
                out.push_str(&format!("- {}\n", item.trim()));
            }
        }
        if !parsed.touched_files.is_empty() {
            out.push_str("Touched files:\n");
            for tf in &parsed.touched_files {
                out.push_str(&format!("- {}: {}\n", tf.path, tf.note.trim()));
            }
        }
        out
    } else {
        format!("Compacted session context:\n{}", raw.trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_explore_modify_race_and_worker_return_json() {
        assert_eq!(
            parse_explore_args(r#"{"question":"Where is auth?"}"#).unwrap(),
            "Where is auth?"
        );
        assert_eq!(
            parse_modify_args(r#"{"task":"Fix parser"}"#).unwrap(),
            ("Fix parser".to_owned(), false)
        );
        assert_eq!(
            parse_modify_args(r#"{"task":"Fix parser","persist_all":null}"#).unwrap(),
            ("Fix parser".to_owned(), false)
        );
        assert_eq!(
            parse_modify_args(r#"{"task":"Fix parser","persist_all":false}"#).unwrap(),
            ("Fix parser".to_owned(), false)
        );
        assert_eq!(
            parse_modify_args(r#"{"task":"Init git repo","persist_all":true}"#).unwrap(),
            ("Init git repo".to_owned(), true)
        );
        assert_eq!(
            parse_race_args(r#"{"task":"Fix race","attempts":null}"#).unwrap(),
            ("Fix race".to_owned(), None)
        );
        assert_eq!(
            parse_race_args(r#"{"task":"Fix race","attempts":9}"#).unwrap(),
            ("Fix race".to_owned(), Some(9))
        );
        assert_eq!(
            parse_race_args(r#"{"task":"Fix race","attempts":1}"#).unwrap(),
            ("Fix race".to_owned(), Some(1))
        );
        assert!(parse_race_args(r#"{"task":"Fix race","attempts":0}"#).is_err());

        let ret = parse_worker_return_json(
            r#"{"success":true,"summary":"Found auth.","pins":[{"path":"src/auth.rs","start_line":10,"end_line":20,"note":"bearer check"}]}"#,
        )
        .unwrap();
        assert!(ret.success);
        assert_eq!(ret.summary, "Found auth.");
        assert_eq!(ret.pins.len(), 1);
        assert_eq!(ret.pins[0].path, "src/auth.rs");
    }

    #[test]
    fn compaction_handoff_filters_ungrounded_touched_files() {
        let mut allowed = BTreeSet::new();
        allowed.insert("src/lib.rs".into());
        let raw = r#"{"goal":"fix","completed_edits":["e1"],"open_issues":[],"touched_files":[{"path":"src/lib.rs","note":"ok"},{"path":"fake.rs","note":"hallucinated"}]}"#;
        let handoff = format_compaction_handoff(raw, &allowed);
        assert!(handoff.contains("src/lib.rs: ok"));
        assert!(!handoff.contains("fake.rs"));
    }

    #[test]
    fn format_diff_section_inlines_small_diffs_and_truncates_large_diffs() {
        use crate::workspace::{FileChangeKind, WorkspaceFileChange};

        let small = WorkspaceDiff {
            files: vec![WorkspaceFileChange {
                rel_path: "src/lib.rs".into(),
                kind: FileChangeKind::Modified,
                diff: "+pub fn ok() {}\n".into(),
                added_lines: 1,
                removed_lines: 0,
            }],
            combined_diff: "--- a/src/lib.rs\n+++ b/src/lib.rs\n+pub fn ok() {}\n".into(),
            total_added: 1,
            total_removed: 0,
        };
        let rendered_small = format_diff_section(&small);
        assert!(rendered_small.contains("+pub fn ok() {}"));
        assert!(!rendered_small.contains("truncated"));

        let big_diff: String = (1..=300).map(|i| format!("+line {i}\n")).collect();
        let large = WorkspaceDiff {
            files: vec![WorkspaceFileChange {
                rel_path: "src/big.rs".into(),
                kind: FileChangeKind::Created,
                diff: big_diff.clone(),
                added_lines: 300,
                removed_lines: 0,
            }],
            combined_diff: big_diff,
            total_added: 300,
            total_removed: 0,
        };
        let rendered_large = format_diff_section(&large);
        assert!(rendered_large.contains("src/big.rs (+300 -0)"));
        assert!(rendered_large.contains("truncated 140 remaining diff line(s)"));
        assert!(!rendered_large.contains("+line 250\n"));
    }
}
