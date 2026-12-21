/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Single immutable session tool catalog and grammar-only `TOOL_CHOICE_ALLOWED` subsets.
//!
//! All 8 tools (`explore`, `modify`, `race`, `read`, `edit`, `write`, `shell`, `finish`) are
//! declared once at session creation with byte-identical `parameters_json`. Per-turn
//! `TOOL_CHOICE_ALLOWED` allowlists restrict callable tools strictly in the speculative grammar
//! and output validator without modifying token 0, enabling zero-duplication KV prefix sharing
//! directly from the live trunk into every forked worker and compaction turn.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use crate::proto::{
    AnswerConstraint, CapabilitiesResponse, ToolChoice, ToolChoiceMode, ToolDefinition,
    answer_constraint,
};

/// Callable tools on the main orchestrator trunk.
pub const MAIN_ALLOWED_TOOLS: &[&str] = &["explore", "modify", "race"];
/// Callable tools inside an `explore` (read-only isolated overlay) fork on text-only cores.
pub const EXPLORE_ALLOWED_TOOLS: &[&str] = &["read", "shell", "finish"];
/// Callable tools inside an `explore` fork on vision-capable cores.
pub const EXPLORE_VISION_ALLOWED_TOOLS: &[&str] = &["read", "view_image", "shell", "finish"];
/// Callable tools inside a `modify` or `race` (read-write isolated overlay) fork on text-only cores.
pub const MODIFY_ALLOWED_TOOLS: &[&str] = &["read", "edit", "write", "shell", "finish"];
/// Callable tools inside a `modify` or `race` fork on vision-capable cores.
pub const MODIFY_VISION_ALLOWED_TOOLS: &[&str] =
    &["read", "view_image", "edit", "write", "shell", "finish"];

/// Returns the `explore` worker allowlist for the connected core's capabilities.
pub fn explore_allowed_tools(capabilities: &CapabilitiesResponse) -> &'static [&'static str] {
    if capabilities.supports_vision {
        EXPLORE_VISION_ALLOWED_TOOLS
    } else {
        EXPLORE_ALLOWED_TOOLS
    }
}

/// Returns the `modify`/`race` worker allowlist for the connected core's capabilities.
pub fn modify_allowed_tools(capabilities: &CapabilitiesResponse) -> &'static [&'static str] {
    if capabilities.supports_vision {
        MODIFY_VISION_ALLOWED_TOOLS
    } else {
        MODIFY_ALLOWED_TOOLS
    }
}

/// Builds a grammar-only `TOOL_CHOICE_ALLOWED` protobuf selector that leaves the rendered prompt
/// prefix invariant.
pub fn allowed_tool_choice(allowed_tools: &[&str], require_tool_call: bool) -> ToolChoice {
    ToolChoice {
        mode: ToolChoiceMode::ToolChoiceAllowed as i32,
        named_tool: String::new(),
        allowed_tools: allowed_tools.iter().map(|s| (*s).to_owned()).collect(),
        require_tool_call,
    }
}

fn object_schema(properties: Vec<(&str, Value)>) -> Value {
    let mut props = Map::new();
    let mut required = Vec::with_capacity(properties.len());
    for (name, schema) in properties {
        required.push(Value::String(name.to_owned()));
        props.insert(name.to_owned(), schema);
    }
    let mut root = Map::new();
    root.insert("type".into(), Value::String("object".into()));
    root.insert("properties".into(), Value::Object(props));
    root.insert("required".into(), Value::Array(required));
    root.insert("additionalProperties".into(), Value::Bool(false));
    Value::Object(root)
}

/// Hard character ceiling enforced by strict grammar on transaction labels (`explore.question`,
/// `modify.task`, `race.task`). Transactions run in your exact live context, so only a brief
/// scope label is needed.
pub const MAX_FORK_PROMPT_CHARS: usize = 600;

fn static_explore_schema() -> Value {
    object_schema(vec![(
        "question",
        json!({
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_FORK_PROMPT_CHARS,
            "description": "Brief 1-2 sentence focused question or scope (max 600 chars) — opens a fast, read-only transaction sharing your live context to gather information and return a rich summary plus targeted pins while keeping raw reads off the main thread. Liberally emit multiple focused explore calls in one turn to investigate independent files, modules, or questions concurrently."
        }),
    )])
}

fn static_modify_schema() -> Value {
    object_schema(vec![
        (
            "task",
            json!({
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_FORK_PROMPT_CHARS,
                "description": "High-level 1-2 sentence direction and goal (max 600 chars) — inherits your live context, and the transaction reads any full source files it needs and works out the exact edits on its own."
            }),
        ),
        (
            "persist_all",
            json!({
                "type": ["boolean", "null"],
                "description": "Optional (default false/null). When false or null, only eligible non-ignored source files are committed (or 3-way merged across parallel modify calls) while gitignored files, `.git/`, and build caches are discarded. Set `true` ONLY on a single `modify` call when you intentionally need the entire accepted worktree persisted as-is — for example: running git operations (`git init`, `git commit`, `git tag`, branch switches), writing gitignored config files (`.env`, `.env.local`), or producing final build/bundle artifacts in ignored directories (`dist/`, `build/`) for the user (plus symlinks, empty directories, and file modes). Combining `persist_all: true` with multiple `modify` calls in one turn is rejected with an error."
            }),
        ),
    ])
}

fn static_race_schema() -> Value {
    object_schema(vec![
        (
            "task",
            json!({
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_FORK_PROMPT_CHARS,
                "description": "Brief edit transaction label (1-2 sentences, max 600 chars) to run across N parallel speculative transactions with diverse sampling; the first successful transaction commits and aborts the rest."
            }),
        ),
        (
            "attempts",
            json!({
                "type": ["integer", "null"],
                "minimum": 1,
                "description": "Optional number of parallel attempts (any integer of at least 1; omit for the server default)."
            }),
        ),
    ])
}

fn static_read_schema() -> Value {
    object_schema(vec![
        (
            "path",
            json!({
                "type": "string",
                "minLength": 1,
                "description": "Path to a file inside the repository or a spill log path."
            }),
        ),
        (
            "start_line",
            json!({
                "type": ["integer", "null"],
                "minimum": 1,
                "description": "Optional 1-indexed inclusive first line to read."
            }),
        ),
        (
            "end_line",
            json!({
                "type": ["integer", "null"],
                "minimum": 1,
                "description": "Optional 1-indexed inclusive last line to read."
            }),
        ),
    ])
}

fn static_edit_schema() -> Value {
    object_schema(vec![
        (
            "path",
            json!({
                "type": "string",
                "minLength": 1,
                "description": "Path to the existing text file to modify."
            }),
        ),
        (
            "target",
            json!({
                "type": "string",
                "minLength": 1,
                "description": "Exact existing text span to replace (must occur exactly once in the file)."
            }),
        ),
        (
            "replacement",
            json!({
                "type": "string",
                "description": "Replacement text (use an empty string to delete target)."
            }),
        ),
    ])
}

fn static_write_schema() -> Value {
    object_schema(vec![
        (
            "path",
            json!({
                "type": "string",
                "minLength": 1,
                "description": "File path to create or overwrite. Paths under .git/ are rejected."
            }),
        ),
        (
            "content",
            json!({
                "type": "string",
                "description": "Complete UTF-8 contents to write to the file."
            }),
        ),
    ])
}

fn static_shell_schema() -> Value {
    object_schema(vec![
        (
            "command",
            json!({
                "type": "string",
                "minLength": 1,
                "description": "Shell command executed in a PTY inside the isolated overlay workspace (bash when available, /bin/sh fallback). Use rg, find, git, cargo, pytest, etc."
            }),
        ),
        (
            "cwd",
            json!({
                "type": "string",
                "minLength": 1,
                "description": "Working directory relative to the repository root (pass \".\" for repository root)."
            }),
        ),
        (
            "timeout_seconds",
            json!({
                "type": ["integer", "null"],
                "minimum": 1,
                "maximum": 600,
                "description": "Optional execution timeout in seconds (default 120, maximum 600)."
            }),
        ),
    ])
}

fn static_view_image_schema() -> Value {
    object_schema(vec![(
        "path",
        json!({
            "type": "string",
            "minLength": 1,
            "description": "Path to a local PNG, JPEG, WebP, or GIF image file to inspect visually inside the active transaction."
        }),
    )])
}

fn static_finish_schema(supports_vision: bool) -> Value {
    let mut props = vec![
        (
            "success",
            json!({
                "type": "boolean",
                "description": "True once the transaction's goal is achieved (for modify/race: edits complete and verified; for explore: question answered); false otherwise."
            }),
        ),
        (
            "summary",
            json!({
                "type": "string",
                "description": "For explore: a rich, self-contained summary (exact file paths, symbols, types, signatures, invariants, line numbers) so the main thread gets complete technical context without raw files. For modify/race: a concise summary of edits made, APIs added/updated, and verification results (or concrete failure reason)."
            }),
        ),
        (
            "pins",
            json!({
                "type": "array",
                "description": "Targeted in-repo UTF-8 line spans to hydrate verbatim from disk back into the main thread (typically empty for modify/race).",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "minLength": 1 },
                        "start_line": { "type": "integer", "minimum": 1 },
                        "end_line": { "type": "integer", "minimum": 1 },
                        "note": { "type": "string" }
                    },
                    "required": ["path", "start_line", "end_line", "note"],
                    "additionalProperties": false
                }
            }),
        ),
    ];
    if supports_vision {
        props.push((
            "image_pins",
            json!({
                "type": "array",
                "description": "Optional in-repo image file paths (PNG/JPEG/WebP/GIF) to expand visually from disk into the main thread's tool result when visual details must be seen directly on the main thread. Keep empty for routine intermediate screenshots.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "minLength": 1 },
                        "note": { "type": "string" }
                    },
                    "required": ["path", "note"],
                    "additionalProperties": false
                }
            }),
        ));
    }
    object_schema(props)
}

/// Returns true only when the connected core supports both strict tool grammars and in-graph
/// speculative grammar delivery, so enabling strict schemas never disables speculative decoding.
pub fn strict_tools_enabled(capabilities: &CapabilitiesResponse) -> bool {
    capabilities.strict_tools && capabilities.speculative_grammar_delivery
}

/// Builds the complete immutable tool catalog declared once on session creation (8 tools on
/// text-only cores; 9 tools adding `view_image` and `finish.image_pins` on vision cores).
/// Per-turn `TOOL_CHOICE_ALLOWED` allowlists select which subset is callable on each turn.
pub fn build_session_tool_definitions(capabilities: &CapabilitiesResponse) -> Vec<ToolDefinition> {
    let strict = strict_tools_enabled(capabilities);
    let vision = capabilities.supports_vision;
    let mut defs = vec![
        ToolDefinition {
            name: "explore".into(),
            description: if vision {
                "Open a fast, isolated read-only transaction (`read`, `view_image`, `shell`, `finish`; source tree mounted read-only) sharing your live KV prefix to gather information or inspect images while keeping raw reads off the main thread; returns a rich, self-contained summary plus targeted disk-hydrated pins and optional visual image pins. Liberally fan out multiple focused `explore` calls in one turn to research independent areas concurrently.".into()
            } else {
                "Open a fast, isolated read-only transaction (`read`, `shell`, `finish`; source tree mounted read-only) sharing your live KV prefix to gather information while keeping raw reads and command output off the main thread; returns a rich, self-contained summary plus targeted disk-hydrated pins. Liberally fan out multiple focused `explore` calls in one turn to research independent areas concurrently.".into()
            },
            parameters_json: serde_json::to_string(&static_explore_schema())
                .expect("serialize explore schema"),
            strict,
        },
        ToolDefinition {
            name: "modify".into(),
            description: if vision {
                "Open an isolated copy-on-write edit transaction (`read`, `view_image`, `edit`, `write`, `shell`, `finish`) with your full live context to read, visually inspect, edit, and verify changes. By default (`persist_all` false/null), commits only eligible non-ignored source files (3-way merged across parallel `modify` calls; gitignored files, `.git/`, and build caches are discarded; overlapping edits emit conflict markers). Set `persist_all: true` ONLY on a single `modify` call (combining it with multiple `modify` calls in one turn returns an error) to apply the accepted worktree as-is — e.g., for git operations (`git init`/`commit`), writing gitignored files (`.env`), or producing final build/bundle artifacts (`dist/`, `build/`) for the user. Optional `image_pins` expand final artifacts visually.".into()
            } else {
                "Open an isolated copy-on-write edit transaction (`read`, `edit`, `write`, `shell`, `finish`) with your full live context to read, edit, and verify changes. By default (`persist_all` false/null), commits only eligible non-ignored source files (3-way merged across parallel `modify` calls; gitignored files, `.git/`, and build caches are discarded; overlapping edits emit conflict markers). Set `persist_all: true` ONLY on a single `modify` call (combining it with multiple `modify` calls in one turn returns an error) to apply the accepted worktree as-is — e.g., for git operations (`git init`/`commit`), writing gitignored files (`.env`), or producing final build/bundle artifacts (`dist/`, `build/`) for the user.".into()
            },
            parameters_json: serde_json::to_string(&static_modify_schema())
                .expect("serialize modify schema"),
            strict,
        },
        ToolDefinition {
            name: "race".into(),
            description: "Run parallel speculative copy-on-write edit transactions with diverse sampling for one hard or ambiguous change; the first transaction calling `finish(success=true)` commits and aborts the rest.".into(),
            parameters_json: serde_json::to_string(&static_race_schema())
                .expect("serialize race schema"),
            strict,
        },
        ToolDefinition {
            name: "read".into(),
            description: "Read numbered lines from a UTF-8 text file inside the active transaction (capped at 2000 lines / 64 KiB per call).".into(),
            parameters_json: serde_json::to_string(&static_read_schema())
                .expect("serialize read schema"),
            strict,
        },
        ToolDefinition {
            name: "edit".into(),
            description: "Replace one exact occurrence of target text in a file inside the active edit transaction and return a unified diff.".into(),
            parameters_json: serde_json::to_string(&static_edit_schema())
                .expect("serialize edit schema"),
            strict,
        },
        ToolDefinition {
            name: "write".into(),
            description: "Create or overwrite a UTF-8 text file inside the active edit transaction, creating parent directories as needed.".into(),
            parameters_json: serde_json::to_string(&static_write_schema())
                .expect("serialize write schema"),
            strict,
        },
        ToolDefinition {
            name: "shell".into(),
            description: "Run a shell command in a PTY inside the active transaction's isolated filesystem (use rg, find, git, cargo, pytest, etc.).".into(),
            parameters_json: serde_json::to_string(&static_shell_schema())
                .expect("serialize shell schema"),
            strict,
        },
        ToolDefinition {
            name: "finish".into(),
            description: if vision {
                "Complete the active transaction and return `{success, summary, pins, image_pins}` to the main thread (committing edits on `success=true` in edit transactions, or discarding scratch state). Call `finish` alone once actions and checks are done.".into()
            } else {
                "Complete the active transaction and return `{success, summary, pins}` to the main thread (committing edits on `success=true` in edit transactions, or discarding scratch state). Call `finish` alone once actions and checks are done.".into()
            },
            parameters_json: serde_json::to_string(&static_finish_schema(vision))
                .expect("serialize finish schema"),
            strict,
        },
    ];
    if vision {
        defs.push(ToolDefinition {
            name: "view_image".into(),
            description: "Inspect a local PNG, JPEG, WebP, or GIF image visually inside the active transaction (ephemeral to the worker unless pinned via `finish.image_pins`).".into(),
            parameters_json: serde_json::to_string(&static_view_image_schema())
                .expect("serialize view_image schema"),
            strict,
        });
    }
    defs
}

/// Builds the strict JSON Schema constraining `{success, summary, pins}` returns.
pub fn build_worker_return_schema() -> String {
    serde_json::to_string(&static_finish_schema(false)).expect("serialize worker return schema")
}

/// Builds a protobuf [`AnswerConstraint`] enforcing [`build_worker_return_schema`].
pub fn build_worker_return_constraint() -> AnswerConstraint {
    AnswerConstraint {
        constraint: Some(answer_constraint::Constraint::JsonSchema(
            build_worker_return_schema(),
        )),
    }
}

/// Builds the strict JSON Schema enforcing grounded file citations during `85%` context compaction.
pub fn build_compaction_schema(touched_files: &BTreeSet<String>) -> String {
    let touched_schema = if touched_files.is_empty() {
        json!({
            "type": "array",
            "maxItems": 0,
            "items": { "type": "string" }
        })
    } else {
        let allowed: Vec<Value> = touched_files
            .iter()
            .map(|p| Value::String(p.clone()))
            .collect();
        json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "enum": allowed
                    },
                    "note": { "type": "string" }
                },
                "required": ["path", "note"],
                "additionalProperties": false
            }
        })
    };

    let schema = json!({
        "type": "object",
        "properties": {
            "goal": { "type": "string" },
            "completed_edits": {
                "type": "array",
                "items": { "type": "string" }
            },
            "open_issues": {
                "type": "array",
                "items": { "type": "string" }
            },
            "touched_files": touched_schema
        },
        "required": ["goal", "completed_edits", "open_issues", "touched_files"],
        "additionalProperties": false
    });
    serde_json::to_string(&schema).expect("serialize compaction schema")
}

/// Builds a protobuf [`AnswerConstraint`] enforcing [`build_compaction_schema`].
pub fn build_compaction_answer_constraint(touched_files: &BTreeSet<String>) -> AnswerConstraint {
    AnswerConstraint {
        constraint: Some(answer_constraint::Constraint::JsonSchema(
            build_compaction_schema(touched_files),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(strict_tools: bool, speculative_grammar_delivery: bool) -> CapabilitiesResponse {
        CapabilitiesResponse {
            model_id: "test-model".into(),
            strict_tools,
            speculative_grammar_delivery,
            ..Default::default()
        }
    }

    #[test]
    fn session_tool_catalog_is_strict_admissible_and_invariant() {
        let c = caps(true, true);
        let tools0 = build_session_tool_definitions(&c);
        let tools1 = build_session_tool_definitions(&c);

        // Strict tool grammars must stay disabled whenever the core lacks in-graph speculative
        // mask generation, preserving speculative decoding on cores such as TP deployments.
        assert!(strict_tools_enabled(&caps(true, true)));
        assert!(!strict_tools_enabled(&caps(true, false)));
        assert!(!strict_tools_enabled(&caps(false, true)));
        assert!(!strict_tools_enabled(&caps(false, false)));

        // Vision-capable cores add `view_image` and `finish.image_pins`; text-only cores omit both.
        assert!(!tools0.iter().any(|t| t.name == "view_image"));
        let finish_text: Value = serde_json::from_str(
            &tools0.iter().find(|t| t.name == "finish").unwrap().parameters_json,
        )
        .unwrap();
        assert!(finish_text["properties"].get("image_pins").is_none());

        let mut vc = caps(true, true);
        vc.supports_vision = true;
        let vtools = build_session_tool_definitions(&vc);
        assert!(vtools.iter().any(|t| t.name == "view_image"));
        let finish_vision: Value = serde_json::from_str(
            &vtools.iter().find(|t| t.name == "finish").unwrap().parameters_json,
        )
        .unwrap();
        assert!(finish_vision["properties"].get("image_pins").is_some());
        assert!(explore_allowed_tools(&vc).contains(&"view_image"));
        assert!(modify_allowed_tools(&vc).contains(&"view_image"));
        assert!(!explore_allowed_tools(&c).contains(&"view_image"));
        assert!(!modify_allowed_tools(&c).contains(&"view_image"));
        let non_spec_tools = build_session_tool_definitions(&caps(true, false));
        assert!(non_spec_tools.iter().all(|t| !t.strict));

        let names: Vec<&str> = tools0.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "explore", "modify", "race", "read", "edit", "write", "shell", "finish"
            ]
        );

        for (a, b) in tools0.iter().zip(tools1.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.parameters_json, b.parameters_json);
            assert!(a.strict);
            let parsed: Value = serde_json::from_str(&a.parameters_json).unwrap();
            assert_eq!(parsed["type"], "object");
            assert_eq!(parsed["additionalProperties"], false);
            let props = parsed["properties"].as_object().unwrap();
            let req = parsed["required"].as_array().unwrap();
            assert_eq!(props.len(), req.len());
            for (prop_name, prop_schema) in props {
                if let Some(types) = prop_schema.get("type").and_then(Value::as_array) {
                    let has_string = types.iter().any(|t| t == "string");
                    let has_non_string = types.iter().any(|t| t != "string");
                    assert!(
                        !(has_string && has_non_string),
                        "tool {} property {prop_name} mixes string and non-string types, which breaks function-tag strict tool syntax (Qwen/GLM)",
                        a.name
                    );
                }
            }
            if matches!(a.name.as_str(), "explore" | "modify" | "race") {
                let key = if a.name == "explore" { "question" } else { "task" };
                assert_eq!(props[key]["maxLength"], json!(MAX_FORK_PROMPT_CHARS));
            }
        }

        let trunk = allowed_tool_choice(MAIN_ALLOWED_TOOLS, false);
        assert_eq!(trunk.mode, ToolChoiceMode::ToolChoiceAllowed as i32);
        assert_eq!(trunk.allowed_tools, vec!["explore", "modify", "race"]);
        assert!(!trunk.require_tool_call);

        let explore = allowed_tool_choice(EXPLORE_ALLOWED_TOOLS, true);
        assert_eq!(explore.allowed_tools, vec!["read", "shell", "finish"]);
        assert!(explore.require_tool_call);

        let modify = allowed_tool_choice(MODIFY_ALLOWED_TOOLS, true);
        assert_eq!(
            modify.allowed_tools,
            vec!["read", "edit", "write", "shell", "finish"]
        );
        assert!(modify.require_tool_call);
    }

    #[test]
    fn worker_return_and_compaction_schemas_validate_cleanly() {
        let ret: Value = serde_json::from_str(&build_worker_return_schema()).unwrap();
        assert_eq!(ret["additionalProperties"], false);

        let empty: Value = serde_json::from_str(&build_compaction_schema(&BTreeSet::new())).unwrap();
        assert_eq!(empty["properties"]["touched_files"]["maxItems"], 0);

        let mut files = BTreeSet::new();
        files.insert("src/lib.rs".into());
        let grounded: Value = serde_json::from_str(&build_compaction_schema(&files)).unwrap();
        assert_eq!(
            grounded["properties"]["touched_files"]["items"]["properties"]["path"]["enum"],
            json!(["src/lib.rs"])
        );
    }
}
