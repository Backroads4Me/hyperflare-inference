/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure-Rust coding agent harness targeting Flare's native `ContinuationService` gRPC API,
//! pure-orchestrator `explore` / `modify` / `race` forked workers over CoW workspaces,
//! disk-hydrated verbatim code pins, `/v1/systemone` safety screening, and PTY-to-`Append`
//! background prefill streaming.

pub mod agents_md;
pub mod cli;
pub mod client;
pub mod grammar;
pub mod loop_guard;
pub mod orchestrator;
pub mod proto;
pub mod safety;
pub mod session_store;
pub mod theme;
pub mod tools;
pub mod tui;
pub mod workspace;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use futures_util::{StreamExt, stream::FuturesUnordered};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, watch};

pub use crate::{
    orchestrator::{ExploreResult, ForkKind, WorkerReturn},
    session_store::TurnCheckpoint,
    tools::{CodePin, HydratedImagePin, HydratedPin, ImagePin},
    workspace::{
        BackendKind, BranchWorkspace, ConflictSpan, FileChangeKind, MergeConflict, MergeOutcome,
        WorkspaceBackend, WorkspaceDiff, WorkspaceError, WorkspaceFileChange,
        default_workspace_backend, merge_workspaces_into_repo,
    },
};

use crate::{
    client::{
        AI_GATEWAY_SERVICE_TYPE, ClientError, DEFAULT_LOOPBACK_URL, DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        DiscoveredServer, FlareClient, ReceiverStream, StartupServerSelection, discover_servers,
        normalize_base_url, select_startup_server,
    },
    grammar::{
        MAIN_ALLOWED_TOOLS, allowed_tool_choice, build_session_tool_definitions,
        explore_allowed_tools, modify_allowed_tools, strict_tools_enabled,
    },
    loop_guard::{LoopDetection, LoopGuard},
    orchestrator::{
        DEFAULT_COMPACTION_THRESHOLD, DEFAULT_RACE_ATTEMPTS, MAX_LOOP_BREAKS_PER_TURN,
        MIN_KEPT_REASONING_CHARS, build_compaction_answer_constraint, build_compaction_schema,
        format_compaction_handoff, format_conflicts_section, format_diff_section,
        format_explore_output_with_images, format_image_pins_block, format_pins_block,
        parse_explore_args, parse_modify_args, parse_race_args, parse_worker_return_json,
    },
    proto::{
        AnswerConstraint, AppendChunk, AppendHeader, AppendRequest, CapabilitiesResponse,
        CancelTurn, ConversationMessage, CreateContinuationRequest, MessagePart, Role,
        SamplingConfig, SessionClientEvent, StartTurn, ToolCallPart, ToolChoice, ToolDefinition,
        ToolResultPart, answer_constraint, append_request, message_part, session_client_event,
        session_server_event,
    },
    safety::{SafetyAction, SafetyScreener, SafetyVerdict},
    session_store::{
        SessionRecord, SessionStore, StoreError, StoredMessage, StoredToolCall,
        capture_git_tree_oid, generate_session_id, now_unix_ms, restore_git_tree_oid,
    },
    tools::{
        ActionAuthorizer, ShellStreamHooks, ToolExecutor, effective_max_image_bytes,
        hydrate_conflict_pins, hydrate_image_pins, hydrate_image_pins_in_workspace, hydrate_pins,
    },
};

static FORK_SEQ: AtomicU64 = AtomicU64::new(1);

const DEFAULT_MAIN_SYSTEM_PROMPT: &str = "\
You are Flare Code, a lean coding agent and an expert at delegating repository work through isolated transactions.\n\
You keep your main conversation context economical and high-signal: you operate from rich summaries, diffs, and targeted code pins without needing raw files on the main thread. On the main thread, ONLY `explore`, `modify`, and `race` are callable (`read`, `edit`, `write`, `shell`, and `finish` are not callable on the main thread — they become callable inside a transaction). Answer non-repository questions directly without tools.\n\
- `explore(question)`: fast, zero-copy read-only transaction (`read`, `shell`, `finish`) that gathers facts, module boundaries, types, and signatures while keeping raw reads off the main thread, returning a rich, self-contained summary plus targeted pins. Parallel `explore` calls share your live KV cache prefix and execute concurrently at minimal extra cost — use them liberally: whenever a task touches multiple files, subsystems, callers/callees, or questions, emit several focused `explore` calls in a single turn rather than one broad call or sequential rounds.\n\
- `modify(task, persist_all?)`: copy-on-write edit transaction (`read`, `edit`, `write`, `shell`, `finish`) that can and will read any full source files it needs on its own, implement the changes, verify them, and commit on `finish(success=true)`. Give `modify` only high-level direction and goals — trust `explore`'s summary (or open `modify` directly) and let `modify` read the files and work out exact edits itself. By default (`persist_all` false or omitted), only eligible non-ignored source files are committed while gitignored files, `.git/`, and build caches are discarded; this mode supports both single `modify` calls and parallel multi-call fan-out across independent modules or test suites (3-way merging eligible files automatically). Set `persist_all: true` ONLY on a single `modify` call when you intentionally need the entire accepted worktree persisted as-is — for example: running git operations (`git init`, `git commit`, `git tag`), creating gitignored config files (`.env`), or producing final build/bundle artifacts in ignored directories (`dist/`, `build/`) for the user (along with symlinks, empty directories, and file modes). Combining `persist_all: true` with multiple `modify` calls in the same turn is rejected with an error.\n\
- `race(task, attempts?)`: parallel speculative edit transactions with diverse sampling for hard or ambiguous changes; the first `finish(success=true)` commits and aborts the rest.\n\
\n\
Every transaction inherits your live conversation and reasoning, so brief 1-2 sentence labels are all they need. Call `finish(success, summary, pins)` alone to complete a transaction.";

/// Boxed future alias used by [`ApprovalHandler`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Error)]
pub enum HarnessError {
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Workspace(#[from] WorkspaceError),
    #[error("server session error ({code}): {message}")]
    Session { code: String, message: String },
    #[error("server session stream ended before TurnCompleted")]
    StreamClosedEarly,
    #[error("checkpoint for turn {0} not found")]
    CheckpointNotFound(usize),
    #[error("no checkpoints available to rewind")]
    NoCheckpoints,
}

/// Configuration for connecting and running an [`AgentSession`].
#[derive(Clone, Debug)]
pub struct HarnessConfig {
    pub server_url: Option<String>,
    pub api_key: Option<String>,
    pub repo_root: PathBuf,
    pub resume_session_id: Option<String>,
    pub allow_unsafe: bool,
    pub system_prompt: Option<String>,
    /// Appends the repository's `AGENTS.md` guidance to the trunk system prompt.
    pub load_agents_md: bool,
    pub session_store_dir: Option<PathBuf>,
    /// Context occupancy fraction (`last_prompt_tokens / max_model_len`) triggering compaction.
    pub compaction_threshold: f64,
}

impl HarnessConfig {
    pub fn new(repo_root: PathBuf) -> Self {
        Self {
            server_url: None,
            api_key: None,
            repo_root,
            resume_session_id: None,
            allow_unsafe: false,
            system_prompt: None,
            load_agents_md: true,
            session_store_dir: None,
            compaction_threshold: DEFAULT_COMPACTION_THRESHOLD,
        }
    }
}

/// Optional structured grammar constraint applied to the assistant's final answer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum AnswerFormat {
    #[default]
    None,
    JsonObject,
    JsonSchema(String),
    Lark(String),
}

impl AnswerFormat {
    fn to_proto(&self) -> Option<AnswerConstraint> {
        match self {
            Self::None => None,
            Self::JsonObject => Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::JsonObject(true)),
            }),
            Self::JsonSchema(schema) => Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::JsonSchema(schema.clone())),
            }),
            Self::Lark(lark) => Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::Lark(lark.clone())),
            }),
        }
    }

    /// Formats an explicit user-turn instruction describing the required final answer format.
    /// Because `TOOL_CHOICE_ALLOWED` leaves message 0 (`system`) untouched to preserve the KV
    /// prefix, the format specification must travel in the turn's user delta so the model knows
    /// how to satisfy the grammar once tool calls finish.
    fn prompt_instruction(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::JsonObject => Some(
                "[OUTPUT FORMAT] After all tool calls complete, respond ONLY with a valid JSON object (no Markdown fences or surrounding prose)."
                    .to_owned(),
            ),
            Self::JsonSchema(schema) => Some(format!(
                "[OUTPUT FORMAT] After all tool calls complete, respond ONLY with a JSON value matching this exact JSON Schema (no Markdown fences or surrounding prose):\n{schema}"
            )),
            Self::Lark(lark) => Some(format!(
                "[OUTPUT FORMAT] After all tool calls complete, your final answer must match this exact Lark grammar:\n{lark}"
            )),
        }
    }
}

/// User or policy decision when `/v1/systemone` flags an action for approval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Deny,
}

/// Approval prompt payload presented when an action requires explicit confirmation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub action: SafetyAction,
    pub verdict: SafetyVerdict,
}

/// Async confirmation callback invoked whenever an action requires approval.
pub trait ApprovalHandler: Send + Sync {
    fn approve<'a>(&'a self, request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision>;
}

/// Approval handler that denies all flagged actions (default for headless `exec`).
pub struct AutoDenyApproval;

impl ApprovalHandler for AutoDenyApproval {
    fn approve<'a>(&'a self, _request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision> {
        Box::pin(async { ApprovalDecision::Deny })
    }
}

/// Approval handler that permits all flagged actions (used with `--allow-unsafe`).
pub struct AutoAllowApproval;

impl ApprovalHandler for AutoAllowApproval {
    fn approve<'a>(&'a self, _request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision> {
        Box::pin(async { ApprovalDecision::AllowOnce })
    }
}

/// Structured tool execution summary emitted in [`AgentEvent::ToolResult`],
/// [`AgentEvent::WorkerToolResult`], and [`TurnResult`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCard {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    pub summary: String,
    pub content: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_log_path: Option<String>,
    pub elapsed_ms: u64,
}

/// Live events emitted during [`AgentSession::run_turn`], also serialized as NDJSON for `exec --json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        turn_id: String,
        prompt_tokens: u64,
        reused_tokens: u64,
        #[serde(default)]
        parent_prefix_tokens: u64,
        speculative_grammar_active: bool,
    },
    ReasoningDelta {
        text: String,
    },
    TextDelta {
        text: String,
    },
    ToolCall {
        call_id: String,
        name: String,
        arguments_json: String,
    },
    ToolResult {
        card: ToolCard,
    },
    ForkStarted {
        fork_id: String,
        kind: ForkKind,
        labels: Vec<String>,
        backend: String,
    },
    WorkerTurnCompleted {
        fork_id: String,
        worker_index: u32,
        prompt_tokens: u64,
        reused_tokens: u64,
        parent_prefix_tokens: u64,
        output_tokens: u64,
    },
    WorkerToolCall {
        fork_id: String,
        worker_index: u32,
        label: String,
        call_id: String,
        name: String,
        arguments_json: String,
    },
    WorkerShellOutput {
        fork_id: String,
        worker_index: u32,
        call_id: String,
        chunk: String,
    },
    WorkerToolResult {
        fork_id: String,
        worker_index: u32,
        label: String,
        card: ToolCard,
    },
    ForkCompleted {
        fork_id: String,
        kind: ForkKind,
        succeeded: usize,
        total: usize,
        winner_index: Option<u32>,
        conflicts: Vec<String>,
        summary: String,
    },
    TurnCompleted {
        continuation_id: String,
        finish_reason: String,
        prompt_tokens: u64,
        reused_tokens: u64,
        output_tokens: u64,
        ttft_ms: u64,
        elapsed_ms: u64,
    },
    LoopBroken {
        reason: String,
        kept_reasoning_chars: usize,
    },
    ContextCompacted {
        before_tokens: u64,
        after_tokens: u64,
    },
    Steered {
        message: String,
    },
    WorkerSteered {
        fork_id: String,
        worker_index: u32,
        steer_id: u64,
        message: String,
    },
    Warning {
        message: String,
    },
}

/// Snapshot of an undelivered mid-turn steer message awaiting the next safe boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingSteer {
    pub id: u64,
    pub text: String,
}

#[derive(Clone, Debug)]
struct SteerEntry {
    id: u64,
    text: String,
    worker_deliveries: usize,
    trunk_delivered: bool,
}

#[derive(Clone, Debug)]
struct TrunkSteer {
    text: String,
    delivered_to_workers: bool,
}

struct SteerChannelInner {
    next_id: AtomicU64,
    entries: StdMutex<Vec<SteerEntry>>,
    notify: Notify,
}

/// Shared broadcast channel for mid-turn steering across the trunk and all active forked workers.
///
/// Each worker and the trunk track their own monotonic steer cursor so every parallel worker in a
/// fan-out batch receives the steer, while the trunk still learns about every steer that arrived
/// during the batch when workers return. Undelivered steers remain recallable until picked up by
/// either the trunk or an active worker.
#[derive(Clone)]
pub struct SteerChannel {
    inner: Arc<SteerChannelInner>,
}

impl Default for SteerChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl SteerChannel {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(SteerChannelInner {
                next_id: AtomicU64::new(1),
                entries: StdMutex::new(Vec::new()),
                notify: Notify::new(),
            }),
        }
    }

    /// Enqueues a new steer message and wakes all waiting streams.
    pub fn push(&self, text: String) -> u64 {
        let id = self.inner.next_id.fetch_add(1, Ordering::AcqRel);
        {
            let mut guard = self.inner.entries.lock().unwrap();
            guard.push(SteerEntry {
                id,
                text,
                worker_deliveries: 0,
                trunk_delivered: false,
            });
        }
        self.inner.notify.notify_waiters();
        id
    }

    /// Returns undelivered steer messages (not yet consumed by any worker or the trunk).
    pub fn pending_undelivered(&self) -> Vec<PendingSteer> {
        let guard = self.inner.entries.lock().unwrap();
        guard
            .iter()
            .filter(|e| e.worker_deliveries == 0 && !e.trunk_delivered)
            .map(|e| PendingSteer {
                id: e.id,
                text: e.text.clone(),
            })
            .collect()
    }

    /// Pops the most recent steer message if neither the trunk nor any worker has consumed it yet.
    pub fn pop_last_undelivered(&self) -> Option<String> {
        let mut guard = self.inner.entries.lock().unwrap();
        let idx = guard
            .iter()
            .rposition(|e| e.worker_deliveries == 0 && !e.trunk_delivered)?;
        Some(guard.remove(idx).text)
    }

    /// Removes and returns all undelivered steer messages in submission order (used on `Esc` abort).
    pub fn clear_undelivered(&self) -> Vec<String> {
        let mut guard = self.inner.entries.lock().unwrap();
        let mut removed = Vec::new();
        guard.retain(|e| {
            if e.worker_deliveries == 0 && !e.trunk_delivered {
                removed.push(e.text.clone());
                false
            } else {
                true
            }
        });
        removed
    }

    fn has_unread(&self, last_seen_id: u64) -> bool {
        let guard = self.inner.entries.lock().unwrap();
        guard.iter().any(|e| e.id > last_seen_id)
    }

    async fn wait_for_steer(&self, last_seen_id: u64) {
        loop {
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.has_unread(last_seen_id) {
                return;
            }
            notified.await;
        }
    }

    fn take_for_worker(&self, cursor: &mut u64) -> Vec<(u64, String)> {
        let mut guard = self.inner.entries.lock().unwrap();
        let mut out = Vec::new();
        for entry in guard.iter_mut() {
            if entry.id > *cursor {
                entry.worker_deliveries += 1;
                *cursor = entry.id;
                out.push((entry.id, entry.text.clone()));
            }
        }
        out
    }

    fn take_for_trunk(&self, cursor: &mut u64) -> Vec<TrunkSteer> {
        let mut guard = self.inner.entries.lock().unwrap();
        let mut out = Vec::new();
        for entry in guard.iter_mut() {
            if entry.id > *cursor {
                let delivered_to_workers = entry.worker_deliveries > 0;
                entry.trunk_delivered = true;
                *cursor = entry.id;
                out.push(TrunkSteer {
                    text: entry.text.clone(),
                    delivered_to_workers,
                });
            }
        }
        out
    }
}

fn format_worker_steer_message(steers: &[(u64, String)]) -> String {
    let body = steers
        .iter()
        .map(|(_, text)| text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    format!(
        "[USER STEER] The user sent mid-transaction guidance while this transaction is running. Incorporate it before continuing or finishing:\n\n{body}"
    )
}

fn format_trunk_worker_steer_notice(text: &str) -> String {
    format!(
        "[Mid-transaction user steer — also delivered to the active worker(s) partway through the transaction above. Their returned result may or may not have fully addressed this; inspect the result and follow up if needed.]\n\n{text}"
    )
}

/// Final summary returned by [`AgentSession::run_turn`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnResult {
    pub text: String,
    pub reasoning: String,
    pub continuation_id: String,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub output_tokens: u64,
    pub tool_rounds: usize,
    pub tool_cards: Vec<ToolCard>,
    pub git_tree_oid: Option<String>,
    pub cancelled: bool,
    pub denied_unsafe_action: bool,
}

#[derive(Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

struct ScreenedAuthorizer<'a> {
    screener: &'a SafetyScreener,
    capabilities: &'a CapabilitiesResponse,
    approval: &'a dyn ApprovalHandler,
    approval_lock: Arc<AsyncMutex<()>>,
    allow_session: Arc<AtomicBool>,
    denied_flag: Arc<AtomicBool>,
}

impl ActionAuthorizer for ScreenedAuthorizer<'_> {
    fn authorize<'a>(&'a self, action: SafetyAction) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            if self.allow_session.load(Ordering::Acquire) {
                return Ok(());
            }
            let verdict = self.screener.screen_action(&action, self.capabilities).await;
            match verdict {
                SafetyVerdict::Safe { .. } => Ok(()),
                SafetyVerdict::RequiresApproval { .. } => {
                    let _guard = self.approval_lock.lock().await;
                    if self.allow_session.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let decision = self
                        .approval
                        .approve(ApprovalRequest {
                            action,
                            verdict: verdict.clone(),
                        })
                        .await;
                    match decision {
                        ApprovalDecision::AllowOnce => Ok(()),
                        ApprovalDecision::AllowSession => {
                            self.allow_session.store(true, Ordering::Release);
                            Ok(())
                        }
                        ApprovalDecision::Deny => {
                            self.denied_flag.store(true, Ordering::Release);
                            let detail = match verdict {
                                SafetyVerdict::RequiresApproval { reason, .. } => reason,
                                SafetyVerdict::Safe { .. } => String::new(),
                            };
                            Err(format!("unsafe action denied ({detail})"))
                        }
                    }
                }
            }
        })
    }
}

#[derive(Clone, Debug)]
struct LiveTrunkAnchor {
    continuation_id: String,
    pending_tool_calls: Vec<ToolCallPart>,
}

struct LiveTrunkState {
    anchor: LiveTrunkAnchor,
    pins: HashMap<String, usize>,
    deferred_deletes: HashSet<String>,
}

/// Cloneable handle for running concurrent read-only `/btw` side questions off the live trunk
/// continuation (even while a main turn and its forked workers are actively running) without
/// blocking or mutating the main session.
#[derive(Clone)]
pub struct BtwHandle {
    repo_root: PathBuf,
    logs_dir: PathBuf,
    client: FlareClient,
    capabilities: CapabilitiesResponse,
    screener: SafetyScreener,
    allow_session: Arc<AtomicBool>,
    approval_lock: Arc<AsyncMutex<()>>,
    workspace_backend: Arc<dyn WorkspaceBackend>,
    live_trunk: Arc<StdMutex<LiveTrunkState>>,
}

impl BtwHandle {
    /// Runs an isolated read-only `/btw <question>` forked directly from the live trunk
    /// continuation (the same parent continuation active workers fork from when busy), streaming
    /// live worker events and leaving the main session continuation and repository untouched.
    pub async fn run_btw<F>(
        &self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        mut on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ExploreResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let q = question.trim().to_owned();
        if q.is_empty() {
            return Ok(ExploreResult {
                question: q,
                success: false,
                summary: "btw question must not be empty".into(),
                pins: Vec::new(),
                dropped_pins: 0,
                image_pins: Vec::new(),
                dropped_image_pins: 0,
                deleted_continuations: 0,
                formatted: "Summary: btw question must not be empty".into(),
            });
        }

        // Snapshot and pin the live trunk anchor so ephemeral trunk cleanup cannot evict our
        // parent continuation while `/btw` is running concurrently with the main turn.
        let anchor = {
            let mut st = self.live_trunk.lock().unwrap();
            let a = st.anchor.clone();
            *st.pins.entry(a.continuation_id.clone()).or_insert(0) += 1;
            a
        };

        let result = self
            .execute_btw_worker(&anchor, q, &cancel_rx, steer, &mut on_event, approval)
            .await;

        // Release the pin and perform any deferred deletion once the last `/btw` finishes.
        let deferred_delete = {
            let mut st = self.live_trunk.lock().unwrap();
            let mut should_delete = false;
            if let Some(count) = st.pins.get_mut(&anchor.continuation_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    st.pins.remove(&anchor.continuation_id);
                    should_delete = st.deferred_deletes.remove(&anchor.continuation_id);
                }
            }
            should_delete
        };
        if deferred_delete {
            let _ = self
                .client
                .delete_continuation(anchor.continuation_id)
                .await;
        }

        result
    }

    async fn execute_btw_worker<F>(
        &self,
        anchor: &LiveTrunkAnchor,
        question: String,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ExploreResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let backend_label = self.workspace_backend.kind().label().to_owned();
        let supports_continue =
            !strict_tools_enabled(&self.capabilities) && self.capabilities.tool_parser_kind != "dsml";
        let strict_tools_active = strict_tools_enabled(&self.capabilities);

        let fork_id = format!("btw-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
        let label = format!("btw: {}", clamp_summary(&question, 48));
        on_event(AgentEvent::ForkStarted {
            fork_id: fork_id.clone(),
            kind: ForkKind::Explore,
            labels: vec![label.clone()],
            backend: backend_label,
        });

        let workspace = self.workspace_backend.create_branch(&self.repo_root, 0)?;
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();

        let directive = if self.capabilities.supports_vision {
            format!(
                "[READ-ONLY TRANSACTION] You have ENTERED an isolated read-only `/btw` side-question worker workspace (it did NOT fail or return empty; this answer will NOT be added to the main thread's history). Callable tools right now: `read`, `view_image`, `shell`, `finish` (do NOT call `explore`, `modify`, `race`, `edit`, or `write` here; source tree mounted read-only). Answer ONLY the user's side question below using `read`, `view_image`, or `shell` if needed, then call `finish(success: true, summary, pins, image_pins)` alone with a clear, self-contained answer and optional targeted pins:\n\n{question}"
            )
        } else {
            format!(
                "[READ-ONLY TRANSACTION] You have ENTERED an isolated read-only `/btw` side-question worker workspace (it did NOT fail or return empty; this answer will NOT be added to the main thread's history). Callable tools right now: `read`, `shell`, `finish` (do NOT call `explore`, `modify`, `race`, `edit`, or `write` here; source tree mounted read-only). Answer ONLY the user's side question below using `read` or `shell` if needed, then call `finish(success: true, summary, pins)` alone with a clear, self-contained answer and optional targeted pins:\n\n{question}"
            )
        };
        let (initial_deltas, require_exact_prefix_first_turn) = if anchor.pending_tool_calls.is_empty()
        {
            (vec![text_message(Role::User, &directive)], false)
        } else {
            // Close pending main-thread tool calls before asking the side question so every model
            // sees a valid tool-call/result sequence while preserving 100% exact KV prefix reuse
            // off the same trunk continuation as the active worker(s).
            let mut deltas: Vec<ConversationMessage> = anchor
                .pending_tool_calls
                .iter()
                .map(|tc| ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: "[SIDE QUESTION (/btw) — this main-thread tool call is running in a separate worker; ignore it here and answer ONLY the user's side question below.]".into(),
                            is_error: false,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                })
                .collect();
            deltas.push(text_message(Role::User, &directive));
            (deltas, true)
        };

        let denied_flag = Arc::new(AtomicBool::new(false));
        let authorizer = ScreenedAuthorizer {
            screener: &self.screener,
            capabilities: &self.capabilities,
            approval,
            approval_lock: self.approval_lock.clone(),
            allow_session: self.allow_session.clone(),
            denied_flag,
        };
        let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
        let executor = workspace
            .tool_executor_readonly(self.logs_dir.clone())
            .with_max_image_bytes(max_image_bytes);
        let ctx = WorkerExecContext {
            fork_id: fork_id.clone(),
            worker_index: 0,
            label,
            scope_brief: clamp_summary(&question, 200),
            kind: ForkKind::Explore,
            parent_continuation_id: anchor.continuation_id.clone(),
            initial_deltas,
            allowed_tools: explore_allowed_tools(&self.capabilities),
            strict_tools_active,
            require_exact_prefix_first_turn,
            supports_continue_final_message: supports_continue,
            sampling: None,
            client: self.client.clone(),
            cancel_rx: cancel_rx.clone(),
            steer,
            initial_steer_cursor: 0,
            event_tx: ev_tx,
        };

        let worker_fut = run_single_worker(ctx, executor, authorizer);
        tokio::pin!(worker_fut);
        let outcome = loop {
            tokio::select! {
                Some(ev) = ev_rx.recv() => {
                    on_event(ev);
                }
                out = &mut worker_fut => break out,
            }
        };
        while let Ok(ev) = ev_rx.try_recv() {
            on_event(ev);
        }
        drop(workspace);

        let (success, summary, raw_pins, raw_image_pins, deleted) = match outcome {
            WorkerRunOutcome::Finished(done) => (
                done.ret.success,
                done.ret.summary,
                done.ret.pins,
                done.ret.image_pins,
                done.deleted_continuations,
            ),
            WorkerRunOutcome::Cancelled {
                deleted_continuations,
            } => (
                false,
                "cancelled".to_owned(),
                Vec::new(),
                Vec::new(),
                deleted_continuations,
            ),
            WorkerRunOutcome::Failed {
                message,
                deleted_continuations,
            } => (
                false,
                format!("worker error: {message}"),
                Vec::new(),
                Vec::new(),
                deleted_continuations,
            ),
        };
        let hydrated = hydrate_pins(&self.repo_root, &raw_pins);
        let hydrated_images = if self.capabilities.supports_vision {
            hydrate_image_pins(&self.repo_root, &raw_image_pins, max_image_bytes)
        } else {
            Default::default()
        };
        let formatted = format_explore_output_with_images(
            success,
            &summary,
            &hydrated.pins,
            hydrated.dropped,
            &hydrated_images.pins,
            hydrated_images.dropped,
        );
        let fork_summary = if *cancel_rx.borrow() {
            "cancelled".to_owned()
        } else {
            clamp_summary(&summary, 80)
        };
        on_event(AgentEvent::ForkCompleted {
            fork_id,
            kind: ForkKind::Explore,
            succeeded: usize::from(success && !*cancel_rx.borrow()),
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: fork_summary,
        });

        Ok(ExploreResult {
            question,
            success,
            summary,
            pins: hydrated.pins,
            dropped_pins: hydrated.dropped,
            image_pins: hydrated_images.pins,
            dropped_image_pins: hydrated_images.dropped,
            deleted_continuations: deleted,
            formatted,
        })
    }
}

/// Live coding-agent session backed by a single Flare `ContinuationService` prefix tree.
/// Every `explore`, `modify`, and `race` fork branches directly from the live trunk continuation
/// using grammar-only `TOOL_CHOICE_ALLOWED` subsets and `require_exact_prefix = true`.
pub struct AgentSession {
    config: HarnessConfig,
    client: FlareClient,
    capabilities: CapabilitiesResponse,
    screener: SafetyScreener,
    store: SessionStore,
    record: SessionRecord,
    allow_session: Arc<AtomicBool>,
    approval_lock: Arc<AsyncMutex<()>>,
    last_prompt_tokens: u64,
    touched_files: BTreeSet<String>,
    workspace_backend: Arc<dyn WorkspaceBackend>,
    live_trunk: Arc<StdMutex<LiveTrunkState>>,
}

impl AgentSession {
    /// Connects to a Flare server (via explicit URL, loopback probe, or mDNS), negotiates
    /// capabilities, and creates or resumes a turn-boundary continuation.
    pub async fn connect(config: HarnessConfig) -> Result<Self, HarnessError> {
        let url = if let Some(explicit) = config
            .server_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            normalize_base_url(explicit)?
        } else {
            let discovered =
                discover_servers(config.api_key.as_deref(), DEFAULT_MDNS_DISCOVERY_TIMEOUT).await;
            match select_startup_server(&discovered, None, None, None) {
                StartupServerSelection::Selected(srv) => srv.url,
                StartupServerSelection::Multiple(mut list) => list.remove(0).url,
                StartupServerSelection::NoneFound => {
                    return Err(ClientError::Discovery(format!(
                        "{DEFAULT_LOOPBACK_URL}/health was unreachable and no {AI_GATEWAY_SERVICE_TYPE} services were found; pass --url <URL>"
                    ))
                    .into());
                }
            }
        };
        let client = FlareClient::connect(url, config.api_key.clone()).await?;
        Self::connect_with_client(config, client).await
    }

    /// Switches this live session to a different Flare server URL, negotiates capabilities, and
    /// rebuilds the active continuation from `transcript_fallback` on the new server so the
    /// conversation continues seamlessly.
    pub async fn switch_server(
        &mut self,
        raw_url: &str,
    ) -> Result<CapabilitiesResponse, HarnessError> {
        let url = normalize_base_url(raw_url)?;
        let client = FlareClient::connect(url.clone(), self.config.api_key.clone()).await?;
        let mut capabilities = client.get_capabilities().await?;
        if capabilities.is_sleeping {
            let _ = client.wake_up().await;
            capabilities = client.get_capabilities().await?;
        }
        let screener = SafetyScreener::from_client(&client);
        self.client = client;
        self.capabilities = capabilities.clone();
        self.screener = screener;
        self.config.server_url = Some(url);

        if self.record.transcript_fallback.is_empty() {
            let (record, initial_tokens) = Self::create_fresh_session(
                &self.client,
                &self.capabilities,
                &self.config,
            )
            .await?;
            self.record = record;
            self.last_prompt_tokens = initial_tokens;
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        } else {
            let _ = self.rebuild_trunk_continuation().await?;
        }
        Ok(capabilities)
    }

    /// Discovers all reachable Flare servers on mDNS (`_ai-gateway._tcp.local.`) and localhost.
    pub async fn discover_servers(&self) -> Vec<DiscoveredServer> {
        discover_servers(
            self.config.api_key.as_deref(),
            DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        )
        .await
    }

    /// Initializes a session over an already-connected [`FlareClient`].
    pub async fn connect_with_client(
        config: HarnessConfig,
        client: FlareClient,
    ) -> Result<Self, HarnessError> {
        let mut capabilities = client.get_capabilities().await?;
        if capabilities.is_sleeping {
            let _ = client.wake_up().await;
            capabilities = client.get_capabilities().await?;
        }

        let store = match &config.session_store_dir {
            Some(base) => SessionStore::with_base_dir(base.clone(), &config.repo_root),
            None => SessionStore::for_repo(&config.repo_root),
        };
        let screener = SafetyScreener::from_client(&client);
        let allow_session = Arc::new(AtomicBool::new(config.allow_unsafe));
        let workspace_backend: Arc<dyn WorkspaceBackend> =
            Arc::from(default_workspace_backend(&config.repo_root)?);

        let (record, initial_tokens) = if let Some(resume_id) = &config.resume_session_id {
            Self::load_or_rebuild_session(&client, &capabilities, &store, &config, resume_id)
                .await?
        } else {
            Self::create_fresh_session(&client, &capabilities, &config).await?
        };

        let live_trunk = Arc::new(StdMutex::new(LiveTrunkState {
            anchor: LiveTrunkAnchor {
                continuation_id: record.continuation_id.clone(),
                pending_tool_calls: Vec::new(),
            },
            pins: HashMap::new(),
            deferred_deletes: HashSet::new(),
        }));

        Ok(Self {
            config,
            client,
            capabilities,
            screener,
            store,
            record,
            allow_session,
            approval_lock: Arc::new(AsyncMutex::new(())),
            last_prompt_tokens: initial_tokens,
            touched_files: BTreeSet::new(),
            workspace_backend,
            live_trunk,
        })
    }

    /// Overrides the workspace isolation backend (primarily for deterministic backend testing).
    pub fn with_workspace_backend(mut self, backend: Arc<dyn WorkspaceBackend>) -> Self {
        self.workspace_backend = backend;
        self
    }

    /// Returns whether flagged safety actions are currently auto-approved for this session.
    pub fn allow_session(&self) -> bool {
        self.allow_session.load(Ordering::Relaxed)
    }

    /// Updates whether flagged safety actions are auto-approved for this session (shared with
    /// concurrent `/btw` workers).
    pub fn set_allow_session(&self, allow: bool) {
        self.allow_session.store(allow, Ordering::Relaxed);
    }

    /// Returns the active context-occupancy fraction (`0.50..=0.95`) triggering auto-compaction.
    pub fn compaction_threshold(&self) -> f64 {
        self.config.compaction_threshold
    }

    /// Updates the context-occupancy fraction triggering auto-compaction.
    pub fn set_compaction_threshold(&mut self, threshold: f64) {
        if threshold.is_finite() {
            self.config.compaction_threshold = threshold.clamp(0.50, 0.95);
        }
    }

    /// Returns whether repository `AGENTS.md` guidance is loaded into new continuations.
    pub fn load_agents_md(&self) -> bool {
        self.config.load_agents_md
    }

    /// Updates whether repository `AGENTS.md` guidance is loaded on `/clear` and new sessions.
    pub fn set_load_agents_md(&mut self, enabled: bool) {
        self.config.load_agents_md = enabled;
    }

    /// Returns a cloneable [`BtwHandle`] that can run concurrent `/btw` read-only side questions
    /// off the live trunk continuation even while `run_turn_steerable` is actively running.
    pub fn btw_handle(&self) -> BtwHandle {
        BtwHandle {
            repo_root: self.config.repo_root.clone(),
            logs_dir: self.store.logs_dir(),
            client: self.client.clone(),
            capabilities: self.capabilities.clone(),
            screener: self.screener.clone(),
            allow_session: self.allow_session.clone(),
            approval_lock: self.approval_lock.clone(),
            workspace_backend: self.workspace_backend.clone(),
            live_trunk: self.live_trunk.clone(),
        }
    }

    fn set_live_trunk_anchor(&self, continuation_id: String, pending_tool_calls: Vec<ToolCallPart>) {
        let mut st = self.live_trunk.lock().unwrap();
        st.anchor = LiveTrunkAnchor {
            continuation_id,
            pending_tool_calls,
        };
    }

    async fn retire_ephemeral_continuation(&self, id: String) {
        let is_pinned = {
            let mut st = self.live_trunk.lock().unwrap();
            if st.pins.get(&id).copied().unwrap_or(0) > 0 {
                st.deferred_deletes.insert(id.clone());
                true
            } else {
                false
            }
        };
        if !is_pinned {
            let _ = self.client.delete_continuation(id).await;
        }
    }

    /// Builds message 0 of every trunk continuation: the configured or default system prompt plus
    /// the repository's `AGENTS.md` guidance when [`HarnessConfig::load_agents_md`] is set.
    fn main_system_prompt_text(config: &HarnessConfig) -> String {
        let base = config
            .system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_MAIN_SYSTEM_PROMPT);
        if !config.load_agents_md {
            return base.to_owned();
        }
        agents_md::compose_system_prompt(base, &config.repo_root)
    }

    fn session_tools(capabilities: &CapabilitiesResponse) -> Vec<ToolDefinition> {
        build_session_tool_definitions(capabilities)
    }

    fn supports_continue_final_message(&self) -> bool {
        // Helios rejects `continue_final_message` whenever any structured grammar (strict tools or
        // AnswerConstraint) is active, and DeepSeek's prompt encoder rejects it unconditionally.
        !strict_tools_enabled(&self.capabilities) && self.capabilities.tool_parser_kind != "dsml"
    }

    fn prefix_fingerprint(
        config: &HarnessConfig,
        capabilities: &CapabilitiesResponse,
    ) -> String {
        let system_prompt = Self::main_system_prompt_text(config);
        let tools = Self::session_tools(capabilities);
        let mut hasher = Sha256::new();
        hasher.update((system_prompt.len() as u64).to_le_bytes());
        hasher.update(system_prompt.as_bytes());
        hasher.update((tools.len() as u64).to_le_bytes());
        for tool in &tools {
            hasher.update((tool.name.len() as u64).to_le_bytes());
            hasher.update(tool.name.as_bytes());
            hasher.update((tool.description.len() as u64).to_le_bytes());
            hasher.update(tool.description.as_bytes());
            hasher.update((tool.parameters_json.len() as u64).to_le_bytes());
            hasher.update(tool.parameters_json.as_bytes());
            hasher.update([u8::from(tool.strict)]);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }

    async fn create_fresh_session(
        client: &FlareClient,
        capabilities: &CapabilitiesResponse,
        config: &HarnessConfig,
    ) -> Result<(SessionRecord, u64), HarnessError> {
        let system_msg = text_message(Role::System, &Self::main_system_prompt_text(config));
        let prefix_fingerprint = Self::prefix_fingerprint(config, capabilities);
        let session_id = generate_session_id();
        let created = client
            .create_continuation(CreateContinuationRequest {
                messages: vec![system_msg],
                tools: Self::session_tools(capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: session_id.clone(),
                prefill: true,
            })
            .await?;

        let now = now_unix_ms();
        let git_tree_oid = capture_git_tree_oid(&config.repo_root);
        let record = SessionRecord {
            session_id,
            continuation_id: created.continuation_id,
            git_tree_oid,
            model_id: capabilities.model_id.clone(),
            prefix_fingerprint: Some(prefix_fingerprint),
            created_unix_ms: now,
            updated_unix_ms: now,
            title: String::new(),
            checkpoints: Vec::new(),
            transcript_fallback: Vec::new(),
        };
        Ok((record, created.consumed_tokens))
    }

    async fn load_or_rebuild_session(
        client: &FlareClient,
        capabilities: &CapabilitiesResponse,
        store: &SessionStore,
        config: &HarnessConfig,
        session_id: &str,
    ) -> Result<(SessionRecord, u64), HarnessError> {
        let mut record = store.load_session(session_id)?;
        let expected_fp = Self::prefix_fingerprint(config, capabilities);
        let prefix_matches = record.prefix_fingerprint.as_deref() == Some(expected_fp.as_str())
            && record.model_id == capabilities.model_id;
        if prefix_matches
            && let Ok(info) = client.get_continuation(record.continuation_id.clone()).await
        {
            return Ok((record, info.consumed_tokens));
        }

        let stale_continuation_id = record.continuation_id.clone();
        let mut messages = vec![text_message(
            Role::System,
            &Self::main_system_prompt_text(config),
        )];
        for stored in &record.transcript_fallback {
            messages.push(stored_to_proto_message(stored));
        }
        let rebuilt = client
            .create_continuation(CreateContinuationRequest {
                messages,
                tools: Self::session_tools(capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: record.session_id.clone(),
                prefill: true,
            })
            .await?;
        record.continuation_id = rebuilt.continuation_id;
        record.model_id = capabilities.model_id.clone();
        record.prefix_fingerprint = Some(expected_fp);
        record.updated_unix_ms = now_unix_ms();
        store.save_session(&record)?;
        if !stale_continuation_id.is_empty() && stale_continuation_id != record.continuation_id {
            let _ = client.delete_continuation(stale_continuation_id).await;
        }
        Ok((record, rebuilt.consumed_tokens))
    }

    pub fn session_id(&self) -> &str {
        &self.record.session_id
    }

    pub fn continuation_id(&self) -> &str {
        &self.record.continuation_id
    }

    pub fn capabilities(&self) -> &CapabilitiesResponse {
        &self.capabilities
    }

    pub fn client(&self) -> &FlareClient {
        &self.client
    }

    pub fn repo_root(&self) -> &Path {
        &self.config.repo_root
    }

    pub fn session_record(&self) -> &SessionRecord {
        &self.record
    }

    pub fn last_prompt_tokens(&self) -> u64 {
        self.last_prompt_tokens
    }

    pub fn checkpoints(&self) -> &[TurnCheckpoint] {
        &self.record.checkpoints
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionRecord>, HarnessError> {
        Ok(self.store.list_sessions()?)
    }

    async fn refresh_capabilities(&mut self) {
        if let Ok(latest) = self.client.get_capabilities().await {
            self.capabilities = latest;
        }
    }

    /// Resets the conversation to a fresh continuation while preserving saved past sessions.
    pub async fn clear(&mut self) -> Result<(), HarnessError> {
        self.refresh_capabilities().await;
        let (record, initial_tokens) = Self::create_fresh_session(
            &self.client,
            &self.capabilities,
            &self.config,
        )
        .await?;
        self.record = record;
        self.last_prompt_tokens = initial_tokens;
        self.touched_files.clear();
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        Ok(())
    }

    /// Switches this session to an existing saved session ID, rebuilding its continuation if
    /// evicted from server memory.
    pub async fn resume(&mut self, session_id: &str) -> Result<SessionRecord, HarnessError> {
        self.refresh_capabilities().await;
        let (record, initial_tokens) = Self::load_or_rebuild_session(
            &self.client,
            &self.capabilities,
            &self.store,
            &self.config,
            session_id,
        )
        .await?;
        self.record = record.clone();
        self.last_prompt_tokens = initial_tokens;
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        Ok(record)
    }

    /// Rewinds both the server continuation and repository working tree back to a saved turn
    /// checkpoint (`turn_index = None` rewinds to the most recent checkpoint).
    pub async fn rewind(&mut self, turn_index: Option<usize>) -> Result<TurnCheckpoint, HarnessError> {
        if self.record.checkpoints.is_empty() {
            return Err(HarnessError::NoCheckpoints);
        }
        let target_pos = match turn_index {
            Some(idx) => self
                .record
                .checkpoints
                .iter()
                .position(|cp| cp.turn_index == idx)
                .ok_or(HarnessError::CheckpointNotFound(idx))?,
            None => self.record.checkpoints.len() - 1,
        };
        let checkpoint = self.record.checkpoints[target_pos].clone();

        if let Some(oid) = checkpoint.git_tree_oid.as_deref() {
            restore_git_tree_oid(&self.config.repo_root, oid)?;
        }

        self.record.transcript_fallback.truncate(checkpoint.transcript_len);
        self.record.checkpoints.truncate(target_pos);

        let expected_fp = Self::prefix_fingerprint(&self.config, &self.capabilities);
        let prefix_matches = self.record.prefix_fingerprint.as_deref() == Some(expected_fp.as_str())
            && self.record.model_id == self.capabilities.model_id;
        let restored_cont = if prefix_matches
            && let Ok(info) = self
                .client
                .get_continuation(checkpoint.continuation_id.clone())
                .await
        {
            self.last_prompt_tokens = info.consumed_tokens;
            checkpoint.continuation_id.clone()
        } else {
            self.refresh_capabilities().await;
            let rebuilt_fp = Self::prefix_fingerprint(&self.config, &self.capabilities);
            let mut messages = vec![text_message(
                Role::System,
                &Self::main_system_prompt_text(&self.config),
            )];
            for stored in &self.record.transcript_fallback {
                messages.push(stored_to_proto_message(stored));
            }
            let rebuilt = self
                .client
                .create_continuation(CreateContinuationRequest {
                    messages,
                    tools: Self::session_tools(&self.capabilities),
                    core_parameters: BTreeMap::new().into_iter().collect(),
                    cache_salt: self.record.session_id.clone(),
                    prefill: true,
                })
                .await?;
            self.record.model_id = self.capabilities.model_id.clone();
            self.record.prefix_fingerprint = Some(rebuilt_fp);
            self.last_prompt_tokens = rebuilt.consumed_tokens;
            rebuilt.continuation_id
        };

        self.record.continuation_id = restored_cont;
        self.record.git_tree_oid = checkpoint.git_tree_oid.clone();
        self.record.updated_unix_ms = now_unix_ms();
        self.store.save_session(&self.record)?;
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        Ok(checkpoint)
    }

    /// Creates a new saved session sharing the current continuation ID without copying KV cache.
    pub fn fork(&self, name: Option<String>) -> Result<SessionRecord, HarnessError> {
        let now = now_unix_ms();
        let title = name
            .map(|n| n.trim().to_owned())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| {
                if self.record.title.is_empty() {
                    format!("fork of {}", self.record.session_id)
                } else {
                    format!("{} (fork)", self.record.title)
                }
            });
        let forked = SessionRecord {
            session_id: generate_session_id(),
            continuation_id: self.record.continuation_id.clone(),
            git_tree_oid: capture_git_tree_oid(&self.config.repo_root)
                .or_else(|| self.record.git_tree_oid.clone()),
            model_id: self.record.model_id.clone(),
            prefix_fingerprint: self.record.prefix_fingerprint.clone(),
            created_unix_ms: now,
            updated_unix_ms: now,
            title,
            checkpoints: self.record.checkpoints.clone(),
            transcript_fallback: self.record.transcript_fallback.clone(),
        };
        self.store.save_session(&forked)?;
        Ok(forked)
    }

    /// Executes an interactive `/probe <question>` via an isolated read-only `explore` worker
    /// without mutating the main trunk continuation or repository.
    pub async fn run_probe(
        &mut self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        approval: &dyn ApprovalHandler,
    ) -> Result<ExploreResult, HarnessError> {
        self.run_probe_with_events(question, cancel_rx, |_| {}, approval)
            .await
    }

    async fn rebuild_trunk_continuation(&mut self) -> Result<String, HarnessError> {
        self.refresh_capabilities().await;
        let mut messages = vec![text_message(
            Role::System,
            &Self::main_system_prompt_text(&self.config),
        )];
        for stored in &self.record.transcript_fallback {
            messages.push(stored_to_proto_message(stored));
        }
        let rebuilt = self
            .client
            .create_continuation(CreateContinuationRequest {
                messages,
                tools: Self::session_tools(&self.capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: self.record.session_id.clone(),
                prefill: true,
            })
            .await?;
        self.record.continuation_id = rebuilt.continuation_id.clone();
        self.record.model_id = self.capabilities.model_id.clone();
        self.record.prefix_fingerprint = Some(Self::prefix_fingerprint(
            &self.config,
            &self.capabilities,
        ));
        self.record.updated_unix_ms = now_unix_ms();
        self.last_prompt_tokens = rebuilt.consumed_tokens;
        if !self.record.transcript_fallback.is_empty() {
            self.store.save_session(&self.record)?;
        }
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        Ok(rebuilt.continuation_id)
    }

    /// Executes `/probe <question>` while streaming live worker tool events to `on_event`.
    pub async fn run_probe_with_events<F>(
        &mut self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ExploreResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        self.run_probe_steerable(question, cancel_rx, None, on_event, approval)
            .await
    }

    /// Executes `/probe <question>` with optional mid-transaction steering.
    pub async fn run_probe_steerable<F>(
        &mut self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        mut on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ExploreResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let q = question.trim().to_owned();
        if q.is_empty() {
            return Ok(ExploreResult {
                question: q,
                success: false,
                summary: "probe question must not be empty".into(),
                pins: Vec::new(),
                dropped_pins: 0,
                image_pins: Vec::new(),
                dropped_image_pins: 0,
                deleted_continuations: 0,
                formatted: "Summary: probe question must not be empty".into(),
            });
        }
        let denied = Arc::new(AtomicBool::new(false));
        let mut parent_id = self.record.continuation_id.clone();
        if let Err(ClientError::Grpc(status)) =
            self.client.get_continuation(parent_id.clone()).await
            && status.code() == tonic::Code::NotFound
        {
            let old_id = parent_id;
            parent_id = self.rebuild_trunk_continuation().await?;
            on_event(AgentEvent::Warning {
                message: format!(
                    "Server continuation {old_id} was missing; rebuilt {parent_id} from saved transcript."
                ),
            });
        }
        let mut results = self
            .execute_explore_batch(
                &parent_id,
                &[],
                vec![("probe".to_owned(), q.clone())],
                &cancel_rx,
                steer.as_ref(),
                0,
                &mut on_event,
                approval,
                denied,
            )
            .await?;
        let (_, res) = results.remove(0);
        Ok(res)
    }

    /// Executes one full user turn (including parallel `explore`, `modify`, and `race` tool loops)
    /// and updates the saved session record and turn-boundary checkpoint.
    pub async fn run_turn<F>(
        &mut self,
        user_prompt: &str,
        answer_format: AnswerFormat,
        cancel_rx: watch::Receiver<bool>,
        on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<TurnResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        self.run_turn_steerable(
            user_prompt,
            answer_format,
            cancel_rx,
            None,
            on_event,
            approval,
        )
        .await
    }

    /// Executes one user turn with optional mid-turn steering across the trunk and active workers.
    pub async fn run_turn_steerable<F>(
        &mut self,
        user_prompt: &str,
        answer_format: AnswerFormat,
        cancel_rx: watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        mut on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<TurnResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let mut pre_turn_continuation = self.record.continuation_id.clone();
        let pre_turn_tree = capture_git_tree_oid(&self.config.repo_root);
        let pre_turn_transcript_len = self.record.transcript_fallback.len();

        let checkpoint_summary: String = user_prompt.trim().chars().take(80).collect();
        if self.record.title.is_empty() && !checkpoint_summary.is_empty() {
            self.record.title = checkpoint_summary.clone();
        }
        self.record.checkpoints.push(TurnCheckpoint {
            turn_index: self.record.checkpoints.len() + 1,
            continuation_id: pre_turn_continuation.clone(),
            git_tree_oid: pre_turn_tree.clone(),
            summary: checkpoint_summary,
            created_unix_ms: now_unix_ms(),
            transcript_len: pre_turn_transcript_len,
        });

        let defer_lark_answer =
            strict_tools_enabled(&self.capabilities) && matches!(answer_format, AnswerFormat::Lark(_));
        let effective_user_prompt = if defer_lark_answer {
            user_prompt.to_owned()
        } else {
            match answer_format.prompt_instruction() {
                Some(instr) => format!("{user_prompt}\n\n{instr}"),
                None => user_prompt.to_owned(),
            }
        };
        let mut delta_messages = vec![text_message(Role::User, &effective_user_prompt)];
        let mut pending_transcript = vec![StoredMessage {
            role: "user".into(),
            text: effective_user_prompt,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
        }];

        let denied_flag = Arc::new(AtomicBool::new(false));
        let mut all_tool_cards: Vec<ToolCard> = Vec::new();
        let mut final_text = String::new();
        let mut final_reasoning = String::new();
        let mut final_finish_reason = String::new();
        let mut last_prompt_tokens: u64 = self.last_prompt_tokens;
        let mut last_reused_tokens: u64 = 0;
        let mut total_output_tokens: u64 = 0;
        let mut tool_rounds: usize = 0;
        let mut cancelled = false;
        let mut loop_breaks_used: usize = 0;
        let mut last_call_signature: Option<Vec<(String, String)>> = None;
        let mut consecutive_identical_calls: usize = 0;
        let mut rebuilt_after_not_found = false;
        let mut continue_final_message = String::new();
        let mut current_continuation_id = pre_turn_continuation.clone();
        let mut ephemeral_trunk_cont: Option<String> = None;
        let mut trunk_steer_cursor: u64 = 0;
        let supports_continue =
            self.supports_continue_final_message() && matches!(answer_format, AnswerFormat::None);
        let strict_tools_active = strict_tools_enabled(&self.capabilities);

        self.set_live_trunk_anchor(pre_turn_continuation.clone(), Vec::new());

        let loop_res: Result<(), HarnessError> = 'turn_loop: loop {
            if *cancel_rx.borrow() {
                cancelled = true;
                break Ok(());
            }
            if let Some(ref sc) = steer {
                for ts in sc.take_for_trunk(&mut trunk_steer_cursor) {
                    let msg_text = if ts.delivered_to_workers {
                        format_trunk_worker_steer_notice(&ts.text)
                    } else {
                        on_event(AgentEvent::Steered {
                            message: ts.text.clone(),
                        });
                        ts.text
                    };
                    delta_messages.push(text_message(Role::User, &msg_text));
                    pending_transcript.push(StoredMessage {
                        role: "user".into(),
                        text: msg_text,
                        reasoning: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_name: None,
                        is_error: false,
                        image_urls: Vec::new(),
                    });
                }
            }
            let require_exact_prefix =
                tool_rounds > 0 && continue_final_message.is_empty() && loop_breaks_used == 0;
            let turn_answer_constraint = if defer_lark_answer {
                None
            } else {
                answer_format.to_proto()
            };
            let step = match self
                .stream_single_turn(
                    &current_continuation_id,
                    delta_messages.clone(),
                    strict_tools_active.then(|| allowed_tool_choice(MAIN_ALLOWED_TOOLS, false)),
                    true,
                    turn_answer_constraint,
                    None,
                    continue_final_message.clone(),
                    require_exact_prefix,
                    &cancel_rx,
                    steer.as_ref().map(|s| (s, trunk_steer_cursor)),
                    &mut on_event,
                    true,
                )
                .await
            {
                Ok(step) => step,
                Err(HarnessError::Session { ref code, .. })
                    if code == "not_found"
                        && tool_rounds == 0
                        && current_continuation_id == pre_turn_continuation
                        && !rebuilt_after_not_found =>
                {
                    rebuilt_after_not_found = true;
                    let old_id = pre_turn_continuation.clone();
                    match self.rebuild_trunk_continuation().await {
                        Ok(rebuilt_id) => {
                            pre_turn_continuation = rebuilt_id.clone();
                            current_continuation_id = rebuilt_id.clone();
                            if let Some(cp) = self.record.checkpoints.last_mut() {
                                cp.continuation_id = rebuilt_id.clone();
                            }
                            on_event(AgentEvent::Warning {
                                message: format!(
                                    "Server continuation {old_id} was missing; rebuilt {rebuilt_id} from saved transcript."
                                ),
                            });
                            continue;
                        }
                        Err(err) => break Err(err),
                    }
                }
                Err(err) => break Err(err),
            };
            continue_final_message.clear();

            match step {
                SingleTurnOutcome::Cancelled => {
                    cancelled = true;
                    break Ok(());
                }
                SingleTurnOutcome::Steered => {
                    if let Some(ref sc) = steer {
                        for ts in sc.take_for_trunk(&mut trunk_steer_cursor) {
                            let msg_text = if ts.delivered_to_workers {
                                format_trunk_worker_steer_notice(&ts.text)
                            } else {
                                on_event(AgentEvent::Steered {
                                    message: ts.text.clone(),
                                });
                                ts.text
                            };
                            delta_messages.push(text_message(Role::User, &msg_text));
                            pending_transcript.push(StoredMessage {
                                role: "user".into(),
                                text: msg_text,
                                reasoning: None,
                                tool_calls: Vec::new(),
                                tool_call_id: None,
                                tool_name: None,
                                is_error: false,
                                image_urls: Vec::new(),
                            });
                        }
                    }
                    continue;
                }
                SingleTurnOutcome::LoopDetected {
                    detection,
                    clean_reasoning,
                } => {
                    if loop_breaks_used < MAX_LOOP_BREAKS_PER_TURN {
                        loop_breaks_used += 1;
                        let kept = clean_reasoning.chars().count();
                        on_event(AgentEvent::LoopBroken {
                            reason: detection.reason.clone(),
                            kept_reasoning_chars: if supports_continue { kept } else { 0 },
                        });
                        if supports_continue && kept >= MIN_KEPT_REASONING_CHARS {
                            delta_messages.push(ConversationMessage {
                                role: Role::Assistant as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::Reasoning(clean_reasoning)),
                                }],
                                phase: String::new(),
                            });
                            continue_final_message = "content".to_owned();
                        } else {
                            delta_messages.push(text_message(
                                Role::User,
                                "You entered a repetition loop. Stop repeating and give a concise direct action or final answer.",
                            ));
                        }
                        continue;
                    }
                    on_event(AgentEvent::Warning {
                        message: format!(
                            "loop detected after {} breaks ({}); ending turn",
                            MAX_LOOP_BREAKS_PER_TURN, detection.reason
                        ),
                    });
                    cancelled = true;
                    break Ok(());
                }
                SingleTurnOutcome::Completed(done) => {
                    // Any forks branching off the previous intermediate trunk continuation have
                    // already joined; delete that superseded intermediate continuation immediately
                    // so multi-round turns keep O(1) live trunk records in ContinuationStore.
                    if let Some(prev_ephemeral) = ephemeral_trunk_cont.take()
                        && prev_ephemeral != pre_turn_continuation
                        && prev_ephemeral != done.continuation_id
                    {
                        self.retire_ephemeral_continuation(prev_ephemeral).await;
                    }
                    if !done.continuation_id.is_empty()
                        && done.continuation_id != pre_turn_continuation
                    {
                        ephemeral_trunk_cont = Some(done.continuation_id.clone());
                    }
                    current_continuation_id = done.continuation_id.clone();
                    self.set_live_trunk_anchor(
                        current_continuation_id.clone(),
                        done.tool_calls.clone(),
                    );
                    last_prompt_tokens = done.prompt_tokens;
                    last_reused_tokens = done.reused_tokens;
                    total_output_tokens += done.output_tokens;
                    final_finish_reason = done.finish_reason.clone();

                    if done.tool_calls.is_empty() {
                        final_text = done.text.clone();
                        final_reasoning = done.reasoning.clone();
                        pending_transcript.push(StoredMessage {
                            role: "assistant".into(),
                            text: done.text.clone(),
                            reasoning: (!done.reasoning.is_empty()).then_some(done.reasoning),
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            tool_name: None,
                            is_error: false,
                            image_urls: Vec::new(),
                        });
                        if defer_lark_answer && !*cancel_rx.borrow() {
                            let lark_prompt =
                                answer_format.prompt_instruction().unwrap_or_default();
                            let lark_step = match self
                                .stream_single_turn(
                                    &current_continuation_id,
                                    vec![text_message(Role::User, &lark_prompt)],
                                    Some(allowed_tool_choice(&[], false)),
                                    false,
                                    answer_format.to_proto(),
                                    None,
                                    String::new(),
                                    false,
                                    &cancel_rx,
                                    steer.as_ref().map(|s| (s, trunk_steer_cursor)),
                                    &mut on_event,
                                    true,
                                )
                                .await
                            {
                                Ok(step) => step,
                                Err(err) => break 'turn_loop Err(err),
                            };
                            match lark_step {
                                SingleTurnOutcome::Completed(lark_done) => {
                            if let Some(prev_ephemeral) = ephemeral_trunk_cont.take()
                                && prev_ephemeral != pre_turn_continuation
                                && prev_ephemeral != lark_done.continuation_id
                            {
                                self.retire_ephemeral_continuation(prev_ephemeral).await;
                            }
                            if !lark_done.continuation_id.is_empty()
                                && lark_done.continuation_id != pre_turn_continuation
                            {
                                ephemeral_trunk_cont =
                                    Some(lark_done.continuation_id.clone());
                            }
                            current_continuation_id = lark_done.continuation_id;
                            self.set_live_trunk_anchor(current_continuation_id.clone(), Vec::new());
                                    last_prompt_tokens = lark_done.prompt_tokens;
                                    last_reused_tokens = lark_done.reused_tokens;
                                    total_output_tokens += lark_done.output_tokens;
                                    final_finish_reason = lark_done.finish_reason;
                                    final_text = lark_done.text.clone();
                                    final_reasoning = lark_done.reasoning.clone();
                                    pending_transcript.push(StoredMessage {
                                        role: "user".into(),
                                        text: lark_prompt,
                                        reasoning: None,
                                        tool_calls: Vec::new(),
                                        tool_call_id: None,
                                        tool_name: None,
                                        is_error: false,
                                        image_urls: Vec::new(),
                                    });
                                    pending_transcript.push(StoredMessage {
                                        role: "assistant".into(),
                                        text: lark_done.text,
                                        reasoning: (!lark_done.reasoning.is_empty())
                                            .then_some(lark_done.reasoning),
                                        tool_calls: Vec::new(),
                                        tool_call_id: None,
                                        tool_name: None,
                                        is_error: false,
                                        image_urls: Vec::new(),
                                    });
                                }
                                SingleTurnOutcome::Steered => {
                                    delta_messages = Vec::new();
                                    continue 'turn_loop;
                                }
                                SingleTurnOutcome::Cancelled
                                | SingleTurnOutcome::LoopDetected { .. } => {
                                    cancelled = true;
                                }
                            }
                        }
                        if !cancelled
                            && steer
                                .as_ref()
                                .is_some_and(|sc| sc.has_unread(trunk_steer_cursor))
                        {
                            delta_messages = Vec::new();
                            continue 'turn_loop;
                        }
                        break Ok(());
                    }

                    tool_rounds += 1;
                    pending_transcript.push(StoredMessage {
                        role: "assistant".into(),
                        text: done.text,
                        reasoning: (!done.reasoning.is_empty()).then_some(done.reasoning),
                        tool_calls: done
                            .tool_calls
                            .iter()
                            .map(|tc| StoredToolCall {
                                id: tc.id.clone(),
                                name: tc.name.clone(),
                                arguments_json: tc.arguments_json.clone(),
                            })
                            .collect(),
                        tool_call_id: None,
                        tool_name: None,
                        is_error: false,
                        image_urls: Vec::new(),
                    });

                    // Detect cross-round identical tool-call loops without imposing arbitrary
                    // round caps on distinct productive work.
                    let call_sig: Vec<(String, String)> = done
                        .tool_calls
                        .iter()
                        .map(|tc| (tc.name.clone(), tc.arguments_json.clone()))
                        .collect();
                    if last_call_signature.as_ref() == Some(&call_sig) {
                        consecutive_identical_calls += 1;
                    } else {
                        last_call_signature = Some(call_sig);
                        consecutive_identical_calls = 0;
                    }
                    if consecutive_identical_calls >= 3 {
                        on_event(AgentEvent::Warning {
                            message: "repeated identical tool calls detected across 4 consecutive trunk rounds; ending turn".into(),
                        });
                        cancelled = true;
                        break 'turn_loop Ok(());
                    }
                    if consecutive_identical_calls == 2 {
                        let mut nudge = String::from(
                            "Repeated identical tool call detected across 3 consecutive rounds. Do NOT repeat the same tool call; take a different action or emit your final answer now.",
                        );
                        if let Some(instr) = answer_format.prompt_instruction() {
                            nudge.push('\n');
                            nudge.push_str(&instr);
                        }
                        delta_messages = Vec::with_capacity(done.tool_calls.len());
                        for tc in &done.tool_calls {
                            let card = error_tool_card(tc, "Repeated tool call", nudge.clone());
                            on_event(AgentEvent::ToolResult { card: card.clone() });
                            all_tool_cards.push(card.clone());
                            delta_messages.push(ConversationMessage {
                                role: Role::Tool as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                                        id: card.call_id.clone(),
                                        name: card.name.clone(),
                                        content: card.content.clone(),
                                        is_error: true,
                                        image_urls: Vec::new(),
                                    })),
                                }],
                                phase: String::new(),
                            });
                            pending_transcript.push(StoredMessage {
                                role: "tool".into(),
                                text: card.content,
                                reasoning: None,
                                tool_calls: Vec::new(),
                                tool_call_id: Some(card.call_id),
                                tool_name: Some(card.name),
                                is_error: true,
                                image_urls: Vec::new(),
                            });
                        }
                        continue;
                    }

                    // Partition main orchestrator calls: explore -> modify -> race -> unknown.
                    let mut explore_calls: Vec<(ToolCallPart, String)> = Vec::new();
                    let mut modify_calls: Vec<(ToolCallPart, String, bool)> = Vec::new();
                    let mut race_calls: Vec<(ToolCallPart, String, Option<u32>)> = Vec::new();
                    let mut results_by_call_id: BTreeMap<String, (ToolCard, Vec<String>)> =
                        BTreeMap::new();

                    for tc in &done.tool_calls {
                        match tc.name.as_str() {
                            "explore" => match parse_explore_args(&tc.arguments_json) {
                                Ok(question) => explore_calls.push((tc.clone(), question)),
                                Err(err) => {
                                    results_by_call_id.insert(
                                        tc.id.clone(),
                                        (
                                            error_tool_card(tc, "Explore (invalid args)", err),
                                            Vec::new(),
                                        ),
                                    );
                                }
                            },
                            "modify" => match parse_modify_args(&tc.arguments_json) {
                                Ok((task, persist_all)) => {
                                    modify_calls.push((tc.clone(), task, persist_all))
                                }
                                Err(err) => {
                                    results_by_call_id.insert(
                                        tc.id.clone(),
                                        (
                                            error_tool_card(tc, "Modify (invalid args)", err),
                                            Vec::new(),
                                        ),
                                    );
                                }
                            },
                            "race" => match parse_race_args(&tc.arguments_json) {
                                Ok((task, attempts)) => {
                                    race_calls.push((tc.clone(), task, attempts))
                                }
                                Err(err) => {
                                    results_by_call_id.insert(
                                        tc.id.clone(),
                                        (
                                            error_tool_card(tc, "Race (invalid args)", err),
                                            Vec::new(),
                                        ),
                                    );
                                }
                            },
                            other => {
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        error_tool_card(
                                            tc,
                                            format!("Disallowed tool {other}"),
                                            format!(
                                                "Tool `{other}` is not callable on the main thread; open an `explore`, `modify`, or `race` transaction first."
                                            ),
                                        ),
                                        Vec::new(),
                                    ),
                                );
                            }
                        }
                    }

                    // 1. Concurrent read-only `explore` batch forked directly off `current_continuation_id`.
                    if !explore_calls.is_empty() && !*cancel_rx.borrow() {
                        let started = Instant::now();
                        let batch_inputs: Vec<(String, String)> = explore_calls
                            .iter()
                            .map(|(tc, q)| (tc.id.clone(), q.clone()))
                            .collect();
                        let batch_results = match self
                            .execute_explore_batch(
                                &current_continuation_id,
                                &done.tool_calls,
                                batch_inputs,
                                &cancel_rx,
                                steer.as_ref(),
                                trunk_steer_cursor,
                                &mut on_event,
                                approval,
                                denied_flag.clone(),
                            )
                            .await
                        {
                            Ok(res) => res,
                            Err(err) => break Err(err),
                        };
                        let elapsed = started.elapsed().as_millis() as u64;
                        for ((tc, _), (_, res)) in explore_calls.into_iter().zip(batch_results) {
                            let pin_counts = if res.image_pins.is_empty() {
                                format!("{} pins", res.pins.len())
                            } else {
                                format!(
                                    "{} pins, {} image(s)",
                                    res.pins.len(),
                                    res.image_pins.len()
                                )
                            };
                            let summary =
                                format!("{} ({pin_counts})", clamp_summary(&res.summary, 64));
                            let image_urls: Vec<String> = res
                                .image_pins
                                .into_iter()
                                .map(|img| img.data_url)
                                .collect();
                            results_by_call_id.insert(
                                tc.id.clone(),
                                (
                                    ToolCard {
                                        call_id: tc.id,
                                        name: tc.name,
                                        arguments_json: tc.arguments_json,
                                        summary,
                                        content: res.formatted,
                                        is_error: !res.success,
                                        diff: None,
                                        spill_log_path: None,
                                        elapsed_ms: elapsed,
                                    },
                                    image_urls,
                                ),
                            );
                        }
                    }

                    // If a steer arrived during an earlier batch in a mixed round, skip unstarted
                    // subsequent phases so the trunk re-evaluates with the user's steer first.
                    let steered_before_modify = steer
                        .as_ref()
                        .is_some_and(|sc| sc.has_unread(trunk_steer_cursor));

                    // 2. Concurrent `modify` batch forked directly off `current_continuation_id`.
                    if !modify_calls.is_empty() && !*cancel_rx.borrow() {
                        if steered_before_modify {
                            for (tc, _, _) in modify_calls {
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        error_tool_card(
                                            &tc,
                                            "Skipped (user steered)",
                                            "Skipped because the user sent mid-turn steering; re-evaluate after reading the user's message.".into(),
                                        ),
                                        Vec::new(),
                                    ),
                                );
                            }
                        } else if modify_calls.len() > 1
                            && modify_calls.iter().any(|(_, _, persist_all)| *persist_all)
                        {
                            for (tc, _, _) in modify_calls {
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        error_tool_card(
                                            &tc,
                                            "Modify (invalid persist_all)",
                                            "Invalid modify batch: `persist_all: true` cannot be combined with multiple `modify` calls in the same turn. Issue a single `modify(task, persist_all: true)` call to persist the full worktree (`.git/`, gitignored files, symlinks, permissions), or omit `persist_all` (false) to run parallel `modify` calls that 3-way merge eligible non-ignored source files only.".into(),
                                        ),
                                        Vec::new(),
                                    ),
                                );
                            }
                        } else {
                            let cards = match self
                                .execute_modify_batch(
                                    &current_continuation_id,
                                    &done.tool_calls,
                                    modify_calls,
                                    &cancel_rx,
                                    steer.as_ref(),
                                    trunk_steer_cursor,
                                    &mut on_event,
                                    approval,
                                    denied_flag.clone(),
                                )
                                .await
                            {
                                Ok(cards) => cards,
                                Err(err) => break Err(err),
                            };
                            for (card, image_urls) in cards {
                                results_by_call_id.insert(card.call_id.clone(), (card, image_urls));
                            }
                        }
                    }

                    // 3. Sequential `race` calls forked directly off `current_continuation_id`.
                    for (tc, task, attempts) in race_calls {
                        if *cancel_rx.borrow() {
                            break;
                        }
                        if steer
                            .as_ref()
                            .is_some_and(|sc| sc.has_unread(trunk_steer_cursor))
                        {
                            results_by_call_id.insert(
                                tc.id.clone(),
                                (
                                    error_tool_card(
                                        &tc,
                                        "Skipped (user steered)",
                                        "Skipped because the user sent mid-turn steering; re-evaluate after reading the user's message.".into(),
                                    ),
                                    Vec::new(),
                                ),
                            );
                            continue;
                        }
                        let (card, image_urls) = match self
                            .execute_race_call(
                                &current_continuation_id,
                                &done.tool_calls,
                                tc,
                                task,
                                attempts,
                                &cancel_rx,
                                steer.as_ref(),
                                trunk_steer_cursor,
                                &mut on_event,
                                approval,
                                denied_flag.clone(),
                            )
                            .await
                        {
                            Ok(pair) => pair,
                            Err(err) => break 'turn_loop Err(err),
                        };
                        results_by_call_id.insert(card.call_id.clone(), (card, image_urls));
                    }

                    if *cancel_rx.borrow() {
                        cancelled = true;
                        break Ok(());
                    }

                    // Emit tool results in original call order and feed them to the next round.
                    delta_messages = Vec::with_capacity(done.tool_calls.len());
                    for tc in &done.tool_calls {
                        let (card, image_urls) = results_by_call_id.remove(&tc.id).unwrap_or_else(
                            || {
                                (
                                    error_tool_card(tc, "Cancelled", "tool call cancelled".into()),
                                    Vec::new(),
                                )
                            },
                        );
                        if MAIN_ALLOWED_TOOLS.contains(&tc.name.as_str()) {
                            on_event(AgentEvent::ToolResult { card: card.clone() });
                            all_tool_cards.push(card.clone());
                        }
                        delta_messages.push(ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: card.call_id.clone(),
                                    name: card.name.clone(),
                                    content: card.content.clone(),
                                    is_error: card.is_error,
                                    image_urls: image_urls.clone(),
                                })),
                            }],
                            phase: String::new(),
                        });
                        pending_transcript.push(StoredMessage {
                            role: "tool".into(),
                            text: card.content,
                            reasoning: None,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(card.call_id),
                            tool_name: Some(card.name),
                            is_error: card.is_error,
                            image_urls,
                        });
                    }
                    // Any steers submitted while workers ran are drained at the top of the next
                    // `'turn_loop` iteration so both in-worker steers (with trunk notice) and
                    // late-arriving steers are appended cleanly right after the tool results.
                }
            }
        };

        if let Err(err) = loop_res {
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
            if let Some(ephemeral) = ephemeral_trunk_cont.take()
                && ephemeral != pre_turn_continuation
            {
                self.retire_ephemeral_continuation(ephemeral).await;
            }
            if capture_git_tree_oid(&self.config.repo_root) == pre_turn_tree {
                let _ = self.record.checkpoints.pop();
            } else {
                self.record.updated_unix_ms = now_unix_ms();
                let _ = self.store.save_session(&self.record);
            }
            return Err(err);
        }

        if cancelled {
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
            if let Some(ephemeral) = ephemeral_trunk_cont.take()
                && ephemeral != pre_turn_continuation
            {
                self.retire_ephemeral_continuation(ephemeral).await;
            }
            // Keep the pre-turn checkpoint on cancel only when an earlier modify/race round
            // actually altered files on disk so `/rewind` can undo those partial edits.
            if capture_git_tree_oid(&self.config.repo_root) == pre_turn_tree {
                let _ = self.record.checkpoints.pop();
            } else {
                self.record.updated_unix_ms = now_unix_ms();
                self.store.save_session(&self.record)?;
            }
        } else {
            self.record.continuation_id = current_continuation_id.clone();
            self.record.transcript_fallback.extend(pending_transcript);
            self.record.git_tree_oid = capture_git_tree_oid(&self.config.repo_root);
            self.record.updated_unix_ms = now_unix_ms();
            self.last_prompt_tokens = last_prompt_tokens;
            self.store.save_session(&self.record)?;
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());

            self.compact_if_needed(&cancel_rx, &mut on_event).await?;
        }

        Ok(TurnResult {
            text: final_text,
            reasoning: final_reasoning,
            continuation_id: self.record.continuation_id.clone(),
            finish_reason: final_finish_reason,
            prompt_tokens: last_prompt_tokens,
            reused_tokens: last_reused_tokens,
            output_tokens: total_output_tokens,
            tool_rounds,
            tool_cards: all_tool_cards,
            git_tree_oid: self.record.git_tree_oid.clone(),
            cancelled,
            denied_unsafe_action: denied_flag.load(Ordering::Acquire),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_explore_batch<F>(
        &mut self,
        parent_continuation_id: &str,
        all_turn_calls: &[ToolCallPart],
        calls: Vec<(String, String)>,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<&SteerChannel>,
        initial_steer_cursor: u64,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
        denied_flag: Arc<AtomicBool>,
    ) -> Result<Vec<(String, ExploreResult)>, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let backend_label = self.workspace_backend.kind().label().to_owned();
        let supports_continue = self.supports_continue_final_message();
        let strict_tools_active = strict_tools_enabled(&self.capabilities);
        let mut all_results = Vec::with_capacity(calls.len());

        // One batch: every call becomes its own concurrent fork off `parent_continuation_id`.
        for chunk in std::iter::once(calls.as_slice()) {
            let fork_id = format!("fork-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
            let labels: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(i, (_, q))| format!("explore {}: {}", i + 1, clamp_summary(q, 48)))
                .collect();
            on_event(AgentEvent::ForkStarted {
                fork_id: fork_id.clone(),
                kind: ForkKind::Explore,
                labels: labels.clone(),
                backend: backend_label.clone(),
            });

            let mut workspaces: Vec<BranchWorkspace> = Vec::with_capacity(chunk.len());
            for (i, _) in chunk.iter().enumerate() {
                workspaces.push(
                    self.workspace_backend
                        .create_branch(&self.config.repo_root, i as u32)?,
                );
            }

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let mut futs = FuturesUnordered::new();

            for (idx, ((call_id, question), ws)) in
                chunk.iter().zip(workspaces.iter()).enumerate()
            {
                let label = labels[idx].clone();
                let (initial_deltas, require_exact_prefix_first_turn) = if all_turn_calls.is_empty()
                {
                    (
                        vec![text_message(
                            Role::User,
                            &format!(
                                "[READ-ONLY TRANSACTION] You have ENTERED this isolated read-only worker workspace (this call opened the transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `shell`, `finish` (do NOT call `explore`, `modify`, `race`, `edit`, or `write` here; source tree mounted read-only). Call `read` or `shell` now to gather the requested facts cleanly, then call `finish(success: true, summary, pins)` alone with a rich, self-contained `summary` (exact file paths, symbols, types, function signatures, invariants, dataflow, error types, and line numbers) plus targeted pins for any exact spans requested or worth citing verbatim:\n\n{question}"
                            ),
                        )],
                        false,
                    )
                } else {
                    let explore_directive = if self.capabilities.supports_vision {
                        "[READ-ONLY TRANSACTION] You have ENTERED this isolated read-only worker workspace (the `explore` call opened this transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `view_image`, `shell`, `finish` (do NOT call `explore`, `modify`, `race`, `edit`, or `write` here; source tree mounted read-only). Call `read`, `view_image`, or `shell` now to gather the requested facts cleanly, then call `finish(success: true, summary, pins, image_pins)` alone with a rich, self-contained `summary` (exact file paths, symbols, types, function signatures, invariants, dataflow, error types, and line numbers), targeted `pins` for exact spans worth citing verbatim, and optional `image_pins` for in-repo images the main thread needs to see directly."
                    } else {
                        "[READ-ONLY TRANSACTION] You have ENTERED this isolated read-only worker workspace (the `explore` call opened this transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `shell`, `finish` (do NOT call `explore`, `modify`, `race`, `edit`, or `write` here; source tree mounted read-only). Call `read` or `shell` now to gather the requested facts cleanly, then call `finish(success: true, summary, pins)` alone with a rich, self-contained `summary` (exact file paths, symbols, types, function signatures, invariants, dataflow, error types, and line numbers) plus targeted pins for any exact spans requested or worth citing verbatim."
                    };
                    (
                        build_fork_activation_deltas(
                            all_turn_calls,
                            call_id,
                            question,
                            explore_directive,
                        ),
                        true,
                    )
                };
                let authorizer = ScreenedAuthorizer {
                    screener: &self.screener,
                    capabilities: &self.capabilities,
                    approval,
                    approval_lock: self.approval_lock.clone(),
                    allow_session: self.allow_session.clone(),
                    denied_flag: denied_flag.clone(),
                };
                let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
                let executor = ws
                    .tool_executor_readonly(self.store.logs_dir())
                    .with_max_image_bytes(max_image_bytes);
                let ctx = WorkerExecContext {
                    fork_id: fork_id.clone(),
                    worker_index: idx as u32,
                    label,
                    scope_brief: clamp_summary(question, 200),
                    kind: ForkKind::Explore,
                    parent_continuation_id: parent_continuation_id.to_owned(),
                    initial_deltas,
                    allowed_tools: explore_allowed_tools(&self.capabilities),
                    strict_tools_active,
                    require_exact_prefix_first_turn,
                    supports_continue_final_message: supports_continue,
                    sampling: None,
                    client: self.client.clone(),
                    cancel_rx: cancel_rx.clone(),
                    steer: steer.cloned(),
                    initial_steer_cursor,
                    event_tx: ev_tx.clone(),
                };
                let cid = call_id.clone();
                let q = question.clone();
                futs.push(async move {
                    let out = run_single_worker(ctx, executor, authorizer).await;
                    (idx, cid, q, out)
                });
            }
            drop(ev_tx);

            let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
            let mut indexed: Vec<Option<(String, ExploreResult)>> = vec![None; chunk.len()];
            let mut succeeded = 0usize;
            loop {
                tokio::select! {
                    Some(ev) = ev_rx.recv() => {
                        on_event(ev);
                    }
                    Some((idx, call_id, question, outcome)) = futs.next() => {
                        let (success, summary, raw_pins, raw_image_pins, deleted) = match outcome {
                            WorkerRunOutcome::Finished(done) => (
                                done.ret.success,
                                done.ret.summary,
                                done.ret.pins,
                                done.ret.image_pins,
                                done.deleted_continuations,
                            ),
                            WorkerRunOutcome::Cancelled { deleted_continuations } => (
                                false,
                                "cancelled".to_owned(),
                                Vec::new(),
                                Vec::new(),
                                deleted_continuations,
                            ),
                            WorkerRunOutcome::Failed { message, deleted_continuations } => (
                                false,
                                format!("worker error: {message}"),
                                Vec::new(),
                                Vec::new(),
                                deleted_continuations,
                            ),
                        };
                        if success {
                            succeeded += 1;
                        }
                        let hydrated = hydrate_pins(&self.config.repo_root, &raw_pins);
                        let hydrated_images = if self.capabilities.supports_vision {
                            hydrate_image_pins(&self.config.repo_root, &raw_image_pins, max_image_bytes)
                        } else {
                            Default::default()
                        };
                        let formatted = format_explore_output_with_images(
                            success,
                            &summary,
                            &hydrated.pins,
                            hydrated.dropped,
                            &hydrated_images.pins,
                            hydrated_images.dropped,
                        );
                        indexed[idx] = Some((
                            call_id,
                            ExploreResult {
                                question,
                                success,
                                summary,
                                pins: hydrated.pins,
                                dropped_pins: hydrated.dropped,
                                image_pins: hydrated_images.pins,
                                dropped_image_pins: hydrated_images.dropped,
                                deleted_continuations: deleted,
                                formatted,
                            },
                        ));
                    }
                    else => break,
                }
            }
            while let Ok(ev) = ev_rx.try_recv() {
                on_event(ev);
            }
            drop(futs);
            drop(workspaces);

            let mut batch_summary_parts = Vec::new();
            for item in indexed.into_iter().flatten() {
                batch_summary_parts.push(clamp_summary(&item.1.summary, 80));
                all_results.push(item);
            }
            let fork_summary = if *cancel_rx.borrow() {
                "cancelled".to_owned()
            } else {
                batch_summary_parts.join(" | ")
            };
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind: ForkKind::Explore,
                succeeded: if *cancel_rx.borrow() { 0 } else { succeeded },
                total: chunk.len(),
                winner_index: None,
                conflicts: Vec::new(),
                summary: fork_summary,
            });
        }

        Ok(all_results)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_modify_batch<F>(
        &mut self,
        parent_continuation_id: &str,
        all_turn_calls: &[ToolCallPart],
        calls: Vec<(ToolCallPart, String, bool)>,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<&SteerChannel>,
        initial_steer_cursor: u64,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
        denied_flag: Arc<AtomicBool>,
    ) -> Result<Vec<(ToolCard, Vec<String>)>, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let supports_continue = self.supports_continue_final_message();
        let strict_tools_active = strict_tools_enabled(&self.capabilities);
        let mut all_cards = Vec::with_capacity(calls.len());

        // One batch: every call becomes its own concurrent fork off `parent_continuation_id`.
        for chunk in std::iter::once(calls.as_slice()) {
            let started = Instant::now();
            let fork_id = format!("fork-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
            let labels: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(i, (_, t, _))| format!("task {}: {}", i + 1, clamp_summary(t, 48)))
                .collect();
            let merge_labels: Vec<String> =
                (0..chunk.len()).map(|i| format!("task {}", i + 1)).collect();

            let mut workspaces: Vec<BranchWorkspace> = Vec::with_capacity(chunk.len());
            for (i, _) in chunk.iter().enumerate() {
                workspaces.push(
                    self.workspace_backend
                        .create_branch(&self.config.repo_root, i as u32)?,
                );
            }
            let backend_label = workspaces
                .first()
                .map(|w| w.backend_kind().label().to_owned())
                .unwrap_or_else(|| self.workspace_backend.kind().label().to_owned());

            on_event(AgentEvent::ForkStarted {
                fork_id: fork_id.clone(),
                kind: ForkKind::Modify,
                labels: labels.clone(),
                backend: backend_label,
            });

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let mut futs = FuturesUnordered::new();

            for (idx, ((tc, task, _), ws)) in chunk.iter().zip(workspaces.iter()).enumerate() {
                let label = labels[idx].clone();
                let modify_directive = if self.capabilities.supports_vision {
                    "[EDIT TRANSACTION] You have ENTERED this isolated copy-on-write edit worker workspace (the `modify` call opened this transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `view_image`, `edit`, `write`, `shell`, `finish` (do NOT call `explore`, `modify`, or `race` here). Call `read`/`view_image`/`shell`/`edit`/`write` now to inspect any full source files or images you need, work out and apply exact edits, verify with required tests and lints, and call `finish(success, summary, pins, image_pins)` alone with `success: true`, a concise summary of changes/APIs/test outcomes, empty `pins` unless specific lines need main-thread attention, and optional `image_pins` only for final in-repo images the main thread needs to see directly."
                } else {
                    "[EDIT TRANSACTION] You have ENTERED this isolated copy-on-write edit worker workspace (the `modify` call opened this transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `edit`, `write`, `shell`, `finish` (do NOT call `explore`, `modify`, or `race` here). Call `read`/`shell`/`edit`/`write` now to inspect any full source files you need, work out and apply exact edits, verify with required tests and lints, and call `finish(success, summary, pins)` alone with `success: true`, a concise summary of changes/APIs/test outcomes, and empty `pins` unless specific lines need main-thread attention."
                };
                let initial_deltas = build_fork_activation_deltas(
                    all_turn_calls,
                    &tc.id,
                    task,
                    modify_directive,
                );
                let authorizer = ScreenedAuthorizer {
                    screener: &self.screener,
                    capabilities: &self.capabilities,
                    approval,
                    approval_lock: self.approval_lock.clone(),
                    allow_session: self.allow_session.clone(),
                    denied_flag: denied_flag.clone(),
                };
                let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
                let executor = ws
                    .tool_executor(self.store.logs_dir())
                    .with_max_image_bytes(max_image_bytes);
                let ctx = WorkerExecContext {
                    fork_id: fork_id.clone(),
                    worker_index: idx as u32,
                    label,
                    scope_brief: clamp_summary(task, 200),
                    kind: ForkKind::Modify,
                    parent_continuation_id: parent_continuation_id.to_owned(),
                    initial_deltas,
                    allowed_tools: modify_allowed_tools(&self.capabilities),
                    strict_tools_active,
                    require_exact_prefix_first_turn: true,
                    supports_continue_final_message: supports_continue,
                    sampling: None,
                    client: self.client.clone(),
                    cancel_rx: cancel_rx.clone(),
                    steer: steer.cloned(),
                    initial_steer_cursor,
                    event_tx: ev_tx.clone(),
                };
                futs.push(async move {
                    let out = run_single_worker(ctx, executor, authorizer).await;
                    (idx, out)
                });
            }
            drop(ev_tx);

            let mut outcomes: Vec<Option<WorkerRunOutcome>> = (0..chunk.len()).map(|_| None).collect();
            loop {
                tokio::select! {
                    Some(ev) = ev_rx.recv() => {
                        on_event(ev);
                    }
                    Some((idx, out)) = futs.next() => {
                        outcomes[idx] = Some(out);
                    }
                    else => break,
                }
            }
            while let Ok(ev) = ev_rx.try_recv() {
                on_event(ev);
            }
            drop(futs);

            // Atomic transactional rollback on cancel: drop every uncommitted CoW overlay without
            // merging any sibling edits that happened to finish before cancel arrived.
            if *cancel_rx.borrow() {
                drop(workspaces);
                on_event(AgentEvent::ForkCompleted {
                    fork_id,
                    kind: ForkKind::Modify,
                    succeeded: 0,
                    total: chunk.len(),
                    winner_index: None,
                    conflicts: Vec::new(),
                    summary: "cancelled (uncommitted edits discarded)".into(),
                });
                return Ok(all_cards);
            }

            // AND-join: merge ONLY workspaces whose worker reported `success == true`.
            let mut successful_indices: Vec<usize> = Vec::new();
            let mut parsed_workers: Vec<(bool, String, Vec<CodePin>, Vec<ImagePin>)> =
                Vec::with_capacity(chunk.len());
            for (idx, out_opt) in outcomes.into_iter().enumerate() {
                let (success, summary, pins, image_pins) = match out_opt {
                    Some(WorkerRunOutcome::Finished(done)) => (
                        done.ret.success,
                        done.ret.summary,
                        done.ret.pins,
                        done.ret.image_pins,
                    ),
                    Some(WorkerRunOutcome::Cancelled { .. }) => {
                        (false, "cancelled".to_owned(), Vec::new(), Vec::new())
                    }
                    Some(WorkerRunOutcome::Failed { message, .. }) => (
                        false,
                        format!("worker error: {message}"),
                        Vec::new(),
                        Vec::new(),
                    ),
                    None => (
                        false,
                        "worker exited without result".to_owned(),
                        Vec::new(),
                        Vec::new(),
                    ),
                };
                if success {
                    successful_indices.push(idx);
                }
                parsed_workers.push((success, summary, pins, image_pins));
            }

            let persist_all = chunk.len() == 1 && chunk[0].2;
            let merge_inputs: Vec<(String, &BranchWorkspace)> = successful_indices
                .iter()
                .map(|&idx| (merge_labels[idx].clone(), &workspaces[idx]))
                .collect();
            let merged =
                merge_workspaces_into_repo(&self.config.repo_root, &merge_inputs, persist_all)?;
            let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
            // Hydrate image pins before dropping overlays so gitignored screenshot outputs
            // (e.g. `tests/shots/*.png`) expand cleanly without needing tracked files.
            let hydrated_images_by_worker: Vec<_> = parsed_workers
                .iter()
                .enumerate()
                .map(|(idx, (_, _, _, raw_image_pins))| {
                    if self.capabilities.supports_vision {
                        hydrate_image_pins_in_workspace(
                            &self.config.repo_root,
                            Some(workspaces[idx].upper_dir()),
                            raw_image_pins,
                            max_image_bytes,
                        )
                    } else {
                        Default::default()
                    }
                })
                .collect();
            drop(workspaces);

            for path in &merged.modified_paths {
                self.touched_files.insert(path.clone());
            }

            let diff_section = format_diff_section(&merged.diff);
            let conflict_pins = hydrate_conflict_pins(&self.config.repo_root, &merged.conflicts);
            let conflicts_section = format_conflicts_section(&merged.conflicts, &conflict_pins);
            let conflict_paths: Vec<String> = merged
                .conflicts
                .iter()
                .map(|c| c.rel_path.clone())
                .collect();

            let elapsed = started.elapsed().as_millis() as u64;
            let primary_success_idx = successful_indices.first().copied();

            for (idx, ((tc, _, _), ((success, summary, raw_pins, _), hydrated_images))) in chunk
                .iter()
                .zip(parsed_workers.into_iter().zip(hydrated_images_by_worker))
                .enumerate()
            {
                let hydrated = hydrate_pins(&self.config.repo_root, &raw_pins);
                let mut content = format!("success: {success}\nSummary: {}", summary.trim());
                content.push_str(&format_pins_block(&hydrated.pins, hydrated.dropped));
                content.push_str(&format_image_pins_block(
                    &hydrated_images.pins,
                    hydrated_images.dropped,
                ));

                if success {
                    if primary_success_idx == Some(idx) {
                        content.push_str(&diff_section);
                        content.push_str(&conflicts_section);
                        if persist_all {
                            if merged.git_promoted {
                                content.push_str(
                                    "\n\nApplied full CoW worktree as-is (persist_all=true), including .git/ metadata.",
                                );
                            } else {
                                content.push_str(
                                    "\n\nApplied full CoW worktree as-is (persist_all=true).",
                                );
                            }
                        }
                        if let Some(warn) = &merged.git_discarded_warning {
                            content.push_str(&format!("\n\nWarning: {warn}"));
                        }
                    } else if !merged.modified_paths.is_empty() {
                        content.push_str(&format!(
                            "\n\n[merged together with sibling modify task(s); changed files: {}]",
                            merged.modified_paths.join(", ")
                        ));
                    }
                } else {
                    content.push_str("\n\n[worker reported failure; 0 file changes were applied to the repository]");
                }

                let card_summary = if !success {
                    format!("failed: {}", clamp_summary(&summary, 56))
                } else if !conflict_paths.is_empty() {
                    format!(
                        "{} (merged with {} conflict(s))",
                        clamp_summary(&summary, 44),
                        conflict_paths.len()
                    )
                } else if primary_success_idx == Some(idx) && !merged.diff.is_empty() {
                    format!(
                        "{} (+{} -{})",
                        clamp_summary(&summary, 48),
                        merged.diff.total_added,
                        merged.diff.total_removed
                    )
                } else {
                    clamp_summary(&summary, 64)
                };
                let image_urls: Vec<String> = hydrated_images
                    .pins
                    .into_iter()
                    .map(|img| img.data_url)
                    .collect();

                all_cards.push((
                    ToolCard {
                        call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments_json: tc.arguments_json.clone(),
                        summary: card_summary,
                        content,
                        is_error: !success,
                        diff: (primary_success_idx == Some(idx) && !merged.diff.is_empty())
                            .then(|| merged.diff.combined_diff.clone()),
                        spill_log_path: None,
                        elapsed_ms: elapsed,
                    },
                    image_urls,
                ));
            }

            let fork_summary = if !conflict_paths.is_empty() {
                format!(
                    "merged {}/{} tasks (+{} -{}, conflicts: {})",
                    successful_indices.len(),
                    chunk.len(),
                    merged.diff.total_added,
                    merged.diff.total_removed,
                    conflict_paths.join(", ")
                )
            } else {
                format!(
                    "merged {}/{} tasks (+{} -{})",
                    successful_indices.len(),
                    chunk.len(),
                    merged.diff.total_added,
                    merged.diff.total_removed
                )
            };
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind: ForkKind::Modify,
                succeeded: successful_indices.len(),
                total: chunk.len(),
                winner_index: None,
                conflicts: conflict_paths,
                summary: fork_summary,
            });
        }

        Ok(all_cards)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_race_call<F>(
        &mut self,
        parent_continuation_id: &str,
        all_turn_calls: &[ToolCallPart],
        tc: ToolCallPart,
        task: String,
        requested_attempts: Option<u32>,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<&SteerChannel>,
        initial_steer_cursor: u64,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
        denied_flag: Arc<AtomicBool>,
    ) -> Result<(ToolCard, Vec<String>), HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let started = Instant::now();
        let supports_continue = self.supports_continue_final_message();
        let strict_tools_active = strict_tools_enabled(&self.capabilities);

        let max_conc = self.capabilities.max_concurrency.max(1);
        let attempts = if max_conc <= 1 {
            1
        } else {
            requested_attempts
                .unwrap_or(DEFAULT_RACE_ATTEMPTS)
                .min(max_conc)
        } as usize;

        let fork_id = format!("fork-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
        let labels: Vec<String> = (0..attempts)
            .map(|i| format!("attempt {}: {}", i + 1, clamp_summary(&task, 44)))
            .collect();

        let mut workspaces: Vec<BranchWorkspace> = Vec::with_capacity(attempts);
        for i in 0..attempts {
            workspaces.push(
                self.workspace_backend
                    .create_branch(&self.config.repo_root, i as u32)?,
            );
        }
        let backend_label = workspaces
            .first()
            .map(|w| w.backend_kind().label().to_owned())
            .unwrap_or_else(|| self.workspace_backend.kind().label().to_owned());

        on_event(AgentEvent::ForkStarted {
            fork_id: fork_id.clone(),
            kind: ForkKind::Race,
            labels: labels.clone(),
            backend: backend_label,
        });

        let (race_cancel_tx, race_cancel_rx) = watch::channel(*cancel_rx.borrow());
        let mut outer_cancel = cancel_rx.clone();
        let forward_cancel_tx = race_cancel_tx.clone();
        let cancel_bridge = tokio::spawn(async move {
            loop {
                if *outer_cancel.borrow() {
                    let _ = forward_cancel_tx.send(true);
                    break;
                }
                if outer_cancel.changed().await.is_err() {
                    break;
                }
            }
        });

        let base_seed = now_unix_ms() ^ (FORK_SEQ.load(Ordering::Relaxed).wrapping_mul(0x9E37_79B9));
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
        let mut futs = FuturesUnordered::new();

        for (idx, ws) in workspaces.iter().enumerate() {
            let sampling = if idx == 0 {
                None
            } else {
                Some(SamplingConfig {
                    seed: Some(base_seed.wrapping_add(idx as u64)),
                    temperature: Some(0.4 + 0.1 * ((idx - 1) as f64)),
                    top_p: None,
                    min_p: None,
                    top_k: None,
                    repetition_penalty: None,
                    presence_penalty: None,
                    frequency_penalty: None,
                })
            };
            let authorizer = ScreenedAuthorizer {
                screener: &self.screener,
                capabilities: &self.capabilities,
                approval,
                approval_lock: self.approval_lock.clone(),
                allow_session: self.allow_session.clone(),
                denied_flag: denied_flag.clone(),
            };
            let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
            let executor = ws
                .tool_executor(self.store.logs_dir())
                .with_max_image_bytes(max_image_bytes);
            let directive = if self.capabilities.supports_vision {
                format!(
                    "[SPECULATIVE TRANSACTION attempt {} of {}] You have ENTERED attempt {} of {} parallel copy-on-write edit worker workspaces (the `race` call opened this transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `view_image`, `edit`, `write`, `shell`, `finish` (do NOT call `explore`, `modify`, or `race` here). Call `read`/`view_image`/`shell`/`edit`/`write` now to inspect any full source files or images you need, work out and apply exact edits, verify with required tests and lints, and call `finish(success, summary, pins, image_pins)` alone with `success: true`, a concise summary of changes/APIs/test outcomes, empty `pins`, and optional `image_pins` to commit and abort the other attempts.",
                    idx + 1,
                    attempts,
                    idx + 1,
                    attempts
                )
            } else {
                format!(
                    "[SPECULATIVE TRANSACTION attempt {} of {}] You have ENTERED attempt {} of {} parallel copy-on-write edit worker workspaces (the `race` call opened this transaction for YOU to execute; it did NOT fail or return empty). Callable tools right now: `read`, `edit`, `write`, `shell`, `finish` (do NOT call `explore`, `modify`, or `race` here). Call `read`/`shell`/`edit`/`write` now to inspect any full source files you need, work out and apply exact edits, verify with required tests and lints, and call `finish(success, summary, pins)` alone with `success: true`, a concise summary of changes/APIs/test outcomes, and empty `pins` to commit and abort the other attempts.",
                    idx + 1,
                    attempts,
                    idx + 1,
                    attempts
                )
            };
            let initial_deltas =
                build_fork_activation_deltas(all_turn_calls, &tc.id, &task, &directive);
            let ctx = WorkerExecContext {
                fork_id: fork_id.clone(),
                worker_index: idx as u32,
                label: labels[idx].clone(),
                scope_brief: clamp_summary(&task, 200),
                kind: ForkKind::Race,
                parent_continuation_id: parent_continuation_id.to_owned(),
                initial_deltas,
                allowed_tools: modify_allowed_tools(&self.capabilities),
                strict_tools_active,
                require_exact_prefix_first_turn: true,
                supports_continue_final_message: supports_continue,
                sampling,
                client: self.client.clone(),
                cancel_rx: race_cancel_rx.clone(),
                steer: steer.cloned(),
                initial_steer_cursor,
                event_tx: ev_tx.clone(),
            };
            futs.push(async move {
                let out = run_single_worker(ctx, executor, authorizer).await;
                (idx, out)
            });
        }
        drop(ev_tx);

        // OR-join: first attempt reporting `success == true` immediately cancels all siblings.
        let mut winner: Option<(usize, WorkerFinished)> = None;
        let mut failures: Vec<(usize, String, Vec<CodePin>)> = Vec::new();
        // Attempts cancelled by the OR-join; they carry no summary of their own.
        let mut cancelled: Vec<usize> = Vec::new();
        loop {
            tokio::select! {
                Some(ev) = ev_rx.recv() => {
                    on_event(ev);
                }
                Some((idx, outcome)) = futs.next() => {
                    match outcome {
                        WorkerRunOutcome::Finished(done) if done.ret.success => {
                            if winner.is_none() {
                                winner = Some((idx, done));
                                let _ = race_cancel_tx.send(true);
                            }
                        }
                        WorkerRunOutcome::Finished(done) => {
                            failures.push((idx, done.ret.summary, done.ret.pins));
                        }
                        WorkerRunOutcome::Failed { message, .. } => {
                            failures.push((idx, format!("worker error: {message}"), Vec::new()));
                        }
                        WorkerRunOutcome::Cancelled { .. } => {
                            cancelled.push(idx);
                        }
                    }
                }
                else => break,
            }
        }
        while let Ok(ev) = ev_rx.try_recv() {
            on_event(ev);
        }
        drop(futs);
        cancel_bridge.abort();

        let elapsed = started.elapsed().as_millis() as u64;
        if *cancel_rx.borrow() {
            drop(workspaces);
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind: ForkKind::Race,
                succeeded: 0,
                total: attempts,
                winner_index: None,
                conflicts: Vec::new(),
                summary: "cancelled (uncommitted edits discarded)".into(),
            });
            return Ok((
                ToolCard {
                    call_id: tc.id,
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                    summary: "cancelled (repo untouched)".into(),
                    content: "cancelled; uncommitted edits were discarded".into(),
                    is_error: true,
                    diff: None,
                    spill_log_path: None,
                    elapsed_ms: elapsed,
                },
                Vec::new(),
            ));
        }
        let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
        if let Some((winner_idx, done)) = winner {
            let diff = workspaces[winner_idx].promote_to_repo()?;
            let hydrated_images = if self.capabilities.supports_vision {
                hydrate_image_pins_in_workspace(
                    &self.config.repo_root,
                    Some(workspaces[winner_idx].upper_dir()),
                    &done.ret.image_pins,
                    max_image_bytes,
                )
            } else {
                Default::default()
            };
            drop(workspaces);
            for file in &diff.files {
                self.touched_files.insert(file.rel_path.clone());
            }

            let hydrated = hydrate_pins(&self.config.repo_root, &done.ret.pins);
            let diff_section = format_diff_section(&diff);
            let mut content = format!(
                "success: true\nWinner: attempt {} of {}\nSummary: {}",
                winner_idx + 1,
                attempts,
                done.ret.summary.trim()
            );
            content.push_str(&format_pins_block(&hydrated.pins, hydrated.dropped));
            content.push_str(&format_image_pins_block(
                &hydrated_images.pins,
                hydrated_images.dropped,
            ));
            content.push_str(&diff_section);
            // Negative evidence: why the other attempts lost, so the trunk does not
            // re-try the same dead end. Loser pins are not hydrated on this path.
            let mut losers: Vec<(usize, String)> = failures
                .iter()
                .map(|(idx, summary, _)| (*idx, summary.trim().to_owned()))
                .collect();
            for idx in &cancelled {
                losers.push((*idx, "cancelled when the winner succeeded".to_owned()));
            }
            losers.sort_by_key(|(idx, _)| *idx);
            let loser_section = if losers.is_empty() {
                String::new()
            } else {
                let mut section =
                    String::from("\nOther attempts (no changes applied to the repository):");
                for (idx, summary) in &losers {
                    section.push_str(&format!("\n- attempt {}: {summary}", idx + 1));
                }
                section
            };
            content.push_str(&loser_section);

            let card_summary = format!(
                "attempt {} won (+{} -{}): {}",
                winner_idx + 1,
                diff.total_added,
                diff.total_removed,
                clamp_summary(&done.ret.summary, 44)
            );
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind: ForkKind::Race,
                succeeded: 1,
                total: attempts,
                winner_index: Some(winner_idx as u32),
                conflicts: Vec::new(),
                summary: card_summary.clone(),
            });
            let image_urls: Vec<String> = hydrated_images
                .pins
                .into_iter()
                .map(|img| img.data_url)
                .collect();

            Ok((
                ToolCard {
                    call_id: tc.id,
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                    summary: card_summary,
                    content,
                    is_error: false,
                    diff: (!diff.is_empty()).then_some(diff.combined_diff),
                    spill_log_path: None,
                    elapsed_ms: elapsed,
                },
                image_urls,
            ))
        } else {
            drop(workspaces);
            failures.sort_by_key(|(idx, _, _)| *idx);
            let mut content = format!(
                "success: false\nAll {attempts} race attempt(s) failed; repository was left untouched."
            );
            let mut all_pins = Vec::new();
            for (idx, summary, pins) in &failures {
                content.push_str(&format!("\n- attempt {}: {}", idx + 1, summary.trim()));
                all_pins.extend(pins.iter().cloned());
            }
            let hydrated = hydrate_pins(&self.config.repo_root, &all_pins);
            content.push_str(&format_pins_block(&hydrated.pins, hydrated.dropped));

            let card_summary = format!("all {attempts} attempts failed (repo untouched)");
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind: ForkKind::Race,
                succeeded: 0,
                total: attempts,
                winner_index: None,
                conflicts: Vec::new(),
                summary: card_summary.clone(),
            });
            Ok((
                ToolCard {
                    call_id: tc.id,
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                    summary: card_summary,
                    content,
                    is_error: true,
                    diff: None,
                    spill_log_path: None,
                    elapsed_ms: elapsed,
                },
                Vec::new(),
            ))
        }
    }

    async fn compact_if_needed<F>(
        &mut self,
        cancel_rx: &watch::Receiver<bool>,
        on_event: &mut F,
    ) -> Result<(), HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let max_len = self.capabilities.max_model_len as f64;
        if max_len <= 0.0 || self.config.compaction_threshold <= 0.0 {
            return Ok(());
        }
        let ratio = (self.last_prompt_tokens as f64) / max_len;
        if ratio < self.config.compaction_threshold {
            return Ok(());
        }
        let before_tokens = self.last_prompt_tokens;
        let schema_json = build_compaction_schema(&self.touched_files);
        let compaction_prompt = format!(
            "Summarize our session so far so a fresh continuation can resume without losing work.\n\n\
[OUTPUT FORMAT] Respond ONLY with a JSON value matching this exact JSON Schema (no Markdown fences or surrounding prose):\n{schema_json}"
        );
        let strict_tools_active = strict_tools_enabled(&self.capabilities);
        let constraint =
            strict_tools_active.then(|| build_compaction_answer_constraint(&self.touched_files));
        let outcome = self
            .stream_single_turn(
                &self.record.continuation_id.clone(),
                vec![text_message(Role::User, &compaction_prompt)],
                strict_tools_active.then(|| allowed_tool_choice(&[], false)),
                false,
                constraint,
                None,
                String::new(),
                false,
                cancel_rx,
                None,
                &mut |_| {},
                false,
            )
            .await?;

        let SingleTurnOutcome::Completed(done) = outcome else {
            return Ok(());
        };
        let handoff = format_compaction_handoff(&done.text, &self.touched_files);
        let _ = self.client.delete_continuation(done.continuation_id).await;

        let fresh = self
            .client
            .create_continuation(CreateContinuationRequest {
                messages: vec![
                    text_message(Role::System, &Self::main_system_prompt_text(&self.config)),
                    text_message(Role::User, &handoff),
                ],
                tools: Self::session_tools(&self.capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: self.record.session_id.clone(),
                prefill: true,
            })
            .await?;

        self.record.continuation_id = fresh.continuation_id;
        self.record.model_id = self.capabilities.model_id.clone();
        self.record.prefix_fingerprint = Some(Self::prefix_fingerprint(
            &self.config,
            &self.capabilities,
        ));
        self.record.transcript_fallback = vec![StoredMessage {
            role: "user".into(),
            text: handoff,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
        }];
        self.record.updated_unix_ms = now_unix_ms();
        self.last_prompt_tokens = fresh.consumed_tokens;
        self.store.save_session(&self.record)?;
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());

        on_event(AgentEvent::ContextCompacted {
            before_tokens,
            after_tokens: fresh.consumed_tokens,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_single_turn<F>(
        &self,
        parent_continuation_id: &str,
        delta_messages: Vec<ConversationMessage>,
        tool_choice: Option<ToolChoice>,
        parallel_tool_calls: bool,
        answer_constraint: Option<AnswerConstraint>,
        sampling: Option<SamplingConfig>,
        continue_final_message: String,
        require_exact_prefix: bool,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<(&SteerChannel, u64)>,
        on_event: &mut F,
        emit_events: bool,
    ) -> Result<SingleTurnOutcome, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let (tx, rx) = mpsc::channel::<SessionClientEvent>(8);
        let start = StartTurn {
            parent_continuation_id: parent_continuation_id.to_owned(),
            delta_messages,
            tools: Vec::new(),
            tool_choice,
            parallel_tool_calls,
            answer_constraint,
            sampling,
            core_parameters: BTreeMap::new().into_iter().collect(),
            cache_salt: String::new(),
            continue_final_message,
            max_output_tokens: None,
            thinking_token_budget: None,
            require_exact_prefix,
        };
        tx.send(SessionClientEvent {
            event: Some(session_client_event::Event::Start(start)),
        })
        .await
        .map_err(|_| HarnessError::StreamClosedEarly)?;
        let mut server_stream = self.client.session(ReceiverStream::new(rx)).await?;

        let mut cancel_watch = cancel_rx.clone();
        let mut loop_guard = LoopGuard::new();
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut parent_prefix_tokens: u64 = 0;
        let mut pending_calls: BTreeMap<u32, PendingToolCall> = BTreeMap::new();
        let mut completed_calls: Vec<(u32, ToolCallPart)> = Vec::new();

        loop {
            let next_msg = tokio::select! {
                biased;
                _ = async {
                    while !*cancel_watch.borrow() {
                        if cancel_watch.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    }
                } => {
                    let _ = tx.send(SessionClientEvent {
                        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                    }).await;
                    drop(tx);
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(50),
                        server_stream.message(),
                    ).await;
                    return Ok(SingleTurnOutcome::Cancelled);
                }
                _ = async {
                    match steer {
                        Some((sc, cursor)) => sc.wait_for_steer(cursor).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    let _ = tx.send(SessionClientEvent {
                        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                    }).await;
                    drop(tx);
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(50),
                        server_stream.message(),
                    ).await;
                    return Ok(SingleTurnOutcome::Steered);
                }
                msg = server_stream.message() => msg.map_err(ClientError::Grpc)?,
            };

            let Some(msg) = next_msg else {
                return Err(HarnessError::StreamClosedEarly);
            };
            let Some(ev) = msg.event else {
                continue;
            };
            match ev {
                session_server_event::Event::Started(s) => {
                    parent_prefix_tokens = s.parent_prefix_tokens;
                    if emit_events {
                        on_event(AgentEvent::TurnStarted {
                            turn_id: s.turn_id,
                            prompt_tokens: s.prompt_tokens,
                            reused_tokens: s.reused_tokens,
                            parent_prefix_tokens: s.parent_prefix_tokens,
                            speculative_grammar_active: s.speculative_grammar_active,
                        });
                    }
                }
                session_server_event::Event::ReasoningDelta(r) => {
                    reasoning.push_str(&r.text);
                    if emit_events {
                        on_event(AgentEvent::ReasoningDelta {
                            text: r.text.clone(),
                        });
                    }
                    if let Some(detection) = loop_guard.push_reasoning(&r.text) {
                        let _ = tx
                            .send(SessionClientEvent {
                                event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                            })
                            .await;
                        let clean_reasoning = detection.pre_loop_prefix.clone();
                        return Ok(SingleTurnOutcome::LoopDetected {
                            detection,
                            clean_reasoning,
                        });
                    }
                }
                session_server_event::Event::TextDelta(t) => {
                    text.push_str(&t.text);
                    if emit_events {
                        on_event(AgentEvent::TextDelta {
                            text: t.text.clone(),
                        });
                    }
                    if let Some(detection) = loop_guard.push_text(&t.text) {
                        let _ = tx
                            .send(SessionClientEvent {
                                event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                            })
                            .await;
                        let clean_reasoning = loop_guard.reasoning().to_owned();
                        return Ok(SingleTurnOutcome::LoopDetected {
                            detection,
                            clean_reasoning,
                        });
                    }
                }
                session_server_event::Event::ToolCallDelta(tc) => {
                    let entry = pending_calls.entry(tc.call_index).or_default();
                    if !tc.id.is_empty() {
                        entry.id = tc.id.clone();
                    }
                    if !tc.name.is_empty() {
                        entry.name = tc.name.clone();
                    }
                    if !tc.arguments_delta.is_empty() {
                        entry.arguments.push_str(&tc.arguments_delta);
                        if let Some(detection) = loop_guard.push_tool_args(
                            tc.call_index,
                            &entry.name,
                            &tc.arguments_delta,
                        ) {
                            let _ = tx
                                .send(SessionClientEvent {
                                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                                })
                                .await;
                            let clean_reasoning = loop_guard.reasoning().to_owned();
                            return Ok(SingleTurnOutcome::LoopDetected {
                                detection,
                                clean_reasoning,
                            });
                        }
                    }
                    if tc.completed {
                        let args = if !tc.arguments_json.is_empty() {
                            tc.arguments_json.clone()
                        } else {
                            entry.arguments.clone()
                        };
                        let id = if !entry.id.is_empty() {
                            entry.id.clone()
                        } else {
                            format!("call-{}", tc.call_index)
                        };
                        let name = entry.name.clone();
                        if emit_events && MAIN_ALLOWED_TOOLS.contains(&name.as_str()) {
                            on_event(AgentEvent::ToolCall {
                                call_id: id.clone(),
                                name: name.clone(),
                                arguments_json: args.clone(),
                            });
                        }
                        completed_calls.push((
                            tc.call_index,
                            ToolCallPart {
                                id,
                                name,
                                arguments_json: args,
                            },
                        ));
                    }
                }
                session_server_event::Event::Completed(done) => {
                    let cont_id = done
                        .continuation
                        .as_ref()
                        .map(|c| c.continuation_id.clone())
                        .unwrap_or_default();
                    if emit_events {
                        on_event(AgentEvent::TurnCompleted {
                            continuation_id: cont_id.clone(),
                            finish_reason: done.finish_reason.clone(),
                            prompt_tokens: done.prompt_tokens,
                            reused_tokens: done.reused_tokens,
                            output_tokens: done.output_tokens,
                            ttft_ms: done.ttft_ms,
                            elapsed_ms: done.elapsed_ms,
                        });
                    }
                    completed_calls.sort_by_key(|(idx, _)| *idx);
                    let tool_calls = completed_calls.into_iter().map(|(_, tc)| tc).collect();
                    return Ok(SingleTurnOutcome::Completed(SingleTurnCompleted {
                        continuation_id: cont_id,
                        finish_reason: done.finish_reason,
                        prompt_tokens: done.prompt_tokens,
                        reused_tokens: done.reused_tokens,
                        parent_prefix_tokens,
                        output_tokens: done.output_tokens,
                        text,
                        reasoning,
                        tool_calls,
                    }));
                }
                session_server_event::Event::Error(err) => {
                    return Err(HarnessError::Session {
                        code: err.code,
                        message: err.message,
                    });
                }
            }
        }
    }
}

struct SingleTurnCompleted {
    continuation_id: String,
    finish_reason: String,
    prompt_tokens: u64,
    reused_tokens: u64,
    parent_prefix_tokens: u64,
    output_tokens: u64,
    text: String,
    reasoning: String,
    tool_calls: Vec<ToolCallPart>,
}

enum SingleTurnOutcome {
    Completed(SingleTurnCompleted),
    Cancelled,
    Steered,
    LoopDetected {
        detection: LoopDetection,
        clean_reasoning: String,
    },
}

struct WorkerExecContext {
    fork_id: String,
    worker_index: u32,
    label: String,
    scope_brief: String,
    kind: ForkKind,
    parent_continuation_id: String,
    initial_deltas: Vec<ConversationMessage>,
    allowed_tools: &'static [&'static str],
    strict_tools_active: bool,
    require_exact_prefix_first_turn: bool,
    supports_continue_final_message: bool,
    sampling: Option<SamplingConfig>,
    client: FlareClient,
    cancel_rx: watch::Receiver<bool>,
    steer: Option<SteerChannel>,
    initial_steer_cursor: u64,
    event_tx: mpsc::UnboundedSender<AgentEvent>,
}

struct WorkerFinished {
    ret: WorkerReturn,
    deleted_continuations: usize,
}

enum WorkerRunOutcome {
    Finished(WorkerFinished),
    Cancelled { deleted_continuations: usize },
    Failed {
        message: String,
        deleted_continuations: usize,
    },
}

fn build_fork_activation_deltas(
    all_turn_calls: &[ToolCallPart],
    active_call_id: &str,
    active_assignment: &str,
    directive: &str,
) -> Vec<ConversationMessage> {
    let total = all_turn_calls.len();
    let active_pos = all_turn_calls
        .iter()
        .position(|tc| tc.id == active_call_id)
        .map(|i| i + 1)
        .unwrap_or(1);
    let assignment_preview = clamp_summary(active_assignment, 240);

    all_turn_calls
        .iter()
        .enumerate()
        .map(|(idx, tc)| {
            let call_num = idx + 1;
            let content = if tc.id == active_call_id {
                if total > 1 {
                    format!(
                        "{directive}\n\n[ACTIVE CALL {active_pos} OF {total} — HANDLE ONLY THIS ASSIGNMENT: {assignment_preview}]"
                    )
                } else {
                    format!("{directive}\n\n[ACTIVE TRANSACTION SCOPE: {assignment_preview}]")
                }
            } else {
                format!(
                    "[PARALLEL SIBLING — call {call_num} of {total} is running independently in its own separate worker (no collision); ignore it here and focus only on your active assignment, call {active_pos} of {total} ({assignment_preview}).]"
                )
            };
            ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        content,
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }
        })
        .collect()
}

const WORKER_REPEAT_WINDOW: usize = 12;
const MICRO_READ_LINE_THRESHOLD: usize = 12;
const MAX_MICRO_READS_PER_UNCHANGED_FILE: usize = 6;
const MAX_REDUNDANT_READ_STRIKES: usize = 4;
const MAX_READONLY_WRITE_STRIKES: usize = 2;
const MAX_EXPLORE_NOOP_SHELL_STRIKES: usize = 3;
const MAX_PREMATURE_FINISH_RETRIES: usize = 2;

#[derive(Default)]
struct WorkerProgressGuard {
    last_call_signature: Option<Vec<(String, String)>>,
    consecutive_identical_calls: usize,
    recent_call_sigs: VecDeque<Vec<(String, String)>>,
    read_spans: HashMap<String, Vec<(usize, usize)>>,
    full_file_reads: HashSet<String>,
    micro_reads_per_file: HashMap<String, usize>,
    redundant_read_strikes: usize,
    readonly_write_attempts: usize,
    consecutive_noop_shells: usize,
}

#[derive(Debug)]
enum RepeatVerdict {
    Allow,
    Nudge(String),
    Terminate(String),
}

impl WorkerProgressGuard {
    fn on_workspace_mutation(&mut self) {
        self.recent_call_sigs.clear();
        self.read_spans.clear();
        self.full_file_reads.clear();
        self.micro_reads_per_file.clear();
        self.redundant_read_strikes = 0;
    }

    fn check_round_signature(&mut self, sig: Vec<(String, String)>) -> RepeatVerdict {
        if self.last_call_signature.as_ref() == Some(&sig) {
            self.consecutive_identical_calls += 1;
        } else {
            self.last_call_signature = Some(sig.clone());
            self.consecutive_identical_calls = 0;
        }
        let prior_in_window = self
            .recent_call_sigs
            .iter()
            .filter(|prev| *prev == &sig)
            .count();
        self.recent_call_sigs.push_back(sig);
        while self.recent_call_sigs.len() > WORKER_REPEAT_WINDOW {
            self.recent_call_sigs.pop_front();
        }

        if self.consecutive_identical_calls >= 3 {
            return RepeatVerdict::Terminate(
                "worker repeated identical tool calls across 4 consecutive rounds without progress"
                    .into(),
            );
        }
        if prior_in_window >= 3 {
            return RepeatVerdict::Terminate(
                "worker cycled between identical tool calls across recent rounds without progress"
                    .into(),
            );
        }
        if self.consecutive_identical_calls == 2 || prior_in_window == 2 {
            return RepeatVerdict::Nudge(
                "Repeated identical tool call detected. Do NOT repeat the same call or cycle between the same arguments; take a different action or call `finish(success, summary, pins)` now.".into(),
            );
        }
        RepeatVerdict::Allow
    }

    /// Inspects a `read` tool call before execution to reject redundant re-reads of unchanged
    /// spans and runaway micro-read loops on the same file. Counts at most one strike per round so
    /// a parallel batch of verification reads never terminates a worker before it sees a nudge.
    fn check_read_before_exec(
        &mut self,
        arguments_json: &str,
        already_struck_this_round: bool,
    ) -> RepeatVerdict {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
            return RepeatVerdict::Allow;
        };
        let Some(raw_path) = val.get("path").and_then(|v| v.as_str()) else {
            return RepeatVerdict::Allow;
        };
        let path = normalize_guard_path(raw_path);
        if path.is_empty() {
            return RepeatVerdict::Allow;
        }
        let start = val
            .get("start_line")
            .and_then(|v| v.as_i64())
            .filter(|&n| n >= 1)
            .map(|n| n as usize);
        let end = val
            .get("end_line")
            .and_then(|v| v.as_i64())
            .filter(|&n| n >= 1)
            .map(|n| n as usize);

        let covered = if self.full_file_reads.contains(&path) {
            true
        } else if let (Some(s), Some(e)) = (start, end) {
            let hi = e.max(s);
            self.read_spans
                .get(&path)
                .is_some_and(|spans| spans.iter().any(|&(a, b)| a <= s && hi <= b))
        } else {
            false
        };

        if covered {
            if !already_struck_this_round {
                self.redundant_read_strikes += 1;
                if self.redundant_read_strikes >= MAX_REDUNDANT_READ_STRIKES {
                    return RepeatVerdict::Terminate(
                        "worker repeatedly re-read unchanged file ranges without progress".into(),
                    );
                }
            }
            return RepeatVerdict::Nudge(format!(
                "Redundant read: `{path}` lines {}-{} were already read earlier in this fork and the file has not changed. Use the numbered lines already in context or call `finish(success, summary, pins)` now.",
                start.unwrap_or(1),
                end.map(|e| e.to_string()).unwrap_or_else(|| "EOF".into()),
            ));
        }

        if let (Some(s), Some(e)) = (start, end)
            && e >= s
            && (e - s + 1) <= MICRO_READ_LINE_THRESHOLD
            && self.read_spans.contains_key(&path)
        {
            let count = self.micro_reads_per_file.entry(path.clone()).or_insert(0);
            *count += 1;
            if *count >= MAX_MICRO_READS_PER_UNCHANGED_FILE {
                if !already_struck_this_round {
                    self.redundant_read_strikes += 1;
                    if self.redundant_read_strikes >= MAX_REDUNDANT_READ_STRIKES {
                        return RepeatVerdict::Terminate(
                            "worker issued excessive tiny reads on an unchanged file without progress"
                                .into(),
                        );
                    }
                }
                return RepeatVerdict::Nudge(format!(
                    "Too many tiny line-by-line reads on unchanged `{path}`. Read a larger section in one call (up to 2,000 lines) or call `finish(success, summary, pins)` now."
                ));
            }
        }

        RepeatVerdict::Allow
    }

    fn reset_redundant_read_strikes(&mut self) {
        self.redundant_read_strikes = 0;
    }

    fn record_read_success(&mut self, arguments_json: &str, summary: &str, content: &str) {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
            return;
        };
        let Some(raw_path) = val.get("path").and_then(|v| v.as_str()) else {
            return;
        };
        let path = normalize_guard_path(raw_path);
        if path.is_empty() {
            return;
        }
        if !content.starts_with('[') {
            self.full_file_reads.insert(path.clone());
        }
        if let Some((start, end)) = parse_read_span_from_summary(summary) {
            let spans = self.read_spans.entry(path).or_default();
            spans.push((start, end));
            spans.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
            for (s, e) in spans.drain(..) {
                if let Some((_, prev_e)) = merged.last_mut()
                    && s <= prev_e.saturating_add(1)
                {
                    *prev_e = (*prev_e).max(e);
                } else {
                    merged.push((s, e));
                }
            }
            *spans = merged;
        }
    }

    fn reset_noop_shells(&mut self) {
        self.consecutive_noop_shells = 0;
    }

    /// Blocks consecutive no-op shell probes inside read-only `explore` transactions (such as
    /// `echo ...` placeholders emitted when a model tries to call `modify`/`write` while
    /// constrained to `read`/`shell`/`finish`).
    fn check_explore_shell_before_exec(&mut self, arguments_json: &str) -> RepeatVerdict {
        if !is_explore_noop_shell_command(arguments_json) {
            self.consecutive_noop_shells = 0;
            return RepeatVerdict::Allow;
        }
        self.consecutive_noop_shells += 1;
        // After a read-only write error, escalate on the very first no-op probe instead of
        // waiting for a second one.
        let effective_strikes = self.consecutive_noop_shells
            + usize::from(self.readonly_write_attempts > 0);
        if effective_strikes >= MAX_EXPLORE_NOOP_SHELL_STRIKES {
            return RepeatVerdict::Terminate(
                "read-only transaction issued consecutive no-op shell commands without progress; call finish(success, summary, pins) to return to the main thread"
                    .into(),
            );
        }
        if effective_strikes >= 2 {
            return RepeatVerdict::Nudge(
                "No-op shell command blocked inside read-only transaction. Callable tools here are ONLY `read`, `shell`, and `finish` (`edit`, `write`, and `modify` are NOT callable until you call `finish`). Call `finish(success, summary, pins)` now to return to the main thread."
                    .into(),
            );
        }
        RepeatVerdict::Allow
    }

    /// Tracks attempts to modify the read-only source tree inside an `explore` transaction.
    fn on_explore_readonly_write_error(&mut self) -> RepeatVerdict {
        self.readonly_write_attempts += 1;
        if self.readonly_write_attempts >= MAX_READONLY_WRITE_STRIKES {
            return RepeatVerdict::Terminate(
                "read-only transaction repeatedly attempted to modify the source tree; call modify on the main thread for edits"
                    .into(),
            );
        }
        RepeatVerdict::Nudge(
            "\n\n[READ-ONLY TRANSACTION — WRITE BLOCKED] The source tree is mounted read-only, and `edit`, `write`, and `modify` are NOT callable inside `explore`. Do NOT run write or probe commands here. Call `finish(success: true, summary, pins)` NOW to return to the main thread, where `modify` is callable."
                .into(),
        )
    }
}

fn is_explore_noop_shell_command(arguments_json: &str) -> bool {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
        return false;
    };
    let Some(cmd) = val.get("command").and_then(|v| v.as_str()) else {
        return false;
    };
    let trimmed = cmd.trim();
    if trimmed.is_empty() || trimmed == "true" || trimmed == ":" {
        return true;
    }
    let has_shell_ops = trimmed.contains('\n')
        || trimmed.contains('|')
        || trimmed.contains('>')
        || trimmed.contains('<')
        || trimmed.contains(';')
        || trimmed.contains('&')
        || trimmed.contains("$(")
        || trimmed.contains('`');
    if has_shell_ops {
        return false;
    }
    let first = trimmed.split_whitespace().next().unwrap_or("");
    matches!(first, "echo" | "printf" | "true" | ":")
}

fn normalize_guard_path(raw: &str) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    trimmed
        .strip_prefix("./")
        .unwrap_or(&trimmed)
        .to_owned()
}

fn parse_read_span_from_summary(summary: &str) -> Option<(usize, usize)> {
    // Summary format from `tools::ToolExecutor::read`: "<path>:<start>-<end> (<n> lines)".
    let head = summary.split_whitespace().next()?;
    let range = head.rsplit_once(':')?.1;
    let (s, e) = range.split_once('-')?;
    let start = s.parse::<usize>().ok()?;
    let end = e.parse::<usize>().ok()?;
    (start >= 1 && end >= start).then_some((start, end))
}

async fn run_single_worker(
    ctx: WorkerExecContext,
    mut executor: ToolExecutor,
    authorizer: ScreenedAuthorizer<'_>,
) -> WorkerRunOutcome {
    let mut active_worker_cont: Option<String> = None;
    let mut deleted_continuations: usize = 0;
    let mut current_cont_id = ctx.parent_continuation_id.clone();
    let mut current_cont_is_append = false;
    let mut delta_messages = ctx.initial_deltas;
    let mut continue_final_message = String::new();
    let mut is_first_round = true;
    let mut loop_breaks_used: usize = 0;
    let mut empty_tool_retries: usize = 0;
    let mut premature_finish_retries: usize = 0;
    let mut workspace_tools_executed: usize = 0;
    let mut progress_guard = WorkerProgressGuard::default();
    let mut worker_steer_cursor = ctx.initial_steer_cursor;

    let final_return = loop {
        if *ctx.cancel_rx.borrow() {
            let deleted = delete_active_worker_continuation(
                &ctx.client,
                &ctx.parent_continuation_id,
                &mut active_worker_cont,
                &mut deleted_continuations,
            )
            .await;
            return WorkerRunOutcome::Cancelled {
                deleted_continuations: deleted,
            };
        }

        if let Some(ref sc) = ctx.steer {
            let steers = sc.take_for_worker(&mut worker_steer_cursor);
            if !steers.is_empty() {
                for (steer_id, message) in &steers {
                    let _ = ctx.event_tx.send(AgentEvent::WorkerSteered {
                        fork_id: ctx.fork_id.clone(),
                        worker_index: ctx.worker_index,
                        steer_id: *steer_id,
                        message: message.clone(),
                    });
                }
                delta_messages.push(text_message(
                    Role::User,
                    &format_worker_steer_message(&steers),
                ));
            }
        }

        // Append continuations end at plain-text `</tool_result>` rather than a special EOS token;
        // when a mid-turn `User` steer or loop-break message is appended onto one, BPE can merge
        // `>` + `\n\n` across that 1-token boundary, so relax `require_exact_prefix` for that turn
        // while still reusing the full cached prefix up to the merge point.
        let require_exact_prefix = continue_final_message.is_empty()
            && loop_breaks_used == 0
            && empty_tool_retries == 0
            && (!current_cont_is_append || delta_messages.is_empty())
            && (!is_first_round || ctx.require_exact_prefix_first_turn);

        let turn_res = stream_worker_turn(
            &ctx.client,
            &current_cont_id,
            delta_messages.clone(),
            ctx.strict_tools_active
                .then(|| allowed_tool_choice(ctx.allowed_tools, true)),
            true,
            None,
            ctx.sampling,
            continue_final_message.clone(),
            require_exact_prefix,
            &ctx.cancel_rx,
            ctx.steer.as_ref().map(|s| (s, worker_steer_cursor)),
        )
        .await;
        continue_final_message.clear();

        let done = match turn_res {
            Ok(WorkerTurnOutcome::Completed(done)) => {
                is_first_round = false;
                done
            }
            Ok(WorkerTurnOutcome::Steered) => {
                continue;
            }
            Ok(WorkerTurnOutcome::Cancelled) => {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Cancelled {
                    deleted_continuations: deleted,
                };
            }
            Ok(WorkerTurnOutcome::LoopDetected {
                reason,
                clean_reasoning,
            }) => {
                if loop_breaks_used < MAX_LOOP_BREAKS_PER_TURN {
                    loop_breaks_used += 1;
                    let kept = clean_reasoning.chars().count();
                    let use_continue =
                        ctx.supports_continue_final_message && kept >= MIN_KEPT_REASONING_CHARS;
                    let _ = ctx.event_tx.send(AgentEvent::LoopBroken {
                        reason,
                        kept_reasoning_chars: if use_continue { kept } else { 0 },
                    });
                    if use_continue {
                        delta_messages.push(ConversationMessage {
                            role: Role::Assistant as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::Reasoning(clean_reasoning)),
                            }],
                            phase: String::new(),
                        });
                        continue_final_message = "content".to_owned();
                    } else {
                        delta_messages.push(text_message(
                            Role::User,
                            "You entered a repetition loop. Stop repeating and invoke the next workspace tool or call `finish(success, summary, pins)`.",
                        ));
                    }
                    continue;
                }
                break WorkerReturn {
                    success: false,
                    summary: "worker entered a repetition loop".into(),
                    pins: Vec::new(),
                    image_pins: Vec::new(),
                };
            }
            Err(err) => {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Failed {
                    message: err.to_string(),
                    deleted_continuations: deleted,
                };
            }
        };

        let _ = ctx.event_tx.send(AgentEvent::WorkerTurnCompleted {
            fork_id: ctx.fork_id.clone(),
            worker_index: ctx.worker_index,
            prompt_tokens: done.prompt_tokens,
            reused_tokens: done.reused_tokens,
            parent_prefix_tokens: done.parent_prefix_tokens,
            output_tokens: done.output_tokens,
        });

        // Eagerly delete the previous worker continuation as soon as the next round produces a
        // successor so each live worker occupies at most one entry in ContinuationStore.
        if !done.continuation_id.is_empty() {
            advance_worker_continuation(
                &ctx.client,
                &ctx.parent_continuation_id,
                &mut active_worker_cont,
                &done.continuation_id,
                &mut deleted_continuations,
            )
            .await;
            current_cont_id = done.continuation_id.clone();
            current_cont_is_append = false;
        }

        if done.tool_calls.is_empty() {
            if let Some(parsed) = parse_worker_return_json(&done.text) {
                break parsed;
            }
            if done.finish_reason == "length" {
                break WorkerReturn {
                    success: false,
                    summary: "worker reached output token limit before calling finish".into(),
                    pins: Vec::new(),
                    image_pins: Vec::new(),
                };
            }
            if empty_tool_retries < 1 {
                empty_tool_retries += 1;
                delta_messages = vec![text_message(
                    Role::User,
                    "Call a workspace tool to continue, or call `finish(success, summary, pins)` to return your result.",
                )];
                continue;
            }
            break WorkerReturn {
                success: false,
                summary: if done.text.trim().is_empty() {
                    "worker stopped without calling finish".to_owned()
                } else {
                    done.text.trim().to_owned()
                },
                pins: Vec::new(),
                image_pins: Vec::new(),
            };
        }

        // Handle `finish` cleanly: when called alone, parse `{success, summary, pins}` and exit
        // without an extra synthesis round trip.
        let workspace_calls: Vec<&ToolCallPart> = done
            .tool_calls
            .iter()
            .filter(|tc| tc.name != "finish")
            .collect();
        let finish_calls: Vec<&ToolCallPart> = done
            .tool_calls
            .iter()
            .filter(|tc| tc.name == "finish")
            .collect();

        if workspace_calls.is_empty() && !finish_calls.is_empty() {
            match parse_worker_return_json(&finish_calls[0].arguments_json) {
                Some(parsed) => {
                    // Do not let a freshly opened transaction bail out before executing a single
                    // workspace tool (for example, mistaking the fork activation delta for a
                    // dangling transaction). Reprompt quietly so the worker actually gathers facts
                    // or performs edits first.
                    let premature_close = workspace_tools_executed == 0
                        && (!parsed.success
                            || matches!(ctx.kind, ForkKind::Modify | ForkKind::Race)
                            || parsed.summary.trim().is_empty());
                    if premature_close && premature_finish_retries < MAX_PREMATURE_FINISH_RETRIES {
                        premature_finish_retries += 1;
                        let nudge = match ctx.kind {
                            ForkKind::Explore => format!(
                                "You are NOW INSIDE the freshly opened read-only transaction (not on the main thread, and not in a dangling or collided transaction). You have not called `read` or `shell` yet for: {}. Call `read` or `shell` now to gather concrete facts from the workspace, then call `finish(success: true, summary, pins)` with your findings.",
                                ctx.scope_brief
                            ),
                            ForkKind::Modify | ForkKind::Race => format!(
                                "You are NOW INSIDE the freshly opened edit transaction (not on the main thread, and not in a dangling transaction). You have not called any workspace tools (`read`, `shell`, `edit`, `write`) yet for: {}. Use workspace tools to perform the requested work now, then call `finish(success, summary, pins)` with your actual results.",
                                ctx.scope_brief
                            ),
                        };
                        delta_messages = finish_calls
                            .iter()
                            .map(|tc| ConversationMessage {
                                role: Role::Tool as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                                        id: tc.id.clone(),
                                        name: tc.name.clone(),
                                        content: nudge.clone(),
                                        is_error: true,
                                        image_urls: Vec::new(),
                                    })),
                                }],
                                phase: String::new(),
                            })
                            .collect();
                        continue;
                    }
                    // If an unread steer arrived right before a successful `finish`, give this
                    // worker one chance to incorporate it inside its open workspace/overlay before
                    // closing the transaction.
                    if parsed.success
                        && ctx
                            .steer
                            .as_ref()
                            .is_some_and(|sc| sc.has_unread(worker_steer_cursor))
                    {
                        delta_messages = finish_calls
                            .iter()
                            .map(|tc| ConversationMessage {
                                role: Role::Tool as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                                        id: tc.id.clone(),
                                        name: tc.name.clone(),
                                        content: "The user sent mid-transaction steering before this transaction closed. Review the user's message below, adjust your work if needed, and call `finish` again.".into(),
                                        is_error: true,
                                        image_urls: Vec::new(),
                                    })),
                                }],
                                phase: String::new(),
                            })
                            .collect();
                        continue;
                    }
                    break parsed;
                }
                None => {
                    delta_messages = finish_calls
                        .iter()
                        .map(|tc| ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    content: "invalid finish arguments; provide {\"success\": bool, \"summary\": string, \"pins\": [...]}".into(),
                                    is_error: true,
                                    image_urls: Vec::new(),
                                })),
                            }],
                            phase: String::new(),
                        })
                        .collect();
                    continue;
                }
            }
        }

        // Detect consecutive or short-cycle identical worker tool-call loops without capping
        // distinct progress.
        let call_sig: Vec<(String, String)> = done
            .tool_calls
            .iter()
            .map(|tc| (tc.name.clone(), tc.arguments_json.clone()))
            .collect();
        match progress_guard.check_round_signature(call_sig) {
            RepeatVerdict::Terminate(reason) => {
                break WorkerReturn {
                    success: false,
                    summary: reason,
                    pins: Vec::new(),
                    image_pins: Vec::new(),
                };
            }
            RepeatVerdict::Nudge(msg) => {
                delta_messages = done
                    .tool_calls
                    .iter()
                    .map(|tc| ConversationMessage {
                        role: Role::Tool as i32,
                        parts: vec![MessagePart {
                            part: Some(message_part::Part::ToolResult(ToolResultPart {
                                id: tc.id.clone(),
                                name: tc.name.clone(),
                                content: msg.clone(),
                                is_error: true,
                                image_urls: Vec::new(),
                            })),
                        }],
                        phase: String::new(),
                    })
                    .collect();
                continue;
            }
            RepeatVerdict::Allow => {}
        }

        let single_shell = done.tool_calls.len() == 1 && done.tool_calls[0].name == "shell";
        let mut next_deltas: Vec<ConversationMessage> = Vec::with_capacity(done.tool_calls.len());
        let mut terminate_reason: Option<String> = None;
        let mut round_had_redundant_read = false;
        let mut round_had_fresh_progress = false;

        for (call_idx, tc) in done.tool_calls.iter().enumerate() {
            if *ctx.cancel_rx.borrow() {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Cancelled {
                    deleted_continuations: deleted,
                };
            }

            // After the first tool call completes, skip remaining unstarted calls in the same
            // batch if the user sent mid-transaction steering so the worker sees it right away.
            if call_idx > 0
                && ctx
                    .steer
                    .as_ref()
                    .is_some_and(|sc| sc.has_unread(worker_steer_cursor))
            {
                let skip_msg =
                    "Skipped because the user sent mid-transaction steering guidance.".to_owned();
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: skip_msg,
                            is_error: true,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                });
                continue;
            }

            if tc.name == "finish" {
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: "Call `finish` alone after inspecting the other tool results."
                                .into(),
                            is_error: true,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                });
                continue;
            }

            if !ctx.allowed_tools.contains(&tc.name.as_str()) {
                let msg = match tc.name.as_str() {
                    "explore" | "modify" | "race" => format!(
                        "Tool `{}` is only callable on the main thread, not inside an active transaction. Call `finish(success, summary, pins)` alone to return to the main thread first.",
                        tc.name
                    ),
                    "edit" | "write" if ctx.kind == ForkKind::Explore => format!(
                        "Tool `{}` is not callable inside a read-only `explore` transaction (callable tools here: `read`, `shell`, `finish`). Call `finish(success, summary, pins)` alone to return to the main thread, where `modify` is callable.",
                        tc.name
                    ),
                    other => format!(
                        "Tool `{other}` is not callable in this transaction (callable tools: {}).",
                        ctx.allowed_tools.join(", ")
                    ),
                };
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: msg,
                            is_error: true,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                });
                continue;
            }

            if tc.name == "read" {
                match progress_guard
                    .check_read_before_exec(&tc.arguments_json, round_had_redundant_read)
                {
                    RepeatVerdict::Terminate(reason) => {
                        terminate_reason = Some(reason);
                        break;
                    }
                    RepeatVerdict::Nudge(msg) => {
                        round_had_redundant_read = true;
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolCall {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                        });
                        let card = ToolCard {
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                            summary: "Redundant read blocked".into(),
                            content: msg.clone(),
                            is_error: true,
                            diff: None,
                            spill_log_path: None,
                            elapsed_ms: 0,
                        };
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolResult {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            card,
                        });
                        next_deltas.push(ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    content: msg,
                                    is_error: true,
                                    image_urls: Vec::new(),
                                })),
                            }],
                            phase: String::new(),
                        });
                        continue;
                    }
                    RepeatVerdict::Allow => {
                        progress_guard.reset_noop_shells();
                    }
                }
            }

            if ctx.kind == ForkKind::Explore && tc.name == "shell" {
                match progress_guard.check_explore_shell_before_exec(&tc.arguments_json) {
                    RepeatVerdict::Terminate(reason) => {
                        terminate_reason = Some(reason);
                        break;
                    }
                    RepeatVerdict::Nudge(msg) => {
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolCall {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                        });
                        let card = ToolCard {
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                            summary: "No-op shell probe blocked".into(),
                            content: msg.clone(),
                            is_error: true,
                            diff: None,
                            spill_log_path: None,
                            elapsed_ms: 0,
                        };
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolResult {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            card,
                        });
                        next_deltas.push(ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    content: msg,
                                    is_error: true,
                                    image_urls: Vec::new(),
                                })),
                            }],
                            phase: String::new(),
                        });
                        continue;
                    }
                    RepeatVerdict::Allow => {}
                }
            }

            let _ = ctx.event_tx.send(AgentEvent::WorkerToolCall {
                fork_id: ctx.fork_id.clone(),
                worker_index: ctx.worker_index,
                label: ctx.label.clone(),
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                arguments_json: tc.arguments_json.clone(),
            });

            let (display_tx, mut display_rx) = mpsc::unbounded_channel::<String>();
            let display_event_tx = ctx.event_tx.clone();
            let display_fork_id = ctx.fork_id.clone();
            let display_worker_idx = ctx.worker_index;
            let display_call_id = tc.id.clone();
            let display_pump = tokio::spawn(async move {
                while let Some(chunk) = display_rx.recv().await {
                    let _ = display_event_tx.send(AgentEvent::WorkerShellOutput {
                        fork_id: display_fork_id.clone(),
                        worker_index: display_worker_idx,
                        call_id: display_call_id.clone(),
                        chunk,
                    });
                }
            });

            let (append_tx, append_handle) = if single_shell {
                let (atx, mut arx) = mpsc::channel::<AppendChunk>(32);
                let client = ctx.client.clone();
                let parent_id = current_cont_id.clone();
                let tool_call_id = tc.id.clone();
                let explore_append_trailer = (ctx.kind == ForkKind::Explore).then(|| {
                    format!(
                        "\n\n[read-only transaction (`read`, `shell`, `finish`) — scope: {}. Return your rich, self-contained summary via `finish(success, summary, pins)` as soon as answered so the main thread can proceed.]",
                        ctx.scope_brief
                    )
                });
                let handle = tokio::spawn(async move {
                    let (req_tx, req_rx) = mpsc::channel::<AppendRequest>(32);
                    let header = AppendHeader {
                        parent_continuation_id: parent_id,
                        role: Role::Tool as i32,
                        tool_call_id,
                        tool_name: "shell".into(),
                        is_error: false,
                        tools: Vec::new(),
                        core_parameters: BTreeMap::new().into_iter().collect(),
                        cache_salt: String::new(),
                    };
                    let _ = req_tx
                        .send(AppendRequest {
                            payload: Some(append_request::Payload::Header(header)),
                        })
                        .await;
                    let rpc = tokio::spawn(async move {
                        client.append(ReceiverStream::new(req_rx)).await
                    });
                    while let Some(chunk) = arx.recv().await {
                        if req_tx
                            .send(AppendRequest {
                                payload: Some(append_request::Payload::Chunk(chunk)),
                            })
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    if let Some(trailer) = explore_append_trailer {
                        let _ = req_tx
                            .send(AppendRequest {
                                payload: Some(append_request::Payload::Chunk(AppendChunk {
                                    text: trailer,
                                    flush_prefill: true,
                                })),
                            })
                            .await;
                    }
                    drop(req_tx);
                    rpc.await.ok().and_then(Result::ok)
                });
                (Some(atx), Some(handle))
            } else {
                (None, None)
            };

            let hooks = ShellStreamHooks {
                append_tx,
                display_tx: Some(display_tx),
                cancel: Some(ctx.cancel_rx.clone()),
            };

            workspace_tools_executed += 1;
            let outcome = if ctx.kind == ForkKind::Explore {
                executor
                    .execute_readonly_json(&tc.id, &tc.name, &tc.arguments_json, &authorizer, hooks)
                    .await
            } else {
                executor
                    .execute_json(&tc.id, &tc.name, &tc.arguments_json, &authorizer, hooks)
                    .await
            };
            let _ = display_pump.await;

            if !outcome.is_error {
                round_had_fresh_progress = true;
                match tc.name.as_str() {
                    "read" => progress_guard.record_read_success(
                        &tc.arguments_json,
                        &outcome.summary,
                        &outcome.content,
                    ),
                    "edit" | "write" => progress_guard.on_workspace_mutation(),
                    "shell" if ctx.kind != ForkKind::Explore => {
                        progress_guard.on_workspace_mutation()
                    }
                    _ => {}
                }
            }

            let hit_readonly_fs = ctx.kind == ForkKind::Explore
                && tc.name == "shell"
                && outcome
                    .content
                    .to_ascii_lowercase()
                    .contains("read-only file system");
            let readonly_verdict = if hit_readonly_fs {
                Some(progress_guard.on_explore_readonly_write_error())
            } else {
                None
            };

            let mut model_content = outcome.content.clone();
            let mut model_is_error = outcome.is_error;
            if let Some(RepeatVerdict::Nudge(ref notice)) = readonly_verdict {
                model_content.push_str(notice);
                model_is_error = true;
            }

            let card = ToolCard {
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                arguments_json: tc.arguments_json.clone(),
                summary: outcome.summary,
                content: model_content.clone(),
                is_error: model_is_error,
                diff: outcome.diff,
                spill_log_path: outcome.spill_log_path,
                elapsed_ms: outcome.elapsed_ms,
            };
            let _ = ctx.event_tx.send(AgentEvent::WorkerToolResult {
                fork_id: ctx.fork_id.clone(),
                worker_index: ctx.worker_index,
                label: ctx.label.clone(),
                card: card.clone(),
            });

            let mut used_appended = false;
            if let Some(handle) = append_handle
                && let Ok(Some(resp)) = handle.await
                && let Some(info) = resp.continuation
            {
                let has_pending_steer = ctx
                    .steer
                    .as_ref()
                    .is_some_and(|sc| sc.has_unread(worker_steer_cursor));
                if !model_is_error && readonly_verdict.is_none() && !has_pending_steer {
                    advance_worker_continuation(
                        &ctx.client,
                        &ctx.parent_continuation_id,
                        &mut active_worker_cont,
                        &info.continuation_id,
                        &mut deleted_continuations,
                    )
                    .await;
                    current_cont_id = info.continuation_id;
                    current_cont_is_append = true;
                    used_appended = true;
                } else if ctx.client.delete_continuation(info.continuation_id).await.is_ok() {
                    deleted_continuations += 1;
                }
            }

            if let Some(RepeatVerdict::Terminate(reason)) = readonly_verdict {
                terminate_reason = Some(reason);
                break;
            }

            if !used_appended {
                let mut delta_content = model_content;
                if ctx.kind == ForkKind::Explore {
                    let tools_list = ctx.allowed_tools.join("`, `");
                    let finish_sig = if ctx.allowed_tools.contains(&"view_image") {
                        "finish(success, summary, pins, image_pins)"
                    } else {
                        "finish(success, summary, pins)"
                    };
                    delta_content.push_str(&format!(
                        "\n\n[read-only transaction (`{tools_list}`) — scope: {}. Return your rich, self-contained summary via `{finish_sig}` as soon as answered so the main thread can proceed.]",
                        ctx.scope_brief
                    ));
                }
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: card.call_id,
                            name: card.name,
                            content: delta_content,
                            is_error: card.is_error,
                            image_urls: outcome.image_urls,
                        })),
                    }],
                    phase: String::new(),
                });
            }
        }

        if let Some(reason) = terminate_reason {
            break WorkerReturn {
                success: false,
                summary: reason,
                pins: Vec::new(),
                image_pins: Vec::new(),
            };
        }

        if !round_had_redundant_read && round_had_fresh_progress {
            progress_guard.reset_redundant_read_strikes();
        }

        delta_messages = next_deltas;
    };

    let deleted = delete_active_worker_continuation(
        &ctx.client,
        &ctx.parent_continuation_id,
        &mut active_worker_cont,
        &mut deleted_continuations,
    )
    .await;
    WorkerRunOutcome::Finished(WorkerFinished {
        ret: final_return,
        deleted_continuations: deleted,
    })
}

enum WorkerTurnOutcome {
    Completed(SingleTurnCompleted),
    Cancelled,
    Steered,
    LoopDetected {
        reason: String,
        clean_reasoning: String,
    },
}

#[allow(clippy::too_many_arguments)]
async fn stream_worker_turn(
    client: &FlareClient,
    parent_continuation_id: &str,
    delta_messages: Vec<ConversationMessage>,
    tool_choice: Option<ToolChoice>,
    parallel_tool_calls: bool,
    answer_constraint: Option<AnswerConstraint>,
    sampling: Option<SamplingConfig>,
    continue_final_message: String,
    require_exact_prefix: bool,
    cancel_rx: &watch::Receiver<bool>,
    steer: Option<(&SteerChannel, u64)>,
) -> Result<WorkerTurnOutcome, HarnessError> {
    let (tx, rx) = mpsc::channel::<SessionClientEvent>(8);
    let start = StartTurn {
        parent_continuation_id: parent_continuation_id.to_owned(),
        delta_messages,
        tools: Vec::new(),
        tool_choice,
        parallel_tool_calls,
        answer_constraint,
        sampling,
        core_parameters: BTreeMap::new().into_iter().collect(),
        cache_salt: String::new(),
        continue_final_message,
        max_output_tokens: None,
        thinking_token_budget: None,
        require_exact_prefix,
    };
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(start)),
    })
    .await
    .map_err(|_| HarnessError::StreamClosedEarly)?;
    let mut server_stream = client.session(ReceiverStream::new(rx)).await?;

    let mut cancel_watch = cancel_rx.clone();
    let mut loop_guard = LoopGuard::new();
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut parent_prefix_tokens: u64 = 0;
    let mut pending_calls: BTreeMap<u32, PendingToolCall> = BTreeMap::new();
    let mut completed_calls: Vec<(u32, ToolCallPart)> = Vec::new();

    loop {
        let next_msg = tokio::select! {
            biased;
            _ = async {
                while !*cancel_watch.borrow() {
                    if cancel_watch.changed().await.is_err() {
                        std::future::pending::<()>().await;
                    }
                }
            } => {
                let _ = tx.send(SessionClientEvent {
                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                }).await;
                drop(tx);
                let _ = tokio::time::timeout(
                    std::time::Duration::from_millis(50),
                    server_stream.message(),
                ).await;
                return Ok(WorkerTurnOutcome::Cancelled);
            }
            _ = async {
                match steer {
                    Some((sc, cursor)) => sc.wait_for_steer(cursor).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                let _ = tx.send(SessionClientEvent {
                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                }).await;
                drop(tx);
                let _ = tokio::time::timeout(
                    std::time::Duration::from_millis(50),
                    server_stream.message(),
                ).await;
                return Ok(WorkerTurnOutcome::Steered);
            }
            msg = server_stream.message() => msg.map_err(ClientError::Grpc)?,
        };

        let Some(msg) = next_msg else {
            return Err(HarnessError::StreamClosedEarly);
        };
        let Some(ev) = msg.event else {
            continue;
        };
        match ev {
            session_server_event::Event::Started(s) => {
                parent_prefix_tokens = s.parent_prefix_tokens;
            }
            session_server_event::Event::ReasoningDelta(r) => {
                reasoning.push_str(&r.text);
                if let Some(detection) = loop_guard.push_reasoning(&r.text) {
                    let _ = tx
                        .send(SessionClientEvent {
                            event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                        })
                        .await;
                    return Ok(WorkerTurnOutcome::LoopDetected {
                        reason: detection.reason,
                        clean_reasoning: detection.pre_loop_prefix,
                    });
                }
            }
            session_server_event::Event::TextDelta(t) => {
                text.push_str(&t.text);
                if let Some(detection) = loop_guard.push_text(&t.text) {
                    let _ = tx
                        .send(SessionClientEvent {
                            event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                        })
                        .await;
                    let clean_reasoning = loop_guard.reasoning().to_owned();
                    return Ok(WorkerTurnOutcome::LoopDetected {
                        reason: detection.reason,
                        clean_reasoning,
                    });
                }
            }
            session_server_event::Event::ToolCallDelta(tc) => {
                let entry = pending_calls.entry(tc.call_index).or_default();
                if !tc.id.is_empty() {
                    entry.id = tc.id.clone();
                }
                if !tc.name.is_empty() {
                    entry.name = tc.name.clone();
                }
                if !tc.arguments_delta.is_empty() {
                    entry.arguments.push_str(&tc.arguments_delta);
                    if let Some(detection) = loop_guard.push_tool_args(
                        tc.call_index,
                        &entry.name,
                        &tc.arguments_delta,
                    ) {
                        let _ = tx
                            .send(SessionClientEvent {
                                event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                            })
                            .await;
                        let clean_reasoning = loop_guard.reasoning().to_owned();
                        return Ok(WorkerTurnOutcome::LoopDetected {
                            reason: detection.reason,
                            clean_reasoning,
                        });
                    }
                }
                if tc.completed {
                    let args = if !tc.arguments_json.is_empty() {
                        tc.arguments_json.clone()
                    } else {
                        entry.arguments.clone()
                    };
                    let id = if !entry.id.is_empty() {
                        entry.id.clone()
                    } else {
                        format!("call-{}", tc.call_index)
                    };
                    completed_calls.push((
                        tc.call_index,
                        ToolCallPart {
                            id,
                            name: entry.name.clone(),
                            arguments_json: args,
                        },
                    ));
                }
            }
            session_server_event::Event::Completed(done) => {
                let cont_id = done
                    .continuation
                    .as_ref()
                    .map(|c| c.continuation_id.clone())
                    .unwrap_or_default();
                completed_calls.sort_by_key(|(idx, _)| *idx);
                return Ok(WorkerTurnOutcome::Completed(SingleTurnCompleted {
                    continuation_id: cont_id,
                    finish_reason: done.finish_reason,
                    prompt_tokens: done.prompt_tokens,
                    reused_tokens: done.reused_tokens,
                    parent_prefix_tokens,
                    output_tokens: done.output_tokens,
                    text,
                    reasoning,
                    tool_calls: completed_calls.into_iter().map(|(_, tc)| tc).collect(),
                }));
            }
            session_server_event::Event::Error(err) => {
                return Err(HarnessError::Session {
                    code: err.code,
                    message: err.message,
                });
            }
        }
    }
}

async fn advance_worker_continuation(
    client: &FlareClient,
    parent_id: &str,
    active_worker_cont: &mut Option<String>,
    new_id: &str,
    deleted_count: &mut usize,
) {
    if new_id.is_empty() || active_worker_cont.as_deref() == Some(new_id) {
        return;
    }
    if let Some(old) = active_worker_cont.take()
        && old != parent_id
        && client.delete_continuation(old).await.is_ok()
    {
        *deleted_count += 1;
    }
    if new_id != parent_id {
        *active_worker_cont = Some(new_id.to_owned());
    }
}

async fn delete_active_worker_continuation(
    client: &FlareClient,
    parent_id: &str,
    active_worker_cont: &mut Option<String>,
    deleted_count: &mut usize,
) -> usize {
    if let Some(old) = active_worker_cont.take()
        && old != parent_id
        && client.delete_continuation(old).await.is_ok()
    {
        *deleted_count += 1;
    }
    *deleted_count
}

fn text_message(role: Role, text: &str) -> ConversationMessage {
    ConversationMessage {
        role: role as i32,
        parts: vec![MessagePart {
            part: Some(message_part::Part::Text(text.to_owned())),
        }],
        phase: String::new(),
    }
}

fn error_tool_card(tc: &ToolCallPart, summary: impl Into<String>, message: String) -> ToolCard {
    ToolCard {
        call_id: tc.id.clone(),
        name: tc.name.clone(),
        arguments_json: tc.arguments_json.clone(),
        summary: summary.into(),
        content: message,
        is_error: true,
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
    }
}

fn clamp_summary(s: &str, max_chars: usize) -> String {
    let first_line = s.lines().next().unwrap_or("").trim();
    let mut chars = first_line.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

fn stored_to_proto_message(msg: &StoredMessage) -> ConversationMessage {
    let role = match msg.role.as_str() {
        "system" => Role::System,
        "developer" => Role::Developer,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => Role::User,
    };
    let mut parts = Vec::new();
    if role == Role::Tool {
        parts.push(MessagePart {
            part: Some(message_part::Part::ToolResult(ToolResultPart {
                id: msg.tool_call_id.clone().unwrap_or_default(),
                name: msg.tool_name.clone().unwrap_or_default(),
                content: msg.text.clone(),
                is_error: msg.is_error,
                image_urls: msg.image_urls.clone(),
            })),
        });
    } else {
        if let Some(reasoning) = &msg.reasoning
            && !reasoning.is_empty()
        {
            parts.push(MessagePart {
                part: Some(message_part::Part::Reasoning(reasoning.clone())),
            });
        }
        if !msg.text.is_empty() || msg.tool_calls.is_empty() {
            parts.push(MessagePart {
                part: Some(message_part::Part::Text(msg.text.clone())),
            });
        }
        for tc in &msg.tool_calls {
            parts.push(MessagePart {
                part: Some(message_part::Part::ToolCall(ToolCallPart {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments_json: tc.arguments_json.clone(),
                })),
            });
        }
    }
    ConversationMessage {
        role: role as i32,
        parts,
        phase: String::new(),
    }
}

/// Convenience helper for building a protobuf [`ToolCallPart`].
pub fn make_tool_call_part(id: &str, name: &str, arguments_json: &str) -> ToolCallPart {
    ToolCallPart {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments_json: arguments_json.to_owned(),
    }
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
