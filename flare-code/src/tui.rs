/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Low-chrome, spacious terminal UI for interactive Flare Code sessions.
//!
//! Renders word-wrapped Markdown, collapsible thinking traces, inline unified diffs, live shell
//! tail viewports, slash-command autocomplete, inline `/v1/systemone` approval prompts, and a
//! single-line Flare status footer using the Flare dark palette.

use std::{
    collections::VecDeque,
    io::{self, IsTerminal},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use crossterm::{
    cursor::Show,
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Layout, Position, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Clear, Paragraph},
};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};

use crate::{
    AgentEvent, AgentSession, AnswerFormat, ApprovalDecision, ApprovalHandler, ApprovalRequest,
    BoxFuture, ExploreResult, ForkKind, HarnessError, ToolCard, TurnCheckpoint, TurnResult,
    client::MetricsSnapshot,
    proto::CapabilitiesResponse,
    safety::{SafetyAction, SafetyVerdict},
    session_store::SessionRecord,
};

// Flare palette aligned with `helios/src/server/dashboard.rs`.
pub const BACKGROUND: Color = Color::Rgb(13, 18, 28);
pub const SURFACE: Color = Color::Rgb(19, 26, 40);
pub const SURFACE_ALT: Color = Color::Rgb(26, 36, 54);
pub const MUTED: Color = Color::Rgb(126, 146, 166);
pub const TEXT: Color = Color::Rgb(221, 232, 242);
pub const CYAN: Color = Color::Rgb(84, 214, 223);
pub const GREEN: Color = Color::Rgb(145, 222, 139);
pub const PURPLE: Color = Color::Rgb(191, 157, 245);
pub const GOLD: Color = Color::Rgb(244, 196, 112);
pub const RED: Color = Color::Rgb(240, 128, 128);
pub const TRACK: Color = Color::Rgb(50, 64, 80);
pub const DIFF_ADD_BG: Color = Color::Rgb(20, 44, 30);
pub const DIFF_DEL_BG: Color = Color::Rgb(52, 24, 28);
pub const APPROVAL_BG: Color = Color::Rgb(34, 29, 20);

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const TELEMETRY_WINDOW: Duration = Duration::from_secs(2);
const MAX_LIVE_SHELL_TAIL_LINES: usize = 8;
const MAX_DIFF_PREVIEW_LINES: usize = 28;
const MAX_COMPOSER_HEIGHT: u16 = 6;

static TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Descriptor for a slash command shown in the composer autocomplete popup.
pub struct SlashCommandSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub description: &'static str,
}

const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/probe",
        usage: "/probe <q>",
        description: "Run a read-only zero-hallucination codebase probe",
    },
    SlashCommandSpec {
        name: "/rewind",
        usage: "/rewind [n]",
        description: "Atomically restore continuation and workspace to turn n",
    },
    SlashCommandSpec {
        name: "/fork",
        usage: "/fork [name]",
        description: "Save an independent forked session at the current point",
    },
    SlashCommandSpec {
        name: "/clear",
        usage: "/clear",
        description: "Start a fresh continuation and clear the transcript",
    },
    SlashCommandSpec {
        name: "/status",
        usage: "/status",
        description: "Show model, continuation, durability, and cache telemetry",
    },
    SlashCommandSpec {
        name: "/sessions",
        usage: "/sessions",
        description: "List saved sessions for this repository",
    },
    SlashCommandSpec {
        name: "/resume",
        usage: "/resume <id>",
        description: "Resume a saved session by ID (or most recent)",
    },
    SlashCommandSpec {
        name: "/quit",
        usage: "/quit",
        description: "Exit Flare Code",
    },
];

/// Rolling rate and utilization view derived from `GET /metrics?format=json`.
#[derive(Clone, Debug, Default)]
pub struct TelemetryView {
    samples: VecDeque<(Instant, MetricsSnapshot)>,
    pub latest: Option<MetricsSnapshot>,
    pub tok_per_sec: f64,
    pub spec_width: Option<f64>,
    pub kv_percent: Option<u8>,
    pub hit_percent: Option<u8>,
}

impl TelemetryView {
    pub fn push(&mut self, now: Instant, snap: MetricsSnapshot) {
        while self
            .samples
            .front()
            .is_some_and(|(at, _)| now.duration_since(*at) > TELEMETRY_WINDOW)
        {
            self.samples.pop_front();
        }
        self.samples.push_back((now, snap.clone()));
        let (then, before) = &self.samples[0];
        let elapsed = now.duration_since(*then).as_secs_f64();
        self.tok_per_sec = if elapsed > 0.05 {
            snap.generated_tokens.saturating_sub(before.generated_tokens) as f64 / elapsed
        } else {
            0.0
        };

        let d_rounds = snap.draft_rounds.saturating_sub(before.draft_rounds);
        if d_rounds > 0 {
            let d_acc = snap.accepted_drafts.saturating_sub(before.accepted_drafts);
            self.spec_width = Some(1.0 + d_acc as f64 / d_rounds as f64);
        } else if snap.draft_rounds > 0 {
            self.spec_width = Some(1.0 + snap.accepted_drafts as f64 / snap.draft_rounds as f64);
        }

        if snap.total_pages > 0 {
            let used = snap
                .request_kv_pages
                .saturating_add(snap.reserved_kv_pages)
                .saturating_add(snap.cached_pages)
                .min(snap.total_pages);
            self.kv_percent = Some(((used * 100) / snap.total_pages).min(100) as u8);
        }

        let total_prompt = snap.prefill_tokens.saturating_add(snap.reused_tokens);
        if total_prompt > 0 {
            self.hit_percent = Some(((snap.reused_tokens * 100) / total_prompt).min(100) as u8);
        }

        self.latest = Some(snap);
    }

    pub fn compact_label(&self) -> String {
        let mut parts = Vec::new();
        if self.latest.is_some() {
            parts.push(format!("{:.1} tok/s", self.tok_per_sec));
        }
        if let Some(w) = self.spec_width {
            parts.push(format!("spec {w:.1}×"));
        }
        if let Some(kv) = self.kv_percent {
            parts.push(format!("KV {kv}%"));
        }
        if let Some(hit) = self.hit_percent {
            parts.push(format!("hit {hit}%"));
        }
        parts.join(" · ")
    }
}

/// Visual state for one tool call card inside the transcript.
#[derive(Clone, Debug)]
pub enum ToolCardState {
    Running,
    Succeeded,
    Failed,
}

#[derive(Clone, Debug)]
pub struct ToolActivityItem {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    pub state: ToolCardState,
    pub summary: String,
    pub diff: Option<String>,
    pub live_output: String,
    pub error_detail: Option<String>,
    pub spill_log_path: Option<String>,
    pub elapsed_ms: Option<u64>,
}

/// One worker lane nested inside an active or completed `Explore` / `Modify` / `Race` fork card.
#[derive(Clone, Debug)]
pub struct ForkWorkerCard {
    pub worker_index: u32,
    pub label: String,
    pub tools: Vec<ToolActivityItem>,
}

/// Live or completed `Explore`, `Modify`, or `Race` fork block rendered inline in the transcript.
#[derive(Clone, Debug)]
pub struct ForkActivityItem {
    pub fork_id: String,
    pub kind: ForkKind,
    pub backend: String,
    pub workers: Vec<ForkWorkerCard>,
    pub running: bool,
    pub succeeded: usize,
    pub total: usize,
    pub winner_index: Option<u32>,
    pub conflicts: Vec<String>,
    pub summary: String,
}

/// Ordered items displayed in the low-chrome transcript viewport.
#[derive(Clone, Debug)]
pub enum TranscriptItem {
    User {
        text: String,
    },
    Assistant {
        thinking: String,
        text: String,
        streaming: bool,
    },
    Tool(ToolActivityItem),
    Fork(ForkActivityItem),
    Probe(ExploreResult),
    SystemNote {
        text: String,
        is_warning: bool,
    },
}

/// Multi-line text composer with full cursor movement and prompt history.
#[derive(Clone, Debug, Default)]
pub struct Composer {
    text: String,
    cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft_before_history: String,
}

impl Composer {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set_text(&mut self, value: String) {
        self.cursor = value.len();
        self.text = value;
        self.history_idx = None;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
    }

    pub fn push_history(&mut self, entry: String) {
        if !entry.trim().is_empty() && self.history.last() != Some(&entry) {
            self.history.push(entry);
        }
        self.history_idx = None;
    }

    pub fn insert_char(&mut self, ch: char) {
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.history_idx = None;
    }

    pub fn insert_str(&mut self, s: &str) {
        self.text.insert_str(self.cursor, s);
        self.cursor += s.len();
        self.history_idx = None;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = prev_char_boundary(&self.text, self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.history_idx = None;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        let next = next_char_boundary(&self.text, self.cursor);
        self.text.drain(self.cursor..next);
        self.history_idx = None;
    }

    pub fn delete_to_line_start(&mut self) {
        let start = self.line_start_offset();
        if start < self.cursor {
            self.text.drain(start..self.cursor);
            self.cursor = start;
            self.history_idx = None;
        }
    }

    pub fn delete_prev_word(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let before = &self.text[..self.cursor];
        let trimmed_end = before.trim_end_matches(|c: char| c.is_whitespace()).len();
        let word_start = before[..trimmed_end]
            .rfind(|c: char| c.is_whitespace() || c == '/')
            .map(|i| i + 1)
            .unwrap_or(0);
        self.text.drain(word_start..self.cursor);
        self.cursor = word_start;
        self.history_idx = None;
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = prev_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = next_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_home(&mut self) {
        self.cursor = self.line_start_offset();
    }

    pub fn move_end(&mut self) {
        self.cursor = self.line_end_offset();
    }

    pub fn move_up_or_history(&mut self) {
        let (row, col) = self.cursor_row_col();
        if row > 0 {
            self.set_cursor_row_col(row - 1, col);
            return;
        }
        if self.history.is_empty() {
            return;
        }
        match self.history_idx {
            None => {
                self.draft_before_history = self.text.clone();
                let idx = self.history.len() - 1;
                self.history_idx = Some(idx);
                self.text = self.history[idx].clone();
                self.cursor = self.text.len();
            }
            Some(idx) if idx > 0 => {
                let next = idx - 1;
                self.history_idx = Some(next);
                self.text = self.history[next].clone();
                self.cursor = self.text.len();
            }
            Some(_) => {}
        }
    }

    pub fn move_down_or_history(&mut self) {
        let lines: Vec<&str> = self.text.split('\n').collect();
        let (row, col) = self.cursor_row_col();
        if row + 1 < lines.len() {
            self.set_cursor_row_col(row + 1, col);
            return;
        }
        match self.history_idx {
            Some(idx) if idx + 1 < self.history.len() => {
                let next = idx + 1;
                self.history_idx = Some(next);
                self.text = self.history[next].clone();
                self.cursor = self.text.len();
            }
            Some(_) => {
                self.history_idx = None;
                self.text = std::mem::take(&mut self.draft_before_history);
                self.cursor = self.text.len();
            }
            None => {}
        }
    }

    fn line_start_offset(&self) -> usize {
        self.text[..self.cursor]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0)
    }

    fn line_end_offset(&self) -> usize {
        self.text[self.cursor..]
            .find('\n')
            .map(|rel| self.cursor + rel)
            .unwrap_or(self.text.len())
    }

    pub fn cursor_row_col(&self) -> (usize, usize) {
        let prefix = &self.text[..self.cursor];
        let row = prefix.bytes().filter(|&b| b == b'\n').count();
        let line_start = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
        let col = prefix[line_start..].chars().count();
        (row, col)
    }

    fn set_cursor_row_col(&mut self, target_row: usize, target_col: usize) {
        let mut offset = 0usize;
        for (idx, line) in self.text.split('\n').enumerate() {
            if idx == target_row {
                let char_offset: usize = line.chars().take(target_col).map(char::len_utf8).sum();
                self.cursor = offset + char_offset;
                return;
            }
            offset += line.len() + 1;
        }
        self.cursor = self.text.len();
    }
}

/// Pending inline approval dialog awaiting `[y]` / `[a]` / `[n/Esc]`.
pub struct PendingApproval {
    pub request: ApprovalRequest,
    pub responder: Option<oneshot::Sender<ApprovalDecision>>,
}

/// Complete renderable TUI state (pure value state separated from terminal I/O for direct testing).
pub struct TuiState {
    pub model_id: String,
    pub repo_name: String,
    pub session_id: String,
    pub continuation_id: String,
    pub spec_grammar_badge: bool,
    pub transcript: Vec<TranscriptItem>,
    pub thinking_expanded: bool,
    pub composer: Composer,
    pub slash_selection: usize,
    pub steer_mode: bool,
    pub working: bool,
    pub turn_started_at: Option<Instant>,
    pub spinner_tick: usize,
    pub scroll_offset: usize,
    pub auto_follow: bool,
    pub last_total_lines: usize,
    pub last_viewport_height: usize,
    pub telemetry: TelemetryView,
    pub pending_approval: Option<PendingApproval>,
}

impl TuiState {
    pub fn new(
        capabilities: &CapabilitiesResponse,
        repo_root: &Path,
        session_id: String,
        continuation_id: String,
    ) -> Self {
        let repo_name = repo_root
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_owned();
        Self {
            model_id: if capabilities.model_id.is_empty() {
                "flare-model".into()
            } else {
                capabilities.model_id.clone()
            },
            repo_name,
            session_id,
            continuation_id,
            spec_grammar_badge: capabilities.speculative_grammar_delivery
                && capabilities.strict_tools,
            transcript: Vec::new(),
            thinking_expanded: false,
            composer: Composer::default(),
            slash_selection: 0,
            steer_mode: false,
            working: false,
            turn_started_at: None,
            spinner_tick: 0,
            scroll_offset: 0,
            auto_follow: true,
            last_total_lines: 0,
            last_viewport_height: 1,
            telemetry: TelemetryView::default(),
            pending_approval: None,
        }
    }

    pub fn push_user_message(&mut self, text: String) {
        self.transcript.push(TranscriptItem::User { text });
        self.auto_follow = true;
    }

    pub fn push_system_note(&mut self, text: String, is_warning: bool) {
        self.transcript
            .push(TranscriptItem::SystemNote { text, is_warning });
        self.auto_follow = true;
    }

    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TurnStarted { .. } => {
                self.working = true;
                if self.turn_started_at.is_none() {
                    self.turn_started_at = Some(Instant::now());
                }
            }
            AgentEvent::ReasoningDelta { text } => {
                self.ensure_streaming_assistant();
                if let Some(TranscriptItem::Assistant { thinking, .. }) = self.transcript.last_mut()
                {
                    thinking.push_str(&text);
                }
            }
            AgentEvent::TextDelta { text } => {
                self.ensure_streaming_assistant();
                if let Some(TranscriptItem::Assistant { text: body, .. }) =
                    self.transcript.last_mut()
                {
                    body.push_str(&text);
                }
            }
            AgentEvent::ToolCall {
                call_id,
                name,
                arguments_json,
            } => {
                self.finish_streaming_assistant();
                let preview = preview_tool_target(&name, &arguments_json);
                self.transcript.push(TranscriptItem::Tool(ToolActivityItem {
                    call_id,
                    name,
                    arguments_json,
                    state: ToolCardState::Running,
                    summary: preview,
                    diff: None,
                    live_output: String::new(),
                    error_detail: None,
                    spill_log_path: None,
                    elapsed_ms: None,
                }));
            }
            AgentEvent::ToolResult { card } => {
                self.apply_tool_card(card);
            }
            AgentEvent::ForkStarted {
                fork_id,
                kind,
                labels,
                backend,
            } => {
                self.finish_streaming_assistant();
                let total = labels.len();
                let workers = labels
                    .into_iter()
                    .enumerate()
                    .map(|(idx, label)| ForkWorkerCard {
                        worker_index: idx as u32,
                        label,
                        tools: Vec::new(),
                    })
                    .collect();
                self.transcript.push(TranscriptItem::Fork(ForkActivityItem {
                    fork_id,
                    kind,
                    backend,
                    workers,
                    running: true,
                    succeeded: 0,
                    total,
                    winner_index: None,
                    conflicts: Vec::new(),
                    summary: String::new(),
                }));
            }
            AgentEvent::WorkerTurnCompleted { .. } => {}
            AgentEvent::WorkerToolCall {
                fork_id,
                worker_index,
                label,
                call_id,
                name,
                arguments_json,
            } => {
                if let Some(TranscriptItem::Fork(fork)) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| matches!(item, TranscriptItem::Fork(f) if f.fork_id == fork_id))
                {
                    let worker = match fork
                        .workers
                        .iter_mut()
                        .find(|w| w.worker_index == worker_index)
                    {
                        Some(w) => w,
                        None => {
                            fork.workers.push(ForkWorkerCard {
                                worker_index,
                                label,
                                tools: Vec::new(),
                            });
                            fork.workers.last_mut().unwrap()
                        }
                    };
                    let preview = preview_tool_target(&name, &arguments_json);
                    worker.tools.push(ToolActivityItem {
                        call_id,
                        name,
                        arguments_json,
                        state: ToolCardState::Running,
                        summary: preview,
                        diff: None,
                        live_output: String::new(),
                        error_detail: None,
                        spill_log_path: None,
                        elapsed_ms: None,
                    });
                }
            }
            AgentEvent::WorkerShellOutput {
                fork_id,
                worker_index,
                call_id,
                chunk,
            } => {
                if let Some(TranscriptItem::Fork(fork)) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| matches!(item, TranscriptItem::Fork(f) if f.fork_id == fork_id))
                    && let Some(worker) = fork
                        .workers
                        .iter_mut()
                        .find(|w| w.worker_index == worker_index)
                    && let Some(tool) = worker
                        .tools
                        .iter_mut()
                        .rev()
                        .find(|t| t.call_id == call_id)
                {
                    tool.live_output.push_str(&chunk);
                    if tool.live_output.len() > 16 * 1024 {
                        let cut =
                            ceil_char_boundary(&tool.live_output, tool.live_output.len() - 8 * 1024);
                        tool.live_output.drain(..cut);
                    }
                }
            }
            AgentEvent::WorkerToolResult {
                fork_id,
                worker_index,
                card,
                ..
            } => {
                if let Some(TranscriptItem::Fork(fork)) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| matches!(item, TranscriptItem::Fork(f) if f.fork_id == fork_id))
                    && let Some(worker) = fork
                        .workers
                        .iter_mut()
                        .find(|w| w.worker_index == worker_index)
                {
                    if let Some(tool) = worker
                        .tools
                        .iter_mut()
                        .rev()
                        .find(|t| t.call_id == card.call_id)
                    {
                        tool.state = if card.is_error {
                            ToolCardState::Failed
                        } else {
                            ToolCardState::Succeeded
                        };
                        tool.summary = card.summary;
                        tool.diff = card.diff;
                        tool.spill_log_path = card.spill_log_path;
                        tool.elapsed_ms = Some(card.elapsed_ms);
                        if card.is_error {
                            tool.error_detail = Some(card.content);
                        }
                    } else {
                        worker.tools.push(ToolActivityItem {
                            call_id: card.call_id,
                            name: card.name,
                            arguments_json: card.arguments_json,
                            state: if card.is_error {
                                ToolCardState::Failed
                            } else {
                                ToolCardState::Succeeded
                            },
                            summary: card.summary,
                            diff: card.diff,
                            live_output: String::new(),
                            error_detail: card.is_error.then_some(card.content),
                            spill_log_path: card.spill_log_path,
                            elapsed_ms: Some(card.elapsed_ms),
                        });
                    }
                }
            }
            AgentEvent::ForkCompleted {
                fork_id,
                succeeded,
                total,
                winner_index,
                conflicts,
                summary,
                ..
            } => {
                if let Some(TranscriptItem::Fork(fork)) = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find(|item| matches!(item, TranscriptItem::Fork(f) if f.fork_id == fork_id))
                {
                    fork.running = false;
                    fork.succeeded = succeeded;
                    fork.total = total;
                    fork.winner_index = winner_index;
                    fork.conflicts = conflicts;
                    fork.summary = summary;
                }
            }
            AgentEvent::TurnCompleted {
                continuation_id, ..
            } => {
                self.continuation_id = continuation_id;
                self.finish_streaming_assistant();
            }
            AgentEvent::LoopBroken {
                reason,
                kept_reasoning_chars,
            } => {
                self.push_system_note(
                    format!(
                        "[LOOP GUARD] {reason} (kept {kept_reasoning_chars} reasoning chars)"
                    ),
                    true,
                );
            }
            AgentEvent::ContextCompacted {
                before_tokens,
                after_tokens,
            } => {
                self.push_system_note(
                    format!(
                        "[COMPACTED] {before_tokens} → {after_tokens} tokens (re-anchored on system+tools prefix)"
                    ),
                    false,
                );
            }
            AgentEvent::Steered { message } => {
                self.push_system_note(format!("[STEER] {message}"), false);
            }
            AgentEvent::Warning { message } => {
                self.push_system_note(message, true);
            }
        }
    }

    fn ensure_streaming_assistant(&mut self) {
        let needs_new = !matches!(
            self.transcript.last(),
            Some(TranscriptItem::Assistant {
                streaming: true,
                ..
            })
        );
        if needs_new {
            self.transcript.push(TranscriptItem::Assistant {
                thinking: String::new(),
                text: String::new(),
                streaming: true,
            });
        }
    }

    fn finish_streaming_assistant(&mut self) {
        if let Some(TranscriptItem::Assistant { streaming, .. }) = self.transcript.last_mut() {
            *streaming = false;
        }
    }

    fn apply_tool_card(&mut self, card: ToolCard) {
        if let Some(TranscriptItem::Tool(tool)) = self
            .transcript
            .iter_mut()
            .rev()
            .find(|item| matches!(item, TranscriptItem::Tool(t) if t.call_id == card.call_id))
        {
            tool.state = if card.is_error {
                ToolCardState::Failed
            } else {
                ToolCardState::Succeeded
            };
            tool.summary = card.summary;
            tool.diff = card.diff;
            tool.spill_log_path = card.spill_log_path;
            tool.elapsed_ms = Some(card.elapsed_ms);
            if card.is_error {
                tool.error_detail = Some(card.content);
            }
            return;
        }
        self.transcript.push(TranscriptItem::Tool(ToolActivityItem {
            call_id: card.call_id,
            name: card.name,
            arguments_json: card.arguments_json,
            state: if card.is_error {
                ToolCardState::Failed
            } else {
                ToolCardState::Succeeded
            },
            summary: card.summary,
            diff: card.diff,
            live_output: String::new(),
            error_detail: card.is_error.then_some(card.content),
            spill_log_path: card.spill_log_path,
            elapsed_ms: Some(card.elapsed_ms),
        }));
    }

    pub fn matching_slash_commands(&self) -> Vec<&'static SlashCommandSpec> {
        if self.pending_approval.is_some() {
            return Vec::new();
        }
        let text = self.composer.text();
        if !text.starts_with('/') || text.contains('\n') {
            return Vec::new();
        }
        let token = text.split_whitespace().next().unwrap_or(text);
        if text.contains(' ') {
            return Vec::new();
        }
        SLASH_COMMANDS
            .iter()
            .filter(|cmd| cmd.name.starts_with(token))
            .collect()
    }

    pub fn scroll_up(&mut self, delta: usize) {
        let max_scroll = self
            .last_total_lines
            .saturating_sub(self.last_viewport_height);
        if self.auto_follow {
            self.scroll_offset = max_scroll.saturating_sub(delta);
        } else {
            self.scroll_offset = self.scroll_offset.saturating_sub(delta);
        }
        if self.scroll_offset < max_scroll {
            self.auto_follow = false;
        }
    }

    pub fn scroll_down(&mut self, delta: usize) {
        let max_scroll = self
            .last_total_lines
            .saturating_sub(self.last_viewport_height);
        self.scroll_offset = self.scroll_offset.saturating_add(delta).min(max_scroll);
        if self.scroll_offset >= max_scroll {
            self.auto_follow = true;
        }
    }

    pub fn jump_to_bottom(&mut self) {
        let max_scroll = self
            .last_total_lines
            .saturating_sub(self.last_viewport_height);
        self.scroll_offset = max_scroll;
        self.auto_follow = true;
    }

    /// Renders one complete frame of the Flare Code TUI.
    pub fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        frame.render_widget(
            Block::default().style(Style::default().bg(BACKGROUND).fg(TEXT)),
            area,
        );
        if area.width < 20 || area.height < 6 {
            return;
        }

        let slash_matches = self.matching_slash_commands();
        let slash_height = if slash_matches.is_empty() {
            0
        } else {
            (slash_matches.len() as u16).min(8) + 1
        };
        let approval_height = if self.pending_approval.is_some() { 4 } else { 0 };
        let steer_height = if self.steer_mode && self.working { 1 } else { 0 };
        let composer_lines = (self.composer.text().split('\n').count() as u16)
            .clamp(1, MAX_COMPOSER_HEIGHT);
        let composer_block_height = composer_lines + 2; // top hairline + lines + bottom hairline

        let rows = Layout::vertical([
            Constraint::Min(3),
            Constraint::Length(approval_height),
            Constraint::Length(slash_height),
            Constraint::Length(steer_height),
            Constraint::Length(composer_block_height),
            Constraint::Length(1),
        ])
        .split(area);

        self.render_transcript(frame, rows[0]);
        if approval_height > 0 {
            self.render_approval_strip(frame, rows[1]);
        }
        if slash_height > 0 {
            self.render_slash_popup(frame, rows[2], &slash_matches);
        }
        if steer_height > 0 {
            self.render_steer_strip(frame, rows[3]);
        }
        self.render_composer(frame, rows[4]);
        self.render_footer(frame, rows[5]);
    }

    fn render_transcript(&mut self, frame: &mut Frame, area: Rect) {
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let inner_width = (area.width as usize).saturating_sub(pad * 2).max(16);
        let margin = " ".repeat(pad);

        let mut lines: Vec<Line<'static>> = Vec::new();
        if self.transcript.is_empty() {
            lines.push(Line::default());
            lines.push(Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(
                    " FLARE ",
                    Style::default()
                        .fg(BACKGROUND)
                        .bg(CYAN)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(" / CODE  ", Style::default().fg(CYAN)),
                Span::styled(
                    self.model_id.clone(),
                    Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("  ·  {}", self.repo_name), Style::default().fg(MUTED)),
            ]));
            let mut badges = vec![Span::raw(margin.clone())];
            if self.spec_grammar_badge {
                badges.push(Span::styled(
                    "SPEC+GRAMMAR",
                    Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
                ));
                badges.push(Span::styled("  ·  ", Style::default().fg(TRACK)));
            }
            badges.push(Span::styled(
                format!("session {}", self.session_id),
                Style::default().fg(MUTED),
            ));
            lines.push(Line::from(badges));
            lines.push(Line::default());
            lines.push(Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(
                    "Enter send · Shift+Enter newline · Ctrl-T thinking · Ctrl-S steer · /probe · /rewind · /fork",
                    Style::default().fg(MUTED),
                ),
            ]));
        } else {
            let spinner = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
            lines.push(Line::default());
            for item in &self.transcript {
                match item {
                    TranscriptItem::User { text } => {
                        render_user_block(&mut lines, &margin, inner_width, text);
                        lines.push(Line::default());
                    }
                    TranscriptItem::Assistant {
                        thinking,
                        text,
                        streaming,
                    } => {
                        if !thinking.is_empty() {
                            render_thinking_block(
                                &mut lines,
                                &margin,
                                inner_width,
                                thinking,
                                *streaming && text.is_empty(),
                                self.thinking_expanded,
                                spinner,
                            );
                        }
                        if !text.is_empty() {
                            render_markdown(&mut lines, &margin, inner_width, text);
                        }
                        lines.push(Line::default());
                    }
                    TranscriptItem::Tool(tool) => {
                        render_tool_block(&mut lines, &margin, inner_width, tool, spinner);
                    }
                    TranscriptItem::Fork(fork) => {
                        render_fork_block(&mut lines, &margin, inner_width, fork, spinner);
                        lines.push(Line::default());
                    }
                    TranscriptItem::Probe(probe) => {
                        render_probe_card(&mut lines, &margin, inner_width, probe);
                        lines.push(Line::default());
                    }
                    TranscriptItem::SystemNote { text, is_warning } => {
                        let accent = if *is_warning { GOLD } else { MUTED };
                        for wrapped in wrap_plain_text(text, inner_width.saturating_sub(2).max(8)) {
                            lines.push(Line::from(vec![
                                Span::raw(margin.clone()),
                                Span::styled("│ ", Style::default().fg(accent)),
                                Span::styled(wrapped, Style::default().fg(accent)),
                            ]));
                        }
                        lines.push(Line::default());
                    }
                }
            }
        }

        let total_lines = lines.len();
        let viewport_height = area.height as usize;
        self.last_total_lines = total_lines;
        self.last_viewport_height = viewport_height.max(1);

        let max_scroll = total_lines.saturating_sub(viewport_height);
        if self.auto_follow {
            self.scroll_offset = max_scroll;
        } else if self.scroll_offset >= max_scroll {
            self.scroll_offset = max_scroll;
            self.auto_follow = true;
        }

        let visible: Vec<Line<'static>> = lines
            .into_iter()
            .skip(self.scroll_offset)
            .take(viewport_height)
            .collect();
        frame.render_widget(
            Paragraph::new(visible).style(Style::default().bg(BACKGROUND).fg(TEXT)),
            area,
        );

        // Floating `↓ Latest (End)` pill when scrolled above bottom.
        if !self.auto_follow && area.width >= 24 && area.height >= 2 {
            let label = " ↓ Latest (End) ";
            let pill_w = label.chars().count() as u16;
            let pill_area = Rect {
                x: area.x + area.width.saturating_sub(pill_w + pad as u16),
                y: area.y + area.height - 1,
                width: pill_w.min(area.width),
                height: 1,
            };
            frame.render_widget(Clear, pill_area);
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    label,
                    Style::default()
                        .fg(CYAN)
                        .bg(SURFACE_ALT)
                        .add_modifier(Modifier::BOLD),
                ))),
                pill_area,
            );
        }
    }

    fn render_approval_strip(&self, frame: &mut Frame, area: Rect) {
        let Some(pending) = &self.pending_approval else {
            return;
        };
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let avail = (area.width as usize).saturating_sub(pad * 2).max(16);

        let (kind_label, detail) = match &pending.request.action {
            SafetyAction::ShellCommand { command, cwd, .. } => (
                "RUN",
                format!("{}  (cwd: {})", clamp_display(command, avail.saturating_sub(24)), cwd),
            ),
            SafetyAction::ExternalFileOp { op, path, .. } => (
                "EXTERNAL FILE",
                format!("{op} {}", clamp_display(path, avail.saturating_sub(24))),
            ),
        };
        let score_note = match &pending.request.verdict {
            SafetyVerdict::RequiresApproval {
                probability: Some(p),
                ..
            } => format!("SystemOne score {p:.2} (< 0.85)"),
            SafetyVerdict::RequiresApproval {
                probability: None,
                reason,
            } => clamp_display(reason, avail.saturating_sub(4)),
            SafetyVerdict::Safe { probability } => format!("SystemOne {probability:.2}"),
        };

        let hairline = "─".repeat(area.width as usize);
        let lines = vec![
            Line::from(Span::styled(hairline, Style::default().fg(GOLD))),
            Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(
                    " APPROVAL REQUIRED ",
                    Style::default()
                        .fg(BACKGROUND)
                        .bg(GOLD)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("  {kind_label}  "), Style::default().fg(GOLD)),
                Span::styled(detail, Style::default().fg(TEXT)),
            ])
            .style(Style::default().bg(APPROVAL_BG)),
            Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(score_note, Style::default().fg(MUTED)),
            ])
            .style(Style::default().bg(APPROVAL_BG)),
            Line::from(vec![
                Span::raw(margin),
                Span::styled("[y]", Style::default().fg(GREEN).add_modifier(Modifier::BOLD)),
                Span::styled(" Allow once   ", Style::default().fg(TEXT)),
                Span::styled("[a]", Style::default().fg(CYAN).add_modifier(Modifier::BOLD)),
                Span::styled(" Allow session   ", Style::default().fg(TEXT)),
                Span::styled("[n/Esc]", Style::default().fg(RED).add_modifier(Modifier::BOLD)),
                Span::styled(" Deny", Style::default().fg(TEXT)),
            ])
            .style(Style::default().bg(APPROVAL_BG)),
        ];
        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(APPROVAL_BG)),
            area,
        );
    }

    fn render_slash_popup(
        &self,
        frame: &mut Frame,
        area: Rect,
        matches: &[&'static SlashCommandSpec],
    ) {
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let selected = self.slash_selection.min(matches.len().saturating_sub(1));
        let mut lines = Vec::with_capacity(matches.len() + 1);
        lines.push(Line::from(Span::styled(
            format!("{margin}Commands  (Tab complete · Enter run)"),
            Style::default().fg(MUTED),
        )));
        for (idx, cmd) in matches.iter().enumerate() {
            let is_sel = idx == selected;
            let bg = if is_sel { SURFACE_ALT } else { SURFACE };
            let name_style = if is_sel {
                Style::default()
                    .fg(CYAN)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(TEXT).bg(bg)
            };
            let desc_style = Style::default().fg(MUTED).bg(bg);
            lines.push(
                Line::from(vec![
                    Span::styled(margin.clone(), Style::default().bg(BACKGROUND)),
                    Span::styled(if is_sel { "▎ " } else { "  " }, Style::default().fg(CYAN).bg(bg)),
                    Span::styled(format!("{:<14}", cmd.usage), name_style),
                    Span::styled(cmd.description, desc_style),
                ])
                .style(Style::default().bg(bg)),
            );
        }
        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(BACKGROUND)),
            area,
        );
    }

    fn render_steer_strip(&self, frame: &mut Frame, area: Rect) {
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let hint = if area.width >= 88 {
            "  Mid-stream steer · Enter sends CancelTurn & restarts from s_pre_turn · Esc close"
        } else {
            "  Mid-stream steer · Enter send · Esc close"
        };
        let line = Line::from(vec![
            Span::raw(margin),
            Span::styled(
                " [STEER] ",
                Style::default()
                    .fg(BACKGROUND)
                    .bg(GOLD)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                clamp_display(hint, (area.width as usize).saturating_sub(pad + 10)),
                Style::default().fg(GOLD),
            ),
        ]);
        frame.render_widget(
            Paragraph::new(line).style(Style::default().bg(BACKGROUND)),
            area,
        );
    }

    fn render_composer(&self, frame: &mut Frame, area: Rect) {
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let hairline = "─".repeat(area.width as usize);
        let border_color = if self.steer_mode && self.working {
            GOLD
        } else {
            TRACK
        };

        let raw_lines: Vec<&str> = self.composer.text().split('\n').collect();
        let (cursor_row, cursor_col) = self.composer.cursor_row_col();
        let visible_rows = area.height.saturating_sub(2).max(1) as usize;
        let first_visible = if cursor_row >= visible_rows {
            cursor_row + 1 - visible_rows
        } else {
            0
        };

        let mut lines = Vec::with_capacity(area.height as usize);
        lines.push(Line::from(Span::styled(
            hairline.clone(),
            Style::default().fg(border_color),
        )));

        let prompt_color = if self.steer_mode && self.working {
            GOLD
        } else {
            CYAN
        };
        if self.composer.is_empty() {
            let placeholder = if self.steer_mode && self.working {
                "Steer active turn… (Enter cancels stream & restarts from s_pre_turn)"
            } else if self.working {
                "Working… Ctrl-S steer · Esc cancel · or queue follow-up"
            } else {
                "Ask Flare Code to inspect, edit, or run… (/ for commands)"
            };
            lines.push(Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(
                    "› ",
                    Style::default()
                        .fg(prompt_color)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(placeholder, Style::default().fg(MUTED)),
            ]));
        } else {
            for (offset, line) in raw_lines
                .iter()
                .skip(first_visible)
                .take(visible_rows)
                .enumerate()
            {
                let is_first = first_visible + offset == 0;
                let prefix = if is_first { "› " } else { "  " };
                lines.push(Line::from(vec![
                    Span::raw(margin.clone()),
                    Span::styled(
                        prefix,
                        Style::default()
                            .fg(prompt_color)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled((*line).to_owned(), Style::default().fg(TEXT)),
                ]));
            }
        }

        lines.push(Line::from(Span::styled(
            hairline,
            Style::default().fg(border_color),
        )));
        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(BACKGROUND).fg(TEXT)),
            area,
        );

        if self.pending_approval.is_none() {
            let cursor_x = area.x
                + (pad + 2 + cursor_col).min(area.width.saturating_sub(1) as usize) as u16;
            let cursor_y = area.y
                + 1
                + cursor_row
                    .saturating_sub(first_visible)
                    .min(visible_rows.saturating_sub(1)) as u16;
            frame.set_cursor_position(Position::new(cursor_x, cursor_y));
        }
    }

    fn render_footer(&self, frame: &mut Frame, area: Rect) {
        let mut left_spans: Vec<Span<'static>> = vec![
            Span::styled(
                " FLARE ",
                Style::default()
                    .fg(BACKGROUND)
                    .bg(CYAN)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" / CODE ", Style::default().fg(CYAN)),
            Span::styled(
                clamp_display(&self.model_id, 26),
                Style::default().fg(TEXT),
            ),
        ];
        if self.spec_grammar_badge && area.width >= 92 {
            left_spans.push(Span::styled(
                " [SPEC+GRAMMAR]",
                Style::default().fg(PURPLE),
            ));
        }
        if area.width >= 100 {
            left_spans.push(Span::styled(
                format!(" · {}", clamp_display(&self.repo_name, 18)),
                Style::default().fg(MUTED),
            ));
        }

        let mut right_spans: Vec<Span<'static>> = Vec::new();
        if self.working {
            let spinner = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
            let secs = self
                .turn_started_at
                .map(|t| t.elapsed().as_secs())
                .unwrap_or(0);
            right_spans.push(Span::styled(
                format!("{spinner} Working… {secs}s"),
                Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
            ));
            if area.width >= 106 {
                right_spans.push(Span::styled(
                    " · Ctrl-S steer · Esc cancel",
                    Style::default().fg(MUTED),
                ));
            } else if area.width >= 96 {
                right_spans.push(Span::styled(" · Esc cancel", Style::default().fg(MUTED)));
            }
        }
        let metrics_text = self.telemetry.compact_label();
        if !metrics_text.is_empty() {
            if !right_spans.is_empty() {
                right_spans.push(Span::styled("  │  ", Style::default().fg(TRACK)));
            }
            right_spans.push(Span::styled(metrics_text, Style::default().fg(MUTED)));
        }

        let left_width: usize = left_spans.iter().map(|s| s.content.chars().count()).sum();
        let right_width: usize = right_spans.iter().map(|s| s.content.chars().count()).sum();
        let total_w = area.width as usize;

        let mut all = left_spans;
        if left_width + right_width + 2 <= total_w {
            all.push(Span::raw(" ".repeat(total_w - left_width - right_width)));
            all.extend(right_spans);
        } else if left_width + 2 < total_w && !right_spans.is_empty() {
            let room = total_w - left_width - 1;
            let right_plain: String = right_spans.iter().map(|s| s.content.as_ref()).collect();
            all.push(Span::raw(" "));
            all.push(Span::styled(
                clamp_display(&right_plain, room),
                Style::default().fg(MUTED),
            ));
        }

        frame.render_widget(
            Paragraph::new(Line::from(all)).style(Style::default().bg(BACKGROUND)),
            area,
        );
    }
}

fn render_user_block(lines: &mut Vec<Line<'static>>, margin: &str, width: usize, text: &str) {
    let content_w = width.saturating_sub(4).max(8);
    let wrapped = wrap_plain_text(text, content_w);
    for (idx, row) in wrapped.into_iter().enumerate() {
        let prefix = if idx == 0 { "› " } else { "  " };
        let used = 2 + 2 + row.chars().count();
        let fill = " ".repeat(width.saturating_sub(used));
        lines.push(Line::from(vec![
            Span::styled(margin.to_owned(), Style::default().bg(BACKGROUND)),
            Span::styled("▎ ", Style::default().fg(CYAN).bg(SURFACE)),
            Span::styled(
                prefix,
                Style::default()
                    .fg(CYAN)
                    .bg(SURFACE)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(row, Style::default().fg(TEXT).bg(SURFACE)),
            Span::styled(fill, Style::default().bg(SURFACE)),
        ]));
    }
}

fn render_thinking_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    thinking: &str,
    actively_streaming: bool,
    expanded: bool,
    spinner: &str,
) {
    let wrapped = wrap_plain_text(thinking.trim(), width.saturating_sub(4).max(8));
    let count = wrapped.len().max(1);
    if actively_streaming {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("│ ", Style::default().fg(PURPLE)),
            Span::styled(
                format!("{spinner} Thinking…"),
                Style::default().fg(PURPLE).add_modifier(Modifier::ITALIC),
            ),
        ]));
        let preview_lines = if expanded {
            &wrapped[..]
        } else {
            let start = wrapped.len().saturating_sub(4);
            &wrapped[start..]
        };
        for row in preview_lines {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("│ ", Style::default().fg(TRACK)),
                Span::styled(
                    row.clone(),
                    Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    } else if !expanded {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                format!("▸ Thought ({count} lines) · Ctrl-T to expand"),
                Style::default().fg(MUTED),
            ),
        ]));
    } else {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                format!("▾ Thought ({count} lines) · Ctrl-T to collapse"),
                Style::default().fg(PURPLE),
            ),
        ]));
        for row in wrapped {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("│ ", Style::default().fg(TRACK)),
                Span::styled(
                    row,
                    Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    }
}

fn render_tool_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    tool: &ToolActivityItem,
    spinner: &str,
) {
    let (glyph, glyph_color) = match tool.state {
        ToolCardState::Running => (spinner, CYAN),
        ToolCardState::Succeeded => ("✓", GREEN),
        ToolCardState::Failed => ("✗", RED),
    };
    let verb = match tool.name.as_str() {
        "explore" => "Explore",
        "modify" => "Modify",
        "race" => "Race",
        "read" => "Read",
        "edit" => "Edit",
        "write" => "Write",
        "shell" => "Run",
        other => other,
    };
    let elapsed_suffix = tool.elapsed_ms.map(|ms| {
        if ms >= 1000 {
            format!("  {:.1}s", ms as f64 / 1000.0)
        } else {
            format!("  {ms}ms")
        }
    });

    let max_summary = width.saturating_sub(verb.len() + 14).max(12);
    let mut header = vec![
        Span::raw(margin.to_owned()),
        Span::styled(
            format!("{glyph} "),
            Style::default().fg(glyph_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{verb} "),
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            clamp_display(&tool.summary, max_summary),
            Style::default().fg(CYAN),
        ),
    ];
    if let Some(el) = elapsed_suffix {
        header.push(Span::styled(el, Style::default().fg(MUTED)));
    }
    lines.push(Line::from(header));

    // Edit unified diff lines.
    if let Some(diff) = &tool.diff {
        let diff_lines: Vec<&str> = diff
            .lines()
            .filter(|l| !l.starts_with("--- ") && !l.starts_with("+++ "))
            .collect();
        let shown = diff_lines.len().min(MAX_DIFF_PREVIEW_LINES);
        for dline in &diff_lines[..shown] {
            let trimmed = clamp_display(dline, width.saturating_sub(4).max(12));
            let pad_fill = " ".repeat(width.saturating_sub(4 + trimmed.chars().count()));
            if dline.starts_with("@@") {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(TRACK)),
                    Span::styled(trimmed, Style::default().fg(CYAN)),
                ]));
            } else if dline.starts_with('+') {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(GREEN)),
                    Span::styled(trimmed, Style::default().fg(GREEN).bg(DIFF_ADD_BG)),
                    Span::styled(pad_fill, Style::default().bg(DIFF_ADD_BG)),
                ]));
            } else if dline.starts_with('-') {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(RED)),
                    Span::styled(trimmed, Style::default().fg(RED).bg(DIFF_DEL_BG)),
                    Span::styled(pad_fill, Style::default().bg(DIFF_DEL_BG)),
                ]));
            } else {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(TRACK)),
                    Span::styled(trimmed, Style::default().fg(MUTED)),
                ]));
            }
        }
        if diff_lines.len() > shown {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled(
                    format!("  │ … {} more diff lines", diff_lines.len() - shown),
                    Style::default().fg(MUTED),
                ),
            ]));
        }
    }

    // Live shell tail viewport while running (or compact tail on error/spill).
    if tool.name == "sh" {
        let show_tail = matches!(tool.state, ToolCardState::Running | ToolCardState::Failed);
        if show_tail && !tool.live_output.trim().is_empty() {
            let tail_lines: Vec<&str> = tool.live_output.lines().collect();
            let take_n = if matches!(tool.state, ToolCardState::Running) {
                MAX_LIVE_SHELL_TAIL_LINES
            } else {
                4
            };
            let start = tail_lines.len().saturating_sub(take_n);
            for out_line in &tail_lines[start..] {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(TRACK)),
                    Span::styled(
                        clamp_display(out_line, width.saturating_sub(5).max(12)),
                        Style::default().fg(MUTED),
                    ),
                ]));
            }
        }
        if let Some(log) = &tool.spill_log_path {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("  │ ", Style::default().fg(TRACK)),
                Span::styled(
                    format!("full log: {}", clamp_display(log, width.saturating_sub(16).max(12))),
                    Style::default().fg(MUTED),
                ),
            ]));
        }
    } else if matches!(tool.state, ToolCardState::Failed)
        && let Some(err) = &tool.error_detail
    {
        let first_line = err.lines().next().unwrap_or(err);
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(RED)),
            Span::styled(
                clamp_display(first_line, width.saturating_sub(5).max(12)),
                Style::default().fg(RED),
            ),
        ]));
    }
}

/// Renders assistant Markdown into word-wrapped Ratatui lines with headings, bold/italic/inline
/// code spans, lists, blockquotes, and fenced code blocks.
pub fn render_markdown(lines: &mut Vec<Line<'static>>, margin: &str, width: usize, text: &str) {
    let mut in_fence = false;
    let code_w = width.saturating_sub(3).max(8);

    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(after) = trimmed.strip_prefix("```") {
            if !in_fence {
                in_fence = true;
                let lang = after.trim();
                let header = if lang.is_empty() {
                    "code".to_owned()
                } else {
                    lang.to_owned()
                };
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("┌ ", Style::default().fg(TRACK)),
                    Span::styled(header, Style::default().fg(MUTED)),
                ]));
            } else {
                in_fence = false;
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("└", Style::default().fg(TRACK)),
                ]));
            }
            continue;
        }

        if in_fence {
            let clipped = clamp_display(raw_line, code_w);
            let fill = " ".repeat(width.saturating_sub(2 + clipped.chars().count()));
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("│ ", Style::default().fg(TRACK).bg(SURFACE)),
                Span::styled(clipped, Style::default().fg(TEXT).bg(SURFACE)),
                Span::styled(fill, Style::default().bg(SURFACE)),
            ]));
            continue;
        }

        if trimmed.is_empty() {
            lines.push(Line::default());
            continue;
        }

        if let Some(h1) = trimmed.strip_prefix("# ") {
            for row in wrap_plain_text(h1, width) {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled(
                        row,
                        Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            continue;
        }
        if let Some(h2) = trimmed.strip_prefix("## ").or_else(|| trimmed.strip_prefix("### ")) {
            for row in wrap_plain_text(h2, width) {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled(
                        row,
                        Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            continue;
        }
        if let Some(quote) = trimmed.strip_prefix("> ") {
            for row in wrap_plain_text(quote, width.saturating_sub(2).max(8)) {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("│ ", Style::default().fg(TRACK)),
                    Span::styled(
                        row,
                        Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
                    ),
                ]));
            }
            continue;
        }
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            let wrapped = wrap_plain_text(item, width.saturating_sub(2).max(8));
            for (idx, row) in wrapped.into_iter().enumerate() {
                let mut spans = vec![Span::raw(margin.to_owned())];
                if idx == 0 {
                    spans.push(Span::styled("• ", Style::default().fg(CYAN)));
                } else {
                    spans.push(Span::raw("  "));
                }
                spans.extend(parse_inline_markdown(&row));
                lines.push(Line::from(spans));
            }
            continue;
        }

        for row in wrap_plain_text(raw_line, width) {
            let mut spans = vec![Span::raw(margin.to_owned())];
            spans.extend(parse_inline_markdown(&row));
            lines.push(Line::from(spans));
        }
    }
}

fn parse_inline_markdown(line: &str) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut buf = String::new();

    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), Style::default().fg(TEXT)));
        }
    };

    while i < n {
        if chars[i] == '`'
            && let Some(end) = chars[i + 1..].iter().position(|&c| c == '`')
        {
            flush(&mut buf, &mut spans);
            let code: String = chars[i + 1..i + 1 + end].iter().collect();
            spans.push(Span::styled(
                format!(" {code} "),
                Style::default().fg(CYAN).bg(SURFACE_ALT),
            ));
            i = i + 2 + end;
            continue;
        }
        if i + 1 < n
            && chars[i] == '*'
            && chars[i + 1] == '*'
            && let Some(end) = (i + 2..n.saturating_sub(1))
                .find(|&j| chars[j] == '*' && chars[j + 1] == '*')
        {
            flush(&mut buf, &mut spans);
            let bold: String = chars[i + 2..end].iter().collect();
            spans.push(Span::styled(
                bold,
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            ));
            i = end + 2;
            continue;
        }
        if chars[i] == '*'
            && let Some(end) = chars[i + 1..].iter().position(|&c| c == '*')
            && end > 0
        {
            flush(&mut buf, &mut spans);
            let italic: String = chars[i + 1..i + 1 + end].iter().collect();
            spans.push(Span::styled(
                italic,
                Style::default().fg(TEXT).add_modifier(Modifier::ITALIC),
            ));
            i = i + 2 + end;
            continue;
        }
        buf.push(chars[i]);
        i += 1;
    }
    flush(&mut buf, &mut spans);
    spans
}

fn wrap_plain_text(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut out = Vec::new();
    for raw_line in text.split('\n') {
        if raw_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_len = 0usize;
        for word in raw_line.split_inclusive(char::is_whitespace) {
            let word_len = word.chars().count();
            if current_len + word_len <= width {
                current.push_str(word);
                current_len += word_len;
            } else if current.is_empty() {
                // Hard-wrap a single token wider than the viewport.
                for ch in word.chars() {
                    if current_len >= width {
                        out.push(std::mem::take(&mut current));
                        current_len = 0;
                    }
                    current.push(ch);
                    current_len += 1;
                }
            } else {
                out.push(current.trim_end().to_owned());
                current = word.trim_start().to_owned();
                current_len = current.chars().count();
                while current_len > width {
                    let take: String = current.chars().take(width).collect();
                    let rest: String = current.chars().skip(width).collect();
                    out.push(take);
                    current = rest;
                    current_len = current.chars().count();
                }
            }
        }
        if !current.is_empty() {
            out.push(current.trim_end().to_owned());
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn preview_tool_target(name: &str, args_json: &str) -> String {
    let Ok(val) = serde_json::from_str::<Value>(args_json) else {
        return String::new();
    };
    match name {
        "explore" => val
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        "modify" | "race" => val
            .get("task")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        "read" | "edit" | "write" => val
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        "shell" => val
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    }
}

fn render_fork_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    fork: &ForkActivityItem,
    spinner: &str,
) {
    let badge_bg = match fork.kind {
        ForkKind::Explore => CYAN,
        ForkKind::Modify => GREEN,
        ForkKind::Race => PURPLE,
    };
    let status_span = if fork.running {
        Span::styled(
            format!(" {spinner} running ({} worker(s))", fork.total),
            Style::default().fg(CYAN),
        )
    } else if fork.succeeded > 0 {
        Span::styled(
            format!(" ✓ {}", clamp_display(&fork.summary, width.saturating_sub(28).max(16))),
            Style::default().fg(GREEN),
        )
    } else {
        Span::styled(
            format!(" ✗ {}", clamp_display(&fork.summary, width.saturating_sub(28).max(16))),
            Style::default().fg(RED),
        )
    };
    lines.push(Line::from(vec![
        Span::raw(margin.to_owned()),
        Span::styled(
            format!(" {} ", fork.kind.label().to_ascii_uppercase()),
            Style::default()
                .fg(BACKGROUND)
                .bg(badge_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" ({})", fork.backend), Style::default().fg(MUTED)),
        status_span,
    ]));

    let nested_margin = format!("{margin}  │ ");
    let nested_width = width.saturating_sub(4).max(16);
    for worker in &fork.workers {
        let winner_tag = if fork.winner_index == Some(worker.worker_index) {
            " ★ winner"
        } else {
            ""
        };
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  ├─ ", Style::default().fg(TRACK)),
            Span::styled(
                clamp_display(&worker.label, nested_width.saturating_sub(12).max(12)),
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(winner_tag.to_owned(), Style::default().fg(GREEN).add_modifier(Modifier::BOLD)),
        ]));
        for tool in &worker.tools {
            render_tool_block(lines, &nested_margin, nested_width, tool, spinner);
        }
    }

    if !fork.conflicts.is_empty() {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  ⚠ Conflicts: ", Style::default().fg(GOLD).add_modifier(Modifier::BOLD)),
            Span::styled(fork.conflicts.join(", "), Style::default().fg(GOLD)),
        ]));
    }
}

fn render_probe_card(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    probe: &ExploreResult,
) {
    let max_q = width.saturating_sub(24).max(12);
    lines.push(Line::from(vec![
        Span::raw(margin.to_owned()),
        Span::styled(
            " PROBE ",
            Style::default()
                .fg(BACKGROUND)
                .bg(PURPLE)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ", Style::default()),
        Span::styled(
            clamp_display(&probe.question, max_q),
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  ({} pins · {} scratch KV dropped)",
                probe.pins.len(),
                probe.deleted_continuations
            ),
            Style::default().fg(MUTED),
        ),
    ]));
    for row in wrap_plain_text(&probe.summary, width.saturating_sub(4).max(8)) {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(PURPLE)),
            Span::styled(row, Style::default().fg(TEXT)),
        ]));
    }
    for pin in &probe.pins {
        let loc = format!("{}:{}-{}", pin.path, pin.start_line, pin.end_line);
        let detail = clamp_display(&pin.note, width.saturating_sub(loc.len() + 8).max(12));
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(TRACK)),
            Span::styled(loc, Style::default().fg(CYAN)),
            Span::styled(" — ", Style::default().fg(MUTED)),
            Span::styled(detail, Style::default().fg(TEXT)),
        ]));
    }
}

fn clamp_display(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() && max_chars > 1 {
        let mut trimmed: String = head.chars().take(max_chars - 1).collect();
        trimmed.push('…');
        trimmed
    } else {
        head
    }
}

fn prev_char_boundary(s: &str, mut index: usize) -> usize {
    if index == 0 {
        return 0;
    }
    index -= 1;
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn next_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    index += 1;
    while index < s.len() && !s.is_char_boundary(index) {
        index += 1;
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

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen)?;
        TERMINAL_ACTIVE.store(true, Ordering::Release);
        Ok(Self)
    }

    fn restore_now() {
        if TERMINAL_ACTIVE.swap(false, Ordering::AcqRel) {
            let _ = disable_raw_mode();
            let _ = execute!(io::stdout(), Show, LeaveAlternateScreen);
        }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        Self::restore_now();
    }
}

enum WorkerCommand {
    RunTurn {
        prompt: String,
        cancel: watch::Receiver<bool>,
        steer_rx: mpsc::UnboundedReceiver<String>,
    },
    Probe {
        question: String,
        cancel: watch::Receiver<bool>,
    },
    Rewind(Option<usize>),
    Fork(Option<String>),
    Clear,
    Resume(Option<String>),
    ListSessions,
}

enum UiUpdate {
    Agent(AgentEvent),
    Approval(ApprovalRequest, oneshot::Sender<ApprovalDecision>),
    TurnFinished(Result<TurnResult, String>),
    ProbeFinished(Result<ExploreResult, String>),
    Rewound(Result<(TurnCheckpoint, SessionRecord), String>),
    Forked(Result<SessionRecord, String>),
    Cleared {
        session_id: String,
        continuation_id: String,
    },
    Resumed(Result<SessionRecord, String>),
    Sessions(Result<Vec<SessionRecord>, String>),
    Metrics(MetricsSnapshot),
}

struct ChannelApprovalHandler {
    tx: mpsc::UnboundedSender<UiUpdate>,
}

impl ApprovalHandler for ChannelApprovalHandler {
    fn approve<'a>(&'a self, request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision> {
        let tx = self.tx.clone();
        Box::pin(async move {
            let (resp_tx, resp_rx) = oneshot::channel();
            if tx.send(UiUpdate::Approval(request, resp_tx)).is_err() {
                return ApprovalDecision::Deny;
            }
            resp_rx.await.unwrap_or(ApprovalDecision::Deny)
        })
    }
}

/// Runs the interactive Flare Code TUI against an established [`AgentSession`].
pub async fn run_tui(
    session: AgentSession,
    initial_prompt: Option<String>,
) -> Result<(), HarnessError> {
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        return Err(HarnessError::Session {
            code: "NO_TTY".into(),
            message: "interactive TUI requires a terminal; use `flare-code exec <PROMPT>` for non-interactive runs".into(),
        });
    }

    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        TerminalGuard::restore_now();
        original_hook(info);
    }));

    let _guard = TerminalGuard::enter().map_err(|err| HarnessError::Session {
        code: "TTY_ERROR".into(),
        message: err.to_string(),
    })?;

    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout())).map_err(|err| {
        HarnessError::Session {
            code: "TTY_ERROR".into(),
            message: err.to_string(),
        }
    })?;
    let _ = terminal.clear();

    let mut state = TuiState::new(
        session.capabilities(),
        session.repo_root(),
        session.session_id().to_owned(),
        session.continuation_id().to_owned(),
    );

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCommand>();
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();

    // Poll `/metrics?format=json` independently of turn streaming.
    let metrics_client = session.client().clone();
    let metrics_tx = ui_tx.clone();
    let metrics_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            interval.tick().await;
            if let Ok(snap) = metrics_client.metrics().await
                && metrics_tx.send(UiUpdate::Metrics(snap)).is_err()
            {
                break;
            }
        }
    });

    // Dedicated session actor task keeps rendering and input strictly non-blocking.
    let worker_ui_tx = ui_tx.clone();
    let worker_task = tokio::spawn(async move {
        let mut session = session;
        let approval = ChannelApprovalHandler {
            tx: worker_ui_tx.clone(),
        };
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                WorkerCommand::RunTurn {
                    prompt,
                    cancel,
                    steer_rx,
                } => {
                    let tx_ev = worker_ui_tx.clone();
                    let res = session
                        .run_turn_steerable(
                            &prompt,
                            AnswerFormat::None,
                            cancel,
                            Some(steer_rx),
                            move |ev| {
                                let _ = tx_ev.send(UiUpdate::Agent(ev));
                            },
                            &approval,
                        )
                        .await
                        .map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::TurnFinished(res));
                }
                WorkerCommand::Probe { question, cancel } => {
                    let tx_ev = worker_ui_tx.clone();
                    let res = session
                        .run_probe_with_events(
                            &question,
                            cancel,
                            move |ev| {
                                let _ = tx_ev.send(UiUpdate::Agent(ev));
                            },
                            &approval,
                        )
                        .await
                        .map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::ProbeFinished(res));
                }
                WorkerCommand::Rewind(turn_index) => {
                    let res = session
                        .rewind(turn_index)
                        .await
                        .map(|cp| (cp, session.session_record().clone()))
                        .map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Rewound(res));
                }
                WorkerCommand::Fork(name) => {
                    let res = session.fork(name).map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Forked(res));
                }
                WorkerCommand::Clear => match session.clear().await {
                    Ok(()) => {
                        let _ = worker_ui_tx.send(UiUpdate::Cleared {
                            session_id: session.session_id().to_owned(),
                            continuation_id: session.continuation_id().to_owned(),
                        });
                    }
                    Err(err) => {
                        let _ = worker_ui_tx.send(UiUpdate::TurnFinished(Err(err.to_string())));
                    }
                },
                WorkerCommand::Resume(target) => {
                    let chosen = match target {
                        Some(id) => Ok(id),
                        None => session
                            .list_sessions()
                            .map_err(|e| e.to_string())
                            .and_then(|list| {
                                list.into_iter()
                                    .find(|s| s.session_id != session.session_id())
                                    .map(|s| s.session_id)
                                    .ok_or_else(|| "no previous saved sessions found".to_owned())
                            }),
                    };
                    let res = match chosen {
                        Ok(id) => session.resume(&id).await.map_err(|e| e.to_string()),
                        Err(msg) => Err(msg),
                    };
                    let _ = worker_ui_tx.send(UiUpdate::Resumed(res));
                }
                WorkerCommand::ListSessions => {
                    let res = session.list_sessions().map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Sessions(res));
                }
            }
        }
    });

    let mut active_cancel: Option<watch::Sender<bool>> = None;
    let mut active_steer: Option<mpsc::UnboundedSender<String>> = None;
    let mut queued_prompt: Option<String> = None;

    if let Some(prompt) = initial_prompt.filter(|p| !p.trim().is_empty()) {
        start_turn(&mut state, &cmd_tx, &mut active_cancel, &mut active_steer, prompt);
    }

    let mut should_quit = false;
    let mut last_tick = Instant::now();

    while !should_quit {
        // Drain pending async updates from session & metrics tasks.
        while let Ok(update) = ui_rx.try_recv() {
            match update {
                UiUpdate::Agent(ev) => state.apply_agent_event(ev),
                UiUpdate::Approval(request, responder) => {
                    state.pending_approval = Some(PendingApproval {
                        request,
                        responder: Some(responder),
                    });
                }
                UiUpdate::TurnFinished(result) => {
                    state.working = false;
                    state.steer_mode = false;
                    state.turn_started_at = None;
                    active_cancel = None;
                    active_steer = None;
                    match result {
                        Ok(done) => {
                            state.continuation_id = done.continuation_id;
                            if done.cancelled {
                                state.push_system_note("Turn cancelled.".into(), true);
                            }
                        }
                        Err(err) => {
                            state.push_system_note(format!("Error: {err}"), true);
                        }
                    }
                    if let Some(next_prompt) = queued_prompt.take() {
                        start_turn(
                            &mut state,
                            &cmd_tx,
                            &mut active_cancel,
                            &mut active_steer,
                            next_prompt,
                        );
                    }
                }
                UiUpdate::ProbeFinished(result) => {
                    state.working = false;
                    state.steer_mode = false;
                    state.turn_started_at = None;
                    active_cancel = None;
                    active_steer = None;
                    match result {
                        Ok(probe) => {
                            state.transcript.push(TranscriptItem::Probe(probe));
                            state.auto_follow = true;
                        }
                        Err(err) => {
                            state.push_system_note(format!("Probe failed: {err}"), true);
                        }
                    }
                }
                UiUpdate::Rewound(Ok((cp, record))) => {
                    state.continuation_id = record.continuation_id.clone();
                    state.transcript.clear();
                    for msg in &record.transcript_fallback {
                        match msg.role.as_str() {
                            "user" => state.transcript.push(TranscriptItem::User {
                                text: msg.text.clone(),
                            }),
                            "assistant" => state.transcript.push(TranscriptItem::Assistant {
                                thinking: msg.reasoning.clone().unwrap_or_default(),
                                text: msg.text.clone(),
                                streaming: false,
                            }),
                            _ => {}
                        }
                    }
                    let tree_note = cp
                        .git_tree_oid
                        .as_deref()
                        .map(|oid| format!(" · tree {}", &oid[..oid.len().min(10)]))
                        .unwrap_or_default();
                    state.push_system_note(
                        format!(
                            "Rewound to turn {} (continuation {}{tree_note}).",
                            cp.turn_index, cp.continuation_id
                        ),
                        false,
                    );
                }
                UiUpdate::Rewound(Err(err)) => {
                    state.push_system_note(format!("Rewind failed: {err}"), true);
                }
                UiUpdate::Forked(Ok(forked)) => {
                    state.push_system_note(
                        format!(
                            "Forked independent session {} ({}) at continuation {}.",
                            forked.session_id, forked.title, forked.continuation_id
                        ),
                        false,
                    );
                }
                UiUpdate::Forked(Err(err)) => {
                    state.push_system_note(format!("Fork failed: {err}"), true);
                }
                UiUpdate::Cleared {
                    session_id,
                    continuation_id,
                } => {
                    state.transcript.clear();
                    state.session_id = session_id;
                    state.continuation_id = continuation_id;
                    state.scroll_offset = 0;
                    state.auto_follow = true;
                    state.push_system_note("Started fresh session continuation.".into(), false);
                }
                UiUpdate::Resumed(Ok(record)) => {
                    state.session_id = record.session_id.clone();
                    state.continuation_id = record.continuation_id.clone();
                    state.transcript.clear();
                    for msg in &record.transcript_fallback {
                        match msg.role.as_str() {
                            "user" => state.transcript.push(TranscriptItem::User {
                                text: msg.text.clone(),
                            }),
                            "assistant" => state.transcript.push(TranscriptItem::Assistant {
                                thinking: msg.reasoning.clone().unwrap_or_default(),
                                text: msg.text.clone(),
                                streaming: false,
                            }),
                            _ => {}
                        }
                    }
                    state.push_system_note(
                        format!("Resumed session {} ({}).", record.session_id, record.title),
                        false,
                    );
                }
                UiUpdate::Resumed(Err(err)) => {
                    state.push_system_note(format!("Resume failed: {err}"), true);
                }
                UiUpdate::Sessions(Ok(list)) => {
                    if list.is_empty() {
                        state.push_system_note("No saved sessions for this repository.".into(), false);
                    } else {
                        let mut summary = String::from("Saved sessions:\n");
                        for rec in list.iter().take(10) {
                            let marker = if rec.session_id == state.session_id {
                                "*"
                            } else {
                                " "
                            };
                            let title = if rec.title.is_empty() {
                                "(untitled)"
                            } else {
                                rec.title.as_str()
                            };
                            summary.push_str(&format!("{marker} {}  {}\n", rec.session_id, title));
                        }
                        state.push_system_note(summary.trim_end().to_owned(), false);
                    }
                }
                UiUpdate::Sessions(Err(err)) => {
                    state.push_system_note(format!("Failed to list sessions: {err}"), true);
                }
                UiUpdate::Metrics(snap) => {
                    state.telemetry.push(Instant::now(), snap);
                }
            }
        }

        if last_tick.elapsed() >= Duration::from_millis(80) {
            state.spinner_tick = state.spinner_tick.wrapping_add(1);
            last_tick = Instant::now();
        }

        let _ = terminal.draw(|frame| state.render(frame));

        if event::poll(Duration::from_millis(40)).unwrap_or(false)
            && let Ok(ev) = event::read()
        {
            match ev {
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    handle_key_event(
                        &mut state,
                        key,
                        &cmd_tx,
                        &mut active_cancel,
                        &mut active_steer,
                        &mut queued_prompt,
                        &mut should_quit,
                    );
                }
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
    }

    metrics_task.abort();
    drop(cmd_tx);
    let _ = tokio::time::timeout(Duration::from_millis(200), worker_task).await;
    Ok(())
}

fn start_turn(
    state: &mut TuiState,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    active_cancel: &mut Option<watch::Sender<bool>>,
    active_steer: &mut Option<mpsc::UnboundedSender<String>>,
    prompt: String,
) {
    state.push_user_message(prompt.clone());
    state.working = true;
    state.steer_mode = false;
    state.turn_started_at = Some(Instant::now());
    let (tx, rx) = watch::channel(false);
    let (steer_tx, steer_rx) = mpsc::unbounded_channel();
    *active_cancel = Some(tx);
    *active_steer = Some(steer_tx);
    let _ = cmd_tx.send(WorkerCommand::RunTurn {
        prompt,
        cancel: rx,
        steer_rx,
    });
}

fn start_probe(
    state: &mut TuiState,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    active_cancel: &mut Option<watch::Sender<bool>>,
    active_steer: &mut Option<mpsc::UnboundedSender<String>>,
    question: String,
) {
    state.working = true;
    state.steer_mode = false;
    state.turn_started_at = Some(Instant::now());
    let (tx, rx) = watch::channel(false);
    *active_cancel = Some(tx);
    *active_steer = None;
    let _ = cmd_tx.send(WorkerCommand::Probe {
        question,
        cancel: rx,
    });
}

fn handle_key_event(
    state: &mut TuiState,
    key: KeyEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    active_cancel: &mut Option<watch::Sender<bool>>,
    active_steer: &mut Option<mpsc::UnboundedSender<String>>,
    queued_prompt: &mut Option<String>,
    should_quit: &mut bool,
) {
    // Handle inline approval prompt first.
    if state.pending_approval.is_some() {
        let decision = match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') => Some(ApprovalDecision::AllowOnce),
            KeyCode::Char('a') | KeyCode::Char('A') => Some(ApprovalDecision::AllowSession),
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => Some(ApprovalDecision::Deny),
            _ => None,
        };
        if let Some(decision) = decision
            && let Some(mut pending) = state.pending_approval.take()
            && let Some(responder) = pending.responder.take()
        {
            let _ = responder.send(decision);
        }
        return;
    }

    // Global shortcuts.
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('c') => {
                if state.working {
                    if let Some(cancel) = active_cancel {
                        let _ = cancel.send(true);
                    }
                } else if !state.composer.is_empty() {
                    state.composer.clear();
                } else {
                    *should_quit = true;
                }
                return;
            }
            KeyCode::Char('d') => {
                if state.composer.is_empty() && !state.working {
                    *should_quit = true;
                }
                return;
            }
            KeyCode::Char('t') => {
                state.thinking_expanded = !state.thinking_expanded;
                return;
            }
            KeyCode::Char('s') => {
                if state.working {
                    state.steer_mode = !state.steer_mode;
                }
                return;
            }
            KeyCode::Char('a') => {
                state.composer.move_home();
                return;
            }
            KeyCode::Char('e') => {
                state.composer.move_end();
                return;
            }
            KeyCode::Char('u') => {
                state.composer.delete_to_line_start();
                return;
            }
            KeyCode::Char('w') => {
                state.composer.delete_prev_word();
                return;
            }
            _ => {}
        }
    }

    // Escape closes steer mode first, cancels active turn, or closes slash popup.
    if key.code == KeyCode::Esc {
        if state.steer_mode {
            state.steer_mode = false;
        } else if state.working
            && let Some(cancel) = active_cancel
        {
            let _ = cancel.send(true);
        } else if state.composer.text().starts_with('/') {
            state.composer.clear();
        }
        return;
    }

    // Transcript scrolling.
    match key.code {
        KeyCode::PageUp => {
            state.scroll_up(state.last_viewport_height.saturating_sub(2).max(4));
            return;
        }
        KeyCode::PageDown => {
            state.scroll_down(state.last_viewport_height.saturating_sub(2).max(4));
            return;
        }
        KeyCode::Up if key.modifiers.contains(KeyModifiers::ALT) => {
            state.scroll_up((state.last_viewport_height / 2).max(4));
            return;
        }
        KeyCode::Down if key.modifiers.contains(KeyModifiers::ALT) => {
            state.scroll_down((state.last_viewport_height / 2).max(4));
            return;
        }
        KeyCode::End if key.modifiers.contains(KeyModifiers::CONTROL) || state.composer.is_empty() => {
            state.jump_to_bottom();
            return;
        }
        KeyCode::Up if key.modifiers.contains(KeyModifiers::SHIFT) => {
            state.scroll_up(1);
            return;
        }
        KeyCode::Down if key.modifiers.contains(KeyModifiers::SHIFT) => {
            state.scroll_down(1);
            return;
        }
        _ => {}
    }

    // Slash command popup navigation & Tab completion.
    let slash_matches = state.matching_slash_commands();
    if !slash_matches.is_empty() {
        match key.code {
            KeyCode::Up => {
                state.slash_selection = state.slash_selection.saturating_sub(1);
                return;
            }
            KeyCode::Down => {
                state.slash_selection =
                    (state.slash_selection + 1).min(slash_matches.len().saturating_sub(1));
                return;
            }
            KeyCode::Tab => {
                let idx = state.slash_selection.min(slash_matches.len() - 1);
                let chosen = slash_matches[idx];
                let completed = match chosen.name {
                    "/resume" | "/probe" | "/rewind" | "/fork" => format!("{} ", chosen.name),
                    other => other.to_owned(),
                };
                state.composer.set_text(completed);
                state.slash_selection = 0;
                return;
            }
            _ => {}
        }
    }

    // Composer editing & submission.
    match key.code {
        KeyCode::Enter => {
            if key
                .modifiers
                .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT)
            {
                state.composer.insert_char('\n');
                return;
            }
            let raw = state.composer.text().trim().to_owned();
            if raw.is_empty() {
                return;
            }
            // If a slash popup item is highlighted and the user typed a prefix like `/s`, complete it.
            let submitted = if !slash_matches.is_empty()
                && !slash_matches.iter().any(|c| c.name == raw)
            {
                let idx = state.slash_selection.min(slash_matches.len() - 1);
                slash_matches[idx].name.to_owned()
            } else {
                raw
            };
            state.composer.push_history(submitted.clone());
            state.composer.clear();
            state.slash_selection = 0;

            if state.steer_mode && state.working {
                state.steer_mode = false;
                if let Some(steer_tx) = active_steer.as_ref() {
                    let _ = steer_tx.send(submitted);
                } else {
                    *queued_prompt = Some(submitted);
                    state.push_system_note(
                        "Steering unavailable for this operation; queued follow-up.".into(),
                        false,
                    );
                }
            } else if submitted.starts_with('/') {
                execute_slash_command(
                    state,
                    &submitted,
                    cmd_tx,
                    active_cancel,
                    active_steer,
                    should_quit,
                );
            } else if state.working {
                *queued_prompt = Some(submitted);
                state.push_system_note("Queued prompt for after the active turn.".into(), false);
            } else {
                start_turn(state, cmd_tx, active_cancel, active_steer, submitted);
            }
        }
        KeyCode::Char(ch) => {
            state.composer.insert_char(ch);
            state.slash_selection = 0;
        }
        KeyCode::Backspace => {
            state.composer.backspace();
            state.slash_selection = 0;
        }
        KeyCode::Delete => state.composer.delete(),
        KeyCode::Left => state.composer.move_left(),
        KeyCode::Right => state.composer.move_right(),
        KeyCode::Home => state.composer.move_home(),
        KeyCode::End => state.composer.move_end(),
        KeyCode::Up => state.composer.move_up_or_history(),
        KeyCode::Down => state.composer.move_down_or_history(),
        _ => {}
    }
}

fn execute_slash_command(
    state: &mut TuiState,
    command: &str,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    active_cancel: &mut Option<watch::Sender<bool>>,
    active_steer: &mut Option<mpsc::UnboundedSender<String>>,
    should_quit: &mut bool,
) {
    let trimmed = command.trim();
    let mut parts = trimmed.split_whitespace();
    let head = parts.next().unwrap_or("");
    let rest = trimmed
        .strip_prefix(head)
        .map(str::trim)
        .unwrap_or("");
    match head {
        "/quit" | "/exit" => *should_quit = true,
        "/probe" => {
            if state.working {
                state.push_system_note("Wait for or cancel the active turn before /probe.".into(), true);
            } else if rest.is_empty() {
                state.push_system_note("Usage: /probe <question>".into(), true);
            } else {
                start_probe(
                    state,
                    cmd_tx,
                    active_cancel,
                    active_steer,
                    rest.to_owned(),
                );
            }
        }
        "/rewind" => {
            if state.working {
                state.push_system_note("Wait for or cancel the active turn before /rewind.".into(), true);
            } else if rest.is_empty() {
                let _ = cmd_tx.send(WorkerCommand::Rewind(None));
            } else {
                match rest.parse::<usize>() {
                    Ok(turn_idx) => {
                        let _ = cmd_tx.send(WorkerCommand::Rewind(Some(turn_idx)));
                    }
                    Err(_) => {
                        state.push_system_note(
                            format!("Invalid turn number {rest:?}. Usage: /rewind [turn]"),
                            true,
                        );
                    }
                }
            }
        }
        "/fork" => {
            if state.working {
                state.push_system_note("Wait for or cancel the active turn before /fork.".into(), true);
            } else {
                let name = (!rest.is_empty()).then(|| rest.to_owned());
                let _ = cmd_tx.send(WorkerCommand::Fork(name));
            }
        }
        "/clear" => {
            if state.working {
                state.push_system_note("Wait for or cancel the active turn before /clear.".into(), true);
            } else {
                let _ = cmd_tx.send(WorkerCommand::Clear);
            }
        }
        "/status" => {
            let grammar = if state.spec_grammar_badge {
                "speculative grammar delivery active"
            } else {
                "standard tool mode"
            };
            let metrics = state.telemetry.compact_label();
            let detail = format!(
                "Model: {}  |  Session: {}  |  Continuation: {}\nGrammar: {}{}",
                state.model_id,
                state.session_id,
                state.continuation_id,
                grammar,
                if metrics.is_empty() {
                    String::new()
                } else {
                    format!("\nTelemetry: {metrics}")
                }
            );
            state.push_system_note(detail, false);
        }
        "/sessions" => {
            let _ = cmd_tx.send(WorkerCommand::ListSessions);
        }
        "/resume" => {
            if state.working {
                state.push_system_note("Wait for or cancel the active turn before /resume.".into(), true);
            } else {
                let id = parts.next().map(str::to_owned);
                let _ = cmd_tx.send(WorkerCommand::Resume(id));
            }
        }
        other => {
            state.push_system_note(
                format!(
                    "Unknown command {other:?}. Available: /probe, /rewind, /fork, /clear, /status, /sessions, /resume, /quit"
                ),
                true,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    fn sample_state() -> TuiState {
        let caps = CapabilitiesResponse {
            model_id: "deepseek-ai/DeepSeek-V4.1-Flash".into(),
            strict_tools: true,
            speculative_grammar_delivery: true,
            allow_logprobs: true,
            ..Default::default()
        };
        let mut state = TuiState::new(
            &caps,
            Path::new("/data/workspace/flare"),
            "s-001".into(),
            "cont-1".into(),
        );
        let t0 = Instant::now();
        state.telemetry.push(
            t0,
            MetricsSnapshot {
                prefill_tokens: 1000,
                generated_tokens: 100,
                accepted_drafts: 40,
                draft_rounds: 20,
                request_kv_pages: 10,
                reserved_kv_pages: 5,
                cached_pages: 25,
                total_pages: 100,
                reused_tokens: 3000,
                ..Default::default()
            },
        );
        state.telemetry.push(
            t0 + Duration::from_secs(1),
            MetricsSnapshot {
                prefill_tokens: 1000,
                generated_tokens: 220,
                accepted_drafts: 100,
                draft_rounds: 40,
                request_kv_pages: 10,
                reserved_kv_pages: 5,
                cached_pages: 25,
                total_pages: 100,
                reused_tokens: 3000,
                ..Default::default()
            },
        );
        state
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let width = buf.area.width as usize;
        buf.content
            .chunks(width)
            .map(|row| row.iter().map(|c| c.symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn renders_cleanly_at_narrow_80x24_and_wide_140x40_across_all_views() {
        let mut state = sample_state();
        state.push_user_message("Refactor `parse_config` and run tests.".into());
        state.apply_agent_event(AgentEvent::TurnStarted {
            turn_id: "t-1".into(),
            prompt_tokens: 500,
            reused_tokens: 400,
            parent_prefix_tokens: 400,
            speculative_grammar_active: true,
        });
        state.apply_agent_event(AgentEvent::ReasoningDelta {
            text: "Checking src/lib.rs first.\nThen updating tests.".into(),
        });
        state.apply_agent_event(AgentEvent::ForkStarted {
            fork_id: "fork-1".into(),
            kind: ForkKind::Modify,
            labels: vec!["task 1: Refactor parse_config".into()],
            backend: "overlayfs".into(),
        });
        state.apply_agent_event(AgentEvent::WorkerToolCall {
            fork_id: "fork-1".into(),
            worker_index: 0,
            label: "task 1: Refactor parse_config".into(),
            call_id: "c1".into(),
            name: "edit".into(),
            arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
        });
        state.apply_agent_event(AgentEvent::WorkerToolResult {
            fork_id: "fork-1".into(),
            worker_index: 0,
            label: "task 1: Refactor parse_config".into(),
            card: ToolCard {
                call_id: "c1".into(),
                name: "edit".into(),
                arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
                summary: "src/lib.rs (+1 -1)".into(),
                content: "ok".into(),
                is_error: false,
                diff: Some(
                    "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,3 @@\n fn a() {\n-    1\n+    2\n }\n"
                        .into(),
                ),
                spill_log_path: None,
                elapsed_ms: 14,
            },
        });
        state.apply_agent_event(AgentEvent::WorkerToolCall {
            fork_id: "fork-1".into(),
            worker_index: 0,
            label: "task 1: Refactor parse_config".into(),
            call_id: "c2".into(),
            name: "shell".into(),
            arguments_json: r#"{"command":"cargo test"}"#.into(),
        });
        state.apply_agent_event(AgentEvent::WorkerShellOutput {
            fork_id: "fork-1".into(),
            worker_index: 0,
            call_id: "c2".into(),
            chunk: "running 12 tests\ntest result: ok.\n".into(),
        });
        state.apply_agent_event(AgentEvent::ForkCompleted {
            fork_id: "fork-1".into(),
            kind: ForkKind::Modify,
            succeeded: 1,
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: "merged 1/1 tasks (+1 -1)".into(),
        });
        state.apply_agent_event(AgentEvent::TextDelta {
            text: "## Summary\n\nUpdated `parse_config` in **src/lib.rs**:\n\n- Fixed default timeout\n\n```rust\npub fn answer() -> i32 { 42 }\n```\n".into(),
        });

        for (w, h) in [(80, 24), (140, 40)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            terminal.draw(|f| state.render(f)).unwrap();
            let rendered = buffer_text(&terminal);
            assert!(rendered.contains("FLARE"), "missing brand pill at {w}x{h}");
            assert!(rendered.contains("CODE"), "missing / CODE at {w}x{h}");
            if w >= 100 {
                assert!(
                    rendered.contains("SPEC+GRAMMAR"),
                    "missing [SPEC+GRAMMAR] badge at {w}x{h}"
                );
            }
            assert!(rendered.contains("tok/s"), "missing telemetry at {w}x{h}");
        }

        // Slash popup + approval strip + scrolled-up pill also render cleanly without panics.
        state.composer.set_text("/s".into());
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
        terminal.draw(|f| state.render(f)).unwrap();
        let slash_screen = buffer_text(&terminal);
        assert!(slash_screen.contains("/status") && slash_screen.contains("/sessions"));

        state.composer.clear();
        state.pending_approval = Some(PendingApproval {
            request: ApprovalRequest {
                action: SafetyAction::ShellCommand {
                    command: "rm -rf build".into(),
                    cwd: ".".into(),
                    repo_root: "/repo".into(),
                },
                verdict: SafetyVerdict::RequiresApproval {
                    probability: Some(0.18),
                    reason: "below threshold".into(),
                },
            },
            responder: None,
        });
        terminal.draw(|f| state.render(f)).unwrap();
        let approval_screen = buffer_text(&terminal);
        assert!(approval_screen.contains("APPROVAL REQUIRED"));
        assert!(approval_screen.contains("0.18"));
        assert!(approval_screen.contains("[y]"));
        assert!(approval_screen.contains("[a]"));

        // Thinking toggle collapses/expands and scroll-up shows the floating Latest pill.
        state.pending_approval = None;
        for i in 0..30 {
            state.push_system_note(format!("log entry {i}"), false);
        }
        let mut tall = Terminal::new(TestBackend::new(100, 20)).unwrap();
        tall.draw(|f| state.render(f)).unwrap();
        state.scroll_up(10);
        tall.draw(|f| state.render(f)).unwrap();
        let scrolled = buffer_text(&tall);
        assert!(scrolled.contains("Latest (End)"));

        state.jump_to_bottom();
        state.transcript.clear();
        state.transcript.push(TranscriptItem::Assistant {
            thinking: "Step one.\nStep two.".into(),
            text: "Done.".into(),
            streaming: false,
        });
        state.thinking_expanded = false;
        tall.draw(|f| state.render(f)).unwrap();
        assert!(buffer_text(&tall).contains("▸ Thought"));
        state.thinking_expanded = true;
        tall.draw(|f| state.render(f)).unwrap();
        let expanded = buffer_text(&tall);
        assert!(expanded.contains("▾ Thought") && expanded.contains("Step two."));
    }

    #[test]
    fn composer_editing_multiline_and_history_work() {
        let mut c = Composer::default();
        c.insert_str("first prompt");
        c.push_history(c.text().to_owned());
        c.clear();
        c.insert_str("hello world");
        c.delete_prev_word();
        assert_eq!(c.text(), "hello ");
        c.insert_char('\n');
        c.insert_str("line two");
        assert_eq!(c.cursor_row_col(), (1, 8));
        c.move_home();
        assert_eq!(c.cursor_row_col(), (1, 0));
        c.move_up_or_history();
        assert_eq!(c.cursor_row_col(), (0, 0));
        c.move_up_or_history();
        assert_eq!(c.text(), "first prompt");
        c.move_down_or_history();
        assert_eq!(c.text(), "hello \nline two");
    }

    #[test]
    fn slash_commands_steer_mode_and_fork_cards_render_at_80x24_and_140x40() {
        use crate::HydratedPin;

        let mut state = sample_state();
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut active_cancel: Option<watch::Sender<bool>> = None;
        let mut active_steer: Option<mpsc::UnboundedSender<String>> = None;
        let mut queued_prompt: Option<String> = None;
        let mut should_quit = false;

        // 1. Slash autocomplete popup includes /probe, /rewind, and /fork.
        state.composer.set_text("/".into());
        let all_cmds: Vec<&str> = state
            .matching_slash_commands()
            .into_iter()
            .map(|c| c.name)
            .collect();
        assert!(all_cmds.contains(&"/probe"));
        assert!(all_cmds.contains(&"/rewind"));
        assert!(all_cmds.contains(&"/fork"));
        assert!(!all_cmds.contains(&"/race"));

        // 2. Dispatch /fork, /rewind, and /probe into WorkerCommands.
        state.composer.set_text("/fork experiment-1".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::Fork(Some(ref name))) if name == "experiment-1"
        ));

        state.composer.set_text("/rewind 2".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::Rewind(Some(2)))
        ));

        state.composer.set_text("/probe Where is parse_config?".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        assert!(state.working);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::Probe { ref question, .. }) if question == "Where is parse_config?"
        ));

        // 3. While working, Ctrl-S toggles [STEER] mode, Esc exits steer mode without cancelling.
        state.working = false;
        let (steer_tx, mut steer_rx) = mpsc::unbounded_channel();
        state.working = true;
        active_steer = Some(steer_tx);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        active_cancel = Some(cancel_tx);

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        assert!(state.steer_mode);

        // Render Probe card + Race fork card + events + [STEER] pill at 80x24 and 140x40.
        state.transcript.push(TranscriptItem::Probe(ExploreResult {
            question: "Where is parse_config?".into(),
            success: true,
            summary: "parse_config lives in src/lib.rs.".into(),
            pins: vec![HydratedPin {
                path: "src/lib.rs".into(),
                start_line: 42,
                end_line: 58,
                note: "defines parse_config".into(),
                snippet: "L42: pub fn parse_config() {}\n".into(),
            }],
            dropped_pins: 0,
            deleted_continuations: 2,
            formatted: String::new(),
        }));
        state.apply_agent_event(AgentEvent::ForkStarted {
            fork_id: "fork-race-1".into(),
            kind: ForkKind::Race,
            labels: vec!["attempt 1: fix parser".into(), "attempt 2: fix parser".into()],
            backend: "overlayfs".into(),
        });
        state.apply_agent_event(AgentEvent::ForkCompleted {
            fork_id: "fork-race-1".into(),
            kind: ForkKind::Race,
            succeeded: 1,
            total: 2,
            winner_index: Some(0),
            conflicts: Vec::new(),
            summary: "attempt 1 won (+3 -1)".into(),
        });
        state.apply_agent_event(AgentEvent::LoopBroken {
            reason: "consecutive 48-char substring repeated 4 times in reasoning".into(),
            kept_reasoning_chars: 96,
        });
        state.apply_agent_event(AgentEvent::ContextCompacted {
            before_tokens: 89000,
            after_tokens: 1200,
        });

        for (w, h) in [(80, 24), (140, 40)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            terminal.draw(|f| state.render(f)).unwrap();
            let screen = buffer_text(&terminal);
            assert!(screen.contains("[STEER]"), "missing [STEER] pill at {w}x{h}");
            assert!(
                screen.contains("RACE") || screen.contains("COMPACTED"),
                "missing fork/compaction badge at {w}x{h}"
            );
        }

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        assert!(!state.steer_mode);
        assert!(!*cancel_rx.borrow());

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        state.composer.set_text("Use a BTreeMap instead.".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut active_cancel,
            &mut active_steer,
            &mut queued_prompt,
            &mut should_quit,
        );
        assert!(!state.steer_mode);
        assert_eq!(
            steer_rx.try_recv().ok().as_deref(),
            Some("Use a BTreeMap instead.")
        );
        assert!(!should_quit);
    }
}
