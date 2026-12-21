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
    collections::{HashSet, VecDeque},
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use crossterm::{
    cursor::{MoveToColumn, Show},
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute,
    style::ResetColor,
    terminal::{Clear as CrosstermClear, ClearType, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal, TerminalOptions, Viewport,
    backend::{Backend, CrosstermBackend},
    layout::{Constraint, Layout, Position, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Paragraph, Widget},
};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};

use crate::{
    AgentEvent, AgentSession, AnswerFormat, ApprovalDecision, ApprovalHandler, ApprovalRequest,
    BoxFuture, ExploreResult, ForkKind, HarnessError, PendingSteer, SteerChannel, ToolCard,
    TurnCheckpoint, TurnResult,
    client::{
        DEFAULT_MDNS_DISCOVERY_TIMEOUT, DiscoveredServer, MetricsSnapshot, discover_servers,
    },
    orchestrator::DEFAULT_COMPACTION_THRESHOLD,
    proto::CapabilitiesResponse,
    safety::{SafetyAction, SafetyVerdict},
    session_store::{SessionRecord, StoredMessage, now_unix_ms},
    theme::{
        BUILTIN_THEMES, FLARE_DARK, Palette, TuiPreferences, default_tui_config_path, theme_index,
    },
};

// Default Flare palette constants aligned with `helios/src/server/dashboard.rs`.
pub const BACKGROUND: Color = FLARE_DARK.background;
pub const SURFACE: Color = FLARE_DARK.surface;
pub const SURFACE_ALT: Color = FLARE_DARK.surface_alt;
pub const MUTED: Color = FLARE_DARK.muted;
pub const TEXT: Color = FLARE_DARK.text;
pub const CYAN: Color = FLARE_DARK.cyan;
pub const GREEN: Color = FLARE_DARK.green;
pub const PURPLE: Color = FLARE_DARK.purple;
pub const GOLD: Color = FLARE_DARK.gold;
pub const RED: Color = FLARE_DARK.red;
pub const TRACK: Color = FLARE_DARK.track;
pub const DIFF_ADD_BG: Color = FLARE_DARK.diff_add_bg;
pub const DIFF_DEL_BG: Color = FLARE_DARK.diff_del_bg;
pub const APPROVAL_BG: Color = FLARE_DARK.approval_bg;

/// Name of the tool whose card streams live output and can spill its full output to a log file.
const SHELL_TOOL_NAME: &str = "shell";
const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const TELEMETRY_WINDOW: Duration = Duration::from_secs(2);
const MAX_LIVE_SHELL_TAIL_LINES: usize = 8;
/// Live shell tail lines shown inside a worker lane so streaming output stays inside the lane's
/// fixed scroll window without crowding out recent tool rows or causing height oscillation.
const MAX_FORK_SHELL_TAIL_LINES: usize = 3;
const MAX_DIFF_PREVIEW_LINES: usize = 28;
const MAX_COMPOSER_HEIGHT: u16 = 6;
/// Rows the live region keeps at the bottom of the screen: the composer, the footer, and the bodies
/// of the cards that are still running. It is a reserved height rather than one that follows the
/// content, so a growing diff or shell tail renders inside it instead of resizing the viewport.
const LIVE_VIEWPORT_ROWS: u16 = 26;
/// Rows one standalone card may take, whether it is still running or already settled: its header
/// row, an elision row, and the newest body rows.
const MAX_CARD_ROWS: usize = 12;
/// Body rows each active worker lane gets in its own independent scroll window (6 recent tool rows
/// plus 1 elision row, matching a running shell with 3 live output lines so lane height stays
/// steady as shell commands start and finish).
const LANE_BODY_ROWS_RUNNING: usize = 7;
/// Diff rows a transcript card may preview: the card bound less its header and one elision row, so
/// a large diff is cut where the card ends rather than by a second elision marker.
const MAX_CARD_DIFF_ROWS: usize = MAX_CARD_ROWS - 2;
/// Smallest live region worth reserving, so the composer and one live card always fit.
const MIN_LIVE_VIEWPORT_ROWS: u16 = 8;
/// Share of the screen the live region may take at most, leaving the rest as terminal scrollback.
const LIVE_VIEWPORT_SCREEN_SHARE_NUM: u16 = 3;
const LIVE_VIEWPORT_SCREEN_SHARE_DEN: u16 = 5;
/// Tool rows kept from the tail of each worker lane inside a live fork card, plus any older failed
/// row.
const MAX_FORK_LANE_ROWS_RUNNING: usize = 6;
/// Tool rows kept per worker lane after a fork card finishes, rendered as compact header rows, plus
/// any older failed row.
const MAX_FORK_LANE_ROWS_FINISHED: usize = 4;
/// Rendered-line target for one live worker lane. Older cards fall back to compact header rows until
/// the lane meets it; the newest card and failed rows keep their detail, so a lane can exceed the
/// target by those cards.
const MAX_FORK_LANE_LINES_RUNNING: usize = 14;

static TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Descriptor for a slash command shown in the composer autocomplete popup.
pub struct SlashCommandSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub description: &'static str,
}

const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/btw",
        usage: "/btw <q>",
        description: "Ask a read-only side question off-thread (works while busy)",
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
        description: "Open interactive saved-session selector (search & resume)",
    },
    SlashCommandSpec {
        name: "/servers",
        usage: "/servers",
        description: "Browse discovered Flare servers (mDNS + localhost) & switch live",
    },
    SlashCommandSpec {
        name: "/resume",
        usage: "/resume [id]",
        description: "Open session selector, or resume a specific session ID",
    },
    SlashCommandSpec {
        name: "/config",
        usage: "/config",
        description: "Open interactive configuration & theme panel",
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

/// Worker lane attached directly to its parent `explore` or `modify` tool card so single-task and
/// parallel multi-task transactions render with identical per-task headers and independent scroll
/// areas.
#[derive(Clone, Debug)]
pub struct ToolWorkerLane {
    pub fork_id: String,
    pub worker_index: u32,
    pub backend: String,
    pub running: bool,
    pub succeeded: bool,
    pub summary: String,
    pub tools: Vec<ToolActivityItem>,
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
    pub attached_images: Vec<String>,
    pub elapsed_ms: Option<u64>,
    pub worker: Option<ToolWorkerLane>,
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
    Steer {
        text: String,
        delivered_to_worker: bool,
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

/// Interactive session picker state opened by `/sessions` or bare `/resume`.
#[derive(Clone, Debug, Default)]
pub struct SessionPickerState {
    pub sessions: Vec<SessionRecord>,
    pub loading: bool,
    pub filter: String,
    pub selected: usize,
}

impl SessionPickerState {
    pub fn filtered_indices(&self) -> Vec<usize> {
        let query = self.filter.trim().to_ascii_lowercase();
        if query.is_empty() {
            return (0..self.sessions.len()).collect();
        }
        self.sessions
            .iter()
            .enumerate()
            .filter(|(_, rec)| {
                rec.title.to_ascii_lowercase().contains(&query)
                    || rec.session_id.to_ascii_lowercase().contains(&query)
                    || rec.model_id.to_ascii_lowercase().contains(&query)
            })
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Interactive server selector state opened by `/servers` (mDNS + localhost).
#[derive(Clone, Debug, Default)]
pub struct ServerPickerState {
    pub servers: Vec<DiscoveredServer>,
    pub loading: bool,
    pub filter: String,
    pub selected: usize,
}

impl ServerPickerState {
    pub fn filtered_indices(&self) -> Vec<usize> {
        let needle = self.filter.trim().to_ascii_lowercase();
        self.servers
            .iter()
            .enumerate()
            .filter(|(_, srv)| {
                if needle.is_empty() {
                    return true;
                }
                srv.name.to_ascii_lowercase().contains(&needle)
                    || srv.model_id.to_ascii_lowercase().contains(&needle)
                    || srv.url.to_ascii_lowercase().contains(&needle)
            })
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Interactive configuration panel state opened by `/config`.
#[derive(Clone, Debug, Default)]
pub struct ConfigPanelState {
    pub selected: usize,
}

/// Interactive theme picker state opened from the Theme row in `/config`.
#[derive(Clone, Debug)]
pub struct ThemePickerState {
    pub selected: usize,
    pub original_palette: Palette,
}

/// Active interactive modal panel rendered directly above the composer.
#[derive(Clone, Debug)]
pub enum ActivePanel {
    SessionPicker(SessionPickerState),
    ServerPicker(ServerPickerState),
    Config(ConfigPanelState),
    ThemePicker(ThemePickerState),
}

const CONFIG_ITEM_COUNT: usize = 7;

/// Complete renderable TUI state (pure value state separated from terminal I/O for direct testing).
pub struct TuiState {
    pub model_id: String,
    pub server_url: String,
    pub repo_name: String,
    pub session_id: String,
    pub continuation_id: String,
    pub spec_grammar_badge: bool,
    pub vision_enabled: bool,
    pub palette: Palette,
    pub show_telemetry: bool,
    pub allow_session: bool,
    pub worker_pane_rows: usize,
    pub compaction_threshold: f64,
    pub load_agents_md: bool,
    pub last_server_url: Option<String>,
    pub last_server_name: Option<String>,
    pub last_server_model: Option<String>,
    pub preferences_path: Option<PathBuf>,
    pub active_panel: Option<ActivePanel>,
    pub transcript: Vec<TranscriptItem>,
    pub thinking_expanded: bool,
    pub composer: Composer,
    pub slash_selection: usize,
    pub active_steer: Option<SteerChannel>,
    pub seen_worker_steer_ids: HashSet<u64>,
    pub working: bool,
    pub active_btws: usize,
    pub turn_started_at: Option<Instant>,
    pub spinner_tick: usize,
    /// Transcript items already consumed into scrollback (or whose remaining tail sits in
    /// `partial_commit_tail`), so committed history is never re-rendered on resize or `Ctrl-T`.
    pub committed_items: usize,
    /// Remaining uncommitted tail lines of a single settled item that was taller than the live
    /// window when its leading lines scrolled off into scrollback.
    partial_commit_tail: VecDeque<Line<'static>>,
    /// Baseline transcript rows of the live region (excluding transient popups such as approval,
    /// slash completion, pending steers, or interactive panels). A row is handed to scrollback
    /// only once it scrolls off this window, so nothing a reader is looking at is rewritten above
    /// the viewport.
    pub transcript_window_rows: usize,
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
            server_url: String::new(),
            repo_name,
            session_id,
            continuation_id,
            spec_grammar_badge: capabilities.speculative_grammar_delivery
                && capabilities.strict_tools,
            vision_enabled: capabilities.supports_vision,
            palette: FLARE_DARK,
            show_telemetry: true,
            allow_session: false,
            worker_pane_rows: LANE_BODY_ROWS_RUNNING,
            compaction_threshold: DEFAULT_COMPACTION_THRESHOLD,
            load_agents_md: true,
            last_server_url: None,
            last_server_name: None,
            last_server_model: None,
            preferences_path: None,
            active_panel: None,
            transcript: Vec::new(),
            thinking_expanded: false,
            composer: Composer::default(),
            slash_selection: 0,
            active_steer: None,
            seen_worker_steer_ids: HashSet::new(),
            working: false,
            active_btws: 0,
            turn_started_at: None,
            spinner_tick: 0,
            committed_items: 0,
            partial_commit_tail: VecDeque::new(),
            transcript_window_rows: 0,
            telemetry: TelemetryView::default(),
            pending_approval: None,
        }
    }

    /// Applies loaded persistent [`TuiPreferences`] to this state.
    pub fn apply_preferences(&mut self, prefs: &TuiPreferences) {
        self.palette = prefs.palette();
        self.allow_session = prefs.auto_approve_all;
        self.thinking_expanded = prefs.thinking_expanded;
        self.show_telemetry = prefs.show_telemetry;
        self.worker_pane_rows = prefs.clamped_worker_pane_rows();
        self.compaction_threshold = prefs.clamped_compaction_threshold();
        self.load_agents_md = prefs.load_agents_md;
        self.last_server_url = prefs.last_server_url.clone();
        self.last_server_name = prefs.last_server_name.clone();
        self.last_server_model = prefs.last_server_model.clone();
    }

    /// Snapshots current persistable TUI preferences.
    pub fn snapshot_preferences(&self) -> TuiPreferences {
        TuiPreferences {
            theme: self.palette.id.to_owned(),
            auto_approve_all: self.allow_session,
            thinking_expanded: self.thinking_expanded,
            show_telemetry: self.show_telemetry,
            worker_pane_rows: self.worker_pane_rows,
            compaction_threshold: self.compaction_threshold,
            load_agents_md: self.load_agents_md,
            last_server_url: self.last_server_url.clone(),
            last_server_name: self.last_server_name.clone(),
            last_server_model: self.last_server_model.clone(),
        }
    }

    /// Persists current preferences if `preferences_path` is configured.
    pub fn persist_preferences(&self) -> Result<(), String> {
        let Some(path) = &self.preferences_path else {
            return Ok(());
        };
        self.snapshot_preferences().save_to(path)
    }

    pub fn push_user_message(&mut self, text: String) {
        self.transcript.push(TranscriptItem::User { text });
    }

    pub fn push_system_note(&mut self, text: String, is_warning: bool) {
        self.transcript
            .push(TranscriptItem::SystemNote { text, is_warning });
    }

    /// Populates `self.transcript` from a persisted session's `transcript_fallback` messages so
    /// `--resume`, `/resume`, and `/rewind` restore full scrollback history (user prompts,
    /// assistant replies/thinking, and settled tool cards).
    pub fn load_transcript_fallback(&mut self, messages: &[StoredMessage]) {
        for msg in messages {
            match msg.role.as_str() {
                "user" => {
                    self.transcript.push(TranscriptItem::User {
                        text: msg.text.clone(),
                    });
                }
                "assistant" => {
                    let thinking = msg.reasoning.clone().unwrap_or_default();
                    if !thinking.is_empty() || !msg.text.is_empty() {
                        self.transcript.push(TranscriptItem::Assistant {
                            thinking,
                            text: msg.text.clone(),
                            streaming: false,
                        });
                    }
                    for tc in &msg.tool_calls {
                        let summary = preview_tool_target(&tc.name, &tc.arguments_json);
                        self.transcript.push(TranscriptItem::Tool(ToolActivityItem {
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                            state: ToolCardState::Succeeded,
                            summary,
                            diff: None,
                            live_output: String::new(),
                            error_detail: None,
                            spill_log_path: None,
                            attached_images: Vec::new(),
                            elapsed_ms: None,
                            worker: None,
                        }));
                    }
                }
                "tool" => {
                    let target_id = msg.tool_call_id.as_deref();
                    let target_name = msg.tool_name.as_deref();
                    if let Some(TranscriptItem::Tool(tool)) =
                        self.transcript.iter_mut().rev().find(|item| {
                            matches!(item, TranscriptItem::Tool(t) if {
                                target_id.is_some_and(|id| !id.is_empty() && t.call_id == id)
                                    || (target_id.is_none_or(str::is_empty)
                                        && target_name.is_some_and(|n| t.name == n))
                            })
                        })
                    {
                        let images = extract_attached_image_labels(&msg.text);
                        if !images.is_empty() {
                            tool.attached_images = images;
                        } else if !msg.image_urls.is_empty() {
                            tool.attached_images = (1..=msg.image_urls.len())
                                .map(|i| format!("image {i}"))
                                .collect();
                        }
                        if msg.is_error {
                            tool.state = ToolCardState::Failed;
                            tool.error_detail = Some(msg.text.clone());
                        }
                    }
                }
                _ => {}
            }
        }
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
                if let Some(TranscriptItem::Assistant { thinking, .. }) =
                    self.transcript.iter_mut().rev().find(|item| {
                        matches!(item, TranscriptItem::Assistant { streaming: true, .. })
                    })
                {
                    thinking.push_str(&text);
                }
            }
            AgentEvent::TextDelta { text } => {
                self.ensure_streaming_assistant();
                if let Some(TranscriptItem::Assistant { text: body, .. }) =
                    self.transcript.iter_mut().rev().find(|item| {
                        matches!(item, TranscriptItem::Assistant { streaming: true, .. })
                    })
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
                    attached_images: Vec::new(),
                    elapsed_ms: None,
                    worker: None,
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
                if !fork_id.starts_with("btw-") {
                    self.finish_streaming_assistant();
                }
                // Attach `explore` and `modify` workers directly to their parent tool cards so
                // 1-task and N-task batches share the exact same unified per-task card layout.
                if !fork_id.starts_with("btw-")
                    && matches!(kind, ForkKind::Explore | ForkKind::Modify)
                {
                    let parent_tool = match kind {
                        ForkKind::Explore => "explore",
                        ForkKind::Modify => "modify",
                        ForkKind::Race => "race",
                    };
                    let matching_indices: Vec<usize> = self
                        .transcript
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, item)| match item {
                            TranscriptItem::Tool(t)
                                if t.name == parent_tool
                                    && t.worker.is_none()
                                    && matches!(t.state, ToolCardState::Running) =>
                            {
                                Some(idx)
                            }
                            _ => None,
                        })
                        .collect();
                    if matching_indices.len() >= labels.len() && !labels.is_empty() {
                        let start = matching_indices.len() - labels.len();
                        for (worker_idx, &item_idx) in
                            matching_indices[start..].iter().enumerate()
                        {
                            if let Some(TranscriptItem::Tool(tool)) =
                                self.transcript.get_mut(item_idx)
                            {
                                tool.worker = Some(ToolWorkerLane {
                                    fork_id: fork_id.clone(),
                                    worker_index: worker_idx as u32,
                                    backend: backend.clone(),
                                    running: true,
                                    succeeded: false,
                                    summary: String::new(),
                                    tools: Vec::new(),
                                });
                            }
                        }
                        return;
                    }
                }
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
                if let Some(tools) =
                    self.find_worker_tools_mut(&fork_id, worker_index, Some(label))
                {
                    let preview = preview_tool_target(&name, &arguments_json);
                    tools.push(ToolActivityItem {
                        call_id,
                        name,
                        arguments_json,
                        state: ToolCardState::Running,
                        summary: preview,
                        diff: None,
                        live_output: String::new(),
                        error_detail: None,
                        spill_log_path: None,
                        attached_images: Vec::new(),
                        elapsed_ms: None,
                        worker: None,
                    });
                }
            }
            AgentEvent::WorkerShellOutput {
                fork_id,
                worker_index,
                call_id,
                chunk,
            } => {
                if let Some(tools) = self.find_worker_tools_mut(&fork_id, worker_index, None)
                    && let Some(tool) = tools.iter_mut().rev().find(|t| t.call_id == call_id)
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
                if let Some(tools) = self.find_worker_tools_mut(&fork_id, worker_index, None) {
                    if let Some(tool) = tools.iter_mut().rev().find(|t| t.call_id == card.call_id) {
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
                        tools.push(ToolActivityItem {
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
                            attached_images: Vec::new(),
                            elapsed_ms: Some(card.elapsed_ms),
                            worker: None,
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
                let mut matched_attached = false;
                for item in self.transcript.iter_mut().rev() {
                    if let TranscriptItem::Tool(tool) = item
                        && let Some(worker) = tool.worker.as_mut()
                        && worker.fork_id == fork_id
                    {
                        worker.running = false;
                        worker.succeeded = succeeded > 0;
                        worker.summary = summary.clone();
                        matched_attached = true;
                    }
                }
                if !matched_attached
                    && let Some(TranscriptItem::Fork(fork)) = self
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
                self.transcript.push(TranscriptItem::Steer {
                    text: message,
                    delivered_to_worker: false,
                });
            }
            AgentEvent::WorkerSteered {
                steer_id, message, ..
            } => {
                if self.seen_worker_steer_ids.insert(steer_id) {
                    self.transcript.push(TranscriptItem::Steer {
                        text: message,
                        delivered_to_worker: true,
                    });
                }
            }
            AgentEvent::Warning { message } => {
                self.push_system_note(message, true);
            }
        }
    }

    fn ensure_streaming_assistant(&mut self) {
        let has_streaming = self.transcript.iter().rev().any(|item| {
            matches!(
                item,
                TranscriptItem::Assistant {
                    streaming: true,
                    ..
                }
            )
        });
        if !has_streaming {
            self.transcript.push(TranscriptItem::Assistant {
                thinking: String::new(),
                text: String::new(),
                streaming: true,
            });
        }
    }

    fn finish_streaming_assistant(&mut self) {
        for item in self.transcript.iter_mut().rev() {
            if let TranscriptItem::Assistant { streaming, .. } = item
                && *streaming
            {
                *streaming = false;
                break;
            }
        }
    }

    fn apply_tool_card(&mut self, card: ToolCard) {
        let attached_images = extract_attached_image_labels(&card.content);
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
            tool.attached_images = attached_images;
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
            attached_images,
            elapsed_ms: Some(card.elapsed_ms),
            worker: None,
        }));
    }

    fn find_worker_tools_mut(
        &mut self,
        fork_id: &str,
        worker_index: u32,
        label: Option<String>,
    ) -> Option<&mut Vec<ToolActivityItem>> {
        let tool_idx = self.transcript.iter().rposition(|item| {
            matches!(
                item,
                TranscriptItem::Tool(tool)
                    if tool.worker.as_ref().is_some_and(|w| {
                        w.fork_id == fork_id && w.worker_index == worker_index
                    })
            )
        });
        if let Some(idx) = tool_idx {
            return match &mut self.transcript[idx] {
                TranscriptItem::Tool(tool) => tool.worker.as_mut().map(|w| &mut w.tools),
                _ => None,
            };
        }
        if let Some(TranscriptItem::Fork(fork)) = self
            .transcript
            .iter_mut()
            .rev()
            .find(|item| matches!(item, TranscriptItem::Fork(f) if f.fork_id == fork_id))
        {
            if let Some(pos) = fork
                .workers
                .iter()
                .position(|w| w.worker_index == worker_index)
            {
                return Some(&mut fork.workers[pos].tools);
            }
            if let Some(label) = label {
                fork.workers.push(ForkWorkerCard {
                    worker_index,
                    label,
                    tools: Vec::new(),
                });
                return fork.workers.last_mut().map(|w| &mut w.tools);
            }
        }
        None
    }

    /// Computes the independent body-row height for each currently running worker lane so 1 task
    /// gets `LANE_BODY_ROWS_RUNNING` rows, 2 parallel tasks get 2× total height (each with its own
    /// independent scroll window), and 3+ tasks scale down evenly to stay simultaneously visible.
    fn active_lane_body_rows(&self) -> usize {
        let start = self.committed_items.min(self.transcript.len());
        let mut active_lanes = 0usize;
        for item in &self.transcript[start..] {
            match item {
                TranscriptItem::Tool(tool)
                    if tool.worker.as_ref().is_some_and(|w| w.running) =>
                {
                    active_lanes += 1;
                }
                TranscriptItem::Fork(fork) if fork.running => {
                    active_lanes += fork.workers.len().max(1);
                }
                _ => {}
            }
        }
        let window = if self.transcript_window_rows == 0 {
            LIVE_VIEWPORT_ROWS.saturating_sub(4) as usize
        } else {
            self.transcript_window_rows
        };
        let target = self.worker_pane_rows.clamp(3, 12);
        if active_lanes <= 1 {
            target.min(window.saturating_sub(2).max(3))
        } else {
            (window / active_lanes)
                .saturating_sub(1)
                .clamp(3, target)
        }
    }

    pub fn matching_slash_commands(&self) -> Vec<&'static SlashCommandSpec> {
        if self.pending_approval.is_some() || self.active_panel.is_some() {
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

    /// Resets the scrollback commit cursor after replacing `self.transcript` (`/clear`, `/rewind`,
    /// `/resume`).
    pub fn reset_commit_cursor(&mut self) {
        self.committed_items = 0;
        self.partial_commit_tail.clear();
    }

    /// Returns the transcript rows that scrolled off the live window and advances the commit cursor.
    /// The event loop writes them above the live region with `Terminal::insert_before`, so they join
    /// the terminal's own scrollback and the terminal owns scrolling and selection for them.
    ///
    /// A row is handed over only once it no longer fits in the live window and its item can no
    /// longer change. Committed items are tracked by item index (with at most one partially
    /// committed tail frozen in `partial_commit_tail`), so terminal resizes and `Ctrl-T` toggles
    /// never duplicate or skip already-committed scrollback rows.
    pub fn take_commit(&mut self, width: usize) -> Vec<Line<'static>> {
        if self.transcript.is_empty() {
            return Vec::new();
        }
        self.committed_items = self.committed_items.min(self.transcript.len());

        let (pad, inner_width, margin, spinner) = self.transcript_geometry(width);
        let _ = pad;

        let mut item_blocks: Vec<(bool, Vec<Line<'static>>)> =
            Vec::with_capacity(self.transcript.len() - self.committed_items);
        let mut total_uncommitted = self.partial_commit_tail.len();
        let mut settled_lines = self.partial_commit_tail.len();
        let mut still_settled = true;

        for index in self.committed_items..self.transcript.len() {
            let settled = self.transcript_item_is_settled(index);
            if !settled {
                still_settled = false;
            }
            let block = self.render_transcript_item(index, &margin, inner_width, spinner);
            total_uncommitted += block.len();
            if still_settled {
                settled_lines += block.len();
            }
            item_blocks.push((settled, block));
        }

        let off_window = total_uncommitted.saturating_sub(self.transcript_window_rows);
        let mut to_commit = settled_lines.min(off_window);
        if to_commit == 0 {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(to_commit);
        while to_commit > 0
            && let Some(line) = self.partial_commit_tail.pop_front()
        {
            out.push(line);
            to_commit -= 1;
        }

        for (_, block) in item_blocks {
            if to_commit == 0 {
                break;
            }
            self.committed_items += 1;
            if block.len() <= to_commit {
                to_commit -= block.len();
                out.extend(block);
            } else {
                let mut iter = block.into_iter();
                out.extend(iter.by_ref().take(to_commit));
                self.partial_commit_tail.extend(iter);
                to_commit = 0;
            }
        }

        out
    }

    /// Renders one complete frame of the Flare Code TUI.
    pub fn render(&mut self, frame: &mut Frame) {
        let p = self.palette;
        let area = frame.area();
        frame.render_widget(
            Block::default().style(p.transcript_style()),
            area,
        );
        if area.width < 20 || area.height < 6 {
            return;
        }

        let slash_matches = self.matching_slash_commands();
        let slash_height = if slash_matches.is_empty() {
            0
        } else {
            (slash_matches.len() as u16).min(10) + 1
        };
        let approval_height = if self.pending_approval.is_some() { 4 } else { 0 };
        let pending_steers = self.pending_steers();
        let steer_height = pending_steers.len().min(3) as u16;
        let composer_lines = (self.composer.text().split('\n').count() as u16)
            .clamp(1, MAX_COMPOSER_HEIGHT);
        let composer_block_height = composer_lines + 2; // top hairline + lines + bottom hairline

        // Keep the scrollback commit window anchored to the baseline live area (without transient
        // approval/panel/slash/steer strips) so opening a popup does not flush extra rows into
        // scrollback.
        self.transcript_window_rows = area
            .height
            .saturating_sub(composer_block_height.saturating_add(1))
            .max(3) as usize;

        let max_panel_h = area
            .height
            .saturating_sub(
                composer_block_height
                    .saturating_add(1)
                    .saturating_add(approval_height)
                    .saturating_add(steer_height)
                    .saturating_add(3),
            )
            .min(12);
        let panel_height = self.active_panel_height(max_panel_h);

        let rows = Layout::vertical([
            Constraint::Min(3),
            Constraint::Length(approval_height),
            Constraint::Length(panel_height),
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
        if panel_height > 0 {
            self.render_active_panel(frame, rows[2]);
        }
        if slash_height > 0 {
            self.render_slash_popup(frame, rows[3], &slash_matches);
        }
        if steer_height > 0 {
            self.render_pending_steers(frame, rows[4], &pending_steers);
        }
        self.render_composer(frame, rows[5], !pending_steers.is_empty());
        self.render_footer(frame, rows[6]);
    }

    fn active_panel_height(&self, max_h: u16) -> u16 {
        if max_h < 3 {
            return 0;
        }
        match &self.active_panel {
            None => 0,
            Some(ActivePanel::SessionPicker(picker)) => {
                let items = if picker.loading {
                    1
                } else {
                    picker.filtered_indices().len().max(1)
                };
                ((items as u16) + 3).min(max_h)
            }
            Some(ActivePanel::ServerPicker(picker)) => {
                let items = if picker.loading {
                    1
                } else {
                    picker.filtered_indices().len().max(1)
                };
                ((items as u16) + 3).min(max_h)
            }
            Some(ActivePanel::Config(_)) => ((CONFIG_ITEM_COUNT as u16) + 3).min(max_h),
            Some(ActivePanel::ThemePicker(_)) => {
                ((BUILTIN_THEMES.len() as u16) + 3).min(max_h)
            }
        }
    }

    fn pending_steers(&self) -> Vec<PendingSteer> {
        if !self.working {
            return Vec::new();
        }
        self.active_steer
            .as_ref()
            .map(SteerChannel::pending_undelivered)
            .unwrap_or_default()
    }

    fn transcript_geometry(&self, width: usize) -> (usize, usize, String, &'static str) {
        let pad = if width >= 96 { 2usize } else { 1usize };
        let inner_width = width.saturating_sub(pad * 2).max(16);
        let margin = " ".repeat(pad);
        let spinner = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
        (pad, inner_width, margin, spinner)
    }

    fn transcript_item_is_settled(&self, index: usize) -> bool {
        let Some(item) = self.transcript.get(index) else {
            return true;
        };
        if !transcript_item_settled(item) {
            return false;
        }
        // Keep a folded parent tool card uncommitted until its single-worker fork has also finished.
        if let Some(fork) = folded_fork(&self.transcript, index)
            && fork.running
        {
            return false;
        }
        true
    }

    fn render_splash_lines(&self, margin: &str) -> Vec<Line<'static>> {
        let p = self.palette;
        vec![Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                "Enter send/steer · Shift+Enter newline · Ctrl-T thinking · Esc abort · /btw · /sessions · /servers · /config",
                Style::default().fg(p.muted),
            ),
        ])]
    }

    fn render_transcript_item(
        &self,
        index: usize,
        margin: &str,
        inner_width: usize,
        spinner: &str,
    ) -> Vec<Line<'static>> {
        let p = self.palette;
        let mut lines: Vec<Line<'static>> = Vec::new();
        let Some(item) = self.transcript.get(index) else {
            return lines;
        };
        match item {
            TranscriptItem::User { text } => {
                render_user_block(&mut lines, margin, inner_width, text, p);
                lines.push(Line::default());
            }
            TranscriptItem::Steer {
                text,
                delivered_to_worker,
            } => {
                render_steer_block(
                    &mut lines,
                    margin,
                    inner_width,
                    text,
                    *delivered_to_worker,
                    p,
                );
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
                        margin,
                        inner_width,
                        thinking,
                        *streaming && text.is_empty(),
                        self.thinking_expanded,
                        spinner,
                        p,
                    );
                }
                if !text.is_empty() {
                    render_markdown_with_palette(&mut lines, margin, inner_width, text, p);
                }
                if !thinking.is_empty() || !text.is_empty() {
                    lines.push(Line::default());
                }
            }
            TranscriptItem::Tool(tool) => {
                if let Some(worker) = &tool.worker {
                    let mut header = Vec::new();
                    render_tool_block(
                        &mut header,
                        &CardLayout {
                            margin,
                            width: inner_width,
                            spinner,
                            compact: false,
                            worker_header: Some((
                                worker.backend.as_str(),
                                worker.running,
                                worker.succeeded,
                                worker.summary.as_str(),
                            )),
                            diff_rows: MAX_CARD_DIFF_ROWS,
                            shell_tail_lines: MAX_LIVE_SHELL_TAIL_LINES,
                            palette: p,
                        },
                        tool,
                    );
                    lines.extend(header);
                    let lane_rows = self.active_lane_body_rows();
                    render_worker_lane_window(
                        &mut lines,
                        margin,
                        inner_width,
                        &worker.tools,
                        worker.running,
                        Some(lane_rows),
                        spinner,
                        p,
                    );
                    render_viewed_images(&mut lines, margin, inner_width, &tool.attached_images, p);
                    let next_is_tool = matches!(
                        self.transcript.get(index + 1),
                        Some(TranscriptItem::Tool(_))
                    );
                    if transcript_item_settled(item) && !next_is_tool {
                        lines.push(Line::default());
                    }
                } else {
                    // A single-worker standalone fork folds into this card, so the card carries
                    // the worker backend and, until its own result lands, the fork's outcome.
                    let folded = folded_fork(&self.transcript, index);
                    let mut card = Vec::new();
                    render_tool_block(
                        &mut card,
                        &CardLayout {
                            margin,
                            width: inner_width,
                            spinner,
                            compact: false,
                            worker_header: folded.map(|f| {
                                (
                                    f.backend.as_str(),
                                    f.running,
                                    f.succeeded > 0,
                                    f.summary.as_str(),
                                )
                            }),
                            diff_rows: MAX_CARD_DIFF_ROWS,
                            shell_tail_lines: MAX_LIVE_SHELL_TAIL_LINES,
                            palette: p,
                        },
                        tool,
                    );
                    lines.extend(clamp_card_rows(card, margin, true, p));
                    if folded.is_none() {
                        render_viewed_images(
                            &mut lines,
                            margin,
                            inner_width,
                            &tool.attached_images,
                            p,
                        );
                    }
                }
            }
            TranscriptItem::Fork(fork) => {
                let folded = index > 0 && folded_fork(&self.transcript, index - 1).is_some();
                let lane_rows = self.active_lane_body_rows();
                let mut block = Vec::new();
                render_fork_block(
                    &mut block,
                    margin,
                    inner_width,
                    fork,
                    spinner,
                    folded,
                    Some(lane_rows),
                    p,
                );
                lines.extend(block);
                if folded
                    && let Some(TranscriptItem::Tool(parent_tool)) = self.transcript.get(index - 1)
                {
                    render_viewed_images(
                        &mut lines,
                        margin,
                        inner_width,
                        &parent_tool.attached_images,
                        p,
                    );
                }
                if transcript_item_settled(item) {
                    lines.push(Line::default());
                }
            }
            TranscriptItem::Probe(probe) => {
                render_probe_card(&mut lines, margin, inner_width, probe, p);
                lines.push(Line::default());
            }
            TranscriptItem::SystemNote { text, is_warning } => {
                let accent = if *is_warning { p.gold } else { p.muted };
                for wrapped in wrap_plain_text(text, inner_width.saturating_sub(2).max(8)) {
                    lines.push(Line::from(vec![
                        Span::raw(margin.to_owned()),
                        Span::styled("│ ", Style::default().fg(accent)),
                        Span::styled(wrapped, Style::default().fg(accent)),
                    ]));
                }
                lines.push(Line::default());
            }
        }
        lines
    }

    /// Renders all uncommitted transcript rows (the frozen tail of any partially committed item
    /// followed by `self.transcript[self.committed_items..]`), returning them with the count of
    /// leading rows that are final. Empty sessions return the splash banner with `0` settled rows
    /// so the splash never commits into scrollback.
    fn uncommitted_transcript_lines(&self, width: usize) -> (Vec<Line<'static>>, usize) {
        let (_, inner_width, margin, spinner) = self.transcript_geometry(width);
        if self.transcript.is_empty() {
            return (self.render_splash_lines(&margin), 0);
        }
        let start = self.committed_items.min(self.transcript.len());
        let mut lines: Vec<Line<'static>> = self.partial_commit_tail.iter().cloned().collect();
        let mut settled_at: Option<usize> = None;
        for index in start..self.transcript.len() {
            if settled_at.is_none() && !self.transcript_item_is_settled(index) {
                settled_at = Some(lines.len());
            }
            lines.extend(self.render_transcript_item(index, &margin, inner_width, spinner));
        }
        let settled = settled_at.unwrap_or(lines.len());
        (lines, settled)
    }

    fn render_transcript(&mut self, frame: &mut Frame, area: Rect) {
        if area.height == 0 {
            return;
        }
        let (mut visible, _) = self.uncommitted_transcript_lines(area.width as usize);
        let height = area.height as usize;
        if visible.len() > height {
            visible.drain(..visible.len() - height);
        }
        let has_scrollback = self.committed_items > 0 || !self.partial_commit_tail.is_empty();
        let rows = if has_scrollback {
            // Once settled rows live in scrollback directly above `area.top()`, top-aligning keeps
            // the live transcript flush against scrollback with zero blank gap when cards grow or
            // settle; unused space stays cleanly between the live tail and the composer.
            visible
        } else {
            // Before anything has committed into scrollback, hug the composer so the splash and
            // opening turn sit naturally at the bottom of the terminal.
            let slack = height.saturating_sub(visible.len());
            let mut padded: Vec<Line<'static>> = vec![Line::default(); slack];
            padded.extend(visible);
            padded
        };
        frame.render_widget(
            Paragraph::new(rows).style(self.palette.transcript_style()),
            area,
        );
    }

    fn render_active_panel(&self, frame: &mut Frame, area: Rect) {
        match &self.active_panel {
            Some(ActivePanel::SessionPicker(picker)) => {
                self.render_session_picker(frame, area, picker);
            }
            Some(ActivePanel::ServerPicker(picker)) => {
                render_server_picker_widget(frame, area, picker, Some(&self.server_url), self.palette);
            }
            Some(ActivePanel::Config(cfg)) => {
                self.render_config_panel(frame, area, cfg);
            }
            Some(ActivePanel::ThemePicker(picker)) => {
                self.render_theme_picker(frame, area, picker);
            }
            None => {}
        }
    }

    fn render_session_picker(&self, frame: &mut Frame, area: Rect, picker: &SessionPickerState) {
        let p = self.palette;
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let avail = (area.width as usize).saturating_sub(pad * 2).max(16);
        let hairline = "─".repeat(area.width as usize);

        let filtered = picker.filtered_indices();
        let total = picker.sessions.len();
        let mut lines: Vec<Line<'static>> = Vec::with_capacity(area.height as usize);
        lines.push(Line::from(Span::styled(
            hairline,
            Style::default().fg(p.cyan),
        )));

        let mut header_spans = vec![
            Span::raw(margin.clone()),
            Span::styled(
                " SESSIONS ",
                Style::default()
                    .fg(p.badge_fg())
                    .bg(p.cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  {}/{total}", filtered.len()),
                Style::default().fg(p.muted),
            ),
        ];
        if !picker.filter.is_empty() {
            header_spans.push(Span::styled("  filter: ", Style::default().fg(p.muted)));
            header_spans.push(Span::styled(
                clamp_display(&picker.filter, 24),
                Style::default().fg(p.gold).add_modifier(Modifier::BOLD),
            ));
        }
        if area.width >= 84 {
            header_spans.push(Span::styled(
                "   (↑/↓ select · type filter · Enter resume · Esc close)",
                Style::default().fg(p.muted),
            ));
        }
        lines.push(Line::from(header_spans).style(Style::default().bg(p.surface)));

        let list_rows = (area.height as usize).saturating_sub(2).max(1);
        if picker.loading {
            lines.push(
                Line::from(vec![
                    Span::raw(margin.clone()),
                    Span::styled("  Loading saved sessions…", Style::default().fg(p.muted)),
                ])
                .style(Style::default().bg(p.surface)),
            );
        } else if filtered.is_empty() {
            let msg = if picker.sessions.is_empty() {
                "  No saved sessions with history for this repository."
            } else {
                "  No sessions match that filter."
            };
            lines.push(
                Line::from(vec![
                    Span::raw(margin.clone()),
                    Span::styled(msg, Style::default().fg(p.muted)),
                ])
                .style(Style::default().bg(p.surface)),
            );
        } else {
            let selected = picker.selected.min(filtered.len().saturating_sub(1));
            let window_start = if selected >= list_rows {
                selected + 1 - list_rows
            } else {
                0
            };
            let now_ms = now_unix_ms();
            for (offset, &rec_idx) in filtered
                .iter()
                .skip(window_start)
                .take(list_rows)
                .enumerate()
            {
                let rec = &picker.sessions[rec_idx];
                let is_sel = window_start + offset == selected;
                let is_cur = rec.session_id == self.session_id;
                let bg = if is_sel { p.surface_alt } else { p.surface };
                let title = if rec.title.trim().is_empty() {
                    "(untitled)"
                } else {
                    rec.title.trim()
                };
                let turns = rec
                    .transcript_fallback
                    .iter()
                    .filter(|m| m.role == "user")
                    .count();
                let age = format_relative_age(now_ms, rec.updated_unix_ms);
                let short_id: String = rec.session_id.chars().take(16).collect();
                let meta = format!("  {turns}t · {age} · {short_id}");
                let max_title = avail
                    .saturating_sub(6 + meta.chars().count())
                    .max(10);
                let title_str = clamp_display(title, max_title);
                let marker = if is_cur { "*" } else { " " };
                let used = 4 + title_str.chars().count() + meta.chars().count();
                let fill = " ".repeat(avail.saturating_sub(used));

                lines.push(pad_panel_row(
                    vec![
                        Span::styled(margin.clone(), Style::default().bg(bg)),
                        Span::styled(
                            if is_sel { "▸ " } else { "  " },
                            Style::default().fg(p.cyan).bg(bg).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("{marker} "),
                            Style::default().fg(if is_cur { p.green } else { p.muted }).bg(bg),
                        ),
                        Span::styled(
                            title_str,
                            Style::default()
                                .fg(if is_sel { p.cyan } else { p.text })
                                .bg(bg)
                                .add_modifier(if is_sel {
                                    Modifier::BOLD
                                } else {
                                    Modifier::empty()
                                }),
                        ),
                        Span::styled(fill, Style::default().bg(bg)),
                        Span::styled(meta, Style::default().fg(p.muted).bg(bg)),
                    ],
                    area.width as usize,
                    bg,
                ));
            }
        }

        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(p.surface)),
            area,
        );
    }

    fn render_config_panel(&self, frame: &mut Frame, area: Rect, cfg: &ConfigPanelState) {
        let p = self.palette;
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let avail = (area.width as usize).saturating_sub(pad * 2).max(16);
        let hairline = "─".repeat(area.width as usize);

        let mut lines: Vec<Line<'static>> = Vec::with_capacity(area.height as usize);
        lines.push(Line::from(Span::styled(
            hairline,
            Style::default().fg(p.purple),
        )));

        let mut header_spans = vec![
            Span::raw(margin.clone()),
            Span::styled(
                " CONFIG ",
                Style::default()
                    .fg(p.badge_fg())
                    .bg(p.purple)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        if area.width >= 76 {
            header_spans.push(Span::styled(
                "  (↑/↓ move · ←/→ change · Enter open/toggle · Esc close)",
                Style::default().fg(p.muted),
            ));
        }
        lines.push(Line::from(header_spans).style(Style::default().bg(p.surface)));

        let compaction_pct = (self.compaction_threshold * 100.0).round() as u32;
        let pane_label = match self.worker_pane_rows {
            0..=5 => format!("◀ Compact ({}) ▶", self.worker_pane_rows),
            6..=8 => format!("◀ Standard ({}) ▶", self.worker_pane_rows),
            n => format!("◀ Tall ({n}) ▶"),
        };
        let rows_spec: [(&str, String, &str); CONFIG_ITEM_COUNT] = [
            (
                "Theme",
                format!("◀ {} ▶", p.name),
                "Enter for all themes",
            ),
            (
                "Auto-approve all",
                if self.allow_session {
                    "On (approve all)".into()
                } else {
                    "Off (SystemOne asks)".into()
                },
                "Skip safety prompts (saved)",
            ),
            (
                "Thinking traces",
                if self.thinking_expanded {
                    "Expanded".into()
                } else {
                    "Collapsed".into()
                },
                "Default trace view (Ctrl-T)",
            ),
            (
                "Footer telemetry",
                if self.show_telemetry {
                    "Visible".into()
                } else {
                    "Hidden".into()
                },
                "tok/s · spec · KV · hit",
            ),
            (
                "Worker pane height",
                pane_label,
                "Rows per live task window",
            ),
            (
                "Auto-compaction",
                format!("◀ {compaction_pct}% ▶"),
                "Context occupancy threshold",
            ),
            (
                "Load AGENTS.md",
                if self.load_agents_md {
                    "Enabled".into()
                } else {
                    "Disabled".into()
                },
                "Repo guidance on /clear & start",
            ),
        ];

        let selected = cfg.selected.min(CONFIG_ITEM_COUNT - 1);
        let list_rows = (area.height as usize).saturating_sub(2).max(1);
        let window_start = if selected >= list_rows {
            selected + 1 - list_rows
        } else {
            0
        };
        for (offset, (label, value, hint)) in rows_spec
            .iter()
            .skip(window_start)
            .take(list_rows)
            .enumerate()
        {
            let idx = window_start + offset;
            let is_sel = idx == selected;
            let bg = if is_sel { p.surface_alt } else { p.surface };
            let value_color = if idx == 1 && self.allow_session {
                p.gold
            } else if is_sel {
                p.cyan
            } else {
                p.text
            };
            let mut spans = vec![
                Span::styled(margin.clone(), Style::default().bg(bg)),
                Span::styled(
                    if is_sel { "▸ " } else { "  " },
                    Style::default().fg(p.purple).bg(bg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{label:<20}"),
                    Style::default()
                        .fg(if is_sel { p.text } else { p.muted })
                        .bg(bg)
                        .add_modifier(if is_sel {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
                Span::styled(
                    format!("{value:<22}"),
                    Style::default()
                        .fg(value_color)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD),
                ),
            ];
            if idx == 0 {
                // Live palette swatches on the Theme row.
                spans.extend(theme_swatch_spans(p, bg));
                if avail >= 72 {
                    spans.push(Span::styled(
                        format!("  {hint}"),
                        Style::default().fg(p.muted).bg(bg),
                    ));
                }
            } else if avail >= 62 {
                spans.push(Span::styled(
                    (*hint).to_owned(),
                    Style::default().fg(p.muted).bg(bg),
                ));
            }
            lines.push(pad_panel_row(spans, area.width as usize, bg));
        }

        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(p.surface)),
            area,
        );
    }

    fn render_theme_picker(&self, frame: &mut Frame, area: Rect, picker: &ThemePickerState) {
        let p = self.palette;
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let avail = (area.width as usize).saturating_sub(pad * 2).max(16);
        let hairline = "─".repeat(area.width as usize);

        let mut lines: Vec<Line<'static>> = Vec::with_capacity(area.height as usize);
        lines.push(Line::from(Span::styled(
            hairline,
            Style::default().fg(p.purple),
        )));

        let mut header_spans = vec![
            Span::raw(margin.clone()),
            Span::styled(
                " THEMES ",
                Style::default()
                    .fg(p.badge_fg())
                    .bg(p.purple)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  {} presets", BUILTIN_THEMES.len()),
                Style::default().fg(p.muted),
            ),
        ];
        if area.width >= 76 {
            header_spans.push(Span::styled(
                "  (↑/↓ live preview · Enter apply · Esc revert)",
                Style::default().fg(p.muted),
            ));
        }
        lines.push(Line::from(header_spans).style(Style::default().bg(p.surface)));

        let list_rows = (area.height as usize).saturating_sub(2).max(1);
        let selected = picker.selected.min(BUILTIN_THEMES.len().saturating_sub(1));
        let window_start = if selected >= list_rows {
            selected + 1 - list_rows
        } else {
            0
        };
        for (offset, theme) in BUILTIN_THEMES
            .iter()
            .skip(window_start)
            .take(list_rows)
            .enumerate()
        {
            let idx = window_start + offset;
            let is_sel = idx == selected;
            let is_saved = theme.id == picker.original_palette.id;
            let bg = if is_sel { p.surface_alt } else { p.surface };
            let marker = if is_saved { "*" } else { " " };
            let mut spans = vec![
                Span::styled(margin.clone(), Style::default().bg(bg)),
                Span::styled(
                    if is_sel { "▸ " } else { "  " },
                    Style::default().fg(p.purple).bg(bg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{marker} "),
                    Style::default()
                        .fg(if is_saved { p.green } else { p.muted })
                        .bg(bg),
                ),
                Span::styled(
                    format!("{:<19}", theme.name),
                    Style::default()
                        .fg(if is_sel { p.cyan } else { p.text })
                        .bg(bg)
                        .add_modifier(if is_sel {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
            ];
            spans.extend(theme_swatch_spans(*theme, bg));
            if avail >= 58 {
                let max_desc = avail.saturating_sub(40).max(10);
                spans.push(Span::styled(
                    format!("  {}", clamp_display(theme.description, max_desc)),
                    Style::default().fg(p.muted).bg(bg),
                ));
            }
            lines.push(pad_panel_row(spans, area.width as usize, bg));
        }

        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(p.surface)),
            area,
        );
    }

    fn render_approval_strip(&self, frame: &mut Frame, area: Rect) {
        let Some(pending) = &self.pending_approval else {
            return;
        };
        let p = self.palette;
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
                probability: Some(prob),
                ..
            } => format!("SystemOne score {prob:.2} (< 0.85)"),
            SafetyVerdict::RequiresApproval {
                probability: None,
                reason,
            } => clamp_display(reason, avail.saturating_sub(4)),
            SafetyVerdict::Safe { probability } => format!("SystemOne {probability:.2}"),
        };

        let hairline = "─".repeat(area.width as usize);
        let lines = vec![
            Line::from(Span::styled(hairline, Style::default().fg(p.gold))),
            Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(
                    " APPROVAL REQUIRED ",
                    Style::default()
                        .fg(p.badge_fg())
                        .bg(p.gold)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("  {kind_label}  "), Style::default().fg(p.gold)),
                Span::styled(detail, Style::default().fg(p.text)),
            ])
            .style(Style::default().bg(p.approval_bg)),
            Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(score_note, Style::default().fg(p.muted)),
            ])
            .style(Style::default().bg(p.approval_bg)),
            Line::from(vec![
                Span::raw(margin),
                Span::styled("[y]", Style::default().fg(p.green).add_modifier(Modifier::BOLD)),
                Span::styled(" Allow once   ", Style::default().fg(p.text)),
                Span::styled("[a]", Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)),
                Span::styled(" Allow session   ", Style::default().fg(p.text)),
                Span::styled("[n/Esc]", Style::default().fg(p.red).add_modifier(Modifier::BOLD)),
                Span::styled(" Deny", Style::default().fg(p.text)),
            ])
            .style(Style::default().bg(p.approval_bg)),
        ];
        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(p.approval_bg)),
            area,
        );
    }

    fn render_slash_popup(
        &self,
        frame: &mut Frame,
        area: Rect,
        matches: &[&'static SlashCommandSpec],
    ) {
        let p = self.palette;
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let selected = self.slash_selection.min(matches.len().saturating_sub(1));
        let mut lines = Vec::with_capacity(matches.len() + 1);
        lines.push(Line::from(Span::styled(
            format!("{margin}Commands  (Tab complete · Enter run)"),
            Style::default().fg(p.muted),
        )));
        for (idx, cmd) in matches.iter().enumerate() {
            let is_sel = idx == selected;
            let bg = if is_sel { p.surface_alt } else { p.surface };
            let name_style = if is_sel {
                Style::default()
                    .fg(p.cyan)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.text).bg(bg)
            };
            let desc_style = Style::default().fg(p.muted).bg(bg);
            lines.push(
                Line::from(vec![
                    Span::styled(margin.clone(), Style::default().bg(p.background)),
                    Span::styled(if is_sel { "▎ " } else { "  " }, Style::default().fg(p.cyan).bg(bg)),
                    Span::styled(format!("{:<14}", cmd.usage), name_style),
                    Span::styled(cmd.description, desc_style),
                ])
                .style(Style::default().bg(bg)),
            );
        }
        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(p.background)),
            area,
        );
    }

    fn render_pending_steers(&self, frame: &mut Frame, area: Rect, pending: &[PendingSteer]) {
        let p = self.palette;
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let max_rows = area.height as usize;
        let mut lines = Vec::with_capacity(max_rows);

        let visible_count = if pending.len() > max_rows && max_rows > 1 {
            max_rows - 1
        } else {
            pending.len().min(max_rows)
        };
        let hidden = pending.len().saturating_sub(visible_count);

        if hidden > 0 {
            lines.push(Line::from(vec![
                Span::raw(margin.clone()),
                Span::styled(
                    format!("  … {hidden} earlier pending steer(s)"),
                    Style::default().fg(p.muted),
                ),
            ]));
        }

        let start = pending.len().saturating_sub(visible_count);
        for (offset, item) in pending[start..].iter().enumerate() {
            let is_last = start + offset + 1 == pending.len();
            let suffix = if is_last && area.width >= 76 {
                "  (↑ edit)"
            } else {
                ""
            };
            let max_text = (area.width as usize)
                .saturating_sub(pad + 14 + suffix.chars().count())
                .max(12);
            let single_line = item.text.replace('\n', " ↵ ");
            let mut spans = vec![
                Span::raw(margin.clone()),
                Span::styled(
                    " STEER ",
                    Style::default()
                        .fg(p.badge_fg())
                        .bg(p.gold)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(" ↳ ", Style::default().fg(p.gold)),
                Span::styled(
                    clamp_display(&single_line, max_text),
                    Style::default().fg(p.text),
                ),
            ];
            if !suffix.is_empty() {
                spans.push(Span::styled(suffix, Style::default().fg(p.muted)));
            }
            lines.push(Line::from(spans));
        }

        frame.render_widget(
            Paragraph::new(lines).style(Style::default().bg(p.background)),
            area,
        );
    }

    fn render_composer(&self, frame: &mut Frame, area: Rect, has_pending_steers: bool) {
        let p = self.palette;
        let pad = if area.width >= 96 { 2usize } else { 1usize };
        let margin = " ".repeat(pad);
        let hairline = "─".repeat(area.width as usize);
        let border_color = if has_pending_steers { p.gold } else { p.track };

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

        let prompt_color = if self.working { p.gold } else { p.cyan };
        if self.composer.is_empty() {
            let placeholder = if self.working {
                "Steer active turn… (Enter steer · /btw · Esc abort)"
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
                Span::styled(placeholder, Style::default().fg(p.muted)),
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
                    Span::styled((*line).to_owned(), Style::default().fg(p.text)),
                ]));
            }
        }

        lines.push(Line::from(Span::styled(
            hairline,
            Style::default().fg(border_color),
        )));
        frame.render_widget(
            Paragraph::new(lines).style(p.transcript_style()),
            area,
        );

        if self.pending_approval.is_none() && self.active_panel.is_none() {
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
        let p = self.palette;
        let mut left_spans: Vec<Span<'static>> = vec![
            Span::styled(
                " FLARE ",
                Style::default()
                    .fg(p.badge_fg())
                    .bg(p.cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" / CODE ", Style::default().fg(p.cyan)),
            Span::styled(
                clamp_display(&self.model_id, 26),
                Style::default().fg(p.text),
            ),
        ];
        if self.spec_grammar_badge && area.width >= 92 {
            left_spans.push(Span::styled(
                " [SPEC+GRAMMAR]",
                Style::default().fg(p.purple),
            ));
        }
        if area.width >= 100 {
            left_spans.push(Span::styled(
                format!(" · {}", clamp_display(&self.repo_name, 18)),
                Style::default().fg(p.muted),
            ));
        }

        let mut right_spans: Vec<Span<'static>> = Vec::new();
        if self.working {
            let spinner = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
            let secs = self
                .turn_started_at
                .map(|t| t.elapsed().as_secs())
                .unwrap_or(0);
            let btw_tag = if self.active_btws > 0 { " + btw" } else { "" };
            right_spans.push(Span::styled(
                format!("{spinner} Working… {secs}s{btw_tag}"),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ));
            if area.width >= 106 {
                right_spans.push(Span::styled(
                    " · Enter steer · Esc abort",
                    Style::default().fg(p.muted),
                ));
            } else if area.width >= 96 {
                right_spans.push(Span::styled(" · Esc abort", Style::default().fg(p.muted)));
            }
        } else if self.active_btws > 0 {
            let spinner = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
            right_spans.push(Span::styled(
                format!("{spinner} btw…"),
                Style::default().fg(p.purple).add_modifier(Modifier::BOLD),
            ));
            if area.width >= 92 {
                right_spans.push(Span::styled(" · Esc abort", Style::default().fg(p.muted)));
            }
        }
        if self.show_telemetry {
            let metrics_text = self.telemetry.compact_label();
            if !metrics_text.is_empty() {
                if !right_spans.is_empty() {
                    right_spans.push(Span::styled("  │  ", Style::default().fg(p.track)));
                }
                right_spans.push(Span::styled(metrics_text, Style::default().fg(p.muted)));
            }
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
                Style::default().fg(p.muted),
            ));
        }

        frame.render_widget(
            Paragraph::new(Line::from(all)).style(Style::default().bg(p.background)),
            area,
        );
    }
}

/// Extracts human-readable labels for images attached visually to a main-thread tool result
/// from the `Image pins (attached visually in order from disk):` section written by
/// [`crate::orchestrator::format_image_pins_block`].
fn extract_attached_image_labels(content: &str) -> Vec<String> {
    let mut in_section = false;
    let mut labels = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed == "Image pins (attached visually in order from disk):" {
            in_section = true;
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("[image ")
            && let Some((_, detail)) = rest.split_once("] ")
        {
            let detail = detail.trim();
            if !detail.is_empty() {
                labels.push(detail.to_owned());
            }
            continue;
        }
        if !trimmed.is_empty() && !trimmed.starts_with("[dropped ") {
            break;
        }
    }
    labels
}

fn render_server_picker_widget(
    frame: &mut Frame,
    area: Rect,
    picker: &ServerPickerState,
    current_url: Option<&str>,
    p: Palette,
) {
    let pad = if area.width >= 96 { 2usize } else { 1usize };
    let margin = " ".repeat(pad);
    let avail = (area.width as usize).saturating_sub(pad * 2).max(16);
    let hairline = "─".repeat(area.width as usize);

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(area.height as usize);
    lines.push(Line::from(Span::styled(
        hairline,
        Style::default().fg(p.cyan),
    )));

    let filtered = picker.filtered_indices();
    let mut header_spans = vec![
        Span::raw(margin.clone()),
        Span::styled(
            " SERVERS ",
            Style::default()
                .fg(p.badge_fg())
                .bg(p.cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("  {}/{}", filtered.len(), picker.servers.len()),
            Style::default().fg(p.muted),
        ),
    ];
    if !picker.filter.is_empty() {
        header_spans.push(Span::styled("  filter: ", Style::default().fg(p.muted)));
        header_spans.push(Span::styled(
            picker.filter.clone(),
            Style::default().fg(p.gold).add_modifier(Modifier::BOLD),
        ));
    } else if area.width >= 82 {
        header_spans.push(Span::styled(
            "  (type to filter · ↑/↓ select · Enter connect · Ctrl-R rescan · Esc close)",
            Style::default().fg(p.muted),
        ));
    }
    lines.push(pad_panel_row(header_spans, area.width as usize, p.surface));

    let list_rows = (area.height as usize).saturating_sub(2).max(1);
    if picker.loading {
        lines.push(pad_panel_row(
            vec![
                Span::styled(margin, Style::default().bg(p.surface)),
                Span::styled(
                    "  Scanning mDNS (_ai-gateway._tcp.local.) & localhost…",
                    Style::default().fg(p.muted).bg(p.surface),
                ),
            ],
            area.width as usize,
            p.surface,
        ));
    } else if filtered.is_empty() {
        let msg = if picker.servers.is_empty() {
            "  No Flare servers discovered (press Ctrl-R to rescan)."
        } else {
            "  No discovered servers match the current filter."
        };
        lines.push(pad_panel_row(
            vec![
                Span::styled(margin, Style::default().bg(p.surface)),
                Span::styled(msg, Style::default().fg(p.muted).bg(p.surface)),
            ],
            area.width as usize,
            p.surface,
        ));
    } else {
        let selected = picker.selected.min(filtered.len().saturating_sub(1));
        let window_start = if selected >= list_rows {
            selected + 1 - list_rows
        } else {
            0
        };
        let norm_current = current_url.map(|u| u.trim().trim_end_matches('/'));
        for (offset, &srv_idx) in filtered
            .iter()
            .skip(window_start)
            .take(list_rows)
            .enumerate()
        {
            let srv = &picker.servers[srv_idx];
            let is_sel = window_start + offset == selected;
            let is_cur = norm_current.is_some_and(|u| !u.is_empty() && srv.url.trim_end_matches('/') == u);
            let bg = if is_sel { p.surface_alt } else { p.surface };
            let marker = if is_cur { "*" } else { " " };
            let mut tags = Vec::new();
            if srv.supports_vision {
                tags.push("vision");
            }
            if srv.strict_tools_active {
                tags.push("spec");
            }
            if srv.is_local {
                tags.push("local");
            }
            let model_str = if srv.model_id.is_empty() {
                "(auth/unreachable)".to_owned()
            } else {
                srv.model_id.clone()
            };
            let tag_str = if tags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", tags.join(","))
            };
            let right_meta = format!("  {}{}", srv.url, tag_str);
            let name_col = clamp_display(&srv.name, 20);
            let name_padded = format!("{name_col:<20}");
            let max_model = avail
                .saturating_sub(4 + name_padded.chars().count() + 2 + right_meta.chars().count())
                .max(10);
            let model_disp = clamp_display(&model_str, max_model);
            let used = 4
                + name_padded.chars().count()
                + 2
                + model_disp.chars().count()
                + right_meta.chars().count();
            let fill = " ".repeat(avail.saturating_sub(used));

            lines.push(pad_panel_row(
                vec![
                    Span::styled(margin.clone(), Style::default().bg(bg)),
                    Span::styled(
                        if is_sel { "▸ " } else { "  " },
                        Style::default().fg(p.cyan).bg(bg).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{marker} "),
                        Style::default()
                            .fg(if is_cur { p.green } else { p.muted })
                            .bg(bg),
                    ),
                    Span::styled(
                        name_padded,
                        Style::default()
                            .fg(if is_sel { p.cyan } else { p.text })
                            .bg(bg)
                            .add_modifier(if is_sel {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            }),
                    ),
                    Span::styled("  ", Style::default().bg(bg)),
                    Span::styled(
                        model_disp,
                        Style::default()
                            .fg(if srv.reachable { p.text } else { p.muted })
                            .bg(bg),
                    ),
                    Span::styled(fill, Style::default().bg(bg)),
                    Span::styled(right_meta, Style::default().fg(p.muted).bg(bg)),
                ],
                area.width as usize,
                bg,
            ));
        }
    }

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(p.surface)),
        area,
    );
}

fn pad_panel_row(mut spans: Vec<Span<'static>>, width: usize, bg: Color) -> Line<'static> {
    let used: usize = spans.iter().map(|s| s.content.chars().count()).sum();
    if used < width {
        spans.push(Span::styled(
            " ".repeat(width - used),
            Style::default().bg(bg),
        ));
    }
    Line::from(spans).style(Style::default().bg(bg))
}

fn theme_swatch_spans(theme: Palette, row_bg: Color) -> Vec<Span<'static>> {
    let bg_swatch = if theme.background == Color::Reset {
        Span::styled("▒▒", Style::default().fg(theme.muted).bg(row_bg))
    } else {
        Span::styled("██", Style::default().fg(theme.background).bg(row_bg))
    };
    vec![
        bg_swatch,
        Span::styled(" ", Style::default().bg(row_bg)),
        Span::styled("██", Style::default().fg(theme.cyan).bg(row_bg)),
        Span::styled("██", Style::default().fg(theme.green).bg(row_bg)),
        Span::styled("██", Style::default().fg(theme.purple).bg(row_bg)),
        Span::styled("██", Style::default().fg(theme.gold).bg(row_bg)),
        Span::styled("██", Style::default().fg(theme.red).bg(row_bg)),
    ]
}

fn format_relative_age(now_ms: u64, updated_ms: u64) -> String {
    let diff_secs = now_ms.saturating_sub(updated_ms) / 1000;
    if diff_secs < 60 {
        "just now".into()
    } else if diff_secs < 3600 {
        format!("{}m ago", diff_secs / 60)
    } else if diff_secs < 86_400 {
        format!("{}h ago", diff_secs / 3600)
    } else {
        format!("{}d ago", diff_secs / 86_400)
    }
}

fn render_user_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    text: &str,
    p: Palette,
) {
    let content_w = width.saturating_sub(4).max(8);
    let wrapped = wrap_plain_text(text, content_w);
    for (idx, row) in wrapped.into_iter().enumerate() {
        let prefix = if idx == 0 { "› " } else { "  " };
        let used = 2 + 2 + row.chars().count();
        let fill = " ".repeat(width.saturating_sub(used));
        lines.push(Line::from(vec![
            Span::styled(margin.to_owned(), Style::default().bg(p.background)),
            Span::styled("▎ ", Style::default().fg(p.cyan).bg(p.surface)),
            Span::styled(
                prefix,
                Style::default()
                    .fg(p.cyan)
                    .bg(p.surface)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(row, Style::default().fg(p.text).bg(p.surface)),
            Span::styled(fill, Style::default().bg(p.surface)),
        ]));
    }
}

fn render_steer_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    text: &str,
    delivered_to_worker: bool,
    p: Palette,
) {
    let tag = if delivered_to_worker {
        "steered transaction"
    } else {
        "steered"
    };
    let header_used = 2 + 2 + tag.len();
    let header_fill = " ".repeat(width.saturating_sub(header_used));
    lines.push(Line::from(vec![
        Span::styled(margin.to_owned(), Style::default().bg(p.background)),
        Span::styled("▎ ", Style::default().fg(p.gold).bg(p.approval_bg)),
        Span::styled(
            "↳ ",
            Style::default()
                .fg(p.gold)
                .bg(p.approval_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            tag,
            Style::default()
                .fg(p.gold)
                .bg(p.approval_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(header_fill, Style::default().bg(p.approval_bg)),
    ]));
    let content_w = width.saturating_sub(4).max(8);
    for row in wrap_plain_text(text, content_w) {
        let used = 2 + 2 + row.chars().count();
        let fill = " ".repeat(width.saturating_sub(used));
        lines.push(Line::from(vec![
            Span::styled(margin.to_owned(), Style::default().bg(p.background)),
            Span::styled("▎ ", Style::default().fg(p.gold).bg(p.approval_bg)),
            Span::styled("  ", Style::default().bg(p.approval_bg)),
            Span::styled(row, Style::default().fg(p.text).bg(p.approval_bg)),
            Span::styled(fill, Style::default().bg(p.approval_bg)),
        ]));
    }
}

#[allow(clippy::too_many_arguments)]
fn render_thinking_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    thinking: &str,
    actively_streaming: bool,
    expanded: bool,
    spinner: &str,
    p: Palette,
) {
    let wrapped = wrap_plain_text(thinking.trim(), width.saturating_sub(4).max(8));
    let count = wrapped.len().max(1);
    if actively_streaming {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("│ ", Style::default().fg(p.purple)),
            Span::styled(
                format!("{spinner} Thinking…"),
                Style::default().fg(p.purple).add_modifier(Modifier::ITALIC),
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
                Span::styled("│ ", Style::default().fg(p.track)),
                Span::styled(
                    row.clone(),
                    Style::default().fg(p.muted).add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    } else if !expanded {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                format!("▸ Thought ({count} lines) · Ctrl-T to expand"),
                Style::default().fg(p.muted),
            ),
        ]));
    } else {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                format!("▾ Thought ({count} lines) · Ctrl-T to collapse"),
                Style::default().fg(p.purple),
            ),
        ]));
        for row in wrapped {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("│ ", Style::default().fg(p.track)),
                Span::styled(
                    row,
                    Style::default().fg(p.muted).add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    }
}

/// What a tool card is drawn with: the geometry every card shares, whether it is a compact row, the
/// worker metadata it heads, and how many diff / live shell tail rows it may preview.
struct CardLayout<'a> {
    margin: &'a str,
    width: usize,
    spinner: &'a str,
    /// Header row plus failure or spill-log line only, with no diff body and no live shell tail.
    compact: bool,
    /// Attached worker `(backend, running, succeeded, summary)` whose workspace and outcome this
    /// card carries on its header row.
    worker_header: Option<(&'a str, bool, bool, &'a str)>,
    /// Diff rows the preview may take, so a caller that owns a row budget keeps the whole card
    /// inside it with one `… N more diff lines` row instead of two elision markers.
    diff_rows: usize,
    /// Maximum live shell tail lines shown while a `shell` tool is running.
    shell_tail_lines: usize,
    /// Active theme palette.
    palette: Palette,
}

/// Renders one tool card: a header row plus, unless the layout is compact, the inline diff preview
/// and live shell tail.
fn render_tool_block(lines: &mut Vec<Line<'static>>, layout: &CardLayout<'_>, tool: &ToolActivityItem) {
    let CardLayout {
        margin,
        width,
        spinner,
        compact,
        worker_header,
        diff_rows,
        shell_tail_lines,
        palette: p,
    } = *layout;
    let (glyph, glyph_color) = match tool.state {
        ToolCardState::Running => (spinner, p.cyan),
        ToolCardState::Succeeded => ("✓", p.green),
        ToolCardState::Failed => ("✗", p.red),
    };
    let verb = match tool.name.as_str() {
        "explore" => "Explore",
        "modify" => "Modify",
        "race" => "Race",
        "read" => "Read",
        "view_image" => "View",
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

    // An attached worker names its workspace backend and, while this card still shows a spinner of
    // its own, the outcome reported when the fork finished.
    let mut fork_tail: Vec<Span<'static>> = Vec::new();
    if let Some((backend, running, succeeded, summary)) = worker_header {
        fork_tail.push(Span::styled(
            format!(" ({backend})"),
            Style::default().fg(p.muted),
        ));
        if matches!(tool.state, ToolCardState::Running) && !running {
            let (text, color) = if succeeded {
                (
                    format!(
                        " ✓ {}",
                        clamp_display(summary, width.saturating_sub(28).max(16))
                    ),
                    p.green,
                )
            } else {
                (
                    format!(
                        " ✗ {}",
                        clamp_display(summary, width.saturating_sub(28).max(16))
                    ),
                    p.red,
                )
            };
            fork_tail.push(Span::styled(text, Style::default().fg(color)));
        }
    }
    let tail_width: usize = fork_tail.iter().map(|span| span.content.chars().count()).sum();

    let max_summary = width.saturating_sub(verb.len() + 14 + tail_width).max(12);
    let mut header = vec![
        Span::raw(margin.to_owned()),
        Span::styled(
            format!("{glyph} "),
            Style::default().fg(glyph_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{verb} "),
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            clamp_display(&tool.summary, max_summary),
            Style::default().fg(p.cyan),
        ),
    ];
    header.extend(fork_tail);
    if let Some(el) = elapsed_suffix {
        header.push(Span::styled(el, Style::default().fg(p.muted)));
    }
    lines.push(Line::from(header));

    if compact {
        render_tool_footer(lines, margin, width, tool, p);
        return;
    }

    // Edit unified diff lines.
    if let Some(diff) = &tool.diff {
        let diff_lines: Vec<&str> = diff
            .lines()
            .filter(|l| !l.starts_with("--- ") && !l.starts_with("+++ "))
            .collect();
        let shown = diff_lines.len().min(diff_rows.min(MAX_DIFF_PREVIEW_LINES));
        for dline in &diff_lines[..shown] {
            let trimmed = clamp_display(dline, width.saturating_sub(4).max(12));
            let pad_fill = " ".repeat(width.saturating_sub(4 + trimmed.chars().count()));
            if dline.starts_with("@@") {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(p.track)),
                    Span::styled(trimmed, Style::default().fg(p.cyan)),
                ]));
            } else if dline.starts_with('+') {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(p.green)),
                    Span::styled(trimmed, Style::default().fg(p.green).bg(p.diff_add_bg)),
                    Span::styled(pad_fill, Style::default().bg(p.diff_add_bg)),
                ]));
            } else if dline.starts_with('-') {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(p.red)),
                    Span::styled(trimmed, Style::default().fg(p.red).bg(p.diff_del_bg)),
                    Span::styled(pad_fill, Style::default().bg(p.diff_del_bg)),
                ]));
            } else {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(p.track)),
                    Span::styled(trimmed, Style::default().fg(p.muted)),
                ]));
            }
        }
        if diff_lines.len() > shown {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled(
                    format!("  │ … {} more diff lines", diff_lines.len() - shown),
                    Style::default().fg(p.muted),
                ),
            ]));
        }
    }

    // Live shell tail viewport while running (or a short tail on failure).
    if tool.name == SHELL_TOOL_NAME {
        let show_tail = matches!(tool.state, ToolCardState::Running | ToolCardState::Failed);
        if show_tail && !tool.live_output.trim().is_empty() {
            let tail_lines: Vec<&str> = tool.live_output.lines().collect();
            let take_n = if matches!(tool.state, ToolCardState::Running) {
                shell_tail_lines
            } else {
                4
            };
            let start = tail_lines.len().saturating_sub(take_n);
            for out_line in &tail_lines[start..] {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("  │ ", Style::default().fg(p.track)),
                    Span::styled(
                        clamp_display(out_line, width.saturating_sub(5).max(12)),
                        Style::default().fg(p.muted),
                    ),
                ]));
            }
        }
    }

    render_tool_footer(lines, margin, width, tool, p);
}

fn render_viewed_images(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    attached_images: &[String],
    p: Palette,
) {
    for label in attached_images {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                "▣ Viewed image: ",
                Style::default().fg(p.purple).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                clamp_display(label, width.saturating_sub(17).max(12)),
                Style::default().fg(p.text),
            ),
        ]));
    }
}

/// Renders the spill-log pointer of a `shell` card and the first error line of a failed card. Both
/// rows print for a failed `shell` card that spilled, because the pointer and the failure are
/// separate facts.
fn render_tool_footer(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    tool: &ToolActivityItem,
    p: Palette,
) {
    if tool.name == SHELL_TOOL_NAME
        && let Some(log) = &tool.spill_log_path
    {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(p.track)),
            Span::styled(
                format!("full log: {}", clamp_display(log, width.saturating_sub(16).max(12))),
                Style::default().fg(p.muted),
            ),
        ]));
    }
    if matches!(tool.state, ToolCardState::Failed)
        && let Some(err) = &tool.error_detail
    {
        let first_line = err.lines().next().unwrap_or(err);
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(p.red)),
            Span::styled(
                clamp_display(first_line, width.saturating_sub(5).max(12)),
                Style::default().fg(p.red),
            ),
        ]));
    }
}

/// Renders assistant Markdown into word-wrapped Ratatui lines using the default Flare palette.
pub fn render_markdown(lines: &mut Vec<Line<'static>>, margin: &str, width: usize, text: &str) {
    render_markdown_with_palette(lines, margin, width, text, FLARE_DARK);
}

fn render_markdown_with_palette(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    text: &str,
    p: Palette,
) {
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
                    Span::styled("┌ ", Style::default().fg(p.track)),
                    Span::styled(header, Style::default().fg(p.muted)),
                ]));
            } else {
                in_fence = false;
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("└", Style::default().fg(p.track)),
                ]));
            }
            continue;
        }

        if in_fence {
            let clipped = clamp_display(raw_line, code_w);
            let fill = " ".repeat(width.saturating_sub(2 + clipped.chars().count()));
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("│ ", Style::default().fg(p.track).bg(p.surface)),
                Span::styled(clipped, Style::default().fg(p.text).bg(p.surface)),
                Span::styled(fill, Style::default().bg(p.surface)),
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
                        Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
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
                        Style::default().fg(p.text).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            continue;
        }
        if let Some(quote) = trimmed.strip_prefix("> ") {
            for row in wrap_plain_text(quote, width.saturating_sub(2).max(8)) {
                lines.push(Line::from(vec![
                    Span::raw(margin.to_owned()),
                    Span::styled("│ ", Style::default().fg(p.track)),
                    Span::styled(
                        row,
                        Style::default().fg(p.muted).add_modifier(Modifier::ITALIC),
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
                    spans.push(Span::styled("• ", Style::default().fg(p.cyan)));
                } else {
                    spans.push(Span::raw("  "));
                }
                spans.extend(parse_inline_markdown(&row, p));
                lines.push(Line::from(spans));
            }
            continue;
        }

        for row in wrap_plain_text(raw_line, width) {
            let mut spans = vec![Span::raw(margin.to_owned())];
            spans.extend(parse_inline_markdown(&row, p));
            lines.push(Line::from(spans));
        }
    }
}

fn parse_inline_markdown(line: &str, p: Palette) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut buf = String::new();

    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), Style::default().fg(p.text)));
        }
    };

    while i < n {
        if chars[i] == '`'
            && let Some(end) = chars[i + 1..].iter().position(|&c| c == '`')
        {
            flush(&mut buf, &mut spans);
            let code: String = chars[i + 1..i + 1 + end].iter().collect();
            spans.push(Span::styled(code, Style::default().fg(p.cyan).bg(p.surface)));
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
                Style::default().fg(p.text).add_modifier(Modifier::BOLD),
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
                Style::default().fg(p.text).add_modifier(Modifier::ITALIC),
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
        "read" | "view_image" | "edit" | "write" => val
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

/// Whether a transcript item can no longer change, so its rows can be written into terminal
/// scrollback and never redrawn.
fn transcript_item_settled(item: &TranscriptItem) -> bool {
    match item {
        TranscriptItem::Assistant { streaming, .. } => !*streaming,
        TranscriptItem::Tool(tool) => {
            !matches!(tool.state, ToolCardState::Running)
                && tool.worker.as_ref().is_none_or(|w| !w.running)
        }
        TranscriptItem::Fork(fork) => !fork.running,
        TranscriptItem::User { .. }
        | TranscriptItem::Steer { .. }
        | TranscriptItem::Probe(_)
        | TranscriptItem::SystemNote { .. } => true,
    }
}

/// Bounds the rows one card may take. When `pin_first_row` is true (a top-level tool card or an
/// unfolded fork with its own badge header), `rows[0]` stays pinned above the elision row. When
/// `pin_first_row` is false (a single-worker fork folded under its parent tool card), the header
/// already lives on the parent card, so no body row is pinned and any existing lane elision row
/// at `rows[0]` is absorbed instead of stacking two elision markers.
fn clamp_card_rows(
    rows: Vec<Line<'static>>,
    margin: &str,
    pin_first_row: bool,
    p: Palette,
) -> Vec<Line<'static>> {
    if rows.len() <= MAX_CARD_ROWS {
        return rows;
    }
    if pin_first_row {
        let keep = MAX_CARD_ROWS.saturating_sub(2);
        let mut iter = rows.into_iter();
        let header = iter.next();
        let body: Vec<Line<'static>> = iter.collect();
        let dropped = body.len().saturating_sub(keep);
        let start = body.len().saturating_sub(keep);

        let mut out = Vec::with_capacity(MAX_CARD_ROWS);
        out.extend(header);
        out.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                format!("  │ … {dropped} earlier row(s)"),
                Style::default().fg(p.muted),
            ),
        ]));
        out.extend(body.into_iter().skip(start));
        return out;
    }

    let keep = MAX_CARD_ROWS.saturating_sub(1);
    let mut body = rows;
    // Absorb a leading per-lane elision marker so a folded fork never stacks two elision rows.
    let leading_is_elision = body.first().is_some_and(|line| {
        line.spans
            .iter()
            .any(|s| s.content.contains("earlier tool call(s)"))
    });
    if leading_is_elision {
        body.remove(0);
    }
    let dropped = body.len().saturating_sub(keep) + usize::from(leading_is_elision);
    let start = body.len().saturating_sub(keep);

    let mut out = Vec::with_capacity(MAX_CARD_ROWS);
    out.push(Line::from(vec![
        Span::raw(margin.to_owned()),
        Span::styled(
            format!("  │ … {dropped} earlier row(s)"),
            Style::default().fg(p.muted),
        ),
    ]));
    out.extend(body.into_iter().skip(start));
    out
}

/// Rows the live region keeps at the bottom of a screen of `screen_height` rows. The height is
/// fixed for the session, so a running edit diff or a shell tail renders inside the region instead
/// of resizing it.
fn live_viewport_rows(screen_height: u16) -> u16 {
    let share = screen_height.saturating_mul(LIVE_VIEWPORT_SCREEN_SHARE_NUM)
        / LIVE_VIEWPORT_SCREEN_SHARE_DEN;
    LIVE_VIEWPORT_ROWS
        .min(share.max(MIN_LIVE_VIEWPORT_ROWS))
        .min(screen_height.max(1))
}

/// Writes final transcript rows into the terminal's own scrollback above the live region. The rows
/// carry the active palette's transcript style so a committed row matches its live rendering.
fn commit_rows<B: Backend>(
    terminal: &mut Terminal<B>,
    rows: Vec<Line<'static>>,
    palette: Palette,
) -> io::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let height = rows.len() as u16;
    let style = palette.transcript_style();
    terminal.insert_before(height, |buf| {
        Paragraph::new(rows)
            .style(style)
            .render(buf.area, buf);
    })
}

/// Returns the single-worker fork that renders beneath the tool card at `tool_index`, when that
/// card is the `explore`, `modify`, or `race` call that spawned it. Such a fork needs no badge or
/// lane header of its own: the card already names the task and carries the fork's backend and
/// outcome.
fn folded_fork(transcript: &[TranscriptItem], tool_index: usize) -> Option<&ForkActivityItem> {
    let Some(TranscriptItem::Tool(tool)) = transcript.get(tool_index) else {
        return None;
    };
    let Some(TranscriptItem::Fork(fork)) = transcript.get(tool_index + 1) else {
        return None;
    };
    if fork.fork_id.starts_with("btw-") {
        return None;
    }
    let parent_tool = match fork.kind {
        ForkKind::Explore => "explore",
        ForkKind::Modify => "modify",
        ForkKind::Race => "race",
    };
    (fork.workers.len() == 1 && tool.name == parent_tool).then_some(fork)
}

/// Status text and color for a fork: a spinner and worker count while it runs, otherwise a `✓` or
/// `✗` with the fork's summary.
fn fork_status(fork: &ForkActivityItem, width: usize, spinner: &str, p: Palette) -> (String, Color) {
    if fork.running {
        (format!(" {spinner} running ({} worker(s))", fork.total), p.cyan)
    } else if fork.succeeded > 0 {
        (
            format!(" ✓ {}", clamp_display(&fork.summary, width.saturating_sub(28).max(16))),
            p.green,
        )
    } else {
        (
            format!(" ✗ {}", clamp_display(&fork.summary, width.saturating_sub(28).max(16))),
            p.red,
        )
    }
}

/// Renders a fork card: the nested worker lanes (each independently bounded so multi-worker forks
/// scale cleanly in height and one busy worker can never clip another), plus the fork's own badge
/// and per-lane headers unless `folded` marks it as a single-worker fork headed by its parent card.
#[allow(clippy::too_many_arguments)]
fn render_fork_block(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    fork: &ForkActivityItem,
    spinner: &str,
    folded: bool,
    lane_body_rows: Option<usize>,
    p: Palette,
) {
    if !folded {
        let is_btw = fork.fork_id.starts_with("btw-");
        let badge_bg = if is_btw {
            p.purple
        } else {
            match fork.kind {
                ForkKind::Explore => p.cyan,
                ForkKind::Modify => p.green,
                ForkKind::Race => p.purple,
            }
        };
        let badge_label = if is_btw {
            " BTW ".to_owned()
        } else {
            format!(" {} ", fork.kind.label().to_ascii_uppercase())
        };
        let (status, status_color) = fork_status(fork, width, spinner, p);
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                badge_label,
                Style::default()
                    .fg(p.badge_fg())
                    .bg(badge_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" ({})", fork.backend), Style::default().fg(p.muted)),
            Span::styled(status, Style::default().fg(status_color)),
        ]));
    }

    let nested_width = width.saturating_sub(4).max(16);

    for worker in &fork.workers {
        if !folded {
            let winner_tag = if fork.winner_index == Some(worker.worker_index) {
                " ★ winner"
            } else {
                ""
            };
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled("  ├─ ", Style::default().fg(p.track)),
                Span::styled(
                    clamp_display(&worker.label, nested_width.saturating_sub(12).max(12)),
                    Style::default().fg(p.text).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    winner_tag.to_owned(),
                    Style::default().fg(p.green).add_modifier(Modifier::BOLD),
                ),
            ]));
        }
        render_worker_lane_window(
            lines,
            margin,
            width,
            &worker.tools,
            fork.running,
            lane_body_rows,
            spinner,
            p,
        );
    }

    if !fork.conflicts.is_empty() {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  ⚠ Conflicts: ", Style::default().fg(p.gold).add_modifier(Modifier::BOLD)),
            Span::styled(fork.conflicts.join(", "), Style::default().fg(p.gold)),
        ]));
    }
}

/// Renders one worker's independent bounded scroll area: tool rows (with older diffs collapsed and
/// running shell output capped to `MAX_FORK_SHELL_TAIL_LINES`), clamped strictly to `lane_body_rows`
/// when set so sibling workers never steal each other's rows or stack double elision markers.
#[allow(clippy::too_many_arguments)]
fn render_worker_lane_window(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    tools: &[ToolActivityItem],
    running: bool,
    lane_body_rows: Option<usize>,
    spinner: &str,
    p: Palette,
) {
    let nested_margin = format!("{margin}  │ ");
    let nested_width = width.saturating_sub(4).max(16);
    let (row_cap, line_budget, compact, shell_tail_lines) = if running {
        let budget = lane_body_rows.unwrap_or(MAX_FORK_LANE_LINES_RUNNING);
        let tail = if lane_body_rows.is_some() {
            MAX_FORK_SHELL_TAIL_LINES
        } else {
            MAX_LIVE_SHELL_TAIL_LINES
        };
        (MAX_FORK_LANE_ROWS_RUNNING, Some(budget), false, tail)
    } else {
        (
            MAX_FORK_LANE_ROWS_FINISHED,
            None,
            true,
            MAX_FORK_SHELL_TAIL_LINES,
        )
    };

    let (elided, cards) = render_fork_lane(
        tools,
        &nested_margin,
        nested_width,
        spinner,
        row_cap,
        line_budget,
        compact,
        shell_tail_lines,
        p,
    );

    let mut body: Vec<Line<'static>> = Vec::new();
    for card in cards {
        body.extend(card);
    }

    if let Some(limit) = lane_body_rows.filter(|_| running) {
        let limit = limit.max(2);
        if elided > 0 && body.len() < limit {
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled(
                    format!("  │ … {elided} earlier tool call(s)"),
                    Style::default().fg(p.muted),
                ),
            ]));
            lines.extend(body);
        } else if body.len() > limit || elided > 0 {
            let keep = limit.saturating_sub(1);
            let dropped = body.len().saturating_sub(keep) + elided;
            let start = body.len().saturating_sub(keep);
            lines.push(Line::from(vec![
                Span::raw(margin.to_owned()),
                Span::styled(
                    format!("  │ … {dropped} earlier row(s)"),
                    Style::default().fg(p.muted),
                ),
            ]));
            lines.extend(body.into_iter().skip(start));
        } else {
            lines.extend(body);
        }
        return;
    }

    if elided > 0 {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled(
                format!("  │ … {elided} earlier tool call(s)"),
                Style::default().fg(p.muted),
            ),
        ]));
    }
    lines.extend(body);
}

/// Renders one worker lane of a fork card, returning how many tool rows the lane elided together
/// with the rendered cards. The lane keeps the newest `row_cap` rows plus any older failed row, so
/// a failure cannot collapse out of sight. When `line_budget` is set, older cards fall back to
/// compact header rows until the lane meets it; the newest card and failed rows keep their detail.
#[allow(clippy::too_many_arguments)]
fn render_fork_lane(
    tools: &[ToolActivityItem],
    margin: &str,
    width: usize,
    spinner: &str,
    row_cap: usize,
    line_budget: Option<usize>,
    compact: bool,
    shell_tail_lines: usize,
    p: Palette,
) -> (usize, Vec<Vec<Line<'static>>>) {
    let first_kept = tools.len().saturating_sub(row_cap);
    let kept: Vec<&ToolActivityItem> = tools
        .iter()
        .enumerate()
        .filter(|(index, tool)| *index >= first_kept || matches!(tool.state, ToolCardState::Failed))
        .map(|(_, tool)| tool)
        .collect();
    let elided = tools.len() - kept.len();

    let render_card = |tool: &ToolActivityItem, collapsed: bool| {
        let mut card = Vec::new();
        render_tool_block(
            &mut card,
            &CardLayout {
                margin,
                width,
                spinner,
                compact: collapsed,
                worker_header: None,
                diff_rows: MAX_CARD_DIFF_ROWS,
                shell_tail_lines,
                palette: p,
            },
            tool,
        );
        card
    };
    let mut cards: Vec<Vec<Line<'static>>> = Vec::with_capacity(kept.len());
    let mut expanded: Vec<bool> = Vec::with_capacity(kept.len());
    for tool in &kept {
        cards.push(render_card(tool, compact));
        expanded.push(!compact);
    }

    if let Some(budget) = line_budget {
        let newest = kept.len().saturating_sub(1);
        for (index, tool) in kept.iter().enumerate() {
            let lane_lines: usize = cards.iter().map(Vec::len).sum();
            if lane_lines <= budget {
                break;
            }
            let pinned = index == newest || matches!(tool.state, ToolCardState::Failed);
            if pinned || !expanded[index] {
                continue;
            }
            cards[index] = render_card(tool, true);
            expanded[index] = false;
        }
    }

    (elided, cards)
}

fn render_probe_card(
    lines: &mut Vec<Line<'static>>,
    margin: &str,
    width: usize,
    probe: &ExploreResult,
    p: Palette,
) {
    let max_q = width.saturating_sub(24).max(12);
    lines.push(Line::from(vec![
        Span::raw(margin.to_owned()),
        Span::styled(
            " BTW ",
            Style::default()
                .fg(p.badge_fg())
                .bg(p.purple)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ", Style::default()),
        Span::styled(
            clamp_display(&probe.question, max_q),
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            if probe.image_pins.is_empty() {
                format!(
                    "  ({} pins · {} scratch KV dropped)",
                    probe.pins.len(),
                    probe.deleted_continuations
                )
            } else {
                format!(
                    "  ({} pins · {} image(s) · {} scratch KV dropped)",
                    probe.pins.len(),
                    probe.image_pins.len(),
                    probe.deleted_continuations
                )
            },
            Style::default().fg(p.muted),
        ),
    ]));
    for row in wrap_plain_text(&probe.summary, width.saturating_sub(4).max(8)) {
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(p.purple)),
            Span::styled(row, Style::default().fg(p.text)),
        ]));
    }
    for pin in &probe.pins {
        let loc = format!("{}:{}-{}", pin.path, pin.start_line, pin.end_line);
        let detail = clamp_display(&pin.note, width.saturating_sub(loc.len() + 8).max(12));
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(p.track)),
            Span::styled(loc, Style::default().fg(p.cyan)),
            Span::styled(" — ", Style::default().fg(p.muted)),
            Span::styled(detail, Style::default().fg(p.text)),
        ]));
    }
    for img in &probe.image_pins {
        let detail = clamp_display(&img.note, width.saturating_sub(img.path.len() + 12).max(12));
        lines.push(Line::from(vec![
            Span::raw(margin.to_owned()),
            Span::styled("  │ ", Style::default().fg(p.track)),
            Span::styled(format!("img {}", img.path), Style::default().fg(p.purple)),
            Span::styled(" — ", Style::default().fg(p.muted)),
            Span::styled(detail, Style::default().fg(p.text)),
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
    /// Enters raw mode without taking the screen or the mouse. The transcript is written into the
    /// terminal's own scrollback, so the terminal keeps scrolling and text selection, and mouse
    /// reporting stays off so a pane manager hands drags to its own selection.
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        TERMINAL_ACTIVE.store(true, Ordering::Release);
        Ok(Self)
    }

    fn restore_now() {
        if TERMINAL_ACTIVE.swap(false, Ordering::AcqRel) {
            let _ = disable_raw_mode();
            let _ = execute!(
                io::stdout(),
                ResetColor,
                MoveToColumn(0),
                CrosstermClear(ClearType::FromCursorDown),
                Show,
            );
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
        steer: SteerChannel,
    },
    Rewind(Option<usize>),
    Fork(Option<String>),
    Clear,
    Resume(Option<String>),
    ListSessions,
    DiscoverServers,
    SwitchServer {
        url: String,
        name: String,
    },
    ApplyConfig {
        allow_session: bool,
        compaction_threshold: f64,
        load_agents_md: bool,
    },
}

struct BtwCommand {
    id: u64,
    question: String,
    cancel: watch::Receiver<bool>,
}

struct BtwControl {
    tx: mpsc::UnboundedSender<BtwCommand>,
    next_id: u64,
    active_cancels: Vec<(u64, watch::Sender<bool>)>,
}

impl BtwControl {
    fn new(tx: mpsc::UnboundedSender<BtwCommand>) -> Self {
        Self {
            tx,
            next_id: 1,
            active_cancels: Vec::new(),
        }
    }

    fn spawn(&mut self, question: String) {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let (tx, rx) = watch::channel(false);
        self.active_cancels.push((id, tx));
        let _ = self.tx.send(BtwCommand {
            id,
            question,
            cancel: rx,
        });
    }

    fn cancel_all(&mut self) {
        for (_, cancel) in &self.active_cancels {
            let _ = cancel.send(true);
        }
    }

    fn remove(&mut self, id: u64) {
        self.active_cancels.retain(|(active_id, _)| *active_id != id);
    }
}

enum UiUpdate {
    Agent(AgentEvent),
    Capabilities(CapabilitiesResponse),
    Approval(ApprovalRequest, oneshot::Sender<ApprovalDecision>),
    TurnFinished(Result<TurnResult, String>),
    BtwFinished {
        id: u64,
        result: Result<ExploreResult, String>,
    },
    Rewound(Result<(TurnCheckpoint, SessionRecord), String>),
    Forked(Result<SessionRecord, String>),
    Cleared {
        session_id: String,
        continuation_id: String,
    },
    Resumed(Result<SessionRecord, String>),
    Sessions(Result<Vec<SessionRecord>, String>),
    Servers(Vec<DiscoveredServer>),
    ServerSwitched(Result<(String, String, CapabilitiesResponse, String, String), String>),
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

/// Interactive inline startup server picker shown when multiple Flare servers are discovered
/// via mDNS/localhost and the user's saved `(server, model)` preference was not matched.
///
/// Returns `Ok(Some(server))` when the user picks a server, or `Ok(None)` when cancelled.
pub async fn run_startup_server_picker(
    initial_servers: Vec<DiscoveredServer>,
    palette: Palette,
    api_key: Option<String>,
) -> Result<Option<DiscoveredServer>, HarnessError> {
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        return Ok(initial_servers.into_iter().next());
    }

    let _guard = TerminalGuard::enter().map_err(|err| HarnessError::Session {
        code: "TTY_ERROR".into(),
        message: err.to_string(),
    })?;
    let backend = CrosstermBackend::new(io::stdout());
    let screen_height = backend.size().map(|s| s.height).unwrap_or(24);
    let rows = ((initial_servers.len() as u16) + 4)
        .clamp(6, 14)
        .min(screen_height.max(4));
    let mut terminal = Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Inline(rows),
        },
    )
    .map_err(|err| HarnessError::Session {
        code: "TTY_ERROR".into(),
        message: err.to_string(),
    })?;

    let mut picker = ServerPickerState {
        servers: initial_servers,
        loading: false,
        filter: String::new(),
        selected: 0,
    };
    let (rescan_tx, mut rescan_rx) = mpsc::unbounded_channel::<Vec<DiscoveredServer>>();

    loop {
        while let Ok(fresh) = rescan_rx.try_recv() {
            picker.servers = fresh;
            picker.loading = false;
            picker.selected = 0;
        }
        terminal
            .draw(|frame| {
                let area = frame.area();
                frame.render_widget(Block::default().style(palette.transcript_style()), area);
                render_server_picker_widget(frame, area, &picker, None, palette);
            })
            .map_err(|err| HarnessError::Session {
                code: "TTY_ERROR".into(),
                message: err.to_string(),
            })?;

        if event::poll(Duration::from_millis(50)).unwrap_or(false)
            && let Ok(Event::Key(key)) = event::read()
            && key.kind == KeyEventKind::Press
        {
            if key.code == KeyCode::Esc
                || (key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.code == KeyCode::Char('c'))
            {
                let _ = terminal.clear();
                return Ok(None);
            }
            if (key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('r') | KeyCode::Char('R')))
                || key.code == KeyCode::F(5)
            {
                if !picker.loading {
                    picker.loading = true;
                    let tx = rescan_tx.clone();
                    let key_clone = api_key.clone();
                    tokio::spawn(async move {
                        let list =
                            discover_servers(key_clone.as_deref(), DEFAULT_MDNS_DISCOVERY_TIMEOUT)
                                .await;
                        let _ = tx.send(list);
                    });
                }
                continue;
            }
            let filtered = picker.filtered_indices();
            match key.code {
                KeyCode::Up => {
                    picker.selected = picker.selected.saturating_sub(1);
                }
                KeyCode::Down => {
                    picker.selected =
                        (picker.selected + 1).min(filtered.len().saturating_sub(1));
                }
                KeyCode::Enter => {
                    if let Some(&idx) = filtered.get(picker.selected) {
                        let chosen = picker.servers[idx].clone();
                        let _ = terminal.clear();
                        return Ok(Some(chosen));
                    }
                }
                KeyCode::Backspace => {
                    picker.filter.pop();
                    picker.selected = 0;
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    picker.filter.push(ch);
                    picker.selected = 0;
                }
                _ => {}
            }
        }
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

    // The live region reserves a fixed number of rows at the bottom of the screen. Settled
    // transcript rows are written above it with `insert_before` and join the terminal's own
    // scrollback, so the terminal scrolls and selects them.
    let backend = CrosstermBackend::new(io::stdout());
    let screen_height = backend.size().map(|size| size.height).unwrap_or(24);
    let live_rows = live_viewport_rows(screen_height);
    let mut terminal = Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Inline(live_rows),
        },
    )
    .map_err(|err| HarnessError::Session {
        code: "TTY_ERROR".into(),
        message: err.to_string(),
    })?;
    let prefs = TuiPreferences::load_default();
    let initial_palette = prefs.palette();
    // Push any pre-existing shell output cleanly off the visible screen into terminal scrollback
    // and paint the upper rows with the active theme's transcript background so the TUI opens
    // full-height with the live region anchored flush at the bottom of the pane.
    let pad_above = screen_height.saturating_sub(live_rows);
    if pad_above > 0 {
        let style = initial_palette.transcript_style();
        let _ = terminal.insert_before(pad_above, |buf| {
            Block::default().style(style).render(buf.area, buf);
        });
    }
    let _ = terminal.clear();

    let mut session = session;
    session.set_compaction_threshold(prefs.clamped_compaction_threshold());
    if prefs.auto_approve_all {
        session.set_allow_session(true);
    }

    let mut state = TuiState::new(
        session.capabilities(),
        session.repo_root(),
        session.session_id().to_owned(),
        session.continuation_id().to_owned(),
    );
    state.server_url = session.client().base_url().to_owned();
    state.apply_preferences(&prefs);
    state.allow_session = session.allow_session();
    state.compaction_threshold = session.compaction_threshold();
    state.load_agents_md = session.load_agents_md();
    state.preferences_path = Some(default_tui_config_path());
    // Pre-seed the baseline transcript window before frame 1 so `take_commit` never eagerly
    // flushes rows that still fit inside the live region on startup.
    state.transcript_window_rows = live_rows.saturating_sub(4).max(3) as usize;
    if !session.session_record().transcript_fallback.is_empty() {
        let record = session.session_record();
        state.load_transcript_fallback(&record.transcript_fallback);
        state.push_system_note(
            format!("Resumed session {} ({}).", record.session_id, record.title),
            false,
        );
    }

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCommand>();
    let (btw_tx, mut btw_rx) = mpsc::unbounded_channel::<BtwCommand>();
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiUpdate>();

    // Poll `/metrics?format=json` independently of turn streaming (follows live server switches).
    let (metrics_client_tx, metrics_client_rx) = watch::channel(session.client().clone());
    let metrics_tx = ui_tx.clone();
    let metrics_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            interval.tick().await;
            let client = metrics_client_rx.borrow().clone();
            if let Ok(snap) = client.metrics().await
                && metrics_tx.send(UiUpdate::Metrics(snap)).is_err()
            {
                break;
            }
        }
    });

    // Concurrent `/btw` dispatcher: runs read-only side questions off the live trunk continuation
    // without blocking or waiting on `worker_task` (follows live server switches).
    let (btw_handle_tx, btw_handle_rx) = watch::channel(session.btw_handle());
    let btw_ui_tx = ui_tx.clone();
    let btw_task = tokio::spawn(async move {
        while let Some(cmd) = btw_rx.recv().await {
            let handle = btw_handle_rx.borrow().clone();
            let ui_tx = btw_ui_tx.clone();
            tokio::spawn(async move {
                let approval = ChannelApprovalHandler { tx: ui_tx.clone() };
                let ev_tx = ui_tx.clone();
                let res = handle
                    .run_btw(
                        &cmd.question,
                        cmd.cancel,
                        None,
                        move |ev| {
                            let _ = ev_tx.send(UiUpdate::Agent(ev));
                        },
                        &approval,
                    )
                    .await
                    .map_err(|e| e.to_string());
                let _ = ui_tx.send(UiUpdate::BtwFinished {
                    id: cmd.id,
                    result: res,
                });
            });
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
                    steer,
                } => {
                    let tx_ev = worker_ui_tx.clone();
                    let res = session
                        .run_turn_steerable(
                            &prompt,
                            AnswerFormat::None,
                            cancel,
                            Some(steer),
                            move |ev| {
                                let _ = tx_ev.send(UiUpdate::Agent(ev));
                            },
                            &approval,
                        )
                        .await
                        .map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Capabilities(session.capabilities().clone()));
                    let _ = worker_ui_tx.send(UiUpdate::TurnFinished(res));
                }
                WorkerCommand::Rewind(turn_index) => {
                    let res = session
                        .rewind(turn_index)
                        .await
                        .map(|cp| (cp, session.session_record().clone()))
                        .map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Capabilities(session.capabilities().clone()));
                    let _ = worker_ui_tx.send(UiUpdate::Rewound(res));
                }
                WorkerCommand::Fork(name) => {
                    let res = session.fork(name).map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Forked(res));
                }
                WorkerCommand::Clear => match session.clear().await {
                    Ok(()) => {
                        let _ = worker_ui_tx
                            .send(UiUpdate::Capabilities(session.capabilities().clone()));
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
                                    .find(|s| {
                                        s.session_id != session.session_id()
                                            && !s.transcript_fallback.is_empty()
                                    })
                                    .map(|s| s.session_id)
                                    .ok_or_else(|| {
                                        "no previous saved sessions with history found".to_owned()
                                    })
                            }),
                    };
                    let res = match chosen {
                        Ok(id) => session.resume(&id).await.map_err(|e| e.to_string()),
                        Err(msg) => Err(msg),
                    };
                    let _ = worker_ui_tx.send(UiUpdate::Capabilities(session.capabilities().clone()));
                    let _ = worker_ui_tx.send(UiUpdate::Resumed(res));
                }
                WorkerCommand::ListSessions => {
                    let res = session.list_sessions().map_err(|e| e.to_string());
                    let _ = worker_ui_tx.send(UiUpdate::Sessions(res));
                }
                WorkerCommand::DiscoverServers => {
                    let servers = session.discover_servers().await;
                    let _ = worker_ui_tx.send(UiUpdate::Servers(servers));
                }
                WorkerCommand::SwitchServer { url, name } => {
                    let res = match session.switch_server(&url).await {
                        Ok(caps) => {
                            let _ = metrics_client_tx.send(session.client().clone());
                            let _ = btw_handle_tx.send(session.btw_handle());
                            Ok((
                                session.client().base_url().to_owned(),
                                name,
                                caps,
                                session.session_id().to_owned(),
                                session.continuation_id().to_owned(),
                            ))
                        }
                        Err(err) => Err(err.to_string()),
                    };
                    let _ = worker_ui_tx.send(UiUpdate::ServerSwitched(res));
                }
                WorkerCommand::ApplyConfig {
                    allow_session,
                    compaction_threshold,
                    load_agents_md,
                } => {
                    session.set_allow_session(allow_session);
                    session.set_compaction_threshold(compaction_threshold);
                    session.set_load_agents_md(load_agents_md);
                }
            }
        }
    });

    let mut active_cancel: Option<watch::Sender<bool>> = None;
    let mut btw = BtwControl::new(btw_tx);

    if let Some(prompt) = initial_prompt.filter(|p| !p.trim().is_empty()) {
        start_turn(&mut state, &cmd_tx, &mut active_cancel, prompt);
    }

    let mut should_quit = false;
    let mut last_tick = Instant::now();

    while !should_quit {
        // Drain pending async updates from session & metrics tasks.
        while let Ok(update) = ui_rx.try_recv() {
            match update {
                UiUpdate::Agent(ev) => state.apply_agent_event(ev),
                UiUpdate::Capabilities(caps) => {
                    if !caps.model_id.is_empty() {
                        state.model_id = caps.model_id;
                    }
                    state.spec_grammar_badge =
                        caps.speculative_grammar_delivery && caps.strict_tools;
                    state.vision_enabled = caps.supports_vision;
                }
                UiUpdate::Approval(request, responder) => {
                    state.pending_approval = Some(PendingApproval {
                        request,
                        responder: Some(responder),
                    });
                }
                UiUpdate::TurnFinished(result) => {
                    state.working = false;
                    state.active_steer = None;
                    state.seen_worker_steer_ids.clear();
                    state.turn_started_at = None;
                    active_cancel = None;
                    match result {
                        Ok(done) => {
                            state.continuation_id = done.continuation_id;
                            if done.cancelled {
                                state.push_system_note(
                                    "Turn cancelled (uncommitted edits discarded).".into(),
                                    true,
                                );
                            }
                        }
                        Err(err) => {
                            state.push_system_note(format!("Error: {err}"), true);
                        }
                    }
                }
                UiUpdate::BtwFinished { id, result } => {
                    state.active_btws = state.active_btws.saturating_sub(1);
                    btw.remove(id);
                    match result {
                        Ok(probe) => {
                            state.transcript.push(TranscriptItem::Probe(probe));
                        }
                        Err(err) => {
                            state.push_system_note(format!("Btw failed: {err}"), true);
                        }
                    }
                }
                UiUpdate::Rewound(Ok((cp, record))) => {
                    state.continuation_id = record.continuation_id.clone();
                    state.transcript.clear();
                    // Committed rows are already in the terminal's scrollback, so the restored
                    // transcript prints below them as fresh rows.
                    state.reset_commit_cursor();
                    state.load_transcript_fallback(&record.transcript_fallback);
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
                    // Committed rows are already in the terminal's scrollback; the fresh session
                    // starts printing below them.
                    state.reset_commit_cursor();
                    state.push_system_note("Started fresh session continuation.".into(), false);
                }
                UiUpdate::Resumed(Ok(record)) => {
                    state.session_id = record.session_id.clone();
                    state.continuation_id = record.continuation_id.clone();
                    state.transcript.clear();
                    // Committed rows are already in the terminal's scrollback, so the resumed
                    // transcript prints below them as fresh rows.
                    state.reset_commit_cursor();
                    state.load_transcript_fallback(&record.transcript_fallback);
                    state.push_system_note(
                        format!("Resumed session {} ({}).", record.session_id, record.title),
                        false,
                    );
                }
                UiUpdate::Resumed(Err(err)) => {
                    state.push_system_note(format!("Resume failed: {err}"), true);
                }
                UiUpdate::Sessions(Ok(list)) => {
                    let visible: Vec<_> = list
                        .into_iter()
                        .filter(|rec| {
                            rec.session_id == state.session_id
                                || !rec.transcript_fallback.is_empty()
                        })
                        .collect();
                    if let Some(ActivePanel::SessionPicker(picker)) = &mut state.active_panel {
                        // Pre-select the newest non-current session if one exists so pressing
                        // Enter immediately resumes the last conversation.
                        let default_idx = visible
                            .iter()
                            .position(|rec| rec.session_id != state.session_id)
                            .unwrap_or(0);
                        picker.sessions = visible;
                        picker.loading = false;
                        picker.selected = default_idx;
                    } else if visible.is_empty() {
                        state.push_system_note("No saved sessions for this repository.".into(), false);
                    } else {
                        let default_idx = visible
                            .iter()
                            .position(|rec| rec.session_id != state.session_id)
                            .unwrap_or(0);
                        state.active_panel = Some(ActivePanel::SessionPicker(SessionPickerState {
                            sessions: visible,
                            loading: false,
                            filter: String::new(),
                            selected: default_idx,
                        }));
                    }
                }
                UiUpdate::Sessions(Err(err)) => {
                    if matches!(state.active_panel, Some(ActivePanel::SessionPicker(_))) {
                        state.active_panel = None;
                    }
                    state.push_system_note(format!("Failed to list sessions: {err}"), true);
                }
                UiUpdate::Servers(servers) => {
                    let norm_cur = state.server_url.trim().trim_end_matches('/');
                    let default_idx = servers
                        .iter()
                        .position(|s| s.url.trim_end_matches('/') == norm_cur)
                        .unwrap_or(0);
                    if let Some(ActivePanel::ServerPicker(picker)) = &mut state.active_panel {
                        picker.servers = servers;
                        picker.loading = false;
                        picker.selected = default_idx;
                    } else {
                        state.active_panel = Some(ActivePanel::ServerPicker(ServerPickerState {
                            servers,
                            loading: false,
                            filter: String::new(),
                            selected: default_idx,
                        }));
                    }
                }
                UiUpdate::ServerSwitched(Ok((url, name, caps, session_id, continuation_id))) => {
                    state.server_url = url.clone();
                    state.session_id = session_id;
                    state.continuation_id = continuation_id;
                    if !caps.model_id.is_empty() {
                        state.model_id = caps.model_id.clone();
                    }
                    state.spec_grammar_badge =
                        caps.speculative_grammar_delivery && caps.strict_tools;
                    state.vision_enabled = caps.supports_vision;
                    state.telemetry = TelemetryView::default();
                    state.last_server_url = Some(url.clone());
                    state.last_server_name = (!name.is_empty()).then_some(name.clone());
                    state.last_server_model = Some(state.model_id.clone());
                    let _ = state.persist_preferences();
                    let label = if name.is_empty() {
                        url
                    } else {
                        format!("{name} ({url})")
                    };
                    state.push_system_note(
                        format!("Switched server to {label} — {}.", state.model_id),
                        false,
                    );
                }
                UiUpdate::ServerSwitched(Err(err)) => {
                    state.push_system_note(format!("Failed to switch server: {err}"), true);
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

        // Settled transcript rows go into the terminal's scrollback before the live region redraws.
        let width = terminal.size().map(|size| size.width as usize).unwrap_or(80);
        let commit = state.take_commit(width);
        let _ = commit_rows(&mut terminal, commit, state.palette);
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
                        &mut btw,
                        &mut active_cancel,
                        &mut should_quit,
                    );
                }
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
    }

    metrics_task.abort();
    btw.cancel_all();
    drop(btw);
    drop(cmd_tx);
    let _ = tokio::time::timeout(Duration::from_millis(200), worker_task).await;
    let _ = tokio::time::timeout(Duration::from_millis(200), btw_task).await;
    // Flush any remaining settled transcript rows into scrollback, then clear the inline live
    // viewport (composer + footer) so the shell prompt resumes cleanly right below the final reply
    // without drawing over leftover TUI chrome.
    state.transcript_window_rows = 0;
    let width = terminal.size().map(|size| size.width as usize).unwrap_or(80);
    let tail = state.take_commit(width);
    let _ = commit_rows(&mut terminal, tail, state.palette);
    let _ = terminal.clear();
    let area = terminal.get_frame().area();
    let _ = terminal.set_cursor_position(Position::new(0, area.top()));
    Ok(())
}

fn start_turn(
    state: &mut TuiState,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    active_cancel: &mut Option<watch::Sender<bool>>,
    prompt: String,
) {
    state.push_user_message(prompt.clone());
    state.working = true;
    state.seen_worker_steer_ids.clear();
    state.turn_started_at = Some(Instant::now());
    let (tx, rx) = watch::channel(false);
    let steer = SteerChannel::new();
    *active_cancel = Some(tx);
    state.active_steer = Some(steer.clone());
    let _ = cmd_tx.send(WorkerCommand::RunTurn {
        prompt,
        cancel: rx,
        steer,
    });
}

fn start_btw(state: &mut TuiState, btw: &mut BtwControl, question: String) {
    state.active_btws += 1;
    btw.spawn(question);
}

fn handle_key_event(
    state: &mut TuiState,
    key: KeyEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    btw: &mut BtwControl,
    active_cancel: &mut Option<watch::Sender<bool>>,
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
            if matches!(decision, ApprovalDecision::AllowSession) {
                state.allow_session = true;
            }
            let _ = responder.send(decision);
        }
        return;
    }

    // Handle active interactive panel (session selector, config panel, theme picker) before
    // composer editing.
    if state.active_panel.is_some() {
        handle_panel_key_event(state, key, cmd_tx);
        return;
    }

    // Global shortcuts.
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('c') => {
                if state.working || state.active_btws > 0 {
                    if let Some(cancel) = active_cancel {
                        let _ = cancel.send(true);
                    }
                    btw.cancel_all();
                } else if !state.composer.is_empty() {
                    state.composer.clear();
                } else {
                    *should_quit = true;
                }
                return;
            }
            KeyCode::Char('d') => {
                if state.composer.is_empty() && !state.working && state.active_btws == 0 {
                    *should_quit = true;
                }
                return;
            }
            KeyCode::Char('t') => {
                state.thinking_expanded = !state.thinking_expanded;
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

    // Escape aborts the active turn and/or `/btw` workers (rolling back uncommitted CoW overlays)
    // or closes the slash popup.
    if key.code == KeyCode::Esc {
        if state.working || state.active_btws > 0 {
            if let Some(cancel) = active_cancel {
                let _ = cancel.send(true);
            }
            btw.cancel_all();
            if let Some(steer) = &state.active_steer {
                let unsent = steer.clear_undelivered();
                if state.composer.is_empty() && !unsent.is_empty() {
                    state.composer.set_text(unsent.join("\n"));
                }
            }
        } else if state.composer.text().starts_with('/') {
            state.composer.clear();
        }
        return;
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
                    "/resume" | "/btw" | "/rewind" | "/fork" => {
                        format!("{} ", chosen.name)
                    }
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

            if submitted.starts_with('/') {
                execute_slash_command(
                    state,
                    &submitted,
                    cmd_tx,
                    btw,
                    should_quit,
                );
            } else if state.working {
                if let Some(steer) = &state.active_steer {
                    steer.push(submitted);
                } else {
                    state.push_system_note(
                        "Steering unavailable for this operation.".into(),
                        true,
                    );
                }
            } else {
                start_turn(state, cmd_tx, active_cancel, submitted);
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
        KeyCode::Up => {
            if state.working
                && state.composer.is_empty()
                && let Some(steer) = &state.active_steer
                && let Some(recalled) = steer.pop_last_undelivered()
            {
                state.composer.set_text(recalled);
            } else {
                state.composer.move_up_or_history();
            }
        }
        KeyCode::Down => state.composer.move_down_or_history(),
        _ => {}
    }
}

fn execute_slash_command(
    state: &mut TuiState,
    command: &str,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
    btw: &mut BtwControl,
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
        "/btw" => {
            if rest.is_empty() {
                state.push_system_note("Usage: /btw <question>".into(), true);
            } else {
                start_btw(state, btw, rest.to_owned());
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
            let vision = if state.vision_enabled {
                "enabled"
            } else {
                "text-only"
            };
            let metrics = state.telemetry.compact_label();
            let detail = format!(
                "Server: {}  |  Model: {}\nSession: {}  |  Continuation: {}\nTheme: {} ({})  |  Vision: {}  |  Grammar: {}{}",
                if state.server_url.is_empty() {
                    "(connected)"
                } else {
                    state.server_url.as_str()
                },
                state.model_id,
                state.session_id,
                state.continuation_id,
                state.palette.name,
                state.palette.id,
                vision,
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
            state.active_panel = Some(ActivePanel::SessionPicker(SessionPickerState {
                sessions: Vec::new(),
                loading: true,
                filter: String::new(),
                selected: 0,
            }));
            let _ = cmd_tx.send(WorkerCommand::ListSessions);
        }
        "/servers" => {
            state.active_panel = Some(ActivePanel::ServerPicker(ServerPickerState {
                servers: Vec::new(),
                loading: true,
                filter: String::new(),
                selected: 0,
            }));
            let _ = cmd_tx.send(WorkerCommand::DiscoverServers);
        }
        "/resume" => {
            if let Some(id) = parts.next().map(str::to_owned) {
                if state.working {
                    state.push_system_note(
                        "Wait for or cancel the active turn before /resume.".into(),
                        true,
                    );
                } else {
                    let _ = cmd_tx.send(WorkerCommand::Resume(Some(id)));
                }
            } else {
                state.active_panel = Some(ActivePanel::SessionPicker(SessionPickerState {
                    sessions: Vec::new(),
                    loading: true,
                    filter: String::new(),
                    selected: 0,
                }));
                let _ = cmd_tx.send(WorkerCommand::ListSessions);
            }
        }
        "/config" => {
            state.active_panel = Some(ActivePanel::Config(ConfigPanelState::default()));
        }
        other => {
            state.push_system_note(
                format!(
                    "Unknown command {other:?}. Available: /btw, /rewind, /fork, /clear, /status, /sessions, /servers, /resume, /config, /quit"
                ),
                true,
            );
        }
    }
}

fn handle_panel_key_event(
    state: &mut TuiState,
    key: KeyEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCommand>,
) {
    let Some(mut panel) = state.active_panel.take() else {
        return;
    };
    match &mut panel {
        ActivePanel::SessionPicker(picker) => {
            if key.code == KeyCode::Esc
                || (key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.code == KeyCode::Char('c'))
            {
                return;
            }
            let filtered = picker.filtered_indices();
            match key.code {
                KeyCode::Up => {
                    picker.selected = picker.selected.saturating_sub(1);
                    state.active_panel = Some(panel);
                }
                KeyCode::Down => {
                    if !filtered.is_empty() {
                        picker.selected = (picker.selected + 1).min(filtered.len() - 1);
                    }
                    state.active_panel = Some(panel);
                }
                KeyCode::Enter => {
                    if picker.loading || filtered.is_empty() {
                        return;
                    }
                    let idx = picker.selected.min(filtered.len() - 1);
                    let chosen = picker.sessions[filtered[idx]].clone();
                    if chosen.session_id == state.session_id {
                        state.push_system_note(
                            format!("Already on session {}.", chosen.session_id),
                            false,
                        );
                    } else if state.working {
                        state.push_system_note(
                            "Wait for or cancel the active turn before switching sessions.".into(),
                            true,
                        );
                        state.active_panel = Some(panel);
                    } else {
                        let _ = cmd_tx.send(WorkerCommand::Resume(Some(chosen.session_id)));
                    }
                }
                KeyCode::Backspace => {
                    picker.filter.pop();
                    picker.selected = 0;
                    state.active_panel = Some(panel);
                }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    picker.filter.push(ch);
                    picker.selected = 0;
                    state.active_panel = Some(panel);
                }
                _ => {
                    state.active_panel = Some(panel);
                }
            }
        }
        ActivePanel::ServerPicker(picker) => {
            if key.code == KeyCode::Esc
                || (key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.code == KeyCode::Char('c'))
            {
                return;
            }
            if (key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('r') | KeyCode::Char('R')))
                || key.code == KeyCode::F(5)
            {
                picker.loading = true;
                let _ = cmd_tx.send(WorkerCommand::DiscoverServers);
                state.active_panel = Some(panel);
                return;
            }
            let filtered = picker.filtered_indices();
            match key.code {
                KeyCode::Up => {
                    picker.selected = picker.selected.saturating_sub(1);
                    state.active_panel = Some(panel);
                }
                KeyCode::Down => {
                    picker.selected =
                        (picker.selected + 1).min(filtered.len().saturating_sub(1));
                    state.active_panel = Some(panel);
                }
                KeyCode::Enter => {
                    let Some(&idx) = filtered.get(picker.selected) else {
                        state.active_panel = Some(panel);
                        return;
                    };
                    let chosen = picker.servers[idx].clone();
                    if state.working {
                        state.push_system_note(
                            "Wait for or cancel the active turn before switching servers.".into(),
                            true,
                        );
                        state.active_panel = Some(panel);
                    } else if chosen.url.trim_end_matches('/')
                        == state.server_url.trim().trim_end_matches('/')
                    {
                        state.push_system_note(
                            format!("Already connected to {} ({}).", chosen.name, chosen.url),
                            false,
                        );
                    } else {
                        let _ = cmd_tx.send(WorkerCommand::SwitchServer {
                            url: chosen.url,
                            name: chosen.name,
                        });
                    }
                }
                KeyCode::Backspace => {
                    picker.filter.pop();
                    picker.selected = 0;
                    state.active_panel = Some(panel);
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    picker.filter.push(ch);
                    picker.selected = 0;
                    state.active_panel = Some(panel);
                }
                _ => {
                    state.active_panel = Some(panel);
                }
            }
        }
        ActivePanel::Config(cfg) => {
            if key.code == KeyCode::Esc
                || (key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.code == KeyCode::Char('c'))
            {
                return;
            }
            match key.code {
                KeyCode::Up => {
                    cfg.selected = cfg.selected.saturating_sub(1);
                    state.active_panel = Some(panel);
                }
                KeyCode::Down => {
                    cfg.selected = (cfg.selected + 1).min(CONFIG_ITEM_COUNT - 1);
                    state.active_panel = Some(panel);
                }
                KeyCode::Enter if cfg.selected == 0 => {
                    state.active_panel = Some(ActivePanel::ThemePicker(ThemePickerState {
                        selected: theme_index(state.palette.id),
                        original_palette: state.palette,
                    }));
                }
                KeyCode::Left | KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    let step_right = !matches!(key.code, KeyCode::Left);
                    match cfg.selected {
                        0 => {
                            let cur = theme_index(state.palette.id);
                            let n = BUILTIN_THEMES.len();
                            let next = if step_right {
                                (cur + 1) % n
                            } else {
                                (cur + n - 1) % n
                            };
                            state.palette = BUILTIN_THEMES[next];
                            let _ = state.persist_preferences();
                        }
                        1 => {
                            state.allow_session = !state.allow_session;
                            let _ = cmd_tx.send(WorkerCommand::ApplyConfig {
                                allow_session: state.allow_session,
                                compaction_threshold: state.compaction_threshold,
                                load_agents_md: state.load_agents_md,
                            });
                            let _ = state.persist_preferences();
                        }
                        2 => {
                            state.thinking_expanded = !state.thinking_expanded;
                            let _ = state.persist_preferences();
                        }
                        3 => {
                            state.show_telemetry = !state.show_telemetry;
                            let _ = state.persist_preferences();
                        }
                        4 => {
                            const PRESETS: [usize; 3] = [4, 7, 10];
                            let cur = PRESETS
                                .iter()
                                .position(|&v| v == state.worker_pane_rows)
                                .unwrap_or(1);
                            let next = if step_right {
                                (cur + 1) % PRESETS.len()
                            } else {
                                (cur + PRESETS.len() - 1) % PRESETS.len()
                            };
                            state.worker_pane_rows = PRESETS[next];
                            let _ = state.persist_preferences();
                        }
                        5 => {
                            let pct = (state.compaction_threshold * 100.0).round() as i32;
                            let next_pct = if step_right {
                                (pct + 5).min(95)
                            } else {
                                (pct - 5).max(50)
                            };
                            state.compaction_threshold = f64::from(next_pct) / 100.0;
                            let _ = cmd_tx.send(WorkerCommand::ApplyConfig {
                                allow_session: state.allow_session,
                                compaction_threshold: state.compaction_threshold,
                                load_agents_md: state.load_agents_md,
                            });
                            let _ = state.persist_preferences();
                        }
                        6 => {
                            state.load_agents_md = !state.load_agents_md;
                            let _ = cmd_tx.send(WorkerCommand::ApplyConfig {
                                allow_session: state.allow_session,
                                compaction_threshold: state.compaction_threshold,
                                load_agents_md: state.load_agents_md,
                            });
                            let _ = state.persist_preferences();
                        }
                        _ => {}
                    }
                    state.active_panel = Some(panel);
                }
                _ => {
                    state.active_panel = Some(panel);
                }
            }
        }
        ActivePanel::ThemePicker(picker) => {
            if key.code == KeyCode::Esc
                || (key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.code == KeyCode::Char('c'))
            {
                state.palette = picker.original_palette;
                state.active_panel = Some(ActivePanel::Config(ConfigPanelState { selected: 0 }));
                return;
            }
            let n = BUILTIN_THEMES.len();
            match key.code {
                KeyCode::Up => {
                    picker.selected = if picker.selected == 0 {
                        n - 1
                    } else {
                        picker.selected - 1
                    };
                    state.palette = BUILTIN_THEMES[picker.selected];
                    state.active_panel = Some(panel);
                }
                KeyCode::Down => {
                    picker.selected = (picker.selected + 1) % n;
                    state.palette = BUILTIN_THEMES[picker.selected];
                    state.active_panel = Some(panel);
                }
                KeyCode::Enter => {
                    let chosen = BUILTIN_THEMES[picker.selected.min(n - 1)];
                    state.palette = chosen;
                    if let Err(err) = state.persist_preferences() {
                        state.push_system_note(
                            format!(
                                "Theme set to {} (failed to save config: {err}).",
                                chosen.name
                            ),
                            true,
                        );
                    }
                    state.active_panel =
                        Some(ActivePanel::Config(ConfigPanelState { selected: 0 }));
                }
                _ => {
                    state.active_panel = Some(panel);
                }
            }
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
            let rendered = render_screen(&mut state, w, h);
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

        // Thirty notes settle into scrollback and the newest still sits in the live region.
        state.pending_approval = None;
        for i in 0..30 {
            state.push_system_note(format!("log entry {i}"), false);
        }
        let notes = render_screen(&mut state, 100, 20);
        assert!(
            notes.contains("log entry 29"),
            "the newest note stays visible below the committed rows"
        );

        // Thinking toggle collapses and expands a thinking block.
        state.transcript.clear();
        state.reset_commit_cursor();
        state.transcript.push(TranscriptItem::Assistant {
            thinking: "Step one.\nStep two.".into(),
            text: "Done.".into(),
            streaming: false,
        });
        state.thinking_expanded = false;
        assert!(render_screen(&mut state, 100, 20).contains("▸ Thought"));
        state.reset_commit_cursor();
        state.thinking_expanded = true;
        let expanded = render_screen(&mut state, 100, 20);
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
    fn settled_rows_commit_to_scrollback_once_and_running_cards_stay_live() {
        let mut state = sample_state();
        state.push_user_message("Ship the change.".into());
        state.apply_agent_event(AgentEvent::TurnStarted {
            turn_id: "t-1".into(),
            prompt_tokens: 10,
            reused_tokens: 0,
            parent_prefix_tokens: 0,
            speculative_grammar_active: false,
        });
        state.apply_agent_event(AgentEvent::ToolCall {
            call_id: "c-1".into(),
            name: "modify".into(),
            arguments_json: r#"{"task":"Refactor parse_config"}"#.into(),
        });

        // The user row and the running card: only the user row is final, so the card stays live.
        let first = committed_rows(&mut state, 100);
        assert!(
            first.iter().any(|row| row.contains("Ship the change.")),
            "the settled user row commits to scrollback: {first:?}"
        );
        assert!(
            !first.iter().any(|row| row.contains("Refactor parse_config")),
            "a running card must stay in the live region, not scroll away: {first:?}"
        );

        // Nothing is written twice while the turn is still running.
        assert!(
            committed_rows(&mut state, 100).is_empty(),
            "settled rows commit once"
        );

        // Finishing the card settles it, so the card itself is written exactly once.
        state.apply_agent_event(AgentEvent::ToolResult {
            card: ToolCard {
                call_id: "c-1".into(),
                name: "modify".into(),
                arguments_json: r#"{"task":"Refactor parse_config"}"#.into(),
                summary: "tests pass".into(),
                content: "success: true".into(),
                is_error: false,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 900,
            },
        });
        let second = committed_rows(&mut state, 100);
        assert_eq!(
            second
                .iter()
                .filter(|row| row.contains("Modify tests pass"))
                .count(),
            1,
            "a finished card commits once: {second:?}"
        );
        assert!(
            committed_rows(&mut state, 100).is_empty(),
            "committing is idempotent"
        );
    }

    #[test]
    fn committed_rows_keep_the_transcript_background() {
        // A system note is body text: its spans set only a foreground color, so the body background
        // comes from the paragraph style that paints the committed rows.
        let mut state = sample_state();
        state.push_system_note("Ran cargo test in the workspace.".into(), false);
        let mut terminal = Terminal::with_options(
            TestBackend::new(100, 24),
            TerminalOptions {
                viewport: Viewport::Inline(live_viewport_rows(24)),
            },
        )
        .unwrap();

        let commit = state.take_commit(100);
        assert!(!commit.is_empty(), "the settled note commits");
        commit_rows(&mut terminal, commit, state.palette).unwrap();
        terminal.draw(|frame| state.render(frame)).unwrap();

        let committed_rows = terminal.get_frame().area().top() as usize;
        assert!(committed_rows > 0, "the note sits above the live region");
        let buf = terminal.backend().buffer();
        let width = buf.area.width as usize;
        let committed = &buf.content[..committed_rows * width];
        assert!(
            committed
                .iter()
                .any(|cell| cell.symbol() == "R" && cell.fg == MUTED),
            "the committed row holds the note text"
        );
        assert!(
            committed.iter().all(|cell| cell.bg == BACKGROUND),
            "every committed cell, including the padding past the text, keeps the body background"
        );
    }

    #[test]
    fn live_region_keeps_a_fixed_row_count_across_card_growth() {
        // The reserved height follows the screen, not the content, so a diff or a shell tail
        // renders inside the region instead of resizing it.
        assert_eq!(live_viewport_rows(50), LIVE_VIEWPORT_ROWS);
        assert_eq!(
            live_viewport_rows(40),
            (40 * LIVE_VIEWPORT_SCREEN_SHARE_NUM) / LIVE_VIEWPORT_SCREEN_SHARE_DEN
        );
        assert_eq!(
            live_viewport_rows(24),
            (24 * LIVE_VIEWPORT_SCREEN_SHARE_NUM) / LIVE_VIEWPORT_SCREEN_SHARE_DEN
        );
        assert_eq!(live_viewport_rows(6), 6);
        assert_eq!(live_viewport_rows(0), 1);

        let mut small = sample_state();
        small.push_user_message("Ship the parser rewrite.".into());
        let short = one_inline_frame(&mut small, 100, 24);
        assert_eq!(
            short.viewport_height,
            live_viewport_rows(24),
            "the inline viewport keeps its reserved rows"
        );
        assert!(
            short
                .scrollback
                .iter()
                .any(|row| row.contains("Ship the parser rewrite.")),
            "settled rows land above the live region in terminal scrollback: {:?}",
            short.scrollback
        );

        let mut busy = sample_state();
        busy.push_user_message("Ship the parser rewrite.".into());
        busy.apply_agent_event(AgentEvent::ToolCall {
            call_id: "c-1".into(),
            name: "edit".into(),
            arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
        });
        busy.apply_agent_event(AgentEvent::ToolResult {
            card: ToolCard {
                call_id: "c-1".into(),
                name: "edit".into(),
                arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
                summary: "src/lib.rs (+20 -2)".into(),
                content: "success: true".into(),
                is_error: false,
                diff: Some(
                    (0..MAX_DIFF_PREVIEW_LINES + 4)
                        .map(|i| format!("+let new_{i} = {i};"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                spill_log_path: None,
                elapsed_ms: 12,
            },
        });
        let filled = one_inline_frame(&mut busy, 100, 24);
        assert_eq!(
            filled.viewport_height,
            live_viewport_rows(24),
            "a diff preview must not grow the live region"
        );
        assert_eq!(short.viewport_height, filled.viewport_height);
    }

    /// Live rows only: the transcript rows the renderer still draws in the live region, after
    /// everything that has settled.
    fn live_rows(state: &TuiState, width: usize) -> Vec<String> {
        let (lines, settled) = state.uncommitted_transcript_lines(width);
        lines[settled..]
            .iter()
            .map(|line| line.spans.iter().map(|span| span.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn in_flight_cards_stream_their_body_inside_a_bounded_live_region() {
        // A running fork streams its workers' shell output, but one card may take only a bounded
        // number of live rows: its header row, an elision row, and the newest output.
        let mut state = sample_state();
        start_modify_fork(&mut state);
        // Six shell calls put the fork's own lane bounds under the card bound, so the card bound
        // is what elides the oldest rows: six tool rows plus the newest shell tail exceed it.
        for call in 0..6 {
            state.apply_agent_event(AgentEvent::WorkerToolCall {
                fork_id: "fork-1".into(),
                worker_index: 0,
                label: "task 1: Refactor parse_config".into(),
                call_id: format!("s{call}"),
                name: SHELL_TOOL_NAME.into(),
                arguments_json: r#"{"command":"cargo test"}"#.into(),
            });
            state.apply_agent_event(AgentEvent::WorkerShellOutput {
                fork_id: "fork-1".into(),
                worker_index: 0,
                call_id: format!("s{call}"),
                chunk: (0..20)
                    .map(|line| format!("test line {call}-{line}\n"))
                    .collect::<String>(),
            });
        }

        let live = live_rows(&state, 100);
        assert!(
            live[0].contains("Modify"),
            "the parent header heads the live rows: {live:?}"
        );
        let fork_rows = live.len() - 1;
        assert!(
            fork_rows <= MAX_CARD_ROWS,
            "an in-flight card may take {MAX_CARD_ROWS} live rows, took {fork_rows}"
        );
        assert!(
            live.iter().any(|row| row.contains("earlier row(s)")),
            "the live card names the rows it does not show: {live:?}"
        );
        let newest = live
            .last()
            .expect("the newest streamed output stays visible");
        assert!(
            newest.contains("test line 5-19"),
            "the newest output streams at the end of the live card: {newest}"
        );
        assert!(
            !live.iter().any(|row| row.contains("test line 0-0")),
            "the oldest live output ages out of the region: {live:?}"
        );

        // Nothing from a still-running card has reached scrollback: its rows are redrawn in the
        // live region until the item settles.
        let committed = committed_rows(&mut state, 100);
        assert!(
            !committed
                .iter()
                .any(|row| row.contains("Modify") || row.contains("cargo test")),
            "a running fork commits no card rows: {committed:?}"
        );
    }

    fn line_text(line: &Line<'static>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn settled_rows_hand_off_to_scrollback_only_as_they_scroll_off_the_window() {
        let mut state = sample_state();
        state.push_user_message("Ship the change.".into());
        let mut terminal = Terminal::with_options(
            TestBackend::new(100, 24),
            TerminalOptions {
                viewport: Viewport::Inline(live_viewport_rows(24)),
            },
        )
        .unwrap();

        // The first frame records the live window. The short transcript fits inside it, so nothing
        // is handed to scrollback yet: a row a reader can see is never rewritten above the region.
        terminal.draw(|frame| state.render(frame)).unwrap();
        let window = state.transcript_window_rows;
        assert!(window > 0, "the frame records the live window height");
        assert!(
            committed_rows(&mut state, 100).is_empty(),
            "a row still inside the live window is not committed"
        );

        // Push more rows than the window holds: only the rows that scrolled off the top are
        // handed over, so the handoff is a scroll rather than a rewrite.
        for i in 0..40 {
            state.push_system_note(format!("log entry {i}"), false);
        }
        let handed = committed_rows(&mut state, 100);
        assert!(
            handed.iter().any(|row| row.contains("Ship the change.")),
            "the row that scrolled off is handed to scrollback: {handed:?}"
        );
        assert!(
            !handed.iter().any(|row| row.contains("log entry 39")),
            "the newest row stays in the live window: {handed:?}"
        );

        let (lines, _) = state.uncommitted_transcript_lines(100);
        assert_eq!(
            lines.len(),
            window,
            "the live window is filled exactly by the rows that did not scroll off"
        );
        assert!(
            committed_rows(&mut state, 100).is_empty(),
            "handing rows over is idempotent"
        );
    }

    #[test]
    fn a_settled_card_with_a_big_diff_stays_inside_the_card_bound() {
        let mut state = sample_state();
        state.apply_agent_event(AgentEvent::ToolCall {
            call_id: "c-1".into(),
            name: "edit".into(),
            arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
        });
        let running = state.uncommitted_transcript_lines(100).0.len();

        state.apply_agent_event(AgentEvent::ToolResult {
            card: ToolCard {
                call_id: "c-1".into(),
                name: "edit".into(),
                arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
                summary: "src/lib.rs (+40 -0)".into(),
                content: "success: true".into(),
                is_error: false,
                diff: Some(
                    (0..40)
                        .map(|i| format!("+let new_{i} = {i};"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                spill_log_path: None,
                elapsed_ms: 12,
            },
        });

        let settled: Vec<String> = state
            .uncommitted_transcript_lines(100)
            .0
            .iter()
            .map(line_text)
            .collect();
        assert!(
            settled.len() <= running + MAX_CARD_ROWS,
            "a finished diff card stays inside the card bound: {settled:?}"
        );
        assert!(
            settled.iter().any(|row| row.contains("new_0")),
            "the diff preview starts at the top of the diff: {settled:?}"
        );
        assert!(
            settled.iter().any(|row| row.contains("more diff lines")),
            "the bounded card names the rows it does not show: {settled:?}"
        );
        assert!(
            !settled.iter().any(|row| row.contains("earlier row(s)")),
            "the card bound and the diff preview must not stack two elision markers: {settled:?}"
        );
    }

    #[test]
    fn live_rows_hug_the_composer_and_leave_the_reserved_rows_blank_above() {
        let mut state = sample_state();
        state.push_user_message("Ship the change.".into());
        let mut terminal = Terminal::with_options(
            TestBackend::new(100, 24),
            TerminalOptions {
                viewport: Viewport::Inline(live_viewport_rows(24)),
            },
        )
        .unwrap();
        terminal.draw(|frame| state.render(frame)).unwrap();

        let viewport = terminal.get_frame().area();
        let text = buffer_text(&terminal);
        let rows: Vec<&str> = text.lines().collect();
        let region_top = viewport.top() as usize;
        assert!(
            rows[region_top].trim().is_empty(),
            "unused reserved rows stay blank above the live content: {rows:?}"
        );
        let content = rows
            .iter()
            .position(|row| row.contains("Ship the change."))
            .expect("the message renders");
        assert!(
            content > region_top,
            "the live rows are anchored to the bottom of the region, not floating above a gap"
        );
    }

    struct InlineFrame {
        viewport_height: u16,
        scrollback: Vec<String>,
    }

    /// Draws one frame into a real inline viewport, the way `run_tui` does, and returns the
    /// viewport height with the rows that were written into the terminal's scrollback.
    fn one_inline_frame(state: &mut TuiState, width: u16, height: u16) -> InlineFrame {
        let rows = live_viewport_rows(height);
        let mut terminal = Terminal::with_options(
            TestBackend::new(width, height),
            TerminalOptions {
                viewport: Viewport::Inline(rows),
            },
        )
        .unwrap();
        let commit = state.take_commit(width as usize);
        commit_rows(&mut terminal, commit, state.palette).unwrap();
        terminal.draw(|frame| state.render(frame)).unwrap();
        let viewport = terminal.get_frame().area();
        let scrollback: Vec<String> = buffer_text(&terminal)
            .lines()
            .take(viewport.top() as usize)
            .map(str::to_owned)
            .collect();
        InlineFrame {
            viewport_height: viewport.height,
            scrollback,
        }
    }

    #[test]
    fn slash_commands_codex_steering_and_fork_cards_render_at_80x24_and_140x40() {
        use crate::HydratedPin;

        let mut state = sample_state();
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (btw_tx, mut btw_rx) = mpsc::unbounded_channel();
        let mut btw = BtwControl::new(btw_tx);
        let mut active_cancel: Option<watch::Sender<bool>> = None;
        let mut should_quit = false;

        // 1. Slash autocomplete popup includes /btw, /rewind, and /fork.
        state.composer.set_text("/".into());
        let all_cmds: Vec<&str> = state
            .matching_slash_commands()
            .into_iter()
            .map(|c| c.name)
            .collect();
        assert!(all_cmds.contains(&"/btw"));
        assert!(all_cmds.contains(&"/rewind"));
        assert!(all_cmds.contains(&"/fork"));
        assert!(!all_cmds.contains(&"/probe"));
        assert!(!all_cmds.contains(&"/race"));

        // 2. Dispatch /fork, /rewind, and /btw (both idle and while a main turn is active).
        state.composer.set_text("/fork experiment-1".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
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
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::Rewind(Some(2)))
        ));

        state.composer.set_text("/btw Where is parse_config?".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(!state.working, "/btw must not block the main turn");
        assert_eq!(state.active_btws, 1);
        let first_btw = btw_rx.try_recv().expect("/btw dispatched to btw channel");
        assert_eq!(first_btw.question, "Where is parse_config?");

        // 3. While working, /btw still dispatches concurrently without blocking or replacing the
        // main turn's steer channel, while plain Enter submits a steer directly, Up recalls an
        // undelivered steer into the composer, and Esc cancels both main turn and active /btw.
        let steer = SteerChannel::new();
        state.working = true;
        state.active_steer = Some(steer.clone());
        let (cancel_tx, cancel_rx) = watch::channel(false);
        active_cancel = Some(cancel_tx);

        state.composer.set_text("/btw Which crate owns safety?".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(state.active_btws, 2);
        let busy_btw = btw_rx
            .try_recv()
            .expect("/btw must dispatch concurrently while busy");
        assert_eq!(busy_btw.question, "Which crate owns safety?");
        assert!(
            steer.pending_undelivered().is_empty(),
            "/btw must not be sent as a main-turn steer"
        );

        state.composer.set_text("Use a BTreeMap instead.".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(state.composer.is_empty());
        assert_eq!(steer.pending_undelivered().len(), 1);
        assert_eq!(
            steer.pending_undelivered()[0].text,
            "Use a BTreeMap instead."
        );

        // Render BTW fork + BTW answer card + Race fork card + WorkerSteered dedup + pending STEER
        // bar at 80x24 and 140x40.
        state.apply_agent_event(AgentEvent::ForkStarted {
            fork_id: "btw-1".into(),
            kind: ForkKind::Explore,
            labels: vec!["btw: Where is parse_config?".into()],
            backend: "overlayfs".into(),
        });
        state.apply_agent_event(AgentEvent::ForkCompleted {
            fork_id: "btw-1".into(),
            kind: ForkKind::Explore,
            succeeded: 1,
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: "parse_config lives in src/lib.rs.".into(),
        });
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
            image_pins: Vec::new(),
            dropped_image_pins: 0,
            deleted_continuations: 2,
            formatted: String::new(),
        }));
        state.apply_agent_event(AgentEvent::ForkStarted {
            fork_id: "fork-race-1".into(),
            kind: ForkKind::Race,
            labels: vec!["attempt 1: fix parser".into(), "attempt 2: fix parser".into()],
            backend: "overlayfs".into(),
        });
        state.apply_agent_event(AgentEvent::WorkerSteered {
            fork_id: "fork-race-1".into(),
            worker_index: 0,
            steer_id: 99,
            message: "Keep public signatures unchanged.".into(),
        });
        state.apply_agent_event(AgentEvent::WorkerSteered {
            fork_id: "fork-race-1".into(),
            worker_index: 1,
            steer_id: 99,
            message: "Keep public signatures unchanged.".into(),
        });
        let steer_cards = state
            .transcript
            .iter()
            .filter(|i| matches!(i, TranscriptItem::Steer { .. }))
            .count();
        assert_eq!(steer_cards, 1, "parallel worker steers must deduplicate by steer_id");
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
            let screen = render_screen(&mut state, w, h);
            assert!(screen.contains("STEER"), "missing STEER strip at {w}x{h}");
            assert!(
                screen.contains("Use a BTreeMap instead."),
                "missing pending steer text at {w}x{h}"
            );
            assert!(
                screen.contains("RACE") || screen.contains("COMPACTED"),
                "missing fork/compaction badge at {w}x{h}"
            );
            assert!(
                screen.contains("+ btw"),
                "footer must indicate concurrent /btw alongside active turn at {w}x{h}: {screen}"
            );
        }

        // Up arrow on empty composer recalls the undelivered steer for editing.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Up, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(state.composer.text(), "Use a BTreeMap instead.");
        assert!(steer.pending_undelivered().is_empty());

        // Re-submit and press Esc: cancels active turn + active /btw immediately and restores undelivered steer.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(steer.pending_undelivered().len(), 1);
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(*cancel_rx.borrow(), "Esc must trigger transactional cancel immediately");
        assert!(*first_btw.cancel.borrow(), "Esc must cancel active /btw workers");
        assert!(*busy_btw.cancel.borrow(), "Esc must cancel busy /btw workers");
        assert!(steer.pending_undelivered().is_empty());
        assert_eq!(state.composer.text(), "Use a BTreeMap instead.");
        assert!(!should_quit);
    }

    fn fork_tool_row(call_id: &str, diff_lines: usize, failed: bool) -> ToolActivityItem {
        let mut diff = String::from("--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,3 @@\n");
        for i in 0..diff_lines {
            diff.push_str(&format!("-let old_{i} = {i};\n+let new_{i} = {i};\n"));
        }
        ToolActivityItem {
            call_id: call_id.into(),
            name: "edit".into(),
            arguments_json: r#"{"path":"src/lib.rs"}"#.into(),
            state: if failed {
                ToolCardState::Failed
            } else {
                ToolCardState::Succeeded
            },
            summary: format!("src/lib.rs ({call_id})"),
            diff: Some(diff),
            live_output: String::new(),
            error_detail: failed.then(|| "edit rejected: stale context".to_string()),
            spill_log_path: None,
            attached_images: Vec::new(),
            elapsed_ms: Some(12),
            worker: None,
        }
    }

    fn fork_card_rows(fork: &ForkActivityItem) -> Vec<String> {
        fork_card_rows_at(fork, 100)
    }

    fn fork_card_rows_at(fork: &ForkActivityItem, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        render_fork_block(&mut lines, "  ", width, fork, "⠋", false, None, FLARE_DARK);
        lines
            .iter()
            .map(|line| line.spans.iter().map(|span| span.content.as_ref()).collect())
            .collect()
    }

    fn tool_card_rows(tool: &ToolActivityItem, compact: bool) -> Vec<String> {
        let mut lines = Vec::new();
        render_tool_block(
            &mut lines,
            &CardLayout {
                margin: "  ",
                width: 100,
                spinner: "⠋",
                compact,
                worker_header: None,
                diff_rows: MAX_DIFF_PREVIEW_LINES,
                shell_tail_lines: MAX_LIVE_SHELL_TAIL_LINES,
                palette: FLARE_DARK,
            },
            tool,
        );
        lines
            .iter()
            .map(|line| line.spans.iter().map(|span| span.content.as_ref()).collect())
            .collect()
    }

    fn count_tool_rows(rows: &[String]) -> usize {
        rows.iter()
            .filter(|row| row.contains("Edit ") && row.contains("src/lib.rs ("))
            .count()
    }

    fn diff_row_count(rows: &[String]) -> usize {
        rows.iter().filter(|row| row.contains("@@ -1,3 +1,3 @@")).count()
    }

    /// Parses the `… N earlier tool call(s)` row of every lane, in render order.
    fn elided_row_counts(rows: &[String]) -> Vec<usize> {
        rows.iter()
            .filter(|row| row.contains("earlier tool call(s)"))
            .filter_map(|row| row.split("… ").nth(1))
            .filter_map(|rest| rest.split_whitespace().next())
            .filter_map(|count| count.parse().ok())
            .collect()
    }

    fn elided_row_count(rows: &[String]) -> usize {
        elided_row_counts(rows).iter().sum()
    }

    fn fork_of(kind: ForkKind, workers: Vec<ForkWorkerCard>, running: bool) -> ForkActivityItem {
        let total = workers.len();
        ForkActivityItem {
            fork_id: "fork-1".into(),
            kind,
            backend: "overlayfs".into(),
            workers,
            running,
            succeeded: 0,
            total,
            winner_index: None,
            conflicts: Vec::new(),
            summary: String::new(),
        }
    }

    fn lane(worker_index: u32, tools: Vec<ToolActivityItem>) -> ForkWorkerCard {
        ForkWorkerCard {
            worker_index,
            label: format!("task {}: refactor parse_config", worker_index + 1),
            tools,
        }
    }

    #[test]
    fn fork_cards_bound_live_rows_and_collapse_finished_task_lists() {
        let tools: Vec<ToolActivityItem> =
            (0..12).map(|i| fork_tool_row(&format!("c{i}"), 1, i == 11)).collect();
        let mut fork = fork_of(ForkKind::Modify, vec![lane(0, tools)], true);

        // A live lane keeps its newest rows and ages older ones down to compact header rows.
        let live = fork_card_rows(&fork);
        assert!(live[0].contains("MODIFY"), "missing fork badge row");
        assert_eq!(count_tool_rows(&live), MAX_FORK_LANE_ROWS_RUNNING);
        assert_eq!(elided_row_count(&live), 12 - MAX_FORK_LANE_ROWS_RUNNING);
        assert_eq!(elided_row_counts(&live), vec![12 - MAX_FORK_LANE_ROWS_RUNNING]);
        assert!(
            live.len() <= MAX_FORK_LANE_LINES_RUNNING + 3,
            "live fork card rendered {} rows",
            live.len()
        );
        let live_diffs = diff_row_count(&live);
        assert!(
            live_diffs > 0 && live_diffs < MAX_FORK_LANE_ROWS_RUNNING,
            "the line target must age older rows but keep the newest preview"
        );
        let newest = live
            .iter()
            .position(|row| row.contains("(c11)"))
            .expect("the newest row must render");
        assert!(
            live[newest + 1].contains("@@ -1,3 +1,3 @@"),
            "the newest live row keeps its diff preview"
        );
        assert_eq!(fork.workers[0].tools.len(), 12, "elision must not drop stored rows");

        // A finished lane collapses to compact header rows without diff bodies.
        fork.running = false;
        fork.succeeded = 1;
        fork.summary = "merged 1/1 tasks (+1 -1)".into();
        let finished = fork_card_rows(&fork);
        assert!(
            finished.len() <= MAX_FORK_LANE_ROWS_FINISHED + 4,
            "finished fork card rendered {} rows",
            finished.len()
        );
        assert_eq!(count_tool_rows(&finished), MAX_FORK_LANE_ROWS_FINISHED);
        assert_eq!(elided_row_count(&finished), 12 - MAX_FORK_LANE_ROWS_FINISHED);
        assert!(
            !finished.iter().any(|row| row.contains("@@ -1,3") || row.contains("+let new_")),
            "finished fork card must not keep diff bodies"
        );
        assert!(
            finished.iter().any(|row| row.contains("edit rejected: stale context")),
            "a failed row keeps its error line"
        );
        assert_eq!(fork.workers[0].tools.len(), 12, "elision must not drop stored rows");
    }

    #[test]
    fn fork_lane_keeps_an_oversized_newest_row() {
        let fork = fork_of(
            ForkKind::Modify,
            vec![lane(0, vec![fork_tool_row("c0", 40, false)])],
            true,
        );
        let live = fork_card_rows(&fork);
        assert!(
            live.iter().any(|row| row.contains("(c0)")),
            "the only row of a lane must render even when it exceeds the line target"
        );
        assert_eq!(diff_row_count(&live), 1, "the newest row keeps its diff preview");
        assert_eq!(elided_row_count(&live), 0, "a single row cannot be elided");
        assert!(
            live.len() <= MAX_DIFF_PREVIEW_LINES + 6,
            "an oversized row stays inside the diff preview bound, rendered {} rows",
            live.len()
        );
    }

    #[test]
    fn fork_lanes_bound_their_rows_independently() {
        let workers: Vec<ForkWorkerCard> = (0..3)
            .map(|worker| {
                let tools: Vec<ToolActivityItem> = (0..8)
                    .map(|i| fork_tool_row(&format!("w{worker}c{i}"), 0, false))
                    .collect();
                lane(worker, tools)
            })
            .collect();
        let fork = fork_of(ForkKind::Race, workers, true);

        let live = fork_card_rows(&fork);
        assert_eq!(
            elided_row_counts(&live),
            vec![8 - MAX_FORK_LANE_ROWS_RUNNING; 3],
            "every lane elides only its own older rows"
        );
        assert_eq!(
            count_tool_rows(&live),
            3 * MAX_FORK_LANE_ROWS_RUNNING,
            "every lane keeps its own newest rows"
        );
        for worker in 0..3 {
            assert!(
                live.iter().any(|row| row.contains(&format!("(w{worker}c7)"))),
                "lane {worker} lost its newest row"
            );
        }
    }

    #[test]
    fn fork_lane_pins_a_failure_older_than_the_row_cap() {
        let tools: Vec<ToolActivityItem> =
            (0..12).map(|i| fork_tool_row(&format!("c{i}"), 0, i == 3)).collect();
        let mut fork = fork_of(ForkKind::Modify, vec![lane(0, tools)], false);
        fork.succeeded = 1;
        fork.summary = "merged 1/1 tasks (+1 -1)".into();

        let finished = fork_card_rows(&fork);
        assert!(
            finished.iter().any(|row| row.contains("(c3)")),
            "a failed row must survive the finished collapse"
        );
        assert!(
            finished.iter().any(|row| row.contains("edit rejected: stale context")),
            "a pinned failure keeps its error line"
        );
        assert_eq!(
            count_tool_rows(&finished),
            MAX_FORK_LANE_ROWS_FINISHED + 1,
            "the newest rows plus the pinned failure render"
        );
        assert_eq!(elided_row_count(&finished), 12 - MAX_FORK_LANE_ROWS_FINISHED - 1);
    }

    /// Renders the whole transcript the way the event loop does on a fresh screen: settled rows are
    /// written above the live region, and the live region is drawn below them.
    fn render_screen(state: &mut TuiState, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        state.reset_commit_cursor();
        let mut rows = committed_rows(state, width);
        terminal.draw(|frame| state.render(frame)).unwrap();
        rows.push(buffer_text(&terminal));
        rows.join("\n")
    }

    fn committed_rows(state: &mut TuiState, width: u16) -> Vec<String> {
        state
            .take_commit(width as usize)
            .iter()
            .map(|line| line.spans.iter().map(|span| span.content.as_ref()).collect())
            .collect()
    }

    /// Drives one `modify` call through the transcript events a live fork emits: the parent tool
    /// card, then the fork with its single worker.
    fn start_modify_fork(state: &mut TuiState) {
        state.apply_agent_event(AgentEvent::ToolCall {
            call_id: "m-1".into(),
            name: "modify".into(),
            arguments_json: r#"{"task":"Refactor parse_config"}"#.into(),
        });
        state.apply_agent_event(AgentEvent::ForkStarted {
            fork_id: "fork-1".into(),
            kind: ForkKind::Modify,
            labels: vec!["task 1: Refactor parse_config".into()],
            backend: "overlayfs".into(),
        });
    }

    #[test]
    fn single_worker_fork_folds_its_header_into_the_parent_tool_card() {
        let mut state = sample_state();
        start_modify_fork(&mut state);

        let screen = render_screen(&mut state, 100, 30);
        let header = screen
            .lines()
            .find(|row| row.contains("Modify"))
            .expect("the parent tool card heads the fork");
        assert!(
            header.contains("Refactor parse_config"),
            "the only header names the task: {header}"
        );
        assert!(
            header.contains("(overlayfs)"),
            "the folded header names the worker workspace: {header}"
        );
        assert!(
            !screen.contains("MODIFY"),
            "a one-worker fork must not repeat the task under a badge row"
        );
        assert!(
            !screen.contains("├─"),
            "a one-worker fork must not repeat the task under a lane header"
        );
    }

    #[test]
    fn folded_fork_carries_the_fork_outcome_until_the_card_result_lands() {
        let mut state = sample_state();
        start_modify_fork(&mut state);
        state.apply_agent_event(AgentEvent::ForkCompleted {
            fork_id: "fork-1".into(),
            kind: ForkKind::Modify,
            succeeded: 1,
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: "merged 1/1 tasks (+12 -4)".into(),
        });

        // The fork is done but the parent card has not been patched yet, so the card reports it.
        let pending = render_screen(&mut state, 120, 30);
        assert!(
            pending.contains("merged 1/1 tasks (+12 -4)"),
            "the folded card carries the fork outcome: {pending}"
        );
        assert!(!pending.contains("MODIFY"), "no badge row once the fork is folded");

        state.apply_agent_event(AgentEvent::ToolResult {
            card: ToolCard {
                call_id: "m-1".into(),
                name: "modify".into(),
                arguments_json: r#"{"task":"Refactor parse_config"}"#.into(),
                summary: "tests pass (+12 -4)".into(),
                content: "success: true".into(),
                is_error: false,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 900,
            },
        });
        let done = render_screen(&mut state, 120, 30);
        let header = done
            .lines()
            .find(|row| row.contains("Modify"))
            .expect("the parent tool card heads the fork");
        assert!(
            header.contains("tests pass (+12 -4)"),
            "the card result replaces the fork outcome on one line: {header}"
        );
        assert!(
            header.contains("(overlayfs)"),
            "the folded header still names the worker workspace: {header}"
        );
        assert!(
            !done.contains("merged 1/1 tasks"),
            "a patched card must not repeat the fork summary"
        );
    }

    #[test]
    fn multi_worker_fork_card_keeps_every_lane_header() {
        let fork = fork_of(
            ForkKind::Race,
            vec![
                lane(0, vec![fork_tool_row("c0", 0, false)]),
                lane(1, vec![fork_tool_row("c1", 0, false)]),
            ],
            true,
        );
        let rows = fork_card_rows(&fork);
        assert_eq!(
            rows.iter().filter(|row| row.contains("├─")).count(),
            2,
            "every lane of a multi-worker card keeps its header"
        );
        assert!(
            !rows[0].contains("task 1:"),
            "a multi-worker badge row carries no lane label"
        );
    }

    fn shell_tool_row(state: ToolCardState) -> ToolActivityItem {
        let mut tool = fork_tool_row("s-1", 0, false);
        tool.name = SHELL_TOOL_NAME.into();
        tool.summary = "cargo test".into();
        tool.state = state;
        tool
    }

    #[test]
    fn shell_card_streams_its_live_output_tail() {
        let mut tool = shell_tool_row(ToolCardState::Running);
        tool.live_output = "running 12 tests\ntest result: ok.\n".into();

        let rows = tool_card_rows(&tool, false);
        assert!(
            rows.iter().any(|row| row.contains("running 12 tests")),
            "a running shell card streams its live output: {rows:?}"
        );
        assert!(
            rows.iter().any(|row| row.contains("test result: ok.")),
            "the live tail keeps the newest output: {rows:?}"
        );
        assert!(
            !rows.iter().any(|row| row.contains("full log:")),
            "a shell card that did not spill names no log: {rows:?}"
        );
    }

    #[test]
    fn shell_card_names_its_spill_log_beside_its_failure() {
        let mut tool = shell_tool_row(ToolCardState::Failed);
        tool.error_detail = Some("command exited with status 101".into());
        tool.spill_log_path = Some("/home/dev/.local/share/flare-code/sessions/abc/logs/s-1-1.log".into());

        let rows = tool_card_rows(&tool, false);
        assert!(
            rows.iter().any(|row| row.contains("full log: ") && row.contains("s-1-1.log")),
            "a spilled shell card points at its complete output: {rows:?}"
        );
        assert!(
            rows.iter().any(|row| row.contains("command exited with status 101")),
            "a failed shell card still reports its first error line: {rows:?}"
        );

        // A finished fork lane renders compact cards, which keep the pointer and drop the live tail.
        tool.state = ToolCardState::Succeeded;
        tool.live_output = "running 12 tests\ntest result: ok.\n".into();
        let compact = tool_card_rows(&tool, true);
        assert!(
            compact.iter().any(|row| row.contains("full log: ")),
            "a compact shell card keeps the spill-log pointer: {compact:?}"
        );
        assert!(
            !compact.iter().any(|row| row.contains("running 12 tests")),
            "a compact shell card drops the live tail: {compact:?}"
        );
    }

    #[test]
    fn startup_splash_never_commits_or_hides_first_user_prompt() {
        let mut state = sample_state();
        let live_rows = live_viewport_rows(24);
        state.transcript_window_rows = live_rows.saturating_sub(4).max(3) as usize;

        // Frame 1 (empty transcript): splash stays in the live region and never commits.
        assert!(
            committed_rows(&mut state, 100).is_empty(),
            "empty splash banner must never commit into terminal scrollback"
        );
        let mut terminal = Terminal::with_options(
            TestBackend::new(100, 24),
            TerminalOptions {
                viewport: Viewport::Inline(live_rows),
            },
        )
        .unwrap();
        terminal.draw(|frame| state.render(frame)).unwrap();
        let initial = buffer_text(&terminal);
        assert!(initial.contains("Enter send/steer"));
        assert!(!initial.contains("session s-001"));

        // First user prompt must stay visible in the live region rather than being skipped.
        state.push_user_message("Hello first turn".into());
        assert!(
            committed_rows(&mut state, 100).is_empty(),
            "first short prompt fits inside the live window"
        );
        terminal.draw(|frame| state.render(frame)).unwrap();
        assert!(
            buffer_text(&terminal).contains("Hello first turn"),
            "first user prompt must render cleanly after the splash disappears"
        );
    }

    #[test]
    fn horizontal_resize_never_duplicates_or_drops_committed_rows() {
        let mut state = sample_state();
        state.transcript_window_rows = 6;

        // Push long messages that wrap differently at width 120 vs width 40.
        for i in 0..8 {
            state.push_user_message(format!(
                "message-{i}: {}",
                "word ".repeat(24).trim()
            ));
        }

        let initial_commit = committed_rows(&mut state, 120);
        assert!(
            initial_commit.iter().any(|r| r.contains("message-0:")),
            "oldest messages commit at width 120: {initial_commit:?}"
        );
        let committed_before_resize = state.committed_items;
        assert!(committed_before_resize > 0);

        // Narrowing from 120 -> 40 must NOT re-emit already-committed items into scrollback.
        let after_narrow = committed_rows(&mut state, 40);
        for i in 0..committed_before_resize.saturating_sub(1) {
            assert!(
                !after_narrow.iter().any(|r| r.contains(&format!("message-{i}:"))),
                "narrow resize duplicated already-committed message-{i}: {after_narrow:?}"
            );
        }

        // Widening from 40 -> 140 and adding a brand-new message must never swallow the new item.
        state.push_user_message("brand-new-after-widen".into());
        let mut all_seen = committed_rows(&mut state, 140);
        let (remaining, _) = state.uncommitted_transcript_lines(140);
        all_seen.extend(remaining.iter().map(line_text));
        assert!(
            all_seen.iter().any(|r| r.contains("brand-new-after-widen")),
            "widening resize must not skip new messages: {all_seen:?}"
        );
    }

    #[test]
    fn ctrl_t_thinking_toggle_never_recommits_committed_turns() {
        let mut state = sample_state();
        state.transcript_window_rows = 6;
        state.thinking_expanded = false;

        for i in 0..5 {
            state.transcript.push(TranscriptItem::Assistant {
                thinking: (0..10)
                    .map(|l| format!("old-thought-{i}-line-{l}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                text: format!("answer-{i}"),
                streaming: false,
            });
        }
        let first_commit = committed_rows(&mut state, 100);
        assert!(
            first_commit.iter().any(|r| r.contains("answer-0")),
            "earlier assistant turn commits: {first_commit:?}"
        );

        // Toggling Ctrl-T (thinking_expanded = true) must affect only uncommitted turns, never
        // re-committing already-committed assistant turns.
        state.thinking_expanded = true;
        let after_expand = committed_rows(&mut state, 100);
        assert!(
            !after_expand
                .iter()
                .any(|r| r.contains("old-thought-0-") || r.contains("answer-0")),
            "Ctrl-T must never re-commit already-committed assistant turns: {after_expand:?}"
        );
        let (live, _) = state.uncommitted_transcript_lines(100);
        let live_text: Vec<String> = live.iter().map(line_text).collect();
        assert!(
            after_expand.iter().any(|r| r.contains("old-thought-4-line-0"))
                && live_text.iter().any(|r| r.contains("old-thought-4-line-9")),
            "Ctrl-T expands the uncommitted thinking block across scrollback+live: after_expand={after_expand:?}, live={live_text:?}"
        );
    }

    #[test]
    fn folded_fork_clamp_never_pins_oldest_tool_or_stacks_elision_markers() {
        let mut state = sample_state();
        start_modify_fork(&mut state);
        // 10 shell calls trigger both per-lane elision (`elided = 4`) and card-row clamping.
        for call in 0..10 {
            state.apply_agent_event(AgentEvent::WorkerToolCall {
                fork_id: "fork-1".into(),
                worker_index: 0,
                label: "task 1: Refactor parse_config".into(),
                call_id: format!("sh-{call}"),
                name: SHELL_TOOL_NAME.into(),
                arguments_json: format!(r#"{{"command":"echo step-{call}"}}"#),
            });
            state.apply_agent_event(AgentEvent::WorkerShellOutput {
                fork_id: "fork-1".into(),
                worker_index: 0,
                call_id: format!("sh-{call}"),
                chunk: (0..8)
                    .map(|l| format!("out-{call}-{l}\n"))
                    .collect::<String>(),
            });
        }

        let live = live_rows(&state, 100);
        assert!(live[0].contains("Modify"), "parent tool header heads the folded fork: {live:?}");
        let fork_body = &live[1..];
        assert!(fork_body.len() <= MAX_CARD_ROWS);
        let elision_lines = fork_body
            .iter()
            .filter(|row| row.contains("earlier row(s)") || row.contains("earlier tool call(s)"))
            .count();
        assert_eq!(
            elision_lines, 1,
            "folded fork must emit exactly one elision marker, never stacked double elision: {fork_body:?}"
        );
        assert!(
            !fork_body[0].contains("step-4"),
            "folded fork must not pin an older worker tool call above its elision row: {fork_body:?}"
        );
        assert!(
            fork_body.last().is_some_and(|r| r.contains("out-9-7")),
            "newest shell output stays visible at the bottom: {fork_body:?}"
        );
    }

    #[test]
    fn transient_approval_strip_does_not_shrink_baseline_commit_window() {
        let mut state = sample_state();
        let mut terminal = Terminal::with_options(
            TestBackend::new(100, 24),
            TerminalOptions {
                viewport: Viewport::Inline(live_viewport_rows(24)),
            },
        )
        .unwrap();
        terminal.draw(|frame| state.render(frame)).unwrap();
        let baseline = state.transcript_window_rows;

        // Opening the 4-row approval strip must keep `transcript_window_rows` at the baseline.
        let (resp_tx, _resp_rx) = oneshot::channel();
        state.pending_approval = Some(PendingApproval {
            request: ApprovalRequest {
                action: SafetyAction::ShellCommand {
                    command: "rm -rf /tmp/demo".into(),
                    cwd: ".".into(),
                    repo_root: "/tmp".into(),
                },
                verdict: SafetyVerdict::RequiresApproval {
                    probability: Some(0.1),
                    reason: "below threshold".into(),
                },
            },
            responder: Some(resp_tx),
        });
        terminal.draw(|frame| state.render(frame)).unwrap();
        assert_eq!(
            state.transcript_window_rows, baseline,
            "transient approval strip must not shrink the baseline commit window"
        );
    }

    #[test]
    fn resumed_transcript_fallback_reconstructs_history_and_emits_scrollback() {
        use crate::session_store::StoredToolCall;

        let mut state = sample_state();
        state.transcript_window_rows = 10;

        let mut msgs = Vec::new();
        for i in 0..8 {
            msgs.push(StoredMessage {
                role: "user".into(),
                text: format!("Prompt turn {i}"),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            });
            msgs.push(StoredMessage {
                role: "assistant".into(),
                text: String::new(),
                reasoning: Some(format!("Thinking {i}")),
                tool_calls: vec![StoredToolCall {
                    id: format!("call-{i}"),
                    name: "explore".into(),
                    arguments_json: format!(r#"{{"question":"Inspect item {i}"}}"#),
                }],
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            });
            msgs.push(StoredMessage {
                role: "tool".into(),
                text: format!("Summary: found item {i}"),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some(format!("call-{i}")),
                tool_name: Some("explore".into()),
                is_error: false,
                image_urls: Vec::new(),
            });
            msgs.push(StoredMessage {
                role: "assistant".into(),
                text: format!("Answer turn {i}"),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            });
        }

        state.load_transcript_fallback(&msgs);
        let committed = committed_rows(&mut state, 100);
        assert!(
            committed.iter().any(|r| r.contains("Prompt turn 0")),
            "earlier resumed user turns must commit to scrollback: {committed:?}"
        );
        assert!(
            committed.iter().any(|r| r.contains("Inspect item 0")),
            "resumed tool calls must reconstruct settled tool cards in scrollback: {committed:?}"
        );
        assert!(
            committed.iter().any(|r| r.contains("Answer turn 0")),
            "earlier resumed assistant answers must commit to scrollback: {committed:?}"
        );
        let live: Vec<String> = state
            .uncommitted_transcript_lines(100)
            .0
            .iter()
            .map(line_text)
            .collect();
        assert!(
            live.iter().any(|r| r.contains("Answer turn 7")),
            "newest resumed turn stays visible in the live window: {live:?}"
        );
    }

    #[test]
    fn parallel_explore_and_modify_render_identically_with_independent_scroll_areas_and_scaled_height()
    {
        for (kind, tool_name, badge_word, arg_key) in [
            (ForkKind::Explore, "explore", "EXPLORE", "question"),
            (ForkKind::Modify, "modify", "MODIFY", "task"),
        ] {
            let mut single = sample_state();
            single.transcript_window_rows = 20;
            single.apply_agent_event(AgentEvent::ToolCall {
                call_id: "c1".into(),
                name: tool_name.into(),
                arguments_json: format!(r#"{{"{arg_key}":"Task alpha"}}"#),
            });
            single.apply_agent_event(AgentEvent::ForkStarted {
                fork_id: "f-single".into(),
                kind,
                labels: vec!["task 1: Task alpha".into()],
                backend: "overlayfs".into(),
            });
            for i in 0..8 {
                single.apply_agent_event(AgentEvent::WorkerToolCall {
                    fork_id: "f-single".into(),
                    worker_index: 0,
                    label: "task 1: Task alpha".into(),
                    call_id: format!("s-{i}"),
                    name: SHELL_TOOL_NAME.into(),
                    arguments_json: format!(r#"{{"command":"echo alpha-{i}"}}"#),
                });
                single.apply_agent_event(AgentEvent::WorkerToolResult {
                    fork_id: "f-single".into(),
                    worker_index: 0,
                    label: "task 1: Task alpha".into(),
                    card: ToolCard {
                        call_id: format!("s-{i}"),
                        name: SHELL_TOOL_NAME.into(),
                        arguments_json: format!(r#"{{"command":"echo alpha-{i}"}}"#),
                        summary: format!("echo alpha-{i} (exit 0)"),
                        content: "ok".into(),
                        is_error: false,
                        diff: None,
                        spill_log_path: None,
                        elapsed_ms: 10,
                    },
                });
            }
            let single_rows = live_rows(&single, 120);
            assert_eq!(
                single_rows.len(),
                1 + LANE_BODY_ROWS_RUNNING,
                "single {tool_name} card must occupy 1 header + LANE_BODY_ROWS_RUNNING rows: {single_rows:?}"
            );

            // Now run 2 parallel tasks of the same kind; heavy streaming output in task 2 must
            // NEVER clip or displace task 1, and total height scales to 2x.
            let mut pair = sample_state();
            pair.transcript_window_rows = 20;
            pair.apply_agent_event(AgentEvent::ToolCall {
                call_id: "p1".into(),
                name: tool_name.into(),
                arguments_json: format!(r#"{{"{arg_key}":"Task alpha"}}"#),
            });
            pair.apply_agent_event(AgentEvent::ToolCall {
                call_id: "p2".into(),
                name: tool_name.into(),
                arguments_json: format!(r#"{{"{arg_key}":"Task beta"}}"#),
            });
            pair.apply_agent_event(AgentEvent::ForkStarted {
                fork_id: "f-pair".into(),
                kind,
                labels: vec!["task 1: Task alpha".into(), "task 2: Task beta".into()],
                backend: "overlayfs".into(),
            });
            for worker_idx in 0u32..2 {
                let tag = if worker_idx == 0 { "alpha" } else { "beta" };
                for i in 0..8 {
                    pair.apply_agent_event(AgentEvent::WorkerToolCall {
                        fork_id: "f-pair".into(),
                        worker_index: worker_idx,
                        label: format!("task {}: Task {tag}", worker_idx + 1),
                        call_id: format!("w{worker_idx}-{i}"),
                        name: SHELL_TOOL_NAME.into(),
                        arguments_json: format!(r#"{{"command":"echo {tag}-{i}"}}"#),
                    });
                    if worker_idx == 1 && i == 7 {
                        pair.apply_agent_event(AgentEvent::WorkerShellOutput {
                            fork_id: "f-pair".into(),
                            worker_index: 1,
                            call_id: format!("w1-{i}"),
                            chunk: (0..25)
                                .map(|l| format!("beta-stream-{l}\n"))
                                .collect(),
                        });
                    } else {
                        pair.apply_agent_event(AgentEvent::WorkerToolResult {
                            fork_id: "f-pair".into(),
                            worker_index: worker_idx,
                            label: format!("task {}: Task {tag}", worker_idx + 1),
                            card: ToolCard {
                                call_id: format!("w{worker_idx}-{i}"),
                                name: SHELL_TOOL_NAME.into(),
                                arguments_json: format!(r#"{{"command":"echo {tag}-{i}"}}"#),
                                summary: format!("echo {tag}-{i} (exit 0)"),
                                content: "ok".into(),
                                is_error: false,
                                diff: None,
                                spill_log_path: None,
                                elapsed_ms: 12,
                            },
                        });
                    }
                }
            }

            let pair_rows = live_rows(&pair, 120);
            assert_eq!(
                pair_rows.len(),
                2 * single_rows.len(),
                "2 parallel {tool_name} tasks must be 2x as tall as 1 task: {pair_rows:?}"
            );
            assert!(
                !pair_rows.iter().any(|r| r.contains(badge_word) || r.contains("├─")),
                "parallel {tool_name} must reconcile with single-task card treatment without duplicate badge/lane headers: {pair_rows:?}"
            );
            assert!(
                pair_rows.iter().any(|r| r.contains("Task alpha") && r.contains("(overlayfs)")),
                "task 1 header must stay visible: {pair_rows:?}"
            );
            assert!(
                pair_rows.iter().any(|r| r.contains("echo alpha-7")),
                "task 1 must keep its own independent scroll window: {pair_rows:?}"
            );
            assert!(
                pair_rows.iter().any(|r| r.contains("Task beta") && r.contains("(overlayfs)")),
                "task 2 header must stay visible: {pair_rows:?}"
            );
            assert!(
                pair_rows.iter().any(|r| r.contains("beta-stream-24")),
                "task 2 must stream its newest output inside its own window: {pair_rows:?}"
            );
        }
    }

    #[test]
    fn post_scrollback_live_rows_top_align_with_zero_blank_gap_when_cards_settle() {
        let mut state = sample_state();
        let mut terminal = Terminal::with_options(
            TestBackend::new(100, 40),
            TerminalOptions {
                viewport: Viewport::Inline(live_viewport_rows(40)),
            },
        )
        .unwrap();
        // Establish real scrollback above the live region.
        for i in 0..30 {
            state.push_system_note(format!("earlier turn {i}"), false);
        }
        terminal.draw(|frame| state.render(frame)).unwrap();
        let commit = state.take_commit(100);
        assert!(!commit.is_empty(), "earlier notes commit into scrollback");
        commit_rows(&mut terminal, commit, state.palette).unwrap();

        // Now add a running task, then settle it so uncommitted rows are shorter than the live
        // region height; row 0 of the live region must stay flush against scrollback (no gap).
        start_modify_fork(&mut state);
        state.apply_agent_event(AgentEvent::ForkCompleted {
            fork_id: "fork-1".into(),
            kind: ForkKind::Modify,
            succeeded: 1,
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: "done".into(),
        });
        state.apply_agent_event(AgentEvent::ToolResult {
            card: ToolCard {
                call_id: "m-1".into(),
                name: "modify".into(),
                arguments_json: r#"{"task":"Refactor parse_config"}"#.into(),
                summary: "done".into(),
                content: "success: true".into(),
                is_error: false,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 50,
            },
        });
        // Flush any newly overflowing settled rows, then shrink the visible set by clearing trailing
        // items while keeping committed_items > 0.
        let commit2 = state.take_commit(100);
        commit_rows(&mut terminal, commit2, state.palette).unwrap();
        let mut state2 = sample_state();
        state2.transcript_window_rows = 20;
        state2.committed_items = 1;
        state2.transcript.push(TranscriptItem::User {
            text: "committed earlier".into(),
        });
        state2.push_system_note("Right below scrollback.".into(), false);

        let mut term2 = Terminal::with_options(
            TestBackend::new(100, 40),
            TerminalOptions {
                viewport: Viewport::Inline(live_viewport_rows(40)),
            },
        )
        .unwrap();
        term2.draw(|frame| state2.render(frame)).unwrap();
        let viewport_top = term2.get_frame().area().top() as usize;
        let text = buffer_text(&term2);
        let rows: Vec<&str> = text.lines().collect();
        assert!(
            rows[viewport_top].contains("Right below scrollback."),
            "once scrollback exists, live rows must start flush at viewport top without blank padding: {:?}",
            &rows[viewport_top..]
        );
    }

    #[test]
    fn running_worker_lane_keeps_steady_height_across_shell_completion() {
        let mut state = sample_state();
        state.transcript_window_rows = 20;
        start_modify_fork(&mut state);
        for i in 0..7 {
            state.apply_agent_event(AgentEvent::WorkerToolCall {
                fork_id: "fork-1".into(),
                worker_index: 0,
                label: "task 1: Refactor parse_config".into(),
                call_id: format!("sh-{i}"),
                name: SHELL_TOOL_NAME.into(),
                arguments_json: format!(r#"{{"command":"echo step-{i}"}}"#),
            });
            state.apply_agent_event(AgentEvent::WorkerShellOutput {
                fork_id: "fork-1".into(),
                worker_index: 0,
                call_id: format!("sh-{i}"),
                chunk: "line 1\nline 2\nline 3\nline 4\n".into(),
            });
            if i < 6 {
                state.apply_agent_event(AgentEvent::WorkerToolResult {
                    fork_id: "fork-1".into(),
                    worker_index: 0,
                    label: "task 1: Refactor parse_config".into(),
                    card: ToolCard {
                        call_id: format!("sh-{i}"),
                        name: SHELL_TOOL_NAME.into(),
                        arguments_json: format!(r#"{{"command":"echo step-{i}"}}"#),
                        summary: format!("echo step-{i} (exit 0)"),
                        content: "ok".into(),
                        is_error: false,
                        diff: None,
                        spill_log_path: None,
                        elapsed_ms: 10,
                    },
                });
            }
        }
        let while_shell_running = live_rows(&state, 100).len();
        state.apply_agent_event(AgentEvent::WorkerToolResult {
            fork_id: "fork-1".into(),
            worker_index: 0,
            label: "task 1: Refactor parse_config".into(),
            card: ToolCard {
                call_id: "sh-6".into(),
                name: SHELL_TOOL_NAME.into(),
                arguments_json: r#"{"command":"echo step-6"}"#.into(),
                summary: "echo step-6 (exit 0)".into(),
                content: "ok".into(),
                is_error: false,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 10,
            },
        });
        let after_shell_finished = live_rows(&state, 100).len();
        assert_eq!(
            while_shell_running, after_shell_finished,
            "completing a shell call inside a running worker lane must not snap the card height"
        );
    }

    #[test]
    fn session_selector_filters_renders_and_dispatches_resume() {
        let mut state = sample_state();
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (btw_tx, _btw_rx) = mpsc::unbounded_channel();
        let mut btw = BtwControl::new(btw_tx);
        let mut active_cancel: Option<watch::Sender<bool>> = None;
        let mut should_quit = false;

        // `/sessions` opens the session selector and requests ListSessions.
        state.composer.set_text("/sessions".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(matches!(
            state.active_panel,
            Some(ActivePanel::SessionPicker(ref p)) if p.loading
        ));
        assert!(matches!(cmd_rx.try_recv(), Ok(WorkerCommand::ListSessions)));

        // Populate sessions and verify rendering + live substring filtering + Enter resume.
        let now = now_unix_ms();
        let make_rec = |id: &str, title: &str, mins_ago: u64| SessionRecord {
            session_id: id.into(),
            continuation_id: format!("cont-{id}"),
            git_tree_oid: None,
            model_id: "deepseek-v4".into(),
            prefix_fingerprint: None,
            created_unix_ms: now.saturating_sub(mins_ago * 60_000),
            updated_unix_ms: now.saturating_sub(mins_ago * 60_000),
            title: title.into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: title.into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            }],
            checkpoints: Vec::new(),
        };
        if let Some(ActivePanel::SessionPicker(picker)) = &mut state.active_panel {
            picker.loading = false;
            picker.sessions = vec![
                make_rec("s-current", "Current session", 1),
                make_rec("s-alpha", "Refactor parser", 12),
                make_rec("s-beta", "Fix GPU cache bug", 90),
            ];
            picker.selected = 1;
        }
        state.session_id = "s-current".into();

        for (w, h) in [(80, 24), (140, 40)] {
            let screen = render_screen(&mut state, w, h);
            assert!(screen.contains("SESSIONS"), "missing SESSIONS badge at {w}x{h}");
            assert!(screen.contains("Refactor parser"), "missing session title at {w}x{h}");
            assert!(screen.contains("Fix GPU cache bug"), "missing second session at {w}x{h}");
        }

        // Type filter "gpu" to narrow to s-beta, then press Enter to resume it.
        for ch in ['g', 'p', 'u'] {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &cmd_tx,
                &mut btw,
                &mut active_cancel,
                &mut should_quit,
            );
        }
        let filtered_screen = render_screen(&mut state, 100, 30);
        assert!(filtered_screen.contains("filter:") && filtered_screen.contains("gpu"));
        assert!(filtered_screen.contains("Fix GPU cache bug"));
        assert!(!filtered_screen.contains("Refactor parser"));

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(state.active_panel.is_none());
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::Resume(Some(ref id))) if id == "s-beta"
        ));
    }

    #[test]
    fn config_panel_and_theme_picker_support_live_preview_revert_and_persistence() {
        use crate::theme::TOKYO_NIGHT;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("config.toml");

        let mut state = sample_state();
        state.preferences_path = Some(cfg_path.clone());
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (btw_tx, _btw_rx) = mpsc::unbounded_channel();
        let mut btw = BtwControl::new(btw_tx);
        let mut active_cancel: Option<watch::Sender<bool>> = None;
        let mut should_quit = false;

        // Open `/config` and render at narrow & wide sizes.
        state.composer.set_text("/config".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(matches!(state.active_panel, Some(ActivePanel::Config(_))));
        for (w, h) in [(80, 24), (140, 40)] {
            let screen = render_screen(&mut state, w, h);
            assert!(screen.contains("CONFIG"), "missing CONFIG badge at {w}x{h}");
            assert!(screen.contains("Flare Dark"), "missing active theme name at {w}x{h}");
            assert!(screen.contains("Auto-compaction"), "missing compaction row at {w}x{h}");
        }

        // Press Enter on row 0 (Theme) -> opens ThemePicker.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(matches!(state.active_panel, Some(ActivePanel::ThemePicker(_))));
        let theme_screen = render_screen(&mut state, 120, 32);
        assert!(theme_screen.contains("THEMES") && theme_screen.contains("Tokyo Night"));

        // Move Down twice: live preview switches palette immediately (0 -> 1 -> 2 = Tokyo Night).
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(state.palette, TOKYO_NIGHT, "browsing themes must live-preview immediately");

        // Pressing Esc reverts the live preview back to Flare Dark and returns to Config panel.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(state.palette, FLARE_DARK, "Esc must revert unconfirmed theme preview");
        assert!(matches!(state.active_panel, Some(ActivePanel::Config(_))));

        // Re-open ThemePicker, pick Tokyo Night, press Enter -> persists to config.toml!
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(state.palette, TOKYO_NIGHT);
        let saved = TuiPreferences::load_from(&cfg_path);
        assert_eq!(saved.theme, "tokyo-night");

        // In Config panel, toggle Auto-approve all (row 1), cycle Worker pane height (row 4),
        // adjust Auto-compaction (row 5), and toggle Load AGENTS.md (row 6).
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Right, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(state.allow_session);
        assert!(TuiPreferences::load_from(&cfg_path).auto_approve_all);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::ApplyConfig { allow_session: true, .. })
        ));

        for _ in 0..3 {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
                &cmd_tx,
                &mut btw,
                &mut active_cancel,
                &mut should_quit,
            );
        }
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Right, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert_eq!(state.worker_pane_rows, 10);
        assert_eq!(TuiPreferences::load_from(&cfg_path).worker_pane_rows, 10);

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Left, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!((state.compaction_threshold - 0.80).abs() < 1e-6);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::ApplyConfig { compaction_threshold, .. }) if (compaction_threshold - 0.80).abs() < 1e-6
        ));

        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Right, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(!state.load_agents_md);
        assert!(!TuiPreferences::load_from(&cfg_path).load_agents_md);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::ApplyConfig { load_agents_md: false, .. })
        ));

        // Close config panel cleanly with Esc.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(state.active_panel.is_none());
    }

    #[test]
    fn tool_card_indicates_when_main_thread_receives_attached_images() {
        let mut state = sample_state();
        state.apply_agent_event(AgentEvent::ToolCall {
            call_id: "c-img".into(),
            name: "explore".into(),
            arguments_json: r#"{"question":"Inspect screenshots/title.png"}"#.into(),
        });
        state.apply_agent_event(AgentEvent::ForkStarted {
            fork_id: "fork-img".into(),
            kind: ForkKind::Explore,
            labels: vec!["explore 1: Inspect screenshots/title.png".into()],
            backend: "overlayfs".into(),
        });
        state.apply_agent_event(AgentEvent::WorkerToolResult {
            fork_id: "fork-img".into(),
            worker_index: 0,
            label: "explore 1: Inspect screenshots/title.png".into(),
            card: ToolCard {
                call_id: "w-view".into(),
                name: "view_image".into(),
                arguments_json: r#"{"path":"screenshots/title.png"}"#.into(),
                summary: "screenshots/title.png (1024x640, 275.6 KiB)".into(),
                content: "[image screenshots/title.png]".into(),
                is_error: false,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 9,
            },
        });
        state.apply_agent_event(AgentEvent::ForkCompleted {
            fork_id: "fork-img".into(),
            kind: ForkKind::Explore,
            succeeded: 1,
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: "Inspected title screen".into(),
        });
        state.apply_agent_event(AgentEvent::ToolResult {
            card: ToolCard {
                call_id: "c-img".into(),
                name: "explore".into(),
                arguments_json: r#"{"question":"Inspect screenshots/title.png"}"#.into(),
                summary: "Inspected title screen (1 image(s))".into(),
                content: "success: true\nSummary: Inspected title screen.\n\nImage pins (attached visually in order from disk):\n[image 1] screenshots/title.png (image/png, 1024x640, 275.6 KiB) — Title screen\n".into(),
                is_error: false,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 820,
            },
        });
        let screen = render_screen(&mut state, 120, 24);
        let lines: Vec<&str> = screen.lines().collect();
        let explore_idx = lines
            .iter()
            .position(|l| l.contains("✓ Explore"))
            .expect("Explore line present");
        let worker_view_idx = lines
            .iter()
            .position(|l| l.contains("│ ✓ View screenshots/title.png"))
            .expect("worker View line present");
        let viewed_idx = lines
            .iter()
            .position(|l| l.contains("▣ Viewed image: screenshots/title.png"))
            .expect("Viewed image line present");
        assert!(
            viewed_idx > worker_view_idx,
            "Viewed image must render AFTER the explore card and its nested worker tools:\n{screen}"
        );
        let explore_indent = lines[explore_idx].find('✓').unwrap();
        let viewed_indent = lines[viewed_idx].find('▣').unwrap();
        assert_eq!(
            viewed_indent, explore_indent,
            "Viewed image must match the Explore card's indent level (not nested under │):\n{screen}"
        );
        assert!(lines[viewed_idx].contains("1024x640"));

        // Survives `/resume` reconstruction from `StoredMessage`.
        let mut resumed = sample_state();
        resumed.load_transcript_fallback(&[
            StoredMessage {
                role: "assistant".into(),
                text: String::new(),
                reasoning: None,
                tool_calls: vec![crate::session_store::StoredToolCall {
                    id: "c-img".into(),
                    name: "explore".into(),
                    arguments_json: r#"{"question":"Inspect screenshots/title.png"}"#.into(),
                }],
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            },
            StoredMessage {
                role: "tool".into(),
                text: "success: true\nSummary: ok\n\nImage pins (attached visually in order from disk):\n[image 1] screenshots/title.png (image/png, 1024x640, 275.6 KiB)\n".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c-img".into()),
                tool_name: Some("explore".into()),
                is_error: false,
                image_urls: vec!["data:image/png;base64,AAAA".into()],
            },
        ]);
        let resumed_screen = render_screen(&mut resumed, 120, 24);
        assert!(
            resumed_screen.contains("Viewed image: screenshots/title.png"),
            "resumed transcript must preserve viewed image indicator:\n{resumed_screen}"
        );
    }

    #[test]
    fn server_picker_filters_renders_rescans_and_dispatches_switch() {
        let mut state = sample_state();
        state.server_url = "http://192.168.1.10:8000".into();
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (btw_tx, _btw_rx) = mpsc::unbounded_channel();
        let mut btw = BtwControl::new(btw_tx);
        let mut active_cancel: Option<watch::Sender<bool>> = None;
        let mut should_quit = false;

        // Open `/servers` -> enters loading state and dispatches `DiscoverServers`.
        state.composer.set_text("/servers".into());
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(matches!(state.active_panel, Some(ActivePanel::ServerPicker(_))));
        assert!(matches!(cmd_rx.try_recv(), Ok(WorkerCommand::DiscoverServers)));

        // Populate two discovered servers.
        if let Some(ActivePanel::ServerPicker(picker)) = &mut state.active_panel {
            picker.loading = false;
            picker.servers = vec![
                DiscoveredServer {
                    name: "pulsar:8000".into(),
                    url: "http://192.168.1.10:8000".into(),
                    model_id: "deepseek-v4".into(),
                    server_id: "aaa".into(),
                    product: "flare".into(),
                    supports_continuations_grpc: true,
                    supports_vision: true,
                    strict_tools_active: true,
                    max_model_len: 1_048_576,
                    is_local: true,
                    reachable: true,
                },
                DiscoveredServer {
                    name: "orion:8000".into(),
                    url: "http://192.168.1.20:8000".into(),
                    model_id: "qwen-coder".into(),
                    server_id: "bbb".into(),
                    product: "flare".into(),
                    supports_continuations_grpc: true,
                    supports_vision: false,
                    strict_tools_active: true,
                    max_model_len: 262_144,
                    is_local: false,
                    reachable: true,
                },
            ];
            picker.selected = 0;
        }
        let screen = render_screen(&mut state, 120, 26);
        assert!(screen.contains("SERVERS"), "missing SERVERS badge:\n{screen}");
        assert!(screen.contains("pulsar:8000") && screen.contains("orion:8000"));
        assert!(screen.contains("deepseek-v4") && screen.contains("qwen-coder"));

        // Ctrl-R triggers a live rescan.
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(matches!(cmd_rx.try_recv(), Ok(WorkerCommand::DiscoverServers)));
        if let Some(ActivePanel::ServerPicker(picker)) = &mut state.active_panel {
            picker.loading = false;
        }

        // Type filter "qwen" -> narrows to `orion:8000`, Enter dispatches `SwitchServer`.
        for ch in "qwen".chars() {
            handle_key_event(
                &mut state,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &cmd_tx,
                &mut btw,
                &mut active_cancel,
                &mut should_quit,
            );
        }
        handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &cmd_tx,
            &mut btw,
            &mut active_cancel,
            &mut should_quit,
        );
        assert!(state.active_panel.is_none());
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCommand::SwitchServer { ref url, ref name })
                if url == "http://192.168.1.20:8000" && name == "orion:8000"
        ));
    }
}
