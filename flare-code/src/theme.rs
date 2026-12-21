/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Built-in TUI color palettes and persistent user preferences (`~/.config/flare-code/config.toml`).

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use ratatui::style::{Color, Style};
use serde::{Deserialize, Serialize};

use crate::orchestrator::DEFAULT_COMPACTION_THRESHOLD;

static CONFIG_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Complete semantic color palette for the Flare Code TUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub background: Color,
    pub surface: Color,
    pub surface_alt: Color,
    pub muted: Color,
    pub text: Color,
    pub cyan: Color,
    pub green: Color,
    pub purple: Color,
    pub gold: Color,
    pub red: Color,
    pub track: Color,
    pub diff_add_bg: Color,
    pub diff_del_bg: Color,
    pub approval_bg: Color,
}

impl Palette {
    /// Base style applied to both committed scrollback rows (`insert_before`) and live viewport
    /// rows so every row looks identical before and after committing.
    pub const fn transcript_style(self) -> Style {
        Style::new().bg(self.background).fg(self.text)
    }

    /// Foreground color used on filled accent badges (such as `FLARE`, `BTW`, `RACE`) for crisp
    /// contrast across both dark and light themes.
    pub const fn badge_fg(self) -> Color {
        match self.background {
            Color::Reset => Color::Rgb(18, 20, 24),
            bg => bg,
        }
    }
}

/// Default Flare dark navy palette aligned with `helios/src/server/dashboard.rs`.
pub const FLARE_DARK: Palette = Palette {
    id: "flare",
    name: "Flare Dark",
    description: "Default Flare dark navy with cyan and violet accents",
    background: Color::Rgb(13, 18, 28),
    surface: Color::Rgb(19, 26, 40),
    surface_alt: Color::Rgb(26, 36, 54),
    muted: Color::Rgb(126, 146, 166),
    text: Color::Rgb(221, 232, 242),
    cyan: Color::Rgb(130, 184, 204),
    green: Color::Rgb(145, 222, 139),
    purple: Color::Rgb(191, 157, 245),
    gold: Color::Rgb(244, 196, 112),
    red: Color::Rgb(240, 128, 128),
    track: Color::Rgb(50, 64, 80),
    diff_add_bg: Color::Rgb(20, 44, 30),
    diff_del_bg: Color::Rgb(52, 24, 28),
    approval_bg: Color::Rgb(34, 29, 20),
};

pub const TERMINAL_NATIVE: Palette = Palette {
    id: "terminal",
    name: "Terminal Native",
    description: "Inherits your dark terminal background with muted monochrome accents",
    background: Color::Reset,
    surface: Color::Rgb(25, 27, 32),
    surface_alt: Color::Rgb(40, 43, 50),
    muted: Color::Rgb(144, 149, 160),
    text: Color::Reset,
    cyan: Color::Rgb(154, 182, 198),
    green: Color::Rgb(132, 194, 148),
    purple: Color::Rgb(176, 166, 208),
    gold: Color::Rgb(218, 186, 126),
    red: Color::Rgb(218, 124, 128),
    track: Color::Rgb(64, 68, 78),
    diff_add_bg: Color::Rgb(22, 40, 30),
    diff_del_bg: Color::Rgb(46, 25, 29),
    approval_bg: Color::Rgb(40, 34, 24),
};

pub const TOKYO_NIGHT: Palette = Palette {
    id: "tokyo-night",
    name: "Tokyo Night",
    description: "Deep indigo night with luminous blue, green, and magenta",
    background: Color::Rgb(26, 27, 38),
    surface: Color::Rgb(31, 35, 53),
    surface_alt: Color::Rgb(41, 46, 66),
    muted: Color::Rgb(120, 130, 168),
    text: Color::Rgb(192, 202, 245),
    cyan: Color::Rgb(125, 207, 255),
    green: Color::Rgb(158, 206, 106),
    purple: Color::Rgb(187, 154, 247),
    gold: Color::Rgb(224, 175, 104),
    red: Color::Rgb(247, 118, 142),
    track: Color::Rgb(59, 66, 97),
    diff_add_bg: Color::Rgb(28, 48, 38),
    diff_del_bg: Color::Rgb(56, 28, 38),
    approval_bg: Color::Rgb(48, 40, 28),
};

pub const CATPPUCCIN_MOCHA: Palette = Palette {
    id: "catppuccin-mocha",
    name: "Catppuccin Mocha",
    description: "Soothing pastel dark palette on warm slate",
    background: Color::Rgb(30, 30, 46),
    surface: Color::Rgb(36, 39, 58),
    surface_alt: Color::Rgb(49, 50, 68),
    muted: Color::Rgb(147, 153, 178),
    text: Color::Rgb(205, 214, 244),
    cyan: Color::Rgb(137, 220, 235),
    green: Color::Rgb(166, 227, 161),
    purple: Color::Rgb(203, 166, 247),
    gold: Color::Rgb(249, 226, 175),
    red: Color::Rgb(243, 139, 168),
    track: Color::Rgb(69, 71, 90),
    diff_add_bg: Color::Rgb(30, 52, 42),
    diff_del_bg: Color::Rgb(58, 32, 44),
    approval_bg: Color::Rgb(50, 44, 34),
};

pub const CATPPUCCIN_LATTE: Palette = Palette {
    id: "catppuccin-latte",
    name: "Catppuccin Latte",
    description: "High-contrast warm light theme",
    background: Color::Rgb(239, 241, 245),
    surface: Color::Rgb(230, 233, 239),
    surface_alt: Color::Rgb(216, 220, 229),
    muted: Color::Rgb(104, 108, 130),
    text: Color::Rgb(76, 79, 105),
    cyan: Color::Rgb(16, 130, 168),
    green: Color::Rgb(48, 138, 42),
    purple: Color::Rgb(136, 57, 239),
    gold: Color::Rgb(210, 130, 22),
    red: Color::Rgb(210, 15, 57),
    track: Color::Rgb(176, 180, 194),
    diff_add_bg: Color::Rgb(218, 240, 218),
    diff_del_bg: Color::Rgb(248, 220, 226),
    approval_bg: Color::Rgb(248, 236, 208),
};

pub const GRUVBOX_DARK: Palette = Palette {
    id: "gruvbox-dark",
    name: "Gruvbox Dark",
    description: "Retro warm charcoal with earthy amber and olive tones",
    background: Color::Rgb(40, 40, 40),
    surface: Color::Rgb(50, 48, 47),
    surface_alt: Color::Rgb(68, 63, 59),
    muted: Color::Rgb(168, 153, 132),
    text: Color::Rgb(235, 219, 178),
    cyan: Color::Rgb(139, 179, 166),
    green: Color::Rgb(184, 187, 38),
    purple: Color::Rgb(211, 134, 155),
    gold: Color::Rgb(250, 189, 47),
    red: Color::Rgb(240, 102, 84),
    track: Color::Rgb(84, 77, 72),
    diff_add_bg: Color::Rgb(44, 56, 36),
    diff_del_bg: Color::Rgb(62, 34, 32),
    approval_bg: Color::Rgb(62, 52, 32),
};

pub const NORD: Palette = Palette {
    id: "nord",
    name: "Nord",
    description: "Arctic bluish-grey surfaces with frost cyan accents",
    background: Color::Rgb(46, 52, 64),
    surface: Color::Rgb(53, 60, 74),
    surface_alt: Color::Rgb(67, 76, 94),
    muted: Color::Rgb(143, 156, 178),
    text: Color::Rgb(236, 239, 244),
    cyan: Color::Rgb(136, 192, 208),
    green: Color::Rgb(163, 190, 140),
    purple: Color::Rgb(180, 142, 173),
    gold: Color::Rgb(235, 203, 139),
    red: Color::Rgb(191, 97, 106),
    track: Color::Rgb(76, 86, 106),
    diff_add_bg: Color::Rgb(46, 66, 54),
    diff_del_bg: Color::Rgb(70, 46, 52),
    approval_bg: Color::Rgb(66, 60, 46),
};

pub const DRACULA: Palette = Palette {
    id: "dracula",
    name: "Dracula",
    description: "Vibrant vampire dark with electric cyan, green, and violet",
    background: Color::Rgb(40, 42, 54),
    surface: Color::Rgb(48, 51, 66),
    surface_alt: Color::Rgb(68, 71, 90),
    muted: Color::Rgb(150, 162, 196),
    text: Color::Rgb(248, 248, 242),
    cyan: Color::Rgb(139, 233, 253),
    green: Color::Rgb(80, 250, 123),
    purple: Color::Rgb(189, 147, 249),
    gold: Color::Rgb(241, 250, 140),
    red: Color::Rgb(255, 98, 98),
    track: Color::Rgb(78, 82, 106),
    diff_add_bg: Color::Rgb(28, 52, 42),
    diff_del_bg: Color::Rgb(62, 33, 42),
    approval_bg: Color::Rgb(60, 56, 36),
};

pub const ROSE_PINE: Palette = Palette {
    id: "rose-pine",
    name: "Rosé Pine",
    description: "Low-glare twilight plum with foam, iris, and gold",
    background: Color::Rgb(25, 23, 36),
    surface: Color::Rgb(31, 29, 46),
    surface_alt: Color::Rgb(38, 35, 58),
    muted: Color::Rgb(144, 140, 170),
    text: Color::Rgb(224, 222, 244),
    cyan: Color::Rgb(156, 207, 216),
    green: Color::Rgb(110, 186, 168),
    purple: Color::Rgb(196, 167, 231),
    gold: Color::Rgb(246, 193, 119),
    red: Color::Rgb(235, 111, 146),
    track: Color::Rgb(64, 61, 82),
    diff_add_bg: Color::Rgb(28, 48, 46),
    diff_del_bg: Color::Rgb(58, 28, 42),
    approval_bg: Color::Rgb(52, 42, 34),
};

pub const SOLARIZED_LIGHT: Palette = Palette {
    id: "solarized-light",
    name: "Solarized Light",
    description: "Classic warm cream light palette with balanced accents",
    background: Color::Rgb(253, 246, 227),
    surface: Color::Rgb(238, 232, 213),
    surface_alt: Color::Rgb(228, 221, 200),
    muted: Color::Rgb(106, 124, 128),
    text: Color::Rgb(88, 110, 117),
    cyan: Color::Rgb(24, 136, 130),
    green: Color::Rgb(106, 132, 0),
    purple: Color::Rgb(108, 113, 196),
    gold: Color::Rgb(176, 130, 0),
    red: Color::Rgb(214, 50, 47),
    track: Color::Rgb(196, 189, 168),
    diff_add_bg: Color::Rgb(233, 240, 212),
    diff_del_bg: Color::Rgb(250, 224, 218),
    approval_bg: Color::Rgb(244, 232, 198),
};

/// Ordered catalog of built-in TUI themes selectable in `/config`.
pub const BUILTIN_THEMES: &[Palette] = &[
    FLARE_DARK,
    TERMINAL_NATIVE,
    TOKYO_NIGHT,
    CATPPUCCIN_MOCHA,
    CATPPUCCIN_LATTE,
    GRUVBOX_DARK,
    NORD,
    DRACULA,
    ROSE_PINE,
    SOLARIZED_LIGHT,
];

/// Looks up a built-in theme by ID or display name (case-insensitive, `-` / `_` / space tolerant).
pub fn find_theme(query: &str) -> Option<Palette> {
    let norm = normalize_theme_key(query);
    if norm.is_empty() {
        return None;
    }
    BUILTIN_THEMES
        .iter()
        .copied()
        .find(|p| normalize_theme_key(p.id) == norm || normalize_theme_key(p.name) == norm)
}

/// Returns the index of `palette.id` inside [`BUILTIN_THEMES`] (falling back to `0`).
pub fn theme_index(id: &str) -> usize {
    let norm = normalize_theme_key(id);
    BUILTIN_THEMES
        .iter()
        .position(|p| normalize_theme_key(p.id) == norm)
        .unwrap_or(0)
}

fn normalize_theme_key(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Persistent interactive TUI preferences stored under `$XDG_CONFIG_HOME/flare-code/config.toml`
/// (or `~/.config/flare-code/config.toml`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TuiPreferences {
    pub theme: String,
    pub auto_approve_all: bool,
    pub thinking_expanded: bool,
    pub show_telemetry: bool,
    pub worker_pane_rows: usize,
    pub compaction_threshold: f64,
    pub load_agents_md: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_server_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_server_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_server_model: Option<String>,
}

impl Default for TuiPreferences {
    fn default() -> Self {
        Self {
            theme: FLARE_DARK.id.to_owned(),
            auto_approve_all: false,
            thinking_expanded: false,
            show_telemetry: true,
            worker_pane_rows: 7,
            compaction_threshold: DEFAULT_COMPACTION_THRESHOLD,
            load_agents_md: true,
            last_server_url: None,
            last_server_name: None,
            last_server_model: None,
        }
    }
}

impl TuiPreferences {
    /// Resolves the configured [`Palette`], falling back to [`FLARE_DARK`] on unknown IDs.
    pub fn palette(&self) -> Palette {
        find_theme(&self.theme).unwrap_or(FLARE_DARK)
    }

    /// Clamps `compaction_threshold` into the safe `[0.50, 0.95]` operating range.
    pub fn clamped_compaction_threshold(&self) -> f64 {
        if self.compaction_threshold.is_finite() {
            self.compaction_threshold.clamp(0.50, 0.95)
        } else {
            DEFAULT_COMPACTION_THRESHOLD
        }
    }

    /// Clamps `worker_pane_rows` to a clean `[3, 12]` range for per-task scroll windows.
    pub fn clamped_worker_pane_rows(&self) -> usize {
        self.worker_pane_rows.clamp(3, 12)
    }

    /// Loads preferences from `path`, returning defaults if the file is missing or unreadable.
    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut parsed: Self = toml::from_str(&raw).unwrap_or_default();
        parsed.theme = parsed.palette().id.to_owned();
        parsed.compaction_threshold = parsed.clamped_compaction_threshold();
        parsed.worker_pane_rows = parsed.clamped_worker_pane_rows();
        parsed
    }

    /// Loads preferences from the default XDG user config path.
    pub fn load_default() -> Self {
        Self::load_from(&default_tui_config_path())
    }

    /// Atomically persists preferences to `path`.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create config dir {}: {e}", parent.display()))?;
        }
        let body = toml::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize preferences: {e}"))?;
        let seq = CONFIG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.tmp.{}.{seq}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("config.toml"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let mut file = fs::File::create(&tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        file.write_all(body.as_bytes())
            .map_err(|e| format!("failed to write {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, path)
            .map_err(|e| format!("failed to persist {}: {e}", path.display()))?;
        Ok(())
    }

    /// Atomically persists preferences to the default XDG user config path.
    pub fn save_default(&self) -> Result<(), String> {
        self.save_to(&default_tui_config_path())
    }
}

/// Resolves `$XDG_CONFIG_HOME/flare-code/config.toml` or `~/.config/flare-code/config.toml`.
pub fn default_tui_config_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("flare-code").join("config.toml");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".config")
            .join("flare-code")
            .join("config.toml");
    }
    std::env::temp_dir().join("flare-code").join("config.toml")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn builtin_themes_have_unique_ids_and_fuzzy_lookup() {
        let mut ids = std::collections::HashSet::new();
        for theme in BUILTIN_THEMES {
            assert!(ids.insert(theme.id), "duplicate theme id {}", theme.id);
            assert_eq!(find_theme(theme.id), Some(*theme));
            assert_eq!(find_theme(theme.name), Some(*theme));
        }
        assert_eq!(find_theme("Tokyo_Night"), Some(TOKYO_NIGHT));
        assert_eq!(find_theme("catppuccin latte"), Some(CATPPUCCIN_LATTE));
        assert_eq!(find_theme("nonexistent"), None);
    }

    #[test]
    fn tui_preferences_round_trip_and_clamp() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        assert_eq!(TuiPreferences::load_from(&path), TuiPreferences::default());

        let prefs = TuiPreferences {
            theme: "nord".into(),
            auto_approve_all: true,
            thinking_expanded: true,
            show_telemetry: false,
            worker_pane_rows: 10,
            compaction_threshold: 0.75,
            load_agents_md: false,
            last_server_url: Some("http://192.168.1.20:8000".into()),
            last_server_name: Some("orion:8000".into()),
            last_server_model: Some("deepseek-v4".into()),
        };
        prefs.save_to(&path).unwrap();
        let loaded = TuiPreferences::load_from(&path);
        assert_eq!(loaded, prefs);
        assert_eq!(loaded.palette(), NORD);

        fs::write(
            &path,
            "theme = \"unknown\"\ncompaction_threshold = 9.0\nworker_pane_rows = 99\n",
        )
        .unwrap();
        let clamped = TuiPreferences::load_from(&path);
        assert_eq!(clamped.theme, FLARE_DARK.id);
        assert!((clamped.compaction_threshold - 0.95).abs() < 1e-9);
        assert_eq!(clamped.worker_pane_rows, 12);
    }
}
