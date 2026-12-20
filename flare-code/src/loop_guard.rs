/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Streaming repetition and reasoning-loop detector for mid-turn `CancelTurn` recovery.

use std::collections::{HashMap, HashSet};

/// Minimum length (in Unicode scalar values) of a consecutively repeated substring that trips the
/// substring loop detector.
pub const MIN_REPEAT_SUBSTRING_CHARS: usize = 40;
/// Minimum consecutive repetitions of a substring of at least [`MIN_REPEAT_SUBSTRING_CHARS`]
/// characters required to trigger detection.
pub const MIN_CONSECUTIVE_SUBSTRING_REPEATS: usize = 4;
/// Minimum length (in Unicode scalar values) for short-period high-repetition detection.
pub const MIN_SHORT_REPEAT_SUBSTRING_CHARS: usize = 12;
/// Minimum consecutive repetitions required for short periods (`12..40` chars).
pub const MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS: usize = 8;
/// Minimum word-sequence length for sliding-window cycle detection.
pub const MIN_NGRAM_WORDS: usize = 16;
/// Minimum non-overlapping occurrences of a [`MIN_NGRAM_WORDS`]-word n-gram inside the sliding
/// window required to trigger detection.
pub const MIN_NGRAM_REPEATS: usize = 5;
/// Maximum recent characters scanned for consecutive substring repetition per update.
const SUBSTRING_WINDOW_CHARS: usize = 4096;
/// Maximum recent words scanned for n-gram cycles per update.
const NGRAM_WINDOW_WORDS: usize = 400;
/// Minimum reasoning characters accumulated before low-novelty progress checks run.
const LOW_NOVELTY_MIN_CHARS: usize = 12 * 1024;
/// Recent word count inspected for low-novelty reasoning loops.
const LOW_NOVELTY_WINDOW_WORDS: usize = 300;
/// Unique-to-total word ratio below which long reasoning is classified as stalled.
const LOW_NOVELTY_MAX_RATIO: f64 = 0.15;

/// Diagnostic returned when [`LoopGuard`] detects degenerate repetition in a live turn stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopDetection {
    /// True when the loop occurred while streaming `ReasoningDelta` rather than `TextDelta`.
    pub in_reasoning: bool,
    /// Short machine- and human-readable explanation of the triggered rule.
    pub reason: String,
    /// Clean stream prefix before the first repetition began.
    pub pre_loop_prefix: String,
}

/// Per-turn streaming monitor for `ReasoningDelta`, `TextDelta`, and `ToolCallDelta` chunks.
#[derive(Clone, Debug, Default)]
pub struct LoopGuard {
    reasoning_buf: String,
    text_buf: String,
    tool_args_bufs: HashMap<u32, String>,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets accumulated reasoning, text, and tool-argument buffers before a restarted or new
    /// round.
    pub fn reset(&mut self) {
        self.reasoning_buf.clear();
        self.text_buf.clear();
        self.tool_args_bufs.clear();
    }

    pub fn reasoning(&self) -> &str {
        &self.reasoning_buf
    }

    pub fn text(&self) -> &str {
        &self.text_buf
    }

    /// Appends a streaming `ReasoningDelta` chunk and returns a [`LoopDetection`] if repetition
    /// thresholds are crossed.
    pub fn push_reasoning(&mut self, delta: &str) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        self.reasoning_buf.push_str(delta);
        detect_loop(&self.reasoning_buf, true)
    }

    /// Appends a streaming `TextDelta` chunk and returns a [`LoopDetection`] if repetition
    /// thresholds are crossed.
    pub fn push_text(&mut self, delta: &str) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        self.text_buf.push_str(delta);
        detect_loop(&self.text_buf, false)
    }

    /// Appends a streaming `ToolCallDelta.arguments_delta` chunk for `call_index` and detects
    /// consecutive substring repetition (such as degenerate loops inside `finish.summary` or
    /// `write.content`) without applying word n-gram checks to structured JSON arrays.
    pub fn push_tool_args(&mut self, call_index: u32, delta: &str) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        let buf = self.tool_args_bufs.entry(call_index).or_default();
        buf.push_str(delta);
        let (period, repeats, prefix_end) = detect_consecutive_substring_repeat(buf)?;
        let prefix = buf[..prefix_end].trim_end().to_owned();
        Some(LoopDetection {
            in_reasoning: false,
            reason: format!(
                "consecutive {period}-char substring repeated {repeats} times in tool arguments"
            ),
            pre_loop_prefix: prefix,
        })
    }
}

fn detect_loop(buf: &str, in_reasoning: bool) -> Option<LoopDetection> {
    if let Some((period, repeats, prefix_end)) = detect_consecutive_substring_repeat(buf) {
        let prefix = buf[..prefix_end].trim_end().to_owned();
        return Some(LoopDetection {
            in_reasoning,
            reason: format!(
                "consecutive {period}-char substring repeated {repeats} times in {}",
                if in_reasoning { "reasoning" } else { "text" }
            ),
            pre_loop_prefix: prefix,
        });
    }

    if let Some((occurrences, prefix_end)) = detect_ngram_cycle(buf) {
        let prefix = buf[..prefix_end].trim_end().to_owned();
        return Some(LoopDetection {
            in_reasoning,
            reason: format!(
                "{MIN_NGRAM_WORDS}-word n-gram cycle repeated {occurrences} times in {}",
                if in_reasoning { "reasoning" } else { "text" }
            ),
            pre_loop_prefix: prefix,
        });
    }

    if in_reasoning && let Some(prefix_end) = detect_low_novelty_reasoning(buf) {
        let prefix = buf[..prefix_end].trim_end().to_owned();
        return Some(LoopDetection {
            in_reasoning: true,
            reason: "excessive low-novelty reasoning loop without progress".into(),
            pre_loop_prefix: prefix,
        });
    }

    None
}

/// Finds a suffix period repeated consecutively (`>= 40` chars repeated `>= 4` times, or
/// `12..40` chars containing at least one alphanumeric char repeated `>= 8` times) and returns
/// `(period, repeats, start_byte)`.
fn detect_consecutive_substring_repeat(buf: &str) -> Option<(usize, usize, usize)> {
    let min_short_total =
        MIN_SHORT_REPEAT_SUBSTRING_CHARS * MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS;
    if buf.len() < min_short_total {
        return None;
    }

    // Collect the bounded tail window as `(byte_offset, char)` pairs.
    let mut tail_chars: Vec<(usize, char)> = Vec::new();
    let start_byte = tail_start_byte(buf, SUBSTRING_WINDOW_CHARS);
    for (rel, ch) in buf[start_byte..].char_indices() {
        tail_chars.push((start_byte + rel, ch));
    }

    let n = tail_chars.len();
    if n < min_short_total {
        return None;
    }

    if let Some(hit) = scan_consecutive_period_range(
        &tail_chars,
        MIN_REPEAT_SUBSTRING_CHARS,
        n / MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        MIN_CONSECUTIVE_SUBSTRING_REPEATS,
    ) {
        return Some(hit);
    }

    let short_max = (MIN_REPEAT_SUBSTRING_CHARS - 1).min(n / MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS);
    scan_consecutive_period_range(
        &tail_chars,
        MIN_SHORT_REPEAT_SUBSTRING_CHARS,
        short_max,
        MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
    )
}

fn scan_consecutive_period_range(
    tail_chars: &[(usize, char)],
    min_period: usize,
    max_period: usize,
    min_repeats: usize,
) -> Option<(usize, usize, usize)> {
    let n = tail_chars.len();
    if min_period > max_period {
        return None;
    }

    for period in min_period..=max_period {
        // Fast reject on trailing boundary characters before checking the full run.
        let mut boundary_match = true;
        for rep in 1..min_repeats {
            if tail_chars[n - 1].1 != tail_chars[n - 1 - rep * period].1 {
                boundary_match = false;
                break;
            }
        }
        if !boundary_match {
            continue;
        }
        let check_span = period * (min_repeats - 1);
        let mut matched = true;
        for offset in 1..=check_span {
            if tail_chars[n - offset].1 != tail_chars[n - offset - period].1 {
                matched = false;
                break;
            }
        }
        if !matched {
            continue;
        }
        // Ignore pure punctuation/whitespace dividers (e.g. `========` or blank lines).
        if !tail_chars[n - period..n]
            .iter()
            .any(|(_, ch)| ch.is_alphanumeric())
        {
            continue;
        }

        // Walk backward to the exact start of the periodic run within the window.
        let min_run_len = period * min_repeats;
        let mut run_start_idx = n - min_run_len;
        while run_start_idx > 0
            && tail_chars[run_start_idx - 1].1 == tail_chars[run_start_idx - 1 + period].1
        {
            run_start_idx -= 1;
        }
        // If prefix and cycle share trailing punctuation/newlines (for example `.\n`), keep
        // the boundary at the start of the cycle rather than clipping the preceding sentence.
        while n - run_start_idx > min_run_len
            && matches!(
                tail_chars[run_start_idx].1,
                '.' | '!' | '?' | ',' | ';' | ':' | '\n' | '\r' | ' ' | '\t'
            )
        {
            run_start_idx += 1;
        }
        let run_len = n - run_start_idx;
        let repeats = run_len / period;
        let prefix_end_byte = tail_chars[run_start_idx].0;
        return Some((period, repeats, prefix_end_byte));
    }

    None
}

struct WordSpan {
    byte_start: usize,
    norm: String,
}

fn tokenize_tail_words(buf: &str, max_words: usize) -> Vec<WordSpan> {
    let mut words = Vec::new();
    let bytes = buf.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && buf[i..].chars().next().is_some_and(char::is_whitespace) {
            i += buf[i..].chars().next().unwrap().len_utf8();
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && buf[i..].chars().next().is_some_and(|c| !c.is_whitespace()) {
            i += buf[i..].chars().next().unwrap().len_utf8();
        }
        let token = &buf[start..i];
        let trimmed = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        let norm = if trimmed.is_empty() {
            token.to_ascii_lowercase()
        } else {
            trimmed.to_ascii_lowercase()
        };
        words.push(WordSpan {
            byte_start: start,
            norm,
        });
    }
    if words.len() > max_words {
        words.drain(..words.len() - max_words);
    }
    words
}

/// Detects any `MIN_NGRAM_WORDS`-word sequence occurring at least `MIN_NGRAM_REPEATS`
/// non-overlapping times in the recent word window.
fn detect_ngram_cycle(buf: &str) -> Option<(usize, usize)> {
    let words = tokenize_tail_words(buf, NGRAM_WINDOW_WORDS);
    if words.len() < MIN_NGRAM_WORDS * MIN_NGRAM_REPEATS {
        return None;
    }

    let mut positions: HashMap<Vec<&str>, Vec<usize>> = HashMap::new();
    for start in 0..=words.len() - MIN_NGRAM_WORDS {
        let key: Vec<&str> = words[start..start + MIN_NGRAM_WORDS]
            .iter()
            .map(|w| w.norm.as_str())
            .collect();
        let entry = positions.entry(key).or_default();
        if entry
            .last()
            .is_none_or(|&prev| start >= prev + MIN_NGRAM_WORDS)
        {
            entry.push(start);
            if entry.len() >= MIN_NGRAM_REPEATS {
                let first_word_idx = entry[0];
                return Some((entry.len(), words[first_word_idx].byte_start));
            }
        }
    }

    None
}

/// Flags excessively long reasoning whose recent word window exhibits very low lexical novelty.
fn detect_low_novelty_reasoning(buf: &str) -> Option<usize> {
    if buf.len() < LOW_NOVELTY_MIN_CHARS {
        return None;
    }
    let words = tokenize_tail_words(buf, LOW_NOVELTY_WINDOW_WORDS);
    if words.len() < LOW_NOVELTY_WINDOW_WORDS {
        return None;
    }
    let unique: HashSet<&str> = words.iter().map(|w| w.norm.as_str()).collect();
    let ratio = unique.len() as f64 / words.len() as f64;
    if ratio < LOW_NOVELTY_MAX_RATIO {
        Some(words[0].byte_start)
    } else {
        None
    }
}

fn tail_start_byte(s: &str, max_chars: usize) -> usize {
    let mut count = 0usize;
    for (idx, _) in s.char_indices().rev() {
        count += 1;
        if count >= max_chars {
            return idx;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_consecutive_substring_repetition_and_extracts_clean_prefix() {
        let mut guard = LoopGuard::new();
        let prefix = "First I inspected src/lib.rs and confirmed parse_config ignores timeout_seconds.\n";
        let repeated = "Let me double-check the exact struct definition again before editing.\n";
        assert!(repeated.chars().count() >= MIN_REPEAT_SUBSTRING_CHARS);

        assert!(guard.push_reasoning(prefix).is_none());
        assert!(guard.push_reasoning(repeated).is_none());
        assert!(guard.push_reasoning(repeated).is_none());
        assert!(guard.push_reasoning(repeated).is_none());

        let detected = guard
            .push_reasoning(repeated)
            .expect("4th consecutive repetition must trigger loop guard");
        assert!(detected.in_reasoning);
        assert!(detected.reason.contains("substring"));
        assert_eq!(detected.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn detects_consecutive_repetition_even_when_chunk_overshoots_boundary() {
        let mut guard = LoopGuard::new();
        let prefix = "Checked Cargo.toml and verified edition 2024 settings.\n";
        let repeated = "Re-evaluating whether to call search or read next for this module. ";
        let full = format!("{prefix}{repeated}{repeated}{repeated}{repeated}Re-evalu");
        let detected = guard
            .push_text(&full)
            .expect("overshot partial 5th copy must still trigger detection");
        assert!(!detected.in_reasoning);
        assert_eq!(detected.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn detects_sixteen_word_ngram_cycle_with_interleaved_text() {
        let mut guard = LoopGuard::new();
        let prefix = "Found the root cause in session_store.rs line 88 where index locks leak.\n";
        let cycle = "We should carefully verify every single boundary condition and check every invariant before applying the final patch";
        assert!(cycle.split_whitespace().count() >= MIN_NGRAM_WORDS);

        assert!(guard.push_reasoning(prefix).is_none());
        for label in ["alpha", "beta", "gamma", "delta"] {
            assert!(
                guard
                    .push_reasoning(&format!("{cycle} for case {label}. "))
                    .is_none()
            );
        }

        let detected = guard
            .push_reasoning(&format!("{cycle} for case epsilon. "))
            .expect("5th non-overlapping 16-word n-gram occurrence must trigger");
        assert!(detected.in_reasoning);
        assert!(detected.reason.contains("n-gram"));
        assert_eq!(detected.pre_loop_prefix, prefix.trim_end());
    }

    #[test]
    fn parallel_test_case_planning_does_not_false_positive_ngram_guard() {
        let mut guard = LoopGuard::new();
        let template = "create a temp SessionStore and call prune_old_sessions with exclude_session_id and assert remaining";
        for case in ["keep_two", "keep_zero", "keep_older"] {
            assert!(
                guard
                    .push_reasoning(&format!("Test {case}: {template} matches expected ids.\n"))
                    .is_none(),
                "legitimate 3-case Rust test planning must not false-positive LoopGuard"
            );
        }
    }

    #[test]
    fn clean_non_repeating_engineering_text_and_code_pass_without_false_positives() {
        let mut guard = LoopGuard::new();
        let chunks = [
            "Inspecting `src/grammar.rs` to verify path-trie collapsing and schema invariance.\n",
            "The radix trie merges common path prefixes while keeping regex escapes intact.\n",
            "Next I will check `src/tools.rs` for atomic file writes and PTY spill handling.\n",
            "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\n",
            "All 14 unit tests in `tools::tests` cover line-patch validation and ANSI stripping.\n",
            "Finally I will summarize the verified findings and exit cleanly.\n",
        ];
        for chunk in chunks {
            assert!(
                guard.push_reasoning(chunk).is_none(),
                "unexpected loop detection on clean reasoning chunk"
            );
            assert!(
                guard.push_text(chunk).is_none(),
                "unexpected loop detection on clean text chunk"
            );
        }
    }

    #[test]
    fn detects_low_novelty_excessive_reasoning_loop() {
        let mut guard = LoopGuard::new();
        let mut text = String::from(
            "Initial observation: the build script compiles continuations.proto cleanly.\n",
        );
        // Generate > 12 KiB of varied but ultra-low-novelty filler that avoids exact 40-char periods.
        let words = ["wait", "hmm", "check", "again", "maybe", "line", "next", "recheck"];
        for i in 0..2600 {
            text.push_str(words[(i + (i / 7)) % words.len()]);
            text.push(' ');
            if i % 19 == 0 {
                text.push('\n');
            }
        }
        let detected = guard
            .push_reasoning(&text)
            .expect("low-novelty excessive reasoning must trigger");
        assert!(detected.in_reasoning);
    }

    #[test]
    fn detects_short_phrase_and_tool_arg_loops_while_ignoring_punctuation_dividers() {
        let mut guard = LoopGuard::new();
        // Pure divider lines must not false-positive.
        let divider = "=".repeat(240);
        assert!(guard.push_text(&divider).is_none());
        assert!(guard.push_tool_args(0, &divider).is_none());

        // Short 20-char phrase repeated 8 times triggers quickly in text.
        let mut short_guard = LoopGuard::new();
        let phrase = "Wait, let me check. ";
        let mut hit = None;
        for _ in 0..8 {
            if let Some(det) = short_guard.push_text(phrase) {
                hit = Some(det);
                break;
            }
        }
        assert!(hit.is_some(), "short 20-char phrase x8 must trigger");

        // Degenerate tool-argument repetition (e.g. stuck finish.summary) triggers immediately.
        let mut args_guard = LoopGuard::new();
        let repeat_seg = "checked src/lib.rs line 42 and confirmed it matches; ";
        assert!(args_guard.push_tool_args(0, r#"{"summary":""#).is_none());
        let mut arg_hit = None;
        for _ in 0..5 {
            if let Some(det) = args_guard.push_tool_args(0, repeat_seg) {
                arg_hit = Some(det);
                break;
            }
        }
        let det = arg_hit.expect("repeating tool argument stream must trigger");
        assert!(det.reason.contains("tool arguments"));
    }
}
