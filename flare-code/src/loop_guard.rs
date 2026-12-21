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
/// Minimum distinct lowercased alphanumeric characters required in a repeated period before
/// standard prose/short-phrase substring thresholds apply. Prevents pixel-art fills (`..KGGGG..`)
/// and zero-padding from tripping prose repetition rules.
const MIN_PERIOD_DISTINCT_ALNUM: usize = 4;
/// Minimum consecutive repeats required for `write`/`edit` file-content tool arguments when the
/// repeated period is at least [`MIN_REPEAT_SUBSTRING_CHARS`] characters.
const FILE_MIN_CONSECUTIVE_SUBSTRING_REPEATS: usize = 16;
/// Minimum consecutive repeats required for `write`/`edit` file-content tool arguments when the
/// repeated period is in `12..40` characters.
const FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS: usize = 48;
/// Minimum total repeated run length (in characters) before a `write`/`edit` file-content payload
/// is classified as a runaway loop rather than dense literal data (sprite grids, tables, fixtures).
const FILE_MIN_REPEAT_RUN_CHARS: usize = 2048;
/// Runaway character-run safety floor for low-diversity alphanumeric fills (`< 4` distinct chars)
/// in prose/reasoning/non-file tool arguments.
const LOW_DIVERSITY_RUNAWAY_CHARS: usize = 2048;
/// Runaway character-run safety floor for low-diversity alphanumeric fills in `write`/`edit`
/// file-content tool arguments.
const FILE_LOW_DIVERSITY_RUNAWAY_CHARS: usize = 3072;
/// Maximum recent characters scanned for consecutive substring repetition in prose/reasoning.
const SUBSTRING_WINDOW_CHARS: usize = 4096;
/// Maximum recent characters scanned for consecutive substring repetition in `write`/`edit` args.
const FILE_SUBSTRING_WINDOW_CHARS: usize = 8192;
/// Maximum recent words scanned for n-gram cycles per update.
const NGRAM_WINDOW_WORDS: usize = 400;
/// Maximum unique-to-total word ratio across the span of a candidate n-gram cycle. Productive
/// code-shaped reasoning (e.g. enumerating distinct `impl` blocks or test cases that share a
/// boilerplate signature) maintains high lexical novelty, whereas true periodic cycles do not.
const NGRAM_SPAN_MAX_NOVELTY_RATIO: f64 = 0.28;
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
    /// runaway consecutive substring repetition without applying word n-gram checks to structured
    /// JSON payloads. File-content tools (`write`, `edit`) use higher, data-safe thresholds so
    /// dense literal grids, lookup tables, and test fixtures do not false-positive.
    pub fn push_tool_args(
        &mut self,
        call_index: u32,
        tool_name: &str,
        delta: &str,
    ) -> Option<LoopDetection> {
        if delta.is_empty() {
            return None;
        }
        let buf = self.tool_args_bufs.entry(call_index).or_default();
        buf.push_str(delta);
        let is_file_content = matches!(tool_name, "write" | "edit");
        let (period, repeats, prefix_end) = if is_file_content {
            detect_file_content_repeat(buf)?
        } else {
            detect_consecutive_substring_repeat(buf)?
        };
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

/// Finds a suffix period repeated consecutively in prose/reasoning or non-file tool arguments
/// (`>= 40` chars repeated `>= 4` times or `12..40` chars repeated `>= 8` times when the period
/// has at least [`MIN_PERIOD_DISTINCT_ALNUM`] distinct alphanumeric characters, plus a
/// [`LOW_DIVERSITY_RUNAWAY_CHARS`] safety cap for low-diversity alphanumeric fills).
fn detect_consecutive_substring_repeat(buf: &str) -> Option<(usize, usize, usize)> {
    let min_short_total =
        MIN_SHORT_REPEAT_SUBSTRING_CHARS * MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS;
    if buf.len() < min_short_total {
        return None;
    }

    let tail_chars = collect_tail_chars(buf, SUBSTRING_WINDOW_CHARS);
    let n = tail_chars.len();
    if n < min_short_total {
        return None;
    }

    if let Some(hit) = scan_consecutive_period_range(
        &tail_chars,
        MIN_REPEAT_SUBSTRING_CHARS,
        n / MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        0,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    let short_max =
        (MIN_REPEAT_SUBSTRING_CHARS - 1).min(n / MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS);
    if let Some(hit) = scan_consecutive_period_range(
        &tail_chars,
        MIN_SHORT_REPEAT_SUBSTRING_CHARS,
        short_max,
        MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
        0,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    detect_low_diversity_runaway(&tail_chars, LOW_DIVERSITY_RUNAWAY_CHARS)
}

/// Finds runaway repetition in `write`/`edit` file-content payloads without false-positiving on
/// dense literal data such as pixel-art grids, tilemaps, lookup tables, or test fixtures.
fn detect_file_content_repeat(buf: &str) -> Option<(usize, usize, usize)> {
    let min_total = FILE_MIN_REPEAT_RUN_CHARS.min(
        MIN_SHORT_REPEAT_SUBSTRING_CHARS * FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
    );
    if buf.len() < min_total {
        return None;
    }

    let tail_chars = collect_tail_chars(buf, FILE_SUBSTRING_WINDOW_CHARS);
    let n = tail_chars.len();
    if n < min_total {
        return None;
    }

    if let Some(hit) = scan_consecutive_period_range(
        &tail_chars,
        MIN_REPEAT_SUBSTRING_CHARS,
        n / FILE_MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        FILE_MIN_CONSECUTIVE_SUBSTRING_REPEATS,
        FILE_MIN_REPEAT_RUN_CHARS,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    let short_max =
        (MIN_REPEAT_SUBSTRING_CHARS - 1).min(n / FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS);
    if let Some(hit) = scan_consecutive_period_range(
        &tail_chars,
        MIN_SHORT_REPEAT_SUBSTRING_CHARS,
        short_max,
        FILE_MIN_SHORT_CONSECUTIVE_SUBSTRING_REPEATS,
        FILE_MIN_REPEAT_RUN_CHARS,
        MIN_PERIOD_DISTINCT_ALNUM,
    ) {
        return Some(hit);
    }

    detect_low_diversity_runaway(&tail_chars, FILE_LOW_DIVERSITY_RUNAWAY_CHARS)
}

fn collect_tail_chars(buf: &str, window_chars: usize) -> Vec<(usize, char)> {
    let start_byte = tail_start_byte(buf, window_chars);
    let mut tail_chars = Vec::with_capacity(window_chars.min(buf.len() - start_byte));
    for (rel, ch) in buf[start_byte..].char_indices() {
        tail_chars.push((start_byte + rel, ch));
    }
    tail_chars
}

/// Catches extreme runaway repetition even when the repeating unit has `< 4` distinct alphanumeric
/// characters (for example, a stuck model emitting thousands of `'a'`s or identical monochrome
/// rows), while still ignoring pure punctuation/whitespace dividers.
fn detect_low_diversity_runaway(
    tail_chars: &[(usize, char)],
    min_run_chars: usize,
) -> Option<(usize, usize, usize)> {
    let n = tail_chars.len();
    if n < min_run_chars {
        return None;
    }
    // Check small periods (`1..=128`) whose consecutive run spans at least `min_run_chars`.
    let max_period = 128usize.min(n / 8);
    for period in 1..=max_period {
        let min_repeats = min_run_chars.div_ceil(period).max(8);
        if period * min_repeats > n {
            continue;
        }
        if let Some(hit) =
            scan_consecutive_period_range(tail_chars, period, period, min_repeats, min_run_chars, 1)
        {
            return Some(hit);
        }
    }
    None
}

fn has_min_distinct_alnum(slice: &[(usize, char)], min_distinct: usize) -> bool {
    if min_distinct == 0 {
        return true;
    }
    let mut seen = ['\0'; MIN_PERIOD_DISTINCT_ALNUM];
    let target = min_distinct.min(MIN_PERIOD_DISTINCT_ALNUM);
    let mut count = 0usize;
    for &(_, ch) in slice {
        if !ch.is_alphanumeric() {
            continue;
        }
        let lower = ch.to_ascii_lowercase();
        if !seen[..count].contains(&lower) {
            seen[count] = lower;
            count += 1;
            if count >= target {
                return true;
            }
        }
    }
    false
}

fn scan_consecutive_period_range(
    tail_chars: &[(usize, char)],
    min_period: usize,
    max_period: usize,
    min_repeats: usize,
    min_run_chars: usize,
    min_distinct_alnum: usize,
) -> Option<(usize, usize, usize)> {
    let n = tail_chars.len();
    if min_period > max_period {
        return None;
    }

    for period in min_period..=max_period {
        let req_repeats = if min_run_chars > 0 {
            min_repeats.max(min_run_chars.div_ceil(period))
        } else {
            min_repeats
        };
        if period * req_repeats > n {
            continue;
        }
        // Fast reject on trailing boundary characters before checking the full run.
        let mut boundary_match = true;
        for rep in 1..req_repeats {
            if tail_chars[n - 1].1 != tail_chars[n - 1 - rep * period].1 {
                boundary_match = false;
                break;
            }
        }
        if !boundary_match {
            continue;
        }
        let check_span = period * (req_repeats - 1);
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
        // Ignore pure punctuation/whitespace dividers and low-diversity fills below the diversity
        // threshold (e.g. `========`, `....GGGGGGGG....`, or `0, 0, 0, 0,`).
        if !has_min_distinct_alnum(&tail_chars[n - period..n], min_distinct_alnum) {
            continue;
        }

        // Walk backward to the exact start of the periodic run within the window.
        let min_run_len = period * req_repeats;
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
/// non-overlapping times in the recent word window whose spanned region exhibits low lexical
/// novelty (`unique / total < NGRAM_SPAN_MAX_NOVELTY_RATIO`), separating true reasoning/text
/// cycles from productive code-shaped boilerplate across distinct structs or test cases.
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
                let tail_start = entry.len() - MIN_NGRAM_REPEATS;
                let first_word_idx = entry[tail_start];
                let span = &words[first_word_idx..start + MIN_NGRAM_WORDS];
                let unique: HashSet<&str> = span.iter().map(|w| w.norm.as_str()).collect();
                let novelty = unique.len() as f64 / span.len() as f64;
                if novelty < NGRAM_SPAN_MAX_NOVELTY_RATIO {
                    return Some((MIN_NGRAM_REPEATS, words[first_word_idx].byte_start));
                }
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
        assert!(guard.push_tool_args(0, "finish", &divider).is_none());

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
        assert!(args_guard.push_tool_args(0, "finish", r#"{"summary":""#).is_none());
        let mut arg_hit = None;
        for _ in 0..5 {
            if let Some(det) = args_guard.push_tool_args(0, "finish", repeat_seg) {
                arg_hit = Some(det);
                break;
            }
        }
        let det = arg_hit.expect("repeating tool argument stream must trigger");
        assert!(det.reason.contains("tool arguments"));
    }

    #[test]
    fn dense_pixel_art_grids_in_write_args_do_not_false_positive_while_runaway_writes_still_trip() {
        let mut guard = LoopGuard::new();
        assert!(guard.push_tool_args(0, "write", r#"{"path":"src/art_decor.js","content":""#).is_none());
        // 80-px monochrome hill rows (8 identical rows + 78 consecutive 'G' pixels per row).
        let mono_row = "      'KGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGK',\\n";
        for _ in 0..8 {
            assert!(
                guard.push_tool_args(0, "write", mono_row).is_none(),
                "legitimate 80-px sprite hill rows must not trip LoopGuard"
            );
        }
        // Multicolor 48-px sprite rows with 6 distinct palette letters repeated 12 times.
        let color_row = "      '..KKRRRRTTTTOOOOGGGGBBBBWWWWKKKKRRRRTTTTOOOO..',\\n";
        for _ in 0..12 {
            assert!(
                guard.push_tool_args(0, "write", color_row).is_none(),
                "legitimate 12-row multicolor sprite block must not trip LoopGuard"
            );
        }

        // Genuine runaway loop in `write.content` (>= 2048 chars and >= 16 consecutive repeats).
        let mut runaway = LoopGuard::new();
        let stuck_line = "    render_tile(ctx, x, y, palette.ground_dark, camera.scroll_x);\\n";
        let mut hit = None;
        for _ in 0..40 {
            if let Some(det) = runaway.push_tool_args(0, "write", stuck_line) {
                hit = Some(det);
                break;
            }
        }
        assert!(
            hit.is_some(),
            "runaway 2+ KiB identical line loop in write.content must still trigger"
        );
    }

    #[test]
    fn code_shaped_reasoning_with_repeated_boilerplate_signatures_does_not_false_positive() {
        let mut guard = LoopGuard::new();
        let shared = "handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &cmd_tx, &mut btw, &mut active_cancel, &mut should_quit);";
        let blocks = [
            "First test verifies the theme picker highlights Tokyo Night and previews palette colors accurately before pressing Escape to restore Flare Dark.\n",
            "Second test checks the auto-approve toggle writes auto_approve_all into config.toml and sends WorkerCommand::ApplyConfig over cmd_tx immediately.\n",
            "Third test exercises worker pane height presets cycling from Standard seven rows to Tall ten rows and verifying active_lane_body_rows updates.\n",
            "Fourth test steps compaction threshold downward from eighty-five percent to eighty percent while preserving every committed transcript line intact.\n",
            "Fifth test disables repository AGENTS.md guidance loading and confirms subsequent clear commands start with an empty workspace guidance block.\n",
        ];
        for block in blocks {
            assert!(
                guard
                    .push_reasoning(&format!("{block}\n{shared}\n"))
                    .is_none(),
                "high-novelty code-shaped reasoning sharing a 16-word call boilerplate must not false-positive"
            );
        }
    }
}
