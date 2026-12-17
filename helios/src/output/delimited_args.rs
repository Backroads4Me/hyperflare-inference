/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Streaming parser for token-delimited tool calls whose arguments are balanced JSON objects.
//!
//! Call structure is `<open><name>[<call_id_marker><id>]<args_marker>{...}` with no closing
//! delimiter; each call ends at the balanced closing `}` of its JSON object and streams argument
//! deltas incrementally. Optional reasoning delimiters (`<reasoning_open>` / `<reasoning_close>`)
//! and all tool markers take effect only when generated as registered control tokens, so literal
//! occurrences in ordinary text remain visible text.

use super::{
    Event, Input, Termination,
    tagged::{OutputConfig, OutputStart},
};
use crate::{
    Result,
    model::contract::{ReasoningParser, ToolParser},
};
use std::collections::VecDeque;

const MAX_TOOL_BUFFER_BYTES: usize = 1024 * 1024;

// Internal control tags written into the escaped buffer (`\0\0` represents a literal NUL byte).
const TAG_CALL_OPEN: u8 = 1;
const TAG_ARGS: u8 = 2;
const TAG_CALL_ID: u8 = 3;
const TAG_THINK_OPEN: u8 = 4;
const TAG_THINK_CLOSE: u8 = 5;

const SEQ_CALL_OPEN: &str = "\0\x01";
const SEQ_THINK_OPEN: &str = "\0\x04";

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Content,
    Reasoning,
    ToolName,
    ToolCallId {
        name: String,
    },
    ToolArgs {
        index: usize,
        started: bool,
        depth: usize,
        in_string: bool,
        escaped: bool,
        total_bytes: usize,
    },
    BetweenCalls,
}

fn escape(text: &str) -> String {
    text.replace('\0', "\0\0")
}

fn unescape(text: &str) -> String {
    text.replace("\0\0", "\0")
}

fn partial(text: &str, marker: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&n| text.ends_with(&marker[..n]))
        .unwrap_or(0)
}

/// Determines whether a prompt ends inside an unclosed reasoning control-token span after the
/// last declared turn boundary token sequence.
pub(crate) fn prompt_start(
    prompt: &[u32],
    control_tokens: &[(u32, String)],
    turn_boundaries: &[Vec<u32>],
    think_open: &str,
    think_close: &str,
) -> OutputStart {
    let Some(open_id) = control_tokens
        .iter()
        .find(|(_, marker)| marker == think_open)
        .map(|(id, _)| *id)
    else {
        return OutputStart::Content;
    };
    let close_id = control_tokens
        .iter()
        .find(|(_, marker)| marker == think_close)
        .map(|(id, _)| *id);
    let after_boundary = turn_boundaries
        .iter()
        .filter(|seq| !seq.is_empty())
        .filter_map(|seq| {
            prompt
                .windows(seq.len())
                .rposition(|window| window == seq.as_slice())
                .map(|pos| pos + seq.len())
        })
        .max()
        .unwrap_or(0);
    let tail = &prompt[after_boundary..];
    let last_open = tail.iter().rposition(|&id| id == open_id);
    let last_close = close_id.and_then(|cid| tail.iter().rposition(|&id| id == cid));
    if last_open.is_some_and(|open| last_close.is_none_or(|close| open > close)) {
        OutputStart::Reasoning
    } else {
        OutputStart::Content
    }
}

pub struct DelimitedArgsOutput {
    state: State,
    /// Escaped generated text where `\0\0` is literal NUL and `\0\x01..\0\x05` are control tags.
    buffer: String,
    parse_tools: bool,
    call_open: String,
    args_marker: String,
    call_id_marker: Option<String>,
    think_open: Option<String>,
    think_close: Option<String>,
    calls: usize,
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    control_tokens: Vec<(u32, String)>,
    pending_controls: VecDeque<(String, u8)>,
    pending_text: String,
}

impl DelimitedArgsOutput {
    pub fn new(
        config: OutputConfig,
        tool: &ToolParser,
        reasoning: Option<&ReasoningParser>,
        control_tokens: Vec<(u32, String)>,
    ) -> Self {
        let has_control = |marker: &str| control_tokens.iter().any(|(_, m)| m == marker);
        let (think_open, think_close) = match reasoning {
            Some(r) if has_control(&r.open) && has_control(&r.close) => {
                (Some(r.open.clone()), Some(r.close.clone()))
            }
            _ => (None, None),
        };
        let call_id_marker = (!tool.call_id_marker.is_empty()).then(|| tool.call_id_marker.clone());
        let state = match config.start {
            OutputStart::Reasoning => State::Reasoning,
            _ => State::Content,
        };
        Self {
            state,
            buffer: String::new(),
            parse_tools: !config.tools.is_empty(),
            call_open: tool.open.clone(),
            args_marker: tool.args_marker.clone(),
            call_id_marker,
            think_open,
            think_close,
            calls: 0,
            received: 0,
            spans: Vec::new(),
            control_tokens,
            pending_controls: VecDeque::new(),
            pending_text: String::new(),
        }
    }

    pub fn reasoning_open(&self) -> bool {
        self.state == State::Reasoning
    }

    pub fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }

    /// Raw received byte length represented by `self.buffer`.
    fn raw_buffer_len(&self) -> usize {
        let bytes = self.buffer.as_bytes();
        let mut i = 0usize;
        let mut raw = 0usize;
        while i < bytes.len() {
            if bytes[i] == 0 {
                let kind = bytes.get(i + 1).copied().unwrap_or(0);
                raw += match kind {
                    0 => 1,
                    TAG_CALL_OPEN => self.call_open.len(),
                    TAG_ARGS => self.args_marker.len(),
                    TAG_CALL_ID => self.call_id_marker.as_deref().map_or(0, str::len),
                    TAG_THINK_OPEN => self.think_open.as_deref().map_or(0, str::len),
                    TAG_THINK_CLOSE => self.think_close.as_deref().map_or(0, str::len),
                    _ => 0,
                };
                i += 2;
            } else {
                raw += 1;
                i += 1;
            }
        }
        raw
    }

    pub fn consumed_bytes(&self) -> usize {
        self.received
            .saturating_sub(self.raw_buffer_len() + self.pending_text.len())
    }

    fn tag_for_marker(&self, marker: &str) -> Option<u8> {
        if marker == self.call_open {
            Some(TAG_CALL_OPEN)
        } else if marker == self.args_marker {
            Some(TAG_ARGS)
        } else if self.call_id_marker.as_deref() == Some(marker) {
            Some(TAG_CALL_ID)
        } else if self.think_open.as_deref() == Some(marker) {
            Some(TAG_THINK_OPEN)
        } else if self.think_close.as_deref() == Some(marker) {
            Some(TAG_THINK_CLOSE)
        } else {
            None
        }
    }

    fn marker_text(&self, tag: u8) -> &str {
        match tag {
            TAG_CALL_OPEN => &self.call_open,
            TAG_ARGS => &self.args_marker,
            TAG_CALL_ID => self.call_id_marker.as_deref().unwrap_or(""),
            TAG_THINK_OPEN => self.think_open.as_deref().unwrap_or(""),
            TAG_THINK_CLOSE => self.think_close.as_deref().unwrap_or(""),
            _ => "",
        }
    }

    /// Converts an escaped slice (which may contain unmatched control tags) back to literal text.
    fn decode_text(&self, slice: &str) -> String {
        let bytes = slice.as_bytes();
        let mut out = String::with_capacity(slice.len());
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == 0 {
                out.push_str(&slice[start..i]);
                let kind = bytes.get(i + 1).copied().unwrap_or(0);
                if kind == 0 {
                    out.push('\0');
                } else {
                    out.push_str(self.marker_text(kind));
                }
                i += 2;
                start = i;
            } else {
                i += 1;
            }
        }
        out.push_str(&slice[start..]);
        out
    }

    pub fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(id) => {
                if let Some((_, marker)) =
                    self.control_tokens.iter().find(|(token, _)| *token == id)
                    && let Some(tag) = self.tag_for_marker(marker)
                {
                    self.pending_controls.push_back((marker.clone(), tag));
                }
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        self.received += text.len();
        self.pending_text.push_str(text);
        while let Some((marker, tag)) = self.pending_controls.front().cloned() {
            if let Some(at) = self.pending_text.find(marker.as_str()) {
                self.buffer.push_str(&escape(&self.pending_text[..at]));
                self.buffer.push('\0');
                self.buffer.push(tag as char);
                self.pending_text.drain(..at + marker.len());
                self.pending_controls.pop_front();
            } else {
                let keep = partial(&self.pending_text, &marker);
                let flush = self.pending_text.len() - keep;
                self.buffer.push_str(&escape(&self.pending_text[..flush]));
                self.pending_text.drain(..flush);
                break;
            }
        }
        if self.pending_controls.is_empty() {
            self.buffer
                .push_str(&escape(&std::mem::take(&mut self.pending_text)));
        }
        self.drain()
    }

    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.buffer.clear();
            self.pending_text.clear();
            self.pending_controls.clear();
            return Ok(vec![]);
        }
        self.pending_controls.clear();
        if !self.pending_text.is_empty() {
            let tail = std::mem::take(&mut self.pending_text);
            self.buffer.push_str(&escape(&tail));
        }
        let events = self.drain()?;
        match self.state {
            State::Content | State::Reasoning => Ok(events),
            State::BetweenCalls => {
                self.buffer.clear();
                Ok(events)
            }
            State::ToolName | State::ToolCallId { .. } | State::ToolArgs { .. } => {
                self.buffer.clear();
                if cause == Termination::Eos {
                    Err("incomplete tool call at end of generation".into())
                } else {
                    Ok(events)
                }
            }
        }
    }

    fn emit_content(&mut self, end: usize, events: &mut Vec<Event>) {
        if end == 0 {
            return;
        }
        let start = self.consumed_bytes();
        let text = self.decode_text(&self.buffer[..end]);
        self.buffer.drain(..end);
        if !text.is_empty() {
            self.spans.push(Some(start..start + text.len()));
            events.push(Event::Content(text));
        }
    }

    fn emit_reasoning(&mut self, end: usize, events: &mut Vec<Event>) {
        if end == 0 {
            return;
        }
        let text = self.decode_text(&self.buffer[..end]);
        self.buffer.drain(..end);
        if !text.is_empty() {
            events.push(Event::Reasoning(text));
        }
    }

    /// Finds the earliest control tag in `self.buffer` whose tag byte is in `wanted`,
    /// skipping `\0\0` escaped literal NULs.
    fn first_tag(&self, wanted: &[u8]) -> Option<(usize, u8)> {
        let bytes = self.buffer.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == 0 {
                let kind = bytes.get(i + 1).copied().unwrap_or(0);
                if kind != 0 && wanted.contains(&kind) {
                    return Some((i, kind));
                }
                i += 2;
            } else {
                i += 1;
            }
        }
        None
    }

    fn drain(&mut self) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        loop {
            match self.state.clone() {
                State::Content => {
                    let mut wanted = [0u8; 2];
                    let mut count = 0;
                    if self.think_open.is_some() {
                        wanted[count] = TAG_THINK_OPEN;
                        count += 1;
                    }
                    if self.parse_tools {
                        wanted[count] = TAG_CALL_OPEN;
                        count += 1;
                    }
                    if let Some((at, tag)) = self.first_tag(&wanted[..count]) {
                        self.emit_content(at, &mut events);
                        self.buffer.drain(..2);
                        self.state = if tag == TAG_CALL_OPEN {
                            State::ToolName
                        } else {
                            State::Reasoning
                        };
                        continue;
                    }
                    let len = self.buffer.len();
                    self.emit_content(len, &mut events);
                    break;
                }
                State::Reasoning => {
                    let mut wanted = [0u8; 2];
                    let mut count = 0;
                    if self.think_close.is_some() {
                        wanted[count] = TAG_THINK_CLOSE;
                        count += 1;
                    }
                    if self.parse_tools {
                        wanted[count] = TAG_CALL_OPEN;
                        count += 1;
                    }
                    if let Some((at, tag)) = self.first_tag(&wanted[..count]) {
                        self.emit_reasoning(at, &mut events);
                        self.buffer.drain(..2);
                        self.state = if tag == TAG_CALL_OPEN {
                            State::ToolName
                        } else {
                            State::Content
                        };
                        continue;
                    }
                    let len = self.buffer.len();
                    self.emit_reasoning(len, &mut events);
                    break;
                }
                State::ToolName => {
                    let mut wanted = [TAG_ARGS, TAG_CALL_OPEN, 0];
                    let count = if self.call_id_marker.is_some() {
                        wanted[2] = TAG_CALL_ID;
                        3
                    } else {
                        2
                    };
                    if let Some((at, tag)) = self.first_tag(&wanted[..count]) {
                        if tag == TAG_CALL_OPEN {
                            return Err("incomplete tool call before next call opener".into());
                        }
                        let name = self.decode_text(&self.buffer[..at]).trim().to_owned();
                        if name.is_empty() {
                            return Err("tool call missing function name".into());
                        }
                        self.buffer.drain(..at + 2);
                        if tag == TAG_CALL_ID {
                            self.state = State::ToolCallId { name };
                        } else {
                            let index = self.calls;
                            events.push(Event::ToolBegin {
                                index,
                                name,
                                id: None,
                            });
                            self.state = State::ToolArgs {
                                index,
                                started: false,
                                depth: 0,
                                in_string: false,
                                escaped: false,
                                total_bytes: 0,
                            };
                        }
                        continue;
                    }
                    if self.buffer.len() > MAX_TOOL_BUFFER_BYTES {
                        return Err("tool call name exceeds 1 MiB limit".into());
                    }
                    break;
                }
                State::ToolCallId { name } => {
                    if let Some((at, tag)) = self.first_tag(&[TAG_ARGS, TAG_CALL_ID, TAG_CALL_OPEN])
                    {
                        if tag != TAG_ARGS {
                            return Err("incomplete tool call ID".into());
                        }
                        let raw_id = self.decode_text(&self.buffer[..at]).trim().to_owned();
                        self.buffer.drain(..at + 2);
                        let index = self.calls;
                        events.push(Event::ToolBegin {
                            index,
                            name,
                            id: (!raw_id.is_empty()).then_some(raw_id),
                        });
                        self.state = State::ToolArgs {
                            index,
                            started: false,
                            depth: 0,
                            in_string: false,
                            escaped: false,
                            total_bytes: 0,
                        };
                        continue;
                    }
                    if self.buffer.len() > MAX_TOOL_BUFFER_BYTES {
                        return Err("tool call ID exceeds 1 MiB limit".into());
                    }
                    break;
                }
                State::ToolArgs {
                    index,
                    mut started,
                    mut depth,
                    mut in_string,
                    mut escaped,
                    mut total_bytes,
                } => {
                    if !started {
                        let ws = self
                            .buffer
                            .as_bytes()
                            .iter()
                            .take_while(|b| b.is_ascii_whitespace())
                            .count();
                        if ws > 0 {
                            self.buffer.drain(..ws);
                        }
                        if self.buffer.is_empty() {
                            break;
                        }
                        if self.buffer.as_bytes()[0] != b'{' {
                            return Err("tool call arguments must start with a JSON object".into());
                        }
                        started = true;
                        depth = 0;
                        in_string = false;
                        escaped = false;
                    }

                    let bytes = self.buffer.as_bytes();
                    let mut pos = 0usize;
                    let mut completed = None;
                    while pos < bytes.len() {
                        match bytes[pos] {
                            0 => {
                                let kind = bytes.get(pos + 1).copied().unwrap_or(0);
                                if kind != 0 {
                                    return Err(
                                        "unexpected control token inside tool arguments".into(),
                                    );
                                }
                                pos += 2;
                                if in_string {
                                    escaped = false;
                                }
                            }
                            b if in_string => {
                                if escaped {
                                    escaped = false;
                                } else if b == b'\\' {
                                    escaped = true;
                                } else if b == b'"' {
                                    in_string = false;
                                }
                                pos += 1;
                            }
                            b'"' => {
                                in_string = true;
                                pos += 1;
                            }
                            b'{' => {
                                depth += 1;
                                pos += 1;
                            }
                            b'}' => {
                                depth -= 1;
                                pos += 1;
                                if depth == 0 {
                                    completed = Some(pos);
                                    break;
                                }
                            }
                            _ => {
                                pos += 1;
                            }
                        }
                    }

                    if let Some(end) = completed {
                        let chunk = unescape(&self.buffer[..end]);
                        total_bytes += chunk.len();
                        if total_bytes > MAX_TOOL_BUFFER_BYTES {
                            return Err("tool call arguments exceed 1 MiB limit".into());
                        }
                        self.buffer.drain(..end);
                        if !chunk.is_empty() {
                            events.push(Event::ToolArguments { index, text: chunk });
                        }
                        events.push(Event::ToolEnd { index });
                        self.calls += 1;
                        self.state = State::BetweenCalls;
                        continue;
                    }

                    if !self.buffer.is_empty() {
                        let chunk = unescape(&self.buffer);
                        total_bytes += chunk.len();
                        if total_bytes > MAX_TOOL_BUFFER_BYTES {
                            return Err("tool call arguments exceed 1 MiB limit".into());
                        }
                        self.buffer.clear();
                        events.push(Event::ToolArguments { index, text: chunk });
                    }
                    self.state = State::ToolArgs {
                        index,
                        started,
                        depth,
                        in_string,
                        escaped,
                        total_bytes,
                    };
                    break;
                }
                State::BetweenCalls => {
                    let ws = self
                        .buffer
                        .as_bytes()
                        .iter()
                        .take_while(|b| b.is_ascii_whitespace())
                        .count();
                    if ws == self.buffer.len() {
                        if self.buffer.len() > MAX_TOOL_BUFFER_BYTES {
                            self.buffer.clear();
                        }
                        break;
                    }
                    let rest = &self.buffer[ws..];
                    if rest.starts_with(SEQ_CALL_OPEN) {
                        self.buffer.drain(..ws + 2);
                        self.state = State::ToolName;
                        continue;
                    }
                    if self.think_open.is_some() && rest.starts_with(SEQ_THINK_OPEN) {
                        self.buffer.drain(..ws + 2);
                        self.state = State::Reasoning;
                        continue;
                    }
                    self.state = State::Content;
                    continue;
                }
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::contract::{ReasoningParserKind, ToolParserKind};
    use crate::server::output::Accumulator;
    use serde_json::json;

    const TOK_CALL_OPEN: u32 = 9;
    const TOK_ARGS: u32 = 32;
    const TOK_CALL_ID: u32 = 33;
    const TOK_THINK: u32 = 34;
    const TOK_THINK_END: u32 = 35;
    const TOK_ORDINARY: u32 = 1000;

    fn controls() -> Vec<(u32, String)> {
        vec![
            (TOK_CALL_OPEN, "[TOOL_CALLS]".into()),
            (TOK_ARGS, "[ARGS]".into()),
            (TOK_CALL_ID, "[CALL_ID]".into()),
            (TOK_THINK, "[THINK]".into()),
            (TOK_THINK_END, "[/THINK]".into()),
        ]
    }

    fn tool_spec() -> ToolParser {
        ToolParser {
            kind: ToolParserKind::DelimitedArgsJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "[TOOL_CALLS]".into(),
            close: String::new(),
            args_marker: "[ARGS]".into(),
            call_id_marker: "[CALL_ID]".into(),
        }
    }

    fn reasoning_spec() -> ReasoningParser {
        ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "[THINK]".into(),
            close: "[/THINK]".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        }
    }

    fn parser(start: OutputStart, with_tools: bool) -> DelimitedArgsOutput {
        DelimitedArgsOutput::new(
            OutputConfig {
                structured: false,
                start,
                tools: if with_tools {
                    vec![json!({"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}})]
                } else {
                    vec![]
                },
            },
            &tool_spec(),
            Some(&reasoning_spec()),
            controls(),
        )
    }

    fn feed_tokens(parser: &mut DelimitedArgsOutput, stream: &[(u32, &str)]) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        for &(id, text) in stream {
            events.extend(parser.push(Input::Token(id))?);
            events.extend(parser.push(Input::Text(text))?);
        }
        events.extend(parser.finish(Termination::Eos)?);
        Ok(events)
    }

    #[test]
    fn streams_reasoning_content_and_parallel_tool_calls_incrementally() {
        let mut p = parser(OutputStart::Content, true);
        let stream = [
            (TOK_THINK, "[THINK]"),
            (TOK_ORDINARY, "Plan "),
            (TOK_ORDINARY, "steps"),
            (TOK_THINK_END, "[/THINK]"),
            (TOK_ORDINARY, "Checking now."),
            (TOK_CALL_OPEN, "[TOOL_CALLS]"),
            (TOK_ORDINARY, "get_"),
            (TOK_ORDINARY, "weather"),
            (TOK_ARGS, "[ARGS]"),
            (TOK_ORDINARY, "{\"city\":"),
            (TOK_ORDINARY, "\"Paris\","),
            (TOK_ORDINARY, "\"tags\":[\"a\",\"}{}\"]}"),
            (TOK_CALL_OPEN, "[TOOL_CALLS]"),
            (TOK_ORDINARY, "get_time"),
            (TOK_CALL_ID, "[CALL_ID]"),
            (TOK_ORDINARY, "call_42"),
            (TOK_ARGS, "[ARGS]"),
            (TOK_ORDINARY, "{\"tz\":\"UTC\"}"),
        ];
        let mut acc = Accumulator::new("req-1".into());
        let mut arg_chunks = 0usize;
        for &(id, text) in &stream {
            for ev in p.push(Input::Token(id)).unwrap() {
                acc.apply(vec![ev]).unwrap();
            }
            for ev in p.push(Input::Text(text)).unwrap() {
                if matches!(ev, Event::ToolArguments { index: 0, .. }) {
                    arg_chunks += 1;
                }
                acc.apply(vec![ev]).unwrap();
            }
        }
        for ev in p.finish(Termination::Eos).unwrap() {
            acc.apply(vec![ev]).unwrap();
        }
        acc.finish().unwrap();
        assert!(arg_chunks >= 3, "tool arguments must stream incrementally");

        let msg = acc.message();
        assert_eq!(msg["reasoning_content"], "Plan steps");
        assert_eq!(msg["content"], "Checking now.");
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                calls[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"city": "Paris", "tags": ["a", "}{}"]})
        );
        assert_eq!(calls[1]["id"], "call_42");
        assert_eq!(calls[1]["function"]["name"], "get_time");
        assert_eq!(calls[1]["function"]["arguments"], "{\"tz\":\"UTC\"}");
    }

    #[test]
    fn spoofed_literal_control_markers_remain_plain_text() {
        let mut p = parser(OutputStart::Content, true);
        let events = feed_tokens(
            &mut p,
            &[
                (TOK_ORDINARY, "Literal "),
                (TOK_ORDINARY, "[THINK]"),
                (TOK_ORDINARY, " and "),
                (TOK_ORDINARY, "[TOOL_CALLS]foo[ARGS]{}"),
                (TOK_ORDINARY, " & [CALL_ID]x"),
            ],
        )
        .unwrap();
        let mut acc = Accumulator::new("req-2".into());
        acc.apply(events).unwrap();
        acc.finish().unwrap();
        let msg = acc.message();
        assert!(msg.get("reasoning_content").is_none());
        assert!(msg.get("tool_calls").is_none());
        assert_eq!(
            msg["content"],
            "Literal [THINK] and [TOOL_CALLS]foo[ARGS]{} & [CALL_ID]x"
        );
    }

    #[test]
    fn supports_arbitrary_custom_delimiters_without_hardcoded_tokens() {
        let custom_tool = ToolParser {
            kind: ToolParserKind::DelimitedArgsJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<|call|>".into(),
            close: String::new(),
            args_marker: "<|args|>".into(),
            call_id_marker: String::new(),
        };
        let custom_reasoning = ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<|think|>".into(),
            close: "<|/think|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        };
        let custom_controls = vec![
            (101, "<|call|>".into()),
            (102, "<|args|>".into()),
            (103, "<|think|>".into()),
            (104, "<|/think|>".into()),
        ];
        let mut p = DelimitedArgsOutput::new(
            OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type": "function", "function": {"name": "calc"}})],
            },
            &custom_tool,
            Some(&custom_reasoning),
            custom_controls,
        );
        let events = feed_tokens(
            &mut p,
            &[
                (103, "<|think|>"),
                (TOK_ORDINARY, "math"),
                (104, "<|/think|>"),
                (101, "<|call|>"),
                (TOK_ORDINARY, "calc"),
                (102, "<|args|>"),
                (TOK_ORDINARY, "{\"n\":2}"),
            ],
        )
        .unwrap();
        let mut acc = Accumulator::new("req-custom".into());
        acc.apply(events).unwrap();
        acc.finish().unwrap();
        assert_eq!(acc.message()["reasoning_content"], "math");
        assert_eq!(acc.message()["tool_calls"][0]["function"]["name"], "calc");
        assert_eq!(
            acc.message()["tool_calls"][0]["function"]["arguments"],
            "{\"n\":2}"
        );
    }

    #[test]
    fn spoofed_markers_inside_reasoning_and_tool_arguments_stay_literal() {
        let mut p = parser(OutputStart::Reasoning, true);
        assert!(p.reasoning_open());
        let events = feed_tokens(
            &mut p,
            &[
                (TOK_ORDINARY, "Considering [/THINK] and [TOOL_CALLS]"),
                (TOK_THINK_END, "[/THINK]"),
                (TOK_CALL_OPEN, "[TOOL_CALLS]"),
                (TOK_ORDINARY, "echo"),
                (TOK_ARGS, "[ARGS]"),
                (
                    TOK_ORDINARY,
                    "{\"msg\":\"[TOOL_CALLS] [ARGS] \\\"}\\\" & [1,2]\"}",
                ),
            ],
        )
        .unwrap();
        assert!(!p.reasoning_open());
        let mut acc = Accumulator::new("req-3".into());
        acc.apply(events).unwrap();
        acc.finish().unwrap();
        let msg = acc.message();
        assert_eq!(
            msg["reasoning_content"],
            "Considering [/THINK] and [TOOL_CALLS]"
        );
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "echo");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                calls[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"msg": "[TOOL_CALLS] [ARGS] \"}\" & [1,2]"})
        );
    }

    #[test]
    fn handles_single_byte_streaming_splits_and_nested_objects() {
        let mut p = parser(OutputStart::Content, true);
        let mut events = Vec::new();
        events.extend(p.push(Input::Token(TOK_CALL_OPEN)).unwrap());
        for ch in "[TOOL_CALLS]".chars() {
            let mut buf = [0u8; 4];
            events.extend(p.push(Input::Text(ch.encode_utf8(&mut buf))).unwrap());
        }
        for ch in "nested_fn".chars() {
            let mut buf = [0u8; 4];
            events.extend(p.push(Input::Text(ch.encode_utf8(&mut buf))).unwrap());
        }
        events.extend(p.push(Input::Token(TOK_ARGS)).unwrap());
        for ch in "[ARGS]".chars() {
            let mut buf = [0u8; 4];
            events.extend(p.push(Input::Text(ch.encode_utf8(&mut buf))).unwrap());
        }
        let payload = " {\"a\":{\"b\":[1,{\"c\":\"é}\"}]}}";
        for ch in payload.chars() {
            let mut buf = [0u8; 4];
            events.extend(p.push(Input::Text(ch.encode_utf8(&mut buf))).unwrap());
        }
        events.extend(p.finish(Termination::Eos).unwrap());

        let mut acc = Accumulator::new("req-4".into());
        acc.apply(events).unwrap();
        acc.finish().unwrap();
        let calls = acc.message()["tool_calls"].as_array().unwrap().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "nested_fn");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                calls[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"a": {"b": [1, {"c": "é}"}]}})
        );
    }

    #[test]
    fn incomplete_tool_call_fails_on_eos_and_drops_cleanly_on_output_limit() {
        let mut p_eos = parser(OutputStart::Content, true);
        p_eos.push(Input::Token(TOK_CALL_OPEN)).unwrap();
        p_eos.push(Input::Text("[TOOL_CALLS]weather")).unwrap();
        p_eos.push(Input::Token(TOK_ARGS)).unwrap();
        p_eos.push(Input::Text("[ARGS]{\"city\":\"Par")).unwrap();
        assert!(p_eos.finish(Termination::Eos).is_err());

        let mut p_limit = parser(OutputStart::Content, true);
        p_limit.push(Input::Token(TOK_CALL_OPEN)).unwrap();
        p_limit.push(Input::Text("[TOOL_CALLS]weather")).unwrap();
        p_limit.push(Input::Token(TOK_ARGS)).unwrap();
        p_limit.push(Input::Text("[ARGS]{\"city\":\"Par")).unwrap();
        assert!(p_limit.finish(Termination::OutputLimit).is_ok());
    }

    #[test]
    fn prompt_start_detects_open_think_after_turn_boundary() {
        let boundaries = vec![vec![2u32], vec![4], vec![8], vec![90, 91]];
        assert_eq!(
            prompt_start(&[1, 3, 50, 4], &controls(), &boundaries, "[THINK]", "[/THINK]"),
            OutputStart::Content
        );
        assert_eq!(
            prompt_start(
                &[1, 3, 50, 4, TOK_THINK, 51],
                &controls(),
                &boundaries,
                "[THINK]",
                "[/THINK]"
            ),
            OutputStart::Reasoning
        );
        assert_eq!(
            prompt_start(
                &[1, 3, 50, 4, TOK_THINK, 51, TOK_THINK_END, 52],
                &controls(),
                &boundaries,
                "[THINK]",
                "[/THINK]"
            ),
            OutputStart::Content
        );
        assert_eq!(
            prompt_start(
                &[1, 7, 50, 8, TOK_THINK, 51],
                &controls(),
                &boundaries,
                "[THINK]",
                "[/THINK]"
            ),
            OutputStart::Reasoning
        );
        // Multi-token turn boundary resets open reasoning from an earlier turn.
        assert_eq!(
            prompt_start(
                &[1, TOK_THINK, 50, 90, 91, 51],
                &controls(),
                &boundaries,
                "[THINK]",
                "[/THINK]"
            ),
            OutputStart::Content
        );
    }
}
