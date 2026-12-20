/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Repository guidance discovery: `AGENTS.md` files composed into the trunk system prompt.
//!
//! Guidance is read once per system-prompt construction (session creation, continuation rebuild,
//! and compaction) so every continuation of a session starts from the same message 0 and the
//! `explore` / `modify` / `race` forks that reuse it through `require_exact_prefix` inherit the
//! same guidance.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// File name searched in the repository root and in its ancestor directories.
pub const AGENTS_MD_NAME: &str = "AGENTS.md";

/// Total byte budget shared by every discovered `AGENTS.md` file.
///
/// Guidance occupies the system prompt of every worker continuation, so it competes with
/// repository content for the model context window.
pub const AGENTS_MD_TOTAL_BYTE_CAP: usize = 32 * 1024;

/// Maximum number of ancestor directories inspected above the repository root.
const MAX_ANCESTOR_DEPTH: usize = 8;

/// One `AGENTS.md` document read from disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentsDoc {
    /// Absolute or repository-relative path the document was read from.
    pub path: PathBuf,
    /// Document text, clipped to the remaining byte budget.
    pub text: String,
    /// True when the document was clipped by [`AGENTS_MD_TOTAL_BYTE_CAP`].
    pub truncated: bool,
}

/// Reads `AGENTS.md` in `repo_root` and in up to [`MAX_ANCESTOR_DEPTH`] parent directories.
///
/// The byte budget is spent from the most specific document outward, so the cap can only clip the
/// least specific guidance. Returned documents are ordered from the outermost ancestor to
/// `repo_root`, letting the most specific instructions appear last. A missing or unreadable
/// document is skipped without error, and `AGENTS.md` files in subdirectories are not searched
/// because the trunk does not know which subdirectories a turn will touch.
pub fn discover_agents_docs(repo_root: &Path) -> Vec<AgentsDoc> {
    let mut docs = Vec::new();
    let mut remaining = AGENTS_MD_TOTAL_BYTE_CAP;
    let mut cursor = Some(repo_root);
    for _ in 0..=MAX_ANCESTOR_DEPTH {
        let Some(dir) = cursor else { break };
        let candidate = dir.join(AGENTS_MD_NAME);
        if remaining > 0
            && candidate.is_file()
            && let Ok(bytes) = fs::read(&candidate)
        {
            let kept = truncate_utf8(&bytes, remaining);
            let truncated = kept.len() < bytes.len();
            remaining -= kept.len();
            docs.push(AgentsDoc {
                path: candidate,
                text: String::from_utf8_lossy(kept).into_owned(),
                truncated,
            });
        }
        cursor = dir.parent();
    }
    docs.reverse();
    docs
}

/// Renders discovered guidance as one system-prompt section, or `None` when nothing was found.
pub fn compose_section(docs: &[AgentsDoc]) -> Option<String> {
    if docs.is_empty() {
        return None;
    }
    let mut section = String::from(
        "[REPOSITORY GUIDANCE] The AGENTS.md instructions below, ordered from the outermost directory to the repository root, govern work in this repository.\n",
    );
    for doc in docs {
        section.push_str("\n--- ");
        section.push_str(&doc.path.display().to_string());
        section.push_str(" ---\n");
        section.push_str(doc.text.trim_end());
        section.push('\n');
        if doc.truncated {
            section.push_str(&format!(
                "(truncated at the {AGENTS_MD_TOTAL_BYTE_CAP}-byte total AGENTS.md budget)\n"
            ));
        }
    }
    Some(section)
}

/// Appends the discovered repository guidance to `base`, returning `base` unchanged when the
/// repository has no readable `AGENTS.md`.
pub fn compose_system_prompt(base: &str, repo_root: &Path) -> String {
    let docs = discover_agents_docs(repo_root);
    let Some(section) = compose_section(&docs) else {
        return base.to_owned();
    };
    let mut prompt = String::with_capacity(base.len() + section.len() + 2);
    prompt.push_str(base);
    prompt.push_str("\n\n");
    prompt.push_str(&section);
    prompt
}

/// Clips `bytes` to at most `cap` bytes without splitting a UTF-8 code point.
fn truncate_utf8(bytes: &[u8], cap: usize) -> &[u8] {
    if bytes.len() <= cap {
        return bytes;
    }
    let mut end = cap;
    while end > 0 && (bytes[end] & 0xc0) == 0x80 {
        end -= 1;
    }
    &bytes[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn truncate_utf8_preserves_code_point_boundaries() {
        let text = "aé名";
        let bytes = text.as_bytes();
        assert_eq!(truncate_utf8(bytes, 0), b"");
        assert_eq!(truncate_utf8(bytes, 1), b"a");
        assert_eq!(truncate_utf8(bytes, 2), b"a");
        assert_eq!(truncate_utf8(bytes, 3), b"a\xc3\xa9");
        assert_eq!(truncate_utf8(bytes, bytes.len()), bytes);
    }

    #[test]
    fn missing_guidance_leaves_the_system_prompt_unchanged() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir(&repo).unwrap();

        let prompt = compose_system_prompt("base prompt", &repo);
        assert_eq!(prompt, "base prompt");
    }

    #[test]
    fn ancestor_guidance_precedes_repository_guidance() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("nested").join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(dir.path().join(AGENTS_MD_NAME), "outer rules").unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner rules").unwrap();

        let docs = discover_agents_docs(&repo);
        let texts: Vec<&str> = docs.iter().map(|doc| doc.text.as_str()).collect();
        assert_eq!(texts, vec!["outer rules", "inner rules"]);

        let prompt = compose_system_prompt("base prompt", &repo);
        let outer = prompt.find("outer rules").unwrap();
        let inner = prompt.find("inner rules").unwrap();
        assert!(
            outer < inner,
            "ancestor guidance must precede repository guidance"
        );
    }

    #[test]
    fn byte_budget_clips_the_least_specific_guidance() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let large = "x".repeat(AGENTS_MD_TOTAL_BYTE_CAP);
        fs::write(dir.path().join(AGENTS_MD_NAME), &large).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner rules").unwrap();

        let docs = discover_agents_docs(&repo);
        assert_eq!(docs.len(), 2);
        let inner = docs.iter().find(|doc| doc.path.starts_with(&repo)).unwrap();
        assert_eq!(inner.text, "inner rules");
        assert!(
            !inner.truncated,
            "the repository root keeps its full budget"
        );

        let outer = docs
            .iter()
            .find(|doc| doc.path == dir.path().join(AGENTS_MD_NAME))
            .unwrap();
        assert!(outer.truncated);
        assert_eq!(
            inner.text.len() + outer.text.len(),
            AGENTS_MD_TOTAL_BYTE_CAP
        );
        let section = compose_section(&docs).unwrap();
        assert!(section.contains("(truncated at the 32768-byte total AGENTS.md budget)"));
    }

    #[test]
    fn rendered_section_names_each_source_path() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join(AGENTS_MD_NAME), "rules\n").unwrap();

        let docs = discover_agents_docs(dir.path());
        let section = compose_section(&docs).unwrap();
        assert!(section.starts_with("[REPOSITORY GUIDANCE]"));
        assert!(section.contains(&format!(
            "--- {} ---",
            dir.path().join(AGENTS_MD_NAME).display()
        )));
        assert!(section.contains("rules\n"));
    }
}
