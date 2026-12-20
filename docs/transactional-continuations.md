# Transactional Continuations and `flare-code`

Helios exposes a native HTTP/2 gRPC turn-boundary continuation service
(`flare.continuations.v1.ContinuationService`, defined in
[helios/proto/continuations.proto](../helios/proto/continuations.proto)) on the
same listener port as the HTTP/1.1 inference routes. `flare-code/` is a
pure-Rust coding agent library and CLI/TUI client targeting this service.

## Transport, discovery, and authentication

- **Single-port multiplexing:** `helios/src/server.rs` serves HTTP/1.1 routes
  (`/v1/responses`, `/v1/chat/completions`, `/v1/messages`, `/v1/systemone`,
  and media endpoints) alongside HTTP/2 `tonic` gRPC routes on one listener
  (`axum` with `http2`).
- **Shared Bearer authentication:** When a serving API key is configured,
  `authorize` verifies `Authorization: Bearer <key>` for gRPC requests as well
  as HTTP routes, returning `grpc-status: 16` (`UNAUTHENTICATED`) on missing or
  invalid credentials.
- **mDNS advertisement:** `flare/src/mdns.rs` includes `"continuations-grpc"`
  in the `_ai-gateway._tcp.local.` `protocols` TXT attribute for text-capable
  serving cores.

## Service surface (`flare.continuations.v1.ContinuationService`)

| RPC | Purpose |
| --- | --- |
| `GetCapabilities` | Reports loaded `model_id`, aliases, `max_model_len`, `vocab_size`, `max_concurrency`, `strict_tools`, `speculative_grammar_delivery`, `tool_parser_kind`, `allow_logprobs`, `core_parameters`, `default_max_tokens`, `prefill_chunk_size`, and sleep state. |
| `CreateContinuation` | Creates an in-memory continuation record from initial messages, static tool schemas, `core_parameters`, and `cache_salt`, with optional zero-decode prompt prefill (`prefill: true`). |
| `GetContinuation` / `DeleteContinuation` | Looks up or removes an in-memory continuation record. |
| `Append` | Client-streaming zero-decode background prefill (`max_new_tokens = 0`, zero age price) publishing an `Anchor` checkpoint. Clients stream incremental chunks (`flush_prefill: true`) so post-tool prefill overlaps with local command execution. |
| `Session` | Bidirectional single-branch turn stream handling `StartTurn` (immutable inherited headers, grammar-only `TOOL_CHOICE_ALLOWED` subsetting, `require_exact_prefix` verification, structured `AnswerConstraint`, sampling, `continue_final_message`) and `CancelTurn`. |

## Runtime execution invariants

- **Zero-decode `prefill_only` anchoring:** `Append` and
  `CreateContinuation(prefill: true)` submit `prefill_only` prompts
  (`max_new_tokens = 0`, `preserve_message_anchor = true`, zero age price).
  In `helios/src/model/packing.rs`, captured `INIT` kernels receive
  `MaxNewTokens = 1` so device slot status enters `RUNNING` and `PREFILL`
  executes normally, while `frame.samples[row] = 0` suppresses token sampling
  and publishes the prompt-end `Anchor` checkpoint on existing Format 2, 4, and
  6 signed cores without core re-export.
- **Bounded in-memory continuation store and exact prefix guarantees:**
  `helios/src/server/continuations.rs` retains continuation handles, exact
  prompt/generated token sequences, and incremental `RenderedPrefix` state in
  an in-memory LRU map bounded at 1,024 entries and 1 GiB (rejecting records
  that exceed the store byte budget with `resource_exhausted` instead of
  silently dropping them). Chaining `Append`
  or `StartTurn` off a `parent_continuation_id` inherits `tools`,
  `core_parameters`, and `cache_salt` immutably (rejecting header changes with
  `failed_precondition`). `TOOL_CHOICE_ALLOWED` restricts callable tools solely
  in the grammar and output validator without modifying rendered `tools`,
  `tool_choice`, or message 0 (`system`), even when paired with an
  `AnswerConstraint`. Setting `StartTurn.require_exact_prefix = true` verifies
  token-for-token before admission that the rendered prompt starts with the
  parent continuation's exact token prefix and fails closed with
  `failed_precondition` on any divergence, while `TurnStarted` reports both
  `parent_prefix_tokens` and KV `reused_tokens`. Persistent session transcripts
  live on the client (`flare-code/src/session_store.rs`), and Selene's
  `--prefix-cache-disk` matches replayed prefixes by token hash across server
  restarts.
- **Sleep drain:** `Worker::handle_sleep_inner` flushes pending outbound Selene
  publications and deferred stores before setting `draining_for_sleep` and
  unmapping VMM physical backing.

## `flare-code` client architecture

`flare-code/` is an independent pure-Rust crate (`lib.rs` library plus
`flare-code` binary; `flare code` in `flare-cli` delegates via `exec` on Unix
without linking agent dependencies into `flare-cli`).

- **Single-prefix pure-orchestrator trunk and direct full-context forks:**
  Session creation declares all 8 tools once at token 0 (`explore`, `modify`,
  `race`, `read`, `edit`, `write`, `shell`, `finish`). `flare-code` enables
  `ToolDefinition.strict = true` (and grammar-constrained compaction) only when
  `GetCapabilities` reports both `strict_tools == true` and
  `speculative_grammar_delivery == true` (in-graph speculative mask generation
  covering standard async grammar delivery and, on speculative cores,
  multi-token speculative or mixed graphs). On cores without in-graph
  speculative mask generation (such as multi-rank TP deployments), tools stay
  `strict = false` so speculative decoding remains at full draft width while
  `TOOL_CHOICE_ALLOWED` preserves token-0 KV prefix invariance and harness
  dispatch rejects out-of-scope tool calls with explicit error messages. Per-turn
  `TOOL_CHOICE_ALLOWED` subsets restrict callable tools without invalidating
  token 0:
  - Main trunk (`allowed_tools = ["explore", "modify", "race"]`,
    `require_tool_call = false`): answers non-repository questions directly and
    orchestrates repository work through three fork tools (each string prompt
    argument is strict-grammar bounded at `maxLength: 600` characters so trunk
    delegation stays concise rather than duplicating inherited KV context):
    - `explore(question)`: forks the live trunk continuation directly
      (`require_exact_prefix = true`, `allowed_tools = ["read", "shell",
      "finish"]`, `require_tool_call = true`) inside a kernel-enforced read-only
      bind mount over the repository source tree (with only `target/` writable
      via a discarded per-worker overlay so test builds still run without
      mutating source files). Multiple `explore` calls in
      one turn run concurrently off the same trunk continuation and return
      `{success, summary}` (a rich, self-contained summary so the main thread
      does not need entire raw file contents) plus verbatim disk-hydrated
      `pins`.
    - `modify(task)`: forks the live trunk continuation directly
      (`require_exact_prefix = true`, `allowed_tools = ["read", "edit",
      "write", "shell", "finish"]`, `require_tool_call = true`) inside an
      isolated copy-on-write overlay. Multiple `modify` calls in one turn run
      concurrently off the same trunk continuation. At join time, all workers
      returning `success: true` 3-way merge against the pre-fork ancestor into
      the repository: disjoint changes and non-overlapping hunks apply
      atomically; overlapping hunks write standard
      `<<<<<<< task i` / `=======` / `>>>>>>> task j` conflict markers to disk,
      list the paths in `Conflicts`, and auto-pin `±5` lines around each
      conflict region; modify-vs-delete keeps the modified file and reports a
      conflict; workers returning `success: false` contribute zero file
      changes. Multi-hunk Myers unified diffs inline up to 160 lines / 12 KiB
      into the tool result alongside the full changed-file summary (truncating
      larger greenfield diffs so trunk context stays compact).
    - `race(task, attempts?)`: forks the live trunk continuation directly into
      any number of parallel attempts (`attempts` is any integer `>= 1`,
      omitting it uses the default `3`, and it is clamped only by the core's
      declared `max_concurrency`) in isolated copy-on-write overlays with
      diverse sampling (`attempt 1` uses server defaults; remaining attempts
      use distinct seeds and temperature diversity). The first attempt calling
      `finish(success = true)` immediately cancels all running siblings
      (`CancelTurn`, kills PTYs, deletes worker continuations, drops overlays)
      and promotes its workspace to the repository while reporting losing
      attempt summaries as negative evidence; if all attempts fail, the
      repository remains untouched.
- **Repository guidance in message 0:** `flare-code/src/agents_md.rs` reads
  `AGENTS.md` from `repo_root` and up to eight ancestor directories, spending a
  shared 32 KiB budget from the repository root outward so only the least
  specific guidance can be clipped, and appends the result as a
  `[REPOSITORY GUIDANCE]` section that names each source path. The section
  enters the system prompt through `HarnessConfig::load_agents_md` (enabled by
  default, disabled by `--no-agents-md`) and is recomposed on session creation,
  continuation rebuild, and compaction, so message 0 stays byte-identical across
  constructions and forked workers inherit the guidance with the shared prefix.
  `AGENTS.md` files in subdirectories are not searched because the trunk does
  not know which subdirectories a turn will touch; a worker that needs one reads
  it with `read`.
- **Unbounded turn loops and loop guards:** The trunk turn loop and every
  worker loop run until a final assistant answer (or `finish` tool call in
  workers), user cancellation, `LoopGuard` within-turn repetition recovery
  (detecting 40+ char consecutive repeats x4, 12..39 char alphanumeric repeats
  x8 across reasoning, text, and streaming tool arguments, 16-word n-gram
  cycles repeated 5 times, and low-novelty reasoning loops, falling back to a
  user nudge whenever `strict_tools`, an `AnswerConstraint`, or the DeepSeek
  encoder forbids `continue_final_message`), cross-round identical and
  short-cycle tool-call detection (nudging on the 3rd match and ending cleanly
  on the 4th without capping distinct progress), per-file redundant and
  micro-read guards (counting consecutive redundant-read rounds at most once
  per parallel batch and resetting on fresh progress or workspace mutation),
  read-only `explore` write-attempt and consecutive no-op shell guards
  (redirecting and cleanly ending transactions that attempt source writes or
  grammar-steered probe loops instead of calling `finish`), a stream error, or
  context compaction. No round cap, time cap, or batch concurrency cap applies, so a turn issues any number of concurrent `explore`, `modify`,
  or race attempts. Fork activation deltas embed the active transaction scope
  on both single and parallel calls and number every sibling call so chat
  templates that omit `tool_call_id` route each fork unambiguously. When `exec` specifies `--output-schema` or
  `--output-lark`, the format instruction travels in the turn's user delta
  rather than mutating message 0, and custom Lark grammars defer to a final
  tool-free `TOOL_CHOICE_ALLOWED([])` turn under `strict_tools`.
- **Worker tools and streaming `Append`:** Workers execute `read` (capped at
  2,000 lines / 64 KiB, rejecting binary files), `edit` (exact unique replacement
  with multi-hunk unified diff), `write` (atomic write, rejecting `.git/`),
  `shell` (`bash -c` when present with `/bin/sh -c` fallback on Unix,
  PTY-backed, ANSI-stripped, streaming `4 KiB` / `250 ms` chunks into gRPC
  `Append` up to a `24 KiB` head budget and spilling larger output to a session
  log with an `8 KiB` tail), and `finish(success, summary, pins)`.
- **Disk-backed verbatim `pins`:** Workers conclude by calling strict
  `finish(success, summary, pins)` alone (eliminating any separate user-role
  synthesis turn). The harness validates each pin against live UTF-8 in-repo
  files (rejecting `.git/`, binary, and out-of-repo paths) and injects exact
  numbered `L<n>:` lines directly from disk into the parent tool result.
  Hydration has no count, line, or byte cap: every valid pin is hydrated
  verbatim, with its `end_line` clamped only to the file's own line count, and
  only validity rejections are dropped.
- **Zero-duplication trunk-to-fork KV sharing and bounded continuation
  lifetimes:** Every `explore`, `modify`, and `race` fork branches directly from
  the trunk's live post-tool-call continuation via a short `ToolResult`
  activation delta inside the same user turn, keeping full conversation history,
  tool results, hydrated pins, and current-turn reasoning intact in KV cache
  with zero duplicate worker base lineages. Workers eagerly delete their
  previous intermediate continuation via `DeleteContinuation` on every round and
  `Append` transition (retaining at most one live record per active worker) and
  delete their final continuation on join, cancellation, or error. The trunk
  likewise deletes superseded intermediate turn continuations after each
  round's forks join and on cancellation or error, and automatically rebuilds
  from the saved transcript via `CreateContinuation` if the server reports
  `not_found` after a restart or LRU eviction.
- **Copy-on-write workspace isolation:** `flare-code/src/workspace.rs` isolates
  every worker fork with `OverlayfsBackend` (rootless
  `unshare --user --map-root-user --mount` mounting `overlay` with `userxattr`
  and bind-mounting the merged view directly over `repo_root` inside the
  private mount namespace), preventing absolute-path reads or writes inside
  `shell` from reaching the live repository. `lowerdir` and `target/` are
  shared read-only while writes land in a per-worker `upperdir` that is
  discarded unless the worker's changes are promoted, handling whiteouts and
  `user.overlay.opaque` directory recreation. Workspace selection fails closed
  with the probe's reason when unprivileged user namespaces, `overlayfs` with
  `userxattr`, or namespace bind mounts are unavailable. The crate compiles
  only for Linux.
- **Fail-closed safety screening:** Every `shell` command and out-of-repo file
  operation is screened by local `POST /v1/systemone` (`safe_prob >= 0.85`
  auto-runs; fails closed to a serialized interactive approval prompt when
  `allow_logprobs` is false or below threshold, and denies in `exec` unless
  `--allow-unsafe` is passed).
- **Interactive safeguards and TUI:** The TUI leaves terminal mouse capture
  disabled so native terminal selection and copy work directly (scrolling via
  `PgUp`/`PgDn`, `Alt-Up`/`Alt-Down`, and `Shift-Up`/`Shift-Down`), streams
  nested live worker tool cards (`Read`, inline colored `Edit` diffs, live
  `Run` PTY output) under each `Explore`, `Modify`, or `Race` block, and
  supports `/probe`, atomic `/rewind` and `/fork` (using a private
  `GIT_INDEX_FILE`), `/clear`, `/status`, `/sessions`, `/resume`, `Ctrl-S`
  mid-stream steering, `Ctrl-T` thinking toggle, `LoopGuard` repetition
  recovery, and `85%` schema-constrained context compaction.
