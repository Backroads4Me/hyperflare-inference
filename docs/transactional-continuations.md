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
  serving cores and advertises loopback binds strictly on the loopback
  interface for same-machine discovery without emitting LAN packets.

## Service surface (`flare.continuations.v1.ContinuationService`)

| RPC | Purpose |
| --- | --- |
| `GetCapabilities` | Reports loaded `model_id`, aliases, `max_model_len`, `vocab_size`, `max_concurrency`, `strict_tools`, `speculative_grammar_delivery`, `tool_parser_kind`, `allow_logprobs`, `core_parameters`, `default_max_tokens`, `prefill_chunk_size`, sleep state, and vision capabilities (`supports_vision`, `max_image_bytes`, `max_images_per_prompt`). |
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

`flare-code/` is a pure-Rust library crate (`flare_code`) linked directly into
`flare-cli` and exposed in-process through `flare code` (sharing `flare-cli`'s
`ring`-backed `rustls` TLS stack and Tokio/Tonic/Ratatui dependencies).

- **Single-prefix pure-orchestrator trunk and direct full-context forks:**
  Session creation declares all tools once at token 0 (`explore`, `modify`,
  `race`, `read`, `edit`, `write`, `shell`, `finish`, plus `view_image` and
  `finish.image_pins` when `GetCapabilities.supports_vision == true`). `flare-code` enables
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
    - `modify(task, persist_all?)`: forks the live trunk continuation directly
      (`require_exact_prefix = true`, `allowed_tools = ["read", "edit",
      "write", "shell", "finish"]`, `require_tool_call = true`) inside an
      isolated copy-on-write overlay. By default (`persist_all` false or null),
      single or parallel `modify` calls commit only eligible non-ignored source
      files while discarding gitignored files, `.git/`, and build caches;
      multiple `modify` calls in one turn run concurrently off the same trunk
      continuation and 3-way merge against the pre-fork ancestor into the
      repository (disjoint changes and non-overlapping hunks apply atomically;
      overlapping hunks write standard `<<<<<<< task i` / `=======` /
      `>>>>>>> task j` conflict markers to disk, list the paths in `Conflicts`,
      and auto-pin `±5` lines around each conflict region; modify-vs-delete
      keeps the modified file and reports a conflict). Setting
      `persist_all: true` is permitted only on a single `modify` call (combining
      it with multiple `modify` calls in one turn is rejected with an error) and
      applies the accepted CoW overlay as-is (for git operations such as
      `git init`/`git commit`, gitignored config files such as `.env`, final
      build/bundle artifacts in ignored directories such as `dist/` or `build/`,
      symlinks, empty directories, deletions, and file permissions). Workers
      returning `success: false` contribute zero file changes. Multi-hunk Myers
      unified diffs inline up to 160 lines / 12 KiB into the tool result
      alongside the full changed-file summary (truncating larger greenfield
      diffs so trunk context stays compact).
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
  2,000 lines / 64 KiB, rejecting binary files), `view_image` on vision-capable
  cores (loading PNG/JPEG/WebP/GIF files overlay-aware inside worker workspaces,
  rejecting `.git/`, gating out-of-repo paths through `/v1/systemone`, and
  returning `ToolResultPart.image_urls` data URLs ephemerally inside the
  worker), `edit` (exact unique replacement
  with multi-hunk unified diff), `write` (atomic write, rejecting `.git/`),
  `shell` (`bash -c` when present with `/bin/sh -c` fallback on Unix,
  PTY-backed, ANSI-stripped, streaming `4 KiB` / `250 ms` chunks into gRPC
  `Append` up to a `24 KiB` head budget and spilling larger output to a session
  log with an `8 KiB` tail), and `finish(success, summary, pins, image_pins?)`.
- **Disk-backed verbatim `pins` and visual `image_pins`:** Workers conclude by
  calling strict `finish(success, summary, pins)` (plus optional `image_pins`
  on vision-capable cores) alone, eliminating any separate user-role synthesis
  turn. The harness validates each text pin against live UTF-8 in-repo files
  (rejecting `.git/`, binary, and out-of-repo paths) and injects exact numbered
  `L<n>:` lines directly from disk into the parent tool result. Hydration has
  no count, line, or byte cap: every valid pin is hydrated verbatim, with its
  `end_line` clamped only to the file's own line count, and only validity
  rejections are dropped. On vision-capable cores, any in-repo image paths
  listed in `image_pins` are likewise validated and hydrated from disk
  (post-merge for `modify` and `race`, so freshly rendered images commit first)
  and attached visually via `ToolResultPart.image_urls` alongside companion
  dimension/size metadata, allowing workers to iterate over screenshots
  ephemerally and promote only final visual artifacts to the main thread.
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
  `not_found` after a restart or LRU eviction. Each saved `SessionRecord` also
  stores a SHA-256 `prefix_fingerprint` of message 0 and the static tool
  catalog so resuming or rewinding after tool-schema, system-prompt,
  capability, or model changes rebuilds the continuation from
  `transcript_fallback` instead of reusing a stale server prefix.
- **Copy-on-write workspace isolation:** `flare-code/src/workspace.rs` isolates
  every worker fork with `OverlayfsBackend` (rootless
  `unshare --user --map-root-user --mount` mounting `overlay` with `userxattr`
  and bind-mounting the merged view directly over `repo_root` inside the
  private mount namespace), preventing absolute-path reads or writes inside
  `shell` from reaching the live repository. `lowerdir` and `target/` are
  shared read-only while writes land in a per-worker `upperdir` that is
  discarded unless the worker's changes are promoted, handling whiteouts and
  `user.overlay.opaque` directory recreation. By default (`modify` with
  `persist_all` false or null, and `race`), eligible non-ignored source files
  are promoted or 3-way merged (preserving Unix file permissions) while
  gitignored files, `.git/`, and build caches are discarded (emitting an
  explicit warning if any worker modified `.git/`). When a single `modify` call
  sets `persist_all: true`, its accepted CoW overlay is applied to `repo_root`
  as-is (preserving `.git/` operations, `.gitignore`d config or build outputs,
  symlinks, empty directories, deletions, and Unix permissions, while keeping
  the reported `WorkspaceDiff` filtered to non-ignored files); requesting
  `persist_all: true` alongside multiple `modify` calls in the same turn is
  rejected before any worker runs.
  Workspace selection fails closed
  with the probe's reason when unprivileged user namespaces, `overlayfs` with
  `userxattr`, or namespace bind mounts are unavailable. The crate compiles
  only for Linux.
- **Fail-closed safety screening:** Every `shell` command and out-of-repo file
  operation is screened by local `POST /v1/systemone` (`safe_prob >= 0.85`
  auto-runs; fails closed to a serialized interactive approval prompt when
  `allow_logprobs` is false or below threshold, and denies in `exec` unless
  `--allow-unsafe` is passed).
- **Interactive safeguards and TUI:** The TUI takes neither the screen nor the
  mouse: it renders into an inline viewport instead of the alternate screen and
  requests no mouse reporting, so the wheel, drag-selection, and copy stay with
  the terminal or pane manager that owns them. Rows live in a fixed-size region
  (up to twenty-six rows, at most three fifths of the screen, never fewer than
  eight) that holds the composer, the footer, and the transcript window above
  them, and they are handed to the terminal's own scrollback only once they
  scroll off that window and their item can no longer change: a row a reader
  can see is never rewritten above the viewport, so handing rows over looks
  like the log scrolling, not like the screen jumping. Before the first rows
  commit to scrollback, the opening transcript hugs the composer; once
  scrollback sits above the viewport, live rows top-align flush against it so
  settling or collapsing cards never leave blank gaps in the middle of the
  transcript. One standalone tool card, running or settled, takes at most
  twelve rows — its header stays pinned above an `… N earlier row(s)` row and
  the newest body rows — and its diff preview is cut to the card bound with a
  single `… N more diff lines` row, so settling never makes a card taller.
  Every `Explore` and `Modify` task — whether single or parallel — attaches its
  worker lane directly to its own task card header and gets an independent
  bounded scroll window (`7` body rows per running task, scaling evenly across
  3+ concurrent tasks to stay simultaneously visible, with live `shell` output
  capped at `3` lines inside worker lanes so lane height stays steady across
  shell completions); 2 parallel tasks occupy twice the height of 1 task with
  no duplicated fork badge or cross-task clipping. A `Race` block keeps its
  badge and one independently bounded lane per attempt. When settled, each lane
  collapses to its four newest compact tool rows plus any older failed row and
  a single `… N earlier tool call(s)` marker. Recorded worker rows stay intact,
  so the bounds apply to rendering only. The TUI streams nested live worker
  tool cards (`Read`, inline colored `Edit` diffs, live `Run` PTY output) under
  each task, and supports `/btw` (a read-only off-thread side question runnable
  even while a turn is active, forking directly from the same live trunk
  continuation as active workers and pinning it against ephemeral cleanup until
  the side question finishes without mutating session history), atomic
  `/rewind` and `/fork` (using a private `GIT_INDEX_FILE`), `/clear`,
  `/status`, interactive `/sessions` and bare `/resume` (with live substring
  filtering, relative timestamps, turn counts, and scrollback restoration),
  interactive `/servers` (browsing all `_ai-gateway._tcp.local.` mDNS and
  localhost Flare servers with live `GetCapabilities` probing, `Ctrl-R` rescan,
  and live in-session server switching; startup auto-reconnects when the saved
  `(server, model)` pair is still advertised or opens an inline server picker
  when multiple servers are available), `/config` (toggling themes across 10 built-in dark, light, and
  terminal-native palettes with live color swatches, instant live preview, and
  `Esc` revert; persistent auto-approve-all safety override; default
  thinking-trace expansion; footer telemetry; live worker pane height;
  compaction threshold; and `AGENTS.md` loading, persisted in
  `$XDG_CONFIG_HOME/flare-code/config.toml`), `Ctrl-T` thinking toggle, `LoopGuard`
  repetition recovery, and `85%` schema-constrained context compaction. Because
  committed rows belong to the terminal, `Ctrl-T` re-renders only rows that
  have not been committed yet. A `shell` card follows its live output tail
  while it runs and, when the harness spills output past its head budget,
  prints the `full log:` path of the complete output; a failed `shell` card
  prints that path and its first error line.
- **Mid-turn steering and transactional rollback (`SteerChannel`):** While a
  turn is running, `Enter` in the composer submits a mid-turn steer
  directly without any modal toggle or post-turn follow-up queue. Undelivered
  steers render above the composer and can be pulled back into an empty composer
  with `Up` to edit or clear before delivery. During trunk streaming, a steer
  cancels the in-flight generation and restarts from the active continuation
  with exact KV prefix reuse. During forked transactions (`explore`, `modify`,
  or `race`, including parallel fan-out), the steer broadcasts to every active
  worker—cancelling in-flight worker streams or injecting at the next tool
  boundary while skipping unstarted calls in the same tool batch—and when
  workers return, the trunk also receives the user's steer framed with notice
  that the active worker(s) were steered partway through and may or may not
  have fully addressed it. Pressing `Esc` while busy performs an atomic
  transactional abort: active streams and PTY process groups are cancelled,
  all uncommitted CoW overlays in the active batch are dropped without merging
  or promoting any edits, and any undelivered steer text is restored to an
  empty composer.
