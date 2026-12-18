# Selene pool protocol 2: state machines

Companion to [`selene.proto`](../selene/proto/selene.proto), which is normative for wire
messages and fields. This specification defines allowed transitions, ownership, and physical
fencing before memory reuse. `selene-manager/` implements the manager side; `flare-selene`
(`selene/src/pool/`) implements the instance side.

## Axioms

- **Ordering & identity.** `Hello` is stateless unary; all other control traffic rides one
  bidirectional `Session` stream per instance and scope (plus peer `Rank` streams in Section 13),
  whose order is total. `manager_incarnation` is random nonzero 64-bit per manager start;
  `session_incarnation` is a manager counter. `instance_id` is stable across restarts
  (BLAKE2b-128 of pool name, model identity, layout fingerprint, sorted GPU UUIDs);
  `process_nonce` is random per process and constant across reconnects.
- **Encryption & host proof.** Clients declare connection mode upfront
  ([`README.md#network-and-rdma`](README.md#network-and-rdma)); TCP clients require exact
  `Hello.encryption` match (TLS managers omit RDMA from `data_transports`), while Unix-socket
  clients accept either mode. `shared_memory` is granted only on a Unix socket with matching
  uid/gid and watchable exit (nonzero pid or `SO_PEERPIDFD` on Linux 6.5+); other sessions use
  `DATA_CHANNEL` only.
- **Keys, checksums, & admission.** Index entries are unpinned hints; claims run after admission
  in `PooledStore::fetch` (`selene/src/pool/store.rs`) and validate/pin by scoped prefix key.
  `COPIED` requires requester-verified exact coverage; all other terminal states are `FAILED`.
  DRAM/NVMe sources serve persisted checksums (NVMe restores stream into staging without arena
  load, so requester verification is sole check); GPU sources hash bytes as copied. Copy costs
  use requester rolling per-level bandwidth; export slots (default 2) are per instance
  (quarantined exports keep their slot); GPU headroom is counterfactual under Flare's eviction
  and reservation arithmetic.
- **Monotonic IDs & cross-session fences.** Claim and put IDs increase strictly per
  `(instance_id, process_nonce)` (reuse fails `INVALID_CLAIM` / `PutRefused{INVALID}`).
  Fence-class messages (`FenceAck`, `ExportEnd`, `WindowReleased`, `ClaimRelease`) resolve by
  `(instance_id, process_nonce, id)` on any active session of the same process, never across a
  different `process_nonce`. Each ack clears only its sender's obligations.

## 1. Roles, identity, and scope

Each instance acts as SOURCE, REQUESTER, and WRITER on one session. Scope is
`(pool_name, model_identity, layout_fingerprint, geometry)` (`pool_name` from `Hello`; model and
geometry from `OpenSession`), isolating indices and claims per `scope_id` (cross-scope references
answer `UNKNOWN_SOURCE`; rank geometry keeps TP widths separate). Every post-open message carries
`Header{manager_incarnation, session_incarnation}`: wrong `manager_incarnation` drops; wrong
`session_incarnation` closes the stream (`SessionClosing{CLOSING_STALE_SESSION}`), except for
cross-session fence-class messages from the same `process_nonce`.

## 2. Session lifecycle

```
client                                         manager
  | Hello{protocol} ------------------------------>|
  |<---- HelloReply{status, incarnation M, encryption, readiness, limits, shm?}
  |  check: status ok, encryption == connected_with
  | Session stream open                            |
  | OpenSession{M, instance_id, scope, slots} ---->|
  |<---- SessionOpened{S, scope_id, slots}
  |  check: scope_id equal
  | ResyncBegin / Chunk* / End (may be empty) ---->|   applies hints live
  |<---- ResyncAck
  | NoticeBatch ... ------------------------------>|
  | Lookup / Claim / Put at any time after open (when READY)
```

- `STALE_MANAGER`: manager restarted between `Hello` and `OpenSession`; redo `Hello`.
- `SHUTTING_DOWN`: returned while the manager is draining/shutting down or when fail-closed
  shared-memory holder registration cannot persist (clients retry).
- **Supersession.** A second `Session` for an active `instance_id` supersedes the older
  incarnation (`SessionClosing{CLOSING_SUPERSEDED}`), drops old hints immediately (`STALE_SOURCE`),
  and treats the old stream as lost (Section 8.5). Same `process_nonce` is a reconnect (old fence
  messages remain valid); different `process_nonce` is another process (old process is fenced,
  nothing it attested is accepted, windows stay quarantined until confirmed exit).
- **`Goodbye{quiesced=true}`** clears only this process's obligations (opposite-party windows
  still wait, Section 7.2); any other close is a disconnect. Sources send `ExportEnd` for every
  export first (a quarantined export keeps its pin and forces `quiesced=false`). Reconnect uses
  100 ms doubling to 1 s (at most one `Hello` in flight); disconnected clients stay in
  `PoolStatus::Local` (`selene/src/pool/shared.rs`).

## 3. Index hints and resync

Sessions announce GPU, DRAM, and NVMe holdings via ordered `NoticeBatch` messages. Snapshots
(`ResyncBegin`, bounded `ResyncChunk`s, `ResyncEnd`) clear prior hints at `ResyncBegin` (or a
repeated `ResyncBegin`), apply chunks live (concurrent lookups may see partial snapshots and
miss), and ack at `ResyncEnd`; session loss or supersession removes all hints. The client
snapshots holdings and clears its unsent queue under one lock so later deltas follow the final
chunk; queue overflow or lost GPU eviction notices schedule another snapshot without blocking the
worker. Stream order is total: no sequence numbers, delta buffers, watermarks, or timeouts exist.

## 4. Lookup

Lookup supplies aligned history boundary keys (capped), `before_tokens`, and `resident_tokens`.
The manager answers from its index only (never contacting sources). For each row-bearing
candidate endpoint `E`:

1. Skip the requester's own instance and unreachable or zero-slot sources (busy sources remain
   eligible).
2. Assign initial copy level from endpoint tier and host relation: neighbour GPU = 2, neighbour
   or same-host-manager DRAM = 3, neighbour or same-host-manager NVMe = 4, remote manager (DRAM
   or NVMe) = 5; candidate `tier` stays the endpoint's tier.
3. With exact `begin = resident_tokens` and physical start `floor(begin / page_tokens)`, walk
   parents from `E` to the covering node, requiring a contiguous chain. Manager chains may mix
   DRAM and NVMe (same-host manager uses level 4 if any read record needs NVMe, else 3); instance
   chains must stay in one tier.
4. Drop candidates supplying neither pages nor a row past `begin` (zero-page row-only tails
   qualify); order by longest match, fixed copy level, then stable source ID, capped at
   `max_candidates` and `max_chain_nodes`.

Replies are `LOOKUP_OK`, `LOOKUP_NOT_READY` (`retry_after_ms`), `LOOKUP_OVERLOADED` (immediate
when `max_concurrent_lookups` wait), or `LOOKUP_INVALID`. Any non-OK reply, timeout, or session
loss yields no pool candidates. On `LOOKUP_OK`, the client verifies every node with
`history.key_at` and drops mismatches. Lookup reserves no export slot (transient `SOURCE_LIMIT`
retries within the restore deadline); pending host writes are not announced as ready, though a
GPU holding may be offered while its host copy runs.

## 5. The claim state machine

The manager maintains one record per `(instance_id, process_nonce, claim_id)` mutated solely by
its single claim actor task. Fence records survive until every party that could touch the
claim's memory has drained or exited; replay tracking uses a separate per-`(instance, process)`
high-water mark dropped only after process exit and final fence removal.

```
                      Claim
 (none) ---------------------------> REQUESTED
   |  immediate refusal: NOT_READY, REGIONS_HELD, RANKS_DETACHED, CLAIM_LIMIT,
   |  SOURCE_LIMIT, UNKNOWN_SOURCE, STALE_SOURCE, INVALID_CLAIM, CHAIN_GAP,
   |  NO_WINDOWS  ==> FAILED (ClaimTerminal, fence_required=false)

 REQUESTED --pin held, grant sent--> GRANTED
 GRANTED --exact CopyResult COPY_OK--> COPIED
 any non-terminal --> FAILED (refusal, loss, cancel, copy error, deadline, no-progress)
```

The first terminal transition (`COPIED` or `FAILED`) wins and is final; later events only drive
idempotent replies and fence accounting. Terminal entry runs in order: (1) record state/reason,
(2) send `ClaimTerminal` once, (3) send `ExportCancel` if the export has not ended, (4) stop any
data channel, and (5) start fencing (Section 7). `COPIED` requires requester `CopyResult{COPY_OK}`
plus **exact coverage** (every granted page and row once, no gaps/duplicates; for streamed claims,
after the last window is issued; on the data channel, after `total_pages` and the row); mismatch
becomes `FAILED{COPY_ERROR}`. Manager-store claims acquire their store reference inline during
`Claim` with identical wire refusals on eviction.

### Message flow, normal GPU export (shared windows, retained)

```
requester          manager                    source (model worker via poll)
 Claim ---------->|  checks; reserve retained staging for whole export
                  |  (unavailable: FAILED NO_WINDOWS at once); REQUESTED
                  | ExportRequest{reserved_bytes}->| poll -> worker:
                  |                                |   revalidate chain, headroom, pin; size <= reserved
                  |<------------------ PinAck PINNED{records}
                  | pin held; allocate windows
 <--ClaimGranted--|  GRANTED (hold active)
                  | ExportFill{windows} ---------->| D2H into windows (lowest-priority stream)
                  |<------------ WindowFilled{i, xxh3} (after D2H drained)
 <--WindowReady---|  GRANTED
 H2D from window i
 WindowReleased-->|  (after H2D drained)
                  |<------------ ExportEnd{EXPORT_COMPLETE, DRAINED} (unpinned after last fill)
 CopyResult OK -->|  COPIED
 <-ClaimTerminal--|  fence_required
 FenceAck DRAINED>|  windows freed once source also ended
```

### Race: cancellation crosses the pin acknowledgment

```
requester     manager                     source
 Claim ------>| REQUESTED, ExportRequest ->| queued in poll
 ClaimRelease>| FAILED{CANCELLED}
 <ClaimTerminal| ExportCancel ------------>|
              |                            | case A: not started -> drop,
              |                            |   PinAck REFUSED{CANCELLED}, no ExportEnd
              |<--- PinAck PINNED (crossed)| case B: pin done, ack sent before cancel
              | late pin: terminal claim   |   -> manager re-sends ExportCancel; source
              | ExportCancel (idempotent)->|   drains copies, unpins, ExportEnd{EXPORT_RELEASED}
              |<------------ ExportEnd ----|
              | export slot freed          | case C: cancel between pin and ack
              |                            |   -> unpin, PinAck REFUSED{CANCELLED}
```

Source rule: emit exactly one `PinAck` per `ExportRequest`, and if `PINNED`, one `ExportEnd`
later. The manager frees the export slot on `PinAck REFUSED`, `ExportEnd`, or session loss while
`Requested` (never on its own terminal transition); a stalled source that sent `PINNED` before
session loss releases its pin on resume/drain. A `PINNED` ack for a terminal claim never grants.

### Race: late grant

On `ClaimGranted` or `WindowReady` for a released, cancelled, or unknown claim, the requester
never touches the windows and answers any subsequent `ClaimTerminal{fence_required=true}` with
`FenceAck{DRAINED}` immediately (or after draining a started copy). Restarted requesters carry a
new `process_nonce`, so old claims fail `REQUESTER_LOST` (Section 8.3).

### Idempotency

| Message | Duplicate or late arrival |
|---|---|
| `Claim` with reused id | refused `INVALID_CLAIM` |
| `ClaimRelease` | no-op once terminal; unknown id answers `ClaimTerminal{FAILED, UNKNOWN_CLAIM}` |
| `WindowReleased` | each `(claim, index)` returns its credit once |
| `CopyResult` | first counts; later ignored |
| `FenceAck`, `ExportEnd` | first per `(claim, party)` counts |
| `PinAck` | accepted only while export is `Requested`; `PINNED` on terminal claim triggers `ExportCancel`; ignored after session loss ends unanswered export |
| `ExportCancel` | idempotent; unknown export answers `ExportEnd{EXPORT_RELEASED, DRAINED}` |
| `NoticeBatch`, `PutCancel` | notices applied in stream order; `PutCancel` is idempotent |

No message promises exactly-once delivery across process death; timeouts recover every state.

## 6. Export on the source

The client I/O thread refuses `ExportRequest` on stale session (`STALE_SOURCE`) or when closed,
out of memory, or at its export-slot limit (`SOURCE_BUSY`; manager pre-check returns
`SOURCE_LIMIT`). Remaining requests route by tier:

- **GPU tier:** `poll` delivers `StoreEvent::ExportRequested` to the worker (`serve_export` in
  `helios/src/server/runtime.rs`), which atomically (1) resolves the ready checkpoint
  (`NOT_FOUND`), (2) verifies contiguous chain/row from `floor(begin_tokens / page_tokens)`
  (`CHAIN_GAP`), (3) checks counterfactual headroom (`RequestScheduler::export_fits`,
  `NO_HEADROOM`), and (4) calls `pin_checkpoint`. The client then verifies
  `chain_bytes <= reserved_bytes`, unpinning and refusing `NO_WINDOWS` if oversize.
- **Host tiers (DRAM, NVMe):** `PooledStore::poll` calls `TierStore::pin_export` (no scheduler
  event or headroom check); host copy threads fill windows with persisted checksums.

A GPU export gets all windows in one `ExportFill` from pre-reserved staging, runs D2H on the
lowest-priority copy stream, sends `WindowFilled` after drain, and unpins on last fill,
`ExportCancel`, session loss, or fill error before `ExportEnd{DRAINED}` (submitted DMAs always
drain first). Unprovable drain emits `ExportEnd{QUARANTINED}` and **keeps both GPU pin and
export slot** until process exit. After session loss, the source drains, unpins locally, and
reports `ExportEnd` on reconnect. A TCP source dials `ExportRequest.channel` after `PINNED` and
pushes windows via `GRANT`/`FILLED` (Section 7.5, no `ExportFill`/`WindowFilled`); its pin
releases on local drain while manager handler exit fences manager staging.

## 7. Copy, ownership, and fencing

### 7.1 Logical invalidation and physical fencing

**Logical invalidation** halts new work and rejects stale messages (new `session_incarnation`,
terminal claim, `ExportCancel`) without proving running DMA/I/O stopped. **Physical fencing**
gates memory reuse: windows, staging, GPU pins, and registered regions return only once every
party that could touch them (requester, source, manager handler) is `DRAINED` or confirmed
exited; each ack clears only its sender's obligations.

### 7.2 Window ownership

```
FREE --ExportFill--> SOURCE_WRITE --WindowFilled(OK)--> REQUESTER_READ --WindowReleased--> FREE
        (manager)       (source)       (source drained)    (requester)     (requester drained)
```

Manager-store DRAM serves immutable `ARENA` aliases with no `SOURCE_WRITE` phase; NVMe reads
into `STAGING` first. Windows reclaim individually on terminal transition:

| State when claim ends | Reclaimed after |
|---|---|
| `SOURCE_WRITE` | source `ExportEnd{DRAINED}` (requester never read it) |
| `REQUESTER_READ` | requester `FenceAck{DRAINED}` (source drained at `WindowFilled`) |
| `SOURCE_WRITE` / `REQUESTER_READ` with `QUARANTINED` | owning process exit, or manager exit |
| either, with `Goodbye{quiesced}` from one party | opposite party's acknowledgment (`Goodbye` clears only sender) |

### 7.3 Drain requirements per medium

| Medium | Party | Drained when | Failure |
|---|---|---|---|
| CUDA (D2H, H2D, GPU pin) | requester or source | copy stream/event covering every submitted copy completed on every rank, including partial failures (`PageCopier` contract) | quarantine |
| Disk (NVMe read/write) | manager | all submitted I/O completions reaped | quarantine |
| TCP data channel | both ends | data handler task exited and socket shut down | quarantine |
| RDMA data channel | both ends | queue pair moved to error state and destroyed (`shared::rdma::Qp::close`) | quarantine |
| Exited local process | requester or source | manager confirms process exit via pidfd | quarantine until exit |

### 7.4 Quarantine

When drain cannot be proved (explicit `QUARANTINED` or live-process disconnect without fencing),
windows remain out of service until confirmed process exit (or manager exit for remote peers).
Visible local pids (`SO_PEERCRED`) use `pidfd_open`; cross-PID-namespace peers (pid 0) use the
`SO_PEERPIDFD` descriptor captured on Unix accept (`selene-manager/src/local.rs`). Socket EOF
never proves exit; pidfd readability proves full exit. Quarantined bytes appear in
`selene_pool_quarantined_bytes`; nothing waits for quarantined memory (`NO_WINDOWS` fails
immediately). On the client, an undrained registration stays mapped (`HostRegistrar`), and an
undrained GPU pin never emits `ExportEnded`, stopping the worker rather than reusing live memory
(`HostStore::poll` contract in `selene/src/store.rs`).

### 7.5 Data channel (other hosts)

`ClaimGranted.channel` replaces shared windows: one connection per transfer (TLS if enabled),
32-byte single-use token, and little-endian frames in
[`selene/src/shared/frame.rs`](../selene/src/shared/frame.rs). On the stream carrier, payloads
follow frames in index order; on experimental RDMA, the manager executes one-sided WRITEs into
instance-credited staging slots (`CREDIT`) before sending `WINDOW` or `PACKED_WINDOW` (puts and
rank legs use TCP). Receivers verify checksums and exact coverage before `COPY_OK` (after `END`).
For `PutBegin.packed`, the manager allocates compressed v4 extents directly, verifies unit
checksums on ingest, and flushes verbatim. Manager handler exit (socket shutdown; RDMA QP
error+destroy) fences manager windows; draining handlers count in `selene_pool_quarantined_bytes`.

**Relay.** When either party lacks shared memory, the manager relays windows through staging
across independent source and requester legs (shared windows or data channel):

- *Source leg:* manager binds `ExportRequest.channel`; source connects after `PINNED`, receives
  `GRANT`s (pre-reserved staging for GPU; credits otherwise), and sends `FILLED` + payload with
  persisted (host) or freshly hashed (GPU) checksums. Plan mismatches fail the claim.
- *Requester leg & verdict:* filled windows forward as `WindowReady` or channel `WINDOW` (`END`
  sent by manager). Early source disconnect fails `SOURCE_LOST`; early requester disconnect fails
  `COPY_ERROR` and sends `ExportCancel`. Each channel leg's handler exit fences its manager
  windows (no timer release). Relayed candidates keep their source tier level.

### 7.6 Flare's view

Helios sees `Fetched` only after `flare-selene` aggregates all per-part H2D completions across
every rank, including on failure; failed-ticket reclamation runs only afterward.

## 8. Failure and restart

### 8.1 Manager death (seen from an instance)

On stream error, EOF, `SessionClosing`, or changed `manager_incarnation`, the client: (1) enters
`Local` state and completes in-flight lookups empty, (2) fails active claims locally, (3) drains
all CUDA/transport accesses via `PageCopier`, (4) releases export pins and host references
(quarantining undrained ones) while keeping startup shared regions mapped and registered,
(5) continues on local tiers (pending puts stay local under LRU), and (6) reconnects with
backoff. Opening a new session asserts step 3 finished; changed `regions_generation` disables the
pool until restart (Section 8.6).

### 8.2 Manager restart

Live sessions, claims, exports, windows, and in-flight puts vanish. The manager picks a fresh
`manager_incarnation` and serves once NVMe recovery completes (DRAM-only records are lost;
complete on-disk chains recover; un-written `Stored` records fall back to peers or recompute).
Late `ClaimRelease`/`FenceAck`/`ExportEnd` for vanished IDs answer `UNKNOWN_CLAIM` or are
ignored. Reused region files stay held for previous-run holders (Section 8.6).

### 8.3 Requester restart

A restarted process keeps `instance_id` with a fresh `process_nonce` and counters. On
supersession or stream end, the manager: (1) fails its claims `REQUESTER_LOST` and sends
`ExportCancel`, (2) quarantines `REQUESTER_READ` and put windows until old exit (immediate on
`SIGKILL`), and (3) removes old entries until the new snapshot arrives. The new process attests
nothing for the old one.

### 8.4 Source death

On stream end or exit, the manager: (1) removes the source's entries immediately, (2) fails
nonterminal claims `SOURCE_LOST` and ends unanswered `Requested` exports (including on terminal
claims), freeing their slots, (3) quarantines `SOURCE_WRITE` windows until exit (`REQUESTER_READ`
windows follow the requester's fence), and (4) relies on requester all-or-nothing discard. After
a stream blip, reconnecting with the same `process_nonce` delivers `ExportEnd` and releases
quarantine. Holds protect against eviction only, never source death.

### 8.5 Session loss summary

Source session loss closes unanswered `Requested` exports (no windows issued). Shared-memory
pinned exports keep drain/quarantine rules; channel-source exports end with the session because
manager handler exit fences their windows. Terminal claims keep their original reason.

| Event | Claims as requester | Claims as source | Entries | Windows |
|---|---|---|---|---|
| Stream ends, process gone | `REQUESTER_LOST` | `SOURCE_LOST` | removed | reclaimed (exit confirmed) |
| Stream ends, process alive | `REQUESTER_LOST` | `SOURCE_LOST` | removed | quarantined until fence on new session or exit |
| Superseded, same `process_nonce` | `REQUESTER_LOST` | `SOURCE_LOST` | removed; new snapshot applies live | as above; old fence acks accepted on new session |
| Superseded, new `process_nonce` | `REQUESTER_LOST` | `SOURCE_LOST` | removed; new snapshot applies live | quarantined until old exit; new process attests nothing |
| Manager restart | all dead | all dead | gone | reused region files held under 8.6 (60 s pid-zero bound) |

### 8.6 Persistent shared regions

Because instances CUDA-register host memory only at startup, `arena` and `staging` persist as
fixed files under `/dev/shm/selene/<name>-<socket_hash>`, guarded by a per-name lock beside the
region directories.

**Reuse.** After acquiring the lock, startup reuses both files when both are regular files owned
by this user with exact configured sizes and readable `generation` (preserving paths, inodes,
offsets, and `SharedMemory.regions_generation`). Definite mismatches (first start, changed sizes,
missing/truncated file) recreate both with a fresh nonzero generation and log that running
instances must restart; symlinks, foreign ownership, or unexpected I/O errors (retrying
interrupted `fallocate`) fail startup without deleting anything. Unfinished `generation.tmp`,
`holders.tmp`, and `last-shutdown.tmp` are removed. Clients reuse registrations across reconnects
only when generation, paths, and sizes match; otherwise they disable the pool until restarted.

**Safety proof.** To prevent old accesses from aliasing new allocations across restarts, the
manager persists visible-pid `(pid, start_time, pidns=<dev>:<ino>, nonce=<32-hex>)` and pid-zero
`process_nonce` entries for shared-memory sessions and rank agents in `holders` (kept across
crashes and across clean stops for any process with pending or quarantined shared windows,
including unfenced requesters; any malformed row in `holders` fails startup closed before
overwriting the file or exposing reused regions). On reuse, the manager holds both regions out of
service (answering claims `REGIONS_HELD`; requesters retry after 250 ms) until every recorded
holder clears: same-namespace visible-pid holders release on `pidfd` exit, verified PID
replacement, or reconnect from that same PID (no time limit if unwatchable; a different PID
presenting the same nonce cannot clear a same-namespace visible holder); cross-namespace
visible-pid rows hold up to 60 s (`PID_ZERO_HOLD`) unless settled earlier by nonce reconnect;
legacy 2-field rows without a PID namespace tag hold for at least 60 s plus an unbounded local
watch whenever local identity is not disproved at startup (without re-tagging to the current PID
namespace on rewrite); pid-zero holders (separate PID namespace, whose pidfd does not survive
restart) release on `process_nonce` reconnect or 60 s after manager startup (`PID_ZERO_HOLD`),
logging released nonce prefixes on expiry. Same-namespace visible-PID settlement on reconnect
applies to shared-memory opens and `shm_capable` rank attachments. Each shared-memory exit watch
is bound to the verified OS process (visible peers by `SO_PEERPIDFD` when available, otherwise by
PID and start time; PID-zero peers by `pidfs` `(st_dev, st_ino)` on Linux 6.9+). Every
reattachment to a live watched process key requires proof of the same OS process, including
channel-only session opens and rank attachments. Confirmed mismatches fail terminally with
`INVALID_SCOPE` / `RANK_BAD_RANK`; on Linux 6.5-6.8 without `pidfs`, an unprovable PID-zero
reattachment also fails terminally rather than sharing fence authority. Retained channel-only
store links upgrade in place only for the same namespace when attaching in shared-memory mode;
namespace mismatches fail terminally, and manager restores verify the expected scope namespace
before reusing any retained link. Reconnecting clients have finished step 3 of Section 8.1,
`manager_incarnation`
rejects stale submissions, and live clients drain on session loss even without reconnecting;
`PID_ZERO_HOLD` bounds dead-client lockup assuming drain finishes within 60 s (it is not exit
proof). Unrecorded processes and recreated files need no hold; once cleared, allocators start
fresh.

## 9. Single-source restores

Restores pick one source (longest match, closest level, stable source ID) for all
`floor(endpoint / page_tokens) - floor(resident / page_tokens)` missing pages (zero-page
row-only tails allowed) plus the endpoint row; local and pool prefixes never stitch
(Sections 4–5). One post-admission claim verifies all checksums; failure drains copies, reports
one failed `Fetched`, and may try an equivalent local copy without replanning other pool sources.

## 10. Limits

Normative limit fields and defaults live in [`selene.proto`](../selene/proto/selene.proto)
(`Limits`, returned in `Hello`) and [`selene/src/shared/limits.rs`](../selene/src/shared/limits.rs)
(`Limits::default()`; no CLI overrides outside `test-support`). Limits do not scale with
concurrency, and exports use the lowest-priority copy stream. Stored chains cap at 2,048 records
(half of `MAX_CHAIN_NODES = 4,096`): at >= 2,048 records, a row-bearing put starts a new root
while a page-only put fails `INVALID` (`page-only put has no held ancestor it can link to`).
Requesters retry `SOURCE_LIMIT` and `REGIONS_HELD` after 250 ms within the restore deadline,
fall back to an equivalent local copy or recompute on other refusals, and skip a source returning
`NO_HEADROOM` for 1 s.

## 11. Put (spill into the manager's store)

```
writer                          manager
 PutBegin{put_id, key, ...} --->| validate, budget
 <------ PutAccept{first_page, parent, record_bytes, channel?}
 <------ PutGrant{window i}     | at most window_credits unfilled
 write window, drain
 PutFilled{i, xxh3} ----------->| verified by manager
 ...
 PutCommit{metadata} ---------->|
 <------ Stored{bytes}          | indexed and servable; writer may drop local copy
 or  <-- PutRefused{reason}     | PRESENT is success; others follow pressure policy
```

- **Cancel and fencing.** `PutCancel` is valid only before `PutCommit`; unfilled windows remain
  leased until `FenceAck{put_id}` or exit. `PutGrant` page indices are relative to the record's
  first page (`PutAccept.first_page` is chain-relative) across all writers and rank agents.
- **Ancestor linking.** `PutBegin.ancestor_keys` lists up to `MAX_CHAIN_NODES` (4,096) strictly
  descending offered GPU ancestors (nearer offered ancestors before each local parent, ending
  with the root's). The manager links under the first ready held ancestor (including page-only)
  with `first_page` at its end page, or picks a complete root (`first_page = 0`) if none is
  held, the chosen ancestor's chain has >= 2,048 records, or arena pressure demands a root. An
  empty list uses ready `published_parent` alone.
- **Capture roles and row omission.** `PutBegin.capture_role`, `child_paths`, `next_child`, and
  `descendant_row` supply per-put topology hints (only `capture_role` persists). `Message`,
  `Anchor`, roots, and forks (while a writer holds the row) keep rows; single-child interior
  `Endpoint` rows omit when `descendant_row` is set, and `Endpoint` tips omit when a row-bearing
  ancestor covers the same completed-page count (a covered child never drops its parent's row).
  Writers verify `PutAccept.record_bytes` against row-bearing/page-only layouts before rank
  transfers. Arena-only `Endpoint` ancestors may release former tip rows once a covering child
  commits and active claims drain; under disk pressure, a durable interior `Endpoint` compacts
  when its sole child holds a durable row.
- **Page-only puts and upgrades.** Explicit `row = false` requires a held parent below the
  2,048-record limit (missing or depth-limited -> `INVALID`; arena root fallback -> `BUDGET`;
  zero new pages and no row -> `PRESENT`). Rowless re-puts at a held key return `PRESENT`; a
  writer holding a newly protected row upgrades a held page-only record in place.
  `PutAccept.capture_role` encodes into header flag bits 8–9 (`0` identifies peers without role
  support and preserves their rows until rewritten; managers preserve known roles across such
  commits).
- **Conflict wait.** Puts conflicting on a key or replacing a pinned/disk-busy record wait up to
  5 s (`selene_put_inflight_waits_total`, `selene_put_inflight_wait_max_seconds`), resetting on
  a subsequent distinct conflict and excluding arena write-back wait. Expiry returns `INFLIGHT`
  (`selene_put_inflight_expired_total`); own-connection pins return `INFLIGHT` immediately.
- **Pressure policy and validation.** DRAM handoff runs root-first. Ancestor `INVALID`/`OVERSIZE`
  falls back to leaf-only; `BUDGET`/`INFLIGHT` retry once (50 ms) before the same fallback; leaf
  exhaustion or leaf-only refusal drops the leaf, keeping shared forks intact. With `--root`,
  unpromoted zero-hit leaves and clean durable arena copies reclaim in RAM without NVMe writes,
  dirty evictions flush promoted undurable ancestors first, records exceeding arena stream
  through staging, and full/pinned storage returns `BUDGET`. `PutCommit`
  is validated against geometry, scope, parent, `first_page`, length, and manager-verified
  checksums (`INVALID` on mismatch); `Stored` means servable (arena puts ack before write-back).

## 12. Manager implementation notes

`selene-manager` embeds `store::Store` in-process (pool protocol is the sole wire service).
Queued lookups drain up to 64 per pass on idle and on the 10 ms tick (bursts past
`max_concurrent_lookups` answer `LOOKUP_OVERLOADED` at once). Remote sessions open pid-0 store
connections; `DATA_CHANNEL` without `--listen` fails `INVALID_CLAIM` / `PutRefused{INVALID}`.
Only committed NVMe records and shared-region files (`generation`, `holders`) persist across
restart. See [`README.md#network-and-rdma`](README.md#network-and-rdma) for listeners, TLS, and
RDMA.

## 13. Multi-process instances: rank agents

When tensor-parallel ranks run as separate processes, rank 0 opens the sole `Session`
(`rank_secret` set, `ranks.len() >= 2`) and peers attach via `Rank` streams, moving only their
slices (`flare_selene::shared::SliceLayout` in `selene/src/shared/slice.rs`). Rested records are
ordinary composite records shared with single-process instances of the same shape.
`RankAttached.mode` is `RANK_SHARED` (agent on manager host and rank 0 in shared memory) or
`RANK_CHANNEL` (per-transfer stream data channel in `rank_channels`, Section 7.5 framing).
Losing the persistent `RankLink` between rank 0 and a peer disables the pool for the whole
instance (quarantining open transfers on that rank while draining submitted copies).

- **13.1 Attachment.** `RankAttach` checks manager incarnation (`RANK_STALE_MANAGER`), live
  rank-0 session matching `(instance_id, rank0_nonce)` (`RANK_NO_SESSION`), constant-time
  `rank_secret` (`RANK_BAD_SECRET`), rank index (`RANK_BAD_RANK`), and data listener for channel
  agents (`RANK_NO_DATA_LISTENER`). Operations refuse `RANKS_DETACHED` (`PUT_NOT_READY`) unless
  all ranks `1..W-1` are attached and non-draining. Re-attachment supersedes the live agent
  (leaving it drain-only); same-process rank-0 reconnects keep agents, while new-process
  supersession drops them.
- **13.2 Identity and fencing.** Obligations key on `(instance_id, agent_nonce)`, never rank
  number; replacements inherit nothing. Only the agent's own `RankFence{DRAINED}`,
  `RankGoodbye{quiesced}`, or process exit discharges it. Manager handler exit fences manager
  channel memory only; peer GPU drain is proved by the peer's `Done` over `RankLink`.
- **13.3 Drain-only attachments.** On rank-0 session end, open agents become drain-only (fencing
  and goodbye allowed, no grants; new attachments require live rank 0). Shared-window obligations
  survive stream loss until exit (and across manager restart via Section 8.6 `holders`).
- **13.4 Windows and checksums.** Sources supply per-rank slice checksums (`RankSums`); each
  accessor votes once (bitmask). An off-actor multi-threaded **assembly pass** verifies slice
  checksums and computes whole stored checksums (for single-process requesters or puts), or the
  reverse for multi-process requesters. Windows free only after assembly finishes and all
  readers report; early exact `CopyResult{COPY_OK}` latches until all legs finish, and put
  commits store manager-computed checksums.
- **13.5 RDMA.** Experimental RDMA carries unsliced claim windows only as signalled WRITEs; rank
  legs and puts always use TCP.

## 14. Opaque checkpoint envelopes (revision 4)

`OpenSession.codec` / `SessionOpened.codec` and `RankAttach.codec` / `RankAttached.codec`
negotiate revision 4 and up to 64 sorted 32-byte receive-profile digests (absent acknowledgment
means raw-only). All ranks of a multi-process instance must offer identical capabilities
(mismatches refuse before superseding the live rank). Packed negotiation and transfers apply to both
single-process sessions (`rank_secret` empty, process world size 1, including single-host
`TP >= 2`) and multi-process sessions (`rank_secret` non-empty, world size > 1). Multi-process
sessions validate identical offered capabilities across `OpenSession`, `RankAttach`, and
reconnect, negotiate matching `SessionOpened.codec` and `RankAttached.codec`, and support
world-wide `PutBegin.packed`, packed lookup/claims, and packed peer host-tier exports.

Instance holdings may be raw or packed and `PutBegin.packed` supplies world-wide pre-encoded
units (`PutAccept.packed` confirms). Lookup and claim require the receiver to advertise every
packed profile in the chain; `Record.packed` and `WindowSpec.packed` order units by absolute
page index and stored rank, then endpoint row ranks, with replica destinations. Literals carry
XXH3; packets carry profile digest plus stored and original CRC-32/IEEE. Unsliced
single-process inbound packed claims use shared memory, TCP `PACKED_WINDOW` (tag 8), or
credited RDMA slots (Section 13.5: RDMA carries unsliced claims only), while sliced
multi-process rank legs (inbound claims, outbound puts, and peer host-tier exports) use shared
memory or per-rank TCP streams with each rank writing only its own disjoint units
(`stored_rank == rank`), while GPU-tier exports remain raw; windows hold whole pages or an
indivisible row until fenced. Readers validate manifests against the pinned
selection, verify stored CRC before decode, and verify original CRC before publish.

Revision-4 header offsets, protobuf directory layout, and framing live in
[`selene/src/shared/packed.rs`](../selene/src/shared/packed.rs) and
[`selene/src/shared/record.rs`](../selene/src/shared/record.rs) (bounds: 2 MiB directory,
16,384 units, 64 ranks; checked prefix-sum offsets; immutable directory even after row-offset
compaction truncation, where EOF past pages but short of the row means page-only and EOF inside
pages or directory is invalid; refill publishes a replacement record).

### Lossless packet format

Each packet encodes one rank's block-padded share of a page or continuation row. Wire headers,
chunk/frame directories, and Revision 1 field encoding IDs and block sizes are defined in
[`selene/src/shared/codec.rs`](../selene/src/shared/codec.rs),
[`selene/src/shared/gpu_codec.rs`](../selene/src/shared/gpu_codec.rs), and
[`selene/src/shared/codec_layout.rs`](../selene/src/shared/codec_layout.rs):

- **`ZKV1/v1/64-pivots` (CPU):** up to four 128 × 128 binary32 matrices per frame use a
  bit-exact 64-pivot low-rank predictor, 4-lane residual low-bit packing, and Zstandard on
  residual bit-widths; non-matrix fields chunk up to 64 KiB with byte-lane or value/scale
  split-shuffle plus Zstandard; non-shrinking frames store literally (bit 31 set).
- **`GKV1/v2/64-pivots-rans32` (GPU):** same field transforms and 64-pivot predictor, coalesced
  into 64 KiB chunks compressed with 32-way warp-interleaved 12-bit static rANS (RLE, sparse,
  dense, or literal fallback with bit 31 set).

Both `cpu` and `gpu` modes decode both formats, validate all headers and lengths before decode,
and verify stored and original CRC-32/IEEE before publishing restored bytes.
