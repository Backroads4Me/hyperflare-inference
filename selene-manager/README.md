# selene-manager

The Selene manager (binary `selene`) is a Linux, CPU-only service that lets Flare instances
share KV-cache records. Instances announce their holdings; the manager answers lookups from that
index, brokers every copy without moving KV payload bytes through control messages, keeps its
own DRAM arena and optional local NVMe store, and owns the shared-memory windows used for local
copies. It never accesses GPU memory, requires no CUDA libraries, and holds no prompt or
document content in its index.

The wire protocol is `selene.v2` ([`selene.proto`](../selene/proto/selene.proto)); state
machines, refusal semantics, and fencing proofs live in [PROTOCOL.md](PROTOCOL.md).
Instance-side host retention, copy-at-publish, eviction cascade, and opt-in shutdown drain are
specified in [prefix-cache-offload.md](../docs/prefix-cache-offload.md#215-sharing-through-a-pool).

## Deployment invariants

- **One manager per pool, never behind a load balancer.** Sessions, announced index entries,
  in-flight claims, and granted windows live in one manager process. There is no
  manager-to-manager protocol; a load balancer splits the pool or breaks in-flight claims.
- **Exclusive local NVMe root.** `--root` takes an exclusive `flock` on the directory and
  requires a local filesystem supporting 4,096-byte `O_DIRECT` reads and writes, `io_uring`,
  hard links, rename, and file/directory sync. Do not use a network filesystem, share a root across
  managers, or modify files under a running manager.
- **Same-host identity and shared memory.** Local instances and the manager must share effective
  uid/gid, the socket directory (created `0770` if missing; existing mode/ownership preserved;
  socket `0660`), and `/dev/shm/selene` at identical paths (`--ipc=host` or matching bind
  mounts). Pool `--name` isolates key namespaces, while same-uid processes can read other pools'
  shared-memory files; give each trust boundary its own uid (with distinct `--name`) or host.
- **PID watching and `RemoveIPC`.** On Linux 6.5+, `SO_PEERPIDFD` watches local client exit
  across PID namespaces (`--pid=host` optional); on older kernels, share a PID namespace or
  connect over TCP (`--listen`), else instance startup fails. Run under a system account or set
  `RemoveIPC=no` in `/etc/systemd/logind.conf` so `systemd-logind` cannot delete `/dev/shm`
  files at logout (including containers with that uid). The manager checks region files every
  second and drains and exits with a `RemoveIPC` error if any disappears or is replaced.
- **Multi-process instances.** For tensor-parallel ranks in separate processes, rank 0 opens the
  sole `Session` and peers attach on `Rank` streams, moving only their own slices (shared memory
  when on the manager's host with rank 0 in shared memory, else per-transfer TCP data channels).
  Claims, exports, and puts refuse (`RANKS_DETACHED` / `PUT_NOT_READY`) until every rank
  attaches. Replaced ranks keep their `(instance_id, agent_nonce)` obligations until fenced or
  exited; after rank 0 dies, peers remain attached only to drain. Each peer holds one persistent
  `RankLink` to rank 0 outside the manager, trusted at the execution-rendezvous level.

## Build and deploy

Build on Linux with Rust 1.88 or newer (`Dockerfile` and `Dockerfile.rdma` use Rust `1.94.1`)
and `protoc` on `PATH` (for `flare-selene`'s build script compiling `selene/proto/selene.proto`).
Run from `selene-manager/`:

```sh
cargo build --release --locked
mkdir -p /run/selene /var/lib/selene
target/release/selene \
  --socket /run/selene/pool.sock \
  --root /var/lib/selene \
  --memory 8G --nvme 256G --staging 512M \
  --metrics 127.0.0.1:9108
```

See `selene-manager/src/config.rs::help_text()` (or `selene --help`) for all flags and defaults.
Key constraints: sizes accept binary `K`/`M`/`G`/`T` suffixes; `--memory` (>= 4 KiB) and
`--staging` (>= 8 MiB, default 4 GiB) must be multiples of 4,096 bytes; `--nvme` requires
`--root` (>= 8 KiB with `--root`, `0` without); `--name` is 1–64 ASCII bytes of letters, digits,
`.`, `_`, or `-`; `--socket` is at most 107 bytes; `--listen-data`, paired
`--tls-cert`/`--tls-key`, and `--rdma` require `--listen`; `--max-age DURATION|off` accepts
`ms`, `s`, `m`, `h`, or bare seconds.

Deployment manifests in `deploy/`: `compose.yaml` (single host), `compose-network.yaml` (plus
TLS listeners), `selene.service` (systemd), and `seccomp-io-uring.json` (Docker's default
seccomp plus `io_uring_setup`, `io_uring_enter`, `io_uring_register`; without it `--root` exits
at startup naming `io_uring`). Set a 5-minute stop grace (`--stop-timeout 300`, Compose
`stop_grace_period: 5m`, or `TimeoutStopSec=300s`) above the 270 s shutdown budget:

```sh
docker build -f selene-manager/Dockerfile -t selene .   # from the repository root
docker run --rm --name selene --stop-timeout 300 \
  --user "$(id -u):$(id -g)" --network=host --ipc=host \
  --security-opt seccomp=selene-manager/deploy/seccomp-io-uring.json \
  -v /run/selene:/run/selene -v /var/lib/selene:/var/lib/selene \
  selene --root /var/lib/selene --nvme 256G --memory 8G --metrics 127.0.0.1:9108
```

Start the manager before Flare instances (Compose `depends_on` with a
`test -S /run/selene/pool.sock` healthcheck, or systemd `Requires=selene.service` and
`After=selene.service`). Flare verifies `Hello` before weight loading (`Reach prefix cache pool`),
then attaches and registers shared memory once after weight loading (`STARTUP_WAIT` 30 s for
initial `Hello`, separate 40 s session-opening allowance for single-process and rank-0 sessions,
registration time excluded). Timeout, refusal, registration failure, or budget rejection stops
instance startup.

## Sizing, lifecycle, and recovery

Three independent budgets are shared across all scopes: `--memory` (DRAM arena), `--staging`
(copy windows and NVMe reads), and `--nvme` (durable record ceiling). Arena and staging are
preallocated files under `/dev/shm/selene/<name>-<hash>` (32-hex BLAKE2b digest of the absolute
`--socket` path), so `/dev/shm` must provide at least `--memory + --staging` (Docker's 64 MiB
default is too small). Budgets cover payload and window extents in `/dev/shm`, not total process
RSS; resident record metadata lives in per-record 4096-aligned heap buffers (`AlignedBuffer`)
outside `--memory` accounting.

- **Power-of-two rounding (`--memory` and `--staging`).** Both buddy allocators round each
  allocation up to a power of two, so usable capacity can sit materially below the mapping size.
  Arena-resident records allocate one buddy-rounded payload chunk per window (with sub-4 MiB
  chunks packed at the top of large arenas and `>= 4 MiB` chunks at the bottom). Only puts enter
  `--memory`; NVMe restores stream through `--staging` without populating the arena.
  `selene-manager/src/arena.rs` gates `MADV_HUGEPAGE` on non-blocking Linux THP
  defragmentation. A record whose rounded chunk sum exceeds `--memory` streams directly to NVMe
  (or refuses `OVERSIZE` without `--root`).
- **Load-adaptive NVMe admission and `--memory` sizing.** Records enter the arena unpromoted and
  promote on reuse (`Get` hit) or child extension. When NVMe has headroom (`< 80%` of `--nvme`),
  DRAM overflow flushes normally to NVMe (promoted records first, then unpromoted) so first-turn
  sessions survive short DRAM turnover; once NVMe reaches `>= 80%` capacity, unpromoted zero-hit
  leaves shed directly in RAM with zero NVMe writes, and NVMe capacity eviction reclaims detached
  namespaces and unpromoted records before promoted ones. Size `--memory` to retain active
  turn-to-turn prefixes under peak load so multi-turn sessions promote before arena eviction under
  NVMe pressure.
- **GPU export staging floor.** A GPU export reserves staging for the entire export as one
  power-of-two block before pinning the source (`NO_WINDOWS` if unavailable); host-tier exports
  that do not fit stream with two `window_credits`. Size `--staging` for concurrent exports
  (`export_slots`, default 2 per instance) plus quarantined bytes. One export holds
  `floor((--staging - row_bytes) / page_bytes) * page_tokens` tokens; on the first session of a
  scope, the manager warns once if one export holds fewer than 262,144 tokens, reporting the
  achievable token count and the staging size needed for 262,144 tokens.
- **NVMe restore staging floor.** Each endpoint row is an indivisible window, so `--staging`
  must be at least `next_power_of_two(max(row_bytes, page_bytes))`; otherwise cold NVMe restores
  refuse `NO_WINDOWS` at start and the manager warns with the required minimum. Starting an NVMe
  restore reads metadata for non-arena records in the chain, needing up to ~16 MiB of staging at
  the 2,048-record reroot depth. Normal windows and metadata reads wait for a release when
  staging is full; only a single block exceeding total staging fails `NO_WINDOWS`.
- **Keep `--nvme` larger than `--memory`.** `--nvme` bounds rounded arena extents, padded disk
  files, expected disk sizes of unfinished puts, and two-window staging holds of streamed puts.
  Because DRAM eviction requires NVMe durability, a full `--nvme` budget blocks DRAM eviction
  (`BUDGET`), and any record exceeding `--nvme` fails `OVERSIZE`.
- **NIC aggregate bottleneck.** Every cross-host copy passes through the manager's staging and
  data listener, so the manager host's NIC bounds aggregate cross-host bandwidth across all
  instances and ranks in both directions. Multi-process instances multiply concurrent transfers
  by rank count while moving the same total record bytes; slice/whole checksum assembly runs on
  up to 8 manager threads overlapped with network I/O.

**Startup sequence.** Configuration and TLS validation run before any store resource or listener
opens. Startup then executes in order: pool-name lock (`/dev/shm/selene/<name>.lock`), 4
`io_uring` write-back disk threads (with `--root`), exclusive `flock` on `--root`, read-only
`<root>/.pool-name` check, a 4,096-byte `O_DIRECT` write/read probe on `--root` (removing its
temporary `.selene-odirect-probe-*` file on success or failure, and exiting with
`the filesystem refuses direct I/O (O_DIRECT)` on refusal), per-scope NVMe recovery,
shared-memory open/reuse/reclaim (failing closed on unreadable or malformed `holders`, or
inaccessible `/proc/self/ns/pid`) and clear-on-read of `last-shutdown`, `<root>/.pool-name`
binding, stale socket removal once confirmed unused, and binding the data, metrics, network
(`--listen`), and Unix socket listeners. Because recovery finishes before listeners bind, an
accepting manager is immediately `READY` (state `3`). When reused region files have previous-run
holders, claims return `REGIONS_HELD` until those holders clear (same-namespace visible-pid on
reconnect or observed exit; pid-zero and cross-namespace holders on nonce reconnect or 60 s after
startup; legacy untagged rows for at least 60 s plus an unbounded local watch whenever local
identity is not disproved. Every reattachment to a live watched process key requires proof of
the same OS process, including channel-only opens and rank attachments. Visible peers use
`SO_PEERPIDFD` when available or PID plus start time; PID-zero peers use `pidfs` on Linux 6.9+,
and unprovable reattachments fail terminally on older kernels. See
[PROTOCOL.md 8.6](PROTOCOL.md#86-persistent-shared-regions)).

**Shutdown sequence.** On `SIGTERM` or `SIGINT`, the manager enters draining (`NOT_READY`,
state `4`) and shares one 270 s budget from the stop signal across claim drain and disk flush
(leaving 30 s inside the 5-minute container grace for teardown). It drains in-flight claims,
puts, and connected put/rank fences for up to `min(max_claim_deadline + 2 s, 240 s)` (32 s
default), closes sessions with `SHUTDOWN`, and flushes dirty arena records in remaining time
across up to 4 write-back workers (parent-first per independent chain, prioritizing `Message`,
`Anchor`, root, fork, and tip rows while skipping page-only leaves). Any unfenced holder stays
recorded for restart.

**Disk layout, recovery, and faults.** `--root` holds one `<16 hex>-<32 hex>` directory per
`(model_identity[..8], layout_fingerprint)` and is durably bound to its pool `--name` via
`<root>/.pool-name`. Starting a manager with a different `--name` on an already-bound `--root`
fails closed before probing or recovering records; pre-existing roots without `.pool-name` bind
to the configured `--name` on first open after recovery and shared-memory reclaim succeed. To
repurpose a stopped root for another pool, remove its record directories and `.pool-name` while
the manager is stopped. Per-scope recovery removes leftover `.*.tmp` files, validates every `.ckpt`
header, layout, filename, and length, sorts parents before children, and deletes
detectably corrupt files and orphaned descendants. On Unix, each scope directory
maintains a best-effort `.catalog` metadata sidecar (capped at 512 MiB per scope
outside `--nvme` accounting, compacted via `.catalog.tmp`) so restarts verify
cached headers against POSIX inode metadata without re-opening unchanged `.ckpt`
files (silent media errors with unchanged inode metadata are deferred to read
time). Recovered extents retain their scanned namespace directory descriptor for subsequent
reads and retirement unlinks, and a restored record's decoded header must match the recovered
header before its checksums are served. Unreadable I/O errors fail startup closed without
deletion so an
operator can inspect or move the affected file. On `ENOSPC`, non-durable DRAM copies stay
retained and write-back retries every 100 ms while puts refuse `BUDGET`. Clear a model directory
or root only while the manager is stopped. Arena puts acknowledge at `Stored` before write-back;
a crash or deadline expiry falls back to complete on-disk chains, surviving peers, or suffix
recomputation.

**Row retention and expiry.** Roots, forks (while a writer holds the row), `Message`, `Anchor`,
and legacy-role disk records keep available rows; an `Endpoint` tip omits its row when an
ancestor on its path already holds a row on the same page. Expiry (`--max-age`) is off by
default; when enabled, puts, gets, and child publications refresh the required chain in memory
only. Recovery seeds timestamps from file `mtime`, so after restart a reused un-rewritten disk
record can expire up to one `max-age` early, and enabling expiry on an existing root can expire
old files on the first sweep. The 10 ms store tick sweeps each namespace at most once per minute
from oldest entry, skipping interior nodes, pins, and active I/O, removing up to 64 expired
leaves per sweep and pruning childless page-only ancestors.

**Upgrades and codec roots.** Stop the manager, replace the binary, and restart with the same
`--root`, `--name`, `--socket`, `--memory`, and `--staging`. Unchanged `--memory` and
`--staging` preserve shared-region files and `regions_generation` so running instances reconnect
without restart; changing either recreates regions and leaves running instances on local tiers
until restarted. Upgrade managers before clients: a manager predating page-only puts ignores
`row = false`, causing cancel/retry churn. Protocol mismatches fail `Hello` with
`VERSION_MISMATCH`. Managers serve raw v1–v3 and packed v4 files verbatim; every manager sharing
a `--root` with v4 codec writers must support v4 envelopes, because a non-v4 manager deletes
unrecognized v4 `.ckpt` files during recovery and can prune dependent entries. Refusal codes and
recovery rules are normative in [`selene.proto`](../selene/proto/selene.proto) and
[PROTOCOL.md](PROTOCOL.md); occasional `UnknownSource` restore warnings during restarts reflect
unpinned lookup hints racing source disconnects or evictions.

## Network and RDMA

Remote instances connect over TCP with `--prefix-cache-pool HOST:PORT` (plaintext) or
`tls:HOST:PORT` (TLS), with optional `--prefix-cache-pool-ca FILE` (see
[CLI design](../docs/cli-design.md) for client address syntax). Without
`--prefix-cache-pool-ca`, TLS clients load the first existing file in fixed order
(`selene/src/pool/net.rs:470`): `/etc/ssl/certs/ca-certificates.crt`,
`/etc/pki/tls/certs/ca-bundle.crt`, `/etc/ssl/ca-bundle.pem`, `/etc/ssl/cert.pem`, and
`/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem`. Client certificates are not used. For TCP
clients, `Hello.encryption` must match the client's chosen mode; mismatches or untrusted
certificates fail startup without downgrading. Unix-socket clients work against either manager
network mode. Server certificate SANs must match every hostname or IP clients dial; keep private
keys outside images and mounted read-only (`deploy/compose-network.yaml`).

- **Listeners and warnings.** `--listen ADDR:PORT` enables network sessions alongside the Unix
  socket. `--listen-data ADDR:PORT` defaults to `--listen`'s IP on `port + 1` (ephemeral when
  `--listen` uses port `0`; explicit `--listen-data` is required when `--listen` uses port
  `65535`). When `--listen-data` binds a wildcard (`0.0.0.0` or `[::]`), clients connect to the
  host dialed for `--listen`; publish both ports. Startup prints
  `selene: warning: network listening enabled on ADDR (TLS|plaintext, data on ADDR)` and, with
  `--rdma`, `selene: warning: RDMA enabled (experimental)`.
- **Data channel.** Remote sessions lack shared memory and move bytes over `DATA_CHANNEL` (level
  5 for manager-store records; peer exports relay through manager staging; framing in
  [`selene/src/shared/frame.rs`](../selene/src/shared/frame.rs)). Transfers fail after the
  3 s default progress timeout or a 20 s stalled socket, and windows return to the store only
  after the manager's data handler exits.
- **RDMA (experimental).** Default builds and `Dockerfile` do not link `libibverbs`. Build with
  `--features rdma` (or `Dockerfile.rdma`) and run with `--rdma`, `--listen`, and a concrete
  RoCE interface IP on `--listen-data` (wildcards are refused). `--rdma` cannot be combined with
  TLS because RDMA bytes are unencrypted. Containers require `--device /dev/infiniband`,
  `--ulimit memlock=-1:-1`, and `--network=host` so each end selects the device whose RoCE v2
  GID matches the data connection's local address. The manager registers its regions for local
  access only, advertises no memory keys or region addresses, and performs one-sided RDMA WRITEs
  for unsliced claim windows into private staging slots lent by the instance (`CREDIT`); puts
  and rank legs always use TCP. Clients without an RDMA device (or after one RDMA failure) fall
  back to the stream carrier. Path MTU is 1024. Soft-RoCE
  (`sudo modprobe rdma_rxe && sudo rdma link add rxe0 type rxe netdev <ifname>`) supports
  functional tests and sending, but a Soft-RoCE receiver drops packets from hardware RoCE NICs
  and collapses throughput.

## Observability

`--metrics ADDR:PORT` serves Prometheus text (`text/plain; version=0.0.4`, `selene_` prefix) on
`GET /metrics` only. Store series render on the store thread with a 1 s scrape timeout, falling
back to the previous store snapshot on timeout. Canonical series definitions live in
`selene-manager/src/store.rs` (`metrics_text`) and `selene-manager/src/pool/core.rs`
(`refresh_metrics`); Flare-side host-cache and codec series live in
`helios/src/server/metrics.rs`.

Non-obvious metric semantics:

- `selene_nvme_reserved_bytes` (and `_peak_bytes`) tracks what `--nvme` bounds (rounded arena
  extents, padded files, expected disk lengths of unfinished puts, and staging holds of
  unfinished streamed puts) and excludes claim/export windows. `selene_staging_allocated_bytes`
  tracks all staging in use (claim/export windows plus streamed-put holds) bounded by `--staging`.
- `selene_shutdown_unflushed_records` and `selene_shutdown_unflushed_bytes` (rooted managers
  only) report missing writes and arena bytes from the preceding shutdown. Startup reads and
  deletes `last-shutdown`, so the gauges are absent on first start or after a crash and `0`
  after a clean flush; counts include required ancestors and exclude page-only leaves.
- `selene_pool_quarantined_bytes` reports window bytes held out of service for unfenced
  participants or draining handlers. A sustained nonzero value indicates a hung process or stuck
  teardown, not a leak; it clears on process exit, reconnect and fence, handler exit, or manager
  restart. Explicit `QUARANTINED` attestations, unfenced disconnects, and failed RDMA teardowns
  log once per participant; normal async handler teardown counts without logging.
- Tier labels differ by family: `selene_records`, `selene_bytes`, and `selene_hits_total` use
  `tier="memory"|"disk"`, whereas `selene_expired_total` uses `tier="dram"|"nvme"`.
- `selene_pool_state` reports `3` (ready) or `4` (draining); `/metrics` binds after recovery, so
  recovery is not scraped.
- `selene_puts_total{outcome="unlinked"}` counts normal drops of page-only puts with no linkable
  held ancestor (including chains at the 2,048-record reroot limit); alert on other `INVALID`
  refusals and on sustained `selene_pool_codec_incompatible_total{action="lookup"|"claim"}`.
- Evaluate `selene_nvme_bytes_total` over matched windows alongside `selene_arena_only_bytes`,
  `selene_oldest_dirty_seconds`, `selene_put_writeback_waits_total`, and
  `selene_policy_{records,bytes}_total`.

## Tests

Run on Linux from the repository root with `protoc` on `PATH`. Build and test
`selene` before `selene-manager` with the same `--target-dir`, because
`selene-manager/tests/rank_processes.rs` spawns `examples/rank_node` built by
`selene` (resolving both legacy `deps/` and Cargo 1.100+ `build-dir` layouts,
with `CARGO_TARGET_DIR` fallback):

```sh
for crate in selene selene-manager; do
  cargo test --manifest-path "$crate/Cargo.toml" --release --locked --features test-support --target-dir flare-cli/target
  cargo fmt --manifest-path "$crate/Cargo.toml" -- --check
  cargo clippy --manifest-path "$crate/Cargo.toml" --all-targets --features test-support --locked -- -D warnings
done
```

For experimental RDMA (requires `libibverbs`, CMake per `Dockerfile.rdma`, and an active RDMA
port such as Soft-RoCE; not a correctness gate), run the `cargo test` loop with
`--features test-support,rdma`. Append `--test NAME` to run one `selene-manager` integration
target (for example `--test pool_l0`).

- **Test layout.** `selene` includes unit tests plus integration targets in `selene/tests/`
  (`mixed_codec_root.rs`, `sharded_partial_failure.rs`). `selene-manager/tests/` covers protocol
  state machines (`pool_{l0,claims,store,net,channel,relay}.rs`), store durability (`l0.rs`), v4
  packed envelopes (`packed.rs`), client-manager integration (`client.rs`,
  `pooled_cross_instance.rs`, `builder.rs`, `offload.rs`), and real-process `SIGKILL` quarantine
  (`rank_processes.rs`). GPU integration tests live in `helios`.
- **Environment.** Instance disk-tier tests use `FLARE_OFFLOAD_TEST_DIR` (or `TMPDIR`) and skip
  when that filesystem refuses `O_DIRECT`. Test managers place sockets and roots under `TMPDIR`
  and allocate shared memory in `/dev/shm` (pass `--shm-size=4g` in containers).
- **Scope limits.** Automated data-channel tests run over loopback (and Soft-RoCE for RDMA) and
  cover CPU paths and shared-memory windows without real network latency or loss, GPU transfers,
  scheduling, or model execution. Half-open network peers are bounded by the 20 s socket I/O
  timeouts and the 3 s claim progress timeout.

### Two-host TCP and TLS data-channel verification

Use two Linux hosts on the same network (`HOST_A` running `selene` and `HOST_B` running
single-process `flare run` with a compatible signed model core) to qualify remote `DATA_CHANNEL`
manager-store puts, cold-GPU restores, and encryption-mode/CA startup refusals beyond loopback
unit tests. This procedure covers single-process manager-store transfers over TCP and TLS; it does
not cover multi-host `--rank` pools, peer-to-peer GPU export relays, experimental RDMA, or network
fault injection. Place `--root` on a local `O_DIRECT`-capable filesystem (not `tmpfs`).

1. **Plaintext TCP.** Start `selene` on `HOST_A` (`--listen-data` defaults to `port + 1`, here
   `19401`):

   ```sh
   selene --name pool-tcp --socket /run/selene/pool-tcp.sock --root /var/lib/selene/pool-tcp \
     --memory 2G --nvme 6G --staging 1G \
     --listen <HOST_A_IP>:19400 --metrics 127.0.0.1:19408
   ```

   - Confirm `selene` logs the network-listening startup warning documented in **Network and RDMA**
     showing `plaintext` and data address `<HOST_A_IP>:19401`.
   - On `HOST_B`, start `flare run <CORE> --prefix-cache-pool tls:<HOST_A_IP>:19400` and confirm
     startup fails without downgrading to plaintext.
   - Start a pool-only writer on `HOST_B` (disabling any host-configured local memory or disk tiers):

     ```sh
     flare run <CORE> --prefix-cache-memory 0 --prefix-cache-disk-limit 0 \
       --prefix-cache-pool <HOST_A_IP>:19400
     ```

     Send a deterministic prompt long enough to trigger host offload (for example, ~15,000 tokens
     containing a unique verification token).
   - Poll `http://127.0.0.1:19408/metrics` on `HOST_A` until `selene_puts_total{outcome="ok"} >= 1`
     and `selene_records{...,tier="memory"} >= 1` before stopping the writer with `SIGTERM`
     (waiting only for `flare_host_cache_outbound_in_flight == 0` confirms GPU-to-host capture, not
     completion of the asynchronous network put).
   - Start a fresh `flare run` reader on `HOST_B` with `--prefix-cache-memory 0
     --prefix-cache-disk-limit 0 --prefix-cache-pool <HOST_A_IP>:19400` (cold GPU cache) and resend
     the same prompt.
   - While both reader and manager are running, verify the reply matches the writer's output and
     scrape `HOST_B`'s `/metrics` (`flare_host_cache_*`) and `HOST_A`'s `/metrics`
     (`selene_hits_total`).
   - Stop `HOST_B` with `SIGTERM` and confirm exit `0`; then scrape `HOST_A`'s `/metrics` to verify
     `selene_pool_quarantined_bytes == 0` and `selene_pool_state == 3` before stopping `selene`
     with `SIGTERM`.

2. **TLS.** Issue a test CA (`ca.pem`) and server certificate (`server.pem`, `server-key.pem`) whose
   SAN matches `<HOST_A_IP>` (or the hostname clients dial) and copy `ca.pem` to `HOST_B`. Start
   `selene` on `HOST_A` with the same memory/NVMe/staging sizing, a distinct `--name`, `--socket`,
   and `--root`, `--listen <HOST_A_IP>:19410` (data on `19411`), `--metrics 127.0.0.1:19418`, and
   `--tls-cert /path/to/server.pem --tls-key /path/to/server-key.pem`.

   - Confirm `selene` logs the startup warning showing `TLS` and data address `<HOST_A_IP>:19411`.
   - On `HOST_B`, verify both startup refusals: plaintext `--prefix-cache-pool <HOST_A_IP>:19410`
     fails without downgrading, and `--prefix-cache-pool tls:<HOST_A_IP>:19410` without
     `--prefix-cache-pool-ca` (when the CA is not in the host trust store) fails certificate
     verification.
   - Repeat the writer, manager-metrics drain wait, cold-GPU reader (both with
     `--prefix-cache-memory 0 --prefix-cache-disk-limit 0 --prefix-cache-pool tls:<HOST_A_IP>:19410
     --prefix-cache-pool-ca /path/to/ca.pem`), pre-stop metric scrapes, and ordered `SIGTERM`
     shutdowns from step 1.

**Pass conditions (both TCP and TLS):**

- Every mismatched-mode and untrusted-CA startup check exits nonzero during `Reach prefix cache pool`.
- After the writer prompt settles, `selene_puts_total{outcome="ok"} >= 1`,
  `selene_puts_total{outcome="error"} == 0`, and `selene_bytes{...,tier="memory"} > 0`.
- While the cold-GPU reader is running after replaying the prompt, its reply matches the writer's
  output, `selene_hits_total{...,tier="memory"} >= 1` on `HOST_A`, and
  `flare_host_cache_fetched_total >= 1`, `flare_host_cache_bytes_in_total > 0`, and
  `flare_host_cache_fetch_failed_total == 0` on `HOST_B`.
- After `HOST_B` stops cleanly and before `selene` receives `SIGTERM`,
  `selene_pool_quarantined_bytes == 0` and `selene_pool_state == 3`, and every `flare` and `selene`
  process exits `0` on `SIGTERM`.
