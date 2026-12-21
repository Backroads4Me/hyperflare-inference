# Payload-based model cores and the Flare model cache

This document specifies the runtime core format and model-cache contract.
Helios implements the format, container conversion, and cache in
`helios/src/core/`, while `helios/src/runtime_core/` loads cores for serving;
core and cache modules require no CUDA context and have no Python dependency.
[Runtime cores](runtime-core-design.md) covers export and native loading;
[TODO.txt](TODO.txt) tracks unfinished work. Export, conversion, and signing
write payload format version 2 (`FORMAT_VERSION` in `helios/src/core/schema.rs`).

The format separates immutable payload bytes, authenticated execution metadata,
and physical container placement. Weight identity depends only on prepared
weight bytes—not allocation addresses, graph catalogs, capture capacities,
executable compression, or filenames. One core can carry multiple prepared
tensor-parallel deployments. Acquisition produces a ready directory in the
Flare model cache; serving loads its selected deployment without resharding or
Python execution.

Public commands, APIs, and source names call the artifact a **core**. Binary
format markers and signature domains retain their wire spellings—such as
`flare-package-signature-v5` in `helios/src/core/protection.rs`—so existing
signed cores continue to verify without re-export or re-signing.

## Canonical forms

The **first canonical form** is one self-contained `.safetensors` file. The
**second canonical form** is a directory containing `model.safetensors` and
readably named companion `.safetensors` files; the Flare model cache always
uses the second form. A legacy core is a signed logical-resource container
(`ProtectedIndex` version 4 or 6, `CoreFormat::Legacy` in the loader).

Both payload canonical forms share identical metadata, payloads, signatures,
and location schemas. Packing and unpacking alter only container placement and
safetensors headers and need neither a signing key nor a GPU. There is no
size-sharded canonical form; lengths and offsets use checked 64-bit arithmetic
with no shard-size limit. Commands accept a directory core via either its
directory or its `model.safetensors` primary: a primary with external payload
locations selects directory form, an explicit directory argument selects
directory form even when all payloads reside in the primary, and a file with no
external locations selects packed form.

### Directory form

```text
model/
  model.safetensors
  weights/
    misc.safetensors
    layer-000.safetensors
    layer-001.safetensors
    ...
    engram-0-weights.safetensors
    engram-0-scales.safetensors
    tuned/
      gb202-tp1/rank-0/layer-000.safetensors
    tp2/
      rank-0/layer-000.safetensors
      rank-1/layer-000.safetensors
  deployments/
    gb202-tp1/
      rank-0/
        kernels.safetensors
        graphs.safetensors
        initial-state.safetensors
    gb202-tp2/
      rank-0/
        kernels.safetensors
        graphs.safetensors
        initial-state.safetensors
      rank-1/
        kernels.safetensors
        graphs.safetensors
        initial-state.safetensors
```

Absent roles produce no empty files. A model whose smallest exported deployment
is TP2 stores canonical weights under rank subdirectories. Each layer file
holds attention, MLP/expert weights, norms, and stable scales; non-layer
weights (token embeddings, output projections, shared tables) share
`misc.safetensors`. Aliased storage is written once; tuning-dependent layouts
and byte-distinct TP layouts occupy separate payloads.

Offloaded embedding tables store each full two-plane table in
`weights/engram-<index>-weights.safetensors` and
`weights/engram-<index>-scales.safetensors` (single-plane encodings such as
`BF16` and `FP8_E4M3_GLOBAL` omit `-scales`), independent of TP size so every
host receives the full table. Local ranks share the resident table storage and
row cache; when an unpartitioned GPU-request table uses compact per-rank head
staging (`staged_heads = heads / world`, `per_rank = true`), each local rank
owns its own staging and prefetch delivery lane (with per-rank RAM worker
threads when RAM-resident, or coalesced multi-lane disk batching on a shared
disk reader when disk-backed).
Tables with rank-owned row partitions (`EngramTable.shards`) assign one or more
contiguous row shards per rank in non-decreasing rank order covering `0..ranks-1`
and `0..rows-1` contiguously: single-deployment exports store
`deployments/<deployment>/engram-<index>-shard-<position>-weights.safetensors`
and matching `-scales`, while unified multi-TP exports with canonical LCM
sharing store each canonical shard once under
`weights/shard-<position:02>/engram-<index>-{weights,scales}.safetensors` so
every TP size dividing the canonical shard count maps contiguous subsets onto
local ranks without duplicating Engram bytes.

Deployment IDs and cache-entry names use target hardware identifiers such as
`gb202` and `gb10` recorded from PCI hardware identity into signed
`hardware_identity` (export fails if PCI ID maps to no platform unless
`device_identity: "none"` is requested, which omits the device name and labels
the core `unknown-device`). Numeric SM compatibility is validated separately
from display names; downloaders never substitute local GPU names for the
core's target. Cluster deployment IDs may be arbitrary strings.

Every file in the tree is a valid safetensors container (no raw `.bin`
companions or root JSON index). Optional `publisher.json` files accompany
published repositories for online identity verification ([signing](signing.md)).

### Packed form

A packed `model.safetensors` embeds payload bytes directly as 1-D `U8` tensors
(`flare.manifest`, `flare.locations`, `frontend.tokenizer`,
`frontend.chat-template`, `weights.misc`, `weights.layer-000`,
`deployments.<id>.rank-<n>.kernels`, `.graphs`, `.initial-state`, and so on)
rather than nested safetensors files. Tensor and file names are locators, never
content identifiers.

A packed core is self-contained for its exported deployments (every required
payload is present inside the file). A ready cache entry contains every located
payload needed to load its selected deployments directly.
Conversion preserves available selections unless a subset is requested, never
silently fetches missing sources, and rejects an explicitly selected deployment
with an incomplete closure. Unselected deployments whose closures are absent
are advertised as unavailable; unsigned availability hints cannot reduce
caller selection.

## Per-file schema

Safetensors provides framing and offsets while Protobuf provides typed
metadata. Header key `format = "flare-payload"` is an untrusted dispatch hint
that selects the payload reader, which then requires authenticated
`FORMAT_VERSION` 2. Parsers reject duplicates, invalid extents, overlapping
spans, unsupported dtypes, integer overflow, and oversized metadata before
allocating. Metadata tensors are capped at 128 MiB each; bulk payloads are not.
The header is padded so tensor data begins on a 4,096-byte file boundary and
every payload tensor begins on a 4,096-byte data offset; gaps use reserved
`align.*` tensors, and readers reject unaligned payload tensors.

| File | Tensor | Contents |
|---|---|---|
| `model.safetensors` | `flare.manifest` | U8 `ProtectedCore` envelope, signed shared body, and inline or external deployment/rank body references |
| `model.safetensors` | `flare.body.<sha256>` | Optional single-frame zstd-compressed `DeploymentBody` or `RankBody` spilled from `flare.manifest`, keyed by lowercase hex SHA-256 of the compressed frame |
| `model.safetensors` | `flare.locations` | U8 unsigned `LocationSet` mapping payload IDs to file/tensor locations, optional `ExternalRepositoryHint` cross-commit/cross-repo references, and availability hints |
| `model.safetensors` | `frontend.tokenizer`, `frontend.chat-template` | Referenced frontend assets |
| `weights/*.safetensors` and nested weight files | `flare.payload` | U8 stable, tuned, or TP-specific weight payload |
| `deployments/<id>/rank-<n>/kernels.safetensors` | `flare.payload` | U8 concatenated zstd-compressed cubin resources addressed by signed slices |
| `deployments/<id>/rank-<n>/graphs.safetensors` | `flare.payload` | U8 concatenated zstd-compressed graph resources addressed by signed slices |
| `deployments/<id>/rank-<n>/initial-state.safetensors` | `flare.payload` | U8 retained initialization bytes outside stable weight payloads |

Directory companion wrappers contain only format framing and one `flare.payload`
tensor with no deployment-specific metadata, giving deterministic bytes so one
immutable cache blob can be hardlinked across model entries. The primary tensor
name `flare.derivations` (`reader::LEGACY_DERIVATIONS`) is reserved so payload
tensors cannot collide with it; readers ignore any `flare.derivations` tensor,
and assembly omits it.

### Semantic records

`helios/proto/core.proto` (package `flare.core`, importing
`helios/proto/runtime_core.proto`) defines `CoreBody`, `DeploymentBody`,
`RankBody`, `PayloadDescriptor`, `PayloadSlice`, `PayloadUse`, `Allocation`,
`Initializer`, `StridedInitializer`, `ExecutableResource`, `Module`, `Function`,
`Graph`, `PreparedWeightView`, `WeightSource`, `WeightPiece`, and
`ExternalExtentTable`. Byte counts, offsets, and extents are unsigned 64-bit
integers with checked conversions at every host and CUDA boundary.

Each `CoreBody`, `DeploymentBody`, and `RankBody` is signed with Ed25519 over
its exact serialized bytes under the frozen domain separator
`flare-package-signature-v5` (`helios/src/core/protection.rs`), with parent
bodies committing to child body digests. Verification checks signatures and
parent commitments over raw bytes before parsing—never parse-then-reserialize.
Metadata and signatures do not appear in the payload digest catalog. Payload
descriptors enforce length equality across bodies; shared consumers resolve
from `CoreBody`, rank consumers resolve from `CoreBody` or their own
`RankBody` (never an unrelated rank), and a single rank authenticates its
closure without reading other ranks' payloads. Roles (`PayloadUse`) attach to
authenticated uses rather than content identity, so identical bytes shared
across roles grant no extra authority.

Two rank-body mechanisms support mixed residency and slab sharing:

- `StridedInitializer` scatters 2D or 3D (`inner_count`, `inner_source_stride`,
  `inner_destination_stride`) fixed-stride per-record fields from a `Weights` or
  `TunedWeights` payload directly into fixed `Device` or `MappedHost`
  allocations via `cuMemcpy2DAsync_v2`, with `O(F log F)` periodic
  interleave-family disjointness validation across plain `Initializer`s and
  sibling strided fields so interleaved column-sharded weights and shared
  4 KiB-aligned payload slabs load without overlap or host repacking.
- `Graph` records optional per-graph SM bounds (`min_compute_sms`,
  `max_cluster_size`, with `0` meaning unspecified), validated against the
  active Green Context partition or physical device SM count.
- `ExternalExtentTable` binds an `Execution.async_transfers` channel name to a
  `Weights`-role directory payload and ordered `Weights`-role segment slices.
  Each directory entry is 24 little-endian bytes (`segment_index: u32`,
  `reserved: u32` which must be `0`, `offset: u64`, `length: u64`), validated
  at export and load against channel alignment and segment bounds.

Metadata size bounds are checked in strict order before decompression:

1. `flare.manifest`, each spilled `flare.body.<sha256>` (both stored compressed
   and decoded lengths), and each reconstructed rank body are individually
   capped at 128 MiB.
2. Aggregate reconstructed metadata across all selected ranks is capped at
   1 GiB; verification enforces this aggregate bound before decompressing any
   external body or compressed weight catalog.
3. Spilled bodies (`SignedDeployment.external_body` / `SignedRank.external_body`,
   mutually exclusive with inline `body`) and `compressed_prepared_weights`
   (mutually exclusive with inline `prepared_weights`) are single zstd level-3
   frames with an 8 MiB decoder window, exact decoded-length match, and no
   trailing bytes. Verification checks each external body's compressed SHA-256
   before decompression, then verifies the Ed25519 signature and parent
   commitment over the exact decoded protobuf bytes. Keyless conversion
   preserves external bodies and compressed catalogs without decoding them;
   consumers decompress one weight catalog at a time.

Before publication reads payload sources or creates executable staging files,
it checks cubin-before-graph order, decoded executable lengths, and lower bounds
on signed core, deployment, and rank sizes and per-deployment rank totals.
These bounds count at least one stored byte and one chunk digest per executable
frame. Final rank checks use actual compressed lengths and both signed and
reconstructed catalog sizes; passing preflight does not guarantee publication.

`PreparedWeightView` records source tensor identities, half-open logical
ranges, concatenation order, padding/fills, packing parameters, locality tiles,
and quantization domains; `WeightSource` / `WeightPiece` (`core.proto`) allow
up to six outer affine byte axes with raw checkpoint offsets or a named
deterministic `piece_encoding` (such as `w4a16_mma_k16_n64_v1` for 512-byte
`16×64` W4A16 MMA tiles indexed by `(k * full_output_tiles + n) * 512` across
whole-tile partitions). Encoded pieces assert byte identity within their named
encoding without performing quantization, dtype conversion, or arithmetic. Exact
target byte verification remains mandatory, and Helios serving ignores weight
catalogs.

Allocations start zeroed, destination initializer ranges must be disjoint and
in bounds, and source slices must fit their payloads.

### Physical location records

`flare.locations` (`LocationSet` / `PayloadLocation` in `core.proto`) maps each
materialized `payload_id` to one container `(file, tensor)` pair (empty `file`
names the primary). Locations are unsigned: resolution enforces relative paths,
blocks traversal and symlink escape, checks safetensors framing and declared
lengths, and pins open immutable file handles beneath the core root through all
deferred reads and async uploads (a pathname-reopening LRU is forbidden).
Directory locations name entry-relative hardlinks (never paths into `blobs/`).
Availability hints in `LocationSet` are advisory; readiness requires validating
the selected deployment's complete payload closure.

## Authentication and conversion

Payload identity hashes exact stored payload bytes only—excluding safetensors
headers, tensor names, and filenames. Repacking or renaming without altering
payload bytes is keyless; changing payload partitioning, bytes, or signed
execution bindings requires a publisher signature. Packing and unpacking
preserve signed bodies, signatures, and stored executable frames verbatim.
Identity promotion via `ignition sign` is a signing operation, not container
conversion.

Export preserves referenced kernel and surviving global symbols in cubins,
strips debug sections and assertion paths, prunes unreferenced kernel
sections and companion metadata from standard ELF64 and Blackwell Mercury
cubins, and deduplicates
stateless discovered modules (no module-level state sections or global/constant
object symbols, matching parameter sizes and sticky function attributes) both
before and after stripping/pruning. Every executable
resource (cubin or graph) is one zstd level-3 frame addressed by
`ExecutableResource.stored` with signed `decoded_nbytes`, `chunk_nbytes` equal
to 4 MiB, and `chunk_sha256` covering each compressed chunk
(`ceil(stored.nbytes / 4 MiB)` entries). Stored and decoded lengths are each
capped at 4 TiB. The decoder caps its window at 8 MiB and rejects truncated or
extra frames, trailing bytes, and decoded-length mismatch. Helios authenticates
each compressed chunk against its signed commitment before feeding the decoder.
`authorize` requires the acceptance string to equal the signed publisher
namespace verbatim; acceptance is a trust/license decision, not key material.

Downloaded and locally staged payloads are hashed against signed content IDs
before cache installation. Ordinary loading checks signed descriptors and
physical bounds without rehashing cached weight bytes; `flare run
--verify-weights` hashes every distinct referenced allocation initializer and
embedding-table payload once across actual file bytes (including whole payloads
consumed via subrange slices). Executable authentication is always mandatory.

## Stable weight extraction

Recipes declare semantic weight owners and groups while Heliopause resolves
them against retained capture storage. Stable owner bytes depend only on
checkpoint bytes, declared packing, and TP partition—excluding pointers, tensor
maps, counters, warmup residue, capacity padding, and tuning-dependent layouts.
Export never requantizes to force cross-TP sharing.

Owners sort deterministically inside each layer file or `misc.safetensors`;
adjacent layers never merge so editing one layer cannot shift another layer's
boundaries. Tuning-dependent layouts occupy separate groups. Extraction records
exact occupied byte intervals (strided holes do not confer ownership; aliases
deduplicate deterministically to one stored copy) and accounts for every
retained live byte as stable weight, tuned weight, initial state, or explicit
zero/disposable storage—unclassified live bytes go to initial state and are
never dropped.

Zero-block elision operates on fixed 64 KiB blocks relative to stable owner
intervals (independent of allocator placement), reconstructing elided regions
as zero during allocation initialization. Cached weight capture reads each
group's device bytes in one pass, streaming non-zero blocks directly into the
cache's deterministic 4 KiB-prefixed companion wrapper (or validating installed
blobs in a single scan under `--no-weights`).

## Tensor-parallel deployments and canonical weight sharing

Every served TP size requires its own exported kernels, graphs, allocations,
and contract. Cross-deployment sharing uses exact byte relations directly in
signed descriptors and locations: identical payloads share one content-addressed
`PayloadId`, contiguous subranges use signed `PayloadSlice` initializers, and
incompatible quantization or packing stores an independent TP-specific payload.
All wire tags for the deprecated `DerivationSet` message family are reserved and
marked `deprecated = true` in `helios/proto/core.proto`.

### Unified multi-TP export and canonical LCM weight assembly

`ignition export MODEL --tp N[,N...]` prepares multiple TP sizes and optional
recipe-declared deployment variants (such as fixed residency and pooled
external-extent variants) in one signed directory core with canonical
least-common-multiple (LCM) weight sharing:

- Ignition computes `M = lcm(tp_sizes)` and exposes `lcm_shards = M` on
  `ParameterContext`; recipes declare per-view byte geometry via
  `Replicated`, `Partitioned(lcm_shards, parts)`, `Opaque`, and optional
  file-backed `StridedInitializer` / `ExternalExtentTable` segments.
- Heliopause extracts declared weight views from live GPU memory as
  content-addressed SHA-256 atoms (skipping spans covered by explicit
  `StridedInitializer` declarations).
- Assembly (`heliopause/src/export/lcm_atoms.rs` and `assemble_deployments` in
  `helios/src/core/conversion.rs`) merges deployments in `O(metadata)` without
  emitting `flare.derivations`: identical atoms pack into
  `weights/shared/group-*.safetensors` and `weights/shard-XX/group-*.safetensors`,
  identical canonical Engram shards deduplicate into
  `weights/shard-XX/engram-*-{weights,scales}.safetensors`, single-TP replicated
  atoms pack into `weights/tpW/shared/group-*.safetensors`, and opaque or
  diverged views route to `weights/tpW/rank-r/group-*.safetensors`
  (`--fail-on-divergence` rejects unexpected divergence).
- Keyless relocation (`ignition relocate-weights` / `relocate_locations` in
  `helios/src/core/conversion.rs`) rewrites only unsigned `flare.locations` to
  point weight companions at a pinned `ExternalRepositoryHint`
  (`[ORG/NAME]@COMMIT`) while leaving signed bodies and Ed25519 signatures
  untouched. Cache installation verifies every downloaded companion against its
  signed `PayloadDescriptor.id` SHA-256 and clears `external_repository_id` to
  `0` so installed cache entries are self-contained offline.

`Metadata::open` ignores any `flare.derivations` tensor in a primary container:
located cores carrying an unused `flare.derivations` tensor open, install,
convert, relocate (preserving the tensor byte-for-byte), and assemble (omitting
`flare.derivations`) cleanly. Cores whose required payloads lack locations in
`flare.locations` and rely on `flare.derivations` materialization are
unsupported and fail acquisition cleanly without modifying cache state.

Qualification status: canonical LCM weight assembly (`--tp 1,2,4`), 3D strided
loading (`cuMemcpy2DAsync_v2` and CPU `MappedHost` parity), multi-segment
`O_DIRECT` Engram loading, and live native serving across TP1/2/4 resident and
pooled variants are qualified on 4× SM120; keyless relocation, `--rank R`
acquisition, SHA-256 verification of external companions, zero-copy cache
adoption (`AcquisitionPlan::adopt_companions`), and legacy `flare.derivations`
container handling are qualified via CPU tests. Not qualified: arm64/GB10
unified-export serving and live remote-Hub cross-repository downloads.

### Download behavior

`flare download --tensor-parallel N [--rank R]` (and remote `flare run`)
completes fetching, verification, and cache installation before reporting
ready (single-rank `--rank R` fetches only rank `R`'s closure for payload cores
without updating the default `refs/<model>` selection); ready cache startup
performs no resharding. Companions tagged with `ExternalRepositoryHint` fetch
from the referenced repository and commit on the same Hub endpoint and verify
against their signed `PayloadDescriptor.id` SHA-256 before installation. The
shared Hub transport cache tree (`<parent>/transport/hub/v1`) and reclamation
commands are specified in [CLI download cache](cli-design.md#download-cache).

Selecting multiple TP sizes builds one primary covering the union of their
selected payload closures, reusing already-cached blobs by `PayloadId` SHA-256
and fetching only missing located companions. Every required payload not already
present in the cache must have a valid location in `flare.locations`; unlocated
payloads fail acquisition planning before modifying cache state.

## One Rust-owned model cache

`paths.core_cache` (default `~/.cache/flare/cores`) is owned by one Rust
implementation (`helios/src/core/cache.rs`) used by Ignition export, Flare
acquisition, Orbit agents, and peer serving receivers; Hugging Face's
checkpoint cache is never mutated into a core store, and export or Orbit
in-flight transfer staging (`staging/orbit/` via `flare-cli/src/core_cache.rs`) is temporary workspace rather
than a persistent store. Published Orbit and peer rank entries share `blobs/`
via verified hardlinks, and peer serving receivers reuse matching published
entries and verified `blobs/` companions directly before transferring missing
files over CX7. Python implements no second serializer, signer, resharder, or
cache manager.

```text
~/.cache/flare/cores/
  blobs/<payload-sha256>.safetensors
  blobs/legacy/<container-sha256>.safetensors
  models/<model-key>/<entry-id>/
    model.safetensors
    weights/layer-000.safetensors           # Hardlink to an immutable blob.
    deployments/gb202-tp2/rank-0/graphs.safetensors
  refs/...                                  # Mutable default selectors.
  sources/...                               # Acquisition selectors to entries.
  origins/...                               # Per-version acquisition origins.
  staging/...
  locks/...
```

Model keys encode source identity without trusting path components. Immutable
blobs key on payload SHA-256 (not wrapper bytes). Each model's mutable `refs/`
pointer switches atomically to a published entry only after the full
selected closure is ready; concurrent updates serialize so the last successful
switch wins without disrupting running readers or deleting preceding entries.
Explicit version selectors override the default, and unqualified names resolve
the local default before querying a repository.

Hub-acquired versions record repository, requested revision, resolved commit,
filename, TP selection, and authenticated signed-envelope SHA-256 in both
`origins/` (retained per version and removed with it) and `sources/` (used for
offline resolution without consulting Hugging Face's cache). Online runs check
an unqualified default's recorded origin and fetch updates automatically (zero
core bytes transferred on unchanged commits); locally exported versions,
explicit versions, and offline runs skip update checks. Legacy four-field
source records lacking an expected envelope SHA-256 are rejected offline until
refreshed online; an entry whose envelope disagrees is rejected before updating
the default.

Payload installation writes a deterministic wrapper into staging, hashes actual
bytes and length, and atomically publishes under `blobs/<payload-sha256>.safetensors`
under stable lock files, reusing verified blobs via hardlinks on the same
filesystem. Payload-format acquisition reuses installed entries and blobs
without rehashing them (relying on first-install hashing and explicit
`--verify-weights`); legacy online acquisition retains whole-primary hashing.
Cross-filesystem exports use explicit copy/clone as standalone artifacts outside
the cache's refs, leases, and GC. Hardlinked files are never modified in place;
adding a deployment builds a replacement entry and atomically switches its ref
with crash-safe file and directory sync.

Coordination uses process-owned kernel file locks on stable lock inodes (never
timed markers or boolean lock files) so process death releases locks
immediately. Ref resolution and lease acquisition occur atomically under the
coordination lock. Serving holds one entry-scoped lease pinning its full
closure; staging holds one lease over acquired objects. Reachability comes
from published entries and live staging leases rather than refs or link counts
alone. Eviction exclusively locks an entry before unlinking; GC reclaims only
unreferenced blobs and abandoned staging trees whose locks are free.

### Entry names and publication rules

Published entries use `<platform>-tp<N>-<UTC timestamp>` (minute resolution),
joining multi-TP selections ascending (`gb202-tp1+tp2-202610170923`, or
`unknown-device-...` without authenticated `hardware_identity`). Same-minute
collisions reserve suffixes `-2`, `-3`, and so on in the cache before staging
begins; reusing an existing entry keeps its original timestamp. Within one rank
deployment, residual initial state and locally staged module globals use
separate companions (`initial-state.safetensors` and
`initial-state-globals.safetensors`).

`ignition export` publishes directly into the model cache and prints the entry
path; `ignition convert` creates standalone packed or directory artifacts from
that path without disturbing the cache entry or default ref. Because a ref
write failure can occur after rename, publication reports it as indeterminate,
retains the complete entry, and never rolls back a concurrent user's or
exporter's default. Under `--no-weights`, export reads captured storage to
compute exact payload IDs, requires every referenced stable and tuned weight
payload to exist in `blobs/` (naming missing groups on failure), and writes
updated graphs, executables, and initial-state payloads normally without
triggering downloads.

## Loading and compatibility

Loading resolves selected signed rank metadata, validates allocations and
initializers, preflights open-file limits, pins all required file handles, and
streams `Device` payload slices through runtime-sized process-wide bounded
pinned staging (`16–128 MiB` total across ranks, scaled down under low
available host memory) while reading 4 KiB-aligned `MappedHost` spans directly
into mapped host allocations (with per-worker aligned bounce buffers for
unaligned edges and strided initializers). Format dispatch is explicit:
`FORMAT_VERSION` 2 for payload cores and `ProtectedIndex` versions 4 and 6 for
legacy cores.

Legacy cache entries use container-digest companion keys under `blobs/legacy/`
hardlinked as direct siblings of the legacy primary (never moved into
`weights/` or `deployments/`), sharing the same Rust publication, locking,
lease, and GC machinery while preserving legacy signature semantics. Legacy
cores remain readable and servable; conversion and signing accept only
payload-format cores. Cache import reads either format, verifies or
reconstructs required payload identities before publishing, preserves user
config and active leases, and never resets a cache destructively.

Explicit format tradeoffs belong to acquisition and loading measurements rather
than serving: incompatible TP layouts store distinct bytes, per-layer files
increase file counts, and full slice verification reads whole payloads.
