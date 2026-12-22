/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native ownership and reconstruction of prepared CUDA graph cores.

mod archive;
pub(crate) use archive::legacy_envelope_digest;
mod cache_memory;
#[cfg(test)]
mod cooperative_tests;
mod describe;
pub use describe::InspectionOptions;
pub mod address_space;
mod va_guard;
mod deployment_select;
#[cfg(windows)]
mod wddm;
pub use deployment_select::{
    CapabilitySelection, DeploymentCapabilities, DevicePoolBounds, EngramMemoryProfile,
    EngramRankBytes, Feasibility, InfeasibilityScope, RankCapability, RankMemoryProfile,
    SelectedDeployment, select_cluster_deployment,
};
mod device_memory;
pub use device_memory::{DeviceCapability, NvmlDeviceIdentity, nvml_indices_match_cuda_order};
pub mod driver;
mod engram;
#[cfg(test)]
mod event_tests;
mod format;
pub use format::{
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, CU_STREAM_MEM_OP_BARRIER,
    CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES, CU_STREAM_MEM_OP_WAIT_VALUE_32,
    CU_STREAM_MEM_OP_WAIT_VALUE_64, CU_STREAM_MEM_OP_WRITE_VALUE_32,
    CU_STREAM_MEM_OP_WRITE_VALUE_64, CU_STREAM_WAIT_VALUE_FLUSH, ValidatedBatchMemOp,
    is_valid_edge_annotation, kernel_cluster_size_from_bytes, validate_batch_mem_op_alignment,
    validate_batch_mem_op_entry, validate_batch_mem_op_header,
};
pub mod host;
mod limits;
mod metadata;
#[cfg(test)]
mod node_priority_tests;
#[cfg(test)]
mod programmatic_edge_tests;
pub use metadata::{
    unverified_metadata, unverified_metadata_for_deployment, unverified_metadata_selected,
};
mod memory;
pub use memory::{DEFAULT_KV_TARGET, KvPlaneBounds, MemorySnapshot, host_ram_bytes, integrated_host_reserve_bytes};
mod model;
mod payload;
mod peer_access;
mod persistent_worker;
pub use persistent_worker::WorkerState;
pub mod policy;
pub mod preparation;
mod protection;
mod protobuf;
pub use protobuf::wire;
pub use preparation::{
    PREPARATION_MANIFEST_VERSION, compatible_for_combine, compatible_for_weight_reuse,
    from_legacy_rebuild_manifest, resolve_preparation, validate_preparation_manifest,
};
pub fn validate_sampling_defaults(value: &wire::DefaultSamplingParameters) -> crate::Result<()> {
    protobuf::sampling_defaults(value.clone()).map(|_| ())
}
pub fn validate_core_parameter_declarations(value: &wire::ModelContract) -> crate::Result<()> {
    protobuf::validate_core_parameter_declarations(value)
}
pub const WIRE_DESCRIPTOR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/runtime_core_descriptor.bin"));
mod publishers;
pub fn embedded_publishers() -> Result<Vec<Publisher>> {
    publishers::embedded()
}
#[cfg(any(test, feature = "test-tools"))]
pub mod test_support;
pub use protection::{
    AuthorizedCore, CoreClaim, CoreLicense, LegacyEnvelopeAuthError, PayloadAuthorizedCore,
    PayloadSource, PayloadVerifiedCore, Publisher, VerifiedCore, VerifiedLegacyMetadata,
    authenticate_legacy_envelope, verify_core_metadata, verify_legacy_metadata,
};
use std::path::Path;
mod selection;
mod sleep;
mod stack_limit;
pub use stack_limit::{
    SHT_CUDA_GLOBAL, SHT_CUDA_LOCAL, SHT_CUDA_RESERVED_SHARED, SHT_CUDA_SHARED, SHT_NOBITS,
    is_cubin_nobits_kind,
};
mod serving;
#[cfg(test)]
mod shared_memory_tests;
pub use archive::{
    CoreFile, LegacyHeader, LegacyLayout, MAX_LEGACY_HEADER, MAX_LEGACY_INDEX, MAX_LEGACY_PAYLOAD,
    core_companions, is_snapshot_blob_name, read_legacy_header, validate_companion_filename,
};
pub use limits::{KvCacheExtend, KvCacheLimit, MemoryLimit, PoolMemoryLimit};
pub use model::{
    CacheAgreement, ClusterRank, NativeModel, RankNeeds, RoceSpec, core_cluster,
    core_requires_closed_ring_proxy, rank_needs, rank_ranges, reserve_bytes,
};
pub use selection::LoadOptions;

use std::collections::{HashMap, HashSet};
use std::ffi::{CString, c_uint};
use std::ptr::{null, null_mut};
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};

use crate::{
    BufferSpan, Error, ExecutionError, GraphBundle, Result,
    startup::{Phase, StartupProgress},
};
use driver::{
    AllocationProperties, BatchMemOpNodeParams, BatchMemOpParam, CU_STREAM_NON_BLOCKING,
    CopyEndpoint, CopyParams, Driver, Handle, KernelParams, Location, MemsetParams,
    StreamMemOpBarrierParams, StreamMemOpValueParams, TensorMap,
};
use format::{
    BatchMemOpKind, Blob, CU_LAUNCH_ATTRIBUTE_COOPERATIVE, CooperativeGridPolicy, Core, Memory,
    Node, Reference, Relocation, RelocationKind, invalid,
};

/// `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`.
const PERSISTING_L2_CACHE_LIMIT: usize = 6;
/// `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`.
const MAX_PERSISTING_L2_CACHE_ATTRIBUTE: i32 = 108;
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
const MULTIPROCESSOR_COUNT_ATTRIBUTE: i32 = 16;
/// `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`.
const MAX_THREADS_PER_MULTIPROCESSOR_ATTRIBUTE: i32 = 39;

/// Attribution metadata attached when `cuCtxSetLimit(CU_LIMIT_STACK_SIZE, ...)` fails.
#[derive(Clone, Copy)]
struct StackLimitAttribution<'a> {
    rank: usize,
    need: &'a stack_limit::StackNeed,
    auto: Option<&'a stack_limit::AutoStackLimit>,
}

fn attribute_stack_limit_error(
    limit: i32,
    value: usize,
    attribution: Option<StackLimitAttribution<'_>>,
    error: Error,
) -> Error {
    if limit == stack_limit::STACK_LIMIT_ID as i32
        && let Some(attr) = attribution
    {
        match error {
            Error::Execution(ExecutionError::Driver(mut cuda)) => {
                let context = stack_limit::format_stack_limit_attribution(
                    attr.rank, value, attr.need, attr.auto,
                );
                if cuda.description.is_empty() {
                    cuda.description = context;
                } else {
                    cuda.description.push_str(&format!("; {context}"));
                }
                ExecutionError::Driver(cuda).into()
            }
            other => stack_limit::format_stack_limit_apply_error(
                attr.rank, value, attr.need, attr.auto, &other,
            )
            .into(),
        }
    } else {
        error
    }
}

/// The persisting L2 cache size to request on the serving device.
///
/// A core records the limit of the context it was exported from. The device
/// maximum differs between GPUs of one compute capability, and the driver
/// rejects a size above it, so a recorded size is bounded by the serving
/// device's maximum.
fn persisting_l2_limit(recorded: usize, device_maximum: i32) -> usize {
    recorded.min(usize::try_from(device_maximum).unwrap_or(0))
}

/// Applies a core's recorded context limits to the current context.
///
/// Every context Helios configures takes its limits through this function:
/// the context it creates, a retained primary context, and the worker,
/// compute, and codec Green Contexts of a partition. `skip_limit` omits one
/// limit id (used on created contexts to defer `CU_LIMIT_STACK_SIZE` until
/// `prepare_kernels` analyzes the module cubins). `device_maximum` reads the
/// serving device's maximum persisting L2 cache size and is called only when
/// the core records that limit; `set` requests one limit.
fn apply_context_limits(
    limits: &[[usize; 2]],
    skip_limit: Option<usize>,
    mut device_maximum: impl FnMut() -> Result<i32>,
    mut set: impl FnMut(i32, usize) -> Result<()>,
) -> Result<()> {
    for [limit, value] in limits {
        if skip_limit == Some(*limit) {
            continue;
        }
        let value = if *limit == PERSISTING_L2_CACHE_LIMIT {
            persisting_l2_limit(*value, device_maximum()?)
        } else {
            *value
        };
        set(*limit as i32, value)?;
    }
    Ok(())
}

/// Applies a core's recorded context limits through the CUDA driver.
///
/// # Safety
///
/// The context being configured is current on the calling thread.
unsafe fn apply_driver_context_limits(
    driver: &Driver,
    device: i32,
    limits: &[[usize; 2]],
    skip_limit: Option<usize>,
    stack_attribution: Option<StackLimitAttribution<'_>>,
) -> Result<()> {
    apply_context_limits(
        limits,
        skip_limit,
        || {
            let mut maximum = 0;
            // SAFETY: `maximum` outlives the call and the attribute is an integer.
            driver.check("cuDeviceGetAttribute", unsafe {
                (driver.device_attribute)(&mut maximum, MAX_PERSISTING_L2_CACHE_ATTRIBUTE, device)
            })?;
            Ok(maximum)
        },
        // SAFETY: The caller made the configured context current.
        |limit, value| {
            driver
                .check("cuCtxSetLimit", unsafe {
                    (driver.context_limit)(limit, value)
                })
                .map_err(|err| attribute_stack_limit_error(limit, value, stack_attribution, err))
        },
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedAllocation {
    address: u64,
    nbytes: usize,
    memory: Memory,
}

fn copy_endpoint(
    storage: ResolvedAllocation,
    offset: usize,
    nbytes: usize,
    host_vmm: bool,
) -> Result<CopyEndpoint> {
    let address = storage
        .address
        .checked_add(offset as u64)
        .ok_or_else(|| invalid("copy node reference offset overflow"))?;
    let mut endpoint = CopyEndpoint {
        pitch: nbytes,
        height: 1,
        ..CopyEndpoint::default()
    };
    if matches!(storage.memory, Memory::MappedHost) && !host_vmm {
        endpoint.memory_type = driver::CU_MEMORYTYPE_HOST as i32;
        endpoint.host = address as Handle;
    } else {
        endpoint.memory_type = driver::CU_MEMORYTYPE_DEVICE as i32;
        endpoint.device = address;
    }
    Ok(endpoint)
}

#[allow(clippy::too_many_arguments)]
fn check_copy_node_status_with(
    graph_name: &str,
    node_index: usize,
    source: &Reference,
    src: ResolvedAllocation,
    destination: &Reference,
    dst: ResolvedAllocation,
    nbytes: usize,
    host_vmm: bool,
    status: i32,
    check: impl FnOnce(&str, i32) -> Result<()>,
) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let operation = format!(
        "cuGraphAddMemcpyNode for graph {graph_name} node {node_index} (src={}+{:#x}[{:?} base={:#x} len={:#x}] dst={}+{:#x}[{:?} base={:#x} len={:#x}] nbytes={:#x} host_vmm={host_vmm})",
        source.allocation,
        source.offset,
        src.memory,
        src.address,
        src.nbytes,
        destination.allocation,
        destination.offset,
        dst.memory,
        dst.address,
        dst.nbytes,
        nbytes,
    );
    check(&operation, status)
}

struct Storage {
    base: u64,
    address: u64,
    nbytes: usize,
    memory: Memory,
    fixed: bool,
    mappings: Vec<(u64, usize)>,
}

/// Owns a CUDA context and every allocation, module, and graph loaded into it.
/// Borrowed handles remain valid until this owner is dropped, after replay drains.
pub struct NativeResources {
    driver: Arc<Driver>,
    context: Handle,
    primary_context: bool,
    #[cfg(windows)]
    wddm_adapter: std::sync::OnceLock<Option<wddm::Adapter>>,
    device: i32,
    rank: usize,
    // Allocation base -> (local rank, CUDA device) readers, including the owner.
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    allocations: HashMap<String, Storage>,
    modules: Vec<(String, Handle)>,
    functions: HashMap<usize, Handle>,
    templates: Vec<Handle>,
    executables: Vec<Handle>,
    names: Vec<String>,
    /// Graphs containing at least one Copy Engine `Node::Copy` with a `Memory::Peer` endpoint.
    peer_copy_graphs: Vec<bool>,
    /// Graphs referencing `Memory::Peer` through any copy, memset, batch mem op, kernel
    /// argument/attribute, indirect peer-pointer table allocation, or module global.
    peer_access_graphs: Vec<bool>,
    /// True on single-host PCIe multi-rank deployments where all peer-access graphs must
    /// serialize against host prefix-cache Copy Engine batches.
    gate_peer_access: bool,
    /// Virtual-address spans of initialized non-weight payload tables whose stored bytes contain
    /// an address inside a `Memory::Peer` range.
    peer_table_spans: Vec<(u64, u64)>,
    /// Transitive closure of `Memory::Peer` allocations and peer-pointer-table spans, computed in
    /// `prepare_kernels` and consumed in `prepare_graphs`.
    peer_refs: Option<PeerAccessSet>,
    /// Loaded CUDA modules whose globals reference `Memory::Peer` storage.
    peer_modules: HashSet<String>,
    /// Virtual-address spans of initialized non-weight payload tables whose stored bytes contain
    /// an address inside an unready runtime-sized or `memory_capacity` interval.
    unready_table_spans: Vec<(u64, u64)>,
    /// Transitive closure of runtime-sized, `memory_capacity`, and pointer-table allocations
    /// not yet ready before `prepare_caches`, computed in `prepare_kernels` and consumed in
    /// `prepare_graphs`.
    unready_refs: Option<UnreadyAccessSet>,
    /// Loaded CUDA modules whose globals reference unready storage.
    unready_modules: HashSet<String>,
    /// Referenced startup tuning graphs that passed this rank's local fail-closed eligibility
    /// checks during `prepare_graphs`.
    eligible_early_tuning_graphs: HashSet<String>,
    /// Startup tuning graphs already executed and torn down before `prepare_graphs`.
    completed_early_tuning_graphs: HashSet<String>,
    /// Stateless tuning-exclusive CUDA modules unloaded after early startup tuning completed
    /// (skipped if `prepare_kernels_with_codec` is invoked again during progressive batch fitting).
    unloaded_early_modules: HashSet<String>,
    /// Host-only cold-wake replay metadata captured before tearing down early tuning graphs,
    /// moved into `DeviceReloadPlan` during VMM sleep initialization.
    cold_wake_tuning_graphs: Vec<sleep::ColdWakeTuningGraph>,
    reservations: Vec<(u64, usize)>,
    execution: Option<protobuf::wire::Execution>,
    // An integrated GPU (GB10) registers host memory without pinning it.
    integrated: bool,
    // Windows WDDM and devices lacking identity-addressed host registration back MappedHost via CUDA VMM.
    host_vmm: bool,
    events: HashMap<String, Handle>,
    cache: Option<flare_selene::CacheGeometry>,
    host_mappings: Vec<(u64, usize)>,
    #[cfg(unix)]
    host_mmap_spans: Vec<(u64, usize)>,
    #[cfg(unix)]
    host_registrations: Vec<u64>,
    /// Resolved `(min_compute_sms, max_cluster_size)` across non-worker graphs, cached after
    /// `preflight_green_partition` succeeds and consumed by `prepare_kernels`.
    resolved_graph_bounds: Option<(u32, u32)>,
    green_partition: Option<persistent_worker::GreenContextPartition>,
    persistent_worker: Option<Arc<persistent_worker::PersistentWorkerRuntime>>,
    async_transfers: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    grammar_delivery: Option<crate::grammar_delivery::Binding>,
    applied_stack_limit: Option<stack_limit::AutoStackLimit>,
    shared_cache_plan: Option<cache_memory::SharedCachePlan>,
    vmm_sleep: Option<Arc<std::sync::Mutex<sleep::RankVmmState>>>,
    kernel_stack: stack_limit::StackNeed,
}

// SAFETY: CUDA contexts may move between threads. Resource operations bind the
// owning context, and mutable ownership serializes loading and destruction.
unsafe impl Send for NativeResources {}

pub(super) fn merge_sorted_intervals(mut intervals: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    intervals.retain(|&(start, end)| start < end);
    intervals.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn storage_intervals<'a>(storages: impl Iterator<Item = &'a Storage>) -> Vec<(u64, u64)> {
    let intervals = storages
        .filter(|storage| storage.nbytes > 0)
        .filter_map(|storage| {
            storage
                .address
                .checked_add(storage.nbytes as u64)
                .map(|end| (storage.address, end))
        })
        .collect();
    merge_sorted_intervals(intervals)
}

fn peer_address_intervals(allocations: &HashMap<String, Storage>) -> Vec<(u64, u64)> {
    storage_intervals(
        allocations
            .values()
            .filter(|storage| matches!(storage.memory, Memory::Peer)),
    )
}

#[inline]
fn address_in_intervals(value: u64, intervals: &[(u64, u64)], floor: u64, ceiling: u64) -> bool {
    if value < floor || value >= ceiling {
        return false;
    }
    let idx = intervals.partition_point(|&(start, _)| start <= value);
    idx > 0 && value < intervals[idx - 1].1
}

#[inline]
fn intervals_overlap(start: u64, nbytes: u64, intervals: &[(u64, u64)]) -> bool {
    if nbytes == 0 || intervals.is_empty() {
        return false;
    }
    let Some(end) = start.checked_add(nbytes) else {
        return true;
    };
    let idx = intervals.partition_point(|&(_, interval_end)| interval_end <= start);
    idx < intervals.len() && intervals[idx].0 < end
}

/// Returns true if any little-endian 64-bit value in `bytes` falls inside a sorted, disjoint
/// address interval in `intervals`.
///
/// When `aligned_start` is `Some(alloc_offset)`, scans 8-byte boundaries aligned to the
/// allocation start (fast path for large stored payload buffers such as pointer tables).
/// When `None`, scans every 8-byte window (used for small kernel parameter blobs).
pub(super) fn contains_interval_address(
    bytes: &[u8],
    intervals: &[(u64, u64)],
    aligned_start: Option<usize>,
) -> bool {
    if intervals.is_empty() || bytes.len() < 8 {
        return false;
    }
    let floor = intervals[0].0;
    let ceiling = intervals.last().unwrap().1;
    if let Some(alloc_offset) = aligned_start {
        let skip = (8 - (alloc_offset % 8)) % 8;
        if skip >= bytes.len() {
            return false;
        }
        for chunk in bytes[skip..].chunks_exact(8) {
            let value = u64::from_le_bytes(chunk.try_into().unwrap());
            if address_in_intervals(value, intervals, floor, ceiling) {
                return true;
            }
        }
        false
    } else {
        for window in bytes.windows(8) {
            let value = u64::from_le_bytes(window.try_into().unwrap());
            if address_in_intervals(value, intervals, floor, ceiling) {
                return true;
            }
        }
        false
    }
}

fn relocation_targets_intervals(
    relocation: &Relocation,
    allocations: &HashMap<String, Storage>,
    direct_allocs: &HashSet<String>,
    intervals: &[(u64, u64)],
    fail_on_missing: bool,
) -> bool {
    if direct_allocs.contains(&relocation.target.allocation) {
        return true;
    }
    let Some(storage) = allocations.get(&relocation.target.allocation) else {
        return fail_on_missing;
    };
    let Some(target_address) = storage.address.checked_add(relocation.target.offset as u64) else {
        return true;
    };
    if intervals.is_empty() {
        return false;
    }
    if matches!(relocation.kind, RelocationKind::TensorMap) {
        return intervals_overlap(storage.address, storage.nbytes as u64, intervals);
    }
    let floor = intervals[0].0;
    let ceiling = intervals.last().unwrap().1;
    address_in_intervals(target_address, intervals, floor, ceiling)
}

fn reference_targets_intervals(
    reference: &Reference,
    width: Option<u64>,
    allocations: &HashMap<String, Storage>,
    direct_allocs: &HashSet<String>,
    intervals: &[(u64, u64)],
    fail_on_missing: bool,
) -> bool {
    if direct_allocs.contains(&reference.allocation) {
        return true;
    }
    let Some(storage) = allocations.get(&reference.allocation) else {
        return fail_on_missing;
    };
    let Some(address) = storage.address.checked_add(reference.offset as u64) else {
        return true;
    };
    if intervals.is_empty() {
        return false;
    }
    match width {
        Some(bytes) => intervals_overlap(address, bytes, intervals),
        None => address_in_intervals(
            address,
            intervals,
            intervals[0].0,
            intervals.last().unwrap().1,
        ),
    }
}

/// Computes the set of allocation names that are `Memory::Peer` or hold explicit relocations to
/// `Memory::Peer` / scanned peer-pointer-table spans, together with the merged sorted address
/// intervals covering both whole peer/relocated allocations and scanned peer-pointer-table spans.
fn collect_peer_referencing_allocations(
    core: &Core,
    allocations: &HashMap<String, Storage>,
    payload_peer_spans: &[(u64, u64)],
) -> (HashSet<String>, Vec<(u64, u64)>) {
    let mut peer_refs: HashSet<String> = allocations
        .iter()
        .filter(|(_, storage)| matches!(storage.memory, Memory::Peer))
        .map(|(name, _)| name.clone())
        .collect();
    let build_intervals = |names: &HashSet<String>| -> Vec<(u64, u64)> {
        let mut intervals =
            storage_intervals(names.iter().filter_map(|name| allocations.get(name)));
        intervals.extend_from_slice(payload_peer_spans);
        merge_sorted_intervals(intervals)
    };
    let intervals = loop {
        let intervals = build_intervals(&peer_refs);
        let before = peer_refs.len();
        for allocation in &core.allocations {
            if !peer_refs.contains(&allocation.name)
                && allocation.relocations.iter().any(|rel| {
                    relocation_targets_intervals(rel, allocations, &peer_refs, &intervals, false)
                })
            {
                peer_refs.insert(allocation.name.clone());
            }
        }
        if peer_refs.len() == before {
            break intervals;
        }
    };
    (peer_refs, intervals)
}

/// Referenced startup tuning graph names in manifest declaration order.
fn referenced_tuning_graph_names(execution: &protobuf::wire::Execution) -> Vec<String> {
    let referenced: HashSet<&str> = execution
        .graphs
        .iter()
        .flat_map(|graph| {
            graph
                .tuned_bindings
                .iter()
                .map(|binding| binding.tuning_graph.as_str())
        })
        .collect();
    execution
        .tuning_graphs
        .iter()
        .filter(|graph| referenced.contains(graph.name.as_str()))
        .map(|graph| graph.name.clone())
        .collect()
}

/// True when a core declares referenced startup tuning graphs without `Execution.async_transfers`,
/// making it a candidate for early pre-cache tuning execution and teardown.
fn core_has_early_tuning_candidates(core: &Core) -> bool {
    core.execution.as_ref().is_some_and(|execution| {
        execution.async_transfers.is_empty() && !referenced_tuning_graph_names(execution).is_empty()
    })
}

/// Transitive closure of storage not yet backed or published before `prepare_caches`:
/// runtime-sized allocations (`sizing.is_some()`), the `memory_capacity` buffer span,
/// payload-scanned pointer tables, and allocations with relocations targeting any of those.
type PeerAccessSet = (HashSet<String>, Vec<(u64, u64)>);

#[derive(Clone, Debug, Default)]
struct UnreadyAccessSet {
    allocations: HashSet<String>,
    intervals: Vec<(u64, u64)>,
    fail_closed: bool,
}

fn allocation_address_and_extent(
    allocation: &format::Allocation,
    allocations: &HashMap<String, Storage>,
) -> Option<(u64, u64)> {
    let storage = allocations.get(&allocation.name);
    let address = storage.map(|s| s.address).or(allocation.address)?;
    let extent = allocation
        .extent()
        .max(storage.map_or(0, |s| s.nbytes)) as u64;
    Some((address, extent))
}

fn resolve_memory_capacity_span(
    core: &Core,
    allocations: &HashMap<String, Storage>,
) -> std::result::Result<Option<(String, u64, u64)>, ()> {
    let Some(execution) = core.execution.as_ref() else {
        return Ok(None);
    };
    let Some(buffer) = execution
        .buffers
        .iter()
        .find(|buffer| buffer.name == "memory_capacity")
    else {
        return Ok(None);
    };
    let reference = buffer.reference.as_ref().ok_or(())?;
    let alloc = core
        .allocations
        .iter()
        .find(|allocation| allocation.name == reference.allocation)
        .ok_or(())?;
    let (base, extent) = allocation_address_and_extent(alloc, allocations).ok_or(())?;
    let end_offset = reference.offset.checked_add(buffer.nbytes).ok_or(())?;
    if buffer.nbytes == 0 || end_offset > extent {
        return Err(());
    }
    let start = base.checked_add(reference.offset).ok_or(())?;
    let end = start.checked_add(buffer.nbytes).ok_or(())?;
    Ok(Some((reference.allocation.clone(), start, end)))
}

fn seed_unready_intervals(
    core: &Core,
    allocations: &HashMap<String, Storage>,
) -> Option<Vec<(u64, u64)>> {
    let memory_capacity = resolve_memory_capacity_span(core, allocations).ok()?;
    let mut intervals = Vec::new();
    for allocation in &core.allocations {
        if allocation.sizing.is_none() {
            continue;
        }
        let (base, extent) = allocation_address_and_extent(allocation, allocations)?;
        if extent > 0 {
            let end = base.checked_add(extent)?;
            intervals.push((base, end));
        }
    }
    if let Some((_, start, end)) = memory_capacity
        && start < end
    {
        intervals.push((start, end));
    }
    Some(merge_sorted_intervals(intervals))
}

fn collect_unready_referencing_allocations(
    core: &Core,
    allocations: &HashMap<String, Storage>,
    payload_unready_spans: &[(u64, u64)],
) -> UnreadyAccessSet {
    let Some(mut base_intervals) = seed_unready_intervals(core, allocations) else {
        return UnreadyAccessSet {
            fail_closed: true,
            ..Default::default()
        };
    };
    base_intervals.extend_from_slice(payload_unready_spans);
    let base_intervals = merge_sorted_intervals(base_intervals);
    let mut unready_allocs: HashSet<String> = core
        .allocations
        .iter()
        .filter(|allocation| allocation.sizing.is_some())
        .map(|allocation| allocation.name.clone())
        .collect();
    let build_intervals = |names: &HashSet<String>| -> Option<Vec<(u64, u64)>> {
        let mut intervals = base_intervals.clone();
        for name in names {
            let Some(storage) = allocations.get(name) else {
                continue;
            };
            if storage.nbytes > 0 {
                let end = storage.address.checked_add(storage.nbytes as u64)?;
                intervals.push((storage.address, end));
            }
        }
        Some(merge_sorted_intervals(intervals))
    };
    let intervals = loop {
        let Some(intervals) = build_intervals(&unready_allocs) else {
            return UnreadyAccessSet {
                fail_closed: true,
                ..Default::default()
            };
        };
        let before = unready_allocs.len();
        for allocation in &core.allocations {
            if !unready_allocs.contains(&allocation.name)
                && allocation.relocations.iter().any(|rel| {
                    relocation_targets_intervals(rel, allocations, &unready_allocs, &intervals, true)
                })
            {
                unready_allocs.insert(allocation.name.clone());
            }
        }
        if unready_allocs.len() == before {
            break intervals;
        }
    };
    UnreadyAccessSet {
        allocations: unready_allocs,
        intervals,
        fail_closed: false,
    }
}

fn memset_byte_span(pitch: usize, element_size: u32, width: usize, height: usize) -> Option<u64> {
    let row_bytes = (width as u64).checked_mul(u64::from(element_size))?;
    if height <= 1 {
        Some(row_bytes)
    } else {
        let rows = (height - 1) as u64;
        rows.checked_mul(pitch as u64)?.checked_add(row_bytes)
    }
}

/// Inspect one graph node and return `true` if it may access storage not yet ready before
/// `prepare_caches` (runtime-sized allocations, `memory_capacity`, transitive pointer tables,
/// or modules whose globals reference unready storage).
fn node_unready_usage(
    node: &Node,
    function_modules: &HashMap<usize, &str>,
    allocations: &HashMap<String, Storage>,
    unready: &UnreadyAccessSet,
    unready_modules: &HashSet<String>,
) -> bool {
    if unready.fail_closed {
        return true;
    }
    let ref_is_unready = |reference: &Reference, width: Option<u64>| -> bool {
        reference_targets_intervals(
            reference,
            width,
            allocations,
            &unready.allocations,
            &unready.intervals,
            true,
        )
    };
    let blob_is_unready = |blob: &Blob| -> bool {
        blob.relocations.iter().any(|rel| {
            relocation_targets_intervals(
                rel,
                allocations,
                &unready.allocations,
                &unready.intervals,
                true,
            )
        }) || contains_interval_address(&blob.data, &unready.intervals, None)
    };
    match node {
        Node::Copy {
            source,
            destination,
            nbytes,
        } => {
            ref_is_unready(source, Some(*nbytes as u64))
                || ref_is_unready(destination, Some(*nbytes as u64))
        }
        Node::Memset {
            destination,
            pitch,
            element_size,
            width,
            height,
            ..
        } => match memset_byte_span(*pitch, *element_size, *width, *height) {
            Some(span) => ref_is_unready(destination, Some(span)),
            None => true,
        },
        Node::Kernel {
            function,
            arguments,
            attributes,
            ..
        } => {
            let module_unready = function_modules
                .get(function)
                .is_some_and(|module| unready_modules.contains(*module));
            let arg_unready = arguments.iter().any(blob_is_unready)
                || attributes
                    .iter()
                    .any(|attr| blob_is_unready(&attr.value));
            module_unready || arg_unready
        }
        Node::Empty | Node::EventWait { .. } => false,
        Node::BatchMemOp { ops, .. } => ops.iter().any(|op| {
            op.address()
                .is_some_and(|target| ref_is_unready(target, op.access_width().map(|w| w as u64)))
        }),
    }
}

/// Validate that a tuning graph's `status_buffer` and every declared `output` live in fixed
/// `Memory::Device | Memory::MappedHost` storage disjoint from unready intervals, returning
/// `status_address` when valid.
fn validate_early_tuning_buffers(
    core: &Core,
    allocations: &HashMap<String, Storage>,
    tuner: &protobuf::wire::TuningGraph,
    unready: &UnreadyAccessSet,
) -> Option<u64> {
    if unready.fail_closed || tuner.outputs.is_empty() {
        return None;
    }
    let execution = core.execution.as_ref()?;
    let alloc_is_fixed = |name: &str| {
        core.allocations
            .iter()
            .find(|a| a.name == name)
            .is_some_and(|a| a.sizing.is_none())
    };
    let resolve_buf = |buffer_name: &str| -> Option<(&protobuf::wire::Buffer, &Storage, u64, usize)> {
        if buffer_name == "memory_capacity" {
            return None;
        }
        let buffer = execution.buffers.iter().find(|b| b.name == buffer_name)?;
        let reference = buffer.reference.as_ref()?;
        if !alloc_is_fixed(&reference.allocation)
            || unready.allocations.contains(&reference.allocation)
        {
            return None;
        }
        let storage = allocations.get(&reference.allocation)?;
        if !matches!(storage.memory, Memory::Device | Memory::MappedHost) {
            return None;
        }
        let nbytes = usize::try_from(buffer.nbytes).ok()?;
        let offset = usize::try_from(reference.offset).ok()?;
        if offset.checked_add(nbytes).is_none_or(|end| end > storage.nbytes) {
            return None;
        }
        let address = storage.address.checked_add(offset as u64)?;
        if intervals_overlap(address, nbytes as u64, &unready.intervals) {
            return None;
        }
        Some((buffer, storage, address, nbytes))
    };
    let (status_buf, _, status_address, status_nbytes) = resolve_buf(&tuner.status_buffer)?;
    if status_buf.dtype != "int32"
        || status_buf.shape != [1]
        || status_buf.strides != [1]
        || status_nbytes != 4
    {
        return None;
    }
    for output_name in &tuner.outputs {
        resolve_buf(output_name)?;
    }
    Some(status_address)
}

/// Read-only view over either an active [`Core`] or an unpruned [`selection::BatchCatalog`]
/// used to evaluate early startup tuning declaration order and tuning-exclusive modules without
/// cloning catalog vectors.
#[derive(Clone, Copy)]
struct CatalogView<'a> {
    modules: &'a [format::Module],
    functions: &'a [format::Function],
    graphs: &'a [format::Graph],
    execution: Option<&'a protobuf::wire::Execution>,
}

impl<'a> CatalogView<'a> {
    fn from_core(core: &'a Core) -> Self {
        Self {
            modules: &core.modules,
            functions: &core.functions,
            graphs: &core.graphs,
            execution: core.execution.as_ref(),
        }
    }
}

/// Select the longest uncompleted prefix of startup tuning graphs in declaration order
/// (`full_tuning_order`, or `execution`'s referenced tuning graphs when non-progressive) that is
/// unanimously eligible across all local ranks. Stopping at the first uncompleted producer that
/// is absent from the active catalog or ineligible on any rank preserves manifest declaration
/// order across both cross-rank execution and progressive single-GPU batch fitting.
fn select_unanimous_early_tuning_prefix(
    execution: &protobuf::wire::Execution,
    full_tuning_order: Option<&[String]>,
    already_completed: &HashSet<String>,
    per_rank_eligible: &[&HashSet<String>],
    multi_host_cluster: bool,
    has_roce: bool,
) -> Vec<String> {
    if multi_host_cluster
        || has_roce
        || !execution.async_transfers.is_empty()
        || per_rank_eligible.is_empty()
    {
        return Vec::new();
    }
    let active_order = referenced_tuning_graph_names(execution);
    let order = full_tuning_order.unwrap_or(&active_order);
    let mut selected = Vec::new();
    for name in order {
        if already_completed.contains(name) {
            continue;
        }
        if per_rank_eligible.iter().all(|eligible| eligible.contains(name)) {
            selected.push(name.clone());
        } else {
            break;
        }
    }
    selected
}

/// Identify stateless CUDA modules referenced exclusively by `completed_early` tuning graphs
/// across `catalog` (never by any surviving serving graph, non-early tuning graph, persistent
/// worker, queued copy helper, or GPU KV codec module, and carrying no module globals).
fn collect_tuning_exclusive_stateless_modules(
    catalog: CatalogView<'_>,
    completed_early: &HashSet<String>,
    codec_gpu_module: Option<&str>,
) -> HashSet<String> {
    if completed_early.is_empty() {
        return HashSet::new();
    }
    let mut early_fn_ids = HashSet::new();
    let mut retained_fn_ids = HashSet::new();
    for graph in catalog.graphs {
        if completed_early.contains(&graph.name) {
            early_fn_ids.extend(graph.functions.iter().copied());
        } else {
            retained_fn_ids.extend(graph.functions.iter().copied());
        }
    }
    let early_modules: HashSet<&str> = catalog
        .functions
        .iter()
        .filter(|func| early_fn_ids.contains(&func.id))
        .map(|func| func.module.as_str())
        .collect();
    let retained_modules: HashSet<&str> = catalog
        .functions
        .iter()
        .filter(|func| retained_fn_ids.contains(&func.id))
        .map(|func| func.module.as_str())
        .collect();
    catalog
        .modules
        .iter()
        .filter(|module| {
            early_modules.contains(module.name.as_str())
                && !retained_modules.contains(module.name.as_str())
                && module.globals.is_empty()
                && module.name != crate::queued_copy::MODULE_NAME
                && codec_gpu_module != Some(module.name.as_str())
        })
        .map(|module| module.name.clone())
        .collect()
}

/// Inspect one graph node and return `(has_peer_copy_node, has_peer_access)`.
///
/// `has_peer_copy_node` is true strictly for `Node::Copy` with a `Memory::Peer` endpoint.
/// `has_peer_access` is true whenever the node references `Memory::Peer` through a copy,
/// memset, batch memory operation, kernel argument or attribute relocation, inline fixed
/// address into a peer or peer-pointer-table allocation, or a module whose globals
/// reference `Memory::Peer`.
fn node_peer_usage(
    node: &Node,
    function_modules: &HashMap<usize, &str>,
    allocations: &HashMap<String, Storage>,
    peer_refs: &HashSet<String>,
    peer_ref_intervals: &[(u64, u64)],
    peer_modules: &HashSet<String>,
) -> (bool, bool) {
    let is_direct_peer = |reference: &Reference| {
        allocations
            .get(&reference.allocation)
            .is_some_and(|storage| matches!(storage.memory, Memory::Peer))
    };
    let ref_is_peer = |reference: &Reference, width: Option<u64>| {
        reference_targets_intervals(
            reference,
            width,
            allocations,
            peer_refs,
            peer_ref_intervals,
            false,
        )
    };
    let blob_references_peer = |blob: &Blob| {
        blob.relocations.iter().any(|rel| {
            relocation_targets_intervals(rel, allocations, peer_refs, peer_ref_intervals, false)
        }) || contains_interval_address(&blob.data, peer_ref_intervals, None)
    };
    match node {
        Node::Copy {
            source,
            destination,
            nbytes,
        } => {
            let copy_peer = is_direct_peer(source) || is_direct_peer(destination);
            let access_peer = copy_peer
                || ref_is_peer(source, Some(*nbytes as u64))
                || ref_is_peer(destination, Some(*nbytes as u64));
            (copy_peer, access_peer)
        }
        Node::Memset {
            destination,
            pitch,
            element_size,
            width,
            height,
            ..
        } => (
            false,
            match memset_byte_span(*pitch, *element_size, *width, *height) {
                Some(span) => ref_is_peer(destination, Some(span)),
                None => true,
            },
        ),
        Node::Kernel {
            function,
            arguments,
            attributes,
            ..
        } => {
            let module_peer = function_modules
                .get(function)
                .is_some_and(|module| peer_modules.contains(*module));
            let arg_peer = arguments.iter().any(blob_references_peer)
                || attributes
                    .iter()
                    .any(|attr| blob_references_peer(&attr.value));
            (false, module_peer || arg_peer)
        }
        Node::Empty | Node::EventWait { .. } => (false, false),
        Node::BatchMemOp { ops, .. } => (
            false,
            ops.iter().any(|op| {
                op.address()
                    .is_some_and(|target| ref_is_peer(target, op.access_width().map(|w| w as u64)))
            }),
        ),
    }
}

unsafe fn device_sm_count(driver: &Driver, device: i32) -> Result<u32> {
    let mut raw_device_sms = 0;
    unsafe {
        driver.check(
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
            (driver.device_attribute)(&mut raw_device_sms, 16, device),
        )?;
    }
    u32::try_from(raw_device_sms)
        .ok()
        .filter(|&sms| sms > 0)
        .ok_or_else(|| invalid("device reported non-positive SM count"))
}

fn validate_retained_dependencies(
    graph_name: &str,
    mut declared: Vec<(usize, usize, [u8; 8])>,
    sources: &[Handle],
    destinations: &[Handle],
    data: &[[u8; 8]],
) -> Result<()> {
    if sources.len() != declared.len()
        || destinations.len() != declared.len()
        || data.len() != declared.len()
    {
        return Err(invalid(format!(
            "graph {graph_name}: driver retains {} dependencies, core declares {}",
            sources.len(),
            declared.len()
        )));
    }
    let mut observed: Vec<(usize, usize, [u8; 8])> = sources
        .iter()
        .zip(destinations.iter())
        .zip(data.iter())
        .map(|((&s, &d), &a)| (s as usize, d as usize, a))
        .collect();
    declared.sort_unstable();
    observed.sort_unstable();
    if declared != observed {
        return Err(invalid(format!(
            "graph {graph_name}: driver retained dependency annotations do not match declared edges"
        )));
    }
    Ok(())
}

fn validate_graph_sm_bounds(
    graph_name: &str,
    min_compute_sms: u32,
    max_cluster_size: u32,
    avail_sms: u32,
    is_partition: bool,
    codec_hint: &str,
) -> Result<()> {
    let scope = if is_partition { "partition" } else { "device" };
    let hint = if is_partition { codec_hint } else { "" };
    if min_compute_sms > avail_sms {
        return Err(invalid(format!(
            "graph {graph_name} requires at least {min_compute_sms} compute SMs, but {scope} has {avail_sms} SMs{hint}",
        )));
    }
    if max_cluster_size > avail_sms {
        return Err(invalid(format!(
            "graph {graph_name} declares cluster size {max_cluster_size}, exceeding {scope} SM count {avail_sms}{hint}",
        )));
    }
    Ok(())
}

fn clamp_cooperative_grid(mut grid: [u32; 3], capacity: u64) -> Result<[u32; 3]> {
    let axis = (0..3).max_by_key(|&axis| grid[axis]).unwrap();
    let plane = u64::from(grid[(axis + 1) % 3]) * u64::from(grid[(axis + 2) % 3]);
    let max_workers = capacity / plane;
    if max_workers == 0 {
        return Err(invalid(format!(
            "cooperative kernel grid {grid:?} cannot fit {capacity} resident CTAs by reducing one dimension",
        )));
    }
    grid[axis] = u64::from(grid[axis]).min(max_workers) as u32;
    Ok(grid)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn plan_cooperative_grid(
    grid: [u32; 3],
    capacity: u64,
    policy: CooperativeGridPolicy,
    launch_too_large: bool,
    graph_name: &str,
    symbol: &str,
    blocks_per_sm: i32,
    avail_sms: u32,
    codec_hint: &str,
) -> Result<Option<[u32; 3]>> {
    plan_cooperative_grid_for_cluster(
        grid,
        capacity,
        None,
        policy,
        launch_too_large,
        graph_name,
        symbol,
        blocks_per_sm,
        avail_sms,
        codec_hint,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_cooperative_grid_for_cluster(
    grid: [u32; 3],
    sm_capacity: u64,
    active_cluster_cta_cap: Option<u64>,
    policy: CooperativeGridPolicy,
    launch_too_large: bool,
    graph_name: &str,
    symbol: &str,
    blocks_per_sm: i32,
    avail_sms: u32,
    codec_hint: &str,
    regular_dims: Option<[u32; 3]>,
    preferred_dims: Option<[u32; 3]>,
) -> Result<Option<[u32; 3]>> {
    if let Some(reg_dims) = regular_dims {
        validate_recorded_cluster_grid_divisibility(
            graph_name,
            grid,
            reg_dims,
            preferred_dims,
            codec_hint,
        )?;
    }
    let capacity = active_cluster_cta_cap.map_or(sm_capacity, |cap| sm_capacity.min(cap));
    let total_ctas = u64::from(grid[0])
        .checked_mul(u64::from(grid[1]))
        .and_then(|xy| xy.checked_mul(u64::from(grid[2])))
        .ok_or_else(|| invalid("cooperative kernel grid size overflow"))?;
    if !launch_too_large && total_ctas <= capacity {
        return Ok(None);
    }
    let cap_detail = match active_cluster_cta_cap {
        Some(cluster_cap) if cluster_cap < sm_capacity => {
            format!(
                "{cluster_cap} active-cluster CTAs, capped below {blocks_per_sm} blocks/SM * {avail_sms} SMs"
            )
        }
        _ => format!("{blocks_per_sm} blocks/SM * {avail_sms} SMs"),
    };
    if policy == CooperativeGridPolicy::Fixed {
        if total_ctas > capacity {
            return Err(invalid(format!(
                "graph {graph_name} fixed-grid cooperative kernel {symbol} requires grid {grid:?} ({total_ctas} CTAs), exceeding resident capacity {capacity} ({cap_detail}){codec_hint}",
            )));
        }
        return Err(invalid(format!(
            "graph {graph_name} fixed-grid cooperative kernel {symbol} with grid {grid:?} ({total_ctas} CTAs) was rejected by CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (estimated resident capacity {capacity} = {cap_detail}){codec_hint}",
        )));
    }
    let clamped = clamp_cooperative_grid_for_cluster(grid, capacity, regular_dims, preferred_dims)?;
    if clamped == grid {
        debug_assert!(launch_too_large);
        return Err(invalid(format!(
            "graph {graph_name} cooperative kernel {symbol} with grid {grid:?} ({total_ctas} CTAs) was rejected by CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE despite estimated resident capacity {capacity} ({cap_detail}){codec_hint}",
        )));
    }
    Ok(Some(clamped))
}

/// Clamp a cooperative clustered grid strictly along its largest dimension (preserving the other
/// two axes per the cooperative launch contract). Validates CUDA's `preferredClusterDim` contract
/// (X/Y positive integer multiples of regular X/Y, Z equal to regular Z) and rounds down to a
/// cluster multiple only when `capacity` actually reduces the largest axis. When `preferred_dims`
/// is present, clamps to a positive multiple of `preferred_dims` (which is already a multiple of
/// `regular_dims`) and fails closed if `capacity` cannot fit one preferred cluster rather than
/// silently dropping attribute 11 before CUDA can validate `__launch_bounds__`.
fn clamp_cooperative_grid_for_cluster(
    mut grid: [u32; 3],
    capacity: u64,
    regular_dims: Option<[u32; 3]>,
    preferred_dims: Option<[u32; 3]>,
) -> Result<[u32; 3]> {
    let Some(reg_dims) = regular_dims else {
        return clamp_cooperative_grid(grid, capacity);
    };
    if let Some(pref_dims) = preferred_dims {
        validate_preferred_cluster_multiple(None, reg_dims, pref_dims, "")?;
    }
    let axis = (0..3).max_by_key(|&axis| grid[axis]).unwrap();
    let plane = u64::from(grid[(axis + 1) % 3]) * u64::from(grid[(axis + 2) % 3]);
    let max_workers = capacity / plane;
    if max_workers == 0 {
        return Err(invalid(format!(
            "cooperative kernel grid {grid:?} cannot fit {capacity} resident CTAs by reducing one dimension",
        )));
    }
    if max_workers >= u64::from(grid[axis]) {
        return Ok(grid);
    }
    let reduced = max_workers as u32;
    let effective_dims = preferred_dims.unwrap_or(reg_dims);
    let step = effective_dims[axis].max(1);
    let clamped = reduced - (reduced % step);
    if clamped == 0 {
        return Err(invalid(format!(
            "cooperative kernel grid {grid:?} cannot fit one cluster ({effective_dims:?}) within {capacity} resident CTAs by reducing its largest dimension",
        )));
    }
    grid[axis] = clamped;
    Ok(grid)
}

/// An accepted core from either on-disk format, ready for a loader entry point.
pub enum ModelCore {
    Legacy(AuthorizedCore),
    Payload(PayloadAuthorizedCore),
}

impl ModelCore {
    /// Open and authorize a core, selecting the deployment and rank to serve.
    pub fn open(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
    ) -> Result<Self> {
        match NativeResources::core_format(path)? {
            CoreFormat::Payload => {
                let verified = PayloadVerifiedCore::open(path, publishers, selection)?;
                Ok(Self::Payload(verified.authorize(accepted, verify_weights)?))
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                Ok(Self::Legacy(verified.authorize(accepted, verify_weights)?))
            }
        }
    }
}

/// On-disk prepared-core formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreFormat {
    /// Signed format-4 and format-6 logical-resource cores read through the archive.
    Legacy,
    /// Payload-identity cores read through pinned payload containers.
    Payload,
}

fn payload_selection(deployment: usize, rank: u32) -> crate::core::protection::Selection {
    crate::core::protection::Selection::Deployment {
        deployment,
        rank: Some(rank),
    }
}

impl NativeResources {
    /// Load compiled code and persistent storage, then bind and instantiate graphs.
    ///
    /// # Safety
    /// The core must be trusted. Its kernels and declared bindings must obey
    /// CUDA's memory and execution contracts, including any mapped host access.
    /// Cooperative kernels declaring `COOPERATIVE_GRID_POLICY_FIXED` require
    /// exact captured grids and fail loading when resident capacity is exceeded;
    /// kernels with `COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS` or
    /// `COOPERATIVE_GRID_POLICY_UNSPECIFIED` must tolerate fewer worker CTAs
    /// in the largest grid dimension.
    /// This method makes the owner's context current on the calling thread.
    pub unsafe fn load(authorized: AuthorizedCore, ordinal: i32) -> Result<Self> {
        authorized.require_loadable()?;
        let (archive, mut index) = match authorized.kind {
            protection::AuthorizedKind::Legacy { archive, index } => (archive, index),
            protection::AuthorizedKind::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                return unsafe { payload.load(0, ordinal) };
            }
        };
        if index.ranks.len() != 1 || !index.peer_memory.is_empty() || index.engram.is_some() {
            return Err(invalid("resource loader requires one independent rank"));
        }
        let core = protobuf::decode(index.ranks.remove(0))?;
        unsafe { Self::load_prepared(&archive, core, ordinal) }
    }

    /// Load an accepted core from either format.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_any(core: ModelCore, ordinal: i32) -> Result<Self> {
        match core {
            ModelCore::Legacy(authorized) => unsafe { Self::load(authorized, ordinal) },
            ModelCore::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                unsafe { payload.load(0, ordinal) }
            }
        }
    }

    /// Detect the carrier from the safetensors header before applying its reader.
    /// Logical-resource and payload readers validate their own framing and metadata.
    pub fn core_format(path: &Path) -> Result<CoreFormat> {
        let path = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_owned()
        };
        match crate::core::reader::declared_format(&path)? {
            Some(format) if format == crate::core::container::PAYLOAD_FORMAT => {
                Ok(CoreFormat::Payload)
            }
            _ => Ok(CoreFormat::Legacy),
        }
    }

    /// Load one rank of the selected deployment from either format.
    ///
    /// Each carrier authenticates the selected rank and validates its prepared
    /// execution contract before replay.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_selected(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
        ordinal: i32,
    ) -> Result<Self> {
        match Self::core_format(path)? {
            CoreFormat::Payload => {
                let selected = match selection {
                    crate::core::protection::Selection::Deployment {
                        deployment,
                        rank: Some(rank),
                    } => payload_selection(deployment, rank),
                    crate::core::protection::Selection::Deployment { rank: None, .. } => {
                        return Err(invalid(
                            "loading one rank requires a selected rank; use the model loader",
                        ));
                    }
                    crate::core::protection::Selection::Catalog => {
                        return Err(invalid("catalog verification cannot be loaded"));
                    }
                };
                let core = ModelCore::open(path, publishers, selected, accepted, verify_weights)?;
                unsafe { Self::load_any(core, ordinal) }
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                let authorized = verified.authorize(accepted, verify_weights)?;
                unsafe { Self::load(authorized, ordinal) }
            }
        }
    }

    /// Load one already-adapted rank description from files the caller opened and pinned.
    ///
    /// This is the payload-format entry point: the description came from an authenticated core
    /// body, and every resource key resolves inside one of the caller's containers.
    ///
    /// # Safety
    /// The core must be trusted and obey the CUDA execution contract, and the files it reads
    /// must stay open for the returned owner's lifetime.
    pub(in crate::runtime_core) unsafe fn load_prepared<F: payload::Files>(
        files: &F,
        core: Core,
        ordinal: i32,
    ) -> Result<Self> {
        core.validate()?;
        if core.allocations.iter().any(|a| a.sizing.is_some()) {
            return Err(invalid(
                "runtime-sized storage requires a memory model plan",
            ));
        }
        let phase = StartupProgress::silent().phase("Load model", None);
        let va_guard = va_guard::acquire(std::slice::from_ref(&core));
        let mut owner = unsafe { Self::initialize(&core, ordinal)? };
        unsafe {
            owner.preflight_green_partition(files, &core, false)?;
            owner.reserve(&core)?;
            owner.allocate(&core, &phase)?;
            drop(va_guard);
            owner.load_payload(files, &core, &phase, 1)?;
            owner.prepare_kernels(files, &core, &phase, None, false)?;
            owner.prepare_graphs(files, &core, &phase)?;
            owner.functions.clear();
        }
        phase.finish("");
        Ok(owner)
    }

    unsafe fn initialize(core: &Core, ordinal: i32) -> Result<Self> {
        unsafe { Self::initialize_with_options(core, ordinal, false) }
    }

    unsafe fn initialize_with_options(
        core: &Core,
        ordinal: i32,
        reserve_codec_partition: bool,
    ) -> Result<Self> {
        let driver = Arc::new(Driver::load()?);
        // SAFETY: Driver signatures are checked against cuda.h; output storage is
        // valid, and CUDA initialization precedes all context/resource operations.
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            for (attribute, expected) in [75, 76].into_iter().zip(core.architecture) {
                let mut value = 0;
                driver.check(
                    "cuDeviceGetAttribute",
                    (driver.device_attribute)(&mut value, attribute, device),
                )?;
                if value != expected {
                    return Err(invalid("core GPU architecture does not match device"));
                }
            }
            let device_sms = device_sm_count(&driver, device)?;
            for graph in &core.graphs {
                validate_graph_sm_bounds(
                    &graph.name,
                    graph.min_compute_sms,
                    graph.max_cluster_size,
                    device_sms,
                    false,
                    "",
                )?;
            }
            let mut integrated = 0;
            driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (driver.device_attribute)(&mut integrated, driver::CU_DEVICE_ATTRIBUTE_INTEGRATED, device),
            )?;
            let host_vmm = host::use_host_vmm(&driver, device)?;
            if let Some(execution) = core.execution.as_ref()
                && execution.persistent_workers.len() > 1
            {
                return Err(invalid(
                    "at most one persistent worker is supported per rank",
                ));
            }
            let wants_worker = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first());
            let partition_request = persistent_worker::PartitionRequest::from_options(
                wants_worker.map(|w| w.worker_sm_count),
                reserve_codec_partition,
            )?;
            let check_ctx = |operation: &str, status| -> Result<()> {
                let result = driver.check(operation, status);
                #[cfg(target_os = "linux")]
                let result = result.map_err(|error| {
                    let meminfo = (integrated != 0 && status == driver::CUDA_ERROR_OUT_OF_MEMORY)
                        .then(memory::LinuxMemInfo::read)
                        .flatten();
                    memory::enrich_integrated_ctx_oom(error, meminfo)
                });
                result
            };
            let mut context = null_mut();
            let primary_context = if let Some(request) = partition_request {
                if driver.green_ctx.is_none() {
                    if request.worker_sms().is_some() {
                        return Err(invalid(
                            "persistent worker requires CUDA driver Green Context APIs",
                        ));
                    }
                    return Err(invalid(format!(
                        "GPU prefix-cache compression requires CUDA driver Green Context APIs{}",
                        persistent_worker::CPU_CODEC_HINT
                    )));
                }
                // PyTorch records deprecated CU_CTX_MAP_HOST (0x08) from cuCtxGetFlags();
                // CUDA 11+ contexts always map host memory and cuDevicePrimaryCtxSetFlags_v2
                // rejects the bit with CUDA_ERROR_INVALID_VALUE.
                const CU_CTX_MAP_HOST: u32 = 0x08;
                let primary_flags = core.context.flags & !CU_CTX_MAP_HOST;
                if primary_flags != 0 {
                    let status = (driver.primary_ctx_set_flags)(device, primary_flags);
                    if status != 0 && status != driver::CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE {
                        driver.check("cuDevicePrimaryCtxSetFlags_v2", status)?;
                    }
                }
                check_ctx(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut context, device),
                )?;
                true
            } else {
                check_ctx(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, core.context.flags, device),
                )?;
                false
            };
            let owner = Self {
                driver,
                context,
                primary_context,
                #[cfg(windows)]
                wddm_adapter: Default::default(),
                device,
                rank: 0,
                peer_readers: HashMap::new(),
                allocations: HashMap::new(),
                modules: vec![],
                functions: HashMap::new(),
                templates: vec![],
                executables: vec![],
                names: vec![],
                peer_copy_graphs: vec![],
                peer_access_graphs: vec![],
                gate_peer_access: false,
                peer_table_spans: Vec::new(),
                peer_refs: None,
                peer_modules: HashSet::new(),
                unready_table_spans: Vec::new(),
                unready_refs: None,
                unready_modules: HashSet::new(),
                eligible_early_tuning_graphs: HashSet::new(),
                completed_early_tuning_graphs: HashSet::new(),
                unloaded_early_modules: HashSet::new(),
                cold_wake_tuning_graphs: Vec::new(),
                reservations: vec![],
                execution: core.execution.clone(),
                integrated: integrated != 0,
                host_vmm,
                events: HashMap::new(),
                cache: None,
                host_mappings: Vec::new(),
                #[cfg(unix)]
                host_mmap_spans: Vec::new(),
                #[cfg(unix)]
                host_registrations: Vec::new(),
                resolved_graph_bounds: None,
                green_partition: None,
                persistent_worker: None,
                async_transfers: Vec::new(),
                grammar_delivery: None,
                applied_stack_limit: None,
                shared_cache_plan: None,
                vmm_sleep: None,
                kernel_stack: stack_limit::StackNeed::Empty,
            };
            if !primary_context {
                let configured = (|| -> Result<()> {
                    // Defer CU_LIMIT_STACK_SIZE until prepare_kernels analyzes the cubins
                    // once in memory so we never pre-size the context at the inflated default.
                    apply_driver_context_limits(
                        &owner.driver,
                        device,
                        &core.context.limits,
                        Some(stack_limit::STACK_LIMIT_ID),
                        None,
                    )?;
                    owner.driver.check(
                        "cuCtxSetCacheConfig",
                        (owner.driver.context_cache)(core.context.cache),
                    )
                })();
                // Creation pushes the context; later operations bind it without
                // retaining creation-stack entries that could outlive the owner.
                let mut popped = null_mut();
                let restored = owner.driver.check(
                    "cuCtxPopCurrent_v2",
                    (owner.driver.context_pop)(&mut popped),
                );
                configured?;
                restored?;
                if popped != owner.context {
                    return Err(invalid(
                        "CUDA context creation stack differs from its owner",
                    ));
                }
            }
            Ok(owner)
        }
    }

    pub(super) fn pci_bus_id(&self) -> Result<String> {
        let mut buf = [0 as std::ffi::c_char; 32];
        // SAFETY: `self.driver` initialized CUDA and `self.device` is a valid device handle.
        unsafe {
            self.driver.check(
                "cuDeviceGetPCIBusId",
                (self.driver.device_pci_bus_id)(
                    buf.as_mut_ptr(),
                    buf.len() as std::ffi::c_int,
                    self.device,
                ),
            )?;
            Ok(std::ffi::CStr::from_ptr(buf.as_ptr())
                .to_string_lossy()
                .into_owned())
        }
    }

    fn address(&self, reference: &Reference) -> u64 {
        self.allocations[&reference.allocation].address + reference.offset as u64
    }

    fn relocate(&self, data: &mut [u8], relocation: &Relocation, offset: usize) -> Result<()> {
        relocate_with_address(
            &self.driver,
            self.address(&relocation.target),
            data,
            relocation,
            offset,
        )
    }

    unsafe fn reserve(&mut self, core: &Core) -> Result<()> {
        let driver = &self.driver;
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let bits = address_space::virtual_address_bits(self.device);
            for reservation in &core.reservations {
                address_space::check_fits(
                    "core reservation",
                    reservation.address,
                    reservation.nbytes as u64,
                    bits,
                )
                .map_err(|error| invalid(format!("{error}; re-export the core for this GPU")))?;
                let mut address = 0;
                driver.check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut address, reservation.nbytes, 0, reservation.address, 0),
                )?;
                self.reservations.push((address, reservation.nbytes));
                if address != reservation.address {
                    return Err(invalid(format!(
                        "CUDA address collision: requested {:#x}, reserved {address:#x}",
                        reservation.address
                    )));
                }
            }
        }
        Ok(())
    }

    /// Split `allocate()` into device-only allocation so mapped-host VMA preparation and
    /// pre-faulting can overlap with device weight loading.
    unsafe fn allocate_device(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        let driver = self.driver.clone();
        // SAFETY: Core validation bounds all indexes and relocation fields.
        // Every CUDA resource is immediately retained by self for error cleanup.
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let footprint = core
                .allocations
                .iter()
                .filter(|allocation| {
                    matches!(allocation.memory, Memory::Device)
                        && !self
                            .allocations
                            .get(&allocation.name)
                            .is_some_and(|a| a.nbytes > 0)
                })
                .try_fold(0usize, |total, allocation| {
                    total.checked_add(allocation.nbytes)
                })
                .ok_or_else(|| invalid("core device footprint overflows address space"))?;
            let free = self.available_memory()?;
            if footprint > free {
                return Err(invalid(format!(
                    "core needs {footprint} device bytes; only {free} are free"
                )));
            }
            for allocation in &core.allocations {
                phase.check_cancelled()?;
                if matches!(allocation.memory, Memory::MappedHost)
                    || self
                        .allocations
                        .get(&allocation.name)
                        .is_some_and(|a| a.nbytes > 0)
                {
                    continue;
                }
                if allocation.sizing.is_some() {
                    self.allocations.insert(
                        allocation.name.clone(),
                        Storage {
                            base: 0,
                            address: allocation.address.unwrap(),
                            nbytes: 0,
                            memory: allocation.memory,
                            fixed: true,
                            mappings: Vec::new(),
                        },
                    );
                    continue;
                }
                let mut base = 0;
                let size = allocation.nbytes + allocation.alignment - 1;
                let address = if let Some(address) = allocation.address {
                    match allocation.memory {
                        Memory::Device => {
                            let properties = AllocationProperties {
                                kind: 1,
                                handles: 0,
                                location: Location {
                                    kind: 1,
                                    device: self.device,
                                },
                                windows: null_mut(),
                                flags: [0; 8],
                            };
                            let mut physical = 0;
                            driver.check(
                                "cuMemCreate",
                                (driver.physical_create)(
                                    &mut physical,
                                    allocation.nbytes,
                                    &properties,
                                    0,
                                ),
                            )?;
                            let mapped = (driver.map)(address, allocation.nbytes, 0, physical, 0);
                            (driver.physical_release)(physical);
                            driver.check("cuMemMap", mapped)?;
                        }
                        Memory::MappedHost => unreachable!(),
                        // The owning rank maps peer storage and grants this rank access.
                        Memory::Peer => {}
                    }
                    address
                } else {
                    driver.check("cuMemAlloc_v2", (driver.allocate)(&mut base, size))?;
                    (base + allocation.alignment as u64 - 1) & !(allocation.alignment as u64 - 1)
                };
                self.allocations.insert(
                    allocation.name.clone(),
                    Storage {
                        base,
                        address,
                        nbytes: allocation.nbytes,
                        memory: allocation.memory,
                        fixed: allocation.address.is_some(),
                        mappings: if allocation.address.is_some()
                            && matches!(allocation.memory, Memory::Device)
                        {
                            vec![(address, allocation.nbytes)]
                        } else {
                            Vec::new()
                        },
                    },
                );
                if allocation.address.is_some() && matches!(allocation.memory, Memory::Device) {
                    self.grant_storage_access(&allocation.name)?;
                }
                if allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
                    && matches!(allocation.memory, Memory::Device)
                {
                    driver.check(
                        "cuMemsetD8_v2",
                        (driver.zero)(address, 0, allocation.nbytes),
                    )?;
                }
                phase.advance(allocation.nbytes as u64);
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    unsafe fn allocate_mapped_host_vmm(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        if self.host_mappings.is_empty() {
            unsafe { self.allocate_host(core, phase)? };
        }
        for allocation in &core.allocations {
            phase.check_cancelled()?;
            if allocation.sizing.is_some()
                || !matches!(allocation.memory, Memory::MappedHost)
                || self
                    .allocations
                    .get(&allocation.name)
                    .is_some_and(|s| s.nbytes > 0)
            {
                continue;
            }
            let Some(address) = allocation.address else {
                continue;
            };
            if allocation.nbytes > 0
                && allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
            {
                unsafe {
                    std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes);
                }
            }
            self.allocations.insert(
                allocation.name.clone(),
                Storage {
                    base: 0,
                    address,
                    nbytes: allocation.nbytes,
                    memory: allocation.memory,
                    fixed: true,
                    mappings: Vec::new(),
                },
            );
            phase.advance(allocation.nbytes as u64);
        }
        Ok(())
    }

    /// Reserve fixed `Memory::MappedHost` virtual address spans ahead of background
    /// `mmap(NULL, ...)` callers (such as the overlapped Engram table loader) without
    /// pre-faulting physical pages yet. On `host_vmm` ranks, performs the VMM mapped-host
    /// reservation directly.
    unsafe fn reserve_mapped_host_for_overlap(
        &mut self,
        core: &Core,
    ) -> Result<ReservedMappedHostVmas> {
        if self.host_vmm {
            let silent = StartupProgress::silent().phase("Allocate model memory", None);
            unsafe { self.allocate_mapped_host_vmm(core, &silent)? };
            return Ok(ReservedMappedHostVmas::default());
        }
        #[cfg(unix)]
        {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            unsafe {
                reserve_mapped_host_vmas(&self.peer_readers, &self.allocations, core, &cancel)
            }
        }
        #[cfg(not(unix))]
        {
            unreachable!("non-unix platforms always set host_vmm = true")
        }
    }

    /// Overlap device payload loading with pre-faulting of already-reserved fixed
    /// `Memory::MappedHost` VMAs. Fixed virtual address spans must be reserved first via
    /// [`Self::reserve_mapped_host_for_overlap`] so concurrent `mmap(NULL, ...)` allocations
    /// cannot collide with recorded host addresses. Registration chunks are returned for
    /// `cuMemHostRegister_v2` during host payload loading.
    unsafe fn load_device_overlapping_mapped_host(
        &mut self,
        path: &Path,
        core: &Core,
        phase: &Phase,
        ranks: usize,
        device_plan: &payload::DeviceLoadPlan,
        reserved: ReservedMappedHostVmas,
    ) -> Result<PendingHostRegistration> {
        if self.host_vmm {
            let _ = reserved;
            unsafe {
                let tables = self.load_device_plan(path, core, phase, device_plan)?;
                self.record_peer_tables(tables.peer_spans);
                self.record_unready_tables(tables.unready_spans);
            }
            return Ok(PendingHostRegistration::default());
        }
        #[cfg(unix)]
        {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let (device_result, host_result) = std::thread::scope(|scope| {
                let integrated = self.integrated;
                let existing = &self.allocations;
                let cancel_ref = &cancel;
                let host_worker = std::thread::Builder::new()
                    .name(format!("flare-host-alloc-{}", self.rank))
                    .spawn_scoped(scope, move || unsafe {
                        finalize_mapped_host_vmas(
                            reserved,
                            integrated,
                            existing,
                            core,
                            ranks,
                            cancel_ref,
                        )
                    });
                let device_result = unsafe { self.load_device_plan(path, core, phase, device_plan) };
                if device_result.is_err() {
                    cancel.store(true, std::sync::atomic::Ordering::Release);
                }
                let host_result = match host_worker {
                    Ok(handle) => match handle.join() {
                        Ok(result) => result,
                        Err(_) => Err(invalid("mapped host allocation thread panicked")),
                    },
                    Err(error) => Err(error.to_string().into()),
                };
                (device_result, host_result)
            });
            let silent = StartupProgress::silent().phase("Allocate model memory", None);
            match host_result {
                Ok((allocation, pending)) => {
                    self.attach_mapped_host(allocation, &silent);
                    let tables = device_result?;
                    self.record_peer_tables(tables.peer_spans);
                    self.record_unready_tables(tables.unready_spans);
                    Ok(pending)
                }
                Err(host_error) => {
                    let tables = device_result?;
                    self.record_peer_tables(tables.peer_spans);
                    self.record_unready_tables(tables.unready_spans);
                    Err(host_error)
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = reserved;
            unreachable!("non-unix platforms always set host_vmm = true")
        }
    }

    /// Pin and GPU-map previously `mmap`-prepared `MappedHost` chunks (`512 MiB`-aligned except
    /// where extended to the page-aligned end of a straddling allocation), signaling `gate` after
    /// each chunk so concurrent `O_DIRECT` readers can stream into registered pages immediately.
    unsafe fn register_pending_mapped_host(
        &mut self,
        core: &Core,
        pending: PendingHostRegistration,
        gate: Option<&payload::RegistrationGate>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        let _close_gate = GateCloseGuard(gate);
        #[cfg(unix)]
        {
            use std::sync::atomic::Ordering;

            if self.host_vmm || pending.chunks.is_empty() {
                return Ok(());
            }
            let driver = self.driver.clone();
            let result = (|| -> Result<()> {
                unsafe {
                    driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
                    for (chunk_addr, chunk_bytes, flags) in pending.chunks {
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        driver.check(
                            "cuMemHostRegister_v2",
                            (driver.host_register)(chunk_addr as Handle, chunk_bytes, flags),
                        )?;
                        self.host_registrations.push(chunk_addr);
                        if let Some(gate) = gate {
                            gate.advance();
                        }
                    }
                    if !cancel.load(Ordering::Acquire) {
                        for allocation in &core.allocations {
                            if allocation.sizing.is_some()
                                || !matches!(allocation.memory, Memory::MappedHost)
                                || allocation.nbytes == 0
                            {
                                continue;
                            }
                            let Some(address) = allocation.address else {
                                continue;
                            };
                            let mut gpu = 0;
                            driver.check(
                                "cuMemHostGetDevicePointer_v2",
                                (driver.host_device)(&mut gpu, address as Handle, 0),
                            )?;
                            if gpu != address {
                                return Err(invalid(
                                    "mapped host address differs from recorded CUDA address",
                                ));
                            }
                        }
                    }
                }
                Ok(())
            })();
            if result.is_err() {
                cancel.store(true, Ordering::Release);
            }
            result
        }
        #[cfg(not(unix))]
        {
            let _ = (core, pending, cancel);
            Ok(())
        }
    }

    #[cfg(unix)]
    fn attach_mapped_host(&mut self, allocation: MappedHostAllocation, phase: &Phase) {
        self.host_mmap_spans.extend(allocation.mappings);
        for (name, storage) in allocation.storages {
            let nbytes = storage.nbytes as u64;
            self.allocations.insert(name, storage);
            phase.advance(nbytes);
        }
    }

    unsafe fn allocate(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        unsafe { self.allocate_device(core, phase)? };
        if self.host_vmm {
            unsafe { self.allocate_mapped_host_vmm(core, phase)? };
            return Ok(());
        }
        #[cfg(unix)]
        {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let (mapped, pending) = unsafe {
                prepare_mapped_host_vmas(
                    self.integrated,
                    &self.peer_readers,
                    &self.allocations,
                    core,
                    1,
                    &cancel,
                )?
            };
            self.attach_mapped_host(mapped, phase);
            unsafe { self.register_pending_mapped_host(core, pending, None, &cancel)? };
        }
        Ok(())
    }

    fn peer_intervals(&self) -> Vec<(u64, u64)> {
        peer_address_intervals(&self.allocations)
    }

    fn unready_intervals(&self, core: &Core) -> Vec<(u64, u64)> {
        if !core_has_early_tuning_candidates(core) {
            return Vec::new();
        }
        seed_unready_intervals(core, &self.allocations).unwrap_or_default()
    }

    fn record_peer_tables(&mut self, spans: impl IntoIterator<Item = (u64, u64)>) {
        self.peer_table_spans.extend(spans);
    }

    fn record_unready_tables(&mut self, spans: impl IntoIterator<Item = (u64, u64)>) {
        self.unready_table_spans.extend(spans);
    }

    fn eligible_early_tuning_graphs(&self) -> &HashSet<String> {
        &self.eligible_early_tuning_graphs
    }

    fn fixed_reference_allocations(&self) -> HashMap<String, ResolvedAllocation> {
        self.allocations
            .iter()
            .filter(|(_, storage)| {
                storage.nbytes > 0
                    && matches!(storage.memory, Memory::Device | Memory::MappedHost)
            })
            .map(|(name, storage)| {
                (
                    name.clone(),
                    ResolvedAllocation {
                        address: storage.address,
                        nbytes: storage.nbytes,
                        memory: storage.memory,
                    },
                )
            })
            .collect()
    }

    fn compute_partition_cluster(&self) -> Option<PartitionClusterContext> {
        let partition = self.green_partition.as_ref()?;
        let codec_hint = if !partition.codec_context.is_null() {
            persistent_worker::CPU_CODEC_HINT
        } else {
            ""
        };
        Some(PartitionClusterContext {
            avail_sms: partition.compute_sm_count,
            compute_coscheduled: Some(partition.compute_coscheduled_alignment),
            structured_split: partition.structured_split,
            codec_hint,
        })
    }

    fn device_sm_count(&self) -> Result<u32> {
        unsafe { device_sm_count(&self.driver, self.device) }
    }

    fn collect_device_payload_plan<F: payload::Files>(
        &self,
        files: &F,
        core: &Core,
        ranks: usize,
    ) -> Result<payload::DeviceLoadPlan> {
        payload::collect_device_chunks(self, files, core, ranks)
    }

    unsafe fn load_device_plan(
        &self,
        path: &Path,
        core: &Core,
        phase: &Phase,
        device_plan: &payload::DeviceLoadPlan,
    ) -> Result<payload::ScannedTables> {
        let peer_intervals = peer_address_intervals(&self.allocations);
        let unready_intervals = self.unready_intervals(core);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            payload::load_device_plan(
                self,
                path,
                phase,
                device_plan,
                &peer_intervals,
                &unready_intervals,
            )
        }
    }

    unsafe fn apply_payload_relocations(&mut self, core: &Core) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for allocation in &core.allocations {
                for relocation in &allocation.relocations {
                    let address =
                        self.allocations[&allocation.name].address + relocation.offset as u64;
                    let mut bytes = vec![0u8; relocation.width()];
                    driver.check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(bytes.as_mut_ptr().cast(), address, bytes.len()),
                    )?;
                    self.relocate(&mut bytes, relocation, 0)?;
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    unsafe fn load_payload<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        ranks: usize,
    ) -> Result<()> {
        let peer_intervals = peer_address_intervals(&self.allocations);
        let unready_intervals = self.unready_intervals(core);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            let tables = payload::load(
                self,
                files,
                core,
                phase,
                ranks,
                &peer_intervals,
                &unready_intervals,
            )?;
            self.record_peer_tables(tables.peer_spans);
            self.record_unready_tables(tables.unready_spans);
            self.apply_payload_relocations(core)
        }
    }

    /// Preflight initial Green Context SM partitioning before allocating model memory or loading
    /// weights, without creating green contexts or reserving virtual addresses.
    ///
    /// Scans non-worker graph node records whenever a graph leaves `max_cluster_size == 0`
    /// (covering legacy cores exported before graph SM metadata was recorded) and caches the
    /// resolved `(min_compute_sms, max_cluster_size)` for `prepare_kernels` once preflight passes.
    unsafe fn preflight_green_partition<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        reserve_codec_partition: bool,
    ) -> Result<()> {
        let worker = core
            .execution
            .as_ref()
            .and_then(|execution| execution.persistent_workers.first());
        let Some(request) = persistent_worker::PartitionRequest::from_options(
            worker.map(|w| w.worker_sm_count),
            reserve_codec_partition,
        )?
        else {
            return Ok(());
        };
        if !self.primary_context {
            return Err(invalid(
                "green context partitioning requires primary-context initialization",
            ));
        }
        let worker_graph = worker.map(|w| w.graph.as_str());
        let (min_compute_sms, max_cluster_size) =
            resolve_compute_graph_bounds(files, core, worker_graph)?;
        unsafe {
            persistent_worker::GreenContextPartition::preflight(
                &self.driver,
                self.device,
                request,
                min_compute_sms,
                max_cluster_size,
            )?;
        }
        self.resolved_graph_bounds = Some((min_compute_sms, max_cluster_size));
        Ok(())
    }

    unsafe fn prepare_kernels<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        skip_module: Option<&str>,
        reserve_codec_partition: bool,
    ) -> Result<()> {
        unsafe {
            self.prepare_kernels_with_codec(
                files,
                core,
                phase,
                skip_module,
                reserve_codec_partition,
                None,
                None,
            )
        }
    }

    unsafe fn prepare_kernels_with_codec<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        skip_module: Option<&str>,
        reserve_codec_partition: bool,
        codec_cubin: Option<&[u8]>,
        free_before_upload: Option<&AtomicU64>,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            // Read and decompress each non-skipped cubin once so static ELF64 stack-limit
            // analysis and cuModuleLoadData share the in-memory bytes without a second read.
            let mut loaded_images: Vec<(&format::Module, Vec<u8>)> =
                Vec::with_capacity(core.modules.len());
            for module in &core.modules {
                phase.check_cancelled()?;
                if skip_module == Some(module.name.as_str()) {
                    phase.advance(1);
                    continue;
                }
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
                loaded_images.push((module, image));
            }
            // Configure recorded limits and Green Context partitions after VA
            // reservations and mappings so cuCtxSetLimit cannot claim core VA.
            let worker = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first());
            let partition_request = persistent_worker::PartitionRequest::from_options(
                worker.map(|w| w.worker_sm_count),
                reserve_codec_partition,
            )?;
            if partition_request.is_some() && !self.primary_context {
                return Err(invalid(
                    "green context partitioning requires primary-context initialization",
                ));
            }
            // CUDA Green Contexts derived via `cuCtxFromGreenCtx` share `CU_LIMIT_STACK_SIZE`
            // with the underlying primary context and sibling Green Contexts. Always include
            // `codec_cubin` in the static stack analysis whenever supplied, and fail closed if
            // any kernel is unbounded or if a codec partition is requested without supplying
            // the codec cubin so `codec_context` is never under-sized and never clobbers
            // serving contexts. Cores without a recorded `CU_LIMIT_STACK_SIZE` entry return
            // `StackNeed::Empty` immediately without walking ELF sections.
            // A larger batch can add entry points to an already resident module. Size the
            // stack for every kernel in the selected catalog before loading the new graphs.
            let by_name: HashMap<&str, &[u8]> = loaded_images
                .iter()
                .map(|(module, image)| (module.name.as_str(), image.as_slice()))
                .collect();
            let kernel_stack = stack_limit::analyze_core_stack_need_from_images(
                core,
                &by_name,
                reserve_codec_partition,
                codec_cubin,
            );
            let memory_budget = if let Some(recorded) =
                stack_limit::recorded_stack_limit(&core.context.limits)
                && let stack_limit::StackNeed::Bounded { bytes, .. } = &kernel_stack
                && stack_limit::align_auto_stack_limit(*bytes).is_some_and(|target| {
                    target > recorded && target <= stack_limit::MAX_STACK_LIMIT
                }) {
                Some(self.stack_memory_budget()?)
            } else {
                None
            };
            let auto_stack = stack_limit::automatic_stack_limit(
                &core.context.limits,
                self.rank,
                &kernel_stack,
                memory_budget,
            )?;
            let stack_attribution = StackLimitAttribution {
                rank: self.rank,
                need: &kernel_stack,
                auto: auto_stack.as_ref(),
            };
            let effective_context = format::Context {
                flags: core.context.flags,
                cache: core.context.cache,
                limits: if let Some(ref auto) = auto_stack {
                    stack_limit::with_stack_limit(&core.context.limits, auto.target)
                } else {
                    core.context.limits.clone()
                },
            };
            let initial_primary_load = self.primary_context && self.names.is_empty();
            if initial_primary_load {
                apply_context_settings(
                    &driver,
                    self.device,
                    self.context,
                    &effective_context,
                    Some(stack_attribution),
                )?;
                if let Some(request) = partition_request {
                    let worker_graph = worker.map(|w| w.graph.as_str());
                    let (min_compute_sms, max_cluster_size) =
                        match self.resolved_graph_bounds.take() {
                            Some(bounds) => bounds,
                            None => resolve_compute_graph_bounds(files, core, worker_graph)?,
                        };
                    let partition = persistent_worker::GreenContextPartition::create(
                        &driver,
                        self.device,
                        request,
                        min_compute_sms,
                        max_cluster_size,
                    )?;
                    let (worker_context, compute_context, codec_context) = (
                        partition.worker_context,
                        partition.compute_context,
                        partition.codec_context,
                    );
                    self.green_partition = Some(partition);
                    if !worker_context.is_null() {
                        apply_context_settings(
                            &driver,
                            self.device,
                            worker_context,
                            &effective_context,
                            Some(stack_attribution),
                        )?;
                    }
                    apply_context_settings(
                        &driver,
                        self.device,
                        compute_context,
                        &effective_context,
                        Some(stack_attribution),
                    )?;
                    if !codec_context.is_null() {
                        apply_context_settings(
                            &driver,
                            self.device,
                            codec_context,
                            &effective_context,
                            Some(stack_attribution),
                        )?;
                    }
                }
            }
            let green_contexts =
                self.green_partition
                    .as_ref()
                    .map_or([null_mut(); 3], |partition| {
                        [
                            partition.worker_context,
                            partition.compute_context,
                            partition.codec_context,
                        ]
                    });
            apply_stack_limit_to_contexts(
                self.primary_context,
                initial_primary_load,
                self.context,
                green_contexts,
                &effective_context.limits,
                stack_attribution,
                |ctx| driver.check("cuCtxSetCurrent", (driver.context_set)(ctx)),
                |stack_bytes| {
                    driver.check(
                        "cuCtxSetLimit",
                        (driver.context_limit)(stack_limit::STACK_LIMIT_ID as i32, stack_bytes),
                    )
                },
            )?;
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            self.applied_stack_limit = auto_stack;
            self.kernel_stack = kernel_stack;
            if let Some(free) = free_before_upload {
                // The context stack is shared by all batch sizes. Only the cost of modules
                // and graphs should scale with the serialized size of a larger catalog.
                free.store(self.available_memory()? as u64, Ordering::Relaxed);
            }
            let (peer_refs, peer_ref_intervals) = collect_peer_referencing_allocations(
                core,
                &self.allocations,
                &self.peer_table_spans,
            );
            let unready_refs = collect_unready_referencing_allocations(
                core,
                &self.allocations,
                &self.unready_table_spans,
            );
            let active_surviving_fn_ids: HashSet<usize> = core
                .graphs
                .iter()
                .filter(|graph| !self.completed_early_tuning_graphs.contains(&graph.name))
                .flat_map(|graph| graph.functions.iter().copied())
                .collect();
            let active_surviving_modules: HashSet<&str> = core
                .functions
                .iter()
                .filter(|func| active_surviving_fn_ids.contains(&func.id))
                .map(|func| func.module.as_str())
                .collect();
            let mut modules: HashMap<String, Handle> = self.modules.iter().cloned().collect();
            for (module, image) in loaded_images {
                phase.check_cancelled()?;
                if modules.contains_key(&module.name) {
                    phase.advance(1);
                    continue;
                }
                if self.unloaded_early_modules.contains(&module.name) {
                    let still_needed = active_surviving_modules.contains(module.name.as_str())
                        || !module.globals.is_empty()
                        || module.name == crate::queued_copy::MODULE_NAME;
                    if !still_needed {
                        phase.advance(1);
                        continue;
                    }
                    self.unloaded_early_modules.remove(&module.name);
                }
                let mut handle = null_mut();
                driver.check(
                    "cuModuleLoadData",
                    (driver.module_load)(&mut handle, image.as_ptr().cast()),
                )?;
                self.modules.push((module.name.clone(), handle));
                modules.insert(module.name.clone(), handle);
                let mut module_uses_peer = false;
                let mut module_uses_unready = unready_refs.fail_closed && !module.globals.is_empty();
                for global in &module.globals {
                    let symbol = CString::new(global.symbol.as_str()).unwrap();
                    let (mut address, mut size) = (0, 0);
                    driver.check(
                        "cuModuleGetGlobal_v2",
                        (driver.module_global)(&mut address, &mut size, handle, symbol.as_ptr()),
                    )?;
                    let mut contents = files.read(core, &global.file)?;
                    if size != global.nbytes || contents.len() != size {
                        return Err(invalid(format!(
                            "module global size mismatch for {}",
                            global.symbol
                        )));
                    }
                    if (!peer_refs.is_empty() || !peer_ref_intervals.is_empty())
                        && (global.relocations.iter().any(|rel| {
                            relocation_targets_intervals(
                                rel,
                                &self.allocations,
                                &peer_refs,
                                &peer_ref_intervals,
                                false,
                            )
                        }) || contains_interval_address(
                            &contents,
                            &peer_ref_intervals,
                            Some(0),
                        ))
                    {
                        module_uses_peer = true;
                    }
                    if !module_uses_unready
                        && (!unready_refs.allocations.is_empty()
                            || !unready_refs.intervals.is_empty())
                        && (global.relocations.iter().any(|rel| {
                            relocation_targets_intervals(
                                rel,
                                &self.allocations,
                                &unready_refs.allocations,
                                &unready_refs.intervals,
                                true,
                            )
                        }) || contains_interval_address(
                            &contents,
                            &unready_refs.intervals,
                            Some(0),
                        ))
                    {
                        module_uses_unready = true;
                    }
                    for relocation in &global.relocations {
                        self.relocate(&mut contents, relocation, relocation.offset)?;
                    }
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, contents.as_ptr().cast(), size),
                    )?;
                }
                if module_uses_peer {
                    self.peer_modules.insert(module.name.clone());
                }
                if module_uses_unready {
                    self.unready_modules.insert(module.name.clone());
                }
                phase.advance(1);
            }
            for function in &core.functions {
                phase.check_cancelled()?;
                if self.functions.contains_key(&function.id)
                    || self.unloaded_early_modules.contains(&function.module)
                {
                    phase.advance(1);
                    continue;
                }
                let symbol = CString::new(function.symbol.as_str()).unwrap();
                let mut handle = null_mut();
                driver.check(
                    "cuModuleGetFunction",
                    (driver.function)(&mut handle, modules[&function.module], symbol.as_ptr()),
                )?;
                driver.check("cuFuncLoad", (driver.function_load)(handle))?;
                for (index, expected) in function.parameter_sizes.iter().enumerate() {
                    let (mut offset, mut size) = (0, 0);
                    driver.check(
                        "cuFuncGetParamInfo",
                        (driver.parameter_info)(handle, index, &mut offset, &mut size),
                    )?;
                    if size != *expected {
                        return Err(invalid("loaded kernel parameter layout differs from core"));
                    }
                }
                let (mut offset, mut size) = (0, 0);
                let status = (driver.parameter_info)(
                    handle,
                    function.parameter_sizes.len(),
                    &mut offset,
                    &mut size,
                );
                if status != 1 {
                    return Err(invalid("loaded kernel parameter count differs from core"));
                }
                for [attribute, value] in &function.attributes {
                    driver.check(
                        "cuFuncSetAttribute",
                        (driver.function_attribute)(handle, *attribute, *value),
                    )?;
                }
                self.functions.insert(function.id, handle);
                phase.advance(1);
            }
            self.peer_refs = Some((peer_refs, peer_ref_intervals));
            self.unready_refs = Some(unready_refs);
        }
        Ok(())
    }

    unsafe fn prepare_graphs<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for name in &core.events {
                if self.events.contains_key(name) {
                    continue;
                }
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                self.events.insert(name.clone(), event);
            }
            let mut dynamic_shared = HashMap::new();
            for &function in self.functions.values() {
                let mut bytes = 0;
                driver.check(
                    "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                    (driver.function_get_attribute)(&mut bytes, 8, function),
                )?;
                dynamic_shared.insert(function as usize, bytes as u32);
            }
            let (peer_refs, peer_ref_intervals) = self.peer_refs.take().unwrap_or_else(|| {
                collect_peer_referencing_allocations(
                    core,
                    &self.allocations,
                    &self.peer_table_spans,
                )
            });
            self.unready_refs.take();
            let function_modules: HashMap<usize, &str> = core
                .functions
                .iter()
                .map(|entry| (entry.id, entry.module.as_str()))
                .collect();
            let function_symbols: HashMap<usize, &str> = core
                .functions
                .iter()
                .map(|entry| (entry.id, entry.symbol.as_str()))
                .collect();
            let device_sms = device_sm_count(&driver, self.device)?;
            let worker_graph_name = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first())
                .map(|worker| worker.graph.as_str());
            let uploaded: HashSet<_> = self.names.iter().cloned().collect();
            for (graph_index, graph) in core.graphs.iter().enumerate() {
                phase.check_cancelled()?;
                if self.completed_early_tuning_graphs.contains(&graph.name) {
                    continue;
                }
                if uploaded.contains(&graph.name) {
                    phase.advance(graph.node_count as u64 + 1);
                    continue;
                }
                let codec_hint = if self
                    .green_partition
                    .as_ref()
                    .is_some_and(|p| !p.codec_context.is_null())
                {
                    persistent_worker::CPU_CODEC_HINT
                } else {
                    ""
                };
                let (graph_context, upload_stream, partition_sms, partition_cluster) =
                    if let Some(partition) = self.green_partition.as_ref() {
                        if worker_graph_name == Some(graph.name.as_str()) {
                            (
                                partition.worker_context,
                                partition.worker_stream,
                                Some(partition.worker_sm_count),
                                Some(PartitionClusterContext {
                                    avail_sms: partition.worker_sm_count,
                                    compute_coscheduled: None,
                                    structured_split: partition.structured_split,
                                    codec_hint,
                                }),
                            )
                        } else {
                            (
                                partition.compute_context,
                                partition.compute_stream,
                                Some(partition.compute_sm_count),
                                Some(PartitionClusterContext {
                                    avail_sms: partition.compute_sm_count,
                                    compute_coscheduled: Some(
                                        partition.compute_coscheduled_alignment,
                                    ),
                                    structured_split: partition.structured_split,
                                    codec_hint,
                                }),
                            )
                        }
                    } else {
                        (self.context, null_mut(), None, None)
                    };
                let avail_sms = partition_sms.unwrap_or(device_sms);
                let (scope, effective_hint) = if partition_sms.is_some() {
                    ("partition", codec_hint)
                } else {
                    ("device", "")
                };
                if let Some(partition) = partition_cluster {
                    validate_graph_partition_bounds(
                        &graph.name,
                        graph.min_compute_sms,
                        graph.max_cluster_size,
                        partition,
                    )?;
                } else {
                    validate_graph_sm_bounds(
                        &graph.name,
                        graph.min_compute_sms,
                        graph.max_cluster_size,
                        avail_sms,
                        false,
                        effective_hint,
                    )?;
                }
                driver.check("cuCtxSetCurrent", (driver.context_set)(graph_context))?;
                let mut handle = null_mut();
                driver.check("cuGraphCreate", (driver.graph_create)(&mut handle, 0))?;
                self.templates.push(handle);
                let mut nodes = Vec::with_capacity(graph.node_count);
                let mut has_peer_copies = false;
                let mut has_peer_access = false;
                let mut has_grammar_wait = false;
                let grammar_event_name = core
                    .execution
                    .as_ref()
                    .and_then(|exec| exec.grammar_delivery.as_ref())
                    .map(|gd| gd.ready_event.as_str());
                let mut confirmed_max_cluster = 0u32;
                let mut required_cluster_cache: HashMap<usize, Option<([u32; 3], u32)>> =
                    HashMap::new();
                let node_build_ctx = GraphNodeBuildContext {
                    driver: &driver,
                    rank: self.rank,
                    graph_index,
                    graph_name: &graph.name,
                    graph_context,
                    upload_stream,
                    avail_sms,
                    partition_sms,
                    partition_cluster,
                    scope,
                    effective_hint,
                    functions: &self.functions,
                    function_symbols: &function_symbols,
                    events: Some(&self.events),
                    host_vmm: self.host_vmm,
                };
                let mut records = files.records(core, &graph.resource)?;
                for node_index in 0..graph.node_count {
                    phase.check_cancelled()?;
                    let node = protobuf::node(records.read()?)?;
                    core.validate_node(&node)?;
                    if let Node::Kernel { function, .. } = &node {
                        if !graph.functions.contains(function) {
                            return Err(invalid(
                                "graph kernel is absent from its dependency index",
                            ));
                        }
                    }
                    let (node_copy_peer, node_access_peer) = node_peer_usage(
                        &node,
                        &function_modules,
                        &self.allocations,
                        &peer_refs,
                        &peer_ref_intervals,
                        &self.peer_modules,
                    );
                    has_peer_copies |= node_copy_peer;
                    has_peer_access |= node_access_peer;
                    if let Node::EventWait { event } = &node
                        && grammar_event_name == Some(event.as_str())
                    {
                        has_grammar_wait = true;
                    }
                    let result = add_graph_node(
                        &node_build_ctx,
                        handle,
                        node_index,
                        &node,
                        &mut dynamic_shared,
                        &mut confirmed_max_cluster,
                        &mut required_cluster_cache,
                        &|name| {
                            let storage = self.allocations.get(name).ok_or_else(|| {
                                invalid(format!(
                                    "graph {:?} references unknown allocation {:?}",
                                    graph.name, name
                                ))
                            })?;
                            Ok(ResolvedAllocation {
                                address: storage.address,
                                nbytes: storage.nbytes,
                                memory: storage.memory,
                            })
                        },
                    )?;
                    nodes.push(result);
                    phase.advance(1);
                }
                if let Some(partition) = partition_cluster {
                    validate_graph_confirmed_cluster_size(
                        &graph.name,
                        graph.max_cluster_size,
                        confirmed_max_cluster,
                        partition,
                    )?;
                }
                let declared = add_graph_edges(
                    &driver,
                    handle,
                    graph.node_count,
                    graph.edge_count,
                    &nodes,
                    &mut records,
                )?;
                records.finish()?;
                if grammar_event_name.is_some() {
                    let declared = core
                        .execution
                        .as_ref()
                        .and_then(|exec| exec.graphs.iter().find(|g| g.name == graph.name))
                        .is_some_and(|g| g.grammar_delivery);
                    if has_grammar_wait != declared {
                        return Err(invalid(format!(
                            "graph {:?} grammar_delivery flag ({declared}) disagrees with its EventWait node ({has_grammar_wait})",
                            graph.name
                        )));
                    }
                }
                // PDL is an edge annotation, not a node attribute, so a dropped
                // or overwritten annotation removes the programmatic overlap
                // without failing any later call. Read the built graph back and
                // require the full dependency multiset and 8-byte annotations to match.
                let mut retained = 0usize;
                driver.check(
                    "cuGraphGetEdges_v2",
                    (driver.graph_get_edges)(
                        handle,
                        null_mut(),
                        null_mut(),
                        null_mut(),
                        &mut retained,
                    ),
                )?;
                if retained != graph.edge_count {
                    return Err(invalid(format!(
                        "graph {}: driver retains {retained} dependencies, core declares {}",
                        graph.name, graph.edge_count
                    )));
                }
                let mut sources = vec![null_mut(); retained];
                let mut destinations = sources.clone();
                let mut data = vec![[0u8; 8]; retained];
                if retained > 0 {
                    driver.check(
                        "cuGraphGetEdges_v2",
                        (driver.graph_get_edges)(
                            handle,
                            sources.as_mut_ptr(),
                            destinations.as_mut_ptr(),
                            data.as_mut_ptr(),
                            &mut retained,
                        ),
                    )?;
                }
                if retained > sources.len() {
                    return Err(invalid(format!(
                        "graph {}: driver retained {retained} dependencies but only {} were read back",
                        graph.name,
                        sources.len()
                    )));
                }
                validate_retained_dependencies(
                    &graph.name,
                    declared,
                    &sources[..retained],
                    &destinations[..retained],
                    &data[..retained],
                )?;
                let mut executable = null_mut();
                phase.check_cancelled()?;
                let instantiate_status =
                    (driver.graph_instantiate)(&mut executable, handle, graph.flags);
                check_partition_cluster_status(
                    &driver,
                    "cuGraphInstantiateWithFlags",
                    &graph.name,
                    instantiate_status,
                    partition_cluster,
                )?;
                self.executables.push(executable);
                self.names.push(graph.name.clone());
                self.peer_copy_graphs.push(has_peer_copies);
                self.peer_access_graphs.push(has_peer_access);
                driver.check(
                    "cuGraphUpload",
                    (driver.graph_upload)(executable, upload_stream),
                )?;
                if upload_stream.is_null() {
                    driver.check("cuCtxSynchronize", (driver.context_sync)())?;
                } else {
                    driver.check("cuStreamSynchronize", (driver.stream_sync)(upload_stream))?;
                }
                driver.check("cuGraphDestroy", (driver.graph_destroy)(handle))?;
                self.templates.pop();
                phase.advance(1);
            }
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
            if let Some(worker) = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first())
            {
                let partition = self.green_partition.as_ref().ok_or_else(|| {
                    invalid("persistent worker requires an initialized green context partition")
                })?;
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == worker.graph)
                    .ok_or_else(|| invalid("persistent worker references an unknown graph"))?;
                let stop_flag = worker
                    .stop_flag
                    .as_ref()
                    .ok_or_else(|| invalid("persistent worker requires a stop_flag reference"))?;
                let stop_alloc = self.allocation(&stop_flag.allocation)?;
                let stop_offset = protobuf::size(stop_flag.offset)?;
                if stop_offset % 4 != 0
                    || stop_offset
                        .checked_add(4)
                        .is_none_or(|end| end > stop_alloc.nbytes)
                {
                    return Err(invalid(
                        "persistent worker stop flag offset must be 4-byte aligned and in bounds",
                    ));
                }
                let stop_flag_address = stop_alloc.address + stop_offset;
                let (metrics_address, metrics_count) = match (
                    worker.metrics.as_ref(),
                    worker.metrics_count,
                ) {
                    (None, 0) => (0usize, 0usize),
                    (Some(_), 0) => {
                        return Err(invalid(
                            "persistent worker metrics reference requires a positive metrics_count",
                        ));
                    }
                    (None, _) => {
                        return Err(invalid(
                            "persistent worker metrics_count requires a metrics reference",
                        ));
                    }
                    (Some(metrics), count) => {
                        let metrics_alloc =
                            self.allocations.get(&metrics.allocation).ok_or_else(|| {
                                invalid(format!("unknown allocation {:?}", metrics.allocation))
                            })?;
                        if !matches!(metrics_alloc.memory, Memory::MappedHost) {
                            return Err(invalid(
                                "persistent worker metrics must reside in a mapped host allocation",
                            ));
                        }
                        let metrics_offset = protobuf::size(metrics.offset)?;
                        let count = count as usize;
                        let metrics_bytes = count
                            .checked_mul(std::mem::size_of::<u64>())
                            .ok_or_else(|| invalid("persistent worker metrics size overflow"))?;
                        if metrics_offset % std::mem::align_of::<u64>() != 0
                            || metrics_offset
                                .checked_add(metrics_bytes)
                                .is_none_or(|end| end > metrics_alloc.nbytes)
                        {
                            return Err(invalid(
                                "persistent worker metrics offset must be 8-byte aligned and in bounds",
                            ));
                        }
                        let address = (metrics_alloc.address as usize)
                            .checked_add(metrics_offset)
                            .ok_or_else(|| {
                                invalid("persistent worker metrics address overflow")
                            })?;
                        (address, count)
                    }
                };
                self.persistent_worker = Some(persistent_worker::PersistentWorkerRuntime::new(
                    worker.graph.clone(),
                    partition.worker_sm_count,
                    self.driver.clone(),
                    partition.worker_context,
                    partition.worker_stream,
                    self.executables[index],
                    stop_flag_address,
                    metrics_address,
                    metrics_count,
                ));
            }
            if let Some(execution) = core.execution.as_ref()
                && let Some(gd) = execution.grammar_delivery.as_ref()
            {
                let event = *self
                    .events
                    .get(&gd.ready_event)
                    .ok_or_else(|| invalid("grammar delivery ready_event missing"))?
                    as usize;
                let req_cap = protobuf::size(execution.max_active)?
                    .checked_next_power_of_two()
                    .ok_or_else(|| invalid("execution max_active overflow"))?;
                let completion_cap = crate::execution::resolve_completion_token_capacity(
                    execution.completion_token_capacity,
                );
                let descriptor = crate::grammar_delivery::Descriptor {
                    mailbox_buffer: gd.mailbox_buffer.clone(),
                    row_mask_index_buffer: gd.row_mask_index_buffer.clone(),
                    masks_buffer: gd.masks_buffer.clone(),
                    ready_event: gd.ready_event.clone(),
                    max_packed_rows: gd.max_packed_rows as usize,
                    mask_words: gd.mask_words as usize,
                    commit_token_capacity: gd.commit_token_capacity as usize,
                    readiness_interval: gd.readiness_interval.map(|v| v as usize),
                };
                let controller = crate::grammar_delivery::Controller::new(
                    descriptor,
                    req_cap,
                    completion_cap,
                    self.execution_context() as usize,
                    self.device,
                )?;
                self.grammar_delivery = Some(crate::grammar_delivery::Binding { controller, event });
            }
        }
        Ok(())
    }

    /// True when at least one graph contains a Copy Engine `Node::Copy` targeting `Memory::Peer`.
    /// Used by `Execution.async_transfers` compatibility validation, independent of PCIe
    /// kernel-collective `CopyEngineGate` gating.
    pub(super) fn has_any_peer_copy_graphs(&self) -> bool {
        self.peer_copy_graphs.iter().any(|&has_peer| has_peer)
    }

    /// True when at least one graph touches `Memory::Peer` via copy, memset, batch memory
    /// operation, kernel arguments, indirect pointer tables, or module globals.
    pub(super) fn has_any_peer_access_graphs(&self) -> bool {
        self.peer_access_graphs.iter().any(|&has_peer| has_peer)
    }

    /// Configure whether single-host PCIe multi-rank `CopyEngineGate` gating covers all
    /// peer-access graphs (`peer_access_graphs`) rather than only `Node::Copy(Memory::Peer)`.
    pub(super) fn set_gate_peer_access(&mut self, gate: bool) {
        self.gate_peer_access = gate;
    }

    /// True when prepared graph `index` must acquire `CopyEngineGate` during serving.
    pub(super) fn graph_uses_copy_gate(&self, index: usize) -> bool {
        if self.gate_peer_access {
            self.peer_access_graphs.get(index).copied().unwrap_or(false)
        } else {
            self.peer_copy_graphs.get(index).copied().unwrap_or(false)
        }
    }

    /// Evaluate candidate startup tuning graphs on this rank using a CPU-only protobuf scan
    /// right after `prepare_kernels_with_codec`, before `prepare_graphs` instantiates any serving
    /// graphs. Records locally eligible tuning graphs in `self.eligible_early_tuning_graphs`.
    fn evaluate_early_tuning_candidates<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
    ) -> Result<()> {
        self.eligible_early_tuning_graphs.clear();
        if !core_has_early_tuning_candidates(core) {
            return Ok(());
        }
        let Some(execution) = core.execution.as_ref() else {
            return Ok(());
        };
        let (peer_refs, peer_ref_intervals) = match self.peer_refs.as_ref() {
            Some(cached) => cached.clone(),
            None => collect_peer_referencing_allocations(
                core,
                &self.allocations,
                &self.peer_table_spans,
            ),
        };
        let unready_refs = match self.unready_refs.as_ref() {
            Some(cached) => cached.clone(),
            None => collect_unready_referencing_allocations(
                core,
                &self.allocations,
                &self.unready_table_spans,
            ),
        };
        let function_modules: HashMap<usize, &str> = core
            .functions
            .iter()
            .map(|entry| (entry.id, entry.module.as_str()))
            .collect();
        for name in referenced_tuning_graph_names(execution) {
            if self.completed_early_tuning_graphs.contains(&name)
                || self.names.contains(&name)
            {
                continue;
            }
            let Some(tuner) = execution.tuning_graphs.iter().find(|t| t.name == name) else {
                continue;
            };
            if validate_early_tuning_buffers(core, &self.allocations, tuner, &unready_refs)
                .is_none()
            {
                continue;
            }
            let Some(graph) = core.graphs.iter().find(|g| g.name == name) else {
                continue;
            };
            let mut records = files.records(core, &graph.resource)?;
            let mut eligible = true;
            for _ in 0..graph.node_count {
                let node = protobuf::node(records.read()?)?;
                core.validate_node(&node)?;
                if let Node::Kernel { function, .. } = &node
                    && !graph.functions.contains(function)
                {
                    return Err(invalid("graph kernel is absent from its dependency index"));
                }
                let (copy_peer, access_peer) = node_peer_usage(
                    &node,
                    &function_modules,
                    &self.allocations,
                    &peer_refs,
                    &peer_ref_intervals,
                    &self.peer_modules,
                );
                let is_event_wait = matches!(node, Node::EventWait { .. });
                let is_unready = node_unready_usage(
                    &node,
                    &function_modules,
                    &self.allocations,
                    &unready_refs,
                    &self.unready_modules,
                );
                if copy_peer || access_peer || is_event_wait || is_unready {
                    eligible = false;
                    break;
                }
            }
            if eligible {
                self.eligible_early_tuning_graphs.insert(name);
            }
        }
        Ok(())
    }

    /// Execute unanimously eligible startup tuning graphs on this rank BEFORE `prepare_graphs`
    /// instantiates any serving graphs, capture host-only metadata for level-2 VMM cold-wake
    /// replay, and unload any stateless CUDA modules referenced exclusively by completed early
    /// tuning graphs across `exclusivity_catalog`.
    unsafe fn execute_and_teardown_early_tuning_graphs<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        exclusivity_catalog: CatalogView<'_>,
        eligible_names: &[String],
        codec_gpu_module: Option<&str>,
    ) -> Result<(usize, usize)> {
        if eligible_names.is_empty() {
            return Ok((0, 0));
        }
        let execution = core
            .execution
            .as_ref()
            .ok_or_else(|| invalid("early startup tuning requires an execution contract"))?;
        let unready = collect_unready_referencing_allocations(
            core,
            &self.allocations,
            &self.unready_table_spans,
        );
        let mut completed_after = self.completed_early_tuning_graphs.clone();
        completed_after.extend(eligible_names.iter().cloned());
        let unloadable_modules = collect_tuning_exclusive_stateless_modules(
            exclusivity_catalog,
            &completed_after,
            codec_gpu_module,
        );

        // Read exclusive cubins once per module and share via `Arc<[u8]>` so multiple early
        // tuning graphs referencing the same exclusive module avoid redundant disk reads and
        // duplicated host RAM.
        let mut exclusive_cubins: HashMap<&str, Arc<[u8]>> = HashMap::new();
        for module in &core.modules {
            if unloadable_modules.contains(&module.name) {
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
                exclusive_cubins.insert(module.name.as_str(), Arc::from(image));
            }
        }

        // Capture complete host-only replay metadata before executing or unloading modules.
        let mut cold_graphs = Vec::with_capacity(eligible_names.len());
        for name in eligible_names {
            let tuner = execution
                .tuning_graphs
                .iter()
                .find(|t| &t.name == name)
                .ok_or_else(|| invalid("early tuning graph absent from execution contract"))?;
            let status_address =
                validate_early_tuning_buffers(core, &self.allocations, tuner, &unready)
                    .ok_or_else(|| invalid("early tuning buffers failed fixed-storage validation"))?;
            let graph_header = core
                .graphs
                .iter()
                .find(|g| &g.name == name)
                .ok_or_else(|| invalid("early tuning graph absent from core graph list"))?
                .clone();
            let graph_bytes = files.read(core, &graph_header.resource)?;
            let fn_ids: HashSet<usize> = graph_header.functions.iter().copied().collect();
            let functions: Vec<format::Function> = core
                .functions
                .iter()
                .filter(|f| fn_ids.contains(&f.id))
                .cloned()
                .collect();
            let mut seen_mods = HashSet::new();
            let mut exclusive_modules = Vec::new();
            for func in &functions {
                if unloadable_modules.contains(&func.module)
                    && seen_mods.insert(func.module.as_str())
                {
                    let bytes = exclusive_cubins
                        .get(func.module.as_str())
                        .ok_or_else(|| invalid("missing cubin for tuning-exclusive module"))?;
                    exclusive_modules.push((func.module.clone(), Arc::clone(bytes)));
                }
            }
            cold_graphs.push(sleep::ColdWakeTuningGraph {
                name: name.clone(),
                status_address,
                graph_header,
                graph_bytes,
                functions,
                exclusive_modules,
            });
        }

        let driver = self.driver.clone();
        let base_ctx = self.context;
        let exec_ctx = self.execution_context();
        let device_sms = self.device_sm_count()?;
        let partition_cluster = self.compute_partition_cluster();
        let reference_allocations = self.fixed_reference_allocations();
        let loaded_modules: HashMap<String, Handle> = self.modules.iter().cloned().collect();
        const EARLY_TUNING_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(base_ctx))?;
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
            for cold in cold_graphs {
                let ctx = TuningReplayContext {
                    driver: &driver,
                    base_context: base_ctx,
                    execution_context: exec_ctx,
                    rank: self.rank,
                    device_sms,
                    partition_cluster,
                    reference_allocations: &reference_allocations,
                    host_vmm: self.host_vmm,
                    surviving_modules: &loaded_modules,
                    deadline: std::time::Instant::now() + crate::execution::STARTUP_TUNING_TIMEOUT,
                    phase_label: "startup",
                    drain_timeout: EARLY_TUNING_DRAIN_TIMEOUT,
                    load_exclusive_modules: false,
                };
                if let Err(err) = execute_cold_wake_tuning_graph(&ctx, &cold) {
                    if !err.drained {
                        eprintln!(
                            "early startup tuning failed before CUDA drain: {}; terminating the CUDA process",
                            err.error
                        );
                        std::process::abort();
                    }
                    return Err(err.error);
                }
                self.completed_early_tuning_graphs.insert(cold.name.clone());
                self.cold_wake_tuning_graphs.push(cold);
            }
        }
        let unloaded = unsafe {
            self.unload_early_tuning_modules(files, core, &unloadable_modules, &exclusive_cubins)?
        };
        Ok((eligible_names.len(), unloaded))
    }

    /// After progressive batch fitting selects a final catalog smaller than the full `BatchCatalog`,
    /// unload any stateless CUDA modules that became exclusive to completed early tuning graphs
    /// once larger batch graphs were pruned, capturing their `Arc<[u8]>` cubins onto the matching
    /// `cold_wake_tuning_graphs` entries before unloading.
    unsafe fn finalize_early_tuning_modules<F: payload::Files>(
        &mut self,
        files: &F,
        final_core: &Core,
        codec_gpu_module: Option<&str>,
    ) -> Result<usize> {
        if self.completed_early_tuning_graphs.is_empty() {
            return Ok(0);
        }
        let unloadable_modules = collect_tuning_exclusive_stateless_modules(
            CatalogView::from_core(final_core),
            &self.completed_early_tuning_graphs,
            codec_gpu_module,
        );
        if unloadable_modules.is_empty() {
            return Ok(0);
        }
        let empty_cache = HashMap::new();
        unsafe {
            self.unload_early_tuning_modules(files, final_core, &unloadable_modules, &empty_cache)
        }
    }

    unsafe fn unload_early_tuning_modules<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        unloadable_modules: &HashSet<String>,
        preloaded_cubins: &HashMap<&str, Arc<[u8]>>,
    ) -> Result<usize> {
        if unloadable_modules.is_empty() {
            return Ok(0);
        }
        let still_loaded: HashSet<&str> = self
            .modules
            .iter()
            .filter(|(name, _)| unloadable_modules.contains(name))
            .map(|(name, _)| name.as_str())
            .collect();
        if still_loaded.is_empty() {
            return Ok(0);
        }
        // Ensure every `ColdWakeTuningGraph` referencing a module about to be unloaded carries
        // its `Arc<[u8]>` cubin for level-2 cold-wake reload.
        let mut cubins: HashMap<String, Arc<[u8]>> = HashMap::with_capacity(still_loaded.len());
        for module in &core.modules {
            if !still_loaded.contains(module.name.as_str()) {
                continue;
            }
            let image = if let Some(existing) = preloaded_cubins.get(module.name.as_str()) {
                Arc::clone(existing)
            } else {
                let bytes = files.read(core, &module.file)?;
                if !bytes.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
                Arc::from(bytes)
            };
            cubins.insert(module.name.clone(), image);
        }
        for cold in &mut self.cold_wake_tuning_graphs {
            let mut seen: HashSet<String> = cold
                .exclusive_modules
                .iter()
                .map(|(name, _)| name.clone())
                .collect();
            for func in &cold.functions {
                if let Some(bytes) = cubins.get(&func.module)
                    && seen.insert(func.module.clone())
                {
                    cold.exclusive_modules
                        .push((func.module.clone(), Arc::clone(bytes)));
                }
            }
        }
        let driver = self.driver.clone();
        let base_ctx = self.context;
        let mut unloaded = 0usize;
        unsafe {
            driver.check("cuCtxSetCurrent(early_unload)", (driver.context_set)(base_ctx))?;
            driver.check("cuCtxSynchronize(early_unload)", (driver.context_sync)())?;
            let mut kept_modules = Vec::with_capacity(self.modules.len());
            let mut to_unload = Vec::new();
            for (name, handle) in self.modules.drain(..) {
                if unloadable_modules.contains(&name) {
                    to_unload.push((name, handle));
                } else {
                    kept_modules.push((name, handle));
                }
            }
            self.modules = kept_modules;
            for (name, handle) in to_unload {
                driver.check(
                    "cuModuleUnload(early_tuning)",
                    (driver.module_unload)(handle),
                )?;
                self.peer_modules.remove(&name);
                self.unready_modules.remove(&name);
                self.unloaded_early_modules.insert(name);
                unloaded += 1;
            }
            if unloaded > 0 {
                let unloaded_fn_ids: HashSet<usize> = core
                    .functions
                    .iter()
                    .filter(|f| self.unloaded_early_modules.contains(&f.module))
                    .map(|f| f.id)
                    .collect();
                self.functions.retain(|id, _| !unloaded_fn_ids.contains(id));
            }
        }
        Ok(unloaded)
    }

    pub fn graph_names(&self) -> &[String] {
        &self.names
    }

    /// The rank's prefix checkpoint storage, present after cache allocation.
    pub fn cache_geometry(&self) -> Option<&flare_selene::CacheGeometry> {
        self.cache.as_ref()
    }

    pub(super) fn execution_context(&self) -> Handle {
        self.green_partition
            .as_ref()
            .map_or(self.context, |partition| partition.compute_context)
    }

    /// CUDA context for host prefix-cache offload streams and GPU codec kernels.
    ///
    /// When GPU checkpoint compression is enabled, Helios reserves a disjoint codec
    /// green context (2-way `(codec, compute)` or 3-way `(worker, codec, compute)`)
    /// so codec kernels never contend with cooperative compute SMs. Without a codec
    /// partition, offload uses the rank's base context so DMA-only transfers do not
    /// bind to the compute green context.
    pub(super) fn offload_context(&self) -> Handle {
        self.green_partition
            .as_ref()
            .filter(|partition| !partition.codec_context.is_null())
            .map_or(self.context, |partition| partition.codec_context)
    }

    /// Map physical VMM backing for one runtime-sized `Capacity::DEVICE_POOL` allocation
    /// at its fixed reserved CUDA virtual address, grant access, and zero it.
    pub(in crate::runtime_core) unsafe fn map_device_pool(
        &mut self,
        allocation: &format::Allocation,
        nbytes: usize,
    ) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        let address = allocation
            .address
            .ok_or_else(|| invalid("runtime-sized device pool requires a fixed virtual address"))?;
        if nbytes % allocation.alignment != 0 || nbytes > allocation.extent() {
            return Err(invalid(
                "runtime-sized device pool size must be aligned and within its virtual extent",
            ));
        }
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location {
                    kind: 1,
                    device: self.device,
                },
                windows: null_mut(),
                flags: [0; 8],
            };
            let mut physical = 0;
            driver.check(
                "cuMemCreate(device_pool)",
                (driver.physical_create)(&mut physical, nbytes, &properties, 0),
            )?;
            let mapped = (driver.map)(address, nbytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap(device_pool)", mapped)?;
            if let Some(storage) = self.allocations.get_mut(&allocation.name) {
                storage.nbytes = nbytes;
                storage.mappings = vec![(address, nbytes)];
            }
            self.grant_storage_access(&allocation.name)?;
            driver.check("cuMemsetD8_v2(device_pool)", (driver.zero)(address, 0, nbytes))?;
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    /// Resolve authenticated external extents, allocate pinned host pools, publish startup
    /// control headers, and prepare every `Execution.async_transfers` channel on this rank.
    ///
    /// An automatic host pool may shrink on an allocation or registration OOM before the
    /// channel publishes its actual byte capacity to the captured graphs.
    pub(in crate::runtime_core) unsafe fn prepare_async_transfers<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        planned_host_cap: u64,
        allow_host_pool_stepdown: bool,
        global_rank: usize,
    ) -> Result<u64> {
        let Some(execution) = core.execution.as_ref() else {
            return Ok(0);
        };
        if execution.async_transfers.is_empty() {
            return Ok(0);
        }
        let mut remaining_host = planned_host_cap;
        let mut total_extent_bytes = 0u64;
        for channel in &execution.async_transfers {
            let device_pool = self.allocation(&channel.device_pool)?;
            let control_ref = channel.control.as_ref().ok_or_else(|| {
                invalid(format!(
                    "async transfer channel {:?} lacks a control reference",
                    channel.name
                ))
            })?;
            let control_alloc = self.allocation(&control_ref.allocation)?;
            let control_offset = protobuf::size(control_ref.offset)?;
            let control_bytes = protobuf::size(channel.control_bytes)?;
            let device_completions_base = match channel.device_completions.as_ref() {
                Some(comp_ref) => {
                    let comp_alloc = self.allocation(&comp_ref.allocation)?;
                    comp_alloc.address as u64 + comp_ref.offset
                }
                None => 0,
            };

            // Resolve authenticated extents from either payload-format `external_extents` or legacy `extents`.
            let mut source_file_map: HashMap<usize, u32> = HashMap::new();
            let mut opened_files: Vec<std::fs::File> = Vec::new();
            let mut open_source = |src_idx: usize| -> Result<u32> {
                if let Some(&local_idx) = source_file_map.get(&src_idx) {
                    return Ok(local_idx);
                }
                let direct = files.direct_file(src_idx)?;
                let cloned = direct
                    .try_clone()
                    .map_err(|e| invalid(format!("clone direct core file: {e}")))?;
                let local_idx = u32::try_from(opened_files.len())
                    .map_err(|_| invalid("too many external extent files"))?;
                opened_files.push(cloned);
                source_file_map.insert(src_idx, local_idx);
                Ok(local_idx)
            };

            let extents = if let Some(table) = core
                .external_extents
                .iter()
                .find(|t| t.channel == channel.name)
            {
                let dir_bytes = files.read(core, &table.directory)?;
                let mut resolved_segments = Vec::with_capacity(table.segments.len());
                for seg_key in &table.segments {
                    let span = files.span(core, seg_key)?;
                    let src_idx = files.source_index(span)?;
                    let (_, abs_off) = files.source(span)?;
                    let local_file = open_source(src_idx)?;
                    resolved_segments.push((local_file, abs_off, span.nbytes));
                }
                crate::async_transfer::decode_extent_directory(
                    &dir_bytes,
                    &resolved_segments,
                    channel.alignment,
                )
                .map_err(invalid)?
            } else {
                let align_mask = u64::from(channel.alignment) - 1;
                let mut entries = Vec::with_capacity(channel.extents.len());
                for (idx, span) in channel.extents.iter().enumerate() {
                    let src_idx = files.source_index(span)?;
                    let (_, abs_off) = files.source(span)?;
                    if span.nbytes == 0
                        || (abs_off & align_mask) != 0
                        || (span.nbytes & align_mask) != 0
                    {
                        return Err(invalid(format!(
                            "async transfer extent {idx} violates {}-byte direct-I/O alignment",
                            channel.alignment
                        )));
                    }
                    let local_file = open_source(src_idx)?;
                    entries.push(crate::async_transfer::ExtentEntry {
                        file_index: local_file,
                        offset: abs_off,
                        nbytes: span.nbytes,
                    });
                }
                entries
            };
            total_extent_bytes = extents
                .iter()
                .fold(total_extent_bytes, |acc, ext| acc.saturating_add(ext.nbytes));

            let host_pool_bytes = crate::async_transfer::resolve_pool_bytes(
                remaining_host,
                None,
                channel.max_host_pool_bytes,
                2 << 20,
            );
            let io_backend = crate::async_transfer::io_backend::from_direct_files(opened_files)
                .map_err(|e| invalid(format!("create async transfer I/O backend: {e}")))?;
            let cfg = crate::async_transfer::ChannelConfig {
                name: channel.name.clone(),
                rank: global_rank,
                device_pool_base: device_pool.address as u64,
                device_pool_bytes: device_pool.nbytes as u64,
                host_pool_bytes,
                control_address: control_alloc.address + control_offset,
                control_bytes,
                device_completions_base,
                completion_slots: channel.completion_slots,
                ring_capacity: channel.ring_capacity,
                alignment: channel.alignment,
                extents,
            };
            let runtime = unsafe {
                crate::async_transfer::AsyncTransferRuntime::prepare(
                    cfg,
                    self.driver.clone(),
                    self.context,
                    self.device,
                    io_backend,
                    allow_host_pool_stepdown,
                )?
            };
            remaining_host = remaining_host.saturating_sub(runtime.host_pool_bytes());
            self.async_transfers.push(runtime);
        }
        Ok(total_extent_bytes)
    }

    /// Start all prepared `AsyncTransfer` channel workers on this rank.
    pub fn start_async_transfers(&self) -> Result<()> {
        for channel in &self.async_transfers {
            channel.start()?;
        }
        Ok(())
    }

    /// Stop and drain all prepared `AsyncTransfer` channel workers on this rank.
    pub fn stop_async_transfers(&self) -> Result<()> {
        let mut first_err = None;
        for channel in self.async_transfers.iter().rev() {
            if let Err(err) = channel.stop() {
                first_err.get_or_insert(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Lock-free telemetry snapshots for all `AsyncTransfer` channels on this rank.
    pub fn async_transfer_snapshots(&self) -> Vec<crate::async_transfer::AsyncTransferSnapshot> {
        self.async_transfers.iter().map(|c| c.snapshot()).collect()
    }

    /// Shared handles to all `AsyncTransfer` channels owned by this rank for lock-free telemetry.
    pub fn async_transfer_handles(
        &self,
    ) -> Vec<Arc<crate::async_transfer::AsyncTransferRuntime>> {
        self.async_transfers.clone()
    }

    /// Launch the prepared persistent worker graph once on its green-context worker stream.
    /// No-op when the core declares no persistent worker or the worker is already running.
    pub fn start_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.start(),
            None => Ok(()),
        }
    }

    /// Signal the mapped-host stop flag, drain the persistent worker stream, and return to `Idle`
    /// so `start_persistent_worker()` can relaunch it on wake.
    pub fn pause_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.pause(),
            None => Ok(()),
        }
    }

    /// Signal the mapped-host stop flag and drain the persistent worker stream.
    /// Idempotent when already stopped or when no persistent worker was configured.
    pub fn stop_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.stop(),
            None => Ok(()),
        }
    }

    /// Current lifecycle state of the rank's persistent worker, if declared.
    pub fn persistent_worker_state(&self) -> Option<WorkerState> {
        self.persistent_worker.as_ref().map(|worker| worker.state())
    }

    /// Lock-free telemetry snapshot from the rank's persistent worker, if declared.
    pub fn persistent_worker_snapshot(
        &self,
    ) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(|worker| worker.snapshot())
    }
    pub(super) fn persistent_worker_control(
        &self,
    ) -> Option<crate::execution::PersistentWorkerControl> {
        self.persistent_worker
            .as_ref()
            .map(persistent_worker::PersistentWorkerRuntime::control)
    }

    pub fn graph_bundle(&self) -> GraphBundle {
        GraphBundle {
            context: self.execution_context() as usize,
            device: self.device,
            graph_execs: self.executables.iter().map(|v| *v as usize).collect(),
            buffers: self
                .allocations
                .values()
                .filter(|a| !matches!(a.memory, Memory::Peer))
                .map(|a| BufferSpan {
                    address: a.address as usize,
                    nbytes: a.nbytes,
                })
                .collect(),
        }
    }

    pub fn allocation(&self, name: &str) -> Result<BufferSpan> {
        let a = self
            .allocations
            .get(name)
            .ok_or_else(|| invalid(format!("unknown allocation {name:?}")))?;
        Ok(BufferSpan {
            address: a.address as usize,
            nbytes: a.nbytes,
        })
    }

    /// Copy an allocation after the caller has drained every replay that uses it.
    pub fn download(&self, name: &str) -> Result<Vec<u8>> {
        if matches!(
            self.persistent_worker_state(),
            Some(WorkerState::Running | WorkerState::Draining | WorkerState::FailedDrain)
        ) {
            return Err(invalid(
                "cannot synchronize primary context while persistent worker is running",
            ));
        }
        let a = self.allocation(name)?;
        let mut bytes = vec![0u8; a.nbytes];
        // SAFETY: The allocation remains owned by self and the output is sized to it.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyDtoH_v2",
                (self.driver.download)(bytes.as_mut_ptr().cast(), a.address as u64, bytes.len()),
            )?;
        }
        Ok(bytes)
    }

    /// Replace allocation contents after draining replay on the owned context.
    pub fn upload(&self, name: &str, bytes: &[u8]) -> Result<()> {
        if matches!(
            self.persistent_worker_state(),
            Some(WorkerState::Running | WorkerState::Draining | WorkerState::FailedDrain)
        ) {
            return Err(invalid(
                "cannot synchronize primary context while persistent worker is running",
            ));
        }
        let a = self.allocation(name)?;
        if bytes.len() != a.nbytes {
            return Err(invalid("upload size differs from allocation"));
        }
        // SAFETY: The owned allocation and input span have equal validated sizes.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyHtoD_v2",
                (self.driver.upload)(a.address as u64, bytes.as_ptr().cast(), bytes.len()),
            )?;
        }
        Ok(())
    }
}

fn stop_rank_workers(
    stop_persistent_worker: impl FnOnce() -> Result<()>,
    stop_async_transfers: impl FnOnce() -> Result<()>,
) -> bool {
    let worker_ok = stop_persistent_worker().is_ok();
    let transfers_ok = stop_async_transfers().is_ok();
    worker_ok && transfers_ok
}

fn drain_rank_execution(
    has_undrained_wake_work: bool,
    cancel_grammar_delivery: impl FnOnce(),
    stop_persistent_worker: impl FnOnce() -> Result<()>,
    stop_async_transfers: impl FnOnce() -> Result<()>,
    sync_context: impl FnOnce() -> bool,
) -> bool {
    if has_undrained_wake_work {
        return false;
    }
    cancel_grammar_delivery();
    if !stop_rank_workers(stop_persistent_worker, stop_async_transfers) {
        return false;
    }
    sync_context()
}

impl NativeResources {
    fn has_undrained_wake_work(&self) -> bool {
        self.vmm_sleep.as_ref().is_some_and(|vmm| {
            vmm.lock()
                .unwrap_or_else(|e| e.into_inner())
                .has_undrained_wake_work()
        })
    }

    /// Cancel and join the rank's `flare-grammar` worker and free its pinned staging buffers
    /// while `MappedHost` mailboxes and the CUDA context remain live.
    pub(super) fn release_grammar_delivery(&mut self) {
        if let Some(gd) = self.grammar_delivery.take() {
            gd.controller.cancel();
            drop(gd);
        }
    }

    /// Phase 1 of teardown: cancel grammar delivery, stop any persistent worker and all async
    /// transfer channels without short-circuiting, then synchronize this rank's CUDA context while
    /// all peer-accessible device memory, `MappedHost` mailboxes, and host workers remain live.
    ///
    /// Returns `false` when an undrained wake-tuning stream is active or when any worker, channel,
    /// or context fails to confirm drain, retaining the driver and preventing subsequent teardown
    /// phases from unmapping live memory.
    pub(super) fn drain_execution_context(&mut self) -> bool {
        if self.context.is_null() {
            return true;
        }
        let has_undrained_wake_work = self.has_undrained_wake_work();
        let drained = drain_rank_execution(
            has_undrained_wake_work,
            || {
                if let Some(gd) = &self.grammar_delivery {
                    gd.controller.cancel();
                }
            },
            || self.stop_persistent_worker(),
            || self.stop_async_transfers(),
            || unsafe {
                let mut previous = null_mut();
                let had_previous = (self.driver.context_get)(&mut previous) == 0;
                let synced = (self.driver.context_set)(self.context) == 0
                    && (self.driver.context_sync)() == 0;
                if had_previous && previous != self.context {
                    let _ = (self.driver.context_set)(previous);
                }
                synced
            },
        );
        if !drained {
            std::mem::forget(self.driver.clone());
            // Retain grammar delivery on any failed drain so dropping a bare `NativeResources`
            // never frees mapped pinned staging while the CUDA context remains undrained.
            std::mem::forget(self.grammar_delivery.take());
            if has_undrained_wake_work {
                // Retain background workers and VMM state so dropping a bare `NativeResources`
                // never stops a channel still serving an undrained wake tuning kernel.
                std::mem::forget(std::mem::take(&mut self.async_transfers));
                std::mem::forget(self.persistent_worker.take());
                std::mem::forget(self.vmm_sleep.take());
            }
            self.context = null_mut();
            return false;
        }
        true
    }

    /// Phase 2 of teardown: destroy all graphs, modules, events, streams, and device/host
    /// mappings after every rank has drained and host offload/Engram/grammar threads have joined,
    /// while peer contexts and shared VA reservations remain alive.
    pub(super) fn destroy_execution_resources(&mut self) -> bool {
        if self.context.is_null() {
            return true;
        }
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            if (self.driver.context_set)(self.context) != 0 {
                if had_previous && previous != self.context {
                    let _ = (self.driver.context_set)(previous);
                }
                std::mem::forget(self.driver.clone());
                std::mem::forget(self.grammar_delivery.take());
                self.context = null_mut();
                return false;
            }
            // Join `flare-grammar` before destroying events or unmapping `MappedHost` mailboxes
            // when a caller invokes Phase 2 without running `release_grammar_delivery` first.
            self.release_grammar_delivery();
            // Poison and detach VMM sleep state before destroying graph executables so direct
            // `ModelSleepController` holders cannot launch a destroyed `CUgraphExec`.
            let teardown_vmm_mappings = self.vmm_sleep.take().map(|vmm| {
                vmm.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take_teardown_mappings()
            });
            if let Some(partition) = self.green_partition.as_mut() {
                partition.destroy_streams(&self.driver);
            }
            for executable in self.executables.drain(..).rev() {
                (self.driver.executable_destroy)(executable);
            }
            for graph in self.templates.drain(..).rev() {
                (self.driver.graph_destroy)(graph);
            }
            for (_, event) in std::mem::take(&mut self.events) {
                (self.driver.event_destroy)(event);
            }
            for (_, module) in self.modules.drain(..).rev() {
                (self.driver.module_unload)(module);
            }
            if let Some(worker) = &self.persistent_worker {
                worker.invalidate_metrics();
            }
            for channel in &self.async_transfers {
                channel.invalidate_control();
            }
            if let Some(remaining) = teardown_vmm_mappings {
                for (address, bytes) in remaining {
                    (self.driver.unmap)(address, bytes);
                }
                for (_, allocation) in std::mem::take(&mut self.allocations) {
                    if allocation.nbytes == 0 {
                        continue;
                    }
                    if matches!(allocation.memory, Memory::Device) && !allocation.fixed {
                        (self.driver.free)(allocation.base);
                    }
                }
            } else {
                for (_, allocation) in std::mem::take(&mut self.allocations) {
                    if allocation.nbytes == 0 {
                        continue;
                    }
                    match (allocation.memory, allocation.fixed) {
                        (Memory::Device, false) => {
                            (self.driver.free)(allocation.base);
                        }
                        (Memory::Device, true) => {
                            for &(address, bytes) in &allocation.mappings {
                                (self.driver.unmap)(address, bytes);
                            }
                        }
                        (Memory::MappedHost, _) => {}
                        (Memory::Peer, _) => {}
                    }
                }
            }
            #[cfg(unix)]
            for address in self.host_registrations.drain(..).rev() {
                (self.driver.host_unregister)(address as Handle);
            }
            #[cfg(unix)]
            for (address, bytes) in self.host_mmap_spans.drain(..).rev() {
                libc::munmap(address as Handle, bytes);
            }
            for (address, bytes) in self.host_mappings.drain(..).rev() {
                (self.driver.unmap)(address, bytes);
            }
            self.async_transfers.clear();
            self.persistent_worker = None;
            if had_previous && previous != self.context {
                (self.driver.context_set)(previous);
            }
            true
        }
    }

    /// Phase 3 of teardown: destroy green contexts, release VA reservations, and destroy or
    /// release this rank's CUDA context.
    pub(super) fn release_reservations_and_context(&mut self) {
        if self.context.is_null() {
            return;
        }
        let context = std::mem::replace(&mut self.context, null_mut());
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            if (self.driver.context_set)(context) != 0 {
                std::mem::forget(self.driver.clone());
                return;
            }
            let mut previous_destroyed = false;
            if let Some(mut partition) = self.green_partition.take() {
                if (!partition.worker_context.is_null() && previous == partition.worker_context)
                    || previous == partition.compute_context
                    || (!partition.codec_context.is_null() && previous == partition.codec_context)
                {
                    previous_destroyed = true;
                }
                partition.destroy_green_contexts(&self.driver);
            }
            for (address, size) in self.reservations.drain(..).rev() {
                (self.driver.release_address)(address, size);
            }
            if self.primary_context {
                if !had_previous || previous == context || previous_destroyed {
                    let _ = (self.driver.context_set)(null_mut());
                }
                (self.driver.primary_ctx_release)(self.device);
            } else {
                (self.driver.context_destroy)(context);
            }
            if had_previous && previous != context && !previous_destroyed {
                (self.driver.context_set)(previous);
            }
        }
    }
    unsafe fn stack_memory_budget(&self) -> Result<stack_limit::StackMemoryBudget> {
        let (mut sm_count, mut max_threads_per_sm) = (0, 0);
        unsafe {
            self.driver.check(
                "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
                (self.driver.device_attribute)(
                    &mut sm_count,
                    MULTIPROCESSOR_COUNT_ATTRIBUTE,
                    self.device,
                ),
            )?;
            self.driver.check(
                "cuDeviceGetAttribute(MAX_THREADS_PER_MULTIPROCESSOR)",
                (self.driver.device_attribute)(
                    &mut max_threads_per_sm,
                    MAX_THREADS_PER_MULTIPROCESSOR_ATTRIBUTE,
                    self.device,
                ),
            )?;
        }
        let available_vram_bytes = unsafe { self.available_memory()? } as u64;
        stack_limit::StackMemoryBudget::from_device_metrics(
            sm_count,
            max_threads_per_sm,
            available_vram_bytes,
        )
        .map_err(invalid)
    }
}

impl Drop for NativeResources {
    fn drop(&mut self) {
        // SAFETY: This owner is the sole resource destroyer. On a failed drain,
        // retain the driver and all GPU resources until process termination.
        if self.drain_execution_context() {
            // Join flare-grammar and free pinned staging while MappedHost mailboxes and the
            // CUDA context remain live.
            self.release_grammar_delivery();
            if self.destroy_execution_resources() {
                self.release_reservations_and_context();
            }
        }
    }
}

unsafe fn apply_context_settings(
    driver: &Driver,
    device: i32,
    context: Handle,
    settings: &format::Context,
    stack_attribution: Option<StackLimitAttribution<'_>>,
) -> Result<()> {
    unsafe {
        let mut previous = null_mut();
        let had_previous = (driver.context_get)(&mut previous) == 0;
        driver.check("cuCtxSetCurrent", (driver.context_set)(context))?;
        let configured = (|| -> Result<()> {
            apply_driver_context_limits(driver, device, &settings.limits, None, stack_attribution)?;
            driver.check(
                "cuCtxSetCacheConfig",
                (driver.context_cache)(settings.cache),
            )
        })();
        if had_previous && previous != context {
            let _ = (driver.context_set)(previous);
        }
        configured
    }
}

#[derive(Clone, Copy, Debug)]
struct PartitionClusterContext {
    avail_sms: u32,
    compute_coscheduled: Option<u32>,
    structured_split: bool,
    codec_hint: &'static str,
}

fn relocate_with_address(
    driver: &Driver,
    address: u64,
    data: &mut [u8],
    relocation: &Relocation,
    offset: usize,
) -> Result<()> {
    match relocation.kind {
        RelocationKind::Pointer => {
            data[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
        }
        RelocationKind::TensorMap => {
            let mut descriptor = TensorMap(data[offset..offset + 128].try_into().unwrap());
            // SAFETY: TensorMap has CUDA's required 64-byte alignment. The
            // descriptor and replacement allocation were validated before use.
            driver.check("cuTensorMapReplaceAddress", unsafe {
                (driver.tensor_map_replace)(&mut descriptor, address as Handle)
            })?;
            data[offset..offset + 128].copy_from_slice(&descriptor.0);
        }
    }
    Ok(())
}

fn bind_blob_with_resolver(
    driver: &Driver,
    blob: &Blob,
    resolve_address: impl Fn(&Reference) -> Result<u64>,
) -> Result<Vec<u8>> {
    let mut data = blob.data.clone();
    for relocation in &blob.relocations {
        let address = resolve_address(&relocation.target)?;
        relocate_with_address(driver, address, &mut data, relocation, relocation.offset)?;
    }
    Ok(data)
}

#[allow(clippy::too_many_arguments)]
unsafe fn resolve_cooperative_launch_with_driver(
    driver: &Driver,
    params: &mut KernelParams,
    avail_sms: u32,
    policy: CooperativeGridPolicy,
    launch_too_large: bool,
    graph_name: &str,
    symbol: &str,
    codec_hint: &str,
    regular_cluster_dims: Option<[u32; 3]>,
    preferred_cluster_dims: Option<[u32; 3]>,
    active_cluster_cta_cap: Option<u64>,
) -> Result<bool> {
    let threads = params
        .block
        .iter()
        .try_fold(1i32, |n, &dim| n.checked_mul(i32::try_from(dim).ok()?))
        .ok_or_else(|| invalid("cooperative kernel block size overflow"))?;
    let mut blocks_per_sm = 0;
    unsafe {
        driver.check(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            (driver.occupancy)(
                &mut blocks_per_sm,
                params.function,
                threads,
                params.shared as usize,
            ),
        )?;
    }
    if blocks_per_sm <= 0 || avail_sms == 0 {
        return Err(invalid("cooperative kernel has no resident CTA capacity"));
    }
    let sm_capacity = blocks_per_sm as u64 * u64::from(avail_sms);
    match plan_cooperative_grid_for_cluster(
        params.grid,
        sm_capacity,
        active_cluster_cta_cap,
        policy,
        launch_too_large,
        graph_name,
        symbol,
        blocks_per_sm,
        avail_sms,
        codec_hint,
        regular_cluster_dims,
        preferred_cluster_dims,
    )? {
        Some(clamped) => {
            params.grid = clamped;
            Ok(true)
        }
        None => Ok(false),
    }
}

struct GraphNodeBuildContext<'a> {
    driver: &'a Driver,
    rank: usize,
    graph_index: usize,
    graph_name: &'a str,
    graph_context: Handle,
    upload_stream: Handle,
    avail_sms: u32,
    partition_sms: Option<u32>,
    partition_cluster: Option<PartitionClusterContext>,
    scope: &'a str,
    effective_hint: &'a str,
    functions: &'a HashMap<usize, Handle>,
    function_symbols: &'a HashMap<usize, &'a str>,
    events: Option<&'a HashMap<String, Handle>>,
    host_vmm: bool,
}

/// Raise `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` on demand whenever a recorded node
/// requires more dynamic shared memory than the function's current allowance (for example, when
/// module deduplication lowers attribute 8 across merged functions, or when a kernel needs >48 KiB).
fn ensure_kernel_dynamic_shared_memory_with(
    shared: u32,
    allowance: &mut u32,
    set_attribute: impl FnOnce(i32) -> Result<()>,
) -> Result<()> {
    if shared > *allowance {
        let bytes = i32::try_from(shared)
            .map_err(|_| invalid("kernel shared-memory size exceeds CUDA's attribute range"))?;
        set_attribute(bytes)?;
        *allowance = shared;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn add_graph_node(
    ctx: &GraphNodeBuildContext<'_>,
    handle: Handle,
    node_index: usize,
    node: &Node,
    dynamic_shared: &mut HashMap<usize, u32>,
    confirmed_max_cluster: &mut u32,
    required_cluster_cache: &mut HashMap<usize, Option<([u32; 3], u32)>>,
    resolve_allocation: &impl Fn(&str) -> Result<ResolvedAllocation>,
) -> Result<Handle> {
    let driver = ctx.driver;
    let resolve_address = |reference: &Reference| -> Result<u64> {
        let info = resolve_allocation(&reference.allocation)?;
        info.address
            .checked_add(reference.offset as u64)
            .ok_or_else(|| invalid("graph reference offset overflow"))
    };
    let mut result = null_mut();
    unsafe {
        match node {
            Node::Kernel {
                function,
                grid,
                block,
                shared,
                arguments,
                attributes,
                cooperative_grid_policy,
            } => {
                let &function_handle = ctx
                    .functions
                    .get(function)
                    .ok_or_else(|| invalid("graph references an unloaded kernel function"))?;
                let allowance = dynamic_shared
                    .get_mut(&(function_handle as usize))
                    .ok_or_else(|| invalid("graph kernel missing shared-memory allowance"))?;
                // Captured nodes retain their launch requirements even if later
                // preparation lowers the function's dynamic shared-memory allowance.
                ensure_kernel_dynamic_shared_memory_with(*shared, allowance, |bytes| {
                    driver.check(
                        "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                        (driver.function_attribute)(function_handle, 8, bytes),
                    )
                })?;
                let mut storage = arguments
                    .iter()
                    .map(|a| bind_blob_with_resolver(driver, a, resolve_address))
                    .collect::<Result<Vec<_>>>()?;
                let mut pointers: Vec<_> =
                    storage.iter_mut().map(|a| a.as_mut_ptr().cast()).collect();
                let mut params = KernelParams {
                    function: function_handle,
                    grid: *grid,
                    block: *block,
                    shared: *shared,
                    arguments: pointers.as_mut_ptr(),
                    extra: null_mut(),
                    kernel: null_mut(),
                    context: null_mut(),
                };
                let status = (driver.graph_kernel)(&mut result, handle, null(), 0, &params);
                let symbol = ctx
                    .function_symbols
                    .get(function)
                    .copied()
                    .unwrap_or("unknown");
                if status != 0 {
                    driver.check(
                        &format!(
                            "cuGraphAddKernelNode_v2 for graph {} node {} kernel {symbol} (grid {grid:?}, block {block:?}, shared {shared})",
                            ctx.graph_name, node_index
                        ),
                        status,
                    )?;
                }
                let count_compute_partition = ctx
                    .partition_cluster
                    .filter(|p| !p.structured_split && p.compute_coscheduled.is_some());
                let replay_attributes = kernel_attributes_for_replay(attributes);
                let diag_node = KernelNodeDiagnosticContext {
                    rank: ctx.rank,
                    graph_index: ctx.graph_index,
                    graph_name: ctx.graph_name,
                    node_index,
                };
                if let Some(count_partition) = count_compute_partition {
                    let mut bound_attributes = Vec::with_capacity(attributes.len());
                    for attribute in replay_attributes {
                        let bytes =
                            bind_blob_with_resolver(driver, &attribute.value, resolve_address)?;
                        let value = kernel_attribute_words_from_bytes(&bytes)?;
                        let cluster = match attribute.id {
                            CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => {
                                // Per-node check also covers legacy cores whose
                                // manifest leaves max_cluster_size at 0.
                                cluster_dims_from_bytes(&bytes)?
                            }
                            CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION => {
                                preferred_cluster_dims_from_bytes(&bytes)?
                            }
                            _ => None,
                        };
                        bound_attributes.push(BoundKernelAttribute {
                            id: attribute.id,
                            value,
                            cluster,
                            meta: RecordedAttributeMeta::from_recorded(attribute),
                        });
                    }
                    let compile_time_cluster = resolve_cached_required_cluster_dims(
                        required_cluster_cache,
                        function_handle as usize,
                        &bound_attributes,
                        || query_function_required_cluster_dims(driver, function_handle),
                    )?;
                    let attr_ctx = KernelNodeAttributeContext {
                        graph_name: ctx.graph_name,
                        partition_sms: ctx.partition_sms,
                        partition: count_partition,
                        compile_time_cluster,
                    };
                    let node_confirmed = apply_count_split_kernel_node_attributes(
                        attr_ctx,
                        &bound_attributes,
                        &mut params,
                        |id, value| (driver.graph_attribute)(result, id, value.as_ptr().cast()),
                        |kernel_params,
                         launch_too_large,
                         regular_dims,
                         preferred_dims,
                         active_cluster_cta_cap| {
                            if resolve_cooperative_launch_with_driver(
                                driver,
                                kernel_params,
                                ctx.avail_sms,
                                *cooperative_grid_policy,
                                launch_too_large,
                                ctx.graph_name,
                                symbol,
                                ctx.effective_hint,
                                regular_dims,
                                preferred_dims,
                                active_cluster_cta_cap,
                            )? {
                                driver.check(
                                    "cuGraphKernelNodeSetParams_v2",
                                    (driver.graph_kernel_params)(result, kernel_params),
                                )?;
                                Ok(true)
                            } else {
                                Ok(false)
                            }
                        },
                        |attr, status| {
                            check_kernel_node_attribute_status_with(
                                diag_node,
                                attr.id,
                                status,
                                ctx.partition_cluster,
                                || attr.meta,
                                || driver.api_version(),
                                |op, code| driver.check(op, code),
                            )
                        },
                        |final_grid, cluster_attr, extra_attrs, query_potential| {
                            query_cluster_support_with(
                                driver.occupancy_max_potential_cluster_size,
                                driver.occupancy_max_active_clusters,
                                function_handle,
                                ClusterLaunchShape {
                                    grid: final_grid,
                                    block: *block,
                                    shared: *shared,
                                    stream: ctx.upload_stream,
                                    cluster_attr,
                                    extra_attrs,
                                    query_potential,
                                },
                            )
                        },
                    )?;
                    *confirmed_max_cluster = (*confirmed_max_cluster).max(node_confirmed);
                } else {
                    // Unpartitioned loads, worker graphs, and structured-split
                    // partitions preserve recorded attribute order while proactively
                    // clamping cooperative grids (including cluster-aligned multiples)
                    // without count-split probes.
                    apply_ordered_kernel_node_attributes(
                        OrderedKernelAttributeContext {
                            graph_name: ctx.graph_name,
                            partition_cluster: ctx.partition_cluster,
                            avail_sms: ctx.avail_sms,
                            scope: ctx.scope,
                            effective_hint: ctx.effective_hint,
                        },
                        replay_attributes,
                        &mut params,
                        |blob| bind_blob_with_resolver(driver, blob, resolve_address),
                        |id, value| (driver.graph_attribute)(result, id, value.as_ptr().cast()),
                        |kernel_params, launch_too_large, regular_dims, preferred_dims| {
                            let effective_regular = match regular_dims {
                                Some(dims) => Some(dims),
                                None => resolve_cached_required_cluster_dims(
                                    required_cluster_cache,
                                    function_handle as usize,
                                    &[],
                                    || {
                                        query_function_required_cluster_dims(
                                            driver,
                                            function_handle,
                                        )
                                    },
                                )?
                                .map(|(dims, _)| dims),
                            };
                            resolve_cooperative_launch_with_driver(
                                driver,
                                kernel_params,
                                ctx.avail_sms,
                                *cooperative_grid_policy,
                                launch_too_large,
                                ctx.graph_name,
                                symbol,
                                ctx.effective_hint,
                                effective_regular,
                                preferred_dims,
                                None,
                            )
                        },
                        |kernel_params| {
                            driver.check(
                                "cuGraphKernelNodeSetParams_v2",
                                (driver.graph_kernel_params)(result, kernel_params),
                            )
                        },
                        |attribute, status| {
                            check_kernel_node_attribute_status_with(
                                diag_node,
                                attribute.id,
                                status,
                                ctx.partition_cluster,
                                || RecordedAttributeMeta::from_recorded(attribute),
                                || driver.api_version(),
                                |op, code| driver.check(op, code),
                            )
                        },
                    )?;
                }
            }
            Node::Memset {
                destination,
                pitch,
                value,
                element_size,
                width,
                height,
            } => {
                let params = MemsetParams {
                    destination: resolve_address(destination)?,
                    pitch: *pitch,
                    value: *value,
                    element_size: *element_size,
                    width: *width,
                    height: *height,
                };
                let status = (driver.graph_memset)(
                    &mut result,
                    handle,
                    null(),
                    0,
                    &params,
                    ctx.graph_context,
                );
                if status == 1 {
                    // Tegra CUDA 12.6 rejects VMM addresses in cuGraphAddMemsetNode
                    // directly, but accepts the same memset captured as a child graph.
                    let mut stream = null_mut();
                    driver.check("cuStreamCreate", (driver.stream_create)(&mut stream, 1))?;
                    let mut child = null_mut();
                    let captured = (|| -> Result<()> {
                        driver.check(
                            "cuStreamBeginCapture_v2",
                            (driver.stream_begin_capture)(stream, 2),
                        )?;
                        let memset_status = if params.height <= 1 {
                            match params.element_size {
                                1 => (driver.memset_d8_async)(
                                    params.destination,
                                    params.value as u8,
                                    params.width,
                                    stream,
                                ),
                                2 => (driver.memset_d16_async)(
                                    params.destination,
                                    params.value as u16,
                                    params.width,
                                    stream,
                                ),
                                4 => (driver.memset_d32_async)(
                                    params.destination,
                                    params.value,
                                    params.width,
                                    stream,
                                ),
                                _ => 1,
                            }
                        } else {
                            match params.element_size {
                                1 => (driver.memset_d2d8_async)(
                                    params.destination,
                                    params.pitch,
                                    params.value as u8,
                                    params.width,
                                    params.height,
                                    stream,
                                ),
                                2 => (driver.memset_d2d16_async)(
                                    params.destination,
                                    params.pitch,
                                    params.value as u16,
                                    params.width,
                                    params.height,
                                    stream,
                                ),
                                4 => (driver.memset_d2d32_async)(
                                    params.destination,
                                    params.pitch,
                                    params.value,
                                    params.width,
                                    params.height,
                                    stream,
                                ),
                                _ => 1,
                            }
                        };
                        let end_status = (driver.stream_end_capture)(stream, &mut child);
                        driver.check("cuMemsetAsync(graph capture)", memset_status)?;
                        driver.check("cuStreamEndCapture", end_status)?;
                        driver.check(
                            "cuGraphAddChildGraphNode",
                            (driver.graph_child)(&mut result, handle, null(), 0, child),
                        )
                    })();
                    if !child.is_null() {
                        let _ = (driver.graph_destroy)(child);
                    }
                    let _ = (driver.stream_destroy)(stream);
                    captured?;
                } else {
                    driver.check("cuGraphAddMemsetNode", status)?;
                }
            }
            Node::Empty => {
                driver.check(
                    "cuGraphAddEmptyNode",
                    (driver.graph_empty)(&mut result, handle, null(), 0),
                )?;
            }
            Node::EventWait { event } => {
                let events = ctx.events.ok_or_else(|| {
                    invalid("cold-wake tuning graph unexpectedly contains an EventWait node")
                })?;
                let &event_handle = events
                    .get(event)
                    .ok_or_else(|| invalid(format!("unknown graph event {event:?}")))?;
                driver.check(
                    "cuGraphAddEventWaitNode",
                    (driver.graph_event_wait)(&mut result, handle, null(), 0, event_handle),
                )?;
            }
            Node::BatchMemOp { ops, flags } => {
                let mut params_vec: Vec<BatchMemOpParam> = ops
                    .iter()
                    .map(|op| -> Result<BatchMemOpParam> {
                        let mut raw = BatchMemOpParam { pad: [0; 6] };
                        match op {
                            BatchMemOpKind::Wait32 {
                                address,
                                value,
                                flags,
                            } => {
                                raw.value_op = StreamMemOpValueParams {
                                    operation: CU_STREAM_MEM_OP_WAIT_VALUE_32 as i32,
                                    _pad0: 0,
                                    address: resolve_address(address)?,
                                    value: u64::from(*value),
                                    flags: *flags,
                                    _pad1: 0,
                                    alias: 0,
                                };
                            }
                            BatchMemOpKind::Write32 {
                                address,
                                value,
                                flags,
                            } => {
                                raw.value_op = StreamMemOpValueParams {
                                    operation: CU_STREAM_MEM_OP_WRITE_VALUE_32 as i32,
                                    _pad0: 0,
                                    address: resolve_address(address)?,
                                    value: u64::from(*value),
                                    flags: *flags,
                                    _pad1: 0,
                                    alias: 0,
                                };
                            }
                            BatchMemOpKind::FlushRemoteWrites { flags } => {
                                raw.barrier = StreamMemOpBarrierParams {
                                    operation: CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES as i32,
                                    flags: *flags,
                                };
                            }
                            BatchMemOpKind::Wait64 {
                                address,
                                value,
                                flags,
                            } => {
                                raw.value_op = StreamMemOpValueParams {
                                    operation: CU_STREAM_MEM_OP_WAIT_VALUE_64 as i32,
                                    _pad0: 0,
                                    address: resolve_address(address)?,
                                    value: *value,
                                    flags: *flags,
                                    _pad1: 0,
                                    alias: 0,
                                };
                            }
                            BatchMemOpKind::Write64 {
                                address,
                                value,
                                flags,
                            } => {
                                raw.value_op = StreamMemOpValueParams {
                                    operation: CU_STREAM_MEM_OP_WRITE_VALUE_64 as i32,
                                    _pad0: 0,
                                    address: resolve_address(address)?,
                                    value: *value,
                                    flags: *flags,
                                    _pad1: 0,
                                    alias: 0,
                                };
                            }
                            BatchMemOpKind::Barrier { flags } => {
                                raw.barrier = StreamMemOpBarrierParams {
                                    operation: CU_STREAM_MEM_OP_BARRIER as i32,
                                    flags: *flags,
                                };
                            }
                        }
                        Ok(raw)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let count = c_uint::try_from(params_vec.len())
                    .map_err(|_| invalid("batch mem op count overflows u32"))?;
                let node_params = BatchMemOpNodeParams {
                    ctx: ctx.graph_context,
                    count,
                    param_array: params_vec.as_mut_ptr(),
                    flags: *flags,
                };
                driver.check(
                    "cuGraphAddBatchMemOpNode",
                    (driver.graph_batch_mem_op)(&mut result, handle, null(), 0, &node_params),
                )?;
            }
            Node::Copy {
                source,
                destination,
                nbytes,
            } => {
                let src = resolve_allocation(&source.allocation)?;
                let dst = resolve_allocation(&destination.allocation)?;
                let params = CopyParams {
                    source: copy_endpoint(src, source.offset, *nbytes, ctx.host_vmm)?,
                    destination: copy_endpoint(dst, destination.offset, *nbytes, ctx.host_vmm)?,
                    width: *nbytes,
                    height: 1,
                    depth: 1,
                };
                let status =
                    (driver.graph_copy)(&mut result, handle, null(), 0, &params, ctx.graph_context);
                check_copy_node_status_with(
                    ctx.graph_name,
                    node_index,
                    source,
                    src,
                    destination,
                    dst,
                    *nbytes,
                    ctx.host_vmm,
                    status,
                    |op, code| driver.check(op, code),
                )?;
            }
        }
    }
    Ok(result)
}

unsafe fn add_graph_edges(
    driver: &Driver,
    handle: Handle,
    node_count: usize,
    edge_count: usize,
    nodes: &[Handle],
    records: &mut payload::RecordReader<'_>,
) -> Result<Vec<(usize, usize, [u8; 8])>> {
    unsafe {
        add_graph_edges_from(driver, handle, node_count, edge_count, nodes, || {
            protobuf::edge(records.read()?)
        })
    }
}

unsafe fn add_graph_edges_from(
    driver: &Driver,
    handle: Handle,
    node_count: usize,
    edge_count: usize,
    nodes: &[Handle],
    mut next_edge: impl FnMut() -> Result<format::Edge>,
) -> Result<Vec<(usize, usize, [u8; 8])>> {
    let mut dependencies = format::Dependencies::new(node_count);
    let add_dependencies = |sources: &mut Vec<Handle>,
                            destinations: &mut Vec<Handle>,
                            data: &mut Vec<[u8; 8]>|
     -> Result<()> {
        if sources.is_empty() {
            return Ok(());
        }
        unsafe {
            driver.check(
                "cuGraphAddDependencies_v2",
                (driver.graph_edges)(
                    handle,
                    sources.as_ptr(),
                    destinations.as_ptr(),
                    data.as_ptr(),
                    data.len(),
                ),
            )?;
        }
        sources.clear();
        destinations.clear();
        data.clear();
        Ok(())
    };
    // Do not size this from the unvalidated declared edge count: a
    // corrupt count would turn a structured "truncated graph
    // record" error into a capacity-overflow panic or an OOM abort.
    let mut declared = Vec::new();
    for begin in (0..edge_count).step_by(4096) {
        let mut sources = Vec::new();
        let mut destinations = Vec::new();
        let mut data = Vec::new();
        for _ in begin..(begin + 4096).min(edge_count) {
            let edge = next_edge()?;
            dependencies.add(&edge)?;
            declared.push((
                nodes[edge.source] as usize,
                nodes[edge.destination] as usize,
                edge.data,
            ));
            if data.last().is_some_and(|previous| previous != &edge.data) {
                // A mixed batch can apply its first annotation to every
                // edge. Flush at each change so programmatic ports and
                // types survive without changing captured edge order.
                add_dependencies(&mut sources, &mut destinations, &mut data)?;
            }
            sources.push(nodes[edge.source]);
            destinations.push(nodes[edge.destination]);
            data.push(edge.data);
        }
        add_dependencies(&mut sources, &mut destinations, &mut data)?;
    }
    dependencies.finish()?;
    Ok(declared)
}

/// Deterministic Kahn topological ordering for direct single-stream replay of an acyclic
/// tuning graph DAG. Validates every edge through `format::Dependencies` and fails closed on
/// cycles, self-loops, duplicate edges, or out-of-range indices.
fn topological_node_order(node_count: usize, edges: &[format::Edge]) -> Result<Vec<usize>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let mut deps = format::Dependencies::new(node_count);
    let mut in_degree = vec![0usize; node_count];
    let mut adj = vec![Vec::new(); node_count];
    for edge in edges {
        deps.add(edge)?;
        adj[edge.source].push(edge.destination);
        in_degree[edge.destination] += 1;
    }
    deps.finish()?;
    let mut ready: BinaryHeap<Reverse<usize>> = (0..node_count)
        .filter(|&node| in_degree[node] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(node_count);
    while let Some(Reverse(u)) = ready.pop() {
        order.push(u);
        for &v in &adj[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                ready.push(Reverse(v));
            }
        }
    }
    if order.len() != node_count {
        return Err(invalid("tuning graph contains a dependency cycle"));
    }
    Ok(order)
}

/// True when a recorded kernel launch attribute can be handled by the direct `cuLaunchKernelEx`
/// path (forwarded verbatim or, for literal default `CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION`,
/// omitted via [`kernel_attributes_for_replay`]) without CUDA graph-node cooperative-grid clamping,
/// cluster-partition probing, or graphs-only semantics
/// (`CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE`).
fn can_forward_launch_attribute_ex(attr: &format::Attribute) -> bool {
    if attr.value.data.len() != 64 {
        return false;
    }
    match attr.id {
        // Non-zero cooperative launch requires SM-occupancy grid clamping handled by the graph
        // builder; zero cooperative is a no-op accepted by `cuLaunchKernelEx`.
        CU_LAUNCH_ATTRIBUTE_COOPERATIVE => {
            attr.value.relocations.is_empty()
                && u32::from_ne_bytes(attr.value.data[..4].try_into().unwrap()) == 0
        }
        // Non-zero explicit cluster dims require SM/partition cluster validation; zero cluster
        // dims `{0, 0, 0}` mean no cluster override.
        CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => {
            attr.value.relocations.is_empty() && attr.value.data[..12].iter().all(|&b| b == 0)
        }
        // Literal default preferred cluster dimension (`[0; 64]` with no relocations) is omitted
        // by `kernel_attributes_for_replay` so drivers that reject attribute 11 still launch
        // cleanly; any non-zero byte or relocation fails closed to the graph fallback
        // (`add_graph_node`) to preserve full validation and diagnostics.
        CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION => {
            attr.value.relocations.is_empty() && attr.value.data == [0; 64]
        }
        // Launch-valid attributes forwarded verbatim via `cuLaunchKernelEx`:
        // ACCESS_POLICY_WINDOW(1), CLUSTER_SCHEDULING_POLICY_PREFERENCE(5),
        // PROGRAMMATIC_STREAM_SERIALIZATION(6), PRIORITY(8), MEM_SYNC_DOMAIN_MAP(9),
        // MEM_SYNC_DOMAIN(10), PREFERRED_SHARED_MEMORY_CARVEOUT(14),
        // NVLINK_UTIL_CENTRIC_SCHEDULING(16), PORTABLE_CLUSTER_SIZE_MODE(17),
        // SHARED_MEMORY_MODE(18).
        1 | 5 | 6 | 8 | 9 | 10 | 14 | 16 | 17 | 18 => true,
        // Graphs-only (13), event-bearing (7, 12), or unknown attribute IDs fail closed to the
        // temporary `CUgraph` fallback.
        _ => false,
    }
}

/// True when every node in a one-shot tuning graph can be launched directly onto a single CUDA
/// stream (`cuLaunchKernelEx` / `cuMemcpyAsync` / `cuMemset*Async`) without allocating any
/// `CUgraphExec` QMD device memory in the CUDA context's internal graph pool.
fn can_launch_direct(nodes: &[Node]) -> bool {
    nodes.iter().all(|node| match node {
        Node::Empty | Node::Copy { .. } => true,
        Node::Kernel {
            attributes,
            cooperative_grid_policy,
            ..
        } => {
            attributes.iter().all(can_forward_launch_attribute_ex)
                && matches!(cooperative_grid_policy, CooperativeGridPolicy::Unspecified)
        }
        Node::Memset { element_size, .. } => matches!(element_size, 1 | 2 | 4),
        Node::EventWait { .. } | Node::BatchMemOp { .. } => false,
    })
}

/// Shared execution context passed to [`execute_cold_wake_tuning_graph`] for both early startup
/// tuning and level-2 VMM cold-wake replay.
struct TuningReplayContext<'a> {
    driver: &'a Driver,
    base_context: Handle,
    execution_context: Handle,
    rank: usize,
    device_sms: u32,
    partition_cluster: Option<PartitionClusterContext>,
    reference_allocations: &'a HashMap<String, ResolvedAllocation>,
    host_vmm: bool,
    surviving_modules: &'a HashMap<String, Handle>,
    deadline: std::time::Instant,
    phase_label: &'a str,
    drain_timeout: std::time::Duration,
    load_exclusive_modules: bool,
}

/// Execute one early-startup or level-2 cold-wake tuning graph and tear down all temporary CUDA
/// resources immediately after drain.
///
/// Prefers direct topological single-stream launch (`cuLaunchKernelEx` / `cuMemcpyAsync` /
/// `cuMemset*Async`) on unpartitioned contexts whenever `can_launch_direct` holds so 0 bytes are
/// allocated in the CUDA context's internal graph-QMD pool (preserving full startup VRAM
/// reclamation and guaranteeing zero QMD pool growth during level-2 cold wake while serving
/// graphs remain live). Falls back to temporary `CUgraphInstantiateWithFlags` -> `cuGraphLaunch`
/// -> `cuGraphExecDestroy` for partitioned contexts, `BatchMemOp`, cooperative/cluster launches,
/// or graphs-only attributes.
unsafe fn execute_cold_wake_tuning_graph(
    ctx: &TuningReplayContext<'_>,
    cold_graph: &sleep::ColdWakeTuningGraph,
) -> std::result::Result<(), sleep::TuningLaunchError> {
    let driver = ctx.driver;
    let drained_err = |error| sleep::TuningLaunchError {
        error,
        drained: true,
    };
    // Enforce declared SM and Green Context partition bounds uniformly across both the direct
    // launch path and the temporary `CUgraphExec` fallback before touching GPU state.
    if let Some(partition) = ctx.partition_cluster {
        validate_graph_partition_bounds(
            &cold_graph.graph_header.name,
            cold_graph.graph_header.min_compute_sms,
            cold_graph.graph_header.max_cluster_size,
            partition,
        )
        .map_err(drained_err)?;
    } else {
        validate_graph_sm_bounds(
            &cold_graph.graph_header.name,
            cold_graph.graph_header.min_compute_sms,
            cold_graph.graph_header.max_cluster_size,
            ctx.device_sms,
            false,
            "",
        )
        .map_err(drained_err)?;
    }
    let mut records = payload::RecordReader::Borrowed {
        bytes: &cold_graph.graph_bytes,
        position: 0,
    };
    let mut decoded_nodes = Vec::with_capacity(cold_graph.graph_header.node_count);
    for _ in 0..cold_graph.graph_header.node_count {
        let raw = records.read().map_err(drained_err)?;
        decoded_nodes.push(protobuf::node(raw).map_err(drained_err)?);
    }
    let mut decoded_edges = Vec::with_capacity(cold_graph.graph_header.edge_count);
    for _ in 0..cold_graph.graph_header.edge_count {
        let raw = records.read().map_err(drained_err)?;
        decoded_edges.push(protobuf::edge(raw).map_err(drained_err)?);
    }
    records.finish().map_err(drained_err)?;

    let resolve_address = |reference: &Reference| -> Result<u64> {
        let info = ctx
            .reference_allocations
            .get(&reference.allocation)
            .ok_or_else(|| {
                invalid(format!(
                    "tuning graph {:?} references unknown allocation {:?}",
                    cold_graph.name, reference.allocation
                ))
            })?;
        info.address
            .checked_add(reference.offset as u64)
            .ok_or_else(|| invalid("tuning graph reference offset overflow"))
    };

    if ctx.partition_cluster.is_none() && can_launch_direct(&decoded_nodes) {
        let topo_order =
            topological_node_order(decoded_nodes.len(), &decoded_edges).map_err(drained_err)?;
        let mut loaded_exclusive: Vec<(String, Handle)> = Vec::new();
        let cleanup_exclusive = |loaded: &mut Vec<(String, Handle)>| unsafe {
            if !loaded.is_empty() {
                let _ = (driver.context_set)(ctx.base_context);
                for (_, handle) in loaded.drain(..).rev() {
                    let _ = (driver.module_unload)(handle);
                }
            }
        };
        let setup = (|| -> Result<HashMap<usize, Handle>> {
            unsafe {
                driver.check(
                    "cuCtxSetCurrent(tuning_direct_mod)",
                    (driver.context_set)(ctx.base_context),
                )?;
                let mut module_handles: HashMap<&str, Handle> = ctx
                    .surviving_modules
                    .iter()
                    .map(|(name, &handle)| (name.as_str(), handle))
                    .collect();
                let mut exclusive_names: HashSet<&str> = HashSet::new();
                if ctx.load_exclusive_modules {
                    for (name, cubin) in &cold_graph.exclusive_modules {
                        let mut handle = null_mut();
                        driver.check(
                            "cuModuleLoadData(cold_wake_tuning)",
                            (driver.module_load)(&mut handle, cubin.as_ptr().cast()),
                        )?;
                        loaded_exclusive.push((name.clone(), handle));
                        module_handles.insert(name.as_str(), handle);
                        exclusive_names.insert(name.as_str());
                    }
                }
                let mut functions = HashMap::with_capacity(cold_graph.functions.len());
                let mut dynamic_shared = HashMap::with_capacity(cold_graph.functions.len());
                for func in &cold_graph.functions {
                    let &module_handle =
                        module_handles.get(func.module.as_str()).ok_or_else(|| {
                            invalid(format!(
                                "tuning graph {:?} references missing module {:?}",
                                cold_graph.name, func.module
                            ))
                        })?;
                    let symbol = CString::new(func.symbol.as_str())
                        .map_err(|_| invalid("tuning kernel symbol contains NUL byte"))?;
                    let mut fn_handle = null_mut();
                    driver.check(
                        "cuModuleGetFunction(tuning_direct)",
                        (driver.function)(&mut fn_handle, module_handle, symbol.as_ptr()),
                    )?;
                    if exclusive_names.contains(func.module.as_str()) {
                        driver.check(
                            "cuFuncLoad(cold_wake_tuning)",
                            (driver.function_load)(fn_handle),
                        )?;
                        for [attribute, value] in &func.attributes {
                            driver.check(
                                "cuFuncSetAttribute(cold_wake_tuning)",
                                (driver.function_attribute)(fn_handle, *attribute, *value),
                            )?;
                        }
                    }
                    let mut bytes = 0;
                    driver.check(
                        "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                        (driver.function_get_attribute)(&mut bytes, 8, fn_handle),
                    )?;
                    dynamic_shared.insert(fn_handle as usize, bytes as u32);
                    functions.insert(func.id, fn_handle);
                }
                // Validate every node's function, raise dynamic shared memory on demand (matching
                // `add_graph_node`), and validate relocation targets before enqueuing GPU work so
                // manifest or driver errors fail cleanly with `drained: true`.
                for node in &decoded_nodes {
                    match node {
                        Node::Kernel {
                            function,
                            shared,
                            arguments,
                            attributes,
                            ..
                        } => {
                            let &fn_handle = functions.get(function).ok_or_else(|| {
                                invalid(format!(
                                    "tuning graph {:?} references unknown function {function}",
                                    cold_graph.name
                                ))
                            })?;
                            let allowance = dynamic_shared
                                .get_mut(&(fn_handle as usize))
                                .ok_or_else(|| {
                                    invalid("tuning kernel missing shared-memory allowance")
                                })?;
                            ensure_kernel_dynamic_shared_memory_with(
                                *shared,
                                allowance,
                                |bytes| {
                                    driver.check(
                                        "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                                        (driver.function_attribute)(fn_handle, 8, bytes),
                                    )
                                },
                            )?;
                            for arg in arguments {
                                for rel in &arg.relocations {
                                    resolve_address(&rel.target)?;
                                }
                            }
                            for attr in attributes {
                                if attr.value.data.len() != 64 {
                                    return Err(invalid(
                                        "tuning kernel launch attribute payload must be 64 bytes",
                                    ));
                                }
                                for rel in &attr.value.relocations {
                                    resolve_address(&rel.target)?;
                                }
                            }
                        }
                        Node::Copy {
                            source,
                            destination,
                            ..
                        } => {
                            resolve_address(source)?;
                            resolve_address(destination)?;
                        }
                        Node::Memset { destination, .. } => {
                            resolve_address(destination)?;
                        }
                        Node::Empty => {}
                        Node::EventWait { .. } | Node::BatchMemOp { .. } => {
                            return Err(invalid("unexpected node in direct tuning replay"));
                        }
                    }
                }
                Ok(functions)
            }
        })();
        let functions = match setup {
            Ok(handles) => handles,
            Err(error) => {
                cleanup_exclusive(&mut loaded_exclusive);
                return Err(drained_err(error));
            }
        };
        let launch = unsafe {
            sleep::launch_and_drain_tuning_work(
                driver,
                ctx.execution_context,
                ctx.rank,
                &cold_graph.name,
                cold_graph.status_address,
                ctx.deadline,
                ctx.phase_label,
                ctx.drain_timeout,
                || Ok(()),
                |stream| {
                    let mut bound: Vec<Vec<u8>> = Vec::new();
                    let mut launch_attrs: Vec<driver::LaunchAttribute> = Vec::new();
                    let mut pointers: Vec<*mut std::ffi::c_void> = Vec::new();
                    for &node_idx in &topo_order {
                        match &decoded_nodes[node_idx] {
                            Node::Empty => {}
                            Node::Kernel {
                                function,
                                grid,
                                block,
                                shared,
                                arguments,
                                attributes,
                                ..
                            } => {
                                let fn_handle = functions[function];
                                bound.clear();
                                bound.reserve(arguments.len());
                                for arg in arguments {
                                    bound.push(bind_blob_with_resolver(
                                        driver,
                                        arg,
                                        resolve_address,
                                    )?);
                                }
                                launch_attrs.clear();
                                launch_attrs.reserve(attributes.len());
                                for attr in kernel_attributes_for_replay(attributes) {
                                    let bytes = bind_blob_with_resolver(
                                        driver,
                                        &attr.value,
                                        resolve_address,
                                    )?;
                                    let mut value = [0u64; 8];
                                    std::ptr::copy_nonoverlapping(
                                        bytes.as_ptr(),
                                        value.as_mut_ptr().cast(),
                                        64,
                                    );
                                    launch_attrs.push(driver::LaunchAttribute {
                                        id: attr.id,
                                        pad: [0; 4],
                                        value,
                                    });
                                }
                                pointers.clear();
                                pointers.extend(
                                    bound.iter_mut().map(|bytes| bytes.as_mut_ptr().cast()),
                                );
                                let config = driver::LaunchConfig {
                                    grid: *grid,
                                    block: *block,
                                    shared_mem_bytes: *shared,
                                    stream,
                                    attrs: if launch_attrs.is_empty() {
                                        null_mut()
                                    } else {
                                        launch_attrs.as_mut_ptr()
                                    },
                                    num_attrs: launch_attrs.len() as u32,
                                };
                                driver.check(
                                    "cuLaunchKernelEx(tuning_direct)",
                                    (driver.launch_kernel_ex)(
                                        &config,
                                        fn_handle,
                                        pointers.as_mut_ptr(),
                                        null_mut(),
                                    ),
                                )?;
                            }
                            Node::Copy {
                                source,
                                destination,
                                nbytes,
                            } => {
                                let src = resolve_address(source)?;
                                let dst = resolve_address(destination)?;
                                driver.check(
                                    "cuMemcpyAsync(tuning_direct)",
                                    (driver.memcpy_async)(dst, src, *nbytes, stream),
                                )?;
                            }
                            Node::Memset {
                                destination,
                                value,
                                element_size,
                                width,
                                height,
                                pitch,
                            } => {
                                let dst = resolve_address(destination)?;
                                let status = if *height <= 1 {
                                    match element_size {
                                        1 => (driver.memset_d8_async)(
                                            dst,
                                            *value as u8,
                                            *width,
                                            stream,
                                        ),
                                        2 => (driver.memset_d16_async)(
                                            dst,
                                            *value as u16,
                                            *width,
                                            stream,
                                        ),
                                        4 => (driver.memset_d32_async)(dst, *value, *width, stream),
                                        _ => 1,
                                    }
                                } else {
                                    match element_size {
                                        1 => (driver.memset_d2d8_async)(
                                            dst,
                                            *pitch,
                                            *value as u8,
                                            *width,
                                            *height,
                                            stream,
                                        ),
                                        2 => (driver.memset_d2d16_async)(
                                            dst,
                                            *pitch,
                                            *value as u16,
                                            *width,
                                            *height,
                                            stream,
                                        ),
                                        4 => (driver.memset_d2d32_async)(
                                            dst,
                                            *pitch,
                                            *value,
                                            *width,
                                            *height,
                                            stream,
                                        ),
                                        _ => 1,
                                    }
                                };
                                driver.check("cuMemsetAsync(tuning_direct)", status)?;
                            }
                            Node::EventWait { .. } | Node::BatchMemOp { .. } => {
                                return Err(invalid("unexpected node in direct tuning replay"));
                            }
                        }
                    }
                    Ok(())
                },
            )
        };
        match launch {
            Ok(()) => unsafe {
                if ctx.execution_context != ctx.base_context {
                    driver
                        .check(
                            "cuCtxSetCurrent(tuning_sync)",
                            (driver.context_set)(ctx.execution_context),
                        )
                        .map_err(drained_err)?;
                    driver
                        .check("cuCtxSynchronize(tuning_sync)", (driver.context_sync)())
                        .map_err(drained_err)?;
                }
                driver
                    .check(
                        "cuCtxSetCurrent(tuning_cleanup)",
                        (driver.context_set)(ctx.base_context),
                    )
                    .map_err(drained_err)?;
                driver
                    .check("cuCtxSynchronize(tuning_cleanup)", (driver.context_sync)())
                    .map_err(drained_err)?;
                let mut first_err = None;
                for (_, handle) in loaded_exclusive.drain(..).rev() {
                    if let Err(err) = driver.check(
                        "cuModuleUnload(cold_wake_tuning)",
                        (driver.module_unload)(handle),
                    ) && first_err.is_none()
                    {
                        first_err = Some(err);
                    }
                }
                if let Some(err) = first_err {
                    return Err(drained_err(err));
                }
                Ok(())
            },
            Err(err) => {
                if err.drained {
                    unsafe {
                        if ctx.execution_context != ctx.base_context {
                            let _ = (driver.context_set)(ctx.execution_context);
                            let _ = (driver.context_sync)();
                        }
                        let _ = (driver.context_set)(ctx.base_context);
                        let _ = (driver.context_sync)();
                    }
                    cleanup_exclusive(&mut loaded_exclusive);
                }
                Err(err)
            }
        }
    } else {
        // Fallback path for tuning graphs using partitioned contexts, `BatchMemOp`, cooperative/
        // cluster launches, or graphs-only attributes: instantiate a temporary `CUgraphExec` from
        // the already-decoded nodes/edges, launch/drain it, and destroy immediately.
        let (executable, mut loaded_exclusive) = unsafe {
            build_cold_wake_tuning_executable(ctx, cold_graph, &decoded_nodes, &decoded_edges)
                .map_err(drained_err)?
        };
        let launch = unsafe {
            sleep::launch_and_drain_tuning_graph(
                driver,
                ctx.execution_context,
                ctx.rank,
                &cold_graph.name,
                executable,
                cold_graph.status_address,
                ctx.deadline,
                ctx.phase_label,
                ctx.drain_timeout,
                || Ok(()),
            )
        };
        match launch {
            Ok(()) => unsafe {
                if ctx.execution_context != ctx.base_context {
                    driver
                        .check(
                            "cuCtxSetCurrent(tuning_sync)",
                            (driver.context_set)(ctx.execution_context),
                        )
                        .map_err(drained_err)?;
                    driver
                        .check("cuCtxSynchronize(tuning_sync)", (driver.context_sync)())
                        .map_err(drained_err)?;
                }
                driver
                    .check(
                        "cuCtxSetCurrent(tuning_cleanup)",
                        (driver.context_set)(ctx.base_context),
                    )
                    .map_err(drained_err)?;
                driver
                    .check("cuCtxSynchronize(tuning_cleanup)", (driver.context_sync)())
                    .map_err(drained_err)?;
                let mut first_err = driver
                    .check(
                        "cuGraphExecDestroy(tuning)",
                        (driver.executable_destroy)(executable),
                    )
                    .err();
                for (_, handle) in loaded_exclusive.drain(..).rev() {
                    if let Err(err) = driver.check(
                        "cuModuleUnload(cold_wake_tuning)",
                        (driver.module_unload)(handle),
                    ) && first_err.is_none()
                    {
                        first_err = Some(err);
                    }
                }
                if let Some(err) = first_err {
                    return Err(drained_err(err));
                }
                Ok(())
            },
            Err(err) => {
                if err.drained {
                    unsafe {
                        if ctx.execution_context != ctx.base_context {
                            let _ = (driver.context_set)(ctx.execution_context);
                            let _ = (driver.context_sync)();
                        }
                        let _ = (driver.context_set)(ctx.base_context);
                        let _ = (driver.context_sync)();
                        let _ = (driver.executable_destroy)(executable);
                        for (_, handle) in loaded_exclusive.drain(..).rev() {
                            let _ = (driver.module_unload)(handle);
                        }
                    }
                }
                Err(err)
            }
        }
    }
}

/// Reconstruct, instantiate, and upload one torn-down early tuning graph on demand from
/// already-decoded nodes and edges, optionally loading its tuning-exclusive stateless cubins into
/// `ctx.base_context` and returning `(executable, loaded_exclusive_modules)`. On any error,
/// destroys all temporary graph/stream handles and unloads every exclusive module loaded by this
/// call before returning.
unsafe fn build_cold_wake_tuning_executable(
    ctx: &TuningReplayContext<'_>,
    cold_graph: &sleep::ColdWakeTuningGraph,
    decoded_nodes: &[Node],
    decoded_edges: &[format::Edge],
) -> Result<(Handle, Vec<(String, Handle)>)> {
    let driver = ctx.driver;
    let mut loaded_exclusive: Vec<(String, Handle)> = Vec::new();
    let mut upload_stream: Handle = null_mut();
    let mut template: Handle = null_mut();
    let mut executable: Handle = null_mut();
    let built = (|| -> Result<()> {
        unsafe {
            driver.check(
                "cuCtxSetCurrent(cold_wake_mod)",
                (driver.context_set)(ctx.base_context),
            )?;
            let mut module_handles: HashMap<&str, Handle> = ctx
                .surviving_modules
                .iter()
                .map(|(name, &handle)| (name.as_str(), handle))
                .collect();
            let mut exclusive_names: HashSet<&str> = HashSet::new();
            if ctx.load_exclusive_modules {
                for (name, cubin) in &cold_graph.exclusive_modules {
                    let mut handle = null_mut();
                    driver.check(
                        "cuModuleLoadData(cold_wake_tuning)",
                        (driver.module_load)(&mut handle, cubin.as_ptr().cast()),
                    )?;
                    loaded_exclusive.push((name.clone(), handle));
                    module_handles.insert(name.as_str(), handle);
                    exclusive_names.insert(name.as_str());
                }
            }
            let mut functions = HashMap::with_capacity(cold_graph.functions.len());
            let mut function_symbols = HashMap::with_capacity(cold_graph.functions.len());
            let mut dynamic_shared = HashMap::with_capacity(cold_graph.functions.len());
            for func in &cold_graph.functions {
                let &module_handle = module_handles.get(func.module.as_str()).ok_or_else(|| {
                    invalid(format!(
                        "cold-wake tuning graph {:?} references missing module {:?}",
                        cold_graph.name, func.module
                    ))
                })?;
                let symbol = CString::new(func.symbol.as_str())
                    .map_err(|_| invalid("cold-wake kernel symbol contains NUL byte"))?;
                let mut fn_handle = null_mut();
                driver.check(
                    "cuModuleGetFunction(cold_wake_tuning)",
                    (driver.function)(&mut fn_handle, module_handle, symbol.as_ptr()),
                )?;
                if exclusive_names.contains(func.module.as_str()) {
                    driver.check("cuFuncLoad(cold_wake_tuning)", (driver.function_load)(fn_handle))?;
                    for [attribute, value] in &func.attributes {
                        driver.check(
                            "cuFuncSetAttribute(cold_wake_tuning)",
                            (driver.function_attribute)(fn_handle, *attribute, *value),
                        )?;
                    }
                }
                let mut bytes = 0;
                driver.check(
                    "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                    (driver.function_get_attribute)(&mut bytes, 8, fn_handle),
                )?;
                dynamic_shared.insert(fn_handle as usize, bytes as u32);
                functions.insert(func.id, fn_handle);
                function_symbols.insert(func.id, func.symbol.as_str());
            }

            driver.check(
                "cuCtxSetCurrent(cold_wake_graph)",
                (driver.context_set)(ctx.execution_context),
            )?;
            let (avail_sms, partition_sms, scope, effective_hint) =
                if let Some(partition) = ctx.partition_cluster {
                    driver.check(
                        "cuStreamCreate(cold_wake_upload)",
                        (driver.stream_create)(&mut upload_stream, CU_STREAM_NON_BLOCKING),
                    )?;
                    (
                        partition.avail_sms,
                        Some(partition.avail_sms),
                        "partition",
                        partition.codec_hint,
                    )
                } else {
                    (ctx.device_sms, None, "device", "")
                };
            driver.check(
                "cuGraphCreate(cold_wake_tuning)",
                (driver.graph_create)(&mut template, 0),
            )?;
            let node_build_ctx = GraphNodeBuildContext {
                driver,
                rank: ctx.rank,
                graph_index: 0,
                graph_name: &cold_graph.graph_header.name,
                graph_context: ctx.execution_context,
                upload_stream,
                avail_sms,
                partition_sms,
                partition_cluster: ctx.partition_cluster,
                scope,
                effective_hint,
                functions: &functions,
                function_symbols: &function_symbols,
                events: None,
                host_vmm: ctx.host_vmm,
            };
            let resolve_allocation = |name: &str| -> Result<ResolvedAllocation> {
                ctx.reference_allocations.get(name).copied().ok_or_else(|| {
                    invalid(format!(
                        "cold-wake tuning graph {:?} references unknown allocation {:?}",
                        cold_graph.name, name
                    ))
                })
            };
            let mut nodes = Vec::with_capacity(decoded_nodes.len());
            let mut confirmed_max_cluster = 0u32;
            let mut required_cluster_cache: HashMap<usize, Option<([u32; 3], u32)>> = HashMap::new();
            for node in decoded_nodes {
                let result = add_graph_node(
                    &node_build_ctx,
                    template,
                    nodes.len(),
                    node,
                    &mut dynamic_shared,
                    &mut confirmed_max_cluster,
                    &mut required_cluster_cache,
                    &resolve_allocation,
                )?;
                nodes.push(result);
            }
            if let Some(partition) = ctx.partition_cluster {
                validate_graph_confirmed_cluster_size(
                    &cold_graph.graph_header.name,
                    cold_graph.graph_header.max_cluster_size,
                    confirmed_max_cluster,
                    partition,
                )?;
            }
            let mut edges_iter = decoded_edges.iter().copied();
            let _ = add_graph_edges_from(
                driver,
                template,
                decoded_nodes.len(),
                decoded_edges.len(),
                &nodes,
                || {
                    edges_iter
                        .next()
                        .ok_or_else(|| invalid("cold-wake edge count mismatch"))
                },
            )?;
            let instantiate_status = (driver.graph_instantiate)(
                &mut executable,
                template,
                cold_graph.graph_header.flags,
            );
            check_partition_cluster_status(
                driver,
                "cuGraphInstantiateWithFlags(cold_wake_tuning)",
                &cold_graph.graph_header.name,
                instantiate_status,
                ctx.partition_cluster,
            )?;
            driver.check(
                "cuGraphUpload(cold_wake_tuning)",
                (driver.graph_upload)(executable, upload_stream),
            )?;
            if upload_stream.is_null() {
                driver.check("cuCtxSynchronize(cold_wake_upload)", (driver.context_sync)())?;
            } else {
                driver.check(
                    "cuStreamSynchronize(cold_wake_upload)",
                    (driver.stream_sync)(upload_stream),
                )?;
            }
            driver.check("cuGraphDestroy(cold_wake_tuning)", (driver.graph_destroy)(template))?;
            template = null_mut();
            if !upload_stream.is_null() {
                driver.check(
                    "cuStreamDestroy(cold_wake_upload)",
                    (driver.stream_destroy)(upload_stream),
                )?;
                upload_stream = null_mut();
            }
            Ok(())
        }
    })();
    if let Err(err) = built {
        unsafe {
            if !executable.is_null() {
                let _ = (driver.context_set)(ctx.execution_context);
                let _ = (driver.executable_destroy)(executable);
            }
            if !template.is_null() {
                let _ = (driver.context_set)(ctx.execution_context);
                let _ = (driver.graph_destroy)(template);
            }
            if !upload_stream.is_null() {
                let _ = (driver.context_set)(ctx.execution_context);
                let _ = (driver.stream_destroy)(upload_stream);
            }
            if !loaded_exclusive.is_empty() {
                let _ = (driver.context_set)(ctx.base_context);
                for (_, handle) in loaded_exclusive.drain(..).rev() {
                    let _ = (driver.module_unload)(handle);
                }
            }
        }
        return Err(err);
    }
    Ok((executable, loaded_exclusive))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClusterQueryResult {
    /// Driver query was not issued because this validation path did not require it.
    NotQueried,
    /// Driver entrypoint is not exported by the installed CUDA driver.
    MissingSymbol,
    /// Driver query returned non-zero status `(primary_status, optional_null_stream_retry_status)`.
    DriverError(i32, Option<i32>),
    /// Driver query succeeded with the reported integer capacity.
    Ok(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClusterSupportProbe {
    max_potential_cluster: ClusterQueryResult,
    max_active_clusters: ClusterQueryResult,
}

/// Decode raw 3D cluster dimension attribute bytes on count-based compute partitions without
/// normalizing partial zero axes to `1`: all-zero means unspecified (`Ok(None)`), while any
/// partial zero fails closed so count-split validation matches what CUDA receives.
fn strict_cluster_dims_from_bytes(kind: &str, bytes: &[u8]) -> Result<Option<([u32; 3], u32)>> {
    if bytes.len() < 12 {
        return Err(invalid(format!("{kind} attribute is truncated")));
    }
    let dims = [
        u32::from_ne_bytes(bytes[0..4].try_into().unwrap()),
        u32::from_ne_bytes(bytes[4..8].try_into().unwrap()),
        u32::from_ne_bytes(bytes[8..12].try_into().unwrap()),
    ];
    if dims == [0, 0, 0] {
        return Ok(None);
    }
    if dims.contains(&0) {
        return Err(invalid(format!("{kind}s {dims:?} must all be positive")));
    }
    let size = dims[0]
        .checked_mul(dims[1])
        .and_then(|xy| xy.checked_mul(dims[2]))
        .ok_or_else(|| invalid(format!("{kind} overflows u32")))?;
    Ok(Some((dims, size)))
}

fn cluster_dims_from_bytes(bytes: &[u8]) -> Result<Option<([u32; 3], u32)>> {
    strict_cluster_dims_from_bytes("kernel cluster dimension", bytes)
}

fn preferred_cluster_dims_from_bytes(bytes: &[u8]) -> Result<Option<([u32; 3], u32)>> {
    strict_cluster_dims_from_bytes("kernel preferred cluster dimension", bytes)
}

fn cluster_size_from_attribute(attribute: &format::Attribute) -> Result<u32> {
    if attribute.value.relocations.iter().any(|r| r.offset < 12) {
        return Err(invalid(
            "kernel cluster dimension attribute cannot contain relocations",
        ));
    }
    kernel_cluster_size_from_bytes(&attribute.value.data)
}

fn kernel_attribute_words_from_bytes(bytes: &[u8]) -> Result<[u64; 8]> {
    let raw: [u8; 64] = bytes
        .try_into()
        .map_err(|_| invalid("kernel-node attribute payload must be 64 bytes"))?;
    Ok(std::array::from_fn(|i| {
        u64::from_ne_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap())
    }))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RecordedAttributeMeta {
    byte_count: usize,
    all_zero: bool,
    relocation_count: usize,
}

impl RecordedAttributeMeta {
    fn from_recorded(attribute: &format::Attribute) -> Self {
        Self {
            byte_count: attribute.value.data.len(),
            all_zero: attribute.value.data.iter().all(|&byte| byte == 0),
            relocation_count: attribute.value.relocations.len(),
        }
    }
}

struct BoundKernelAttribute {
    id: i32,
    value: [u64; 8],
    cluster: Option<([u32; 3], u32)>,
    meta: RecordedAttributeMeta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KernelAttributeDiagnostic<'a> {
    rank: usize,
    graph_index: usize,
    graph_name: &'a str,
    node_index: usize,
    attribute_id: i32,
    meta: RecordedAttributeMeta,
    driver_api_version: Option<i32>,
}

fn format_kernel_node_attribute_operation(diag: KernelAttributeDiagnostic<'_>) -> String {
    let driver_api_version = diag
        .driver_api_version
        .map_or_else(|| "unavailable".to_owned(), |version| version.to_string());
    format!(
        "cuGraphKernelNodeSetAttribute (rank={}, graph_index={}, graph={}, node_index={}, attr_id={}, bytes={}, all_zero={}, relocations={}, driver_api_version={driver_api_version})",
        diag.rank,
        diag.graph_index,
        diag.graph_name,
        diag.node_index,
        diag.attribute_id,
        diag.meta.byte_count,
        diag.meta.all_zero,
        diag.meta.relocation_count,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KernelNodeDiagnosticContext<'a> {
    rank: usize,
    graph_index: usize,
    graph_name: &'a str,
    node_index: usize,
}

fn check_kernel_node_attribute_status_with(
    node: KernelNodeDiagnosticContext<'_>,
    attribute_id: i32,
    status: i32,
    partition: Option<PartitionClusterContext>,
    meta: impl FnOnce() -> RecordedAttributeMeta,
    driver_api_version: impl FnOnce() -> Option<i32>,
    fallback_check: impl FnOnce(&str, i32) -> Result<()>,
) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let operation = format_kernel_node_attribute_operation(KernelAttributeDiagnostic {
        rank: node.rank,
        graph_index: node.graph_index,
        graph_name: node.graph_name,
        node_index: node.node_index,
        attribute_id,
        meta: meta(),
        driver_api_version: driver_api_version(),
    });
    check_partition_cluster_status_with(
        &operation,
        node.graph_name,
        status,
        partition,
        fallback_check,
    )
}

const CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE: i32 = 5;
const CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION: i32 = 11;
const CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 14;

// A fresh node already has no preferred cluster dimensions. Some drivers record
// that default as 64 zero bytes, while others reject setting attribute 11.
// A relocation can replace zero bytes when the loader binds the attribute.
fn kernel_attributes_for_replay(
    attributes: &[format::Attribute],
) -> impl Iterator<Item = &format::Attribute> {
    attributes.iter().filter(|a| {
        a.id != CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
            || !a.value.relocations.is_empty()
            || a.value.data != [0; 64]
    })
}

/// Subset of accepted kernel-node launch attributes (`format.rs`) that can influence occupancy
/// queries (`cuOccupancyMaxPotentialClusterSize` and `cuOccupancyMaxActiveClusters`).
fn is_occupancy_relevant_launch_attribute(id: i32) -> bool {
    matches!(
        id,
        CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            | CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            | CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
    )
}
const CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH: i32 = 11;
const CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT: i32 = 12;
const CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH: i32 = 13;

#[derive(Clone, Copy)]
struct KernelNodeAttributeContext<'a> {
    graph_name: &'a str,
    partition_sms: Option<u32>,
    partition: PartitionClusterContext,
    compile_time_cluster: Option<([u32; 3], u32)>,
}

#[derive(Clone, Copy)]
struct OrderedKernelAttributeContext<'a> {
    graph_name: &'a str,
    partition_cluster: Option<PartitionClusterContext>,
    avail_sms: u32,
    scope: &'a str,
    effective_hint: &'a str,
}

fn resolve_required_cluster_dims_with(
    mut get_attr: impl FnMut(i32) -> Result<i32>,
) -> Result<Option<([u32; 3], u32)>> {
    let raw = [
        get_attr(CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH)?,
        get_attr(CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT)?,
        get_attr(CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH)?,
    ];
    if raw.iter().any(|&v| v < 0) {
        return Err(invalid(format!(
            "cuFuncGetAttribute returned negative required cluster dimensions {raw:?}"
        )));
    }
    if raw == [0, 0, 0] {
        return Ok(None);
    }
    if raw.contains(&0) {
        return Err(invalid(format!(
            "cuFuncGetAttribute returned partially zero required cluster dimensions {raw:?}"
        )));
    }
    let dims = [raw[0] as u32, raw[1] as u32, raw[2] as u32];
    let size = dims[0]
        .checked_mul(dims[1])
        .and_then(|xy| xy.checked_mul(dims[2]))
        .ok_or_else(|| invalid("function required cluster dimension overflows u32"))?;
    Ok(Some((dims, size)))
}

unsafe fn query_function_required_cluster_dims(
    driver: &Driver,
    function_handle: Handle,
) -> Result<Option<([u32; 3], u32)>> {
    resolve_required_cluster_dims_with(|attr| {
        let mut value = 0i32;
        let status = unsafe { (driver.function_get_attribute)(&mut value, attr, function_handle) };
        driver.check("cuFuncGetAttribute(REQUIRED_CLUSTER_DIM)", status)?;
        Ok(value)
    })
}

fn resolve_cached_required_cluster_dims(
    cache: &mut HashMap<usize, Option<([u32; 3], u32)>>,
    function_key: usize,
    bound_attributes: &[BoundKernelAttribute],
    query_fn: impl FnOnce() -> Result<Option<([u32; 3], u32)>>,
) -> Result<Option<([u32; 3], u32)>> {
    let has_explicit_cluster = bound_attributes
        .iter()
        .any(|attr| attr.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION && attr.cluster.is_some());
    if has_explicit_cluster {
        return Ok(None);
    }
    if let Some(&cached) = cache.get(&function_key) {
        return Ok(cached);
    }
    let dims = query_fn()?;
    cache.insert(function_key, dims);
    Ok(dims)
}

/// Validate CUDA's `CUlaunchAttributeValue::preferredClusterDim` contract: X and Y must be
/// positive integer multiples of regular cluster X and Y, and Z must equal regular cluster Z.
fn validate_preferred_cluster_multiple(
    graph_name: Option<&str>,
    regular_dims: [u32; 3],
    preferred_dims: [u32; 3],
    codec_hint: &str,
) -> Result<()> {
    let valid_xy = (0..2).all(|axis| {
        preferred_dims[axis] > 0
            && regular_dims[axis] > 0
            && preferred_dims[axis].is_multiple_of(regular_dims[axis])
    });
    let valid_z = preferred_dims[2] > 0 && preferred_dims[2] == regular_dims[2];
    if !valid_xy || !valid_z {
        let prefix = graph_name
            .map(|name| format!("graph {name} "))
            .unwrap_or_default();
        return Err(invalid(format!(
            "{prefix}preferred cluster dimensions {preferred_dims:?} must match regular cluster Z and have X/Y as positive integer multiples of regular cluster dimensions {regular_dims:?}{codec_hint}",
        )));
    }
    Ok(())
}

fn grid_cluster_count(grid: [u32; 3], cluster_dims: [u32; 3]) -> Result<u32> {
    let mut clusters = 1u64;
    for axis in 0..3 {
        let dim = cluster_dims[axis].max(1);
        let q = u64::from(grid[axis] / dim);
        clusters = clusters
            .checked_mul(q)
            .ok_or_else(|| invalid("cooperative kernel cluster count overflows u64"))?;
    }
    let total = u32::try_from(clusters)
        .map_err(|_| invalid("cooperative kernel cluster count exceeds u32 range"))?;
    Ok(total.max(1))
}

fn validate_grid_cluster_divisibility(
    graph_name: &str,
    grid: [u32; 3],
    cluster_dims: [u32; 3],
    codec_hint: &str,
) -> Result<()> {
    for axis in 0..3 {
        let dim = cluster_dims[axis];
        if dim > 1 && !grid[axis].is_multiple_of(dim) {
            return Err(invalid(format!(
                "graph {graph_name} kernel grid {grid:?} is not divisible by cluster dimensions {cluster_dims:?}{codec_hint}"
            )));
        }
    }
    Ok(())
}

fn validate_recorded_cluster_grid_divisibility(
    graph_name: &str,
    grid: [u32; 3],
    regular_dims: [u32; 3],
    preferred_dims: impl IntoIterator<Item = [u32; 3]>,
    codec_hint: &str,
) -> Result<()> {
    validate_grid_cluster_divisibility(graph_name, grid, regular_dims, codec_hint)?;
    for pref_dims in preferred_dims {
        validate_preferred_cluster_multiple(Some(graph_name), regular_dims, pref_dims, codec_hint)?;
        validate_grid_cluster_divisibility(graph_name, grid, pref_dims, codec_hint)?;
    }
    Ok(())
}

fn validate_graph_confirmed_cluster_size(
    graph_name: &str,
    declared_max_cluster: u32,
    confirmed_max_cluster: u32,
    partition: PartitionClusterContext,
) -> Result<()> {
    if partition.structured_split {
        return Ok(());
    }
    if let Some(alignment) = partition.compute_coscheduled
        && declared_max_cluster > alignment
        && confirmed_max_cluster < declared_max_cluster
    {
        return Err(invalid(format!(
            "graph {graph_name} declares max_cluster_size {declared_max_cluster} exceeding compute partition co-scheduled alignment {alignment}, but per-node occupancy checks only confirmed cluster size {confirmed_max_cluster}{}",
            partition.codec_hint
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClusterAttrSpec {
    id: i32,
    value: [u64; 8],
}

#[allow(clippy::too_many_arguments)]
fn apply_ordered_kernel_node_attributes<'a>(
    ctx: OrderedKernelAttributeContext<'_>,
    replay_attributes: impl IntoIterator<Item = &'a format::Attribute>,
    params: &mut KernelParams,
    mut bind: impl FnMut(&Blob) -> Result<Vec<u8>>,
    mut set_attribute: impl FnMut(i32, &[u64; 8]) -> i32,
    mut resolve_cooperative: impl FnMut(
        &mut KernelParams,
        bool,
        Option<[u32; 3]>,
        Option<[u32; 3]>,
    ) -> Result<bool>,
    mut apply_params: impl FnMut(&KernelParams) -> Result<()>,
    mut check_status: impl FnMut(&format::Attribute, i32) -> Result<()>,
) -> Result<()> {
    let mut prepared = Vec::new();
    let mut regular_cluster_dims: Option<[u32; 3]> = None;
    let mut preferred_cluster_dims_all = Vec::new();
    for attribute in replay_attributes {
        let bytes = bind(&attribute.value)?;
        let value = kernel_attribute_words_from_bytes(&bytes)?;
        let cluster_size = if attribute.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION {
            match cluster_dims_from_bytes(&bytes)? {
                Some((dims, size)) => {
                    regular_cluster_dims = Some(dims);
                    Some(size)
                }
                None => None,
            }
        } else {
            if attribute.id == CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
                && let Some((dims, _)) = preferred_cluster_dims_from_bytes(&bytes)?
            {
                preferred_cluster_dims_all.push(dims);
            }
            None
        };
        prepared.push((attribute, value, cluster_size));
    }
    // Validate recorded grid divisibility for explicit regular and effective preferred cluster
    // dimensions BEFORE cooperative clamping so clamping can never turn a malformed recorded grid
    // (for example [42, 1, 1] with cluster [4, 1, 1] clamped at capacity 40) into an accepted grid.
    if let Some(reg_dims) = regular_cluster_dims {
        validate_recorded_cluster_grid_divisibility(
            ctx.graph_name,
            params.grid,
            reg_dims,
            preferred_cluster_dims_all.iter().copied(),
            ctx.effective_hint,
        )?;
    }
    let preferred_cluster_dims = preferred_cluster_dims_all.last().copied();
    for (attribute, value, cluster_size) in prepared {
        if let Some(cluster_size) = cluster_size {
            if let Some(partition) = ctx.partition_cluster {
                debug_assert!(
                    partition.compute_coscheduled.is_none() || partition.structured_split,
                    "count-based compute partitions must use apply_count_split_kernel_node_attributes"
                );
                validate_static_cluster_bounds(
                    ctx.graph_name,
                    "kernel cluster size",
                    " exceeds",
                    cluster_size,
                    partition,
                )?;
            } else if cluster_size > ctx.avail_sms {
                return Err(invalid(format!(
                    "graph {} kernel cluster size {cluster_size} exceeds {} SM count {}{}",
                    ctx.graph_name, ctx.scope, ctx.avail_sms, ctx.effective_hint
                )));
            }
        }
        let mut status = set_attribute(attribute.id, &value);
        if attribute.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            && value[0] as u32 != 0
            && (status == 720 || status == 0)
        {
            if resolve_cooperative(
                params,
                status == 720,
                regular_cluster_dims,
                preferred_cluster_dims,
            )? {
                apply_params(params)?;
                status = set_attribute(attribute.id, &value);
            }
        }
        check_status(attribute, status)?;
    }
    Ok(())
}

fn apply_count_split_kernel_node_attributes(
    ctx: KernelNodeAttributeContext<'_>,
    attributes: &[BoundKernelAttribute],
    params: &mut KernelParams,
    mut set_attribute: impl FnMut(i32, &[u64; 8]) -> i32,
    mut clamp_and_update_params: impl FnMut(
        &mut KernelParams,
        bool,
        Option<[u32; 3]>,
        Option<[u32; 3]>,
        Option<u64>,
    ) -> Result<bool>,
    mut check_status: impl FnMut(&BoundKernelAttribute, i32) -> Result<()>,
    mut probe_cluster: impl FnMut(
        [u32; 3],
        Option<ClusterAttrSpec>,
        &[ClusterAttrSpec],
        bool,
    ) -> ClusterSupportProbe,
) -> Result<u32> {
    let explicit_regular_attr = attributes
        .iter()
        .rev()
        .find(|attr| attr.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION && attr.cluster.is_some());
    let regular_cluster = explicit_regular_attr
        .and_then(|attr| attr.cluster)
        .or(ctx.compile_time_cluster);
    let regular_cluster_dims = regular_cluster.map(|(dims, _)| dims);
    let regular_cluster_attr = explicit_regular_attr.map(|attr| ClusterAttrSpec {
        id: attr.id,
        value: attr.value,
    });
    // Validate recorded grid divisibility for both regular and effective preferred cluster
    // dimensions BEFORE cooperative clamping so clamping can never turn a malformed recorded grid
    // (for example [42, 1, 1] with cluster [4, 1, 1] clamped at capacity 40) into an accepted grid.
    // Preferred cluster dimension (attribute 11) only takes effect in CUDA when a regular cluster
    // dimension is present, and must satisfy CUDA's `preferredClusterDim` contract (X/Y positive
    // integer multiples of regular X/Y, Z equal to regular Z, and divides the grid).
    let effective_preferred_dims = if let Some(reg_dims) = regular_cluster_dims {
        validate_recorded_cluster_grid_divisibility(
            ctx.graph_name,
            params.grid,
            reg_dims,
            attributes.iter().filter_map(|a| {
                (a.id == CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION)
                    .then(|| a.cluster.map(|(dims, _)| dims))
                    .flatten()
            }),
            ctx.partition.codec_hint,
        )?;
        attributes.iter().rev().find_map(|attr| {
            (attr.id == CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION)
                .then(|| attr.cluster.map(|(dims, _)| dims))
                .flatten()
        })
    } else {
        None
    };
    let is_cooperative = attributes
        .iter()
        .any(|attr| attr.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE && attr.value[0] as u32 != 0);
    let extra_probe_attrs: Vec<ClusterAttrSpec> = attributes
        .iter()
        .filter(|attr| is_occupancy_relevant_launch_attribute(attr.id))
        .map(|attr| ClusterAttrSpec {
            id: attr.id,
            value: attr.value,
        })
        .collect();
    let mut pre_clamp_active_probe: Option<(
        [u32; 3],
        Option<ClusterAttrSpec>,
        ClusterQueryResult,
    )> = None;

    // 1. Apply non-cluster attributes (including cooperative launch grid clamping) first so
    // final-grid divisibility checks, occupancy probes, and cluster attributes all observe the
    // final grid. For cooperative clustered kernels on count-based partitions, cap cooperative
    // clamping by driver-reported active cluster capacity (`max_active_clusters * cluster_size`)
    // so GPC fragmentation, scheduling policy, or shared-memory carveout limits clamp cleanly
    // instead of over-committing and failing Step 2/3 residency validation.
    for attr in attributes.iter().filter(|a| {
        a.id != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            && a.id != CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
    }) {
        let mut status = set_attribute(attr.id, &attr.value);
        if attr.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            && attr.value[0] as u32 != 0
            && (status == 720 || (status == 0 && ctx.partition_sms.is_some()))
        {
            let active_cluster_cta_cap = if let Some((reg_dims, reg_size)) = regular_cluster {
                validate_static_cluster_bounds(
                    ctx.graph_name,
                    "kernel cluster size",
                    " exceeds",
                    reg_size,
                    ctx.partition,
                )?;
                let probe =
                    probe_cluster(params.grid, regular_cluster_attr, &extra_probe_attrs, false);
                let required_active = grid_cluster_count(params.grid, reg_dims)?;
                let alignment = ctx.partition.compute_coscheduled.unwrap_or(0);
                let query_ctx = ClusterQueryContext {
                    graph_name: ctx.graph_name,
                    cluster_size: reg_size,
                    alignment,
                    required_active,
                    exceeds_alignment: ctx
                        .partition
                        .compute_coscheduled
                        .is_some_and(|align| reg_size > align),
                    codec_hint: ctx.partition.codec_hint,
                };
                let mut active_clusters = 0u32;
                check_cluster_query_result(
                    probe.max_active_clusters,
                    "cuOccupancyMaxActiveClusters",
                    query_ctx,
                    |active| {
                        if let Ok(cap) = u32::try_from(active)
                            && cap > 0
                        {
                            active_clusters = cap;
                            true
                        } else {
                            false
                        }
                    },
                    |active| {
                        format!(
                            "graph {} cooperative kernel requires {required_active} co-resident cluster(s) of size {reg_size}, exceeding compute partition active cluster capacity {active} (partition has {} SMs, co-scheduled alignment {alignment}){}",
                            ctx.graph_name, ctx.partition.avail_sms, ctx.partition.codec_hint
                        )
                    },
                )?;
                pre_clamp_active_probe =
                    Some((params.grid, regular_cluster_attr, probe.max_active_clusters));
                Some(u64::from(active_clusters) * u64::from(reg_size))
            } else {
                None
            };
            if clamp_and_update_params(
                params,
                status == 720,
                regular_cluster_dims,
                effective_preferred_dims,
                active_cluster_cta_cap,
            )? {
                status = set_attribute(attr.id, &attr.value);
            }
        }
        check_status(attr, status)?;
    }

    let mut confirmed_max_cluster = 0u32;
    let mut validate_cluster = |cluster_dims: [u32; 3],
                                cluster_size: u32,
                                cluster_attr: Option<ClusterAttrSpec>,
                                final_grid: [u32; 3],
                                confirmed_max_cluster: &mut u32|
     -> Result<()> {
        validate_grid_cluster_divisibility(
            ctx.graph_name,
            final_grid,
            cluster_dims,
            ctx.partition.codec_hint,
        )?;
        let required_active = if is_cooperative {
            grid_cluster_count(final_grid, cluster_dims)?
        } else {
            1
        };
        let cached_probe = pre_clamp_active_probe.as_ref().and_then(
            |&(cached_grid, cached_attr, cached_active)| {
                (cached_grid == final_grid && cached_attr == cluster_attr).then_some(
                    ClusterSupportProbe {
                        max_potential_cluster: ClusterQueryResult::NotQueried,
                        max_active_clusters: cached_active,
                    },
                )
            },
        );
        validate_node_cluster_size_with_residency(
            ctx.graph_name,
            cluster_size,
            required_active,
            is_cooperative,
            ctx.partition,
            |query_potential| {
                if !query_potential && let Some(probe) = cached_probe {
                    return probe;
                }
                probe_cluster(
                    final_grid,
                    cluster_attr,
                    &extra_probe_attrs,
                    query_potential,
                )
            },
        )?;
        *confirmed_max_cluster = (*confirmed_max_cluster).max(cluster_size);
        Ok(())
    };

    // 2. Validate compile-time required cluster dimensions when no explicit attribute 4 is set.
    if explicit_regular_attr.is_none()
        && let Some((cluster_dims, cluster_size)) = ctx.compile_time_cluster
    {
        validate_cluster(
            cluster_dims,
            cluster_size,
            None,
            params.grid,
            &mut confirmed_max_cluster,
        )?;
    }

    // 3. Validate and install explicit CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION (4) before
    // CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION (11), since attribute 11 depends on
    // regular cluster dimensions being specified.
    for attr in attributes
        .iter()
        .filter(|a| a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)
    {
        if let Some((cluster_dims, cluster_size)) = attr.cluster {
            validate_cluster(
                cluster_dims,
                cluster_size,
                Some(ClusterAttrSpec {
                    id: attr.id,
                    value: attr.value,
                }),
                params.grid,
                &mut confirmed_max_cluster,
            )?;
        }
        let status = set_attribute(attr.id, &attr.value);
        check_status(attr, status)?;
    }

    // 4. Validate divisibility against the final grid and install explicit
    // CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION (11) after regular cluster dimensions so
    // CUDA validates `__launch_bounds__` (`maxBlocksPerCluster`). Per CUDA 13.0 `cuda.h`,
    // attribute 11 is a best-effort substitute preference (the device falls back to regular
    // clusters whenever physical resources cannot accommodate the preferred width) and takes
    // effect only when a regular cluster dimension is present.
    for attr in attributes
        .iter()
        .filter(|a| a.id == CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION)
    {
        if regular_cluster_dims.is_some()
            && let Some((pref_dims, _)) = attr.cluster
        {
            validate_grid_cluster_divisibility(
                ctx.graph_name,
                params.grid,
                pref_dims,
                ctx.partition.codec_hint,
            )?;
        }
        let status = set_attribute(attr.id, &attr.value);
        check_status(attr, status)?;
    }

    Ok(confirmed_max_cluster)
}

/// Resolve `(min_compute_sms, max_cluster_size)` across all non-worker graphs.
///
/// Any non-worker graph whose manifest leaves `max_cluster_size == 0` (which includes all legacy
/// cores exported before graph SM-budget metadata was recorded) has its node records scanned for
/// `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` so Green Context SM partitioning knows the maximum
/// explicitly recorded regular cluster size upfront.
fn resolve_compute_graph_bounds<F: payload::Files>(
    files: &F,
    core: &Core,
    worker_graph: Option<&str>,
) -> Result<(u32, u32)> {
    let mut min_compute_sms = 0u32;
    let mut max_cluster_size = 0u32;
    for graph in &core.graphs {
        if Some(graph.name.as_str()) == worker_graph {
            continue;
        }
        min_compute_sms = min_compute_sms.max(graph.min_compute_sms);
        if graph.max_cluster_size > 0 {
            max_cluster_size = max_cluster_size.max(graph.max_cluster_size);
        } else if graph.node_count > 0 {
            let mut records = files.records(core, &graph.resource)?;
            for _ in 0..graph.node_count {
                let node = protobuf::node(records.read()?)?;
                if let Node::Kernel { attributes, .. } = &node {
                    for attribute in attributes {
                        if attribute.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION {
                            let cluster_size = cluster_size_from_attribute(attribute)?;
                            max_cluster_size = max_cluster_size.max(cluster_size);
                        }
                    }
                }
            }
        }
    }
    Ok((min_compute_sms, max_cluster_size))
}

fn validate_static_cluster_bounds(
    graph_name: &str,
    subject: &str,
    verb: &str,
    cluster_size: u32,
    partition: PartitionClusterContext,
) -> Result<()> {
    if cluster_size == 0 {
        return Ok(());
    }
    let codec_hint = partition.codec_hint;
    if cluster_size > partition.avail_sms {
        return Err(invalid(format!(
            "graph {graph_name} {subject} {cluster_size}{verb} partition SM count {}{codec_hint}",
            partition.avail_sms
        )));
    }
    if partition.structured_split
        && let Some(alignment) = partition.compute_coscheduled
        && cluster_size > alignment
    {
        return Err(invalid(format!(
            "graph {graph_name} {subject} {cluster_size}{verb} compute partition co-scheduled alignment {alignment}{codec_hint}"
        )));
    }
    Ok(())
}

fn validate_graph_partition_bounds(
    graph_name: &str,
    min_compute_sms: u32,
    max_cluster_size: u32,
    partition: PartitionClusterContext,
) -> Result<()> {
    let codec_hint = partition.codec_hint;
    if min_compute_sms > partition.avail_sms {
        return Err(invalid(format!(
            "graph {graph_name} requires at least {min_compute_sms} compute SMs, but partition has {} SMs{codec_hint}",
            partition.avail_sms
        )));
    }
    validate_static_cluster_bounds(
        graph_name,
        "declares cluster size",
        ", exceeding",
        max_cluster_size,
        partition,
    )
}

fn format_query_error(primary: i32, retry: Option<i32>) -> String {
    match retry {
        Some(second) => format!("status {primary} (null-stream retry status {second})"),
        None => format!("status {primary}"),
    }
}

#[cfg(test)]
fn validate_node_cluster_size(
    graph_name: &str,
    cluster_size: u32,
    partition: PartitionClusterContext,
    probe_cluster_support: impl FnOnce() -> ClusterSupportProbe,
) -> Result<()> {
    validate_node_cluster_size_with_residency(graph_name, cluster_size, 1, false, partition, |_| {
        probe_cluster_support()
    })
}

fn validate_node_cluster_size_with_residency(
    graph_name: &str,
    cluster_size: u32,
    required_active_clusters: u32,
    is_cooperative: bool,
    partition: PartitionClusterContext,
    probe_cluster_support: impl FnOnce(bool) -> ClusterSupportProbe,
) -> Result<()> {
    if cluster_size == 0 {
        return Ok(());
    }
    validate_static_cluster_bounds(
        graph_name,
        "kernel cluster size",
        " exceeds",
        cluster_size,
        partition,
    )?;
    let required_active = required_active_clusters.max(1);
    let codec_hint = partition.codec_hint;
    if let Some(alignment) = partition.compute_coscheduled {
        let exceeds_alignment = cluster_size > alignment;
        let needs_cooperative_residency = !partition.structured_split && is_cooperative;
        if exceeds_alignment || needs_cooperative_residency {
            // On CUDA 13.0 / R580 count-based splits (`cuDevSmResourceSplitByCount`),
            // `cuGreenCtxGetDevResource().sm_coscheduled_alignment` can report TPC re-split
            // granularity (such as 2 on GB10), which does not by itself establish the green
            // context's maximum launchable cluster width. Fail closed unless the CUDA driver
            // reports sufficient calculated potential cluster
            // capacity (`cuOccupancyMaxPotentialClusterSize >= cluster_size`) when exceeding
            // reported alignment and active cluster residency
            // (`cuOccupancyMaxActiveClusters >= required_active`, where cooperative launches
            // require the full grid's cluster count even when cluster_size <= alignment or
            // required_active == 1, and non-cooperative launches require >= 1).
            let probe = probe_cluster_support(exceeds_alignment);
            let query_ctx = ClusterQueryContext {
                graph_name,
                cluster_size,
                alignment,
                required_active,
                exceeds_alignment,
                codec_hint,
            };
            if exceeds_alignment {
                check_cluster_query_result(
                    probe.max_potential_cluster,
                    "cuOccupancyMaxPotentialClusterSize",
                    query_ctx,
                    |max_potential| {
                        u32::try_from(max_potential).is_ok_and(|cap| cluster_size <= cap)
                    },
                    |max_potential| {
                        format!(
                            "graph {graph_name} kernel cluster size {cluster_size} exceeds compute partition maximum potential cluster size {max_potential} (partition has {} SMs, co-scheduled alignment {alignment}){codec_hint}",
                            partition.avail_sms
                        )
                    },
                )?;
            }
            check_cluster_query_result(
                probe.max_active_clusters,
                "cuOccupancyMaxActiveClusters",
                query_ctx,
                |active| u32::try_from(active).is_ok_and(|cap| cap >= required_active),
                |active| {
                    if is_cooperative {
                        format!(
                            "graph {graph_name} cooperative kernel requires {required_active} co-resident cluster(s) of size {cluster_size}, exceeding compute partition active cluster capacity {active} (partition has {} SMs, co-scheduled alignment {alignment}){codec_hint}",
                            partition.avail_sms
                        )
                    } else {
                        format!(
                            "graph {graph_name} kernel cluster size {cluster_size} cannot be co-resident on compute partition (cuOccupancyMaxActiveClusters returned {active}; partition has {} SMs, co-scheduled alignment {alignment}){codec_hint}",
                            partition.avail_sms
                        )
                    }
                },
            )?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ClusterQueryContext<'a> {
    graph_name: &'a str,
    cluster_size: u32,
    alignment: u32,
    required_active: u32,
    exceeds_alignment: bool,
    codec_hint: &'a str,
}

fn check_cluster_query_result(
    result: ClusterQueryResult,
    symbol: &str,
    ctx: ClusterQueryContext<'_>,
    accept: impl FnOnce(i32) -> bool,
    reject_message: impl FnOnce(i32) -> String,
) -> Result<()> {
    let ClusterQueryContext {
        graph_name,
        cluster_size,
        alignment,
        required_active,
        exceeds_alignment,
        codec_hint,
    } = ctx;
    let reason = if exceeds_alignment {
        format!(
            "graph {graph_name} kernel cluster size {cluster_size} exceeds compute partition co-scheduled alignment {alignment}"
        )
    } else {
        format!(
            "graph {graph_name} cooperative kernel requires {required_active} co-resident cluster(s) of size {cluster_size}"
        )
    };
    match result {
        ClusterQueryResult::Ok(value) if accept(value) => Ok(()),
        ClusterQueryResult::Ok(value) => Err(invalid(reject_message(value))),
        ClusterQueryResult::NotQueried => Err(invalid(format!(
            "{reason} and {symbol} was not queried{codec_hint}"
        ))),
        ClusterQueryResult::MissingSymbol => Err(invalid(format!(
            "{reason} and driver lacks {symbol}{codec_hint}"
        ))),
        ClusterQueryResult::DriverError(primary, retry) => Err(invalid(format!(
            "{reason} and {symbol} failed with {}{codec_hint}",
            format_query_error(primary, retry)
        ))),
    }
}

unsafe fn query_occupancy_with_fallback(
    query_fn: Option<unsafe extern "C" fn(*mut i32, Handle, *const driver::LaunchConfig) -> i32>,
    function_handle: Handle,
    mut config: driver::LaunchConfig,
) -> ClusterQueryResult {
    let Some(query_fn) = query_fn else {
        return ClusterQueryResult::MissingSymbol;
    };
    let mut output = 0;
    // SAFETY: Caller supplies a valid loaded CUfunction and CUlaunchConfig whose stream (or
    // active `cuCtxSetCurrent` compute context on null-stream retry) belongs to the compute
    // green context.
    let status = unsafe { query_fn(&mut output, function_handle, &config) };
    if status == 0 {
        return ClusterQueryResult::Ok(output);
    }
    // Only retry with `hStream = NULL` (relying on the active compute green context) when the
    // driver specifically rejected the stream/context handle; never mask cluster rejections such
    // as `CUDA_ERROR_INVALID_CLUSTER_SIZE` (912) or other errors.
    if !config.stream.is_null()
        && matches!(
            status,
            driver::CUDA_ERROR_INVALID_CONTEXT | driver::CUDA_ERROR_INVALID_HANDLE
        )
    {
        config.stream = null_mut();
        output = 0;
        let retry_status = unsafe { query_fn(&mut output, function_handle, &config) };
        if retry_status == 0 {
            return ClusterQueryResult::Ok(output);
        }
        return ClusterQueryResult::DriverError(status, Some(retry_status));
    }
    ClusterQueryResult::DriverError(status, None)
}

#[derive(Clone, Copy)]
struct ClusterLaunchShape<'a> {
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    stream: Handle,
    cluster_attr: Option<ClusterAttrSpec>,
    extra_attrs: &'a [ClusterAttrSpec],
    query_potential: bool,
}

unsafe fn query_cluster_support_with(
    max_potential_fn: Option<
        unsafe extern "C" fn(*mut i32, Handle, *const driver::LaunchConfig) -> i32,
    >,
    max_active_fn: Option<
        unsafe extern "C" fn(*mut i32, Handle, *const driver::LaunchConfig) -> i32,
    >,
    function_handle: Handle,
    launch: ClusterLaunchShape<'_>,
) -> ClusterSupportProbe {
    let mut potential_attrs: Vec<driver::LaunchAttribute> = launch
        .extra_attrs
        .iter()
        .map(|spec| driver::LaunchAttribute {
            id: spec.id,
            pad: [0; 4],
            value: spec.value,
        })
        .collect();
    let max_potential_cluster = if launch.query_potential {
        let (pot_ptr, pot_len) = if potential_attrs.is_empty() {
            (null_mut(), 0)
        } else {
            (potential_attrs.as_mut_ptr(), potential_attrs.len() as u32)
        };
        let potential_config = driver::LaunchConfig {
            grid: launch.grid,
            block: launch.block,
            shared_mem_bytes: launch.shared,
            stream: launch.stream,
            attrs: pot_ptr,
            num_attrs: pot_len,
        };
        unsafe {
            query_occupancy_with_fallback(max_potential_fn, function_handle, potential_config)
        }
    } else {
        ClusterQueryResult::NotQueried
    };
    let mut active_attrs = potential_attrs;
    if let Some(spec) = launch.cluster_attr {
        active_attrs.push(driver::LaunchAttribute {
            id: spec.id,
            pad: [0; 4],
            value: spec.value,
        });
    }
    let (act_ptr, act_len) = if active_attrs.is_empty() {
        (null_mut(), 0)
    } else {
        (active_attrs.as_mut_ptr(), active_attrs.len() as u32)
    };
    let active_config = driver::LaunchConfig {
        grid: launch.grid,
        block: launch.block,
        shared_mem_bytes: launch.shared,
        stream: launch.stream,
        attrs: act_ptr,
        num_attrs: act_len,
    };
    let max_active_clusters =
        unsafe { query_occupancy_with_fallback(max_active_fn, function_handle, active_config) };
    ClusterSupportProbe {
        max_potential_cluster,
        max_active_clusters,
    }
}

fn format_partition_cluster_rejection(
    operation: &str,
    graph_name: &str,
    partition: PartitionClusterContext,
) -> String {
    let alignment_detail = partition
        .compute_coscheduled
        .map(|alignment| format!(", co-scheduled alignment {alignment}"))
        .unwrap_or_default();
    format!(
        "graph {graph_name} kernel cluster size rejected by CUDA driver ({operation}: CUDA_ERROR_INVALID_CLUSTER_SIZE) on partition with {} SMs{alignment_detail}{}",
        partition.avail_sms, partition.codec_hint
    )
}

fn check_partition_cluster_status_with(
    operation: &str,
    graph_name: &str,
    status: i32,
    partition: Option<PartitionClusterContext>,
    fallback_check: impl FnOnce(&str, i32) -> Result<()>,
) -> Result<()> {
    if status == driver::CUDA_ERROR_INVALID_CLUSTER_SIZE
        && let Some(partition) = partition
    {
        return Err(invalid(format_partition_cluster_rejection(
            operation, graph_name, partition,
        )));
    }
    fallback_check(operation, status)
}

fn check_partition_cluster_status(
    driver: &Driver,
    operation: &str,
    graph_name: &str,
    status: i32,
    partition: Option<PartitionClusterContext>,
) -> Result<()> {
    check_partition_cluster_status_with(operation, graph_name, status, partition, |op, code| {
        driver.check(op, code)
    })
}

#[cfg(test)]
mod cluster_probe_tests;

/// Apply `CU_LIMIT_STACK_SIZE` from `limits` to `main_context` and, on subsequent progressive
/// passes of a primary-context rank, every non-null sibling Green Context (`worker_context`,
/// `compute_context`, `codec_context`). Initial primary-context loads already applied full
/// settings via `apply_context_settings`. Whenever a sibling Green Context is bound, restores
/// `main_context` unconditionally before returning (including on error paths).
///
/// The sibling Green-Context loop is defensive future-proofing: every current production
/// progressive batch-catalog pass runs with `primary_context == false` and
/// `green_partition == None`.
#[allow(clippy::too_many_arguments)]
fn apply_stack_limit_to_contexts<S, L>(
    primary_context: bool,
    initial_primary_load: bool,
    main_context: Handle,
    green_contexts: [Handle; 3],
    limits: &[[usize; 2]],
    attribution: StackLimitAttribution<'_>,
    mut set_current: S,
    mut set_limit: L,
) -> Result<()>
where
    S: FnMut(Handle) -> Result<()>,
    L: FnMut(usize) -> Result<()>,
{
    if initial_primary_load {
        return Ok(());
    }
    let Some(stack_bytes) = stack_limit::recorded_stack_limit(limits) else {
        return Ok(());
    };
    let mut apply_stack = |bytes: usize| -> Result<()> {
        set_limit(bytes).map_err(|err| {
            attribute_stack_limit_error(
                stack_limit::STACK_LIMIT_ID as i32,
                bytes,
                Some(attribution),
                err,
            )
        })
    };
    let mut switched_sibling = false;
    let applied = (|| -> Result<()> {
        set_current(main_context)?;
        apply_stack(stack_bytes)?;
        if primary_context {
            for ctx in green_contexts {
                if !ctx.is_null() {
                    switched_sibling = true;
                    set_current(ctx)?;
                    apply_stack(stack_bytes)?;
                }
            }
        }
        Ok(())
    })();
    if switched_sibling {
        let restore = set_current(main_context);
        if applied.is_ok() {
            restore?;
        }
    }
    applied
}

#[cfg(test)]
mod stack_limit_context_tests {
    use super::{
        Handle, PERSISTING_L2_CACHE_LIMIT, StackLimitAttribution, apply_context_limits,
        apply_stack_limit_to_contexts, attribute_stack_limit_error, driver, stack_limit,
    };
    use crate::{CudaError, Error, ExecutionError};
    use std::cell::Cell;
    use std::ptr::null_mut;

    fn test_attribution<'a>(
        rank: usize,
        need: &'a stack_limit::StackNeed,
        auto: Option<&'a stack_limit::AutoStackLimit>,
    ) -> StackLimitAttribution<'a> {
        StackLimitAttribution { rank, need, auto }
    }

    #[test]
    fn progressive_primary_context_pass_updates_stack_limit_across_green_contexts() {
        let main_ctx = 0x1000usize as Handle;
        let worker_ctx = 0x2000usize as Handle;
        let compute_ctx = 0x3000usize as Handle;
        let codec_ctx = 0x4000usize as Handle;
        let limits_pass1 = [[stack_limit::STACK_LIMIT_ID, 32]];
        let limits_pass2 = [[stack_limit::STACK_LIMIT_ID, 256]];
        let limits_pass3 = [[stack_limit::STACK_LIMIT_ID, 1024]];
        let empty_need = stack_limit::StackNeed::Empty;
        let attr = test_attribution(0, &empty_need, None);

        // Pass 1 (initial primary load): already handled by apply_context_settings, so no duplicate calls.
        let current = Cell::new(null_mut::<std::ffi::c_void>());
        let mut applied = Vec::new();
        apply_stack_limit_to_contexts(
            true,
            true,
            main_ctx,
            [worker_ctx, compute_ctx, codec_ctx],
            &limits_pass1,
            attr,
            |ctx| {
                current.set(ctx);
                Ok(())
            },
            |bytes| {
                applied.push((current.get() as usize, bytes));
                Ok(())
            },
        )
        .unwrap();
        assert!(applied.is_empty());
        assert!(current.get().is_null());

        // Pass 2 (progressive batch catalog on primary context): updates main + every non-null
        // Green Context and restores main_ctx as the thread's current context.
        apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, compute_ctx, null_mut()],
            &limits_pass2,
            attr,
            |ctx| {
                current.set(ctx);
                Ok(())
            },
            |bytes| {
                applied.push((current.get() as usize, bytes));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(applied, vec![(0x1000, 256), (0x2000, 256), (0x3000, 256)]);
        assert_eq!(current.get(), main_ctx);

        // Pass 3 (larger bounded catalog raises limit to 1024 B across all 4 contexts including codec).
        applied.clear();
        apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, compute_ctx, codec_ctx],
            &limits_pass3,
            attr,
            |ctx| {
                current.set(ctx);
                Ok(())
            },
            |bytes| {
                applied.push((current.get() as usize, bytes));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            applied,
            vec![
                (0x1000, 1024),
                (0x2000, 1024),
                (0x3000, 1024),
                (0x4000, 1024)
            ]
        );
        assert_eq!(current.get(), main_ctx);

        // Non-primary context updates only main_ctx with a single set_current call.
        applied.clear();
        let mut set_current_calls = Vec::new();
        apply_stack_limit_to_contexts(
            false,
            false,
            main_ctx,
            [worker_ctx, compute_ctx, codec_ctx],
            &limits_pass2,
            attr,
            |ctx| {
                current.set(ctx);
                set_current_calls.push(ctx as usize);
                Ok(())
            },
            |bytes| {
                applied.push((current.get() as usize, bytes));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(applied, vec![(0x1000, 256)]);
        assert_eq!(set_current_calls, vec![0x1000]);

        // Limits without a CU_LIMIT_STACK_SIZE entry make no driver calls.
        applied.clear();
        set_current_calls.clear();
        apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, compute_ctx, codec_ctx],
            &[[1, 9_240_576]],
            attr,
            |ctx| {
                set_current_calls.push(ctx as usize);
                Ok(())
            },
            |bytes| {
                applied.push((current.get() as usize, bytes));
                Ok(())
            },
        )
        .unwrap();
        assert!(applied.is_empty());
        assert!(set_current_calls.is_empty());
    }

    #[test]
    fn sibling_stack_limit_failure_restores_main_context_unconditionally_and_attributes_error() {
        let main_ctx = 0x1000usize as Handle;
        let worker_ctx = 0x2000usize as Handle;
        let compute_ctx = 0x3000usize as Handle;
        let codec_ctx = 0x4000usize as Handle;
        let limits = [[stack_limit::STACK_LIMIT_ID, 256]];
        let need_240 = stack_limit::StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 240,
            symbol: "raised_kernel".to_owned(),
        };
        let auto_256 = stack_limit::AutoStackLimit {
            target: 256,
            max_verified: 240,
            max_symbol: "raised_kernel".to_owned(),
            recorded: 128,
        };
        let attr = test_attribution(2, &need_240, Some(&auto_256));

        // Failure on a sibling Green Context propagates the attributed cuCtxSetLimit error,
        // stops further sibling updates, and restores main_ctx as the active thread context.
        let current = Cell::new(null_mut::<std::ffi::c_void>());
        let mut set_current_log = Vec::new();
        let mut applied = Vec::new();
        let err = apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, compute_ctx, codec_ctx],
            &limits,
            attr,
            |ctx| {
                current.set(ctx);
                set_current_log.push(ctx as usize);
                Ok(())
            },
            |bytes| {
                let ctx = current.get();
                applied.push((ctx as usize, bytes));
                if ctx == worker_ctx {
                    Err("cuCtxSetLimit failed: CUDA_ERROR_OUT_OF_MEMORY".into())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("rank 2")
                && err.contains("256 B")
                && err.contains("raised_kernel")
                && err.contains("240 B")
                && err.contains("recorded 128 B")
                && err.contains("CUDA_ERROR_OUT_OF_MEMORY"),
            "{err}"
        );
        assert_eq!(applied, vec![(0x1000, 256), (0x2000, 256)]);
        assert_eq!(set_current_log, vec![0x1000, 0x2000, 0x1000]);
        assert_eq!(current.get(), main_ctx);

        // If restoring main_ctx itself fails during an error path, the original attributed
        // cuCtxSetLimit error is preserved rather than masked.
        let mut main_binds = 0usize;
        let err = apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, null_mut(), null_mut()],
            &limits,
            attr,
            |ctx| {
                current.set(ctx);
                if ctx == main_ctx {
                    main_binds += 1;
                    if main_binds > 1 {
                        return Err("restore cuCtxSetCurrent failed".into());
                    }
                }
                Ok(())
            },
            |_| {
                if current.get() == worker_ctx {
                    Err("original cuCtxSetLimit failure".into())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("rank 2")
                && err.contains("raised_kernel")
                && err.contains("original cuCtxSetLimit failure"),
            "{err}"
        );
        assert_eq!(main_binds, 2);

        // If all stack limits succeed but restoring main_ctx fails, that driver error propagates.
        let mut main_binds = 0usize;
        let err = apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, null_mut(), null_mut()],
            &limits,
            attr,
            |ctx| {
                current.set(ctx);
                if ctx == main_ctx {
                    main_binds += 1;
                    if main_binds > 1 {
                        return Err("restore cuCtxSetCurrent failed".into());
                    }
                }
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("restore cuCtxSetCurrent failed"));
        assert_eq!(main_binds, 2);

        // Failure on main_ctx itself attributes rank/kernel/bytes and does not trigger an extra
        // restore call.
        let mut main_binds = 0usize;
        let err = apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, null_mut(), null_mut()],
            &limits,
            attr,
            |ctx| {
                current.set(ctx);
                if ctx == main_ctx {
                    main_binds += 1;
                }
                Ok(())
            },
            |_| Err("main cuCtxSetLimit failure".into()),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("rank 2")
                && err.contains("256 B")
                && err.contains("raised_kernel")
                && err.contains("main cuCtxSetLimit failure"),
            "{err}"
        );
        assert_eq!(main_binds, 1);

        // `attribute_stack_limit_error` attaches attribution ONLY for CU_LIMIT_STACK_SIZE.
        let stack_wrapped = attribute_stack_limit_error(
            stack_limit::STACK_LIMIT_ID as i32,
            256,
            Some(attr),
            "raw driver error".into(),
        )
        .to_string();
        assert!(
            stack_wrapped.contains("rank 2")
                && stack_wrapped.contains("raised_kernel")
                && stack_wrapped.contains("256 B")
                && stack_wrapped.contains("raw driver error"),
            "{stack_wrapped}"
        );
        let l2_unwrapped = attribute_stack_limit_error(
            PERSISTING_L2_CACHE_LIMIT as i32,
            1024,
            Some(attr),
            "raw l2 error".into(),
        )
        .to_string();
        assert_eq!(l2_unwrapped, "raw l2 error");
        let no_attr = attribute_stack_limit_error(
            stack_limit::STACK_LIMIT_ID as i32,
            256,
            None,
            "raw no-attr error".into(),
        )
        .to_string();
        assert_eq!(no_attr, "raw no-attr error");
    }

    #[test]
    fn stack_limit_attribution_preserves_driver_oom_variant_and_context() {
        let oom_error = |description: &str| -> Error {
            ExecutionError::Driver(CudaError {
                operation: "cuCtxSetLimit".into(),
                code: driver::CUDA_ERROR_OUT_OF_MEMORY,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: description.into(),
            })
            .into()
        };
        let assert_driver_oom_attributed = |err: &Error, expected_fragments: &[&str]| {
            let Error::Execution(ExecutionError::Driver(cuda)) = err else {
                panic!("expected ExecutionError::Driver, got {err:?}");
            };
            assert_eq!(cuda.code, driver::CUDA_ERROR_OUT_OF_MEMORY);
            assert_eq!(cuda.operation, "cuCtxSetLimit");
            assert_eq!(cuda.name, "CUDA_ERROR_OUT_OF_MEMORY");
            let text = err.to_string();
            for fragment in expected_fragments {
                assert!(
                    text.contains(fragment),
                    "missing {fragment:?} in formatted driver error: {text}"
                );
            }
        };

        let need_240 = stack_limit::StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 240,
            symbol: "raised_kernel".to_owned(),
        };
        let auto_256 = stack_limit::AutoStackLimit {
            target: 256,
            max_verified: 240,
            max_symbol: "raised_kernel".to_owned(),
            recorded: 128,
        };
        let attr_auto = test_attribution(2, &need_240, Some(&auto_256));
        let attr_bounded = test_attribution(1, &need_240, None);
        let empty_need = stack_limit::StackNeed::Empty;
        let attr_empty = test_attribution(0, &empty_need, None);

        // Direct `attribute_stack_limit_error` preserves `ExecutionError::Driver` and numeric OOM
        // code while carrying rank, target stack bytes, and peak kernel symbol.
        let attributed = attribute_stack_limit_error(
            stack_limit::STACK_LIMIT_ID as i32,
            256,
            Some(attr_auto),
            oom_error("out of memory"),
        );
        assert_driver_oom_attributed(
            &attributed,
            &[
                "cuCtxSetLimit",
                "CUDA_ERROR_OUT_OF_MEMORY",
                "out of memory",
                "rank 2",
                "256 B",
                "raised_kernel",
                "240 B",
                "recorded 128 B",
            ],
        );

        // Empty driver description avoids a dangling delimiter while still carrying attribution.
        let empty_desc = attribute_stack_limit_error(
            stack_limit::STACK_LIMIT_ID as i32,
            256,
            Some(attr_bounded),
            oom_error(""),
        );
        assert_driver_oom_attributed(
            &empty_desc,
            &[
                "CUDA_ERROR_OUT_OF_MEMORY",
                "rank 1",
                "256 B",
                "raised_kernel",
                "240 B",
            ],
        );
        assert!(!empty_desc.to_string().contains(": ; "), "{empty_desc}");

        // `StackNeed::Empty` with no auto adjustment still preserves `Driver` and attaches rank/bytes.
        let empty_attr_err = attribute_stack_limit_error(
            stack_limit::STACK_LIMIT_ID as i32,
            1024,
            Some(attr_empty),
            oom_error("out of memory"),
        );
        assert_driver_oom_attributed(
            &empty_attr_err,
            &["CUDA_ERROR_OUT_OF_MEMORY", "rank 0", "1024 B"],
        );

        // Non-stack limits and missing attribution leave `Driver(CudaError)` untouched.
        let l2_err = attribute_stack_limit_error(
            PERSISTING_L2_CACHE_LIMIT as i32,
            4096,
            Some(attr_auto),
            oom_error("out of memory"),
        );
        assert!(matches!(
            &l2_err,
            Error::Execution(ExecutionError::Driver(cuda))
                if cuda.code == driver::CUDA_ERROR_OUT_OF_MEMORY
                    && cuda.description == "out of memory"
        ));
        let unattributed = attribute_stack_limit_error(
            stack_limit::STACK_LIMIT_ID as i32,
            256,
            None,
            oom_error("out of memory"),
        );
        assert!(matches!(
            &unattributed,
            Error::Execution(ExecutionError::Driver(cuda))
                if cuda.code == driver::CUDA_ERROR_OUT_OF_MEMORY
                    && cuda.description == "out of memory"
        ));

        // `apply_context_limits` (the limit-application loop behind `apply_context_settings` /
        // `apply_driver_context_limits`) preserves `Driver(CUDA_ERROR_OUT_OF_MEMORY)` with context.
        let context_settings_err = apply_context_limits(
            &[
                [stack_limit::STACK_LIMIT_ID, 256],
                [PERSISTING_L2_CACHE_LIMIT, 4096],
            ],
            None,
            || Ok(4096),
            |limit, value| {
                Err(oom_error("out of memory"))
                    .map_err(|err| attribute_stack_limit_error(limit, value, Some(attr_auto), err))
            },
        )
        .unwrap_err();
        assert_driver_oom_attributed(
            &context_settings_err,
            &[
                "cuCtxSetLimit",
                "CUDA_ERROR_OUT_OF_MEMORY",
                "rank 2",
                "256 B",
                "raised_kernel",
                "240 B",
                "recorded 128 B",
            ],
        );

        // `apply_stack_limit_to_contexts` preserves `Driver(CUDA_ERROR_OUT_OF_MEMORY)` on both the
        // progressive batch-catalog non-primary path (`fit_batch_graphs`) and sibling Green Context
        // failures (while still restoring `main_ctx`).
        let main_ctx = 0x1000usize as Handle;
        let worker_ctx = 0x2000usize as Handle;
        let limits = [[stack_limit::STACK_LIMIT_ID, 256]];

        let progressive_err = apply_stack_limit_to_contexts(
            false,
            false,
            main_ctx,
            [null_mut(); 3],
            &limits,
            attr_auto,
            |_| Ok(()),
            |_| Err(oom_error("out of memory")),
        )
        .unwrap_err();
        assert_driver_oom_attributed(
            &progressive_err,
            &[
                "cuCtxSetLimit",
                "CUDA_ERROR_OUT_OF_MEMORY",
                "rank 2",
                "256 B",
                "raised_kernel",
                "240 B",
                "recorded 128 B",
            ],
        );

        let current = Cell::new(null_mut::<std::ffi::c_void>());
        let sibling_err = apply_stack_limit_to_contexts(
            true,
            false,
            main_ctx,
            [worker_ctx, null_mut(), null_mut()],
            &limits,
            attr_auto,
            |ctx| {
                current.set(ctx);
                Ok(())
            },
            |_| {
                if current.get() == worker_ctx {
                    Err(oom_error("out of memory"))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert_driver_oom_attributed(
            &sibling_err,
            &[
                "cuCtxSetLimit",
                "CUDA_ERROR_OUT_OF_MEMORY",
                "rank 2",
                "256 B",
                "raised_kernel",
                "240 B",
                "recorded 128 B",
            ],
        );
        assert_eq!(current.get(), main_ctx);
    }
}

#[cfg(test)]
mod peer_usage_tests {
    use super::*;
    use crate::CudaError;
    use format::{Allocation, Attribute, Function, Module};

    fn storage(address: u64, nbytes: usize, memory: Memory) -> Storage {
        Storage {
            base: address,
            address,
            nbytes,
            memory,
            fixed: true,
            mappings: Vec::new(),
        }
    }

    fn minimal_core(allocations: Vec<Allocation>, functions: Vec<Function>) -> Core {
        Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations,
            modules: vec![Module {
                name: "mod0".into(),
                file: "mod0.cubin".into(),
                globals: Vec::new(),
            }],
            functions,
            graphs: Vec::new(),
            reservations: Vec::new(),
            execution: None,
            context: format::Context::default(),
            events: Vec::new(),
            strided_initializers: Vec::new(),
            external_extents: Vec::new(),
        }
    }

    fn alloc_desc(name: &str, address: u64, nbytes: usize, memory: Memory, relocations: Vec<Relocation>) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes,
            alignment: 256,
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations,
            address: Some(address),
            memory,
            sizing: None,
        }
    }

    #[test]
    fn node_peer_usage_distinguishes_peer_copy_nodes_from_kernel_and_table_peer_access() {
        let peer_addr = 0x0000_7f00_1000_0000u64;
        let table_addr = 0x0000_7f00_2000_0000u64;
        let reloc_table_addr = 0x0000_7f00_3000_0000u64;
        let local_addr = 0x0000_7f00_4000_0000u64;

        let mut allocations = HashMap::new();
        allocations.insert("peer_slab".into(), storage(peer_addr, 4096, Memory::Peer));
        allocations.insert("rank_data".into(), storage(table_addr, 4096, Memory::Device));
        allocations.insert(
            "reloc_table".into(),
            storage(reloc_table_addr, 4096, Memory::Device),
        );
        allocations.insert("local_buf".into(), storage(local_addr, 4096, Memory::Device));

        let core = minimal_core(
            vec![
                alloc_desc("peer_slab", peer_addr, 4096, Memory::Peer, vec![]),
                alloc_desc("rank_data", table_addr, 4096, Memory::Device, vec![]),
                alloc_desc(
                    "reloc_table",
                    reloc_table_addr,
                    4096,
                    Memory::Device,
                    vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "peer_slab".into(),
                            offset: 64,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                ),
                alloc_desc("local_buf", local_addr, 4096, Memory::Device, vec![]),
            ],
            vec![
                Function {
                    id: 0,
                    module: "mod0".into(),
                    symbol: "k0".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "peer_mod".into(),
                    symbol: "k1".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
            ],
        );

        let peer_intervals = peer_address_intervals(&allocations);
        let mut table_bytes = vec![0u8; 32];
        table_bytes[8..16].copy_from_slice(&(peer_addr + 128).to_le_bytes());
        assert!(contains_interval_address(&table_bytes, &peer_intervals, Some(0)));
        assert!(!contains_interval_address(&[0u8; 32], &peer_intervals, Some(0)));

        let payload_peer_spans = vec![(table_addr, table_addr + 4096)];
        let (peer_refs, peer_ref_intervals) =
            collect_peer_referencing_allocations(&core, &allocations, &payload_peer_spans);
        assert!(peer_refs.contains("peer_slab"));
        assert!(intervals_overlap(table_addr, 4096, &peer_ref_intervals));
        assert!(peer_refs.contains("reloc_table"));
        assert!(!peer_refs.contains("local_buf"));

        let function_modules: HashMap<usize, &str> =
            core.functions.iter().map(|f| (f.id, f.module.as_str())).collect();
        let peer_modules: HashSet<String> = ["peer_mod".to_string()].into_iter().collect();

        // 1. Copy Engine Node::Copy with Memory::Peer sets BOTH flags.
        let peer_copy = Node::Copy {
            source: Reference {
                allocation: "local_buf".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "peer_slab".into(),
                offset: 0,
            },
            nbytes: 64,
        };
        assert_eq!(
            node_peer_usage(
                &peer_copy,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (true, true)
        );

        // 2. Local Node::Copy sets neither flag.
        let local_copy = Node::Copy {
            source: Reference {
                allocation: "local_buf".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "local_buf".into(),
                offset: 128,
            },
            nbytes: 64,
        };
        assert_eq!(
            node_peer_usage(
                &local_copy,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, false)
        );

        // 3. Kernel passing raw fixed Memory::Peer address (e.g., PCIeTwoShotBF16) sets peer_access only.
        let kernel_inline_peer = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (peer_addr + 256).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_inline_peer,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 4. Kernel passing raw address into payload-scanned rank_data table (e.g., PCIeOneshotAllReducePool).
        let kernel_rank_data = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (table_addr + 128).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_rank_data,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 5. Kernel with relocation into reloc_table or peer_slab via attribute.
        let kernel_attr_reloc = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![Attribute {
                id: 1,
                value: Blob {
                    data: vec![0u8; 64],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "reloc_table".into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_attr_reloc,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 6. Kernel in a module whose global references Memory::Peer.
        let kernel_peer_module = Node::Kernel {
            function: 1,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_peer_module,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 7. Purely local kernel sets neither flag.
        let local_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &local_kernel,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, false)
        );

        // 8. BatchMemOp: peer allocation and peer-pointer-table targets set has_peer_access only;
        // local-only and barrier-only BatchMemOp nodes set neither flag.
        for (batch_node, expected) in [
            (
                Node::BatchMemOp {
                    ops: vec![
                        BatchMemOpKind::Wait32 {
                            address: Reference {
                                allocation: "peer_slab".into(),
                                offset: 0,
                            },
                            value: 1,
                            flags: 1,
                        },
                        BatchMemOpKind::Barrier { flags: 0 },
                    ],
                    flags: 0,
                },
                (false, true),
            ),
            (
                Node::BatchMemOp {
                    ops: vec![BatchMemOpKind::Write64 {
                        address: Reference {
                            allocation: "rank_data".into(),
                            offset: 0,
                        },
                        value: 1,
                        flags: 0,
                    }],
                    flags: 0,
                },
                (false, true),
            ),
            (
                Node::BatchMemOp {
                    ops: vec![BatchMemOpKind::Write32 {
                        address: Reference {
                            allocation: "local_buf".into(),
                            offset: 0,
                        },
                        value: 1,
                        flags: 0,
                    }],
                    flags: 0,
                },
                (false, false),
            ),
            (
                Node::BatchMemOp {
                    ops: vec![
                        BatchMemOpKind::FlushRemoteWrites { flags: 0 },
                        BatchMemOpKind::Barrier { flags: 0 },
                    ],
                    flags: 0,
                },
                (false, false),
            ),
        ] {
            assert_eq!(
                node_peer_usage(
                    &batch_node,
                    &function_modules,
                    &allocations,
                    &peer_refs,
                    &peer_ref_intervals,
                    &peer_modules,
                ),
                expected
            );
        }
    }

    #[test]
    fn stop_rank_workers_evaluates_both_stops_without_short_circuiting() {
        let mut transfers_stopped = false;
        let ok = stop_rank_workers(
            || Err(invalid("persistent worker drain failed")),
            || {
                transfers_stopped = true;
                Ok(())
            },
        );
        assert!(!ok);
        assert!(
            transfers_stopped,
            "stop_async_transfers must run even when stop_persistent_worker fails"
        );

        let mut worker_stopped = false;
        let ok = stop_rank_workers(
            || {
                worker_stopped = true;
                Ok(())
            },
            || Err(invalid("async transfer drain failed")),
        );
        assert!(!ok);
        assert!(worker_stopped);

        assert!(stop_rank_workers(|| Ok(()), || Ok(())));
    }

    struct MemoryFiles(HashMap<String, Vec<u8>>);
    impl payload::Files for MemoryFiles {
        fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a protobuf::wire::Span> {
            core.resources
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))
        }
        fn source(&self, _span: &protobuf::wire::Span) -> Result<(&archive::PayloadFile, u64)> {
            unreachable!()
        }
        fn read(&self, _core: &Core, key: &str) -> Result<Vec<u8>> {
            self.0
                .get(key)
                .cloned()
                .ok_or_else(|| invalid(format!("missing resource {key}")))
        }
        fn records<'a>(&'a self, _core: &Core, key: &str) -> Result<payload::RecordReader<'a>> {
            let bytes = self
                .0
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))?;
            Ok(payload::RecordReader::Slice {
                bytes: bytes.clone(),
                position: 0,
            })
        }
        fn resource_reader<'a>(
            &'a self,
            _core: &Core,
            key: &str,
        ) -> Result<Box<dyn std::io::Read + 'a>> {
            let bytes = self
                .0
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))?;
            Ok(Box::new(std::io::Cursor::new(bytes.as_slice())))
        }
        fn path(&self) -> &std::path::Path {
            std::path::Path::new("memory-core")
        }
        fn source_index(&self, _span: &protobuf::wire::Span) -> Result<usize> {
            Ok(0)
        }
        fn asset_path(&self, _span: &protobuf::wire::Span) -> Result<std::path::PathBuf> {
            unreachable!()
        }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<Arc<std::fs::File>>> {
            Ok(vec![])
        }
        fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<std::fs::File>>> + '_> {
            Box::new(std::iter::empty())
        }
        fn validate(&self, _core: &Core) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn replay_omits_only_the_literal_default_preferred_cluster_dimension() {
        let attribute = |id| format::Attribute {
            id,
            value: Blob {
                data: vec![0; 64],
                relocations: vec![],
            },
        };
        let attributes = [1, 2, 4, 5, 8, 9, 10, 11, 14].map(attribute);
        assert_eq!(
            kernel_attributes_for_replay(&attributes)
                .map(|a| a.id)
                .collect::<Vec<_>>(),
            [1, 2, 4, 5, 8, 9, 10, 14]
        );

        let mut preferred = [attribute(CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION)];
        for byte in 0..64 {
            preferred[0].value.data[byte] = 1;
            assert_eq!(kernel_attributes_for_replay(&preferred).count(), 1);
            preferred[0].value.data[byte] = 0;
        }
        preferred[0].value.relocations.push(Relocation {
            offset: 0,
            target: Reference {
                allocation: "buf".into(),
                offset: 0,
            },
            kind: RelocationKind::Pointer,
        });
        assert_eq!(kernel_attributes_for_replay(&preferred).count(), 1);
    }

    #[test]
    fn resolve_compute_graph_bounds_scans_legacy_zero_cluster_graphs_and_skips_worker() {
        use prost::Message;

        let encode_cluster_node = |dims: [u32; 3], reloc: bool| -> Vec<u8> {
            let mut data = vec![0u8; 64];
            data[0..4].copy_from_slice(&dims[0].to_ne_bytes());
            data[4..8].copy_from_slice(&dims[1].to_ne_bytes());
            data[8..12].copy_from_slice(&dims[2].to_ne_bytes());
            let relocations = if reloc {
                vec![protobuf::wire::Relocation {
                    offset: 0,
                    target: Some(protobuf::wire::Reference {
                        allocation: "buf".into(),
                        offset: 0,
                    }),
                    kind: protobuf::wire::RelocationKind::Pointer as i32,
                }]
            } else {
                vec![]
            };
            let msg = protobuf::wire::Node {
                operation: Some(protobuf::wire::node::Operation::Kernel(
                    protobuf::wire::Kernel {
                        function: 0,
                        grid: vec![4, 1, 1],
                        block: vec![128, 1, 1],
                        shared: 0,
                        arguments: vec![],
                        cooperative_grid_policy: 0,
                        attributes: vec![protobuf::wire::Attribute {
                            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                            value: Some(protobuf::wire::Blob { data, relocations }),
                        }],
                    },
                )),
            }
            .encode_to_vec();
            let mut framed = Vec::with_capacity(4 + msg.len());
            framed.extend_from_slice(&(msg.len() as u32).to_le_bytes());
            framed.extend_from_slice(&msg);
            framed
        };

        let make_core = |graphs: Vec<format::Graph>| Core {
            resources: HashMap::new(),
            architecture: [12, 1],
            strided_initializers: vec![],
            allocations: vec![],
            modules: vec![],
            functions: vec![],
            events: vec![],
            graphs,
            context: format::Context {
                flags: 0,
                cache: 0,
                limits: vec![],
            },
            reservations: vec![],
            execution: None,
            external_extents: vec![],
        };

        let mut blobs = HashMap::new();
        blobs.insert("g_worker".into(), encode_cluster_node([8, 1, 1], false));
        blobs.insert("g_legacy".into(), encode_cluster_node([4, 1, 1], false));
        blobs.insert("g_reloc".into(), encode_cluster_node([4, 1, 1], true));
        let trunc_msg = protobuf::wire::Node {
            operation: Some(protobuf::wire::node::Operation::Kernel(
                protobuf::wire::Kernel {
                    function: 0,
                    grid: vec![4, 1, 1],
                    block: vec![128, 1, 1],
                    shared: 0,
                    arguments: vec![],
                    cooperative_grid_policy: 0,
                    attributes: vec![protobuf::wire::Attribute {
                        id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: Some(protobuf::wire::Blob {
                            data: vec![0u8; 8],
                            relocations: vec![],
                        }),
                    }],
                },
            )),
        }
        .encode_to_vec();
        let mut trunc = Vec::with_capacity(4 + trunc_msg.len());
        trunc.extend_from_slice(&(trunc_msg.len() as u32).to_le_bytes());
        trunc.extend_from_slice(&trunc_msg);
        blobs.insert("g_trunc".into(), trunc);
        let files = MemoryFiles(blobs);

        // Worker graph cluster 8 is ignored; legacy compute graph cluster 4 is discovered and
        // combined with declared min_compute_sms=16 from a second compute graph.
        let core = make_core(vec![
            format::Graph {
                name: "worker_spin".into(),
                flags: 0,
                resource: "g_worker".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 32,
                max_cluster_size: 0,
            },
            format::Graph {
                name: "packed-speculative32x8-drafts7-tokens46".into(),
                flags: 0,
                resource: "g_legacy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            format::Graph {
                name: "decode_b1".into(),
                flags: 0,
                resource: "g_missing_not_scanned".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 16,
                max_cluster_size: 2,
            },
        ]);
        assert_eq!(
            resolve_compute_graph_bounds(&files, &core, Some("worker_spin")).unwrap(),
            (16, 4)
        );

        // Relocated or truncated cluster attributes fail closed during legacy scanning.
        let reloc_core = make_core(vec![format::Graph {
            name: "bad_reloc".into(),
            flags: 0,
            resource: "g_reloc".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![0],
            min_compute_sms: 0,
            max_cluster_size: 0,
        }]);
        assert!(resolve_compute_graph_bounds(&files, &reloc_core, None).is_err());

        let trunc_core = make_core(vec![format::Graph {
            name: "bad_trunc".into(),
            flags: 0,
            resource: "g_trunc".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![0],
            min_compute_sms: 0,
            max_cluster_size: 0,
        }]);
        assert!(resolve_compute_graph_bounds(&files, &trunc_core, None).is_err());
    }

    #[test]
    fn validate_graph_and_node_cluster_bounds_fail_closed_without_driver_confirmation() {
        let structured = PartitionClusterContext {
            avail_sms: 144,
            compute_coscheduled: Some(8),
            structured_split: true,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        validate_graph_partition_bounds("decode", 128, 8, structured).unwrap();
        let err = validate_graph_partition_bounds("decode", 128, 16, structured)
            .unwrap_err()
            .to_string();
        assert!(err.contains("co-scheduled alignment 8"), "{err}");
        assert!(err.contains("--lossless-kv-compression cpu"), "{err}");

        let mut queried = false;
        let node_err = validate_node_cluster_size("decode", 16, structured, || {
            queried = true;
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(16),
                max_active_clusters: ClusterQueryResult::Ok(4),
            }
        })
        .unwrap_err()
        .to_string();
        assert!(
            !queried,
            "structured split must reject without occupancy query"
        );
        assert!(node_err.contains("co-scheduled alignment 8"), "{node_err}");

        // GB10 R580 count-based split: 40 compute SMs reporting TPC granularity 2.
        let gb10_r580 = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        validate_graph_partition_bounds("packed-spec", 0, 4, gb10_r580).unwrap();
        let sm_err = validate_graph_partition_bounds("packed-spec", 0, 48, gb10_r580)
            .unwrap_err()
            .to_string();
        assert!(sm_err.contains("partition SM count 40"), "{sm_err}");
        assert!(sm_err.contains("--lossless-kv-compression cpu"), "{sm_err}");

        // Cluster size 2 <= alignment 2 skips occupancy query.
        let mut queried_small = false;
        validate_node_cluster_size("packed-spec", 2, gb10_r580, || {
            queried_small = true;
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::MissingSymbol,
                max_active_clusters: ClusterQueryResult::MissingSymbol,
            }
        })
        .unwrap();
        assert!(!queried_small);

        // Cluster size 4 passes ONLY when BOTH potential cluster >= 4 AND active clusters > 0.
        validate_node_cluster_size("packed-spec", 4, gb10_r580, || ClusterSupportProbe {
            max_potential_cluster: ClusterQueryResult::Ok(8),
            max_active_clusters: ClusterQueryResult::Ok(10),
        })
        .unwrap();
        validate_node_cluster_size("packed-spec", 4, gb10_r580, || ClusterSupportProbe {
            max_potential_cluster: ClusterQueryResult::Ok(4),
            max_active_clusters: ClusterQueryResult::Ok(1),
        })
        .unwrap();

        // Fail closed when max potential cluster size is < 4, 0, missing, or errors.
        let cap_err =
            validate_node_cluster_size("packed-spec", 4, gb10_r580, || ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(2),
                max_active_clusters: ClusterQueryResult::Ok(1),
            })
            .unwrap_err()
            .to_string();
        assert!(
            cap_err.contains("maximum potential cluster size 2"),
            "{cap_err}"
        );
        assert!(
            cap_err.contains("--lossless-kv-compression cpu"),
            "{cap_err}"
        );

        for probe in [
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(0),
                max_active_clusters: ClusterQueryResult::Ok(4),
            },
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::MissingSymbol,
                max_active_clusters: ClusterQueryResult::Ok(4),
            },
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::DriverError(201, Some(1)),
                max_active_clusters: ClusterQueryResult::Ok(4),
            },
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(8),
                max_active_clusters: ClusterQueryResult::Ok(0),
            },
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(8),
                max_active_clusters: ClusterQueryResult::MissingSymbol,
            },
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(8),
                max_active_clusters: ClusterQueryResult::DriverError(912, Some(912)),
            },
        ] {
            let err = validate_node_cluster_size("packed-spec", 4, gb10_r580, || probe)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("--lossless-kv-compression cpu"),
                "count split must fail closed with CPU codec guidance, got: {err}"
            );
        }

        // Cluster size exceeding avail_sms fails immediately without querying occupancy.
        let mut queried_oversize = false;
        let oversize_err = validate_node_cluster_size("packed-spec", 48, gb10_r580, || {
            queried_oversize = true;
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(48),
                max_active_clusters: ClusterQueryResult::Ok(1),
            }
        })
        .unwrap_err()
        .to_string();
        assert!(!queried_oversize);
        assert!(
            oversize_err.contains("partition SM count 40"),
            "{oversize_err}"
        );
    }

    #[test]
    fn query_cluster_support_and_status_mapping_cover_abi_retries_and_912() {
        unsafe extern "C" fn potential_stream_ok(
            out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            let cfg = unsafe { &*cfg };
            assert_eq!(cfg.grid, [4, 46, 1]);
            assert_eq!(cfg.block, [128, 1, 1]);
            assert_eq!(cfg.shared_mem_bytes, 4096);
            assert!(!cfg.stream.is_null());
            assert_eq!(cfg.num_attrs, 0);
            unsafe { *out = 8 };
            0
        }

        unsafe extern "C" fn active_retries_null_stream(
            out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            let cfg = unsafe { &*cfg };
            assert_eq!(cfg.num_attrs, 1);
            let attr = unsafe { &*cfg.attrs };
            assert_eq!(attr.id, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION);
            let mut dim_bytes = [0u8; 12];
            for (i, chunk) in dim_bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let word = (attr.value[i / 2] >> ((i % 2) * 32)) as u32;
                chunk.copy_from_slice(&word.to_ne_bytes());
            }
            assert_eq!(kernel_cluster_size_from_bytes(&dim_bytes).unwrap(), 4);
            if !cfg.stream.is_null() {
                return 201;
            }
            unsafe { *out = 10 };
            0
        }

        unsafe extern "C" fn always_err_912(
            _out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            let cfg = unsafe { &*cfg };
            if !cfg.stream.is_null() {
                201
            } else {
                driver::CUDA_ERROR_INVALID_CLUSTER_SIZE
            }
        }

        let mut cluster_val = [0u64; 8];
        let mut raw = [0u8; 64];
        raw[0..4].copy_from_slice(&4u32.to_ne_bytes());
        raw[4..8].copy_from_slice(&1u32.to_ne_bytes());
        raw[8..12].copy_from_slice(&1u32.to_ne_bytes());
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), cluster_val.as_mut_ptr().cast(), 64);
        }
        let fake_stream = 0x1234usize as Handle;
        let fake_func = 0x5678usize as Handle;

        let ok_probe = unsafe {
            query_cluster_support_with(
                Some(potential_stream_ok),
                Some(active_retries_null_stream),
                fake_func,
                ClusterLaunchShape {
                    grid: [4, 46, 1],
                    block: [128, 1, 1],
                    shared: 4096,
                    stream: fake_stream,
                    cluster_attr: Some(ClusterAttrSpec {
                        id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: cluster_val,
                    }),
                    extra_attrs: &[],
                    query_potential: true,
                },
            )
        };
        assert_eq!(
            ok_probe,
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(8),
                max_active_clusters: ClusterQueryResult::Ok(10),
            }
        );

        let err_probe = unsafe {
            query_cluster_support_with(
                None,
                Some(always_err_912),
                fake_func,
                ClusterLaunchShape {
                    grid: [4, 46, 1],
                    block: [128, 1, 1],
                    shared: 4096,
                    stream: fake_stream,
                    cluster_attr: Some(ClusterAttrSpec {
                        id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: cluster_val,
                    }),
                    extra_attrs: &[],
                    query_potential: true,
                },
            )
        };
        assert_eq!(
            err_probe,
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::MissingSymbol,
                max_active_clusters: ClusterQueryResult::DriverError(
                    driver::CUDA_ERROR_INVALID_CONTEXT,
                    Some(driver::CUDA_ERROR_INVALID_CLUSTER_SIZE),
                ),
            }
        );

        // CUDA_ERROR_INVALID_CLUSTER_SIZE (912) must fail closed directly without retrying
        // with stream = NULL, while CUDA_ERROR_INVALID_HANDLE (400) retries once with NULL.
        static CALLS_912: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "C" fn direct_912(
            _out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            CALLS_912.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert!(!unsafe { (*cfg).stream }.is_null());
            driver::CUDA_ERROR_INVALID_CLUSTER_SIZE
        }
        unsafe extern "C" fn handle_400_then_ok(
            out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            if !unsafe { (*cfg).stream }.is_null() {
                return driver::CUDA_ERROR_INVALID_HANDLE;
            }
            unsafe { *out = 4 };
            0
        }
        CALLS_912.store(0, std::sync::atomic::Ordering::Relaxed);
        let no_retry_probe = unsafe {
            query_cluster_support_with(
                Some(direct_912),
                Some(handle_400_then_ok),
                fake_func,
                ClusterLaunchShape {
                    grid: [4, 46, 1],
                    block: [128, 1, 1],
                    shared: 4096,
                    stream: fake_stream,
                    cluster_attr: Some(ClusterAttrSpec {
                        id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: cluster_val,
                    }),
                    extra_attrs: &[],
                    query_potential: true,
                },
            )
        };
        assert_eq!(CALLS_912.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(
            no_retry_probe,
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::DriverError(
                    driver::CUDA_ERROR_INVALID_CLUSTER_SIZE,
                    None,
                ),
                max_active_clusters: ClusterQueryResult::Ok(4),
            }
        );

        // check_partition_cluster_status_with maps 912 with a partition, passes 912 through
        // without a partition, and passes non-912 errors through unchanged.
        let gb10_r580 = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        let mapped = check_partition_cluster_status_with(
            "cuGraphInstantiateWithFlags",
            "packed-spec",
            driver::CUDA_ERROR_INVALID_CLUSTER_SIZE,
            Some(gb10_r580),
            |_op, _code| unreachable!("912 with partition must not hit fallback"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            mapped.contains("CUDA_ERROR_INVALID_CLUSTER_SIZE"),
            "{mapped}"
        );
        assert!(mapped.contains("40 SMs"), "{mapped}");
        assert!(mapped.contains("co-scheduled alignment 2"), "{mapped}");
        assert!(mapped.contains("--lossless-kv-compression cpu"), "{mapped}");

        let mut saw_fallback = None;
        let _ = check_partition_cluster_status_with(
            "cuGraphInstantiateWithFlags",
            "packed-spec",
            driver::CUDA_ERROR_INVALID_CLUSTER_SIZE,
            None,
            |op, code| {
                saw_fallback = Some((op.to_string(), code));
                Err(invalid("raw 912"))
            },
        );
        assert_eq!(
            saw_fallback,
            Some(("cuGraphInstantiateWithFlags".to_string(), 912))
        );

        let mut saw_non912 = None;
        let _ = check_partition_cluster_status_with(
            "cuGraphKernelNodeSetAttribute",
            "packed-spec",
            1,
            Some(gb10_r580),
            |op, code| {
                saw_non912 = Some((op.to_string(), code));
                Err(invalid("raw 1"))
            },
        );
        assert_eq!(
            saw_non912,
            Some(("cuGraphKernelNodeSetAttribute".to_string(), 1))
        );
    }

    #[test]
    fn gb10_r580_legacy_core_cluster4_end_to_end_cpu_pipeline() {
        use prost::Message;

        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(&4u32.to_ne_bytes());
        data[4..8].copy_from_slice(&1u32.to_ne_bytes());
        data[8..12].copy_from_slice(&1u32.to_ne_bytes());
        let msg = protobuf::wire::Node {
            operation: Some(protobuf::wire::node::Operation::Kernel(
                protobuf::wire::Kernel {
                    function: 0,
                    grid: vec![4, 46, 1],
                    block: vec![128, 1, 1],
                    shared: 0,
                    arguments: vec![],
                    cooperative_grid_policy: 0,
                    attributes: vec![protobuf::wire::Attribute {
                        id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: Some(protobuf::wire::Blob {
                            data,
                            relocations: vec![],
                        }),
                    }],
                },
            )),
        }
        .encode_to_vec();
        let mut framed = Vec::with_capacity(4 + msg.len());
        framed.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        framed.extend_from_slice(&msg);
        let files = MemoryFiles(HashMap::from([("g_spec".to_string(), framed)]));

        let legacy_core = Core {
            resources: HashMap::new(),
            architecture: [12, 1],
            strided_initializers: vec![],
            allocations: vec![],
            modules: vec![],
            functions: vec![],
            events: vec![],
            graphs: vec![format::Graph {
                name: "packed-speculative32x8-drafts7-tokens46".into(),
                flags: 0,
                resource: "g_spec".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            context: format::Context {
                flags: 0,
                cache: 0,
                limits: vec![],
            },
            reservations: vec![],
            execution: None,
            external_extents: vec![],
        };

        // 1. Legacy manifest scan resolves (0, 4).
        let (min_sms, max_cluster) =
            resolve_compute_graph_bounds(&files, &legacy_core, None).unwrap();
        assert_eq!((min_sms, max_cluster), (0, 4));

        // 2. GB10 R580 initial count-based split preflight (48 SMs -> 40 compute + 8 codec).
        let gb10_dev = driver::DevSmResource {
            sm_count: 48,
            min_sm_partition_size: 8,
            sm_coscheduled_alignment: 8,
            flags: 0,
        };
        let make_sm = |sm_count: u32, align: u32| -> driver::DevResource {
            let mut res = driver::DevResource::zeroed();
            res.kind = driver::CU_DEV_RESOURCE_TYPE_SM;
            res.data.sm = driver::DevSmResource {
                sm_count,
                min_sm_partition_size: align,
                sm_coscheduled_alignment: align,
                flags: 0,
            };
            res
        };
        persistent_worker::preflight_count_split(
            gb10_dev,
            persistent_worker::PartitionRequest::Codec,
            min_sms,
            max_cluster,
            |_fl, target| Ok((1, make_sm(target, 2), make_sm(48 - target, 2))),
        )
        .unwrap();

        // 3. Created compute green context reports TPC granularity 2 on 40 SMs; passes partition
        // creation and graph-level checks.
        let actual_compute = driver::DevSmResource {
            sm_count: 40,
            min_sm_partition_size: 2,
            sm_coscheduled_alignment: 2,
            flags: 0,
        };
        persistent_worker::validate_actual_compute_partition(
            actual_compute,
            min_sms,
            8,
            max_cluster,
            false,
            persistent_worker::PartitionRequest::Codec,
        )
        .unwrap();
        let ctx = PartitionClusterContext {
            avail_sms: actual_compute.sm_count,
            compute_coscheduled: Some(actual_compute.sm_coscheduled_alignment),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        validate_graph_partition_bounds(
            &legacy_core.graphs[0].name,
            legacy_core.graphs[0].min_compute_sms,
            legacy_core.graphs[0].max_cluster_size,
            ctx,
        )
        .unwrap();

        // 4. Per-node validation succeeds when driver positively confirms cluster 4 support, and
        // fails closed with CPU codec guidance when driver caps potential clusters at 2.
        validate_node_cluster_size(&legacy_core.graphs[0].name, max_cluster, ctx, || {
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(8),
                max_active_clusters: ClusterQueryResult::Ok(10),
            }
        })
        .unwrap();
        let err = validate_node_cluster_size(&legacy_core.graphs[0].name, max_cluster, ctx, || {
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(2),
                max_active_clusters: ClusterQueryResult::Ok(1),
            }
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("maximum potential cluster size 2"), "{err}");
        assert!(err.contains("--lossless-kv-compression cpu"), "{err}");
    }

    #[test]
    fn count_split_declared_cluster_without_confirmed_node_fails_closed() {
        let count_ctx = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        // Graph declares max_cluster_size=4 above alignment 2, but per-node occupancy checks
        // did not confirm any node with cluster size >= 4. Must fail closed.
        let unconfirmed_err = validate_graph_confirmed_cluster_size("decode", 4, 0, count_ctx)
            .unwrap_err()
            .to_string();
        assert!(
            unconfirmed_err.contains("max_cluster_size 4"),
            "{unconfirmed_err}"
        );
        assert!(
            unconfirmed_err.contains("--lossless-kv-compression cpu"),
            "{unconfirmed_err}"
        );

        // Partial confirmation (only cluster 2 confirmed when graph declares 4) also fails closed.
        assert!(validate_graph_confirmed_cluster_size("decode", 4, 2, count_ctx).is_err());

        // Confirmation >= declared passes; declared <= alignment passes without node probes;
        // structured splits already enforced strict alignment at graph level.
        validate_graph_confirmed_cluster_size("decode", 4, 4, count_ctx).unwrap();
        validate_graph_confirmed_cluster_size("decode", 2, 0, count_ctx).unwrap();
        let structured_ctx = PartitionClusterContext {
            structured_split: true,
            compute_coscheduled: Some(4),
            ..count_ctx
        };
        validate_graph_confirmed_cluster_size("decode", 4, 0, structured_ctx).unwrap();
    }

    #[test]
    fn cooperative_clamp_runs_before_cluster_probe_regardless_of_attribute_order() {
        // Clamp preserves cluster-dimension multiples (capacity=42 with cluster 4 -> 40, not 42).
        assert_eq!(
            clamp_cooperative_grid_for_cluster([48, 1, 1], 42, Some([4, 1, 1]), None).unwrap(),
            [40, 1, 1]
        );
        // Capacity below one full cluster fails closed.
        assert!(clamp_cooperative_grid_for_cluster([48, 1, 1], 3, Some([4, 1, 1]), None).is_err());

        // Cooperative clamping strictly reduces ONLY the largest axis (preserving the other two
        // axes per the cooperative launch contract): grid [8,7,1] with cluster [8,1,1] and
        // capacity 40 cannot fit a complete 8-CTA cluster by reducing X (40/7 = 5 < 8), so it must
        // reject rather than reducing Y.
        assert!(clamp_cooperative_grid_for_cluster([8, 7, 1], 40, Some([8, 1, 1]), None).is_err());
        // Existing core geometry preservation on X-largest and Y-largest grids.
        assert_eq!(
            clamp_cooperative_grid_for_cluster([16, 10, 1], 128, Some([4, 1, 1]), None).unwrap(),
            [12, 10, 1]
        );
        assert_eq!(
            clamp_cooperative_grid_for_cluster([4, 16, 1], 48, Some([4, 4, 1]), None).unwrap(),
            [4, 12, 1]
        );
        // Invalid preferred cluster dimension (6 is not a positive integer multiple of regular 4)
        // must fail closed before clamping or fallback, never silently erasing attribute 11.
        assert!(
            clamp_cooperative_grid_for_cluster([24, 1, 1], 8, Some([4, 1, 1]), Some([6, 1, 1]))
                .is_err()
        );

        let mut cluster_val = [0u64; 8];
        cluster_val[0] = 4u64 | (1u64 << 32);
        cluster_val[1] = 1u64;
        let cluster_attr = BoundKernelAttribute {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            value: cluster_val,
            cluster: Some(([4, 1, 1], 4)),
            meta: RecordedAttributeMeta::default(),
        };
        let mut coop_val = [0u64; 8];
        coop_val[0] = 1;
        let coop_attr = BoundKernelAttribute {
            id: 2,
            value: coop_val,
            cluster: None,
            meta: RecordedAttributeMeta::default(),
        };
        let count_partition = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        let ctx = KernelNodeAttributeContext {
            graph_name: "decode",
            partition_sms: Some(40),
            partition: count_partition,
            compile_time_cluster: None,
        };

        for order in [
            [
                BoundKernelAttribute {
                    id: cluster_attr.id,
                    value: cluster_attr.value,
                    cluster: cluster_attr.cluster,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: coop_attr.cluster,
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            [
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: coop_attr.cluster,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: cluster_attr.id,
                    value: cluster_attr.value,
                    cluster: cluster_attr.cluster,
                    meta: RecordedAttributeMeta::default(),
                },
            ],
        ] {
            let mut params = KernelParams {
                function: null_mut(),
                grid: [48, 1, 1],
                block: [128, 1, 1],
                shared: 0,
                arguments: null_mut(),
                extra: null_mut(),
                kernel: null_mut(),
                context: null_mut(),
            };
            let mut probed_grid = None;
            let confirmed = apply_count_split_kernel_node_attributes(
                ctx,
                &order,
                &mut params,
                |_id, _val| 0,
                |p, _too_large, reg, pref, active_cap| {
                    let cap = active_cap.map_or(42, |c| 42u64.min(c));
                    p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                    Ok(true)
                },
                |_attr, _status| Ok(()),
                |grid, _attr, _extra, _qp| {
                    probed_grid = Some(grid);
                    ClusterSupportProbe {
                        max_potential_cluster: ClusterQueryResult::Ok(4),
                        max_active_clusters: ClusterQueryResult::Ok(10),
                    }
                },
            )
            .unwrap();
            assert_eq!(confirmed, 4);
            assert_eq!(params.grid, [40, 1, 1]);
            assert_eq!(
                probed_grid,
                Some([40, 1, 1]),
                "occupancy probe must inspect final clamped grid in both attribute orders"
            );
        }

        // Non-divisible grid against cluster dimensions fails closed before probing.
        let mut bad_params = KernelParams {
            function: null_mut(),
            grid: [42, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let err = apply_count_split_kernel_node_attributes(
            ctx,
            &[cluster_attr],
            &mut bad_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| unreachable!("must fail divisibility before probing"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("not divisible by cluster dimensions"), "{err}");

        // Cooperative grid that already fits capacity (42 <= 100) must NOT be silently shrunk
        // to 40; it must stay 42 and fail divisibility validation.
        assert_eq!(
            clamp_cooperative_grid_for_cluster([42, 1, 1], 100, Some([4, 1, 1]), None).unwrap(),
            [42, 1, 1]
        );
        let mut coop_bad_params = KernelParams {
            function: null_mut(),
            grid: [42, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let coop_div_err = apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut coop_bad_params,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                let cap = active_cap.map_or(100, |c| 100u64.min(c));
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| {
                unreachable!("malformed grid must fail divisibility before probing")
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            coop_div_err.contains("not divisible by cluster dimensions"),
            "{coop_div_err}"
        );

        // Cooperative clustered launch requires ALL final grid clusters to be co-resident (40 CTAs
        // / 4 CTAs per cluster = 10 clusters); if post-clamp residency drops to active_clusters=1,
        // Step 3 must still fail closed.
        let mut coop_low_active_params = KernelParams {
            function: null_mut(),
            grid: [48, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let low_active_err = apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut coop_low_active_params,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                let cap = active_cap.map_or(42, |c| 42u64.min(c));
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(4),
                max_active_clusters: ClusterQueryResult::Ok(if grid == [48, 1, 1] {
                    10
                } else {
                    1
                }),
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            low_active_err.contains("requires 10 co-resident cluster(s)"),
            "{low_active_err}"
        );

        // Preferred cluster dimension (attribute 11, width 8) with regular cluster dimension
        // (attribute 4, width 4):
        // (a) When capacity=46 fits preferred width 8, clamp rounds to 40 (distinguishing width 8
        // from width 4 -> 44), installs attribute 4 BEFORE attribute 11, and succeeds when
        // max_potential=4 (since attribute 11 is an optional CUDA preference).
        let mut pref_val = [0u64; 8];
        pref_val[0] = 8u64 | (1u64 << 32);
        pref_val[1] = 1u64;
        let mut pref_params = KernelParams {
            function: null_mut(),
            grid: [48, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let mut applied_ids = Vec::new();
        apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                    value: pref_val,
                    cluster: Some(([8, 1, 1], 8)),
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut pref_params,
            |id, _val| {
                applied_ids.push(id);
                0
            },
            |p, _too_large, reg, pref, active_cap| {
                let cap = active_cap.map_or(46, |c| 46u64.min(c));
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |grid, attr, _extra, qp| {
                if qp {
                    assert_eq!(grid, [40, 1, 1]);
                } else {
                    assert_eq!(grid, [48, 1, 1]);
                }
                assert_eq!(
                    attr.map(|a| a.id),
                    Some(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)
                );
                ClusterSupportProbe {
                    max_potential_cluster: ClusterQueryResult::Ok(4),
                    max_active_clusters: ClusterQueryResult::Ok(12),
                }
            },
        )
        .unwrap();
        assert_eq!(pref_params.grid, [40, 1, 1]);
        let pos_4 = applied_ids
            .iter()
            .position(|&id| id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)
            .unwrap();
        let pos_11 = applied_ids
            .iter()
            .position(|&id| id == CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION)
            .unwrap();
        assert!(
            pos_4 < pos_11,
            "regular cluster attribute 4 must be installed before preferred attribute 11: {applied_ids:?}"
        );

        // (b) When capacity=6 cannot fit even one preferred cluster (8), fail closed rather than
        // silently omitting attribute 11 before CUDA can validate `__launch_bounds__`.
        let mut pref_tight_params = KernelParams {
            function: null_mut(),
            grid: [8, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        assert!(
            apply_count_split_kernel_node_attributes(
                ctx,
                &[
                    BoundKernelAttribute {
                        id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                        value: pref_val,
                        cluster: Some(([8, 1, 1], 8)),
                        meta: RecordedAttributeMeta::default(),
                    },
                    BoundKernelAttribute {
                        id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        value: cluster_val,
                        cluster: Some(([4, 1, 1], 4)),
                        meta: RecordedAttributeMeta::default(),
                    },
                    BoundKernelAttribute {
                        id: coop_attr.id,
                        value: coop_attr.value,
                        cluster: None,
                        meta: RecordedAttributeMeta::default(),
                    },
                ],
                &mut pref_tight_params,
                |_id, _val| 0,
                |p, _too_large, reg, pref, active_cap| {
                    let cap = active_cap.map_or(6, |c| 6u64.min(c));
                    p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                    Ok(true)
                },
                |_attr, _status| Ok(()),
                |_grid, _attr, _extra, qp| {
                    assert!(
                        !qp,
                        "pre-clamp active cluster query must not probe potential width before clamp fails closed"
                    );
                    ClusterSupportProbe {
                        max_potential_cluster: ClusterQueryResult::NotQueried,
                        max_active_clusters: ClusterQueryResult::Ok(10),
                    }
                },
            )
            .is_err()
        );

        // Recorded grid [42, 1, 1] with regular cluster [4, 1, 1] and capacity 40 must fail
        // recorded-grid divisibility BEFORE cooperative clamping could shrink it to [40, 1, 1].
        let mut bad_recorded_grid_params = KernelParams {
            function: null_mut(),
            grid: [42, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let bad_recorded_err = apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut bad_recorded_grid_params,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                let cap = active_cap.map_or(40, |c| 40u64.min(c));
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| {
                unreachable!("invalid recorded grid must reject before clamping or probing")
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_recorded_err.contains("not divisible by cluster dimensions"),
            "{bad_recorded_err}"
        );

        // Preferred attribute 11 WITHOUT any regular cluster dimension is ineffective in CUDA and
        // must neither shrink nor reject the grid.
        let mut pref_only_params = KernelParams {
            function: null_mut(),
            grid: [42, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        apply_count_split_kernel_node_attributes(
            ctx,
            &[BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                value: pref_val,
                cluster: Some(([8, 1, 1], 8)),
                meta: RecordedAttributeMeta::default(),
            }],
            &mut pref_only_params,
            |_id, _val| 0,
            |_p, _too_large, reg, pref, active_cap| {
                assert!(reg.is_none() && pref.is_none() && active_cap.is_none());
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| {
                unreachable!("ineffective preferred attribute must not probe")
            },
        )
        .unwrap();
        assert_eq!(pref_only_params.grid, [42, 1, 1]);

        // Invalid preferred cluster dimension (6 is not a multiple of regular 4) must be rejected
        // even when capacity (6) would otherwise fall back to regular 4 and omit attribute 11.
        let mut bad_pref_bytes = [0u8; 64];
        bad_pref_bytes[0..4].copy_from_slice(&6u32.to_ne_bytes());
        bad_pref_bytes[4..8].copy_from_slice(&1u32.to_ne_bytes());
        bad_pref_bytes[8..12].copy_from_slice(&1u32.to_ne_bytes());
        let bad_pref_decoded = preferred_cluster_dims_from_bytes(&bad_pref_bytes).unwrap();
        let mut bad_pref_val = [0u64; 8];
        bad_pref_val[0] = 6u64 | (1u64 << 32);
        bad_pref_val[1] = 1u64;
        let mut bad_pref_params = KernelParams {
            function: null_mut(),
            grid: [24, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let bad_pref_err = apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                    value: bad_pref_val,
                    cluster: bad_pref_decoded,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut bad_pref_params,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                let cap = active_cap.map_or(6, |c| 6u64.min(c));
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| {
                unreachable!("invalid preferred dim must reject before probing")
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_pref_err.contains("must match regular cluster Z"),
            "{bad_pref_err}"
        );

        // CUDA preferredClusterDim contract: Z must equal regular Z (not merely be a multiple).
        let mut z_mismatch_bytes = [0u8; 64];
        z_mismatch_bytes[0..4].copy_from_slice(&4u32.to_ne_bytes());
        z_mismatch_bytes[4..8].copy_from_slice(&1u32.to_ne_bytes());
        z_mismatch_bytes[8..12].copy_from_slice(&2u32.to_ne_bytes());
        let z_mismatch_dims = preferred_cluster_dims_from_bytes(&z_mismatch_bytes)
            .unwrap()
            .unwrap()
            .0;
        assert!(
            clamp_cooperative_grid_for_cluster(
                [4, 1, 4],
                4,
                Some([4, 1, 1]),
                Some(z_mismatch_dims),
            )
            .is_err()
        );
        // Raw preferred bytes with a partial zero ([8, 0, 1]) must fail decoding rather than
        // normalizing 0 -> 1.
        let mut partial_zero_bytes = [0u8; 64];
        partial_zero_bytes[0..4].copy_from_slice(&8u32.to_ne_bytes());
        partial_zero_bytes[4..8].copy_from_slice(&0u32.to_ne_bytes());
        partial_zero_bytes[8..12].copy_from_slice(&1u32.to_ne_bytes());
        assert!(preferred_cluster_dims_from_bytes(&partial_zero_bytes).is_err());
        let mut reg_partial_zero_bytes = [0u8; 64];
        reg_partial_zero_bytes[0..4].copy_from_slice(&4u32.to_ne_bytes());
        reg_partial_zero_bytes[4..8].copy_from_slice(&0u32.to_ne_bytes());
        reg_partial_zero_bytes[8..12].copy_from_slice(&1u32.to_ne_bytes());
        assert!(cluster_dims_from_bytes(&reg_partial_zero_bytes).is_err());

        // Recorded grid [12, 1, 1] is not divisible by preferred [8, 1, 1]; must fail closed
        // BEFORE cooperative clamping at capacity 4 could fall back and omit attribute 11.
        let mut bad_grid_pref_params = KernelParams {
            function: null_mut(),
            grid: [12, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let mut pref8_bytes = [0u8; 64];
        pref8_bytes[0..4].copy_from_slice(&8u32.to_ne_bytes());
        pref8_bytes[4..8].copy_from_slice(&1u32.to_ne_bytes());
        pref8_bytes[8..12].copy_from_slice(&1u32.to_ne_bytes());
        let pref8_decoded = preferred_cluster_dims_from_bytes(&pref8_bytes).unwrap();
        let bad_grid_pref_err = apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                    value: pref_val,
                    cluster: pref8_decoded,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: coop_attr.id,
                    value: coop_attr.value,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut bad_grid_pref_params,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                let cap = active_cap.map_or(4, |c| 4u64.min(c));
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| {
                unreachable!("non-dividing recorded preferred grid must fail before probing")
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_grid_pref_err.contains("not divisible by cluster dimensions"),
            "{bad_grid_pref_err}"
        );

        // Cooperative residency check runs even when cluster_size (2) <= alignment (2):
        // (a) 40-CTA cooperative grid with cluster [2,1,1] needs 20 active clusters (19 fails, 20
        // passes), whereas the same non-cooperative grid skips the probe.
        let mut reg2_val = [0u64; 8];
        reg2_val[0] = 2u64 | (1u64 << 32);
        reg2_val[1] = 1u64;
        let mut coop_align_params = KernelParams {
            function: null_mut(),
            grid: [40, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let coop_align_attrs = [
            BoundKernelAttribute {
                id: coop_attr.id,
                value: coop_attr.value,
                cluster: None,
                meta: RecordedAttributeMeta::default(),
            },
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                value: reg2_val,
                cluster: Some(([2, 1, 1], 2)),
                meta: RecordedAttributeMeta::default(),
            },
        ];
        let err_19 = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_align_attrs,
            &mut coop_align_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(2),
                max_active_clusters: ClusterQueryResult::Ok(19),
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_19.contains("requires 20 co-resident cluster(s)"),
            "{err_19}"
        );
        let missing_coop_err = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_align_attrs,
            &mut coop_align_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::MissingSymbol,
                max_active_clusters: ClusterQueryResult::MissingSymbol,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            missing_coop_err.contains("requires 20 co-resident cluster(s)"),
            "{missing_coop_err}"
        );
        assert!(
            !missing_coop_err.contains("exceeds compute partition co-scheduled alignment"),
            "{missing_coop_err}"
        );
        apply_count_split_kernel_node_attributes(
            ctx,
            &coop_align_attrs,
            &mut coop_align_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(2),
                max_active_clusters: ClusterQueryResult::Ok(20),
            },
        )
        .unwrap();

        // (b) 1-cluster cooperative grid [2,1,1] with alignment 2 still runs residency check:
        // active=0 rejects, active=1 passes.
        let mut one_cluster_params = KernelParams {
            function: null_mut(),
            grid: [2, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let err_zero = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_align_attrs,
            &mut one_cluster_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(2),
                max_active_clusters: ClusterQueryResult::Ok(0),
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_zero.contains("requires 1 co-resident cluster(s)"),
            "{err_zero}"
        );
        apply_count_split_kernel_node_attributes(
            ctx,
            &coop_align_attrs,
            &mut one_cluster_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(2),
                max_active_clusters: ClusterQueryResult::Ok(1),
            },
        )
        .unwrap();

        // Same grid non-cooperative with cluster_size 2 <= alignment 2 skips residency probe.
        apply_count_split_kernel_node_attributes(
            ctx,
            &[BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                value: reg2_val,
                cluster: Some(([2, 1, 1], 2)),
                meta: RecordedAttributeMeta::default(),
            }],
            &mut coop_align_params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| {
                unreachable!("non-cooperative cluster <= alignment needs no probe")
            },
        )
        .unwrap();
    }

    #[test]
    fn mixed_graph_probes_compile_time_cluster_kernel_independently() {
        // Mixed-zero required cluster dimensions [4, 0, 1] must be rejected per CUDA contract,
        // while [0, 0, 0] yields None and [4, 1, 1] yields Some(([4, 1, 1], 4)).
        assert_eq!(resolve_required_cluster_dims_with(|_| Ok(0)).unwrap(), None);
        assert_eq!(
            resolve_required_cluster_dims_with(|attr| Ok(match attr {
                CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH => 4,
                _ => 1,
            }))
            .unwrap(),
            Some(([4, 1, 1], 4))
        );
        let mixed_zero_err = resolve_required_cluster_dims_with(|attr| {
            Ok(match attr {
                CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH => 4,
                CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT => 0,
                _ => 1,
            })
        })
        .unwrap_err()
        .to_string();
        assert!(
            mixed_zero_err.contains("partially zero required cluster dimensions"),
            "{mixed_zero_err}"
        );

        let count_ctx = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        let mut cluster_val = [0u64; 8];
        cluster_val[0] = 4u64 | (1u64 << 32);
        cluster_val[1] = 1u64;

        let mut cache: HashMap<usize, Option<([u32; 3], u32)>> = HashMap::new();
        let func_a_attrs = [BoundKernelAttribute {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            value: cluster_val,
            cluster: Some(([4, 1, 1], 4)),
            meta: RecordedAttributeMeta::default(),
        }];
        let ct_a = resolve_cached_required_cluster_dims(&mut cache, 0x1001, &func_a_attrs, || {
            unreachable!("explicit attribute 4 skips function attribute query")
        })
        .unwrap();
        assert_eq!(ct_a, None);

        let mut params_a = KernelParams {
            function: null_mut(),
            grid: [40, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let ctx_a = KernelNodeAttributeContext {
            graph_name: "mixed",
            partition_sms: Some(40),
            partition: count_ctx,
            compile_time_cluster: ct_a,
        };
        let confirmed_a = apply_count_split_kernel_node_attributes(
            ctx_a,
            &func_a_attrs,
            &mut params_a,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, attr, _extra, _qp| {
                assert!(attr.is_some());
                ClusterSupportProbe {
                    max_potential_cluster: ClusterQueryResult::Ok(4),
                    max_active_clusters: ClusterQueryResult::Ok(10),
                }
            },
        )
        .unwrap();
        assert_eq!(confirmed_a, 4);

        let mut func_b_queries = 0usize;
        let ct_b = resolve_cached_required_cluster_dims(&mut cache, 0x2002, &[], || {
            func_b_queries += 1;
            resolve_required_cluster_dims_with(|attr| {
                Ok(match attr {
                    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH => 4,
                    _ => 1,
                })
            })
        })
        .unwrap();
        assert_eq!(ct_b, Some(([4, 1, 1], 4)));
        assert_eq!(func_b_queries, 1);
        let ct_b_cached = resolve_cached_required_cluster_dims(&mut cache, 0x2002, &[], || {
            unreachable!("second lookup for same function must use cache")
        })
        .unwrap();
        assert_eq!(ct_b_cached, ct_b);

        let mut params_b = KernelParams {
            function: null_mut(),
            grid: [40, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let ctx_b = KernelNodeAttributeContext {
            graph_name: "mixed",
            partition_sms: Some(40),
            partition: count_ctx,
            compile_time_cluster: ct_b,
        };
        let mut node_b_probed = false;
        let err_b = apply_count_split_kernel_node_attributes(
            ctx_b,
            &[],
            &mut params_b,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |_grid, attr, _extra, _qp| {
                node_b_probed = true;
                assert_eq!(attr, None);
                ClusterSupportProbe {
                    max_potential_cluster: ClusterQueryResult::Ok(2),
                    max_active_clusters: ClusterQueryResult::Ok(1),
                }
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            node_b_probed,
            "compile-time clustered kernel must be probed"
        );
        assert!(
            err_b.contains("maximum potential cluster size 2"),
            "{err_b}"
        );
        assert!(err_b.contains("--lossless-kv-compression cpu"), "{err_b}");
    }

    #[test]
    fn occupancy_queries_forward_carveout_and_other_occupancy_attributes() {
        use std::sync::Mutex;

        type ProbeCall = (i32, Vec<(i32, [u64; 8])>);
        static CAPTURED: Mutex<Vec<ProbeCall>> = Mutex::new(Vec::new());
        unsafe extern "C" fn record_potential(
            out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            let cfg = unsafe { &*cfg };
            let attrs = if cfg.num_attrs == 0 || cfg.attrs.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(cfg.attrs, cfg.num_attrs as usize) }
                    .iter()
                    .map(|a| (a.id, a.value))
                    .collect()
            };
            CAPTURED.lock().unwrap().push((0, attrs));
            unsafe { *out = 4 };
            0
        }
        unsafe extern "C" fn record_active(
            out: *mut i32,
            _func: Handle,
            cfg: *const driver::LaunchConfig,
        ) -> i32 {
            let cfg = unsafe { &*cfg };
            let attrs = if cfg.num_attrs == 0 || cfg.attrs.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(cfg.attrs, cfg.num_attrs as usize) }
                    .iter()
                    .map(|a| (a.id, a.value))
                    .collect()
            };
            CAPTURED.lock().unwrap().push((1, attrs));
            unsafe { *out = 20 };
            0
        }

        let mut carveout_val = [0u64; 8];
        carveout_val[0] = 75;
        carveout_val[7] = 0x55aa_1234_5678_9abc;
        let mut priority_val = [0u64; 8];
        priority_val[0] = 1;
        let mut cluster_val = [0u64; 8];
        cluster_val[0] = 4u64 | (1u64 << 32);
        cluster_val[1] = 1u64;

        let ctx = KernelNodeAttributeContext {
            graph_name: "decode",
            partition_sms: Some(40),
            partition: PartitionClusterContext {
                avail_sms: 40,
                compute_coscheduled: Some(2),
                structured_split: false,
                codec_hint: persistent_worker::CPU_CODEC_HINT,
            },
            compile_time_cluster: None,
        };
        let mut params = KernelParams {
            function: null_mut(),
            grid: [40, 1, 1],
            block: [128, 1, 1],
            shared: 49152,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };

        CAPTURED.lock().unwrap().clear();
        let confirmed = apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    value: carveout_val,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: 8, // CU_LAUNCH_ATTRIBUTE_PRIORITY (not occupancy-relevant)
                    value: priority_val,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: cluster_val,
                    cluster: Some(([4, 1, 1], 4)),
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |grid, cluster_attr, extra_attrs, query_potential| unsafe {
                query_cluster_support_with(
                    Some(record_potential),
                    Some(record_active),
                    null_mut(),
                    ClusterLaunchShape {
                        grid,
                        block: [128, 1, 1],
                        shared: 49152,
                        stream: 0x1234usize as Handle,
                        cluster_attr,
                        extra_attrs,
                        query_potential,
                    },
                )
            },
        )
        .unwrap();
        assert_eq!(confirmed, 4);
        assert_eq!(
            *CAPTURED.lock().unwrap(),
            vec![
                (
                    0,
                    vec![(
                        CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        carveout_val
                    )]
                ),
                (
                    1,
                    vec![
                        (
                            CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                            carveout_val
                        ),
                        (CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, cluster_val),
                    ],
                ),
            ]
        );

        // Cooperative launch with cluster_size (2) <= alignment (2) skips the unnecessary
        // cuOccupancyMaxPotentialClusterSize query and issues only cuOccupancyMaxActiveClusters.
        let mut coop_val = [0u64; 8];
        coop_val[0] = 1;
        let mut reg2_val = [0u64; 8];
        reg2_val[0] = 2u64 | (1u64 << 32);
        reg2_val[1] = 1u64;
        CAPTURED.lock().unwrap().clear();
        apply_count_split_kernel_node_attributes(
            ctx,
            &[
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                    value: coop_val,
                    cluster: None,
                    meta: RecordedAttributeMeta::default(),
                },
                BoundKernelAttribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: reg2_val,
                    cluster: Some(([2, 1, 1], 2)),
                    meta: RecordedAttributeMeta::default(),
                },
            ],
            &mut params,
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref, _active_cap| Ok(false),
            |_attr, _status| Ok(()),
            |grid, cluster_attr, extra_attrs, query_potential| unsafe {
                assert!(!query_potential);
                query_cluster_support_with(
                    Some(record_potential),
                    Some(record_active),
                    null_mut(),
                    ClusterLaunchShape {
                        grid,
                        block: [128, 1, 1],
                        shared: 49152,
                        stream: 0x1234usize as Handle,
                        cluster_attr,
                        extra_attrs,
                        query_potential,
                    },
                )
            },
        )
        .unwrap();
        assert_eq!(
            *CAPTURED.lock().unwrap(),
            vec![(
                1,
                vec![
                    (CU_LAUNCH_ATTRIBUTE_COOPERATIVE, coop_val),
                    (CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, reg2_val),
                ],
            )]
        );
    }

    #[test]
    fn count_split_cooperative_clamping_respects_active_cluster_capacity() {
        let count_ctx = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        let ctx = KernelNodeAttributeContext {
            graph_name: "decode",
            partition_sms: Some(40),
            partition: count_ctx,
            compile_time_cluster: None,
        };
        let mut coop_val = [0u64; 8];
        coop_val[0] = 1;
        let mut reg4_val = [0u64; 8];
        reg4_val[0] = 4u64 | (1u64 << 32);
        reg4_val[1] = 1u64;
        let mut pref8_val = [0u64; 8];
        pref8_val[0] = 8u64 | (1u64 << 32);
        pref8_val[1] = 1u64;
        let mk_params = |grid: [u32; 3]| KernelParams {
            function: null_mut(),
            grid,
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let coop_reg4_attrs = [
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                value: coop_val,
                cluster: None,
                meta: RecordedAttributeMeta::default(),
            },
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                value: reg4_val,
                cluster: Some(([4, 1, 1], 4)),
                meta: RecordedAttributeMeta::default(),
            },
        ];

        // 1. Analytic blocks_per_sm * partition_sms = 80 CTAs (20 clusters), but driver active
        // cluster capacity is 16 (64 CTAs): [4, 46, 1] must clamp to [4, 16, 1] and pass.
        let mut params_a = mk_params([4, 46, 1]);
        let confirmed_a = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_reg4_attrs,
            &mut params_a,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                assert_eq!(active_cap, Some(64));
                let cap = 80u64.min(active_cap.unwrap());
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(4),
                max_active_clusters: ClusterQueryResult::Ok(16),
            },
        )
        .unwrap();
        assert_eq!(confirmed_a, 4);
        assert_eq!(params_a.grid, [4, 16, 1]);

        // 2. Recorded grid [36, 1, 1] already fits analytic capacity (40 CTAs), but driver active
        // cluster capacity is 8 (32 CTAs): must clamp to [32, 1, 1] rather than failing residency.
        let mut params_b = mk_params([36, 1, 1]);
        let confirmed_b = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_reg4_attrs,
            &mut params_b,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                assert_eq!(active_cap, Some(32));
                let cap = 40u64.min(active_cap.unwrap());
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(4),
                max_active_clusters: ClusterQueryResult::Ok(8),
            },
        )
        .unwrap();
        assert_eq!(confirmed_b, 4);
        assert_eq!(params_b.grid, [32, 1, 1]);

        // 3. Preferred cluster [8, 1, 1] with regular [4, 1, 1] and active_clusters = 15 (60 CTAs):
        // rounds down to 56 (divisible by preferred 8 AND <= 15 regular clusters) and succeeds.
        let coop_reg4_pref8_attrs = [
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                value: coop_val,
                cluster: None,
                meta: RecordedAttributeMeta::default(),
            },
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                value: reg4_val,
                cluster: Some(([4, 1, 1], 4)),
                meta: RecordedAttributeMeta::default(),
            },
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                value: pref8_val,
                cluster: Some(([8, 1, 1], 8)),
                meta: RecordedAttributeMeta::default(),
            },
        ];
        let mut params_c = mk_params([64, 1, 1]);
        apply_count_split_kernel_node_attributes(
            ctx,
            &coop_reg4_pref8_attrs,
            &mut params_c,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                assert_eq!(active_cap, Some(60));
                let cap = 80u64.min(active_cap.unwrap());
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(4),
                max_active_clusters: ClusterQueryResult::Ok(15),
            },
        )
        .unwrap();
        assert_eq!(params_c.grid, [56, 1, 1]);

        // 4. Active-cluster cap (1 * 4 = 4 CTAs) below preferred cluster width (8) fails closed
        // even when analytic capacity is 80 CTAs.
        let mut params_d = mk_params([16, 1, 1]);
        let pref_cap_err = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_reg4_pref8_attrs,
            &mut params_d,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                assert_eq!(active_cap, Some(4));
                let cap = 80u64.min(active_cap.unwrap());
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(4),
                max_active_clusters: ClusterQueryResult::Ok(1),
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            pref_cap_err.contains("cannot fit one cluster ([8, 1, 1]) within 4 resident CTAs"),
            "{pref_cap_err}"
        );

        // 5. Active-cluster cap (1 * 4 = 4 CTAs) smaller than non-clamped plane (8 CTAs in
        // [8, 8, 1]) fails closed cleanly.
        let mut params_e = mk_params([8, 8, 1]);
        let plane_err = apply_count_split_kernel_node_attributes(
            ctx,
            &coop_reg4_attrs,
            &mut params_e,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                assert_eq!(active_cap, Some(4));
                let cap = 80u64.min(active_cap.unwrap());
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, _attr, _extra, _qp| ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(4),
                max_active_clusters: ClusterQueryResult::Ok(1),
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            plane_err.contains("cannot fit 4 resident CTAs"),
            "{plane_err}"
        );

        // 6. Compile-time __cluster_dims__ ([4, 1, 1], no explicit attribute 4) cooperative kernel
        // also respects active_clusters = 8 (32 CTAs), clamping [36, 1, 1] -> [32, 1, 1].
        let ct_ctx = KernelNodeAttributeContext {
            graph_name: "decode",
            partition_sms: Some(40),
            partition: count_ctx,
            compile_time_cluster: Some(([4, 1, 1], 4)),
        };
        let mut params_f = mk_params([36, 1, 1]);
        let confirmed_f = apply_count_split_kernel_node_attributes(
            ct_ctx,
            &[BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                value: coop_val,
                cluster: None,
                meta: RecordedAttributeMeta::default(),
            }],
            &mut params_f,
            |_id, _val| 0,
            |p, _too_large, reg, pref, active_cap| {
                assert_eq!(active_cap, Some(32));
                let cap = 40u64.min(active_cap.unwrap());
                p.grid = clamp_cooperative_grid_for_cluster(p.grid, cap, reg, pref)?;
                Ok(true)
            },
            |_attr, _status| Ok(()),
            |_grid, attr, _extra, _qp| {
                assert_eq!(attr, None);
                ClusterSupportProbe {
                    max_potential_cluster: ClusterQueryResult::Ok(4),
                    max_active_clusters: ClusterQueryResult::Ok(8),
                }
            },
        )
        .unwrap();
        assert_eq!(confirmed_f, 4);
        assert_eq!(params_f.grid, [32, 1, 1]);
    }

    #[test]
    fn count_split_fixed_cooperative_grid_fails_closed_under_active_cluster_cap() {
        let err = plan_cooperative_grid_for_cluster(
            [48, 1, 1],
            48,
            Some(40),
            CooperativeGridPolicy::Fixed,
            false,
            "decode",
            "triton_coop_cluster4",
            1,
            48,
            persistent_worker::CPU_CODEC_HINT,
            Some([4, 1, 1]),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("fixed-grid cooperative kernel")
                && err.contains("40 active-cluster CTAs")
                && err.contains("--lossless-kv-compression cpu"),
            "unexpected error: {err}"
        );

        let clamped = plan_cooperative_grid_for_cluster(
            [48, 1, 1],
            48,
            Some(40),
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "decode",
            "triton_coop_cluster4",
            1,
            48,
            persistent_worker::CPU_CODEC_HINT,
            Some([4, 1, 1]),
            None,
        )
        .unwrap();
        assert_eq!(clamped, Some([40, 1, 1]));

        let err_720 = plan_cooperative_grid_for_cluster(
            [40, 1, 1],
            48,
            Some(40),
            CooperativeGridPolicy::Fixed,
            true,
            "decode",
            "triton_coop_cluster4",
            1,
            48,
            persistent_worker::CPU_CODEC_HINT,
            Some([4, 1, 1]),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_720.contains("CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE"),
            "unexpected 720 error: {err_720}"
        );

        // Clampable policy receiving driver 720 despite estimated capacity >= grid fails
        // explicitly instead of emitting a no-op grid update.
        let err_720_clamp = plan_cooperative_grid_for_cluster(
            [40, 1, 1],
            48,
            Some(40),
            CooperativeGridPolicy::ClampLargestAxis,
            true,
            "decode",
            "triton_coop_cluster4",
            1,
            48,
            persistent_worker::CPU_CODEC_HINT,
            Some([4, 1, 1]),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_720_clamp.contains("CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE")
                && err_720_clamp.contains("estimated resident capacity 40"),
            "unexpected clampable 720 error: {err_720_clamp}"
        );
    }

    #[test]
    fn ordered_unpartitioned_cooperative_clamps_proactively_and_preserves_cluster_multiple() {
        let mut coop_bytes = vec![0u8; 64];
        coop_bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
        let coop_attr = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
            value: Blob {
                data: coop_bytes,
                relocations: vec![],
            },
        };
        let mut cluster_bytes = vec![0u8; 64];
        cluster_bytes[0..4].copy_from_slice(&4u32.to_le_bytes());
        cluster_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        cluster_bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        let cluster_attr = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            value: Blob {
                data: cluster_bytes,
                relocations: vec![],
            },
        };

        // 1. Unpartitioned 40-SM device with deferred driver check (status == 0) proactively
        //    clamps a 96-CTA (48-SM) cooperative kernel down to 80 CTAs.
        let ctx_40 = OrderedKernelAttributeContext {
            graph_name: "prefill4096",
            partition_cluster: None,
            avail_sms: 40,
            scope: "device",
            effective_hint: "",
        };
        let mut params_40 = KernelParams {
            function: null_mut(),
            grid: [96, 1, 1],
            block: [128, 1, 1],
            shared: 41472,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let mut applied_grid = None;
        apply_ordered_kernel_node_attributes(
            ctx_40,
            std::iter::once(&coop_attr),
            &mut params_40,
            |blob| Ok(blob.data.clone()),
            |_id, _val| 0,
            |p, too_large, reg, pref| {
                assert!(!too_large);
                assert_eq!(reg, None);
                assert_eq!(pref, None);
                if let Some(clamped) = plan_cooperative_grid_for_cluster(
                    p.grid,
                    80,
                    None,
                    CooperativeGridPolicy::ClampLargestAxis,
                    too_large,
                    "prefill4096",
                    "pc_combine_down",
                    2,
                    40,
                    "",
                    reg,
                    pref,
                )? {
                    p.grid = clamped;
                    return Ok(true);
                }
                Ok(false)
            },
            |p| {
                applied_grid = Some(p.grid);
                Ok(())
            },
            |_attr, status| {
                assert_eq!(status, 0);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(params_40.grid, [80, 1, 1]);
        assert_eq!(applied_grid, Some([80, 1, 1]));

        // 2. Unpartitioned clustered cooperative kernel clamps to a cluster multiple (48 -> 40 on
        //    42 SMs with cluster [4, 1, 1]) regardless of attribute order.
        let ctx_42 = OrderedKernelAttributeContext {
            graph_name: "decode",
            partition_cluster: None,
            avail_sms: 42,
            scope: "device",
            effective_hint: "",
        };
        for order in [[&coop_attr, &cluster_attr], [&cluster_attr, &coop_attr]] {
            let mut params = KernelParams {
                function: null_mut(),
                grid: [48, 1, 1],
                block: [128, 1, 1],
                shared: 0,
                arguments: null_mut(),
                extra: null_mut(),
                kernel: null_mut(),
                context: null_mut(),
            };
            apply_ordered_kernel_node_attributes(
                ctx_42,
                order,
                &mut params,
                |blob| Ok(blob.data.clone()),
                |_id, _val| 0,
                |p, too_large, reg, pref| {
                    assert_eq!(reg, Some([4, 1, 1]));
                    assert_eq!(pref, None);
                    if let Some(clamped) = plan_cooperative_grid_for_cluster(
                        p.grid,
                        42,
                        None,
                        CooperativeGridPolicy::ClampLargestAxis,
                        too_large,
                        "decode",
                        "clustered_coop",
                        1,
                        42,
                        "",
                        reg,
                        pref,
                    )? {
                        p.grid = clamped;
                        return Ok(true);
                    }
                    Ok(false)
                },
                |_p| Ok(()),
                |_attr, status| {
                    assert_eq!(status, 0);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(params.grid, [40, 1, 1]);
        }

        // 3. Recorded grid [42, 1, 1] with regular cluster [4, 1, 1] and capacity 40 must fail
        //    recorded-grid divisibility BEFORE cooperative clamping could shrink it to [40, 1, 1].
        let mut bad_reg_params = KernelParams {
            function: null_mut(),
            grid: [42, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let bad_reg_err = apply_ordered_kernel_node_attributes(
            ctx_40,
            [&coop_attr, &cluster_attr],
            &mut bad_reg_params,
            |blob| Ok(blob.data.clone()),
            |_id, _val| unreachable!("invalid recorded grid must fail before setting attributes"),
            |_p, _too_large, _reg, _pref| {
                unreachable!("invalid recorded grid must fail before cooperative clamping")
            },
            |_p| unreachable!("invalid recorded grid must not apply clamped params"),
            |_attr, _status| unreachable!("invalid recorded grid must fail before status check"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_reg_err.contains("not divisible by cluster dimensions"),
            "{bad_reg_err}"
        );

        // 4. Recorded grid [12, 1, 1] with regular [4, 1, 1] and preferred [8, 1, 1] must fail
        //    recorded-grid preferred divisibility BEFORE cooperative clamping at capacity 8 could
        //    shrink it to [8, 1, 1].
        let mut pref8_bytes = vec![0u8; 64];
        pref8_bytes[0..4].copy_from_slice(&8u32.to_le_bytes());
        pref8_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        pref8_bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        let pref8_attr = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
            value: Blob {
                data: pref8_bytes,
                relocations: vec![],
            },
        };
        let mut bad_pref_params = KernelParams {
            function: null_mut(),
            grid: [12, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let bad_pref_err = apply_ordered_kernel_node_attributes(
            ctx_40,
            [&coop_attr, &cluster_attr, &pref8_attr],
            &mut bad_pref_params,
            |blob| Ok(blob.data.clone()),
            |_id, _val| unreachable!("invalid preferred grid must fail before setting attributes"),
            |_p, _too_large, _reg, _pref| {
                unreachable!("invalid preferred grid must fail before cooperative clamping")
            },
            |_p| unreachable!("invalid preferred grid must not apply clamped params"),
            |_attr, _status| unreachable!("invalid preferred grid must fail before status check"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_pref_err.contains("not divisible by cluster dimensions"),
            "{bad_pref_err}"
        );

        // 5. Preferred attribute [6, 1, 1] not a multiple of regular [4, 1, 1] fails closed
        //    before clamping even when grid [24, 1, 1] is divisible by both.
        let mut pref6_bytes = vec![0u8; 64];
        pref6_bytes[0..4].copy_from_slice(&6u32.to_le_bytes());
        pref6_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        pref6_bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        let pref6_attr = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
            value: Blob {
                data: pref6_bytes,
                relocations: vec![],
            },
        };
        let mut bad_mult_params = KernelParams {
            function: null_mut(),
            grid: [24, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let bad_mult_err = apply_ordered_kernel_node_attributes(
            ctx_40,
            [&coop_attr, &cluster_attr, &pref6_attr],
            &mut bad_mult_params,
            |blob| Ok(blob.data.clone()),
            |_id, _val| unreachable!("invalid preferred multiple must fail before setting attrs"),
            |_p, _too_large, _reg, _pref| {
                unreachable!("invalid preferred multiple must fail before cooperative clamping")
            },
            |_p| unreachable!("invalid preferred multiple must not apply clamped params"),
            |_attr, _status| unreachable!("invalid preferred multiple must fail before status"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_mult_err.contains("positive integer multiples of regular cluster dimensions"),
            "{bad_mult_err}"
        );

        // 6. Preferred attribute 11 without any regular cluster dimension is ineffective in CUDA
        //    and must not reject [42, 1, 1].
        let mut pref_only_params = KernelParams {
            function: null_mut(),
            grid: [42, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        apply_ordered_kernel_node_attributes(
            ctx_40,
            std::iter::once(&pref8_attr),
            &mut pref_only_params,
            |blob| Ok(blob.data.clone()),
            |_id, _val| 0,
            |_p, _too_large, _reg, _pref| unreachable!("non-cooperative node must not clamp"),
            |_p| unreachable!("non-cooperative node must not update params"),
            |_attr, status| {
                assert_eq!(status, 0);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(pref_only_params.grid, [42, 1, 1]);

        // 7. Compile-time required cluster dimensions validated directly through
        //    plan_cooperative_grid_for_cluster also reject non-divisible grids before clamping.
        let compile_time_err = plan_cooperative_grid_for_cluster(
            [42, 1, 1],
            40,
            None,
            CooperativeGridPolicy::ClampLargestAxis,
            false,
            "decode",
            "compile_time_cluster_coop",
            1,
            40,
            "",
            Some([4, 1, 1]),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            compile_time_err.contains("not divisible by cluster dimensions"),
            "{compile_time_err}"
        );
    }

    #[test]
    fn replay_ordered_attribute_failure_reports_diagnostic_without_raw_bytes() {
        let mut payload = vec![0u8; 64];
        payload[0..6].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x5A, 0xC3]);
        let attribute = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            value: Blob {
                data: payload,
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "buf".into(),
                        offset: 0,
                    },
                    kind: RelocationKind::Pointer,
                }],
            },
        };
        let ctx = OrderedKernelAttributeContext {
            graph_name: "decode_bs4",
            partition_cluster: None,
            avail_sms: 132,
            scope: "device",
            effective_hint: "",
        };
        let mut params = KernelParams {
            function: null_mut(),
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let mut set_attribute_calls = 0usize;
        let diag_node = KernelNodeDiagnosticContext {
            rank: 2,
            graph_index: 5,
            graph_name: ctx.graph_name,
            node_index: 17,
        };
        let err = apply_ordered_kernel_node_attributes(
            ctx,
            std::iter::once(&attribute),
            &mut params,
            |blob| Ok(blob.data.clone()),
            |_id, _value| {
                set_attribute_calls += 1;
                1
            },
            |_kernel_params, _launch_too_large, _reg, _pref| {
                unreachable!("non-cooperative attribute must not resolve cooperative launch")
            },
            |_kernel_params| {
                unreachable!("non-cooperative attribute must not update kernel params")
            },
            |attribute, status| {
                check_kernel_node_attribute_status_with(
                    diag_node,
                    attribute.id,
                    status,
                    ctx.partition_cluster,
                    || RecordedAttributeMeta::from_recorded(attribute),
                    || Some(13040),
                    |operation, code| {
                        Err(ExecutionError::Driver(CudaError {
                            operation: operation.to_owned(),
                            code,
                            name: "CUDA_ERROR_INVALID_VALUE".into(),
                            description: "invalid argument".into(),
                        })
                        .into())
                    },
                )
            },
        )
        .unwrap_err();
        assert_eq!(set_attribute_calls, 1);
        assert!(matches!(
            err,
            Error::Execution(ExecutionError::Driver(ref e))
                if e.code == 1 && e.name == "CUDA_ERROR_INVALID_VALUE"
        ));
        let text = err.to_string();
        for fragment in [
            "cuGraphKernelNodeSetAttribute",
            "rank=2",
            "graph_index=5",
            "graph=decode_bs4",
            "node_index=17",
            "attr_id=14",
            "bytes=64",
            "all_zero=false",
            "relocations=1",
            "driver_api_version=13040",
            "CUDA_ERROR_INVALID_VALUE",
        ] {
            assert!(
                text.contains(fragment),
                "missing {fragment:?} in formatted replay error: {text}"
            );
        }
        for forbidden in ["deadbeef", "dead", "beef", "5ac3", "222", "173"] {
            assert!(
                !text.contains(forbidden),
                "formatted replay error must not expose raw attribute bytes: {text}"
            );
        }
    }

    #[test]
    fn replay_ordered_attribute_failure_reports_all_zero_and_unavailable_driver_version() {
        let attribute = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
            value: Blob {
                data: vec![0; 64],
                relocations: vec![],
            },
        };
        let ctx = OrderedKernelAttributeContext {
            graph_name: "decode_bs4",
            partition_cluster: None,
            avail_sms: 132,
            scope: "device",
            effective_hint: "",
        };
        let mut params = KernelParams {
            function: null_mut(),
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let diag_node = KernelNodeDiagnosticContext {
            rank: 3,
            graph_index: 7,
            graph_name: ctx.graph_name,
            node_index: 9,
        };
        let err = apply_ordered_kernel_node_attributes(
            ctx,
            std::iter::once(&attribute),
            &mut params,
            |blob| Ok(blob.data.clone()),
            |_id, _value| 1,
            |_kernel_params, _launch_too_large, _reg, _pref| {
                unreachable!("non-cooperative attribute must not resolve cooperative launch")
            },
            |_kernel_params| {
                unreachable!("non-cooperative attribute must not update kernel params")
            },
            |attribute, status| {
                check_kernel_node_attribute_status_with(
                    diag_node,
                    attribute.id,
                    status,
                    ctx.partition_cluster,
                    || RecordedAttributeMeta::from_recorded(attribute),
                    || None,
                    |operation, code| {
                        Err(ExecutionError::Driver(CudaError {
                            operation: operation.to_owned(),
                            code,
                            name: "CUDA_ERROR_INVALID_VALUE".into(),
                            description: "invalid argument".into(),
                        })
                        .into())
                    },
                )
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            Error::Execution(ExecutionError::Driver(ref e))
                if e.code == 1 && e.name == "CUDA_ERROR_INVALID_VALUE"
        ));
        let text = err.to_string();
        for fragment in [
            "attr_id=5",
            "bytes=64",
            "all_zero=true",
            "relocations=0",
            "driver_api_version=unavailable",
            "CUDA_ERROR_INVALID_VALUE",
        ] {
            assert!(
                text.contains(fragment),
                "missing {fragment:?} in formatted replay error: {text}"
            );
        }
    }

    #[test]
    fn replay_count_split_attribute_failure_reports_failing_attribute_metadata() {
        let count_partition = PartitionClusterContext {
            avail_sms: 40,
            compute_coscheduled: Some(2),
            structured_split: false,
            codec_hint: persistent_worker::CPU_CODEC_HINT,
        };
        let ctx = KernelNodeAttributeContext {
            graph_name: "decode_bs4",
            partition_sms: Some(40),
            partition: count_partition,
            compile_time_cluster: None,
        };
        let mut failing_value = [0u64; 8];
        failing_value[0] = 75;
        let attributes = [
            BoundKernelAttribute {
                id: 8,
                value: [0u64; 8],
                cluster: None,
                meta: RecordedAttributeMeta {
                    byte_count: 64,
                    all_zero: true,
                    relocation_count: 0,
                },
            },
            BoundKernelAttribute {
                id: CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                value: failing_value,
                cluster: None,
                meta: RecordedAttributeMeta {
                    byte_count: 64,
                    all_zero: false,
                    relocation_count: 0,
                },
            },
        ];
        let mut params = KernelParams {
            function: null_mut(),
            grid: [40, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let mut applied = Vec::new();
        let mut driver_version_queries = 0usize;
        let diag_node = KernelNodeDiagnosticContext {
            rank: 2,
            graph_index: 5,
            graph_name: ctx.graph_name,
            node_index: 17,
        };
        let err = apply_count_split_kernel_node_attributes(
            ctx,
            &attributes,
            &mut params,
            |id, _value| {
                applied.push(id);
                if id == CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT {
                    1
                } else {
                    0
                }
            },
            |_params, _launch_too_large, _regular_dims, _preferred_dims, _active_cluster_cta_cap| {
                unreachable!("non-cooperative attribute must not clamp kernel params")
            },
            |attr, status| {
                check_kernel_node_attribute_status_with(
                    diag_node,
                    attr.id,
                    status,
                    Some(ctx.partition),
                    || attr.meta,
                    || {
                        driver_version_queries += 1;
                        Some(13040)
                    },
                    |operation, code| {
                        Err(ExecutionError::Driver(CudaError {
                            operation: operation.to_owned(),
                            code,
                            name: "CUDA_ERROR_INVALID_VALUE".into(),
                            description: "invalid argument".into(),
                        })
                        .into())
                    },
                )
            },
            |_grid, _attr, _extra, _query_potential| {
                unreachable!("non-cooperative attributes must not probe clusters")
            },
        )
        .unwrap_err();
        assert_eq!(applied, [8, CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT]);
        assert!(matches!(
            err,
            Error::Execution(ExecutionError::Driver(ref e))
                if e.code == 1 && e.name == "CUDA_ERROR_INVALID_VALUE"
        ));
        let text = err.to_string();
        for fragment in [
            "cuGraphKernelNodeSetAttribute",
            "rank=2",
            "graph_index=5",
            "graph=decode_bs4",
            "node_index=17",
            "attr_id=14",
            "bytes=64",
            "all_zero=false",
            "relocations=0",
            "driver_api_version=13040",
            "CUDA_ERROR_INVALID_VALUE",
        ] {
            assert!(
                text.contains(fragment),
                "missing {fragment:?} in formatted replay error: {text}"
            );
        }
        assert!(
            !text.contains("attr_id=8"),
            "replay diagnostic must identify the failing attribute, not the earlier one: {text}"
        );
        assert_eq!(
            driver_version_queries, 1,
            "status == 0 on the earlier attribute must skip querying the driver API version"
        );
    }

    #[test]
    fn replay_ordered_attribute_rejects_non_64_byte_payload() {
        let attribute = Attribute {
            id: CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            value: Blob {
                data: vec![0u8; 12],
                relocations: vec![],
            },
        };
        let ctx = OrderedKernelAttributeContext {
            graph_name: "decode_bs4",
            partition_cluster: None,
            avail_sms: 132,
            scope: "device",
            effective_hint: "",
        };
        let mut params = KernelParams {
            function: null_mut(),
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: null_mut(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        };
        let mut set_attribute_calls = 0usize;
        let err = apply_ordered_kernel_node_attributes(
            ctx,
            std::iter::once(&attribute),
            &mut params,
            |blob| Ok(blob.data.clone()),
            |_id, _value| {
                set_attribute_calls += 1;
                0
            },
            |_kernel_params, _launch_too_large, _reg, _pref| {
                unreachable!("non-cooperative attribute must not resolve cooperative launch")
            },
            |_kernel_params| {
                unreachable!("non-cooperative attribute must not update kernel params")
            },
            |_attribute, _status| {
                unreachable!("invalid payload must fail before status handling")
            },
        )
        .unwrap_err();
        assert_eq!(set_attribute_calls, 0);
        assert!(matches!(
            err,
            Error::Execution(ExecutionError::Manifest(ref e))
                if e.to_string().contains("kernel-node attribute payload must be 64 bytes")
        ));
        assert!(
            err.to_string()
                .contains("kernel-node attribute payload must be 64 bytes")
        );
    }

    #[test]
    fn drain_rank_execution_skips_worker_stop_and_context_sync_when_wake_work_is_undrained() {
        let mut grammar_cancelled = false;
        let mut persistent_stopped = false;
        let mut transfers_stopped = false;
        let mut context_synced = false;
        let drained = drain_rank_execution(
            true,
            || {
                grammar_cancelled = true;
            },
            || {
                persistent_stopped = true;
                Ok(())
            },
            || {
                transfers_stopped = true;
                Ok(())
            },
            || {
                context_synced = true;
                true
            },
        );
        assert!(!drained);
        assert!(
            !grammar_cancelled && !persistent_stopped && !transfers_stopped && !context_synced,
            "undrained wake work must retain workers and skip unbounded context sync"
        );

        let order = std::cell::RefCell::new(Vec::new());
        assert!(drain_rank_execution(
            false,
            || order.borrow_mut().push("cancel-grammar"),
            || {
                order.borrow_mut().push("stop-persistent");
                Ok(())
            },
            || {
                order.borrow_mut().push("stop-transfers");
                Ok(())
            },
            || {
                order.borrow_mut().push("sync-context");
                true
            }
        ));
        assert_eq!(
            order.into_inner(),
            vec![
                "cancel-grammar",
                "stop-persistent",
                "stop-transfers",
                "sync-context"
            ]
        );

        let mut synced_after_worker_err = false;
        assert!(!drain_rank_execution(
            false,
            || {},
            || Err(invalid("worker failed")),
            || Ok(()),
            || {
                synced_after_worker_err = true;
                true
            }
        ));
        assert!(!synced_after_worker_err);

        assert!(!drain_rank_execution(
            false,
            || {},
            || Ok(()),
            || Ok(()),
            || false
        ));
    }
}

struct GateCloseGuard<'a>(Option<&'a payload::RegistrationGate>);

impl Drop for GateCloseGuard<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0 {
            gate.close();
        }
    }
}

#[derive(Default)]
pub(super) struct PendingHostRegistration {
    #[cfg(unix)]
    chunks: Vec<(u64, usize, u32)>,
}

impl PendingHostRegistration {
    pub(super) fn is_empty(&self) -> bool {
        #[cfg(unix)]
        {
            self.chunks.is_empty()
        }
        #[cfg(not(unix))]
        {
            true
        }
    }

    pub(super) fn chunk_ends(&self) -> Vec<u64> {
        #[cfg(unix)]
        {
            self.chunks
                .iter()
                .map(|&(addr, bytes, _)| addr.saturating_add(bytes as u64))
                .collect()
        }
        #[cfg(not(unix))]
        {
            Vec::new()
        }
    }
}

#[cfg(any(unix, test))]
#[derive(Default)]
struct MappedHostAllocation {
    mappings: Vec<(u64, usize)>,
    storages: Vec<(String, Storage)>,
}

#[cfg(unix)]
#[derive(Default)]
struct MappedHostGuard {
    outcome: MappedHostAllocation,
}

#[cfg(unix)]
impl MappedHostGuard {
    fn new() -> Self {
        Self {
            outcome: MappedHostAllocation::default(),
        }
    }

    fn into_inner(mut self) -> MappedHostAllocation {
        std::mem::take(&mut self.outcome)
    }
}

#[cfg(unix)]
impl Drop for MappedHostGuard {
    fn drop(&mut self) {
        for (addr, bytes) in self.outcome.mappings.drain(..).rev() {
            // SAFETY: Every entry was mapped in `reserve_mapped_host_vmas` and has
            // not been transferred to `NativeResources::host_mmap_spans`.
            unsafe {
                libc::munmap(addr as Handle, bytes);
            }
        }
    }
}

/// Fixed `Memory::MappedHost` VMAs claimed via `MAP_FIXED_NOREPLACE`, awaiting pre-faulting,
/// optional `mlock`, zeroing of unstored allocations, and registration chunk construction.
/// Dropping without finalizing unmaps every reserved VMA cleanly.
#[derive(Default)]
pub(super) struct ReservedMappedHostVmas {
    #[cfg(unix)]
    guard: MappedHostGuard,
    #[cfg(unix)]
    mapped_spans: Vec<(u64, usize, u32)>,
}

/// Align fixed `Memory::MappedHost` allocation spans outward to the serving kernel page size and
/// merge overlapping or adjacent spans with compatible host-registration flags. Overlapping spans
/// whose flags are not subsets of one another are rejected.
#[cfg(any(unix, test))]
fn align_and_merge_mapped_host_spans(
    spans: Vec<(u64, usize, u32)>,
    page_size: usize,
) -> Result<Vec<(u64, usize, u32)>> {
    if !page_size.is_power_of_two() {
        return Err(invalid(format!(
            "invalid host page size {page_size:#x} for mapped host VMA alignment"
        )));
    }
    let page = page_size as u64;
    let mut aligned = Vec::with_capacity(spans.len());
    for (addr, nbytes, flags) in spans {
        if nbytes == 0 {
            continue;
        }
        let overflow = || format!("mapped host span at {addr:#x} exceeds the address space");
        let end = addr
            .checked_add(nbytes as u64)
            .ok_or_else(|| invalid(overflow()))?;
        let start = addr & !(page - 1);
        let end = end
            .checked_add(page - 1)
            .ok_or_else(|| invalid(overflow()))?
            & !(page - 1);
        let len = usize::try_from(end - start)
            .map_err(|_| invalid(overflow()))?;
        aligned.push((start, len, flags));
    }
    aligned.sort_unstable_by_key(|&(addr, len, flags)| (addr, len, flags));
    let mut merged: Vec<(u64, usize, u32)> = Vec::with_capacity(aligned.len());
    for (addr, len, flags) in aligned {
        let end = addr
            .checked_add(len as u64)
            .ok_or_else(|| invalid("aligned mapped host span exceeds the address space"))?;
        if let Some(last) = merged.last_mut() {
            let last_end = last
                .0
                .checked_add(last.1 as u64)
                .ok_or_else(|| invalid("aligned mapped host span exceeds the address space"))?;
            if addr < last_end {
                if last.2 != flags {
                    if last.2 & !flags == 0 || flags & !last.2 == 0 {
                        last.2 |= flags;
                    } else {
                        // Defensive against future cuMemHostRegister_v2 flag bits that do not nest.
                        return Err(invalid(format!(
                            "mapped host spans {:#x}..{:#x} (flags {}) and {:#x}..{:#x} \
                             (flags {}) share pages after {page_size:#x}-byte alignment and \
                             require incompatible cuMemHostRegister_v2 flags",
                            last.0, last_end, last.2, addr, end, flags
                        )));
                    }
                }
                let merged_end = last_end.max(end);
                last.1 = usize::try_from(merged_end - last.0)
                    .map_err(|_| invalid("coalesced mapped host span exceeds the address space"))?;
                continue;
            }
            if addr == last_end && last.2 == flags {
                last.1 = usize::try_from(end - last.0)
                    .map_err(|_| invalid("coalesced mapped host span exceeds the address space"))?;
                continue;
            }
        }
        merged.push((addr, len, flags));
    }
    Ok(merged)
}

#[cfg(unix)]
fn mapped_host_vma_error(
    span_addr: u64,
    span_bytes: usize,
    page_size: usize,
    error: std::io::Error,
) -> Error {
    let message = match error.raw_os_error() {
        Some(libc::EEXIST) => format!(
            "host address collision at {span_addr:#x} ({span_bytes:#x} bytes): {error}"
        ),
        Some(libc::EINVAL) => format!(
            "invalid mapped host VMA at {span_addr:#x} ({span_bytes:#x} bytes, page size \
             {page_size:#x}): {error}; fixed mapped host spans must be page-aligned"
        ),
        _ => format!(
            "cannot reserve mapped host VMA at {span_addr:#x} ({span_bytes:#x} bytes, page size \
             {page_size:#x}): {error}"
        ),
    };
    invalid(message)
}

/// Claim all fixed `Memory::MappedHost` virtual address ranges via `MAP_FIXED_NOREPLACE`
/// and apply non-blocking THP advice without pre-faulting physical pages.
#[cfg(unix)]
unsafe fn reserve_mapped_host_vmas(
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<ReservedMappedHostVmas> {
    use std::sync::atomic::Ordering;

    unsafe {
        // Align fixed MappedHost allocations outward to the serving page size and coalesce
        // overlapping or adjacent spans before pinning so 4 KiB-gapped regions exported on
        // 4 KiB hosts map cleanly on 64 KiB kernels and transparent huge pages can span layer
        // boundaries without losing alignment edges.
        let spans: Vec<(u64, usize, u32)> = core
            .allocations
            .iter()
            .filter(|a| {
                a.sizing.is_none()
                    && matches!(a.memory, Memory::MappedHost)
                    && a.nbytes > 0
                    && !existing_allocations
                        .get(&a.name)
                        .is_some_and(|s| s.nbytes > 0)
            })
            .filter_map(|a| {
                let addr = a.address?;
                let flags = if peer_readers.contains_key(&addr) {
                    3
                } else {
                    2
                };
                Some((addr, a.nbytes, flags))
            })
            .collect();
        if spans.is_empty() {
            return Ok(ReservedMappedHostVmas::default());
        }
        let page_size = crate::os::page_size();
        let merged = align_and_merge_mapped_host_spans(spans, page_size)?;
        let mut guard = MappedHostGuard::new();
        let mut mapped_spans: Vec<(u64, usize, u32)> = Vec::with_capacity(merged.len());
        for (span_addr, span_bytes, flags) in merged {
            if cancel.load(Ordering::Relaxed) {
                return Ok(ReservedMappedHostVmas::default());
            }
            let mapped = libc::mmap(
                span_addr as Handle,
                span_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            );
            if mapped == libc::MAP_FAILED {
                let error = std::io::Error::last_os_error();
                return Err(mapped_host_vma_error(
                    span_addr,
                    span_bytes,
                    page_size,
                    error,
                ));
            }
            if mapped != span_addr as Handle {
                libc::munmap(mapped, span_bytes);
                return Err(invalid(format!(
                    "fixed mapped host VMA at {span_addr:#x} ({span_bytes:#x} bytes) returned \
                     {:#x}; MAP_FIXED_NOREPLACE is required",
                    mapped as usize
                )));
            }
            guard.outcome.mappings.push((span_addr, span_bytes));
            #[cfg(target_os = "linux")]
            {
                // Advise transparent huge pages only when Linux THP defrag is non-blocking
                // (`defer` or `never`), matching `eos::map_host` to avoid synchronous direct
                // compaction stalls on fragmented host memory.
                crate::os::advise_hugepage_if_nonblocking(mapped as usize, span_bytes, false);
            }
            mapped_spans.push((span_addr, span_bytes, flags));
        }
        Ok(ReservedMappedHostVmas {
            guard,
            mapped_spans,
        })
    }
}

/// Pre-fault, optionally `mlock`, zero unstored allocations, and slice registration chunks
/// (`512 MiB`-aligned, extending cuts to the page-aligned end of any straddling `MappedHost`
/// allocation) on VMAs previously reserved by [`reserve_mapped_host_vmas`].
#[cfg(unix)]
unsafe fn finalize_mapped_host_vmas(
    reserved: ReservedMappedHostVmas,
    integrated: bool,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    ranks: usize,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(MappedHostAllocation, PendingHostRegistration)> {
    unsafe {
        finalize_mapped_host_vmas_with_spawner(
            reserved,
            integrated,
            existing_allocations,
            core,
            ranks,
            cancel,
            #[cfg(target_os = "linux")]
            crate::os::thp_prefault_is_nonblocking(),
            |scope, worker_idx, work| {
                std::thread::Builder::new()
                    .name(format!("flare-prefault-{worker_idx}"))
                    .spawn_scoped(scope, work)
                    .map(|_| ())
            },
        )
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
unsafe fn finalize_mapped_host_vmas_with_spawner<F>(
    mut reserved: ReservedMappedHostVmas,
    integrated: bool,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    ranks: usize,
    cancel: &std::sync::atomic::AtomicBool,
    #[cfg(target_os = "linux")] prefault_enabled: bool,
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    spawn_worker: F,
) -> Result<(MappedHostAllocation, PendingHostRegistration)>
where
    F: for<'scope, 'env> FnMut(
        &'scope std::thread::Scope<'scope, 'env>,
        usize,
        Box<dyn FnOnce() + Send + 'scope>,
    ) -> std::io::Result<()>,
{
    use std::sync::atomic::Ordering;

    let mut pending = PendingHostRegistration::default();
    if reserved.mapped_spans.is_empty() {
        return Ok((MappedHostAllocation::default(), pending));
    }
    let guard = &mut reserved.guard;
    let mapped_spans = &reserved.mapped_spans;
    // SAFETY: Any partial mappings are owned by `reserved.guard` and unmapped on error,
    // cancellation, or unwind until `reserved.guard.into_inner()` transfers them to the caller.
    unsafe {
        #[cfg(target_os = "linux")]
        if prefault_enabled {
            // Pre-fault at 2 MiB stride in package allocation order across bounded CPU
            // threads before cuMemHostRegister_v2 pins the VMA: ordered FIFO slices preserve
            // scarce 512 MiB PMDs for the exporter's hot layout priority while parallelizing
            // zero-page faulting without holding any CUDA locks. Only run when Linux THP
            // faulting is non-blocking so fragmented `defrag=madvise`/`always` hosts never
            // stall in synchronous direct reclaim or compaction.
            let slices = prefault_slices(
                core.allocations
                    .iter()
                    .filter(|a| {
                        a.sizing.is_none()
                            && matches!(a.memory, Memory::MappedHost)
                            && a.nbytes > 0
                            && !existing_allocations
                                .get(&a.name)
                                .is_some_and(|s| s.nbytes > 0)
                    })
                    .filter_map(|a| a.address.map(|addr| (addr as usize, a.nbytes))),
            );
            let cpus = std::thread::available_parallelism().map_or(4, usize::from);
            let workers = (cpus / ranks.max(1)).clamp(1, 8).min(slices.len().max(1));
            prefault_mapped_slices(&slices, workers, cancel, spawn_worker)?;
            if cancel.load(Ordering::Relaxed) {
                return Ok((
                    MappedHostAllocation::default(),
                    PendingHostRegistration::default(),
                ));
            }
        }
        let mapped_allocations: Vec<(u64, u64)> = core
            .allocations
            .iter()
            .filter(|a| {
                a.sizing.is_none()
                    && matches!(a.memory, Memory::MappedHost)
                    && a.nbytes > 0
                    && !existing_allocations
                        .get(&a.name)
                        .is_some_and(|s| s.nbytes > 0)
            })
            .filter_map(|a| {
                let start = a.address?;
                let end = start.checked_add(a.nbytes as u64)?;
                Some((start, end))
            })
            .collect();
        let page_size = crate::os::page_size() as u64;
        for &(span_addr, span_bytes, flags) in mapped_spans {
            // Registration does not pin host memory for an integrated GPU, and a
            // swapped-out page turns each GPU access during replay into a fault.
            if integrated && libc::mlock(span_addr as Handle, span_bytes) != 0 {
                let error = std::io::Error::last_os_error();
                return Err(invalid(format!(
                    "cannot lock {span_bytes} bytes of mapped host storage: {error}; raise RLIMIT_MEMLOCK"
                )));
            }
            for (chunk_addr, chunk_bytes) in registration_chunks_preserving_allocations(
                span_addr,
                span_bytes,
                &mapped_allocations,
                page_size,
            ) {
                pending.chunks.push((chunk_addr, chunk_bytes, flags));
            }
        }
        for allocation in &core.allocations {
            if allocation.sizing.is_some()
                || !matches!(allocation.memory, Memory::MappedHost)
                || existing_allocations
                    .get(&allocation.name)
                    .is_some_and(|s| s.nbytes > 0)
            {
                continue;
            }
            let Some(address) = allocation.address else {
                continue;
            };
            if allocation.nbytes > 0
                && allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
            {
                std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes);
            }
            guard.outcome.storages.push((
                allocation.name.clone(),
                Storage {
                    base: 0,
                    address,
                    nbytes: allocation.nbytes,
                    memory: allocation.memory,
                    fixed: true,
                    mappings: Vec::new(),
                },
            ));
        }
        let outcome = reserved.guard.into_inner();
        Ok((outcome, pending))
    }
}

/// Map, hint THP, and parallel-pre-fault coalesced fixed `MappedHost` VMAs without touching any
/// CUDA context or driver locks, returning registration chunks (`512 MiB`-aligned, extending cuts
/// to the page-aligned end of any straddling `MappedHost` allocation) for subsequent GPU pinning.
#[cfg(unix)]
unsafe fn prepare_mapped_host_vmas(
    integrated: bool,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    ranks: usize,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(MappedHostAllocation, PendingHostRegistration)> {
    unsafe {
        prepare_mapped_host_vmas_with_spawner(
            integrated,
            peer_readers,
            existing_allocations,
            core,
            ranks,
            cancel,
            #[cfg(target_os = "linux")]
            crate::os::thp_prefault_is_nonblocking(),
            |scope, worker_idx, work| {
                std::thread::Builder::new()
                    .name(format!("flare-prefault-{worker_idx}"))
                    .spawn_scoped(scope, work)
                    .map(|_| ())
            },
        )
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
unsafe fn prepare_mapped_host_vmas_with_spawner<F>(
    integrated: bool,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    ranks: usize,
    cancel: &std::sync::atomic::AtomicBool,
    #[cfg(target_os = "linux")] prefault_enabled: bool,
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    spawn_worker: F,
) -> Result<(MappedHostAllocation, PendingHostRegistration)>
where
    F: for<'scope, 'env> FnMut(
        &'scope std::thread::Scope<'scope, 'env>,
        usize,
        Box<dyn FnOnce() + Send + 'scope>,
    ) -> std::io::Result<()>,
{
    unsafe {
        let reserved =
            reserve_mapped_host_vmas(peer_readers, existing_allocations, core, cancel)?;
        finalize_mapped_host_vmas_with_spawner(
            reserved,
            integrated,
            existing_allocations,
            core,
            ranks,
            cancel,
            #[cfg(target_os = "linux")]
            prefault_enabled,
            spawn_worker,
        )
    }
}

#[cfg(any(target_os = "linux", test))]
unsafe fn prefault_mapped_slices<F>(
    slices: &[(usize, usize)],
    workers: usize,
    cancel: &std::sync::atomic::AtomicBool,
    mut spawn_worker: F,
) -> Result<()>
where
    F: for<'scope, 'env> FnMut(
        &'scope std::thread::Scope<'scope, 'env>,
        usize,
        Box<dyn FnOnce() + Send + 'scope>,
    ) -> std::io::Result<()>,
{
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let fault_slice = |start: usize, end: usize| {
        let mut cur = start;
        while cur < end {
            // SAFETY: Caller guarantees `start..end` is live writable anonymous memory
            // for the duration of `prefault_mapped_slices`.
            unsafe {
                std::ptr::write_volatile(cur as *mut u8, 0);
            }
            cur = match cur.checked_add(PREFAULT_STRIDE) {
                Some(next) => next,
                None => break,
            };
        }
    };
    if workers <= 1 {
        for &(start, end) in slices {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            fault_slice(start, end);
        }
        return Ok(());
    }
    let cursor = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut spawn_err: Option<std::io::Error> = None;
        for worker_idx in 0..workers {
            let cursor = &cursor;
            let stop = &stop;
            let work: Box<dyn FnOnce() + Send + '_> = Box::new(move || loop {
                if cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                    break;
                }
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                let Some(&(start, end)) = slices.get(idx) else {
                    break;
                };
                fault_slice(start, end);
            });
            if let Err(error) = spawn_worker(scope, worker_idx, work) {
                stop.store(true, Ordering::Relaxed);
                spawn_err = Some(error);
                break;
            }
        }
        // `thread::scope` joins every already-spawned worker before returning so the caller's
        // VMA cleanup guard can safely `munmap` if spawning failed.
        match spawn_err {
            Some(error) => Err(invalid(format!(
                "spawn mapped host pre-fault worker: {error}"
            ))),
            None => Ok(()),
        }
    })
}

#[cfg(any(target_os = "linux", test))]
const PREFAULT_STRIDE: usize = 2 * 1024 * 1024;
#[cfg(any(target_os = "linux", test))]
const PREFAULT_SLICE: usize = 32 * 1024 * 1024;
#[cfg(any(unix, test))]
const REGISTER_CHUNK_BYTES: usize = 512 * 1024 * 1024;

#[cfg(any(target_os = "linux", test))]
fn prefault_slices(allocations: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut slices = Vec::new();
    for (start_addr, nbytes) in allocations {
        let Some(end_addr) = start_addr.checked_add(nbytes) else {
            continue;
        };
        let Some(mut cur) = start_addr
            .checked_add(PREFAULT_STRIDE - 1)
            .map(|v| v & !(PREFAULT_STRIDE - 1))
        else {
            continue;
        };
        while cur < end_addr {
            let slice_end = cur.saturating_add(PREFAULT_SLICE).min(end_addr);
            slices.push((cur, slice_end));
            cur = slice_end;
        }
    }
    slices
}

#[cfg(any(unix, test))]
fn registration_chunks_preserving_allocations(
    span_addr: u64,
    span_bytes: usize,
    allocations: &[(u64, u64)],
    page_size: u64,
) -> Vec<(u64, usize)> {
    let mut chunks = Vec::new();
    let Some(span_end) = span_addr.checked_add(span_bytes as u64) else {
        return chunks;
    };
    let align = REGISTER_CHUNK_BYTES as u64;
    let mut cur = span_addr;
    while cur < span_end {
        let next_aligned = (cur.saturating_add(align)) & !(align - 1);
        let mut next = if next_aligned > cur {
            next_aligned.min(span_end)
        } else {
            span_end
        };
        // Keep each MappedHost allocation inside one cuMemHostRegister_v2 call:
        // CUDA graph memcpy nodes reject copies spanning adjacent host registrations.
        while next < span_end {
            let mut extended = next;
            for &(start, end) in allocations {
                if start < extended && extended < end {
                    extended = extended.max(end);
                }
            }
            if extended <= next {
                break;
            }
            if page_size.is_power_of_two() {
                extended = extended
                    .checked_add(page_size - 1)
                    .map_or(span_end, |rounded| rounded & !(page_size - 1));
            }
            next = extended.min(span_end);
        }
        chunks.push((cur, (next - cur) as usize));
        cur = next;
    }
    chunks
}

#[cfg(test)]
fn registration_chunks(span_addr: u64, span_bytes: usize) -> Vec<(u64, usize)> {
    registration_chunks_preserving_allocations(span_addr, span_bytes, &[], 4096)
}

#[cfg(test)]
mod startup_overlap_tests {
    use super::*;

    #[test]
    fn registration_chunks_align_to_512mib_boundaries_without_splitting_pmds() {
        let align = REGISTER_CHUNK_BYTES as u64;
        let start = 4 * align + (128 << 20);
        let len = 1280 << 20;
        let chunks = registration_chunks(start, len);
        assert_eq!(
            chunks,
            vec![
                (start, 384 << 20),
                (5 * align, 512 << 20),
                (6 * align, 384 << 20),
            ]
        );
        assert_eq!(
            registration_chunks(2 * align, 2 * REGISTER_CHUNK_BYTES),
            vec![
                (2 * align, REGISTER_CHUNK_BYTES),
                (3 * align, REGISTER_CHUNK_BYTES),
            ]
        );
        assert_eq!(
            registration_chunks(0x1000_0000, 64 << 20),
            vec![(0x1000_0000, 64 << 20)]
        );
    }

    #[test]
    fn registration_chunks_do_not_split_straddling_mapped_host_allocations() {
        let align = REGISTER_CHUNK_BYTES as u64;
        let start = 2 * align;
        let len = 2 * REGISTER_CHUNK_BYTES;
        let page = 65536u64;

        // Basic straddler across 3 * align extends the first chunk and resynchronizes afterward.
        let straddler_start = 3 * align - (16 << 20);
        let straddler_end = 3 * align + (32 << 20);
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                len,
                &[(straddler_start, straddler_end)],
                page,
            ),
            vec![
                (start, REGISTER_CHUNK_BYTES + (32 << 20)),
                (straddler_end, REGISTER_CHUNK_BYTES - (32 << 20)),
            ]
        );

        // Sub-page-aligned straddler rounds up to the next host page boundary.
        let subpage_start = 3 * align - 4096;
        let subpage_end = 3 * align + 4096;
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                len,
                &[(subpage_start, subpage_end)],
                page,
            ),
            vec![
                (start, REGISTER_CHUNK_BYTES + page as usize),
                (3 * align + page, REGISTER_CHUNK_BYTES - page as usize),
            ]
        );

        // Chained straddler: rounding subpage_end up to 3 * align + 64 KiB lands inside a second
        // allocation that did not straddle 3 * align itself, requiring a second fixpoint iteration.
        let chained_start = 3 * align + 8192;
        let chained_end = 3 * align + 2 * page;
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                len,
                &[(chained_start, chained_end), (subpage_start, subpage_end)],
                page,
            ),
            vec![
                (start, REGISTER_CHUNK_BYTES + (2 * page) as usize),
                (chained_end, REGISTER_CHUNK_BYTES - (2 * page) as usize),
            ]
        );

        // Allocations ending or starting exactly on the 512 MiB boundary are not absorbed across it.
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                len,
                &[(2 * align, 3 * align), (3 * align, 3 * align + (16 << 20))],
                page,
            ),
            vec![
                (start, REGISTER_CHUNK_BYTES),
                (3 * align, REGISTER_CHUNK_BYTES),
            ]
        );

        // Page-rounded end exceeding span_end clamps cleanly to span_end.
        let short_len = REGISTER_CHUNK_BYTES + 32768;
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                short_len,
                &[(subpage_start, subpage_end)],
                page,
            ),
            vec![(start, short_len)]
        );

        // An allocation extending beyond span_end clamps to span_end and terminates cleanly.
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                short_len,
                &[(subpage_start, 3 * align + 2 * page)],
                page,
            ),
            vec![(start, short_len)]
        );

        // Non-power-of-two page_size (including 0) skips bitmask rounding without underflow.
        assert_eq!(
            registration_chunks_preserving_allocations(
                start,
                len,
                &[(subpage_start, subpage_end)],
                0,
            ),
            vec![
                (start, REGISTER_CHUNK_BYTES + 4096),
                (subpage_end, REGISTER_CHUNK_BYTES - 4096),
            ]
        );

        // Top 512 MiB address band saturates next_aligned to cur; must advance to span_end.
        let top_band = u64::MAX & !(align - 1);
        assert_eq!(
            registration_chunks_preserving_allocations(top_band, 4096, &[], page),
            vec![(top_band, 4096)]
        );
    }

    #[test]
    fn prefault_slices_preserve_allocation_order_and_2mib_alignment() {
        let a = 0x2000_0000 + (1 << 20);
        let b = 0x4000_0000;
        let slices = prefault_slices([(a, 70 << 20), (b, 16 << 20)].into_iter());
        assert_eq!(slices[0], (0x2020_0000, 0x2220_0000));
        assert_eq!(slices[1], (0x2220_0000, 0x2420_0000));
        assert_eq!(slices[2], (0x2420_0000, a + (70 << 20)));
        assert_eq!(slices[3], (b, b + (16 << 20)));
        assert_eq!(slices.len(), 4);
    }

    #[test]
    fn gate_close_guard_closes_registration_gate_on_error_and_unwind() {
        let gate = payload::RegistrationGate::new(vec![0x2000_0000]);
        let err_run = (|| -> Result<()> {
            let _guard = GateCloseGuard(Some(&gate));
            Err(invalid("simulated registration failure"))
        })();
        assert!(err_run.is_err());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        assert!(
            !gate.wait_for(0, &cancel),
            "gate must be closed after early error return"
        );

        let gate_unwind = payload::RegistrationGate::new(vec![0x2000_0000]);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = GateCloseGuard(Some(&gate_unwind));
            panic!("simulated unwind");
        }));
        assert!(panicked.is_err());
        assert!(
            !gate_unwind.wait_for(0, &cancel),
            "gate must be closed even on unwind"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_worker_spawn_failure_releases_fixed_vmas_for_retry() {
        use super::format::{Allocation, Context, Graph};

        // Reserve a free 2 MiB-aligned virtual address range spanning 2 slices (> PREFAULT_SLICE)
        // so `prepare_mapped_host_vmas_with_spawner` spawns >= 2 pre-fault workers, then release
        // it so the address is unoccupied for `MAP_FIXED_NOREPLACE`.
        let span_bytes = 2 * PREFAULT_SLICE; // 64 MiB -> 2 pre-fault slices
        let probe = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span_bytes + PREFAULT_STRIDE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(probe, libc::MAP_FAILED);
        let aligned_addr = ((probe as usize) + PREFAULT_STRIDE - 1) & !(PREFAULT_STRIDE - 1);
        unsafe {
            libc::munmap(probe, span_bytes + PREFAULT_STRIDE);
        }

        let core = Core {
            resources: HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "host_fixed".into(),
                nbytes: span_bytes,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(aligned_addr as u64),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            strided_initializers: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        let peer_readers = HashMap::new();
        let existing = HashMap::new();
        let cancel = std::sync::atomic::AtomicBool::new(false);

        let err = unsafe {
            prepare_mapped_host_vmas_with_spawner(
                false,
                &peer_readers,
                &existing,
                &core,
                1,
                &cancel,
                true,
                |scope, idx, work| {
                    if idx == 1 {
                        return Err(std::io::Error::from_raw_os_error(libc::EAGAIN));
                    }
                    std::thread::Builder::new()
                        .spawn_scoped(scope, work)
                        .map(|_| ())
                },
            )
        }
        .err()
        .expect("worker spawn failure must return an error");
        assert!(
            err.to_string().contains("spawn mapped host pre-fault worker"),
            "unexpected error: {err}"
        );

        // Retry acquiring the exact same fixed address through the production VMA preparer must
        // succeed without EEXIST, proving the failed run unmapped its VMA.
        let (mapped, pending) = unsafe {
            prepare_mapped_host_vmas_with_spawner(
                false,
                &peer_readers,
                &existing,
                &core,
                1,
                &cancel,
                true,
                |scope, idx, work| {
                    std::thread::Builder::new()
                        .name(format!("flare-prefault-retry-{idx}"))
                        .spawn_scoped(scope, work)
                        .map(|_| ())
                },
            )
        }
        .expect("fixed VMA must be released after pre-fault worker spawn failure");
        assert_eq!(mapped.mappings, vec![(aligned_addr as u64, span_bytes)]);
        assert!(!pending.chunks.is_empty());
        // Release the retry mapping via the same owning guard.
        drop(MappedHostGuard { outcome: mapped });
    }
}

#[cfg(test)]
mod persisting_l2_limit_tests {
    use super::{
        PERSISTING_L2_CACHE_LIMIT, apply_context_limits, persisting_l2_limit, stack_limit,
    };

    #[test]
    fn recorded_size_is_bounded_by_the_serving_device() {
        // RTX PRO 6000 Blackwell default, replayed on an RTX 5060 Ti maximum.
        assert_eq!(persisting_l2_limit(25_165_824, 20_971_520), 20_971_520);
        assert_eq!(persisting_l2_limit(6_291_456, 20_971_520), 6_291_456);
        assert_eq!(persisting_l2_limit(25_165_824, 83_886_080), 25_165_824);
        assert_eq!(persisting_l2_limit(25_165_824, 0), 0);
    }

    #[test]
    fn applied_limits_bound_only_the_persisting_l2_size() {
        // CU_LIMIT_STACK_SIZE is 0; its recorded value passes through unchanged.
        let recorded = [[0, 4096], [PERSISTING_L2_CACHE_LIMIT, 25_165_824]];
        let mut requested = Vec::new();
        apply_context_limits(
            &recorded,
            None,
            || Ok(20_971_520),
            |limit, value| {
                requested.push((limit, value));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            requested,
            [(0, 4096), (PERSISTING_L2_CACHE_LIMIT as i32, 20_971_520)]
        );
    }

    #[test]
    fn the_device_maximum_is_read_only_for_a_recorded_persisting_l2_size() {
        let mut requested = Vec::new();
        apply_context_limits(
            &[[0, 4096]],
            None,
            || panic!("no persisting L2 size is recorded"),
            |limit, value| {
                requested.push((limit, value));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(requested, [(0, 4096)]);
    }

    #[test]
    fn skipped_limit_is_omitted_while_persisting_l2_size_is_still_bounded() {
        let recorded = [
            [stack_limit::STACK_LIMIT_ID, 4096],
            [1, 1_048_576],
            [PERSISTING_L2_CACHE_LIMIT, 25_165_824],
        ];
        let mut requested = Vec::new();
        apply_context_limits(
            &recorded,
            Some(stack_limit::STACK_LIMIT_ID),
            || Ok(20_971_520),
            |limit, value| {
                requested.push((limit, value));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            requested,
            [(1, 1_048_576), (PERSISTING_L2_CACHE_LIMIT as i32, 20_971_520)]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reserve_mapped_host_vmas_claims_fixed_va_before_finalize() {
        use super::{
            Core, Handle, HashMap, Memory, PREFAULT_STRIDE, finalize_mapped_host_vmas,
            format::{Allocation, Context, Graph},
            reserve_mapped_host_vmas,
        };

        let span_bytes = 2 * PREFAULT_STRIDE; // 4 MiB
        let probe = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span_bytes + PREFAULT_STRIDE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(probe, libc::MAP_FAILED);
        let aligned_addr = ((probe as usize) + PREFAULT_STRIDE - 1) & !(PREFAULT_STRIDE - 1);
        unsafe {
            libc::munmap(probe, span_bytes + PREFAULT_STRIDE);
        }

        let core = Core {
            resources: HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "host_fixed".into(),
                nbytes: span_bytes,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(aligned_addr as u64),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            strided_initializers: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        let peer_readers = HashMap::new();
        let existing = HashMap::new();
        let cancel = std::sync::atomic::AtomicBool::new(false);

        let reserved =
            unsafe { reserve_mapped_host_vmas(&peer_readers, &existing, &core, &cancel).unwrap() };
        // Fixed VA must already be claimed in the process page tables so a competing fixed map fails
        // and any unhinted `mmap(NULL, ...)` (such as background Engram table loads) lands outside.
        let collide = unsafe {
            libc::mmap(
                aligned_addr as Handle,
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(collide, libc::MAP_FAILED);
        let bg = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(bg, libc::MAP_FAILED);
        let bg_addr = bg as usize;
        assert!(
            bg_addr + span_bytes <= aligned_addr || bg_addr >= aligned_addr + span_bytes,
            "unhinted mmap overlapped reserved fixed MappedHost VMA"
        );
        unsafe {
            libc::munmap(bg, span_bytes);
        }

        // Dropping `ReservedMappedHostVmas` without finalizing unmaps the span cleanly.
        drop(reserved);
        let retry =
            unsafe { reserve_mapped_host_vmas(&peer_readers, &existing, &core, &cancel).unwrap() };
        let (outcome, pending) =
            unsafe { finalize_mapped_host_vmas(retry, false, &existing, &core, 1, &cancel).unwrap() };
        assert_eq!(outcome.storages.len(), 1);
        assert!(!pending.chunks.is_empty());
        for (addr, bytes) in outcome.mappings {
            unsafe {
                libc::munmap(addr as Handle, bytes);
            }
        }
    }

    #[test]
    fn copy_endpoint_uses_host_memory_type_for_registered_mapped_host() {
        let mapped_host = super::ResolvedAllocation {
            address: 0x1000_0000,
            nbytes: 4096,
            memory: super::Memory::MappedHost,
        };
        let host_ep = super::copy_endpoint(mapped_host, 256, 1024, false).unwrap();
        assert_eq!(
            host_ep.memory_type,
            super::driver::CU_MEMORYTYPE_HOST as i32
        );
        assert_eq!(host_ep.host as u64, 0x1000_0100);
        assert_eq!(host_ep.device, 0);
        assert_eq!(host_ep.pitch, 1024);
        assert_eq!(host_ep.height, 1);

        let vmm_ep = super::copy_endpoint(mapped_host, 256, 1024, true).unwrap();
        assert_eq!(
            vmm_ep.memory_type,
            super::driver::CU_MEMORYTYPE_DEVICE as i32
        );
        assert!(vmm_ep.host.is_null());
        assert_eq!(vmm_ep.device, 0x1000_0100);
        assert_eq!(vmm_ep.pitch, 1024);
        assert_eq!(vmm_ep.height, 1);

        let device = super::ResolvedAllocation {
            address: 0x2000_0000,
            nbytes: 4096,
            memory: super::Memory::Device,
        };
        let dev_ep = super::copy_endpoint(device, 64, 512, false).unwrap();
        assert_eq!(
            dev_ep.memory_type,
            super::driver::CU_MEMORYTYPE_DEVICE as i32
        );
        assert!(dev_ep.host.is_null());
        assert_eq!(dev_ep.device, 0x2000_0040);
        assert_eq!(dev_ep.pitch, 512);
        assert_eq!(dev_ep.height, 1);

        let peer = super::ResolvedAllocation {
            address: 0x3000_0000,
            nbytes: 4096,
            memory: super::Memory::Peer,
        };
        let peer_ep = super::copy_endpoint(peer, 128, 256, false).unwrap();
        assert_eq!(
            peer_ep.memory_type,
            super::driver::CU_MEMORYTYPE_DEVICE as i32
        );
        assert!(peer_ep.host.is_null());
        assert_eq!(peer_ep.device, 0x3000_0080);
        assert_eq!(peer_ep.pitch, 256);
        assert_eq!(peer_ep.height, 1);

        let overflowing = super::ResolvedAllocation {
            address: u64::MAX - 8,
            nbytes: 16,
            memory: super::Memory::MappedHost,
        };
        assert!(super::copy_endpoint(overflowing, 16, 8, false).is_err());
    }

    #[test]
    fn check_copy_node_status_preserves_driver_oom_and_context() {
        let src_ref = super::Reference {
            allocation: "vision_weights".into(),
            offset: 0x400,
        };
        let dst_ref = super::Reference {
            allocation: "scratch".into(),
            offset: 0x100,
        };
        let src = super::ResolvedAllocation {
            address: 0xc00b_f000_0000,
            nbytes: 48 << 20,
            memory: super::Memory::MappedHost,
        };
        let dst = super::ResolvedAllocation {
            address: 0x7000_0000_0000,
            nbytes: 64 << 20,
            memory: super::Memory::Device,
        };

        let mut called = false;
        super::check_copy_node_status_with(
            "vision_enc",
            7,
            &src_ref,
            src,
            &dst_ref,
            dst,
            0x2000,
            false,
            0,
            |_, _| {
                called = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(!called);

        let oom = super::check_copy_node_status_with(
            "vision_enc",
            7,
            &src_ref,
            src,
            &dst_ref,
            dst,
            0x2000,
            false,
            super::driver::CUDA_ERROR_OUT_OF_MEMORY,
            |operation, code| {
                Err(super::ExecutionError::Driver(crate::CudaError {
                    operation: operation.to_owned(),
                    code,
                    name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                    description: "out of memory".into(),
                })
                .into())
            },
        )
        .unwrap_err();
        assert!(matches!(
            oom,
            super::Error::Execution(super::ExecutionError::Driver(ref e))
                if e.code == super::driver::CUDA_ERROR_OUT_OF_MEMORY
                    && e.name == "CUDA_ERROR_OUT_OF_MEMORY"
        ));
        let text = oom.to_string();
        for fragment in [
            "cuGraphAddMemcpyNode",
            "graph vision_enc",
            "node 7",
            "src=vision_weights+0x400[MappedHost base=0xc00bf0000000 len=0x3000000]",
            "dst=scratch+0x100[Device base=0x700000000000 len=0x4000000]",
            "nbytes=0x2000",
            "host_vmm=false",
        ] {
            assert!(
                text.contains(fragment),
                "expected fragment {fragment:?} in error {text:?}"
            );
        }

        let invalid_val = super::check_copy_node_status_with(
            "vision_enc",
            7,
            &src_ref,
            src,
            &dst_ref,
            dst,
            0x2000,
            true,
            1,
            |operation, code| {
                Err(super::ExecutionError::Driver(crate::CudaError {
                    operation: operation.to_owned(),
                    code,
                    name: "CUDA_ERROR_INVALID_VALUE".into(),
                    description: "invalid argument".into(),
                })
                .into())
            },
        )
        .unwrap_err();
        assert!(matches!(
            invalid_val,
            super::Error::Execution(super::ExecutionError::Driver(ref e)) if e.code == 1
        ));
        assert!(invalid_val.to_string().contains("host_vmm=true"));
    }

    #[cfg(unix)]
    #[test]
    fn mapped_host_straddling_allocation_graph_copy_cuda() {
        use std::collections::HashMap;
        use std::ptr::null_mut;

        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = super::Driver::load().expect("load CUDA driver");
        let mut device = 0i32;
        let mut context: super::Handle = null_mut();
        let mut host_reg_supported = 0i32;
        let mut can_use_host_ptr = 0i32;
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(HOST_REGISTER_SUPPORTED)",
                    (driver.device_attribute)(
                        &mut host_reg_supported,
                        super::driver::CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
                        device,
                    ),
                )
                .unwrap();
            driver
                .check(
                    "cuDeviceGetAttribute(CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM)",
                    (driver.device_attribute)(
                        &mut can_use_host_ptr,
                        super::driver::CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
                        device,
                    ),
                )
                .unwrap();
            if host_reg_supported == 0 || can_use_host_ptr == 0 {
                // Skip on devices that back MappedHost with VMM instead of cuMemHostRegister_v2.
                return;
            }
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }

        struct Cleanup {
            driver: super::Driver,
            context: super::Handle,
            stream: super::Handle,
            graph: super::Handle,
            exec: super::Handle,
            device_buf: u64,
            registered_chunks: Vec<u64>,
            host_map: (*mut std::ffi::c_void, usize),
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.driver.context_set)(self.context);
                    if !self.stream.is_null() {
                        let _ = (self.driver.stream_sync)(self.stream);
                        let _ = (self.driver.stream_destroy)(self.stream);
                    }
                    if !self.exec.is_null() {
                        let _ = (self.driver.executable_destroy)(self.exec);
                    }
                    if !self.graph.is_null() {
                        let _ = (self.driver.graph_destroy)(self.graph);
                    }
                    if self.device_buf != 0 {
                        let _ = (self.driver.free)(self.device_buf);
                    }
                    for &chunk_addr in &self.registered_chunks {
                        let _ = (self.driver.host_unregister)(chunk_addr as super::Handle);
                    }
                    if !self.host_map.0.is_null() && self.host_map.1 > 0 {
                        libc::munmap(self.host_map.0, self.host_map.1);
                    }
                    let _ = (self.driver.context_destroy)(self.context);
                }
            }
        }

        let mut cleanup = Cleanup {
            driver,
            context,
            stream: null_mut(),
            graph: null_mut(),
            exec: null_mut(),
            device_buf: 0,
            registered_chunks: Vec::new(),
            host_map: (null_mut(), 0),
        };

        // Reserve a 2 * 512 MiB PROT_NONE probe to locate a free 512 MiB virtual boundary without
        // committing physical RAM, then map a 4 MiB span centered on that boundary.
        let align = super::REGISTER_CHUNK_BYTES as u64;
        let span_bytes = 4usize << 20;
        let half_span = (span_bytes / 2) as u64;
        let probe_len = 2 * super::REGISTER_CHUNK_BYTES;
        let probe = unsafe {
            libc::mmap(
                null_mut(),
                probe_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(probe, libc::MAP_FAILED);
        let probe_start = probe as u64;
        let boundary = ((probe_start + half_span + align - 1) & !(align - 1)).max(align);
        assert!(boundary >= probe_start + half_span);
        assert!(boundary + half_span <= probe_start + probe_len as u64);
        unsafe {
            libc::munmap(probe, probe_len);
        }

        let span_addr = boundary - half_span;
        let mapped = unsafe {
            libc::mmap(
                span_addr as super::Handle,
                span_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(mapped as u64, span_addr, "fixed mmap at 512 MiB boundary failed");
        cleanup.host_map = (mapped, span_bytes);

        // Place a 2 MiB MappedHost allocation straddling the 512 MiB boundary [boundary - 1 MiB,
        // boundary + 1 MiB) and slice registration chunks with allocation preservation.
        let alloc_bytes = 2usize << 20;
        let alloc_addr = boundary - (1u64 << 20);
        let page_size = crate::os::page_size() as u64;
        let chunks = super::registration_chunks_preserving_allocations(
            span_addr,
            span_bytes,
            &[(alloc_addr, alloc_addr + alloc_bytes as u64)],
            page_size,
        );
        assert_eq!(
            chunks,
            vec![
                (span_addr, 3usize << 20),
                (alloc_addr + alloc_bytes as u64, 1usize << 20),
            ]
        );

        let expected: Vec<u8> = (0..alloc_bytes).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        unsafe {
            std::ptr::copy_nonoverlapping(
                expected.as_ptr(),
                alloc_addr as *mut u8,
                alloc_bytes,
            );
            for &(chunk_addr, chunk_bytes) in &chunks {
                cleanup
                    .driver
                    .check(
                        "cuMemHostRegister_v2",
                        (cleanup.driver.host_register)(
                            chunk_addr as super::Handle,
                            chunk_bytes,
                            super::driver::CU_MEMHOSTREGISTER_DEVICEMAP,
                        ),
                    )
                    .unwrap();
                cleanup.registered_chunks.push(chunk_addr);
            }
            cleanup
                .driver
                .check("cuMemAlloc_v2", (cleanup.driver.allocate)(&mut cleanup.device_buf, alloc_bytes))
                .unwrap();
            cleanup
                .driver
                .check("cuGraphCreate", (cleanup.driver.graph_create)(&mut cleanup.graph, 0))
                .unwrap();
            cleanup
                .driver
                .check(
                    "cuStreamCreate",
                    (cleanup.driver.stream_create)(&mut cleanup.stream, 1),
                )
                .unwrap();
        }

        let functions: HashMap<usize, super::Handle> = HashMap::new();
        let function_symbols: HashMap<usize, &str> = HashMap::new();
        let node_ctx = super::GraphNodeBuildContext {
            driver: &cleanup.driver,
            rank: 0,
            graph_index: 0,
            graph_name: "straddling_mapped_host_copy",
            graph_context: cleanup.context,
            upload_stream: null_mut(),
            avail_sms: 1,
            partition_sms: None,
            partition_cluster: None,
            scope: "device",
            effective_hint: "",
            functions: &functions,
            function_symbols: &function_symbols,
            events: None,
            host_vmm: false,
        };
        let copy_node = super::Node::Copy {
            source: super::Reference {
                allocation: "host_straddler".into(),
                offset: 0,
            },
            destination: super::Reference {
                allocation: "dev_scratch".into(),
                offset: 0,
            },
            nbytes: alloc_bytes,
        };
        let mut dynamic_shared = HashMap::new();
        let mut confirmed_max_cluster = 0u32;
        let mut required_cluster_cache = HashMap::new();
        let allocs = HashMap::from([
            (
                "host_straddler",
                super::ResolvedAllocation {
                    address: alloc_addr,
                    nbytes: alloc_bytes,
                    memory: super::Memory::MappedHost,
                },
            ),
            (
                "dev_scratch",
                super::ResolvedAllocation {
                    address: cleanup.device_buf,
                    nbytes: alloc_bytes,
                    memory: super::Memory::Device,
                },
            ),
        ]);
        let mut actual = vec![0u8; alloc_bytes];
        unsafe {
            super::add_graph_node(
                &node_ctx,
                cleanup.graph,
                0,
                &copy_node,
                &mut dynamic_shared,
                &mut confirmed_max_cluster,
                &mut required_cluster_cache,
                &|name| Ok(allocs[name]),
            )
            .expect("add_graph_node must accept straddling MappedHost -> Device Node::Copy");
            cleanup
                .driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (cleanup.driver.graph_instantiate)(&mut cleanup.exec, cleanup.graph, 0),
                )
                .unwrap();
            cleanup
                .driver
                .check(
                    "cuGraphLaunch",
                    (cleanup.driver.graph_launch)(cleanup.exec, cleanup.stream),
                )
                .unwrap();
            cleanup
                .driver
                .check(
                    "cuStreamSynchronize",
                    (cleanup.driver.stream_sync)(cleanup.stream),
                )
                .unwrap();
            cleanup
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (cleanup.driver.download)(
                        actual.as_mut_ptr().cast(),
                        cleanup.device_buf,
                        alloc_bytes,
                    ),
                )
                .unwrap();
        }
        assert_eq!(actual, expected);
    }
}

#[cfg(test)]
mod mapped_host_vma_tests {
    #[test]
    fn mapped_host_vma_spans_align_outward_and_merge_64k_kernel_pages() {
        use super::align_and_merge_mapped_host_spans;

        let base = 12u64 << 40;
        // A 4 KiB-host layout: a 0x91000-byte region, then 0x1000-byte regions every 8 KiB.
        // On a 64 KiB kernel the second region starts at 0xc0000092000.
        let spans = vec![
            (base, 0x91000, 2),
            (base + 0x92000, 0x1000, 2),
            (base + 0x94000, 0x1000, 2),
            (base + 0x96000, 0x1000, 2),
        ];
        assert_eq!(
            align_and_merge_mapped_host_spans(spans.clone(), 4096).unwrap(),
            spans
        );
        assert_eq!(
            align_and_merge_mapped_host_spans(spans, 65536).unwrap(),
            vec![(base, 0xa0000, 2)]
        );

        // A single unaligned span maps the full 64 KiB page containing it.
        assert_eq!(
            align_and_merge_mapped_host_spans(vec![(base + 0x92000, 0x1000, 2)], 65536).unwrap(),
            vec![(base + 0x90000, 0x10000, 2)]
        );
    }

    #[test]
    fn mapped_host_vma_spans_merge_compatible_flags_and_reject_overlapping_incompatible_flags() {
        use super::align_and_merge_mapped_host_spans;

        let base = 12u64 << 40;
        assert_eq!(
            align_and_merge_mapped_host_spans(
                vec![(base, 0x10000, 2), (base + 0x10000, 0x10000, 2)],
                65536,
            )
            .unwrap(),
            vec![(base, 0x20000, 2)]
        );
        assert_eq!(
            align_and_merge_mapped_host_spans(
                vec![(base, 0x10000, 2), (base + 0x10000, 0x10000, 3)],
                65536,
            )
            .unwrap(),
            vec![(base, 0x10000, 2), (base + 0x10000, 0x10000, 3)]
        );

        let merged = align_and_merge_mapped_host_spans(
            vec![(base + 0x2000, 0x1000, 2), (base + 0x8000, 0x1000, 3)],
            65536,
        )
        .unwrap();
        assert_eq!(merged, vec![(base, 0x10000, 3)]);

        let error = align_and_merge_mapped_host_spans(
            vec![(base + 0x2000, 0x1000, 2), (base + 0x8000, 0x1000, 4)],
            65536,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("incompatible cuMemHostRegister_v2 flags"),
            "{error}"
        );
        assert!(
            error.contains("flags 2") && error.contains("flags 4"),
            "{error}"
        );
        assert!(error.contains("0x10000-byte alignment"), "{error}");
    }

    #[test]
    fn mapped_host_vma_spans_reject_invalid_page_size_and_overflow() {
        use super::align_and_merge_mapped_host_spans;

        for page_size in [0, 6000] {
            let error = align_and_merge_mapped_host_spans(vec![(0x10000, 0x1000, 2)], page_size)
                .unwrap_err()
                .to_string();
            assert!(error.contains("invalid host page size"), "{error}");
        }
        let error = align_and_merge_mapped_host_spans(
            vec![(u64::MAX - 0x1fff, 0x1000, 2)],
            65536,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("exceeds the address space"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn mapped_host_vma_error_distinguishes_collision_from_invalid_alignment() {
        use super::mapped_host_vma_error;

        let span_addr = 0xc0000092000u64;
        let collision = mapped_host_vma_error(
            span_addr,
            0x1000,
            65536,
            std::io::Error::from_raw_os_error(libc::EEXIST),
        )
        .to_string();
        assert!(collision.contains("host address collision"), "{collision}");
        assert!(collision.contains("0xc0000092000"), "{collision}");

        let invalid_request = mapped_host_vma_error(
            span_addr,
            0x1000,
            65536,
            std::io::Error::from_raw_os_error(libc::EINVAL),
        )
        .to_string();
        assert!(
            invalid_request.contains("invalid mapped host VMA"),
            "{invalid_request}"
        );
        assert!(
            invalid_request.contains("page size 0x10000"),
            "{invalid_request}"
        );
        assert!(
            invalid_request.contains("must be page-aligned"),
            "{invalid_request}"
        );
        assert!(
            !invalid_request.contains("collision"),
            "{invalid_request}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reserve_mapped_host_vmas_reports_occupied_span_as_host_address_collision() {
        use super::{
            Core, HashMap, Memory, format::{Allocation, Context}, reserve_mapped_host_vmas,
        };

        let page_size = crate::os::page_size();
        static OCCUPIED: u8 = 0;
        let occupied = std::ptr::addr_of!(OCCUPIED) as u64;
        let core = Core {
            resources: HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "occupied".into(),
                nbytes: page_size,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(occupied),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            strided_initializers: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        let peer_readers = HashMap::new();
        let existing = HashMap::new();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let error = unsafe {
            reserve_mapped_host_vmas(&peer_readers, &existing, &core, &cancel)
                .err()
                .expect("occupied fixed VA must fail")
        };
        let text = error.to_string();
        assert!(text.contains("host address collision"), "{text}");
        assert!(!text.contains("invalid mapped host VMA"), "{text}");
    }
}

#[cfg(test)]
mod retained_dependency_tests {
    use super::*;

    #[test]
    fn validate_retained_dependencies_accepts_reordered_matches() {
        let a = 0x100usize as Handle;
        let b = 0x200usize as Handle;
        let c = 0x300usize as Handle;
        let pdl = [1, 0, 1, 0, 0, 0, 0, 0];
        let port2 = [2, 0, 0, 0, 0, 0, 0, 0];
        let declared = vec![(a as usize, b as usize, pdl), (b as usize, c as usize, port2)];
        assert!(
            validate_retained_dependencies("g", declared, &[b, a], &[c, b], &[port2, pdl]).is_ok()
        );
    }

    #[test]
    fn validate_retained_dependencies_rejects_dropped_type() {
        let a = 0x100usize as Handle;
        let b = 0x200usize as Handle;
        let pdl = [1, 0, 1, 0, 0, 0, 0, 0];
        let dropped = [1, 0, 0, 0, 0, 0, 0, 0];
        let declared = vec![(a as usize, b as usize, pdl)];
        assert!(validate_retained_dependencies("g", declared, &[a], &[b], &[dropped]).is_err());
    }

    #[test]
    fn validate_retained_dependencies_rejects_dropped_port2() {
        let a = 0x100usize as Handle;
        let b = 0x200usize as Handle;
        let port2 = [2, 0, 0, 0, 0, 0, 0, 0];
        let plain = [0; 8];
        let declared = vec![(a as usize, b as usize, port2)];
        assert!(validate_retained_dependencies("g", declared, &[a], &[b], &[plain]).is_err());
    }

    #[test]
    fn validate_retained_dependencies_rejects_swapped_annotations() {
        let a = 0x100usize as Handle;
        let b = 0x200usize as Handle;
        let c = 0x300usize as Handle;
        let pdl = [1, 0, 1, 0, 0, 0, 0, 0];
        let plain = [0; 8];
        let declared = vec![(a as usize, b as usize, pdl), (b as usize, c as usize, plain)];
        assert!(
            validate_retained_dependencies("g", declared, &[a, b], &[b, c], &[plain, pdl]).is_err()
        );
    }

    #[test]
    fn validate_retained_dependencies_rejects_count_mismatch() {
        let a = 0x100usize as Handle;
        let b = 0x200usize as Handle;
        let declared = vec![(a as usize, b as usize, [0; 8])];
        assert!(validate_retained_dependencies("g", declared, &[], &[], &[]).is_err());
    }

    #[test]
    fn validate_retained_dependencies_rejects_independent_length_mismatches() {
        let a = 0x100usize as Handle;
        let b = 0x200usize as Handle;
        let declared = vec![(a as usize, b as usize, [0; 8])];
        // An extra source entry: the paired annotations still form the declared
        // multiset, so only the explicit length guard can reject it.
        assert!(
            validate_retained_dependencies("g", declared.clone(), &[a, b], &[b], &[[0; 8]])
                .is_err()
        );
        // An extra destination entry leaves the same declared multiset.
        assert!(
            validate_retained_dependencies("g", declared.clone(), &[a], &[b, a], &[[0; 8]])
                .is_err()
        );
        // An extra annotation entry likewise changes only the slice length.
        assert!(
            validate_retained_dependencies("g", declared.clone(), &[a], &[b], &[[0; 8], [0; 8]])
                .is_err()
        );
        // A short source slice with fully populated peers is rejected too.
        let declared = vec![(a as usize, b as usize, [0; 8]), (b as usize, a as usize, [0; 8])];
        assert!(
            validate_retained_dependencies("g", declared, &[a], &[b, a], &[[0; 8], [0; 8]])
                .is_err()
        );
    }
}

#[cfg(test)]
mod early_tuning_tests {
    use super::*;

    fn test_fixed_storage(address: u64, nbytes: usize, memory: Memory) -> Storage {
        Storage {
            base: address,
            address,
            nbytes,
            memory,
            fixed: true,
            mappings: vec![(address, nbytes)],
        }
    }

    fn test_early_tuning_fixture() -> (Core, HashMap<String, Storage>) {
        use format::{Allocation, Context, Function, Global, Graph, Module};
        let core = Core {
            resources: HashMap::new(),
            events: vec!["grammar_ready".into()],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "weights".into(),
                    nbytes: 1 << 20,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1_0000_0000),
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "small_pool".into(),
                    nbytes: 1 << 20,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x2_0000_0000),
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "kv_pages".into(),
                    nbytes: 0,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x3_0000_0000),
                    memory: Memory::Device,
                    sizing: Some(wire::Sizing {
                        capacity: wire::Capacity::KvPages as i32,
                        unit_bytes: 1 << 20,
                        maximum: 64,
                        minimum: 1,
                        pin_in_device: false,
                    }),
                },
                Allocation {
                    name: "state_rows".into(),
                    nbytes: 0,
                    alignment: 2 << 20,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x4_0000_0000),
                    memory: Memory::Device,
                    sizing: Some(wire::Sizing {
                        capacity: wire::Capacity::StateRows as i32,
                        unit_bytes: 1 << 20,
                        maximum: 16,
                        minimum: 1,
                        pin_in_device: false,
                    }),
                },
                Allocation {
                    name: "peer_slab".into(),
                    nbytes: 1 << 20,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x5_0000_0000),
                    memory: Memory::Peer,
                    sizing: None,
                },
                Allocation {
                    name: "ptr_table_hop1".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "kv_pages".into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                    address: Some(0x6_0000_0000),
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "ptr_table_hop2".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "ptr_table_hop1".into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                    address: Some(0x6_1000_0000),
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "mc_ptr_table".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "small_pool".into(),
                            offset: 2560,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                    address: Some(0x6_2000_0000),
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "host_status_alloc".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x7_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![],
            modules: vec![
                Module {
                    name: "mod_exclusive_stateless".into(),
                    file: "m0".into(),
                    globals: vec![],
                },
                Module {
                    name: "mod_shared".into(),
                    file: "m1".into(),
                    globals: vec![],
                },
                Module {
                    name: "mod_exclusive_stateful".into(),
                    file: "m2".into(),
                    globals: vec![Global {
                        symbol: "g_state".into(),
                        file: "g2".into(),
                        nbytes: 16,
                        relocations: vec![],
                    }],
                },
                Module {
                    name: "mod_worker".into(),
                    file: "m3".into(),
                    globals: vec![],
                },
                Module {
                    name: crate::queued_copy::MODULE_NAME.into(),
                    file: "m4".into(),
                    globals: vec![],
                },
                Module {
                    name: "codec_gpu".into(),
                    file: "m5".into(),
                    globals: vec![],
                },
                Module {
                    name: "mod_second_tuner".into(),
                    file: "m6".into(),
                    globals: vec![],
                },
            ],
            functions: vec![
                Function {
                    id: 0,
                    module: "mod_exclusive_stateless".into(),
                    symbol: "repack_k".into(),
                    parameter_sizes: vec![8],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "mod_shared".into(),
                    symbol: "shared_k".into(),
                    parameter_sizes: vec![8],
                    attributes: vec![],
                },
                Function {
                    id: 2,
                    module: "mod_exclusive_stateful".into(),
                    symbol: "stateful_k".into(),
                    parameter_sizes: vec![8],
                    attributes: vec![],
                },
                Function {
                    id: 3,
                    module: "mod_worker".into(),
                    symbol: "worker_k".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                Function {
                    id: 4,
                    module: "mod_second_tuner".into(),
                    symbol: "tuner2_k".into(),
                    parameter_sizes: vec![8],
                    attributes: vec![],
                },
            ],
            graphs: vec![
                Graph {
                    name: "repack".into(),
                    flags: 0,
                    resource: "g_repack".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![0, 1, 2],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                Graph {
                    name: "deferred_tuner".into(),
                    flags: 0,
                    resource: "g_deferred".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![4],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                Graph {
                    name: "decode1".into(),
                    flags: 0,
                    resource: "g_decode1".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![1],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                Graph {
                    name: "bg_worker".into(),
                    flags: 0,
                    resource: "g_worker".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![3],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
            ],
            reservations: vec![],
            execution: Some(wire::Execution {
                abi_version: 6,
                max_active: 1,
                input_frame_bytes: 64,
                buffers: vec![
                    wire::Buffer {
                        name: "memory_capacity".into(),
                        dtype: "int64".into(),
                        nbytes: 16,
                        shape: vec![2],
                        strides: vec![1],
                        reference: Some(wire::Reference {
                            allocation: "small_pool".into(),
                            offset: 2560,
                        }),
                    },
                    wire::Buffer {
                        name: "repack_status".into(),
                        dtype: "int32".into(),
                        nbytes: 4,
                        shape: vec![1],
                        strides: vec![1],
                        reference: Some(wire::Reference {
                            allocation: "host_status_alloc".into(),
                            offset: 0,
                        }),
                    },
                    wire::Buffer {
                        name: "repack_ready".into(),
                        dtype: "int32".into(),
                        nbytes: 4,
                        shape: vec![1],
                        strides: vec![1],
                        reference: Some(wire::Reference {
                            allocation: "weights".into(),
                            offset: 64,
                        }),
                    },
                    wire::Buffer {
                        name: "repack_same_pool_out".into(),
                        dtype: "int32".into(),
                        nbytes: 4,
                        shape: vec![1],
                        strides: vec![1],
                        reference: Some(wire::Reference {
                            allocation: "small_pool".into(),
                            offset: 128,
                        }),
                    },
                    wire::Buffer {
                        name: "kv_out".into(),
                        dtype: "int32".into(),
                        nbytes: 4,
                        shape: vec![1],
                        strides: vec![1],
                        reference: Some(wire::Reference {
                            allocation: "kv_pages".into(),
                            offset: 0,
                        }),
                    },
                ],
                graphs: vec![wire::ExecutionGraph {
                    name: "decode1".into(),
                    kind: "decode".into(),
                    sampling_mode: "gpu".into(),
                    batch_capacity: 1,
                    token_capacity: 1,
                    tuned_bindings: vec![
                        wire::TunedBinding {
                            buffer: "repack_ready".into(),
                            tuning_graph: "repack".into(),
                        },
                        wire::TunedBinding {
                            buffer: "repack_same_pool_out".into(),
                            tuning_graph: "deferred_tuner".into(),
                        },
                    ],
                    ..Default::default()
                }],
                tuning_graphs: vec![
                    wire::TuningGraph {
                        name: "repack".into(),
                        outputs: vec!["repack_ready".into()],
                        status_buffer: "repack_status".into(),
                    },
                    wire::TuningGraph {
                        name: "deferred_tuner".into(),
                        outputs: vec!["repack_same_pool_out".into()],
                        status_buffer: "repack_status".into(),
                    },
                ],
                ..Default::default()
            }),
            context: Context::default(),
            external_extents: vec![],
        };
        let mut allocations = HashMap::new();
        allocations.insert(
            "weights".into(),
            test_fixed_storage(0x1_0000_0000, 1 << 20, Memory::Device),
        );
        allocations.insert(
            "small_pool".into(),
            test_fixed_storage(0x2_0000_0000, 1 << 20, Memory::Device),
        );
        // Runtime-sized allocations have `nbytes == 0` before `prepare_caches`, while their
        // reserved virtual extent comes from `Allocation::extent()`.
        allocations.insert(
            "kv_pages".into(),
            Storage {
                base: 0,
                address: 0x3_0000_0000,
                nbytes: 0,
                memory: Memory::Device,
                fixed: true,
                mappings: vec![],
            },
        );
        allocations.insert(
            "state_rows".into(),
            Storage {
                base: 0,
                address: 0x4_0000_0000,
                nbytes: 0,
                memory: Memory::Device,
                fixed: true,
                mappings: vec![],
            },
        );
        allocations.insert(
            "peer_slab".into(),
            test_fixed_storage(0x5_0000_0000, 1 << 20, Memory::Peer),
        );
        allocations.insert(
            "ptr_table_hop1".into(),
            test_fixed_storage(0x6_0000_0000, 4096, Memory::Device),
        );
        allocations.insert(
            "ptr_table_hop2".into(),
            test_fixed_storage(0x6_1000_0000, 4096, Memory::Device),
        );
        allocations.insert(
            "mc_ptr_table".into(),
            test_fixed_storage(0x6_2000_0000, 4096, Memory::Device),
        );
        allocations.insert(
            "host_status_alloc".into(),
            test_fixed_storage(0x7_0000_0000, 4096, Memory::MappedHost),
        );
        (core, allocations)
    }

    #[test]
    fn early_tuning_unready_gate_accepts_clean_and_rejects_unready_or_transitive_access() {
        let (core, allocations) = test_early_tuning_fixture();
        // A payload-scanned unready sub-span inside `weights` ([0x1_0000_1000, +48)) taints only
        // that 48-byte span while leaving sibling weight/status/output buffers inside `weights`
        // clean (matching real PyTorch caching-allocator slabs that co-locate KV pointer tables
        // and weights in one 30 GiB allocation).
        let sub_span = (0x1_0000_0000u64 + 4096, 0x1_0000_0000u64 + 4096 + 48);
        let unready_with_payload =
            collect_unready_referencing_allocations(&core, &allocations, &[sub_span]);
        assert!(!unready_with_payload.allocations.contains("weights"));
        assert!(intervals_overlap(
            sub_span.0,
            48,
            &unready_with_payload.intervals
        ));
        assert!(!intervals_overlap(
            0x1_0000_0000u64 + 64,
            8,
            &unready_with_payload.intervals
        ));

        // Clean case: no payload-scanned unready tables.
        let unready = collect_unready_referencing_allocations(&core, &allocations, &[]);
        assert!(!unready.fail_closed);
        assert!(unready.allocations.contains("kv_pages"));
        assert!(unready.allocations.contains("state_rows"));
        assert!(unready.allocations.contains("ptr_table_hop1"));
        assert!(unready.allocations.contains("ptr_table_hop2"));
        assert!(unready.allocations.contains("mc_ptr_table"));
        assert!(!unready.allocations.contains("weights"));
        assert!(!unready.allocations.contains("small_pool"));

        let function_modules: HashMap<usize, &str> = core
            .functions
            .iter()
            .map(|f| (f.id, f.module.as_str()))
            .collect();
        let no_unready_mods = HashSet::new();

        // Clean kernel touching fixed weights and unrelated offset inside `small_pool` passes,
        // even when a disjoint 48-byte KV pointer table lives in the same `weights` slab.
        let clean_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![
                Blob {
                    data: vec![0u8; 8],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "weights".into(),
                            offset: 64,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                },
                Blob {
                    data: vec![0u8; 8],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "small_pool".into(),
                            offset: 128,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                },
            ],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(!node_unready_usage(
            &clean_kernel,
            &function_modules,
            &allocations,
            &unready_with_payload,
            &no_unready_mods,
        ));
        // Passing a pointer inside the 48-byte KV pointer table sub-span in `weights` is rejected.
        let sub_span_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: sub_span.0.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(node_unready_usage(
            &sub_span_kernel,
            &function_modules,
            &allocations,
            &unready_with_payload,
            &no_unready_mods,
        ));
        // Clean kernel also passes with zero payload tables.
        assert!(!node_unready_usage(
            &clean_kernel,
            &function_modules,
            &allocations,
            &unready,
            &no_unready_mods,
        ));

        // Direct KV_PAGES / STATE_ROWS inline VA inside runtime-sized extent (even with nbytes == 0).
        let inline_kv = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (0x3_0000_0000u64 + 4096).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(node_unready_usage(
            &inline_kv,
            &function_modules,
            &allocations,
            &unready,
            &no_unready_mods,
        ));

        let state_copy = Node::Copy {
            source: Reference {
                allocation: "state_rows".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "weights".into(),
                offset: 0,
            },
            nbytes: 16,
        };
        assert!(node_unready_usage(
            &state_copy,
            &function_modules,
            &allocations,
            &unready,
            &no_unready_mods,
        ));

        // Direct `memory_capacity` access (relocation, inline VA, memset overlap, TensorMap).
        let mc_reloc = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![0u8; 8],
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "small_pool".into(),
                        offset: 2560,
                    },
                    kind: RelocationKind::Pointer,
                }],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(node_unready_usage(
            &mc_reloc,
            &function_modules,
            &allocations,
            &unready,
            &no_unready_mods,
        ));

        let mc_memset_overlap = Node::Memset {
            destination: Reference {
                allocation: "small_pool".into(),
                offset: 2500,
            },
            pitch: 128,
            value: 0,
            element_size: 1,
            width: 128,
            height: 1,
        };
        assert!(node_unready_usage(
            &mc_memset_overlap,
            &function_modules,
            &allocations,
            &unready,
            &no_unready_mods,
        ));

        let mc_tma = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![0u8; 128],
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "small_pool".into(),
                        offset: 0,
                    },
                    kind: RelocationKind::TensorMap,
                }],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(node_unready_usage(
            &mc_tma,
            &function_modules,
            &allocations,
            &unready,
            &no_unready_mods,
        ));

        // Two-hop transitive relocation chain (`ptr_table_hop2 -> ptr_table_hop1 -> kv_pages`)
        // and `mc_ptr_table -> memory_capacity`.
        for indirect_alloc in ["ptr_table_hop2", "mc_ptr_table"] {
            let indirect = Node::Kernel {
                function: 0,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared: 0,
                arguments: vec![Blob {
                    data: vec![0u8; 8],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: indirect_alloc.into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                }],
                attributes: vec![],
                cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
            };
            assert!(
                node_unready_usage(
                    &indirect,
                    &function_modules,
                    &allocations,
                    &unready,
                    &no_unready_mods,
                ),
                "expected transitive access via {indirect_alloc} to be flagged unready"
            );
        }

        // Module global targeting unready storage disqualifies any kernel from that module.
        let mut unready_mods = HashSet::new();
        unready_mods.insert("mod_exclusive_stateless".into());
        assert!(node_unready_usage(
            &clean_kernel,
            &function_modules,
            &allocations,
            &unready,
            &unready_mods,
        ));

        // Buffer validation accepts fixed Device/MappedHost buffers (including a disjoint offset
        // in `small_pool`) and rejects runtime-sized `kv_out` or `memory_capacity` outputs.
        let exec = core.execution.as_ref().unwrap();
        let status_addr =
            validate_early_tuning_buffers(&core, &allocations, &exec.tuning_graphs[0], &unready)
                .expect("clean tuning buffers must validate");
        assert_eq!(status_addr, 0x7_0000_0000);
        assert!(
            validate_early_tuning_buffers(&core, &allocations, &exec.tuning_graphs[1], &unready)
                .is_some()
        );
        let bad_kv_tuner = wire::TuningGraph {
            name: "bad".into(),
            outputs: vec!["kv_out".into()],
            status_buffer: "repack_status".into(),
        };
        assert!(
            validate_early_tuning_buffers(&core, &allocations, &bad_kv_tuner, &unready).is_none()
        );
        let bad_mc_tuner = wire::TuningGraph {
            name: "bad_mc".into(),
            outputs: vec!["memory_capacity".into()],
            status_buffer: "repack_status".into(),
        };
        assert!(
            validate_early_tuning_buffers(&core, &allocations, &bad_mc_tuner, &unready).is_none()
        );

        // Overflowing address spans in either seed unready intervals or transitive relocation
        // allocations must fail closed (`fail_closed == true`).
        let (seed_core, mut seed_overflow_allocs) = test_early_tuning_fixture();
        seed_overflow_allocs.insert(
            "kv_pages".into(),
            test_fixed_storage(u64::MAX - 4, 16, Memory::Device),
        );
        let seed_overflow =
            collect_unready_referencing_allocations(&seed_core, &seed_overflow_allocs, &[]);
        assert!(seed_overflow.fail_closed);
        assert!(
            validate_early_tuning_buffers(&core, &allocations, &exec.tuning_graphs[0], &seed_overflow)
                .is_none()
        );

        let (trans_core, mut trans_overflow_allocs) = test_early_tuning_fixture();
        trans_overflow_allocs.insert(
            "ptr_table_hop1".into(),
            test_fixed_storage(u64::MAX - 4, 16, Memory::Device),
        );
        let trans_overflow =
            collect_unready_referencing_allocations(&trans_core, &trans_overflow_allocs, &[]);
        assert!(trans_overflow.fail_closed);

        // Empty outputs rejected even when `unready.fail_closed == false`.
        let empty_out_tuner = wire::TuningGraph {
            name: "empty_out".into(),
            outputs: vec![],
            status_buffer: "repack_status".into(),
        };
        assert!(
            validate_early_tuning_buffers(&core, &allocations, &empty_out_tuner, &unready).is_none()
        );

        // `alloc_is_fixed` rejects a runtime-sized allocation even when `unready` is empty and
        // the backing storage has nonzero size.
        let empty_unready = UnreadyAccessSet::default();
        let (_, mut non_zero_kv_allocs) = test_early_tuning_fixture();
        non_zero_kv_allocs.insert(
            "kv_pages".into(),
            test_fixed_storage(0x3_0000_0000, 4096, Memory::Device),
        );
        assert!(
            validate_early_tuning_buffers(&core, &non_zero_kv_allocs, &bad_kv_tuner, &empty_unready)
                .is_none()
        );

        // Exact-end buffer validates (`offset + nbytes == storage.nbytes`), while exceeding by
        // 2 bytes fails closed.
        let (mut boundary_core, _) = test_early_tuning_fixture();
        let b_exec = boundary_core.execution.as_mut().unwrap();
        let weights_len = allocations["weights"].nbytes as u64;
        b_exec.buffers.push(wire::Buffer {
            name: "exact_end".into(),
            dtype: "int32".into(),
            shape: vec![1],
            strides: vec![1],
            nbytes: 4,
            reference: Some(wire::Reference {
                allocation: "weights".into(),
                offset: weights_len - 4,
            }),
        });
        b_exec.buffers.push(wire::Buffer {
            name: "oob_by_two".into(),
            dtype: "int32".into(),
            shape: vec![1],
            strides: vec![1],
            nbytes: 4,
            reference: Some(wire::Reference {
                allocation: "weights".into(),
                offset: weights_len - 2,
            }),
        });
        b_exec.buffers.push(wire::Buffer {
            name: "mapped_out".into(),
            dtype: "int32".into(),
            shape: vec![1],
            strides: vec![1],
            nbytes: 4,
            reference: Some(wire::Reference {
                allocation: "host_status_alloc".into(),
                offset: 16,
            }),
        });
        b_exec.buffers.push(wire::Buffer {
            name: "zero_dev_out".into(),
            dtype: "int32".into(),
            shape: vec![0],
            strides: vec![1],
            nbytes: 0,
            reference: Some(wire::Reference {
                allocation: "weights".into(),
                offset: 128,
            }),
        });
        for (name, dtype, shape, strides, nbytes) in [
            ("bad_dtype_st", "int64", vec![1], vec![1], 4),
            ("bad_shape_st", "int32", vec![2], vec![1], 4),
            ("bad_stride_st", "int32", vec![1], vec![2], 4),
            ("bad_nbytes_st", "int32", vec![1], vec![1], 8),
        ] {
            b_exec.buffers.push(wire::Buffer {
                name: name.into(),
                dtype: dtype.into(),
                shape,
                strides,
                nbytes,
                reference: Some(wire::Reference {
                    allocation: "host_status_alloc".into(),
                    offset: 32,
                }),
            });
        }
        let exact_tuner = wire::TuningGraph {
            name: "exact".into(),
            outputs: vec!["exact_end".into()],
            status_buffer: "repack_status".into(),
        };
        assert_eq!(
            validate_early_tuning_buffers(&boundary_core, &allocations, &exact_tuner, &unready),
            Some(0x7_0000_0000)
        );
        let oob_tuner = wire::TuningGraph {
            name: "oob".into(),
            outputs: vec!["oob_by_two".into()],
            status_buffer: "repack_status".into(),
        };
        assert!(
            validate_early_tuning_buffers(&boundary_core, &allocations, &oob_tuner, &unready)
                .is_none()
        );
        // MappedHost and zero-byte Device outputs validate cleanly.
        let host_and_zero_tuner = wire::TuningGraph {
            name: "hz".into(),
            outputs: vec!["mapped_out".into(), "zero_dev_out".into()],
            status_buffer: "repack_status".into(),
        };
        assert_eq!(
            validate_early_tuning_buffers(
                &boundary_core,
                &allocations,
                &host_and_zero_tuner,
                &unready,
            ),
            Some(0x7_0000_0000)
        );
        for bad_status in ["bad_dtype_st", "bad_shape_st", "bad_stride_st", "bad_nbytes_st"] {
            let bad_st_tuner = wire::TuningGraph {
                name: "bad_st".into(),
                outputs: vec!["exact_end".into()],
                status_buffer: bad_status.into(),
            };
            assert!(
                validate_early_tuning_buffers(&boundary_core, &allocations, &bad_st_tuner, &unready)
                    .is_none(),
                "expected invalid status buffer {bad_status} to fail closed"
            );
        }
    }

    #[test]
    fn early_tuning_cross_rank_prefix_gate_enforces_unanimity_order_and_topology() {
        let (core, _) = test_early_tuning_fixture();
        let exec = core.execution.as_ref().unwrap();
        let none_completed = HashSet::new();
        let both: HashSet<String> = ["repack".into(), "deferred_tuner".into()].into();
        let first_only: HashSet<String> = ["repack".into()].into();
        let second_only: HashSet<String> = ["deferred_tuner".into()].into();

        // Unanimous across both ranks selects both in order.
        assert_eq!(
            select_unanimous_early_tuning_prefix(
                exec,
                None,
                &none_completed,
                &[&both, &both],
                false,
                false,
            ),
            vec!["repack".to_string(), "deferred_tuner".to_string()]
        );
        // Rank disagreement on second tuner keeps only the unanimous prefix.
        assert_eq!(
            select_unanimous_early_tuning_prefix(
                exec,
                None,
                &none_completed,
                &[&both, &first_only],
                false,
                false,
            ),
            vec!["repack".to_string()]
        );
        // Ineligible first tuner blocks later tuners so manifest declaration order holds.
        assert!(
            select_unanimous_early_tuning_prefix(
                exec,
                None,
                &none_completed,
                &[&second_only, &second_only],
                false,
                false,
            )
            .is_empty()
        );
        // Multi-host cluster, RoCE, and async_transfers all fail closed.
        assert!(
            select_unanimous_early_tuning_prefix(
                exec,
                None,
                &none_completed,
                &[&both, &both],
                true,
                false,
            )
            .is_empty()
        );
        assert!(
            select_unanimous_early_tuning_prefix(
                exec,
                None,
                &none_completed,
                &[&both, &both],
                false,
                true,
            )
            .is_empty()
        );
        let mut async_exec = exec.clone();
        async_exec.async_transfers.push(wire::AsyncTransfer {
            name: "pool0".into(),
            ..Default::default()
        });
        assert!(
            select_unanimous_early_tuning_prefix(
                &async_exec,
                None,
                &none_completed,
                &[&both],
                false,
                false,
            )
            .is_empty()
        );
    }

    #[test]
    fn tuning_exclusive_stateless_module_selection_protects_shared_stateful_and_runtime_modules() {
        let (core, _) = test_early_tuning_fixture();
        let completed: HashSet<String> = ["repack".into()].into();
        let unloadable = collect_tuning_exclusive_stateless_modules(
            CatalogView::from_core(&core),
            &completed,
            Some("codec_gpu"),
        );
        // Only `mod_exclusive_stateless` is referenced solely by `repack` and has no globals.
        assert_eq!(
            unloadable,
            HashSet::from(["mod_exclusive_stateless".to_string()])
        );

        // If `deferred_tuner` also completes early, `mod_second_tuner` becomes unloadable too,
        // while shared (`mod_shared`), stateful (`mod_exclusive_stateful`), persistent worker
        // (`mod_worker`), queued copy, and GPU codec modules all remain loaded.
        let both: HashSet<String> = ["repack".into(), "deferred_tuner".into()].into();
        let unloadable_both = collect_tuning_exclusive_stateless_modules(
            CatalogView::from_core(&core),
            &both,
            Some("codec_gpu"),
        );
        assert_eq!(
            unloadable_both,
            HashSet::from([
                "mod_exclusive_stateless".to_string(),
                "mod_second_tuner".to_string(),
            ])
        );
    }

    #[test]
    fn progressive_batch_catalog_preserves_tuning_order_and_shared_larger_batch_modules() {
        // Construct a progressive multi-batch core where:
        // - Full catalog declares tuning graphs in order `[t0_batch2, t1_batch1]`.
        //   `t0_batch2` is referenced only by `decode2` (batch >= 2); `t1_batch1` is referenced
        //   by `decode1` (batch 1).
        // - Stateless module `mod_shared_with_batch2` is used by `t1_batch1` AND `decode2`, while
        //   `mod_only_t1` is used exclusively by `t1_batch1`.
        let mut core = Core {
            architecture: [12, 0],
            context: format::Context {
                flags: 0,
                cache: 0,
                limits: vec![],
            },
            allocations: vec![],
            reservations: vec![],
            external_extents: vec![],
            modules: vec![
                format::Module {
                    name: "mod_only_t1".into(),
                    file: "m0".into(),
                    globals: vec![],
                },
                format::Module {
                    name: "mod_shared_with_batch2".into(),
                    file: "m1".into(),
                    globals: vec![],
                },
                format::Module {
                    name: "mod_decode1".into(),
                    file: "m2".into(),
                    globals: vec![],
                },
            ],
            functions: vec![
                format::Function {
                    id: 0,
                    module: "mod_only_t1".into(),
                    symbol: "k_t1_only".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                format::Function {
                    id: 1,
                    module: "mod_shared_with_batch2".into(),
                    symbol: "k_shared_batch2".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                format::Function {
                    id: 2,
                    module: "mod_decode1".into(),
                    symbol: "k_decode1".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
            ],
            graphs: vec![
                format::Graph {
                    name: "t0_batch2".into(),
                    resource: "g_t0".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![1],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                format::Graph {
                    name: "t1_batch1".into(),
                    resource: "g_t1".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![0, 1],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                format::Graph {
                    name: "decode1".into(),
                    resource: "g_d1".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![2],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
                format::Graph {
                    name: "decode2".into(),
                    resource: "g_d2".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![1],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                },
            ],
            strided_initializers: vec![],
            execution: Some(wire::Execution {
                abi_version: crate::execution::ABI_VERSION,
                max_active: 2,
                graphs: vec![
                    wire::ExecutionGraph {
                        name: "decode1".into(),
                        kind: "decode".into(),
                        batch_capacity: 1,
                        token_capacity: 1,
                        tuned_bindings: vec![wire::TunedBinding {
                            buffer: "out1".into(),
                            tuning_graph: "t1_batch1".into(),
                        }],
                        ..Default::default()
                    },
                    wire::ExecutionGraph {
                        name: "decode2".into(),
                        kind: "decode".into(),
                        batch_capacity: 2,
                        token_capacity: 2,
                        tuned_bindings: vec![
                            wire::TunedBinding {
                                buffer: "out0".into(),
                                tuning_graph: "t0_batch2".into(),
                            },
                            wire::TunedBinding {
                                buffer: "out1".into(),
                                tuning_graph: "t1_batch1".into(),
                            },
                        ],
                        ..Default::default()
                    },
                ],
                tuning_graphs: vec![
                    wire::TuningGraph {
                        name: "t0_batch2".into(),
                        outputs: vec!["out0".into()],
                        status_buffer: "st0".into(),
                    },
                    wire::TuningGraph {
                        name: "t1_batch1".into(),
                        outputs: vec!["out1".into()],
                        status_buffer: "st1".into(),
                    },
                ],
                ..Default::default()
            }),
            resources: HashMap::new(),
            events: vec![],
        };

        let catalog = super::selection::BatchCatalog::take(&mut core);
        let full_order = referenced_tuning_graph_names(catalog.view().execution.unwrap());
        assert_eq!(full_order, vec!["t0_batch2", "t1_batch1"]);

        // Iteration 0 prunes `core` to batch 1 (dropping `decode2` and `t0_batch2`).
        catalog.select(&mut core, 1, None).unwrap();
        let batch1_exec = core.execution.as_ref().unwrap();
        assert_eq!(referenced_tuning_graph_names(batch1_exec), vec!["t1_batch1"]);

        // Evaluating against `full_order` prevents running `t1_batch1` out of order before
        // `t0_batch2` on iteration 0.
        let eligible_iter0: HashSet<String> = ["t1_batch1".into()].into();
        assert!(
            select_unanimous_early_tuning_prefix(
                batch1_exec,
                Some(&full_order),
                &HashSet::new(),
                &[&eligible_iter0],
                false,
                false,
            )
            .is_empty()
        );

        // Even if `t1_batch1` were completed on iteration 0, checking module exclusivity against
        // the full unpruned `BatchCatalog` keeps `mod_shared_with_batch2` loaded (only unloading
        // `mod_only_t1`) so iteration 1 (`decode2`) never hits an unloaded function error.
        let completed_t1: HashSet<String> = ["t1_batch1".into()].into();
        let unloadable_during_fit =
            collect_tuning_exclusive_stateless_modules(catalog.view(), &completed_t1, None);
        assert_eq!(
            unloadable_during_fit,
            HashSet::from(["mod_only_t1".to_string()])
        );
        // Once progressive fitting finalizes on batch 1 (`decode2` permanently dropped),
        // `mod_shared_with_batch2` becomes exclusive to `t1_batch1` and can be unloaded before
        // cache planning.
        let unloadable_after_final_batch1 = collect_tuning_exclusive_stateless_modules(
            CatalogView::from_core(&core),
            &completed_t1,
            None,
        );
        assert_eq!(
            unloadable_after_final_batch1,
            HashSet::from([
                "mod_only_t1".to_string(),
                "mod_shared_with_batch2".to_string(),
            ])
        );

        // When `t0` runs on iteration 0 and `t1` is introduced on iteration 1, `already_completed`
        // skips `t0` and advances to `t1` in strict declaration order `[t0, t1]`.
        let order_t0_then_t1 = vec!["t0".to_string(), "t1".to_string()];
        let completed_t0: HashSet<String> = ["t0".into()].into();
        let eligible_iter1: HashSet<String> = ["t1".into()].into();
        assert_eq!(
            select_unanimous_early_tuning_prefix(
                batch1_exec,
                Some(&order_t0_then_t1),
                &completed_t0,
                &[&eligible_iter1],
                false,
                false,
            ),
            vec!["t1".to_string()]
        );
    }

    #[test]
    fn dynamic_shared_memory_helper_raises_allowance_on_demand_and_guards_bounds() {
        let mut allowance = 49_152u32; // default 48 KiB
        let mut calls = Vec::new();
        // Within existing allowance: no driver call.
        ensure_kernel_dynamic_shared_memory_with(32_768, &mut allowance, |bytes| {
            calls.push(bytes);
            Ok(())
        })
        .unwrap();
        assert!(calls.is_empty());
        assert_eq!(allowance, 49_152);

        // Above existing allowance: raises attribute 8 on demand and updates allowance.
        ensure_kernel_dynamic_shared_memory_with(98_304, &mut allowance, |bytes| {
            calls.push(bytes);
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, vec![98_304]);
        assert_eq!(allowance, 98_304);

        // Subsequent launch at <= new allowance needs no second driver call.
        ensure_kernel_dynamic_shared_memory_with(98_304, &mut allowance, |bytes| {
            calls.push(bytes);
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, vec![98_304]);

        // Driver error propagates without mutating cached allowance.
        assert!(
            ensure_kernel_dynamic_shared_memory_with(131_072, &mut allowance, |_| {
                Err(invalid("simulated driver error"))
            })
            .is_err()
        );
        assert_eq!(allowance, 98_304);

        // Values above i32::MAX fail closed before calling CUDA.
        assert!(
            ensure_kernel_dynamic_shared_memory_with(u32::MAX, &mut allowance, |_| {
                panic!("driver must not be called for out-of-range shared memory")
            })
            .is_err()
        );
        assert_eq!(allowance, 98_304);
    }

    #[test]
    fn topological_node_order_linearizes_dags_deterministically_and_rejects_cycles() {
        let edge = |source, destination| format::Edge {
            source,
            destination,
            data: [0; 8],
        };
        // Diamond DAG: 0 -> 2, 0 -> 1, 1 -> 3, 2 -> 3. Deterministic min-index order: [0, 1, 2, 3].
        let order = topological_node_order(4, &[edge(0, 2), edge(0, 1), edge(1, 3), edge(2, 3)])
            .unwrap();
        assert_eq!(order, vec![0, 1, 2, 3]);

        // Reversed node numbering (3 -> 2 -> 1 -> 0) executes dependencies strictly first.
        let reversed = topological_node_order(4, &[edge(3, 2), edge(2, 1), edge(1, 0)]).unwrap();
        assert_eq!(reversed, vec![3, 2, 1, 0]);

        // Cycle (0 -> 1 -> 2 -> 0) fails closed.
        assert!(topological_node_order(3, &[edge(0, 1), edge(1, 2), edge(2, 0)]).is_err());

        // Direct launch eligibility: plain Kernel / Copy / Memset / Empty allowed; attributes,
        // cooperative policy, EventWait, and BatchMemOp fall back to temporary CUgraph.
        let plain_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        let coop_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Fixed,
        };
        let batch_op = Node::BatchMemOp {
            ops: vec![BatchMemOpKind::Barrier { flags: 0 }],
            flags: 0,
        };
        let forwardable_attr_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![
                // CU_LAUNCH_ATTRIBUTE_COOPERATIVE (2) = 0 is a no-op forwarded to cuLaunchKernelEx.
                format::Attribute {
                    id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                    value: Blob {
                        data: vec![0u8; 64],
                        relocations: vec![],
                    },
                },
                format::Attribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    value: Blob {
                        data: vec![0u8; 64],
                        relocations: vec![],
                    },
                },
                // CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE (5) = SPREAD (1).
                format::Attribute {
                    id: CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
                    value: Blob {
                        data: {
                            let mut d = vec![0u8; 64];
                            d[0] = 1;
                            d
                        },
                        relocations: vec![],
                    },
                },
                // CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP (9): { default_ = 0, remote = 1 }.
                format::Attribute {
                    id: 9,
                    value: Blob {
                        data: {
                            let mut d = vec![0u8; 64];
                            d[1] = 1;
                            d
                        },
                        relocations: vec![],
                    },
                },
                // CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT (14).
                format::Attribute {
                    id: CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    value: Blob {
                        data: vec![0u8; 64],
                        relocations: vec![],
                    },
                },
            ],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        let nonzero_cluster_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![format::Attribute {
                id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                value: Blob {
                    data: {
                        let mut d = vec![0u8; 64];
                        d[0] = 2;
                        d
                    },
                    relocations: vec![],
                },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        let nonzero_coop_attr_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![format::Attribute {
                id: CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                value: Blob {
                    data: {
                        let mut d = vec![0u8; 64];
                        d[0] = 1;
                        d
                    },
                    relocations: vec![],
                },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        let graphs_only_attr_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![format::Attribute {
                id: 13, // CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE (graphs-only)
                value: Blob {
                    data: vec![0u8; 64],
                    relocations: vec![],
                },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert!(can_launch_direct(&[Node::Empty, plain_kernel, forwardable_attr_kernel]));
        assert!(!can_launch_direct(&[nonzero_cluster_kernel]));
        assert!(!can_launch_direct(&[nonzero_coop_attr_kernel]));
        assert!(!can_launch_direct(&[graphs_only_attr_kernel]));
        assert!(!can_launch_direct(&[coop_kernel]));
        assert!(!can_launch_direct(&[batch_op]));
    }

    #[test]
    fn direct_tuning_launch_omits_default_preferred_cluster_and_rejects_nonzero_tail() {
        let make_preferred_kernel = |data: Vec<u8>, relocations: Vec<Relocation>| Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![],
            attributes: vec![format::Attribute {
                id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                value: Blob { data, relocations },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };

        // Literal all-zero 64-byte attribute 11 with no relocations remains on the zero-QMD
        // direct path and is stripped by `kernel_attributes_for_replay` before `cuLaunchKernelEx`.
        let default_attr = format::Attribute {
            id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
            value: Blob {
                data: vec![0u8; 64],
                relocations: vec![],
            },
        };
        assert!(can_forward_launch_attribute_ex(&default_attr));
        let default_kernel = make_preferred_kernel(vec![0u8; 64], vec![]);
        assert!(can_launch_direct(&[default_kernel]));
        assert_eq!(kernel_attributes_for_replay(&[default_attr]).count(), 0);

        // Any non-zero byte in 0..12 or trailing 12..64 fails closed to the graph fallback so
        // `add_graph_node` preserves full validation and structured CUDA diagnostics.
        for byte_idx in 0..64 {
            let mut data = vec![0u8; 64];
            data[byte_idx] = 1;
            let attr = format::Attribute {
                id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
                value: Blob {
                    data: data.clone(),
                    relocations: vec![],
                },
            };
            assert!(
                !can_forward_launch_attribute_ex(&attr),
                "expected attribute 11 with non-zero byte at index {byte_idx} to fail closed",
            );
            assert!(
                !can_launch_direct(&[make_preferred_kernel(data, vec![])]),
                "expected can_launch_direct to reject attribute 11 with non-zero byte at index {byte_idx}",
            );
            assert_eq!(kernel_attributes_for_replay(&[attr]).count(), 1);
        }

        // Relocated attribute 11 also fails closed to the graph fallback.
        let reloc = vec![Relocation {
            offset: 0,
            target: Reference {
                allocation: "buf".into(),
                offset: 0,
            },
            kind: RelocationKind::Pointer,
        }];
        let relocated_attr = format::Attribute {
            id: CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
            value: Blob {
                data: vec![0u8; 64],
                relocations: reloc.clone(),
            },
        };
        assert!(!can_forward_launch_attribute_ex(&relocated_attr));
        assert!(!can_launch_direct(&[make_preferred_kernel(
            vec![0u8; 64],
            reloc,
        )]));
    }
}
