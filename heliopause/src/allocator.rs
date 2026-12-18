/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native callbacks used by the preparation process's PyTorch memory pool.

use std::{
    collections::BTreeMap,
    ffi::{CStr, CString, c_char, c_void},
    ptr::null_mut,
    sync::Mutex,
};

use crate::runtime_core::address_space;
use crate::runtime_core::driver::{self, Access, AllocationProperties, Driver, Location};
use crate::runtime_core::host;
use crate::{Error, ExecutionError, Result};

fn invalid(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Manifest, message)
}

// PyTorch's CPU allocator is mimalloc, which places its 1 GiB arenas at random addresses
// in 2-6 TiB; a peer rank allocates CPU tensors before reserving these ranges.
#[cfg(target_os = "linux")]
const BASE: u64 = 0x80000000000;
#[cfg(target_os = "windows")]
const BASE: u64 = 0x40000000000;
const EXTENT: usize = 1 << 40;
// Keep small Linux exports within the Windows WDDM address range as well.
const HOST_BASE: u64 = 0xc0000000000;

/// GPU virtual address width (16 TiB) targeted by Windows-portable fixed layouts.
pub(crate) const WDDM_PORTABLE_ADDRESS_BITS: u32 = 44;

fn host_base(device_base: u64, world: u32, extent: u64) -> u64 {
    if device_base + u64::from(world) * extent <= HOST_BASE {
        HOST_BASE
    } else {
        0x200000000000
    }
}

fn default_host_window(base: u64, extent: u64, world: u32) -> Option<(u64, u64)> {
    let candidate_base = if cfg!(target_os = "windows") {
        HOST_BASE
    } else {
        host_base(base, world, extent)
    };
    let span = u64::from(world).checked_mul(EXTENT as u64)?;
    candidate_base.checked_add(span)?;
    Some((candidate_base, span))
}

/// Returns whether the configured fixed window layout for `world` ranks places
/// `memory` (`"device"`, `"peer"`, or `"mapped_host"`) within
/// [`WDDM_PORTABLE_ADDRESS_BITS`].
pub(crate) fn window_fits_portable_va(
    memory: &str,
    world: usize,
    device_window: Option<(u64, u64)>,
) -> bool {
    let Ok(world) = u32::try_from(world.max(1)) else {
        return false;
    };
    let (base, extent) = device_window.unwrap_or((BASE, EXTENT as u64));
    let limit = 1u64 << WDDM_PORTABLE_ADDRESS_BITS;
    let Some(device_span) = u64::from(world).checked_mul(extent) else {
        return false;
    };
    let Some(device_end) = base.checked_add(device_span) else {
        return false;
    };
    match memory {
        "mapped_host" => default_host_window(base, extent, world)
            .is_some_and(|(host_start, host_span)| host_start + host_span <= limit),
        "device" | "peer" => device_end <= limit,
        _ => false,
    }
}

#[derive(Default)]
struct RetainedBacking {
    active: bool,
    aborted: bool,
    finished: bool,
    reference_bytes: usize,
    handles: Vec<(u64, usize)>,
}

impl RetainedBacking {
    fn begin(&mut self) -> Result<()> {
        if self.active || self.aborted || !self.handles.is_empty() {
            return Err(invalid(
                "physical retention scope is already active or abandoned",
            ));
        }
        self.active = true;
        self.finished = false;
        Ok(())
    }

    fn defer_free(&self) -> Result<bool> {
        if self.aborted || (!self.active && !self.finished) {
            return Err(invalid(
                "transient free outside a healthy physical retention scope",
            ));
        }
        Ok(self.active)
    }

    fn may_reuse(&self) -> Result<bool> {
        if !self.active || self.aborted {
            return Err(invalid(
                "transient allocation outside an active physical retention scope",
            ));
        }
        Ok(true)
    }

    fn retain(&mut self, size: usize, acquire: impl FnOnce() -> Result<u64>) -> Result<()> {
        if !self.active || self.aborted {
            return Err(invalid(
                "transient retention outside an active physical retention scope",
            ));
        }
        let reference_bytes = self
            .reference_bytes
            .checked_add(size)
            .ok_or_else(|| invalid("retained physical byte count overflow"))?;
        self.handles
            .try_reserve(1)
            .map_err(|e| invalid(format!("retained handle storage: {e}")))?;
        let handle = acquire()?;
        self.handles.push((handle, size));
        self.reference_bytes = reference_bytes;
        Ok(())
    }

    fn check_finishable(&self) -> Result<()> {
        if !self.active || self.aborted {
            return Err(invalid("physical retention scope is not active"));
        }
        Ok(())
    }

    fn finish(&mut self, mut release: impl FnMut(u64) -> Result<()>) -> Result<()> {
        if !self.active || self.aborted {
            return Err(invalid("physical retention scope is not active"));
        }
        while let Some(&(handle, size)) = self.handles.last() {
            release(handle)?;
            self.handles.pop();
            self.reference_bytes -= size;
        }
        self.active = false;
        self.finished = true;
        Ok(())
    }

    fn abort_on_free_error(&mut self, error: Error) -> Option<Error> {
        if self.aborted {
            return None;
        }
        self.abort();
        Some(invalid(format!(
            "{error}; retained reference bytes={}, handles={}",
            self.reference_bytes,
            self.handles.len()
        )))
    }

    fn abort(&mut self) {
        self.active = false;
        self.aborted = true;
    }
}

struct RetainedMapping {
    address: u64,
    size: usize,
}

#[derive(Default)]
struct RetainedMappingPool {
    // Buckets are never empty: insert creates the vector it pushes into, and
    // every removal drops a bucket when it empties.
    mappings: BTreeMap<usize, Vec<RetainedMapping>>,
}

impl RetainedMappingPool {
    fn take(&mut self, size: usize) -> Option<RetainedMapping> {
        let mappings = self.mappings.get_mut(&size)?;
        debug_assert!(!mappings.is_empty());
        let mapping = mappings.pop()?;
        if mappings.is_empty() {
            self.mappings.remove(&size);
        }
        Some(mapping)
    }

    fn insert(&mut self, mapping: RetainedMapping) {
        self.mappings.entry(mapping.size).or_default().push(mapping);
    }

    fn pop(&mut self) -> Option<RetainedMapping> {
        let size = self.mappings.keys().next().copied()?;
        let mappings = self.mappings.get_mut(&size)?;
        debug_assert!(!mappings.is_empty());
        let mapping = mappings.pop()?;
        if mappings.is_empty() {
            self.mappings.remove(&size);
        }
        Some(mapping)
    }

    fn len(&self) -> usize {
        self.mappings.values().map(Vec::len).sum()
    }

    fn bytes(&self) -> usize {
        self.mappings
            .iter()
            .map(|(&size, handles)| size.saturating_mul(handles.len()))
            .sum()
    }
}

struct Arena {
    driver: Driver,
    device: i32,
    granularity: usize,
    gpudirect: bool,
    host_vmm: bool,
    host_reserved: bool,
    host_error: Option<String>,
    host_base: u64,
    host_extent: u64,
    free: Vec<(u64, usize)>,
    mappings: BTreeMap<u64, usize>,
    retained: RetainedBacking,
    retained_mappings: RetainedMappingPool,
}
static ARENA: Mutex<Option<Arena>> = Mutex::new(None);
static ERROR: Mutex<Option<&'static CStr>> = Mutex::new(None);

pub(crate) struct MemoryInventory {
    pub device: i32,
    pub free: usize,
    pub total: usize,
    pub mappings: Vec<(u64, usize)>,
}

pub(crate) fn memory_inventory() -> Result<MemoryInventory> {
    let arena = ARENA.lock().unwrap_or_else(|e| e.into_inner());
    let a = arena
        .as_ref()
        .ok_or_else(|| invalid("native core allocator is uninitialized"))?;
    let (_, device) = crate::current_context()?;
    if device != a.device {
        return Err(invalid(
            "memory inventory requires the core rank's CUDA context",
        ));
    }
    let (mut free, mut total) = (0, 0);
    // SAFETY: Preparation retains the current context and both outputs are valid.
    unsafe {
        a.driver
            .check("cuCtxSynchronize", (a.driver.context_sync)())?;
        a.driver.check(
            "cuMemGetInfo_v2",
            (a.driver.memory_info)(&mut free, &mut total),
        )?;
    }
    Ok(MemoryInventory {
        device,
        free,
        total,
        mappings: a
            .mappings
            .iter()
            .map(|(&address, &size)| (address, size))
            .collect(),
    })
}

fn properties(device: i32, gpudirect: bool) -> AllocationProperties {
    AllocationProperties {
        kind: 1,
        handles: i32::from(cfg!(target_os = "linux")),
        location: Location { kind: 1, device },
        windows: null_mut(),
        // cuFile registration requires gpuDirectRDMACapable on VMM allocations.
        flags: [0, u8::from(gpudirect), 0, 0, 0, 0, 0, 0],
    }
}

fn failure(error: impl ToString) {
    ERROR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| {
            let owned = CString::new(error.to_string().replace('\0', " ")).unwrap();
            // Retained for process lifetime so `flare_core_error()` hands out a stable
            // `'static` pointer after releasing `ERROR`.
            Box::leak(owned.into_boxed_c_str())
        });
}

/// Computes `(host_base, host_extent)` for `world` ranks given a device window
/// `[base, base + world * extent)` and an optional WDDM GPU virtual address width.
///
/// Under WDDM, mapped host allocations also reserve fixed GPU virtual addresses,
/// so the host range must fit within `1 << bits`. When `HOST_BASE` exceeds a
/// narrow adapter's virtual address space, the host range is placed immediately
/// after the device windows inside `1 << bits` (aligned to `granule`) instead of
/// handing back an unreservable address that would hang `cuMemAddressReserve`.
fn window_host_layout(
    base: u64,
    extent: u64,
    world: u32,
    granule: u64,
    bits: Option<u32>,
) -> Result<(u64, u64)> {
    let span = u64::from(world)
        .checked_mul(extent)
        .filter(|span| base != 0 && extent != 0 && base.checked_add(*span).is_some())
        .filter(|_| usize::try_from(extent).is_ok())
        .ok_or_else(|| {
            invalid(format!(
                "invalid native core device window {base:#x}+{extent:#x}"
            ))
        })?;
    let device_end = base + span;
    for peer in 0..world {
        let start = base + u64::from(peer) * extent;
        address_space::check_fits("native core device window", start, extent, bits)
            .map_err(invalid)?;
    }
    let default_extent = EXTENT as u64;
    let default_window = default_host_window(base, extent, world);
    if let Some((candidate_base, default_span)) = default_window
        && address_space::check_fits("native core host window", candidate_base, default_span, bits)
            .is_ok()
    {
        let host_end = candidate_base + default_span;
        if base < host_end && candidate_base < device_end {
            return Err(invalid(
                "core host reservations would overlap device reservations",
            ));
        }
        return Ok((candidate_base, default_extent));
    }
    if let Some(bits) = bits {
        let limit = 1u64 << bits;
        let aligned_start = if granule > 1 {
            device_end
                .checked_add(granule - 1)
                .map(|n| n & !(granule - 1))
        } else {
            Some(device_end)
        };
        if let Some(host_start) = aligned_start
            && host_start < limit
        {
            let remaining = limit - host_start;
            let raw_per_rank = (remaining / u64::from(world)).min(default_extent);
            let per_rank = if granule > 1 {
                raw_per_rank & !(granule - 1)
            } else {
                raw_per_rank
            };
            if per_rank > 0 {
                for peer in 0..world {
                    let start = host_start + u64::from(peer) * per_rank;
                    address_space::check_fits("native core host window", start, per_rank, Some(bits))
                        .map_err(invalid)?;
                }
                return Ok((host_start, per_rank));
            }
        }
        if let Some((candidate_base, default_span)) = default_window {
            address_space::check_fits(
                "native core host window",
                candidate_base,
                default_span,
                Some(bits),
            )
            .map_err(invalid)?;
        }
    }
    Err(invalid(
        "core host reservations would overlap or overflow the virtual address space",
    ))
}

const DEFAULT_EXTERNAL_FLOOR: u64 = 0x40_0000_0000;

struct HostWindowPlan {
    base: u64,
    extent: u64,
    world: u32,
    granule: u64,
    min_host_base: u64,
    default_base: u64,
    default_extent: u64,
}

/// Selects and reserves a `(host_base, host_extent)` on non-WDDM platforms where
/// mapped host storage uses CUDA VMM (`HOST_REGISTER_SUPPORTED == 0` or
/// `CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM == 0`). `try_reserve(addr, total)`
/// reserves `[addr, addr + total)` and keeps it held on `Ok(Ok(()))`, returns
/// `Ok(Err(detail))` when that candidate range is unavailable, or returns `Err`
/// on an unrecoverable driver cleanup failure.
fn vmm_host_window(
    plan: &HostWindowPlan,
    mut try_reserve: impl FnMut(u64, u64) -> Result<std::result::Result<(), String>>,
) -> Result<std::result::Result<(u64, u64, u64), String>> {
    let mut attempts = Vec::new();
    let mut try_candidate = |addr: u64, per_rank: u64, total: u64| -> Result<Option<(u64, u64, u64)>> {
        match try_reserve(addr, total)? {
            Ok(()) => Ok(Some((addr, per_rank, total))),
            Err(detail) => {
                attempts.push(format!("{addr:#x}+{total:#x}: {detail}"));
                Ok(None)
            }
        }
    };

    if let Some(default_total) = u64::from(plan.world).checked_mul(plan.default_extent)
        && plan.default_base.checked_add(default_total).is_some()
        && plan.default_base % plan.granule == 0
        && plan.default_extent % plan.granule == 0
        && let Some(found) = try_candidate(plan.default_base, plan.default_extent, default_total)?
    {
        return Ok(Ok(found));
    }
    // Align fallback host windows to at least 1 GiB so exported GiB-rounded device
    // reservations can never overlap a mailbox placed adjacent to a custom device window.
    let window_align = plan.granule.max(1u64 << 30);
    let per_rank = (8u64 << 30).min(plan.default_extent) & !(window_align - 1);
    let total = u64::from(plan.world).checked_mul(per_rank).filter(|&n| n > 0);
    if let (Some(total), Some(device_span)) = (total, u64::from(plan.world).checked_mul(plan.extent)) {
        // Prefer placing immediately before the device window (at or above the low restore
        // floor) so cores exported on larger-aperture boards (e.g., 64 GiB AGX Orin) keep
        // their host range below smaller sibling ceilings (e.g., 8 GiB Orin Nano).
        if let Some(before) = plan.base.checked_sub(total).map(|n| n & !(window_align - 1))
            && before >= plan.min_host_base
            && let Some(found) = try_candidate(before, per_rank, total)?
        {
            return Ok(Ok(found));
        }
        if let Some(after) = plan
            .base
            .checked_add(device_span)
            .and_then(|end| end.checked_add(window_align - 1))
            .map(|n| n & !(window_align - 1))
            && after.checked_add(total).is_some()
            && let Some(found) = try_candidate(after, per_rank, total)?
        {
            return Ok(Ok(found));
        }
    }
    let detail = if attempts.is_empty() {
        "no candidate range fits within the virtual address space".to_string()
    } else {
        attempts.join("; ")
    };
    Ok(Err(format!(
        "no reservable CUDA VMM address range for mapped host storage ({detail})"
    )))
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_initialize(rank: u32, world: u32, device: i32) -> i32 {
    flare_core_initialize_window(
        rank,
        world,
        device,
        BASE,
        EXTENT as u64,
        DEFAULT_EXTERNAL_FLOOR,
    )
}

/// Initializes the allocator with rank `r`'s device window at `base + r * extent`,
/// `extent` bytes long, and `min_host_base` as the lowest address a fallback host
/// VMM window may occupy. `flare_core_initialize` uses this platform's default window.
/// `base` and `extent` must be multiples of the allocation granularity (`extent`
/// of twice it: the lower half serves the pool, the upper half persistent
/// storage), and the windows must not overlap the host ranges.
#[unsafe(no_mangle)]
extern "C" fn flare_core_initialize_window(
    rank: u32,
    world: u32,
    device: i32,
    base: u64,
    extent: u64,
    min_host_base: u64,
) -> i32 {
    let initialize = || -> Result<()> {
        let mut arena = ARENA.lock().unwrap_or_else(|e| e.into_inner());
        if arena.is_some() {
            return Err(invalid("native core allocator is already initialized"));
        }
        if world == 0 || rank >= world || device < 0 {
            return Err(invalid("invalid core rank or device"));
        }
        let extent_bytes = extent as usize;
        let driver = Driver::load()?;
        let (mut address, mut granularity, mut gpudirect, mut integrated) = (0, 0, 0, 0);
        let (host_vmm, host_reserved, host_error, host_base, host_extent) = unsafe {
            driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (driver.device_attribute)(
                    &mut integrated,
                    driver::CU_DEVICE_ATTRIBUTE_INTEGRATED,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceGetAttribute(GPU_DIRECT_RDMA_SUPPORTED)",
                (driver.device_attribute)(
                    &mut gpudirect,
                    driver::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED,
                    device,
                ),
            )?;
            // Windows (WDDM) reports GPU_DIRECT_RDMA_SUPPORTED on discrete GPUs, but cannot map
            // virtual-memory allocations created with the RDMA-capable flag.
            let gpudirect_rdma = gpudirect != 0 && integrated == 0 && !cfg!(windows);
            driver.check(
                "cuMemGetAllocationGranularity",
                (driver.granularity)(&mut granularity, &properties(device, gpudirect_rdma), 0),
            )?;
            let granule = granularity as u64;
            let two_granules = granule
                .checked_mul(2)
                .filter(|_| granule.is_power_of_two())
                .ok_or_else(|| {
                    invalid(format!(
                        "invalid CUDA allocation granularity {granule:#x}"
                    ))
                })?;
            if base % granule != 0 || extent % two_granules != 0 {
                return Err(invalid(format!(
                    "native core device window {base:#x}+{extent:#x} is not aligned to the {granule:#x}-byte allocation granularity"
                )));
            }
            let bits = address_space::virtual_address_bits(device);
            let (default_host_base, default_host_extent) =
                window_host_layout(base, extent, world, granule, bits)?;
            let host_vmm = host::use_host_vmm(&driver, device)?;
            // Never run speculative cuMemAddressReserve probes on Windows WDDM, where
            // out-of-range fixed addresses can hang even when D3DKMT width lookup fails.
            let mut held_host: Option<(u64, usize)> = None;
            let (host_reserved, host_error, host_base, host_extent) = if !cfg!(windows) && host_vmm {
                match host::host_vmm_properties(&driver, device) {
                    Ok(Some((_, host_granularity))) => {
                        let host_align = granularity.max(host_granularity);
                        let plan = HostWindowPlan {
                            base,
                            extent,
                            world,
                            granule: host_align as u64,
                            min_host_base,
                            default_base: default_host_base,
                            default_extent: default_host_extent,
                        };
                        match vmm_host_window(&plan, |addr, bytes| {
                            let Ok(len) = usize::try_from(bytes) else {
                                return Ok(Err("range exceeds host usize".to_string()));
                            };
                            let mut probe = 0;
                            let status = (driver.reserve)(&mut probe, len, host_align, addr, 0);
                            if status == 0 && probe == addr {
                                Ok(Ok(()))
                            } else if status == 0 {
                                driver.check(
                                    "cuMemAddressFree(host probe)",
                                    (driver.release_address)(probe, len),
                                )?;
                                Ok(Err(format!("CUDA returned {probe:#x}")))
                            } else {
                                Ok(Err(format!("cuMemAddressReserve status {status}")))
                            }
                        })? {
                            Ok((selected_base, selected_extent, total)) => {
                                held_host = Some((selected_base, total as usize));
                                (true, None, selected_base, selected_extent)
                            }
                            Err(message) => {
                                (false, Some(message), default_host_base, default_host_extent)
                            }
                        }
                    }
                    Ok(None) => (
                        false,
                        Some("mapped core storage requires host-backed CUDA VMM".to_string()),
                        default_host_base,
                        default_host_extent,
                    ),
                    Err(error) => (
                        false,
                        Some(error.to_string()),
                        default_host_base,
                        default_host_extent,
                    ),
                }
            } else {
                (false, None, default_host_base, default_host_extent)
            };
            let mut reserved = Vec::new();
            for peer in 0..world {
                let start = base + u64::from(peer) * extent;
                let status = (driver.reserve)(&mut address, extent_bytes, 0, start, 0);
                if status != 0 || address != start {
                    if status == 0 {
                        (driver.release_address)(address, extent_bytes);
                    }
                    for address in reserved {
                        (driver.release_address)(address, extent_bytes);
                    }
                    if let Some((host_addr, host_len)) = held_host {
                        (driver.release_address)(host_addr, host_len);
                    }
                    driver.check("cuMemAddressReserve", status)?;
                    return Err(invalid(format!(
                        "native core device address range {start:#x}+{extent:#x} is unavailable; CUDA returned {address:#x}"
                    )));
                }
                reserved.push(address);
            }
            (host_vmm, host_reserved, host_error, host_base, host_extent)
        };
        *arena = Some(Arena {
            driver,
            device,
            granularity,
            gpudirect: gpudirect != 0 && integrated == 0 && !cfg!(windows),
            host_vmm,
            host_reserved,
            host_error,
            host_base: host_base + u64::from(rank) * host_extent,
            host_extent,
            free: vec![(base + u64::from(rank) * extent, extent_bytes / 2)],
            mappings: BTreeMap::new(),
            retained: RetainedBacking::default(),
            retained_mappings: RetainedMappingPool::default(),
        });
        Ok(())
    };
    match initialize() {
        Ok(()) => 0,
        Err(error) => {
            failure(error);
            -1
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_allocate(
    size: usize,
    device: i32,
    _stream: *mut c_void,
) -> *mut c_void {
    core_allocate(size, device, false)
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_transient_allocate(
    size: usize,
    device: i32,
    _stream: *mut c_void,
) -> *mut c_void {
    core_allocate(size, device, true)
}

fn core_allocate(size: usize, device: i32, transient: bool) -> *mut c_void {
    if size == 0 {
        return null_mut();
    }
    let allocate = || -> Result<u64> {
        let mut guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
        let a = guard
            .as_mut()
            .ok_or_else(|| invalid("native core allocator is uninitialized"))?;
        if device != a.device {
            return Err(invalid("allocation device differs from core rank"));
        }
        let size = size
            .checked_add(a.granularity - 1)
            .ok_or_else(|| invalid("allocation size overflow"))?
            / a.granularity
            * a.granularity;
        if transient && a.retained.may_reuse()? {
            if let Some(mapping) = a.retained_mappings.take(size) {
                a.mappings.insert(mapping.address, mapping.size);
                return Ok(mapping.address);
            }
        }
        let index = a
            .free
            .iter()
            .position(|(_, n)| *n >= size)
            .ok_or_else(|| invalid("native core address range exhausted"))?;
        let (address, available) = a.free[index];
        let mut physical = 0;
        unsafe {
            a.driver.check(
                "cuMemCreate",
                (a.driver.physical_create)(
                    &mut physical,
                    size,
                    &properties(device, a.gpudirect),
                    0,
                ),
            )?;
            let mapped = (a.driver.map)(address, size, 0, physical, 0);
            (a.driver.physical_release)(physical);
            a.driver.check("cuMemMap", mapped)?;
            let access = Access {
                location: Location { kind: 1, device },
                flags: 3,
            };
            let status = (a.driver.access)(address, size, &access, 1);
            if status != 0 {
                (a.driver.unmap)(address, size);
            }
            a.driver.check("cuMemSetAccess", status)?;
        }
        if size == available {
            a.free.remove(index);
        } else {
            a.free[index] = (address + size as u64, available - size);
        }
        a.mappings.insert(address, size);
        Ok(address)
    };
    match allocate() {
        Ok(address) => address as *mut c_void,
        // PyTorch may release cached segments and retry a physical allocation.
        Err(Error::Execution(ExecutionError::Driver(error)))
            if error.operation == "cuMemCreate" && error.code == 2 =>
        {
            null_mut()
        }
        Err(error) => {
            failure(error);
            null_mut()
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_free(
    pointer: *mut c_void,
    _size: usize,
    _device: i32,
    _stream: *mut c_void,
) {
    core_free(pointer, false);
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_transient_free(
    pointer: *mut c_void,
    _size: usize,
    _device: i32,
    _stream: *mut c_void,
) {
    core_free(pointer, true);
}

fn core_free(pointer: *mut c_void, transient: bool) {
    if pointer.is_null() {
        return;
    }
    let release = || -> Result<()> {
        let mut guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
        let a = guard
            .as_mut()
            .ok_or_else(|| invalid("native core allocator is uninitialized"))?;
        let address = pointer as u64;
        let size = *a
            .mappings
            .get(&address)
            .ok_or_else(|| invalid("unknown native core allocation"))?;
        let retain = transient && a.retained.defer_free()?;
        if retain {
            let driver = &a.driver;
            a.retained.retain(size, || {
                let mut handle = 0;
                unsafe {
                    driver.check(
                        "cuMemRetainAllocationHandle",
                        (driver.physical_retain)(&mut handle, pointer),
                    )?;
                }
                Ok(handle)
            })?;
        }
        if retain {
            a.mappings.remove(&address);
            a.retained_mappings
                .insert(RetainedMapping { address, size });
            return Ok(());
        }
        unsafe {
            a.driver
                .check("cuMemUnmap", (a.driver.unmap)(address, size))?;
        }
        a.mappings.remove(&address);
        release_free_range(&mut a.free, address, size);
        Ok(())
    };
    if let Err(error) = release() {
        if transient {
            let mut arena = ARENA.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(a) = arena.as_mut() {
                if let Some(error) = a.retained.abort_on_free_error(error) {
                    failure(error);
                }
                return;
            }
        }
        failure(error);
    }
}

fn retention_operation(operation: impl FnOnce(&mut Arena) -> Result<()>) -> i32 {
    let mut guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
    let Some(a) = guard.as_mut() else {
        failure(invalid("native core allocator is uninitialized"));
        return -1;
    };
    match operation(a) {
        Ok(()) => 0,
        Err(error) => {
            failure(invalid(format!(
                "{error}; retained reference bytes={}, handles={}",
                a.retained.reference_bytes,
                a.retained.handles.len()
            )));
            -1
        }
    }
}

fn release_free_range(free: &mut Vec<(u64, usize)>, address: u64, size: usize) {
    free.push((address, size));
    free.sort_unstable();
    let mut merged: Vec<(u64, usize)> = Vec::new();
    for (address, size) in free.drain(..) {
        if let Some(previous) = merged.last_mut().filter(|p| p.0 + p.1 as u64 == address) {
            previous.1 += size;
        } else {
            merged.push((address, size));
        }
    }
    *free = merged;
}

fn finish_retention(
    retained: &mut RetainedBacking,
    retained_mappings: &mut RetainedMappingPool,
    free: &mut Vec<(u64, usize)>,
    mut unmap: impl FnMut(u64, usize) -> Result<()>,
    mut release: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    retained.check_finishable()?;
    while let Some(mapping) = retained_mappings.pop() {
        let (address, size) = (mapping.address, mapping.size);
        if let Err(error) = unmap(address, size) {
            retained_mappings.insert(mapping);
            return Err(error);
        }
        release_free_range(free, address, size);
    }
    retained.finish(|handle| release(handle))
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_retention_begin() -> i32 {
    retention_operation(|a| a.retained.begin())
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_retention_finish() -> i32 {
    retention_operation(|a| {
        let driver = &a.driver;
        finish_retention(
            &mut a.retained,
            &mut a.retained_mappings,
            &mut a.free,
            |address, size| unsafe { driver.check("cuMemUnmap", (driver.unmap)(address, size)) },
            |handle| unsafe { driver.check("cuMemRelease", (driver.physical_release)(handle)) },
        )
    })
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_retention_abort() -> i32 {
    retention_operation(|a| {
        a.retained.abort();
        Ok(())
    })
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_snapshot() -> *mut c_char {
    let arena = ARENA.lock().unwrap_or_else(|e| e.into_inner());
    let Some(a) = arena.as_ref() else {
        return null_mut();
    };
    let value = serde_json::json!({
        "granularity": a.granularity, "mappings": a.mappings,
        "host_vmm": a.host_vmm,
        "host_reserved": a.host_reserved,
        "host_error": a.host_error,
        "host_base": a.host_base, "host_extent": a.host_extent,
        "retained_reference_bytes": a.retained.reference_bytes,
        "retained_handles": a.retained.handles.len(),
        "retained_reusable_handles": a.retained_mappings.len(),
        "retained_reusable_bytes": a.retained_mappings.bytes(),
    });
    CString::new(value.to_string()).unwrap().into_raw()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn flare_core_string_free(pointer: *mut c_char) {
    if !pointer.is_null() {
        unsafe {
            drop(CString::from_raw(pointer));
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn flare_core_error() -> *const c_char {
    ERROR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(std::ptr::null(), |s| s.as_ptr())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    // Tests that install the global arena must not interleave with each other.
    static ARENA_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn failure_preserves_first_fatal_allocator_error() {
        let _guard = ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
        failure("first allocator failure");
        failure("secondary allocator failure");
        let recorded = ERROR
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
            .unwrap();
        assert_eq!(recorded.to_str().unwrap(), "first allocator failure");
    }

    #[test]
    fn secondary_aborted_free_preserves_first_driver_error() {
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(4096, || Ok(7)).unwrap();
        let mut published = retained
            .abort_on_free_error(invalid("cuMemUnmap returned CUDA error 715"))
            .unwrap()
            .to_string();
        let first = published.clone();
        let secondary = retained.defer_free().unwrap_err();
        if let Some(error) = retained.abort_on_free_error(secondary) {
            published = error.to_string();
        }
        assert_eq!(published, first);
        assert!(published.contains("cuMemUnmap returned CUDA error 715"));
        assert!(published.contains("retained reference bytes=4096, handles=1"));
        assert_eq!(retained.handles, vec![(7, 4096)]);
    }

    #[test]
    fn physical_references_preserve_duplicates_and_release_once() {
        let mut retained = RetainedBacking::default();
        assert!(retained.retain(4, || Ok(7)).is_err());
        retained.begin().unwrap();
        assert!(retained.begin().is_err());
        retained.retain(4, || Ok(7)).unwrap();
        retained.retain(8, || Ok(7)).unwrap();
        assert_eq!(retained.reference_bytes, 12);
        let mut released = Vec::new();
        retained
            .finish(|handle| {
                released.push(handle);
                Ok(())
            })
            .unwrap();
        assert_eq!(released, vec![7, 7]);
        assert_eq!(retained.reference_bytes, 0);
        assert!(retained.handles.is_empty());
        assert!(retained.retain(4, || Ok(8)).is_err());
        assert!(!retained.defer_free().unwrap());
    }

    #[test]
    fn physical_reference_errors_preserve_accounting_and_abort_never_releases() {
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        assert!(
            retained
                .retain(4, || Err(invalid("retain failed")))
                .is_err()
        );
        assert_eq!(retained.reference_bytes, 0);
        retained.retain(4, || Ok(7)).unwrap();
        assert!(retained.finish(|_| Err(invalid("release failed"))).is_err());
        assert_eq!(retained.handles, vec![(7, 4)]);
        assert_eq!(retained.reference_bytes, 4);
        retained.abort();
        assert!(retained.defer_free().is_err());
        assert!(
            retained
                .finish(|_| panic!("must not call CUDA after abort"))
                .is_err()
        );
        assert!(retained.begin().is_err());
        assert_eq!(retained.handles, vec![(7, 4)]);
    }

    #[test]
    fn retained_byte_overflow_precedes_driver_call() {
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.reference_bytes = usize::MAX;
        assert!(
            retained
                .retain(1, || panic!("overflow must precede retain"))
                .is_err()
        );
    }

    #[test]
    fn retention_finish_unmaps_every_pooled_mapping_once() {
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(0x1000, || Ok(7)).unwrap();
        retained.retain(0x1000, || Ok(8)).unwrap();
        let mut retained_mappings = RetainedMappingPool::default();
        retained_mappings.insert(RetainedMapping {
            address: 0x10000,
            size: 0x1000,
        });
        retained_mappings.insert(RetainedMapping {
            address: 0x20000,
            size: 0x1000,
        });
        let mut free = Vec::new();
        let mut unmapped = Vec::new();

        finish_retention(
            &mut retained,
            &mut retained_mappings,
            &mut free,
            |address, size| {
                unmapped.push((address, size));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

        unmapped.sort_unstable();
        assert_eq!(unmapped, vec![(0x10000, 0x1000), (0x20000, 0x1000)]);
        assert_eq!(retained_mappings.len(), 0);
        assert_eq!(free, vec![(0x10000, 0x1000), (0x20000, 0x1000)]);
        assert!(retained.handles.is_empty());
    }

    #[test]
    fn retention_finish_drains_each_pool_shape_once() {
        let cases: Vec<(&str, Vec<RetainedMapping>, Option<usize>, Vec<(u64, usize)>)> = vec![
            ("empty pool", Vec::new(), None, Vec::new()),
            (
                "one bucket with one mapping",
                vec![RetainedMapping {
                    address: 0x10000,
                    size: 0x1000,
                }],
                None,
                vec![(0x10000, 0x1000)],
            ),
            (
                "three buckets with one mapping each",
                vec![
                    RetainedMapping {
                        address: 0x10000,
                        size: 0x1000,
                    },
                    RetainedMapping {
                        address: 0x30000,
                        size: 0x2000,
                    },
                    RetainedMapping {
                        address: 0x50000,
                        size: 0x3000,
                    },
                ],
                None,
                vec![(0x10000, 0x1000), (0x30000, 0x2000), (0x50000, 0x3000)],
            ),
            (
                "two buckets with several mappings each",
                vec![
                    RetainedMapping {
                        address: 0x10000,
                        size: 0x1000,
                    },
                    RetainedMapping {
                        address: 0x30000,
                        size: 0x1000,
                    },
                    RetainedMapping {
                        address: 0x50000,
                        size: 0x2000,
                    },
                    RetainedMapping {
                        address: 0x70000,
                        size: 0x2000,
                    },
                    RetainedMapping {
                        address: 0x90000,
                        size: 0x1000,
                    },
                    RetainedMapping {
                        address: 0xb0000,
                        size: 0x2000,
                    },
                ],
                None,
                vec![
                    (0x90000, 0x1000),
                    (0x30000, 0x1000),
                    (0x10000, 0x1000),
                    (0xb0000, 0x2000),
                    (0x70000, 0x2000),
                    (0x50000, 0x2000),
                ],
            ),
            (
                "pool after take emptied a bucket",
                vec![
                    RetainedMapping {
                        address: 0x10000,
                        size: 0x1000,
                    },
                    RetainedMapping {
                        address: 0x30000,
                        size: 0x2000,
                    },
                    RetainedMapping {
                        address: 0x50000,
                        size: 0x2000,
                    },
                ],
                Some(0x1000),
                vec![(0x50000, 0x2000), (0x30000, 0x2000)],
            ),
        ];

        for (name, mappings, take_size, expected) in cases {
            let mut retained = RetainedBacking::default();
            retained.begin().unwrap();
            let mut retained_mappings = RetainedMappingPool::default();
            for mapping in mappings {
                retained_mappings.insert(mapping);
            }
            if let Some(size) = take_size {
                retained_mappings.take(size).unwrap();
            }
            let mut free = Vec::new();
            let mut unmapped = Vec::new();

            finish_retention(
                &mut retained,
                &mut retained_mappings,
                &mut free,
                |address, size| {
                    unmapped.push((address, size));
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

            assert_eq!(unmapped, expected, "{name}");
            let mut expected_free = expected.clone();
            expected_free.sort_unstable();
            assert_eq!(free, expected_free, "{name}");
            assert_eq!(retained_mappings.len(), 0, "{name}");
            assert_eq!(retained_mappings.bytes(), 0, "{name}");
        }
    }

    #[test]
    fn retention_finish_keeps_mapping_when_unmap_fails() {
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(4096, || Ok(7)).unwrap();
        let mut retained_mappings = RetainedMappingPool::default();
        retained_mappings.insert(RetainedMapping {
            address: 0x100,
            size: 4096,
        });
        let mut free = Vec::new();

        let result = finish_retention(
            &mut retained,
            &mut retained_mappings,
            &mut free,
            |_, _| Err(invalid("unmap failed")),
            |_| panic!("release must not run while unmap fails"),
        );

        assert!(result.is_err());
        assert_eq!(retained_mappings.len(), 1);
        assert_eq!(retained.handles, vec![(7, 4096)]);
        assert!(free.is_empty());
    }

    #[test]
    fn retention_finish_restores_pool_when_unmap_fails() {
        fn drain_order(pool: &mut RetainedMappingPool) -> Vec<(u64, usize)> {
            let mut order = Vec::new();
            while let Some(mapping) = pool.pop() {
                order.push((mapping.address, mapping.size));
            }
            order
        }

        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(0x1000, || Ok(7)).unwrap();
        retained.retain(0x2000, || Ok(8)).unwrap();
        let mut pool = RetainedMappingPool::default();
        pool.insert(RetainedMapping {
            address: 0x10000,
            size: 0x1000,
        });
        pool.insert(RetainedMapping {
            address: 0x30000,
            size: 0x1000,
        });
        pool.insert(RetainedMapping {
            address: 0x50000,
            size: 0x2000,
        });
        let mut free = Vec::new();
        let mut calls = 0;

        let result = finish_retention(
            &mut retained,
            &mut pool,
            &mut free,
            |address, _| {
                calls += 1;
                if address == 0x10000 {
                    Err(invalid("unmap failed"))
                } else {
                    Ok(())
                }
            },
            |_| panic!("release must not run while unmap fails"),
        );

        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.bytes(), 0x3000);
        assert_eq!(
            drain_order(&mut pool),
            vec![(0x10000, 0x1000), (0x50000, 0x2000)]
        );
        assert_eq!(free, vec![(0x30000, 0x1000)]);
        assert_eq!(retained.handles, vec![(7, 0x1000), (8, 0x2000)]);
        assert_eq!(retained.reference_bytes, 0x3000);

        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(0x1000, || Ok(9)).unwrap();
        let mut pool = RetainedMappingPool::default();
        pool.insert(RetainedMapping {
            address: 0x10000,
            size: 0x1000,
        });
        pool.insert(RetainedMapping {
            address: 0x50000,
            size: 0x2000,
        });
        let mut free = Vec::new();
        let mut calls = 0;

        let result = finish_retention(
            &mut retained,
            &mut pool,
            &mut free,
            |_, _| {
                calls += 1;
                Err(invalid("unmap failed"))
            },
            |_| panic!("release must not run while unmap fails"),
        );

        assert!(result.is_err());
        assert_eq!(calls, 1);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.bytes(), 0x3000);
        assert_eq!(
            drain_order(&mut pool),
            vec![(0x10000, 0x1000), (0x50000, 0x2000)]
        );
        assert!(free.is_empty());
        assert_eq!(retained.handles, vec![(9, 0x1000)]);
        assert_eq!(retained.reference_bytes, 0x1000);
    }

    #[test]
    fn retained_mapping_pool_requires_exact_size() {
        let mut pool = RetainedMappingPool::default();
        pool.insert(RetainedMapping {
            address: 0x100,
            size: 4096,
        });
        pool.insert(RetainedMapping {
            address: 0x180,
            size: 4096,
        });
        pool.insert(RetainedMapping {
            address: 0x200,
            size: 8192,
        });
        pool.insert(RetainedMapping {
            address: 0x300,
            size: 16384,
        });
        assert_eq!(pool.len(), 4);
        assert_eq!(pool.bytes(), 32768);
        for size in [2048, 6144, 12288, 32768] {
            assert!(pool.take(size).is_none());
            assert_eq!(pool.len(), 4);
            assert_eq!(pool.bytes(), 32768);
        }
        let popped = pool.pop().unwrap();
        assert_eq!((popped.address, popped.size), (0x180, 4096));
        pool.insert(popped);
        let first = pool.take(4096).unwrap();
        assert_eq!((first.address, first.size), (0x180, 4096));
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.bytes(), 28672);
        let second = pool.take(4096).unwrap();
        assert_eq!((second.address, second.size), (0x100, 4096));
        assert!(pool.take(4096).is_none());
        let larger = pool.take(8192).unwrap();
        assert_eq!((larger.address, larger.size), (0x200, 8192));
        let largest = pool.take(16384).unwrap();
        assert_eq!((largest.address, largest.size), (0x300, 16384));
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.bytes(), 0);
        assert!(pool.take(4096).is_none());
    }

    unsafe extern "C" fn abort_test_unmap(_address: u64, _size: usize) -> i32 {
        panic!("driver unmap called after abort");
    }

    unsafe extern "C" fn abort_test_release(_handle: u64) -> i32 {
        panic!("driver release called after abort");
    }

    unsafe extern "C" fn failing_retain(_handle: *mut u64, _pointer: *mut c_void) -> i32 {
        715
    }

    #[test]
    fn transient_allocation_after_abort_preserves_first_driver_error() {
        let _guard = ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let Ok(mut driver) = Driver::load() else {
            return;
        };
        driver.physical_retain = failing_retain;
        driver.unmap = abort_test_unmap;
        driver.physical_release = abort_test_release;
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(4096, || Ok(7)).unwrap();
        let mut retained_mappings = RetainedMappingPool::default();
        retained_mappings.insert(RetainedMapping {
            address: 0x10000,
            size: 4096,
        });
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
        {
            let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
            *arena = Some(Arena {
                driver,
                device: 0,
                granularity: 4096,
                gpudirect: false,
                host_vmm: false,
                host_reserved: false,
                host_error: None,
                host_base: 0,
                host_extent: 0,
                free: Vec::new(),
                mappings: BTreeMap::new(),
                retained,
                retained_mappings,
            });
        }
        let pointer = flare_core_transient_allocate(4095, 0, null_mut());
        assert_eq!(pointer as u64, 0x10000);
        flare_core_transient_free(pointer, 4095, 0, null_mut());
        let first = ERROR
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
            .unwrap();
        assert!(
            first
                .to_str()
                .unwrap()
                .contains("cuMemRetainAllocationHandle")
        );
        assert!(first.to_str().unwrap().contains("715"));
        assert!(
            first
                .to_str()
                .unwrap()
                .contains("retained reference bytes=4096, handles=1")
        );

        assert!(flare_core_transient_allocate(4095, 0, null_mut()).is_null());
        let after_allocate = ERROR
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        assert_eq!(flare_core_retention_finish(), -1);
        let after_finish = ERROR
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        {
            let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
            let allocator = arena.as_ref().unwrap();
            assert!(allocator.retained.aborted);
            assert_eq!(allocator.mappings.get(&0x10000), Some(&4096));
            assert!(allocator.retained_mappings.mappings.is_empty());
            assert_eq!(allocator.retained.handles, vec![(7, 4096)]);
            *arena = None;
        }
        assert_eq!(after_allocate.as_ref(), Some(&first));
        assert_eq!(after_finish.as_ref(), Some(&first));
    }

    #[test]
    fn retention_finish_after_abort_makes_no_driver_calls() {
        let _guard = ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let Ok(mut driver) = Driver::load() else {
            return;
        };
        driver.unmap = abort_test_unmap;
        driver.physical_release = abort_test_release;
        let mut retained = RetainedBacking::default();
        retained.begin().unwrap();
        retained.retain(4096, || Ok(7)).unwrap();
        let mut retained_mappings = RetainedMappingPool::default();
        retained_mappings.insert(RetainedMapping {
            address: 0x100,
            size: 4096,
        });
        retained.abort();
        {
            let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
            *arena = Some(Arena {
                driver,
                device: 0,
                granularity: 4096,
                gpudirect: false,
                host_vmm: false,
                host_reserved: false,
                host_error: None,
                host_base: 0,
                host_extent: 0,
                free: Vec::new(),
                mappings: BTreeMap::new(),
                retained,
                retained_mappings,
            });
        }
        assert_eq!(flare_core_retention_finish(), -1);
        let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
        let allocator = arena.as_mut().unwrap();
        assert_eq!(allocator.retained_mappings.len(), 1);
        assert!(allocator.free.is_empty());
        assert_eq!(allocator.retained.handles, vec![(7, 4096)]);
        *arena = None;
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
    }

    static FREE_TEST_UNMAP_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn failing_once_unmap(_address: u64, _size: usize) -> i32 {
        if FREE_TEST_UNMAP_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
            1
        } else {
            0
        }
    }

    #[test]
    fn core_free_keeps_mapping_when_unmap_fails() {
        let _guard = ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let Ok(mut driver) = Driver::load() else {
            return;
        };
        driver.unmap = failing_once_unmap;
        {
            let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
            *arena = Some(Arena {
                driver,
                device: 0,
                granularity: 4096,
                gpudirect: false,
                host_vmm: false,
                host_reserved: false,
                host_error: None,
                host_base: 0,
                host_extent: 0,
                free: Vec::new(),
                mappings: BTreeMap::from([(0x10000, 4096)]),
                retained: RetainedBacking::default(),
                retained_mappings: RetainedMappingPool::default(),
            });
        }
        let pointer = 0x10000 as *mut c_void;

        flare_core_free(pointer, 4096, 0, null_mut());
        let error = ERROR
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .as_ref()
            .map(|error| error.to_string_lossy().into_owned());
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("cuMemUnmap")),
            "{error:?}"
        );
        {
            let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
            let allocator = arena.as_mut().unwrap();
            assert_eq!(allocator.mappings.get(&0x10000), Some(&4096));
            assert!(allocator.free.is_empty());
        }

        flare_core_free(pointer, 4096, 0, null_mut());
        {
            let mut arena = ARENA.lock().unwrap_or_else(|error| error.into_inner());
            let allocator = arena.as_mut().unwrap();
            assert!(allocator.mappings.is_empty());
            assert_eq!(allocator.free, vec![(0x10000, 4096)]);
            *arena = None;
        }
        assert_eq!(FREE_TEST_UNMAP_CALLS.load(Ordering::SeqCst), 2);
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
    }

    #[test]
    fn small_linux_exports_keep_every_host_range_within_windows_addresses() {
        let device_base = 8 << 40;
        for world in 1..=4 {
            let host = host_base(device_base, world, EXTENT as u64);
            assert_eq!(host, 12 << 40);
            assert!(device_base + u64::from(world) * EXTENT as u64 <= host);
            assert!(host + u64::from(world) * EXTENT as u64 <= 16 << 40);
        }
    }

    #[test]
    fn larger_linux_exports_keep_host_ranges_clear_of_all_device_ranks() {
        let device_base = 8 << 40;
        for world in 5..=24 {
            let host = host_base(device_base, world, EXTENT as u64);
            assert_eq!(host, 32 << 40);
            assert!(device_base + u64::from(world) * EXTENT as u64 <= host);
        }
    }

    #[test]
    fn explicit_device_windows_are_validated() {
        assert_eq!(
            window_host_layout(BASE, EXTENT as u64, 1, 1, None).unwrap().0,
            if cfg!(target_os = "windows") {
                HOST_BASE
            } else {
                host_base(BASE, 1, EXTENT as u64)
            }
        );
        // A 64 GiB window at 256 GiB fits below the host ranges.
        assert!(window_host_layout(0x40_0000_0000, 64 << 30, 2, 1, None).is_ok());
        assert!(window_host_layout(0, 1 << 30, 1, 1, None).is_err());
        assert!(window_host_layout(1 << 40, 0, 1, 1, None).is_err());
        assert!(window_host_layout(u64::MAX - (1 << 30), 1 << 30, 2, 1, None).is_err());
        // A window reaching the host range is rejected. Linux moves its host range to
        // 32 TiB when device windows reach 12 TiB, so only one reaching 32 TiB overlaps it.
        let host = if cfg!(target_os = "windows") {
            HOST_BASE
        } else {
            0x200000000000
        };
        assert!(window_host_layout(host - (1 << 30), 2 << 30, 1, 1, None).is_err());

        // Narrow WDDM address space (40-bit = 1 TiB): HOST_BASE (12 TiB) does not fit,
        // so host ranges are placed after the device windows inside 1 << 40.
        let (narrow_host, narrow_extent) =
            window_host_layout(0x40_0000_0000, 64 << 30, 2, 2 << 20, Some(40)).unwrap();
        assert_eq!(narrow_host, 0x40_0000_0000 + (128 << 30));
        assert!(narrow_extent > 0);
        assert!(narrow_host + 2 * narrow_extent <= (1u64 << 40));

        // If device windows fill the entire WDDM address space, reject cleanly instead of
        // returning an unreservable host base.
        assert!(window_host_layout(0x80_0000_0000, 512 << 30, 1, 2 << 20, Some(40)).is_err());
    }

    #[test]
    fn vmm_host_window_respects_aperture_floor_and_rank_count() {
        let granule = 2 << 20;
        let orin_floor = 0x3_0000_0000u64;
        let orin_nano_cap = 0x18_23c0_0000u64;
        let agx_orin_cap = 0x20_0000_0000u64;
        let below = |cap: u64| {
            move |addr: u64, len: u64| {
                if addr.checked_add(len).is_some_and(|e| e <= cap) {
                    Ok(Ok(()))
                } else {
                    Ok(Err("cuMemAddressReserve status 1".to_string()))
                }
            }
        };
        let plan = |base, extent, world, min_host_base| HostWindowPlan {
            base,
            extent,
            world,
            granule,
            min_host_base,
            default_base: HOST_BASE,
            default_extent: EXTENT as u64,
        };

        // Both 8 GiB Orin Nano and 64 GiB AGX Orin place host VMM at 40..48 GiB so cores
        // exported on AGX remain loadable on Nano.
        for cap in [orin_nano_cap, agx_orin_cap] {
            assert_eq!(
                vmm_host_window(&plan(0x0c_0000_0000, 48 << 30, 1, orin_floor), below(cap))
                    .unwrap()
                    .unwrap(),
                (0x0a_0000_0000, 8 << 30, 8 << 30)
            );
        }

        // When the device window sits at the external restore floor, pre-device placement
        // would collide with seal_low_window(), so host VMM falls back to post-device
        // rounded up to 1 GiB so exported GiB-aligned device reservations never overlap.
        assert_eq!(
            vmm_host_window(
                &plan(orin_floor, (48 << 30) + (4 << 20), 1, orin_floor),
                below(orin_nano_cap),
            )
            .unwrap()
            .unwrap(),
            (orin_floor + (49 << 30), 8 << 30, 8 << 30)
        );

        // Multi-rank (world = 2): host span covers both ranks (2 * 8 GiB) and rejects a
        // default window where only rank 0 would fit.
        let partial_default_cap = HOST_BASE + EXTENT as u64;
        assert_eq!(
            vmm_host_window(
                &plan(0x0c_0000_0000, 32 << 30, 2, orin_floor),
                below(partial_default_cap),
            )
            .unwrap()
            .unwrap(),
            (0x08_0000_0000, 8 << 30, 16 << 30)
        );

        // Full 48-bit aperture keeps the default host base unchanged.
        assert_eq!(
            vmm_host_window(&plan(0x0c_0000_0000, 48 << 30, 2, orin_floor), |_, _| Ok(Ok(())))
                .unwrap()
                .unwrap(),
            (HOST_BASE, EXTENT as u64, 2 * EXTENT as u64)
        );

        // Unreservable apertures return a non-fatal diagnostic preserving CUDA status and ranges,
        // while cleanup failures still propagate as hard errors.
        let msg = vmm_host_window(&plan(0x0c_0000_0000, 48 << 30, 1, orin_floor), |_, _| {
            Ok(Err("cuMemAddressReserve status 2".to_string()))
        })
        .unwrap()
        .unwrap_err();
        assert!(msg.contains("status 2") && msg.contains("0xa00000000+0x200000000"));
        assert!(
            vmm_host_window(&plan(0x0c_0000_0000, 48 << 30, 1, orin_floor), |_, _| {
                Err(invalid("release failed"))
            })
            .is_err()
        );
    }

    #[test]
    fn zero_byte_allocate_and_null_free_do_not_poison_error() {
        let _guard = ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
        assert!(flare_core_allocate(0, 0, null_mut()).is_null());
        assert!(flare_core_transient_allocate(0, 0, null_mut()).is_null());
        flare_core_free(null_mut(), 0, 0, null_mut());
        flare_core_transient_free(null_mut(), 0, 0, null_mut());
        assert!(flare_core_error().is_null());
    }

    #[test]
    fn core_error_pointer_remains_valid_after_error_slot_reset() {
        let _guard = ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
        failure("first allocator failure");
        let pointer = flare_core_error();
        assert!(!pointer.is_null());
        *ERROR.lock().unwrap_or_else(|error| error.into_inner()) = None;
        let text = unsafe { CStr::from_ptr(pointer) }.to_str().unwrap();
        assert_eq!(text, "first allocator failure");
    }

    /// Prints device 0's WDDM GPU virtual address width; run with --ignored on a CUDA host.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn reports_the_device_address_width() {
        let driver = Driver::load().unwrap();
        // SAFETY: cuInit has no preconditions.
        assert_eq!(unsafe { (driver.init)(0) }, 0);
        let bits = address_space::virtual_address_bits(0);
        println!("device 0 GPU virtual address bits: {bits:?}");
        if cfg!(target_os = "windows") {
            assert!(
                bits.is_some_and(|bits| (32..64).contains(&bits)),
                "{bits:?}"
            );
        }
    }

    #[test]
    fn portable_va_window_tracks_default_and_explicit_layouts() {
        for world in [1, 4] {
            assert!(window_fits_portable_va("device", world, None));
            assert!(window_fits_portable_va("peer", world, None));
            assert!(window_fits_portable_va("mapped_host", world, None));
        }
        assert!(window_fits_portable_va("device", 8, None));
        assert!(window_fits_portable_va("peer", 8, None));
        assert!(!window_fits_portable_va("mapped_host", 5, None));
        assert!(!window_fits_portable_va("mapped_host", 8, None));

        if cfg!(target_os = "linux") {
            assert!(!window_fits_portable_va("device", 9, None));
            assert!(!window_fits_portable_va("peer", 16, None));
        }

        // Explicit window above 16 TiB opts out of the portable 44-bit layout.
        let high_window = Some((1u64 << 44, 1u64 << 40));
        assert!(!window_fits_portable_va("device", 1, high_window));
        assert!(!window_fits_portable_va("peer", 1, high_window));
        if cfg!(target_os = "linux") {
            assert!(!window_fits_portable_va("mapped_host", 1, high_window));
        }

        // Explicit low window remains within the portable 44-bit layout while 5 ranks of
        // 1 TiB host ranges starting at HOST_BASE (12 TiB) exceed 16 TiB.
        let low_window = Some((DEFAULT_EXTERNAL_FLOOR, 1u64 << 36));
        assert!(window_fits_portable_va("device", 1, low_window));
        assert!(window_fits_portable_va("mapped_host", 1, low_window));
        assert!(window_fits_portable_va("mapped_host", 4, low_window));
        assert!(!window_fits_portable_va("mapped_host", 5, low_window));

        // Explicit pre-shift default group window matches `None` across multi-rank groups,
        // while a rank-shifted Linux base would overcount past 16 TiB.
        let group_window = Some((BASE, EXTENT as u64));
        assert!(window_fits_portable_va("device", 8, group_window));
        assert!(window_fits_portable_va("peer", 8, group_window));
        assert!(window_fits_portable_va("mapped_host", 4, group_window));
        if cfg!(target_os = "linux") {
            assert!(!window_fits_portable_va(
                "device",
                8,
                Some((BASE + 7 * EXTENT as u64, EXTENT as u64)),
            ));
            assert!(!window_fits_portable_va(
                "mapped_host",
                4,
                Some((BASE + 3 * EXTENT as u64, EXTENT as u64)),
            ));
        }
    }
}
