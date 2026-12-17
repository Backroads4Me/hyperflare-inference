/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host retention of published prefix checkpoints in registered memory and on disk.
//!
//! A GPU prefix checkpoint owns its tail pages, the complete cache pages since its
//! parent, and one continuation-state row. The host store copies those bytes out
//! at publication and copies them back into free GPU
//! ids when a later request matches a checkpoint the GPU no longer holds. The
//! restored bytes are published as an ordinary GPU checkpoint, so the model
//! worker, the scheduler, and the recipes see no difference between a checkpoint
//! produced by prefill and one restored from the host.
//!
#[cfg(all(test, feature = "runtime-core"))]
mod gpu_tests;
pub mod copy_gate;
#[cfg(feature = "runtime-core")]
pub(crate) mod pool;
mod registrar;
pub mod shard;
pub mod transfer;
#[cfg(test)]
pub(crate) use transfer::GpuRankCodec;

pub use copy_gate::{
    CopyEngineGate, CopyGateStats, GATED_BACKGROUND_BATCH_BYTES, GATED_BACKGROUND_BATCH_MAX_BYTES,
    GATED_BACKGROUND_BATCH_MIN_BYTES, OffloadPriority, PeerGraphGuard, PeerGraphLeases,
    validate_background_batch_bytes,
};

pub use flare_selene::pool::{PoolOptions, parse_pool_address};
use flare_selene::{CacheGeometry, HostStore};

use crate::Result;

pub use flare_selene::offload::{
    DiskAdmission, KvCompression, PrefixCacheOffload, Preparation, PrepareInputs, PrepareTimings,
    Prepared, Resolved, Shared, input_memory_bytes, parse_disk_admission, parse_drain_on_shutdown,
    parse_max_age, parse_size,
};

#[derive(Clone, Debug)]
pub struct Binding {
    inner: flare_selene::offload::Binding,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
    gpu_codecs: GpuCodecSleepHandle,
}

impl Binding {
    pub(crate) fn new(
        inner: flare_selene::offload::Binding,
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
        gpu_codecs: GpuCodecSleepHandle,
    ) -> Self {
        Self {
            inner,
            gpu_cubins,
            copy_gate,
            gpu_codecs,
        }
    }

    pub(crate) fn copy_gate(&self) -> Option<std::sync::Arc<CopyEngineGate>> {
        self.copy_gate.clone()
    }

    pub(crate) fn gpu_codecs(&self) -> GpuCodecSleepHandle {
        self.gpu_codecs.clone()
    }

    pub fn inputs(&self) -> Option<flare_selene::input::InputStore> {
        self.inner.inputs()
    }

    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    pub fn shares(&self, other: &Self) -> bool {
        self.inner.shares(&other.inner)
    }

    pub fn sharded(&self) -> bool {
        self.inner.sharded()
    }

    /// Whether this prepared store can serve ranks running in separate processes:
    /// either mirrored disk shards or a joined multi-host pool-only client with
    /// the exact expected number of peer ranks.
    pub fn supports_rank_processes(&self, peer_count: usize) -> bool {
        self.inner.supports_rank_processes(peer_count)
    }

    pub fn take(&self) -> Option<(Prepared, Vec<std::sync::Arc<Vec<u8>>>)> {
        self.inner
            .take()
            .map(|prepared| (prepared, self.gpu_cubins.clone()))
    }
}

pub fn prepare_with_inputs(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
) -> Result<Preparation> {
    prepare_with_inputs_budget(options, identity, geometry, contexts, inputs, None)
}

pub fn prepare_with_inputs_budget(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        |_| {},
    )
}

pub use flare_selene::offload::ScanObserver;

pub fn prepare_with_inputs_budget_with_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    on_step: impl FnMut(&str),
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_scan_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        on_step,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_with_inputs_budget_with_scan_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    on_step: impl FnMut(&str),
    scan_observer: Option<std::sync::Arc<dyn ScanObserver>>,
) -> Result<Preparation> {
    Ok(flare_selene::offload::prepare_with_inputs_budget_with_scan_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        &registrar::CudaRegistrar,
        on_step,
        scan_observer,
    )?)
}

/// Handle for releasing and reallocating non-VMM `GpuRankCodec` device scratch buffers
/// across GPU sleep/wake transitions once all Selene transfers have drained.
///
/// Tracks live per-rank codec instances via weak references so closing a host store or peer
/// offload service releases its GPU codec resources immediately without extending lifetimes.
#[derive(Clone, Default)]
pub struct GpuCodecSleepHandle {
    shared: transfer::SharedGpuCodecs,
}

impl std::fmt::Debug for GpuCodecSleepHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuCodecSleepHandle").finish_non_exhaustive()
    }
}

impl GpuCodecSleepHandle {
    pub(crate) fn shared(&self) -> transfer::SharedGpuCodecs {
        self.shared.clone()
    }

    #[cfg(test)]
    pub(crate) fn from_shared(shared: transfer::SharedGpuCodecs) -> Self {
        Self { shared }
    }

    fn is_cuda_oom(err: &crate::Error) -> bool {
        matches!(
            err,
            crate::Error::Execution(crate::ExecutionError::Driver(crate::CudaError { code: 2, .. }))
        )
    }

    fn live_codecs(&self) -> Vec<std::sync::Arc<std::sync::Mutex<transfer::GpuRankCodec>>> {
        let mut map = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::with_capacity(map.len());
        map.retain(|_, weak| {
            if let Some(codec) = weak.upgrade() {
                live.push(codec);
                true
            } else {
                false
            }
        });
        live
    }

    pub(crate) fn release_device_buffers(&self) -> Result<u64> {
        let codecs = self.live_codecs();
        let mut freed = 0u64;
        for codec in codecs {
            let bytes = codec
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release_device_buffers()?;
            freed = freed.saturating_add(bytes);
        }
        Ok(freed)
    }

    pub(crate) fn reallocate_device_buffers(&self) -> Result<u64> {
        let codecs = self.live_codecs();
        let mut restored = 0u64;
        for (idx, codec) in codecs.iter().enumerate() {
            match codec
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reallocate_device_buffers()
            {
                Ok(bytes) => restored = restored.saturating_add(bytes),
                Err(err) => {
                    for prev in &codecs[..idx] {
                        if let Err(rollback_err) = prev
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .release_device_buffers()
                        {
                            return Err(crate::Error::execution(
                                crate::ExecutionError::Worker,
                                format!(
                                    "failed to roll back GPU KV codec workspace after {err}: {rollback_err}"
                                ),
                            ));
                        }
                    }
                    if Self::is_cuda_oom(&err) {
                        return Err(crate::Error::admission(
                            crate::AdmissionError::Capacity,
                            format!(
                                "insufficient GPU memory to reallocate GPU KV codec workspace on wake: {err}"
                            ),
                        ));
                    }
                    return Err(err);
                }
            }
        }
        Ok(restored)
    }
}

pub fn open(
    prepared: Prepared,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
) -> Result<Box<dyn HostStore>> {
    open_with_shared_gpu_codecs(
        prepared,
        gpu_cubins,
        copy_gate,
        GpuCodecSleepHandle::default(),
    )
}

pub(crate) fn open_with_shared_gpu_codecs(
    prepared: Prepared,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
    gpu_codecs: GpuCodecSleepHandle,
) -> Result<Box<dyn HostStore>> {
    let copiers =
        transfer::Copiers::with_shared_gpu_codecs(gpu_cubins, gpu_codecs.shared(), copy_gate);
    Ok(flare_selene::offload::open(prepared, &copiers)?)
}

/// One bounded ordinary-memory window for serialized prepared inputs and disk-read leases.
pub fn input_staging_bytes(
    contract: &crate::model::PreparedContract,
    buffer_bytes: impl Fn(&str) -> Option<u64>,
) -> Result<u64> {
    use crate::model::contract::ValueSource;
    let mut maximum = 0;
    for graph in &contract.graphs {
        let mut bytes = 0u64;
        for binding in graph
            .inputs
            .iter()
            .filter(|binding| binding.source == ValueSource::ImageTensor)
        {
            let input =
                buffer_bytes(&binding.buffer).ok_or("prepared image input buffer is absent")?;
            bytes = bytes
                .checked_add(input)
                .ok_or("prepared image input extent overflows")?;
        }
        maximum = maximum.max(bytes);
    }
    if maximum == 0 {
        Ok(0)
    } else {
        maximum
            .checked_add(4096)
            .ok_or_else(|| "prepared input staging extent overflows".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupOutcome {
    NoMatch,
    CostRejected,
    CapacityRejected,
    EnqueueRejected,
    Admitted,
}
