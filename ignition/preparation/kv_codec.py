# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the GPU KV-cache codec and its CUDA Green Context SM partition budget."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
import threading

from .cubin import compile_cubin

GPU_CODEC_MODULE_NAME = "kv_codec_gpu"
_SOURCE = Path(__file__).with_name("kv_codec_gpu.cu")

# CUDA 13.1 introduced `cuDevSmResourceSplit` with structured backfill.
_STRUCTURED_SM_SPLIT_MIN_DRIVER_VERSION = 13010

_ACTIVE_CODEC_SM_BUDGET_LOCK = threading.RLock()
_ACTIVE_CODEC_SM_BUDGETS: dict[int, list[CodecSmPartitionBudget]] = {}


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _validate_int(value: object, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound = "positive" if minimum == 1 else "nonnegative"
        raise ValueError(f"{name} must be a {bound} integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class CodecSmPartitionBudget:
    """Baseline SM partition geometry for serve-time GPU KV-codec Green Context isolation.

    Mirrors the worker/codec reservation and baseline compute-partition sizing of
    `helios/src/runtime_core/persistent_worker.rs:plan_sm_split()` and
    `plan_split_by_count()` for CUDA 13.1+ structured backfill splits and CUDA 13.0
    count splits. Cluster-width validation (`max_cluster_size`), preferred 16-SM
    compute co-scheduling (`PREFERRED_COMPUTE_COSCHEDULED_SMS`), and CUDA 13.0
    split-by-count flag step-down remain authoritative in Helios and Heliopause.
    """

    total_sms: int
    coscheduled_alignment: int
    min_partition_size: int
    codec_sms: int
    worker_sms: int
    remaining_compute_sms: int
    split_by_count_compute_sms: int
    structured_split: bool = True

    @property
    def reserved_sms(self) -> int:
        return self.worker_sms + self.codec_sms

    @property
    def target_compute_sms(self) -> int:
        return self.remaining_compute_sms if self.structured_split else self.split_by_count_compute_sms

    @property
    def feasible(self) -> bool:
        return self.codec_sms > 0 and self.target_compute_sms >= self.min_partition_size


def compute_codec_sm_partition_budget(
    total_sms: int,
    *,
    min_sm_partition_size: int,
    sm_coscheduled_alignment: int,
    worker_sm_count: int = 0,
    structured_split: bool = True,
) -> CodecSmPartitionBudget:
    """Compute GPU KV-codec and compute SM budgets matching Helios `plan_sm_split`."""
    total = _validate_int(total_sms, name="total_sms", minimum=1)
    raw_min_part = _validate_int(min_sm_partition_size, name="min_sm_partition_size", minimum=0)
    raw_align = _validate_int(sm_coscheduled_alignment, name="sm_coscheduled_alignment", minimum=0)
    raw_worker = _validate_int(worker_sm_count, name="worker_sm_count", minimum=0)
    if not isinstance(structured_split, bool):
        raise TypeError("structured_split must be a boolean")

    coscheduled = max(2, raw_align)
    min_partition = max(coscheduled, raw_min_part)
    aligned_codec = _align_up(min_partition, coscheduled)
    aligned_worker = _align_up(max(raw_worker, min_partition), coscheduled) if raw_worker > 0 else 0
    reserved = aligned_worker + aligned_codec
    remaining = max(0, total - reserved)
    split_by_count = (remaining // coscheduled) * coscheduled
    return CodecSmPartitionBudget(
        total_sms=total,
        coscheduled_alignment=coscheduled,
        min_partition_size=min_partition,
        codec_sms=aligned_codec,
        worker_sms=aligned_worker,
        remaining_compute_sms=remaining,
        split_by_count_compute_sms=split_by_count,
        structured_split=structured_split,
    )


def _resolve_cuda_ordinal(device: object = None) -> int | None:
    if isinstance(device, bool):
        return None
    if isinstance(device, int):
        return device if device >= 0 else None
    try:
        import torch
    except ImportError:
        return None
    if device is None:
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.current_device())
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return None
    if resolved.index is not None:
        return int(resolved.index)
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.current_device())


def query_codec_sm_partition_budget(
    device: object = None,
    *,
    worker_sm_count: int = 0,
) -> CodecSmPartitionBudget | None:
    """Query CUDA device SM resource geometry and return the GPU KV-codec partition budget.

    Returns ``None`` when no CUDA device is available or the active driver does
    not support ``cuDeviceGetDevResource``.
    """
    _validate_int(worker_sm_count, name="worker_sm_count", minimum=0)
    ordinal = _resolve_cuda_ordinal(device)
    if ordinal is None:
        return None
    try:
        import torch
        from cuda.bindings import driver as cuda
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    if not hasattr(cuda, "cuDeviceGetDevResource") or not hasattr(cuda, "cuDeviceGet"):
        return None
    try:
        torch.cuda.init()
        err, cu_dev = cuda.cuDeviceGet(ordinal)
        if err != cuda.CUresult.CUDA_SUCCESS:
            return None
        err, dev_res = cuda.cuDeviceGetDevResource(
            cu_dev,
            cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            return None
        total_sms = int(dev_res.sm.smCount)
        if total_sms <= 0:
            return None
        min_part = int(dev_res.sm.minSmPartitionSize)
        align = int(dev_res.sm.smCoscheduledAlignment)
        structured_split = False
        if hasattr(cuda, "cuDevSmResourceSplit") and hasattr(cuda, "cuDriverGetVersion"):
            ver_err, driver_version = cuda.cuDriverGetVersion()
            if ver_err == cuda.CUresult.CUDA_SUCCESS:
                structured_split = int(driver_version) >= _STRUCTURED_SM_SPLIT_MIN_DRIVER_VERSION
    except (RuntimeError, OSError):
        return None
    return compute_codec_sm_partition_budget(
        total_sms,
        min_sm_partition_size=min_part,
        sm_coscheduled_alignment=align,
        worker_sm_count=worker_sm_count,
        structured_split=structured_split,
    )


def _b12x_limit_active_sm_count():
    try:
        from b12x._lib.utils.device import limit_active_sm_count
    except ImportError:
        return None
    return limit_active_sm_count


def _b12x_active_sm_count_limit():
    try:
        from b12x._lib.utils.device import active_sm_count_limit
    except ImportError:
        return None
    return active_sm_count_limit


def active_codec_sm_budget(device: object = None) -> CodecSmPartitionBudget | None:
    """Return the tightest active export GPU KV-codec SM budget for ``device``, if any."""
    ordinal = _resolve_cuda_ordinal(device)
    if ordinal is None:
        return None
    with _ACTIVE_CODEC_SM_BUDGET_LOCK:
        stack = _ACTIVE_CODEC_SM_BUDGETS.get(ordinal)
        if not stack:
            return None
        return min(stack, key=lambda entry: entry.target_compute_sms)


def active_sm_cap(device: object = None) -> int | None:
    """Return the tightest active SM cap for ``device``, or ``None`` for uncapped/non-CUDA."""
    ordinal = _resolve_cuda_ordinal(device)
    if ordinal is None:
        return None
    caps: list[int] = []
    budget = active_codec_sm_budget(ordinal)
    if budget is not None and budget.feasible:
        caps.append(budget.target_compute_sms)
    active_sm_count_limit = _b12x_active_sm_count_limit()
    if active_sm_count_limit is not None:
        sm_limit = active_sm_count_limit(ordinal)
        if sm_limit is not None:
            caps.append(int(sm_limit))
    return min(caps) if caps else None


def effective_device_sm_count(device: object, physical_sms: int) -> int:
    """Clamp ``physical_sms`` by any active export SM budget or b12x SM cap on ``device``."""
    total = _validate_int(physical_sms, name="physical_sms", minimum=1)
    cap = active_sm_cap(device)
    return min(total, cap) if cap is not None else total


@contextmanager
def _enter_sm_budget_scope(
    ordinal: int,
    *,
    budget: CodecSmPartitionBudget | None,
    sm_limit: int | None,
):
    limit_active_sm_count = _b12x_limit_active_sm_count()
    if limit_active_sm_count is None:
        yield None
        return
    with ExitStack() as stack:
        if sm_limit is not None:
            stack.enter_context(limit_active_sm_count(sm_limit, device=ordinal))
        if budget is not None and budget.feasible:
            with _ACTIVE_CODEC_SM_BUDGET_LOCK:
                _ACTIVE_CODEC_SM_BUDGETS.setdefault(ordinal, []).append(budget)

            def _pop_budget() -> None:
                with _ACTIVE_CODEC_SM_BUDGET_LOCK:
                    entries = _ACTIVE_CODEC_SM_BUDGETS.get(ordinal)
                    if entries:
                        for idx in range(len(entries) - 1, -1, -1):
                            if entries[idx] == budget:
                                entries.pop(idx)
                                break
                        if not entries:
                            _ACTIVE_CODEC_SM_BUDGETS.pop(ordinal, None)

            stack.callback(_pop_budget)
        yield budget


def snapshot_active_sm_budget(
    device: object = None,
) -> tuple[CodecSmPartitionBudget | None, int | None]:
    """Capture a picklable ``(codec_budget, sm_cap)`` snapshot for spawned compiler workers."""
    ordinal = _resolve_cuda_ordinal(device)
    if ordinal is None:
        return None, None
    budget = active_codec_sm_budget(ordinal)
    if budget is not None and not budget.feasible:
        budget = None
    return budget, active_sm_cap(ordinal)


@contextmanager
def bind_active_sm_budget(
    device: object,
    snapshot: tuple[CodecSmPartitionBudget | None, int | None] = (None, None),
):
    """Rebind a parent process's ``snapshot_active_sm_budget`` inside a compiler worker."""
    budget, sm_cap = snapshot
    if budget is None and sm_cap is None:
        yield None
        return
    ordinal = _resolve_cuda_ordinal(device)
    if ordinal is None:
        yield None
        return
    effective_limit = (
        sm_cap
        if sm_cap is not None
        else (budget.target_compute_sms if budget is not None else None)
    )
    with _enter_sm_budget_scope(
        ordinal,
        budget=budget,
        sm_limit=effective_limit,
    ) as active_budget:
        yield active_budget


@contextmanager
def reserve_codec_sm_budget(device: object = None, *, worker_sm_count: int = 0):
    """Cap b12x active SM counts to the serve-time compute partition for ``device``.

    Reserves the aligned GPU KV-codec SM partition during preparation, tuning,
    compilation, and CUDA graph capture so spin-barrier and cooperative kernels
    fit inside Helios's serve-time Green Context compute partition without
    switching the primary CUDA context. Yields ``None`` without recording an
    active budget when ``b12x._lib.utils.device.limit_active_sm_count`` is
    unavailable.
    """
    ordinal = _resolve_cuda_ordinal(device)
    budget = query_codec_sm_partition_budget(ordinal, worker_sm_count=worker_sm_count)
    if ordinal is None or budget is None or not budget.feasible:
        yield budget
        return
    with _enter_sm_budget_scope(
        ordinal,
        budget=budget,
        sm_limit=budget.target_compute_sms,
    ) as active_budget:
        yield active_budget


def codec_sm_headroom_warning(
    graphs: Mapping[str, object],
    budget: CodecSmPartitionBudget | None,
    *,
    worker_graphs: Iterable[str] = (),
) -> str | None:
    """Return a warning if non-worker graphs leave insufficient SMs for the GPU KV codec."""
    if budget is None:
        return None
    worker_set = frozenset(worker_graphs)
    partition_parts = []
    if budget.worker_sms > 0:
        partition_parts.append(f"persistent worker ({budget.worker_sms} SMs)")
    partition_parts.append(f"GPU KV codec ({budget.codec_sms} SMs)")
    partition_desc = " and ".join(partition_parts)

    if not budget.feasible:
        return (
            f"bundled GPU KV codec cannot form a compute partition on this {budget.total_sms}-SM GPU: "
            f"{partition_desc} at co-scheduled alignment {budget.coscheduled_alignment} leaves "
            f"{budget.target_compute_sms} compute SMs (< minimum partition {budget.min_partition_size} SMs); "
            "flare run --lossless-kv-compression gpu will fail startup on this GPU "
            "(--lossless-kv-compression cpu and off remain unaffected)"
        )

    non_worker_count = 0
    offending: list[tuple[int, str]] = []
    for name, graph in graphs.items():
        if name in worker_set:
            continue
        non_worker_count += 1
        raw_min_sms = graph if isinstance(graph, int) and not isinstance(graph, bool) else getattr(
            graph, "_flare_min_compute_sms", 0
        )
        min_sms = 0 if raw_min_sms is None else int(raw_min_sms)
        if min_sms > budget.target_compute_sms:
            offending.append((min_sms, name))

    if not offending:
        return None

    offending.sort(key=lambda item: (-item[0], item[1]))
    max_required = offending[0][0]
    sample = ", ".join(f"{name}={sms}" for sms, name in offending[:5])
    if len(offending) > 5:
        sample = f"{sample}, ... (+{len(offending) - 5} more)"
    return (
        f"{len(offending)}/{non_worker_count} exported graphs require up to min_compute_sms={max_required} "
        f"({sample}), exceeding the {budget.target_compute_sms} compute SMs remaining out of "
        f"{budget.total_sms} SMs after reserving {partition_desc} at co-scheduled alignment "
        f"{budget.coscheduled_alignment}; flare run --lossless-kv-compression gpu will fail startup "
        "on this GPU (--lossless-kv-compression cpu and off remain unaffected)"
    )


def compile_gpu_codec_cubin(
    capability: tuple[int, int] | None = None,
    *,
    device: int | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Compile `kv_codec_gpu.cu` into a target-architecture ELF cubin and return its path.

    Caches the compiled cubin per `(arch, source_hash, nvcc_version)` under `cache_dir / "kv_codec"`
    when provided (typically `[paths] kernel_cache`), falling back to a per-user temporary directory
    so multi-rank TP exports compile once and reuse the verified ELF cubin.
    """
    if capability is None:
        import torch

        capability = tuple(int(x) for x in torch.cuda.get_device_capability(device))
    return compile_cubin(_SOURCE, capability, cache_dir, "kv_codec")
