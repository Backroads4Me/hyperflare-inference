# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ignition GPU KV-cache codec cubin compilation and SM partition budgets."""

from contextlib import contextmanager
from types import SimpleNamespace
import warnings

import pytest

from ignition.preparation import runtime_core_pb2
from ignition.preparation.cubin import _target_arch
from ignition.preparation.kv_codec import (
    GPU_CODEC_MODULE_NAME,
    active_codec_sm_budget,
    active_sm_cap,
    codec_sm_headroom_warning,
    compute_codec_sm_partition_budget,
    effective_device_sm_count,
    reserve_codec_sm_budget,
)


def test_target_arch_formatting():
    assert _target_arch((10, 3)) == "sm_103a"
    assert _target_arch((12, 0)) == "sm_120a"
    assert _target_arch((12, 1)) == "sm_121a"
    assert _target_arch((9, 0)) == "sm_90a"
    assert _target_arch((8, 9)) == "sm_89"


def test_codec_layout_proto_gpu_module_optional():
    empty = runtime_core_pb2.CodecLayout(revision=1)
    assert not empty.HasField("gpu_module")
    roundtrip_empty = runtime_core_pb2.CodecLayout()
    roundtrip_empty.ParseFromString(empty.SerializeToString())
    assert not roundtrip_empty.HasField("gpu_module")

    populated = runtime_core_pb2.CodecLayout(revision=1, gpu_module=GPU_CODEC_MODULE_NAME)
    assert populated.HasField("gpu_module")
    assert populated.gpu_module == GPU_CODEC_MODULE_NAME
    roundtrip_populated = runtime_core_pb2.CodecLayout()
    roundtrip_populated.ParseFromString(populated.SerializeToString())
    assert roundtrip_populated.HasField("gpu_module")
    assert roundtrip_populated.gpu_module == GPU_CODEC_MODULE_NAME


def test_gpu_codec_source_packaged():
    from ignition.preparation import kv_codec

    assert kv_codec._SOURCE.is_file(), f"missing packaged CUDA source: {kv_codec._SOURCE}"


def test_compiled_gpu_codec_cubin_declares_no_elf_globals(tmp_path):
    import os
    import shutil
    import subprocess
    import pytest

    if not os.environ.get("FLARE_RUN_CUDA_TESTS"):
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to compile and inspect kv_codec_gpu.cubin")
    if shutil.which("readelf") is None:
        pytest.skip("readelf not available")

    from ignition.preparation.kv_codec import compile_gpu_codec_cubin

    cubin = compile_gpu_codec_cubin((12, 0), cache_dir=tmp_path)
    out = subprocess.run(
        ["readelf", "-sW", str(cubin)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    globals_defined = [
        line
        for line in out.splitlines()
        if len(line.split()) >= 8 and line.split()[3] == "OBJECT" and line.split()[6] != "UND"
    ]
    assert globals_defined == [], f"standalone cubin must declare zero ELF globals: {globals_defined}"


def test_compute_codec_sm_partition_budget_matches_helios_plan_sm_split():
    # 48-SM GB10 (SM121): alignment=2, min_partition=2 -> codec=2, compute=46.
    gb10 = compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    assert gb10.codec_sms == 2
    assert gb10.worker_sms == 0
    assert gb10.remaining_compute_sms == 46
    assert gb10.split_by_count_compute_sms == 46
    assert gb10.target_compute_sms == 46
    assert gb10.feasible

    # 188-SM RTX PRO 6000 (SM120): alignment=8, min_partition=8 -> codec=8, structured=180, split-by-count=176.
    sm120_structured = compute_codec_sm_partition_budget(
        188, min_sm_partition_size=8, sm_coscheduled_alignment=8, structured_split=True
    )
    assert sm120_structured.codec_sms == 8
    assert sm120_structured.remaining_compute_sms == 180
    assert sm120_structured.split_by_count_compute_sms == 176
    assert sm120_structured.target_compute_sms == 180
    assert sm120_structured.feasible

    sm120_count = compute_codec_sm_partition_budget(
        188, min_sm_partition_size=8, sm_coscheduled_alignment=8, structured_split=False
    )
    assert sm120_count.target_compute_sms == 176

    # 148-SM SM103 with 8-SM persistent worker -> worker=8, codec=8, compute=132.
    sm103_worker = compute_codec_sm_partition_budget(
        148, min_sm_partition_size=8, sm_coscheduled_alignment=8, worker_sm_count=8
    )
    assert sm103_worker.worker_sms == 8
    assert sm103_worker.codec_sms == 8
    assert sm103_worker.reserved_sms == 16
    assert sm103_worker.remaining_compute_sms == 132
    assert sm103_worker.split_by_count_compute_sms == 128
    assert sm103_worker.feasible

    # Too few SMs to leave min_partition_size for compute -> infeasible.
    tiny = compute_codec_sm_partition_budget(
        8, min_sm_partition_size=8, sm_coscheduled_alignment=8
    )
    assert tiny.remaining_compute_sms == 0
    assert not tiny.feasible

    with pytest.raises(ValueError, match="total_sms"):
        compute_codec_sm_partition_budget(0, min_sm_partition_size=2, sm_coscheduled_alignment=2)
    with pytest.raises(ValueError, match="worker_sm_count"):
        compute_codec_sm_partition_budget(48, min_sm_partition_size=2, sm_coscheduled_alignment=2, worker_sm_count=-1)


def test_codec_sm_headroom_warning_reports_overflow_and_ignores_workers():
    gb10 = compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    ok_graphs = {
        "decode1": SimpleNamespace(_flare_min_compute_sms=42),
        "prefill8192": SimpleNamespace(_flare_min_compute_sms=46),
        "worker_graph": SimpleNamespace(_flare_min_compute_sms=48),
    }
    assert codec_sm_headroom_warning(ok_graphs, gb10, worker_graphs=("worker_graph",)) is None

    overflow_graphs = {
        "decode1": SimpleNamespace(_flare_min_compute_sms=42),
        "speculative1x1": SimpleNamespace(_flare_min_compute_sms=47),
        "prefill8192": SimpleNamespace(_flare_min_compute_sms=48),
        "worker_graph": SimpleNamespace(_flare_min_compute_sms=48),
    }
    msg = codec_sm_headroom_warning(overflow_graphs, gb10, worker_graphs=("worker_graph",))
    assert msg is not None
    assert "2/3 exported graphs" in msg
    assert "min_compute_sms=48" in msg
    assert "prefill8192=48, speculative1x1=47" in msg
    assert "46 compute SMs remaining out of 48 SMs" in msg
    assert "GPU KV codec (2 SMs)" in msg
    assert "--lossless-kv-compression gpu" in msg

    sm103_worker = compute_codec_sm_partition_budget(
        148, min_sm_partition_size=8, sm_coscheduled_alignment=8, worker_sm_count=8
    )
    worker_msg = codec_sm_headroom_warning({"prefill": 140}, sm103_worker)
    assert worker_msg is not None
    assert "persistent worker (8 SMs) and GPU KV codec (8 SMs)" in worker_msg

    infeasible = compute_codec_sm_partition_budget(
        8, min_sm_partition_size=8, sm_coscheduled_alignment=8
    )
    infeasible_msg = codec_sm_headroom_warning({"decode1": 4}, infeasible)
    assert infeasible_msg is not None
    assert "cannot form a compute partition" in infeasible_msg


def test_query_codec_sm_partition_budget_structured_split_falls_back_conservatively(monkeypatch):
    import sys
    import torch
    from ignition.preparation import kv_codec

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)

    state = {"ver_err": 0, "ver": 13010}
    fake_res = SimpleNamespace(
        sm=SimpleNamespace(smCount=188, minSmPartitionSize=8, smCoscheduledAlignment=8)
    )
    fake_driver = SimpleNamespace(
        CUresult=SimpleNamespace(CUDA_SUCCESS=0),
        CUdevResourceType=SimpleNamespace(CU_DEV_RESOURCE_TYPE_SM=0),
        cuDeviceGet=lambda ordinal: (0, ordinal),
        cuDeviceGetDevResource=lambda _dev, _kind: (0, fake_res),
        cuDevSmResourceSplit=object(),
        cuDriverGetVersion=lambda: (state["ver_err"], state["ver"]),
    )
    fake_cuda_pkg = SimpleNamespace(bindings=SimpleNamespace(driver=fake_driver))
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_cuda_pkg.bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)

    b_131 = kv_codec.query_codec_sm_partition_budget(0)
    assert b_131 is not None and b_131.structured_split is True
    assert b_131.target_compute_sms == 180

    # Non-CUDA_SUCCESS from cuDriverGetVersion falls back conservatively to count split (176).
    state["ver_err"] = 1
    b_err = kv_codec.query_codec_sm_partition_budget(0)
    assert b_err is not None and b_err.structured_split is False
    assert b_err.target_compute_sms == 176

    # CUDA 13.0 driver (< 13010) also uses count split.
    state["ver_err"] = 0
    state["ver"] = 13000
    b_130 = kv_codec.query_codec_sm_partition_budget(0)
    assert b_130 is not None and b_130.structured_split is False
    assert b_130.target_compute_sms == 176

    # Driver symbol RuntimeError returns None gracefully.
    fake_driver.cuDeviceGetDevResource = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("symbol not found")
    )
    assert kv_codec.query_codec_sm_partition_budget(0) is None


def test_reserve_codec_sm_budget_tracks_active_budget_and_limits_b12x(monkeypatch):
    from ignition.preparation import kv_codec

    gb10 = compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gb10)

    recorded_limits = []

    @contextmanager
    def _fake_limit(max_sms, *, device=None):
        recorded_limits.append(("enter", max_sms, device))
        try:
            yield max_sms
        finally:
            recorded_limits.append(("exit", max_sms, device))

    import b12x._lib.utils.device as b12x_dev

    monkeypatch.setattr(b12x_dev, "limit_active_sm_count", _fake_limit, raising=False)

    assert active_codec_sm_budget(0) is None
    with reserve_codec_sm_budget(0) as budget:
        assert budget == gb10
        assert active_codec_sm_budget(0) == gb10
        assert recorded_limits == [("enter", 46, 0)]
    assert active_codec_sm_budget(0) is None
    assert recorded_limits == [("enter", 46, 0), ("exit", 46, 0)]

    # When b12x lacks limit_active_sm_count, do not record an unenforced budget.
    monkeypatch.setattr(kv_codec, "_b12x_limit_active_sm_count", lambda: None)
    with reserve_codec_sm_budget(0) as unenforced:
        assert unenforced is None
        assert active_codec_sm_budget(0) is None


def test_core_storage_codec_sm_budget_cm_follows_export_options(monkeypatch, tmp_path):
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.core_storage import CoreStorage

    fake_storage = object.__new__(CoreStorage)
    fake_storage.device = 0

    assert fake_storage._codec_sm_budget_cm() is None
    with export_options(tmp_path, reserve_kv_codec_sms=False):
        assert fake_storage._codec_sm_budget_cm() is None

    entered = []
    from ignition.preparation import kv_codec

    @contextmanager
    def _fake_reserve(device):
        entered.append(device)
        yield None

    monkeypatch.setattr(kv_codec, "reserve_codec_sm_budget", _fake_reserve)
    with export_options(tmp_path, reserve_kv_codec_sms=True):
        cm = fake_storage._codec_sm_budget_cm()
        assert cm is not None
        with cm:
            pass
    assert entered == [0]


def test_forward_cache_key_distinguishes_codec_sm_budget(monkeypatch, tmp_path):
    import torch
    import b12x._lib.utils.device as b12x_dev
    from ignition.preparation import aot, kv_codec

    props = SimpleNamespace(name="NVIDIA GB10", major=12, minor=1, multi_processor_count=48)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    monkeypatch.setattr(aot, "runtime_patches", SimpleNamespace(apply=lambda: None, identity=lambda: "id"))

    gb10 = compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gb10)

    active_limits: dict[int, list[int]] = {}
    queried_ordinals: list[object] = []

    @contextmanager
    def _fake_limit_active_sm_count(max_sms, *, device=None):
        assert isinstance(device, int) and not isinstance(device, bool)
        active_limits.setdefault(device, []).append(int(max_sms))
        try:
            yield min(active_limits[device])
        finally:
            active_limits[device].pop()

    def _fake_active_sm_count_limit(device=None):
        queried_ordinals.append(device)
        assert isinstance(device, int) and not isinstance(device, bool)
        stack = active_limits.get(device)
        return min(stack) if stack else None

    monkeypatch.setattr(
        b12x_dev, "limit_active_sm_count", _fake_limit_active_sm_count, raising=False
    )
    monkeypatch.setattr(
        b12x_dev, "active_sm_count_limit", _fake_active_sm_count_limit, raising=False
    )

    # Non-CUDA devices (e.g. device="cpu") bypass b12x SM-limit queries completely.
    cpu_cache = aot.ForwardCache(namespace={"k": "v"}, device="cpu", root=tmp_path)
    assert cpu_cache._key_tail[-1] == 48
    assert queried_ordinals == []
    assert active_sm_cap("cpu") is None
    assert effective_device_sm_count("cpu", 48) == 48

    uncapped = aot.ForwardCache(namespace={"k": "v"}, device=torch.device("cuda", 0), root=tmp_path)
    assert queried_ordinals == [0]
    with reserve_codec_sm_budget(0):
        capped = aot.ForwardCache(namespace={"k": "v"}, device=torch.device("cuda", 0), root=tmp_path)
        with _fake_limit_active_sm_count(44, device=0):
            tighter = aot.ForwardCache(
                namespace={"k": "v"}, device=torch.device("cuda", 0), root=tmp_path
            )

    assert uncapped.root != capped.root
    assert capped.root != tighter.root
    assert uncapped._key_tail[-1] == 48
    assert capped._key_tail[-1] == 46
    assert tighter._key_tail[-1] == 44
    assert all(isinstance(item, int) and item == 0 for item in queried_ordinals)


def test_export_model_warns_on_codec_sm_headroom_overflow(monkeypatch, tmp_path):
    import sys
    import torch
    from ignition.preparation import kv_codec, provenance, runtime_core, tensor_metadata
    from ignition.preparation import memory_inventory

    gb10 = compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    fake_cubin = tmp_path / "kv_codec_gpu.cubin"
    fake_cubin.write_bytes(b"\x7fELF")

    monkeypatch.setattr(kv_codec, "compile_gpu_codec_cubin", lambda **_kw: fake_cubin)
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gb10)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda **_kw: [])
    monkeypatch.setattr(tensor_metadata, "live_metadata", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(provenance, "flush_finalizers", lambda: None)
    monkeypatch.setattr(memory_inventory, "summarize_cuda_segments", lambda *_a, **_kw: {})
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *_a, **_kw: {})
    monkeypatch.setattr(runtime_core, "_graphs", lambda *_a, **_kw: [])
    monkeypatch.setattr(runtime_core.RuntimeCore, "_capture", lambda self, *_a, **_kw: setattr(self, "external", {}))

    fake_heliopause = SimpleNamespace(
        current_context=lambda: (0x1000, 0),
        export_synchronize=lambda *_a, **_kw: None,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)

    def _run_export(min_compute_sms: int, *, has_codec: bool):
        storage = SimpleNamespace(
            error=None,
            has_unmapped_persistent=False,
            dynamic_regions=(),
            graph_pool=SimpleNamespace(id=(0, 1)),
            device=0,
            unused_ranges=lambda **_kw: [],
            transports=(),
            mappings={},
            granularity=2 << 20,
            peer_storage=None,
            host_regions=(),
            numeric_storage=None,
            rank=0,
            world=1,
            local_ranks=1,
            EXTERNAL_FLOOR=0,
            integrated=False,
        )
        images = SimpleNamespace(allocations={}, native=None)
        graph = SimpleNamespace(_flare_min_compute_sms=min_compute_sms)
        cache_cfg = {"codec_layout": {"revision": 1}} if has_codec else {}
        prepared = SimpleNamespace(
            _consumed=False,
            export_zero_ranges=(),
            buffers={},
            graphs={"prefill8192": graph},
            server_config={"model_contract": {"cache": cache_cfg}},
            export_manifest=lambda: {"graphs": []},
            export_events={},
            core_data=None,
            persistent_workers=(),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runtime_core.export_model(prepared, images, storage, tmp_path / "rank0", options={})
        return [str(item.message) for item in caught]

    overflow = _run_export(48, has_codec=True)
    assert len(overflow) == 1
    assert "prefill8192=48" in overflow[0]
    assert "46 compute SMs remaining" in overflow[0]

    assert _run_export(46, has_codec=True) == []
    assert _run_export(48, has_codec=False) == []

    # Failed SM partition geometry query surfaces an explicit unverified-headroom warning.
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: None)
    unverified = _run_export(46, has_codec=True)
    assert len(unverified) == 1
    assert "could not query CUDA SM resource partition geometry" in unverified[0]


def test_cli_export_reserves_kv_codec_sms_only_for_paged_kv_recipes(monkeypatch, tmp_path):
    from ignition.cli import serve
    from ignition.preparation.core_snapshot import _OPTIONS

    captured = []

    def _run_with_page_tokens(page_tokens):
        captured.clear()
        recipe = SimpleNamespace(
            export_repository=None,
            page_tokens=page_tokens,
            parameters=SimpleNamespace(
                max_concurrency_limit=64,
                unified_export_entries=lambda *_a, **_kw: None,
            ),
        )
        resolved_model = SimpleNamespace(
            recipe=recipe,
            checkpoint=SimpleNamespace(alias="demo"),
            model_id="demo",
        )
        cfg = SimpleNamespace(
            directory=lambda name: tmp_path / name,
        )
        monkeypatch.setattr(serve.Configuration, "load", staticmethod(lambda _p: cfg))
        monkeypatch.setattr(serve, "_check_host_shape", lambda _a: None)
        monkeypatch.setattr(serve, "resolve_model", lambda *_a, **_kw: resolved_model)
        monkeypatch.setattr(serve, "_checkpoint_fabric", lambda _a: None)
        monkeypatch.setattr(serve, "resolve_parameters", lambda *_a, **_kw: recipe.parameters)

        def _fake_prepare(_args, **_kw):
            captured.append(_OPTIONS.get().reserve_kv_codec_sms)
            return 0, SimpleNamespace(entry_path=tmp_path / "entry")

        monkeypatch.setattr(serve, "_prepare", _fake_prepare)
        args = SimpleNamespace(
            config=None,
            model="demo",
            ranks=1,
            tuning_gpus=None,
            tp=None,
            no_weights=False,
            reuse_weights=False,
            export_destination=None,
            lcm_atom_dir=None,
            lcm_shards=None,
            command="export",
            max_concurrency=None,
            gpus=None,
            repo_id=None,
            session_parent_pid=None,
        )
        assert serve.export(args) == 0
        return captured[0]

    assert _run_with_page_tokens(64) is True
    assert _run_with_page_tokens(0) is False


def test_query_and_reserve_codec_sm_budget_live_gpu():
    import os
    import torch

    if not os.environ.get("FLARE_RUN_CUDA_TESTS"):
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to query live CUDA SM partition geometry")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    from b12x._lib.utils.device import get_active_sm_count
    from ignition.preparation.kv_codec import query_codec_sm_partition_budget

    budget = query_codec_sm_partition_budget(0)
    assert budget is not None
    assert budget.feasible
    assert budget.codec_sms >= budget.coscheduled_alignment
    assert budget.target_compute_sms == (
        budget.remaining_compute_sms if budget.structured_split else budget.split_by_count_compute_sms
    )
    assert budget.target_compute_sms < budget.total_sms

    baseline = get_active_sm_count(0)
    with reserve_codec_sm_budget(0) as active:
        assert active == budget
        assert active_codec_sm_budget(0) == budget
        assert get_active_sm_count(0) == min(baseline, budget.target_compute_sms)
    assert get_active_sm_count(0) == baseline
