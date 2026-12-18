# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for export numeric-range classification in live_metadata."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from ignition.preparation import tensor_metadata
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.runtime_core import Allocation
from ignition.preparation.tensor_metadata import NumericStorage, live_metadata


@dataclass
class _QuantizedWeights:
    mxfp4_weight: torch.Tensor
    csf_offsets: torch.Tensor
    host_embed: torch.Tensor
    host_quant: torch.Tensor


def test_live_metadata_marks_declared_rebuild_weights_numeric_without_touching_runtime_uint8(
    monkeypatch,
):
    mxfp4_weight = torch.zeros((1024,), dtype=torch.uint8)
    csf_offsets = torch.zeros((256,), dtype=torch.int32)
    host_embed = torch.zeros((512,), dtype=torch.bfloat16)
    host_quant = torch.zeros((512,), dtype=torch.uint8)
    runtime_ptr_table = torch.zeros((256,), dtype=torch.uint8)
    outside_cpu_weight = torch.zeros((256,), dtype=torch.uint8)

    allocs = [
        Allocation("device-weights-0", mxfp4_weight.data_ptr(), mxfp4_weight.nbytes, alignment=64, preserve_address=True),
        Allocation("device-weights-1", csf_offsets.data_ptr(), csf_offsets.nbytes, alignment=64, preserve_address=True),
        Allocation("device-runtime-ptrs", runtime_ptr_table.data_ptr(), runtime_ptr_table.nbytes, alignment=64, preserve_address=True),
        Allocation("host-embed", host_embed.data_ptr(), host_embed.nbytes, alignment=64, preserve_address=True, memory="mapped_host"),
        Allocation("host-quant", host_quant.data_ptr(), host_quant.nbytes, alignment=64, preserve_address=True, memory="mapped_host"),
    ]

    weights = _QuantizedWeights(
        mxfp4_weight=mxfp4_weight,
        csf_offsets=csf_offsets,
        host_embed=host_embed,
        host_quant=host_quant,
    )
    rebuild_weights = declare_weights(
        {"weights": weights, "outside": outside_cpu_weight},
        components={"weights": "weights", "outside": "weights"},
        layers=(),
    )

    # Simulate the gc.get_objects() CUDA-tensor view: non-float CUDA tensors are
    # classified opaque by the GC heuristic, and mapped-host tensors have device.type == "cpu".
    cuda_ids = {id(mxfp4_weight), id(csf_offsets), id(runtime_ptr_table)}
    original_device = torch.Tensor.device
    tracked = [mxfp4_weight, csf_offsets, runtime_ptr_table, host_embed, host_quant, outside_cpu_weight]

    monkeypatch.setattr(tensor_metadata.gc, "get_objects", lambda: tracked)
    monkeypatch.setattr(
        torch.Tensor,
        "device",
        property(lambda self: SimpleNamespace(type="cuda") if id(self) in cuda_ids else original_device.__get__(self)),
    )
    numeric_ranges, _ = live_metadata(
        allocs,
        NumericStorage(),
        {},
        rebuild_weights=rebuild_weights,
    )
    monkeypatch.undo()

    def covered(tensor):
        start, end = tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes
        return any(lo <= start and end <= hi for lo, hi in numeric_ranges)

    # Declared quantized device weights and mapped-host weights are classified numeric.
    assert covered(mxfp4_weight)
    assert covered(csf_offsets)
    assert covered(host_embed)
    assert covered(host_quant)

    # Runtime uint8 tables outside rebuild_weights remain opaque for pointer scanning.
    assert not covered(runtime_ptr_table)

    # Unmapped CPU tensors outside exported allocations are clipped out.
    assert not covered(outside_cpu_weight)


def test_live_metadata_clips_declared_rebuild_weights_against_zero_ranges(monkeypatch):
    device_weight = torch.zeros((1024,), dtype=torch.uint8)
    host_weight = torch.zeros((1024,), dtype=torch.uint8)
    device_base = device_weight.data_ptr()
    host_base = host_weight.data_ptr()
    allocs = [
        Allocation("device-w", device_base, device_weight.nbytes, alignment=64, preserve_address=True),
        Allocation("host-w", host_base, host_weight.nbytes, alignment=64, preserve_address=True, memory="mapped_host"),
    ]
    rebuild_weights = declare_weights(
        {"device_w": device_weight, "host_w": host_weight},
        components={"device_w": "weights", "host_w": "weights"},
        layers=(),
    )

    original_device = torch.Tensor.device
    monkeypatch.setattr(tensor_metadata.gc, "get_objects", lambda: [])
    monkeypatch.setattr(
        torch.Tensor,
        "device",
        property(
            lambda self: SimpleNamespace(type="cuda")
            if id(self) == id(device_weight)
            else original_device.__get__(self)
        ),
    )
    numeric_ranges, _ = live_metadata(
        allocs,
        NumericStorage(),
        {},
        zero_ranges=[(device_base + 256, 256), (host_base + 512, 256)],
        rebuild_weights=rebuild_weights,
    )
    monkeypatch.undo()

    expected = sorted([
        (device_base, device_base + 256),
        (device_base + 512, device_base + 1024),
        (host_base, host_base + 512),
        (host_base + 768, host_base + 1024),
    ])
    assert numeric_ranges == expected


def test_live_metadata_does_not_clip_cpu_rebuild_weights_against_device_allocations(monkeypatch):
    cpu_weight = torch.zeros((512,), dtype=torch.uint8)
    cuda_host_view = torch.zeros((512,), dtype=torch.uint8)
    allocs = [
        # Simulate a Windows WDDM address-space collision where an unmapped CPU tensor's
        # raw pointer numerically matches a live device allocation.
        Allocation("device-collision", cpu_weight.data_ptr(), cpu_weight.nbytes, alignment=64, preserve_address=True),
        Allocation(
            "mapped-host-device-view",
            cuda_host_view.data_ptr(),
            cuda_host_view.nbytes,
            alignment=64,
            preserve_address=True,
            memory="mapped_host",
        ),
    ]
    rebuild_weights = declare_weights(
        {"cpu_w": cpu_weight, "cuda_host_w": cuda_host_view},
        components={"cpu_w": "weights", "cuda_host_w": "weights"},
        layers=(),
    )

    original_device = torch.Tensor.device
    monkeypatch.setattr(tensor_metadata.gc, "get_objects", lambda: [])
    monkeypatch.setattr(
        torch.Tensor,
        "device",
        property(
            lambda self: SimpleNamespace(type="cuda")
            if id(self) == id(cuda_host_view)
            else original_device.__get__(self)
        ),
    )
    numeric_ranges, _ = live_metadata(
        allocs,
        NumericStorage(),
        {},
        rebuild_weights=rebuild_weights,
    )
    monkeypatch.undo()

    assert numeric_ranges == [(cuda_host_view.data_ptr(), cuda_host_view.data_ptr() + cuda_host_view.nbytes)]
