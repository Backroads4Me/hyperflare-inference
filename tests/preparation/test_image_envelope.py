# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate prepared image envelopes against bounded prefill chunks."""

from types import SimpleNamespace

import pytest

from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import max_image_envelope, validate_image_envelope
from ignition.preparation.model import PreparedModel

_MAX_SIDE_PAYLOAD = {
    "patch_size": 14,
    "spatial_merge_size": 2,
    "max_image_size": 1540,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "image_token": "[IMG]",
    "image_break_token": "[IMG_BREAK]",
    "image_end_token": "[IMG_END]",
}
_MAX_SIDE_VISION = {
    "features_per_request": 16384,
    "max_images": 4,
    "patches_per_feature": 4,
    "patch_capacities": [64, 256, 1024, 4096, 16384],
}
_AREA_BUDGET_PAYLOAD = {
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "max_soft_tokens": 2048,
}
_AREA_BUDGET_VISION = {"features_per_request": 16384, "max_images": 4, "patches_per_feature": 9, "patch_capacities": [16384]}


def _config(*, prefill_chunk_size, image, layout, vision, include_span=True):
    frontend = {"image": image} if image is not None else {"tokenizer": {"eos_token": "</s>"}}
    image_tokens = {"feature_token": 10}
    if include_span:
        image_tokens["span"] = {
            "start_token": 10,
            "end_token": 13,
            "max_tokens": 3080,
            "interior_tokens": [12],
            "unscoped_tokens": [],
        }
    return {
        "prefill_chunk_size": prefill_chunk_size,
        "frontend": frontend,
        "model_contract": {
            "frontend": {"image_layout": layout, "image_tokens": image_tokens},
            "vision": vision,
        },
        "memory_report": {},
        "session": SimpleNamespace(close=lambda: None),
    }


def _prepared_model(server_config):
    import torch

    from ignition.preparation.execution import GraphSignature

    class _FakeGraph:
        def raw_cuda_graph_exec(self):
            return 1

        def reset(self):
            pass

    return PreparedModel(
        device=0,
        graphs={"decode": _FakeGraph()},
        signatures={"decode": GraphSignature(kind="decode", batch_capacity=1, token_capacity=1)},
        buffers={
            "frame_index": torch.zeros((1,), dtype=torch.int32),
            "submission_sequence": torch.zeros((1,), dtype=torch.int64),
            "completion_records": torch.zeros((2, 1, 24), dtype=torch.int64),
        },
        max_active=1,
        server_config=server_config,
        memory_report=server_config["memory_report"],
        session=server_config["session"],
    )


def test_max_side_row_broken_envelope_matches_mistral5_case():
    config = _config(
        prefill_chunk_size=1024,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    assert max_image_envelope(config["frontend"], config["model_contract"]) == 3080


def test_validate_image_envelope_rejects_chunk_below_envelope():
    config = _config(
        prefill_chunk_size=1024,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    with pytest.raises(ValueError) as error:
        validate_image_envelope(config)
    message = str(error.value)
    assert "max_image_envelope (3080 tokens)" in message
    assert "prefill_chunk_size (1024)" in message
    assert "raise --prefill-chunk-size to at least 3136 or" in message
    assert "export with --language-model-only" in message


@pytest.mark.parametrize("prefill_chunk_size", [3080, 4096, 0])
def test_validate_image_envelope_accepts_boundary_or_unbounded_chunk(prefill_chunk_size):
    config = _config(
        prefill_chunk_size=prefill_chunk_size,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    validate_image_envelope(config)


@pytest.mark.parametrize(
    ("max_soft_tokens", "suggested_chunk"),
    [(30, 64), (2048, 2112), (2110, 2112), (2111, 2176)],
)
def test_validate_image_envelope_suggests_legal_prefill_chunk(max_soft_tokens, suggested_chunk):
    config = _config(
        prefill_chunk_size=max_soft_tokens + 1,
        image={"area_budget": {**_AREA_BUDGET_PAYLOAD, "max_soft_tokens": max_soft_tokens}},
        layout=p.BRACKETED_IMAGE_LAYOUT,
        vision=dict(_AREA_BUDGET_VISION),
    )
    with pytest.raises(ValueError) as error:
        validate_image_envelope(config)
    message = str(error.value)
    assert f"max_image_envelope ({max_soft_tokens + 2} tokens)" in message
    assert f"raise --prefill-chunk-size to at least {suggested_chunk} or" in message
    config["prefill_chunk_size"] = suggested_chunk
    validate_image_envelope(config)


def test_validate_image_envelope_defaults_omitted_chunk_to_4096():
    config = _config(
        prefill_chunk_size=None,
        image={"area_budget": {**_AREA_BUDGET_PAYLOAD, "max_soft_tokens": 4094}},
        layout=p.BRACKETED_IMAGE_LAYOUT,
        vision=dict(_AREA_BUDGET_VISION),
    )
    del config["prefill_chunk_size"]
    validate_image_envelope(config)
    config["frontend"]["image"]["area_budget"]["max_soft_tokens"] = 4095
    with pytest.raises(ValueError, match="max_image_envelope \\(4097 tokens\\) exceeds prefill_chunk_size \\(4096\\)"):
        validate_image_envelope(config)


def test_validate_image_envelope_skips_disabled_vision_and_unchecked_layouts():
    disabled = _config(
        prefill_chunk_size=1024,
        image=None,
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision={"max_images": 0, "features_per_request": 0, "patches_per_feature": 4, "patch_capacities": []},
    )
    assert max_image_envelope(disabled["frontend"], disabled["model_contract"]) is None
    validate_image_envelope(disabled)

    zero_images = _config(
        prefill_chunk_size=1024,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision={**_MAX_SIDE_VISION, "max_images": 0},
    )
    assert max_image_envelope(zero_images["frontend"], zero_images["model_contract"]) is None
    validate_image_envelope(zero_images)

    qwen = _config(
        prefill_chunk_size=1024,
        image={"qwen": {"min_pixels": 1, "max_pixels": 2, "position_side": 1, "image_token_id": 1, "video_token_id": 2}},
        layout=p.QWEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    validate_image_envelope(qwen)

    area_budget_row_broken = _config(
        prefill_chunk_size=1024,
        image={"area_budget": dict(_AREA_BUDGET_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_AREA_BUDGET_VISION),
    )
    validate_image_envelope(area_budget_row_broken)

    max_side_qwen = _config(
        prefill_chunk_size=1024,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.QWEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    validate_image_envelope(max_side_qwen)

    no_span = _config(
        prefill_chunk_size=1024,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
        include_span=False,
    )
    validate_image_envelope(no_span)


def test_area_budget_bracketed_envelope_counts_both_delimiters():
    config = _config(
        prefill_chunk_size=2049,
        image={"area_budget": dict(_AREA_BUDGET_PAYLOAD)},
        layout=p.BRACKETED_IMAGE_LAYOUT,
        vision=dict(_AREA_BUDGET_VISION),
    )
    assert max_image_envelope(config["frontend"], config["model_contract"]) == 2050
    with pytest.raises(ValueError, match="max_image_envelope \\(2050 tokens\\) exceeds prefill_chunk_size \\(2049\\)"):
        validate_image_envelope(config)
    config["prefill_chunk_size"] = 2050
    validate_image_envelope(config)


def test_max_side_bracketed_layout_uses_bracketed_envelope():
    config = _config(
        prefill_chunk_size=3027,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.BRACKETED_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    assert max_image_envelope(config["frontend"], config["model_contract"]) == 3027
    validate_image_envelope(config)
    config["prefill_chunk_size"] = 3026
    with pytest.raises(ValueError, match="max_image_envelope \\(3027 tokens\\) exceeds prefill_chunk_size \\(3026\\)"):
        validate_image_envelope(config)


def test_max_side_envelope_is_bounded_by_vision_patch_capacity():
    config = _config(
        prefill_chunk_size=310,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision={
            "features_per_request": 16384,
            "max_images": 4,
            "patches_per_feature": 4,
            "patch_capacities": [1024],
        },
    )
    assert max_image_envelope(config["frontend"], config["model_contract"]) == 311
    with pytest.raises(ValueError, match="max_image_envelope \\(311 tokens\\) exceeds prefill_chunk_size \\(310\\)"):
        validate_image_envelope(config)
    config["prefill_chunk_size"] = 311
    validate_image_envelope(config)

    config["prefill_chunk_size"] = 31
    config["model_contract"]["vision"] = {
        "features_per_request": 16,
        "max_images": 1,
        "patches_per_feature": 4,
        "patch_capacities": [16384],
    }
    assert max_image_envelope(config["frontend"], config["model_contract"]) == 32
    with pytest.raises(ValueError, match="max_image_envelope \\(32 tokens\\) exceeds prefill_chunk_size \\(31\\)"):
        validate_image_envelope(config)
    config["prefill_chunk_size"] = 32
    validate_image_envelope(config)


def test_prepared_model_rejects_image_envelope_before_export():
    good = _config(
        prefill_chunk_size=3080,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    model = _prepared_model(good)
    assert model.server_config["prefill_chunk_size"] == 3080

    bad = _config(
        prefill_chunk_size=1024,
        image={"max_side_patch_merge": dict(_MAX_SIDE_PAYLOAD)},
        layout=p.ROW_BROKEN_IMAGE_LAYOUT,
        vision=dict(_MAX_SIDE_VISION),
    )
    with pytest.raises(ValueError, match="max_image_envelope \\(3080 tokens\\) exceeds prefill_chunk_size \\(1024\\)"):
        _prepared_model(bad)
