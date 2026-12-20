# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedWeightCatalog importer validation, manifest hydration, and round-trip GPU rebuild parity."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint, RankCosts, Recipe, RankUsage, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.prepared_weights import (
    PackingSpec,
    PreparedWeightImporter,
    PreparedWeightViewSpec,
    RankWeightCatalog,
    WeightExpectation,
)


def _sample_catalog() -> RankWeightCatalog:
    return RankWeightCatalog.from_dict(
        {
            "rank": 0,
            "version": 1,
            "views": [
                {
                    "name": "weights.embedding",
                    "group": "misc",
                    "dtype": "bfloat16",
                    "element_bytes": 2,
                    "shape": [16, 8],
                    "stride": [8, 1],
                    "layout_type": "nonexistent.module.ShouldNeverImport",
                    "allocation": 0,
                    "allocation_name": "arena-0",
                    "memory": "device",
                    "offset": 0,
                    "nbytes": 256,
                    "storage_class": "weights",
                    "packing": {
                        "format": "plain",
                        "block_size": 0,
                        "group_size": 0,
                        "scale_atom_rows": 0,
                        "tile_order": 0,
                        "row_rotation": 0,
                        "locality_tile": 0,
                    },
                    "sources": [
                        {
                            "tensor": "model.embed_tokens.weight",
                            "ranges": [[0, 16], [0, 8]],
                            "concatenation_axis": 0,
                            "piece_encoding": "",
                            "pieces": [],
                        }
                    ],
                    "padding": [],
                    "statistics_domain": "tensor",
                },
                {
                    "name": "weights.head",
                    "group": "misc",
                    "dtype": "bfloat16",
                    "element_bytes": 2,
                    "shape": [16, 8],
                    "stride": [8, 1],
                    "layout_type": "nonexistent.module.ShouldNeverImport",
                    "allocation": 0,
                    "allocation_name": "arena-0",
                    "memory": "device",
                    "offset": 0,
                    "nbytes": 256,
                    "storage_class": "weights",
                    "packing": None,
                    "sources": [],
                    "padding": [],
                    "statistics_domain": "",
                },
                {
                    "name": "weights.strided",
                    "group": "layer-000",
                    "dtype": "float32",
                    "element_bytes": 4,
                    "shape": [4, 2],
                    "stride": [1, 4],
                    "layout_type": "",
                    "allocation": 0,
                    "allocation_name": "arena-0",
                    "memory": "device",
                    "offset": 256,
                    "nbytes": 32,
                    "storage_class": "tuned_weights",
                    "packing": None,
                    "sources": [],
                    "padding": [],
                    "statistics_domain": "",
                },
            ],
            "unavailable": ["weights.scratch_dropped"],
            "external_extents": [],
        }
    )


def test_rank_weight_catalog_validates_layout_dtype_metadata_and_availability():
    catalog = _sample_catalog()

    # Exact expectation passes without importing `layout_type`.
    matched = catalog.validate(
        [
            WeightExpectation(
                name="weights.embedding",
                dtype=torch.bfloat16,
                shape=(16, 8),
                stride=(8, 1),
                contiguous=True,
                layout_type="nonexistent.module.ShouldNeverImport",
                group="misc",
                memory="device",
                packing_format="plain",
                packing=PackingSpec(format="plain"),
                statistics_domain="tensor",
                allow_tuned=False,
                require_sources=True,
            ),
            WeightExpectation(
                name="weights.strided",
                dtype="float32",
                shape=(4, 2),
                stride=(1, 4),
                contiguous=False,
                allow_tuned=True,
            ),
            WeightExpectation(name="weights.optional_absent", required=False),
        ],
        allow_extra=True,
    )
    assert set(matched) == {"weights.embedding", "weights.strided"}
    assert catalog.alias_groups() == {(0, 0, 256): ("weights.embedding", "weights.head")}

    # Unavailable view gets a distinct diagnostic from an absent view.
    with pytest.raises(ValueError, match="marked unavailable"):
        catalog.require("weights.scratch_dropped")
    with pytest.raises(ValueError, match="missing from PreparedWeightCatalog"):
        catalog.require("weights.never_existed")

    # forbid_unavailable rejects non-empty unavailable list.
    with pytest.raises(ValueError, match="unavailable"):
        catalog.validate([], forbid_unavailable=True)

    # allow_extra=False rejects unexpected views.
    with pytest.raises(ValueError, match="unexpected weight view"):
        catalog.validate([WeightExpectation(name="weights.embedding")], allow_extra=False)

    # Dtype, shape, stride, contiguity, layout_type, packing, provenance, and tuned rejections.
    with pytest.raises(ValueError, match="dtype"):
        catalog.require("weights.embedding", dtype="float16")
    with pytest.raises(ValueError, match="shape"):
        catalog.require("weights.embedding", shape=(8, 16))
    with pytest.raises(ValueError, match="stride"):
        catalog.require("weights.strided", stride=(2, 1))
    with pytest.raises(ValueError, match="not contiguous"):
        catalog.require("weights.strided", contiguous=True)
    with pytest.raises(ValueError, match="layout_type"):
        catalog.require("weights.embedding", layout_type="other.Type")
    with pytest.raises(ValueError, match="packing format"):
        catalog.require("weights.embedding", packing_format="mxfp8")
    with pytest.raises(ValueError, match="tuned weight storage"):
        catalog.require("weights.strided", allow_tuned=False)
    with pytest.raises(ValueError, match="provenance sources"):
        catalog.require("weights.strided", require_sources=True)

    # Bad element_bytes vs dtype width fails catalog construction.
    with pytest.raises(ValueError, match="disagrees with dtype"):
        PreparedWeightViewSpec.from_dict(
            {
                "name": "bad",
                "dtype": "bfloat16",
                "element_bytes": 4,
                "shape": [4],
                "stride": [1],
                "allocation": 0,
                "offset": 0,
                "nbytes": 16,
            }
        )


@dataclass(frozen=True)
class _QuantParameters(RecipeParameters):
    online_mxfp8: bool = param(
        False,
        flag="--online-mxfp8",
        scope=ParameterScope.TARGET_WEIGHT,
        help="convert weights to MXFP8 during preparation",
    )
    scale_mode: str = param(
        "none",
        flag="--scale-mode",
        choices=("none", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="expert scale encoding",
    )


def test_recipe_parameters_from_manifest_hydrates_scopes_and_speculation():
    defaults = _QuantParameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=256,
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=5, method="mtp", supported_methods=("mtp",)),
    )

    with_draft = defaults.from_manifest(
        {
            "max_concurrency": 16,
            "prefill_chunk": 512,
            "online_mxfp8": True,
            "scale_mode": "fp8",
            "autotune_effort": "off",
            "compiled_forwards": False,
            "speculation.has_draft": True,
            "speculation.draft_tokens": 2,
            "speculation.adaptive": False,
            "speculation.mtp_only": False,
            "speculation.method": "mtp",
        }
    )
    assert with_draft.max_concurrency == 16
    assert with_draft.prefill_chunk == 512
    assert with_draft.online_mxfp8 is True
    assert with_draft.scale_mode == "fp8"
    assert with_draft.autotune_effort == "off"
    assert with_draft.compiled_forwards is False
    assert with_draft.speculation is not None
    assert with_draft.speculation.draft_tokens == 2
    assert with_draft.speculation.adaptive is False
    assert with_draft.speculation.mtp_only is False

    # Omitting speculation.has_draft clears speculation to None.
    no_draft = defaults.from_manifest({"max_concurrency": 8, "online_mxfp8": True})
    assert no_draft.max_concurrency == 8
    assert no_draft.online_mxfp8 is True
    assert no_draft.speculation is None

    # Type mismatches fail loudly.
    with pytest.raises(UsageError, match="must be a boolean"):
        defaults.from_manifest({"online_mxfp8": "yes"})


# ---------------------------------------------------------------------------
# End-to-end GPU signed core export -> delete checkpoint -> ignition rebuild
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ToyRebuildParameters(RecipeParameters):
    quant_mode: str = param(
        "bf16",
        flag="--quant-mode",
        choices=("bf16", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="weight storage precision",
    )


def _toy_server_config(asset_dir: Path, *, max_active: int, prefill_chunk: int, assets_override=None):
    from ignition.preparation import contract as c, runtime_core_pb2 as p

    if assets_override is None:
        asset_dir.mkdir(parents=True, exist_ok=True)
        tok = asset_dir / "tokenizer.json"
        tpl = asset_dir / "chat_template.jinja"
        tok_bytes = json.dumps(
            {
                "version": "1.0",
                "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "<eos>": 1}, "unk_token": "<unk>"},
            }
        ).encode()
        tpl_bytes = b"{{ messages[0]['content'] }}"
        tok.write_bytes(tok_bytes)
        tpl.write_bytes(tpl_bytes)
        assets = {
            "tokenizer": {"path": str(tok), "sha256": hashlib.sha256(tok_bytes).hexdigest()},
            "chat_template": {"path": str(tpl), "sha256": hashlib.sha256(tpl_bytes).hexdigest()},
        }
    else:
        assets = assets_override
    view = c.state_view("state_pool", 32)
    cache = [
        dict(kind=p.CONTINUATION_STATE, storage=view, tokens_per_record=1, window_tokens=0),
        dict(
            kind=p.PAGED_KEY_VALUE,
            storage=c.state_view("pages", 16),
            tokens_per_record=64,
            window_tokens=0,
        ),
    ]
    model_contract = c.model_contract(
        vocabulary=2,
        input_vocabulary=2,
        page_tokens=64,
        page_tables=[],
        regions=cache,
        graphs=[
            dict(
                graph="decode",
                kind=p.GraphOperation.Value("DECODE"),
                inputs=[],
                state=[dict(view=view, access=p.READ_WRITE)],
                state_rows_per_request=1,
                embedding_tables=[],
                tuned_bindings=[],
            )
        ],
        vision=dict(
            feature_slots=0,
            features_per_request=0,
            max_images=0,
            patches_per_feature=0,
            patch_capacities=[],
        ),
        frontend=c.frontend(
            tools=p.QWEN_CODER,
            assistant_marker="assistant",
            message_end_markers=[],
            prefix_boundary=c.prefix_boundary([]),
        ),
    )
    return {
        "model_id": "toy-org/toy-rebuild",
        "identity": "42" * 32,
        "served_names": ["toy-rebuild"],
        "max_sequence_tokens": 1024,
        "prefill_chunk_size": prefill_chunk,
        "pages": 16,
        "state_rows": 16,
        "snapshots": 8,
        "page_tokens": 64,
        "max_active": max_active,
        "reserve_bytes": 0,
        "frontend": {"tokenizer": {"eos_token": "<eos>"}, "eos_token_ids": [1]},
        "sampling_defaults": {
            "seed": 0,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        },
        "assets": assets,
        "model_contract": model_contract,
    }


def _build_toy_prepared_model(
    *,
    w_main: torch.Tensor,
    w_alias: torch.Tensor,
    w_strided: torch.Tensor,
    w_zero: torch.Tensor,
    plan,
    core_storage,
    asset_dir: Path,
    assets_override=None,
):
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.model import PreparedModel
    from ignition.preparation.rebuild_manifest import declare_weights

    device = 0
    max_active = plan.parameters.max_concurrency
    prefill_chunk = plan.parameters.prefill_chunk

    x = torch.arange(16, dtype=torch.float32, device="cuda:0").view(4, 4)
    out = torch.zeros(4, 4, dtype=torch.float32, device="cuda:0")
    frame = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    sequence = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    records = torch.zeros((2, max_active, 24), dtype=torch.int64, device="cuda:0")
    state_pool = torch.zeros((16, 32), dtype=torch.uint8, device="cuda:0")
    pages = torch.zeros((16, 16), dtype=torch.uint8, device="cuda:0")

    def forward():
        out.copy_(x @ w_main + w_alias + w_strided + w_zero)

    stream = torch.cuda.Stream(device=device)
    graphs, _ = capture_forwards(
        {"decode": forward},
        {"decode": GraphSignature("decode", max_active, max_active, ("source",))},
        session=SimpleNamespace(capture=nullcontext),
        device=device,
        stream=stream,
        pool=core_storage.graph_pool.id,
        warmup_storage=core_storage,
        retain_graphs=True,
        compile_decoder=False,
    )
    torch.cuda.synchronize(device)
    out.zero_()
    torch.cuda.synchronize(device)

    meta_dropped = torch.empty((4, 4), dtype=torch.float32, device="meta")
    weights = {
        "main": w_main,
        "alias": w_alias,
        "strided": w_strided,
        "zero": w_zero,
        "dropped": meta_dropped,
    }
    server_config = _toy_server_config(
        asset_dir,
        max_active=max_active,
        prefill_chunk=prefill_chunk,
        assets_override=assets_override,
    )
    return PreparedModel(
        device=device,
        graphs=graphs,
        buffers={
            "source": x,
            "output": out,
            "frame_index": frame,
            "submission_sequence": sequence,
            "completion_records": records,
            "state_pool": state_pool,
            "pages": pages,
        },
        max_active=max_active,
        signatures={"decode": GraphSignature("decode", max_active, max_active, ("source",))},
        server_config=server_config,
        memory_report={"rank": 0},
        session=SimpleNamespace(close=lambda: None),
        rebuild_weights=declare_weights(
            weights,
            components=("main", "alias", "strided", "zero", "dropped"),
            aliases=(("alias", "main"),),
        ),
    )


def _make_toy_recipe(tmp_path: Path, ckpt_dir: Path):
    from safetensors.torch import load_file
    from ignition.preparation import provenance
    from ignition.preparation.prepared_weights import PreparedWeightImporter

    asset_staging = tmp_path / "rebuild-assets"

    def toy_prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress=None,
                    retain_graphs=True, core_storage=None, ranks=None):
        loaded = load_file(Path(snapshot) / "model.safetensors")
        w_main = loaded["main"].to("cuda:0")
        w_alias = w_main
        backing = loaded["backing"].to("cuda:0")
        w_strided = backing[:, :4]  # Non-contiguous strided view: shape=(4,4), stride=(8,1)
        w_zero = loaded["zero"].to("cuda:0")
        provenance.record(w_main, tensor_name="main", ranges=((0, 4), (0, 4)), packing="plain")
        return _build_toy_prepared_model(
            w_main=w_main,
            w_alias=w_alias,
            w_strided=w_strided,
            w_zero=w_zero,
            plan=plan,
            core_storage=core_storage,
            asset_dir=tmp_path / "initial-assets",
        )

    def toy_rebuild(importer: PreparedWeightImporter, plan, *, compile_forwards, kernel_cache,
                    progress=None, retain_graphs=True, core_storage=None):
        expectations = [
            WeightExpectation(
                name="main",
                dtype=torch.float32,
                shape=(4, 4),
                contiguous=True,
                packing_format="plain",
                require_sources=True,
            ),
            WeightExpectation(name="alias", dtype=torch.float32, shape=(4, 4), contiguous=True),
            WeightExpectation(name="strided", dtype=torch.float32, shape=(4, 4), stride=(8, 1), contiguous=False),
            WeightExpectation(name="zero", dtype=torch.float32, shape=(4, 4), contiguous=True),
        ]
        catalog = importer.validate_catalog(expectations, rank=0, allow_extra=False)
        assert catalog.is_unavailable("dropped")
        assert ("alias", "main") in {tuple(sorted(g)) for g in catalog.alias_groups().values()}

        tensors = importer.load_views(rank=0, device="cuda:0", preserve_aliases=True)

        assert tensors["alias"].data_ptr() == tensors["main"].data_ptr()
        assert tensors["strided"].stride() == (8, 1)
        assert provenance.lookup(tensors["main"]) is not None
        assets = importer.materialize_assets(asset_staging / f"mc-{plan.parameters.max_concurrency}")
        return _build_toy_prepared_model(
            w_main=tensors["main"],
            w_alias=tensors["alias"],
            w_strided=tensors["strided"],
            w_zero=tensors["zero"],
            plan=plan,
            core_storage=core_storage,
            asset_dir=asset_staging,
            assets_override=assets,
        )

    checkpoint = Checkpoint(
        alias="toy-rebuild",
        repository=str(ckpt_dir),
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="ToyRebuildModel",
        stored_bytes=4096,
        device_bytes=4096,
    )
    return Recipe(
        name="toy_rebuild",
        served_model_name="toy-rebuild",
        checkpoints=(checkpoint,),
        context=1024,
        page_tokens=64,
        parameters=_ToyRebuildParameters(max_concurrency=4, max_concurrency_limit=32, prefill_chunk=256),
        ranks=MappingProxyType({1: RankCosts(1024, 1024, 1 << 20)}),
        prepare=toy_prepare,
        rebuild=toy_rebuild,
        usage=lambda _prepared: (RankUsage(pages=16, free_bytes=1 << 30),),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def _run_toy_cli_step(tmp_path: Path, ckpt_dir: Path, argv: list[str]) -> int:
    from ignition.cli import main as ignition_main

    recipe = _make_toy_recipe(tmp_path, ckpt_dir)
    return ignition_main(argv, recipes=(recipe,))


def _invoke_toy_cli(tmp_path: Path, ckpt_dir: Path, argv: list[str]) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from pathlib import Path; "
            "from tests.preparation.test_prepared_weights import _run_toy_cli_step; "
            "sys.exit(_run_toy_cli_step(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])))",
            str(tmp_path),
            str(ckpt_dir),
            json.dumps(argv),
        ],
        check=False,
        timeout=180,
        cwd=repo_root,
    )
    return proc.returncode


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires explicit CUDA test opt-in")
def test_gpu_roundtrip_core_rebuild_parity(tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"
    from safetensors.torch import save_file

    # 1. Create a real local safetensors checkpoint directory.
    ckpt_dir = tmp_path / "toy-checkpoint"
    ckpt_dir.mkdir()
    torch.manual_seed(7)
    raw_main = torch.randn(4, 4, dtype=torch.float32)
    raw_backing = torch.arange(32, dtype=torch.float32).view(4, 8)
    raw_zero = torch.zeros(4, 4, dtype=torch.float32)
    save_file({"main": raw_main, "backing": raw_backing, "zero": raw_zero}, ckpt_dir / "model.safetensors")
    (ckpt_dir / "config.json").write_text(json.dumps({"architectures": ["ToyRebuildModel"]}))
    (ckpt_dir / "README.md").write_text("---\nlicense: apache-2.0\n---\n")

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.toml"
    core_cache = tmp_path / "core_cache"
    hub_cache = tmp_path / "hub_cache"
    kernel_cache = tmp_path / "kernel_cache"
    staging_dir = tmp_path / "staging"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{core_cache}"\nhub_cache = "{hub_cache}"\n'
        f'kernel_cache = "{kernel_cache}"\nexport_staging = "{staging_dir}"\n'
        "[memory]\nreserve = \"0\"\n"
    )

    # 2. Export initial signed core from the checkpoint in a dedicated process.
    source_core = tmp_path / "source-core"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "export",
            str(ckpt_dir),
            "--config",
            str(cfg_path),
            "--gpus",
            "0",
            "--max-concurrency",
            "4",
            "--prefill-chunk-size",
            "256",
            "--quant-mode",
            "bf16",
            "--autotune-effort",
            "off",
            "--no-compile",
            "--_export-destination",
            str(source_core),
        ],
    )
    assert rc == 0
    assert (source_core / "model.safetensors").is_file()

    # 3. Delete the original checkpoint completely — rebuild must need zero checkpoint files.
    shutil.rmtree(ckpt_dir)
    assert not ckpt_dir.exists()

    # 4. Rebuild for a new serving profile (--max-concurrency 8 --prefill-chunk-size 512).
    rebuilt_core = tmp_path / "rebuilt-core"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "rebuild",
            str(source_core),
            "--config",
            str(cfg_path),
            "--output",
            str(rebuilt_core),
            "--max-concurrency",
            "8",
            "--prefill-chunk-size",
            "512",
        ],
    )
    assert rc == 0
    assert (rebuilt_core / "model.safetensors").is_file()

    # 5. Incompatible TARGET_WEIGHT flag (--quant-mode fp8) must fail cleanly.
    bad_core = tmp_path / "bad-core"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "rebuild",
            str(source_core),
            "--config",
            str(cfg_path),
            "--output",
            str(bad_core),
            "--quant-mode",
            "fp8",
        ],
    )
    assert rc != 0
    assert not bad_core.exists()

    # 6. Verify rebuilt core parity and round-trip rebuildability via PreparedWeightImporter.
    dev_profile = json.loads((cfg_dir / "development-publisher.json").read_text())
    with PreparedWeightImporter.open(rebuilt_core, profiles=dev_profile) as imp:
        assert imp.serving_contract["max_active"] == 8
        assert imp.serving_contract["prefill_chunk_size"] == 512
        params = imp.preparation_parameters()
        assert params["max_concurrency"] == 8
        assert params["prefill_chunk"] == 512
        assert params["quant_mode"] == "bf16"
        assert imp.publisher["license_name"] == "apache-2.0"

        loaded = imp.load_views(rank=0, device="cpu", preserve_aliases=True)
        assert torch.equal(loaded["main"], raw_main)
        assert torch.equal(loaded["alias"], raw_main)
        assert loaded["alias"].data_ptr() == loaded["main"].data_ptr()
        assert loaded["strided"].stride() == (8, 1)
        assert torch.equal(loaded["strided"], raw_backing[:, :4])
        assert torch.equal(loaded["zero"], raw_zero)
        assert imp.rank_catalog(0).is_unavailable("dropped")
        assert json.loads(imp.read_asset("tokenizer"))["version"] == "1.0"

    # 7. Second-generation rebuild (rebuilt_core -> rebuilt_core_v2) confirms round-trip closure.
    rebuilt_v2 = tmp_path / "rebuilt-core-v2"
    rc = _invoke_toy_cli(
        tmp_path,
        ckpt_dir,
        [
            "rebuild",
            str(rebuilt_core),
            "--config",
            str(cfg_path),
            "--output",
            str(rebuilt_v2),
            "--max-concurrency",
            "16",
        ],
    )
    assert rc == 0
    with PreparedWeightImporter.open(rebuilt_v2, profiles=dev_profile) as imp2:
        assert imp2.serving_contract["max_active"] == 16
        assert imp2.serving_contract["prefill_chunk_size"] == 512
        assert torch.equal(imp2.load_tensor("main", rank=0, device="cpu"), raw_main)
        assert torch.equal(imp2.load_tensor("strided", rank=0, device="cpu"), raw_backing[:, :4])

    # 8. Verify native `flare inspect --json --all` authenticates the rebuilt core when built.
    flare_bin = Path(__file__).resolve().parents[2] / "flare-cli" / "target" / "release" / "flare"
    if flare_bin.is_file():
        inspected = subprocess.check_output(
            [
                str(flare_bin),
                "inspect",
                str(rebuilt_v2),
                "--json",
                "--all",
                "--publisher-keys",
                str(cfg_dir / "development-publisher.json"),
            ],
            text=True,
            timeout=60,
        )
        payload = json.loads(inspected)
        assert payload["core"]["signatures_verified"] is True
        assert payload["preparation"]["recipe"] == "toy_rebuild"
        param_map = {p["key"]: p["value"] for p in payload["preparation"]["parameters"]}
        assert param_map["max_concurrency"] == 16
        assert param_map["prefill_chunk"] == 512
        views = {v["name"]: v for v in payload["ranks"][0]["rebuild_weights"]["views"]}
        assert set(views) == {"main", "alias", "strided", "zero"}
        assert payload["ranks"][0]["rebuild_weights"]["unavailable"] == ["dropped"]
