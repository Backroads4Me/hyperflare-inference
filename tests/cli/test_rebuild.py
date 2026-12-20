# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CLI parsing, manifest parameter inheritance, and validation tests for `ignition rebuild`."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition.cli import parse_args
from ignition.cli.config import Configuration
from ignition.cli.rebuild import rebuild as run_rebuild, resolve_rebuild_model, resolve_rebuild_parameters
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    param,
)

GIB = 1 << 30
MIB = 1 << 20


@dataclass(frozen=True)
class _RebuildFixtureParameters(RecipeParameters):
    quant_mode: str = param(
        "bf16",
        flag="--quant-mode",
        choices=("bf16", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="weight storage precision",
    )


def _fixture_recipe(*, with_rebuild: bool = True):
    checkpoint = Checkpoint(
        alias="fixture-rebuild",
        repository="example/Fixture-Rebuild",
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="FixtureModel",
        stored_bytes=4 * GIB,
        device_bytes=4 * GIB,
        draft_bytes=512 * MIB,
    )
    params = _RebuildFixtureParameters(
        max_concurrency=4,
        max_concurrency_limit=32,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=5),
        prompt_logprobs=PromptLogprobsParameters(),
    )
    return Recipe(
        name="fixture_rebuild",
        served_model_name="Fixture-Rebuild",
        checkpoints=(checkpoint,),
        context=65536,
        page_tokens=64,
        parameters=params,
        ranks=MappingProxyType({1: RankCosts(64 * MIB, 2 * MIB, 1 * GIB)}),
        plain_ranks=MappingProxyType({1: RankCosts(48 * MIB, MIB, 1 * GIB)}),
        prepare=lambda *args, **kwargs: None,
        rebuild=(lambda *args, **kwargs: None) if with_rebuild else None,
        usage=lambda _prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


class _StubImporter:
    def __init__(self, *, preparation, tensor_parallel=1, contract=None):
        self.model_identity = "example/Fixture-Rebuild"
        self.deployment_id = "sm120-tp1"
        self.tensor_parallel = tensor_parallel
        self.architecture = (12, 0)
        self.preparation = preparation
        self.serving_contract = contract or {
            "served_names": ["Fixture-Rebuild"],
            "max_sequence_tokens": 65536,
        }
        self.publisher = {"license_name": "apache-2.0", "license_link": ""}

    def preparation_parameters(self):
        if self.preparation is None:
            return {}
        return {entry["key"]: entry["value"] for entry in self.preparation.get("parameters", ())}


def test_rebuild_bare_help_prints_without_core(capsys):
    recipe = _fixture_recipe()
    with pytest.raises(SystemExit) as exc:
        parse_args(["rebuild", "--help"], recipes=(recipe,))
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "CORE" in out
    assert "--max-concurrency" in out
    assert "--output" in out
    assert "--quant-mode" not in out


def test_resolve_rebuild_model_matches_registered_and_rejects_unknown():
    recipe = _fixture_recipe()
    imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [],
        }
    )
    resolved = resolve_rebuild_model(imp, recipes=(recipe,))
    assert resolved.recipe is recipe
    assert resolved.directory is None
    assert resolved.checkpoint.revision == "0123456789abcdef0123456789abcdef01234567"

    # Local checkpoint provenance preserves directory and clears revision.
    local_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "/tmp/custom-local-ckpt",
            "checkpoint_revision": "",
            "local_checkpoint": True,
            "parameters": [],
        }
    )
    local_resolved = resolve_rebuild_model(local_imp, recipes=(recipe,))
    assert local_resolved.directory is not None
    assert local_resolved.checkpoint.revision == ""

    # Unknown recipe fails clearly.
    unknown_imp = _StubImporter(
        preparation={"version": 1, "recipe": "missing_recipe", "parameters": []}
    )
    with pytest.raises(UsageError, match="missing_recipe"):
        resolve_rebuild_model(unknown_imp, recipes=(recipe,))

    # Missing PreparationManifest fails clearly.
    with pytest.raises(UsageError, match="PreparationManifest"):
        resolve_rebuild_model(_StubImporter(preparation=None), recipes=(recipe,))


def test_resolve_rebuild_parameters_inherits_manifest_and_applies_cli_overrides(tmp_path):
    recipe = _fixture_recipe()
    cfg_path = tmp_path / "config.toml"
    # Even when config.toml sets max_concurrency = 2, rebuild inherits the source core's 16
    # unless --max-concurrency is explicitly passed on the CLI.
    cfg_path.write_text("[defaults]\nmax_concurrency = 2\n[preparation]\ncompile_workers = 4\n")
    configuration = Configuration.load(cfg_path)

    imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 16},
                {"key": "prefill_chunk", "scope": "deployment", "value": 8192},
                {"key": "quant_mode", "scope": "target_weight", "value": "fp8"},
                {"key": "autotune_effort", "scope": "deployment", "value": "off"},
                {"key": "speculation.has_draft", "scope": "draft_weight", "value": True},
                {"key": "speculation.draft_tokens", "scope": "deployment", "value": 2},
            ],
        }
    )
    model = resolve_rebuild_model(imp, recipes=(recipe,))

    # No CLI overrides -> inherits manifest values, takes compile_workers from host config.
    args_default = SimpleNamespace(_explicit_flags={})
    resolved, _ = resolve_rebuild_parameters(model, imp, args_default, configuration)
    assert resolved.max_concurrency == 16
    assert resolved.prefill_chunk == 8192
    assert resolved.quant_mode == "fp8"
    assert resolved.autotune_effort == "off"
    assert resolved.compile_workers == 4
    assert resolved.speculation is not None
    assert resolved.speculation.draft_tokens == 2

    # Explicit CLI overrides win over inherited manifest values while keeping quant_mode="fp8".
    args_override = SimpleNamespace(
        max_concurrency=24,
        no_mtp=True,
        _explicit_flags={"max_concurrency": "--max-concurrency", "no_mtp": "--no-mtp"},
    )
    resolved_override, explicit = resolve_rebuild_parameters(model, imp, args_override, configuration)
    assert resolved_override.max_concurrency == 24
    assert resolved_override.prefill_chunk == 8192
    assert resolved_override.quant_mode == "fp8"
    assert resolved_override.speculation is None
    assert "--max-concurrency" in explicit

    # Enabling speculation on a draft-free source core fails clearly.
    no_draft_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 8},
                {"key": "quant_mode", "scope": "target_weight", "value": "bf16"},
            ],
        }
    )
    args_enable_spec = SimpleNamespace(
        mtp_draft_tokens=2,
        _explicit_flags={"mtp_draft_tokens": "--mtp-draft-tokens"},
    )
    with pytest.raises(UsageError, match="no draft weights"):
        resolve_rebuild_parameters(model, no_draft_imp, args_enable_spec, configuration)


def test_rebuild_rejects_packed_without_output_and_existing_destination(tmp_path):
    existing = tmp_path / "already-here"
    existing.mkdir()
    with pytest.raises(UsageError, match="--form packed requires --output"):
        run_rebuild(SimpleNamespace(form="packed", output=None, verbose=False))
    with pytest.raises(UsageError, match="destination already exists"):
        run_rebuild(SimpleNamespace(form="directory", output=existing, verbose=False))
