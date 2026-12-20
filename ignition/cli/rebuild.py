# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild a signed runtime core for a new serving profile from its `PreparedWeightCatalog`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import traceback

from ignition import planning
from ignition.declaration import Checkpoint, Recipe
from ignition.errors import CapacityError, FlareError, PreparationError, UsageError
from ignition.parameters import ParameterContext, RecipeParameters, explicit_flags_from_args
from ignition.preparation.prepared_weights import PreparedWeightImporter
from ignition.registry import ResolvedModel, current_recipes

from . import environment
from .config import Configuration
from .preparation import Host, derive
from .publishing import _public_profiles, validate_repository
from .serve import _exhausted, _keep_reserve, _publisher, _server_options


class _RebuildHostConfiguration:
    """Expose only host-local preparation limits so source-core parameters stay inherited."""

    def __init__(self, configuration: Configuration):
        self._configuration = configuration
        self.reserve_bytes = configuration.reserve_bytes

    def max_concurrency(self, _alias: str, default: int):
        from types import SimpleNamespace

        return SimpleNamespace(value=default, source="default")

    def get(self, key: str, override=None):
        from types import SimpleNamespace

        if key == "preparation.compile_workers":
            return self._configuration.get(key, override)
        return SimpleNamespace(value=None, source="default")


def resolve_rebuild_model(
    importer: PreparedWeightImporter,
    *,
    recipes=None,
) -> ResolvedModel:
    """Resolve the active `Recipe` and `Checkpoint` from a verified core's `PreparationManifest`."""
    active = tuple(current_recipes() if recipes is None else recipes)
    preparation = importer.preparation
    if preparation is None:
        raise UsageError(
            "source core carries no PreparationManifest; cannot identify the recipe for rebuild"
        )
    recipe_name = str(preparation.get("recipe", "")).strip()
    if not recipe_name:
        raise UsageError("source core PreparationManifest declares no recipe name")

    recipe: Recipe | None = next((item for item in active if item.name == recipe_name), None)
    if recipe is None:
        available = ", ".join(item.name for item in active)
        detail = f"registered recipes: {available}" if available else "no model recipes are registered in this CLI"
        raise UsageError(f"source core requires recipe {recipe_name!r}, which is not registered ({detail})")

    repo = str(preparation.get("checkpoint_repository", "") or importer.model_identity)
    revision = str(preparation.get("checkpoint_revision", ""))
    local_checkpoint = bool(preparation.get("local_checkpoint", False))

    matched: Checkpoint | None = None
    if not local_checkpoint:
        for candidate in recipe.checkpoints:
            same_repo = (
                candidate.repository == repo
                if Path(candidate.repository).is_absolute()
                else candidate.repository.casefold() == repo.casefold()
            )
            if same_repo and (not revision or candidate.revision == revision):
                matched = candidate
                break

    if matched is None:
        contract = importer.serving_contract or {}
        served_names = contract.get("served_names") or ()
        served_name = str(served_names[0]) if served_names else recipe.served_model_name
        raw_context = contract.get("max_sequence_tokens")
        context: int | None = None
        if (
            type(raw_context) is int
            and 64 <= raw_context < 2**31
            and raw_context % 64 == 0
            and (recipe.page_tokens == 0 or raw_context % recipe.page_tokens == 0)
        ):
            context = raw_context
        decode_weight_bytes = int(contract.get("decode_weight_bytes") or 0)
        if recipe.checkpoints:
            base = recipe.checkpoints[0]
            matched = replace(
                base,
                repository=repo,
                revision="" if local_checkpoint else revision,
                served_model_name=served_name,
                context=context if context is not None else base.context,
                decode_weight_bytes=decode_weight_bytes or base.decode_weight_bytes,
            )
        else:
            matched = Checkpoint(
                alias=recipe.name,
                repository=repo,
                revision="" if local_checkpoint else revision,
                architecture="",
                stored_bytes=0,
                device_bytes=0,
                decode_weight_bytes=decode_weight_bytes,
                served_model_name=served_name,
                context=context,
            )

    directory = Path(repo) if local_checkpoint else None
    return ResolvedModel(recipe=recipe, checkpoint=matched, directory=directory)


def resolve_rebuild_parameters(
    model: ResolvedModel,
    importer: PreparedWeightImporter,
    args,
    configuration: Configuration,
) -> tuple[RecipeParameters, frozenset[str]]:
    """Hydrate baseline parameters from `PreparationManifest` and overlay explicit CLI flags."""
    explicit = explicit_flags_from_args(args)
    source_values = importer.preparation_parameters()
    base_params = model.recipe.parameters.from_manifest(source_values)

    if base_params.speculation is None and model.recipe.parameters.speculation is not None:
        probe_ctx = ParameterContext(
            recipe=model.recipe,
            checkpoint=model.checkpoint,
            root=model.recipe.parameters,
            defaults=model.recipe.parameters,
            world_size=importer.tensor_parallel,
            explicit_flags=explicit,
            command="rebuild",
        )
        spec_flags = model.recipe.parameters.explicit_speculation_flags(args, probe_ctx)
        if spec_flags:
            raise UsageError(
                f"source core has no draft weights; {', '.join(spec_flags)} cannot enable speculation during rebuild"
            )
        if getattr(args, "no_mtp", False):
            # `--no-mtp` is a harmless confirmation when the source core already omits draft weights.
            args = replace(args, no_mtp=False) if hasattr(args, "__dataclass_fields__") else args
            if hasattr(args, "no_mtp"):
                args.no_mtp = False

    host_config = _RebuildHostConfiguration(configuration)
    context = ParameterContext(
        recipe=model.recipe,
        checkpoint=model.checkpoint,
        root=base_params,
        defaults=model.recipe.parameters,
        world_size=importer.tensor_parallel,
        explicit_flags=explicit,
        command="rebuild",
    )
    if type(base_params).resolve is RecipeParameters.resolve:
        resolved, effective_explicit = base_params._resolve_with_explicit(
            args, host_config, model.checkpoint.alias, context,
        )
    else:
        resolved = base_params.resolve(args, host_config, model.checkpoint.alias, context)
        effective_explicit = context.explicit_flags
    if resolved.multi_host:
        resolved = replace(resolved, multi_host=False)
    resolved.validate(
        replace(
            context,
            root=resolved,
            defaults=model.recipe.parameters,
            explicit_flags=effective_explicit,
        )
    )
    return resolved, effective_explicit


def _rebuild_publisher(configuration: Configuration, args, importer: PreparedWeightImporter):
    """Build the signing publisher, preserving the authenticated source core's license."""
    from ignition.preparation.model_card import License

    signer = _publisher(configuration, args)
    pub = importer.publisher
    license_name = str(pub.get("license_name", "") or "")
    license_link = str(pub.get("license_link", "") or "")
    if license_name:
        signer = replace(signer, license=License(name=license_name, link=license_link))
    return signer


def rebuild(args) -> int:
    """Rebuild a signed runtime core for new serving-profile options without the source checkpoint."""
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.rebuild_manifest import from_plan
    from ignition.progress import StartupProgress, phase

    class Progress(StartupProgress):
        def __call__(self, message):
            super().__call__(message)
            if args.verbose:
                self.console.print(f"  {message}", style="dim", highlight=False)

    form = getattr(args, "form", "directory")
    destination = getattr(args, "output", None)
    if form == "packed" and destination is None:
        raise UsageError("--form packed requires --output")
    if destination is not None and Path(destination).exists():
        raise UsageError(f"destination already exists: {destination}")

    configuration = Configuration.load(args.config)
    cache = configuration.directory("core_cache")
    profiles = _public_profiles(args, configuration)
    progress = Progress()

    with phase(progress, "Authenticate source core") as stage:
        try:
            importer = PreparedWeightImporter.open(
                args.core,
                profiles=profiles,
                cache=cache,
                deployment=getattr(args, "deployment", None),
                tensor_parallel=getattr(args, "tensor_parallel", None),
                verify_payloads=True,
                load_payloads=True,
            )
        except (ValueError, OSError) as error:
            raise UsageError(str(error)) from error
        stage.update(
            f"{importer.model_identity} · deployment {importer.deployment_id} · TP {importer.tensor_parallel}"
        )

    with importer:
        publisher = _rebuild_publisher(configuration, args, importer)
        model = resolve_rebuild_model(importer)
        if model.recipe.rebuild is None:
            raise UsageError(
                f"recipe {model.recipe.name!r} does not implement prepared-weight rebuild"
            )
        repository = getattr(args, "repo_id", None) or model.recipe.export_repository or importer.model_identity
        if repository:
            validate_repository(repository)

        with phase(progress, "Select GPUs") as stage:
            parameters, explicit_flags = resolve_rebuild_parameters(model, importer, args, configuration)
            host = Host.discover()
            gpus_arg = args.gpus
            if gpus_arg is None:
                if len(host.gpus) < importer.tensor_parallel:
                    raise CapacityError(
                        f"source deployment requires {importer.tensor_parallel} GPU(s), "
                        f"but only {len(host.gpus)} visible GPU(s) were found"
                    )
                gpus_arg = ",".join(str(i) for i in range(importer.tensor_parallel))
            else:
                selected = planning.parse_gpus(gpus_arg)
                if len(selected) != importer.tensor_parallel:
                    raise UsageError(
                        f"source deployment {importer.deployment_id!r} has tensor_parallel={importer.tensor_parallel}; "
                        f"--gpus {gpus_arg!r} selects {len(selected)} GPU(s)"
                    )
            plan = derive(
                configuration,
                model,
                host,
                gpus=gpus_arg,
                parameters=parameters,
                tuning_gpus=args.tuning_gpus,
                explicit_flags=explicit_flags,
            )
            if plan.world_size != importer.tensor_parallel:
                raise UsageError(
                    f"planned world size {plan.world_size} disagrees with source deployment "
                    f"tensor_parallel={importer.tensor_parallel}"
                )
            indices = planning.format_gpus(gpu.index for gpu in plan.gpus)
            restricted = "" if host.restriction is None else f" of CUDA_VISIBLE_DEVICES={host.restriction}"
            parts = [f"GPU{'s' if plan.world_size > 1 else ''} {indices}{restricted}"]
            parts.extend(plan.parameters.status_parts(plan.parameter_context))
            stage.update(" · ".join(parts))

        manifest = from_plan(model, plan)
        try:
            importer.validate_preparation_compatibility(
                manifest,
                world_size=plan.world_size,
                architecture=plan.gpus[0].capability,
            )
        except ValueError as error:
            raise UsageError(str(error)) from error

        environment.apply(configuration, plan.gpus, plan.recipe.b12x_environment)
        import flare_heliopause

        export_cache = None if destination is not None else cache
        signals = flare_heliopause.CliSignals()
        signals.__enter__()
        try:
            with export_options(
                export_cache,
                kernel_cache=configuration.directory("kernel_cache"),
            ):
                try:
                    from ignition.preparation.core_storage import CoreStorage
                    from ignition.preparation.module_images import ModuleImages
                    import torch

                    recorder = ModuleImages()
                    with recorder:
                        torch.cuda.set_device(0)
                        storage = CoreStorage(world=plan.world_size)
                        with storage:
                            prepared = model.recipe.rebuild(
                                importer,
                                plan,
                                compile_forwards=plan.parameters.compiled_forwards,
                                kernel_cache=configuration.directory("kernel_cache"),
                                progress=progress,
                                retain_graphs=True,
                                core_storage=storage,
                            )
                except FlareError:
                    raise
                except MemoryError as error:
                    raise CapacityError(f"insufficient memory during model rebuild: {error}") from error
                except Exception as error:  # noqa: BLE001 - Every other preparation failure maps to one exit code.
                    if args.verbose:
                        traceback.print_exc()
                    raise (
                        _exhausted(error, plan)
                        or PreparationError(f"rebuild failed: {type(error).__name__}: {error}")
                    ) from error

                with prepared:
                    usage = model.recipe.usage(prepared)
                    _keep_reserve(plan, usage)
                    options = _server_options(configuration, model, plan)
                    options.pop("api_key", None)
                    options["preparation_manifest"] = manifest
                    from ignition.preparation.model_core import export_core

                    with phase(progress, "Export rebuilt core", live=False) as stage:
                        try:
                            result = export_core(
                                prepared,
                                recorder,
                                storage,
                                destination,
                                options=options,
                                publisher=publisher,
                                progress=progress,
                                console=progress.console,
                                staging=configuration.directory("export_staging"),
                                form=form,
                            )
                        except Exception as error:
                            if args.verbose:
                                traceback.print_exc()
                            raise PreparationError(f"native core export failed: {error}") from error
                        stage.update(str(destination if destination is not None else result.entry_path))
        finally:
            signals.__exit__(None, None, None)

    if destination is not None:
        print(f"Rebuilt core: {destination}")
        return 0
    print(f"Rebuilt cache entry: {result.entry_path}")
    if repository:
        print(f"Hugging Face target: {repository}")
    return 0
