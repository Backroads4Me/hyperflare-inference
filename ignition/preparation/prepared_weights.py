# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Authenticated recipe importer and validator for signed `PreparedWeightCatalog` cores.

Reads verified `PreparedWeightCatalog` metadata and weight payloads directly from
signed payload-format runtime cores via `flare_heliopause`, validates view
availability, dtypes, shapes, strides, packing, provenance, and numeric storage
rules without executing imports or instantiating arbitrary Python objects, and
materializes live PyTorch tensors preserving layout, aliasing, and provenance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from . import provenance

SUPPORTED_DTYPES: Mapping[str, int] = MappingProxyType({
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2fnuz": 1,
    "float8_e8m0fnu": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "complex32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
    "complex64": 8,
    "complex128": 16,
})


def canonical_dtype_name(dtype: str | object) -> str:
    """Normalize a dtype name or `torch.dtype` object into its canonical string name."""
    if isinstance(dtype, str):
        name = dtype.removeprefix("torch.")
    else:
        name = str(dtype).removeprefix("torch.")
    if name not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported prepared-weight dtype {dtype!r}")
    return name


def _resolve_torch_dtype(dtype_name: str):
    import torch

    if dtype_name not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported prepared-weight dtype {dtype_name!r}")
    resolved = getattr(torch, dtype_name, None)
    if resolved is None or not isinstance(resolved, torch.dtype):
        raise ValueError(f"PyTorch does not expose dtype {dtype_name!r}")
    return resolved


def _is_contiguous_layout(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    if not shape:
        return True
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride), strict=True):
        if size > 1 and step != expected:
            return False
        expected *= size
    return True


@dataclass(frozen=True)
class PackingSpec:
    """Declared packing geometry of one prepared weight view."""

    format: str
    block_size: int = 0
    group_size: int = 0
    scale_atom_rows: int = 0
    tile_order: int = 0
    row_rotation: int = 0
    locality_tile: int = 0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PackingSpec:
        return cls(
            format=str(raw["format"]),
            block_size=int(raw.get("block_size", 0)),
            group_size=int(raw.get("group_size", 0)),
            scale_atom_rows=int(raw.get("scale_atom_rows", 0)),
            tile_order=int(raw.get("tile_order", 0)),
            row_rotation=int(raw.get("row_rotation", 0)),
            locality_tile=int(raw.get("locality_tile", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "block_size": self.block_size,
            "group_size": self.group_size,
            "scale_atom_rows": self.scale_atom_rows,
            "tile_order": self.tile_order,
            "row_rotation": self.row_rotation,
            "locality_tile": self.locality_tile,
        }


@dataclass(frozen=True)
class WeightPieceSpec:
    """One affine byte-copy piece from a source checkpoint tensor into a prepared view."""

    source_offset: int
    destination_offset: int
    contiguous_bytes: int
    extents: tuple[int, ...] = ()
    source_strides: tuple[int, ...] = ()
    destination_strides: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WeightPieceSpec:
        return cls(
            source_offset=int(raw["source_offset"]),
            destination_offset=int(raw["destination_offset"]),
            contiguous_bytes=int(raw["contiguous_bytes"]),
            extents=tuple(int(v) for v in raw.get("extents", ())),
            source_strides=tuple(int(v) for v in raw.get("source_strides", ())),
            destination_strides=tuple(int(v) for v in raw.get("destination_strides", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_offset": self.source_offset,
            "destination_offset": self.destination_offset,
            "contiguous_bytes": self.contiguous_bytes,
            "extents": self.extents,
            "source_strides": self.source_strides,
            "destination_strides": self.destination_strides,
        }


@dataclass(frozen=True)
class WeightSourceSpec:
    """Logical checkpoint provenance for one prepared weight view."""

    tensor: str
    ranges: tuple[tuple[int, int], ...] = ()
    concatenation_axis: int = 0
    pieces: tuple[WeightPieceSpec, ...] = ()
    piece_encoding: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WeightSourceSpec:
        return cls(
            tensor=str(raw["tensor"]),
            ranges=tuple((int(begin), int(end)) for begin, end in raw.get("ranges", ())),
            concatenation_axis=int(raw.get("concatenation_axis", 0)),
            pieces=tuple(WeightPieceSpec.from_dict(p) for p in raw.get("pieces", ())),
            piece_encoding=str(raw.get("piece_encoding", "")),
        )

    def to_provenance_dict(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "tensor": self.tensor,
            "ranges": self.ranges,
            "concatenation_axis": self.concatenation_axis,
        }
        if self.pieces or self.piece_encoding:
            entry["pieces"] = tuple(piece.to_dict() for piece in self.pieces)
            entry["piece_encoding"] = self.piece_encoding
        return entry


@dataclass(frozen=True)
class WeightPaddingSpec:
    """Declared padding span inside a prepared weight view."""

    offset: int
    nbytes: int
    fill: bytes

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WeightPaddingSpec:
        return cls(
            offset=int(raw["offset"]),
            nbytes=int(raw["nbytes"]),
            fill=bytes.fromhex(str(raw["fill_hex"])),
        )


@dataclass(frozen=True)
class PreparedWeightViewSpec:
    """Validated descriptor for one tensor view in a rank's `PreparedWeightCatalog`."""

    name: str
    group: str
    dtype: str
    element_bytes: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    layout_type: str
    allocation: int
    allocation_name: str
    memory: str
    offset: int
    nbytes: int
    storage_class: str
    packing: PackingSpec | None = None
    sources: tuple[WeightSourceSpec, ...] = ()
    padding: tuple[WeightPaddingSpec, ...] = ()
    statistics_domain: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PreparedWeightViewSpec:
        dtype = canonical_dtype_name(raw["dtype"])
        element_bytes = int(raw["element_bytes"])
        if element_bytes != SUPPORTED_DTYPES[dtype]:
            raise ValueError(
                f"prepared weight view {raw['name']!r}: element_bytes {element_bytes} "
                f"disagrees with dtype {dtype!r} ({SUPPORTED_DTYPES[dtype]} bytes)"
            )
        shape = tuple(int(v) for v in raw["shape"])
        stride = tuple(int(v) for v in raw["stride"])
        if len(shape) != len(stride) or any(dim <= 0 for dim in shape) or any(step < 0 for step in stride):
            raise ValueError(f"prepared weight view {raw['name']!r} has invalid shape/stride")
        nbytes = int(raw["nbytes"])
        min_bytes = element_bytes * (1 + sum((dim - 1) * step for dim, step in zip(shape, stride, strict=True)))
        if nbytes < min_bytes:
            raise ValueError(
                f"prepared weight view {raw['name']!r}: nbytes {nbytes} is smaller than layout span {min_bytes}"
            )
        packing_raw = raw.get("packing")
        packing = None if packing_raw is None else PackingSpec.from_dict(packing_raw)
        return cls(
            name=str(raw["name"]),
            group=str(raw.get("group", "")),
            dtype=dtype,
            element_bytes=element_bytes,
            shape=shape,
            stride=stride,
            layout_type=str(raw.get("layout_type", "")),
            allocation=int(raw["allocation"]),
            allocation_name=str(raw.get("allocation_name", "")),
            memory=str(raw.get("memory", "device")),
            offset=int(raw["offset"]),
            nbytes=nbytes,
            storage_class=str(raw.get("storage_class", "weights")),
            packing=packing,
            sources=tuple(WeightSourceSpec.from_dict(s) for s in raw.get("sources", ())),
            padding=tuple(WeightPaddingSpec.from_dict(p) for p in raw.get("padding", ())),
            statistics_domain=str(raw.get("statistics_domain", "")),
        )

    def is_contiguous(self) -> bool:
        return _is_contiguous_layout(self.shape, self.stride)

    def element_count(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def min_storage_bytes(self) -> int:
        return self.element_bytes * (
            1 + sum((dim - 1) * step for dim, step in zip(self.shape, self.stride, strict=True))
        )

    def torch_dtype(self):
        return _resolve_torch_dtype(self.dtype)


@dataclass(frozen=True)
class WeightExpectation:
    """Declarative contract a recipe validates against a `PreparedWeightCatalog` view."""

    name: str
    dtype: str | object | None = None
    shape: tuple[int, ...] | None = None
    stride: tuple[int, ...] | None = None
    contiguous: bool | None = None
    layout_type: str | None = None
    group: str | None = None
    memory: str | None = None
    packing_format: str | None = None
    packing: PackingSpec | None = None
    statistics_domain: str | None = None
    allow_tuned: bool = True
    require_sources: bool = False
    required: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("weight expectation requires a nonempty view name")
        if self.dtype is not None:
            object.__setattr__(self, "dtype", canonical_dtype_name(self.dtype))
        if self.shape is not None:
            object.__setattr__(self, "shape", tuple(int(v) for v in self.shape))
        if self.stride is not None:
            object.__setattr__(self, "stride", tuple(int(v) for v in self.stride))
        if self.memory is not None and self.memory not in ("device", "mapped_host"):
            raise ValueError(f"unsupported expected memory kind {self.memory!r}")


@dataclass(frozen=True)
class RankWeightCatalog:
    """Validated `PreparedWeightCatalog` for one rank of a signed deployment."""

    rank: int
    version: int
    views: Mapping[str, PreparedWeightViewSpec]
    unavailable: frozenset[str]
    external_extents: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RankWeightCatalog:
        version = int(raw["version"])
        if version != 1:
            raise ValueError(f"unsupported PreparedWeightCatalog version {version}")
        views: dict[str, PreparedWeightViewSpec] = {}
        for item in raw.get("views", ()):
            view = PreparedWeightViewSpec.from_dict(item)
            if view.name in views:
                raise ValueError(f"duplicate PreparedWeightView {view.name!r}")
            views[view.name] = view
        unavailable_list = [str(name) for name in raw.get("unavailable", ())]
        unavailable = frozenset(unavailable_list)
        if len(unavailable) != len(unavailable_list) or any(not name for name in unavailable):
            raise ValueError("PreparedWeightCatalog unavailable list has duplicate or empty entries")
        overlap = unavailable & views.keys()
        if overlap:
            raise ValueError(f"PreparedWeightCatalog names appear in both views and unavailable: {sorted(overlap)}")
        extents = tuple(MappingProxyType(dict(ext)) for ext in raw.get("external_extents", ()))
        return cls(
            rank=int(raw["rank"]),
            version=version,
            views=MappingProxyType(views),
            unavailable=unavailable,
            external_extents=extents,
        )

    def get(self, name: str) -> PreparedWeightViewSpec | None:
        return self.views.get(name)

    def is_unavailable(self, name: str) -> bool:
        return name in self.unavailable

    def check_expectation(self, expectation: WeightExpectation) -> PreparedWeightViewSpec | None:
        """Validate one `WeightExpectation`, returning the matched view or None when optional."""
        name = expectation.name
        view = self.views.get(name)
        if view is None:
            if not expectation.required:
                return None
            if name in self.unavailable:
                raise ValueError(
                    f"rank {self.rank}: required weight view {name!r} is marked unavailable in "
                    "PreparedWeightCatalog (omitted or disposable in source core)"
                )
            raise ValueError(
                f"rank {self.rank}: required weight view {name!r} is missing from PreparedWeightCatalog"
            )
        if expectation.dtype is not None and view.dtype != expectation.dtype:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} dtype is {view.dtype!r}, expected {expectation.dtype!r}"
            )
        if expectation.shape is not None and view.shape != expectation.shape:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} shape is {view.shape}, expected {expectation.shape}"
            )
        if expectation.stride is not None and view.stride != expectation.stride:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} stride is {view.stride}, expected {expectation.stride}"
            )
        if expectation.contiguous is not None and view.is_contiguous() != expectation.contiguous:
            state = "contiguous" if expectation.contiguous else "non-contiguous"
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} stride {view.stride} for shape {view.shape} is not {state}"
            )
        if expectation.layout_type is not None and view.layout_type != expectation.layout_type:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} layout_type is {view.layout_type!r}, "
                f"expected {expectation.layout_type!r}"
            )
        if expectation.group is not None and view.group != expectation.group:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} group is {view.group!r}, expected {expectation.group!r}"
            )
        if expectation.memory is not None and view.memory != expectation.memory:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} memory is {view.memory!r}, expected {expectation.memory!r}"
            )
        if expectation.packing_format is not None:
            actual_format = "" if view.packing is None else view.packing.format
            if actual_format != expectation.packing_format:
                raise ValueError(
                    f"rank {self.rank}: weight view {name!r} packing format is {actual_format!r}, "
                    f"expected {expectation.packing_format!r}"
                )
        if expectation.packing is not None and view.packing != expectation.packing:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} packing {view.packing!r} "
                f"differs from expected {expectation.packing!r}"
            )
        if expectation.statistics_domain is not None and view.statistics_domain != expectation.statistics_domain:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} statistics_domain is {view.statistics_domain!r}, "
                f"expected {expectation.statistics_domain!r}"
            )
        if not expectation.allow_tuned and view.storage_class in ("tuned_weights", "mixed"):
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} uses tuned weight storage ({view.storage_class})"
            )
        if expectation.require_sources and not view.sources:
            raise ValueError(
                f"rank {self.rank}: weight view {name!r} lacks checkpoint provenance sources"
            )
        return view

    def require(
        self,
        name: str,
        *,
        dtype: str | object | None = None,
        shape: Sequence[int] | None = None,
        stride: Sequence[int] | None = None,
        contiguous: bool | None = None,
        layout_type: str | None = None,
        group: str | None = None,
        memory: str | None = None,
        packing_format: str | None = None,
        packing: PackingSpec | None = None,
        statistics_domain: str | None = None,
        allow_tuned: bool = True,
        require_sources: bool = False,
    ) -> PreparedWeightViewSpec:
        """Require a single view in this catalog matching all given constraints."""
        view = self.check_expectation(
            WeightExpectation(
                name=name,
                dtype=dtype,
                shape=None if shape is None else tuple(shape),
                stride=None if stride is None else tuple(stride),
                contiguous=contiguous,
                layout_type=layout_type,
                group=group,
                memory=memory,
                packing_format=packing_format,
                packing=packing,
                statistics_domain=statistics_domain,
                allow_tuned=allow_tuned,
                require_sources=require_sources,
                required=True,
            )
        )
        assert view is not None
        return view

    def validate(
        self,
        expectations: Sequence[WeightExpectation],
        *,
        allow_extra: bool = True,
        forbid_unavailable: bool = False,
    ) -> dict[str, PreparedWeightViewSpec]:
        """Validate a sequence of `WeightExpectation`s against this rank's catalog."""
        if forbid_unavailable and self.unavailable:
            sample = ", ".join(sorted(self.unavailable)[:5])
            raise ValueError(
                f"rank {self.rank}: PreparedWeightCatalog has {len(self.unavailable)} unavailable "
                f"view(s): {sample}"
            )
        seen: set[str] = set()
        matched: dict[str, PreparedWeightViewSpec] = {}
        for expectation in expectations:
            if expectation.name in seen:
                raise ValueError(f"duplicate weight expectation for {expectation.name!r}")
            seen.add(expectation.name)
            view = self.check_expectation(expectation)
            if view is not None:
                matched[view.name] = view
        if not allow_extra:
            extras = sorted(set(self.views) - seen)
            if extras:
                raise ValueError(
                    f"rank {self.rank}: unexpected weight view(s) in PreparedWeightCatalog: "
                    f"{', '.join(extras[:5])}"
                )
        return matched

    def alias_groups(self) -> dict[tuple[int, int, int], tuple[str, ...]]:
        """Group view names that share identical `(allocation, offset, nbytes)` storage."""
        grouped: dict[tuple[int, int, int], list[str]] = {}
        for name, view in self.views.items():
            grouped.setdefault((view.allocation, view.offset, view.nbytes), []).append(name)
        return {
            key: tuple(names)
            for key, names in grouped.items()
            if len(names) > 1
        }


@dataclass(frozen=True)
class PreparedCoreSource:
    """Picklable locator for opening an authenticated `PreparedWeightImporter` per rank."""

    source: str
    profiles: tuple[dict[str, Any], ...]
    cache: Path | None = None
    deployment: str | None = None
    tensor_parallel: int | None = None
    verify_payloads: bool = True
    allow_initial_state: bool = False

    def open(self, *, rank: int | None = None, load_payloads: bool = True) -> PreparedWeightImporter:
        return PreparedWeightImporter.open(
            self.source,
            profiles=self.profiles,
            cache=self.cache,
            deployment=self.deployment,
            tensor_parallel=self.tensor_parallel,
            rank=rank,
            verify_payloads=self.verify_payloads,
            allow_initial_state=self.allow_initial_state,
            load_payloads=load_payloads,
        )


def _restore_view_provenance(tensor, view: PreparedWeightViewSpec) -> None:
    if not view.sources:
        return
    packing_format = "" if view.packing is None else view.packing.format
    packing_params = None if view.packing is None else view.packing.to_dict()
    provenance.record_sources(
        tensor,
        [src.to_provenance_dict() for src in view.sources],
        packing=packing_format,
        statistics_domain=view.statistics_domain or "tensor",
        packing_parameters=packing_params,
    )


def _merge_overlapping_views(views: Sequence[PreparedWeightViewSpec]) -> list[tuple[int, int, list[PreparedWeightViewSpec]]]:
    """Group views in one allocation into minimal merged intervals when their byte ranges overlap."""
    ordered = sorted(views, key=lambda v: (v.offset, v.offset + v.nbytes, v.name))
    groups: list[tuple[int, int, list[PreparedWeightViewSpec]]] = []
    for view in ordered:
        start = view.offset
        end = view.offset + view.nbytes
        if groups and start < groups[-1][1]:
            prev_start, prev_end, members = groups[-1]
            members.append(view)
            groups[-1] = (prev_start, max(prev_end, end), members)
        else:
            groups.append((start, end, [view]))
    return groups


class PreparedWeightImporter:
    """Authenticated consumer of a signed runtime core's `PreparedWeightCatalog`."""

    def __init__(self, native, source_spec: PreparedCoreSource, metadata: Mapping[str, Any]):
        self._native = native
        self._source = source_spec
        self._metadata = dict(metadata)
        self._closed = False
        self._catalogs: dict[int, RankWeightCatalog] = {
            int(rank_entry["rank"]): RankWeightCatalog.from_dict(rank_entry)
            for rank_entry in metadata.get("ranks", ())
        }
        self._assets: dict[str, Mapping[str, Any]] = {
            str(asset["name"]): MappingProxyType(dict(asset))
            for asset in metadata.get("assets", ())
        }

    @classmethod
    def open(
        cls,
        source: Path | str,
        *,
        profiles: Sequence[Mapping[str, Any]],
        cache: Path | str | None = None,
        deployment: str | None = None,
        tensor_parallel: int | None = None,
        rank: int | None = None,
        verify_payloads: bool = True,
        allow_initial_state: bool = False,
        load_payloads: bool = True,
    ) -> PreparedWeightImporter:
        import flare_heliopause

        normalized_profiles = tuple(dict(profile) for profile in profiles)
        source_text = str(source)
        cache_path = None if cache is None else Path(cache)
        native = flare_heliopause.export_open_prepared_core(
            source_text,
            json.dumps(list(normalized_profiles)),
            cache=None if cache_path is None else str(cache_path),
            deployment=deployment,
            tensor_parallel=tensor_parallel,
            rank=rank,
            verify_payloads=bool(verify_payloads),
            allow_initial_state=bool(allow_initial_state),
            load_payloads=bool(load_payloads),
        )
        metadata = json.loads(native.metadata())
        spec = PreparedCoreSource(
            source=metadata["source_path"],
            profiles=normalized_profiles,
            cache=cache_path,
            deployment=metadata["deployment_id"],
            tensor_parallel=int(metadata["tensor_parallel"]),
            verify_payloads=bool(verify_payloads),
            allow_initial_state=bool(allow_initial_state),
        )
        return cls(native, spec, metadata)

    def _ensure_open(self) -> None:
        if self._closed or self._native is None:
            raise RuntimeError("PreparedWeightImporter has been closed")

    def close(self) -> None:
        if not self._closed and self._native is not None:
            self._native.close()
        self._native = None
        self._closed = True

    def __enter__(self) -> PreparedWeightImporter:
        self._ensure_open()
        return self

    def __exit__(self, _kind, _value, _traceback) -> None:
        self.close()

    @property
    def source(self) -> PreparedCoreSource:
        return self._source

    @property
    def source_path(self) -> Path:
        return Path(self._metadata["source_path"])

    @property
    def core_id(self) -> str:
        return str(self._metadata["core_id"])

    @property
    def model_identity(self) -> str:
        return str(self._metadata["model_identity"])

    @property
    def hardware_identity(self) -> str:
        return str(self._metadata["hardware_identity"])

    @property
    def publisher(self) -> Mapping[str, Any]:
        pub = self._metadata.get("publisher")
        return MappingProxyType({} if pub is None else dict(pub))

    @property
    def deployment_id(self) -> str:
        return str(self._metadata["deployment_id"])

    @property
    def tensor_parallel(self) -> int:
        return int(self._metadata["tensor_parallel"])

    @property
    def architecture(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self._metadata["architecture"])

    @property
    def preparation(self) -> Mapping[str, Any] | None:
        prep = self._metadata.get("preparation")
        return None if prep is None else MappingProxyType(dict(prep))

    @property
    def serving_contract(self) -> Mapping[str, Any] | None:
        contract = self._metadata.get("serving_contract")
        return None if contract is None else MappingProxyType(dict(contract))

    @property
    def frontend(self) -> Mapping[str, Any] | None:
        frontend = self._metadata.get("frontend")
        return None if frontend is None else MappingProxyType(dict(frontend))

    @property
    def sampling_defaults(self) -> Mapping[str, Any] | None:
        sampling = self._metadata.get("sampling_defaults")
        return None if sampling is None else MappingProxyType(dict(sampling))

    @property
    def engram(self) -> Mapping[str, Any] | None:
        engram = self._metadata.get("engram")
        return None if engram is None else MappingProxyType(dict(engram))

    @property
    def assets(self) -> Mapping[str, Mapping[str, Any]]:
        return MappingProxyType(self._assets)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted(self._catalogs))

    def preparation_parameters(self) -> dict[str, Any]:
        """Return a `{key: value}` map of parameters from the source `PreparationManifest`."""
        prep = self._metadata.get("preparation")
        if prep is None:
            return {}
        return {
            str(entry["key"]): entry["value"]
            for entry in prep.get("parameters", ())
        }

    def rank_catalog(self, rank: int = 0) -> RankWeightCatalog:
        if rank not in self._catalogs:
            raise ValueError(f"rank {rank} is not loaded in PreparedWeightImporter (loaded: {self.ranks})")
        return self._catalogs[rank]

    def validate_catalog(
        self,
        expectations: Sequence[WeightExpectation],
        *,
        rank: int = 0,
        allow_extra: bool = True,
        forbid_unavailable: bool = False,
    ) -> RankWeightCatalog:
        """Validate `expectations` against `rank`'s `PreparedWeightCatalog`."""
        catalog = self.rank_catalog(rank)
        catalog.validate(
            expectations,
            allow_extra=allow_extra,
            forbid_unavailable=forbid_unavailable,
        )
        return catalog

    def validate_preparation_compatibility(
        self,
        manifest: Mapping[str, Any],
        *,
        world_size: int,
        architecture: Sequence[int],
    ) -> None:
        """Verify target `PreparationManifest`, TP size, and architecture via Helios rules."""
        self._ensure_open()
        self._native.validate_preparation(
            json.dumps(manifest),
            int(world_size),
            [int(v) for v in architecture],
        )

    def _materialize_span_tensor(
        self,
        rank: int,
        allocation: int,
        offset: int,
        nbytes: int,
        *,
        device,
    ):
        import torch

        cpu_bytes = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
        if nbytes > 0:
            self._native.read_allocation_span_into(
                int(rank),
                int(allocation),
                int(offset),
                memoryview(cpu_bytes.numpy()),
            )
        target = torch.device(device)
        if target.type == "cpu":
            return cpu_bytes
        dst = torch.empty(nbytes, dtype=torch.uint8, device=target)
        if nbytes > 0:
            dst.copy_(cpu_bytes, non_blocking=False)
        return dst

    def _view_from_span(
        self,
        span_tensor,
        span_offset: int,
        view: PreparedWeightViewSpec,
        *,
        restore_provenance: bool,
    ):
        import torch

        rel_bytes = view.offset - span_offset
        if rel_bytes < 0 or rel_bytes + view.nbytes > span_tensor.numel():
            raise ValueError(f"weight view {view.name!r} falls outside materialized span")
        if rel_bytes % view.element_bytes != 0:
            return None
        elem_offset = rel_bytes // view.element_bytes
        dtype = view.torch_dtype()
        tensor = torch.empty(0, dtype=dtype, device=span_tensor.device)
        tensor.set_(span_tensor.untyped_storage(), elem_offset, view.shape, view.stride)
        if restore_provenance:
            _restore_view_provenance(tensor, view)
        return tensor

    def load_tensor(
        self,
        name: str,
        *,
        rank: int = 0,
        device: str | object = "cpu",
        expectation: WeightExpectation | None = None,
        restore_provenance: bool = True,
    ):
        """Validate and materialize one prepared weight view preserving dtype, shape, and stride."""
        self._ensure_open()
        catalog = self.rank_catalog(rank)
        if expectation is not None:
            if expectation.name != name:
                raise ValueError(f"expectation name {expectation.name!r} disagrees with requested view {name!r}")
            view = catalog.check_expectation(expectation)
            if view is None:
                return None
        else:
            view = catalog.require(name)

        span = self._materialize_span_tensor(
            rank, view.allocation, view.offset, view.nbytes, device=device,
        )
        tensor = self._view_from_span(span, view.offset, view, restore_provenance=restore_provenance)
        assert tensor is not None
        return tensor

    def load_views(
        self,
        names: Sequence[str] | None = None,
        *,
        rank: int = 0,
        device: str | object = "cpu",
        mapped_host_device: str | object | None = None,
        expectations: Sequence[WeightExpectation] = (),
        allow_extra: bool = True,
        forbid_unavailable: bool = False,
        preserve_aliases: bool = True,
        restore_provenance: bool = True,
    ) -> dict[str, Any]:
        """Validate and materialize multiple prepared weight views, preserving storage aliasing."""
        self._ensure_open()
        catalog = self.rank_catalog(rank)
        if expectations:
            catalog.validate(
                expectations,
                allow_extra=allow_extra,
                forbid_unavailable=forbid_unavailable,
            )
        elif forbid_unavailable and catalog.unavailable:
            catalog.validate((), allow_extra=True, forbid_unavailable=True)

        if names is None:
            selected_views = list(catalog.views.values())
        else:
            selected_views = [catalog.require(name) for name in names]

        result: dict[str, Any] = {}
        if not preserve_aliases:
            for view in selected_views:
                target = (
                    mapped_host_device
                    if mapped_host_device is not None and view.memory == "mapped_host"
                    else device
                )
                result[view.name] = self.load_tensor(
                    view.name, rank=rank, device=target, restore_provenance=restore_provenance,
                )
            return result

        by_alloc: dict[tuple[int, str], list[PreparedWeightViewSpec]] = {}
        for view in selected_views:
            by_alloc.setdefault((view.allocation, view.memory), []).append(view)

        for (alloc_idx, memory), alloc_views in by_alloc.items():
            target = (
                mapped_host_device
                if mapped_host_device is not None and memory == "mapped_host"
                else device
            )
            for span_start, span_end, members in _merge_overlapping_views(alloc_views):
                span_tensor = self._materialize_span_tensor(
                    rank, alloc_idx, span_start, span_end - span_start, device=target,
                )
                for view in members:
                    tensor = self._view_from_span(
                        span_tensor, span_start, view, restore_provenance=restore_provenance,
                    )
                    if tensor is None:
                        tensor = self.load_tensor(
                            view.name, rank=rank, device=target, restore_provenance=restore_provenance,
                        )
                    result[view.name] = tensor
        return result

    def read_asset(self, name: str) -> bytes:
        """Read and SHA-256 verify one signed frontend asset from the core."""
        self._ensure_open()
        return bytes(self._native.read_asset(name))

    def materialize_assets(self, directory: Path | str) -> dict[str, dict[str, Any]]:
        """Write signed frontend assets to `directory` and return `runtime_assets`-compatible metadata."""
        self._ensure_open()
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        materialized: dict[str, dict[str, Any]] = {}
        for index, (name, info) in enumerate(sorted(self._assets.items())):
            safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name)
            path = (target_dir / f"{index}-{safe}.asset").resolve()
            path.write_bytes(self.read_asset(name))
            materialized[name] = {
                "path": str(path),
                "sha256": str(info["sha256"]),
            }
        return materialized
