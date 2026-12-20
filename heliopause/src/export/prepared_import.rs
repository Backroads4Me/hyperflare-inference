/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Authenticated reader and validator for `PreparedWeightCatalog` core imports.
//!
//! Opens a signed payload-format core (file, directory, or local cache entry),
//! verifies Ed25519 signatures and referenced payload digests through Helios's
//! core verifier, validates each rank's `PreparedWeightCatalog` against its
//! fixed allocations and initializers, and reconstructs exact view or span
//! bytes with the Python GIL released.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use helios_core::core::{
    PayloadId, cache, conversion, prepared_weights, protection, reader,
    schema::{self, wire as pwire},
};
use helios_core::runtime_core::{
    compatible_for_weight_reuse, preparation_json, resolve_preparation,
    validate_preparation_manifest, wire as rwire,
};
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use serde_json::{Value, json};

use super::{Result, invalid, weight_payload};

const PREPARED_CATALOG_VERSION: u32 = 1;

fn dtype_width(dtype: &str) -> Option<u32> {
    match dtype {
        "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e5m2" | "float8_e4m3fnuz"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" => Some(1),
        "int16" | "uint16" | "float16" | "bfloat16" => Some(2),
        "int32" | "uint32" | "float32" | "complex32" => Some(4),
        "int64" | "uint64" | "float64" | "complex64" => Some(8),
        "complex128" => Some(16),
        _ => None,
    }
}

fn memory_name(memory: i32) -> Result<&'static str> {
    match rwire::Memory::try_from(memory) {
        Ok(rwire::Memory::Device) => Ok("device"),
        Ok(rwire::Memory::MappedHost) => Ok("mapped_host"),
        Ok(rwire::Memory::Peer) => Ok("peer"),
        Err(_) => Err(invalid(format!("unknown allocation memory kind {memory}"))),
    }
}

fn relocation_width(kind: i32) -> Result<u64> {
    match rwire::RelocationKind::try_from(kind) {
        Ok(rwire::RelocationKind::Pointer) => Ok(8),
        Ok(rwire::RelocationKind::TensorMap) => Ok(128),
        Err(_) => Err(invalid(format!("unknown relocation kind {kind}"))),
    }
}

fn is_weight_role(role: pwire::PayloadRole) -> bool {
    matches!(
        role,
        pwire::PayloadRole::Weights | pwire::PayloadRole::TunedWeights
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewStorageClass {
    Zero,
    Weights,
    TunedWeights,
    Mixed,
    InitialState,
}

impl ViewStorageClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Weights => "weights",
            Self::TunedWeights => "tuned_weights",
            Self::Mixed => "mixed",
            Self::InitialState => "initial_state",
        }
    }
}

struct ValidatedView {
    view: pwire::PreparedWeightView,
    allocation_name: String,
    memory: &'static str,
    storage_class: ViewStorageClass,
}

struct ValidatedRank {
    rank: u32,
    catalog_version: u32,
    body: pwire::RankBody,
    views: Vec<ValidatedView>,
    view_index: BTreeMap<String, usize>,
    unavailable: Vec<String>,
}

struct RoleTracker {
    has_weights: bool,
    has_tuned: bool,
    has_initial_state: bool,
}

impl RoleTracker {
    fn new() -> Self {
        Self {
            has_weights: false,
            has_tuned: false,
            has_initial_state: false,
        }
    }

    fn record(
        &mut self,
        view_name: &str,
        role: pwire::PayloadRole,
        allow_initial_state: bool,
    ) -> Result<()> {
        match role {
            pwire::PayloadRole::Weights => {
                self.has_weights = true;
                Ok(())
            }
            pwire::PayloadRole::TunedWeights => {
                self.has_tuned = true;
                Ok(())
            }
            pwire::PayloadRole::InitialState => {
                if !allow_initial_state {
                    return Err(invalid(format!(
                        "prepared weight view {view_name:?} overlaps non-weight initial state"
                    )));
                }
                self.has_initial_state = true;
                Ok(())
            }
            _ => Err(invalid(format!(
                "prepared weight view {view_name:?} overlaps non-data payload role {role:?}"
            ))),
        }
    }

    fn finish(self) -> ViewStorageClass {
        if self.has_initial_state {
            ViewStorageClass::InitialState
        } else {
            match (self.has_weights, self.has_tuned) {
                (false, false) => ViewStorageClass::Zero,
                (true, false) => ViewStorageClass::Weights,
                (false, true) => ViewStorageClass::TunedWeights,
                (true, true) => ViewStorageClass::Mixed,
            }
        }
    }
}

fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

fn periodic_range_bounds(
    base: u64,
    count: u64,
    stride: u64,
    width: u64,
    span_start: u64,
    span_end: u64,
) -> Result<Option<(u64, u64)>> {
    if count == 0 || width == 0 || span_start >= span_end {
        return Ok(None);
    }
    let first_end = base
        .checked_add(width)
        .ok_or_else(|| invalid("strided initializer extent overflow"))?;
    if count == 1 {
        return Ok(ranges_overlap(base, first_end, span_start, span_end).then_some((0, 1)));
    }
    if stride < width {
        return Err(invalid(
            "strided initializer stride is smaller than field width",
        ));
    }
    let last_start = (count - 1)
        .checked_mul(stride)
        .and_then(|s| base.checked_add(s))
        .ok_or_else(|| invalid("strided initializer extent overflow"))?;
    let last_end = last_start
        .checked_add(width)
        .ok_or_else(|| invalid("strided initializer extent overflow"))?;
    if span_end <= base || span_start >= last_end {
        return Ok(None);
    }
    let first_idx = if span_start <= base {
        0
    } else {
        let rel = span_start - base;
        let q = rel / stride;
        let rem = rel % stride;
        if rem < width { q } else { q + 1 }
    };
    if first_idx >= count {
        return Ok(None);
    }
    let last_idx = ((span_end - 1 - base) / stride).min(count - 1);
    if first_idx > last_idx {
        return Ok(None);
    }
    Ok(Some((first_idx, last_idx + 1)))
}

fn strided_field_overlaps_range(
    field: &pwire::StridedField,
    record_count: u64,
    run_start: u64,
    run_end: u64,
) -> Result<bool> {
    if record_count == 0 || field.nbytes == 0 || run_start >= run_end {
        return Ok(false);
    }
    let (inner_count, _, inner_dst_stride) = schema::normalize_strided_inner(
        field.nbytes,
        field.inner_count,
        field.inner_source_stride,
        field.inner_destination_stride,
    )
    .ok_or_else(|| invalid("strided initializer has invalid inner geometry"))?;
    let inner_span = if inner_count == 1 {
        field.nbytes
    } else {
        (inner_count - 1)
            .checked_mul(inner_dst_stride)
            .and_then(|s| s.checked_add(field.nbytes))
            .ok_or_else(|| invalid("strided initializer inner extent overflow"))?
    };
    let Some((rec_begin, rec_end)) = periodic_range_bounds(
        field.destination_offset,
        record_count,
        field.destination_stride,
        inner_span,
        run_start,
        run_end,
    )?
    else {
        return Ok(false);
    };
    if inner_count == 1 {
        return Ok(true);
    }
    for rec in rec_begin..rec_end {
        let rec_base = field
            .destination_offset
            .checked_add(
                rec.checked_mul(field.destination_stride)
                    .ok_or_else(|| invalid("strided initializer record offset overflow"))?,
            )
            .ok_or_else(|| invalid("strided initializer record offset overflow"))?;
        if periodic_range_bounds(
            rec_base,
            inner_count,
            inner_dst_stride,
            field.nbytes,
            run_start,
            run_end,
        )?
        .is_some()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn validate_rank_catalog(
    rank_body: &pwire::RankBody,
    allow_initial_state: bool,
    needed_payloads: &mut BTreeSet<Vec<u8>>,
) -> Result<ValidatedRank> {
    let catalog = prepared_weights::catalog(rank_body)?.ok_or_else(|| {
        invalid(format!(
            "rank {} does not carry a PreparedWeightCatalog",
            rank_body.rank
        ))
    })?;
    if catalog.version != PREPARED_CATALOG_VERSION {
        return Err(invalid(format!(
            "unsupported prepared weight catalog version {} on rank {}",
            catalog.version, rank_body.rank
        )));
    }

    let mut seen_names = BTreeSet::<&str>::new();
    for view in &catalog.views {
        if view.name.is_empty() || !seen_names.insert(view.name.as_str()) {
            return Err(invalid(format!(
                "duplicate or empty prepared weight view name {:?}",
                view.name
            )));
        }
    }
    let mut unavailable = Vec::with_capacity(catalog.unavailable.len());
    for name in &catalog.unavailable {
        if name.is_empty() {
            return Err(invalid("unavailable prepared weight name is empty"));
        }
        if !seen_names.insert(name.as_str()) {
            return Err(invalid(format!(
                "prepared weight name {name:?} is duplicated or appears in both views and unavailable"
            )));
        }
        unavailable.push(name.clone());
    }

    // Index plain and strided initializers by allocation name.
    let mut plain_by_alloc: BTreeMap<&str, Vec<(&pwire::Initializer, pwire::PayloadRole, u64, u64)>> =
        BTreeMap::new();
    for init in &rank_body.initializers {
        let Some(source) = init.source.as_ref() else {
            continue;
        };
        let slice = source
            .slice
            .as_ref()
            .ok_or_else(|| invalid("rank initializer has no payload slice"))?;
        if slice.nbytes == 0 {
            continue;
        }
        let role = schema::role_of(source)?;
        let start = init.destination_offset;
        let end = start
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("rank initializer extent overflow"))?;
        plain_by_alloc
            .entry(init.allocation.as_str())
            .or_default()
            .push((init, role, start, end));
    }

    let mut strided_by_alloc: BTreeMap<
        &str,
        Vec<(&pwire::StridedInitializer, &pwire::StridedField, pwire::PayloadRole)>,
    > = BTreeMap::new();
    for strided in &rank_body.strided_initializers {
        if strided.record_count == 0 {
            continue;
        }
        let source = strided
            .source
            .as_ref()
            .ok_or_else(|| invalid("strided initializer has no source"))?;
        let role = schema::role_of(source)?;
        for field in &strided.fields {
            if field.nbytes == 0 {
                continue;
            }
            strided_by_alloc
                .entry(field.allocation.as_str())
                .or_default()
                .push((strided, field, role));
        }
    }

    let mut views = Vec::with_capacity(catalog.views.len());
    let mut view_index = BTreeMap::new();
    for view in &catalog.views {
        let expected_width = dtype_width(&view.dtype).ok_or_else(|| {
            invalid(format!(
                "prepared weight view {:?} has unsupported dtype {:?}",
                view.name, view.dtype
            ))
        })?;
        if view.element_bytes != expected_width {
            return Err(invalid(format!(
                "prepared weight view {:?} element_bytes {} disagrees with dtype {:?} width {}",
                view.name, view.element_bytes, view.dtype, expected_width
            )));
        }

        let alloc = rank_body
            .allocations
            .get(view.allocation as usize)
            .ok_or_else(|| {
                invalid(format!(
                    "prepared weight view {:?} references absent allocation {}",
                    view.name, view.allocation
                ))
            })?;
        if alloc.sizing.is_some() {
            return Err(invalid(format!(
                "prepared weight view {:?} references runtime-sized allocation {:?}",
                view.name, alloc.name
            )));
        }
        let mem = memory_name(alloc.memory)?;
        if mem == "peer" {
            return Err(invalid(format!(
                "prepared weight view {:?} references peer allocation {:?}",
                view.name, alloc.name
            )));
        }
        let view_end = view
            .offset
            .checked_add(view.nbytes)
            .ok_or_else(|| invalid("prepared weight view offset overflow"))?;
        if view_end > alloc.nbytes {
            return Err(invalid(format!(
                "prepared weight view {:?} exceeds allocation {:?}",
                view.name, alloc.name
            )));
        }

        let runs = weight_payload::occupied_runs_for_layout(
            &view.name,
            u64::from(view.element_bytes),
            &view.shape,
            &view.stride,
        )?;
        for &(rel_start, rel_end) in &runs {
            if rel_end > view.nbytes {
                return Err(invalid(format!(
                    "prepared weight view {:?} occupied range exceeds declared nbytes",
                    view.name
                )));
            }
            let abs_start = view
                .offset
                .checked_add(rel_start)
                .ok_or_else(|| invalid("prepared weight view run offset overflow"))?;
            let abs_end = view
                .offset
                .checked_add(rel_end)
                .ok_or_else(|| invalid("prepared weight view run offset overflow"))?;

            for reloc in &alloc.relocations {
                let width = relocation_width(reloc.kind)?;
                let reloc_end = reloc
                    .offset
                    .checked_add(width)
                    .ok_or_else(|| invalid("allocation relocation offset overflow"))?;
                if ranges_overlap(abs_start, abs_end, reloc.offset, reloc_end) {
                    return Err(invalid(format!(
                        "prepared weight view {:?} overlaps driver relocation at offset {}",
                        view.name, reloc.offset
                    )));
                }
            }
        }

        let mut roles = RoleTracker::new();
        if let Some(inits) = plain_by_alloc.get(alloc.name.as_str()) {
            for &(init, role, init_start, init_end) in inits {
                if !ranges_overlap(view.offset, view_end, init_start, init_end) {
                    continue;
                }
                let mut touched_occupied = false;
                for &(rel_start, rel_end) in &runs {
                    let abs_start = view.offset + rel_start;
                    let abs_end = view.offset + rel_end;
                    if ranges_overlap(abs_start, abs_end, init_start, init_end) {
                        touched_occupied = true;
                        break;
                    }
                }
                if touched_occupied {
                    roles.record(&view.name, role, allow_initial_state)?;
                }
                if let Some(slice) = init.source.as_ref().and_then(|s| s.slice.as_ref()) {
                    if touched_occupied || is_weight_role(role) || allow_initial_state {
                        needed_payloads.insert(slice.payload_id.clone());
                    }
                }
            }
        }
        if let Some(strideds) = strided_by_alloc.get(alloc.name.as_str()) {
            for &(strided, field, role) in strideds {
                if !strided_field_overlaps_range(
                    field,
                    strided.record_count,
                    view.offset,
                    view_end,
                )? {
                    continue;
                }
                let mut touched_occupied = false;
                for &(rel_start, rel_end) in &runs {
                    let abs_start = view.offset + rel_start;
                    let abs_end = view.offset + rel_end;
                    if strided_field_overlaps_range(
                        field,
                        strided.record_count,
                        abs_start,
                        abs_end,
                    )? {
                        touched_occupied = true;
                        break;
                    }
                }
                if touched_occupied {
                    roles.record(&view.name, role, allow_initial_state)?;
                }
                if let Some(slice) = strided.source.as_ref().and_then(|s| s.slice.as_ref()) {
                    if touched_occupied || is_weight_role(role) || allow_initial_state {
                        needed_payloads.insert(slice.payload_id.clone());
                    }
                }
            }
        }

        let idx = views.len();
        view_index.insert(view.name.clone(), idx);
        views.push(ValidatedView {
            view: view.clone(),
            allocation_name: alloc.name.clone(),
            memory: mem,
            storage_class: roles.finish(),
        });
    }

    Ok(ValidatedRank {
        rank: rank_body.rank,
        catalog_version: catalog.version,
        body: rank_body.clone(),
        views,
        view_index,
        unavailable,
    })
}

fn read_span_into(
    rank: &pwire::RankBody,
    payloads: &reader::PayloadFiles,
    allocation_index: usize,
    span_offset: u64,
    allow_initial_state: bool,
    dst: &mut [u8],
) -> Result<()> {
    let alloc = rank.allocations.get(allocation_index).ok_or_else(|| {
        invalid(format!(
            "allocation index {allocation_index} is out of bounds"
        ))
    })?;
    let span_len = dst.len() as u64;
    let span_end = span_offset
        .checked_add(span_len)
        .ok_or_else(|| invalid("read span offset overflow"))?;
    if span_end > alloc.nbytes {
        return Err(invalid(format!(
            "read span [{span_offset}, {span_end}) exceeds allocation {:?} ({} bytes)",
            alloc.name, alloc.nbytes
        )));
    }
    dst.fill(0);
    if dst.is_empty() {
        return Ok(());
    }

    for init in &rank.initializers {
        if init.allocation != alloc.name {
            continue;
        }
        let Some(source) = init.source.as_ref() else {
            continue;
        };
        let role = schema::role_of(source)?;
        if !is_weight_role(role)
            && !(allow_initial_state && role == pwire::PayloadRole::InitialState)
        {
            continue;
        }
        let Some(slice) = source.slice.as_ref() else {
            continue;
        };
        if slice.nbytes == 0 {
            continue;
        }
        let init_start = init.destination_offset;
        let init_end = init_start
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("initializer extent overflow"))?;
        let lo = span_offset.max(init_start);
        let hi = span_end.min(init_end);
        if lo >= hi {
            continue;
        }
        let payload_slice = payloads.slice(slice)?;
        let src_rel = lo - init_start;
        let dst_rel = (lo - span_offset) as usize;
        let copy_len = (hi - lo) as usize;
        payload_slice.read_at(src_rel, &mut dst[dst_rel..dst_rel + copy_len])?;
    }

    for strided in &rank.strided_initializers {
        if strided.record_count == 0 {
            continue;
        }
        let Some(source) = strided.source.as_ref() else {
            continue;
        };
        let role = schema::role_of(source)?;
        if !is_weight_role(role)
            && !(allow_initial_state && role == pwire::PayloadRole::InitialState)
        {
            continue;
        }
        let Some(slice) = source.slice.as_ref() else {
            continue;
        };
        let payload_slice = payloads.slice(slice)?;
        for field in &strided.fields {
            if field.allocation != alloc.name || field.nbytes == 0 {
                continue;
            }
            let (inner_count, inner_src_stride, inner_dst_stride) =
                schema::normalize_strided_inner(
                    field.nbytes,
                    field.inner_count,
                    field.inner_source_stride,
                    field.inner_destination_stride,
                )
                .ok_or_else(|| invalid("strided initializer has invalid inner geometry"))?;
            let inner_span = if inner_count == 1 {
                field.nbytes
            } else {
                (inner_count - 1)
                    .checked_mul(inner_dst_stride)
                    .and_then(|s| s.checked_add(field.nbytes))
                    .ok_or_else(|| invalid("strided initializer inner extent overflow"))?
            };
            let Some((rec_begin, rec_end)) = periodic_range_bounds(
                field.destination_offset,
                strided.record_count,
                field.destination_stride,
                inner_span,
                span_offset,
                span_end,
            )?
            else {
                continue;
            };
            for rec in rec_begin..rec_end {
                let rec_dst_base = field
                    .destination_offset
                    .checked_add(
                        rec.checked_mul(field.destination_stride)
                            .ok_or_else(|| invalid("strided destination offset overflow"))?,
                    )
                    .ok_or_else(|| invalid("strided destination offset overflow"))?;
                let rec_src_base = rec
                    .checked_mul(strided.record_stride)
                    .and_then(|s| s.checked_add(field.source_offset))
                    .ok_or_else(|| invalid("strided source offset overflow"))?;
                let Some((in_begin, in_end)) = periodic_range_bounds(
                    rec_dst_base,
                    inner_count,
                    inner_dst_stride,
                    field.nbytes,
                    span_offset,
                    span_end,
                )?
                else {
                    continue;
                };
                for inner in in_begin..in_end {
                    let piece_dst_start = rec_dst_base
                        .checked_add(
                            inner
                                .checked_mul(inner_dst_stride)
                                .ok_or_else(|| invalid("strided inner dst offset overflow"))?,
                        )
                        .ok_or_else(|| invalid("strided inner dst offset overflow"))?;
                    let piece_dst_end = piece_dst_start
                        .checked_add(field.nbytes)
                        .ok_or_else(|| invalid("strided inner dst end overflow"))?;
                    let lo = span_offset.max(piece_dst_start);
                    let hi = span_end.min(piece_dst_end);
                    if lo >= hi {
                        continue;
                    }
                    let piece_src_start = rec_src_base
                        .checked_add(
                            inner
                                .checked_mul(inner_src_stride)
                                .ok_or_else(|| invalid("strided inner src offset overflow"))?,
                        )
                        .ok_or_else(|| invalid("strided inner src offset overflow"))?;
                    let src_rel = piece_src_start
                        .checked_add(lo - piece_dst_start)
                        .ok_or_else(|| invalid("strided source read offset overflow"))?;
                    let dst_rel = (lo - span_offset) as usize;
                    let copy_len = (hi - lo) as usize;
                    payload_slice.read_at(src_rel, &mut dst[dst_rel..dst_rel + copy_len])?;
                }
            }
        }
    }

    Ok(())
}

fn resolve_source_path(
    source: &str,
    cache_dir: Option<&Path>,
) -> Result<(PathBuf, Option<cache::Entry>)> {
    let direct = PathBuf::from(source);
    if direct.exists() {
        return Ok((direct, None));
    }
    let Some(cache_dir) = cache_dir else {
        return Err(invalid(format!("core path does not exist: {source}")));
    };
    let root = cache::Root::open(cache_dir)?;
    let (model, version) = match source.rsplit_once('@') {
        Some((m, v)) if !m.is_empty() && !v.is_empty() => (m, Some(v)),
        _ => (source, None),
    };
    let key = cache::model_key(model)?;
    let entry = match version {
        Some(ver) => root.entry(&key, ver)?,
        None => root.resolve(&key)?.ok_or_else(|| {
            invalid(format!(
                "core {source:?} was not found on disk or in local model cache {}",
                cache_dir.display()
            ))
        })?,
    };
    let primary = root.primary(&entry)?;
    Ok((primary, Some(entry)))
}

fn select_deployment_index(
    catalog: &protection::VerifiedCore,
    deployment_id: Option<&str>,
    tensor_parallel: Option<u32>,
) -> Result<usize> {
    let count = catalog.deployment_count();
    if count == 0 {
        return Err(invalid("signed core contains no deployments"));
    }
    let mut descriptors = Vec::with_capacity(count);
    for index in 0..count {
        let body = catalog.deployment_body(index)?;
        descriptors.push((index, body.deployment_id, body.tensor_parallel));
    }
    if let Some(requested_id) = deployment_id {
        let Some((index, tp)) = descriptors
            .iter()
            .find(|(_, id, _)| id == requested_id)
            .map(|(index, _, tp)| (*index, *tp))
        else {
            let available: Vec<String> = descriptors
                .iter()
                .map(|(_, id, tp)| format!("{id} (tp={tp})"))
                .collect();
            return Err(invalid(format!(
                "deployment {requested_id:?} not found in core; available: {}",
                available.join(", ")
            )));
        };
        if let Some(requested_tp) = tensor_parallel
            && requested_tp != tp
        {
            return Err(invalid(format!(
                "deployment {requested_id:?} has tensor_parallel={tp}, disagreeing with requested --tensor-parallel {requested_tp}"
            )));
        }
        return Ok(index);
    }
    if let Some(requested_tp) = tensor_parallel {
        let matches: Vec<_> = descriptors
            .iter()
            .filter(|(_, _, tp)| *tp == requested_tp)
            .collect();
        return match matches.as_slice() {
            [(index, _, _)] => Ok(*index),
            [] => {
                let available: Vec<String> = descriptors
                    .iter()
                    .map(|(_, id, tp)| format!("{id} (tp={tp})"))
                    .collect();
                Err(invalid(format!(
                    "no deployment matches tensor_parallel={requested_tp}; available: {}",
                    available.join(", ")
                )))
            }
            many => {
                let available: Vec<String> = many
                    .iter()
                    .map(|(_, id, tp)| format!("{id} (tp={tp})"))
                    .collect();
                Err(invalid(format!(
                    "multiple deployments match tensor_parallel={requested_tp}; pass --deployment to select one of: {}",
                    available.join(", ")
                )))
            }
        };
    }
    if descriptors.len() == 1 {
        return Ok(0);
    }
    let available: Vec<String> = descriptors
        .iter()
        .map(|(_, id, tp)| format!("{id} (tp={tp})"))
        .collect();
    Err(invalid(format!(
        "core contains {} deployments; pass --deployment or --tensor-parallel to select one of: {}",
        descriptors.len(),
        available.join(", ")
    )))
}

struct PreparedCoreInner {
    source_path: PathBuf,
    verified: protection::VerifiedCore,
    deployment: pwire::DeploymentBody,
    preparation: Option<rwire::PreparationManifest>,
    ranks: BTreeMap<u32, ValidatedRank>,
    payloads: Option<reader::PayloadFiles>,
    allow_initial_state: bool,
    _entry: Option<cache::Entry>,
}

impl PreparedCoreInner {
    #[allow(clippy::too_many_arguments)]
    fn open(
        source: &str,
        profiles: &str,
        cache_dir: Option<&Path>,
        deployment: Option<&str>,
        tensor_parallel: Option<u32>,
        rank: Option<u32>,
        verify_payloads: bool,
        allow_initial_state: bool,
        load_payloads: bool,
    ) -> Result<Self> {
        let (path, entry) = resolve_source_path(source, cache_dir)?;
        if conversion::form(&path)?.is_none() {
            return Err(invalid(
                "legacy core format is unsupported for prepared-weight import; export a payload-format core",
            ));
        }
        let metadata = reader::Metadata::open(&path)?;
        let publishers = super::conversion::payload_publishers(profiles)?;
        let catalog = protection::verify_metadata(
            &metadata,
            &publishers,
            protection::Selection::Catalog,
        )?;
        let deployment_index = select_deployment_index(&catalog, deployment, tensor_parallel)?;
        let verified = protection::verify_metadata(
            &metadata,
            &publishers,
            protection::Selection::Deployment {
                deployment: deployment_index,
                rank,
            },
        )?;
        let deployment_body = verified
            .deployment()
            .ok_or_else(|| invalid("verified core is missing its selected deployment"))?
            .clone();
        #[allow(deprecated)]
        let preparation = resolve_preparation(
            deployment_body.preparation.as_ref(),
            deployment_body.rebuild.as_ref(),
        )?
        .map(|cow| cow.into_owned());

        let mut needed_payloads = BTreeSet::<Vec<u8>>::new();
        for asset in &verified.core().assets {
            let slice = asset
                .payload
                .as_ref()
                .and_then(|u| u.slice.as_ref())
                .ok_or_else(|| invalid("frontend asset has no payload slice"))?;
            verified.catalog().check_slice(slice)?;
            needed_payloads.insert(slice.payload_id.clone());
        }

        let mut ranks = BTreeMap::new();
        for rank_body in verified.ranks() {
            let validated =
                validate_rank_catalog(rank_body, allow_initial_state, &mut needed_payloads)?;
            ranks.insert(rank_body.rank, validated);
        }

        let payloads = if load_payloads {
            let files = metadata.payloads(
                verified.catalog(),
                needed_payloads.iter().map(Vec::as_slice),
            )?;
            if verify_payloads {
                files.verify()?;
            }
            Some(files)
        } else {
            None
        };

        Ok(Self {
            source_path: path,
            verified,
            deployment: deployment_body,
            preparation,
            ranks,
            payloads,
            allow_initial_state,
            _entry: entry,
        })
    }

    fn require_payloads(&self) -> Result<&reader::PayloadFiles> {
        self.payloads.as_ref().ok_or_else(|| {
            invalid("prepared core was opened metadata-only without payload handles")
        })
    }

    fn rank_entry(&self, rank: u32) -> Result<&ValidatedRank> {
        self.ranks
            .get(&rank)
            .ok_or_else(|| invalid(format!("rank {rank} is not loaded in this prepared core")))
    }

    fn view_entry(&self, rank: u32, name: &str) -> Result<(&ValidatedRank, &ValidatedView)> {
        let rank_entry = self.rank_entry(rank)?;
        let idx = *rank_entry.view_index.get(name).ok_or_else(|| {
            if rank_entry.unavailable.iter().any(|u| u == name) {
                invalid(format!(
                    "prepared weight view {name:?} on rank {rank} is marked unavailable"
                ))
            } else {
                invalid(format!(
                    "prepared weight view {name:?} is absent from rank {rank}"
                ))
            }
        })?;
        Ok((rank_entry, &rank_entry.views[idx]))
    }

    fn read_view_into(&self, rank: u32, name: &str, dst: &mut [u8]) -> Result<usize> {
        let payloads = self.require_payloads()?;
        let (rank_entry, view_entry) = self.view_entry(rank, name)?;
        let expected = usize::try_from(view_entry.view.nbytes)
            .map_err(|_| invalid("prepared weight view exceeds host memory size"))?;
        if dst.len() != expected {
            return Err(invalid(format!(
                "destination buffer length {} does not match view {:?} nbytes {}",
                dst.len(),
                name,
                expected
            )));
        }
        read_span_into(
            &rank_entry.body,
            payloads,
            view_entry.view.allocation as usize,
            view_entry.view.offset,
            self.allow_initial_state,
            dst,
        )?;
        Ok(expected)
    }

    fn read_allocation_span_into(
        &self,
        rank: u32,
        allocation: usize,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize> {
        let payloads = self.require_payloads()?;
        let rank_entry = self.rank_entry(rank)?;
        read_span_into(
            &rank_entry.body,
            payloads,
            allocation,
            offset,
            self.allow_initial_state,
            dst,
        )?;
        Ok(dst.len())
    }

    fn read_asset(&self, name: &str) -> Result<Vec<u8>> {
        let payloads = self.require_payloads()?;
        let asset = self
            .verified
            .core()
            .assets
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| invalid(format!("frontend asset {name:?} is absent from core")))?;
        let slice = asset
            .payload
            .as_ref()
            .and_then(|u| u.slice.as_ref())
            .ok_or_else(|| invalid(format!("frontend asset {name:?} has no payload slice")))?;
        let length = usize::try_from(slice.nbytes)
            .map_err(|_| invalid("frontend asset exceeds host memory size"))?;
        let mut bytes = vec![0u8; length];
        payloads.slice(slice)?.read_at(0, &mut bytes)?;
        let actual = protection::sha256(&bytes);
        if actual.as_slice() != asset.sha256.as_slice() {
            return Err(invalid(format!(
                "frontend asset {name:?} SHA-256 mismatch"
            )));
        }
        Ok(bytes)
    }

    fn validate_preparation(
        &self,
        manifest_json: &str,
        world_size: usize,
        architecture: &[i32],
    ) -> Result<()> {
        let value: Value = serde_json::from_str(manifest_json)?;
        let expected: rwire::PreparationManifest =
            super::binding::message("PreparationManifest", &value)?;
        validate_preparation_manifest(&expected)?;
        if self.deployment.tensor_parallel as usize != world_size {
            return Err(invalid(format!(
                "source deployment has tensor_parallel={}, cannot rebuild for world_size={world_size}",
                self.deployment.tensor_parallel
            )));
        }
        if self.deployment.architecture != architecture {
            return Err(invalid(format!(
                "source deployment targets architecture {:?}, cannot rebuild on {:?}",
                self.deployment.architecture, architecture
            )));
        }
        let previous = self.preparation.as_ref().ok_or_else(|| {
            invalid("source deployment has no PreparationManifest; cannot verify rebuild compatibility")
        })?;
        if !compatible_for_weight_reuse(previous, &expected) {
            return Err(invalid(
                "target rebuild parameters disagree with the source core's recipe, checkpoint provenance, or target/draft weight preparation semantics",
            ));
        }
        Ok(())
    }

    fn metadata_json(&self) -> Value {
        let core = self.verified.core();
        let publisher = core.publisher.as_ref().map(|p| {
            json!({
                "namespace": p.namespace,
                "official_source": p.official_source,
                "development": p.development,
                "license_name": p.license_name,
                "license_link": p.license_link,
                "ranks": p.ranks,
            })
        });
        let assets: Vec<Value> = core
            .assets
            .iter()
            .map(|asset| {
                let nbytes = asset
                    .payload
                    .as_ref()
                    .and_then(|u| u.slice.as_ref())
                    .map_or(0, |s| s.nbytes);
                let sha256_hex = asset
                    .sha256
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                json!({
                    "name": asset.name,
                    "nbytes": nbytes,
                    "sha256": sha256_hex,
                })
            })
            .collect();
        let contract = self.deployment.contract.as_ref().map(|c| {
            json!({
                "model_id": c.model_id,
                "identity": c.identity,
                "max_sequence_tokens": c.max_sequence_tokens,
                "prefill_chunk_size": c.prefill_chunk_size,
                "pages": c.pages,
                "state_rows": c.state_rows,
                "snapshots": c.snapshots,
                "page_tokens": c.page_tokens,
                "speculative_widths": c.speculative_widths,
                "speculative_fixed_width": c.speculative_fixed_width,
                "max_new_tokens": c.max_new_tokens,
                "max_active": c.max_active,
                "served_names": c.served_names,
                "reserve_bytes": c.reserve_bytes,
                "queue_capacity": c.queue_capacity,
                "frontend_workers": c.frontend_workers,
                "max_body_bytes": c.max_body_bytes,
                "speculative_token_capacity": c.speculative_token_capacity,
                "decode_weight_bytes": c.decode_weight_bytes,
            })
        });
        let frontend = core.frontend.as_ref().map(|f| serde_json::to_value(f).unwrap_or(Value::Null));
        let sampling_defaults = core
            .sampling_defaults
            .as_ref()
            .map(|s| serde_json::to_value(s).unwrap_or(Value::Null));
        let engram = self.deployment.engram.as_ref().map(|e| {
            json!({
                "pad_token_id": e.pad_token_id,
                "compressed_vocabulary": e.compressed_vocabulary,
                "tables": e.tables.len(),
            })
        });
        let ranks: Vec<Value> = self
            .ranks
            .values()
            .map(|rank_entry| {
                let views: Vec<Value> = rank_entry
                    .views
                    .iter()
                    .map(|entry| {
                        let v = &entry.view;
                        let packing = v.packing.as_ref().map(|p| {
                            json!({
                                "format": p.format,
                                "block_size": p.block_size,
                                "group_size": p.group_size,
                                "scale_atom_rows": p.scale_atom_rows,
                                "tile_order": p.tile_order,
                                "row_rotation": p.row_rotation,
                                "locality_tile": p.locality_tile,
                            })
                        });
                        let sources: Vec<Value> = v
                            .sources
                            .iter()
                            .map(|s| {
                                json!({
                                    "tensor": s.tensor,
                                    "ranges": s.ranges.iter().map(|r| [r.begin, r.end]).collect::<Vec<_>>(),
                                    "concatenation_axis": s.concatenation_axis,
                                    "piece_encoding": s.piece_encoding,
                                    "pieces": s.pieces.iter().map(|p| json!({
                                        "source_offset": p.source_offset,
                                        "destination_offset": p.destination_offset,
                                        "contiguous_bytes": p.contiguous_bytes,
                                        "extents": p.extents,
                                        "source_strides": p.source_strides,
                                        "destination_strides": p.destination_strides,
                                    })).collect::<Vec<_>>(),
                                })
                            })
                            .collect();
                        let padding: Vec<Value> = v
                            .padding
                            .iter()
                            .map(|p| {
                                let fill_hex: String =
                                    p.fill.iter().map(|b| format!("{b:02x}")).collect();
                                json!({
                                    "offset": p.offset,
                                    "nbytes": p.nbytes,
                                    "fill_hex": fill_hex,
                                })
                            })
                            .collect();
                        json!({
                            "name": v.name,
                            "group": v.group,
                            "dtype": v.dtype,
                            "element_bytes": v.element_bytes,
                            "shape": v.shape,
                            "stride": v.stride,
                            "layout_type": v.layout_type,
                            "allocation": v.allocation,
                            "allocation_name": entry.allocation_name,
                            "memory": entry.memory,
                            "offset": v.offset,
                            "nbytes": v.nbytes,
                            "storage_class": entry.storage_class.as_str(),
                            "packing": packing,
                            "sources": sources,
                            "padding": padding,
                            "statistics_domain": v.statistics_domain,
                        })
                    })
                    .collect();
                let external_extents: Vec<Value> = rank_entry
                    .body
                    .external_extents
                    .iter()
                    .map(|ext| {
                        json!({
                            "channel": ext.channel,
                            "segments": ext.segments.len(),
                        })
                    })
                    .collect();
                json!({
                    "rank": rank_entry.rank,
                    "version": rank_entry.catalog_version,
                    "views": views,
                    "unavailable": rank_entry.unavailable,
                    "external_extents": external_extents,
                })
            })
            .collect();

        json!({
            "source_path": self.source_path.display().to_string(),
            "core_id": PayloadId::from_bytes(self.verified.core_id()).to_hex(),
            "model_identity": core.model_identity,
            "hardware_identity": core.hardware_identity,
            "publisher": publisher,
            "deployment_id": self.deployment.deployment_id,
            "tensor_parallel": self.deployment.tensor_parallel,
            "architecture": self.deployment.architecture,
            "preparation": self.preparation.as_ref().map(preparation_json),
            "serving_contract": contract,
            "frontend": frontend,
            "sampling_defaults": sampling_defaults,
            "engram": engram,
            "assets": assets,
            "ranks": ranks,
        })
    }
}

#[pyclass(module = "flare_heliopause")]
pub(crate) struct NativePreparedCore {
    inner: Option<PreparedCoreInner>,
}

impl NativePreparedCore {
    fn active(&self) -> PyResult<&PreparedCoreInner> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("prepared core handle has been closed"))
    }
}

#[pymethods]
impl NativePreparedCore {
    fn metadata(&self) -> PyResult<String> {
        let inner = self.active()?;
        serde_json::to_string(&inner.metadata_json())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn read_view<'py>(&self, py: Python<'py>, rank: u32, name: String) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.active()?;
        let bytes = py
            .detach(|| -> Result<Vec<u8>> {
                let (_, view_entry) = inner.view_entry(rank, &name)?;
                let len = usize::try_from(view_entry.view.nbytes)
                    .map_err(|_| invalid("prepared weight view exceeds host memory size"))?;
                let mut buffer = vec![0u8; len];
                inner.read_view_into(rank, &name, &mut buffer)?;
                Ok(buffer)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn read_view_into(
        &self,
        py: Python<'_>,
        rank: u32,
        name: String,
        buffer: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let inner = self.active()?;
        let py_buf = PyBuffer::<u8>::get(buffer)?;
        if py_buf.readonly() {
            return Err(PyValueError::new_err(
                "destination buffer must be writable",
            ));
        }
        if !py_buf.is_c_contiguous() || py_buf.item_size() != 1 {
            return Err(PyValueError::new_err(
                "destination buffer must be a contiguous byte buffer",
            ));
        }
        let len = py_buf.len_bytes();
        let ptr = py_buf.buf_ptr() as usize;
        // SAFETY: `py_buf` holds an active PEP 3118 writable buffer export across the
        // `py.detach` call, preventing resizing or deallocation of the backing storage.
        // The caller owns the freshly allocated destination buffer exclusively.
        let written = py
            .detach(|| {
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) };
                inner.read_view_into(rank, &name, slice)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        drop(py_buf);
        Ok(written)
    }

    fn read_allocation_span<'py>(
        &self,
        py: Python<'py>,
        rank: u32,
        allocation: usize,
        offset: u64,
        nbytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.active()?;
        let bytes = py
            .detach(|| -> Result<Vec<u8>> {
                let mut buffer = vec![0u8; nbytes];
                inner.read_allocation_span_into(rank, allocation, offset, &mut buffer)?;
                Ok(buffer)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn read_allocation_span_into(
        &self,
        py: Python<'_>,
        rank: u32,
        allocation: usize,
        offset: u64,
        buffer: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let inner = self.active()?;
        let py_buf = PyBuffer::<u8>::get(buffer)?;
        if py_buf.readonly() {
            return Err(PyValueError::new_err(
                "destination buffer must be writable",
            ));
        }
        if !py_buf.is_c_contiguous() || py_buf.item_size() != 1 {
            return Err(PyValueError::new_err(
                "destination buffer must be a contiguous byte buffer",
            ));
        }
        let len = py_buf.len_bytes();
        let ptr = py_buf.buf_ptr() as usize;
        // SAFETY: `py_buf` pins the writable PEP 3118 buffer export for the duration of
        // `py.detach`, preventing reallocation or free while Rust writes exact bytes.
        let written = py
            .detach(|| {
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) };
                inner.read_allocation_span_into(rank, allocation, offset, slice)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        drop(py_buf);
        Ok(written)
    }

    fn read_asset<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.active()?;
        let bytes = py
            .detach(|| inner.read_asset(&name))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn validate_preparation(
        &self,
        manifest: &str,
        world_size: usize,
        architecture: Vec<i32>,
    ) -> PyResult<()> {
        let inner = self.active()?;
        inner
            .validate_preparation(manifest, world_size, &architecture)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn close(&mut self) {
        self.inner = None;
    }
}

#[pyfunction]
#[pyo3(signature = (source, profiles, *, cache=None, deployment=None, tensor_parallel=None, rank=None, verify_payloads=true, allow_initial_state=false, load_payloads=true))]
#[allow(clippy::too_many_arguments)]
fn export_open_prepared_core(
    py: Python<'_>,
    source: String,
    profiles: String,
    cache: Option<String>,
    deployment: Option<String>,
    tensor_parallel: Option<u32>,
    rank: Option<u32>,
    verify_payloads: bool,
    allow_initial_state: bool,
    load_payloads: bool,
) -> PyResult<NativePreparedCore> {
    let inner = py
        .detach(|| {
            PreparedCoreInner::open(
                &source,
                &profiles,
                cache.as_deref().map(Path::new),
                deployment.as_deref(),
                tensor_parallel,
                rank,
                verify_payloads,
                allow_initial_state,
                load_payloads,
            )
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(NativePreparedCore { inner: Some(inner) })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativePreparedCore>()?;
    module.add_function(wrap_pyfunction!(export_open_prepared_core, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_core::core::export as payload_export;
    use ring::signature::{Ed25519KeyPair, KeyPair as _};

    fn test_signer() -> (Ed25519KeyPair, String, [u8; 32]) {
        let seed = [0x42u8; 32];
        let key = Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pub_bytes: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let profiles = serde_json::json!([{
            "name": "Test Publisher",
            "namespace": "test-org",
            "public_key": pub_bytes.to_vec(),
            "development": false,
        }])
        .to_string();
        (key, profiles, pub_bytes)
    }

    fn write_test_core(
        dir: &Path,
        key: &Ed25519KeyPair,
        pub_bytes: [u8; 32],
        deployments: Vec<(pwire::DeploymentBody, Vec<(pwire::RankBody, Vec<(pwire::PayloadRole, String, Vec<u8>)>)>)>,
        frontend_assets: Vec<(&str, Vec<u8>)>,
    ) {
        let scratch = tempfile::tempdir().unwrap();
        let mut file_counter = 0usize;
        let mut pin_bytes = |bytes: &[u8]| -> (PayloadId, payload_export::PayloadSource) {
            let path = scratch.path().join(format!("blob-{file_counter}.bin"));
            file_counter += 1;
            std::fs::write(&path, bytes).unwrap();
            let id = PayloadId::of(bytes);
            let source = payload_export::pin_file(&path, bytes.len() as u64).unwrap().into();
            (id, source)
        };

        let mut core_payloads = Vec::new();
        let mut core_assets = Vec::new();
        let mut seen_core = BTreeSet::new();
        for (name, bytes) in frontend_assets {
            let (id, source) = pin_bytes(&bytes);
            let nbytes = bytes.len() as u64;
            if seen_core.insert(id) {
                core_payloads.push(payload_export::PublishPayload {
                    role: pwire::PayloadRole::Frontend,
                    relative: String::new(),
                    source,
                    id,
                    tensor: Some(format!("frontend.{name}")),
                });
            }
            core_assets.push(pwire::FrontendAsset {
                name: name.to_string(),
                payload: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes,
                    }),
                    role: pwire::PayloadRole::Frontend as i32,
                }),
                sha256: id.as_bytes().to_vec(),
            });
        }

        let graph_path = scratch.path().join("graph.bin");
        std::fs::write(&graph_path, b"dummy-graph").unwrap();

        let mut publish_deployments = Vec::new();
        for (dep_body, rank_specs) in deployments {
            let mut publish_ranks = Vec::new();
            for (mut rank_body, rank_blobs) in rank_specs {
                if rank_body.graphs.is_empty() {
                    rank_body.graphs.push(pwire::Graph {
                        name: "decode".into(),
                        flags: 0,
                        resource: 0,
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    });
                }
                let mut rank_payloads = Vec::new();
                for (role, relative, bytes) in rank_blobs {
                    let (id, source) = pin_bytes(&bytes);
                    rank_payloads.push(payload_export::PublishPayload {
                        role,
                        relative,
                        source,
                        id,
                        tensor: None,
                    });
                }
                publish_ranks.push(payload_export::PublishRank {
                    body: rank_body,
                    payloads: rank_payloads,
                    resources: vec![payload_export::PublishResource {
                        kind: pwire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 11,
                    }],
                });
            }
            publish_deployments.push(payload_export::PublishDeployment {
                body: dep_body,
                payloads: vec![],
                ranks: publish_ranks,
            });
        }

        let core_id = [0x11u8; 32];
        let request = payload_export::PublishRequest {
            core: pwire::CoreBody {
                format_version: 2,
                core_id: core_id.to_vec(),
                model_identity: "test-org/toy-model".into(),
                hardware_identity: "NVIDIA RTX".into(),
                publisher: Some(pwire::PublisherMetadata {
                    namespace: "test-org".into(),
                    official_source: "https://huggingface.co/test-org/toy-model".into(),
                    development: false,
                    license_name: "Apache-2.0".into(),
                    license_link: "https://apache.org/licenses/LICENSE-2.0".into(),
                    ranks: 1,
                }),
                frontend: Some(rwire::FrontendSettings::default()),
                sampling_defaults: Some(rwire::DefaultSamplingParameters {
                    temperature: Some(1.0),
                    top_p: Some(1.0),
                    top_k: Some(0),
                    seed: Some(0),
                    min_p: Some(0.0),
                    repetition_penalty: Some(1.0),
                    presence_penalty: Some(0.0),
                    frequency_penalty: Some(0.0),
                    ranges: None,
                }),
                payloads: vec![],
                assets: core_assets,
                deployments: vec![],
            },
            payloads: core_payloads,
            deployments: publish_deployments,
            core_id,
            public_key: pub_bytes,
            accepted: "test-org".into(),
            no_weights: false,
        };
        std::fs::create_dir_all(dir).unwrap();
        payload_export::publish(&request, key, payload_export::Destination::Directory(dir)).unwrap();
    }

    fn base_preparation_manifest(max_concurrency: u64, online_mxfp8: bool) -> rwire::PreparationManifest {
        rwire::PreparationManifest {
            version: 1,
            recipe: "toy-recipe".into(),
            source_identity: "rev-001".into(),
            checkpoint_repository: "test-org/toy-model".into(),
            checkpoint_revision: "deadbeef".into(),
            local_checkpoint: false,
            reproduction_args: vec![
                "ignition".into(),
                "export".into(),
                "test-org/toy-model@deadbeef".into(),
            ],
            parameters: vec![
                rwire::PreparationParameter {
                    key: "max_concurrency".into(),
                    scope: rwire::PreparationParameterScope::Deployment as i32,
                    value: Some(rwire::PreparationValue {
                        value: Some(rwire::preparation_value::Value::UintValue(max_concurrency)),
                    }),
                },
                rwire::PreparationParameter {
                    key: "online_mxfp8".into(),
                    scope: rwire::PreparationParameterScope::TargetWeight as i32,
                    value: Some(rwire::PreparationValue {
                        value: Some(rwire::preparation_value::Value::BoolValue(online_mxfp8)),
                    }),
                },
            ],
        }
    }

    fn base_deployment(id: &str, tp: u32, prep: rwire::PreparationManifest) -> pwire::DeploymentBody {
        pwire::DeploymentBody {
            deployment_id: id.into(),
            architecture: vec![12, 0],
            tensor_parallel: tp,
            contract: Some(rwire::ServingContract {
                model_id: "test-org/toy-model".into(),
                identity: "toy".into(),
                model_contract: Some(rwire::ModelContract::default()),
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 32,
                state_rows: 16,
                snapshots: 8,
                page_tokens: 64,
                max_active: Some(4),
                served_names: vec!["toy-model".into()],
                ..Default::default()
            }),
            cluster: None,
            #[allow(deprecated)]
            rebuild: None,
            engram: None,
            payloads: vec![],
            ranks: vec![],
            preparation: Some(prep),
        }
    }

    #[test]
    fn opens_verifies_and_reads_plain_strided_zero_elided_and_compressed_views() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("core");
        let (key, profiles, pub_bytes) = test_signer();

        // Allocation 0 (512 bytes):
        // - [0..16): 4 float32 values (plain Initializer, Weights)
        // - [16..32): zero-elided gap (no initializer -> must read as zeros)
        // - [64..128): populated by 2D StridedInitializer (4 records * 16 bytes, picking 8 bytes per record at dst stride 16)
        // - [128..160): tuned weight view (TunedWeights)
        let mut plain_bytes = Vec::new();
        for v in [1.5f32, -2.25f32, 3.0f32, 4.75f32] {
            plain_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let plain_id = PayloadId::of(&plain_bytes);

        let mut strided_src = Vec::new();
        for rec in 0u32..4 {
            // 4 bytes padding + 8 bytes payload (two u32) + 4 bytes trailing
            strided_src.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            strided_src.extend_from_slice(&(100 + rec * 2).to_le_bytes());
            strided_src.extend_from_slice(&(101 + rec * 2).to_le_bytes());
            strided_src.extend_from_slice(&0xAAAA_AAAAu32.to_le_bytes());
        }
        let strided_id = PayloadId::of(&strided_src);

        let tuned_bytes: Vec<u8> = (0u8..32).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
        let tuned_id = PayloadId::of(&tuned_bytes);

        let mut rank = pwire::RankBody {
            rank: 0,
            deployment_id: "dep-0".into(),
            context: Some(rwire::Context::default()),
            allocations: vec![pwire::Allocation {
                name: "weights-0".into(),
                nbytes: 512,
                alignment: 256,
                address: Some(0x0800_0000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "weights-0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: plain_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: plain_bytes.len() as u64,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "weights-0".into(),
                    destination_offset: 128,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: tuned_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: tuned_bytes.len() as u64,
                        }),
                        role: pwire::PayloadRole::TunedWeights as i32,
                    }),
                },
            ],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: strided_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: strided_src.len() as u64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 16,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "weights-0".into(),
                    destination_offset: 64,
                    destination_stride: 16,
                    source_offset: 4,
                    nbytes: 8,
                    inner_count: 1,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                }],
            }],
            payloads: vec![
                pwire::PayloadDescriptor {
                    id: plain_id.as_bytes().to_vec(),
                    nbytes: plain_bytes.len() as u64,
                },
                pwire::PayloadDescriptor {
                    id: strided_id.as_bytes().to_vec(),
                    nbytes: strided_src.len() as u64,
                },
                pwire::PayloadDescriptor {
                    id: tuned_id.as_bytes().to_vec(),
                    nbytes: tuned_bytes.len() as u64,
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    pwire::PreparedWeightView {
                        name: "weights.plain".into(),
                        group: "misc".into(),
                        dtype: "float32".into(),
                        element_bytes: 4,
                        shape: vec![2, 2],
                        stride: vec![2, 1],
                        layout_type: "toy.Container".into(),
                        allocation: 0,
                        offset: 0,
                        nbytes: 16,
                        packing: Some(pwire::PackingParameters {
                            format: "plain".into(),
                            ..Default::default()
                        }),
                        sources: vec![pwire::WeightSource {
                            tensor: "model.plain.weight".into(),
                            ranges: vec![
                                pwire::TensorRange { begin: 0, end: 2 },
                                pwire::TensorRange { begin: 0, end: 2 },
                            ],
                            concatenation_axis: 0,
                            pieces: vec![],
                            piece_encoding: String::new(),
                        }],
                        padding: vec![],
                        statistics_domain: "tensor".into(),
                    },
                    pwire::PreparedWeightView {
                        name: "weights.zero".into(),
                        group: "misc".into(),
                        dtype: "float32".into(),
                        element_bytes: 4,
                        shape: vec![4],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 16,
                        nbytes: 16,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    },
                    pwire::PreparedWeightView {
                        name: "weights.strided".into(),
                        group: "layer-000".into(),
                        dtype: "uint32".into(),
                        element_bytes: 4,
                        shape: vec![4, 2],
                        stride: vec![4, 1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 64,
                        nbytes: 56, // (3 * 4 + 1 * 1 + 1) * 4 = 56 bytes
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    },
                    pwire::PreparedWeightView {
                        name: "weights.tuned".into(),
                        group: "layer-000".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![32],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 128,
                        nbytes: 32,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    },
                ],
                unavailable: vec!["weights.dropped".into()],
            }),
            ..Default::default()
        };
        // Compact catalog into zstd frame so compressed decoding is exercised too.
        prepared_weights::compact(&mut rank).unwrap();

        let tokenizer_bytes = br#"{"version":"1.0"}"#.to_vec();
        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, true)),
                vec![(
                    rank,
                    vec![
                        (pwire::PayloadRole::Weights, "weights/plain.safetensors".into(), plain_bytes.clone()),
                        (pwire::PayloadRole::Weights, "weights/strided.safetensors".into(), strided_src),
                        (pwire::PayloadRole::TunedWeights, "weights/tuned.safetensors".into(), tuned_bytes.clone()),
                    ],
                )],
            )],
            vec![("tokenizer", tokenizer_bytes.clone())],
        );

        let opened = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
        )
        .unwrap();

        let meta = opened.metadata_json();
        assert_eq!(meta["deployment_id"], "dep-0");
        assert_eq!(meta["preparation"]["recipe"], "toy-recipe");
        assert_eq!(meta["ranks"][0]["views"][0]["storage_class"], "weights");
        assert_eq!(meta["ranks"][0]["views"][1]["storage_class"], "zero");
        assert_eq!(meta["ranks"][0]["views"][2]["storage_class"], "weights");
        assert_eq!(meta["ranks"][0]["views"][3]["storage_class"], "tuned_weights");
        assert_eq!(meta["ranks"][0]["unavailable"], json!(["weights.dropped"]));

        // Plain view bytes match exactly.
        let mut buf = vec![0xEEu8; 16];
        opened.read_view_into(0, "weights.plain", &mut buf).unwrap();
        assert_eq!(buf, plain_bytes);

        // Zero-elided view reads all zeros.
        let mut zbuf = vec![0xEEu8; 16];
        opened.read_view_into(0, "weights.zero", &mut zbuf).unwrap();
        assert_eq!(zbuf, vec![0u8; 16]);

        // Strided view reconstructs exact scattered rows + zero gaps between strides.
        let mut sbuf = vec![0xEEu8; 56];
        opened.read_view_into(0, "weights.strided", &mut sbuf).unwrap();
        for rec in 0u32..4 {
            let base = (rec * 16) as usize;
            assert_eq!(&sbuf[base..base + 4], &(100 + rec * 2).to_le_bytes());
            assert_eq!(&sbuf[base + 4..base + 8], &(101 + rec * 2).to_le_bytes());
            if rec < 3 {
                assert_eq!(&sbuf[base + 8..base + 16], &[0u8; 8]);
            }
        }

        // Tuned view reads exact bytes.
        let mut tbuf = vec![0u8; 32];
        opened.read_view_into(0, "weights.tuned", &mut tbuf).unwrap();
        assert_eq!(tbuf, tuned_bytes);

        // Unavailable view errors clearly.
        assert!(opened.read_view_into(0, "weights.dropped", &mut [0u8; 4]).is_err());

        // Frontend asset reads and verifies SHA-256.
        assert_eq!(opened.read_asset("tokenizer").unwrap(), tokenizer_bytes);

        // Preparation compatibility accepts different deployment-scoped max_concurrency,
        // rejects different target-weight online_mxfp8, TP size, or architecture.
        let compat = json!({
            "version": 1,
            "recipe": "toy-recipe",
            "source_identity": "rev-002",
            "checkpoint_repository": "test-org/toy-model",
            "checkpoint_revision": "deadbeef",
            "local_checkpoint": false,
            "reproduction_args": ["ignition", "export", "test-org/toy-model@deadbeef"],
            "parameters": [
                {"key": "max_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 16}},
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": true}}
            ]
        });
        opened
            .validate_preparation(&compat.to_string(), 1, &[12, 0])
            .unwrap();
        assert!(opened.validate_preparation(&compat.to_string(), 2, &[12, 0]).is_err());
        assert!(opened.validate_preparation(&compat.to_string(), 1, &[12, 1]).is_err());

        let incompat = json!({
            "version": 1,
            "recipe": "toy-recipe",
            "source_identity": "rev-002",
            "checkpoint_repository": "test-org/toy-model",
            "checkpoint_revision": "deadbeef",
            "local_checkpoint": false,
            "reproduction_args": ["ignition", "export", "test-org/toy-model@deadbeef"],
            "parameters": [
                {"key": "max_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 16}},
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": false}}
            ]
        });
        assert!(opened.validate_preparation(&incompat.to_string(), 1, &[12, 0]).is_err());
    }

    #[test]
    fn rejects_relocation_overlap_initial_state_overlap_and_bad_dtype_width() {
        let tmp = tempfile::tempdir().unwrap();
        let (key, profiles, pub_bytes) = test_signer();
        let bytes = vec![1u8; 64];
        let id = PayloadId::of(&bytes);

        let make_rank = |role: pwire::PayloadRole, dtype: &str, elem: u32, relocs: Vec<rwire::Relocation>| {
            pwire::RankBody {
                rank: 0,
                deployment_id: "dep-0".into(),
                context: Some(rwire::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "a0".into(),
                    nbytes: 64,
                    alignment: 64,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: relocs,
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 64,
                        }),
                        role: role as i32,
                    }),
                }],
                payloads: vec![pwire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes: 64,
                }],
                prepared_weights: Some(pwire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![pwire::PreparedWeightView {
                        name: "w".into(),
                        group: "misc".into(),
                        dtype: dtype.into(),
                        element_bytes: elem,
                        shape: vec![16],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 0,
                        nbytes: 64,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    }],
                    unavailable: vec![],
                }),
                ..Default::default()
            }
        };

        // 1. Overlapping pointer relocation fails validation.
        let reloc_dir = tmp.path().join("reloc");
        let reloc = rwire::Relocation {
            offset: 8,
            target: Some(rwire::Reference {
                allocation: "a0".into(),
                offset: 0,
            }),
            kind: rwire::RelocationKind::Pointer as i32,
        };
        write_test_core(
            &reloc_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    make_rank(pwire::PayloadRole::Weights, "float32", 4, vec![reloc]),
                    vec![(pwire::PayloadRole::Weights, "weights/w.safetensors".into(), bytes.clone())],
                )],
            )],
            vec![],
        );
        let err = PreparedCoreInner::open(
            reloc_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
        )
        .err()
        .expect("relocation overlap must be rejected");
        assert!(err.to_string().contains("relocation"), "unexpected error: {err}");

        // 2. InitialState overlap fails by default, succeeds only when allow_initial_state=true.
        let state_dir = tmp.path().join("state");
        write_test_core(
            &state_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    make_rank(pwire::PayloadRole::InitialState, "float32", 4, vec![]),
                    vec![(pwire::PayloadRole::InitialState, "state/s.safetensors".into(), bytes.clone())],
                )],
            )],
            vec![],
        );
        assert!(
            PreparedCoreInner::open(
                state_dir.to_str().unwrap(),
                &profiles,
                None,
                None,
                None,
                None,
                true,
                false,
                true,
            )
            .is_err()
        );
        let allowed = PreparedCoreInner::open(
            state_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            true,
            true,
        )
        .unwrap();
        assert_eq!(allowed.metadata_json()["ranks"][0]["views"][0]["storage_class"], "initial_state");

        // 3. Mismatched element_bytes vs dtype width fails validation.
        let dtype_dir = tmp.path().join("bad-dtype");
        write_test_core(
            &dtype_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    make_rank(pwire::PayloadRole::Weights, "bfloat16", 4, vec![]),
                    vec![(pwire::PayloadRole::Weights, "weights/w.safetensors".into(), bytes)],
                )],
            )],
            vec![],
        );
        let err = PreparedCoreInner::open(
            dtype_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
        )
        .err()
        .expect("dtype width mismatch must be rejected");
        assert!(err.to_string().contains("disagrees with dtype"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_tampered_payload_digest_and_selects_multi_deployment() {
        let tmp = tempfile::tempdir().unwrap();
        let (key, profiles, pub_bytes) = test_signer();
        let bytes0 = vec![0x11u8; 32];
        let bytes1 = vec![0x22u8; 32];
        let id0 = PayloadId::of(&bytes0);
        let id1 = PayloadId::of(&bytes1);

        let make_simple_rank = |dep_id: &str, rank_idx: u32, id: PayloadId, nbytes: u64| {
            pwire::RankBody {
                rank: rank_idx,
                deployment_id: dep_id.into(),
                context: Some(rwire::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "a0".into(),
                    nbytes,
                    alignment: 64,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                }],
                payloads: vec![pwire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes,
                }],
                prepared_weights: Some(pwire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![pwire::PreparedWeightView {
                        name: "w".into(),
                        group: "misc".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![nbytes],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 0,
                        nbytes,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    }],
                    unavailable: vec![],
                }),
                ..Default::default()
            }
        };

        let multi_dir = tmp.path().join("multi");
        write_test_core(
            &multi_dir,
            &key,
            pub_bytes,
            vec![
                (
                    base_deployment("sm120-tp1", 1, base_preparation_manifest(4, false)),
                    vec![(
                        make_simple_rank("sm120-tp1", 0, id0, 32),
                        vec![(pwire::PayloadRole::Weights, "weights/tp1.safetensors".into(), bytes0.clone())],
                    )],
                ),
                (
                    base_deployment("sm120-tp2", 2, base_preparation_manifest(8, false)),
                    vec![
                        (
                            make_simple_rank("sm120-tp2", 0, id0, 32),
                            vec![(pwire::PayloadRole::Weights, "weights/tp2-r0.safetensors".into(), bytes0.clone())],
                        ),
                        (
                            make_simple_rank("sm120-tp2", 1, id1, 32),
                            vec![(pwire::PayloadRole::Weights, "weights/tp2-r1.safetensors".into(), bytes1.clone())],
                        ),
                    ],
                ),
            ],
            vec![],
        );

        // Omitting deployment and TP on a multi-deployment core fails with available options.
        assert!(
            PreparedCoreInner::open(
                multi_dir.to_str().unwrap(),
                &profiles,
                None,
                None,
                None,
                None,
                true,
                false,
                true,
            )
            .is_err()
        );

        // Selecting by --tensor-parallel 2 succeeds and loads both ranks.
        let tp2 = PreparedCoreInner::open(
            multi_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            Some(2),
            None,
            true,
            false,
            true,
        )
        .unwrap();
        assert_eq!(tp2.deployment.deployment_id, "sm120-tp2");
        let mut r1 = vec![0u8; 32];
        tp2.read_view_into(1, "w", &mut r1).unwrap();
        assert_eq!(r1, bytes1);

        // Conflicting --deployment and --tensor-parallel fails.
        assert!(
            PreparedCoreInner::open(
                multi_dir.to_str().unwrap(),
                &profiles,
                None,
                Some("sm120-tp1"),
                Some(2),
                None,
                true,
                false,
                true,
            )
            .is_err()
        );

        // Tampering with a companion weight file's last byte must fail SHA-256 verification.
        let weight_file = multi_dir.join("weights/tp1.safetensors");
        let mut raw = std::fs::read(&weight_file).unwrap();
        let last = raw.last_mut().unwrap();
        *last ^= 0xFF;
        std::fs::write(&weight_file, &raw).unwrap();
        assert!(
            PreparedCoreInner::open(
                multi_dir.to_str().unwrap(),
                &profiles,
                None,
                Some("sm120-tp1"),
                None,
                None,
                true,
                false,
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn strided_view_ignores_initial_state_in_unoccupied_holes() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("strided-holes");
        let (key, profiles, pub_bytes) = test_signer();

        // Non-contiguous view: shape [2, 2], stride [4, 1], float32 (element_bytes=4):
        // - Row 0 occupied: [0..8)   (Weights)
        // - Hole (unoccupied): [8..16) (InitialState - must be ignored & read as zeros)
        // - Row 1 occupied: [16..24) (Weights)
        let row0: Vec<u8> = [1.0f32, 2.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let hole: Vec<u8> = vec![0xEEu8; 8];
        let row1: Vec<u8> = [3.0f32, 4.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let id_row0 = PayloadId::of(&row0);
        let id_hole = PayloadId::of(&hole);
        let id_row1 = PayloadId::of(&row1);

        let rank = pwire::RankBody {
            rank: 0,
            deployment_id: "dep-0".into(),
            context: Some(rwire::Context::default()),
            allocations: vec![pwire::Allocation {
                name: "a0".into(),
                nbytes: 32,
                alignment: 32,
                address: Some(0x0800_0000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id_row0.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 8,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id_hole.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: pwire::PayloadRole::InitialState as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 16,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id_row1.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            payloads: vec![
                pwire::PayloadDescriptor { id: id_row0.as_bytes().to_vec(), nbytes: 8 },
                pwire::PayloadDescriptor { id: id_hole.as_bytes().to_vec(), nbytes: 8 },
                pwire::PayloadDescriptor { id: id_row1.as_bytes().to_vec(), nbytes: 8 },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![pwire::PreparedWeightView {
                    name: "strided".into(),
                    group: "misc".into(),
                    dtype: "float32".into(),
                    element_bytes: 4,
                    shape: vec![2, 2],
                    stride: vec![4, 1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 24,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                }],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    rank,
                    vec![
                        (pwire::PayloadRole::Weights, "weights/r0.safetensors".into(), row0.clone()),
                        (pwire::PayloadRole::InitialState, "state/hole.safetensors".into(), hole),
                        (pwire::PayloadRole::Weights, "weights/r1.safetensors".into(), row1.clone()),
                    ],
                )],
            )],
            vec![],
        );

        let opened = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
        )
        .unwrap();
        let mut buf = vec![0xAAu8; 24];
        opened.read_view_into(0, "strided", &mut buf).unwrap();
        assert_eq!(&buf[0..8], row0.as_slice());
        assert_eq!(&buf[8..16], &[0u8; 8]);
        assert_eq!(&buf[16..24], row1.as_slice());
    }
}
