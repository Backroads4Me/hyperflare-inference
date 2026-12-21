/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! ELF transformations that preserve CUDA section and symbol indices.

use super::{ExportResult, invalid};
use helios_core::runtime_core::{
    SHT_CUDA_GLOBAL, SHT_CUDA_LOCAL, SHT_CUDA_RESERVED_SHARED, SHT_CUDA_SHARED, SHT_NOBITS,
    is_cubin_nobits_kind as is_nobits_kind,
};
use std::collections::{BTreeMap, BTreeSet};

const EM_CUDA: u64 = 190;
const PT_LOAD: u32 = 1;
const PT_PHDR: u32 = 6;
const PF_R: u32 = 4;
const PF_RX: u32 = 5;
const PF_RW: u32 = 6;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOTE: u32 = 7;
const SHT_REL: u32 = 9;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const SHT_CUDA_GLOBAL_INIT: u32 = 0x7000_0008;
const SHT_CUDA_CAPMERC_TEXT: u32 = 0x7000_0016;
const SHT_CUDA_MERC_CONSTANT_USER: u32 = 0x7000_007c;
const SHT_CUDA_MERC_CONSTANT_PIC: u32 = 0x7000_007d;
const SHT_CUDA_MERC_START: u32 = 0x7000_0080;
const SHT_CUDA_MERC_REL: u32 = 0x7000_0081;
const SHT_CUDA_MERC_RELA: u32 = 0x7000_0082;
const SHT_CUDA_MERC_INFO: u32 = 0x7000_0083;
const SHT_CUDA_MERC_SYMTAB: u32 = 0x7000_0085;
const SHT_CUDA_COMPAT: u32 = 0x7000_0086;
const SHT_CUDA_MERC_CALLGRAPH: u32 = 0x7000_008a;
const SHT_CUDA_MERC_END: u32 = 0x7000_00ff;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_INFO_LINK: u64 = 0x40;
const SHF_CUDA_MERCURY: u64 = 0x1000_0000;
const SHN_LORESERVE: u16 = 0xff00;
const SHN_XINDEX: u16 = 0xffff;
const MAX_SECTION_ALIGN: u64 = 65536;

#[derive(Clone, Debug)]
struct Section {
    name: usize,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: usize,
    size: usize,
    link: usize,
    info: u32,
    align: u64,
    stride: usize,
}
struct Elf<'a> {
    image: &'a [u8],
    offset: usize,
    names: usize,
    sections: Vec<Section>,
}
fn number(image: &[u8], offset: usize, size: usize) -> ExportResult<u64> {
    let bytes = image
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .ok_or_else(|| invalid("invalid cubin extent"))?,
        )
        .ok_or_else(|| invalid("invalid cubin extent"))?;
    let mut value = [0; 8];
    value[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}
fn put(image: &mut [u8], offset: usize, value: u64, size: usize) {
    image[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
}
fn overlap(a: usize, size: usize, b: usize, length: usize) -> bool {
    size > 0
        && length > 0
        && (a as u128) < b as u128 + length as u128
        && (b as u128) < a as u128 + size as u128
}
impl<'a> Elf<'a> {
    fn parse(image: &'a [u8]) -> ExportResult<Self> {
        if image.len() < 64 || &image[..6] != b"\x7fELF\x02\x01" {
            return Err(invalid("expected an ELF64 little-endian cubin"));
        }
        let offset = number(image, 40, 8)? as usize;
        let count = number(image, 60, 2)? as usize;
        let names = number(image, 62, 2)? as usize;
        if number(image, 58, 2)? != 64
            || names == 0
            || names >= count
            || offset
                .checked_add(count * 64)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid cubin ELF section table"));
        }
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 64;
            sections.push(Section {
                name: number(image, p, 4)? as usize,
                kind: number(image, p + 4, 4)? as u32,
                flags: number(image, p + 8, 8)?,
                addr: number(image, p + 16, 8)?,
                offset: number(image, p + 24, 8)? as usize,
                size: number(image, p + 32, 8)? as usize,
                link: number(image, p + 40, 4)? as usize,
                info: number(image, p + 44, 4)? as u32,
                align: number(image, p + 48, 8)?,
                stride: number(image, p + 56, 8)? as usize,
            });
        }
        Ok(Self {
            image,
            offset,
            names,
            sections,
        })
    }
    fn contents(&self, index: usize) -> ExportResult<&'a [u8]> {
        let s = self
            .sections
            .get(index)
            .ok_or_else(|| invalid("invalid cubin section reference"))?;
        if is_nobits_kind(s.kind) {
            return Err(invalid("invalid cubin section extent"));
        }
        self.image
            .get(
                s.offset
                    ..s.offset
                        .checked_add(s.size)
                        .ok_or_else(|| invalid("invalid cubin section extent"))?,
            )
            .ok_or_else(|| invalid("invalid cubin section extent"))
    }
    fn string(&self, table: usize, index: usize) -> ExportResult<&'a [u8]> {
        if self.sections.get(table).is_none_or(|s| s.kind != SHT_STRTAB) {
            return Err(invalid("invalid cubin string reference"));
        }
        let data = self
            .contents(table)?
            .get(index..)
            .ok_or_else(|| invalid("invalid cubin string reference"))?;
        let end = data
            .iter()
            .position(|b| *b == 0)
            .ok_or_else(|| invalid("unterminated cubin string"))?;
        Ok(&data[..end])
    }
    fn symbols(
        &self,
        alternate: bool,
    ) -> ExportResult<Vec<(usize, usize, &'a [u8], u8, usize, u64, usize)>> {
        let mut result = Vec::new();
        for (index, s) in self.sections.iter().enumerate() {
            if s.kind != SHT_SYMTAB && !(alternate && s.kind == SHT_CUDA_MERC_SYMTAB) {
                continue;
            }
            if s.link == 0 || s.link >= self.sections.len() || s.stride != 24 || s.size % 24 != 0 {
                return Err(invalid("invalid cubin symbol table"));
            }
            self.contents(index)
                .map_err(|_| invalid("invalid cubin symbol table extent"))?;
            for p in (s.offset..s.offset + s.size).step_by(24) {
                result.push((
                    p,
                    s.link,
                    self.string(s.link, number(self.image, p, 4)? as usize)?,
                    self.image[p + 4] & 15,
                    number(self.image, p + 6, 2)? as usize,
                    number(self.image, p + 8, 8)?,
                    number(self.image, p + 16, 8)? as usize,
                ));
            }
        }
        Ok(result)
    }
}

pub(crate) fn strip_global_source(symbol: &str, data: &[u8]) -> ExportResult<Vec<u8>> {
    if !symbol.starts_with("assertFile_") {
        return Ok(data.to_vec());
    }
    if data.last() != Some(&0) {
        return Err(invalid(
            "CUDA assertion filename must be a terminated string",
        ));
    }
    let mut result = vec![0; data.len()];
    let length = 6.min(data.len() - 1);
    result[..length].copy_from_slice(&b"kernel"[..length]);
    Ok(result)
}

pub(crate) fn strip_debug(image: &[u8]) -> ExportResult<Vec<u8>> {
    let elf = Elf::parse(image)?;
    let mut debug = BTreeSet::new();
    for (i, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        if is_debug_section(name) {
            debug.insert(i);
        }
    }
    let mut result = image.to_vec();
    for &i in &debug {
        let s = &elf.sections[i];
        if (s.flags & SHF_ALLOC) != 0
            || s.offset
                .checked_add(s.size)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid or device-allocated cubin debug section"));
        }
        for (j, t) in elf.sections.iter().enumerate() {
            if !debug.contains(&j)
                && !is_nobits_kind(t.kind)
                && overlap(s.offset, s.size, t.offset, t.size)
            {
                return Err(invalid("cubin debug section overlaps executable metadata"));
            }
        }
        result[s.offset..s.offset + s.size].fill(0);
        put(&mut result, elf.offset + i * 64 + 32, 0, 8);
    }
    for (_, _, name, kind, index, value, size) in elf.symbols(true)? {
        if kind != 1
            || !name.starts_with(b"assertFile_")
            || index == 0
            || index >= elf.sections.len()
        {
            continue;
        }
        let s = &elf.sections[index];
        if is_nobits_kind(s.kind)
            || value
                .checked_add(size as u64)
                .is_none_or(|end| end > s.size as u64)
        {
            return Err(invalid("invalid CUDA assertion filename symbol"));
        }
        elf.contents(index)?;
        let start = s.offset + value as usize;
        let clean = strip_global_source(std::str::from_utf8(name)?, &image[start..start + size])?;
        result[start..start + size].copy_from_slice(&clean);
    }
    Ok(result)
}

pub(crate) fn global_symbols(image: &[u8]) -> ExportResult<Vec<String>> {
    Elf::parse(image)?.global_symbols_inner()
}

/// Returns true if the cubin carries any module-level state section (`.nv.global*`,
/// `.nv.texref*`, `.nv.surfref*`, `.nv.samplerref*`, non-parameter `.nv.constant*`,
/// `.bss*`, `.data*`, or their SM120+ `.nv.merc*`/`.nv.capmerc*` counterparts) or any
/// `STT_OBJECT` symbol referencing such a section across standard and `SHT_CUDA_MERC_SYMTAB`
/// symbol tables.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_module_state_sections(image: &[u8]) -> ExportResult<bool> {
    Elf::parse(image)?.has_module_state_sections_inner()
}

/// Inspects both `global_symbols` and `has_module_state_sections` from a single `Elf::parse`.
pub(crate) fn inspect_module_state(image: &[u8]) -> ExportResult<(Vec<String>, bool)> {
    let elf = Elf::parse(image)?;
    Ok((
        elf.global_symbols_inner()?,
        elf.has_module_state_sections_inner()?,
    ))
}

/// Returns true if an ELF section name represents module-level state rather than per-kernel
/// parameter space (`.nv.constant0.<func>`), code, debug, info, or relocation metadata.
///
/// Normalizes SM120+ Mercury/capmerc prefixes (`.nv.merc*`, `.nv.capmerc*`) so stateless
/// Mercury cubins remain deduplicatable while Mercury-prefixed state sections (such as
/// `.nv.merc.nv.global*` or `.nv.merc.nv.constant*`) are treated as stateful.
fn is_module_state_section_name(name: &[u8]) -> bool {
    let base = name
        .strip_prefix(b".nv.merc")
        .or_else(|| name.strip_prefix(b".nv.capmerc"))
        .unwrap_or(name);
    let stem = base.strip_prefix(b".nv").unwrap_or(base);
    stem.starts_with(b".global")
        || stem.starts_with(b".texref")
        || stem.starts_with(b".surfref")
        || stem.starts_with(b".samplerref")
        || (stem.starts_with(b".constant") && !stem.starts_with(b".constant0."))
        || stem == b".bss"
        || stem.starts_with(b".bss.")
        || stem == b".data"
        || stem.starts_with(b".data.")
}

impl<'a> Elf<'a> {
    fn global_symbols_inner(&self) -> ExportResult<Vec<String>> {
        let mut result = BTreeSet::new();
        for (_, _, name, kind, index, _, size) in self.symbols(false)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if section_name.starts_with(b".nv.global") || section_name.starts_with(b".nv.constant")
            {
                result.insert(std::str::from_utf8(name)?.to_owned());
            }
        }
        Ok(result.into_iter().collect())
    }

    fn has_module_state_sections_inner(&self) -> ExportResult<bool> {
        for s in &self.sections {
            if s.size == 0 {
                continue;
            }
            let name = self.string(self.names, s.name)?;
            if is_module_state_section_name(name) {
                return Ok(true);
            }
        }
        for (_, _, _, kind, index, _, size) in self.symbols(true)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if is_module_state_section_name(section_name) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn is_debug_section(name: &[u8]) -> bool {
    // Relocations and Mercury can wrap a section name. After the section kind,
    // a suffix such as `debug_tiles` in `.text.debug_tiles` names the kernel.
    let Some(section) = name.strip_prefix(b".") else {
        return false;
    };
    let kind = section
        .split(|&byte| byte == b'.')
        .find(|part| !matches!(*part, b"rel" | b"rela" | b"nv" | b"merc" | b"capmerc"));
    name == b".comment"
        || kind.is_some_and(|kind| {
            kind.starts_with(b"debug")
                || kind.starts_with(b"zdebug")
                || kind.starts_with(b"nv_debug")
        })
}

fn is_mercury_section(section: &Section, name: &[u8]) -> bool {
    (SHT_CUDA_MERC_START..=SHT_CUDA_MERC_END).contains(&section.kind)
        || (section.flags & SHF_CUDA_MERCURY) != 0
        || name.starts_with(b".nv.merc")
        || name.starts_with(b".nv.capmerc")
}

fn mercury_text_fn_name(name: &[u8]) -> Option<&[u8]> {
    name.strip_prefix(b".nv.capmerc.text.")
        .or_else(|| name.strip_prefix(b".nv.merc.text."))
}

fn reloc_stride_and_mercury(kind: u32) -> Option<(usize, bool)> {
    match kind {
        SHT_REL => Some((16, false)),
        SHT_RELA => Some((24, false)),
        SHT_CUDA_MERC_REL => Some((16, true)),
        SHT_CUDA_MERC_RELA => Some((24, true)),
        _ => None,
    }
}

fn is_supported_mercury_section(section: &Section, name: &[u8]) -> bool {
    match section.kind {
        SHT_CUDA_COMPAT => name == b".nv.compat",
        SHT_CUDA_MERC_SYMTAB => name == b".nv.merc.symtab",
        SHT_CUDA_CAPMERC_TEXT => mercury_text_fn_name(name).is_some(),
        SHT_CUDA_MERC_INFO => {
            name == b".nv.merc.nv.info" || name.starts_with(b".nv.merc.nv.info.")
        }
        SHT_CUDA_MERC_CALLGRAPH => name == b".nv.merc.nv.callgraph",
        SHT_CUDA_MERC_REL | SHT_CUDA_MERC_RELA => {
            name.starts_with(b".nv.merc.rel.") || name.starts_with(b".nv.merc.rela.")
        }
        SHT_CUDA_MERC_CONSTANT_USER | SHT_CUDA_MERC_CONSTANT_PIC => {
            name.starts_with(b".nv.merc.nv.constant")
        }
        SHT_CUDA_GLOBAL | SHT_CUDA_GLOBAL_INIT => name.starts_with(b".nv.merc.nv.global"),
        SHT_CUDA_LOCAL => name.starts_with(b".nv.merc.nv.local."),
        SHT_CUDA_SHARED | SHT_CUDA_RESERVED_SHARED => name.starts_with(b".nv.merc.nv.shared."),
        SHT_PROGBITS => {
            mercury_text_fn_name(name).is_some()
                || name.starts_with(b".nv.merc.nv.constant")
                || name.starts_with(b".nv.merc.nv.global")
        }
        SHT_NOBITS => {
            name.starts_with(b".nv.merc.nv.global")
                || name.starts_with(b".nv.merc.nv.shared.")
                || name.starts_with(b".nv.merc.nv.local.")
        }
        _ => false,
    }
}

fn sh_info_is_section(section: &Section, name: &[u8]) -> bool {
    if section.kind == SHT_SYMTAB
        || section.kind == SHT_CUDA_MERC_SYMTAB
        || name.starts_with(b".text.")
        || mercury_text_fn_name(name).is_some()
    {
        return false;
    }
    if reloc_stride_and_mercury(section.kind).is_some()
        || (section.flags & SHF_INFO_LINK) != 0
        || name == b".note.nv.cuver"
    {
        return true;
    }
    let base = name
        .strip_prefix(b".nv.merc")
        .or_else(|| name.strip_prefix(b".nv.capmerc"))
        .unwrap_or(name);
    if base.starts_with(b".nv.info.")
        || base.starts_with(b".nv.shared.")
        || base.starts_with(b".nv.local.")
    {
        return true;
    }
    // Per-kernel constant banks (e.g. .nv.constant0.<fn>, .nv.constant2.<fn>) carry
    // the target .text.<fn> section index in sh_info even when SHF_INFO_LINK is omitted.
    if let Some(rest) = base.strip_prefix(b".nv.constant") {
        return rest.first().is_some_and(u8::is_ascii_digit) && rest.contains(&b'.');
    }
    false
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    let target = out.len().next_multiple_of(align.max(1));
    if target > out.len() {
        out.resize(target, 0);
    }
}

struct EiattrRecord<'a> {
    fmt: u8,
    attr: u8,
    raw: &'a [u8],
}

fn parse_eiattr_records(raw: &[u8]) -> Option<Vec<EiattrRecord<'_>>> {
    let mut records = Vec::new();
    let mut o = 0usize;
    while o < raw.len() {
        if o + 4 > raw.len() {
            return None;
        }
        let fmt = raw[o];
        let attr = raw[o + 1];
        let rec_len = match fmt {
            1 | 2 | 3 => 4,
            4 => 4 + u16::from_le_bytes([raw[o + 2], raw[o + 3]]) as usize,
            _ => return None,
        };
        if o + rec_len > raw.len() {
            return None;
        }
        records.push(EiattrRecord {
            fmt,
            attr,
            raw: &raw[o..o + rec_len],
        });
        o += rec_len;
    }
    Some(records)
}

fn filter_global_nvinfo(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let records = parse_eiattr_records(raw)?;
    let mut out = Vec::with_capacity(raw.len());
    for rec in records {
        // Global .nv.info carries per-symbol EIATTR_FRAME_SIZE (0x11),
        // EIATTR_MIN_STACK_SIZE (0x12), EIATTR_MAX_STACK_SIZE (0x23), and
        // EIATTR_REGCOUNT (0x2f) as (u32 sym_idx, u32 val).
        if rec.fmt == 4
            && rec.raw.len() == 12
            && matches!(rec.attr, 0x11 | 0x12 | 0x23 | 0x2f)
        {
            let sym_idx =
                u32::from_le_bytes([rec.raw[4], rec.raw[5], rec.raw[6], rec.raw[7]]) as usize;
            if dead_syms.contains(&sym_idx) {
                continue;
            }
        }
        out.extend_from_slice(rec.raw);
    }
    Some(out)
}

// Sentinel pairs have a == 0; direct-call edges have a >= 1.
fn parse_callgraph(raw: &[u8]) -> Option<Vec<(u32, u32)>> {
    if raw.len() % 8 != 0 {
        return None;
    }
    let mut pairs = Vec::with_capacity(raw.len() / 8);
    let mut in_trailing = false;
    for chunk in raw.chunks_exact(8) {
        let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        // CUDA 13.2 ptxas appends empty CG_PROTO (0xffff_fffe), CG_ICALL (0xffff_fffd),
        // and CG_ICALL_EDGE (0xffff_fffc) headers with zero entries. Non-empty payloads
        // carry .strtab offsets (CG_PROTO/CG_ICALL) or indirect-call symbol pairs
        // (CG_ICALL_EDGE) and must fall back to passthrough.
        match (in_trailing, a, b) {
            (_, 0, 0xffff_fffe | 0xffff_fffd | 0xffff_fffc) => in_trailing = true,
            (false, 0, 0xffff_ffff) | (false, 1.., ..0xffff_fff0) => {}
            _ => return None,
        }
        pairs.push((a, b));
    }
    Some(pairs)
}

fn filter_callgraph(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    for (a, b) in parse_callgraph(raw)? {
        if a != 0 && (dead_syms.contains(&(a as usize)) || dead_syms.contains(&(b as usize))) {
            continue;
        }
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
    }
    Some(out)
}

struct Sym<'a> {
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
    name: &'a [u8],
}

struct PrunableLayout<'a> {
    sec_names: Vec<&'a [u8]>,
    symtab_idx: usize,
    strtab_idx: usize,
    syms: Vec<Sym<'a>>,
    merc_symtab_idx: Option<usize>,
    merc_syms: Vec<Sym<'a>>,
    merc_text_to_std_text: BTreeMap<usize, usize>,
    cuinfo_note_sec: Option<usize>,
    has_ro_segment: bool,
    keep_text: BTreeSet<usize>,
}

fn std_text_for_section(
    sec_names: &[&[u8]],
    merc_text_to_std_text: &BTreeMap<usize, usize>,
    shx: usize,
) -> Option<usize> {
    if shx == 0 || shx >= sec_names.len() {
        return None;
    }
    if sec_names[shx].starts_with(b".text.") {
        return Some(shx);
    }
    merc_text_to_std_text.get(&shx).copied()
}

fn callee_text_section(
    syms: &[Sym<'_>],
    sec_names: &[&[u8]],
    merc_text_to_std_text: &BTreeMap<usize, usize>,
    sym_idx: usize,
) -> Option<usize> {
    let sym = syms.get(sym_idx)?;
    std_text_for_section(sec_names, merc_text_to_std_text, sym.shndx as usize)
}

fn reloc_owner_text(
    elf: &Elf<'_>,
    sec_names: &[&[u8]],
    merc_text_to_std_text: &BTreeMap<usize, usize>,
    target_si: usize,
) -> Option<usize> {
    let mut cur = target_si;
    for _ in 0..2 {
        if let Some(std_si) = std_text_for_section(sec_names, merc_text_to_std_text, cur) {
            return Some(std_si);
        }
        let s = elf.sections.get(cur)?;
        if !sh_info_is_section(s, sec_names[cur]) || s.info == 0 {
            return None;
        }
        let next = s.info as usize;
        if next >= sec_names.len() || next == cur {
            return None;
        }
        cur = next;
    }
    std_text_for_section(sec_names, merc_text_to_std_text, cur)
}

fn parse_symtab<'a>(
    elf: &'a Elf<'a>,
    symtab_idx: usize,
    strtab_idx: usize,
) -> ExportResult<Option<Vec<Sym<'a>>>> {
    let symtab_sec = &elf.sections[symtab_idx];
    if symtab_sec.link != strtab_idx || symtab_sec.stride != 24 || symtab_sec.size % 24 != 0 {
        return Ok(None);
    }
    let sym_bytes = elf.contents(symtab_idx)?;
    let mut syms: Vec<Sym<'a>> = Vec::with_capacity(sym_bytes.len() / 24);
    for chunk in sym_bytes.chunks_exact(24) {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_other = chunk[5];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        if st_shndx == SHN_XINDEX {
            return Ok(None);
        }
        let st_value = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let st_size = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let name = elf.string(strtab_idx, st_name)?;
        syms.push(Sym {
            info: st_info,
            other: st_other,
            shndx: st_shndx,
            value: st_value,
            size: st_size,
            name,
        });
    }
    Ok(Some(syms))
}

fn add_str<'a>(
    str_buf: &mut Vec<u8>,
    str_cache: &mut BTreeMap<&'a [u8], u32>,
    name: &'a [u8],
) -> u32 {
    if let Some(&off) = str_cache.get(name) {
        return off;
    }
    let off = str_buf.len() as u32;
    str_buf.extend_from_slice(name);
    str_buf.push(0);
    str_cache.insert(name, off);
    off
}

fn rebuild_symtab<'a>(
    syms: &[Sym<'a>],
    old_to_new_sec: &[Option<usize>],
    str_buf: &mut Vec<u8>,
    str_cache: &mut BTreeMap<&'a [u8], u32>,
) -> (Vec<u8>, BTreeSet<usize>) {
    let mut dead_syms: BTreeSet<usize> = BTreeSet::new();
    let mut new_symtab = Vec::with_capacity(syms.len() * 24);
    for (idx, sym) in syms.iter().enumerate() {
        let mut entry = [0u8; 24];
        if idx == 0 {
            new_symtab.extend_from_slice(&entry);
            continue;
        }
        if sym.shndx == 0 || sym.shndx >= SHN_LORESERVE {
            let n_off = add_str(str_buf, str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, sym.shndx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else if let Some(new_shx) = old_to_new_sec.get(sym.shndx as usize).copied().flatten() {
            let n_off = add_str(str_buf, str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, new_shx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else {
            // Preserve local/global binding so symtab.sh_info stays valid; clear type, section, and name.
            dead_syms.insert(idx);
            entry[4] = sym.info & 0xf0;
        }
        new_symtab.extend_from_slice(&entry);
    }
    (new_symtab, dead_syms)
}

fn parse_prunable_layout<'a>(
    elf: &'a Elf<'a>,
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<PrunableLayout<'a>>> {
    let image = elf.image;
    let machine = number(image, 18, 2)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if machine != EM_CUDA
        || phnum == 0
        || phentsize != 56
        || elf.sections.len() >= SHN_LORESERVE as usize
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Ok(None);
    }

    // Verify standard NVIDIA segment invariants (vaddr == paddr == 0, R/RX/RW PT_LOAD + PT_PHDR).
    let mut has_ro_segment = false;
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_type = number(image, p, 4)? as u32;
        let p_flags = number(image, p + 4, 4)? as u32;
        let p_vaddr = number(image, p + 16, 8)?;
        let p_paddr = number(image, p + 24, 8)?;
        if p_vaddr != 0 || p_paddr != 0 {
            return Ok(None);
        }
        match p_type {
            PT_PHDR => {
                if p_flags == PF_R {
                    has_ro_segment = true;
                }
            }
            PT_LOAD if matches!(p_flags, PF_R | PF_RX | PF_RW) => {
                if p_flags == PF_R {
                    has_ro_segment = true;
                }
            }
            _ => return Ok(None),
        }
    }

    let mut sec_names: Vec<&[u8]> = Vec::with_capacity(elf.sections.len());
    let mut text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut merc_text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut symtab_idx: Option<usize> = None;
    let mut merc_symtab_idx: Option<usize> = None;
    for (si, s) in elf.sections.iter().enumerate() {
        if s.addr != 0
            || (s.align != 0 && (!s.align.is_power_of_two() || s.align > MAX_SECTION_ALIGN))
        {
            return Ok(None);
        }
        let name = elf.string(elf.names, s.name)?;
        if si > 0 && name.is_empty() {
            return Ok(None);
        }
        // Prototype sections carry .strtab offsets that pruning does not rewrite.
        if s.kind == SHT_CUDA_PROTOTYPE || name == b".nv.prototype" {
            return Ok(None);
        }
        if !is_debug_section(name)
            && is_mercury_section(s, name)
            && !is_supported_mercury_section(s, name)
        {
            return Ok(None);
        }
        sec_names.push(name);
        if let Some(rest) = name.strip_prefix(b".text.") {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            if text_by_fn.insert(fn_name, si).is_some() {
                return Ok(None);
            }
        } else if let Some(rest) = mercury_text_fn_name(name) {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            if merc_text_by_fn.insert(fn_name, si).is_some() {
                return Ok(None);
            }
        } else if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Ok(None);
            }
            symtab_idx = Some(si);
        } else if s.kind == SHT_CUDA_MERC_SYMTAB {
            if merc_symtab_idx.is_some() {
                return Ok(None);
            }
            merc_symtab_idx = Some(si);
        }
    }

    if text_by_fn.len() <= keep_functions.len() {
        return Ok(None);
    }
    let Some(symtab_idx) = symtab_idx else {
        return Ok(None);
    };
    let strtab_idx = elf.sections[symtab_idx].link;
    if strtab_idx == 0
        || strtab_idx >= elf.sections.len()
        || elf.sections[strtab_idx].kind != SHT_STRTAB
    {
        return Ok(None);
    }

    let abi_version = image[8];
    let e_flags = number(image, 48, 4)? as u32;
    // CUDA ELF ABI >= 8 encodes the .note.nv.cuinfo/.note.nv.cuver section index in e_flags[31:24].
    let cuinfo_note_sec = if abi_version >= 8 {
        let idx = ((e_flags >> 24) & 0xff) as usize;
        if idx != 0 {
            if idx >= elf.sections.len()
                || elf.sections[idx].kind != SHT_NOTE
                || !matches!(sec_names[idx], b".note.nv.cuinfo" | b".note.nv.cuver")
            {
                return Ok(None);
            }
            Some(idx)
        } else {
            None
        }
    } else {
        None
    };

    // Require 1-to-1 correspondence between .text.<fn> and Mercury text sections when present.
    let mut merc_text_to_std_text: BTreeMap<usize, usize> = BTreeMap::new();
    if !merc_text_by_fn.is_empty() {
        if merc_symtab_idx.is_none() || merc_text_by_fn.len() != text_by_fn.len() {
            return Ok(None);
        }
        for (&fn_name, &merc_si) in &merc_text_by_fn {
            let Some(&std_si) = text_by_fn.get(fn_name) else {
                return Ok(None);
            };
            merc_text_to_std_text.insert(merc_si, std_si);
        }
    }

    // Compacting .strtab shifts string offsets; bail if any non-debug section other than
    // .symtab and .nv.merc.symtab links to it, or if Mercury metadata lacks a valid symtab link.
    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = sec_names[si];
        if is_debug_section(name) {
            continue;
        }
        if si != symtab_idx && Some(si) != merc_symtab_idx && s.link == strtab_idx {
            return Ok(None);
        }
        match s.kind {
            SHT_REL | SHT_RELA => {
                if s.link != symtab_idx {
                    return Ok(None);
                }
            }
            SHT_CUDA_INFO | SHT_CUDA_CALLGRAPH => {
                if s.link != 0 && s.link != symtab_idx {
                    return Ok(None);
                }
            }
            SHT_CUDA_MERC_INFO
            | SHT_CUDA_MERC_CALLGRAPH
            | SHT_CUDA_MERC_REL
            | SHT_CUDA_MERC_RELA => {
                // Shipped cuBLASLt SM100/SM120 cubins carry an off-by-one sh_link pointing to
                // the immediately preceding SHT_CUDA_RESERVED_SHARED section instead of
                // .nv.merc.symtab; normalize those links to .nv.merc.symtab during emission.
                let Some(ms) = merc_symtab_idx else {
                    return Ok(None);
                };
                let valid_link = s.link == ms
                    || (matches!(
                        s.kind,
                        SHT_CUDA_MERC_INFO | SHT_CUDA_MERC_REL | SHT_CUDA_MERC_RELA
                    ) && s.link.checked_add(1) == Some(ms)
                        && elf.sections[s.link].kind == SHT_CUDA_RESERVED_SHARED);
                if !valid_link {
                    return Ok(None);
                }
            }
            SHT_CUDA_CAPMERC_TEXT => {
                if merc_symtab_idx.is_none() || (s.link != 0 && merc_symtab_idx != Some(s.link)) {
                    return Ok(None);
                }
            }
            _ if mercury_text_fn_name(name).is_some() => {
                if merc_symtab_idx.is_none() || (s.link != 0 && merc_symtab_idx != Some(s.link)) {
                    return Ok(None);
                }
            }
            _ => {}
        }
    }

    let mut keep_text: BTreeSet<usize> = BTreeSet::new();
    for &fn_name in keep_functions {
        let Some(&si) = text_by_fn.get(fn_name) else {
            return Ok(None);
        };
        keep_text.insert(si);
    }

    let Some(syms) = parse_symtab(elf, symtab_idx, strtab_idx)? else {
        return Ok(None);
    };
    let merc_syms = match merc_symtab_idx {
        Some(ms_idx) => {
            let Some(parsed) = parse_symtab(elf, ms_idx, strtab_idx)? else {
                return Ok(None);
            };
            parsed
        }
        None => Vec::new(),
    };

    Ok(Some(PrunableLayout {
        sec_names,
        symtab_idx,
        strtab_idx,
        syms,
        merc_symtab_idx,
        merc_syms,
        merc_text_to_std_text,
        cuinfo_note_sec,
        has_ro_segment,
        keep_text,
    }))
}

fn compute_reachable_text(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
) -> ExportResult<Option<BTreeSet<usize>>> {
    let mut keep_text = layout.keep_text.clone();
    let sec_names = &layout.sec_names;
    let syms = &layout.syms;
    let merc_syms = &layout.merc_syms;
    let merc_text_to_std_text = &layout.merc_text_to_std_text;

    // Relocations targeting global sections (e.g. .rela.nv.constant4, .nv.merc.rela.nv.constant.pic)
    // root any referenced text section immediately; per-function relocations (e.g. .rela.text.<fn>,
    // .nv.merc.rela.text.<fn>) are followed only if their owning function becomes reachable.
    let mut reloc_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let Some((stride, is_merc)) = reloc_stride_and_mercury(s.kind) else {
            continue;
        };
        if is_debug_section(sec_names[si]) {
            continue;
        }
        let target = s.info as usize;
        if target >= sec_names.len() {
            return Ok(None);
        }
        if is_debug_section(sec_names[target]) {
            continue;
        }
        let sym_table = if is_merc { merc_syms } else { syms };
        let rel_bytes = elf.contents(si)?;
        if rel_bytes.len() % stride != 0 {
            return Ok(None);
        }
        let owner_text = reloc_owner_text(elf, sec_names, merc_text_to_std_text, target);
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if r_sym >= sym_table.len() {
                return Ok(None);
            }
            if let Some(shx) =
                callee_text_section(sym_table, sec_names, merc_text_to_std_text, r_sym)
            {
                match owner_text {
                    Some(owner) => reloc_edges.entry(owner).or_default().push(shx),
                    None => {
                        keep_text.insert(shx);
                    }
                }
            }
        }
    }

    // Build direct-call edges from .nv.callgraph and .nv.merc.nv.callgraph; bail on non-empty
    // trailing or unknown subsections.
    let mut call_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let sym_table = match s.kind {
            SHT_CUDA_CALLGRAPH => syms,
            SHT_CUDA_MERC_CALLGRAPH => merc_syms,
            _ => continue,
        };
        let Some(pairs) = parse_callgraph(elf.contents(si)?) else {
            return Ok(None);
        };
        for (a, b) in pairs {
            if a != 0 {
                let (a, b) = (a as usize, b as usize);
                if a >= sym_table.len() || b >= sym_table.len() {
                    return Ok(None);
                }
                if let (Some(caller_shx), Some(callee_shx)) = (
                    callee_text_section(sym_table, sec_names, merc_text_to_std_text, a),
                    callee_text_section(sym_table, sec_names, merc_text_to_std_text, b),
                ) {
                    call_edges.entry(caller_shx).or_default().push(callee_shx);
                }
            }
        }
    }

    // Map standard .text.<fn> section index -> per-function .nv.info.<fn> and .nv.merc.nv.info.<fn>
    // sections (for EIATTR_EXTERNS).
    let mut info_for_text: BTreeMap<usize, Vec<(usize, bool)>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        let is_merc = match s.kind {
            SHT_CUDA_INFO if sec_names[si].starts_with(b".nv.info.") => false,
            SHT_CUDA_MERC_INFO if sec_names[si].starts_with(b".nv.merc.nv.info.") => true,
            _ => continue,
        };
        let target = s.info as usize;
        if let Some(std_si) = std_text_for_section(sec_names, merc_text_to_std_text, target) {
            info_for_text.entry(std_si).or_default().push((si, is_merc));
        }
    }

    // Transitive closure over per-function relocations, callgraphs, and EIATTR_EXTERNS (0x0f).
    let mut worklist: Vec<usize> = keep_text.iter().copied().collect();
    while let Some(text_si) = worklist.pop() {
        let mut enqueue = |shx: usize| {
            if keep_text.insert(shx) {
                worklist.push(shx);
            }
        };
        if let Some(callees) = call_edges.get(&text_si) {
            for &shx in callees {
                enqueue(shx);
            }
        }
        if let Some(targets) = reloc_edges.get(&text_si) {
            for &shx in targets {
                enqueue(shx);
            }
        }
        if let Some(info_secs) = info_for_text.get(&text_si) {
            for &(info_si, is_merc) in info_secs {
                let sym_table = if is_merc { merc_syms } else { syms };
                let Some(records) = parse_eiattr_records(elf.contents(info_si)?) else {
                    return Ok(None);
                };
                for rec in records {
                    if rec.fmt == 4 && rec.attr == 0x0f {
                        let payload = &rec.raw[4..];
                        if payload.len() % 4 != 0 {
                            return Ok(None);
                        }
                        for chunk in payload.chunks_exact(4) {
                            let ext_sym = u32::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3],
                            ]) as usize;
                            if let Some(shx) = callee_text_section(
                                sym_table,
                                sec_names,
                                merc_text_to_std_text,
                                ext_sym,
                            ) {
                                enqueue(shx);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Some(keep_text))
}

fn emit_pruned_cubin(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
    keep_text: &BTreeSet<usize>,
) -> ExportResult<Option<Vec<u8>>> {
    let sec_names = &layout.sec_names;
    let symtab_idx = layout.symtab_idx;
    let strtab_idx = layout.strtab_idx;
    let syms = &layout.syms;
    let merc_symtab_idx = layout.merc_symtab_idx;
    let merc_syms = &layout.merc_syms;

    // Drop dead .text.*/.nv.capmerc.text.* sections, debug sections, and any section whose
    // sh_info targets a dropped section.
    let mut keep_sec = vec![true; elf.sections.len()];
    for (si, name) in sec_names.iter().enumerate().skip(1) {
        if is_debug_section(name) {
            keep_sec[si] = false;
        } else if name.starts_with(b".text.") && !keep_text.contains(&si) {
            keep_sec[si] = false;
        } else if let Some(&std_si) = layout.merc_text_to_std_text.get(&si)
            && !keep_text.contains(&std_si)
        {
            keep_sec[si] = false;
        }
    }
    loop {
        let mut changed = false;
        for (si, s) in elf.sections.iter().enumerate().skip(1) {
            if !keep_sec[si] {
                continue;
            }
            if sh_info_is_section(s, sec_names[si]) {
                let target = s.info as usize;
                if target > 0 && target < keep_sec.len() && !keep_sec[target] {
                    keep_sec[si] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    if !keep_sec[symtab_idx]
        || !keep_sec[strtab_idx]
        || !keep_sec[elf.names]
        || merc_symtab_idx.is_some_and(|ms| !keep_sec[ms])
        || layout.cuinfo_note_sec.is_some_and(|ni| !keep_sec[ni])
        || keep_sec.iter().all(|&k| k)
    {
        return Ok(None);
    }

    let mut old_to_new_sec: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut new_secs_old_idx: Vec<usize> = Vec::new();
    for (si, &keep) in keep_sec.iter().enumerate() {
        if keep {
            old_to_new_sec[si] = Some(new_secs_old_idx.len());
            new_secs_old_idx.push(si);
        }
    }

    // Rebuild .shstrtab with surviving section names.
    let mut shstr_buf = vec![0u8];
    let mut new_sec_name_off = vec![0u32; elf.sections.len()];
    for &old_si in &new_secs_old_idx {
        let name = sec_names[old_si];
        if !name.is_empty() {
            new_sec_name_off[old_si] = shstr_buf.len() as u32;
            shstr_buf.extend_from_slice(name);
            shstr_buf.push(0);
        }
    }

    // Rebuild .symtab and optional .nv.merc.symtab (keeping exact symbol indices) and compact .strtab.
    let mut str_buf = vec![0u8];
    let mut str_cache: BTreeMap<&[u8], u32> = BTreeMap::new();
    str_cache.insert(b"", 0);
    let (mut new_symtab, dead_syms) =
        rebuild_symtab(syms, &old_to_new_sec, &mut str_buf, &mut str_cache);
    let (mut new_merc_symtab, dead_merc_syms) = if merc_symtab_idx.is_some() {
        rebuild_symtab(merc_syms, &old_to_new_sec, &mut str_buf, &mut str_cache)
    } else {
        (Vec::new(), BTreeSet::new())
    };

    // Bail cleanly if any surviving relocation targets a dropped symbol.
    for &old_si in &new_secs_old_idx {
        if old_si == 0 {
            continue;
        }
        let s = &elf.sections[old_si];
        let Some((stride, is_merc)) = reloc_stride_and_mercury(s.kind) else {
            continue;
        };
        let (sym_count, dead) = if is_merc {
            (merc_syms.len(), &dead_merc_syms)
        } else {
            (syms.len(), &dead_syms)
        };
        let rel_bytes = elf.contents(old_si)?;
        if rel_bytes.len() % stride != 0 {
            return Ok(None);
        }
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if r_sym >= sym_count || dead.contains(&r_sym) {
                return Ok(None);
            }
        }
    }

    // Prepare payloads for surviving sections.
    let mut payloads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for &old_si in &new_secs_old_idx {
        let s = &elf.sections[old_si];
        if old_si == 0 || is_nobits_kind(s.kind) {
            continue;
        }
        if old_si == elf.names {
            payloads.insert(old_si, std::mem::take(&mut shstr_buf));
        } else if old_si == strtab_idx {
            payloads.insert(old_si, std::mem::take(&mut str_buf));
        } else if old_si == symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_symtab));
        } else if Some(old_si) == merc_symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_merc_symtab));
        } else if s.kind == SHT_CUDA_INFO && sec_names[old_si] == b".nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_MERC_INFO && sec_names[old_si] == b".nv.merc.nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_merc_syms)
            else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_MERC_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_merc_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        }
    }

    // Detect exact offset/size aliases (e.g. .nv.merc.nv.constant.pic aliasing .nv.constant4
    // and .nv.merc.nv.global.init aliasing .nv.global.init) and reject partial overlaps.
    let seg_class = |flags: u64| flags & (SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR);
    let mut alias_of: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut group_align: Vec<usize> = elf
        .sections
        .iter()
        .map(|s| s.align.max(1) as usize)
        .collect();
    for (pos_a, &si_a) in new_secs_old_idx.iter().enumerate() {
        if si_a == 0 {
            continue;
        }
        let a = &elf.sections[si_a];
        if is_nobits_kind(a.kind) || a.size == 0 {
            continue;
        }
        for &si_b in &new_secs_old_idx[pos_a + 1..] {
            let b = &elf.sections[si_b];
            if is_nobits_kind(b.kind) || b.size == 0 {
                continue;
            }
            if !overlap(a.offset, a.size, b.offset, b.size) {
                continue;
            }
            if a.offset != b.offset
                || a.size != b.size
                || payloads.contains_key(&si_a)
                || payloads.contains_key(&si_b)
                || seg_class(a.flags) != seg_class(b.flags)
            {
                return Ok(None);
            }
            let primary = alias_of[si_a].unwrap_or(si_a);
            alias_of[si_b] = Some(primary);
            group_align[primary] = group_align[primary].max(b.align.max(1) as usize);
        }
    }

    // Partition primary surviving sections into standard non-ALLOC, PT_LOAD segments
    // (optional RO, RX, RW), and trailing Mercury non-ALLOC sections (NVIDIA's ELF loader
    // and cuobjdump require non-ALLOC Mercury sections after the PT_LOAD segments).
    let mut non_alloc_std = Vec::new();
    let mut non_alloc_merc = Vec::new();
    let mut non_alloc_merc_nobits = Vec::new();
    let mut ro_alloc = Vec::new();
    let mut rx_alloc = Vec::new();
    let mut rw_alloc = Vec::new();
    for &old_si in &new_secs_old_idx {
        if old_si == 0 || alias_of[old_si].is_some() {
            continue;
        }
        let s = &elf.sections[old_si];
        let is_nobits = is_nobits_kind(s.kind);
        let is_merc_payload = (s.flags & SHF_CUDA_MERCURY) != 0;
        if (s.flags & SHF_ALLOC) == 0 || (is_merc_payload && is_nobits) {
            if is_merc_payload {
                if is_nobits {
                    non_alloc_merc_nobits.push(old_si);
                } else {
                    non_alloc_merc.push(old_si);
                }
            } else {
                non_alloc_std.push(old_si);
            }
        } else if (s.flags & SHF_WRITE) != 0 {
            rw_alloc.push(old_si);
        } else if layout.has_ro_segment && (s.flags & SHF_EXECINSTR) == 0 {
            if is_nobits {
                return Ok(None);
            }
            ro_alloc.push(old_si);
        } else {
            if is_nobits {
                return Ok(None);
            }
            rx_alloc.push(old_si);
        }
    }

    let mut out = vec![0u8; 64];
    let mut new_offsets = vec![0usize; elf.sections.len()];
    let mut new_sizes = vec![0usize; elf.sections.len()];

    let place = |old_si: usize,
                 out: &mut Vec<u8>,
                 new_offsets: &mut [usize],
                 new_sizes: &mut [usize]|
     -> ExportResult<()> {
        let s = &elf.sections[old_si];
        let align = group_align[old_si];
        if is_nobits_kind(s.kind) {
            pad_to(out, align);
            new_offsets[old_si] = out.len();
            new_sizes[old_si] = s.size;
            return Ok(());
        }
        pad_to(out, align);
        new_offsets[old_si] = out.len();
        if let Some(owned) = payloads.get(&old_si) {
            new_sizes[old_si] = owned.len();
            out.extend_from_slice(owned);
        } else {
            let slice = elf.contents(old_si)?;
            new_sizes[old_si] = slice.len();
            out.extend_from_slice(slice);
        }
        Ok(())
    };

    for &old_si in &non_alloc_std {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    let has_ro = !ro_alloc.is_empty();
    let mut ro_start = 0usize;
    let mut ro_end = 0usize;
    let mut ro_align = 8usize;
    if has_ro {
        ro_align = ro_alloc
            .iter()
            .map(|&si| group_align[si])
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, ro_align);
        ro_start = out.len();
        for &old_si in &ro_alloc {
            place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
        }
        ro_end = out.len();
    }

    let has_rx = !rx_alloc.is_empty();
    let mut rx_start = 0usize;
    let mut rx_end = 0usize;
    let mut rx_align = 8usize;
    if has_rx {
        rx_align = rx_alloc
            .iter()
            .map(|&si| group_align[si])
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, rx_align);
        rx_start = out.len();
        for &old_si in &rx_alloc {
            place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
        }
        rx_end = out.len();
    }

    let has_rw = !rw_alloc.is_empty();
    let mut rw_start = 0usize;
    let mut rw_filesz = 0usize;
    let mut rw_memsz = 0usize;
    let mut rw_align = 8usize;
    if has_rw {
        rw_align = rw_alloc
            .iter()
            .map(|&si| group_align[si])
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, rw_align);
        rw_start = out.len();
        for &old_si in &rw_alloc {
            if !is_nobits_kind(elf.sections[old_si].kind) {
                place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
            }
        }
        rw_filesz = out.len() - rw_start;
        let nobits_align = rw_alloc
            .iter()
            .filter(|&&si| is_nobits_kind(elf.sections[si].kind))
            .map(|&si| elf.sections[si].align.max(1) as usize)
            .max()
            .unwrap_or(1);
        let Some(nobits_off) = out.len().checked_next_multiple_of(nobits_align) else {
            return Ok(None);
        };
        let mut mem_cur = nobits_off;
        for &old_si in &rw_alloc {
            let s = &elf.sections[old_si];
            if is_nobits_kind(s.kind) {
                let align = s.align.max(1) as usize;
                // NOBITS sections occupy zero file bytes; keep their sh_offset at the end of
                // rw_filesz (never advancing past e_shoff/EOF) while accumulating rw_memsz.
                new_offsets[old_si] = nobits_off;
                new_sizes[old_si] = s.size;
                let Some(aligned) = mem_cur.checked_next_multiple_of(align) else {
                    return Ok(None);
                };
                let Some(next) = aligned.checked_add(s.size) else {
                    return Ok(None);
                };
                mem_cur = next;
            }
        }
        rw_memsz = mem_cur - rw_start;
        if nobits_off > out.len() {
            out.resize(nobits_off, 0);
        }
    }

    for &old_si in &non_alloc_merc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }
    for &old_si in &non_alloc_merc_nobits {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    // Mirror exact offsets and sizes onto aliased sections.
    for &old_si in &new_secs_old_idx {
        if let Some(primary) = alias_of[old_si] {
            new_offsets[old_si] = new_offsets[primary];
            new_sizes[old_si] = new_sizes[primary];
        }
    }

    // Section header table.
    pad_to(&mut out, 8);
    let new_shoff = out.len();
    for &old_si in &new_secs_old_idx {
        let mut sh = [0u8; 64];
        if old_si != 0 {
            let s = &elf.sections[old_si];
            let sh_link = if s.link == 0 {
                0
            } else if matches!(
                s.kind,
                SHT_CUDA_MERC_INFO | SHT_CUDA_MERC_REL | SHT_CUDA_MERC_RELA
            ) && merc_symtab_idx.is_some_and(|ms| {
                s.link.checked_add(1) == Some(ms)
                    && elf.sections[s.link].kind == SHT_CUDA_RESERVED_SHARED
            }) {
                let Some(mapped) = old_to_new_sec[merc_symtab_idx.unwrap()] else {
                    return Ok(None);
                };
                mapped as u32
            } else {
                let Some(mapped) = old_to_new_sec.get(s.link).copied().flatten() else {
                    return Ok(None);
                };
                mapped as u32
            };
            let sh_info = if sh_info_is_section(s, sec_names[old_si]) {
                if s.info == 0 {
                    0
                } else {
                    let Some(mapped) = old_to_new_sec.get(s.info as usize).copied().flatten()
                    else {
                        return Ok(None);
                    };
                    mapped as u32
                }
            } else if s.kind == SHT_SYMTAB
                || s.kind == SHT_CUDA_MERC_SYMTAB
                || sec_names[old_si].starts_with(b".text.")
                || mercury_text_fn_name(sec_names[old_si]).is_some()
            {
                s.info
            } else if s.info != 0 {
                // Bail on unrecognized non-zero sh_info rather than emitting a stale index.
                return Ok(None);
            } else {
                0
            };
            put(&mut sh, 0, new_sec_name_off[old_si] as u64, 4);
            put(&mut sh, 4, s.kind as u64, 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 16, s.addr, 8);
            put(&mut sh, 24, new_offsets[old_si] as u64, 8);
            put(&mut sh, 32, new_sizes[old_si] as u64, 8);
            put(&mut sh, 40, sh_link as u64, 4);
            put(&mut sh, 44, sh_info as u64, 4);
            put(&mut sh, 48, s.align, 8);
            put(&mut sh, 56, s.stride as u64, 8);
        }
        out.extend_from_slice(&sh);
    }

    // Program header table at the end, matching NVIDIA's layout.
    pad_to(&mut out, 8);
    let new_phoff = out.len();
    let new_phnum: usize =
        2 + usize::from(has_ro) + usize::from(has_rx) + usize::from(has_rw);
    let ph_bytes = new_phnum * 56;
    let phdr_flags = if layout.has_ro_segment { PF_R } else { PF_RX };
    let push_ph = |out: &mut Vec<u8>,
                   p_type: u32,
                   p_flags: u32,
                   off: usize,
                   filesz: usize,
                   memsz: usize,
                   align: usize| {
        let mut ph = [0u8; 56];
        put(&mut ph, 0, p_type as u64, 4);
        put(&mut ph, 4, p_flags as u64, 4);
        put(&mut ph, 8, off as u64, 8);
        put(&mut ph, 32, filesz as u64, 8);
        put(&mut ph, 40, memsz as u64, 8);
        put(&mut ph, 48, align as u64, 8);
        out.extend_from_slice(&ph);
    };
    push_ph(&mut out, PT_PHDR, phdr_flags, new_phoff, ph_bytes, ph_bytes, 8);
    if has_ro {
        push_ph(
            &mut out,
            PT_LOAD,
            PF_R,
            ro_start,
            ro_end - ro_start,
            ro_end - ro_start,
            ro_align,
        );
    }
    if has_rx {
        push_ph(
            &mut out,
            PT_LOAD,
            PF_RX,
            rx_start,
            rx_end - rx_start,
            rx_end - rx_start,
            rx_align,
        );
    }
    if has_rw {
        push_ph(
            &mut out, PT_LOAD, PF_RW, rw_start, rw_filesz, rw_memsz, rw_align,
        );
    }
    push_ph(&mut out, PT_LOAD, phdr_flags, new_phoff, ph_bytes, ph_bytes, 8);

    // Patch ELF64 header.
    out[..64].copy_from_slice(&elf.image[..64]);
    let new_shstrndx = old_to_new_sec[elf.names].unwrap();
    put(&mut out, 32, new_phoff as u64, 8);
    put(&mut out, 40, new_shoff as u64, 8);
    if let Some(old_note_idx) = layout.cuinfo_note_sec {
        let Some(new_note_idx) = old_to_new_sec[old_note_idx] else {
            return Ok(None);
        };
        let Ok(new_note_byte) = u8::try_from(new_note_idx) else {
            return Ok(None);
        };
        let orig_flags = number(elf.image, 48, 4)? as u32;
        let patched_flags = (orig_flags & 0x00ff_ffff) | ((new_note_byte as u32) << 24);
        put(&mut out, 48, patched_flags as u64, 4);
    }
    put(&mut out, 54, 56, 2);
    put(&mut out, 56, new_phnum as u64, 2);
    put(&mut out, 58, 64, 2);
    put(&mut out, 60, new_secs_old_idx.len() as u64, 2);
    put(&mut out, 62, new_shstrndx as u64, 2);
    Ok(Some(out))
}

fn validate_symtab_entries(elf: &Elf<'_>, symtab_idx: usize) -> ExportResult<Vec<bool>> {
    let symtab = &elf.sections[symtab_idx];
    let strtab_idx = symtab.link;
    if symtab.stride != 24 || symtab.size % 24 != 0 {
        return Err(invalid("pruned cubin has invalid symbol table geometry"));
    }
    let sym_bytes = elf.contents(symtab_idx)?;
    let sym_count = sym_bytes.len() / 24;
    let mut zeroed_syms = vec![false; sym_count];
    for (idx, chunk) in sym_bytes.chunks_exact(24).enumerate() {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        elf.string(strtab_idx, st_name)?;
        if st_shndx != 0 && st_shndx < SHN_LORESERVE && (st_shndx as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin symbol st_shndx out of bounds"));
        }
        if idx > 0 && st_name == 0 && (st_info & 0x0f) == 0 && st_shndx == 0 {
            zeroed_syms[idx] = true;
        }
    }
    Ok(zeroed_syms)
}

fn validate_pruned_cubin(image: &[u8]) -> ExportResult<()> {
    let elf = Elf::parse(image)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if phentsize != 56
        || phnum == 0
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Err(invalid("pruned cubin has invalid program header table"));
    }
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_offset = number(image, p + 8, 8)? as usize;
        let p_filesz = number(image, p + 32, 8)? as usize;
        let p_memsz = number(image, p + 40, 8)? as usize;
        let p_align = number(image, p + 48, 8)? as usize;
        if p_filesz > p_memsz
            || p_offset
                .checked_add(p_filesz)
                .is_none_or(|end| end > image.len())
            || p_align == 0
            || !p_align.is_power_of_two()
            || p_offset % p_align != 0
        {
            return Err(invalid("pruned cubin has invalid program header extent"));
        }
    }

    if image[8] >= 8 {
        let e_flags = number(image, 48, 4)? as u32;
        let note_idx = ((e_flags >> 24) & 0xff) as usize;
        if note_idx != 0
            && (note_idx >= elf.sections.len()
                || elf.sections[note_idx].kind != SHT_NOTE
                || !matches!(
                    elf.string(elf.names, elf.sections[note_idx].name)?,
                    b".note.nv.cuinfo" | b".note.nv.cuver"
                ))
        {
            return Err(invalid("pruned cubin ABI-8 e_flags note index is invalid"));
        }
    }

    let mut symtab_idx = None;
    let mut merc_symtab_idx = None;
    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = elf.string(elf.names, s.name)?;
        let align = s.align.max(1) as usize;
        if !align.is_power_of_two() || s.offset % align != 0 {
            return Err(invalid("pruned cubin section violates alignment"));
        }
        if !is_nobits_kind(s.kind) {
            elf.contents(si)?;
        } else if s.offset > image.len() {
            return Err(invalid("pruned cubin NOBITS section offset exceeds image"));
        }
        if s.link >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_link out of bounds"));
        }
        if sh_info_is_section(s, name) && s.info != 0 && (s.info as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_info out of bounds"));
        }
        if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Err(invalid("pruned cubin has duplicate symbol tables"));
            }
            symtab_idx = Some(si);
        } else if s.kind == SHT_CUDA_MERC_SYMTAB {
            if merc_symtab_idx.is_some() {
                return Err(invalid("pruned cubin has duplicate Mercury symbol tables"));
            }
            merc_symtab_idx = Some(si);
        }
    }

    let symtab_idx =
        symtab_idx.ok_or_else(|| invalid("pruned cubin is missing a symbol table"))?;
    let zeroed_syms = validate_symtab_entries(&elf, symtab_idx)?;
    let zeroed_merc_syms = match merc_symtab_idx {
        Some(ms_idx) => Some(validate_symtab_entries(&elf, ms_idx)?),
        None => None,
    };

    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        if let Some((stride, is_merc)) = reloc_stride_and_mercury(s.kind) {
            let (expected_symtab, zeroed) = if is_merc {
                let ms_idx = merc_symtab_idx
                    .ok_or_else(|| invalid("pruned cubin Mercury relocation lacks symbol table"))?;
                (ms_idx, zeroed_merc_syms.as_deref().unwrap())
            } else {
                (symtab_idx, zeroed_syms.as_slice())
            };
            if s.link != expected_symtab || (s.info as usize) >= elf.sections.len() {
                return Err(invalid("pruned cubin relocation header is out of bounds"));
            }
            let rel_bytes = elf.contents(si)?;
            if rel_bytes.len() % stride != 0 {
                return Err(invalid("pruned cubin relocation table is misaligned"));
            }
            for chunk in rel_bytes.chunks_exact(stride) {
                let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
                let r_sym = (r_info >> 32) as usize;
                if r_sym >= zeroed.len() || zeroed[r_sym] {
                    return Err(invalid("pruned cubin relocation targets dropped symbol"));
                }
            }
        } else if s.kind == SHT_CUDA_CALLGRAPH || s.kind == SHT_CUDA_MERC_CALLGRAPH {
            let is_merc = s.kind == SHT_CUDA_MERC_CALLGRAPH;
            let (expected_symtab, zeroed) = if is_merc {
                let ms_idx = merc_symtab_idx
                    .ok_or_else(|| invalid("pruned cubin Mercury callgraph lacks symbol table"))?;
                (ms_idx, zeroed_merc_syms.as_deref().unwrap())
            } else {
                (symtab_idx, zeroed_syms.as_slice())
            };
            if (is_merc && s.link != expected_symtab)
                || (!is_merc && s.link != 0 && s.link != expected_symtab)
            {
                return Err(invalid("pruned cubin callgraph sh_link mismatch"));
            }
            let pairs = parse_callgraph(elf.contents(si)?)
                .ok_or_else(|| invalid("pruned cubin has malformed callgraph"))?;
            for (a, b) in pairs {
                if a != 0 {
                    let (a, b) = (a as usize, b as usize);
                    if a >= zeroed.len() || b >= zeroed.len() || zeroed[a] || zeroed[b] {
                        return Err(invalid("pruned cubin callgraph targets dropped symbol"));
                    }
                }
            }
        }
    }

    Ok(())
}

/// Strip debug sections and assertion filenames, then compact out unreferenced
/// kernel sections when the cubin follows standard NVIDIA ELF64 layout (including
/// Blackwell Mercury `.nv.merc.*`/`.nv.capmerc.*` sections).
///
/// Standalone modules (`keep_functions` empty) and cubins with stripped section
/// names, missing program headers, unrecognized Mercury sections, indirect-call
/// metadata, prototype sections, or non-standard segment layouts are returned
/// debug-stripped without structural pruning.
pub(crate) fn strip_and_prune(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Vec<u8>> {
    let clean = strip_debug(image)?;
    if keep_functions.is_empty() {
        return Ok(clean);
    }
    match try_prune_unused_kernels(&clean, keep_functions)? {
        Some(pruned) => {
            validate_pruned_cubin(&pruned)?;
            Ok(pruned)
        }
        None => Ok(clean),
    }
}

fn try_prune_unused_kernels(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<Vec<u8>>> {
    let elf = Elf::parse(image)?;
    let Some(layout) = parse_prunable_layout(&elf, keep_functions)? else {
        return Ok(None);
    };
    let Some(keep_text) = compute_reachable_text(&elf, &layout)? else {
        return Ok(None);
    };
    emit_pruned_cubin(&elf, &layout, &keep_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubin() -> Vec<u8> {
        let names = b"\0.strtab\0.symtab\0.text.descriptive_kernel\0.shstrtab\0.nv.global\0.debug_info\0.nv.info.descriptive_kernel\0";
        let strings = b"\0/private/source/descriptive_kernel\0weight_layout\0__assertfail\0.nv.reservedSmem.offset0\0";
        let find =
            |data: &[u8], name: &[u8]| data.windows(name.len()).position(|w| w == name).unwrap();
        let mut symbols = vec![0; 24];
        for (name, kind, index, size) in [
            (b"/private/source".as_slice(), 4u8, 0xfff1u64, 0),
            (b"descriptive_kernel", 0x12, 3, 16),
            (b"weight_layout", 0x11, 5, 8),
            (b"__assertfail", 0x12, 0, 0),
            (b".nv.reservedSmem.offset0", 0x11, 5, 8),
        ] {
            let mut symbol = vec![0; 24];
            put(&mut symbol, 0, find(strings, name) as u64, 4);
            symbol[4] = kind;
            put(&mut symbol, 6, index, 2);
            put(&mut symbol, 16, size, 8);
            symbols.extend(symbol);
        }
        let entries = [
            (b"".as_slice(), 0, 0, vec![], 0, 0),
            (b".strtab", 3, 0, strings.to_vec(), 0, 0),
            (b".symtab", 2, 0, symbols, 1, 24),
            (b".text.descriptive_kernel", 1, 6, (0..16).collect(), 0, 0),
            (b".shstrtab", 3, 0, names.to_vec(), 0, 0),
            (b".nv.global", 1, 3, b"constant".to_vec(), 0, 0),
            (b".debug_info", 1, 0, b"/private/kernel.py\0".to_vec(), 0, 0),
            (
                b".nv.info.descriptive_kernel",
                0x70000000,
                0,
                b"cuda metadata".to_vec(),
                2,
                0,
            ),
        ];
        let mut image = vec![0; 64 + entries.len() * 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 40, 64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, entries.len() as u64, 2);
        put(&mut image, 62, 4, 2);
        for (i, (name, kind, flags, data, link, stride)) in entries.iter().enumerate() {
            let p = 64 + i * 64;
            put(
                &mut image,
                p,
                if name.is_empty() {
                    0
                } else {
                    find(names, name) as u64
                },
                4,
            );
            put(&mut image, p + 4, *kind, 4);
            put(&mut image, p + 8, *flags, 8);
            let offset = image.len();
            put(&mut image, p + 24, offset as u64, 8);
            put(&mut image, p + 32, data.len() as u64, 8);
            put(&mut image, p + 40, *link, 4);
            put(&mut image, p + 56, *stride, 8);
            image.extend(data);
        }
        image
    }
    #[test]
    fn debug_stripping_preserves_executable_layout_and_symbol_names() {
        let original = cubin();
        let clean = strip_debug(&original).unwrap();
        for name in [b"descriptive_kernel".as_slice(), b"weight_layout"] {
            assert!(clean.windows(name.len()).any(|bytes| bytes == name));
        }
        assert_eq!(global_symbols(&clean).unwrap(), vec![".nv.reservedSmem.offset0", "weight_layout"]);
        let before = Elf::parse(&original).unwrap();
        let after = Elf::parse(&clean).unwrap();
        for i in [1, 2, 3, 4, 5, 7] {
            assert_eq!(before.contents(i).unwrap(), after.contents(i).unwrap());
            assert_eq!(before.sections[i].offset, after.sections[i].offset);
        }
        assert_eq!(after.sections[6].size, 0);
        assert!(clean[before.sections[6].offset..before.sections[6].offset + before.sections[6].size]
            .iter().all(|byte| *byte == 0));
    }
    #[test]
    fn debug_stripping_redacts_embedded_assertion_filenames() {
        let mut image = cubin();
        let symbol = image
            .windows(13)
            .position(|w| w == b"weight_layout")
            .unwrap();
        image[symbol..symbol + 13].copy_from_slice(b"assertFile_1\0");
        assert!(
            strip_debug(&image)
                .unwrap_err()
                .to_string()
                .contains("terminated string")
        );
        let start = Elf::parse(&image).unwrap().sections[5].offset;
        image[start..start + 8].copy_from_slice(b"/tmp/a\0\0");
        let clean = strip_debug(&image).unwrap();
        assert_eq!(&clean[start..start + 8], b"kernel\0\0");
    }

    #[test]
    fn assertion_source_redaction_preserves_size_and_termination() {
        for size in 1..20 {
            let mut source = vec![b'x'; size];
            source[size - 1] = 0;
            let clean = strip_global_source("assertFile_1", &source).unwrap();
            assert_eq!(clean.len(), size);
            assert_eq!(*clean.last().unwrap(), 0);
            assert!(clean.starts_with(&b"kernel"[..6.min(size - 1)]));
        }
        assert!(strip_global_source("assertFile_1", b"unterminated").is_err());
        assert_eq!(
            strip_global_source("other", b"/private/file").unwrap(),
            b"/private/file"
        );
    }

    #[derive(Default)]
    struct FixtureOptions {
        use_externs_attr: bool,
        extra_section: Option<(Vec<u8>, u32, u64, u32, u32, u64, u64, Vec<u8>)>,
        extra_callgraph_pairs: Vec<(u32, u32)>,
        direct_sentinel_first: bool,
        corrupt_live_info: bool,
        rw_nobits_align: Option<u64>,
    }

    fn multi_kernel_cubin_with(opts: FixtureOptions) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section indices:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: .symtab
        // 4: .nv.info (global)
        // 5: .nv.callgraph
        // 6: .nv.info.live_kernel (info=10)
        // 7: .nv.info.helper_fn (info=11)
        // 8: .nv.info.dead_kernel (info=12)
        // 9: .nv.constant0.live_kernel (info=10)
        // 10: .text.live_kernel
        // 11: .text.helper_fn
        // 12: .text.dead_kernel
        // 13: .nv.constant0.dead_kernel (info=12)
        // 14: .nv.global (RW)
        // 15: .debug_info
        // 16: optional extra section
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");

        let mut symtab = vec![0u8; 24]; // sym 0 = NULL
        for (name_off, info, shndx, sz) in [
            (sym_live, 0x12u8, 10u16, 64u64),   // sym 1
            (sym_helper, 0x12u8, 11u16, 32u64), // sym 2
            (sym_dead, 0x12u8, 12u16, 4096u64), // sym 3
            (sym_glob, 0x11u8, 14u16, 16u64),   // sym 4
        ] {
            let mut e = [0u8; 24];
            put(&mut e, 0, name_off as u64, 4);
            e[4] = info;
            put(&mut e, 6, shndx as u64, 2);
            put(&mut e, 16, sz, 8);
            symtab.extend_from_slice(&e);
        }

        // Global .nv.info with EIATTR_REGCOUNT (0x2f) for sym 1 (live) and sym 3 (dead).
        let mut global_info = Vec::new();
        for (sym_i, regs) in [(1u32, 32u32), (3u32, 64u32)] {
            global_info.extend_from_slice(&[4, 0x2f, 8, 0]);
            global_info.extend_from_slice(&sym_i.to_le_bytes());
            global_info.extend_from_slice(&regs.to_le_bytes());
        }

        // Either wire live_kernel -> helper_fn through .nv.callgraph OR through EIATTR_EXTERNS (0x0f).
        let mut callgraph = Vec::new();
        let push_pair = |buf: &mut Vec<u8>, a: u32, b: u32| {
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
        };
        if opts.direct_sentinel_first {
            push_pair(&mut callgraph, 0, 0xffff_ffff);
        }
        if !opts.use_externs_attr {
            push_pair(&mut callgraph, 1, 2);
        }
        // Dead edge: dead_kernel -> dead_kernel
        push_pair(&mut callgraph, 3, 3);
        if !opts.direct_sentinel_first {
            push_pair(&mut callgraph, 0, 0xffff_ffff);
        }
        for (a, b) in opts.extra_callgraph_pairs {
            push_pair(&mut callgraph, a, b);
        }

        let mut live_info = Vec::new();
        if opts.corrupt_live_info {
            // Unrecognized EIFMT byte placed before EIATTR_EXTERNS.
            live_info.extend_from_slice(&[0x99, 0x01, 0x00, 0x00]);
        }
        if opts.use_externs_attr {
            live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            live_info.extend_from_slice(&2u32.to_le_bytes());
        } else {
            live_info.extend_from_slice(&[3, 0x19, 0x10, 0]);
        }

        let mut name_offs = vec![
            0,
            add_sh(b".shstrtab"),
            add_sh(b".strtab"),
            add_sh(b".symtab"),
            add_sh(b".nv.info"),
            add_sh(b".nv.callgraph"),
            add_sh(b".nv.info.live_kernel"),
            add_sh(b".nv.info.helper_fn"),
            add_sh(b".nv.info.dead_kernel"),
            add_sh(b".nv.constant0.live_kernel"),
            add_sh(b".text.live_kernel"),
            add_sh(b".text.helper_fn"),
            add_sh(b".text.dead_kernel"),
            add_sh(b".nv.constant0.dead_kernel"),
            add_sh(b".nv.global"),
            add_sh(b".debug_info"),
        ];

        let (rw_kind, rw_align, rw_payload) = match opts.rw_nobits_align {
            Some(align) => (SHT_NOBITS, align, vec![]),
            None => (1u32, 8u64, vec![0x55; 16]),
        };

        let mut payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            global_info,
            callgraph,
            live_info,
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            vec![0xaa; 64],
            vec![0x11; 64],
            vec![0x22; 32],
            vec![0xdd; 4096],
            vec![0xcc; 256],
            rw_payload,
            b"/tmp/private.cu\0".to_vec(),
        ];

        // (kind, flags, link, info, align, stride, explicit_size)
        let mut meta: Vec<(u32, u64, u32, u32, u64, u64, Option<u64>)> = vec![
            (0, 0, 0, 0, 0, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_SYMTAB, 0, 2, 1, 8, 24, None),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 10, 4, 0, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 11, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 12, 4, 0, None),
            (1, SHF_ALLOC, 0, 10, 4, 0, None),
            (1, SHF_ALLOC | 4, 3, (32 << 24) | 1, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (16 << 24) | 2, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (64 << 24) | 3, 128, 0, None),
            (1, SHF_ALLOC, 0, 12, 4, 0, None),
            (
                rw_kind,
                SHF_ALLOC | SHF_WRITE,
                0,
                0,
                rw_align,
                0,
                opts.rw_nobits_align.map(|_| 16),
            ),
            (1, 0, 0, 0, 1, 0, None),
        ];

        if let Some((ename, kind, flags, link, info, align, stride, data)) = opts.extra_section {
            let off = payloads[1].len() as u32;
            payloads[1].extend_from_slice(&ename);
            payloads[1].push(0);
            name_offs.push(off);
            let explicit_size = (kind == SHT_NOBITS).then_some(32);
            payloads.push(if kind == SHT_NOBITS { vec![] } else { data });
            meta.push((kind, flags, link, info, align, stride, explicit_size));
        }

        let sec_count = meta.len();
        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; sec_count];
        for i in 1..sec_count {
            let align = meta[i].4.max(1) as usize;
            if meta[i].0 == SHT_NOBITS {
                offsets[i] = image.len().next_multiple_of(align);
                continue;
            }
            pad_to(&mut image, align);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..sec_count {
            let mut sh = [0u8; 64];
            let sz = meta[i].6.unwrap_or(payloads[i].len() as u64);
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        let rw_filesz = if opts.rw_nobits_align.is_some() { 0 } else { 16 };
        for (p_type, p_flags, off, filesz, memsz) in [
            (PT_PHDR, 5u32, phoff, 4 * 56, 4 * 56),
            (PT_LOAD, 5, offsets[9], offsets[14] - offsets[9], offsets[14] - offsets[9]),
            (PT_LOAD, 6, offsets[14], rw_filesz, 16),
            (PT_LOAD, 5, phoff, 4 * 56, 4 * 56),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, filesz as u64, 8);
            put(&mut ph, 40, memsz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 4, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, sec_count as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    fn multi_kernel_cubin(use_externs_attr: bool) -> Vec<u8> {
        multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr,
            ..Default::default()
        })
    }

    #[test]
    fn pruning_removes_dead_kernels_and_keeps_callees_and_globals() {
        for use_externs in [false, true] {
            let original = multi_kernel_cubin(use_externs);
            let keep = BTreeSet::from(["live_kernel"]);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 4000);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(11).any(|w| w == b".debug_info"));

            let elf = Elf::parse(&pruned).unwrap();
            let names: BTreeSet<String> = elf
                .sections
                .iter()
                .map(|s| {
                    std::str::from_utf8(elf.string(elf.names, s.name).unwrap())
                        .unwrap()
                        .to_owned()
                })
                .collect();
            assert!(names.contains(".text.live_kernel"));
            assert!(names.contains(".text.helper_fn"));
            assert!(names.contains(".nv.info.live_kernel"));
            assert!(names.contains(".nv.constant0.live_kernel"));
            assert!(names.contains(".nv.global"));
            assert!(!names.contains(".text.dead_kernel"));
            assert!(!names.contains(".nv.info.dead_kernel"));
            assert!(!names.contains(".nv.constant0.dead_kernel"));

            // Verify live companion sh_info remapped to the new .text.live_kernel section index.
            let live_text_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".text.live_kernel")
                .unwrap();
            let live_c0_si = elf
                .sections
                .iter()
                .position(|s| {
                    elf.string(elf.names, s.name).unwrap() == b".nv.constant0.live_kernel"
                })
                .unwrap();
            assert_eq!(elf.sections[live_c0_si].info as usize, live_text_si);

            // Verify RX PT_LOAD aligns to .text.* alignment so (sh_offset - p_offset) % sh_align == 0.
            let phoff = number(&pruned, 32, 8).unwrap() as usize;
            let rx_off = number(&pruned, phoff + 56 + 8, 8).unwrap() as usize;
            let rx_align = number(&pruned, phoff + 56 + 48, 8).unwrap() as usize;
            assert_eq!(rx_align, 128);
            assert_eq!(rx_off % 128, 0);
            assert_eq!((elf.sections[live_text_si].offset - rx_off) % 128, 0);

            // Global .nv.info keeps sym 1 (live) and drops sym 3 (dead).
            let ginfo_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.info")
                .unwrap();
            assert_eq!(elf.contents(ginfo_si).unwrap().len(), 12);
            // Global symbol remains intact and discoverable.
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
        }
    }

    #[test]
    fn pruning_preserves_debug_prefixed_kernel_sections() {
        let mut image = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            extra_section: Some((
                b".rela.debug_info".to_vec(),
                SHT_RELA,
                0,
                3,
                15,
                8,
                24,
                vec![0; 24],
            )),
            ..Default::default()
        });
        // Rename the live symbol and its sections without shifting string table offsets.
        for entry in image.split_mut(|&byte| byte == 0) {
            if entry.ends_with(b"live_kernel") {
                let start = entry.len() - b"live_kernel".len();
                entry[start..].copy_from_slice(b"debug_tiles");
            }
        }

        let clean = strip_debug(&image).unwrap();
        let stripped = Elf::parse(&clean).unwrap();
        assert_eq!(stripped.sections[15].size, 0);
        assert_eq!(stripped.sections[16].size, 0);

        let pruned = strip_and_prune(&image, &BTreeSet::from(["debug_tiles"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let contents = |name: &[u8]| {
            elf.sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == name)
                .map(|i| elf.contents(i).unwrap())
        };
        assert_eq!(contents(b".text.debug_tiles").unwrap(), &[0x11; 64]);
        assert_eq!(contents(b".nv.constant0.debug_tiles").unwrap(), &[0xaa; 64]);
        // Only the kernel's .nv.info entry references this helper.
        assert_eq!(contents(b".text.helper_fn").unwrap(), &[0x22; 32]);
        assert!(contents(b".text.dead_kernel").is_none());
        assert!(contents(b".debug_info").is_none());
    }

    #[test]
    fn pruning_preserves_standalone_and_no_phdr_modules() {
        let original = multi_kernel_cubin(false);
        let standalone = strip_and_prune(&original, &BTreeSet::new()).unwrap();
        assert_eq!(standalone, strip_debug(&original).unwrap());

        let no_phdr = cubin();
        let kept = strip_and_prune(&no_phdr, &BTreeSet::from(["descriptive_kernel"])).unwrap();
        assert_eq!(kept, strip_debug(&no_phdr).unwrap());
    }

    #[derive(Clone, Copy)]
    enum MercuryReachabilityMode {
        MercCallgraph,
        MercExterns,
        MercRela,
    }

    fn mercury_multi_kernel_cubin(mode: MercuryReachabilityMode) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section layout mirroring CUDA 13.x SM120/SM121/SM110 Blackwell ABI-8 cubins:
        //  0: NULL
        //  1: .shstrtab
        //  2: .strtab
        //  3: .symtab (link=2)
        //  4: .debug_frame
        //  5: .note.nv.tkinfo
        //  6: .note.nv.cuinfo (SHF_INFO_LINK, link=5, info=8=.nv.compat)
        //  7: .nv.info (link=3)
        //  8: .nv.compat (SHT_CUDA_COMPAT)
        //  9: .nv.info.live_kernel (info=16)
        // 10: .nv.info.helper_fn (info=17)
        // 11: .nv.info.dead_kernel (info=18)
        // 12: .nv.callgraph (link=3)
        // 13: .rela.nv.constant4 (link=3, info=15)
        // 14: .rela.debug_frame (link=3, info=4)
        // 15: .nv.constant4 (RO, aliased by 33)
        // 16: .text.live_kernel (RX, link=3, info=1)
        // 17: .text.helper_fn (RX, link=3, info=2)
        // 18: .text.dead_kernel (RX, link=3, info=3)
        // 19: .nv.global.init (RW, aliased by 37)
        // 20: .nv.shared.live_kernel (RW NOBITS, info=16)
        // 21: .nv.shared.dead_kernel (RW NOBITS, info=18)
        // 22: .nv.constant0.live_kernel (RO, info=16)
        // 23: .nv.constant0.dead_kernel (RO, info=18)
        // 24: .nv.merc.symtab (SHT_CUDA_MERC_SYMTAB, link=2)
        // 25: .nv.merc.debug_frame
        // 26: .nv.merc.nv.info (link=24)
        // 27: .nv.merc.nv.info.live_kernel (link=24, info=34)
        // 28: .nv.merc.nv.info.helper_fn (link=24, info=35)
        // 29: .nv.merc.nv.info.dead_kernel (link=24, info=36)
        // 30: .nv.merc.nv.callgraph (link=24)
        // 31: .nv.merc.rela.text.live_kernel (link=24, info=34)
        // 32: .nv.merc.rela.text.dead_kernel (link=24, info=36)
        // 33: .nv.merc.nv.constant.pic (RO, aliases 15)
        // 34: .nv.capmerc.text.live_kernel (link=24, info=1)
        // 35: .nv.capmerc.text.helper_fn (link=24, info=2)
        // 36: .nv.capmerc.text.dead_kernel (link=24, info=3)
        // 37: .nv.merc.nv.global.init (RW, aliases 19)
        // 38: .nv.merc.nv.shared.reserved.0 (SHT_CUDA_RESERVED_SHARED, NOBITS size=128)
        // 39: .nv.merc.rela.nv.constant.pic (link=24, info=33)
        // 40: .nv.merc.rela.debug_frame (link=24, info=25)
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");
        let sym_dbg = add_st(b".debug_frame");

        let make_symtab = |entries: &[(u32, u8, u16, u64)]| -> Vec<u8> {
            let mut buf = vec![0u8; 24];
            for &(name_off, info, shndx, sz) in entries {
                let mut e = [0u8; 24];
                put(&mut e, 0, name_off as u64, 4);
                e[4] = info;
                put(&mut e, 6, shndx as u64, 2);
                put(&mut e, 16, sz, 8);
                buf.extend_from_slice(&e);
            }
            buf
        };
        let symtab = make_symtab(&[
            (sym_live, 0x12, 16, 64),   // sym 1
            (sym_helper, 0x12, 17, 32), // sym 2
            (sym_dead, 0x12, 18, 2048), // sym 3
            (sym_glob, 0x11, 19, 16),   // sym 4
            (sym_dbg, 0x03, 4, 0),      // sym 5 (local section sym for debug)
        ]);
        let merc_symtab = make_symtab(&[
            (sym_live, 0x12, 34, 48),   // sym 1 -> .nv.capmerc.text.live_kernel
            (sym_helper, 0x12, 35, 24), // sym 2 -> .nv.capmerc.text.helper_fn
            (sym_dead, 0x12, 36, 1536), // sym 3 -> .nv.capmerc.text.dead_kernel
            (sym_glob, 0x1d, 37, 16),   // sym 4 -> .nv.merc.nv.global.init
            (sym_dbg, 0x03, 25, 0),     // sym 5 -> .nv.merc.debug_frame
        ]);

        let make_global_info = || -> Vec<u8> {
            let mut buf = Vec::new();
            for (sym_i, regs) in [(1u32, 32u32), (2u32, 16u32), (3u32, 64u32)] {
                buf.extend_from_slice(&[4, 0x2f, 8, 0]);
                buf.extend_from_slice(&sym_i.to_le_bytes());
                buf.extend_from_slice(&regs.to_le_bytes());
            }
            buf
        };

        let push_pair = |buf: &mut Vec<u8>, a: u32, b: u32| {
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
        };
        let mut std_callgraph = Vec::new();
        push_pair(&mut std_callgraph, 0, 0xffff_ffff);
        push_pair(&mut std_callgraph, 3, 3);
        push_pair(&mut std_callgraph, 0, 0xffff_fffe);
        push_pair(&mut std_callgraph, 0, 0xffff_fffd);
        push_pair(&mut std_callgraph, 0, 0xffff_fffc);

        let mut merc_callgraph = Vec::new();
        push_pair(&mut merc_callgraph, 0, 0xffff_ffff);
        if matches!(mode, MercuryReachabilityMode::MercCallgraph) {
            push_pair(&mut merc_callgraph, 1, 2);
        }
        push_pair(&mut merc_callgraph, 3, 3);
        push_pair(&mut merc_callgraph, 0, 0xffff_fffe);
        push_pair(&mut merc_callgraph, 0, 0xffff_fffd);
        push_pair(&mut merc_callgraph, 0, 0xffff_fffc);

        let mut merc_live_info = vec![3, 0x19, 0x10, 0];
        if matches!(mode, MercuryReachabilityMode::MercExterns) {
            merc_live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            merc_live_info.extend_from_slice(&2u32.to_le_bytes());
        }

        let make_rela = |entries: &[(u64, u32, u32, i64)]| -> Vec<u8> {
            let mut buf = Vec::new();
            for &(off, sym, rtype, addend) in entries {
                let mut e = [0u8; 24];
                put(&mut e, 0, off, 8);
                put(&mut e, 8, ((sym as u64) << 32) | (rtype as u64), 8);
                put(&mut e, 16, addend as u64, 8);
                buf.extend_from_slice(&e);
            }
            buf
        };
        let rela_const4 = make_rela(&[(0, 4, 2, 0)]);
        let rela_dbg = make_rela(&[(0, 1, 2, 0), (8, 3, 2, 0)]);
        let merc_rela_live = if matches!(mode, MercuryReachabilityMode::MercRela) {
            make_rela(&[(0, 1, 0x10008, 0), (16, 2, 0x10002, 0)])
        } else {
            make_rela(&[(0, 1, 0x10008, 0)])
        };
        // Self-relocation inside dead kernel must NOT keep dead_kernel alive.
        let merc_rela_dead = make_rela(&[(0, 3, 0x10008, 128)]);
        let merc_rela_pic = make_rela(&[(0, 4, 0x10002, 0)]);
        let merc_rela_dbg = make_rela(&[(0, 1, 0x1003d, 0), (8, 3, 0x1003d, 0)]);

        let names: [&[u8]; 41] = [
            b"",
            b".shstrtab",
            b".strtab",
            b".symtab",
            b".debug_frame",
            b".note.nv.tkinfo",
            b".note.nv.cuinfo",
            b".nv.info",
            b".nv.compat",
            b".nv.info.live_kernel",
            b".nv.info.helper_fn",
            b".nv.info.dead_kernel",
            b".nv.callgraph",
            b".rela.nv.constant4",
            b".rela.debug_frame",
            b".nv.constant4",
            b".text.live_kernel",
            b".text.helper_fn",
            b".text.dead_kernel",
            b".nv.global.init",
            b".nv.shared.live_kernel",
            b".nv.shared.dead_kernel",
            b".nv.constant0.live_kernel",
            b".nv.constant0.dead_kernel",
            b".nv.merc.symtab",
            b".nv.merc.debug_frame",
            b".nv.merc.nv.info",
            b".nv.merc.nv.info.live_kernel",
            b".nv.merc.nv.info.helper_fn",
            b".nv.merc.nv.info.dead_kernel",
            b".nv.merc.nv.callgraph",
            b".nv.merc.rela.text.live_kernel",
            b".nv.merc.rela.text.dead_kernel",
            b".nv.merc.nv.constant.pic",
            b".nv.capmerc.text.live_kernel",
            b".nv.capmerc.text.helper_fn",
            b".nv.capmerc.text.dead_kernel",
            b".nv.merc.nv.global.init",
            b".nv.merc.nv.shared.reserved.0",
            b".nv.merc.rela.nv.constant.pic",
            b".nv.merc.rela.debug_frame",
        ];
        let name_offs: Vec<u32> = names
            .iter()
            .map(|n| if n.is_empty() { 0 } else { add_sh(n) })
            .collect();

        let payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            vec![0xde; 32],
            vec![0x77; 16],
            vec![0x88; 16],
            make_global_info(),
            vec![0x02, 0x09, 0x00, 0x00],
            vec![3, 0x19, 0x10, 0],
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            std_callgraph,
            rela_const4,
            rela_dbg,
            vec![0x44; 16],         // 15: .nv.constant4
            vec![0x11; 64],         // 16: .text.live_kernel
            vec![0x22; 32],         // 17: .text.helper_fn
            vec![0xdd; 2048],       // 18: .text.dead_kernel
            vec![0x55; 16],         // 19: .nv.global.init
            vec![],                 // 20: .nv.shared.live_kernel (NOBITS)
            vec![],                 // 21: .nv.shared.dead_kernel (NOBITS)
            vec![0xaa; 64],         // 22: .nv.constant0.live_kernel
            vec![0xcc; 256],        // 23: .nv.constant0.dead_kernel
            merc_symtab,            // 24: .nv.merc.symtab
            vec![0xdf; 32],         // 25: .nv.merc.debug_frame
            make_global_info(),     // 26: .nv.merc.nv.info
            merc_live_info,         // 27: .nv.merc.nv.info.live_kernel
            vec![3, 0x19, 0x08, 0], // 28: .nv.merc.nv.info.helper_fn
            vec![3, 0x19, 0x20, 0], // 29: .nv.merc.nv.info.dead_kernel
            merc_callgraph,         // 30: .nv.merc.nv.callgraph
            merc_rela_live,         // 31: .nv.merc.rela.text.live_kernel
            merc_rela_dead,         // 32: .nv.merc.rela.text.dead_kernel
            vec![],                 // 33: .nv.merc.nv.constant.pic (aliases 15)
            vec![0xa1; 48],         // 34: .nv.capmerc.text.live_kernel
            vec![0xa2; 24],         // 35: .nv.capmerc.text.helper_fn
            vec![0xee; 1536],       // 36: .nv.capmerc.text.dead_kernel
            vec![],                 // 37: .nv.merc.nv.global.init (aliases 19)
            vec![],                 // 38: .nv.merc.nv.shared.reserved.0 (NOBITS 128)
            merc_rela_pic,          // 39: .nv.merc.rela.nv.constant.pic
            merc_rela_dbg,          // 40: .nv.merc.rela.debug_frame
        ];

        // (kind, flags, link, info, align, stride, explicit_size, alias_of)
        let meta: Vec<(u32, u64, u32, u32, u64, u64, Option<u64>, Option<usize>)> = vec![
            (0, 0, 0, 0, 0, 0, None, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None, None),
            (SHT_SYMTAB, 0, 2, 1, 8, 24, None, None),
            (SHT_PROGBITS, 0, 0, 0, 1, 0, None, None),
            (7, 0x0200_0000, 0, 0, 4, 0, None, None),
            (7, 0x0100_0000 | SHF_INFO_LINK, 5, 8, 4, 0, None, None),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0, None, None),
            (SHT_CUDA_COMPAT, 0, 0, 0, 4, 0, None, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 16, 4, 0, None, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 17, 4, 0, None, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 18, 4, 0, None, None),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 8, None, None),
            (SHT_RELA, SHF_INFO_LINK, 3, 15, 8, 24, None, None),
            (SHT_RELA, SHF_INFO_LINK, 3, 4, 8, 24, None, None),
            (SHT_PROGBITS, SHF_ALLOC, 0, 0, 8, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 3, 1, 128, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 3, 2, 128, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 3, 3, 128, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0, 0, 4, 0, None, None),
            (SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_INFO_LINK, 0, 16, 4, 0, Some(256), None),
            (SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_INFO_LINK, 0, 18, 4, 0, Some(512), None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_INFO_LINK, 0, 16, 4, 0, None, None),
            (SHT_PROGBITS, SHF_ALLOC | SHF_INFO_LINK, 0, 18, 4, 0, None, None),
            (SHT_CUDA_MERC_SYMTAB, SHF_CUDA_MERCURY, 2, 1, 8, 24, None, None),
            (SHT_PROGBITS, SHF_CUDA_MERCURY, 0, 0, 1, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY, 24, 0, 4, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 34, 4, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 35, 4, 0, None, None),
            (SHT_CUDA_MERC_INFO, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 36, 4, 0, None, None),
            (SHT_CUDA_MERC_CALLGRAPH, SHF_CUDA_MERCURY, 24, 0, 4, 8, None, None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 34, 8, 24, None, None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 36, 8, 24, None, None),
            (SHT_CUDA_MERC_CONSTANT_PIC, SHF_CUDA_MERCURY | SHF_ALLOC, 0, 0, 8, 0, Some(16), Some(15)),
            (SHT_CUDA_CAPMERC_TEXT, SHF_CUDA_MERCURY, 24, 1, 16, 0, None, None),
            (SHT_CUDA_CAPMERC_TEXT, SHF_CUDA_MERCURY, 24, 2, 16, 0, None, None),
            (SHT_CUDA_CAPMERC_TEXT, SHF_CUDA_MERCURY, 24, 3, 16, 0, None, None),
            (SHT_CUDA_GLOBAL_INIT, SHF_CUDA_MERCURY | SHF_ALLOC | SHF_WRITE, 0, 0, 4, 0, Some(16), Some(19)),
            (SHT_CUDA_RESERVED_SHARED, SHF_CUDA_MERCURY | SHF_ALLOC | SHF_WRITE, 0, 0, 16, 0, Some(128), None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 33, 8, 24, None, None),
            (SHT_CUDA_MERC_RELA, SHF_CUDA_MERCURY | SHF_INFO_LINK, 24, 25, 8, 24, None, None),
        ];

        let sec_count = meta.len();
        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; sec_count];
        for i in 1..sec_count {
            if let Some(primary) = meta[i].7 {
                offsets[i] = offsets[primary];
                continue;
            }
            let align = meta[i].4.max(1) as usize;
            if is_nobits_kind(meta[i].0) {
                offsets[i] = image.len().next_multiple_of(align);
                continue;
            }
            pad_to(&mut image, align);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..sec_count {
            let mut sh = [0u8; 64];
            let sz = meta[i].6.unwrap_or(payloads[i].len() as u64);
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        for (p_type, p_flags, off, filesz, memsz) in [
            (PT_PHDR, PF_R, phoff, 6 * 56, 6 * 56),
            (PT_LOAD, PF_R, phoff, 6 * 56, 6 * 56),
            (PT_LOAD, PF_R, offsets[15], 16, 16),
            (PT_LOAD, PF_RX, offsets[16], offsets[19] - offsets[16], offsets[19] - offsets[16]),
            (PT_LOAD, PF_RW, offsets[19], 16, 16 + 256 + 512),
            (PT_LOAD, PF_R, offsets[22], 64 + 256, 64 + 256),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, filesz as u64, 8);
            put(&mut ph, 40, memsz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x41\x08");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        // ABI-8 e_flags[31:24] encodes the .note.nv.cuinfo section index (6 before pruning).
        put(&mut image, 48, (6u64 << 24) | 0x0000_7802, 4);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 6, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, sec_count as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn pruning_rewrites_blackwell_mercury_sections_symtab_aliases_and_ro_segments() {
        let keep = BTreeSet::from(["live_kernel"]);
        for mode in [
            MercuryReachabilityMode::MercCallgraph,
            MercuryReachabilityMode::MercExterns,
            MercuryReachabilityMode::MercRela,
        ] {
            let original = mercury_multi_kernel_cubin(mode);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 3500);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(12).any(|w| w == b".debug_frame"));

            let elf = Elf::parse(&pruned).unwrap();
            let find_sec = |target: &[u8]| {
                elf.sections
                    .iter()
                    .position(|s| elf.string(elf.names, s.name).unwrap() == target)
            };

            // Live SASS + Mercury sections survive; dead + debug sections are removed.
            let live_text = find_sec(b".text.live_kernel").unwrap();
            let helper_text = find_sec(b".text.helper_fn").unwrap();
            let live_cap = find_sec(b".nv.capmerc.text.live_kernel").unwrap();
            let helper_cap = find_sec(b".nv.capmerc.text.helper_fn").unwrap();
            let merc_symtab = find_sec(b".nv.merc.symtab").unwrap();
            let strtab = find_sec(b".strtab").unwrap();
            let tkinfo = find_sec(b".note.nv.tkinfo").unwrap();
            let cuinfo = find_sec(b".note.nv.cuinfo").unwrap();
            let compat = find_sec(b".nv.compat").unwrap();
            let const4 = find_sec(b".nv.constant4").unwrap();
            let merc_pic = find_sec(b".nv.merc.nv.constant.pic").unwrap();
            let glob_init = find_sec(b".nv.global.init").unwrap();
            let merc_glob_init = find_sec(b".nv.merc.nv.global.init").unwrap();
            let merc_info = find_sec(b".nv.merc.nv.info").unwrap();
            let merc_live_info = find_sec(b".nv.merc.nv.info.live_kernel").unwrap();
            let merc_cg = find_sec(b".nv.merc.nv.callgraph").unwrap();
            let merc_rela_live = find_sec(b".nv.merc.rela.text.live_kernel").unwrap();
            let merc_rela_pic = find_sec(b".nv.merc.rela.nv.constant.pic").unwrap();
            let merc_reserved_smem = find_sec(b".nv.merc.nv.shared.reserved.0").unwrap();

            for dropped in [
                b".text.dead_kernel".as_slice(),
                b".nv.capmerc.text.dead_kernel",
                b".nv.info.dead_kernel",
                b".nv.merc.nv.info.dead_kernel",
                b".nv.merc.rela.text.dead_kernel",
                b".nv.constant0.dead_kernel",
                b".nv.shared.dead_kernel",
                b".debug_frame",
                b".nv.merc.debug_frame",
                b".rela.debug_frame",
                b".nv.merc.rela.debug_frame",
            ] {
                assert!(
                    find_sec(dropped).is_none(),
                    "expected {} to be dropped",
                    String::from_utf8_lossy(dropped)
                );
            }

            // Verify section links, ABI-8 e_flags note index, and sh_info remapping.
            let pruned_flags = number(&pruned, 48, 4).unwrap() as u32;
            assert_eq!(((pruned_flags >> 24) & 0xff) as usize, cuinfo);
            assert_eq!(pruned_flags & 0x00ff_ffff, 0x0000_7802);
            assert_eq!(elf.sections[cuinfo].link, tkinfo);
            assert_eq!(elf.sections[cuinfo].info as usize, compat);
            assert_eq!(elf.sections[merc_symtab].link, strtab);
            assert_eq!(elf.sections[merc_live_info].link, merc_symtab);
            assert_eq!(elf.sections[merc_live_info].info as usize, live_cap);
            assert_eq!(elf.sections[merc_rela_live].link, merc_symtab);
            assert_eq!(elf.sections[merc_rela_live].info as usize, live_cap);
            assert_eq!(elf.sections[merc_rela_pic].link, merc_symtab);
            assert_eq!(elf.sections[merc_rela_pic].info as usize, merc_pic);
            assert_eq!(elf.sections[live_cap].link, merc_symtab);
            assert_eq!(elf.sections[live_cap].info, 1);
            assert_eq!(elf.sections[helper_cap].info, 2);

            // Exact offset aliases are preserved without duplicating payload bytes.
            assert_eq!(elf.sections[const4].offset, elf.sections[merc_pic].offset);
            assert_eq!(elf.sections[const4].size, elf.sections[merc_pic].size);
            assert_eq!(elf.sections[glob_init].offset, elf.sections[merc_glob_init].offset);
            assert_eq!(elf.sections[glob_init].size, elf.sections[merc_glob_init].size);

            // Verify .nv.merc.symtab rewrites st_shndx and .strtab offsets while zeroing dead syms.
            let mbytes = elf.contents(merc_symtab).unwrap();
            let read_sym = |idx: usize| {
                let c = &mbytes[idx * 24..(idx + 1) * 24];
                let name_off = u32::from_le_bytes(c[0..4].try_into().unwrap()) as usize;
                let info = c[4];
                let shndx = u16::from_le_bytes(c[6..8].try_into().unwrap()) as usize;
                (elf.string(strtab, name_off).unwrap(), info, shndx)
            };
            assert_eq!(read_sym(1), (b"live_kernel".as_slice(), 0x12, live_cap));
            assert_eq!(read_sym(2), (b"helper_fn".as_slice(), 0x12, helper_cap));
            assert_eq!(read_sym(3), (b"".as_slice(), 0x10, 0));
            assert_eq!(read_sym(4), (b"shared_lut".as_slice(), 0x1d, merc_glob_init));
            assert_eq!(read_sym(5), (b"".as_slice(), 0x00, 0));

            // Global .nv.merc.nv.info drops sym 3 (dead) and retains syms 1 and 2 (2 * 12 bytes).
            assert_eq!(elf.contents(merc_info).unwrap().len(), 24);

            // .nv.merc.nv.callgraph drops dead edge (3, 3) and preserves CUDA 13.2 trailing headers.
            let cg_pairs = parse_callgraph(elf.contents(merc_cg).unwrap()).unwrap();
            assert!(!cg_pairs.contains(&(3, 3)));
            if matches!(mode, MercuryReachabilityMode::MercCallgraph) {
                assert!(cg_pairs.contains(&(1, 2)));
            }
            assert!(cg_pairs.ends_with(&[
                (0, 0xffff_fffe),
                (0, 0xffff_fffd),
                (0, 0xffff_fffc),
            ]));

            // ABI-8 program headers emit separate PF_R, PF_RX, and PF_RW PT_LOAD segments, and
            // SHT_CUDA_RESERVED_SHARED does not inflate RW PT_LOAD filesz/memsz.
            let phoff = number(&pruned, 32, 8).unwrap() as usize;
            let phnum = number(&pruned, 56, 2).unwrap() as usize;
            assert_eq!(phnum, 5);
            assert_eq!(number(&pruned, phoff + 4, 4).unwrap() as u32, PF_R);
            assert_eq!(number(&pruned, phoff + 56 + 4, 4).unwrap() as u32, PF_R);
            assert_eq!(number(&pruned, phoff + 2 * 56 + 4, 4).unwrap() as u32, PF_RX);
            let rw_p = phoff + 3 * 56;
            assert_eq!(number(&pruned, rw_p + 4, 4).unwrap() as u32, PF_RW);
            assert_eq!(number(&pruned, rw_p + 32, 8).unwrap(), 16);
            assert_eq!(number(&pruned, rw_p + 40, 8).unwrap(), 16 + 256);
            assert_eq!(elf.sections[merc_reserved_smem].size, 128);
            assert_eq!(elf.sections[live_text].size, 64);
            assert_eq!(elf.sections[helper_text].size, 32);
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
            assert!(has_module_state_sections(&pruned).unwrap());
        }
    }

    #[test]
    fn pruning_falls_back_on_unrecognized_mercury_sections_and_unrecognized_sh_info() {
        let keep = BTreeSet::from(["live_kernel"]);

        let unknown_mercury = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.merc.unknown".to_vec(),
                0x7000_0089,
                SHF_CUDA_MERCURY,
                0,
                0,
                4,
                0,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&unknown_mercury, &keep).unwrap(),
            strip_debug(&unknown_mercury).unwrap()
        );

        let merc_prototype = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.merc.nv.prototype".to_vec(),
                0x7000_008b,
                SHF_CUDA_MERCURY,
                3,
                0,
                4,
                8,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&merc_prototype, &keep).unwrap(),
            strip_debug(&merc_prototype).unwrap()
        );

        let mismatched_capmerc = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.capmerc.text.live_kernel".to_vec(),
                SHT_CUDA_CAPMERC_TEXT,
                SHF_CUDA_MERCURY,
                0,
                1,
                16,
                0,
                vec![0u8; 16],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&mismatched_capmerc, &keep).unwrap(),
            strip_debug(&mismatched_capmerc).unwrap()
        );

        // Partial (non-identical) section offset overlap must fall back to strip_debug.
        let mut partial_overlap = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&partial_overlap, 40, 8).unwrap() as usize;
        // Shrink .nv.merc.nv.constant.pic (sec 33) size from 16 to 8 while keeping same offset as .nv.constant4.
        put(&mut partial_overlap, shoff + 33 * 64 + 32, 8, 8);
        assert_eq!(
            strip_and_prune(&partial_overlap, &keep).unwrap(),
            strip_debug(&partial_overlap).unwrap()
        );

        let unrecognized_info = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.custom_meta".to_vec(),
                1,
                0,
                0,
                10,
                4,
                0,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&unrecognized_info, &keep).unwrap(),
            strip_debug(&unrecognized_info).unwrap()
        );

        // Verify supported vs rejected Mercury (kind, name) allowlist arms including
        // SHT_CUDA_LOCAL, SHT_PROGBITS, and SHT_NOBITS Mercury variants.
        let sec = |kind: u32| Section {
            name: 0,
            kind,
            flags: SHF_CUDA_MERCURY,
            addr: 0,
            offset: 0,
            size: 0,
            link: 0,
            info: 0,
            align: 1,
            stride: 0,
        };
        for (kind, name) in [
            (SHT_CUDA_LOCAL, b".nv.merc.nv.local.live_kernel".as_slice()),
            (SHT_PROGBITS, b".nv.merc.text.live_kernel"),
            (SHT_PROGBITS, b".nv.merc.nv.constant0.live_kernel"),
            (SHT_PROGBITS, b".nv.merc.nv.global.init"),
            (SHT_NOBITS, b".nv.merc.nv.global"),
            (SHT_NOBITS, b".nv.merc.nv.shared.live_kernel"),
            (SHT_NOBITS, b".nv.merc.nv.local.live_kernel"),
        ] {
            assert!(
                is_supported_mercury_section(&sec(kind), name),
                "expected ({kind:#x}, {}) to be supported",
                String::from_utf8_lossy(name)
            );
        }
        for (kind, name) in [
            (SHT_CUDA_LOCAL, b".nv.merc.nv.shared.live_kernel".as_slice()),
            (SHT_PROGBITS, b".nv.merc.unknown"),
            (SHT_NOBITS, b".nv.merc.unknown"),
        ] {
            assert!(
                !is_supported_mercury_section(&sec(kind), name),
                "expected ({kind:#x}, {}) to be rejected",
                String::from_utf8_lossy(name)
            );
        }
    }

    #[test]
    fn validate_pruned_cubin_rejects_corrupted_mercury_and_callgraph_references() {
        let original = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let pruned = strip_and_prune(&original, &BTreeSet::from(["live_kernel"])).unwrap();
        validate_pruned_cubin(&pruned).unwrap();

        let elf = Elf::parse(&pruned).unwrap();
        let find_sec = |target: &[u8]| {
            elf.sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == target)
                .unwrap()
        };

        // Corrupt .nv.merc.symtab symbol 1's st_shndx out of bounds.
        let merc_symtab = find_sec(b".nv.merc.symtab");
        let mut bad_merc_sym = pruned.clone();
        put(&mut bad_merc_sym, elf.sections[merc_symtab].offset + 24 + 6, 999, 2);
        assert!(validate_pruned_cubin(&bad_merc_sym).is_err());

        // Corrupt .nv.merc.rela.text.live_kernel r_sym to target dropped symbol 3.
        let merc_rela = find_sec(b".nv.merc.rela.text.live_kernel");
        let mut bad_merc_rela = pruned.clone();
        put(
            &mut bad_merc_rela,
            elf.sections[merc_rela].offset + 8,
            (3u64 << 32) | 0x10008,
            8,
        );
        assert!(validate_pruned_cubin(&bad_merc_rela).is_err());

        // Corrupt .nv.merc.nv.callgraph edge (1, 2) to reference dropped symbol 3.
        let merc_cg = find_sec(b".nv.merc.nv.callgraph");
        let mut bad_merc_cg = pruned.clone();
        put(&mut bad_merc_cg, elf.sections[merc_cg].offset + 8 + 4, 3, 4);
        assert!(validate_pruned_cubin(&bad_merc_cg).is_err());

        // Corrupt ABI-8 e_flags[31:24] to point at a non-NOTE section, and at a NOTE section
        // whose name is neither .note.nv.cuinfo nor .note.nv.cuver.
        let mut bad_note_flags = pruned.clone();
        put(&mut bad_note_flags, 48, (1u64 << 24) | 0x0000_7802, 4);
        assert!(validate_pruned_cubin(&bad_note_flags).is_err());

        let tkinfo = find_sec(b".note.nv.tkinfo");
        let mut wrong_note_flags = pruned.clone();
        put(&mut wrong_note_flags, 48, ((tkinfo as u64) << 24) | 0x0000_7802, 4);
        assert!(validate_pruned_cubin(&wrong_note_flags).is_err());

        // Corrupt a NOBITS section sh_offset past EOF.
        let live_shared = find_sec(b".nv.shared.live_kernel");
        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let mut bad_nobits_off = pruned.clone();
        let past_eof = (bad_nobits_off.len() + 64) as u64;
        put(&mut bad_nobits_off, shoff + live_shared * 64 + 24, past_eof, 8);
        assert!(validate_pruned_cubin(&bad_nobits_off).is_err());

        // Corrupt a NOBITS section sh_offset to violate its alignment while staying in bounds.
        assert!(elf.sections[live_shared].align > 1);
        let mut misaligned_nobits = pruned.clone();
        let misaligned = (elf.sections[live_shared].offset + 1) as u64;
        put(
            &mut misaligned_nobits,
            shoff + live_shared * 64 + 24,
            misaligned,
            8,
        );
        assert!(validate_pruned_cubin(&misaligned_nobits).is_err());
    }

    #[test]
    fn pruning_normalizes_cublaslt_reserved_shared_sh_link_and_keeps_nobits_offsets_in_bounds() {
        // Part 1: Verify consecutive RW NOBITS sections whose sizes exceed the pruned file length
        // share the aligned file offset at the end of rw_filesz instead of advancing past EOF.
        let mut nobits_img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&nobits_img, 40, 8).unwrap() as usize;
        // Inflate .nv.shared.live_kernel (sec 20) to 64 KiB and turn sec 21 into a global RW NOBITS
        // section (sh_info = 0, size = 64) so both survive in rw_alloc.
        put(&mut nobits_img, shoff + 20 * 64 + 32, 65536, 8);
        put(&mut nobits_img, shoff + 21 * 64 + 32, 64, 8);
        put(&mut nobits_img, shoff + 21 * 64 + 44, 0, 4);
        let pruned_nobits =
            strip_and_prune(&nobits_img, &BTreeSet::from(["live_kernel"])).unwrap();
        let elf = Elf::parse(&pruned_nobits).unwrap();
        let pruned_shoff = number(&pruned_nobits, 40, 8).unwrap() as usize;
        let s_live = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.shared.live_kernel")
            .unwrap();
        let s_second = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.shared.dead_kernel")
            .unwrap();
        assert_eq!(elf.sections[s_live].size, 65536);
        assert_eq!(elf.sections[s_second].size, 64);
        assert_eq!(elf.sections[s_live].offset, elf.sections[s_second].offset);
        assert!(elf.sections[s_second].offset <= pruned_shoff);
        let phoff = number(&pruned_nobits, 32, 8).unwrap() as usize;
        let rw_p = phoff + 3 * 56;
        assert_eq!(number(&pruned_nobits, rw_p + 32, 8).unwrap(), 16);
        assert_eq!(
            number(&pruned_nobits, rw_p + 40, 8).unwrap(),
            16 + 65536 + 64
        );

        // Part 2: Verify the shipped cuBLASLt SM100/SM120 quirk where SHT_CUDA_RESERVED_SHARED
        // immediately precedes .nv.merc.symtab and .nv.merc.nv.info* / .nv.merc.rela.* point
        // sh_link to that reserved-shared section instead of .nv.merc.symtab.
        let mut cublas_img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&cublas_img, 40, 8).unwrap() as usize;
        // Swap sec 24 (.nv.merc.symtab) and sec 39 (.nv.merc.rela.nv.constant.pic) so sec 38
        // (SHT_CUDA_RESERVED_SHARED) immediately precedes sec 39 (.nv.merc.symtab).
        let sec24 = cublas_img[shoff + 24 * 64..shoff + 25 * 64].to_vec();
        let sec39 = cublas_img[shoff + 39 * 64..shoff + 40 * 64].to_vec();
        cublas_img[shoff + 24 * 64..shoff + 25 * 64].copy_from_slice(&sec39);
        cublas_img[shoff + 39 * 64..shoff + 40 * 64].copy_from_slice(&sec24);
        // Point .nv.merc.nv.callgraph (30) and .nv.capmerc.text.* (34..=36) to new merc symtab 39;
        // point .nv.merc.nv.info* (26..=29) and .nv.merc.rela.* (24, 31, 32, 40) to off-by-one 38.
        for si in [30usize, 34, 35, 36] {
            put(&mut cublas_img, shoff + si * 64 + 40, 39, 4);
        }
        for si in [24usize, 26, 27, 28, 29, 31, 32, 40] {
            put(&mut cublas_img, shoff + si * 64 + 40, 38, 4);
        }
        let pruned_cublas =
            strip_and_prune(&cublas_img, &BTreeSet::from(["live_kernel"])).unwrap();
        assert!(pruned_cublas.len() < cublas_img.len() - 3500);
        let celf = Elf::parse(&pruned_cublas).unwrap();
        let msym = celf
            .sections
            .iter()
            .position(|s| s.kind == SHT_CUDA_MERC_SYMTAB)
            .unwrap();
        for s in &celf.sections {
            if matches!(
                s.kind,
                SHT_CUDA_MERC_INFO | SHT_CUDA_MERC_RELA | SHT_CUDA_MERC_CALLGRAPH
            ) {
                assert_eq!(s.link, msym);
            }
        }
    }

    #[test]
    fn pruning_pads_aligned_mercury_nobits_before_shoff_and_passes_helios_stack_limit() {
        let keep = BTreeSet::from(["live_kernel"]);
        for align in [128u64, 4096u64] {
            let mut img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
            let shoff = number(&img, 40, 8).unwrap() as usize;
            // Set .nv.merc.nv.shared.reserved.0 (sec 38, SHT_CUDA_RESERVED_SHARED) to a size
            // exceeding the pruned tail headers and high alignment (128 B / 4096 B).
            put(&mut img, shoff + 38 * 64 + 32, 8192, 8);
            put(&mut img, shoff + 38 * 64 + 48, align, 8);

            let pruned = strip_and_prune(&img, &keep).unwrap();
            validate_pruned_cubin(&pruned).unwrap();
            let elf = Elf::parse(&pruned).unwrap();
            let pruned_shoff = number(&pruned, 40, 8).unwrap() as usize;
            let reserved = elf
                .sections
                .iter()
                .find(|s| {
                    elf.string(elf.names, s.name).unwrap() == b".nv.merc.nv.shared.reserved.0"
                })
                .unwrap();
            assert_eq!(reserved.size, 8192);
            assert_eq!(reserved.offset % (align as usize), 0);
            assert!(
                reserved.offset <= pruned_shoff,
                "align={align}: NOBITS offset {} exceeded e_shoff {pruned_shoff}",
                reserved.offset
            );
            assert!(
                reserved.offset + reserved.size > pruned.len(),
                "test precondition: CUDA-NOBITS offset + size must exceed pruned image length"
            );
            helios_core::runtime_core::test_support::kernel_stack_needs(&pruned).unwrap();
        }
    }

    #[test]
    fn pruning_sizes_rw_memsz_from_aligned_nobits_offset_and_bails_on_overflow() {
        let keep = BTreeSet::from(["live_kernel"]);
        // Shrink .nv.global.init (19) and its alias .nv.merc.nv.global.init (37) to 4 bytes,
        // and configure two surviving RW NOBITS sections: A (align=4, size=32) followed by
        // B (align=64, size=4). Both share nobits_off = rw_start + 64, so rw_memsz must cover
        // A's [64, 96) and B's aligned extent [128, 132).
        let mut img = mercury_multi_kernel_cubin(MercuryReachabilityMode::MercCallgraph);
        let shoff = number(&img, 40, 8).unwrap() as usize;
        put(&mut img, shoff + 19 * 64 + 32, 4, 8);
        put(&mut img, shoff + 37 * 64 + 32, 4, 8);
        put(&mut img, shoff + 20 * 64 + 32, 32, 8);
        put(&mut img, shoff + 20 * 64 + 48, 4, 8);
        put(&mut img, shoff + 21 * 64 + 32, 4, 8);
        put(&mut img, shoff + 21 * 64 + 44, 0, 4);
        put(&mut img, shoff + 21 * 64 + 48, 64, 8);

        let pruned = strip_and_prune(&img, &keep).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_p = phoff + 3 * 56;
        let rw_off = number(&pruned, rw_p + 8, 8).unwrap() as usize;
        let rw_filesz = number(&pruned, rw_p + 32, 8).unwrap() as usize;
        let rw_memsz = number(&pruned, rw_p + 40, 8).unwrap() as usize;
        assert_eq!(rw_filesz, 4);
        assert_eq!(rw_memsz, 132);
        for name in [b".nv.shared.live_kernel".as_slice(), b".nv.shared.dead_kernel"] {
            let sec = elf
                .sections
                .iter()
                .find(|s| elf.string(elf.names, s.name).unwrap() == name)
                .unwrap();
            assert_eq!(sec.offset, rw_off + 64);
            assert!(sec.offset - rw_off + sec.size <= rw_memsz);
        }

        // Huge malformed RW NOBITS size must bail cleanly to strip_debug without overflow panic.
        put(&mut img, shoff + 20 * 64 + 32, u64::MAX, 8);
        assert_eq!(
            strip_and_prune(&img, &keep).unwrap(),
            strip_debug(&img).unwrap()
        );
    }

    #[test]
    #[ignore = "requires nvcc with Blackwell (sm_103/sm_110/sm_120/sm_121) support on PATH"]
    fn real_blackwell_mercury_cubins_prune_and_validate() {
        use std::process::Command;

        let dir = tempfile::tempdir().unwrap();
        let cu = dir.path().join("blackwell_prune.cu");
        std::fs::write(
            &cu,
            r#"
__device__ float shared_lut[16] = {1.0f, 2.0f, 3.0f, 4.0f};
__device__ float bss_scratch[1024];
__constant__ float const_lut[8] = {0.5f, 1.5f, 2.5f, 3.5f};

__noinline__ __device__ float helper_fn(float x, int idx) {
    return x * shared_lut[idx & 15] + const_lut[idx & 7] + bss_scratch[idx & 1023];
}

extern "C" __global__ void live_kernel(const float* in, float* out, int n) {
    __shared__ float smem[2048];
    volatile float live_local[16];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    if (tid < 2048) smem[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();
    if (gid < n) {
        for (int i = 0; i < 16; ++i) live_local[i] = smem[(tid + i) & 2047];
        out[gid] = helper_fn(live_local[tid & 15], gid);
    }
}

extern "C" __global__ void dead_kernel(const float* in, float* out, int n) {
    __shared__ float dead_smem[128];
    volatile float local_buf[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    if (tid < 128) dead_smem[tid] = (gid < n) ? in[gid] * 2.0f : 1.0f;
    __syncthreads();
    if (gid < n) {
        for (int i = 0; i < 32; ++i) local_buf[i] = dead_smem[(tid + i) & 127] + (float)i;
        out[gid] = local_buf[tid & 31];
    }
}
"#,
        )
        .unwrap();

        let keep = BTreeSet::from(["live_kernel"]);
        for arch in ["sm_120", "sm_121", "sm_103", "sm_110"] {
            for lineinfo in [false, true] {
                let tag = if lineinfo { "lineinfo" } else { "nodebug" };
                let raw_path = dir.path().join(format!("test_{arch}_{tag}.cubin"));
                let mut cmd = Command::new("nvcc");
                cmd.args(["-cubin", &format!("-arch={arch}")]);
                if lineinfo {
                    cmd.arg("-lineinfo");
                }
                let status = cmd
                    .arg(&cu)
                    .arg("-o")
                    .arg(&raw_path)
                    .status()
                    .expect("nvcc invocation failed");
                assert!(status.success(), "nvcc -cubin -arch={arch} ({tag}) failed");

                let raw = std::fs::read(&raw_path).unwrap();
                let stripped = strip_debug(&raw).unwrap();
                let pruned = strip_and_prune(&raw, &keep).unwrap();
                assert!(
                    pruned.len() < stripped.len(),
                    "{arch} ({tag}): expected pruned ({}) < stripped ({})",
                    pruned.len(),
                    stripped.len()
                );

                let elf = Elf::parse(&pruned).unwrap();
                let names: BTreeSet<String> = elf
                    .sections
                    .iter()
                    .map(|s| {
                        std::str::from_utf8(elf.string(elf.names, s.name).unwrap())
                            .unwrap()
                            .to_owned()
                    })
                    .collect();
                assert!(
                    names.contains(".text.live_kernel"),
                    "{arch} ({tag}): missing .text.live_kernel"
                );
                assert!(
                    names.contains(".nv.capmerc.text.live_kernel"),
                    "{arch} ({tag}): missing .nv.capmerc.text.live_kernel"
                );
                assert!(
                    names.contains(".nv.merc.symtab"),
                    "{arch} ({tag}): missing .nv.merc.symtab"
                );
                assert!(
                    !names.contains(".text.dead_kernel"),
                    "{arch} ({tag}): dead_kernel survived"
                );
                assert!(
                    !names.contains(".nv.capmerc.text.dead_kernel"),
                    "{arch} ({tag}): capmerc dead_kernel survived"
                );
                assert!(
                    !names.contains(".nv.merc.nv.info.dead_kernel"),
                    "{arch} ({tag}): merc info dead_kernel survived"
                );
                assert!(
                    !names.contains(".nv.merc.rela.text.dead_kernel"),
                    "{arch} ({tag}): merc rela dead_kernel survived"
                );

                let pruned_path = dir.path().join(format!("pruned_{arch}_{tag}.cubin"));
                std::fs::write(&pruned_path, &pruned).unwrap();
                let dump = Command::new("cuobjdump")
                    .args(["--dump-elf"])
                    .arg(&pruned_path)
                    .output()
                    .expect("cuobjdump invocation failed");
                if !dump.status.success() {
                    let re = Command::new("readelf")
                        .args(["-W", "-h", "-l", "-S", "-s"])
                        .arg(&pruned_path)
                        .output()
                        .ok();
                    panic!(
                        "{arch} ({tag}): cuobjdump --dump-elf failed: {}\nreadelf:\n{}",
                        String::from_utf8_lossy(&dump.stderr),
                        re.map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                            .unwrap_or_default()
                    );
                }
                let stdout = String::from_utf8_lossy(&dump.stdout);
                assert!(stdout.contains(".text.live_kernel"));
                assert!(!stdout.contains("dead_kernel"));

                let sass = Command::new("cuobjdump")
                    .args(["--dump-sass"])
                    .arg(&pruned_path)
                    .output()
                    .expect("cuobjdump --dump-sass failed");
                assert!(
                    sass.status.success(),
                    "{arch} ({tag}): cuobjdump --dump-sass failed: {}",
                    String::from_utf8_lossy(&sass.stderr)
                );
                let disasm = Command::new("nvdisasm")
                    .arg(&pruned_path)
                    .output()
                    .expect("nvdisasm invocation failed");
                assert!(
                    disasm.status.success(),
                    "{arch} ({tag}): nvdisasm failed: {}",
                    String::from_utf8_lossy(&disasm.stderr)
                );
                let stack_needs =
                    helios_core::runtime_core::test_support::kernel_stack_needs(&pruned)
                        .unwrap_or_else(|err| {
                            panic!("{arch} ({tag}): Helios stack_limit rejected pruned cubin: {err}")
                        });
                assert!(
                    stack_needs.get("live_kernel").copied().flatten().is_some(),
                    "{arch} ({tag}): expected bounded stack need for live_kernel, got {stack_needs:?}"
                );
                assert!(
                    !stack_needs.contains_key("dead_kernel"),
                    "{arch} ({tag}): dead_kernel remained in stack_limit analysis"
                );
                println!(
                    "{arch} ({tag}): raw={} B -> stripped={} B -> pruned={} B ({:.1}% vs stripped)",
                    raw.len(),
                    stripped.len(),
                    pruned.len(),
                    100.0 * (1.0 - pruned.len() as f64 / stripped.len() as f64)
                );
            }
        }
    }

    #[test]
    fn pruning_falls_back_on_callgraph_proto_icall_and_prototype_sections() {
        let keep = BTreeSet::from(["live_kernel"]);

        assert!(parse_callgraph(&[0; 4]).is_none());

        // Use in-bounds symbol indices (1, 2) so non-empty trailing subsections are rejected by
        // parse_callgraph's in_trailing guard rather than compute_reachable_text's syms.len() check.
        for pairs in [
            vec![(0, 0xffff_fffe), (1, 2)],
            vec![(0, 0xffff_fffd), (1, 2)],
            vec![(0, 0xffff_fffc), (1, 2)],
            vec![(0, 0xffff_fffe), (0, 0xffff_fffd), (1, 2)],
            vec![(0, 0xffff_fffb)],
            vec![(0, 0xffff_fffe), (0, 0xffff_ffff)],
            vec![(0, 0xffff_fffe), (0, 0xffff_fffb)],
            vec![(0, 0xffff_fffe), (0, 1)],
            vec![(0, 0)],
            vec![(1, 0xffff_fff0)],
        ] {
            let image = multi_kernel_cubin_with(FixtureOptions {
                extra_callgraph_pairs: pairs,
                ..Default::default()
            });
            assert_eq!(
                strip_and_prune(&image, &keep).unwrap(),
                strip_debug(&image).unwrap()
            );
        }

        let prototype = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.prototype".to_vec(),
                SHT_CUDA_PROTOTYPE,
                0,
                3,
                0,
                4,
                0,
                vec![1, 0, 0, 0, 1, 0, 0, 0],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&prototype, &keep).unwrap(),
            strip_debug(&prototype).unwrap()
        );
    }

    #[test]
    fn pruning_allows_empty_trailing_cuda132_callgraph_subsections() {
        let keep = BTreeSet::from(["live_kernel"]);
        for (direct_sentinel_first, trailing) in [
            (false, vec![(0, 0xffff_fffe)]),
            (false, vec![(0, 0xffff_fffd)]),
            (false, vec![(0, 0xffff_fffc)]),
            (
                false,
                vec![(0, 0xffff_fffe), (0, 0xffff_fffd), (0, 0xffff_fffc)],
            ),
            (
                true,
                vec![(0, 0xffff_fffe), (0, 0xffff_fffd), (0, 0xffff_fffc)],
            ),
        ] {
            let image = multi_kernel_cubin_with(FixtureOptions {
                extra_callgraph_pairs: trailing.clone(),
                direct_sentinel_first,
                ..Default::default()
            });
            let pruned = strip_and_prune(&image, &keep).unwrap();
            assert!(pruned.len() < image.len());

            let elf = Elf::parse(&pruned).unwrap();
            let names: Vec<&[u8]> = elf
                .sections
                .iter()
                .map(|s| elf.string(elf.names, s.name).unwrap())
                .collect();
            assert!(names.contains(&b".text.live_kernel".as_slice()));
            assert!(names.contains(&b".text.helper_fn".as_slice()));
            assert!(!names.contains(&b".text.dead_kernel".as_slice()));

            let cg_si = elf
                .sections
                .iter()
                .position(|s| s.kind == SHT_CUDA_CALLGRAPH)
                .unwrap();
            let prefix = if direct_sentinel_first {
                [(0u32, 0xffff_ffff), (1, 2)]
            } else {
                [(1u32, 2), (0, 0xffff_ffff)]
            };
            let expected_pairs: Vec<(u32, u32)> = prefix.into_iter().chain(trailing).collect();
            let expected: Vec<u8> = expected_pairs
                .iter()
                .flat_map(|&(a, b)| [a, b])
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(parse_callgraph(&expected), Some(expected_pairs));
            assert_eq!(elf.contents(cg_si).unwrap(), expected.as_slice());
        }
    }

    #[test]
    fn pruning_falls_back_on_malformed_nvinfo_and_rx_nobits() {
        let keep = BTreeSet::from(["live_kernel"]);

        let bad_nvinfo = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            corrupt_live_info: true,
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&bad_nvinfo, &keep).unwrap(),
            strip_debug(&bad_nvinfo).unwrap()
        );

        let rx_nobits = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.ro_nobits".to_vec(),
                SHT_NOBITS,
                SHF_ALLOC,
                0,
                0,
                16,
                0,
                vec![],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&rx_nobits, &keep).unwrap(),
            strip_debug(&rx_nobits).unwrap()
        );
    }

    #[test]
    fn pruning_aligns_rw_nobits_segment_without_overlapping_shdr() {
        let original = multi_kernel_cubin_with(FixtureOptions {
            rw_nobits_align: Some(128),
            ..Default::default()
        });
        let pruned = strip_and_prune(&original, &BTreeSet::from(["live_kernel"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_off = number(&pruned, phoff + 2 * 56 + 8, 8).unwrap() as usize;
        let rw_filesz = number(&pruned, phoff + 2 * 56 + 32, 8).unwrap() as usize;
        let rw_memsz = number(&pruned, phoff + 2 * 56 + 40, 8).unwrap() as usize;
        let rw_align = number(&pruned, phoff + 2 * 56 + 48, 8).unwrap() as usize;
        assert_eq!(rw_filesz, 0);
        assert_eq!(rw_memsz, 16);
        assert_eq!(rw_align, 128);
        assert_eq!(rw_off % 128, 0);
        let global_si = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.global")
            .unwrap();
        assert_eq!(elf.sections[global_si].offset, rw_off);
        assert!(elf.sections[global_si].offset <= shoff);
    }

    #[test]
    fn validate_pruned_cubin_rejects_corrupted_cross_references() {
        let pruned =
            strip_and_prune(&multi_kernel_cubin(false), &BTreeSet::from(["live_kernel"])).unwrap();
        validate_pruned_cubin(&pruned).unwrap();

        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let mut bad_link = pruned.clone();
        // Corrupt section 1's sh_link to point past e_shnum.
        put(&mut bad_link, shoff + 64 + 40, 999, 4);
        assert!(validate_pruned_cubin(&bad_link).is_err());

        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let mut bad_ph = pruned.clone();
        let bad_filesz = (bad_ph.len() + 64) as u64;
        // Corrupt RX PT_LOAD p_filesz past image end.
        put(&mut bad_ph, phoff + 56 + 32, bad_filesz, 8);
        assert!(validate_pruned_cubin(&bad_ph).is_err());
    }

    fn state_fixture_cubin(
        extra_sections: &[(&[u8], u32, u64, usize, Vec<u8>)],
        symtab_kind: u32,
        symbols: &[(&[u8], u8, u16, u64)],
    ) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |name: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(name);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_str = |name: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(name);
            strtab.push(0);
            off
        };

        let mut symbytes = vec![0u8; 24];
        for &(name, info, shndx, size) in symbols {
            let mut sym = vec![0u8; 24];
            put(&mut sym, 0, add_str(name) as u64, 4);
            sym[4] = info;
            put(&mut sym, 6, shndx as u64, 2);
            put(&mut sym, 16, size, 8);
            symbytes.extend_from_slice(&sym);
        }

        // Section layout:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: symtab (.symtab or .nv.merc.symtab)
        // 4: .text.kern
        // 5..: extra_sections
        let symtab_name: &[u8] = if symtab_kind == SHT_CUDA_MERC_SYMTAB {
            b".nv.merc.symtab"
        } else {
            b".symtab"
        };
        let mut defs: Vec<(u32, u32, u64, usize, u32, u64, Vec<u8>)> = vec![
            (0, 0, 0, 0, 0, 0, vec![]),
            (add_sh(b".shstrtab"), SHT_STRTAB, 0, 0, 0, 0, vec![]),
            (add_sh(b".strtab"), SHT_STRTAB, 0, strtab.len(), 0, 0, strtab),
            (add_sh(symtab_name), symtab_kind, 0, symbytes.len(), 2, 24, symbytes),
            (add_sh(b".text.kern"), 1, SHF_ALLOC | 4, 16, 0, 0, vec![0x11; 16]),
        ];
        for (name, kind, flags, size, data) in extra_sections {
            defs.push((add_sh(name), *kind, *flags, *size, 0, 0, data.clone()));
        }
        defs[1].3 = shstr.len();
        defs[1].6 = shstr;

        let mut image = vec![0u8; 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let mut offsets = Vec::with_capacity(defs.len());
        for (_, kind, _, _, _, _, data) in &defs {
            if *kind == SHT_NOBITS || data.is_empty() {
                offsets.push(image.len());
            } else {
                let off = image.len();
                image.extend_from_slice(data);
                offsets.push(off);
            }
        }
        let shoff = image.len();
        for (i, (name_off, kind, flags, size, link, stride, _)) in defs.iter().enumerate() {
            let mut sh = vec![0u8; 64];
            put(&mut sh, 0, *name_off as u64, 4);
            put(&mut sh, 4, *kind as u64, 4);
            put(&mut sh, 8, *flags, 8);
            put(&mut sh, 24, if i == 0 { 0 } else { offsets[i] as u64 }, 8);
            put(&mut sh, 32, *size as u64, 8);
            put(&mut sh, 40, *link as u64, 4);
            put(&mut sh, 56, *stride, 8);
            image.extend_from_slice(&sh);
        }
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, defs.len() as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn stripping_preserves_debug_prefixed_kernel_sections_in_mercury() {
        let image = state_fixture_cubin(
            &[
                (
                    b".nv.capmerc.text.debug_tiles",
                    1,
                    SHF_CUDA_MERCURY,
                    16,
                    vec![1; 16],
                ),
                (b".nv_debug_line_sass", 1, 0, 8, vec![2; 8]),
                (b".zdebug_line", 1, 0, 8, vec![3; 8]),
                (b".nv.merc.debug_info", 1, SHF_CUDA_MERCURY, 8, vec![4; 8]),
            ],
            SHT_CUDA_MERC_SYMTAB,
            &[(b"debug_tiles", 0x12, 5, 16)],
        );
        let clean = strip_debug(&image).unwrap();
        let elf = Elf::parse(&clean).unwrap();
        assert_eq!(elf.contents(5).unwrap(), &[1; 16]);
        for section in &elf.sections[6..] {
            assert_eq!(section.size, 0);
        }
    }

    #[test]
    fn has_module_state_sections_classifies_stateless_and_stateful_elf_fixtures() {
        // Stateless cubin including per-kernel parameter bank and SM120 Mercury metadata.
        let stateless = state_fixture_cubin(
            &[
                (b".nv.constant0.kern", 1, SHF_ALLOC, 64, vec![0; 64]),
                (b".nv.info.kern", SHT_CUDA_INFO, 0, 16, vec![0; 16]),
                (b".nv.shared.kern", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 1024, vec![]),
                (b".nv.capmerc.text.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".nv.merc.nv.info.kern", SHT_CUDA_MERC_START, SHF_CUDA_MERCURY, 16, vec![0; 16]),
                (b".nv.merc.nv.constant0.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".debug_info", 1, 0, 12, vec![0; 12]),
                // Zero-sized state section with no symbols is empty and stateless.
                (b".nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![]),
            ],
            SHT_SYMTAB,
            &[(b"kern", 0x12, 4, 16)],
        );
        assert!(!has_module_state_sections(&stateless).unwrap());
        let (globals, has_state) = inspect_module_state(&stateless).unwrap();
        assert!(globals.is_empty());
        assert!(!has_state);

        // Every module-level state section family must trigger detection (including SHT_NOBITS and Mercury).
        for &(name, kind) in &[
            (b".nv.global".as_slice(), SHT_NOBITS),
            (b".nv.global.init".as_slice(), 1u32),
            (b".nv.texref".as_slice(), 1u32),
            (b".nv.surfref".as_slice(), 1u32),
            (b".nv.samplerref".as_slice(), 1u32),
            (b".nv.constant0".as_slice(), 1u32),
            (b".nv.constant2.kern".as_slice(), 1u32),
            (b".nv.constant3".as_slice(), 1u32),
            (b".nv.constant4".as_slice(), 1u32),
            (b".bss".as_slice(), SHT_NOBITS),
            (b".bss.state".as_slice(), SHT_NOBITS),
            (b".data".as_slice(), 1u32),
            (b".data.state".as_slice(), 1u32),
            (b".nv.merc.nv.global".as_slice(), SHT_NOBITS),
            (b".nv.merc.global".as_slice(), 1u32),
            (b".nv.merc.nv.constant4".as_slice(), 1u32),
            (b".nv.capmerc.nv.global".as_slice(), 1u32),
        ] {
            let data = if kind == SHT_NOBITS { vec![] } else { vec![1u8; 8] };
            let img = state_fixture_cubin(
                &[(name, kind, SHF_ALLOC | SHF_WRITE, 8, data)],
                SHT_SYMTAB,
                &[(b"kern", 0x12, 4, 16)],
            );
            assert!(
                has_module_state_sections(&img).unwrap(),
                "expected state detection for {}",
                String::from_utf8_lossy(name)
            );
        }

        // Standard and SHT_CUDA_MERC_SYMTAB object symbols referencing a zero-size state section
        // must still be caught via the symbol table pass, while non-object / zero-size / param-bank
        // symbols must not false-positive.
        for symtab_kind in [SHT_SYMTAB, SHT_CUDA_MERC_SYMTAB] {
            let with_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"state_sym", 0x11, 5, 8)],
            );
            assert!(
                has_module_state_sections(&with_obj).unwrap(),
                "expected symbol-pass detection for symtab_kind={symtab_kind:#x}"
            );

            let zero_size_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"empty_sym", 0x11, 5, 0)],
            );
            assert!(!has_module_state_sections(&zero_size_obj).unwrap());

            let func_sym = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"not_object", 0x12, 5, 8)],
            );
            assert!(!has_module_state_sections(&func_sym).unwrap());

            let param_bank_obj = state_fixture_cubin(
                &[(b".nv.constant0.kern", 1, SHF_ALLOC, 32, vec![0; 32])],
                symtab_kind,
                &[(b"param_entry", 0x11, 5, 8)],
            );
            assert!(!has_module_state_sections(&param_bank_obj).unwrap());
        }

        assert!(has_module_state_sections(b"not-an-elf").is_err());
    }
}
