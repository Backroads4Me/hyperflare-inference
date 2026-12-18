/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{Result, invalid};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::OpenOptions,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

struct Mapping {
    pointer: NonNull<u8>,
    length: usize,
    free: Mutex<BTreeMap<usize, BTreeSet<usize>>>,
}

// Allocations never overlap; a mutable slice requires exclusive ownership of its allocation.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.pointer.as_ptr().cast(), self.length);
        }
    }
}

#[derive(Clone)]
pub struct Arena(Arc<Mapping>);

pub struct Extent {
    mapping: Arc<Mapping>,
    offset: usize,
    capacity: usize,
    length: usize,
}

impl Arena {
    pub fn new(length: usize) -> Result<Self> {
        let length = length / 4096 * 4096;
        if length == 0 {
            return Err(invalid("arena must hold at least 4096 bytes"));
        }
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Self::from_pointer(pointer, length, false)
    }

    /// Maps a manager region file shared with clients (`MAP_SHARED`).
    ///
    /// The file must already exist and be exactly `length` bytes, rounded down to a page.
    pub fn open(path: &Path, length: usize) -> Result<Self> {
        let length = length / 4096 * 4096;
        if length == 0 {
            return Err(invalid("arena must hold at least 4096 bytes"));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let size = file.metadata()?.len();
        if size != length as u64 {
            return Err(invalid(format!(
                "region file {} has size {size}, expected {length}",
                path.display()
            )));
        }
        let pointer = flare_selene::shared::region::map_file(&file, length)?;
        Self::from_pointer(pointer, length, true)
    }

    fn from_pointer(pointer: *mut libc::c_void, length: usize, shared: bool) -> Result<Self> {
        // Only advise MADV_HUGEPAGE when Linux THP defrag is non-blocking (defer/never)
        // and THP is not disabled for this mapping kind; unconditional MADV_HUGEPAGE
        // escalates faults to synchronous compaction (defrag=madvise|defer+madvise) or
        // removes __GFP_NORETRY (defrag=always).
        // SAFETY: `pointer` and `length` come from a freshly mapped page-aligned region
        // that remains live for this call.
        unsafe {
            flare_eos::advise_hugepage_if_nonblocking(pointer as usize, length, shared);
        }
        let mut free: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        let mut offset = 0;
        let mut remaining = length;
        while remaining > 0 {
            let size = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
            free.entry(size).or_default().insert(offset);
            offset += size;
            remaining -= size;
        }
        Ok(Self(Arc::new(Mapping {
            pointer: NonNull::new(pointer.cast()).unwrap(),
            length,
            free: Mutex::new(free),
        })))
    }

    pub fn allocate(&self, length: usize) -> Option<Extent> {
        let capacity = length.max(4096).checked_next_power_of_two()?;
        let mut free = self.0.free.lock().unwrap();
        let offset = pop_buddy(&mut free, self.0.length, capacity)?;
        Some(Extent {
            mapping: self.0.clone(),
            offset,
            capacity,
            length,
        })
    }

    /// Takes everything that is free, so nothing can be allocated until the extents drop.
    pub fn reserve_all(&self) -> Vec<Extent> {
        let mut held = Vec::new();
        let mut size = 1usize << (usize::BITS - 1 - self.0.length.leading_zeros());
        while size >= 4096 {
            while let Some(extent) = self.allocate(size) {
                held.push(extent);
            }
            size /= 2;
        }
        held
    }

    /// Whether every allocation in `lengths` could be served simultaneously without
    /// evicting anything from the arena (zero heap allocations).
    pub fn can_allocate_all(&self, lengths: &[usize]) -> bool {
        if lengths.is_empty() {
            return true;
        }
        if lengths.len() == 1 {
            return self.can_allocate(lengths[0]);
        }
        let mut counts = [0usize; usize::BITS as usize];
        {
            let free = self.0.free.lock().unwrap();
            for (&size, offsets) in free.iter() {
                if !offsets.is_empty() {
                    counts[size.trailing_zeros() as usize] = offsets.len();
                }
            }
        }
        for &length in lengths {
            let Some(capacity) = length.max(4096).checked_next_power_of_two() else {
                return false;
            };
            let want = capacity.trailing_zeros() as usize;
            let Some(avail) = (want..counts.len()).find(|&c| counts[c] > 0) else {
                return false;
            };
            counts[avail] -= 1;
            for c in (want..avail).rev() {
                counts[c] += 1;
            }
        }
        true
    }

    /// Allocate one extent per requested byte length in `lengths`, returning
    /// extents in the caller's original grant order.
    ///
    /// Allocates in descending rounded-capacity order so `pop_buddy`'s
    /// high-offset `< 4 MiB` split policy stays consistent with
    /// `can_allocate_all` and `plan_evictions` (splitting any block `>= c_i`
    /// only yields residuals `>= c_i >= c_j` for all subsequent `j > i`).
    pub fn allocate_all(&self, lengths: &[usize]) -> Option<Vec<Extent>> {
        if lengths.is_empty() {
            return Some(Vec::new());
        }
        if lengths.len() == 1 {
            return Some(vec![self.allocate(lengths[0])?]);
        }
        let mut order: Vec<(usize, usize, usize)> = lengths
            .iter()
            .enumerate()
            .map(|(idx, &len)| Some((len.max(4096).checked_next_power_of_two()?, idx, len)))
            .collect::<Option<Vec<_>>>()?;
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut out: Vec<Option<Extent>> = (0..lengths.len()).map(|_| None).collect();
        for (_, idx, len) in order {
            out[idx] = Some(self.allocate(len)?);
        }
        Some(out.into_iter().map(Option::unwrap).collect())
    }

    /// Plan a coalescing victim subset needed to form buddy blocks for every
    /// allocation in `lengths`.
    ///
    /// Victim `i`'s distinct `(offset, capacity)` extents live in
    /// `&ranges[spans[i].0 .. spans[i].0 + spans[i].1]` in eviction priority order.
    /// Returns `Some(chosen_victim_indices)` when all `lengths` can be satisfied by
    /// releasing only those victims, or `None` when even releasing every victim cannot
    /// form the required buddy blocks (preventing destructive partial evictions).
    pub fn plan_evictions(
        &self,
        lengths: &[usize],
        ranges: &[(usize, usize)],
        spans: &[(usize, usize)],
    ) -> Option<Vec<usize>> {
        if lengths.is_empty() {
            return Some(Vec::new());
        }
        let mut capacities: Vec<usize> = lengths
            .iter()
            .map(|&len| len.max(4096).checked_next_power_of_two())
            .collect::<Option<Vec<_>>>()?;
        capacities.sort_unstable_by(|a, b| b.cmp(a));
        let mut free = self.0.free.lock().unwrap().clone();
        let mut released = vec![false; spans.len()];
        let mut chosen = Vec::new();
        let mut undo: Vec<(bool, usize, usize)> = Vec::new();
        for capacity in capacities {
            if pop_buddy(&mut free, self.0.length, capacity).is_some() {
                continue;
            }
            // Probe victims in priority order directly on `free` with a lightweight
            // undo log (avoiding per-chunk BTreeMap clones), then roll back and evict
            // only victims intersecting the coalesced block.
            undo.clear();
            let mut target = None;
            'probe: for (idx, &(start, count)) in spans.iter().enumerate() {
                if released[idx] {
                    continue;
                }
                for &(offset, size) in &ranges[start..start + count] {
                    if size == 0 {
                        continue;
                    }
                    let (blk_off, blk_sz) = push_buddy_logged(&mut free, offset, size, &mut undo);
                    if blk_sz >= capacity {
                        target = Some((idx, blk_off, blk_sz));
                        break 'probe;
                    }
                }
            }
            for (was_inserted, sz, off) in undo.drain(..).rev() {
                if was_inserted {
                    if let Some(offsets) = free.get_mut(&sz) {
                        offsets.remove(&off);
                    }
                } else {
                    free.entry(sz).or_default().insert(off);
                }
            }
            let (trigger_idx, blk_off, blk_sz) = target?;
            let blk_end = blk_off + blk_sz;
            for (idx, &(start, count)) in spans.iter().enumerate().take(trigger_idx + 1) {
                if released[idx] {
                    continue;
                }
                let extents = &ranges[start..start + count];
                if extents
                    .iter()
                    .any(|&(off, sz)| sz > 0 && off >= blk_off && off + sz <= blk_end)
                {
                    released[idx] = true;
                    chosen.push(idx);
                    for &(off, sz) in extents {
                        if sz > 0 {
                            push_buddy(&mut free, off, sz);
                        }
                    }
                }
            }
            pop_buddy(&mut free, self.0.length, capacity)?;
        }
        Some(chosen)
    }

    /// Whether an allocation of `length` bytes could be served without freeing anything.
    pub fn can_allocate(&self, length: usize) -> bool {
        let Some(capacity) = length.max(4096).checked_next_power_of_two() else {
            return false;
        };
        let free = self.0.free.lock().unwrap();
        free.range(capacity..)
            .any(|(_, offsets)| !offsets.is_empty())
    }

    /// Free bytes currently available across all size classes.
    pub fn free_bytes(&self) -> usize {
        self.0.length - self.used()
    }

    pub fn used(&self) -> usize {
        let free = self.0.free.lock().unwrap();
        self.0.length
            - free
                .iter()
                .map(|(size, offsets)| size * offsets.len())
                .sum::<usize>()
    }

    /// Write directly into a leased arena window in tests using the mapping's
    /// writable raw pointer (without casting from an immutable Rust slice).
    #[cfg(test)]
    pub fn write_window(&self, offset: usize, data: &[u8]) {
        assert!(offset.checked_add(data.len()).is_some_and(|end| end <= self.0.length));
        // SAFETY: Test holds the exclusive window lease at `offset..offset+data.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.0.pointer.as_ptr().add(offset),
                data.len(),
            );
        }
    }

    pub fn capacity(&self) -> usize {
        self.0.length
    }
    /// Base pointer and full mapped length of the region. Valid for the life of the
    /// mapping and stable across allocations.
    pub fn mapping(&self) -> (*mut u8, usize) {
        (self.0.pointer.as_ptr(), self.0.length)
    }
}

/// A window-sized view into a shared extent. Holding it keeps the extent
/// allocation alive, so a queued write can read a staging hold slice after the
/// window itself has been acknowledged.
#[derive(Clone)]
pub struct ExtentSlice {
    extent: std::sync::Arc<Extent>,
    within: usize,
    length: usize,
}

impl ExtentSlice {
    pub fn new(extent: std::sync::Arc<Extent>, within: usize, length: usize) -> Self {
        Self {
            extent,
            within,
            length,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.extent.bytes()[self.within..self.within + self.length]
    }
}

impl Extent {
    pub fn bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self.mapping.pointer.as_ptr().add(self.offset), self.length)
        }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.mapping.pointer.as_ptr().add(self.offset),
                self.length,
            )
        }
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Absolute offset of this extent inside its region.
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn truncate(&mut self, length: usize) {
        assert!(length <= self.length);
        let needed = length.max(4096).next_power_of_two();
        let mut free = self.mapping.free.lock().unwrap();
        while self.capacity > needed {
            self.capacity /= 2;
            free.entry(self.capacity)
                .or_default()
                .insert(self.offset + self.capacity);
        }
        self.length = length;
    }

    fn free(&self) {
        let mut free = self.mapping.free.lock().unwrap();
        push_buddy(&mut free, self.offset, self.capacity);
    }
}

fn pop_buddy(
    free: &mut BTreeMap<usize, BTreeSet<usize>>,
    region_len: usize,
    capacity: usize,
) -> Option<usize> {
    // For large arenas (>= 16 MiB), keep sub-4MiB allocations packed at the
    // top of the region and >= 4MiB chunks packed at the bottom so tiny
    // records and tails never fragment the 4MiB window chunk pool.
    let from_top = region_len >= (16 << 20) && capacity < (4 << 20);
    if from_top {
        let (base, size) = free
            .range(capacity..)
            .filter_map(|(&s, offsets)| offsets.last().map(|&off| (off, s)))
            .max_by_key(|&(off, s)| (off + s, std::cmp::Reverse(s)))?;
        free.get_mut(&size).unwrap().remove(&base);
        let mut cur_off = base;
        let mut split = size;
        while split > capacity {
            split /= 2;
            free.entry(split).or_default().insert(cur_off);
            cur_off += split;
        }
        Some(cur_off)
    } else {
        let (&size, _) = free
            .range(capacity..)
            .find(|(_, offsets)| !offsets.is_empty())?;
        let offset = free.get_mut(&size).unwrap().pop_first().unwrap();
        let mut split = size;
        while split > capacity {
            split /= 2;
            free.entry(split).or_default().insert(offset + split);
        }
        Some(offset)
    }
}

fn push_buddy(
    free: &mut BTreeMap<usize, BTreeSet<usize>>,
    mut offset: usize,
    mut size: usize,
) -> (usize, usize) {
    loop {
        let buddy = offset ^ size;
        if !free
            .get_mut(&size)
            .is_some_and(|offsets| offsets.remove(&buddy))
        {
            break;
        }
        offset = offset.min(buddy);
        size *= 2;
    }
    free.entry(size).or_default().insert(offset);
    (offset, size)
}

fn push_buddy_logged(
    free: &mut BTreeMap<usize, BTreeSet<usize>>,
    mut offset: usize,
    mut size: usize,
    undo: &mut Vec<(bool, usize, usize)>,
) -> (usize, usize) {
    loop {
        let buddy = offset ^ size;
        if !free
            .get_mut(&size)
            .is_some_and(|offsets| offsets.remove(&buddy))
        {
            break;
        }
        undo.push((false, size, buddy));
        offset = offset.min(buddy);
        size *= 2;
    }
    free.entry(size).or_default().insert(offset);
    undo.push((true, size, offset));
    (offset, size)
}

impl Drop for Extent {
    fn drop(&mut self) {
        self.free();
    }
}

/// 4096-byte aligned heap buffer for record metadata (header + checksum table).
/// Stored outside `/dev/shm` because metadata is never shared via `WindowGrant`,
/// while keeping 4096-byte alignment for `O_DIRECT` NVMe writebacks.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    alloc_len: usize,
    len: usize,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new(len: usize) -> Self {
        let alloc_len = len
            .max(4096)
            .checked_next_multiple_of(4096)
            .expect("aligned metadata buffer length overflow");
        let layout = std::alloc::Layout::from_size_align(alloc_len, 4096)
            .expect("valid aligned metadata layout");
        // SAFETY: `alloc_len` is a non-zero multiple of 4096.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout);
        };
        Self {
            ptr,
            alloc_len,
            len,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `alloc_len >= len` bytes for the life of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self` has exclusive access and `alloc_len >= len`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::from_size_align(self.alloc_len, 4096)
            .expect("matching aligned metadata layout");
        // SAFETY: allocated with the exact same `layout` in `AlignedBuffer::new`.
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

/// One contiguous payload chunk of a resident record in the shared-memory arena.
pub struct RecordChunk {
    /// Byte offset inside the logical record (`>= header.page_segment`).
    pub record_offset: u64,
    /// Exact byte length of this chunk (`<= extent.bytes().len()`).
    pub length: usize,
    /// Record-relative page index where this chunk's pages start (0 if row-only).
    pub first_page: u32,
    /// Number of complete pages in this chunk (0 if row-only).
    pub pages: u32,
    /// True if this chunk ends with the record's resume row.
    pub row: bool,
    /// Byte offset inside `extents[extent_idx]` where this chunk begins (0 for
    /// dedicated extents; non-zero when multiple grants share one payload extent).
    pub within: usize,
    /// Index into `RecordMemory::extents` owning the shared-memory arena extent.
    pub extent_idx: usize,
}

/// Non-contiguous in-memory representation of one resident record.
///
/// Metadata (`[0 .. header.page_segment)`) lives in a 4096-aligned heap buffer,
/// while payload windows live in independent `<= MAX_WINDOW_BYTES` (or lone
/// oversize page/row) extents from the shared-memory arena. Distinct extents are
/// owned once in `extents` so `truncate` can reclaim buddy space even when three
/// or more grants share one extent and `has_external_holds`/`extent_ranges` run
/// in `O(#extents)`.
pub struct RecordMemory {
    meta: AlignedBuffer,
    extents: Vec<Arc<Extent>>,
    chunks: Vec<RecordChunk>,
}

impl RecordMemory {
    pub fn new(meta_len: usize, extents: Vec<Arc<Extent>>, chunks: Vec<RecordChunk>) -> Self {
        Self {
            meta: AlignedBuffer::new(meta_len),
            extents,
            chunks,
        }
    }

    pub fn meta(&self) -> &[u8] {
        self.meta.bytes()
    }

    pub fn meta_mut(&mut self) -> &mut [u8] {
        self.meta.bytes_mut()
    }

    pub fn chunks(&self) -> &[RecordChunk] {
        &self.chunks
    }

    /// Total arena capacity occupied by all distinct payload extents.
    pub fn capacity(&self) -> usize {
        self.extents.iter().map(|e| e.capacity()).sum()
    }

    /// Iterator over `(offset, capacity)` pairs of every distinct payload extent.
    pub fn extent_ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.extents.iter().map(|e| (e.offset(), e.capacity()))
    }

    /// Whether any payload extent is still held externally (e.g. an active `WindowHold`).
    pub fn has_external_holds(&self) -> bool {
        self.extents.iter().any(|e| Arc::strong_count(e) > 1)
    }

    /// Resolves a record-relative byte range to the single chunk extent that holds it.
    pub fn slice_for(&self, record_offset: u64, length: usize) -> Option<(Arc<Extent>, usize)> {
        let end = record_offset.checked_add(length as u64)?;
        let idx = self
            .chunks
            .partition_point(|c| c.record_offset <= record_offset)
            .checked_sub(1)?;
        let chunk = &self.chunks[idx];
        let chunk_end = chunk.record_offset.checked_add(chunk.length as u64)?;
        if end > chunk_end {
            return None;
        }
        let offset_in_chunk = usize::try_from(record_offset - chunk.record_offset).ok()?;
        Some((
            self.extents[chunk.extent_idx].clone(),
            chunk.within + offset_in_chunk,
        ))
    }

    /// Truncates the resident payload to `new_length` (`header.row_segment` on
    /// former-tip row compaction), immediately freeing dropped trailing chunks and
    /// reclaiming trailing buddy halves on the final extent when no external holds exist.
    pub fn truncate_row(&mut self, new_length: u64) {
        self.chunks.retain(|c| c.record_offset < new_length);
        let used_extents = self
            .chunks
            .iter()
            .map(|c| c.extent_idx + 1)
            .max()
            .unwrap_or(0);
        self.extents.truncate(used_extents);
        if let Some(last) = self.chunks.last_mut() {
            let last_end = last.record_offset + last.length as u64;
            if last_end > new_length {
                debug_assert!(
                    last.row,
                    "RecordMemory::truncate_row expects row-boundary truncation"
                );
                let keep = (new_length - last.record_offset) as usize;
                last.length = keep;
                last.row = false;
            }
            if let Some(extent) = Arc::get_mut(&mut self.extents[last.extent_idx]) {
                extent.truncate(last.within + last.length);
            }
        }
    }

    /// Builds ordered `(offset, address, length)` spans for writing `[0 .. record_length)` to disk.
    pub fn disk_spans(&self, record_length: u64) -> Vec<flare_selene::disk::Span> {
        let mut spans = Vec::with_capacity(1 + self.chunks.len());
        let meta = self.meta.bytes();
        spans.push(flare_selene::disk::Span {
            address: meta.as_ptr() as usize,
            offset: 0,
            length: meta.len(),
        });
        for chunk in &self.chunks {
            if chunk.record_offset >= record_length {
                break;
            }
            let len = (record_length - chunk.record_offset).min(chunk.length as u64) as usize;
            if len == 0 {
                continue;
            }
            let extent = &self.extents[chunk.extent_idx];
            spans.push(flare_selene::disk::Span {
                address: extent.bytes()[chunk.within..chunk.within + len].as_ptr() as usize,
                offset: chunk.record_offset,
                length: len,
            });
        }
        spans
    }
}

#[cfg(test)]
impl RecordMemory {
    /// Test helper: wrap a full `[meta | payload]` record extent, copying `[0..page_segment)`
    /// into the off-arena metadata buffer and shifting the payload to offset 0 of `extent`.
    pub fn from_record_extent(
        header: &flare_selene::record::Header,
        mut extent: Extent,
        row: bool,
    ) -> Self {
        let meta_len = header.page_segment as usize;
        let mut meta = AlignedBuffer::new(meta_len);
        assert!(extent.bytes().len() >= meta_len);
        meta.bytes_mut().copy_from_slice(&extent.bytes()[..meta_len]);
        let payload_len = header.length(row).saturating_sub(header.page_segment) as usize;
        assert!(extent.bytes().len() >= meta_len + payload_len);
        if payload_len > 0 {
            extent
                .bytes_mut()
                .copy_within(meta_len..meta_len + payload_len, 0);
        }
        let chunk = RecordChunk {
            record_offset: header.page_segment,
            length: payload_len,
            first_page: 0,
            pages: header.tail_pages,
            row,
            within: 0,
            extent_idx: 0,
        };
        Self {
            meta,
            extents: vec![Arc::new(extent)],
            chunks: vec![chunk],
        }
    }

    /// Test helper: wrap a payload-only arena extent (`[0..payload_len)`) with encoded header
    /// metadata initialized in the off-arena metadata buffer.
    pub fn from_payload_extent(
        header: &flare_selene::record::Header,
        extent: Extent,
        row: bool,
    ) -> Self {
        let meta_len = header.page_segment as usize;
        let mut meta = AlignedBuffer::new(meta_len);
        if let Ok(encoded) = header.encode() {
            let n = encoded.len().min(meta_len);
            meta.bytes_mut()[..n].copy_from_slice(&encoded[..n]);
        }
        let payload_len = header
            .length(row)
            .saturating_sub(header.page_segment)
            .min(extent.bytes().len() as u64) as usize;
        let chunk = RecordChunk {
            record_offset: header.page_segment,
            length: payload_len,
            first_page: 0,
            pages: header.tail_pages,
            row,
            within: 0,
            extent_idx: 0,
        };
        Self {
            meta,
            extents: vec![Arc::new(extent)],
            chunks: vec![chunk],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buddy_allocation_and_reuse() {
        let arena = Arena::new(8192).unwrap();
        let first = arena.allocate(4096).unwrap();
        let second = arena.allocate(4096).unwrap();
        assert_eq!(first.capacity(), 4096);
        assert!(!arena.can_allocate(4096));
        drop(first);
        assert!(arena.can_allocate(4096));
        drop(second);
        assert_eq!(arena.used(), 0);
        assert!(arena.allocate(8192).is_some());
    }

    #[test]
    fn offsets_are_page_aligned_and_bounded() {
        let arena = Arena::new(16384).unwrap();
        let extent = arena.allocate(9000).unwrap();
        assert_eq!(extent.offset() % 4096, 0);
        assert_eq!(extent.capacity(), 16384);
        assert!(extent.offset() + extent.capacity() <= arena.capacity());
    }

    #[test]
    fn independent_anonymous_arenas_do_not_alias() {
        let left = Arena::new(4096).unwrap();
        let right = Arena::new(4096).unwrap();
        let mut a = left.allocate(4096).unwrap();
        let mut b = right.allocate(4096).unwrap();
        assert_eq!(a.offset(), b.offset());
        a.bytes_mut()[0] = 0xaa;
        assert_eq!(b.bytes()[0], 0);
        b.bytes_mut()[0] = 0xbb;
        assert_eq!(a.bytes()[0], 0xaa);
        assert_eq!(b.bytes()[0], 0xbb);
    }

    #[test]
    fn arc_holds_the_allocation() {
        let arena = Arena::new(8192).unwrap();
        let extent = Arc::new(arena.allocate(4096).unwrap());
        let held = extent.clone();
        assert_eq!(Arc::strong_count(&extent), 2);
        drop(extent);
        // The holder still keeps the allocation alive even though the store dropped its handle.
        assert_eq!(arena.used(), 4096);
        assert!(!arena.can_allocate(8192));
        drop(held);
        assert_eq!(arena.used(), 0);
    }

    #[test]
    fn high_low_split_keeps_small_allocations_out_of_large_chunk_region() {
        let arena = Arena::new(32 << 20).unwrap();
        let big0 = arena.allocate(4 << 20).unwrap();
        let small0 = arena.allocate(64 << 10).unwrap();
        let big1 = arena.allocate(4 << 20).unwrap();
        assert_eq!(big0.offset(), 0);
        assert_eq!(big1.offset(), 4 << 20);
        assert!(small0.offset() >= 28 << 20);
        drop((big0, small0, big1));
        assert_eq!(arena.used(), 0);
    }

    #[test]
    fn plan_evictions_rejects_fragmented_multi_chunk_and_selects_minimal_buddies() {
        let arena = Arena::new(16384).unwrap();
        let b0 = arena.allocate(4096).unwrap();
        let b1 = arena.allocate(4096).unwrap();
        let b2 = arena.allocate(4096).unwrap();
        let b3 = arena.allocate(4096).unwrap();
        let mut by_off = [b0, b1, b2, b3];
        by_off.sort_by_key(|e| e.offset());
        let [e0, e1, e2, e3] = by_off;
        assert_eq!(
            [e0.offset(), e1.offset(), e2.offset(), e3.offset()],
            [0, 4096, 8192, 12288]
        );

        // Two non-buddy 4 KiB blocks total 8 KiB freeable, yet cannot coalesce into an 8 KiB block.
        let non_buddies = [(e1.offset(), 4096), (e3.offset(), 4096)];
        let non_buddy_spans = [(0, 1), (1, 1)];
        assert_eq!(
            arena.plan_evictions(&[8192], &non_buddies, &non_buddy_spans),
            None
        );

        // With buddies (e0, e1) plus an unrelated third block e3, only the coalescable pair is chosen.
        let with_buddies = [
            (e3.offset(), 4096),
            (e0.offset(), 4096),
            (e1.offset(), 4096),
        ];
        let buddy_spans = [(0, 1), (1, 1), (2, 1)];
        assert_eq!(
            arena.plan_evictions(&[8192], &with_buddies, &buddy_spans),
            Some(vec![1, 2])
        );

        // Multi-chunk request where chunk 0 can coalesce (e0 + e1) but chunk 1 cannot (e2 is pinned)
        // must fail atomically with None rather than approving a partial eviction.
        assert_eq!(
            arena.plan_evictions(&[8192, 8192], &with_buddies, &buddy_spans),
            None
        );

        drop((e0, e1, e2, e3));
    }

    #[test]
    fn record_memory_truncate_reclaims_buddy_half_for_three_grant_shared_extent() {
        let arena = Arena::new(16384).unwrap();
        let extent = Arc::new(arena.allocate(12288).unwrap());
        assert_eq!(extent.capacity(), 16384);
        let mut mem = RecordMemory::new(
            4096,
            vec![extent],
            vec![
                RecordChunk {
                    record_offset: 4096,
                    length: 4096,
                    first_page: 0,
                    pages: 1,
                    row: false,
                    within: 0,
                    extent_idx: 0,
                },
                RecordChunk {
                    record_offset: 8192,
                    length: 4096,
                    first_page: 1,
                    pages: 1,
                    row: false,
                    within: 4096,
                    extent_idx: 0,
                },
                RecordChunk {
                    record_offset: 12288,
                    length: 4096,
                    first_page: 0,
                    pages: 0,
                    row: true,
                    within: 8192,
                    extent_idx: 0,
                },
            ],
        );
        assert!(!mem.has_external_holds());
        assert_eq!(mem.capacity(), 16384);
        // Drop the row chunk (`new_length = 12288`); the two remaining page chunks (8192 bytes)
        // must still reclaim the upper 8 KiB buddy half because `extents[0]` holds the sole Arc.
        mem.truncate_row(12288);
        assert_eq!(mem.capacity(), 8192);
        assert!(arena.can_allocate(8192));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn arena_new_and_open_avoid_unconditional_madv_hugepage_under_sync_defrag() {
        fn smaps_vmas(addr: usize, len: usize) -> Option<Vec<(usize, usize, Vec<String>)>> {
            let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
            let end = addr + len;
            let mut found = Vec::new();
            let mut current = None;
            for line in smaps.lines() {
                if let Some((range, _)) = line.split_once(" ")
                    && let Some((s, e)) = range.split_once("-")
                    && let (Ok(vma_start), Ok(vma_end)) =
                        (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
                {
                    current = (vma_start < end && vma_end > addr).then_some((vma_start, vma_end));
                    continue;
                }
                if let Some((vma_start, vma_end)) = current
                    && let Some(rest) = line.strip_prefix("VmFlags:")
                {
                    found.push((
                        vma_start,
                        vma_end,
                        rest.split_whitespace().map(str::to_owned).collect(),
                    ));
                }
            }
            Some(found)
        }

        fn active_token(path: &str) -> Option<String> {
            let text = std::fs::read_to_string(path).ok()?;
            text.split_whitespace()
                .find_map(|tok| tok.strip_prefix("[")?.strip_suffix("]"))
                .map(str::to_owned)
        }

        let defrag = active_token("/sys/kernel/mm/transparent_hugepage/defrag");
        let anon_enabled = active_token("/sys/kernel/mm/transparent_hugepage/enabled");
        let shmem_enabled = active_token("/sys/kernel/mm/transparent_hugepage/shmem_enabled");
        let nonblocking_defrag = matches!(defrag.as_deref(), Some("defer" | "never"));
        let expect_anon_hg =
            nonblocking_defrag && matches!(anon_enabled.as_deref(), Some("always" | "madvise"));
        let expect_shared_hg = nonblocking_defrag && shmem_enabled.as_deref() != Some("deny");

        let bytes = 2 << 20;
        let anon = Arena::new(bytes).unwrap();
        let (ptr, len) = anon.mapping();
        let addr = ptr as usize;
        if let Some(vmas) = smaps_vmas(addr, len) {
            assert_eq!(vmas.len(), 1, "expected one contiguous VMA for Arena::new");
            let (vma_start, vma_end, ref flags) = vmas[0];
            assert!(vma_start <= addr && vma_end >= addr + len);
            let has_hg = flags.iter().any(|f| f == "hg");
            assert_eq!(
                has_hg, expect_anon_hg,
                "Arena::new hg flag mismatch (defrag={defrag:?}, enabled={anon_enabled:?}, flags={flags:?})"
            );
        }

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let filename = format!("selene-arena-thp-test-{}-{stamp}.bin", std::process::id());
        let open_temp = |dir: std::path::PathBuf| {
            let path = dir.join(&filename);
            OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&path)
                .map(|file| (path, file))
        };
        let (path, file) = open_temp(std::path::PathBuf::from("/dev/shm"))
            .or_else(|_| open_temp(std::env::temp_dir()))
            .unwrap();
        struct Unlink(std::path::PathBuf);
        impl Drop for Unlink {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Unlink(path.clone());
        use std::os::fd::AsRawFd;
        if unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, bytes as libc::off_t) } != 0 {
            file.set_len(bytes as u64).unwrap();
        }
        drop(file);

        let shared = Arena::open(&path, bytes).unwrap();
        let (sptr, slen) = shared.mapping();
        let saddr = sptr as usize;
        if let Some(vmas) = smaps_vmas(saddr, slen) {
            assert_eq!(vmas.len(), 1, "expected one contiguous VMA for Arena::open");
            let (vma_start, vma_end, ref flags) = vmas[0];
            assert!(vma_start <= saddr && vma_end >= saddr + slen);
            let has_hg = flags.iter().any(|f| f == "hg");
            if !expect_shared_hg {
                assert!(
                    !has_hg,
                    "Arena::open must not set hg under synchronous or denied THP (defrag={defrag:?}, shmem_enabled={shmem_enabled:?}, flags={flags:?})"
                );
            } else {
                assert!(
                    has_hg,
                    "Arena::open should set hg under non-blocking THP (defrag={defrag:?}, shmem_enabled={shmem_enabled:?}, flags={flags:?})"
                );
            }
        }
    }

    #[test]
    fn can_allocate_all_and_allocate_all_agree_with_from_top_on_ascending_chunks() {
        // 32 MiB arena enables `from_top` for `< 4 MiB` allocations.
        let arena = Arena::new(32 << 20).unwrap();
        // Occupy everything except [0, 1 MiB) and [30 MiB, 32 MiB).
        let free_lo = arena.allocate(1 << 20).unwrap();
        let hold_1m = arena.allocate(1 << 20).unwrap();
        let hold_2m = arena.allocate(2 << 20).unwrap();
        let mut hold_4m = Vec::new();
        for _ in 0..6 {
            hold_4m.push(arena.allocate(4 << 20).unwrap());
        }
        let hold_2m_hi = arena.allocate(2 << 20).unwrap();
        let free_hi = arena.allocate(2 << 20).unwrap();
        assert_eq!(arena.free_bytes(), 0);

        // Ensure free_lo is at a lower offset than free_hi.
        let (drop_1m, drop_2m) = if free_lo.offset() < free_hi.offset() {
            (free_lo, free_hi)
        } else {
            // Allocate from_top puts <4MiB at high offsets, so build exact layout via 4MiB splits:
            drop(free_lo);
            drop(hold_1m);
            drop(hold_2m);
            drop(hold_4m);
            drop(hold_2m_hi);
            drop(free_hi);
            // Carve all 8 x 4 MiB blocks cleanly: block 0 at [0, 4M), block 7 at [28M, 32M).
            let mut b4: Vec<Extent> = (0..8).map(|_| arena.allocate(4 << 20).unwrap()).collect();
            b4.sort_by_key(|e| e.offset());
            let b7 = b4.pop().unwrap();
            let b0 = b4.remove(0);
            drop(b0);
            // Inside [0, 4M): split into 4 x 1M (all <4M, so they fill [3M,4M) down to [0,1M)).
            let a = arena.allocate(1 << 20).unwrap();
            let b = arena.allocate(1 << 20).unwrap();
            let c = arena.allocate(1 << 20).unwrap();
            let lo = arena.allocate(1 << 20).unwrap();
            drop(b7);
            // Inside [28M, 32M): allocate 2M at [30M, 32M) and 2M at [28M, 30M).
            let hi = arena.allocate(2 << 20).unwrap();
            let hold_hi = arena.allocate(2 << 20).unwrap();
            assert!(lo.offset() < hi.offset());
            // Keep all fillers alive by leaking? No, store in a Vec and drop at test end.
            let _keep = (b4, a, b, c, hold_hi);
            drop(lo);
            drop(hi);
            let lengths = [900 << 10, 1536 << 10]; // rounds to [1 MiB, 2 MiB]
            assert!(arena.can_allocate_all(&lengths));
            let extents = arena
                .allocate_all(&lengths)
                .expect("descending allocate_all must satisfy ascending chunks under from_top");
            assert_eq!(extents.len(), 2);
            assert_eq!(extents[0].capacity(), 1 << 20);
            assert_eq!(extents[1].capacity(), 2 << 20);
            drop(extents);
            drop(_keep);
            return;
        };
        let _keep = (hold_1m, hold_2m, hold_4m, hold_2m_hi);
        drop(drop_1m);
        drop(drop_2m);
        let lengths = [900 << 10, 1536 << 10];
        assert!(arena.can_allocate_all(&lengths));
        let extents = arena
            .allocate_all(&lengths)
            .expect("descending allocate_all must satisfy ascending chunks under from_top");
        assert_eq!(extents[0].capacity(), 1 << 20);
        assert_eq!(extents[1].capacity(), 2 << 20);
        drop(extents);
        drop(_keep);
    }

    #[test]
    fn plan_evictions_and_allocate_all_succeed_on_ascending_chunks_after_upfront_eviction() {
        let arena = Arena::new(32 << 20).unwrap();
        let mut b4: Vec<Extent> = (0..8).map(|_| arena.allocate(4 << 20).unwrap()).collect();
        b4.sort_by_key(|e| e.offset());
        let b7 = b4.pop().unwrap();
        let b0 = b4.remove(0);
        drop(b0);
        let f1 = arena.allocate(1 << 20).unwrap();
        let f2 = arena.allocate(1 << 20).unwrap();
        let f3 = arena.allocate(1 << 20).unwrap();
        let v0 = arena.allocate(1 << 20).unwrap(); // [0, 1 MiB)
        drop(b7);
        let v1 = arena.allocate(2 << 20).unwrap(); // [30 MiB, 32 MiB)
        let f4 = arena.allocate(2 << 20).unwrap(); // [28 MiB, 30 MiB)
        assert_eq!(arena.free_bytes(), 0);
        assert!(v0.offset() < v1.offset());

        let lengths = [900 << 10, 1536 << 10]; // [1 MiB, 2 MiB]
        let ranges = [(v0.offset(), v0.capacity()), (v1.offset(), v1.capacity())];
        let spans = [(0, 1), (1, 1)];
        let chosen = arena
            .plan_evictions(&lengths, &ranges, &spans)
            .expect("plan_evictions must find both victims");
        assert_eq!(chosen.len(), 2);

        // Evict ALL planned victims up-front before allocating (matching memory_room_chunks).
        drop(v0);
        drop(v1);
        let extents = arena
            .allocate_all(&lengths)
            .expect("allocate_all must succeed after up-front eviction of planned victims");
        assert_eq!(extents.len(), 2);
        assert_eq!(extents[0].capacity(), 1 << 20);
        assert_eq!(extents[1].capacity(), 2 << 20);
        drop(extents);
        drop((b4, f1, f2, f3, f4));
    }
}
