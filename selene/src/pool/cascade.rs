/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Budget and in-flight refusals retry the same put once. A permanent refusal
//! or an exhausted retry on an ancestor leaves one attempt to send the leaf.
//! Other failures keep the record local for a later move.
//! Manager loss unwinds waiting selections; active moves retain their pins
//! until the drained terminal event. While the manager cannot accept records,
//! the local tier's LRU is the end of the chain.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    time::{Duration, Instant},
};

use crate::{Error, Layout, Result, Retirement, Retiring, Tier};

use super::{
    exporter::{Checksums, HostPin, HostWindow, PutBytes},
    shared::{PutOutcome, PutRefusal, PutRequest, PutSource},
    store::PoolPort,
};

/// Records waiting for a put; selection stops at this bound.
pub(crate) const PENDING_MAX: usize = 64;
/// Puts started at once.
pub(crate) const MOVES_MAX: usize = 4;

/// Supplies a put's bytes from a pinned host chain.
struct PinBytes {
    pin: Box<dyn HostPin>,
    page_bytes: usize,
    row_bytes: usize,
    packed: bool,
}

impl PutBytes for PinBytes {
    fn min_first_page(&self) -> u64 {
        self.pin.homogeneous_suffix_first_page()
    }

    fn fill(
        &mut self,
        first_page: u64,
        page_count: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        let records = self.pin.chain().records.clone();
        let last = records
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::new("the chain to write is empty"))?;
        let end = first_page + u64::from(page_count);
        let mut sums = Checksums {
            pages: Vec::with_capacity(if self.packed { 0 } else { page_count as usize }),
            row: None,
        };
        let (mut base, mut offset) = (0u64, 0usize);
        for (index, record) in records.iter().enumerate() {
            let from = first_page.max(base);
            let to = end.min(base + u64::from(record.pages));
            let count = to.saturating_sub(from) as u32;
            let with_row = row && index == last;
            if count > 0 || with_row {
                let first = if count > 0 {
                    record.first_page + (from - base) as u32
                } else {
                    record.first_page + record.pages
                };
                let window = HostWindow {
                    record: index as u32,
                    first_page: first,
                    page_count: count,
                    row: with_row,
                };
                if self.packed {
                    let n = self.pin.read_packed(&window, &mut dst[offset..])?;
                    offset += n;
                } else {
                    let len = count as usize * self.page_bytes
                        + if with_row { self.row_bytes } else { 0 };
                    let chunk = dst
                        .get_mut(offset..offset + len)
                        .ok_or_else(|| Error::new("the window is smaller than its records"))?;
                    let read = self.pin.read(&window, chunk)?;
                    sums.pages.extend(read.pages);
                    if with_row {
                        sums.row = read.row;
                    }
                    offset += len;
                }
            }
            base += u64::from(record.pages);
        }
        if offset != dst.len() {
            return Err(Error::new("the window is larger than its records"));
        }
        Ok(sums)
    }

    fn chain_records(&self) -> Option<Vec<crate::pool::HostRecord>> {
        Some(self.pin.chain().records.clone())
    }

    fn record_packed_offer(&self, record: usize) -> Option<crate::shared::wire::PackedOffer> {
        self.pin.packed_offer_for(record)
    }

    fn record_literal_offer(
        &mut self,
        record: usize,
    ) -> Result<Option<crate::shared::wire::PackedOffer>> {
        self.pin.literal_packed_offer_for(record)
    }

    fn fill_packed(
        &mut self,
        first_page: u64,
        page_count: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        let records = self.pin.chain().records.clone();
        let last = records
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::new("the chain to write is empty"))?;
        let total_pages: u64 = records.iter().map(|r| u64::from(r.pages)).sum();
        let end = first_page
            .checked_add(u64::from(page_count))
            .ok_or_else(|| Error::new("packed put window exceeds chain pages"))?;
        if end > total_pages || (row && end != total_pages) {
            return Err(Error::new("packed put window exceeds chain pages"));
        }
        let (mut base, mut offset) = (0u64, 0usize);
        for (index, record) in records.iter().enumerate() {
            let from = first_page.max(base);
            let to = end.min(base + u64::from(record.pages));
            let count = to.saturating_sub(from) as u32;
            let with_row = row && index == last;
            if count > 0 || with_row {
                let first = if count > 0 {
                    record.first_page + (from - base) as u32
                } else {
                    record.first_page + record.pages
                };
                let window = HostWindow {
                    record: index as u32,
                    first_page: first,
                    page_count: count,
                    row: with_row,
                };
                let n = self.pin.read_packed(&window, &mut dst[offset..])?;
                offset += n;
            }
            base += u64::from(record.pages);
        }
        if offset != dst.len() {
            return Err(Error::new("the window is larger than its records"));
        }
        Ok(offset)
    }
}

struct Move {
    record: Retiring,
    failures: u8,
    leaf_only: bool,
    mixed_prefix_queued: bool,
    path: VecDeque<crate::PrefixKey>,
    depth: u64,
    /// DRAM records whose puts succeeded on this pass, checked before releasing
    /// a locally promoted row and reported to the local tier on completion.
    offered: Vec<Retiring>,
    /// The DRAM record whose put is currently in flight, promoted into `offered`
    /// only when its put finishes with `Stored` or `Present`.
    in_flight: Option<Retiring>,
    started: Instant,
    /// A predecessor's put has its own candidates; the leaf uses `record.ancestor_keys`.
    predecessor_candidates: Option<Vec<crate::PrefixKey>>,
    /// The parent of the put currently in flight, for root-reason accounting.
    in_flight_parent: Option<crate::PrefixKey>,
}

/// Walk local ancestors of `leaf` into a parent-first retirement path, dropping any
/// leading rowless roots or unprofitable ancestors whose representation (packed vs raw)
/// matches the next node in the chain so their pages can be carried in a single
/// homogeneous root Put. Retains the nearest predecessor able to start a chain on a
/// cold manager above any selected rowless ancestor or when `!leaf_row` so rowless
/// records are not refused as unlinked.
fn ancestor_path<S: crate::store::TierStore>(
    inner: &S,
    leaf: crate::PrefixKey,
    parent: Option<crate::PrefixKey>,
    leaf_row: bool,
) -> VecDeque<crate::PrefixKey> {
    ancestor_path_with_repr(inner, leaf, parent, leaf_row, |key| {
        inner.record_is_packed(key)
    })
}

fn ancestor_path_with_repr<S: crate::store::TierStore>(
    inner: &S,
    leaf: crate::PrefixKey,
    mut parent: Option<crate::PrefixKey>,
    leaf_row: bool,
    is_packed: impl Fn(crate::PrefixKey) -> bool,
) -> VecDeque<crate::PrefixKey> {
    let mut nodes = Vec::new();
    while let Some(local) = parent.and_then(|key| inner.retirement_predecessor(key, false)) {
        parent = local.parent;
        nodes.push(local);
    }
    nodes.reverse();
    if nodes.is_empty() {
        return VecDeque::new();
    }
    let mut persisted_above = false;
    let can_start: Vec<bool> = nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let ok = (i == 0 && node.parent.is_some()) || node.row || persisted_above;
            if inner.persisted_in_pool(node.key) {
                persisted_above = true;
            }
            ok
        })
        .collect();
    let first_boundary = (0..nodes.len()).find(|&i| {
        let next = nodes.get(i + 1).map(|r| r.key).unwrap_or(leaf);
        is_packed(nodes[i].key) != is_packed(next)
    });
    let boundary_start = first_boundary.and_then(|b| (0..=b).rev().find(|&i| can_start[i]));
    let profitable_start = (0..nodes.len())
        .filter(|&i| {
            inner.spill_eligible_pool(nodes[i].key) && !inner.persisted_in_pool(nodes[i].key)
        })
        .find_map(|p| (0..=p).rev().find(|&i| can_start[i]));
    let root_start = (!leaf_row)
        .then(|| (0..nodes.len()).rev().find(|&i| can_start[i]))
        .flatten();
    let start = [boundary_start, profitable_start, root_start]
        .into_iter()
        .flatten()
        .min();
    match start {
        Some(start) => (start..nodes.len())
            .filter(|&i| {
                let next = nodes.get(i + 1).map(|r| r.key).unwrap_or(leaf);
                i == start
                    || is_packed(nodes[i].key) != is_packed(next)
                    || (inner.spill_eligible_pool(nodes[i].key)
                        && !inner.persisted_in_pool(nodes[i].key))
            })
            .map(|i| nodes[i].key)
            .collect(),
        None => VecDeque::new(),
    }
}

impl Move {
    fn candidates(&self) -> &[crate::PrefixKey] {
        self.predecessor_candidates.as_deref().unwrap_or(&self.record.ancestor_keys)
    }
}

pub(crate) struct Cascade {
    /// Records chosen by the local tier, coldest first.
    pending: VecDeque<Move>,
    /// Records whose put is running, by put id.
    moving: HashMap<u64, Move>,
    retry_after: Instant,
    refused_until: Instant,
    #[cfg(test)]
    pub(crate) now: Option<Instant>,
    /// Refusal discards by DRAM/NVMe source tier.
    pub(crate) dropped: [u64; 2],
    pub(crate) refusal_drops: [u64; 5],
    page_bytes: usize,
    row_bytes: usize,
    pub(crate) paths: u64,
    pub(crate) max_depth: u64,
    pub(crate) latency_ns: u64,
    pub(crate) max_latency_ns: u64,
    pub(crate) latency_buckets: [u64; 8],
    /// Root puts the manager stored, by [`crate::RootReason`], with their pages.
    pub(crate) root_records: [u64; crate::RootReason::COUNT],
    pub(crate) root_pages: [u64; crate::RootReason::COUNT],
    pub(crate) deeper_link_records: u64,
    pub(crate) deeper_link_pages: u64,
}

impl Cascade {
    pub(crate) fn new(layout: &Layout) -> Self {
        let now = Instant::now();
        Self {
            paths: 0,
            max_depth: 0,
            latency_ns: 0,
            max_latency_ns: 0,
            latency_buckets: [0; 8],
            root_records: [0; crate::RootReason::COUNT],
            root_pages: [0; crate::RootReason::COUNT],
            deeper_link_records: 0,
            deeper_link_pages: 0,
            pending: VecDeque::new(),
            moving: HashMap::new(),
            retry_after: now,
            refused_until: now,
            #[cfg(test)]
            now: None,
            dropped: [0; 2],
            refusal_drops: [0; 5],
            page_bytes: layout.page_record_bytes as usize,
            row_bytes: layout.row_record_bytes as usize,
        }
    }

    /// Records waiting for a put or being written.
    pub(crate) fn in_progress(&self) -> usize {
        self.pending.len() + self.moving.len()
    }

    /// True when at least one put request is currently live on the pool wire.
    pub(crate) fn has_active_puts(&self) -> bool {
        !self.moving.is_empty()
    }

    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = self.now {
            return now;
        }
        Instant::now()
    }

    pub(crate) fn progress(&mut self) {
        self.retry_after = self.now().max(self.refused_until);
    }

    /// Start bounded puts; unavailable destinations leave records local.
    pub(crate) fn pump<S: crate::store::TierStore, P: PoolPort>(
        &mut self,
        inner: &mut S,
        pool: &mut P,
    ) {
        let up = pool.ready();
        let ready = up && self.now() >= self.retry_after;
        inner.set_spill(ready);
        for record in inner.take_retiring() {
            // A failed put's backoff holds the queue; it does not fail what waits in it.
            if up && self.pending.len() + self.moving.len() < PENDING_MAX + MOVES_MAX {
                let path = if (record.tier == Tier::Dram || !record.row) && record.parent.is_some()
                {
                    ancestor_path(inner, record.key, record.parent, record.row)
                } else {
                    VecDeque::new()
                };
                self.pending.push_back(Move {
                    depth: 1 + path.len() as u64,
                    started: self.now(),
                    offered: Vec::new(),
                    in_flight: None,
                    path,
                    record,
                    failures: 0,
                    leaf_only: false,
                    mixed_prefix_queued: false,
                    predecessor_candidates: None,
                    in_flight_parent: None,
                });
            } else {
                inner.retired(record.key, record.tier, Retirement::Failed, &[]);
            }
        }
        while ready && self.moving.len() < MOVES_MAX && self.now() >= self.retry_after {
            let Some(entry) = self.pending.pop_front() else {
                break;
            };
            self.begin(inner, pool, entry);
        }
        if !up {
            for Move { record, .. } in self.pending.drain(..) {
                inner.retired(record.key, record.tier, Retirement::Failed, &[]);
            }
        }
    }

    fn begin<S: crate::store::TierStore, P: PoolPort>(
        &mut self,
        inner: &mut S,
        pool: &mut P,
        mut entry: Move,
    ) {
        let key = entry.path.front().copied().unwrap_or(entry.record.key);
        let is_predecessor = key != entry.record.key;
        let current = (entry.record.tier == Tier::Dram || is_predecessor)
            .then(|| inner.retirement_predecessor(key, is_predecessor))
            .flatten();
        let mut record = match current {
            Some(record) => record,
            None if !is_predecessor => entry.record.clone(),
            None => return self.failed(inner, &entry.record),
        };
        let pin = match inner.pin_export(record.tier, record.key, 0, record.row) {
            Ok(pin) => pin,
            Err(_) => return self.failed(inner, &entry.record),
        };
        // A chain mixing raw (v3) and packed (v4) spans cannot be streamed as one homogeneous
        // root put against a cold manager. Establish row-bearing predecessors first so the
        // manager holds the prefix before accepting this record's homogeneous suffix.
        if pin.has_mixed_representations() && !entry.leaf_only && !entry.mixed_prefix_queued {
            entry.mixed_prefix_queued = true;
            let packed_by_key: HashMap<_, _> = pin
                .chain()
                .records
                .iter()
                .enumerate()
                .map(|(span, rec)| (rec.key, pin.is_packed(span)))
                .collect();
            let offered: HashSet<_> = entry.offered.iter().map(|o| o.key).collect();
            let queued: HashSet<_> = entry.path.iter().copied().collect();
            let prefix: Vec<_> = ancestor_path_with_repr(
                inner,
                record.key,
                record.parent,
                record.row,
                |k| {
                    packed_by_key
                        .get(&k)
                        .copied()
                        .unwrap_or_else(|| inner.record_is_packed(k))
                },
            )
            .into_iter()
            .filter(|k| !offered.contains(k) && !queued.contains(k))
            .collect();
            if !prefix.is_empty() {
                drop(pin);
                for key in prefix.into_iter().rev() {
                    entry.path.push_front(key);
                }
                return self.begin(inner, pool, entry);
            }
        }
        entry.predecessor_candidates = is_predecessor
            .then(|| std::mem::take(&mut record.ancestor_keys));
        entry.in_flight_parent = record.parent;
        let packed_offer = pin.packed_offer();
        let is_packed = packed_offer.is_some();
        let request = PutRequest {
            key: record.key,
            parent: record.parent,
            ancestor_keys: entry.candidates().to_vec(),
            bucket: record.bucket,
            chain_pages: pin.chain().total_pages,
            tail_pages: record.tail_pages as u64,
            capture_role: record.capture_role,
            child_paths: record.child_paths,
            descendant_row: record.descendant_row,
            next_child: entry
                .path
                .get(1)
                .copied()
                .or_else(|| entry.path.front().map(|_| entry.record.key)),
            row: record.row,
            packed: packed_offer,
            source: PutSource::Host(Box::new(PinBytes {
                pin,
                page_bytes: self.page_bytes,
                row_bytes: self.row_bytes,
                packed: is_packed,
            })),
        };
        entry.in_flight = (record.tier == Tier::Dram).then_some(record);
        match pool.put(request) {
            Ok(id) => {
                self.moving.insert(id, entry);
            }
            Err(_) => {
                entry.in_flight = None;
                self.failed(inner, &entry.record);
            }
        }
    }

    fn back_off(&mut self) {
        self.retry_after = self.now() + Duration::from_millis(50);
    }

    fn failed<S: crate::store::TierStore>(&mut self, inner: &mut S, record: &Retiring) {
        self.back_off();
        inner.set_spill(false);
        inner.retired(record.key, record.tier, Retirement::Failed, &[]);
    }

    /// A put ended. False when it was not one of the cascade's.
    pub(crate) fn ended<S: crate::store::TierStore>(
        &mut self,
        inner: &mut S,
        id: u64,
        outcome: &PutOutcome,
    ) -> bool {
        let Some(mut entry) = self.moving.remove(&id) else {
            return false;
        };
        let completed = entry.in_flight.take();
        if let PutOutcome::Stored { pages, linked, .. } = outcome {
            let candidates = entry.candidates();
            if let Some(parent) = linked {
                if candidates.iter().skip(1).any(|key| key == parent) {
                    self.deeper_link_records += 1;
                    self.deeper_link_pages += pages;
                }
            } else {
                let nearest = candidates.first().copied().or(entry.in_flight_parent);
                let reason = crate::RootReason::from_nearest(nearest) as usize;
                self.root_records[reason] += 1;
                self.root_pages[reason] += pages;
            }
        }
        let record = &entry.record;
        match outcome {
            PutOutcome::Stored { .. } | PutOutcome::Present => {
                if let Some(rec) = completed {
                    entry.offered.push(rec);
                }
                if entry.path.pop_front().is_some() {
                    entry.failures = 0;
                    self.pending.push_front(entry);
                } else {
                    if record.tier == Tier::Dram {
                        if !entry.leaf_only
                            && entry.offered.iter().any(|old| {
                                inner
                                    .retirement_predecessor(old.key, false)
                                    .is_some_and(|current| {
                                        current.row
                                            && (!old.row
                                                || current.capture_role > old.capture_role
                                                || (old.descendant_row && !current.descendant_row)
                                                || (old.child_paths < 2 && current.child_paths >= 2))
                                    })
                            })
                        {
                            self.failed(inner, record);
                            return true;
                        }
                        self.paths += 1;
                        self.max_depth = self.max_depth.max(entry.depth);
                        let elapsed = self.now().duration_since(entry.started).as_nanos() as u64;
                        for (count, ms) in self
                            .latency_buckets
                            .iter_mut()
                            .zip(crate::RETIREMENT_LATENCY_MS)
                        {
                            *count += u64::from(elapsed <= ms * 1_000_000);
                        }
                        self.latency_ns += elapsed;
                        self.max_latency_ns = self.max_latency_ns.max(elapsed);
                    }
                    let how = if entry.leaf_only {
                        Retirement::MovedLeaf
                    } else {
                        Retirement::Moved
                    };
                    inner.retired(record.key, record.tier, how, entry.offered.as_slice());
                }
            }
            PutOutcome::Refused(
                reason @ (PutRefusal::Invalid
                | PutRefusal::Unlinked
                | PutRefusal::Oversize
                | PutRefusal::Budget
                | PutRefusal::Inflight),
            ) => {
                let temporary = matches!(reason, PutRefusal::Budget | PutRefusal::Inflight);
                if temporary {
                    self.back_off();
                    self.refused_until = self.retry_after;
                    if !entry.leaf_only
                        && crate::store::retry_once(&mut entry.failures) == Retirement::Failed
                    {
                        self.pending.push_back(entry);
                        return true;
                    }
                }
                let index = match reason {
                    PutRefusal::Invalid => 0,
                    PutRefusal::Unlinked => 1,
                    PutRefusal::Oversize => 2,
                    PutRefusal::Budget => 3,
                    PutRefusal::Inflight => 4,
                    _ => unreachable!(),
                };
                if temporary || entry.path.is_empty() {
                    self.refusal_drops[index] += 1;
                }
                if entry.path.is_empty() {
                    self.dropped[usize::from(record.tier == Tier::Nvme)] += 1;
                    inner.retired(
                        record.key,
                        record.tier,
                        Retirement::Dropped,
                        entry.offered.as_slice(),
                    );
                } else {
                    entry.path.clear();
                    entry.leaf_only = true;
                    entry.depth = 1;
                    self.pending.push_front(entry);
                }
            }
            _ => {
                self.failed(inner, record);
                if record.tier == Tier::Dram {
                    self.refused_until = self.retry_after;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::PrefixKey;
    use crate::pool::{
        pins::{MemoryPin, MemorySpan, host_chain},
        tiers::{RecordSums, Releases},
    };

    fn key(tokens: u64, salt: u8) -> PrefixKey {
        PrefixKey {
            consumed_tokens: tokens,
            digest: [salt; 16],
        }
    }

    #[test]
    fn put_bytes_cross_the_records_of_the_chain_and_carry_the_persisted_checksums() {
        const PAGE: usize = 64;
        const ROW: usize = 32;
        // Pages of 16 tokens: the first record owns pages 0..3, the second 3..5.
        let first: Vec<u8> = (0..3 * PAGE + ROW).map(|i| i as u8).collect();
        let second: Vec<u8> = (0..2 * PAGE + ROW).map(|i| (i * 3 + 1) as u8).collect();
        let (a, b) = (first.as_ptr() as usize, second.as_ptr() as usize);
        let releases = Releases::default();
        let nodes = [(key(48, 1), 3), (key(80, 2), 2)];
        let pin = MemoryPin {
            chain: host_chain(16, 0, true, &nodes),
            spans: vec![
                MemorySpan {
                    pages: vec![a, a + PAGE, a + 2 * PAGE],
                    row: Some(vec![a + 3 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![10, 11, 12],
                        row: Some(13),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                },
                MemorySpan {
                    pages: vec![b, b + PAGE],
                    row: Some(vec![b + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![20, 21],
                        row: Some(22),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                },
            ],
            layout: Arc::new(crate::Layout {
                page_tokens: 16,
                page_record_bytes: PAGE as u64,
                row_record_bytes: ROW as u64,
                ranks: vec![crate::geometry::RankLayout {
                    page_offset: 0,
                    plane_offsets: vec![0],
                    plane_bytes: vec![64],
                    row_bytes: 64,
                    row_offset: 0,
                }],
            }),
            keys: vec![key(48, 1), key(80, 2)],
            releases: releases.clone(),
        };
        let mut bytes = PinBytes {
            pin: Box::new(pin),
            page_bytes: PAGE,
            row_bytes: ROW,
            packed: false,
        };

        // A window across the boundary between the records.
        let mut dst = vec![0u8; 3 * PAGE];
        let sums = bytes.fill(2, 3, false, &mut dst).unwrap();
        assert_eq!(dst[..PAGE], first[2 * PAGE..3 * PAGE]);
        assert_eq!(dst[PAGE..], second[..2 * PAGE]);
        assert_eq!((sums.pages, sums.row), (vec![12, 20, 21], None));

        // The last window carries the endpoint's row after its pages.
        let mut dst = vec![0u8; 2 * PAGE + ROW];
        let sums = bytes.fill(3, 2, true, &mut dst).unwrap();
        assert_eq!(dst, second);
        assert_eq!((sums.pages, sums.row), (vec![20, 21], Some(22)));

        // A row-only window after every page went in earlier ones.
        let mut dst = vec![0u8; ROW];
        let sums = bytes.fill(5, 0, true, &mut dst).unwrap();
        assert_eq!(dst, second[2 * PAGE..]);
        assert_eq!((sums.pages.len(), sums.row), (0, Some(22)));

        // A window the wrong size, or beyond the chain, is refused.
        assert!(bytes.fill(0, 1, false, &mut [0u8; PAGE + 1]).is_err());
        assert!(bytes.fill(4, 3, false, &mut [0u8; 3 * PAGE]).is_err());
        drop(bytes);
        assert_eq!(releases.drain(), [key(48, 1), key(80, 2)]);
    }

    #[test]
    fn mixed_raw_parent_and_packed_child_offers_packed_suffix_and_reverse_stays_raw() {
        use crate::memory::PackedMemory;
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };
        const PAGE: usize = 64;
        const ROW: usize = 32;
        let raw_parent: Vec<u8> = (0..3 * PAGE + ROW).map(|i| i as u8).collect();
        let packed_p3 = vec![0xAAu8; 20];
        let packed_p4 = vec![0xBBu8; 24];
        let packed_row = vec![0xCCu8; 16];
        let mut packed_page_slab = vec![0u8; PAGE];
        packed_page_slab[..20].copy_from_slice(&packed_p3);
        packed_page_slab[20..44].copy_from_slice(&packed_p4);
        let mut packed_row_slab = vec![0u8; PAGE];
        packed_row_slab[..16].copy_from_slice(&packed_row);
        let make_pkt = |kind: Kind, idx: u64, data: &[u8], orig: u64| PackedUnit {
            kind: kind as i32,
            logical_index: idx,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![1u8; 32],
            original_length: orig,
            stored_length: data.len() as u64,
            stored_crc: crate::shared::packed::crc32(data),
            original_crc: 1,
            raw_xxh3: 0,
            replicas: Vec::new(),
        };
        let packed_mem = Arc::new(PackedMemory {
            first_page: 3,
            page_count: 2,
            pages: vec![
                (make_pkt(Kind::Page, 3, &packed_p3, PAGE as u64), 0),
                (make_pkt(Kind::Page, 4, &packed_p4, PAGE as u64), 20),
            ],
            row: Some(vec![(make_pkt(Kind::Row, 0, &packed_row, ROW as u64), 0)]),
        });
        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![64],
                row_bytes: 32,
                row_offset: 0,
            }],
        });

        // 1. Raw v3 parent (pages 0..3) + packed v4 child (pages 3..5 + row):
        //    `packed_offer()` must return the child's packed suffix starting at page 3,
        //    and `PinBytes::fill(3, 2, true, ...)` must stream the packed child cleanly.
        let (a, pp, pr) = (
            raw_parent.as_ptr() as usize,
            packed_page_slab.as_ptr() as usize,
            packed_row_slab.as_ptr() as usize,
        );
        let nodes = [(key(48, 1), 3), (key(80, 2), 2)];
        let pin = MemoryPin {
            chain: host_chain(16, 0, true, &nodes),
            spans: vec![
                MemorySpan {
                    pages: vec![a, a + PAGE, a + 2 * PAGE],
                    row: Some(vec![a + 3 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![10, 11, 12],
                        row: Some(13),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                },
                MemorySpan {
                    pages: vec![pp],
                    row: Some(vec![pr]),
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(packed_mem.clone()),
                    slab_bytes: PAGE,
                },
            ],
            layout: layout.clone(),
            keys: vec![key(48, 1), key(80, 2)],
            releases: Releases::default(),
        };
        let offer = pin
            .packed_offer()
            .expect("raw parent + packed child must offer packed suffix");
        assert_eq!(offer.first_page, 3);
        assert_eq!(offer.units.len(), 3);
        let mut bytes = PinBytes {
            pin: Box::new(pin),
            page_bytes: PAGE,
            row_bytes: ROW,
            packed: true,
        };
        let mut dst = vec![0u8; 20 + 24 + 16];
        bytes.fill(3, 2, true, &mut dst).unwrap();
        assert_eq!(&dst[..20], packed_p3.as_slice());
        assert_eq!(&dst[20..44], packed_p4.as_slice());
        assert_eq!(&dst[44..], packed_row.as_slice());
        // Nonterminal row-only fill_packed fails closed while terminal (5, 0, true) succeeds.
        let mut row_dst = vec![0u8; 16];
        assert!(bytes.fill_packed(4, 0, true, &mut row_dst).is_err());
        assert_eq!(bytes.fill_packed(5, 0, true, &mut row_dst).unwrap(), 16);
        assert_eq!(row_dst.as_slice(), packed_row.as_slice());

        // 2. Reverse ordering (packed parent + raw child): `packed_offer()` returns None
        //    and raw suffix fill for the raw child succeeds cleanly.
        let raw_child: Vec<u8> = (0..2 * PAGE + ROW).map(|i| (i * 5 + 3) as u8).collect();
        let rc = raw_child.as_ptr() as usize;
        let rev_pin = MemoryPin {
            chain: host_chain(16, 0, true, &nodes),
            spans: vec![
                MemorySpan {
                    pages: vec![pp],
                    row: None,
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(packed_mem),
                    slab_bytes: PAGE,
                },
                MemorySpan {
                    pages: vec![rc, rc + PAGE],
                    row: Some(vec![rc + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![20, 21],
                        row: Some(22),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                },
            ],
            layout,
            keys: vec![key(48, 1), key(80, 2)],
            releases: Releases::default(),
        };
        assert!(rev_pin.packed_offer().is_none());
        let mut rev_bytes = PinBytes {
            pin: Box::new(rev_pin),
            page_bytes: PAGE,
            row_bytes: ROW,
            packed: false,
        };
        let mut raw_dst = vec![0u8; 2 * PAGE + ROW];
        let sums = rev_bytes.fill(3, 2, true, &mut raw_dst).unwrap();
        assert_eq!(raw_dst, raw_child);
        assert_eq!((sums.pages, sums.row), (vec![20, 21], Some(22)));
    }

    #[test]
    fn cold_manager_retires_mixed_raw_and_packed_nvme_chains_parent_first() {
        use crate::memory::PackedMemory;
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };
        use crate::store::TierStore;
        use std::collections::HashSet;

        const PAGE: usize = 64;
        const ROW: usize = 32;
        let p_key = key(48, 1);
        let c_key = key(80, 2);
        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![64],
                row_bytes: 32,
                row_offset: 0,
            }],
        });

        let make_pkt = |kind: Kind, idx: u64, data: &[u8], orig: u64| PackedUnit {
            kind: kind as i32,
            logical_index: idx,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![1u8; 32],
            original_length: orig,
            stored_length: data.len() as u64,
            stored_crc: crate::shared::packed::crc32(data),
            original_crc: 1,
            raw_xxh3: 0,
            replicas: Vec::new(),
        };

        struct MixedDiskStore {
            layout: Arc<crate::Layout>,
            parent_packed: bool,
            raw_p: Vec<u8>,
            raw_c: Vec<u8>,
            packed_p_pages: Vec<u8>,
            packed_p_row: Vec<u8>,
            packed_c_pages: Vec<u8>,
            packed_c_row: Vec<u8>,
            packed_p_mem: Arc<PackedMemory>,
            packed_c_mem: Arc<PackedMemory>,
            retiring: Vec<Retiring>,
            retired: Vec<(PrefixKey, Retirement)>,
        }

        impl crate::store::HostStore for MixedDiskStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }

        impl TierStore for MixedDiskStore {
            fn pin_export(
                &mut self,
                tier: Tier,
                target: PrefixKey,
                _: u64,
                want_row: bool,
            ) -> std::result::Result<Box<dyn HostPin>, crate::ExportRefusal> {
                assert_eq!(tier, Tier::Nvme);
                let p_key = key(48, 1);
                let c_key = key(80, 2);
                let raw_p_span = || MemorySpan {
                    pages: vec![
                        self.raw_p.as_ptr() as usize,
                        self.raw_p.as_ptr() as usize + PAGE,
                        self.raw_p.as_ptr() as usize + 2 * PAGE,
                    ],
                    row: want_row.then(|| vec![self.raw_p.as_ptr() as usize + 3 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![10, 11, 12],
                        row: want_row.then_some(13),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let packed_p_span = || MemorySpan {
                    pages: vec![self.packed_p_pages.as_ptr() as usize],
                    row: want_row.then(|| vec![self.packed_p_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(self.packed_p_mem.clone()),
                    slab_bytes: PAGE,
                };
                let raw_c_span = || MemorySpan {
                    pages: vec![
                        self.raw_c.as_ptr() as usize,
                        self.raw_c.as_ptr() as usize + PAGE,
                    ],
                    row: want_row.then(|| vec![self.raw_c.as_ptr() as usize + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![20, 21],
                        row: want_row.then_some(22),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let packed_c_span = || MemorySpan {
                    pages: vec![self.packed_c_pages.as_ptr() as usize],
                    row: want_row.then(|| vec![self.packed_c_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(self.packed_c_mem.clone()),
                    slab_bytes: PAGE,
                };
                if target == p_key {
                    let span = if self.parent_packed { packed_p_span() } else { raw_p_span() };
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(p_key, 3)]),
                        spans: vec![span],
                        layout: self.layout.clone(),
                        keys: vec![p_key],
                        releases: Releases::default(),
                    }))
                } else {
                    let (s0, s1) = if self.parent_packed {
                        (packed_p_span(), raw_c_span())
                    } else {
                        (raw_p_span(), packed_c_span())
                    };
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(p_key, 3), (c_key, 2)]),
                        spans: vec![s0, s1],
                        layout: self.layout.clone(),
                        keys: vec![p_key, c_key],
                        releases: Releases::default(),
                    }))
                }
            }
            fn retirement_predecessor(&self, target: PrefixKey, _: bool) -> Option<Retiring> {
                (target == key(48, 1)).then(|| Retiring {
                    tier: Tier::Nvme,
                    key: target,
                    parent: None,
                    ancestor_keys: Vec::new(),
                    bucket: [0; 16],
                    tail_pages: 3,
                    row: true,
                    capture_role: crate::CaptureRole::Endpoint,
                    child_paths: 1,
                    descendant_row: true,
                })
            }
            fn take_retiring(&mut self) -> Vec<Retiring> {
                std::mem::take(&mut self.retiring)
            }
            fn retired(&mut self, k: PrefixKey, _: Tier, how: Retirement, _: &[Retiring]) {
                self.retired.push((k, how));
            }
        }

        // Cold manager simulator: rejects any full mixed root put, accepts parent at first_page=0,
        // and accepts child suffix at first_page=3 once parent is stored.
        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            force_root: bool,
            completed: Vec<(u64, PutOutcome)>,
            log: Vec<(PrefixKey, bool, u64)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let first_page =
                    if !self.force_root && req.parent.is_some_and(|p| self.held.contains(&p)) {
                        3
                    } else {
                        0
                    };
                let PutSource::Host(mut bytes) = req.source;
                if first_page < bytes.min_first_page() {
                    self.log.push((req.key, req.packed.is_some(), first_page));
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Invalid)));
                    return Ok(id);
                }
                let page_count = (req.chain_pages - first_page) as u32;
                let is_packed = req
                    .packed
                    .as_ref()
                    .is_some_and(|o| o.first_page <= first_page);
                let dst_len = if is_packed {
                    req.packed
                        .as_ref()
                        .unwrap()
                        .units
                        .iter()
                        .filter(|u| {
                            u.kind == Kind::Row as i32 || u.logical_index >= first_page
                        })
                        .map(|u| u.stored_length as usize)
                        .sum()
                } else {
                    page_count as usize * PAGE + usize::from(req.row) * ROW
                };
                let mut buf = vec![0u8; dst_len];
                bytes
                    .fill(first_page, page_count, req.row, &mut buf)
                    .expect("cold manager fill must succeed without mixed-span read error");
                self.held.insert(req.key);
                self.log.push((req.key, is_packed, first_page));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: dst_len as u64,
                        pages: u64::from(page_count),
                        linked: (!self.force_root)
                            .then(|| req.parent.filter(|p| self.held.contains(p)))
                            .flatten(),
                    },
                ));
                Ok(id)
            }
        }

        for (parent_packed, force_root) in [
            (false, false),
            (true, false),
            (false, true),
            (true, true),
        ] {
            let mut packed_p_pages = vec![0u8; PAGE];
            packed_p_pages[..12].fill(0x11);
            packed_p_pages[12..24].fill(0x22);
            packed_p_pages[24..36].fill(0x33);
            let mut packed_p_row = vec![0u8; PAGE];
            packed_p_row[..10].fill(0x44);
            let mut packed_c_pages = vec![0u8; PAGE];
            packed_c_pages[..14].fill(0x55);
            packed_c_pages[14..28].fill(0x66);
            let mut packed_c_row = vec![0u8; PAGE];
            packed_c_row[..12].fill(0x77);

            let packed_p_mem = Arc::new(PackedMemory {
                first_page: 0,
                page_count: 3,
                pages: vec![
                    (make_pkt(Kind::Page, 0, &packed_p_pages[..12], PAGE as u64), 0),
                    (make_pkt(Kind::Page, 1, &packed_p_pages[12..24], PAGE as u64), 12),
                    (make_pkt(Kind::Page, 2, &packed_p_pages[24..36], PAGE as u64), 24),
                ],
                row: Some(vec![(make_pkt(Kind::Row, 0, &packed_p_row[..10], ROW as u64), 0)]),
            });
            let packed_c_mem = Arc::new(PackedMemory {
                first_page: 3,
                page_count: 2,
                pages: vec![
                    (make_pkt(Kind::Page, 3, &packed_c_pages[..14], PAGE as u64), 0),
                    (make_pkt(Kind::Page, 4, &packed_c_pages[14..28], PAGE as u64), 14),
                ],
                row: Some(vec![(make_pkt(Kind::Row, 0, &packed_c_row[..12], ROW as u64), 0)]),
            });

            let mut store = MixedDiskStore {
                layout: layout.clone(),
                parent_packed,
                raw_p: vec![0xA1; 3 * PAGE + ROW],
                raw_c: vec![0xB2; 2 * PAGE + ROW],
                packed_p_pages,
                packed_p_row,
                packed_c_pages,
                packed_c_row,
                packed_p_mem,
                packed_c_mem,
                retiring: vec![Retiring {
                    tier: Tier::Nvme,
                    key: c_key,
                    parent: Some(p_key),
                    ancestor_keys: vec![p_key],
                    bucket: [0; 16],
                    tail_pages: 2,
                    row: true,
                    capture_role: crate::CaptureRole::Endpoint,
                    child_paths: 0,
                    descendant_row: false,
                }],
                retired: Vec::new(),
            };
            let mut mgr = ColdManager {
                next_id: 0,
                held: HashSet::new(),
                force_root,
                completed: Vec::new(),
                log: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..4 {
                cascade.pump(&mut store, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut store, id, &outcome));
                }
            }
            if force_root {
                assert_eq!(
                    store.retired,
                    vec![(c_key, Retirement::Dropped)],
                    "forced mixed root (REROOT_DEPTH) must drop cleanly without retry loops"
                );
                assert_eq!(
                    mgr.log,
                    vec![(p_key, parent_packed, 0), (c_key, !parent_packed, 0)],
                );
            } else {
                assert_eq!(store.retired, vec![(c_key, Retirement::Moved)]);
                assert_eq!(
                    mgr.log,
                    vec![
                        (p_key, parent_packed, 0),
                        (c_key, !parent_packed, 3),
                    ],
                    "cold manager must retire parent first at page 0, then child suffix at page 3"
                );
            }
        }
    }

    #[test]
    fn cascade_skips_unprofitable_ancestor_and_streams_profitable_child_as_root_put() {
        use crate::History;
        use crate::store::{HostStore, TierStore};
        use crate::testing::{SimulatedGpu, TestHistory, geometry};

        const PT: u64 = 64;
        const PAGE: usize = 8192;
        const ROW: usize = 4096;
        let geo = vec![geometry(PT, &[("k", 4096), ("v", 4096)], ROW as u64)];
        let layout = Layout::new(&geo).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = crate::slab::SlabPool::new(PAGE as u64, intake + 16, intake).unwrap();
        let (transfers, gpu) = SimulatedGpu::shared_mapped(&geo).unwrap();
        let mut memory = crate::memory::MemoryStore::new([9; 32], pool, transfers).unwrap();
        let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
        memory.announce_records(announcer).unwrap();
        memory.set_spill(true);
        memory.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::HostNvme,
            rate_bytes_per_sec: crate::INITIAL_STAGED_DISK_RATE,
        }));

        // Populate distinct GPU pages & rows for parent A (1 page) and child B (+2 pages = 3 pages total).
        let mut h = TestHistory::new([9; 32]);
        let tokens: Vec<u32> = (0..(4 * PT) as u32).map(|i| i * 31 + 7).collect();
        h.append(&tokens, &[]).unwrap();
        for p in 0..3u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(p, vec![(p + 1) as u8; PAGE]);
        }
        gpu.rows.lock().unwrap().insert(1, vec![0xAA; ROW]);
        gpu.rows.lock().unwrap().insert(2, vec![0xBB; ROW]);

        let a_key = h.key_at(PT).unwrap();
        let b_key = h.key_at(3 * PT).unwrap();
        let parent_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(1),
            key: a_key,
            ancestors: Vec::new(),
            bucket: h.bucket_at(PT).unwrap(),
            chain_pages: vec![crate::PageId(0)],
            tail_pages: 1,
            slot: crate::StateSlotId(1),
            prefill_saved_ns: 5_000, // unprofitable: transfer ~4 us >= 2.5 us
            reused: false,
        };
        let child_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(2),
            key: b_key,
            ancestors: vec![a_key],
            bucket: h.bucket_at(3 * PT).unwrap(),
            chain_pages: vec![crate::PageId(0), crate::PageId(1), crate::PageId(2)],
            tail_pages: 2,
            slot: crate::StateSlotId(2),
            prefill_saved_ns: 50_000_000, // profitable
            reused: false,
        };

        let deadline = Instant::now() + Duration::from_secs(5);
        for cp in [&parent_cp, &child_cp] {
            assert_eq!(memory.store(cp).unwrap(), crate::StoreOutcome::Queued);
            while memory.announced_sums(&cp.key).is_none() {
                assert!(
                    Instant::now() < deadline,
                    "checkpoint {:?} was not announced",
                    cp.key
                );
                memory.poll(&mut Vec::new()).unwrap();
                std::thread::yield_now();
            }
        }
        assert!(!memory.spill_eligible_pool(a_key));
        assert!(memory.spill_eligible_pool(b_key));
        assert_eq!(memory.pending_pool_drain(), 1);
        assert!(ancestor_path(&memory, b_key, Some(a_key), true).is_empty());

        // Trigger retirement via shutdown drain mode.
        assert_eq!(memory.begin_pool_drain().map(|(c, _)| c), Some(1));
        memory.poll(&mut Vec::new()).unwrap();

        struct RecordingPool {
            next_id: u64,
            puts: Vec<(PrefixKey, u64, Vec<u8>)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for RecordingPool {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let PutSource::Host(mut bytes) = req.source;
                let len = req.chain_pages as usize * PAGE + usize::from(req.row) * ROW;
                let mut dst = vec![0u8; len];
                bytes.fill(0, req.chain_pages as u32, req.row, &mut dst)?;
                self.puts.push((req.key, req.chain_pages, dst));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: len as u64,
                        pages: req.chain_pages,
                        linked: None,
                    },
                ));
                Ok(id)
            }
        }

        let mut pool_port = RecordingPool {
            next_id: 0,
            puts: Vec::new(),
            completed: Vec::new(),
        };
        let mut cascade = Cascade::new(&layout);
        cascade.pump(&mut memory, &mut pool_port);
        for (id, outcome) in pool_port.completed.drain(..) {
            assert!(cascade.ended(&mut memory, id, &outcome));
        }

        // Only ONE root Put for `b_key` carrying all 3 pages (A's page 0 + B's pages 1..2) + B's row.
        assert_eq!(pool_port.puts.len(), 1);
        let (put_key, chain_pages, payload) = &pool_port.puts[0];
        assert_eq!(*put_key, b_key);
        assert_eq!(*chain_pages, 3);
        assert_eq!(&payload[0..PAGE], &vec![1u8; PAGE][..]);
        assert_eq!(&payload[PAGE..2 * PAGE], &vec![2u8; PAGE][..]);
        assert_eq!(&payload[2 * PAGE..3 * PAGE], &vec![3u8; PAGE][..]);
        assert_eq!(&payload[3 * PAGE..3 * PAGE + ROW], &vec![0xBBu8; ROW][..]);
        assert_eq!(
            cascade.root_records,
            [0, 1],
            "homogeneous parent-skipping root put must be counted under RootReason::NoHeldAncestor"
        );
        assert_eq!(
            cascade.root_pages,
            [0, 3],
            "homogeneous parent-skipping root put must count all 3 carried pages"
        );
        assert_eq!(memory.pending_pool_drain(), 0);
        memory.close().unwrap();
    }

    #[test]
    fn mixed_format_chain_preserves_unprofitable_boundary_ancestor_for_cold_manager() {
        use crate::memory::PackedMemory;
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };
        use crate::store::TierStore;
        use std::collections::HashSet;

        // 1. `ancestor_path` skips an unprofitable same-format ancestor `a` (raw -> raw) but
        //    stops before the representation boundary `b` (raw -> packed) so `b` is still put.
        struct ReprStore {
            records: HashMap<PrefixKey, Retiring>,
            packed: HashSet<PrefixKey>,
            eligible: HashSet<PrefixKey>,
        }
        impl crate::store::HostStore for ReprStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for ReprStore {
            fn retirement_predecessor(&self, k: PrefixKey, _: bool) -> Option<Retiring> {
                self.records.get(&k).cloned()
            }
            fn spill_eligible_pool(&self, k: PrefixKey) -> bool {
                self.eligible.contains(&k)
            }
            fn record_is_packed(&self, k: PrefixKey) -> bool {
                self.packed.contains(&k)
            }
        }
        let a = key(32, 1);
        let b = key(64, 2);
        let c = key(96, 3);
        let mk = |k: PrefixKey, parent: Option<PrefixKey>| Retiring {
            tier: Tier::Dram,
            key: k,
            parent,
            ancestor_keys: Vec::new(),
            bucket: [0; 16],
            tail_pages: 2,
            row: true,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 1,
            descendant_row: true,
        };
        let repr_store = ReprStore {
            records: HashMap::from([(a, mk(a, None)), (b, mk(b, Some(a)))]),
            packed: HashSet::from([c]),
            eligible: HashSet::from([c]),
        };
        assert_eq!(
            ancestor_path(&repr_store, c, Some(b), true),
            VecDeque::from([b]),
            "must skip raw->raw unprofitable `a` but keep raw->packed boundary `b`"
        );

        // 2. End-to-end Cascade handover of a mixed raw/packed chain whose parent is unprofitable
        //    to a cold manager succeeds cleanly in both directions without min_first_page refusal.
        const PAGE: usize = 64;
        const ROW: usize = 32;
        let p_key = key(48, 10);
        let c_key = key(80, 11);
        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![64],
                row_bytes: 32,
                row_offset: 0,
            }],
        });
        let make_pkt = |kind: Kind, idx: u64, data: &[u8], orig: u64| PackedUnit {
            kind: kind as i32,
            logical_index: idx,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![1u8; 32],
            original_length: orig,
            stored_length: data.len() as u64,
            stored_crc: crate::shared::packed::crc32(data),
            original_crc: 1,
            raw_xxh3: 0,
            replicas: Vec::new(),
        };

        struct UnprofitableMixedStore {
            layout: Arc<crate::Layout>,
            parent_packed: bool,
            tier: Tier,
            p_key: PrefixKey,
            c_key: PrefixKey,
            raw_p: Vec<u8>,
            raw_c: Vec<u8>,
            packed_p_pages: Vec<u8>,
            packed_p_row: Vec<u8>,
            packed_c_pages: Vec<u8>,
            packed_c_row: Vec<u8>,
            packed_p_mem: Arc<PackedMemory>,
            packed_c_mem: Arc<PackedMemory>,
            retiring: Vec<Retiring>,
            retired: Vec<(PrefixKey, Retirement)>,
        }
        impl crate::store::HostStore for UnprofitableMixedStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for UnprofitableMixedStore {
            fn spill_eligible_pool(&self, target: PrefixKey) -> bool {
                target != self.p_key
            }
            fn record_is_packed(&self, target: PrefixKey) -> bool {
                if target == self.p_key {
                    self.parent_packed
                } else {
                    !self.parent_packed
                }
            }
            fn pin_export(
                &mut self,
                _: Tier,
                target: PrefixKey,
                _: u64,
                want_row: bool,
            ) -> std::result::Result<Box<dyn HostPin>, crate::ExportRefusal> {
                let raw_p_span = || MemorySpan {
                    pages: vec![
                        self.raw_p.as_ptr() as usize,
                        self.raw_p.as_ptr() as usize + PAGE,
                        self.raw_p.as_ptr() as usize + 2 * PAGE,
                    ],
                    row: want_row.then(|| vec![self.raw_p.as_ptr() as usize + 3 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![10, 11, 12],
                        row: want_row.then_some(13),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let packed_p_span = || MemorySpan {
                    pages: vec![self.packed_p_pages.as_ptr() as usize],
                    row: want_row.then(|| vec![self.packed_p_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(self.packed_p_mem.clone()),
                    slab_bytes: PAGE,
                };
                let raw_c_span = || MemorySpan {
                    pages: vec![
                        self.raw_c.as_ptr() as usize,
                        self.raw_c.as_ptr() as usize + PAGE,
                    ],
                    row: want_row.then(|| vec![self.raw_c.as_ptr() as usize + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![20, 21],
                        row: want_row.then_some(22),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let packed_c_span = || MemorySpan {
                    pages: vec![self.packed_c_pages.as_ptr() as usize],
                    row: want_row.then(|| vec![self.packed_c_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(self.packed_c_mem.clone()),
                    slab_bytes: PAGE,
                };
                if target == self.p_key {
                    let span = if self.parent_packed {
                        packed_p_span()
                    } else {
                        raw_p_span()
                    };
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(self.p_key, 3)]),
                        spans: vec![span],
                        layout: self.layout.clone(),
                        keys: vec![self.p_key],
                        releases: Releases::default(),
                    }))
                } else {
                    let (s0, s1) = if self.parent_packed {
                        (packed_p_span(), raw_c_span())
                    } else {
                        (raw_p_span(), packed_c_span())
                    };
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(self.p_key, 3), (self.c_key, 2)]),
                        spans: vec![s0, s1],
                        layout: self.layout.clone(),
                        keys: vec![self.p_key, self.c_key],
                        releases: Releases::default(),
                    }))
                }
            }
            fn retirement_predecessor(&self, target: PrefixKey, _: bool) -> Option<Retiring> {
                if target == self.p_key {
                    Some(Retiring {
                        tier: self.tier,
                        key: self.p_key,
                        parent: None,
                        ancestor_keys: Vec::new(),
                        bucket: [0; 16],
                        tail_pages: 3,
                        row: true,
                        capture_role: crate::CaptureRole::Endpoint,
                        child_paths: 1,
                        descendant_row: true,
                    })
                } else if target == self.c_key {
                    Some(Retiring {
                        tier: self.tier,
                        key: self.c_key,
                        parent: Some(self.p_key),
                        ancestor_keys: vec![self.p_key],
                        bucket: [0; 16],
                        tail_pages: 2,
                        row: true,
                        capture_role: crate::CaptureRole::Endpoint,
                        child_paths: 0,
                        descendant_row: false,
                    })
                } else {
                    None
                }
            }
            fn take_retiring(&mut self) -> Vec<Retiring> {
                std::mem::take(&mut self.retiring)
            }
            fn retired(&mut self, k: PrefixKey, _: Tier, how: Retirement, _: &[Retiring]) {
                self.retired.push((k, how));
            }
        }

        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            completed: Vec<(u64, PutOutcome)>,
            log: Vec<(PrefixKey, bool, u64)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let PutSource::Host(mut bytes) = req.source;
                let first_page = match req.parent {
                    Some(p) if self.held.contains(&p) => req.chain_pages - req.tail_pages,
                    _ => 0,
                };
                if first_page < bytes.min_first_page() {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Invalid)));
                    return Ok(id);
                }
                let page_count = (req.chain_pages - first_page) as u32;
                let is_packed = req.packed.is_some();
                let dst_len = if is_packed {
                    req.packed
                        .as_ref()
                        .unwrap()
                        .units
                        .iter()
                        .filter(|u| u.kind == Kind::Row as i32 || u.logical_index >= first_page)
                        .map(|u| u.stored_length as usize)
                        .sum()
                } else {
                    page_count as usize * PAGE + usize::from(req.row) * ROW
                };
                let mut buf = vec![0u8; dst_len];
                bytes
                    .fill(first_page, page_count, req.row, &mut buf)
                    .expect("mixed boundary predecessor handover must fill cleanly");
                self.held.insert(req.key);
                self.log.push((req.key, is_packed, first_page));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: dst_len as u64,
                        pages: u64::from(page_count),
                        linked: req.parent.filter(|p| self.held.contains(p)),
                    },
                ));
                Ok(id)
            }
        }

        let p_pkt = vec![0xAAu8; 10];
        let p_row = vec![0xBBu8; 12];
        let c_pkt = vec![0xCCu8; 11];
        let c_row = vec![0xDDu8; 13];
        let mut packed_p_pages = Vec::new();
        packed_p_pages.extend_from_slice(&p_pkt);
        packed_p_pages.extend_from_slice(&p_pkt);
        packed_p_pages.extend_from_slice(&p_pkt);
        let packed_p_mem = Arc::new(PackedMemory {
            first_page: 0,
            page_count: 3,
            pages: vec![
                (make_pkt(Kind::Page, 0, &p_pkt, PAGE as u64), 0),
                (make_pkt(Kind::Page, 1, &p_pkt, PAGE as u64), 10),
                (make_pkt(Kind::Page, 2, &p_pkt, PAGE as u64), 20),
            ],
            row: Some(vec![(make_pkt(Kind::Row, 0, &p_row, ROW as u64), 30)]),
        });
        let mut packed_c_pages = Vec::new();
        packed_c_pages.extend_from_slice(&c_pkt);
        packed_c_pages.extend_from_slice(&c_pkt);
        let packed_c_mem = Arc::new(PackedMemory {
            first_page: 3,
            page_count: 2,
            pages: vec![
                (make_pkt(Kind::Page, 3, &c_pkt, PAGE as u64), 0),
                (make_pkt(Kind::Page, 4, &c_pkt, PAGE as u64), 11),
            ],
            row: Some(vec![(make_pkt(Kind::Row, 0, &c_row, ROW as u64), 22)]),
        });

        for (tier, parent_packed) in [
            (Tier::Dram, false),
            (Tier::Dram, true),
            (Tier::Nvme, false),
            (Tier::Nvme, true),
        ] {
            let mut store = UnprofitableMixedStore {
                layout: layout.clone(),
                parent_packed,
                tier,
                p_key,
                c_key,
                raw_p: vec![1u8; 3 * PAGE + ROW],
                raw_c: vec![2u8; 2 * PAGE + ROW],
                packed_p_pages: packed_p_pages.clone(),
                packed_p_row: p_row.clone(),
                packed_c_pages: packed_c_pages.clone(),
                packed_c_row: c_row.clone(),
                packed_p_mem: packed_p_mem.clone(),
                packed_c_mem: packed_c_mem.clone(),
                retiring: vec![Retiring {
                    tier,
                    key: c_key,
                    parent: Some(p_key),
                    ancestor_keys: vec![p_key],
                    bucket: [0; 16],
                    tail_pages: 2,
                    row: true,
                    capture_role: crate::CaptureRole::Endpoint,
                    child_paths: 0,
                    descendant_row: false,
                }],
                retired: Vec::new(),
            };
            let mut mgr = ColdManager {
                next_id: 0,
                held: HashSet::new(),
                completed: Vec::new(),
                log: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..4 {
                cascade.pump(&mut store, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut store, id, &outcome));
                }
            }
            assert_eq!(store.retired, vec![(c_key, Retirement::Moved)]);
            assert_eq!(
                mgr.log,
                vec![(p_key, parent_packed, 0), (c_key, !parent_packed, 3)],
                "cold manager must receive unprofitable boundary predecessor first ({tier:?}, parent_packed={parent_packed})"
            );
        }
    }

    #[test]
    fn mixed_format_chain_retains_unprofitable_root_above_rowless_boundary_predecessor() {
        use crate::memory::PackedMemory;
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };
        use crate::store::TierStore;
        use std::collections::HashSet;

        const PAGE: usize = 64;
        const ROW: usize = 32;
        let a_key = key(32, 21);
        let b_key = key(64, 22);
        let c_key = key(96, 23);

        // 1. Unit check on `ancestor_path`:
        //    - Unprofitable raw root A (row) -> raw rowless B (cannot stand alone) -> profitable
        //      packed leaf C keeps `[A, B]` so A establishes the root and B establishes the
        //      predecessor before the raw->packed boundary.
        //    - Homogeneous raw chain `[unprofitable A (row), unprofitable B (rowless), profitable C]`
        //      still skips both A and B.
        struct PathStore {
            records: HashMap<PrefixKey, Retiring>,
            packed: HashSet<PrefixKey>,
            eligible: HashSet<PrefixKey>,
        }
        impl crate::store::HostStore for PathStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for PathStore {
            fn retirement_predecessor(&self, k: PrefixKey, _: bool) -> Option<Retiring> {
                self.records.get(&k).cloned()
            }
            fn spill_eligible_pool(&self, k: PrefixKey) -> bool {
                self.eligible.contains(&k)
            }
            fn record_is_packed(&self, k: PrefixKey) -> bool {
                self.packed.contains(&k)
            }
        }
        let mk = |k: PrefixKey, parent: Option<PrefixKey>, row: bool| Retiring {
            tier: Tier::Dram,
            key: k,
            parent,
            ancestor_keys: parent.into_iter().collect(),
            bucket: [0; 16],
            tail_pages: 2,
            row,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 1,
            descendant_row: true,
        };
        let mut path_store = PathStore {
            records: HashMap::from([
                (a_key, mk(a_key, None, true)),
                (b_key, mk(b_key, Some(a_key), false)),
            ]),
            packed: HashSet::from([c_key]),
            eligible: HashSet::from([c_key]),
        };
        assert_eq!(
            ancestor_path(&path_store, c_key, Some(b_key), true),
            VecDeque::from([a_key, b_key]),
            "mixed raw->packed boundary after rowless B must retain root A and predecessor B"
        );
        path_store.packed.clear();
        assert!(
            ancestor_path(&path_store, c_key, Some(b_key), true).is_empty(),
            "homogeneous raw chain with unprofitable A and rowless B must still skip both"
        );

        // 2. End-to-end Cascade handover against a cold manager enforcing both root-row
        //    requirement (`Unlinked`) and `min_first_page` (representation boundary).
        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![64],
                row_bytes: 32,
                row_offset: 0,
            }],
        });
        let make_pkt = |kind: Kind, idx: u64, data: &[u8], orig: u64| PackedUnit {
            kind: kind as i32,
            logical_index: idx,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![1u8; 32],
            original_length: orig,
            stored_length: data.len() as u64,
            stored_crc: crate::shared::packed::crc32(data),
            original_crc: 1,
            raw_xxh3: 0,
            replicas: Vec::new(),
        };

        struct ChainStore {
            layout: Arc<crate::Layout>,
            tier: Tier,
            a_key: PrefixKey,
            b_key: PrefixKey,
            c_key: PrefixKey,
            raw_a: Vec<u8>,
            raw_b: Vec<u8>,
            packed_c_pages: Vec<u8>,
            packed_c_row: Vec<u8>,
            packed_c_mem: Arc<PackedMemory>,
            retiring: Vec<Retiring>,
            retired: Vec<(PrefixKey, Retirement)>,
        }
        impl crate::store::HostStore for ChainStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for ChainStore {
            fn spill_eligible_pool(&self, target: PrefixKey) -> bool {
                target == self.c_key
            }
            fn record_is_packed(&self, target: PrefixKey) -> bool {
                target == self.c_key
            }
            fn pin_export(
                &mut self,
                _: Tier,
                target: PrefixKey,
                _: u64,
                want_row: bool,
            ) -> std::result::Result<Box<dyn HostPin>, crate::ExportRefusal> {
                let raw_a_span = |with_row: bool| MemorySpan {
                    pages: vec![
                        self.raw_a.as_ptr() as usize,
                        self.raw_a.as_ptr() as usize + PAGE,
                    ],
                    row: with_row.then(|| vec![self.raw_a.as_ptr() as usize + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![1, 2],
                        row: with_row.then_some(3),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let raw_b_span = || MemorySpan {
                    pages: vec![
                        self.raw_b.as_ptr() as usize,
                        self.raw_b.as_ptr() as usize + PAGE,
                    ],
                    row: None,
                    sums: Arc::new(RecordSums {
                        pages: vec![4, 5],
                        row: None,
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let packed_c_span = |with_row: bool| MemorySpan {
                    pages: vec![self.packed_c_pages.as_ptr() as usize],
                    row: with_row.then(|| vec![self.packed_c_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums::default()),
                    packed: Some(self.packed_c_mem.clone()),
                    slab_bytes: PAGE,
                };
                if target == self.a_key {
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(self.a_key, 2)]),
                        spans: vec![raw_a_span(want_row)],
                        layout: self.layout.clone(),
                        keys: vec![self.a_key],
                        releases: Releases::default(),
                    }))
                } else if target == self.b_key {
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(self.a_key, 2), (self.b_key, 2)]),
                        spans: vec![raw_a_span(false), raw_b_span()],
                        layout: self.layout.clone(),
                        keys: vec![self.a_key, self.b_key],
                        releases: Releases::default(),
                    }))
                } else {
                    Ok(Box::new(MemoryPin {
                        chain: host_chain(
                            16,
                            0,
                            want_row,
                            &[(self.a_key, 2), (self.b_key, 2), (self.c_key, 2)],
                        ),
                        spans: vec![raw_a_span(false), raw_b_span(), packed_c_span(want_row)],
                        layout: self.layout.clone(),
                        keys: vec![self.a_key, self.b_key, self.c_key],
                        releases: Releases::default(),
                    }))
                }
            }
            fn retirement_predecessor(&self, target: PrefixKey, _: bool) -> Option<Retiring> {
                if target == self.a_key {
                    Some(Retiring {
                        tier: self.tier,
                        key: self.a_key,
                        parent: None,
                        ancestor_keys: Vec::new(),
                        bucket: [0; 16],
                        tail_pages: 2,
                        row: true,
                        capture_role: crate::CaptureRole::Endpoint,
                        child_paths: 1,
                        descendant_row: true,
                    })
                } else if target == self.b_key {
                    Some(Retiring {
                        tier: self.tier,
                        key: self.b_key,
                        parent: Some(self.a_key),
                        ancestor_keys: vec![self.a_key],
                        bucket: [0; 16],
                        tail_pages: 2,
                        row: false,
                        capture_role: crate::CaptureRole::Endpoint,
                        child_paths: 1,
                        descendant_row: true,
                    })
                } else if target == self.c_key {
                    Some(Retiring {
                        tier: self.tier,
                        key: self.c_key,
                        parent: Some(self.b_key),
                        ancestor_keys: vec![self.b_key, self.a_key],
                        bucket: [0; 16],
                        tail_pages: 2,
                        row: true,
                        capture_role: crate::CaptureRole::Endpoint,
                        child_paths: 0,
                        descendant_row: false,
                    })
                } else {
                    None
                }
            }
            fn take_retiring(&mut self) -> Vec<Retiring> {
                std::mem::take(&mut self.retiring)
            }
            fn retired(&mut self, k: PrefixKey, _: Tier, how: Retirement, _: &[Retiring]) {
                self.retired.push((k, how));
            }
        }

        struct StrictColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            completed: Vec<(u64, PutOutcome)>,
            log: Vec<(PrefixKey, bool, u64, bool)>,
        }
        impl PoolPort for StrictColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let PutSource::Host(mut bytes) = req.source;
                let linked = req.parent.filter(|p| self.held.contains(p));
                if linked.is_none() && !req.row {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                let first_page = if linked.is_some() {
                    req.chain_pages - req.tail_pages
                } else {
                    0
                };
                if first_page < bytes.min_first_page() {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Invalid)));
                    return Ok(id);
                }
                let page_count = (req.chain_pages - first_page) as u32;
                let is_packed = req.packed.is_some();
                let dst_len = if is_packed {
                    req.packed
                        .as_ref()
                        .unwrap()
                        .units
                        .iter()
                        .filter(|u| u.kind == Kind::Row as i32 || u.logical_index >= first_page)
                        .map(|u| u.stored_length as usize)
                        .sum()
                } else {
                    page_count as usize * PAGE + usize::from(req.row) * ROW
                };
                let mut buf = vec![0u8; dst_len];
                bytes
                    .fill(first_page, page_count, req.row, &mut buf)
                    .expect("handover put must fill cleanly");
                self.held.insert(req.key);
                self.log.push((req.key, is_packed, first_page, req.row));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: dst_len as u64,
                        pages: u64::from(page_count),
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        let c_pkt = vec![0xCCu8; 11];
        let c_row = vec![0xDDu8; 13];
        let mut packed_c_pages = Vec::new();
        packed_c_pages.extend_from_slice(&c_pkt);
        packed_c_pages.extend_from_slice(&c_pkt);
        let packed_c_mem = Arc::new(PackedMemory {
            first_page: 4,
            page_count: 2,
            pages: vec![
                (make_pkt(Kind::Page, 4, &c_pkt, PAGE as u64), 0),
                (make_pkt(Kind::Page, 5, &c_pkt, PAGE as u64), 11),
            ],
            row: Some(vec![(make_pkt(Kind::Row, 0, &c_row, ROW as u64), 0)]),
        });

        for tier in [Tier::Dram, Tier::Nvme] {
            let mut store = ChainStore {
                layout: layout.clone(),
                tier,
                a_key,
                b_key,
                c_key,
                raw_a: vec![1u8; 2 * PAGE + ROW],
                raw_b: vec![2u8; 2 * PAGE],
                packed_c_pages: packed_c_pages.clone(),
                packed_c_row: c_row.clone(),
                packed_c_mem: packed_c_mem.clone(),
                retiring: vec![Retiring {
                    tier,
                    key: c_key,
                    parent: Some(b_key),
                    ancestor_keys: vec![b_key, a_key],
                    bucket: [0; 16],
                    tail_pages: 2,
                    row: true,
                    capture_role: crate::CaptureRole::Endpoint,
                    child_paths: 0,
                    descendant_row: false,
                }],
                retired: Vec::new(),
            };
            let mut mgr = StrictColdManager {
                next_id: 0,
                held: HashSet::new(),
                completed: Vec::new(),
                log: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..6 {
                cascade.pump(&mut store, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut store, id, &outcome));
                }
            }
            assert_eq!(store.retired, vec![(c_key, Retirement::Moved)]);
            assert_eq!(
                mgr.log,
                vec![
                    (a_key, false, 0, true),
                    (b_key, false, 2, false),
                    (c_key, true, 4, true),
                ],
                "cold manager must receive A (root), B (rowless boundary predecessor), and C (packed) in order ({tier:?})"
            );
        }
    }

    #[test]
    fn homogeneous_chain_retains_unprofitable_root_for_profitable_rowless_leaf() {
        use crate::store::TierStore;
        use std::collections::HashSet;

        const PAGE: usize = 64;
        const ROW: usize = 32;
        let a_key = key(32, 31);
        let b_key = key(64, 32);
        let c_key = key(96, 33);

        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![PAGE as u64],
                row_offset: 0,
                row_bytes: ROW as u64,
            }],
        });

        struct RowlessLeafStore {
            layout: Arc<crate::Layout>,
            tier: Tier,
            a_key: PrefixKey,
            b_key: PrefixKey,
            records: HashMap<PrefixKey, Retiring>,
            eligible: HashSet<PrefixKey>,
            raw_a: Vec<u8>,
            raw_b: Vec<u8>,
            retiring: Vec<Retiring>,
            retired: Vec<(PrefixKey, Tier, Retirement)>,
        }
        impl crate::store::HostStore for RowlessLeafStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for RowlessLeafStore {
            fn retirement_predecessor(&self, k: PrefixKey, candidates: bool) -> Option<Retiring> {
                let mut rec = self.records.get(&k).cloned()?;
                if !candidates {
                    rec.ancestor_keys.clear();
                }
                Some(rec)
            }
            fn spill_eligible_pool(&self, k: PrefixKey) -> bool {
                self.eligible.contains(&k)
            }
            fn take_retiring(&mut self) -> Vec<Retiring> {
                std::mem::take(&mut self.retiring)
            }
            fn retired(&mut self, k: PrefixKey, tier: Tier, how: Retirement, _: &[Retiring]) {
                assert_eq!(tier, self.tier);
                self.retired.push((k, tier, how));
            }
            fn pin_export(
                &mut self,
                tier: Tier,
                target: PrefixKey,
                _: u64,
                want_row: bool,
            ) -> std::result::Result<Box<dyn HostPin>, crate::ExportRefusal> {
                assert_eq!(tier, self.tier);
                let a_key = self.a_key;
                let b_key = self.b_key;
                let releases = Releases::default();
                let a = self.raw_a.as_ptr() as usize;
                let b = self.raw_b.as_ptr() as usize;
                let span_a = MemorySpan {
                    pages: vec![a, a + PAGE],
                    row: if target == a_key && want_row {
                        Some(vec![a + 2 * PAGE])
                    } else {
                        None
                    },
                    sums: Arc::new(RecordSums {
                        pages: vec![1, 2],
                        row: Some(0xA0),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                if target == a_key {
                    return Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(a_key, 2)]),
                        spans: vec![span_a],
                        layout: self.layout.clone(),
                        keys: vec![a_key],
                        releases,
                    }));
                }
                assert_eq!(target, b_key);
                assert!(!want_row);
                let span_b = MemorySpan {
                    pages: vec![b, b + PAGE],
                    row: None,
                    sums: Arc::new(RecordSums {
                        pages: vec![3, 4],
                        row: None,
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                Ok(Box::new(MemoryPin {
                    chain: host_chain(16, 0, false, &[(a_key, 2), (b_key, 2)]),
                    spans: vec![span_a, span_b],
                    layout: self.layout.clone(),
                    keys: vec![a_key, b_key],
                    releases,
                }))
            }
        }

        // Cold manager enforcing that unlinked rowless puts are refused with `Unlinked`.
        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            log: Vec<(PrefixKey, bool, Option<PrefixKey>)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req
                    .ancestor_keys
                    .iter()
                    .copied()
                    .find(|k| self.held.contains(k));
                if linked.is_none() && !req.row {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                let first_page = linked.map_or(0, |p| (p.consumed_tokens / 16) as u32);
                let tail_pages = req.chain_pages as u32 - first_page;
                let PutSource::Host(mut bytes) = req.source;
                let len = tail_pages as usize * PAGE + usize::from(req.row) * ROW;
                let mut dst = vec![0u8; len];
                bytes.fill(u64::from(first_page), tail_pages, req.row, &mut dst)?;
                self.held.insert(req.key);
                self.log.push((req.key, req.row, linked));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: len as u64,
                        pages: tail_pages as u64,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        for tier in [Tier::Dram, Tier::Nvme] {
            let rec_a = Retiring {
                tier,
                key: a_key,
                parent: None,
                ancestor_keys: Vec::new(),
                bucket: [0; 16],
                tail_pages: 2,
                row: true,
                capture_role: crate::CaptureRole::Endpoint,
                child_paths: 1,
                descendant_row: false,
            };
            let rec_b = Retiring {
                tier,
                key: b_key,
                parent: Some(a_key),
                ancestor_keys: vec![a_key],
                bucket: [0; 16],
                tail_pages: 2,
                row: false,
                capture_role: crate::CaptureRole::Endpoint,
                child_paths: 0,
                descendant_row: false,
            };

            let mut store = RowlessLeafStore {
                layout: layout.clone(),
                tier,
                a_key,
                b_key,
                records: HashMap::from([(a_key, rec_a), (b_key, rec_b.clone())]),
                eligible: HashSet::from([b_key]),
                raw_a: vec![1u8; 2 * PAGE + ROW],
                raw_b: vec![2u8; 2 * PAGE],
                retiring: vec![rec_b.clone()],
                retired: Vec::new(),
            };

            // Homogeneous chain [unprofitable row-bearing root A] -> profitable rowless leaf B:
            // must retain A so the cold manager does not reject unlinked rowless B.
            assert_eq!(
                ancestor_path(&store, b_key, Some(a_key), false),
                VecDeque::from([a_key])
            );
            // When a row-bearing intermediate B2 exists above a rowless leaf C, only B2 is needed.
            let mut b_with_row = rec_b.clone();
            b_with_row.row = true;
            store.records.insert(b_key, b_with_row);
            assert_eq!(
                ancestor_path(&store, c_key, Some(b_key), false),
                VecDeque::from([b_key])
            );
            store.records.insert(b_key, rec_b);

            let mut mgr = ColdManager {
                next_id: 0,
                held: HashSet::new(),
                log: Vec::new(),
                completed: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..4 {
                cascade.pump(&mut store, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut store, id, &outcome));
                }
            }
            assert_eq!(
                store.retired,
                vec![(b_key, tier, Retirement::Moved)],
                "homogeneous rowless leaf must retire as Moved on {tier:?}"
            );
            assert_eq!(cascade.dropped, [0, 0]);
            assert_eq!(
                cascade.root_records[crate::RootReason::First as usize],
                1,
                "root predecessor A must be attributed to First on {tier:?}"
            );
            assert_eq!(
                mgr.log,
                vec![(a_key, true, None), (b_key, false, Some(a_key))],
                "cold manager must receive A then linked B on {tier:?}"
            );
        }
    }

    #[test]
    fn mixed_format_plan_with_zero_page_interior_link_uses_pinned_record_keys() {
        use crate::memory::PackedMemory;
        use crate::pool::pins::host_chain_kept;
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };
        use crate::store::TierStore;
        use std::collections::HashSet;

        const PAGE: usize = 64;
        const ROW: usize = 32;
        // Chain: [raw root A (row=true, 2p)] -> [packed child B (row=true, 2p)]
        //     -> [zero-page interior link Z (row=false, 0p)] -> [packed leaf C (row=true, 2p)].
        let a_key = key(32, 41);
        let b_key = key(64, 42);
        let z_key = key(65, 43); // 65 / 16 == 4 == 64 / 16 -> 0 tail pages, omitted from pin spans
        let c_key = key(96, 44);

        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![PAGE as u64],
                row_offset: 0,
                row_bytes: ROW as u64,
            }],
        });

        let make_pkt = |kind: Kind, idx: u64, data: &[u8], orig: u64| PackedUnit {
            kind: kind as i32,
            logical_index: idx,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![1u8; 32],
            original_length: orig,
            stored_length: data.len() as u64,
            stored_crc: crate::shared::packed::crc32(data),
            original_crc: 1,
            raw_xxh3: 0,
            replicas: Vec::new(),
        };
        let b_pkt = vec![0xB1u8; 10];
        let b_row = vec![0xB2u8; 8];
        let mut packed_b_pages = Vec::new();
        packed_b_pages.extend_from_slice(&b_pkt);
        packed_b_pages.extend_from_slice(&b_pkt);
        let packed_b_mem = Arc::new(PackedMemory {
            first_page: 2,
            page_count: 2,
            pages: vec![
                (make_pkt(Kind::Page, 2, &b_pkt, PAGE as u64), 0),
                (make_pkt(Kind::Page, 3, &b_pkt, PAGE as u64), 10),
            ],
            row: Some(vec![(make_pkt(Kind::Row, 0, &b_row, ROW as u64), 0)]),
        });

        let c_pkt = vec![0xC1u8; 11];
        let c_row = vec![0xC2u8; 9];
        let mut packed_c_pages = Vec::new();
        packed_c_pages.extend_from_slice(&c_pkt);
        packed_c_pages.extend_from_slice(&c_pkt);
        let packed_c_mem = Arc::new(PackedMemory {
            first_page: 4,
            page_count: 2,
            pages: vec![
                (make_pkt(Kind::Page, 4, &c_pkt, PAGE as u64), 0),
                (make_pkt(Kind::Page, 5, &c_pkt, PAGE as u64), 11),
            ],
            row: Some(vec![(make_pkt(Kind::Row, 0, &c_row, ROW as u64), 0)]),
        });

        struct ZeroPageMixedStore {
            layout: Arc<crate::Layout>,
            tier: Tier,
            a_key: PrefixKey,
            b_key: PrefixKey,
            z_key: PrefixKey,
            c_key: PrefixKey,
            raw_a: Vec<u8>,
            packed_b_pages: Vec<u8>,
            packed_b_row: Vec<u8>,
            packed_b_mem: Arc<PackedMemory>,
            packed_c_pages: Vec<u8>,
            packed_c_row: Vec<u8>,
            packed_c_mem: Arc<PackedMemory>,
            retiring: Vec<Retiring>,
            retired: Vec<(PrefixKey, Retirement)>,
        }
        impl crate::store::HostStore for ZeroPageMixedStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for ZeroPageMixedStore {
            fn spill_eligible_pool(&self, target: PrefixKey) -> bool {
                target == self.c_key
            }
            fn record_is_packed(&self, _target: PrefixKey) -> bool {
                // Force `Cascade::begin`'s mixed-format repair path using `pin.chain().records`.
                false
            }
            fn retirement_predecessor(&self, target: PrefixKey, candidates: bool) -> Option<Retiring> {
                let (parent, tail_pages, row, ancestors) = if target == self.a_key {
                    (None, 2, true, Vec::new())
                } else if target == self.b_key {
                    (Some(self.a_key), 2, true, vec![self.a_key])
                } else if target == self.z_key {
                    (Some(self.b_key), 0, false, vec![self.b_key, self.a_key])
                } else if target == self.c_key {
                    (
                        Some(self.z_key),
                        2,
                        true,
                        vec![self.z_key, self.b_key, self.a_key],
                    )
                } else {
                    return None;
                };
                Some(Retiring {
                    tier: self.tier,
                    key: target,
                    parent,
                    ancestor_keys: if candidates { ancestors } else { Vec::new() },
                    bucket: [0; 16],
                    tail_pages,
                    row,
                    capture_role: crate::CaptureRole::Endpoint,
                    child_paths: u32::from(target != self.c_key),
                    descendant_row: target != self.c_key,
                })
            }
            fn take_retiring(&mut self) -> Vec<Retiring> {
                std::mem::take(&mut self.retiring)
            }
            fn retired(&mut self, k: PrefixKey, _: Tier, how: Retirement, _: &[Retiring]) {
                self.retired.push((k, how));
            }
            fn pin_export(
                &mut self,
                _: Tier,
                target: PrefixKey,
                _: u64,
                want_row: bool,
            ) -> std::result::Result<Box<dyn HostPin>, crate::ExportRefusal> {
                let releases = Releases::default();
                let a = self.raw_a.as_ptr() as usize;
                let span_a = || MemorySpan {
                    pages: vec![a, a + PAGE],
                    row: Some(vec![a + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![1, 2],
                        row: Some(0xA0),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let span_b = || MemorySpan {
                    pages: vec![self.packed_b_pages.as_ptr() as usize],
                    row: Some(vec![self.packed_b_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums {
                        pages: Vec::new(),
                        row: None,
                    }),
                    packed: Some(self.packed_b_mem.clone()),
                    slab_bytes: PAGE,
                };
                let span_z = || MemorySpan {
                    pages: Vec::new(),
                    row: None,
                    sums: Arc::new(RecordSums {
                        pages: Vec::new(),
                        row: None,
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let span_c = || MemorySpan {
                    pages: vec![self.packed_c_pages.as_ptr() as usize],
                    row: Some(vec![self.packed_c_row.as_ptr() as usize]),
                    sums: Arc::new(RecordSums {
                        pages: Vec::new(),
                        row: None,
                    }),
                    packed: Some(self.packed_c_mem.clone()),
                    slab_bytes: PAGE,
                };
                let (nodes, all_spans): (Vec<(PrefixKey, usize)>, Vec<MemorySpan>) =
                    if target == self.a_key {
                        (vec![(self.a_key, 2)], vec![span_a()])
                    } else if target == self.b_key {
                        (vec![(self.a_key, 2), (self.b_key, 2)], vec![span_a(), span_b()])
                    } else if target == self.z_key {
                        (
                            vec![(self.a_key, 2), (self.b_key, 2), (self.z_key, 0)],
                            vec![span_a(), span_b(), span_z()],
                        )
                    } else {
                        assert_eq!(target, self.c_key);
                        (
                            vec![
                                (self.a_key, 2),
                                (self.b_key, 2),
                                (self.z_key, 0),
                                (self.c_key, 2),
                            ],
                            vec![span_a(), span_b(), span_z(), span_c()],
                        )
                    };
                let (chain, kept) = host_chain_kept(16, 0, want_row, &nodes);
                let mut all_spans: Vec<Option<MemorySpan>> =
                    all_spans.into_iter().map(Some).collect();
                let spans: Vec<MemorySpan> = kept
                    .iter()
                    .map(|&i| all_spans[i].take().unwrap())
                    .collect();
                let keys: Vec<PrefixKey> = nodes.iter().map(|(k, _)| *k).collect();
                Ok(Box::new(MemoryPin {
                    chain,
                    spans,
                    layout: self.layout.clone(),
                    keys,
                    releases,
                }))
            }
        }

        // Strict cold manager enforcing mixed-format `min_first_page` and zero-page `Present`.
        struct StrictColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            completed: Vec<(u64, PutOutcome)>,
            log: Vec<(PrefixKey, bool, u32)>,
        }
        impl PoolPort for StrictColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req
                    .ancestor_keys
                    .iter()
                    .copied()
                    .find(|k| self.held.contains(k));
                if linked.is_none() && !req.row {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                let first_page = linked.map_or(0, |p| (p.consumed_tokens / 16) as u32);
                let tail_pages = req.chain_pages as u32 - first_page;
                if tail_pages == 0 && !req.row {
                    self.completed.push((id, PutOutcome::Present));
                    return Ok(id);
                }
                let PutSource::Host(mut bytes) = req.source;
                if u64::from(first_page) < bytes.min_first_page() {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Invalid)));
                    return Ok(id);
                }
                let is_packed = req.packed.is_some();
                let len = if let Some(offer) = &req.packed {
                    offer
                        .units
                        .iter()
                        .filter(|u| {
                            u.kind == Kind::Row as i32 || u.logical_index >= u64::from(first_page)
                        })
                        .map(|u| u.stored_length as usize)
                        .sum()
                } else {
                    tail_pages as usize * PAGE + usize::from(req.row) * ROW
                };
                let mut dst = vec![0u8; len];
                bytes.fill(u64::from(first_page), tail_pages, req.row, &mut dst)?;
                self.held.insert(req.key);
                self.log.push((req.key, is_packed, first_page));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: len as u64,
                        pages: tail_pages as u64,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        for tier in [Tier::Dram, Tier::Nvme] {
            let mut store = ZeroPageMixedStore {
                layout: layout.clone(),
                tier,
                a_key,
                b_key,
                z_key,
                c_key,
                raw_a: vec![1u8; 2 * PAGE + ROW],
                packed_b_pages: packed_b_pages.clone(),
                packed_b_row: b_row.clone(),
                packed_b_mem: packed_b_mem.clone(),
                packed_c_pages: packed_c_pages.clone(),
                packed_c_row: c_row.clone(),
                packed_c_mem: packed_c_mem.clone(),
                retiring: vec![Retiring {
                    tier,
                    key: c_key,
                    parent: Some(z_key),
                    ancestor_keys: vec![z_key, b_key, a_key],
                    bucket: [0; 16],
                    tail_pages: 2,
                    row: true,
                    capture_role: crate::CaptureRole::Endpoint,
                    child_paths: 0,
                    descendant_row: false,
                }],
                retired: Vec::new(),
            };
            let mut mgr = StrictColdManager {
                next_id: 0,
                held: HashSet::new(),
                completed: Vec::new(),
                log: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..8 {
                cascade.pump(&mut store, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut store, id, &outcome));
                }
            }
            assert_eq!(
                store.retired,
                vec![(c_key, Retirement::Moved)],
                "mixed chain with zero-page interior link must retire cleanly on {tier:?}"
            );
            assert_eq!(cascade.dropped, [0, 0]);
            assert_eq!(
                mgr.log,
                vec![(a_key, false, 0), (b_key, true, 2), (c_key, true, 4)],
                "cold manager must receive raw root A, packed B, and packed C on {tier:?}"
            );
        }
    }

    #[test]
    fn homogeneous_cascade_skips_unprofitable_interior_checkpoint() {
        use crate::store::TierStore;

        const PAGE: usize = 64;
        const ROW: usize = 32;
        let a_key = key(32, 31);
        let b_key = key(64, 32);
        let c_key = key(96, 33);
        let layout = Arc::new(crate::Layout {
            page_tokens: 16,
            page_record_bytes: PAGE as u64,
            row_record_bytes: ROW as u64,
            ranks: vec![crate::geometry::RankLayout {
                page_offset: 0,
                plane_offsets: vec![0],
                plane_bytes: vec![PAGE as u64],
                row_offset: 0,
                row_bytes: ROW as u64,
            }],
        });

        struct InteriorSkipStore {
            layout: Arc<crate::Layout>,
            a_key: PrefixKey,
            b_key: PrefixKey,
            c_key: PrefixKey,
            records: HashMap<PrefixKey, Retiring>,
            eligible: HashSet<PrefixKey>,
            raw_a: Vec<u8>,
            raw_b: Vec<u8>,
            raw_c: Vec<u8>,
            retiring: Vec<Retiring>,
            retired: Vec<(PrefixKey, Retirement)>,
        }
        impl crate::store::HostStore for InteriorSkipStore {
            fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<crate::HostHit> {
                None
            }
            fn store(&mut self, _: &crate::PublishedCheckpoint) -> crate::Result<crate::StoreOutcome> {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::HostHit, _: crate::InboundTicket) -> crate::Result<()> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
                Ok(())
            }
            fn stats(&self) -> crate::StoreStats {
                crate::StoreStats::default()
            }
            fn close(&mut self) -> crate::Result<()> {
                Ok(())
            }
        }
        impl TierStore for InteriorSkipStore {
            fn retirement_predecessor(&self, k: PrefixKey, candidates: bool) -> Option<Retiring> {
                let mut rec = self.records.get(&k).cloned()?;
                if !candidates {
                    rec.ancestor_keys.clear();
                }
                Some(rec)
            }
            fn spill_eligible_pool(&self, k: PrefixKey) -> bool {
                self.eligible.contains(&k)
            }
            fn take_retiring(&mut self) -> Vec<Retiring> {
                std::mem::take(&mut self.retiring)
            }
            fn retired(&mut self, k: PrefixKey, _: Tier, how: Retirement, _: &[Retiring]) {
                self.retired.push((k, how));
            }
            fn pin_export(
                &mut self,
                _: Tier,
                target: PrefixKey,
                _: u64,
                want_row: bool,
            ) -> std::result::Result<Box<dyn HostPin>, crate::ExportRefusal> {
                let releases = Releases::default();
                let a = self.raw_a.as_ptr() as usize;
                let b = self.raw_b.as_ptr() as usize;
                let c = self.raw_c.as_ptr() as usize;
                let span_a = MemorySpan {
                    pages: vec![a, a + PAGE],
                    row: (target == self.a_key && want_row).then(|| vec![a + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![1, 2],
                        row: Some(0xA0),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                if target == self.a_key {
                    return Ok(Box::new(MemoryPin {
                        chain: host_chain(16, 0, want_row, &[(self.a_key, 2)]),
                        spans: vec![span_a],
                        layout: self.layout.clone(),
                        keys: vec![self.a_key],
                        releases,
                    }));
                }
                assert_eq!(target, self.c_key);
                let span_b = MemorySpan {
                    pages: vec![b, b + PAGE],
                    row: None,
                    sums: Arc::new(RecordSums {
                        pages: vec![3, 4],
                        row: None,
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                let span_c = MemorySpan {
                    pages: vec![c, c + PAGE],
                    row: want_row.then(|| vec![c + 2 * PAGE]),
                    sums: Arc::new(RecordSums {
                        pages: vec![5, 6],
                        row: Some(0xC0),
                    }),
                    packed: None,
                    slab_bytes: PAGE,
                };
                Ok(Box::new(MemoryPin {
                    chain: host_chain(
                        16,
                        0,
                        want_row,
                        &[(self.a_key, 2), (self.b_key, 2), (self.c_key, 2)],
                    ),
                    spans: vec![span_a, span_b, span_c],
                    layout: self.layout.clone(),
                    keys: vec![self.a_key, self.b_key, self.c_key],
                    releases,
                }))
            }
        }

        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            log: Vec<(PrefixKey, bool, Option<PrefixKey>, u32)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req
                    .ancestor_keys
                    .iter()
                    .copied()
                    .find(|k| self.held.contains(k));
                let first_page = linked.map_or(0, |p| (p.consumed_tokens / 16) as u32);
                let tail_pages = req.chain_pages as u32 - first_page;
                let PutSource::Host(mut bytes) = req.source;
                let len = tail_pages as usize * PAGE + usize::from(req.row) * ROW;
                let mut dst = vec![0u8; len];
                bytes.fill(u64::from(first_page), tail_pages, req.row, &mut dst)?;
                self.held.insert(req.key);
                self.log.push((req.key, req.row, linked, tail_pages));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: len as u64,
                        pages: tail_pages as u64,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        let rec_a = Retiring {
            tier: Tier::Dram,
            key: a_key,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [0; 16],
            tail_pages: 2,
            row: true,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 1,
            descendant_row: true,
        };
        let rec_b = Retiring {
            tier: Tier::Dram,
            key: b_key,
            parent: Some(a_key),
            ancestor_keys: vec![a_key],
            bucket: [0; 16],
            tail_pages: 2,
            row: true,
            capture_role: crate::CaptureRole::Message,
            child_paths: 1,
            descendant_row: true,
        };
        let rec_c = Retiring {
            tier: Tier::Dram,
            key: c_key,
            parent: Some(b_key),
            ancestor_keys: vec![b_key, a_key],
            bucket: [0; 16],
            tail_pages: 2,
            row: true,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
        };

        let mut store = InteriorSkipStore {
            layout: layout.clone(),
            a_key,
            b_key,
            c_key,
            records: HashMap::from([
                (a_key, rec_a),
                (b_key, rec_b),
                (c_key, rec_c.clone()),
            ]),
            // Profitable root A and profitable leaf C; interior B is unprofitable.
            eligible: HashSet::from([a_key, c_key]),
            raw_a: vec![1u8; 2 * PAGE + ROW],
            raw_b: vec![2u8; 2 * PAGE + ROW],
            raw_c: vec![3u8; 2 * PAGE + ROW],
            retiring: vec![rec_c],
            retired: Vec::new(),
        };

        assert_eq!(
            ancestor_path(&store, c_key, Some(b_key), true),
            VecDeque::from([a_key]),
            "homogeneous cascade must skip unprofitable interior checkpoint B"
        );

        let mut mgr = ColdManager {
            next_id: 0,
            held: HashSet::new(),
            log: Vec::new(),
            completed: Vec::new(),
        };
        let mut cascade = Cascade::new(&layout);
        for _ in 0..4 {
            cascade.pump(&mut store, &mut mgr);
            for (id, outcome) in mgr.completed.drain(..) {
                assert!(cascade.ended(&mut store, id, &outcome));
            }
        }
        assert_eq!(store.retired, vec![(c_key, Retirement::Moved)]);
        assert_eq!(
            mgr.log,
            vec![(a_key, true, None, 2), (c_key, true, Some(a_key), 4)],
            "cold manager must receive only A then C linked to A carrying B+C's 4 tail pages"
        );
    }

    #[test]
    fn shutdown_drain_does_not_count_required_interior_predecessor_as_skipped() {
        use crate::store::{HostStore, TierStore};
        use crate::testing::{SimulatedGpu, TestHistory, geometry};

        const PT: u64 = 64;
        const PAGE: usize = 8192;
        const ROW: usize = 4096;
        let geo = vec![geometry(PT, &[("k", 4096), ("v", 4096)], ROW as u64)];
        let layout = Layout::new(&geo).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = crate::slab::SlabPool::new(PAGE as u64, intake + 16, intake).unwrap();
        let (transfers, gpu) = SimulatedGpu::shared_mapped(&geo).unwrap();
        let mut memory = crate::memory::MemoryStore::new([11; 32], pool, transfers).unwrap();
        let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
        memory.announce_records(announcer).unwrap();
        memory.set_spill(true);
        memory.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        // Tree: unprofitable row-bearing root A -> profitable rowless child B,
        // plus an unrelated unprofitable leaf L.
        let mut h = TestHistory::new([11; 32]);
        let tokens: Vec<u32> = (0..(3 * PT) as u32).map(|i| i * 37 + 13).collect();
        h.append(&tokens, &[]).unwrap();
        let mut h_leaf = TestHistory::new([11; 32]);
        let leaf_tokens: Vec<u32> = (0..PT as u32).map(|i| i * 53 + 91).collect();
        h_leaf.append(&leaf_tokens, &[]).unwrap();

        for p in 0..3u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(p, vec![(p + 1) as u8; PAGE]);
        }
        gpu.rows.lock().unwrap().insert(1, vec![0xAA; ROW]);
        gpu.rows.lock().unwrap().insert(2, vec![0xBB; ROW]);
        gpu.rows.lock().unwrap().insert(3, vec![0xCC; ROW]);

        use crate::vocab::History;
        let a_key = h.key_at(PT).unwrap();
        let b_key = h.key_at(2 * PT).unwrap();
        let l_key = h_leaf.key_at(PT).unwrap();
        let root_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(1),
            key: a_key,
            ancestors: Vec::new(),
            bucket: h.bucket_at(PT).unwrap(),
            chain_pages: vec![crate::PageId(0)],
            tail_pages: 1,
            slot: crate::StateSlotId(1),
            prefill_saved_ns: 1_000_000, // 1 ms -> unprofitable at 1 MB/s (~12 ms transfer)
            reused: false,
        };
        let child_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(2),
            key: b_key,
            ancestors: vec![a_key],
            bucket: h.bucket_at(2 * PT).unwrap(),
            chain_pages: vec![crate::PageId(0), crate::PageId(1)],
            tail_pages: 1,
            slot: crate::StateSlotId(2),
            prefill_saved_ns: 1_000_000_000, // 1 s -> profitable
            reused: false,
        };
        let leaf_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(3),
            key: l_key,
            ancestors: Vec::new(),
            bucket: h_leaf.bucket_at(PT).unwrap(),
            chain_pages: vec![crate::PageId(2)],
            tail_pages: 1,
            slot: crate::StateSlotId(3),
            prefill_saved_ns: 1_000_000, // 1 ms -> unprofitable leaf
            reused: false,
        };

        let deadline = Instant::now() + Duration::from_secs(5);
        for cp in [&root_cp, &child_cp, &leaf_cp] {
            assert_eq!(memory.store(cp).unwrap(), crate::StoreOutcome::Queued);
            while memory.announced_sums(&cp.key).is_none() {
                assert!(Instant::now() < deadline);
                memory.poll(&mut Vec::new()).unwrap();
                std::thread::yield_now();
            }
        }
        // Drop B's row so B is rowless and requires row-bearing root A as its cascade predecessor.
        assert!(memory.drop_row(&b_key));
        assert!(!memory.spill_eligible_pool(a_key));
        assert!(memory.spill_eligible_pool(b_key));
        assert!(!memory.spill_eligible_pool(l_key));

        // Begin shutdown drain: unprofitable leaf L is pruned and counted once; unprofitable
        // interior root A is NOT counted while profitable rowless child B is still pending.
        assert_eq!(memory.begin_pool_drain().map(|(c, _)| c), Some(1));
        assert!(!memory.index().contains(&l_key));
        assert!(memory.index().contains(&a_key));
        assert_eq!(memory.stats().spill_skipped_unprofitable, [0, 1]);
        assert_eq!(
            memory.stats().spill_skipped_unprofitable_bytes,
            [0, (PAGE + ROW) as u64]
        );
        memory.poll(&mut Vec::new()).unwrap();

        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            log: Vec<(PrefixKey, bool, Option<PrefixKey>)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req.ancestor_keys.iter().copied().find(|k| self.held.contains(k));
                if !req.row && linked.is_none() {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                self.held.insert(req.key);
                self.log.push((req.key, req.row, linked));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: req.chain_pages * PAGE as u64 + u64::from(req.row) * ROW as u64,
                        pages: req.chain_pages,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        let mut mgr = ColdManager {
            next_id: 0,
            held: HashSet::new(),
            log: Vec::new(),
            completed: Vec::new(),
        };
        let mut cascade = Cascade::new(&layout);
        for _ in 0..4 {
            cascade.pump(&mut memory, &mut mgr);
            for (id, outcome) in mgr.completed.drain(..) {
                assert!(cascade.ended(&mut memory, id, &outcome));
            }
        }
        assert_eq!(memory.pending_pool_drain(), 0);
        assert_eq!(
            mgr.log,
            vec![(a_key, true, None), (b_key, false, Some(a_key))],
            "cascade must send unprofitable row-bearing root A so cold manager accepts rowless B"
        );
        assert_eq!(
            memory.stats().spill_skipped_unprofitable,
            [0, 1],
            "required predecessor A sent by cascade must not be counted as skipped; only leaf L counts"
        );
        assert_eq!(
            memory.stats().spill_skipped_unprofitable_bytes,
            [0, (PAGE + ROW) as u64]
        );
        memory.close().unwrap();
    }

    #[test]
    fn shutdown_drain_converges_on_unprofitable_root_above_profitable_rowless_child_and_row_leaf() {
        use crate::store::{HostStore, TierStore};
        use crate::testing::{SimulatedGpu, TestHistory, geometry};
        use crate::vocab::History;

        const PT: u64 = 64;
        const PAGE: usize = 8192;
        const ROW: usize = 4096;
        let geo = vec![geometry(PT, &[("k", 4096), ("v", 4096)], ROW as u64)];
        let layout = Layout::new(&geo).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = crate::slab::SlabPool::new(PAGE as u64, intake + 24, intake).unwrap();
        let (transfers, gpu) = SimulatedGpu::shared_mapped(&geo).unwrap();
        let mut memory = crate::memory::MemoryStore::new([12; 32], pool, transfers).unwrap();
        let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
        memory.announce_records(announcer).unwrap();
        memory.set_spill(true);
        memory.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        // Same-format chain: unprofitable row-root A -> profitable rowless child B -> profitable row-leaf C.
        let mut h = TestHistory::new([12; 32]);
        let tokens: Vec<u32> = (0..(3 * PT) as u32).map(|i| i * 41 + 17).collect();
        h.append(&tokens, &[]).unwrap();
        for p in 0..3u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(p, vec![(p + 1) as u8; PAGE]);
        }
        gpu.rows.lock().unwrap().insert(1, vec![0xA1; ROW]);
        gpu.rows.lock().unwrap().insert(2, vec![0xB2; ROW]);
        gpu.rows.lock().unwrap().insert(3, vec![0xC3; ROW]);

        let a_key = h.key_at(PT).unwrap();
        let b_key = h.key_at(2 * PT).unwrap();
        let c_key = h.key_at(3 * PT).unwrap();
        let a_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(1),
            key: a_key,
            ancestors: Vec::new(),
            bucket: h.bucket_at(PT).unwrap(),
            chain_pages: vec![crate::PageId(0)],
            tail_pages: 1,
            slot: crate::StateSlotId(1),
            prefill_saved_ns: 1_000_000, // unprofitable
            reused: false,
        };
        let b_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(2),
            key: b_key,
            ancestors: vec![a_key],
            bucket: h.bucket_at(2 * PT).unwrap(),
            chain_pages: vec![crate::PageId(0), crate::PageId(1)],
            tail_pages: 1,
            slot: crate::StateSlotId(2),
            prefill_saved_ns: 1_000_000_000, // profitable
            reused: false,
        };
        let c_cp = crate::PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: crate::CheckpointId::new(3),
            key: c_key,
            ancestors: vec![b_key, a_key],
            bucket: h.bucket_at(3 * PT).unwrap(),
            chain_pages: vec![crate::PageId(0), crate::PageId(1), crate::PageId(2)],
            tail_pages: 1,
            slot: crate::StateSlotId(3),
            prefill_saved_ns: 1_000_000_000, // profitable
            reused: false,
        };

        let deadline = Instant::now() + Duration::from_secs(5);
        for cp in [&a_cp, &b_cp, &c_cp] {
            assert_eq!(memory.store(cp).unwrap(), crate::StoreOutcome::Queued);
            while memory.announced_sums(&cp.key).is_none() {
                assert!(Instant::now() < deadline);
                memory.poll(&mut Vec::new()).unwrap();
                std::thread::yield_now();
            }
        }
        assert!(memory.drop_row(&b_key));
        assert!(!memory.spill_eligible_pool(a_key));
        assert!(memory.spill_eligible_pool(b_key));
        assert!(memory.spill_eligible_pool(c_key));
        assert_eq!(
            ancestor_path(&memory, c_key, Some(b_key), true),
            VecDeque::from([a_key, b_key]),
            "upload path for row-leaf C must include row-root A needed to anchor rowless profitable B"
        );

        assert_eq!(memory.begin_pool_drain().map(|(c, _)| c), Some(2));
        memory.poll(&mut Vec::new()).unwrap();

        struct ColdManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            log: Vec<(PrefixKey, bool, Option<PrefixKey>, bool)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for ColdManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req.ancestor_keys.iter().copied().find(|k| self.held.contains(k));
                if self.held.contains(&req.key) {
                    self.log.push((req.key, req.row, linked, true));
                    self.completed.push((id, PutOutcome::Present));
                    return Ok(id);
                }
                if !req.row && linked.is_none() {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                self.held.insert(req.key);
                self.log.push((req.key, req.row, linked, false));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: req.chain_pages * PAGE as u64 + u64::from(req.row) * ROW as u64,
                        pages: req.chain_pages,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        let mut mgr = ColdManager {
            next_id: 0,
            held: HashSet::new(),
            log: Vec::new(),
            completed: Vec::new(),
        };
        let mut cascade = Cascade::new(&layout);
        for _ in 0..8 {
            memory.poll(&mut Vec::new()).unwrap();
            cascade.pump(&mut memory, &mut mgr);
            for (id, outcome) in mgr.completed.drain(..) {
                assert!(cascade.ended(&mut memory, id, &outcome));
            }
        }
        assert_eq!(memory.pending_pool_drain(), 0);
        assert_eq!(
            mgr.log,
            vec![
                (a_key, true, None, false),
                (b_key, false, Some(a_key), false),
                (c_key, true, Some(b_key), false),
            ],
            "shutdown drain must persist A -> B -> C in one pass with zero duplicate re-offers"
        );
        assert_eq!(memory.stats().spill_skipped_unprofitable, [0, 0]);
        memory.close().unwrap();
    }

    #[test]
    fn shutdown_skip_counters_handle_passthrough_skips_and_refused_leaves_accurately() {
        use crate::store::{HostStore, TierStore};
        use crate::testing::{SimulatedGpu, TestHistory, geometry};
        use crate::vocab::History;

        const PT: u64 = 64;
        const PAGE: usize = 8192;
        const ROW: usize = 4096;
        let geo = vec![geometry(PT, &[("k", 4096), ("v", 4096)], ROW as u64)];
        let layout = Layout::new(&geo).unwrap();

        struct ScriptedManager {
            next_id: u64,
            held: HashSet<PrefixKey>,
            refuse_key: Option<PrefixKey>,
            log: Vec<(PrefixKey, bool, Option<PrefixKey>)>,
            completed: Vec<(u64, PutOutcome)>,
        }
        impl PoolPort for ScriptedManager {
            fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> crate::pool::LookupTicket {
                unreachable!()
            }
            fn fetch(&mut self, _: crate::pool::PoolFetch) -> Result<u64> {
                unreachable!()
            }
            fn poll(&mut self, _: &mut Vec<crate::pool::PoolEvent>) -> Result<()> {
                Ok(())
            }
            fn saved(&self, _: crate::pool::IndexEntry) {}
            fn evicted(&self, _: PrefixKey, _: Tier, _: Option<crate::pool::IndexEntry>) {}
            fn evictions_lost(&self) {}
            fn cancel_put(&mut self, _: u64) {}
            fn announcer(&self) -> crate::pool::Announcer {
                unreachable!()
            }
            fn host_pinned(&mut self, _: crate::ExportId, _: Box<dyn HostPin>) {}
            fn export_pinned(&mut self, _: crate::ExportId, _: crate::ExportChain) {}
            fn export_refused(&mut self, _: crate::ExportId, _: crate::ExportRefusal) {}
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
            fn ready(&self) -> bool {
                true
            }
            fn put(&mut self, req: PutRequest) -> Result<u64> {
                self.next_id += 1;
                let id = self.next_id;
                let linked = req.ancestor_keys.iter().copied().find(|k| self.held.contains(k));
                if self.refuse_key == Some(req.key) {
                    self.log.push((req.key, req.row, linked));
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Invalid)));
                    return Ok(id);
                }
                if !req.row && linked.is_none() {
                    self.completed
                        .push((id, PutOutcome::Refused(PutRefusal::Unlinked)));
                    return Ok(id);
                }
                self.held.insert(req.key);
                self.log.push((req.key, req.row, linked));
                self.completed.push((
                    id,
                    PutOutcome::Stored {
                        bytes: req.chain_pages * PAGE as u64 + u64::from(req.row) * ROW as u64,
                        pages: req.chain_pages,
                        linked,
                    },
                ));
                Ok(id)
            }
        }

        // (a) Pass-through mode: profitable row-bearing leaf B skips unprofitable same-format
        // parent A and lands as a root. Skipped parent A must be counted once before removal.
        {
            let intake = crate::offload::intake_slots(&layout, 1);
            let pool = crate::slab::SlabPool::new(PAGE as u64, intake + 16, intake).unwrap();
            let (transfers, gpu) = SimulatedGpu::shared_mapped(&geo).unwrap();
            let mut memory =
                crate::memory::MemoryStore::open([13; 32], pool, transfers, false, true).unwrap();
            let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
            memory.announce_records(announcer).unwrap();
            memory.set_spill(true);
            memory.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));

            let mut h = TestHistory::new([13; 32]);
            let tokens: Vec<u32> = (0..(2 * PT) as u32).map(|i| i * 29 + 5).collect();
            h.append(&tokens, &[]).unwrap();
            for p in 0..2u32 {
                gpu.pages.lock().unwrap().insert(p, vec![(p + 1) as u8; PAGE]);
            }
            gpu.rows.lock().unwrap().insert(1, vec![0xAA; ROW]);
            gpu.rows.lock().unwrap().insert(2, vec![0xBB; ROW]);

            let a_key = h.key_at(PT).unwrap();
            let b_key = h.key_at(2 * PT).unwrap();
            let a_cp = crate::PublishedCheckpoint {
                capture_role: crate::CaptureRole::Endpoint,
                id: crate::CheckpointId::new(1),
                key: a_key,
                ancestors: Vec::new(),
                bucket: h.bucket_at(PT).unwrap(),
                chain_pages: vec![crate::PageId(0)],
                tail_pages: 1,
                slot: crate::StateSlotId(1),
                prefill_saved_ns: 1_000_000, // unprofitable
                reused: false,
            };
            let b_cp = crate::PublishedCheckpoint {
                capture_role: crate::CaptureRole::Endpoint,
                id: crate::CheckpointId::new(2),
                key: b_key,
                ancestors: vec![a_key],
                bucket: h.bucket_at(2 * PT).unwrap(),
                chain_pages: vec![crate::PageId(0), crate::PageId(1)],
                tail_pages: 1,
                slot: crate::StateSlotId(2),
                prefill_saved_ns: 1_000_000_000, // profitable
                reused: false,
            };

            let deadline = Instant::now() + Duration::from_secs(5);
            for cp in [&a_cp, &b_cp] {
                assert_eq!(memory.store(cp).unwrap(), crate::StoreOutcome::Queued);
                while memory.announced_sums(&cp.key).is_none() {
                    assert!(Instant::now() < deadline);
                    memory.poll(&mut Vec::new()).unwrap();
                    std::thread::yield_now();
                }
            }
            let mut mgr = ScriptedManager {
                next_id: 0,
                held: HashSet::new(),
                refuse_key: None,
                log: Vec::new(),
                completed: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..4 {
                memory.poll(&mut Vec::new()).unwrap();
                cascade.pump(&mut memory, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut memory, id, &outcome));
                }
            }
            assert_eq!(mgr.log, vec![(b_key, true, None)]);
            assert!(memory.index().is_empty());
            assert_eq!(
                memory.stats().spill_skipped_unprofitable,
                [0, 1],
                "pass-through move skipping unprofitable parent A must count A once"
            );
            assert_eq!(
                memory.stats().spill_skipped_unprofitable_bytes,
                [0, (PAGE + ROW) as u64]
            );
            memory.close().unwrap();
        }

        // (b) Required unprofitable predecessor A succeeds, then manager refuses rowless leaf B:
        // pruning A after B drops must NOT count the already-stored predecessor A as skipped.
        {
            let intake = crate::offload::intake_slots(&layout, 1);
            let pool = crate::slab::SlabPool::new(PAGE as u64, intake + 16, intake).unwrap();
            let (transfers, gpu) = SimulatedGpu::shared_mapped(&geo).unwrap();
            let mut memory = crate::memory::MemoryStore::new([14; 32], pool, transfers).unwrap();
            let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
            memory.announce_records(announcer).unwrap();
            memory.set_spill(true);
            memory.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));

            let mut h = TestHistory::new([14; 32]);
            let tokens: Vec<u32> = (0..(2 * PT) as u32).map(|i| i * 31 + 11).collect();
            h.append(&tokens, &[]).unwrap();
            for p in 0..2u32 {
                gpu.pages.lock().unwrap().insert(p, vec![(p + 1) as u8; PAGE]);
            }
            gpu.rows.lock().unwrap().insert(1, vec![0xAA; ROW]);
            gpu.rows.lock().unwrap().insert(2, vec![0xBB; ROW]);

            let a_key = h.key_at(PT).unwrap();
            let b_key = h.key_at(2 * PT).unwrap();
            let a_cp = crate::PublishedCheckpoint {
                capture_role: crate::CaptureRole::Endpoint,
                id: crate::CheckpointId::new(1),
                key: a_key,
                ancestors: Vec::new(),
                bucket: h.bucket_at(PT).unwrap(),
                chain_pages: vec![crate::PageId(0)],
                tail_pages: 1,
                slot: crate::StateSlotId(1),
                prefill_saved_ns: 1_000_000, // unprofitable
                reused: false,
            };
            let b_cp = crate::PublishedCheckpoint {
                capture_role: crate::CaptureRole::Endpoint,
                id: crate::CheckpointId::new(2),
                key: b_key,
                ancestors: vec![a_key],
                bucket: h.bucket_at(2 * PT).unwrap(),
                chain_pages: vec![crate::PageId(0), crate::PageId(1)],
                tail_pages: 1,
                slot: crate::StateSlotId(2),
                prefill_saved_ns: 1_000_000_000, // profitable
                reused: false,
            };

            let deadline = Instant::now() + Duration::from_secs(5);
            for cp in [&a_cp, &b_cp] {
                assert_eq!(memory.store(cp).unwrap(), crate::StoreOutcome::Queued);
                while memory.announced_sums(&cp.key).is_none() {
                    assert!(Instant::now() < deadline);
                    memory.poll(&mut Vec::new()).unwrap();
                    std::thread::yield_now();
                }
            }
            assert!(memory.drop_row(&b_key));
            assert_eq!(memory.begin_pool_drain().map(|(c, _)| c), Some(1));

            let mut mgr = ScriptedManager {
                next_id: 0,
                held: HashSet::new(),
                refuse_key: Some(b_key),
                log: Vec::new(),
                completed: Vec::new(),
            };
            let mut cascade = Cascade::new(&layout);
            for _ in 0..4 {
                memory.poll(&mut Vec::new()).unwrap();
                cascade.pump(&mut memory, &mut mgr);
                for (id, outcome) in mgr.completed.drain(..) {
                    assert!(cascade.ended(&mut memory, id, &outcome));
                }
            }
            assert_eq!(
                mgr.log,
                vec![(a_key, true, None), (b_key, false, Some(a_key))]
            );
            assert_eq!(memory.pending_pool_drain(), 0);
            assert_eq!(
                memory.stats().spill_skipped_unprofitable,
                [0, 0],
                "already-stored predecessor A must not be counted as skipped after leaf B is refused"
            );
            assert_eq!(memory.stats().spill_skipped_unprofitable_bytes, [0, 0]);
            memory.close().unwrap();
        }
    }
}
