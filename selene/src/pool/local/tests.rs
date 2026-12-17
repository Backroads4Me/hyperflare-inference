/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::store::TierStore;
use std::sync::{Arc, Mutex};

/// Records which pool hooks reached it.
#[derive(Clone, Default)]
struct Hooks(Arc<Mutex<Vec<String>>>);

impl HostStore for Hooks {
    fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<HostHit> {
        None
    }
    fn store(&mut self, _: &PublishedCheckpoint) -> crate::Result<StoreOutcome> {
        Ok(StoreOutcome::Present)
    }

    fn fetch(&mut self, _: HostHit, _: InboundTicket) -> crate::Result<()> {
        Ok(())
    }
    fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
        Ok(())
    }
    fn stats(&self) -> StoreStats {
        StoreStats::default()
    }
    fn close(&mut self) -> crate::Result<()> {
        Ok(())
    }
    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        self.0.lock().unwrap().push(format!(
            "evicted {} {}",
            key.consumed_tokens,
            heir.map_or(0, |h| h.key.consumed_tokens)
        ));
    }
    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        self.0.lock().unwrap().push(format!(
            "compacted {} {}",
            evicted.consumed_tokens, heir.consumed_tokens
        ));
    }
    fn evictions_lost(&mut self) {
        self.0.lock().unwrap().push("evictions_lost".into());
    }
}

impl crate::store::TierStore for Hooks {
    fn drain_on_shutdown(&mut self) {
        self.0.lock().unwrap().push("drain".into());
    }
    fn pending_pool_drain(&self) -> usize {
        self.0.lock().unwrap().push("pending_pool_drain".into());
        3
    }
    fn pin_export(
        &mut self,
        tier: crate::pool::Tier,
        _: PrefixKey,
        _: u64,
        _: bool,
    ) -> std::result::Result<Box<dyn crate::pool::HostPin>, ExportRefusal> {
        self.0.lock().unwrap().push(format!("pin {tier:?}"));
        Err(ExportRefusal::ChainGap)
    }
    fn set_spill(&mut self, enabled: bool) {
        self.0.lock().unwrap().push(format!("spill {enabled}"));
    }
    fn persisted_in_pool(&self, key: PrefixKey) -> bool {
        self.0
            .lock()
            .unwrap()
            .push(format!("persisted_in_pool {}", key.consumed_tokens));
        true
    }
    fn take_retiring(&mut self) -> Vec<crate::Retiring> {
        self.0.lock().unwrap().push("take_retiring".into());
        Vec::new()
    }
    fn retired(
        &mut self,
        _: PrefixKey,
        tier: crate::pool::Tier,
        how: crate::Retirement,
        offered: &[crate::Retiring],
    ) {
        self.0
            .lock()
            .unwrap()
            .push(format!("retired {tier:?} {how:?} {}", offered.len()));
    }
}

#[test]
fn the_tiers_beneath_a_pooled_store_receive_every_pool_hook() {
    let hooks = Hooks::default();
    let mut tiers = Tiers::new(Some(Box::new(hooks.clone())));
    let key = PrefixKey {
        consumed_tokens: 64,
        digest: [1; 16],
    };
    let heir = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: crate::CheckpointId::new(1),
        key: PrefixKey {
            consumed_tokens: 128,
            digest: [2; 16],
        },
        ancestors: vec![],
        bucket: [3; 16],
        chain_pages: vec![],
        tail_pages: 1,
        slot: crate::StateSlotId(0),
        prefill_saved_ns: 0,
        reused: false,
    };
    tiers.evicted(key, Some(&heir));
    tiers.compacted(key, heir.key);
    tiers.evictions_lost();
    tiers.drain_on_shutdown();
    assert_eq!(tiers.pending_pool_drain(), 3);
    tiers.set_spill(true);
    assert!(tiers.persisted_in_pool(key));
    assert!(tiers.take_retiring().is_empty());
    tiers.retired(key, crate::pool::Tier::Dram, crate::Retirement::Moved, &[]);
    assert!(matches!(
        tiers.pin_export(crate::pool::Tier::Dram, key, 0, true),
        Err(ExportRefusal::ChainGap)
    ));
    assert_eq!(
        *hooks.0.lock().unwrap(),
        [
            "evicted 64 128",
            "compacted 64 128",
            "evictions_lost",
            "drain",
            "pending_pool_drain",
            "spill true",
            "persisted_in_pool 64",
            "take_retiring",
            "retired Dram Moved 0",
            "pin Dram"
        ]
    );
    // With no tiers there is nothing to reach.
    let mut none = Tiers::new(None);
    none.evicted(key, Some(&heir));
    none.compacted(key, heir.key);
    none.evictions_lost();
    assert_eq!(none.pending_pool_drain(), 0);
    assert!(!none.persisted_in_pool(key));
    assert!(none.take_retiring().is_empty());
    assert!(matches!(
        none.pin_export(crate::pool::Tier::Dram, key, 0, true),
        Err(ExportRefusal::NotFound)
    ));
}

#[test]
fn tiers_forwards_can_retry_slabs_to_memory_store() {
    use crate::memory::MemoryStore;
    use crate::slab::SlabPool;
    use crate::testing::TestHistory as PrefixHistory;
    use crate::vocab::History;
    use crate::{CheckpointId, PageId, StateSlotId, StoreEvent, StoreOutcome};
    use std::time::{Duration, Instant};

    let identity = [1u8; 32];
    let pt = 16u64;
    let page = 4096u64;
    let row = 4096u64;
    let geom = [crate::testing::geometry(pt, &[("kv", page)], row)];
    let (copier, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    let pool = SlabPool::new(page, 6, 0).unwrap();
    let mut store = MemoryStore::new(identity, pool, copier).unwrap();

    let make_cp = |salt: u32, pages_count: u64, slot: u32| -> PublishedCheckpoint {
        let mut h = PrefixHistory::new(identity);
        let toks: Vec<u32> = (0..(pages_count * pt) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
            .collect();
        h.append(&toks, &[]).unwrap();
        PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: CheckpointId::new(u64::from(slot)),
            key: h.key_at(pages_count * pt).unwrap(),
            ancestors: Vec::new(),
            bucket: h.bucket_at(pages_count * pt).unwrap(),
            chain_pages: (0..pages_count as u32).map(PageId).collect(),
            tail_pages: pages_count as usize,
            slot: StateSlotId(slot),
            prefill_saved_ns: 0,
            reused: false,
        }
    };

    let existing = make_cp(1, 2, 1); // 3 slots
    assert_eq!(store.store(&existing).unwrap(), StoreOutcome::Queued);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut stored = false;
    while Instant::now() < deadline && !stored {
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        stored = events.iter().any(
            |e| matches!(e, StoreEvent::Stored { key, result: Ok(_), .. } if *key == existing.key),
        );
        std::thread::yield_now();
    }
    assert!(stored);
    store.pin_record(&existing.key).unwrap();

    let mut tiers = Tiers::new(Some(Box::new(store) as Box<dyn TierStore>));
    let unfit = make_cp(2, 3, 2); // 4 slots > 3 free
    let fit = make_cp(3, 2, 3); // 3 slots <= 3 free
    assert!(!tiers.can_retry_slabs(&unfit));
    assert!(tiers.can_retry_slabs(&fit));
    tiers.close().unwrap();

    let empty = Tiers::new(None);
    assert!(empty.can_retry_slabs(&unfit));
}
