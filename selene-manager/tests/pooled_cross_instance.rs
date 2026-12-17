/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end record sharing between a pooled TP2 instance whose ranks run as separate OS
//! processes over TCP control and data channels and a single-process TP2 instance of the same
//! TP width.
//!
//! Both instances use the production `offload::Startup` -> `PoolBuilder` -> `prepare_with_inputs`
//! -> `offload::open` (`PooledStore`) stack against a real `selene-manager` listening on TCP.
//! Tests verify byte-exact per-rank restores in both directions across:
//! 1. Manager-resident `Tier::Dram` records spilled from each instance's disk tier after the
//!    writer shuts down or closes.
//! 2. Live peer-to-peer GPU exports (`Tier::Gpu`, verified via `ExportRequested` count) and NVMe
//!    disk-file exports (`Tier::Nvme`, verified after wiping seeded GPU memory on every rank).

use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, RecvTimeoutError, channel},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

use flare_selene::{
    CacheGeometry, CaptureRole, CheckpointId, Error, ExportChain, ExportId, ExportNode, History,
    HostStore, InboundTicket, PageCopier, PageId, PrefixKey, PublishedCheckpoint, Result,
    SharedCopier, StateSlotId, StoreEvent, StoreOutcome, StoreReason, Tier,
    geometry::{fingerprint, shard_fingerprint},
    offload::{
        self, CopierFactory, PrefixCacheOffload, PrepareInputs, Startup,
        sharded::{join_peer, join_rank_zero},
    },
    pool::{Budget, LookupState, PoolBuilder, PoolOffer, PoolOptions, pool_peer, pool_rank_zero},
    record::{self, Header},
    testing::{GpuMemory, IdentityRegistrar, SimulatedGpu, TestHistory, geometry, test_directory},
};
use selene_manager::testing::{Manager, free_address};

const WORLD: usize = 2;
const IDENTITY: [u8; 32] = [0x42; 32];
const PAGE_TOKENS: u64 = 64;
const PLANE_BYTES: u64 = 4096;
const RANK_PAGE_BYTES: usize = 2 * PLANE_BYTES as usize;
const RANK_ROW_BYTES: usize = 4096;
const TAIL_PAGES: usize = 2;
const PREFILL_SAVED_NS: u64 = 60_000_000_000;

const ENV_ROLE: &str = "FLARE_CROSS_POOL_ROLE";
const ENV_RANK: &str = "FLARE_CROSS_POOL_RANK";
const ENV_ROOT: &str = "FLARE_CROSS_POOL_ROOT";
const ENV_MANAGER: &str = "FLARE_CROSS_POOL_MANAGER";
const ENV_RENDEZVOUS: &str = "FLARE_CROSS_POOL_RENDEZVOUS";
const ENV_GPU_SEED: &str = "FLARE_CROSS_POOL_GPU_SEED";
const ENV_DISK_LIMIT: &str = "FLARE_CROSS_POOL_DISK_LIMIT";

/// Sentinel prefix separating child protocol lines from libtest output (including single-threaded
/// libtest formatting where `test rank_worker_process ... ` has no trailing newline).
const PROTOCOL_PREFIX: &str = "@@FLARE_CROSS_POOL@@ ";

fn local_geometry() -> CacheGeometry {
    geometry(
        PAGE_TOKENS,
        &[("k", PLANE_BYTES), ("v", PLANE_BYTES)],
        RANK_ROW_BYTES as u64,
    )
}

fn whole_geometry() -> Vec<CacheGeometry> {
    vec![local_geometry(); WORLD]
}

fn record_bytes(geom: &[CacheGeometry]) -> u64 {
    let key = key_for(1);
    // `length_with_row` depends only on geometry and `TAIL_PAGES`, not the creation timestamp.
    Header::new(
        geom,
        IDENTITY,
        [0; 16],
        key,
        None,
        key.digest,
        TAIL_PAGES as u32,
        SystemTime::now(),
    )
    .unwrap()
    .length_with_row()
}

fn history_for(seed: u32) -> TestHistory {
    let mut history = TestHistory::new(IDENTITY);
    let tokens: Vec<u32> = (0..129).map(|i| seed * 1000 + i).collect();
    history.append(&tokens, &[]).unwrap();
    history
}

fn key_for(seed: u32) -> PrefixKey {
    history_for(seed).key_at(128).unwrap()
}

fn checkpoint_for(id: u64, seed: u32, pages: [u32; 2], slot: u32) -> PublishedCheckpoint {
    let key = key_for(seed);
    PublishedCheckpoint {
        capture_role: CaptureRole::Endpoint,
        id: CheckpointId::new(id),
        key,
        ancestors: Vec::new(),
        bucket: key.digest,
        chain_pages: pages.into_iter().map(PageId).collect(),
        tail_pages: TAIL_PAGES,
        slot: StateSlotId(slot),
        prefill_saved_ns: PREFILL_SAVED_NS,
        reused: false,
    }
}

/// Deterministic non-colliding bytes for one rank's page slice (`RANK_PAGE_BYTES`).
fn rank_page_bytes(seed: u32, rank: usize, page_index: usize) -> Vec<u8> {
    (0..RANK_PAGE_BYTES)
        .map(|i| {
            ((i.wrapping_mul(31) + (i / 128) * 7) as u32
                ^ (seed * 29)
                ^ ((rank as u32 + 1) * 71)
                ^ ((page_index as u32 + 1) * 13)) as u8
        })
        .collect()
}

/// Deterministic non-colliding bytes for one rank's state row (`RANK_ROW_BYTES`).
fn rank_row_bytes(seed: u32, rank: usize) -> Vec<u8> {
    (0..RANK_ROW_BYTES)
        .map(|i| {
            ((i.wrapping_mul(17) + (i / 64) * 11) as u32 ^ (seed * 43) ^ ((rank as u32 + 1) * 97))
                as u8
        })
        .collect()
}

/// Combined whole-TP2 page bytes (`rank 0 || rank 1`) as stored in a single-process `SimulatedGpu`.
fn whole_page_bytes(seed: u32, page_index: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(WORLD * RANK_PAGE_BYTES);
    for rank in 0..WORLD {
        bytes.extend_from_slice(&rank_page_bytes(seed, rank, page_index));
    }
    bytes
}

/// Combined whole-TP2 row bytes (`rank 0 || rank 1`) as stored in a single-process `SimulatedGpu`.
fn whole_row_bytes(seed: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(WORLD * RANK_ROW_BYTES);
    for rank in 0..WORLD {
        bytes.extend_from_slice(&rank_row_bytes(seed, rank));
    }
    bytes
}

fn gpu_uuid(seed: u8, rank: usize) -> [u8; 16] {
    [seed.wrapping_add(rank as u8); 16]
}

fn rank_record_dir(root: &Path, rank: usize) -> PathBuf {
    root.join(format!("rank-{rank}"))
        .join(record::directory_name(
            &IDENTITY,
            &shard_fingerprint(&local_geometry(), rank, WORLD),
        ))
}

fn single_record_dir(root: &Path) -> PathBuf {
    root.join("single").join(record::directory_name(
        &IDENTITY,
        &fingerprint(&whole_geometry()),
    ))
}

fn say(line: &str) {
    println!("\n{PROTOCOL_PREFIX}{line}");
    let _ = std::io::stdout().flush();
}

/// Shares one `GpuMemory` between `PreparedPool` (`unmapped`) and `DiskStore` (`mapped`).
#[derive(Default)]
struct SharedGpuFactory {
    memory: Mutex<Option<GpuMemory>>,
}

impl SharedGpuFactory {
    fn memory(&self) -> GpuMemory {
        self.memory
            .lock()
            .unwrap()
            .as_ref()
            .expect("pool copier not initialized")
            .clone()
    }

    fn seed_rank(&self, seed: u32, rank: usize, pages: [u32; 2], slot: u32) {
        let memory = self.memory();
        let mut gpu_pages = memory.pages.lock().unwrap();
        for (index, page_id) in pages.into_iter().enumerate() {
            gpu_pages.insert(page_id, rank_page_bytes(seed, rank, index));
        }
        drop(gpu_pages);
        memory
            .rows
            .lock()
            .unwrap()
            .insert(slot, rank_row_bytes(seed, rank));
    }

    fn seed_whole(&self, seed: u32, pages: [u32; 2], slot: u32) {
        let memory = self.memory();
        let mut gpu_pages = memory.pages.lock().unwrap();
        for (index, page_id) in pages.into_iter().enumerate() {
            gpu_pages.insert(page_id, whole_page_bytes(seed, index));
        }
        drop(gpu_pages);
        memory
            .rows
            .lock()
            .unwrap()
            .insert(slot, whole_row_bytes(seed));
    }

    /// Removes seeded GPU pages and row so post-eviction `Tier::Nvme` restores cannot read
    /// stale GPU bytes.
    fn clear_slots(&self, pages: [u32; 2], slot: u32) {
        let memory = self.memory();
        let mut gpu_pages = memory.pages.lock().unwrap();
        for page_id in pages {
            gpu_pages.remove(&page_id);
        }
        drop(gpu_pages);
        memory.rows.lock().unwrap().remove(&slot);
    }

    fn verify_rank(&self, seed: u32, rank: usize, pages: [u32; 2], slot: u32) -> bool {
        let memory = self.memory();
        let gpu_pages = memory.pages.lock().unwrap();
        let gpu_rows = memory.rows.lock().unwrap();
        pages.into_iter().enumerate().all(|(index, page_id)| {
            gpu_pages.get(&page_id).map(Vec::as_slice)
                == Some(rank_page_bytes(seed, rank, index).as_slice())
        }) && gpu_rows.get(&slot).map(Vec::as_slice) == Some(rank_row_bytes(seed, rank).as_slice())
    }

    fn verify_whole(&self, seed: u32, pages: [u32; 2], slot: u32) -> bool {
        let memory = self.memory();
        let gpu_pages = memory.pages.lock().unwrap();
        let gpu_rows = memory.rows.lock().unwrap();
        pages.into_iter().enumerate().all(|(index, page_id)| {
            gpu_pages.get(&page_id).map(Vec::as_slice)
                == Some(whole_page_bytes(seed, index).as_slice())
        }) && gpu_rows.get(&slot).map(Vec::as_slice) == Some(whole_row_bytes(seed).as_slice())
    }
}

impl CopierFactory for SharedGpuFactory {
    fn mapped(
        &self,
        _contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        _pool: &flare_selene::slab::SlabPool,
    ) -> Result<SharedCopier> {
        let memory = self.memory();
        SimulatedGpu::shared_with(&geometry, memory)
    }

    fn unmapped(
        &self,
        _contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
    ) -> Result<Box<dyn PageCopier>> {
        let (copier, memory) = SimulatedGpu::new(&geometry)?;
        *self.memory.lock().unwrap() = Some(memory);
        Ok(Box::new(copier))
    }
}

/// Tracks GPU-resident checkpoints eligible for `ExportRequested` and counts served exports.
#[derive(Default)]
struct ExportTracker {
    active: HashMap<PrefixKey, ([u32; 2], u32)>,
    served: HashMap<PrefixKey, usize>,
}

impl ExportTracker {
    fn register(&mut self, key: PrefixKey, pages: [u32; 2], slot: u32) {
        self.active.insert(key, (pages, slot));
    }

    fn remove(&mut self, key: PrefixKey) -> Option<([u32; 2], u32)> {
        self.active.remove(&key)
    }

    fn served_count(&self, key: PrefixKey) -> usize {
        self.served.get(&key).copied().unwrap_or(0)
    }

    fn handle_request(&mut self, store: &mut dyn HostStore, export: ExportId, key: PrefixKey) {
        let Some((pages, slot)) = self.active.get(&key).copied() else {
            panic!("unexpected ExportRequested for evicted or unknown key {key:?}");
        };
        let chain = ExportChain {
            nodes: vec![ExportNode {
                key,
                pages: pages.into_iter().map(PageId).collect(),
            }],
            skip_pages: 0,
            row: Some(StateSlotId(slot)),
        };
        store.export_pinned(export, chain).unwrap();
        *self.served.entry(key).or_insert(0) += 1;
    }
}

fn write_frame(stream: &mut TcpStream, bytes: &[u8]) -> Result<()> {
    let len = bytes.len() as u32;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(bytes))
        .map_err(|e| Error::new(format!("write rendezvous frame: {e}")))
}

fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len = [0u8; 4];
    stream
        .read_exact(&mut len)
        .map_err(|e| Error::new(format!("read rendezvous length: {e}")))?;
    let mut buf = vec![0u8; u32::from_le_bytes(len) as usize];
    stream
        .read_exact(&mut buf)
        .map_err(|e| Error::new(format!("read rendezvous payload: {e}")))?;
    Ok(buf)
}

fn accept_peers(listener: &TcpListener) -> Vec<(TcpStream, SocketAddr, SocketAddr)> {
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut slots: Vec<Option<(TcpStream, SocketAddr, SocketAddr)>> =
        (1..WORLD).map(|_| None).collect();
    while slots.iter().any(Option::is_none) {
        assert!(Instant::now() < deadline, "timed out accepting peer ranks");
        match listener.accept() {
            Ok((mut stream, remote)) => {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                let local = stream.local_addr().unwrap();
                let mut rank_bytes = [0u8; 4];
                stream.read_exact(&mut rank_bytes).unwrap();
                stream.set_read_timeout(None).unwrap();
                let rank = u32::from_le_bytes(rank_bytes) as usize;
                assert!((1..WORLD).contains(&rank), "unexpected peer rank {rank}");
                assert!(slots[rank - 1].is_none(), "duplicate peer rank {rank}");
                slots[rank - 1] = Some((stream, remote, local));
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(error) => panic!("accept peer failed: {error}"),
        }
    }
    slots.into_iter().map(Option::unwrap).collect()
}

fn spawn_command_reader() -> Receiver<String> {
    let (tx, rx) = channel();
    thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(|l| l.ok()) {
            if tx.send(line).is_err() {
                return;
            }
        }
        let _ = tx.send("quit".into());
    });
    rx
}

fn drain_events(
    store: &mut dyn HostStore,
    exports: &mut ExportTracker,
    queue: &mut VecDeque<StoreEvent>,
) {
    let mut batch = Vec::new();
    store.poll(&mut batch).unwrap();
    for event in batch {
        if let StoreEvent::ExportRequested { export, key, .. } = event {
            exports.handle_request(store, export, key);
        } else {
            queue.push_back(event);
        }
    }
}

fn poll_matching(
    store: &mut dyn HostStore,
    exports: &mut ExportTracker,
    queue: &mut VecDeque<StoreEvent>,
    mut predicate: impl FnMut(&StoreEvent) -> bool,
) -> StoreEvent {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(position) = queue.iter().position(&mut predicate) {
            return queue.remove(position).unwrap();
        }
        drain_events(store, exports, queue);
        if let Some(position) = queue.iter().position(&mut predicate) {
            return queue.remove(position).unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for store event"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

fn lookup_pooled(
    store: &mut dyn HostStore,
    exports: &mut ExportTracker,
    queue: &mut VecDeque<StoreEvent>,
    seed: u32,
    expected_tier: Tier,
) -> flare_selene::HostHit {
    let history = history_for(seed);
    let key = key_for(seed);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        drain_events(store, exports, queue);
        let ticket = store
            .begin_lookup(&history, 0)
            .expect("pooled store lookup");
        while matches!(ticket.state(), LookupState::Pending) {
            assert!(Instant::now() < deadline, "lookup stayed pending");
            drain_events(store, exports, queue);
            thread::sleep(Duration::from_millis(2));
        }
        if let Some(hit) = store.lookup_for(Some(&ticket), &history, 0, u64::MAX)
            && hit.pooled
            && hit.key == key
            && hit.tier == expected_tier
        {
            return hit;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for pooled lookup hit (seed={seed}, tier={expected_tier:?})"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn run_spanning_rank_zero(root: &Path, manager_addr: &str, gpu_seed: u8, disk_limit: u64) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    say(&format!("rendezvous {port}"));

    let mut peers = accept_peers(&listener);
    let addresses: Vec<(SocketAddr, SocketAddr)> = peers
        .iter()
        .map(|(_, remote, local)| (*remote, *local))
        .collect();

    let local = local_geometry();
    let offer = PoolOffer {
        enabled: true,
        identity: IDENTITY,
        layout: fingerprint(std::slice::from_ref(&local)),
        codec_profile: None,
        rank: 0,
        world: WORLD,
        gpu_uuid: gpu_uuid(gpu_seed, 0),
    };
    let mut records = vec![offer.encode(); WORLD];
    for (index, (stream, _, _)) in peers.iter_mut().enumerate() {
        records[index + 1] = read_frame(stream).unwrap();
    }
    for (stream, _, _) in &mut peers {
        for record in &records {
            write_frame(stream, record).unwrap();
        }
    }
    let pool_peers = pool_rank_zero(offer, &records, &addresses, |offers| {
        for (index, (stream, _, _)) in peers.iter_mut().enumerate() {
            write_frame(stream, &offers[index + 1])?;
        }
        Ok(())
    })
    .unwrap()
    .unwrap();

    let pool_options = PoolOptions {
        address: manager_addr.to_owned(),
        ca: None,
    };
    let mut startup = Startup::default();
    startup
        .start_pool(
            PoolBuilder {
                options: &pool_options,
                identity: IDENTITY,
                geometry: std::slice::from_ref(&local),
                gpu_uuids: vec![gpu_uuid(gpu_seed, 0)],
                registration_context: 0,
                budget: Budget {
                    host: Ok(u64::MAX),
                    devices: vec![(u64::MAX, false)],
                },
                peers: Some(pool_peers),
                disk: true,
            },
            Arc::new(IdentityRegistrar),
            |approved| {
                assert!(approved, "rank 0 pool budget must be approved");
                Ok(true)
            },
        )
        .unwrap();

    let options = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(root.join("rank-0")),
        disk_limit: Some(disk_limit),
        pool: Some(pool_options),
        ..Default::default()
    };
    let prepared = offload::prepare_with_inputs(
        &options,
        IDENTITY,
        vec![local],
        vec![(0, 0)],
        PrepareInputs {
            max_active: 8,
            input_staging: 0,
            shard: Some((0, WORLD)),
            integrated: false,
            max_sequence_pages: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();

    let factory = SharedGpuFactory::default();
    startup.attach(prepared, &factory).unwrap();

    join_rank_zero(startup.shared(), &addresses, |offers| {
        let mut replies = vec![Vec::new(); WORLD];
        for (index, (stream, _, _)) in peers.iter_mut().enumerate() {
            replies[index + 1] = read_frame(stream)?;
        }
        for (index, (stream, _, _)) in peers.iter_mut().enumerate() {
            write_frame(stream, &offers[index + 1])?;
            for reply in &replies[1..] {
                write_frame(stream, reply)?;
            }
        }
        Ok(replies)
    })
    .unwrap();
    drop(peers);

    let binding = startup.binding(0).unwrap();
    let mut store = offload::open(binding.take().unwrap(), &factory).unwrap();
    startup.reset();

    let commands = spawn_command_reader();
    let mut exports = ExportTracker::default();
    let mut pending = VecDeque::new();
    let rank_dirs: Vec<PathBuf> = (0..WORLD).map(|r| rank_record_dir(root, r)).collect();
    say("ready");

    loop {
        match commands.recv_timeout(Duration::from_millis(5)) {
            Ok(line) => {
                let parts: Vec<&str> = line.split_whitespace().collect();
                match parts.as_slice() {
                    ["seed", seed, p0, p1, slot] => {
                        let seed: u32 = seed.parse().unwrap();
                        let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                        let slot: u32 = slot.parse().unwrap();
                        factory.seed_rank(seed, 0, pages, slot);
                        exports.register(key_for(seed), pages, slot);
                        say("seeded");
                    }
                    ["store", id, seed, p0, p1, slot] => {
                        let id: u64 = id.parse().unwrap();
                        let seed: u32 = seed.parse().unwrap();
                        let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                        let slot: u32 = slot.parse().unwrap();
                        let ckpt = checkpoint_for(id, seed, pages, slot);
                        assert_eq!(store.store(&ckpt).unwrap(), StoreOutcome::Queued);
                        let event = poll_matching(
                            store.as_mut(),
                            &mut exports,
                            &mut pending,
                            |e| matches!(e, StoreEvent::Stored { checkpoint, .. } if *checkpoint == CheckpointId::new(id)),
                        );
                        match event {
                            StoreEvent::Stored {
                                result: Ok(bytes), ..
                            } => say(&format!("stored ok {id} {bytes}")),
                            other => panic!("expected Stored Ok, got {other:?}"),
                        }
                    }
                    ["evict-gpu", seed] => {
                        let seed: u32 = seed.parse().unwrap();
                        let key = key_for(seed);
                        if let Some((pages, slot)) = exports.remove(key) {
                            factory.clear_slots(pages, slot);
                        }
                        store.evicted(key, None);
                        drain_events(store.as_mut(), &mut exports, &mut pending);
                        say("evicted");
                    }
                    ["exports-served", seed] => {
                        let seed: u32 = seed.parse().unwrap();
                        say(&format!("exports {}", exports.served_count(key_for(seed))));
                    }
                    ["spill", id, trigger_seed, evicted_seed, p0, p1, slot] => {
                        let id: u64 = id.parse().unwrap();
                        let trigger_seed: u32 = trigger_seed.parse().unwrap();
                        let evicted_seed: u32 = evicted_seed.parse().unwrap();
                        let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                        let slot: u32 = slot.parse().unwrap();
                        let ckpt = checkpoint_for(id, trigger_seed, pages, slot);
                        let file = record::file_name(&key_for(evicted_seed));
                        let evicted_files: Vec<PathBuf> =
                            rank_dirs.iter().map(|dir| dir.join(&file)).collect();
                        for path in &evicted_files {
                            assert!(
                                path.is_file(),
                                "expected local record {} before spill",
                                path.display()
                            );
                        }
                        let outcome = store.store(&ckpt).unwrap();
                        assert!(
                            matches!(outcome, StoreOutcome::Retry(StoreReason::Budget)),
                            "expected Retry(Budget) under disk_limit to trigger pool spill, got {outcome:?}"
                        );
                        let deadline = Instant::now() + Duration::from_secs(20);
                        while evicted_files.iter().any(|path| path.exists()) {
                            assert!(
                                Instant::now() < deadline,
                                "timed out waiting for pool spill"
                            );
                            drain_events(store.as_mut(), &mut exports, &mut pending);
                            thread::sleep(Duration::from_millis(2));
                        }
                        say("spilled ok");
                    }
                    ["fetch", seed, tier, p0, p1, slot] => {
                        let seed: u32 = seed.parse().unwrap();
                        let expected_tier = match *tier {
                            "dram" => Tier::Dram,
                            "gpu" => Tier::Gpu,
                            "nvme" => Tier::Nvme,
                            other => panic!("unknown tier {other}"),
                        };
                        let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                        let slot: u32 = slot.parse().unwrap();
                        let hit = lookup_pooled(
                            store.as_mut(),
                            &mut exports,
                            &mut pending,
                            seed,
                            expected_tier,
                        );
                        store
                            .fetch(
                                hit,
                                InboundTicket {
                                    key: key_for(seed),
                                    pages: pages.into_iter().map(PageId).collect(),
                                    slot: StateSlotId(slot),
                                },
                            )
                            .unwrap();
                        let event = poll_matching(
                            store.as_mut(),
                            &mut exports,
                            &mut pending,
                            |e| matches!(e, StoreEvent::Fetched { key, .. } if *key == key_for(seed)),
                        );
                        match event {
                            StoreEvent::Fetched {
                                result: Ok(bytes), ..
                            } => say(&format!("fetched ok {bytes}")),
                            other => panic!("expected Fetched Ok, got {other:?}"),
                        }
                    }
                    ["verify", seed, p0, p1, slot] => {
                        let seed: u32 = seed.parse().unwrap();
                        let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                        let slot: u32 = slot.parse().unwrap();
                        say(if factory.verify_rank(seed, 0, pages, slot) {
                            "verify ok"
                        } else {
                            "verify bad"
                        });
                    }
                    ["quit"] => break,
                    _ => panic!("unknown rank0 command: {line:?}"),
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                drain_events(store.as_mut(), &mut exports, &mut pending);
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }

    store.close().unwrap();
    say("closed ok");
}

fn run_spanning_peer(
    rank: usize,
    root: &Path,
    manager_addr: &str,
    rendezvous: &str,
    gpu_seed: u8,
    disk_limit: u64,
) {
    let mut stream = TcpStream::connect(rendezvous).unwrap();
    stream.write_all(&(rank as u32).to_le_bytes()).unwrap();

    let local = local_geometry();
    let offer = PoolOffer {
        enabled: true,
        identity: IDENTITY,
        layout: fingerprint(std::slice::from_ref(&local)),
        codec_profile: None,
        rank,
        world: WORLD,
        gpu_uuid: gpu_uuid(gpu_seed, rank),
    };
    write_frame(&mut stream, &offer.encode()).unwrap();
    let mut records = Vec::with_capacity(WORLD);
    for _ in 0..WORLD {
        records.push(read_frame(&mut stream).unwrap());
    }
    let pool_peers = pool_peer(offer, &records, || Ok(vec![read_frame(&mut stream)?]))
        .unwrap()
        .unwrap();

    let pool_options = PoolOptions {
        address: manager_addr.to_owned(),
        ca: None,
    };
    let mut startup = Startup::default();
    startup
        .start_pool(
            PoolBuilder {
                options: &pool_options,
                identity: IDENTITY,
                geometry: std::slice::from_ref(&local),
                gpu_uuids: vec![gpu_uuid(gpu_seed, rank)],
                registration_context: 0,
                budget: Budget {
                    host: Ok(u64::MAX),
                    devices: vec![(u64::MAX, false)],
                },
                peers: Some(pool_peers),
                disk: true,
            },
            Arc::new(IdentityRegistrar),
            |approved| {
                assert!(approved, "peer rank {rank} pool budget must be approved");
                Ok(true)
            },
        )
        .unwrap();

    let options = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(root.join(format!("rank-{rank}"))),
        disk_limit: Some(disk_limit),
        pool: Some(pool_options),
        ..Default::default()
    };
    let prepared = offload::prepare_with_inputs(
        &options,
        IDENTITY,
        vec![local],
        vec![(rank, 0)],
        PrepareInputs {
            max_active: 8,
            input_staging: 0,
            shard: Some((rank, WORLD)),
            integrated: false,
            max_sequence_pages: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();

    let factory = SharedGpuFactory::default();
    startup.attach(prepared, &factory).unwrap();

    let service = join_peer(startup.shared(), rank, &factory, |record| {
        write_frame(&mut stream, record)?;
        let mut replies = Vec::with_capacity(WORLD);
        for _ in 0..WORLD {
            replies.push(read_frame(&mut stream)?);
        }
        Ok(replies)
    })
    .unwrap()
    .unwrap();
    drop(stream);
    startup.reset();

    let commands = spawn_command_reader();
    let mut seeded: HashMap<u32, ([u32; 2], u32)> = HashMap::new();
    say("ready");
    for line in commands {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["seed", seed, p0, p1, slot] => {
                let seed: u32 = seed.parse().unwrap();
                let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                let slot: u32 = slot.parse().unwrap();
                factory.seed_rank(seed, rank, pages, slot);
                seeded.insert(seed, (pages, slot));
                say("seeded");
            }
            ["clear-gpu", seed] => {
                let seed: u32 = seed.parse().unwrap();
                if let Some((pages, slot)) = seeded.remove(&seed) {
                    factory.clear_slots(pages, slot);
                }
                say("cleared");
            }
            ["verify", seed, p0, p1, slot] => {
                let seed: u32 = seed.parse().unwrap();
                let pages = [p0.parse().unwrap(), p1.parse().unwrap()];
                let slot: u32 = slot.parse().unwrap();
                say(if factory.verify_rank(seed, rank, pages, slot) {
                    "verify ok"
                } else {
                    "verify bad"
                });
            }
            ["quit"] => break,
            _ => panic!("unknown peer command: {line:?}"),
        }
    }

    service.join().unwrap();
    say("closed ok");
}

/// Entry point executed inside each spawned OS rank process of a multi-process TP2 instance.
#[test]
fn rank_worker_process() {
    let Ok(role) = std::env::var(ENV_ROLE) else {
        return;
    };
    let root = PathBuf::from(std::env::var(ENV_ROOT).expect("missing root"));
    let manager = std::env::var(ENV_MANAGER).expect("missing manager address");
    let gpu_seed: u8 = std::env::var(ENV_GPU_SEED)
        .expect("missing gpu seed")
        .parse()
        .unwrap();
    let disk_limit: u64 = std::env::var(ENV_DISK_LIMIT)
        .expect("missing disk limit")
        .parse()
        .unwrap();
    match role.as_str() {
        "rank0" => run_spanning_rank_zero(&root, &manager, gpu_seed, disk_limit),
        "peer" => {
            let rank: usize = std::env::var(ENV_RANK)
                .expect("missing peer rank")
                .parse()
                .unwrap();
            let rendezvous = std::env::var(ENV_RENDEZVOUS).expect("missing rendezvous");
            run_spanning_peer(rank, &root, &manager, &rendezvous, gpu_seed, disk_limit);
        }
        other => panic!("unknown role {other}"),
    }
}

struct RankProcess {
    name: String,
    child: Child,
    input: ChildStdin,
    lines: Receiver<String>,
}

impl RankProcess {
    fn spawn(name: String, envs: &[(&str, &str)]) -> Self {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "rank_worker_process", "--nocapture"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        for (key, value) in envs {
            command.env(key, value);
        }
        let mut child = command.spawn().expect("spawn rank worker process");
        let input = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(|l| l.ok()) {
                if let Some((_, payload)) = line.split_once(PROTOCOL_PREFIX)
                    && tx.send(payload.to_owned()).is_err()
                {
                    return;
                }
            }
        });
        Self {
            name,
            child,
            input,
            lines,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.input, "{line}").unwrap();
        self.input.flush().unwrap();
    }

    fn expect(&mut self, prefix: &str, timeout: Duration) -> String {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) if line.starts_with(prefix) => return line,
                Ok(line) if line == "verify bad" => {
                    panic!(
                        "{} reported byte verification failure (`verify bad`)",
                        self.name
                    );
                }
                Ok(line) => seen.push(line),
                Err(RecvTimeoutError::Timeout) => {
                    panic!(
                        "{} did not print `{prefix}` within {timeout:?} (saw {seen:?})",
                        self.name
                    );
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!(
                        "{} exited before printing `{prefix}` (saw {seen:?})",
                        self.name
                    );
                }
            }
        }
    }

    fn wait_success(&mut self) {
        let status = self.child.wait().unwrap();
        assert!(status.success(), "{} exited with {status}", self.name);
    }
}

impl Drop for RankProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct RootGuard(PathBuf);

impl Drop for RootGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A pooled TP2 instance whose ranks run as two separate OS processes over TCP.
struct SpanningInstance {
    rank0: RankProcess,
    peers: Vec<RankProcess>,
    root: PathBuf,
}

impl SpanningInstance {
    fn start(root: PathBuf, manager_addr: &str, gpu_seed: u8, disk_limit: u64) -> Self {
        fs::create_dir_all(&root).unwrap();
        let root_str = root.to_str().unwrap().to_owned();
        let gpu_seed_str = gpu_seed.to_string();
        let limit_str = disk_limit.to_string();
        let mut rank0 = RankProcess::spawn(
            format!("spanning(seed={gpu_seed}) rank 0"),
            &[
                (ENV_ROLE, "rank0"),
                (ENV_ROOT, &root_str),
                (ENV_MANAGER, manager_addr),
                (ENV_GPU_SEED, &gpu_seed_str),
                (ENV_DISK_LIMIT, &limit_str),
            ],
        );
        let line = rank0.expect("rendezvous ", Duration::from_secs(30));
        let port = &line["rendezvous ".len()..];
        let rendezvous = format!("127.0.0.1:{port}");
        let mut peers = Vec::with_capacity(WORLD - 1);
        for rank in 1..WORLD {
            let rank_str = rank.to_string();
            peers.push(RankProcess::spawn(
                format!("spanning(seed={gpu_seed}) rank {rank}"),
                &[
                    (ENV_ROLE, "peer"),
                    (ENV_RANK, &rank_str),
                    (ENV_ROOT, &root_str),
                    (ENV_MANAGER, manager_addr),
                    (ENV_RENDEZVOUS, &rendezvous),
                    (ENV_GPU_SEED, &gpu_seed_str),
                    (ENV_DISK_LIMIT, &limit_str),
                ],
            ));
        }
        rank0.expect("ready", Duration::from_secs(30));
        for peer in &mut peers {
            peer.expect("ready", Duration::from_secs(30));
        }
        Self { rank0, peers, root }
    }

    fn seed(&mut self, seed: u32, pages: [u32; 2], slot: u32) {
        let cmd = format!("seed {seed} {} {} {slot}", pages[0], pages[1]);
        self.rank0.send(&cmd);
        self.rank0.expect("seeded", Duration::from_secs(15));
        for peer in &mut self.peers {
            peer.send(&cmd);
            peer.expect("seeded", Duration::from_secs(15));
        }
    }

    fn store(&mut self, id: u64, seed: u32, pages: [u32; 2], slot: u32) {
        self.rank0.send(&format!(
            "store {id} {seed} {} {} {slot}",
            pages[0], pages[1]
        ));
        self.rank0
            .expect(&format!("stored ok {id} "), Duration::from_secs(30));
        let file = record::file_name(&key_for(seed));
        for rank in 0..WORLD {
            assert!(
                rank_record_dir(&self.root, rank).join(&file).is_file(),
                "missing sharded record file on rank {rank}"
            );
        }
    }

    fn evict_gpu(&mut self, seed: u32) {
        for peer in &mut self.peers {
            peer.send(&format!("clear-gpu {seed}"));
            peer.expect("cleared", Duration::from_secs(15));
        }
        self.rank0.send(&format!("evict-gpu {seed}"));
        self.rank0.expect("evicted", Duration::from_secs(15));
    }

    fn exports_served(&mut self, seed: u32) -> usize {
        self.rank0.send(&format!("exports-served {seed}"));
        let line = self.rank0.expect("exports ", Duration::from_secs(15));
        line["exports ".len()..].parse().unwrap()
    }

    fn has_any_local_record(&self, seed: u32) -> bool {
        let file = record::file_name(&key_for(seed));
        (0..WORLD).any(|rank| rank_record_dir(&self.root, rank).join(&file).exists())
    }

    fn has_all_local_records(&self, seed: u32) -> bool {
        let file = record::file_name(&key_for(seed));
        (0..WORLD).all(|rank| rank_record_dir(&self.root, rank).join(&file).is_file())
    }

    fn spill(&mut self, id: u64, trigger_seed: u32, evicted_seed: u32, pages: [u32; 2], slot: u32) {
        self.rank0.send(&format!(
            "spill {id} {trigger_seed} {evicted_seed} {} {} {slot}",
            pages[0], pages[1]
        ));
        self.rank0.expect("spilled ok", Duration::from_secs(30));
    }

    fn fetch_and_verify_while(
        &mut self,
        seed: u32,
        tier: &str,
        pages: [u32; 2],
        slot: u32,
        mut pump: impl FnMut(),
    ) {
        self.rank0.send(&format!(
            "fetch {seed} {tier} {} {} {slot}",
            pages[0], pages[1]
        ));
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut seen = Vec::new();
        loop {
            pump();
            match self.rank0.lines.recv_timeout(Duration::from_millis(5)) {
                Ok(line) if line.starts_with("fetched ok ") => break,
                Ok(line) => seen.push(line),
                Err(RecvTimeoutError::Timeout) => {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for spanning {tier} restore (saw {seen:?})"
                    );
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("spanning rank 0 exited during {tier} restore (saw {seen:?})");
                }
            }
        }
        let verify_cmd = format!("verify {seed} {} {} {slot}", pages[0], pages[1]);
        self.rank0.send(&verify_cmd);
        self.rank0.expect("verify ok", Duration::from_secs(15));
        for peer in &mut self.peers {
            peer.send(&verify_cmd);
            peer.expect("verify ok", Duration::from_secs(15));
        }
    }

    fn fetch_and_verify(&mut self, seed: u32, tier: &str, pages: [u32; 2], slot: u32) {
        self.fetch_and_verify_while(seed, tier, pages, slot, || {});
    }

    fn shutdown(mut self) {
        self.rank0.send("quit");
        for peer in &mut self.peers {
            peer.send("quit");
        }
        self.rank0.expect("closed ok", Duration::from_secs(30));
        for peer in &mut self.peers {
            peer.expect("closed ok", Duration::from_secs(30));
        }
        self.rank0.wait_success();
        for peer in &mut self.peers {
            peer.wait_success();
        }
    }
}

/// A single-process pooled TP2 instance using the same production `Startup` + `offload::open` stack.
struct SingleProcessInstance {
    store: Box<dyn HostStore>,
    factory: SharedGpuFactory,
    dir: PathBuf,
    exports: ExportTracker,
    pending: VecDeque<StoreEvent>,
}

impl SingleProcessInstance {
    fn start(root: &Path, manager_addr: &str, gpu_seed: u8, disk_limit: u64) -> Self {
        let geom = whole_geometry();
        let pool_options = PoolOptions {
            address: manager_addr.to_owned(),
            ca: None,
        };
        let mut startup = Startup::default();
        startup
            .start_pool(
                PoolBuilder {
                    options: &pool_options,
                    identity: IDENTITY,
                    geometry: &geom,
                    gpu_uuids: (0..WORLD).map(|r| gpu_uuid(gpu_seed, r)).collect(),
                    registration_context: 0,
                    budget: Budget {
                        host: Ok(u64::MAX),
                        devices: vec![(u64::MAX, false); WORLD],
                    },
                    peers: None,
                    disk: true,
                },
                Arc::new(IdentityRegistrar),
                |approved| {
                    assert!(approved, "single-process pool budget must be approved");
                    Ok(true)
                },
            )
            .unwrap();

        let options = PrefixCacheOffload {
            memory_bytes: Some(0),
            disk: Some(root.join("single")),
            disk_limit: Some(disk_limit),
            pool: Some(pool_options),
            ..Default::default()
        };
        let prepared = offload::prepare_with_inputs(
            &options,
            IDENTITY,
            geom,
            (0..WORLD).map(|r| (r, r as i32)).collect(),
            PrepareInputs {
                max_active: 8,
                input_staging: 0,
                shard: None,
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();

        let factory = SharedGpuFactory::default();
        startup.attach(prepared, &factory).unwrap();
        let binding = startup.binding(0).unwrap();
        let store = offload::open(binding.take().unwrap(), &factory).unwrap();
        startup.reset();

        Self {
            store,
            factory,
            dir: single_record_dir(root),
            exports: ExportTracker::default(),
            pending: VecDeque::new(),
        }
    }

    fn seed(&mut self, seed: u32, pages: [u32; 2], slot: u32) {
        self.factory.seed_whole(seed, pages, slot);
        self.exports.register(key_for(seed), pages, slot);
    }

    fn store(&mut self, id: u64, seed: u32, pages: [u32; 2], slot: u32) {
        let ckpt = checkpoint_for(id, seed, pages, slot);
        assert_eq!(self.store.store(&ckpt).unwrap(), StoreOutcome::Queued);
        let event = poll_matching(
            self.store.as_mut(),
            &mut self.exports,
            &mut self.pending,
            |e| matches!(e, StoreEvent::Stored { checkpoint, .. } if *checkpoint == CheckpointId::new(id)),
        );
        assert!(
            matches!(event, StoreEvent::Stored { result: Ok(_), .. }),
            "expected Stored Ok, got {event:?}"
        );
        assert!(self.dir.join(record::file_name(&key_for(seed))).is_file());
    }

    fn evict_gpu(&mut self, seed: u32) {
        let key = key_for(seed);
        if let Some((pages, slot)) = self.exports.remove(key) {
            self.factory.clear_slots(pages, slot);
        }
        self.store.evicted(key, None);
        self.pump_exports();
    }

    fn exports_served(&self, seed: u32) -> usize {
        self.exports.served_count(key_for(seed))
    }

    fn has_local_record(&self, seed: u32) -> bool {
        self.dir.join(record::file_name(&key_for(seed))).exists()
    }

    fn spill(&mut self, id: u64, trigger_seed: u32, evicted_seed: u32, pages: [u32; 2], slot: u32) {
        let ckpt = checkpoint_for(id, trigger_seed, pages, slot);
        let evicted_file = self.dir.join(record::file_name(&key_for(evicted_seed)));
        assert!(evicted_file.is_file());
        let outcome = self.store.store(&ckpt).unwrap();
        assert!(
            matches!(outcome, StoreOutcome::Retry(StoreReason::Budget)),
            "expected Retry(Budget) under disk_limit to trigger pool spill, got {outcome:?}"
        );
        let deadline = Instant::now() + Duration::from_secs(20);
        while evicted_file.exists() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for pool spill"
            );
            self.pump_exports();
            thread::sleep(Duration::from_millis(2));
        }
    }

    fn pump_exports(&mut self) {
        drain_events(self.store.as_mut(), &mut self.exports, &mut self.pending);
    }

    fn fetch_and_verify(&mut self, seed: u32, expected_tier: Tier, pages: [u32; 2], slot: u32) {
        let hit = lookup_pooled(
            self.store.as_mut(),
            &mut self.exports,
            &mut self.pending,
            seed,
            expected_tier,
        );
        self.store
            .fetch(
                hit,
                InboundTicket {
                    key: key_for(seed),
                    pages: pages.into_iter().map(PageId).collect(),
                    slot: StateSlotId(slot),
                },
            )
            .unwrap();
        let event = poll_matching(
            self.store.as_mut(),
            &mut self.exports,
            &mut self.pending,
            |e| matches!(e, StoreEvent::Fetched { key, .. } if *key == key_for(seed)),
        );
        assert!(
            matches!(event, StoreEvent::Fetched { result: Ok(_), .. }),
            "expected Fetched Ok, got {event:?}"
        );
        assert!(
            self.factory.verify_whole(seed, pages, slot),
            "single-process TP2 restored bytes did not match expected rank slices for seed {seed}"
        );
    }

    fn close(mut self) {
        self.store.close().unwrap();
    }
}

fn start_tcp_manager() -> (Manager, String) {
    let mut manager = Manager::new();
    manager.config.memory = 16 << 20;
    manager.config.staging = 16 << 20;
    let listen = free_address();
    manager.config.listen = Some(listen);
    manager.config.listen_data = Some(free_address());
    manager.config.metrics = Some(free_address());
    manager.run();
    let listen = manager.config.listen.unwrap();
    (manager, listen.to_string())
}

#[test]
fn multi_process_and_single_process_instances_share_manager_spilled_records() {
    let Some(root) = test_directory("pooled", "cross-instance-spill") else {
        return;
    };
    let root = RootGuard(root);
    let (_manager, manager_addr) = start_tcp_manager();
    let rank_limit = record_bytes(&[local_geometry()]) + 4096;
    let whole_limit = record_bytes(&whole_geometry()) + 4096;

    // Direction 1: multi-process TP2 instance (2 OS processes over TCP) writes a record to its
    // sharded disk directories, spills it into the manager pool under disk pressure (unlinking
    // both ranks' local files), and exits. A single-process TP2 instance then restores that
    // record from Tier::Dram byte-exact on both ranks.
    let mut writer_span =
        SpanningInstance::start(root.0.join("span-writer"), &manager_addr, 0x10, rank_limit);
    writer_span.seed(11, [1, 2], 1);
    writer_span.store(1, 11, [1, 2], 1);
    writer_span.evict_gpu(11);
    writer_span.seed(12, [3, 4], 2);
    writer_span.spill(2, 12, 11, [3, 4], 2);
    writer_span.shutdown();

    let mut single = SingleProcessInstance::start(
        &root.0.join("single-peer"),
        &manager_addr,
        0x20,
        whole_limit,
    );
    single.fetch_and_verify(11, Tier::Dram, [10, 11], 3);

    // Direction 2: the single-process TP2 instance writes a distinct record, spills it into the
    // manager pool under disk pressure, and closes. A fresh multi-process TP2 instance (2 fresh
    // OS processes) then restores that record from Tier::Dram byte-exact on both rank processes.
    single.seed(21, [20, 21], 4);
    single.store(3, 21, [20, 21], 4);
    single.evict_gpu(21);
    single.seed(22, [22, 23], 5);
    single.spill(4, 22, 21, [22, 23], 5);
    single.close();

    let mut reader_span =
        SpanningInstance::start(root.0.join("span-reader"), &manager_addr, 0x30, rank_limit);
    reader_span.fetch_and_verify(21, "dram", [30, 31], 6);
    reader_span.shutdown();
}

#[test]
fn multi_process_and_single_process_instances_share_live_exports_both_ways() {
    let Some(root) = test_directory("pooled", "cross-instance-live") else {
        return;
    };
    let root = RootGuard(root);
    let (_manager, manager_addr) = start_tcp_manager();
    let generous_limit = 1 << 20;

    let mut spanning = SpanningInstance::start(
        root.0.join("span-live"),
        &manager_addr,
        0x40,
        generous_limit,
    );
    let mut single = SingleProcessInstance::start(
        &root.0.join("single-live"),
        &manager_addr,
        0x50,
        generous_limit,
    );

    // Direction 1: multi-process TP2 publishes seed 31; single-process TP2 restores it live
    // first from Tier::Gpu (asserting ExportRequested was actually served), then from Tier::Nvme
    // after GPU eviction clears seeded GPU memory on both rank processes.
    spanning.seed(31, [1, 2], 1);
    spanning.store(1, 31, [1, 2], 1);
    single.fetch_and_verify(31, Tier::Gpu, [10, 11], 2);
    assert_eq!(
        spanning.exports_served(31),
        1,
        "expected Tier::Gpu restore to trigger one ExportRequested on multi-process writer"
    );

    spanning.evict_gpu(31);
    assert!(
        !single.has_local_record(31),
        "single-process reader must not hold seed 31 on its own local disk before Tier::Nvme relay"
    );
    assert!(
        spanning.has_all_local_records(31),
        "multi-process writer must still hold seed 31 on all ranks' local sharded disks"
    );
    single.fetch_and_verify(31, Tier::Nvme, [12, 13], 3);
    assert_eq!(
        spanning.exports_served(31),
        1,
        "post-eviction Tier::Nvme restore must not trigger a GPU ExportRequested"
    );

    // Direction 2: single-process TP2 publishes seed 41; multi-process TP2 restores it live
    // first from Tier::Gpu (asserting ExportRequested was served), then from Tier::Nvme after
    // GPU eviction wipes single-process GPU memory.
    single.seed(41, [20, 21], 4);
    single.store(2, 41, [20, 21], 4);

    spanning.fetch_and_verify_while(41, "gpu", [30, 31], 5, || single.pump_exports());
    assert_eq!(
        single.exports_served(41),
        1,
        "expected Tier::Gpu restore to trigger one ExportRequested on single-process writer"
    );

    single.evict_gpu(41);
    assert!(
        !spanning.has_any_local_record(41),
        "multi-process reader must not hold seed 41 on its own local disk before Tier::Nvme relay"
    );
    assert!(
        single.has_local_record(41),
        "single-process writer must still hold seed 41 on local disk"
    );
    spanning.fetch_and_verify_while(41, "nvme", [32, 33], 6, || single.pump_exports());
    assert_eq!(
        single.exports_served(41),
        1,
        "post-eviction Tier::Nvme restore must not trigger a GPU ExportRequested"
    );

    single.close();
    spanning.shutdown();
}
