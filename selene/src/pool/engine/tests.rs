/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The client state machine, driven by scripted manager messages, a fake page
//! copier that executes its jobs when the test says so, and heap regions
//! standing in for the shared memory.

use crate::shared::Tier;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use tokio::sync::Notify;

use crate::{
    Direction, ExportChain, ExportId, ExportNode, Job, Layout, PageCopier, PageId, PrefixKey,
    Registration, Reply, Result, SharedCopier, StateSlotId, levels::Level, plan, record::checksum,
    testing::geometry,
};

use super::{
    super::{
        announce::{Announcer, IndexEntry},
        identity::{Geometry, RankPlanes, Scope},
        shared::{Command, FetchPart, PoolEvent, PoolFetch, PoolStatus, Shared},
        shm::{Region, Regions},
        types::{PoolCandidate, SourceRef},
        wire::{self, client_message::M as Out, server_message::M as In},
    },
    Engine, Settings,
};

pub(super) const PAGE: u64 = 8192;
pub(super) const ROW: u64 = 4096;
const MANAGER: u64 = 11;
const SESSION: u64 = 7;

// ---- fakes ------------------------------------------------------------------

#[derive(Default)]
pub(super) struct FakeCopier {
    codec_profile: Option<[u8; 32]>,
    layout: Option<Layout>,
    /// Device pages and rows by id.
    pub gpu_pages: HashMap<u32, Vec<u8>>,
    pub gpu_rows: HashMap<u32, Vec<u8>>,
    queued: VecDeque<Job>,
    ready: Vec<Reply>,
    pub submitted: Vec<Job>,
    pub fail_next: bool,
    pub reject: bool,
    pub stall: bool,
    pub active_elapsed: Option<Duration>,
}

impl FakeCopier {
    fn new() -> Self {
        let g = geometry(64, &[("k", 4096), ("v", 4096)], 4096);
        Self {
            layout: Some(Layout::new(&[g]).unwrap()),
            ..Self::default()
        }
    }

    /// Run every queued job against memory and make its reply available.
    pub fn complete_all(&mut self) {
        while let Some(job) = self.queued.pop_front() {
            let mut result = Ok(());
            if std::mem::take(&mut self.fail_next) {
                result = Err("injected failure".into());
            } else {
                for (page, address) in &job.pages {
                    let host = unsafe {
                        std::slice::from_raw_parts_mut(*address as *mut u8, PAGE as usize)
                    };
                    match job.direction {
                        Direction::In => {
                            self.gpu_pages.insert(page.0, host.to_vec());
                        }
                        Direction::Out => {
                            if let Some(bytes) = self.gpu_pages.get(&page.0) {
                                host.copy_from_slice(bytes);
                            }
                        }
                    }
                }
                if let Some((slot, ref addresses)) = job.row {
                    let address = addresses[0];
                    let host =
                        unsafe { std::slice::from_raw_parts_mut(address as *mut u8, ROW as usize) };
                    match job.direction {
                        Direction::In => {
                            self.gpu_rows.insert(slot.0, host.to_vec());
                        }
                        Direction::Out => {
                            if let Some(bytes) = self.gpu_rows.get(&slot.0) {
                                host.copy_from_slice(bytes);
                            }
                        }
                    }
                }
            }
            self.ready.push(Reply {
                id: job.id,
                window: job.window,
                direction: job.direction,
                result,
                bytes: 0,
                elapsed: Duration::ZERO,
                active_elapsed: self.active_elapsed,
            });
        }
    }

    pub fn queued(&self) -> usize {
        self.queued.len()
    }
}

impl PageCopier for FakeCopier {
    fn codec_profile(&self) -> Option<[u8; 32]> {
        self.codec_profile
    }
    fn layout(&self) -> &Layout {
        self.layout.as_ref().unwrap()
    }
    fn submit(&mut self, job: Job) -> Result<()> {
        if self.reject {
            return Err("rejected".into());
        }
        self.submitted.push(job.clone());
        self.queued.push_back(job);
        Ok(())
    }
    fn poll(&mut self, replies: &mut Vec<Reply>) {
        if !self.stall {
            replies.append(&mut self.ready);
        }
    }
    fn in_flight(&self) -> usize {
        self.queued.len() + self.ready.len()
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct NoRegistrar;
impl crate::HostRegistrar for NoRegistrar {
    fn register(&self, _: usize, _: usize, _: usize) -> Result<Box<dyn Registration>> {
        Err("not used".into())
    }
    fn map_split(&self, _: &[(usize, i32, usize)]) -> Result<Box<dyn crate::SplitMapping>> {
        Err("not used".into())
    }
}

// ---- the rig ----------------------------------------------------------------

pub(super) struct Rig {
    pub engine: Engine,
    pub copier: Arc<Mutex<FakeCopier>>,
    pub shared: Arc<Shared>,
    pub announce: Announcer,
    pub regions: Arc<Regions>,
    pub now: Instant,
    pub limits: wire::Limits,
}

pub(super) fn key(tokens: u64, salt: u8) -> PrefixKey {
    PrefixKey {
        consumed_tokens: tokens,
        digest: [salt; 16],
    }
}

fn settings(export_slots: u32) -> Arc<Settings> {
    Arc::new(Settings {
        pool_name: None,
        gpu_uuids: vec![[7; 16]],
        instance_id: [9; 16],
        nonce: [5; 16],
        scope: Scope {
            model_identity: [1; 32],
            layout_fingerprint: [2; 16],
            geometry: Geometry {
                page_tokens: 64,
                ranks: vec![RankPlanes {
                    plane_bytes: vec![4096, 4096],
                    row_bytes: 4096,
                }],
                page_record_bytes: PAGE,
                row_record_bytes: ROW,
            },
        },
        scope_id: [3; 32],
        export_slots,
        claim_slots: 2,
        context: 0,
        rank_secret: None,
    })
}

impl Rig {
    pub fn new() -> Self {
        let copier = Arc::new(Mutex::new(FakeCopier::new()));
        let shared_copier: SharedCopier = copier.clone();
        let wake = Arc::new(Notify::new());
        let shared = Shared::new(wake.clone());
        let announce = Announcer::new(wake);
        let engine = Engine::new(
            settings(2),
            shared.clone(),
            announce.clone(),
            shared_copier,
            Arc::new(NoRegistrar),
        );
        Rig {
            engine,
            copier,
            shared,
            announce,
            regions: Arc::new(Regions {
                arena: Region::heap(1 << 20),
                staging: Region::heap(1 << 20),
            }),
            now: Instant::now(),
            limits: super::super::limits::wire_defaults(),
        }
    }

    /// Open a session and complete the first snapshot: the pool is Ready.
    pub fn open(&mut self) -> Vec<wire::ClientMessage> {
        self.open_session(Some(self.regions.clone()))
    }

    pub fn open_session(&mut self, regions: Option<Arc<Regions>>) -> Vec<wire::ClientMessage> {
        let opened = wire::SessionOpened {
            codec: None,
            status: wire::OpenStatus::OpenOk as i32,
            session_incarnation: SESSION,
            scope_id: vec![3; 32],
            export_slots: 2,
            readiness: Some(wire::ReadinessInfo {
                state: wire::ReadinessState::Ready as i32,
            }),
        };
        self.engine
            .session_opened(MANAGER, &opened, self.limits, regions);
        let mut out = Vec::new();
        // Begin, every chunk and End.
        for _ in 0..8 {
            self.engine.pump(self.now);
            out.extend(self.engine.take_out());
        }
        assert!(out.iter().any(|m| matches!(m.m, Some(Out::ResyncBegin(_)))));
        self.send(In::ResyncAck(wire::ResyncAck {}));
        self.events();
        out
    }

    pub fn send(&mut self, m: In) -> Vec<wire::ClientMessage> {
        let message = wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(m),
        };
        let _ = self.engine.handle(self.now, message);
        self.engine.take_out()
    }

    pub fn tick(&mut self, after: Duration) -> Vec<wire::ClientMessage> {
        self.now += after;
        self.engine.tick(self.now);
        self.engine.take_out()
    }

    /// Let the copier finish its jobs and the engine collect the replies.
    pub fn drain_copies(&mut self) -> Vec<wire::ClientMessage> {
        self.copier.lock().unwrap().complete_all();
        self.engine.pump(self.now);
        self.engine.take_out()
    }

    pub fn events(&self) -> Vec<PoolEvent> {
        let mut events = Vec::new();
        self.shared.drain_events(&mut events);
        events
    }

    pub fn command(&mut self, command: Command) -> Vec<wire::ClientMessage> {
        self.engine.command(self.now, command);
        self.engine.pump(self.now);
        self.engine.take_out()
    }

    pub fn staging(&self, offset: u64, bytes: &[u8]) {
        self.regions
            .staging
            .bytes_mut(offset, bytes.len() as u64)
            .unwrap()
            .copy_from_slice(bytes);
    }
}

macro_rules! pick {
    ($out:expr, $variant:ident) => {
        $out.iter()
            .filter_map(|m| match &m.m {
                Some(Out::$variant(x)) => Some(x.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
}

pub(super) fn pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add(i as u8).wrapping_mul(7))
        .collect()
}

// ---- restore fixtures -------------------------------------------------------

pub(super) fn candidate(
    level: Level,
    source: u64,
    end: PrefixKey,
    nodes: &[(PrefixKey, usize)],
) -> PoolCandidate {
    PoolCandidate {
        plan: plan::Candidate {
            level,
            source: plan::SourceId(source),
            key: end,
            begin_tokens: 0,
            skip_pages: 0,
            nodes: nodes
                .iter()
                .map(|(key, tail_pages)| plan::ChainNode {
                    key: *key,
                    tail_pages: *tail_pages,
                })
                .collect(),
        },
        source: SourceRef {
            instance: vec![source as u8],
            session_incarnation: 1,
        },
        tier: Tier::Dram,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn part(
    candidate: PoolCandidate,
    begin: u64,
    pages: usize,
    dest_page: usize,
    row: bool,
    chain: &[PrefixKey],
    first_page: usize,
    dest: &[u32],
) -> FetchPart {
    FetchPart {
        part: plan::Part {
            level: candidate.plan.level,
            source: candidate.plan.source,
            begin_tokens: begin,
            end: candidate.plan.key,
            first_page,
            dest_page,
            pages,
            row,
            chain: chain.to_vec(),
        },
        slot: row.then_some(StateSlotId(9)),
        pages: dest.iter().map(|p| PageId(*p)).collect(),
        candidate,
    }
}

/// A one-part restore of three pages and the row: records of two and one pages.
pub(super) fn single_part() -> PoolFetch {
    let (n1, n2) = (key(128, 1), key(192, 2));
    let c = candidate(Level::HostDram, 1, n2, &[(n1, 2), (n2, 1)]);
    PoolFetch {
        id: 1,
        page_tokens: 64,
        part: part(c, 0, 3, 0, true, &[n1, n2], 0, &[10, 11, 12]),
    }
}

pub(super) fn records(fetch: &PoolFetch) -> Vec<wire::Record> {
    let part = &fetch.part;
    let nodes = &part.candidate.plan.nodes;
    part.part
        .chain
        .iter()
        .enumerate()
        .map(|(i, k)| wire::Record {
            packed: None,
            key: Some(super::super::codec::key_to(*k)),
            first_page: 0,
            pages: nodes[i].tail_pages as u32,
            row: i + 1 == nodes.len(),
        })
        .collect()
}

pub(super) fn window(
    index: u32,
    record: u32,
    first_page: u32,
    count: u32,
    row: bool,
    offset: u64,
) -> wire::WindowSpec {
    wire::WindowSpec {
        packed: None,
        index,
        region: wire::Region::Staging as i32,
        offset,
        length: u64::from(count) * PAGE + if row { ROW } else { 0 },
        record,
        first_page,
        page_count: count,
        row,
    }
}

/// Fill the staging region for a window and return the manager's WindowReady.
fn ready(rig: &Rig, claim: u64, spec: wire::WindowSpec, seed: u8) -> wire::WindowReady {
    let bytes = pattern(seed, spec.length as usize);
    rig.staging(spec.offset, &bytes);
    let pages = (0..spec.page_count as usize)
        .map(|i| checksum(&bytes[i * PAGE as usize..(i + 1) * PAGE as usize]))
        .collect();
    let row = spec
        .row
        .then(|| checksum(&bytes[spec.page_count as usize * PAGE as usize..]));
    wire::WindowReady {
        claim_id: claim,
        window: Some(spec),
        page_xxh3: pages,
        row_xxh3: row.unwrap_or(0),
        has_row: row.is_some(),
        ..Default::default()
    }
}

fn granted(claim: u64, fetch: &PoolFetch) -> In {
    In::ClaimGranted(wire::ClaimGranted {
        claim_id: claim,
        records: records(fetch),
        total_pages: fetch.part.part.pages as u64,
        row: fetch.part.part.row,
        channel: None,
        window_credits: 2,
        retained: true,
        ..Default::default()
    })
}

pub(super) fn terminal(
    claim: u64,
    state: wire::ClaimState,
    reason: wire::ClaimReason,
    fence: bool,
) -> In {
    In::ClaimTerminal(wire::ClaimTerminal {
        claim_id: claim,
        state: state as i32,
        reason: reason as i32,
        fence_required: fence,
    })
}

pub(super) fn fetched(events: &[PoolEvent]) -> Vec<(u64, std::result::Result<u64, String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            PoolEvent::Fetched { id, result, .. } => Some((
                *id,
                result.as_ref().map(|b| *b).map_err(|f| f.error.to_string()),
            )),
            _ => None,
        })
        .collect()
}

// ---- index ------------------------------------------------------------------

#[test]
fn the_session_opens_with_a_snapshot_and_becomes_ready_when_it_installs() {
    let mut rig = Rig::new();
    rig.announce.saved(IndexEntry {
        key: key(64, 1),
        parent: None,
        bucket: [0; 16],
        tail_pages: 1,
        row: true,
        tier: Tier::Dram,
        bytes: PAGE,
        packed: false,
        required_profiles: Vec::new(),
    });
    let out = rig.open_session(Some(rig.regions.clone()));
    let begin = pick!(out, ResyncBegin);
    let chunks = pick!(out, ResyncChunk);
    let end = pick!(out, ResyncEnd);
    assert_eq!((begin.len(), chunks.len(), end.len()), (1, 1, 1));
    assert_eq!(chunks[0].entries.len(), 1);
    assert_eq!(rig.shared.status(), PoolStatus::Ready);
}

#[test]
fn notices_follow_the_snapshot_in_order_and_the_manager_not_ready_stops_lookups_only() {
    let mut rig = Rig::new();
    rig.open();
    for n in 1..=3u64 {
        rig.announce.saved(IndexEntry {
            key: key(n * 64, n as u8),
            parent: None,
            bucket: [0; 16],
            tail_pages: 1,
            row: true,
            tier: Tier::Gpu,
            bytes: PAGE,
            packed: false,
            required_profiles: Vec::new(),
        });
    }
    rig.engine.pump(rig.now);
    let out = rig.engine.take_out();
    let batches = pick!(out, Notices);
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].notices.len(), 3);
    rig.send(In::Readiness(wire::ReadinessInfo {
        state: wire::ReadinessState::Draining as i32,
    }));
    assert_eq!(rig.shared.status(), PoolStatus::NotReady);
    rig.announce.saved(IndexEntry {
        key: key(999, 9),
        parent: None,
        bucket: [0; 16],
        tail_pages: 1,
        row: true,
        tier: Tier::Gpu,
        bytes: PAGE,
        packed: false,
        required_profiles: Vec::new(),
    });
    rig.engine.pump(rig.now);
    assert_eq!(
        pick!(rig.engine.take_out(), Notices)[0].notices.len(),
        1,
        "notices still flow"
    );
}

#[test]
fn a_resync_request_from_the_manager_takes_a_new_snapshot() {
    let mut rig = Rig::new();
    rig.open();
    rig.announce.saved(IndexEntry {
        key: key(64, 1),
        parent: None,
        bucket: [0; 16],
        tail_pages: 1,
        row: true,
        tier: Tier::Gpu,
        bytes: PAGE,
        packed: false,
        required_profiles: Vec::new(),
    });
    rig.engine.pump(rig.now);
    rig.engine.take_out();
    let mut out = rig.send(In::ResyncRequired(wire::ResyncRequired {
        reason: wire::ResyncReason::ResyncStateLost as i32,
    }));
    for _ in 0..4 {
        rig.engine.pump(rig.now);
        out.extend(rig.engine.take_out());
    }
    let begin = pick!(out, ResyncBegin);
    assert_eq!(begin.len(), 1);
    assert_eq!(pick!(out, ResyncChunk)[0].entries.len(), 1);
    assert_eq!(rig.shared.status(), PoolStatus::Connecting);
    rig.send(In::ResyncAck(wire::ResyncAck {}));
    assert_eq!(rig.shared.status(), PoolStatus::Ready);
}

// ---- lookup -----------------------------------------------------------------

#[test]
fn a_lookup_that_times_out_is_cancelled_ends_without_candidates_and_pauses_new_ones() {
    let mut rig = Rig::new();
    rig.open();
    let ticket = rig
        .shared
        .begin_lookup(rig.now, vec![key(0, 0), key(64, 1)], 128, 0);
    let commands = rig.shared.take_commands();
    let out = rig.command(commands.into_iter().next().unwrap());
    assert_eq!(pick!(out, Lookup).len(), 1);
    let out = rig.tick(super::LOOKUP_TIMEOUT + Duration::from_millis(1));
    assert_eq!(pick!(out, LookupCancel).len(), 1);
    assert!(matches!(ticket.state(), crate::pool::LookupState::None));
    let again = rig
        .shared
        .begin_lookup(rig.now, vec![key(0, 0), key(64, 2)], 128, 0);
    assert!(
        matches!(again.state(), crate::pool::LookupState::None),
        "no retry storm"
    );
}

#[test]
fn lookup_replies_reach_only_their_ticket_and_refusals_pause_new_lookups() {
    let mut rig = Rig::new();
    rig.open();
    let t1 = rig
        .shared
        .begin_lookup(rig.now, vec![key(0, 0), key(64, 1)], 128, 0);
    let t2 = rig
        .shared
        .begin_lookup(rig.now, vec![key(0, 0), key(64, 1)], 128, 0);
    let mut commands = rig.shared.take_commands();
    assert_eq!(commands.len(), 2);
    let Command::Lookup(sent) = commands.remove(0) else {
        panic!()
    };
    let id = sent.id;
    rig.command(Command::Lookup(sent));
    rig.command(commands.remove(0));
    let candidate = wire::Candidate {
        level: wire::Level::HostDram as i32,
        tier: wire::Tier::Dram as i32,
        source: Some(wire::SourceRef {
            instance_id: vec![1],
            session_incarnation: 3,
        }),
        key: Some(super::super::codec::key_to(key(64, 1))),
        begin_tokens: 0,
        pages: 1,
        bytes: PAGE,
        row: true,
        nodes: vec![wire::ChainNode {
            key: Some(super::super::codec::key_to(key(64, 1))),
            tail_pages: 1,
            row: true,
        }],
        skip_pages: 0,
    };
    let mut malformed = candidate.clone();
    malformed.key = Some(wire::PrefixKey {
        consumed_tokens: 64,
        digest: vec![1, 2],
    });
    rig.send(In::LookupReply(wire::LookupReply {
        lookup_id: id,
        status: wire::LookupStatus::LookupOk as i32,
        candidates: vec![malformed, candidate],
        retry_after_ms: 0,
    }));
    match t1.state() {
        crate::pool::LookupState::Ready(answer) => assert_eq!(answer.candidates.len(), 1),
        other => panic!("{other:?}"),
    }
    assert!(matches!(t2.state(), crate::pool::LookupState::Pending));
    drop(t2);
    for command in rig.shared.take_commands() {
        rig.command(command);
    }
    let t3 = rig
        .shared
        .begin_lookup(rig.now, vec![key(0, 0), key(128, 4)], 256, 0);
    let Command::Lookup(sent) = rig.shared.take_commands().remove(0) else {
        panic!()
    };
    let id = sent.id;
    rig.command(Command::Lookup(sent));
    rig.send(In::LookupReply(wire::LookupReply {
        lookup_id: id,
        status: wire::LookupStatus::LookupNotReady as i32,
        candidates: Vec::new(),
        retry_after_ms: 500,
    }));
    assert!(matches!(t3.state(), crate::pool::LookupState::None));
    let paused = rig
        .shared
        .begin_lookup(rig.now, vec![key(0, 0), key(192, 5)], 256, 0);
    assert!(matches!(paused.state(), crate::pool::LookupState::None));
}

// ---- claims -----------------------------------------------------------------

/// Start the single-part restore and grant it; returns the claim id.
fn granted_single(rig: &mut Rig) -> (PoolFetch, u64) {
    let fetch = single_part();
    let out = rig.command(Command::Fetch(fetch.clone()));
    let claims = pick!(out, Claim);
    assert_eq!(claims.len(), 1);
    let claim = claims[0].claim_id;
    assert_eq!(claims[0].begin_tokens, 0);
    assert!(claims[0].want_row);
    assert_eq!(claims[0].mode, wire::CopyMode::SharedWindows as i32);
    rig.send(granted(claim, &fetch));
    (fetch, claim)
}

fn windows_for(rig: &mut Rig, claim: u64) -> Vec<wire::ClientMessage> {
    let w0 = ready(rig, claim, window(0, 0, 0, 2, false, 0), 1);
    let w1 = ready(rig, claim, window(1, 1, 0, 1, true, 2 * PAGE), 2);
    let mut out = rig.send(In::WindowReady(w0));
    out.extend(rig.send(In::WindowReady(w1)));
    out
}

#[test]
fn a_restore_copies_every_window_releases_after_the_drain_and_reports_after_the_terminal() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    let out = windows_for(&mut rig, claim);
    assert!(
        pick!(out, WindowReleased).is_empty(),
        "nothing is returned before its copy drained"
    );
    assert!(pick!(out, CopyResult).is_empty());
    let jobs = rig.copier.lock().unwrap().submitted.clone();
    assert_eq!(jobs.len(), 2);
    assert!(jobs.iter().all(|j| j.direction == Direction::In));
    assert_eq!(
        jobs[0].pages.iter().map(|(p, _)| p.0).collect::<Vec<_>>(),
        [10, 11]
    );
    assert_eq!(
        jobs[1].pages.iter().map(|(p, _)| p.0).collect::<Vec<_>>(),
        [12]
    );
    assert_eq!(
        jobs[1].row.clone().map(|(slot, _)| slot),
        Some(StateSlotId(9))
    );
    let out = rig.drain_copies();
    let released = pick!(out, WindowReleased);
    assert_eq!(released.iter().map(|r| r.index).collect::<Vec<_>>(), [0, 1]);
    let verdict = pick!(out, CopyResult);
    assert_eq!(verdict.len(), 1);
    assert_eq!(verdict[0].outcome, wire::CopyOutcome::CopyOk as i32);
    assert!(
        fetched(&rig.events()).is_empty(),
        "COPIED is the manager's word"
    );
    {
        let copier = rig.copier.lock().unwrap();
        let sent = pattern(1, 2 * PAGE as usize);
        assert_eq!(copier.gpu_pages[&10], sent[..PAGE as usize]);
        assert_eq!(copier.gpu_pages[&11], sent[PAGE as usize..]);
        assert_eq!(
            copier.gpu_pages[&12],
            pattern(2, (PAGE + ROW) as usize)[..PAGE as usize]
        );
        assert_eq!(
            copier.gpu_rows[&9],
            pattern(2, (PAGE + ROW) as usize)[PAGE as usize..]
        );
    }
    rig.send(terminal(
        claim,
        wire::ClaimState::Copied,
        wire::ClaimReason::ReasonNone,
        true,
    ));
    let events = rig.events();
    assert_eq!(fetched(&events), [(1, Ok(3 * PAGE + ROW))]);
}

#[test]
fn records_that_do_not_match_the_plan_are_abandoned_after_nothing_was_copied() {
    let mut rig = Rig::new();
    rig.open();
    let fetch = single_part();
    let claim = pick!(rig.command(Command::Fetch(fetch.clone())), Claim)[0].claim_id;
    let mut wrong = records(&fetch);
    wrong[0].key = Some(super::super::codec::key_to(key(128, 99)));
    let out = rig.send(In::ClaimGranted(wire::ClaimGranted {
        claim_id: claim,
        records: wrong,
        total_pages: 3,
        row: true,
        channel: None,
        window_credits: 2,
        retained: true,
        ..Default::default()
    }));
    let verdict = pick!(out, CopyResult);
    assert_eq!(verdict[0].outcome, wire::CopyOutcome::CopyAbandoned as i32);
    assert!(rig.copier.lock().unwrap().submitted.is_empty());
    let events = rig.events();
    assert_eq!(fetched(&events).len(), 1);
    assert!(fetched(&events)[0].1.is_err());
}

#[test]
fn a_changed_packed_manifest_is_rejected_before_the_first_decode_job() {
    for corrupt in [false, true] {
        let mut rig = Rig::new();
        rig.open();
        rig.engine.sess.as_mut().unwrap().codec =
            Some(crate::codec_copy::reader_caps(Some([3; 32])));
        let fetch = single_part();
        let begun = rig.command(Command::Fetch(fetch.clone()));
        let claim = pick!(begun, Claim)[0].claim_id;
        let In::ClaimGranted(mut g) = granted(claim, &fetch) else {
            unreachable!()
        };
        let bytes = vec![17; 15];
        let units = (0..2)
            .map(|logical_index| wire::PackedUnit {
                logical_index,
                original_length: PAGE,
                stored_length: 15,
                representation: 1,
                profile: vec![3; 32],
                stored_crc: crate::shared::packed::crc32(&bytes),
                ..Default::default()
            })
            .collect::<Vec<_>>();
        g.records[0].packed = Some(wire::PackedOffer {
            first_page: 0,
            units: units.clone(),
        });
        let out = rig.send(In::ClaimGranted(g));
        assert!(
            pick!(out, CopyResult).is_empty(),
            "the pinned selection must be accepted"
        );
        let wire_bytes = bytes.repeat(2);
        let mut units = units;
        if corrupt {
            units[1].stored_crc ^= 1;
        }
        rig.staging(0, &wire_bytes);
        let mut spec = window(0, 0, 0, 2, false, 0);
        spec.packed = Some(wire::PackedWindow { units });
        spec.length = wire_bytes.len() as u64;
        let out = rig.send(In::WindowReady(wire::WindowReady {
            claim_id: claim,
            window: Some(spec),
            ..Default::default()
        }));
        if corrupt {
            assert_eq!(
                pick!(out, CopyResult)[0].outcome,
                wire::CopyOutcome::CopyErrorOutcome as i32
            );
            assert!(rig.copier.lock().unwrap().submitted.is_empty());
            assert!(pick!(out, WindowReleased).is_empty());
        } else {
            assert!(pick!(out, CopyResult).is_empty());
            assert!(rig.copier.lock().unwrap().submitted[0].codec.is_some());
        }
    }
}

#[test]
fn a_corrupt_window_is_never_copied_and_the_restore_fails_with_a_checksum_verdict() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    let mut w0 = ready(&rig, claim, window(0, 0, 0, 2, false, 0), 1);
    // Corrupt the persisted bytes after the source computed its checksums.
    rig.regions.staging.bytes_mut(5, 1).unwrap()[0] ^= 0xff;
    let out = rig.send(In::WindowReady(std::mem::take(&mut w0)));
    assert_eq!(
        pick!(out, WindowReleased).len(),
        1,
        "an uncopied window goes straight back"
    );
    let verdict = pick!(out, CopyResult);
    assert_eq!(verdict[0].outcome, wire::CopyOutcome::CopyChecksum as i32);
    assert!(rig.copier.lock().unwrap().submitted.is_empty());
    let events = rig.events();
    assert!(fetched(&events)[0].1.is_err());
    // The manager's terminal needs a fence only; nothing was in flight.
    let out = rig.send(terminal(
        claim,
        wire::ClaimState::Failed,
        wire::ClaimReason::Checksum,
        true,
    ));
    assert_eq!(
        pick!(out, FenceAck)[0].outcome,
        wire::FenceOutcome::Drained as i32
    );
}

#[test]
fn a_failure_with_a_copy_in_flight_reports_and_fences_only_after_it_drains() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    windows_for(&mut rig, claim);
    assert_eq!(rig.copier.lock().unwrap().queued(), 2);
    // The manager gives up while both copies run.
    let out = rig.send(terminal(
        claim,
        wire::ClaimState::Failed,
        wire::ClaimReason::Deadline,
        true,
    ));
    assert!(
        pick!(out, FenceAck).is_empty(),
        "no fence while copies read the windows"
    );
    assert!(pick!(out, CopyResult).is_empty());
    assert!(
        fetched(&rig.events()).is_empty(),
        "the destination pages are still being written"
    );
    let out = rig.drain_copies();
    assert_eq!(
        pick!(out, FenceAck)[0].outcome,
        wire::FenceOutcome::Drained as i32
    );
    assert_eq!(pick!(out, WindowReleased).len(), 2);
    let events = rig.events();
    assert!(fetched(&events)[0].1.is_err());
}

#[test]
fn a_late_grant_is_never_used_and_its_terminal_is_fenced_at_once() {
    let mut rig = Rig::new();
    rig.open();
    let fetch = single_part();
    // A claim this client does not hold (never heard of, or restarted).
    let out = rig.send(granted(77, &fetch));
    assert!(out.is_empty());
    let w = ready(&rig, 77, window(0, 0, 0, 2, false, 0), 1);
    assert!(rig.send(In::WindowReady(w)).is_empty());
    assert!(rig.copier.lock().unwrap().submitted.is_empty());
    let out = rig.send(terminal(
        77,
        wire::ClaimState::Failed,
        wire::ClaimReason::Cancelled,
        true,
    ));
    assert_eq!(pick!(out, FenceAck).len(), 1);
    // Released before the grant arrived.
    let claim = pick!(rig.command(Command::Fetch(fetch.clone())), Claim)[0].claim_id;
    let out = rig.tick(super::RESTORE_DEADLINE + Duration::from_secs(1));
    assert_eq!(pick!(out, ClaimRelease)[0].claim_id, claim);
    assert!(
        rig.send(granted(claim, &fetch)).is_empty(),
        "the late grant is ignored"
    );
    let out = rig.send(terminal(
        claim,
        wire::ClaimState::Failed,
        wire::ClaimReason::Cancelled,
        true,
    ));
    assert_eq!(pick!(out, FenceAck).len(), 1);
    assert!(rig.copier.lock().unwrap().submitted.is_empty());
    assert!(fetched(&rig.events())[0].1.is_err());
}

#[test]
fn coverage_must_be_exact_before_a_copy_ok_is_sent() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    // Only the first window, released: not complete.
    let w0 = ready(&rig, claim, window(0, 0, 0, 2, false, 0), 1);
    rig.send(In::WindowReady(w0));
    let out = rig.drain_copies();
    assert_eq!(pick!(out, WindowReleased).len(), 1);
    assert!(
        pick!(out, CopyResult).is_empty(),
        "later windows are still to come"
    );
    // A duplicate ordinal is a protocol error: COPY_ERROR, not COPIED.
    let dup = ready(&rig, claim, window(0, 1, 0, 1, true, 2 * PAGE), 2);
    let out = rig.send(In::WindowReady(dup));
    assert_eq!(
        pick!(out, CopyResult)[0].outcome,
        wire::CopyOutcome::CopyErrorOutcome as i32
    );
}

#[test]
fn a_claim_whose_row_has_not_arrived_is_not_covered_until_its_window_does() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    let w0 = ready(&rig, claim, window(0, 0, 0, 2, false, 0), 1);
    rig.send(In::WindowReady(w0));
    // The pages are all in, without the row: the claim is not covered yet.
    let w1 = ready(&rig, claim, window(1, 1, 0, 1, false, 2 * PAGE), 2);
    rig.send(In::WindowReady(w1));
    let out = rig.drain_copies();
    assert!(
        pick!(out, CopyResult).is_empty(),
        "the row is still to come, so the claim is not covered"
    );
    // The row may follow in a window of its own, which completes the record.
    let w2 = ready(&rig, claim, window(2, 1, 1, 0, true, 3 * PAGE), 3);
    rig.send(In::WindowReady(w2));
    let out = rig.drain_copies();
    assert_eq!(
        pick!(out, CopyResult)[0].outcome,
        wire::CopyOutcome::CopyOk as i32
    );
}

#[test]
fn a_window_that_repeats_a_page_is_not_a_row_of_its_own() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    for spec in [
        window(0, 0, 0, 2, false, 0),
        window(1, 1, 0, 1, false, 2 * PAGE),
    ] {
        let ready = ready(&rig, claim, spec, 1);
        rig.send(In::WindowReady(ready));
    }
    let wrong = ready(&rig, claim, window(2, 1, 0, 1, true, 3 * PAGE), 3);
    rig.send(In::WindowReady(wrong));
    let out = rig.drain_copies();
    assert_eq!(
        pick!(out, CopyResult)[0].outcome,
        wire::CopyOutcome::CopyErrorOutcome as i32
    );
}

#[test]
fn goodbye_is_quiesced_only_when_nothing_is_left_to_drain() {
    let mut rig = Rig::new();
    rig.open();
    rig.engine.goodbye();
    let out = rig.engine.take_out();
    assert!(pick!(out, Goodbye)[0].quiesced);
    let (_, claim) = granted_single(&mut rig);
    windows_for(&mut rig, claim);
    rig.copier.lock().unwrap().stall = true;
    rig.engine.goodbye();
    let out = rig.engine.take_out();
    assert!(
        !pick!(out, Goodbye)[0].quiesced,
        "copies still read the windows"
    );
}

// ---- loss -------------------------------------------------------------------

#[test]
fn losing_the_session_mid_copy_drains_before_failing_and_owes_the_fence_to_the_next_session() {
    let mut rig = Rig::new();
    rig.open();
    let (_, claim) = granted_single(&mut rig);
    windows_for(&mut rig, claim);
    rig.engine.session_lost(rig.now);
    assert!(!rig.engine.quiet(), "copies still read the regions");
    assert!(fetched(&rig.events()).is_empty());
    assert_eq!(rig.shared.status(), PoolStatus::Local);
    rig.copier.lock().unwrap().complete_all();
    rig.engine.tick(rig.now);
    assert!(rig.engine.quiet());
    let events = rig.events();
    assert!(fetched(&events)[0].1.is_err());
    // The next session receives the acknowledgment the old one could not.
    let out = rig.open_session(Some(rig.regions.clone()));
    let acks = pick!(out, FenceAck);
    assert_eq!(acks.len(), 1);
    assert_eq!(acks[0].outcome, wire::FenceOutcome::Drained as i32);
}

#[test]
fn a_fetch_is_refused_with_one_failed_event_when_the_pool_is_not_ready() {
    let mut rig = Rig::new();
    let out = rig.command(Command::Fetch(single_part()));
    assert!(out.is_empty());
    assert_eq!(fetched(&rig.events()).len(), 1);
}

#[test]
fn restores_beyond_the_claim_slots_wait_for_a_slot_instead_of_being_refused() {
    let mut rig = Rig::new();
    rig.open();
    let mut started = Vec::new();
    for id in 1..=3 {
        let mut fetch = single_part();
        fetch.id = id;
        let out = rig.command(Command::Fetch(fetch.clone()));
        started.push((fetch, pick!(out, Claim)));
    }
    assert_eq!(started[0].1.len(), 1);
    assert_eq!(started[1].1.len(), 1);
    assert!(
        started[2].1.is_empty(),
        "two slots are taken: the third waits"
    );
    assert!(fetched(&rig.events()).is_empty(), "waiting is not failing");
    // The first restore ends and the third takes its slot.
    let claim = started[0].1[0].claim_id;
    rig.send(granted(claim, &started[0].0));
    windows_for(&mut rig, claim);
    rig.drain_copies();
    let out = rig.send(terminal(
        claim,
        wire::ClaimState::Copied,
        wire::ClaimReason::ReasonNone,
        true,
    ));
    assert_eq!(
        pick!(out, Claim).len(),
        1,
        "the waiting restore claims the freed slot"
    );
}

#[test]
fn a_large_slow_restore_and_its_queued_successor_outlive_the_setup_allowance() {
    let mut rig = Rig::new();
    rig.open();
    let pages = 8192u32;
    let end = key(u64::from(pages) * 64, 3);
    let source = candidate(Level::HostNvme, 1, end, &[(end, pages as usize)]);
    let dest: Vec<_> = (0..pages).collect();
    let mut fetch = PoolFetch {
        id: 1,
        page_tokens: 64,
        part: part(source, 0, pages as usize, 0, true, &[end], 0, &dest),
    };
    let out = rig.command(Command::Fetch(fetch.clone()));
    let claim = pick!(out, Claim)[0].claim_id;
    rig.send(granted(claim, &fetch));
    for id in 2..=3 {
        fetch.id = id;
        let out = rig.command(Command::Fetch(fetch.clone()));
        assert_eq!(pick!(out, Claim).len(), usize::from(id == 2));
    }
    for first in (0..pages).step_by(64) {
        rig.tick(Duration::from_millis(120));
        let spec = window(first / 64, 0, first, 64, first + 64 == pages, 0);
        let message = ready(&rig, claim, spec, 17);
        rig.send(In::WindowReady(message));
        rig.drain_copies();
        assert!(fetched(&rig.events()).is_empty());
    }
    let out = rig.send(terminal(
        claim,
        wire::ClaimState::Copied,
        wire::ClaimReason::ReasonNone,
        true,
    ));
    assert_eq!(
        pick!(out, Claim).len(),
        1,
        "the queued restore still claims"
    );
    let events = rig.events();
    let results = fetched(&events);
    assert_eq!(results.len(), 1);
    assert!(results[0].1.is_ok());
    let copier = rig.copier.lock().unwrap();
    assert_eq!(copier.gpu_pages.len(), pages as usize);
    assert_eq!(copier.gpu_pages[&0], pattern(17, PAGE as usize));
    assert_eq!(copier.gpu_pages[&(pages - 1)], pattern(17, PAGE as usize));
    assert_eq!(copier.gpu_rows[&9], pattern(17, ROW as usize));
}

#[test]
fn a_claim_refused_because_the_regions_are_held_is_retried_not_failed() {
    let mut rig = Rig::new();
    rig.open();
    let fetch = single_part();
    let out = rig.command(Command::Fetch(fetch.clone()));
    let first = pick!(out, Claim)[0].claim_id;
    let out = rig.send(terminal(
        first,
        wire::ClaimState::Failed,
        wire::ClaimReason::RegionsHeld,
        false,
    ));
    assert!(pick!(out, Claim).is_empty(), "not at once");
    assert!(
        fetched(&rig.events()).is_empty(),
        "a held refusal does not fail the restore"
    );
    // The first tick starts the wait; the claim is made again when it is over.
    assert!(pick!(rig.tick(Duration::from_millis(1)), Claim).is_empty());
    assert!(pick!(rig.tick(Duration::from_millis(100)), Claim).is_empty());
    let again = pick!(rig.tick(Duration::from_millis(300)), Claim);
    assert_eq!(again.len(), 1, "it claims again inside its deadline");
    assert_ne!(again[0].claim_id, first);
    // Refused again and again, it gives up when the restore's own deadline passes.
    let second = again[0].claim_id;
    rig.send(terminal(
        second,
        wire::ClaimState::Failed,
        wire::ClaimReason::RegionsHeld,
        false,
    ));
    rig.tick(super::RESTORE_DEADLINE + Duration::from_secs(1));
    let events = rig.events();
    let results = fetched(&events);
    assert_eq!(results.len(), 1);
    assert!(results[0].1.is_err());
}

#[test]
fn a_busy_source_retries_until_the_scaled_restore_deadline() {
    let mut rig = Rig::new();
    rig.open();
    let fetch = single_part();
    let bytes = fetch.part.part.pages as u64 * PAGE + ROW;
    let deadline = super::super::transfer_timeout(super::RESTORE_DEADLINE, bytes);
    let out = rig.command(Command::Fetch(fetch));
    let mut claim = pick!(out, Claim)[0].claim_id;
    // Repeated refusals never reset the restore's original deadline.
    let started = rig.now;
    while rig.now - started < deadline - Duration::from_millis(500) {
        let out = rig.send(terminal(
            claim,
            wire::ClaimState::Failed,
            wire::ClaimReason::SourceLimit,
            false,
        ));
        assert!(pick!(out, Claim).is_empty());
        assert!(fetched(&rig.events()).is_empty());
        assert!(pick!(rig.tick(Duration::from_millis(1)), Claim).is_empty());
        let again = pick!(rig.tick(Duration::from_millis(300)), Claim);
        assert_eq!(again.len(), 1);
        assert_ne!(again[0].claim_id, claim);
        claim = again[0].claim_id;
    }
    rig.send(terminal(
        claim,
        wire::ClaimState::Failed,
        wire::ClaimReason::SourceLimit,
        false,
    ));
    let remaining = deadline - (rig.now - started);
    assert!(pick!(rig.tick(remaining - Duration::from_millis(1)), Claim).is_empty());
    assert!(fetched(&rig.events()).is_empty());
    assert!(pick!(rig.tick(Duration::from_millis(1)), Claim).is_empty());
    let events = rig.events();
    let results = fetched(&events);
    assert_eq!(results.len(), 1);
    assert!(results[0].1.is_err());
    assert!(rig.engine.requester.is_empty());
}

#[test]
fn a_refusal_for_missing_headroom_reaches_the_store_as_no_headroom() {
    let mut rig = Rig::new();
    rig.open();
    let fetch = single_part();
    let source = (fetch.part.candidate.source.clone(), fetch.part.candidate.tier);
    let claim = pick!(rig.command(Command::Fetch(fetch)), Claim)[0].claim_id;
    rig.send(terminal(
        claim,
        wire::ClaimState::Failed,
        wire::ClaimReason::NoHeadroom,
        false,
    ));
    let events = rig.events();
    assert_eq!(events.len(), 1);
    let PoolEvent::Fetched {
        id,
        result: Err(failure),
        ..
    } = &events[0] else {
        panic!("expected a failed restore");
    };
    assert_eq!(*id, 1);
    assert_eq!(failure.source.as_ref(), Some(&source));
    assert!(failure.no_headroom, "the source lacked headroom");
    assert!(rig.engine.requester.is_empty());
}

// ---- exports ----------------------------------------------------------------

pub(super) fn export_request(id: u64, reserved: u64) -> In {
    In::ExportRequest(wire::ExportRequest {
        export_id: id,
        claim_id: 1,
        tier: wire::Tier::Gpu as i32,
        key: Some(super::super::codec::key_to(key(192, 2))),
        begin_tokens: 0,
        want_row: true,
        pin_deadline_ms: 250,
        session_incarnation: SESSION,
        reserved_bytes: reserved,
        channel: None,
        ..Default::default()
    })
}

pub(super) fn chain() -> ExportChain {
    ExportChain {
        nodes: vec![
            ExportNode {
                key: key(128, 1),
                pages: vec![PageId(20), PageId(21)],
            },
            ExportNode {
                key: key(192, 2),
                pages: vec![PageId(22)],
            },
        ],
        skip_pages: 0,
        row: Some(StateSlotId(5)),
    }
}

pub(super) fn gpu_with_chain(rig: &Rig) {
    let mut copier = rig.copier.lock().unwrap();
    for p in 20..23u32 {
        copier.gpu_pages.insert(p, pattern(p as u8, PAGE as usize));
    }
    copier.gpu_rows.insert(5, pattern(77, ROW as usize));
}

fn pinned_export(rig: &mut Rig) -> u64 {
    gpu_with_chain(rig);
    rig.send(export_request(40, 3 * PAGE + ROW));
    let events = rig.events();
    assert!(
        matches!(&events[..], [PoolEvent::Export(r)] if r.export == ExportId(40) && r.reserved_bytes == 3 * PAGE + ROW)
    );
    let out = rig.command(Command::ExportPinned {
        export: ExportId(40),
        chain: chain(),
    });
    let ack = pick!(out, PinAck);
    assert_eq!(ack[0].result, wire::PinResult::Pinned as i32);
    assert_eq!(
        (ack[0].total_pages, ack[0].row, ack[0].records.len()),
        (3, true, 2)
    );
    assert_eq!(
        ack[0].records[1].key,
        Some(super::super::codec::key_to(key(192, 2)))
    );
    40
}

fn fill_all(id: u64) -> In {
    In::ExportFill(wire::ExportFill {
        export_id: id,
        windows: vec![
            window(0, 0, 0, 2, false, 0),
            window(1, 1, 0, 1, true, 2 * PAGE),
        ],
    })
}

#[test]
fn a_gpu_export_fills_windows_by_d2h_reports_hashes_after_the_drain_and_releases_the_pin_once() {
    let mut rig = Rig::new();
    rig.open();
    let id = pinned_export(&mut rig);
    let out = rig.send(fill_all(id));
    assert!(
        pick!(out, WindowFilled).is_empty(),
        "nothing is reported before the copy drained"
    );
    assert!(
        rig.copier
            .lock()
            .unwrap()
            .submitted
            .iter()
            .all(|j| j.direction == Direction::Out)
    );
    let out = rig.drain_copies();
    let filled = pick!(out, WindowFilled);
    assert_eq!(filled.len(), 2);
    assert!(
        filled
            .iter()
            .all(|f| f.status == wire::FillStatus::FillOk as i32)
    );
    let bytes = rig.regions.staging.bytes(0, 2 * PAGE).unwrap();
    assert_eq!(filled[0].page_xxh3[0], checksum(&bytes[..PAGE as usize]));
    assert_eq!(bytes[..PAGE as usize], pattern(20, PAGE as usize)[..]);
    assert!(filled[1].has_row);
    assert_eq!(filled[1].row_xxh3, checksum(&pattern(77, ROW as usize)));
    let ends = pick!(out, ExportEnd);
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].status, wire::ExportEndStatus::ExportComplete as i32);
    assert_eq!(ends[0].fence, wire::FenceOutcome::Drained as i32);
    let released: Vec<_> = rig
        .events()
        .into_iter()
        .filter(|e| matches!(e, PoolEvent::ExportEnded { .. }))
        .collect();
    assert_eq!(released.len(), 1);
    // A duplicate cancel afterwards is answered, and releases nothing more.
    let out = rig.send(In::ExportCancel(wire::ExportCancel {
        export_id: id,
        reason: 0,
    }));
    assert_eq!(
        pick!(out, ExportEnd)[0].fence,
        wire::FenceOutcome::Drained as i32
    );
    assert!(rig.events().is_empty());
}

#[test]
fn a_cancel_with_the_copy_in_flight_waits_for_the_drain_before_the_pin_is_released() {
    let mut rig = Rig::new();
    rig.open();
    let id = pinned_export(&mut rig);
    rig.send(fill_all(id));
    let out = rig.send(In::ExportCancel(wire::ExportCancel {
        export_id: id,
        reason: 0,
    }));
    assert!(pick!(out, ExportEnd).is_empty());
    assert!(rig.events().is_empty(), "a started DMA is never revoked");
    let out = rig.drain_copies();
    assert_eq!(
        pick!(out, ExportEnd)[0].status,
        wire::ExportEndStatus::ExportReleased as i32
    );
    assert_eq!(rig.events().len(), 1);
}

#[test]
fn an_answer_after_the_deadline_is_discarded_and_its_pin_released() {
    let mut rig = Rig::new();
    rig.open();
    gpu_with_chain(&rig);
    rig.send(export_request(41, 3 * PAGE + ROW));
    rig.events();
    let out = rig.tick(Duration::from_millis(251));
    let ack = pick!(out, PinAck);
    assert_eq!(ack[0].result, wire::PinResult::Refused as i32);
    let out = rig.command(Command::ExportPinned {
        export: ExportId(41),
        chain: chain(),
    });
    assert!(
        pick!(out, PinAck).is_empty(),
        "exactly one PinAck per request"
    );
    assert!(
        matches!(&rig.events()[..], [PoolEvent::ExportEnded { export }] if *export == ExportId(41))
    );
}

#[test]
fn a_chain_larger_than_the_reserved_staging_is_refused_and_unpinned() {
    let mut rig = Rig::new();
    rig.open();
    rig.send(export_request(42, 2 * PAGE));
    rig.events();
    let out = rig.command(Command::ExportPinned {
        export: ExportId(42),
        chain: chain(),
    });
    let ack = pick!(out, PinAck);
    assert_eq!(ack[0].refusal, wire::ClaimReason::NoWindows as i32);
    assert_eq!(rig.events().len(), 1, "the worker is told to unpin");
}

#[test]
fn a_worker_refusal_is_relayed_and_a_stale_session_or_third_export_is_refused() {
    let mut rig = Rig::new();
    rig.open();
    rig.send(export_request(43, 1 << 20));
    rig.events();
    let out = rig.command(Command::ExportRefused {
        export: ExportId(43),
        reason: crate::ExportRefusal::NoHeadroom,
    });
    assert_eq!(
        pick!(out, PinAck)[0].refusal,
        wire::ClaimReason::NoHeadroom as i32
    );
    let mut stale = export_request(44, 1 << 20);
    if let In::ExportRequest(r) = &mut stale {
        r.session_incarnation = 999;
    }
    assert_eq!(
        pick!(rig.send(stale), PinAck)[0].refusal,
        wire::ClaimReason::StaleSource as i32
    );
    rig.send(export_request(45, 1 << 20));
    rig.send(export_request(46, 1 << 20));
    let out = rig.send(export_request(47, 1 << 20));
    assert_eq!(
        pick!(out, PinAck)[0].refusal,
        wire::ClaimReason::SourceBusy as i32
    );
}

#[test]
fn a_cancel_before_the_worker_took_the_request_withdraws_it() {
    let mut rig = Rig::new();
    rig.open();
    rig.send(export_request(48, 1 << 20));
    let out = rig.send(In::ExportCancel(wire::ExportCancel {
        export_id: 48,
        reason: 0,
    }));
    assert_eq!(
        pick!(out, PinAck)[0].refusal,
        wire::ClaimReason::Cancelled as i32
    );
    assert!(rig.events().is_empty(), "the worker never sees it");
}

#[test]
fn losing_the_session_with_an_export_running_releases_the_pin_only_after_the_drain() {
    let mut rig = Rig::new();
    rig.open();
    let id = pinned_export(&mut rig);
    rig.send(fill_all(id));
    rig.engine.session_lost(rig.now);
    assert!(
        rig.events()
            .iter()
            .all(|e| !matches!(e, PoolEvent::ExportEnded { .. }))
    );
    rig.copier.lock().unwrap().complete_all();
    rig.engine.tick(rig.now);
    assert_eq!(
        rig.events()
            .iter()
            .filter(|e| matches!(e, PoolEvent::ExportEnded { .. }))
            .count(),
        1
    );
    let out = rig.open_session(Some(rig.regions.clone()));
    let ends = pick!(out, ExportEnd);
    assert_eq!(ends.len(), 1, "the end is reported on the next session");
    assert_eq!(ends[0].fence, wire::FenceOutcome::Drained as i32);
}

#[test]
fn a_copy_that_never_drains_quarantines_the_pin_and_the_regions() {
    let mut rig = Rig::new();
    rig.open();
    let id = pinned_export(&mut rig);
    rig.send(fill_all(id));
    rig.copier.lock().unwrap().stall = true;
    rig.engine.session_lost(rig.now);
    rig.tick(crate::CLOSE_TIMEOUT + Duration::from_secs(1));
    assert!(rig.engine.quarantined());
    assert!(rig.shared.quarantined());
    assert!(
        rig.events()
            .iter()
            .all(|e| !matches!(e, PoolEvent::ExportEnded { .. })),
        "a pin whose copy cannot be drained is never released"
    );
    assert!(matches!(rig.shared.status(), PoolStatus::Disabled(_)));
}

#[test]
fn mid_session_quarantine_retains_active_session_and_attachment_regions() {
    let mut rig = Rig::new();
    rig.open();
    rig.engine.attachment = Some(super::super::shm::Attachment::Shm {
        shared: wire::SharedMemory::default(),
        regions: rig.regions.clone(),
    });
    let weak = Arc::downgrade(&rig.regions);
    let regions = rig.regions.clone();
    rig.engine.quarantine();
    assert!(rig.engine.quarantined());
    drop(rig);
    drop(regions);
    assert!(
        weak.upgrade().is_some(),
        "quarantined SHM regions must remain mapped after the engine drops"
    );
}

#[test]
fn late_or_rejected_put_accept_always_emits_fence_ack_drained() {
    let mut rig = Rig::new();
    rig.open();
    // Late PutAccept for a put already removed locally (cancelled/timed out in Phase::Begun).
    let out = rig.send(In::PutAccept(wire::PutAccept {
        put_id: 777,
        first_page: 0,
        record_bytes: 4096,
        ..Default::default()
    }));
    let fences = pick!(out, FenceAck);
    assert_eq!(fences.len(), 1);
    assert_eq!(
        fences[0].subject,
        Some(wire::fence_ack::Subject::PutId(777))
    );
    assert_eq!(fences[0].outcome, wire::FenceOutcome::Drained as i32);

    // Raw put that receives `accept.packed = true` fails cleanly AND emits FenceAck(Drained).
    let _ = rig.command(Command::Put {
        id: 888,
        request: host_put(None),
    });
    let out = rig.send(In::PutAccept(wire::PutAccept {
        put_id: 888,
        first_page: 0,
        record_bytes: record_len(3),
        packed: true,
        ..Default::default()
    }));
    let fences = pick!(out, FenceAck);
    assert_eq!(fences.len(), 1);
    assert_eq!(
        fences[0].subject,
        Some(wire::fence_ack::Subject::PutId(888))
    );
    assert_eq!(fences[0].outcome, wire::FenceOutcome::Drained as i32);
}

#[test]
fn session_lost_preserves_unsent_fence_messages_for_next_session() {
    let mut rig = Rig::new();
    rig.open();
    rig.engine.emit(Out::FenceAck(wire::FenceAck {
        subject: Some(wire::fence_ack::Subject::PutId(42)),
        outcome: wire::FenceOutcome::Drained as i32,
    }));
    rig.engine.session_lost(rig.now);
    let out = rig.open_session(Some(rig.regions.clone()));
    let fences = pick!(out, FenceAck);
    assert!(
        fences
            .iter()
            .any(|f| f.subject == Some(wire::fence_ack::Subject::PutId(42))),
        "unsent fence-class messages must survive session loss in owed"
    );
}

#[test]
fn a_failed_d2h_fails_the_fill_and_ends_the_export_after_the_drain() {
    let mut rig = Rig::new();
    rig.open();
    let id = pinned_export(&mut rig);
    rig.copier.lock().unwrap().fail_next = true;
    rig.send(fill_all(id));
    let out = rig.drain_copies();
    assert!(
        pick!(out, WindowFilled)
            .iter()
            .any(|f| f.status == wire::FillStatus::FillFailed as i32)
    );
    assert_eq!(
        pick!(out, ExportEnd)[0].status,
        wire::ExportEndStatus::ExportFailed as i32
    );
    assert_eq!(rig.events().len(), 1);
}

// ---- host-tier exports ------------------------------------------------------

mod host {
    use super::*;
    use crate::pool::{Checksums, HostChain, HostPin, HostRecord, HostWindow};

    pub struct Pin {
        chain: HostChain,
        /// Checksums the record was committed with.
        persisted: Vec<u64>,
        data: Vec<u8>,
        pub dropped: Arc<Mutex<bool>>,
    }

    impl Drop for Pin {
        fn drop(&mut self) {
            *self.dropped.lock().unwrap() = true;
        }
    }

    impl HostPin for Pin {
        fn chain(&self) -> &HostChain {
            &self.chain
        }
        fn read(&mut self, window: &HostWindow, dst: &mut [u8]) -> Result<Checksums> {
            let from = window.first_page as usize * PAGE as usize;
            dst[..window.page_count as usize * PAGE as usize].copy_from_slice(
                &self.data[from..from + window.page_count as usize * PAGE as usize],
            );
            Ok(Checksums {
                pages: self.persisted[window.first_page as usize..][..window.page_count as usize]
                    .to_vec(),
                row: None,
            })
        }
    }

    /// A pinned two-page chain whose bytes may have rotted since its checksums
    /// were committed.
    pub fn pin(corrupt: bool, dropped: Arc<Mutex<bool>>) -> Box<dyn HostPin> {
        let data = pattern(3, 2 * PAGE as usize);
        let persisted = (0..2)
            .map(|i| checksum(&data[i * PAGE as usize..(i + 1) * PAGE as usize]))
            .collect();
        let mut stored = data;
        if corrupt {
            stored[10] ^= 1;
        }
        Box::new(Pin {
            chain: HostChain {
                records: vec![HostRecord {
                    key: key(192, 2),
                    first_page: 0,
                    pages: 2,
                    row: false,
                }],
                total_pages: 2,
                row: false,
            },
            persisted,
            data: stored,
            dropped,
        })
    }
}

#[test]
fn a_host_export_is_answered_by_the_store_and_serves_the_persisted_checksums() {
    for corrupt in [false, true] {
        let mut rig = Rig::new();
        rig.open();
        let mut request = export_request(50, 0);
        if let In::ExportRequest(r) = &mut request {
            r.tier = wire::Tier::Dram as i32;
            r.want_row = false;
        }
        assert!(
            pick!(rig.send(request), PinAck).is_empty(),
            "the store answers"
        );
        let events = rig.events();
        assert!(matches!(&events[..], [PoolEvent::Export(r)] if r.tier == Tier::Dram));
        let dropped = Arc::new(Mutex::new(false));
        let out = rig.command(Command::HostPinned {
            export: ExportId(50),
            pin: host::pin(corrupt, dropped.clone()),
        });
        let ack = pick!(out, PinAck);
        assert_eq!(ack[0].result, wire::PinResult::Pinned as i32);
        assert_eq!(ack[0].total_pages, 2);
        rig.send(In::ExportFill(wire::ExportFill {
            export_id: 50,
            windows: vec![window(0, 0, 0, 2, false, 0)],
        }));
        let mut filled = Vec::new();
        let mut ended = Vec::new();
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(5));
            let out = rig.tick(Duration::ZERO);
            filled.extend(pick!(out, WindowFilled));
            ended.extend(pick!(out, ExportEnd));
            if !ended.is_empty() {
                break;
            }
        }
        assert_eq!(filled.len(), 1, "the copy thread finished");
        let served = pattern(3, 2 * PAGE as usize);
        // The checksums are those committed with the record, whatever the bytes are now.
        assert_eq!(filled[0].page_xxh3[0], checksum(&served[..PAGE as usize]));
        let in_window = rig.regions.staging.bytes(0, PAGE).unwrap();
        assert_eq!(checksum(in_window) == filled[0].page_xxh3[0], !corrupt);
        assert_eq!(ended[0].fence, wire::FenceOutcome::Drained as i32);
        assert!(
            *dropped.lock().unwrap(),
            "the pin is released with the export"
        );
        // A host export never produces a worker event.
        assert!(
            rig.events()
                .iter()
                .all(|e| !matches!(e, PoolEvent::ExportEnded { .. }))
        );
    }
}

#[test]
fn a_host_pin_the_export_cannot_use_is_dropped() {
    let mut rig = Rig::new();
    rig.open();
    let mut request = export_request(51, 0);
    if let In::ExportRequest(r) = &mut request {
        r.tier = wire::Tier::Nvme as i32;
        r.want_row = false;
        r.reserved_bytes = PAGE;
    }
    rig.send(request);
    rig.events();
    let dropped = Arc::new(Mutex::new(false));
    let out = rig.command(Command::HostPinned {
        export: ExportId(51),
        pin: host::pin(false, dropped.clone()),
    });
    assert_eq!(
        pick!(out, PinAck)[0].refusal,
        wire::ClaimReason::NoWindows as i32
    );
    assert!(*dropped.lock().unwrap());
    // A pin for an export nobody waits for is dropped too.
    let dropped = Arc::new(Mutex::new(false));
    rig.command(Command::HostPinned {
        export: ExportId(99),
        pin: host::pin(false, dropped.clone()),
    });
    assert!(*dropped.lock().unwrap());
}

// ---- puts ---------------------------------------------------------------------

pub(super) use crate::testing::RecordBytes as Bytes;

pub(super) fn host_put(parent: Option<PrefixKey>) -> crate::pool::PutRequest {
    let mut data: Vec<_> = (20..23)
        .flat_map(|seed| pattern(seed, PAGE as usize))
        .collect();
    data.extend(pattern(77, ROW as usize));
    let sums = data[..3 * PAGE as usize]
        .chunks_exact(PAGE as usize)
        .map(checksum)
        .collect();
    let row = checksum(&data[3 * PAGE as usize..]);
    crate::pool::PutRequest {
        ancestor_keys: Vec::new(),
        key: key(192, 2),
        parent,
        bucket: [4; 16],
        chain_pages: 3,
        tail_pages: 3,
        capture_role: Default::default(),
        child_paths: 0,
        descendant_row: false,
        next_child: None,
        row: true,
        packed: None,
        source: crate::pool::PutSource::Host(Box::new(Bytes {
            data,
            sums,
            row,
            page_bytes: PAGE as usize,
            row_bytes: ROW as usize,
        })),
    }
}

/// The record length the manager expects for `pages` pages and a row.
pub(super) fn record_len(pages: u64) -> u64 {
    4096 + 4096 + pages * PAGE + ROW
}

fn accept(put: u64, first_page: u64, record_bytes: u64) -> In {
    In::PutAccept(wire::PutAccept {
        put_id: put,
        first_page,
        has_parent: false,
        parent: None,
        record_bytes,
        channel: None,
        ..Default::default()
    })
}

fn grant_put(put: u64, spec: wire::WindowSpec) -> In {
    In::PutGrant(wire::PutGrant {
        put_id: put,
        window: Some(spec),
    })
}

pub(super) fn puts(events: &[PoolEvent]) -> Vec<(u64, String)> {
    events
        .iter()
        .filter_map(|e| match e {
            PoolEvent::Put { id, outcome } => Some((*id, format!("{outcome:?}"))),
            _ => None,
        })
        .collect()
}

#[test]
fn an_unlinked_put_keeps_its_refusal_reason() {
    let mut rig = Rig::new();
    rig.open();
    rig.command(Command::Put {
        id: 1,
        request: host_put(None),
    });
    rig.send(In::PutRefused(wire::PutRefused {
        put_id: 1,
        reason: wire::Reason::Invalid as i32,
        detail: crate::shared::PUT_UNLINKED.into(),
    }));
    assert_eq!(puts(&rig.events()), [(1, "Refused(Unlinked)".to_string())]);
}

#[test]
fn a_refusal_ends_the_put_and_present_is_a_success() {
    let mut rig = Rig::new();
    rig.open();
    rig.command(Command::Put {
        id: 1,
        request: host_put(None),
    });
    rig.send(In::PutRefused(wire::PutRefused {
        put_id: 1,
        reason: wire::Reason::Present as i32,
        detail: String::new(),
    }));
    assert_eq!(puts(&rig.events()), [(1, "Present".to_string())]);
}

#[test]
fn a_linked_endpoint_put_uses_the_row_shape_accepted_by_the_manager() {
    for omit in [false, true] {
        let mut rig = Rig::new();
        rig.open();
        let mut request = host_put(Some(key(64, 1)));
        request.tail_pages = 2;
        request.capture_role = crate::CaptureRole::Endpoint;
        rig.command(Command::Put { id: 4, request });
        let In::PutAccept(mut accepted) = accept(4, 1, record_len(2)) else {
            unreachable!()
        };
        accepted.capture_role = crate::CaptureRole::Endpoint as i32;
        accepted.has_parent = true;
        accepted.parent = Some(super::super::codec::key_to(key(64, 1)));
        if omit {
            accepted.record_bytes -= ROW;
        }
        rig.send(In::PutAccept(accepted));
        rig.send(grant_put(4, window(0, 0, 0, 2, !omit, 0)));
        let mut out = Vec::new();
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(5));
            out.extend(rig.tick(Duration::ZERO));
            if !pick!(out, PutCommit).is_empty() {
                break;
            }
        }
        let filled = pick!(out, PutFilled);
        assert_eq!(filled.len(), 1);
        assert_eq!(filled[0].has_row, !omit);
        assert_eq!(pick!(out, PutCommit).len(), 1);
    }
}

#[test]
fn bytes_a_store_supplies_are_committed_with_the_checksums_it_persists() {
    let mut rig = Rig::new();
    rig.open();
    let data = pattern(9, 3 * PAGE as usize + ROW as usize);
    // The persisted sums differ from the bytes' own: the writer passes them on.
    let source = Bytes {
        data,
        sums: vec![101, 102, 103],
        row: 104,
        page_bytes: PAGE as usize,
        row_bytes: ROW as usize,
    };
    let mut request = host_put(None);
    request.source = crate::pool::PutSource::Host(Box::new(source));
    rig.command(Command::Put { id: 4, request });
    rig.send(accept(4, 0, record_len(3)));
    rig.send(grant_put(4, window(0, 0, 0, 3, true, 0)));
    let mut out = Vec::new();
    for _ in 0..200 {
        std::thread::sleep(Duration::from_millis(5));
        out.extend(rig.tick(Duration::ZERO));
        if !pick!(out, PutCommit).is_empty() {
            break;
        }
    }
    let filled = pick!(out, PutFilled);
    assert_eq!(filled[0].page_xxh3, [101, 102, 103]);
    assert_eq!(filled[0].row_xxh3, 104);
    let commit = pick!(out, PutCommit);
    let header = crate::record::Header::decode(&commit[0].metadata[..4096]).unwrap();
    assert_eq!(header.row_checksum, 104);
    assert_eq!(
        u64::from_le_bytes(commit[0].metadata[4096 + 8..4096 + 16].try_into().unwrap()),
        102
    );
}

#[test]
fn a_record_the_manager_sizes_differently_or_a_window_out_of_order_fails_the_put() {
    let mut rig = Rig::new();
    rig.open();
    rig.command(Command::Put {
        id: 5,
        request: host_put(None),
    });
    let out = rig.send(accept(5, 0, record_len(3) + 4096));
    assert_eq!(pick!(out, PutCancel).len(), 1);
    let ended = puts(&rig.events());
    assert!(ended[0].1.starts_with("Failed"), "{ended:?}");
    rig.command(Command::Put {
        id: 6,
        request: host_put(None),
    });
    rig.send(accept(6, 0, record_len(3)));
    let out = rig.send(grant_put(6, window(1, 0, 0, 3, true, 0)));
    assert_eq!(pick!(out, PutCancel).len(), 1);
    assert!(rig.copier.lock().unwrap().submitted.is_empty());
    assert!(puts(&rig.events())[0].1.starts_with("Failed"));
}

// ---- expected records -------------------------------------------------------

#[test]
fn expected_records_follow_flooring_for_unaligned_splits_and_row_only_tails() {
    use super::requester::{ExpectedRecord, expected_records};
    let (n1, n2, n3) = (key(130, 1), key(250, 2), key(251, 3));
    // B starts at 130 tokens (page 2, inside n1's last page) and ends at 250.
    let nodes = [
        plan::ChainNode {
            key: n1,
            tail_pages: 2,
        },
        plan::ChainNode {
            key: n2,
            tail_pages: 2,
        },
    ];
    let part = |begin, end, chain: &[PrefixKey], pages, row| plan::Part {
        level: Level::HostDram,
        source: plan::SourceId(1),
        begin_tokens: begin,
        end,
        first_page: 0,
        dest_page: 0,
        pages,
        row,
        chain: chain.to_vec(),
    };
    // Records start mid-way: n1 holds pages 0..2, n2 pages 2..3 (250/64 = 3, tail 2 -> start 1).
    let got = expected_records(64, &part(130, n2, &[n1, n2], 1, true), &nodes).unwrap();
    assert_eq!(
        got,
        [ExpectedRecord {
            key: n2,
            first_page: 1,
            pages: 1,
            row: true
        }],
        "n1 ends at page 2 = the start page, so it supplies nothing"
    );
    // A row-only tail: A ends mid-page and the endpoint lies in the same page.
    let tail = [plan::ChainNode {
        key: n3,
        tail_pages: 0,
    }];
    let got = expected_records(64, &part(250, n3, &[n3], 0, true), &tail).unwrap();
    assert_eq!(
        got,
        [ExpectedRecord {
            key: n3,
            first_page: 0,
            pages: 0,
            row: true
        }]
    );
    // The pages must add up to what the plan says.
    assert!(expected_records(64, &part(0, n2, &[n1, n2], 99, true), &nodes).is_none());
}

#[test]
fn mutations_after_a_snapshot_cut_follow_its_last_chunk() {
    let mut rig = Rig::new();
    rig.open();
    let entry = IndexEntry {
        key: key(64, 1),
        parent: None,
        bucket: [0; 16],
        tail_pages: 1,
        row: true,
        tier: Tier::Gpu,
        bytes: PAGE,
        packed: false,
        required_profiles: Vec::new(),
    };
    rig.announce.saved(entry.clone());
    let mut out = rig.send(In::ResyncRequired(wire::ResyncRequired {
        reason: wire::ResyncReason::ResyncStateLost as i32,
    }));
    rig.announce.evicted(entry.key, entry.tier, None);
    for _ in 0..3 {
        rig.engine.pump(rig.now);
        out.extend(rig.engine.take_out());
    }
    let end = out
        .iter()
        .position(|m| matches!(m.m, Some(Out::ResyncEnd(_))))
        .unwrap();
    let notice = out
        .iter()
        .position(|m| matches!(m.m, Some(Out::Notices(_))))
        .unwrap();
    assert!(end < notice);
    assert_eq!(pick!(out, ResyncChunk)[0].entries.len(), 1);
}

#[test]
fn pool_names_salt_scope_and_instance_ids_and_cannot_change_on_reconnect() {
    let mut a = (*settings(2)).clone();
    let mut b = a.clone();
    a.bind_pool("one").unwrap();
    b.bind_pool("two").unwrap();
    assert_ne!(a.scope_id, b.scope_id);
    assert_ne!(a.instance_id, b.instance_id);
    let bound = (a.scope_id, a.instance_id);
    a.bind_pool("one").unwrap();
    assert_eq!((a.scope_id, a.instance_id), bound);
    assert!(a.bind_pool("two").is_err());
    assert_eq!((a.scope_id, a.instance_id), bound);
}

#[test]
fn put_accept_below_homogeneous_suffix_boundary_cancels_as_permanent_refusal() {
    struct SuffixOnlyBytes {
        inner: Box<dyn crate::pool::PutBytes>,
        min_first: u64,
    }
    impl crate::pool::PutBytes for SuffixOnlyBytes {
        fn min_first_page(&self) -> u64 {
            self.min_first
        }
        fn fill(
            &mut self,
            first_page: u64,
            page_count: u32,
            row: bool,
            dst: &mut [u8],
        ) -> crate::Result<crate::pool::Checksums> {
            self.inner.fill(first_page, page_count, row, dst)
        }
    }

    let mut rig = Rig::new();
    rig.open();
    let mut req = host_put(None);
    let crate::pool::PutSource::Host(inner) = req.source else {
        panic!("expected PutSource::Host");
    };
    req.source = crate::pool::PutSource::Host(Box::new(SuffixOnlyBytes {
        inner,
        min_first: 2,
    }));
    rig.engine.start_put(rig.now, 1, req);
    let _ = rig.engine.take_out();
    // Manager forces a new root at page 0 (e.g., REROOT_DEPTH) across a mixed boundary.
    let out = rig.send(accept(1, 0, record_len(3)));
    let cancel_pos = out
        .iter()
        .position(|m| matches!(m.m, Some(Out::PutCancel(wire::PutCancel { put_id: 1 }))))
        .expect("client must cancel the incompatible forced-root put");
    let fence_pos = out
        .iter()
        .position(|m| {
            matches!(
                &m.m,
                Some(Out::FenceAck(wire::FenceAck {
                    subject: Some(wire::fence_ack::Subject::PutId(1)),
                    outcome,
                })) if *outcome == wire::FenceOutcome::Drained as i32
            )
        })
        .expect("client must emit FenceAck(Drained) for the accepted put");
    assert!(
        cancel_pos < fence_pos,
        "PutCancel must precede FenceAck(Drained)"
    );
    let events = rig.events();
    assert!(
        events.iter().any(|e| matches!(
            e,
            PoolEvent::Put {
                id: 1,
                outcome: crate::pool::PutOutcome::Refused(crate::pool::PutRefusal::Invalid),
            }
        )),
        "forced mixed root must surface as permanent Refused(Invalid), got {events:?}"
    );
}

#[test]
fn withdraw_queued_waits_for_peer_dma_before_releasing_window() {
    let mut rig = Rig::new();
    rig.open();
    let fetch = single_part();
    let _ = rig.command(Command::Fetch(fetch.clone()));
    let _ = rig.send(granted(1, &fetch));

    // Submit window 0 so the copier has work in flight, then mark the copier queue full so
    // window 1's copy job stays queued in `self.pending`.
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(0, 0, 0, 1, false, 0),
        1,
    )));
    rig.copier.lock().unwrap().reject = true;
    let out = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(1, 0, 1, 1, false, PAGE),
        2,
    )));
    assert!(pick!(out, WindowReleased).is_empty());
    // Attach a shared peer rank 1 still DMAing window 1 alongside rank 0's queued job.
    rig.engine.attach_shared_peer_for_test(1, 1, 1);
    assert!(
        !rig.engine.pending.is_empty(),
        "rank 0 job for window 1 must be queued so withdraw_queued exercises its release path"
    );

    // Expire the restore deadline so fail_restore -> withdraw_queued runs while peer rank 1
    // still holds window 1 in `peers_left`.
    let out = rig.tick(Duration::from_secs(600));
    assert!(
        pick!(out, WindowReleased).is_empty(),
        "withdraw_queued must not emit WindowReleased while a peer rank is still DMAing"
    );

    // Once peer rank 1 finishes draining, window 1 is released.
    rig.engine.on_peer_done(1, 1, Ok(()), false, Duration::ZERO);
    let out = rig.engine.take_out();
    let released = pick!(out, WindowReleased);
    assert_eq!(released.len(), 1);
    assert_eq!((released[0].claim_id, released[0].index), (1, 1));
}

#[test]
fn pool_restore_reports_excluded_copier_wait_across_claim_windows() {
    let mut rig = Rig::new();
    rig.open();
    rig.copier.lock().unwrap().active_elapsed = Some(Duration::from_millis(2));
    let fetch = single_part();
    let _ = rig.command(Command::Fetch(fetch.clone()));
    let _ = rig.send(granted(1, &fetch));

    // Submit both windows concurrently so they overlap in flight on the copier.
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(0, 0, 0, 2, false, 0),
        1,
    )));
    std::thread::sleep(Duration::from_millis(25));
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(1, 1, 0, 1, true, 2 * PAGE),
        2,
    )));
    std::thread::sleep(Duration::from_millis(35));

    let _ = rig.drain_copies();
    let _ = rig.send(terminal(
        1,
        wire::ClaimState::Copied,
        wire::ClaimReason::Unspecified,
        false,
    ));

    let events = rig.events();
    let excluded = events
        .iter()
        .find_map(|event| match event {
            PoolEvent::Fetched {
                id: 1,
                result: Ok(_),
                excluded_wait,
            } => Some(*excluded_wait),
            _ => None,
        })
        .expect("expected successful PoolEvent::Fetched");
    assert!(
        excluded >= Duration::from_millis(45),
        "expected excluded_wait to capture copier wait (~60 ms wall - 4 ms active), got {excluded:?}"
    );
}

#[test]
fn engine_shared_peer_window_lifecycle_and_terminal_delay_do_not_inflate_wait() {
    let mut rig = Rig::new();
    rig.open();
    rig.copier.lock().unwrap().active_elapsed = Some(Duration::from_millis(1));
    let fetch = single_part();
    let _ = rig.command(Command::Fetch(fetch.clone()));
    let _ = rig.send(granted(1, &fetch));

    // Deliver both windows first, then attach shared peer rank 1 before rank 0 drains.
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(0, 0, 0, 2, false, 0),
        1,
    )));
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(1, 1, 0, 1, true, 2 * PAGE),
        2,
    )));
    rig.engine.attach_shared_peer_for_test(1, 0, 1);
    rig.engine.attach_shared_peer_window_for_test(1, 1, 1);

    // Rank 0 finishes fast; peer 1 waits ~50 ms and reports a wait large enough that the
    // shared window wall (not `wait_cap`) bounds the exclusion.
    let start = Instant::now();
    let _ = rig.drain_copies();
    std::thread::sleep(Duration::from_millis(50));
    let big_wait = Duration::from_millis(500);
    rig.engine.on_peer_window_done(1, 1, 0, Ok(()), big_wait);
    rig.engine.on_peer_window_done(1, 1, 1, Ok(()), big_wait);
    rig.engine.on_peer_done(1, 1, Ok(()), false, big_wait);
    let drain_wall = start.elapsed();
    assert_eq!(rig.engine.claim_collective_in_flight_for_test(1), 0);
    let pre_terminal = rig.engine.claim_collective_excluded_for_test(1);
    assert!(
        pre_terminal >= Duration::from_millis(30)
            && pre_terminal <= drain_wall + Duration::from_millis(5),
        "expected wall-bounded exclusion (~50 ms, drain_wall={drain_wall:?}), got {pre_terminal:?}"
    );

    // Delay ClaimTerminal by 60 ms after all ranks finished: because the shared window episode
    // already closed, the final Fetched event must match `pre_terminal` identically.
    std::thread::sleep(Duration::from_millis(60));
    let _ = rig.send(terminal(
        1,
        wire::ClaimState::Copied,
        wire::ClaimReason::Unspecified,
        false,
    ));
    let excluded = rig
        .events()
        .iter()
        .find_map(|event| match event {
            PoolEvent::Fetched {
                id: 1,
                result: Ok(_),
                excluded_wait,
            } => Some(*excluded_wait),
            _ => None,
        })
        .expect("expected PoolEvent::Fetched");
    assert_eq!(
        excluded, pre_terminal,
        "post-drain ClaimTerminal delay must not change excluded_wait"
    );
}

#[test]
fn backpressured_pending_window_preserves_collective_excluded_wait() {
    let mut rig = Rig::new();
    rig.open();
    rig.copier.lock().unwrap().active_elapsed = Some(Duration::from_millis(1));
    let fetch = single_part();
    let _ = rig.command(Command::Fetch(fetch.clone()));
    let _ = rig.send(granted(1, &fetch));

    // Window 0 enters the copier; then saturate the copier queue so window 1 waits in
    // `rig.engine.pending` behind window 0.
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(0, 0, 0, 2, false, 0),
        1,
    )));
    rig.copier.lock().unwrap().reject = true;
    let _ = rig.send(In::WindowReady(ready(
        &rig,
        1,
        window(1, 1, 0, 1, true, 2 * PAGE),
        2,
    )));
    rig.engine.attach_shared_peer_for_test(1, 0, 1);
    rig.engine.attach_shared_peer_window_for_test(1, 1, 1);
    assert!(
        !rig.engine.pending.is_empty(),
        "window 1 must be queued in self.pending under copier backpressure"
    );

    // Peer rank 1 finishes both windows immediately with zero wait while rank 0 is
    // backpressured in `self.pending`.
    rig.engine
        .on_peer_window_done(1, 1, 0, Ok(()), Duration::ZERO);
    rig.engine
        .on_peer_window_done(1, 1, 1, Ok(()), Duration::ZERO);
    rig.engine.on_peer_done(1, 1, Ok(()), false, Duration::ZERO);

    // Hold the copier gate for 60 ms while window 1 sits in `self.pending`.
    std::thread::sleep(Duration::from_millis(60));
    rig.copier.lock().unwrap().reject = false;
    // First drain completes window 0 and submits window 1 from `self.pending`;
    // second drain completes window 1.
    let _ = rig.drain_copies();
    let _ = rig.drain_copies();
    let _ = rig.send(terminal(
        1,
        wire::ClaimState::Copied,
        wire::ClaimReason::Unspecified,
        false,
    ));

    let excluded = rig
        .events()
        .iter()
        .find_map(|event| match event {
            PoolEvent::Fetched {
                id: 1,
                result: Ok(_),
                excluded_wait,
            } => Some(*excluded_wait),
            _ => None,
        })
        .expect("expected PoolEvent::Fetched");
    assert!(
        excluded >= Duration::from_millis(35),
        "backpressured pending window must preserve copier gate wait rather than collapsing to zero, got {excluded:?}"
    );
}

#[test]
fn multi_process_packed_put_and_export_merge_rank_offers_and_scatter_shared_window() {
    use super::super::{
        DeferredRecords, HostChain, HostPin, HostRecord, RankRecords,
        pins::{FilePin, FileSpan},
        rank::{Incoming, Msg, memory_links},
        shared::{PutRequest, PutSource},
        slice::{SliceLayout, SliceSums},
    };
    use super::ranks::{Identity as RankIdentity, Ranks};
    use crate::{
        record::{self, HEADER_BYTES, Header},
        shared::{
            packed::{self, crc32},
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        },
    };

    let base = std::env::temp_dir().join(format!(
        "selene-engine-mp-packed-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let dir0 = base.join("r0");
    let dir1 = base.join("r1");
    std::fs::create_dir_all(&dir0).unwrap();
    std::fs::create_dir_all(&dir1).unwrap();

    let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
    let world_geo = vec![single_geo[0].clone(), single_geo[0].clone()];
    let fp0 = crate::geometry::shard_fingerprint(&single_geo[0], 0, 2);
    let fp1 = crate::geometry::shard_fingerprint(&single_geo[0], 1, 2);
    let world_scope = super::super::pool_scope([1; 32], &world_geo).unwrap();

    let write_raw = |dir: &std::path::Path, fp: [u8; 16], k: PrefixKey, page_byte: u8, row_byte: u8| {
        let mut h = Header::new(
            &single_geo,
            [1; 32],
            fp,
            k,
            None,
            [4; 16],
            1,
            std::time::SystemTime::now(),
        )
        .unwrap();
        let pbytes = vec![page_byte; 4096];
        let rbytes = vec![row_byte; 4096];
        h.row_checksum = record::checksum(&rbytes);
        let mut file_bytes = vec![0u8; h.length_with_row() as usize];
        file_bytes[..HEADER_BYTES].copy_from_slice(&h.encode().unwrap());
        let psum = record::checksum(&pbytes);
        let c_at = h.checksum_segment() as usize;
        file_bytes[c_at..c_at + 8].copy_from_slice(&psum.to_le_bytes());
        let p_at = h.page_segment as usize;
        file_bytes[p_at..p_at + 4096].copy_from_slice(&pbytes);
        let r_at = h.row_segment as usize;
        file_bytes[r_at..r_at + 4096].copy_from_slice(&rbytes);
        std::fs::write(dir.join(record::file_name(&k)), file_bytes).unwrap();
        h
    };
    let write_v4 = |dir: &std::path::Path, fp: [u8; 16], k: PrefixKey, p_pkt: &[u8], r_pkt: &[u8]| {
        let offer = PackedOffer {
            first_page: 0,
            units: vec![
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x77; 32],
                    original_length: 4096,
                    stored_length: p_pkt.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(p_pkt),
                    original_crc: 101,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x77; 32],
                    original_length: 4096,
                    stored_length: r_pkt.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(r_pkt),
                    original_crc: 102,
                    raw_xxh3: 0,
                },
            ],
        };
        let h = Header::new(
            &single_geo,
            [1; 32],
            fp,
            k,
            None,
            [4; 16],
            1,
            std::time::SystemTime::now(),
        )
        .unwrap()
        .with_packed(offer)
        .unwrap();
        let mut file_bytes = h.packed_metadata().unwrap();
        file_bytes.extend_from_slice(p_pkt);
        file_bytes.extend_from_slice(r_pkt);
        std::fs::write(dir.join(record::file_name(&k)), file_bytes).unwrap();
        h
    };

    // Case A (Put): rank 0 has raw v3 (incompressible), rank 1 has packed v4!
    let k_put = PrefixKey {
        consumed_tokens: 64,
        digest: [0x11; 16],
    };
    let h0_put = write_raw(&dir0, fp0, k_put, 0x33, 0x44);
    let _h1_put = write_v4(&dir1, fp1, k_put, b"r1-put-page0-cmp", b"r1-put-row-cmp!");

    // Case B (Export): both rank 0 and rank 1 have packed v4!
    let k_exp = PrefixKey {
        consumed_tokens: 64,
        digest: [0x22; 16],
    };
    let h0_exp = write_v4(&dir0, fp0, k_exp, b"r0-exp-p0", b"r0-exp-row");
    let _h1_exp = write_v4(&dir1, fp1, k_exp, b"r1-exp-page0-longer", b"r1-exp-row-2");

    let mut records1 = DeferredRecords::default();
    records1
        .bind(
            dir1.clone(),
            [1; 32],
            fp1,
            single_geo.clone(),
            crate::testing::directory_lock(&dir1).unwrap(),
        )
        .unwrap();

    // Build a 2-rank Engine connected over loopback memory_links to our simulated rank 1 peer.
    let (link0, mut link1) = memory_links();
    let slice_layout = Arc::new(SliceLayout::new(&world_scope.geometry).unwrap());
    let mut ranks = Ranks::new(
        vec![link0],
        slice_layout,
        RankIdentity {
            secret: [9; 32],
            nonce: [2; 16],
            fingerprint: world_scope.layout_fingerprint,
            gpus: vec![[5; 16], [6; 16]],
        },
    )
    .unwrap();
    ranks.bind([7; 16]);
    let mut copier = FakeCopier::new();
    copier.codec_profile = Some([0x77; 32]);
    let copier = Arc::new(Mutex::new(copier));
    let wake = Arc::new(Notify::new());
    let shared = Shared::new(wake.clone());
    let announce = Announcer::new(wake);
    let st = Arc::new(Settings {
        pool_name: Some("mp-packed-test".into()),
        instance_id: [7; 16],
        nonce: [2; 16],
        gpu_uuids: vec![[5; 16], [6; 16]],
        scope: world_scope.clone(),
        scope_id: [3; 32],
        export_slots: 2,
        claim_slots: 2,
        context: 0,
        rank_secret: Some([9; 32]),
    });
    let mut engine = Engine::new(
        st,
        shared.clone(),
        announce,
        copier,
        Arc::new(NoRegistrar),
    );
    engine.set_ranks(ranks);
    let regions = Arc::new(Regions {
        arena: Region::heap(1 << 20),
        staging: Region::heap(1 << 20),
    });
    let mut now = Instant::now();

    // Complete rank 1 Hello/Bind/Attached handshake.
    let wait_msg = |end: &mut super::super::rank::RankLink| -> Msg {
        let mut got = Vec::new();
        for _ in 0..200 {
            end.poll_rank(&mut got);
            if let Some(Incoming::Message(m)) = got.into_iter().next() {
                return m;
            }
            got = Vec::new();
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out waiting for rank message");
    };
    assert!(matches!(wait_msg(&mut link1), Msg::Hello { .. }));
    assert!(link1.send_rank(Msg::AgentHello {
        rank: 1,
        world: 2,
        agent_nonce: vec![8; 16],
        layout: world_scope.layout_fingerprint.to_vec(),
        gpu_uuid: vec![6; 16],
    }));
    for _ in 0..50 {
        engine.pump(now);
        let mut got = Vec::new();
        link1.poll_rank(&mut got);
        if got.iter().any(|m| matches!(m, Incoming::Message(Msg::Bind { .. }))) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(link1.send_rank(Msg::Attached {
        manager_incarnation: MANAGER,
        generation: 1,
        mode: wire::RankMode::RankShared as i32,
    }));
    for _ in 0..50 {
        engine.pump(now);
        if engine.ranks.as_ref().unwrap().attached(MANAGER) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(engine.ranks.as_ref().unwrap().attached(MANAGER));

    // Open codec-capable session on Engine.
    let opened = wire::SessionOpened {
        codec: Some(wire::CodecCaps {
            envelope_revision: packed::REVISION,
            receive_profiles: vec![vec![0x77; 32]],
        }),
        status: wire::OpenStatus::OpenOk as i32,
        session_incarnation: SESSION,
        scope_id: vec![3; 32],
        export_slots: 2,
        readiness: Some(wire::ReadinessInfo {
            state: wire::ReadinessState::Ready as i32,
        }),
    };
    engine.session_opened(
        MANAGER,
        &opened,
        super::super::limits::wire_defaults(),
        Some(regions.clone()),
    );
    for _ in 0..4 {
        engine.pump(now);
    }
    let _ = engine.take_out();
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ResyncAck(wire::ResyncAck {})),
        },
    );
    let _ = engine.take_out();

    // ---- 1. Asymmetric multi-rank Put (rank 0 raw v3 + rank 1 v4 packed) ----
    struct PinPutBytes(FilePin);
    impl super::super::exporter::PutBytes for PinPutBytes {
        fn fill(
            &mut self,
            first_page: u64,
            page_count: u32,
            row: bool,
            dst: &mut [u8],
        ) -> Result<SliceSums> {
            self.0.read(
                &super::super::exporter::HostWindow {
                    record: 0,
                    first_page: first_page as u32,
                    page_count,
                    row,
                },
                dst,
            )
        }
        fn chain_records(&self) -> Option<Vec<HostRecord>> {
            Some(self.0.chain().records.clone())
        }
        fn record_packed_offer(&self, record: usize) -> Option<PackedOffer> {
            self.0.packed_offer_for(record)
        }
        fn record_literal_offer(&mut self, record: usize) -> Result<Option<PackedOffer>> {
            self.0.literal_packed_offer_for(record)
        }
        fn fill_packed(
            &mut self,
            first_page: u64,
            page_count: u32,
            row: bool,
            dst: &mut [u8],
        ) -> Result<usize> {
            self.0.read_packed(
                &super::super::exporter::HostWindow {
                    record: 0,
                    first_page: first_page as u32,
                    page_count,
                    row,
                },
                dst,
            )
        }
    }
    let put_pin = FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k_put,
                first_page: 0,
                pages: 1,
                row: true,
            }],
            total_pages: 1,
            row: true,
        },
        spans: vec![FileSpan::new(dir0.join(record::file_name(&k_put)), h0_put.clone())],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k_put],
        releases: crate::pool::Releases::default(),
    };
    engine.start_put(
        now,
        50,
        PutRequest {
            key: k_put,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Host(Box::new(PinPutBytes(put_pin))),
        },
    );
    // Engine must hold PutBegin until rank 1 replies to Msg::PackedQuery.
    assert!(engine.take_out().is_empty());
    let Msg::PackedQuery { query, records } = wait_msg(&mut link1) else {
        panic!("expected PackedQuery on rank 1");
    };
    let (is_v4, offer1) = records1
        .packed_offer(k_put, records[0].first_page, records[0].pages, records[0].row)
        .unwrap();
    assert!(is_v4);
    assert!(link1.send_rank(Msg::PackedReply {
        query,
        ok: true,
        error: String::new(),
        entries: vec![(is_v4, offer1)],
    }));
    let mut put_begin = None;
    for _ in 0..50 {
        engine.pump(now);
        if let Some(b) = pick!(engine.take_out(), PutBegin).into_iter().next() {
            put_begin = Some(b);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let put_begin = put_begin.expect("expected PutBegin with merged world-wide PackedOffer");
    let world_offer = put_begin.packed.expect("merged packed offer");
    assert_eq!(world_offer.units.len(), 4);
    assert_eq!(world_offer.units[0].representation, Representation::Literal as i32);
    assert_eq!(world_offer.units[0].stored_rank, 0);
    assert_eq!(world_offer.units[1].representation, Representation::Packet as i32);
    assert_eq!(world_offer.units[1].stored_rank, 1);
    // row: true preserves Kind::Row payloads in canonical page-then-row order.
    assert_eq!(world_offer.units[0].kind, Kind::Page as i32);
    assert_eq!(world_offer.units[0].raw_xxh3, checksum(&[0x33u8; 4096]));
    assert_eq!(world_offer.units[1].kind, Kind::Page as i32);
    assert_eq!(world_offer.units[2].kind, Kind::Row as i32);
    assert_eq!(world_offer.units[2].stored_rank, 0);
    assert_eq!(world_offer.units[2].representation, Representation::Literal as i32);
    assert_eq!(world_offer.units[2].raw_xxh3, checksum(&[0x44u8; 4096]));
    assert_eq!(world_offer.units[3].kind, Kind::Row as i32);
    assert_eq!(world_offer.units[3].stored_rank, 1);
    assert_eq!(world_offer.units[3].representation, Representation::Packet as i32);

    let world_header = Header::new(
        &world_geo,
        [1; 32],
        world_scope.layout_fingerprint,
        k_put,
        None,
        [4; 16],
        1,
        std::time::SystemTime::now(),
    )
    .unwrap()
    .with_capture_role(crate::CaptureRole::Endpoint)
    .with_packed(world_offer.clone())
    .unwrap();
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::PutAccept(wire::PutAccept {
                put_id: 50,
                first_page: 0,
                has_parent: false,
                parent: None,
                record_bytes: world_header.length(true),
                capture_role: crate::CaptureRole::Endpoint as i32,
                channel: None,
                rank_channels: Vec::new(),
                packed: true,
            })),
        },
    );
    let Msg::Open(open_r1) = wait_msg(&mut link1) else {
        panic!("expected Msg::Open on rank 1");
    };
    assert_eq!(open_r1.records[0].packed.as_ref(), Some(&world_offer));

    // Issue packed PutGrant window covering page 0 + row in shared memory!
    let win_len: u64 = world_offer.units.iter().map(|u| u.stored_length).sum();
    let spec = wire::WindowSpec {
        packed: Some(wire::PackedWindow {
            units: world_offer.units.clone(),
        }),
        index: 0,
        region: wire::Region::Staging as i32,
        offset: 0,
        length: win_len,
        record: 0,
        first_page: 0,
        page_count: 1,
        row: true,
    };
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::PutGrant(wire::PutGrant {
                put_id: 50,
                window: Some(spec.clone()),
            })),
        },
    );
    let Msg::Window(win_r1) = wait_msg(&mut link1) else {
        panic!("expected Msg::Window on rank 1");
    };
    let r1_spec = win_r1.spec.unwrap();
    let r1_manifest = r1_spec.packed.as_ref().unwrap();
    let r1_len = packed::owner_leg_bytes(r1_manifest, Some(1)).unwrap() as usize;
    let mut r1_buf = vec![0u8; r1_len];
    assert_eq!(records1.fill_packed(k_put, 0, 1, true, &mut r1_buf).unwrap(), r1_len);
    let base_ptr = regions.staging.address(0, win_len).unwrap() as *mut u8;
    unsafe {
        packed::scatter_leg_disjoint(r1_manifest, 1, base_ptr, win_len as usize, &r1_buf).unwrap();
    }
    assert!(link1.send_rank(Msg::WindowDone {
        xfer: open_r1.xfer,
        index: 0,
        ok: true,
        error: String::new(),
        sums: Some(SliceSums {
            pages: Vec::new(),
            row: None,
        }),
        excluded_wait: Duration::ZERO,
    }));
    let mut filled_msg = None;
    let mut commit_msg = None;
    for _ in 0..100 {
        now += Duration::from_millis(5);
        engine.tick(now);
        engine.pump(now);
        let out = engine.take_out();
        if filled_msg.is_none() {
            filled_msg = pick!(out, PutFilled).into_iter().next();
        }
        if commit_msg.is_none() {
            commit_msg = pick!(out, PutCommit).into_iter().next();
        }
        if filled_msg.is_some() && commit_msg.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let filled_msg = filled_msg.expect("expected PutFilled");
    assert!(filled_msg.page_xxh3.is_empty());
    assert!(!filled_msg.has_row);
    assert!(filled_msg.rank_sums.is_empty());
    let commit_msg = commit_msg.expect("expected PutCommit");
    let decoded = Header::decode(&commit_msg.metadata).unwrap();
    assert_eq!(decoded.packed.as_ref().unwrap().offer(), &world_offer);
    let assembled = regions.staging.bytes(0, win_len).unwrap();
    packed::verify_units(&world_offer.units, assembled).expect("assembled mixed v3+v4 window must verify");

    // ---- 1b. Same mixed world, row: false — the merged offer omits every
    // Kind::Row unit even though rank 0's raw-v3 record stores a row. ----
    let rowless_pin = FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k_put,
                first_page: 0,
                pages: 1,
                row: true,
            }],
            total_pages: 1,
            row: true,
        },
        spans: vec![FileSpan::new(dir0.join(record::file_name(&k_put)), h0_put.clone())],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k_put],
        releases: crate::pool::Releases::default(),
    };
    engine.start_put(
        now,
        51,
        PutRequest {
            key: k_put,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: false,
            packed: None,
            source: PutSource::Host(Box::new(PinPutBytes(rowless_pin))),
        },
    );
    assert!(engine.take_out().is_empty());
    let Msg::PackedQuery { query, records } = wait_msg(&mut link1) else {
        panic!("expected PackedQuery on rank 1");
    };
    assert!(!records[0].row, "peer query carries the put's requested row");
    let (is_v4, offer1) = records1
        .packed_offer(k_put, records[0].first_page, records[0].pages, records[0].row)
        .unwrap();
    assert!(is_v4);
    assert!(
        !offer1
            .as_ref()
            .unwrap()
            .units
            .iter()
            .any(|u| u.kind == Kind::Row as i32),
        "peer rank strips its row units to the requested row"
    );
    assert!(link1.send_rank(Msg::PackedReply {
        query,
        ok: true,
        error: String::new(),
        entries: vec![(is_v4, offer1)],
    }));
    let mut rowless_begin = None;
    for _ in 0..50 {
        engine.pump(now);
        if let Some(b) = pick!(engine.take_out(), PutBegin).into_iter().next() {
            rowless_begin = Some(b);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let rowless_offer = rowless_begin
        .expect("expected PutBegin for the row:false put")
        .packed
        .expect("merged packed offer");
    assert_eq!(rowless_offer.first_page, 0);
    assert_eq!(rowless_offer.units.len(), 2, "row:false offer carries pages only");
    assert!(!rowless_offer.units.iter().any(|u| u.kind == Kind::Row as i32));
    assert_eq!(rowless_offer.units[0].kind, Kind::Page as i32);
    assert_eq!(rowless_offer.units[0].logical_index, 0);
    assert_eq!(rowless_offer.units[0].stored_rank, 0);
    assert_eq!(rowless_offer.units[0].representation, Representation::Literal as i32);
    assert_eq!(rowless_offer.units[0].raw_xxh3, checksum(&[0x33u8; 4096]));
    assert_eq!(rowless_offer.units[1].kind, Kind::Page as i32);
    assert_eq!(rowless_offer.units[1].logical_index, 0);
    assert_eq!(rowless_offer.units[1].stored_rank, 1);
    assert_eq!(rowless_offer.units[1].representation, Representation::Packet as i32);

    // ---- 2. Multi-rank Host Export (all-v4 rank 0 + rank 1) ----
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ExportRequest(wire::ExportRequest {
                export_id: 77,
                claim_id: 2,
                session_incarnation: SESSION,
                key: Some(super::super::codec::key_to(k_exp)),
                tier: wire::Tier::Nvme as i32,
                begin_tokens: 0,
                want_row: true,
                pin_deadline_ms: 5000,
                reserved_bytes: 0,
                channel: None,
                rank_channels: Vec::new(),
            })),
        },
    );
    let exp_pin = FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k_exp,
                first_page: 0,
                pages: 1,
                row: true,
            }],
            total_pages: 1,
            row: true,
        },
        spans: vec![FileSpan::new(dir0.join(record::file_name(&k_exp)), h0_exp)],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k_exp],
        releases: crate::pool::Releases::default(),
    };
    engine.on_host_pinned(ExportId(77), Box::new(exp_pin));
    assert!(engine.take_out().is_empty());
    let Msg::PackedQuery {
        query: exp_query,
        records: exp_qrecs,
    } = wait_msg(&mut link1)
    else {
        panic!("expected export PackedQuery on rank 1");
    };
    let (exp_v4, exp_offer1) = records1
        .packed_offer(
            k_exp,
            exp_qrecs[0].first_page,
            exp_qrecs[0].pages,
            exp_qrecs[0].row,
        )
        .unwrap();
    assert!(exp_v4);
    assert!(link1.send_rank(Msg::PackedReply {
        query: exp_query,
        ok: true,
        error: String::new(),
        entries: vec![(exp_v4, exp_offer1)],
    }));
    let mut pin_ack = None;
    for _ in 0..50 {
        engine.pump(now);
        if let Some(ack) = pick!(engine.take_out(), PinAck).into_iter().next() {
            pin_ack = Some(ack);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let pin_ack = pin_ack.expect("expected PinAck with merged world-wide PackedOffer");
    assert_eq!(pin_ack.result, wire::PinResult::Pinned as i32);
    let exp_world_offer = pin_ack.records[0].packed.clone().expect("merged export offer");
    assert_eq!(exp_world_offer.units.len(), 4);
    let Msg::Open(exp_open_r1) = wait_msg(&mut link1) else {
        panic!("expected export Msg::Open on rank 1");
    };
    assert_eq!(exp_open_r1.records[0].packed.as_ref(), Some(&exp_world_offer));

    let exp_win_len: u64 = exp_world_offer.units.iter().map(|u| u.stored_length).sum();
    let exp_spec = wire::WindowSpec {
        packed: Some(wire::PackedWindow {
            units: exp_world_offer.units.clone(),
        }),
        index: 0,
        region: wire::Region::Staging as i32,
        offset: 65536,
        length: exp_win_len,
        record: 0,
        first_page: 0,
        page_count: 1,
        row: true,
    };
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ExportFill(wire::ExportFill {
                export_id: 77,
                windows: vec![exp_spec],
            })),
        },
    );
    let Msg::Window(exp_win_r1) = wait_msg(&mut link1) else {
        panic!("expected export Msg::Window on rank 1");
    };
    let exp_r1_manifest = exp_win_r1.spec.as_ref().unwrap().packed.as_ref().unwrap();
    let exp_r1_len = packed::owner_leg_bytes(exp_r1_manifest, Some(1)).unwrap() as usize;
    let mut exp_r1_buf = vec![0u8; exp_r1_len];
    assert_eq!(
        records1
            .read_packed(k_exp, 0, 1, true, &mut exp_r1_buf)
            .unwrap(),
        exp_r1_len
    );
    let exp_base_ptr = regions.staging.address(65536, exp_win_len).unwrap() as *mut u8;
    unsafe {
        packed::scatter_leg_disjoint(
            exp_r1_manifest,
            1,
            exp_base_ptr,
            exp_win_len as usize,
            &exp_r1_buf,
        )
        .unwrap();
    }
    assert!(link1.send_rank(Msg::WindowDone {
        xfer: exp_open_r1.xfer,
        index: 0,
        ok: true,
        error: String::new(),
        sums: Some(SliceSums {
            pages: Vec::new(),
            row: None,
        }),
        excluded_wait: Duration::ZERO,
    }));
    let mut exp_filled = None;
    for _ in 0..100 {
        now += Duration::from_millis(5);
        engine.tick(now);
        engine.pump(now);
        let out = engine.take_out();
        if let Some(wf) = pick!(out, WindowFilled).into_iter().next() {
            exp_filled = Some(wf);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let exp_filled = exp_filled.expect("expected WindowFilled");
    assert!(exp_filled.page_xxh3.is_empty());
    assert!(!exp_filled.has_row);
    assert!(exp_filled.rank_sums.is_empty());
    let exp_assembled = regions.staging.bytes(65536, exp_win_len).unwrap();
    packed::verify_units(&exp_world_offer.units, exp_assembled)
        .expect("assembled all-v4 export window must verify");

    drop(engine);
    drop(records1);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cancel_during_gathering_packed_completes_cleanly_for_put_and_export() {
    use super::super::{
        HostChain, HostPin, HostRecord,
        pins::{FilePin, FileSpan},
        rank::{Incoming, Msg, memory_links},
        shared::{PutRequest, PutSource},
        slice::SliceLayout,
    };
    use super::ranks::{Identity as RankIdentity, Ranks};
    use crate::{
        record::{self, Header},
        shared::{
            packed::{self, crc32},
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        },
    };

    let base = std::env::temp_dir().join(format!(
        "selene-engine-mp-cancel-gather-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let dir0 = base.join("r0");
    std::fs::create_dir_all(&dir0).unwrap();

    let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
    let world_geo = vec![single_geo[0].clone(), single_geo[0].clone()];
    let fp0 = crate::geometry::shard_fingerprint(&single_geo[0], 0, 2);
    let world_scope = super::super::pool_scope([1; 32], &world_geo).unwrap();

    let k = PrefixKey {
        consumed_tokens: 64,
        digest: [0x55; 16],
    };
    let p_pkt = b"r0-p0-compressed";
    let r_pkt = b"r0-row-compressed";
    let offer = PackedOffer {
        first_page: 0,
        units: vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: p_pkt.len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(p_pkt),
                original_crc: 101,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: r_pkt.len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(r_pkt),
                original_crc: 202,
                raw_xxh3: 0,
            },
        ],
    };
    let h4 = Header::new(
        &single_geo,
        [1; 32],
        fp0,
        k,
        None,
        [4; 16],
        1,
        std::time::SystemTime::now(),
    )
    .unwrap()
    .with_packed(offer)
    .unwrap();
    let mut file_bytes = h4.packed_metadata().unwrap();
    file_bytes.extend_from_slice(p_pkt);
    file_bytes.extend_from_slice(r_pkt);
    std::fs::write(dir0.join(record::file_name(&k)), file_bytes).unwrap();

    let (link0, mut link1) = memory_links();
    let slice_layout = Arc::new(SliceLayout::new(&world_scope.geometry).unwrap());
    let mut ranks = Ranks::new(
        vec![link0],
        slice_layout,
        RankIdentity {
            secret: [9; 32],
            nonce: [2; 16],
            fingerprint: world_scope.layout_fingerprint,
            gpus: vec![[5; 16], [6; 16]],
        },
    )
    .unwrap();
    ranks.bind([7; 16]);
    let mut copier = FakeCopier::new();
    copier.codec_profile = Some([0x77; 32]);
    let copier = Arc::new(Mutex::new(copier));
    let wake = Arc::new(Notify::new());
    let shared = Shared::new(wake.clone());
    let announce = Announcer::new(wake);
    let st = Arc::new(Settings {
        pool_name: Some("mp-cancel-test".into()),
        instance_id: [7; 16],
        nonce: [2; 16],
        gpu_uuids: vec![[5; 16], [6; 16]],
        scope: world_scope.clone(),
        scope_id: [3; 32],
        export_slots: 2,
        claim_slots: 2,
        context: 0,
        rank_secret: Some([9; 32]),
    });
    let mut engine = Engine::new(
        st,
        shared.clone(),
        announce,
        copier,
        Arc::new(NoRegistrar),
    );
    engine.set_ranks(ranks);
    let regions = Arc::new(Regions {
        arena: Region::heap(1 << 20),
        staging: Region::heap(1 << 20),
    });
    let mut now = Instant::now();

    let wait_msg = |end: &mut super::super::rank::RankLink| -> Msg {
        let mut got = Vec::new();
        for _ in 0..200 {
            end.poll_rank(&mut got);
            if let Some(Incoming::Message(m)) = got.into_iter().next() {
                return m;
            }
            got = Vec::new();
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out waiting for rank message");
    };
    assert!(matches!(wait_msg(&mut link1), Msg::Hello { .. }));
    assert!(link1.send_rank(Msg::AgentHello {
        rank: 1,
        world: 2,
        agent_nonce: vec![8; 16],
        layout: world_scope.layout_fingerprint.to_vec(),
        gpu_uuid: vec![6; 16],
    }));
    for _ in 0..50 {
        engine.pump(now);
        let mut got = Vec::new();
        link1.poll_rank(&mut got);
        if got.iter().any(|m| matches!(m, Incoming::Message(Msg::Bind { .. }))) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(link1.send_rank(Msg::Attached {
        manager_incarnation: MANAGER,
        generation: 1,
        mode: wire::RankMode::RankShared as i32,
    }));
    for _ in 0..50 {
        engine.pump(now);
        if engine.ranks.as_ref().unwrap().attached(MANAGER) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(engine.ranks.as_ref().unwrap().attached(MANAGER));

    let opened = wire::SessionOpened {
        codec: Some(wire::CodecCaps {
            envelope_revision: packed::REVISION,
            receive_profiles: vec![vec![0x77; 32]],
        }),
        status: wire::OpenStatus::OpenOk as i32,
        session_incarnation: SESSION,
        scope_id: vec![3; 32],
        export_slots: 2,
        readiness: Some(wire::ReadinessInfo {
            state: wire::ReadinessState::Ready as i32,
        }),
    };
    engine.session_opened(
        MANAGER,
        &opened,
        super::super::limits::wire_defaults(),
        Some(regions),
    );
    for _ in 0..4 {
        engine.pump(now);
    }
    let _ = engine.take_out();
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ResyncAck(wire::ResyncAck {})),
        },
    );
    let _ = engine.take_out();
    let mut ev = Vec::new(); shared.drain_events(&mut ev);

    struct PinPutBytes(FilePin, u64);
    impl super::super::exporter::PutBytes for PinPutBytes {
        fn min_first_page(&self) -> u64 {
            self.1
        }
        fn chain_records(&self) -> Option<Vec<HostRecord>> {
            Some(self.0.chain().records.clone())
        }
        fn fill(&mut self, first_page: u64, page_count: u32, row: bool, dst: &mut [u8]) -> Result<super::super::slice::SliceSums> {
            self.0.read(
                &super::super::exporter::HostWindow {
                    record: 0,
                    first_page: first_page as u32,
                    page_count,
                    row,
                },
                dst,
            )
        }
        fn record_packed_offer(&self, record: usize) -> Option<PackedOffer> {
            self.0.packed_offer_for(record)
        }
        fn record_literal_offer(&mut self, record: usize) -> Result<Option<PackedOffer>> {
            self.0.literal_packed_offer_for(record)
        }
        fn fill_packed(&mut self, first_page: u64, page_count: u32, row: bool, dst: &mut [u8]) -> Result<usize> {
            self.0.read_packed(
                &super::super::exporter::HostWindow {
                    record: 0,
                    first_page: first_page as u32,
                    page_count,
                    row,
                },
                dst,
            )
        }
    }
    let make_pin = || FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k,
                first_page: 0,
                pages: 1,
                row: true,
            }],
            total_pages: 1,
            row: true,
        },
        spans: vec![FileSpan::new(dir0.join(record::file_name(&k)), h4.clone())],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k],
        releases: crate::pool::Releases::default(),
    };

    // 1. Cancel Put while waiting for rank 1's PackedReply.
    let put_id = 404;
    engine.start_put(
        now,
        put_id,
        PutRequest {
            key: k,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Host(Box::new(PinPutBytes(make_pin(), 0))),
        },
    );
    assert!(matches!(wait_msg(&mut link1), Msg::PackedQuery { .. }));
    assert!(pick!(engine.take_out(), PutBegin).is_empty());

    engine.cancel_put(put_id);
    let mut events = Vec::new();
    shared.drain_events(&mut events);
    assert!(
        events.iter().any(|e| matches!(
            e,
            PoolEvent::Put {
                id,
                outcome: super::super::PutOutcome::Cancelled,
            } if *id == put_id
        )),
        "cancelling Put during GatheringPacked must emit PutOutcome::Cancelled immediately, got {events:?}"
    );
    assert!(pick!(engine.take_out(), PutBegin).is_empty());

    // 2. Cancel host Export while waiting for rank 1's PackedReply.
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ExportRequest(wire::ExportRequest {
                export_id: 88,
                claim_id: 2,
                session_incarnation: SESSION,
                key: Some(super::super::codec::key_to(k)),
                tier: wire::Tier::Nvme as i32,
                begin_tokens: 0,
                want_row: true,
                pin_deadline_ms: 5000,
                reserved_bytes: 0,
                channel: None,
                rank_channels: Vec::new(),
            })),
        },
    );
    engine.on_host_pinned(ExportId(88), Box::new(make_pin()));
    assert!(matches!(wait_msg(&mut link1), Msg::PackedQuery { .. }));
    assert!(pick!(engine.take_out(), PinAck).is_empty());

    now += Duration::from_millis(5);
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ExportCancel(wire::ExportCancel {
                export_id: 88,
                reason: wire::ClaimReason::Cancelled as i32,
            })),
        },
    );
    let acks = pick!(engine.take_out(), PinAck);
    assert_eq!(acks.len(), 1);
    assert_eq!(acks[0].export_id, 88);
    assert_eq!(acks[0].result, wire::PinResult::Refused as i32);
    assert_eq!(acks[0].refusal, wire::ClaimReason::Cancelled as i32);

    // 3. Page-only Put (row = false) on a pin that retains its row on disk must strip
    //    rank 0's Row unit so merge_rank_offers(..., row = false) succeeds.
    let put_page_only = 405;
    engine.start_put(
        now,
        put_page_only,
        PutRequest {
            key: k,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: false,
            packed: None,
            source: PutSource::Host(Box::new(PinPutBytes(make_pin(), 0))),
        },
    );
    let Msg::PackedQuery {
        query: q_po,
        records: q_po_recs,
    } = wait_msg(&mut link1)
    else {
        panic!("expected PackedQuery for page-only put");
    };
    assert!(!q_po_recs[0].row);
    let r1_po_offer = PackedOffer {
        first_page: 0,
        units: vec![PackedUnit {
            kind: Kind::Page as i32,
            logical_index: 0,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![0x77; 32],
            original_length: 4096,
            stored_length: b"r1-p0".len() as u64,
            replicas: Vec::new(),
            stored_crc: crc32(b"r1-p0"),
            original_crc: 303,
            raw_xxh3: 0,
        }],
    };
    assert!(link1.send_rank(Msg::PackedReply {
        query: q_po,
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(r1_po_offer))],
    }));
    let mut po_begins = Vec::new();
    for _ in 0..50 {
        engine.pump(now);
        po_begins = pick!(engine.take_out(), PutBegin);
        if !po_begins.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(po_begins.len(), 1, "page-only packed put must emit PutBegin");
    let po_offer = po_begins[0].packed.as_ref().expect("merged page-only PackedOffer");
    assert_eq!(po_offer.units.len(), 2);
    assert!(po_offer.units.iter().all(|u| u.kind == Kind::Page as i32));
    engine.cancel_put(put_page_only);
    let _ = engine.take_out();

    // 4. All-raw Export where a raw-only peer replies (false, None) must succeed as raw PinAck.
    let k_raw = PrefixKey {
        consumed_tokens: 64,
        digest: [0x66; 16],
    };
    let h_raw = Header::new(
        &single_geo,
        [1; 32],
        fp0,
        k_raw,
        None,
        [4; 16],
        1,
        std::time::SystemTime::now(),
    )
    .unwrap();
    let raw_pin = FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k_raw,
                first_page: 0,
                pages: 1,
                row: true,
            }],
            total_pages: 1,
            row: true,
        },
        spans: vec![FileSpan::new(dir0.join(record::file_name(&k_raw)), h_raw)],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k_raw],
        releases: crate::pool::Releases::default(),
    };
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ExportRequest(wire::ExportRequest {
                export_id: 89,
                claim_id: 3,
                session_incarnation: SESSION,
                key: Some(super::super::codec::key_to(k_raw)),
                tier: wire::Tier::Nvme as i32,
                begin_tokens: 0,
                want_row: true,
                pin_deadline_ms: 5000,
                reserved_bytes: 0,
                channel: None,
                rank_channels: Vec::new(),
            })),
        },
    );
    engine.on_host_pinned(ExportId(89), Box::new(raw_pin));
    let Msg::PackedQuery { query: q_raw, .. } = wait_msg(&mut link1) else {
        panic!("expected PackedQuery for raw export");
    };
    assert!(link1.send_rank(Msg::PackedReply {
        query: q_raw,
        ok: true,
        error: String::new(),
        entries: vec![(false, None)],
    }));
    let mut raw_acks = Vec::new();
    for _ in 0..50 {
        engine.pump(now);
        raw_acks = pick!(engine.take_out(), PinAck);
        if !raw_acks.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(raw_acks.len(), 1);
    assert_eq!(raw_acks[0].export_id, 89);
    assert_eq!(raw_acks[0].result, wire::PinResult::Pinned as i32);
    assert!(raw_acks[0].records[0].packed.is_none());
    assert!(matches!(wait_msg(&mut link1), Msg::Open { .. }));

    // 5. Suffix-only page-only Put where chain_records() holds only the child record [2, 4)
    //    of a 4-page chain (min_first_page = 2, row = false) must still issue PackedQuery
    //    and emit a merged PutBegin with first_page = 2.
    let k_parent = PrefixKey {
        consumed_tokens: 128,
        digest: [0x71; 16],
    };
    let k_child = PrefixKey {
        consumed_tokens: 256,
        digest: [0x72; 16],
    };
    let r0_child_offer = PackedOffer {
        first_page: 2,
        units: vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 2,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: b"r0-p2".len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(b"r0-p2"),
                original_crc: 401,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 3,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: b"r0-p3".len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(b"r0-p3"),
                original_crc: 402,
                raw_xxh3: 0,
            },
        ],
    };
    let h_child = Header::new(
        &single_geo,
        [1; 32],
        fp0,
        k_child,
        Some(k_parent),
        [4; 16],
        2,
        std::time::SystemTime::now(),
    )
    .unwrap()
    .with_packed(r0_child_offer)
    .unwrap();
    let child_pin = FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k_child,
                first_page: 0,
                pages: 2,
                row: false,
            }],
            total_pages: 2,
            row: false,
        },
        spans: vec![FileSpan::new(dir0.join(record::file_name(&k_child)), h_child)],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k_child],
        releases: crate::pool::Releases::default(),
    };
    let put_suffix = 406;
    engine.start_put(
        now,
        put_suffix,
        PutRequest {
            key: k_child,
            parent: Some(k_parent),
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 4,
            tail_pages: 2,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: false,
            packed: None,
            source: PutSource::Host(Box::new(PinPutBytes(child_pin, 2))),
        },
    );
    let Msg::PackedQuery {
        query: q_suf,
        records: q_suf_recs,
    } = wait_msg(&mut link1)
    else {
        panic!("expected PackedQuery for child-only suffix put");
    };
    assert_eq!(q_suf_recs.len(), 1);
    assert_eq!(q_suf_recs[0].pages, 2);
    assert!(!q_suf_recs[0].row);
    let r1_child_offer = PackedOffer {
        first_page: 2,
        units: vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 2,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: b"r1-p2".len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(b"r1-p2"),
                original_crc: 403,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 3,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: b"r1-p3".len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(b"r1-p3"),
                original_crc: 404,
                raw_xxh3: 0,
            },
        ],
    };
    assert!(link1.send_rank(Msg::PackedReply {
        query: q_suf,
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(r1_child_offer))],
    }));
    let mut suf_begins = Vec::new();
    for _ in 0..50 {
        engine.pump(now);
        suf_begins = pick!(engine.take_out(), PutBegin);
        if !suf_begins.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(suf_begins.len(), 1, "child-only suffix put must emit PutBegin");
    let suf_offer = suf_begins[0].packed.as_ref().expect("merged suffix PackedOffer");
    assert_eq!(suf_offer.first_page, 2);
    assert_eq!(suf_offer.units.len(), 4);
    engine.cancel_put(put_suffix);
    let _ = engine.take_out();

    drop(engine);
    let _ = std::fs::remove_dir_all(&base);
}

fn open_mp_packed_engine(
    pool_name: &str,
) -> (
    Engine,
    Arc<Shared>,
    super::super::rank::RankLink,
    Instant,
) {
    use super::super::{
        rank::{Incoming, Msg, memory_links},
        slice::SliceLayout,
    };
    use super::ranks::{Identity as RankIdentity, Ranks};
    use crate::shared::packed;

    let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
    let world_geo = vec![single_geo[0].clone(), single_geo[0].clone()];
    let world_scope = super::super::pool_scope([1; 32], &world_geo).unwrap();
    let (link0, mut link1) = memory_links();
    let slice_layout = Arc::new(SliceLayout::new(&world_scope.geometry).unwrap());
    let mut ranks = Ranks::new(
        vec![link0],
        slice_layout,
        RankIdentity {
            secret: [9; 32],
            nonce: [2; 16],
            fingerprint: world_scope.layout_fingerprint,
            gpus: vec![[5; 16], [6; 16]],
        },
    )
    .unwrap();
    ranks.bind([7; 16]);
    let mut copier = FakeCopier::new();
    copier.codec_profile = Some([0x77; 32]);
    let copier = Arc::new(Mutex::new(copier));
    let wake = Arc::new(Notify::new());
    let shared = Shared::new(wake.clone());
    let announce = Announcer::new(wake);
    let st = Arc::new(Settings {
        pool_name: Some(pool_name.into()),
        instance_id: [7; 16],
        nonce: [2; 16],
        gpu_uuids: vec![[5; 16], [6; 16]],
        scope: world_scope.clone(),
        scope_id: [3; 32],
        export_slots: 2,
        claim_slots: 2,
        context: 0,
        rank_secret: Some([9; 32]),
    });
    let mut engine = Engine::new(st, shared.clone(), announce, copier, Arc::new(NoRegistrar));
    engine.set_ranks(ranks);
    let regions = Arc::new(Regions {
        arena: Region::heap(1 << 20),
        staging: Region::heap(1 << 20),
    });
    let now = Instant::now();
    let mut got = Vec::new();
    for _ in 0..200 {
        link1.poll_rank(&mut got);
        if got
            .drain(..)
            .any(|m| matches!(m, Incoming::Message(Msg::Hello { .. })))
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(link1.send_rank(Msg::AgentHello {
        rank: 1,
        world: 2,
        agent_nonce: vec![8; 16],
        layout: world_scope.layout_fingerprint.to_vec(),
        gpu_uuid: vec![6; 16],
    }));
    for _ in 0..50 {
        engine.pump(now);
        let mut got = Vec::new();
        link1.poll_rank(&mut got);
        if got
            .iter()
            .any(|m| matches!(m, Incoming::Message(Msg::Bind { .. })))
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(link1.send_rank(Msg::Attached {
        manager_incarnation: MANAGER,
        generation: 1,
        mode: wire::RankMode::RankShared as i32,
    }));
    for _ in 0..50 {
        engine.pump(now);
        if engine.ranks.as_ref().unwrap().attached(MANAGER) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let opened = wire::SessionOpened {
        codec: Some(wire::CodecCaps {
            envelope_revision: packed::REVISION,
            receive_profiles: vec![vec![0x77; 32]],
        }),
        status: wire::OpenStatus::OpenOk as i32,
        session_incarnation: SESSION,
        scope_id: vec![3; 32],
        export_slots: 2,
        readiness: Some(wire::ReadinessInfo {
            state: wire::ReadinessState::Ready as i32,
        }),
    };
    engine.session_opened(
        MANAGER,
        &opened,
        super::super::limits::wire_defaults(),
        Some(regions),
    );
    for _ in 0..4 {
        engine.pump(now);
    }
    let _ = engine.take_out();
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::ResyncAck(wire::ResyncAck {})),
        },
    );
    let _ = engine.take_out();
    let mut ev = Vec::new();
    shared.drain_events(&mut ev);
    (engine, shared, link1, now)
}

struct TestPinPutBytes(super::super::pins::FilePin, u64);
impl super::super::exporter::PutBytes for TestPinPutBytes {
    fn min_first_page(&self) -> u64 {
        self.1
    }
    fn chain_records(&self) -> Option<Vec<super::super::HostRecord>> {
        Some(self.0.chain.records.clone())
    }
    fn fill(
        &mut self,
        first_page: u64,
        page_count: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<super::super::slice::SliceSums> {
        use super::super::HostPin;
        self.0.read(
            &super::super::exporter::HostWindow {
                record: 0,
                first_page: first_page as u32,
                page_count,
                row,
            },
            dst,
        )
    }
    fn record_packed_offer(&self, record: usize) -> Option<wire::PackedOffer> {
        use super::super::HostPin;
        self.0.packed_offer_for(record)
    }
    fn record_literal_offer(&mut self, record: usize) -> Result<Option<wire::PackedOffer>> {
        use super::super::HostPin;
        self.0.literal_packed_offer_for(record)
    }
    fn fill_packed(
        &mut self,
        first_page: u64,
        page_count: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        use super::super::HostPin;
        self.0.read_packed(
            &super::super::exporter::HostWindow {
                record: 0,
                first_page: first_page as u32,
                page_count,
                row,
            },
            dst,
        )
    }
}

#[test]
fn concurrent_puts_preserve_put_begin_order_across_async_packed_gather() {
    use super::super::{
        HostChain, HostRecord,
        pins::{FilePin, FileSpan},
        rank::{Incoming, Msg},
        shared::{PutRequest, PutSource},
    };
    use crate::{
        record::{self, Header},
        shared::{
            packed::crc32,
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        },
    };

    let base = std::env::temp_dir().join(format!(
        "selene-engine-put-begin-order-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let dir0 = base.join("r0");
    std::fs::create_dir_all(&dir0).unwrap();

    let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
    let fp0 = crate::geometry::shard_fingerprint(&single_geo[0], 0, 2);

    let write_v4 = |k: PrefixKey, tag: &[u8]| -> (Header, std::path::PathBuf) {
        let offer = PackedOffer {
            first_page: 0,
            units: vec![
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x77; 32],
                    original_length: 4096,
                    stored_length: tag.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(tag),
                    original_crc: 1,
                    raw_xxh3: 0,
                },
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![0x77; 32],
                    original_length: 4096,
                    stored_length: tag.len() as u64,
                    replicas: Vec::new(),
                    stored_crc: crc32(tag),
                    original_crc: 2,
                    raw_xxh3: 0,
                },
            ],
        };
        let h = Header::new(
            &single_geo,
            [1; 32],
            fp0,
            k,
            None,
            [4; 16],
            1,
            std::time::SystemTime::now(),
        )
        .unwrap()
        .with_packed(offer)
        .unwrap();
        let path = dir0.join(record::file_name(&k));
        let mut bytes = h.packed_metadata().unwrap();
        bytes.extend_from_slice(tag);
        bytes.extend_from_slice(tag);
        std::fs::write(&path, bytes).unwrap();
        (h, path)
    };

    let k1 = PrefixKey { consumed_tokens: 64, digest: [0x11; 16] };
    let k2 = PrefixKey { consumed_tokens: 64, digest: [0x22; 16] };
    let k3 = PrefixKey { consumed_tokens: 64, digest: [0x33; 16] };
    let (h1, p1) = write_v4(k1, b"r0-k1");
    let (h2, p2) = write_v4(k2, b"r0-k2");
    let (h3, p3) = write_v4(k3, b"r0-k3");

    let (mut engine, _shared, mut link1, mut now) = open_mp_packed_engine("mp-begin-order");

    let wait_query = |end: &mut super::super::rank::RankLink| -> u64 {
        let mut got = Vec::new();
        for _ in 0..200 {
            end.poll_rank(&mut got);
            for item in got.drain(..) {
                if let Incoming::Message(Msg::PackedQuery { query, .. }) = item {
                    return query;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out waiting for PackedQuery");
    };

    let make_req = |k: PrefixKey, h: Header, path: std::path::PathBuf| -> PutRequest {
        let pin = FilePin {
            chain: HostChain {
                records: vec![HostRecord {
                    key: k,
                    first_page: 0,
                    pages: 1,
                    row: true,
                }],
                total_pages: 1,
                row: true,
            },
            spans: vec![FileSpan::new(path, h)],
            page_bytes: 4096,
            row_bytes: 4096,
            keys: vec![k],
            releases: crate::pool::Releases::default(),
        };
        PutRequest {
            key: k,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Host(Box::new(TestPinPutBytes(pin, 0))),
        }
    };

    let peer_offer = |tag: &[u8]| PackedOffer {
        first_page: 0,
        units: vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: tag.len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(tag),
                original_crc: 10,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: tag.len() as u64,
                replicas: Vec::new(),
                stored_crc: crc32(tag),
                original_crc: 20,
                raw_xxh3: 0,
            },
        ],
    };

    // Case A: Put 101 (held open) and Put 102 (gather finishes first).
    // Put 102 MUST NOT emit PutBegin before Put 101.
    engine.start_put(now, 101, make_req(k1, h1, p1));
    let q1 = wait_query(&mut link1);
    engine.start_put(now, 102, make_req(k2, h2, p2));
    let q2 = wait_query(&mut link1);

    assert!(link1.send_rank(Msg::PackedReply {
        query: q2,
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(peer_offer(b"r1-k2")))],
    }));
    for _ in 0..20 {
        engine.pump(now);
        std::thread::sleep(Duration::from_millis(2));
    }
    let premature = pick!(engine.take_out(), PutBegin);
    assert!(
        premature.is_empty(),
        "Put 102 must wait for earlier Put 101 before emitting PutBegin: {premature:?}"
    );

    assert!(link1.send_rank(Msg::PackedReply {
        query: q1,
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(peer_offer(b"r1-k1")))],
    }));
    let mut emitted = Vec::new();
    for _ in 0..50 {
        engine.pump(now);
        emitted.extend(pick!(engine.take_out(), PutBegin).into_iter().map(|b| b.put_id));
        if emitted.len() >= 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(emitted, vec![101, 102]);

    // Case B: Cancel Put 103 while Put 104 is queued behind it -> Put 104 flushes immediately
    // without emitting PutCancel(103).
    now += Duration::from_millis(1);
    engine.start_put(now, 103, make_req(k3, h3.clone(), p3.clone()));
    let _q3 = wait_query(&mut link1);
    engine.start_put(now, 104, make_req(k3, h3, p3));
    let q4 = wait_query(&mut link1);
    assert!(link1.send_rank(Msg::PackedReply {
        query: q4,
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(peer_offer(b"r1-k4")))],
    }));
    for _ in 0..20 {
        engine.pump(now);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(pick!(engine.take_out(), PutBegin).is_empty());

    engine.cancel_put(103);
    engine.pump(now);
    let out = engine.take_out();
    let begins: Vec<u64> = out
        .iter()
        .filter_map(|m| match &m.m {
            Some(Out::PutBegin(b)) => Some(b.put_id),
            _ => None,
        })
        .collect();
    assert_eq!(begins, vec![104], "cancelling Put 103 must flush Put 104");
    assert!(
        !out
            .iter()
            .any(|m| matches!(&m.m, Some(Out::PutCancel(c)) if c.put_id == 103)),
        "Put 103 was never sent to the manager so must not emit PutCancel"
    );

    drop(engine);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn rank0_mixed_raw_local_packed_peer_uses_meta_worker_and_discards_cancelled_reply() {
    use super::super::{
        HostChain, HostRecord,
        pins::{FilePin, FileSpan},
        rank::{Incoming, Msg},
        shared::{PutRequest, PutSource},
    };
    use crate::{
        record::{self, Header},
        shared::{
            packed::crc32,
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        },
    };

    let base = std::env::temp_dir().join(format!(
        "selene-engine-meta-worker-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let dir0 = base.join("r0");
    std::fs::create_dir_all(&dir0).unwrap();

    let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
    let fp0 = crate::geometry::shard_fingerprint(&single_geo[0], 0, 2);

    // Rank 0 holds a RAW v3 file on disk while rank 1 holds a packed v4 file.
    let k = PrefixKey { consumed_tokens: 64, digest: [0x44; 16] };
    let raw_h = Header::new(
        &single_geo,
        [1; 32],
        fp0,
        k,
        None,
        [4; 16],
        1,
        std::time::SystemTime::now(),
    )
    .unwrap();
    let raw_path = dir0.join(record::file_name(&k));
    let mut raw_bytes = vec![0u8; raw_h.length_with_row() as usize];
    raw_bytes[..4096].copy_from_slice(&raw_h.encode().unwrap());
    raw_bytes[4096..8192].fill(0x2A);
    raw_bytes[8192..12288].fill(0x3B);
    std::fs::write(&raw_path, &raw_bytes).unwrap();

    let (mut engine, _shared, mut link1, now) = open_mp_packed_engine("mp-meta-worker");
    let releases = crate::pool::Releases::default();
    let pin = FilePin {
        chain: HostChain {
            records: vec![HostRecord {
                key: k,
                first_page: 0,
                pages: 1,
                row: true,
            }],
            total_pages: 1,
            row: true,
        },
        spans: vec![FileSpan::new(raw_path, raw_h)],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![k],
        releases: releases.clone(),
    };
    engine.start_put(
        now,
        201,
        PutRequest {
            key: k,
            parent: None,
            ancestor_keys: Vec::new(),
            bucket: [4; 16],
            chain_pages: 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Host(Box::new(TestPinPutBytes(pin, 0))),
        },
    );

    let mut q = None;
    for _ in 0..200 {
        let mut got = Vec::new();
        link1.poll_rank(&mut got);
        for item in got {
            if let Incoming::Message(Msg::PackedQuery { query, .. }) = item {
                q = Some(query);
            }
        }
        if q.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let peer_offer = PackedOffer {
        first_page: 0,
        units: vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: 5,
                replicas: Vec::new(),
                stored_crc: crc32(b"r1p0!"),
                original_crc: 10,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: 5,
                replicas: Vec::new(),
                stored_crc: crc32(b"r1row"),
                original_crc: 20,
                raw_xxh3: 0,
            },
        ],
    };
    assert!(link1.send_rank(Msg::PackedReply {
        query: q.unwrap(),
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(peer_offer))],
    }));
    // MetaWorker asynchronously reads rank 0's raw file and produces Literal units,
    // merging with rank 1's v4 packet units.
    let mut begins = Vec::new();
    for _ in 0..100 {
        engine.pump(now);
        begins = pick!(engine.take_out(), PutBegin);
        if !begins.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(begins.len(), 1);
    assert_eq!(begins[0].put_id, 201);
    let merged = begins[0].packed.as_ref().expect("merged mixed-format offer");
    assert_eq!(merged.units.len(), 4);
    assert_eq!(merged.units[0].representation, Representation::Literal as i32);
    assert_eq!(merged.units[1].representation, Representation::Packet as i32);
    assert_eq!(merged.units[2].representation, Representation::Literal as i32);
    assert_eq!(merged.units[3].representation, Representation::Packet as i32);

    engine.cancel_put(201);
    engine.pump(now);
    let _ = engine.take_out();
    assert_eq!(releases.drain(), vec![k]);

    drop(engine);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn multi_record_packed_put_falls_back_to_longest_fitting_child_suffix_on_limit() {
    use super::super::{
        HostChain, HostRecord,
        pins::{FilePin, FileSpan},
        rank::{Incoming, Msg},
        shared::{PutRequest, PutSource},
    };
    use crate::{
        record::{self, Header},
        shared::{
            packed::crc32,
            wire::{
                PackedOffer, PackedUnit,
                packed_unit::{Kind, Representation},
            },
        },
    };

    let base = std::env::temp_dir().join(format!(
        "selene-engine-suffix-limit-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let dir0 = base.join("r0");
    std::fs::create_dir_all(&dir0).unwrap();

    let single_geo = vec![geometry(64, &[("kv", 4096)], 4096)];
    let fp0 = crate::geometry::shard_fingerprint(&single_geo[0], 0, 2);

    // Parent has 8,192 pages (16,384 units across 2 ranks); child has 1 page + row (4 units).
    // Combined chain = 16,388 > MAX_UNITS (16,384), while child alone = 4 <= MAX_UNITS.
    let parent_pages = 8192u32;
    let kp = PrefixKey {
        consumed_tokens: u64::from(parent_pages) * 64,
        digest: [0x91; 16],
    };
    let kc = PrefixKey {
        consumed_tokens: u64::from(parent_pages + 1) * 64,
        digest: [0x92; 16],
    };

    let make_units = |first: u32, count: u32, with_row: bool| -> Vec<PackedUnit> {
        let mut units = Vec::with_capacity(count as usize + usize::from(with_row));
        for p in 0..count {
            units.push(PackedUnit {
                kind: Kind::Page as i32,
                logical_index: u64::from(first + p),
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: 1,
                replicas: Vec::new(),
                stored_crc: crc32(b"x"),
                original_crc: 1,
                raw_xxh3: 0,
            });
        }
        if with_row {
            units.push(PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x77; 32],
                original_length: 4096,
                stored_length: 1,
                replicas: Vec::new(),
                stored_crc: crc32(b"r"),
                original_crc: 2,
                raw_xxh3: 0,
            });
        }
        units
    };

    let hp_offer = PackedOffer {
        first_page: 0,
        units: make_units(0, parent_pages, false),
    };
    let hp = Header::new(
        &single_geo,
        [1; 32],
        fp0,
        kp,
        None,
        [4; 16],
        parent_pages,
        std::time::SystemTime::now(),
    )
    .unwrap()
    .with_packed(hp_offer.clone())
    .unwrap();
    let hc_offer = PackedOffer {
        first_page: u64::from(parent_pages),
        units: make_units(parent_pages, 1, true),
    };
    let hc = Header::new(
        &single_geo,
        [1; 32],
        fp0,
        kc,
        Some(kp),
        [4; 16],
        1,
        std::time::SystemTime::now(),
    )
    .unwrap()
    .with_packed(hc_offer.clone())
    .unwrap();

    let (mut engine, _shared, mut link1, now) = open_mp_packed_engine("mp-suffix-limit");
    let pin = FilePin {
        chain: HostChain {
            records: vec![
                HostRecord {
                    key: kp,
                    first_page: 0,
                    pages: parent_pages,
                    row: false,
                },
                HostRecord {
                    key: kc,
                    first_page: 0,
                    pages: 1,
                    row: true,
                },
            ],
            total_pages: u64::from(parent_pages) + 1,
            row: true,
        },
        spans: vec![
            FileSpan::new(dir0.join(record::file_name(&kp)), hp),
            FileSpan::new(dir0.join(record::file_name(&kc)), hc),
        ],
        page_bytes: 4096,
        row_bytes: 4096,
        keys: vec![kp, kc],
        releases: crate::pool::Releases::default(),
    };
    engine.start_put(
        now,
        301,
        PutRequest {
            key: kc,
            parent: Some(kp),
            ancestor_keys: vec![kp],
            bucket: [4; 16],
            chain_pages: u64::from(parent_pages) + 1,
            tail_pages: 1,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Host(Box::new(TestPinPutBytes(pin, 0))),
        },
    );

    let mut q = None;
    for _ in 0..200 {
        let mut got = Vec::new();
        link1.poll_rank(&mut got);
        for item in got {
            if let Incoming::Message(Msg::PackedQuery { query, .. }) = item {
                q = Some(query);
            }
        }
        if q.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(link1.send_rank(Msg::PackedReply {
        query: q.unwrap(),
        ok: true,
        error: String::new(),
        entries: vec![(true, Some(hp_offer)), (true, Some(hc_offer))],
    }));
    let mut begins = Vec::new();
    for _ in 0..50 {
        engine.pump(now);
        begins = pick!(engine.take_out(), PutBegin);
        if !begins.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(begins.len(), 1);
    assert_eq!(begins[0].put_id, 301);
    let offer = begins[0].packed.as_ref().expect("fallback child suffix offer");
    assert_eq!(
        offer.first_page,
        u64::from(parent_pages),
        "must fall back to child-only suffix when full chain exceeds MAX_UNITS"
    );
    assert_eq!(offer.units.len(), 4);

    // Cold manager accepting at first_page = 0 (< suffix_first) must fail closed as permanent
    // refusal rather than attempting a raw put on a packed source.
    let _ = engine.handle(
        now,
        wire::ServerMessage {
            header: Some(wire::Header {
                manager_incarnation: MANAGER,
                session_incarnation: SESSION,
            }),
            m: Some(In::PutAccept(wire::PutAccept {
                put_id: 301,
                first_page: 0,
                record_bytes: 16384,
                packed: false,
                ..Default::default()
            })),
        },
    );
    engine.pump(now);
    let mut events = Vec::new();
    _shared.drain_events(&mut events);
    assert!(
        events.iter().any(|e| matches!(
            e,
            PoolEvent::Put {
                id: 301,
                outcome: super::super::PutOutcome::Refused(_),
            }
        )),
        "acceptance below suffix_first must permanently refuse the put, got {events:?}"
    );

    drop(engine);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn direct_gpu_put_copies_only_unheld_tail_pages_with_exact_checksums() {
    use super::super::{PutRequest, PutSource, codec};
    let mut rig = Rig::new();
    rig.open();
    let p2_bytes = vec![0x22u8; PAGE as usize];
    let p3_bytes = vec![0x33u8; PAGE as usize];
    let row_bytes = vec![0x77u8; ROW as usize];
    {
        let mut c = rig.copier.lock().unwrap();
        c.gpu_pages.insert(0, vec![0xAA; PAGE as usize]);
        c.gpu_pages.insert(1, vec![0xBB; PAGE as usize]);
        c.gpu_pages.insert(2, p2_bytes.clone());
        c.gpu_pages.insert(3, p3_bytes.clone());
        c.gpu_rows.insert(7, row_bytes.clone());
    }
    let parent = key(2 * 64, 1);
    let child = key(4 * 64, 2);
    rig.engine.start_put(
        rig.now,
        11,
        PutRequest {
            key: child,
            parent: Some(parent),
            ancestor_keys: vec![parent],
            bucket: [4; 16],
            chain_pages: 4,
            tail_pages: 2,
            capture_role: crate::CaptureRole::Endpoint,
            child_paths: 0,
            descendant_row: false,
            next_child: None,
            row: true,
            packed: None,
            source: PutSource::Gpu {
                pages: vec![PageId(0), PageId(1), PageId(2), PageId(3)],
                slot: StateSlotId(7),
            },
        },
    );
    // PutBegin goes out with ancestor_keys BEFORE any GPU D2H job is submitted.
    assert!(rig.copier.lock().unwrap().submitted.is_empty());
    let begins = pick!(rig.engine.take_out(), PutBegin);
    assert_eq!(begins.len(), 1);
    assert_eq!(begins[0].ancestor_keys.len(), 1);

    // Manager already holds `parent` (pages 0..2), so it accepts at first_page = 2.
    let header = crate::record::Header::new(
        &rig.engine.st.scope.record_geometry(),
        [1; 32],
        [2; 16],
        child,
        Some(parent),
        [4; 16],
        2,
        std::time::SystemTime::now(),
    )
    .unwrap();
    rig.send(In::PutAccept(wire::PutAccept {
        put_id: 11,
        first_page: 2,
        has_parent: true,
        parent: Some(codec::key_to(parent)),
        record_bytes: header.length_with_row(),
        capture_role: crate::CaptureRole::Endpoint as i32,
        ..Default::default()
    }));
    rig.send(In::PutGrant(wire::PutGrant {
        put_id: 11,
        window: Some(wire::WindowSpec {
            index: 0,
            region: wire::Region::Arena as i32,
            offset: 4096,
            length: 2 * PAGE + ROW,
            record: 0,
            first_page: 0,
            page_count: 2,
            row: true,
            packed: None,
        }),
    }));
    rig.engine.pump(rig.now);

    // Copier MUST copy ONLY pages 2 and 3 + row slot 7 (never pages 0 or 1).
    {
        let mut c = rig.copier.lock().unwrap();
        assert_eq!(c.submitted.len(), 1);
        let copied_pages: Vec<PageId> = c.submitted[0].pages.iter().map(|(p, _)| *p).collect();
        assert_eq!(copied_pages, vec![PageId(2), PageId(3)]);
        assert_eq!(c.submitted[0].row.as_ref().unwrap().0, StateSlotId(7));
        c.complete_all();
    }
    rig.engine.pump(rig.now);

    let out = rig.engine.take_out();
    let filled = pick!(out.clone(), PutFilled);
    assert_eq!(filled.len(), 1);
    assert_eq!(
        filled[0].page_xxh3,
        vec![
            crate::record::checksum(&p2_bytes),
            crate::record::checksum(&p3_bytes),
        ]
    );
    assert!(filled[0].has_row);
    assert_eq!(filled[0].row_xxh3, crate::record::checksum(&row_bytes));
    let commits = pick!(out, PutCommit);
    assert_eq!(commits.len(), 1);

    rig.send(In::Stored(wire::Stored {
        put_id: 11,
        bytes: header.length_with_row(),
    }));
    rig.engine.pump(rig.now);
    let mut events = Vec::new();
    rig.shared.drain_events(&mut events);
    assert!(matches!(
        events.as_slice(),
        [PoolEvent::Put {
            id: 11,
            outcome: super::super::PutOutcome::Stored {
                pages: 2,
                linked: Some(p),
                ..
            },
        }] if *p == parent
    ));
}
