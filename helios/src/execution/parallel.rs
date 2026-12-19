/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native rank coordination over process-local CUDA executors and control sockets.

#[cfg(all(test, target_os = "linux", feature = "runtime-core"))]
mod cuda_tests;
#[cfg(test)]
mod socket_tests;
#[cfg(test)]
mod tests;
pub(super) mod wire;

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, OwnedUpload, RankStream, SleepController,
    SleepLevel, SleepOutcome, Upload, WakeOutcome,
    kv_migration::{KvMigrationOutcome, KvMigrationStart},
    threaded::protocol,
    watchdog::{
        RankWedgeWatchdog, WATCHDOG_GRACE, WATCHDOG_POLL, WatchdogCallGuard, WatchdogState,
    },
};
use crate::{AdmissionError, Error, Result, Shutdown, cache::Fence, offload::OffloadPriority};
use wire::*;

fn encode_recoverable_error(err: &Error) -> Vec<u8> {
    let code = match err {
        Error::Admission(AdmissionError::Capacity(_) | AdmissionError::Unavailable(_)) => {
            REPLY_RECOVERABLE_CAPACITY
        }
        _ => REPLY_RECOVERABLE_INVALID,
    };
    let msg = err.to_string();
    let mut out = Vec::with_capacity(1 + msg.len());
    out.push(code);
    out.extend_from_slice(msg.as_bytes());
    out
}

fn decode_recoverable_status<'a>(rank: usize, reply: &'a [u8]) -> Result<&'a [u8]> {
    let (&status, rest) = reply
        .split_first()
        .ok_or_else(|| invalid(format!("rank {rank} returned empty sleep/wake reply")))?;
    match status {
        REPLY_OK => Ok(rest),
        REPLY_RECOVERABLE_INVALID => Err(Error::admission(
            AdmissionError::Invalid,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        REPLY_RECOVERABLE_CAPACITY => Err(Error::admission(
            AdmissionError::Capacity,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        other => Err(invalid(format!(
            "rank {rank} returned unknown sleep/wake status {other}"
        ))),
    }
}

/// Short spin window before falling back to kernel socket polling, keeping
/// fast local/LAN handoffs free of sleep wakeup latency.
const HANDOFF_SPIN_BUDGET: Duration = Duration::from_micros(30);
/// Maximum coordinator socket wait slice while waiting on peer `READY` or `COMPLETE`.
#[cfg(unix)]
const COORDINATOR_HANDOFF_POLL_SLICE: Duration = Duration::from_micros(250);
/// Maximum peer socket wait slice while waiting purely on `COMMIT` after `READY`.
#[cfg(unix)]
const PEER_COMMIT_POLL_SLICE: Duration = Duration::from_millis(100);

/// Poll interval while an asynchronous KV migration is in flight without an active GPU frame.
/// Starts short so small copies complete promptly, then widens to bound wakeups during multi-ms
/// PCIe batches while `poll_readable_once` still wakes immediately on socket traffic.
fn migration_poll_slice(waited: Duration) -> Duration {
    if waited < Duration::from_millis(1) {
        Duration::from_micros(50)
    } else if waited < Duration::from_millis(5) {
        Duration::from_micros(250)
    } else {
        Duration::from_millis(1)
    }
}

fn peer_migration_active<E: ParallelRankEngine>(
    migration_started: Option<Instant>,
    executor: &E,
) -> bool {
    migration_started.is_some() || executor.migration_in_flight()
}

fn finish_undrained_migration_exit(root_error: Error, drain_result: Result<()>) -> Error {
    match drain_result {
        Ok(()) => root_error,
        Err(drain_error) => invalid(format!(
            "{root_error} (frame drain also failed: {drain_error})"
        )),
    }
}

struct Peer {
    channel: Channel,
}

struct Pending {
    fence: Fence,
    graph: usize,
    requires_empty_queue: bool,
    blocks_following: bool,
    uploads: Vec<OwnedUpload>,
    dispatched: Instant,
    committed: bool,
    queued: bool,
    ready: Vec<bool>,
    completions: Vec<Option<FrameCompletion>>,
    peer_output_digests: Vec<Vec<protocol::OutputDigest>>,
}
impl Pending {
    fn uploads(&self) -> Vec<Upload<'_>> {
        self.uploads.iter().map(|upload| Upload {
            buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
        }).collect()
    }
}
impl protocol::PendingFrame for Pending {
    fn fence(&self) -> Fence {
        self.fence
    }
    fn graph(&self) -> usize {
        self.graph
    }
    fn blocks_following(&self) -> bool {
        self.blocks_following
    }
    fn committed(&self) -> bool {
        self.committed
    }
    fn ready(&self) -> &[bool] {
        &self.ready
    }
    fn ready_mut(&mut self) -> &mut [bool] {
        &mut self.ready
    }
    fn completions(&self) -> &[Option<FrameCompletion>] {
        &self.completions
    }
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>] {
        &mut self.completions
    }
}
fn ready_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<()> {
    protocol::record_ready(pending, rank, fence, graph)
}
#[cfg(test)]
fn completion_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<&mut Pending> {
    let frame = pending.iter_mut().find(|frame| frame.completions[rank + 1].is_none())
        .ok_or_else(|| invalid("unexpected rank completion"))?;
    if !frame.committed || frame.fence != fence || frame.graph != graph {
        return Err(invalid("rank completion order or identity differs"));
    }
    Ok(frame)
}
fn window_available(pending: &VecDeque<Pending>, grammar: bool, manifest: &ExecutionManifest) -> bool {
    protocol::can_submit_pending(pending, grammar, manifest)
}

fn identity(fence: Fence, graph: usize) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&fence.0.to_le_bytes());
    bytes[8..].copy_from_slice(&(graph as u64).to_le_bytes());
    bytes
}
fn read_identity(bytes: &[u8]) -> Result<(Fence, usize)> {
    let mut reader = Reader(bytes);
    let value = (Fence(reader.number()? as u64), reader.number()?);
    reader.end()?;
    Ok(value)
}

trait ParallelRankEngine {
    fn manifest(&self) -> &ExecutionManifest;
    fn outstanding(&self) -> usize;
    fn park(&self) -> bool;
    #[cfg_attr(not(unix), allow(dead_code))]
    fn park_sleep_hint(&self) -> Option<Duration> {
        None
    }
    fn can_submit(&self, grammar: bool) -> bool;
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    fn next_fence(&self) -> Result<Fence>;
    fn validate_submission_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
        Ok(())
    }
    fn finish_startup(&mut self) -> Result<()> {
        Ok(())
    }
    fn synchronize_idle(&self) -> Result<()> {
        Ok(())
    }
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn start_kv_migration(
        &mut self,
        _pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        _priority: OffloadPriority,
        _required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        Ok(KvMigrationStart::Completed)
    }
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        Ok(None)
    }
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn migration_in_flight(&self) -> bool {
        false
    }
    fn needs_collective_rollover(&self) -> bool {
        false
    }
    fn pause_collectives(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset_collectives(&mut self) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl ParallelRankEngine for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }
    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }
    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }
    fn park_sleep_hint(&self) -> Option<Duration> {
        GraphExecutor::park_sleep_hint(self)
    }
    fn can_submit(&self, grammar: bool) -> bool {
        GraphExecutor::can_submit(self, grammar)
    }
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        GraphExecutor::can_submit_step(self, graph, requires_empty_queue, blocks_following)
    }
    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }
    fn validate_submission_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::validate_submission_step(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }
    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }
    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }
    fn synchronize_idle(&self) -> Result<()> {
        GraphExecutor::synchronize_idle(self)
    }
    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: OffloadPriority,
        required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        GraphExecutor::start_kv_migration(self, pairs, priority, required_fence)
    }
    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        GraphExecutor::poll_kv_migration(self)
    }
    fn migration_in_flight(&self) -> bool {
        GraphExecutor::migration_in_flight(self)
    }
    fn needs_collective_rollover(&self) -> bool {
        GraphExecutor::needs_collective_rollover(self)
    }
    fn pause_collectives(&mut self) -> Result<()> {
        GraphExecutor::pause_collectives(self)
    }
    fn reset_collectives(&mut self) -> Result<()> {
        GraphExecutor::reset_collectives(self)
    }
    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }
    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

#[cfg_attr(not(feature = "server"), allow(dead_code))]
struct InFlightParallelMigration {
    local_done: bool,
    peer_done: Vec<bool>,
    first_error: Option<Error>,
    started: Instant,
}

struct ParallelCoordinator<E: ParallelRankEngine> {
    local: E,
    peers: Vec<Peer>,
    pending: VecDeque<Pending>,
    migration: Option<InFlightParallelMigration>,
    prepare_buf: Vec<u8>,
    #[cfg(unix)]
    last_activity: Instant,
    watchdog_state: Arc<WatchdogState>,
    watchdog: Option<RankWedgeWatchdog>,
    reset_pending: bool,
    poison: Option<Error>,
    shutdown: Option<Shutdown>,
    timeout: Duration,
}

/// Rank zero owns request scheduling; peer processes execute identical graph steps.
/// Two frame slots include preparation and unconsumed all-rank completions.
pub struct TensorParallelExecutor(ParallelCoordinator<GraphExecutor>);

impl TensorParallelExecutor {
    /// # Safety
    /// GraphExecutor's ownership contract applies. Each socket must connect to a
    /// distinct prepared rank in order 1..world; every owner includes its b12x IPC
    /// runtime and remains retained until coordinated shutdown confirms drain.
    pub unsafe fn new(manifest: ExecutionManifest, sockets: Vec<RankStream>) -> Result<Self> {
        ParallelCoordinator::new_with(manifest, sockets, |manifest| {
            // SAFETY: The caller retains all rank-local prepared resources through drain.
            unsafe { GraphExecutor::new_unstarted(manifest) }
        })
        .map(Self)
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn new_with(
        manifest: ExecutionManifest,
        sockets: Vec<RankStream>,
        make_local: impl FnOnce(ExecutionManifest) -> Result<E>,
    ) -> Result<Self> {
        let world = sockets.len() + 1;
        if world > 16 {
            return Err(invalid("tensor parallelism supports at most sixteen ranks"));
        }
        if world < 2 {
            return Err(invalid("tensor parallelism requires at least two ranks"));
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(invalid(
                "persistent workers are only supported on single-rank cores",
            ));
        }
        if manifest.grammar_delivery.is_some() {
            return Err(invalid(
                "grammar_delivery is only supported on single-rank cores",
            ));
        }
        manifest.validate()?;
        wire::validate_completion_packet(&manifest)?;
        let expected = layout(&manifest);
        let mut peers = Vec::new();
        for (index, socket) in sockets.into_iter().enumerate() {
            let mut channel = Channel::new(socket)?;
            let hello = channel.receive(HELLO)?;
            let mut reader = Reader(&hello);
            if reader.number()? != index + 1 || reader.number()? != world || reader.0 != expected {
                return Err(invalid(
                    "tensor-parallel rank identity, protocol version, graph I/O schema, or cache ownership layout differs",
                ));
            }
            peers.push(Peer {
                channel,
            });
        }
        // SAFETY: The caller retains all rank-local prepared resources through drain.
        let mut local = make_local(manifest)?;
        let startup = (|| -> Result<()> {
            for index in local.manifest().referenced_tuning_graphs() {
                let mut bytes = Vec::new();
                number(&mut bytes, index);
                for (sent, peer) in peers.iter_mut().enumerate() {
                    if let Err(error) = peer.channel.send(TUNE, &bytes) {
                        // A failed socket write may have delivered the complete command.
                        eprintln!("startup rank {sent} dispatch is unconfirmed: {error}; terminating the CUDA process");
                        std::process::abort();
                    }
                }
                let mut failure = local.run_tuning_graph(index).err();
                for peer in &mut peers {
                    match peer.channel.receive(TUNED) {
                        Ok(reply) if reply.starts_with(&bytes) => {
                            if reply.len() != bytes.len() {
                                failure.get_or_insert_with(|| invalid(String::from_utf8_lossy(&reply[bytes.len()..]).into_owned()));
                            }
                        }
                        reply => {
                            let message = reply.err().map_or_else(|| "rank tuning completion identity differs".to_string(), |error| error.to_string());
                            eprintln!("startup rank completion is unconfirmed: {message}; terminating the CUDA process");
                            std::process::abort();
                        }
                    }
                }
                if let Some(error) = failure { return Err(error); }
            }
            for peer in &mut peers { peer.channel.send(READY, &[])?; }
            local.finish_startup()?;
            for peer in &mut peers {
                if !peer.channel.receive(STARTED)?.is_empty() {
                    return Err(invalid("rank startup completion payload is not empty"));
                }
            }
            #[cfg(unix)]
            for peer in &mut peers {
                peer.channel.nonblocking(true)?;
            }
            Ok(())
        })();
        if let Err(error) = startup {
            // Tuning completion is confirmed on every rank before ordinary errors.
            let sent: Vec<_> = peers.iter_mut().map(|peer| peer.channel.send(DRAIN, &[]).is_ok()).collect();
            for (peer, sent) in peers.iter_mut().zip(sent) {
                if sent {
                    loop {
                        match peer.channel.wait(false) {
                            Ok((STARTED, bytes)) if bytes.is_empty() => continue,
                            Ok((DRAINED, bytes)) if bytes.is_empty() => {
                                let _ = peer.channel.send(RELEASE, &[]);
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
            }
            if !local.close().drained {
                eprintln!("startup coordinator cleanup did not drain; terminating the CUDA process");
                std::process::abort();
            }
            return Err(error);
        }
        let watchdog_state = Arc::new(WatchdogState::new());
        let watchdog = RankWedgeWatchdog::spawn(
            "flare-watchdog",
            || false,
            Arc::clone(&watchdog_state),
            TIMEOUT + WATCHDOG_GRACE,
            WATCHDOG_GRACE,
            WATCHDOG_POLL,
            move |reason| {
                eprintln!(
                    "tensor-parallel socket coordinator wedged ({reason:?}); terminating the CUDA process",
                );
                std::process::abort();
            },
        )?;
        Ok(Self {
            local,
            peers,
            pending: VecDeque::with_capacity(2),
            migration: None,
            prepare_buf: Vec::new(),
            #[cfg(unix)]
            last_activity: Instant::now(),
            watchdog_state,
            watchdog: Some(watchdog),
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: TIMEOUT,
        })
    }
}

impl TensorParallelExecutor {
    pub fn outstanding(&self) -> usize {
        self.0.outstanding()
    }

    /// Park briefly while waiting on peer handoff (`READY`/`COMPLETE`) or rank zero's
    /// running frame, waking immediately when any waited-on peer socket becomes readable.
    pub fn park(&self) -> bool {
        self.0.park()
    }

    pub fn manifest(&self) -> &ExecutionManifest {
        self.0.manifest()
    }

    pub fn can_submit(&self, grammar: bool) -> bool {
        self.0.can_submit(grammar)
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        self.0
            .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    pub fn next_fence(&self) -> Result<Fence> {
        self.0.next_fence()
    }

    pub fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        self.0.submit(graph, uploads, grammar)
    }

    pub(crate) fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.0
            .submit_step(graph, uploads, requires_empty_queue, blocks_following)
    }

    pub fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.0.poll()
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.poison.is_some()
    }

    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        self.0.synchronize_idle()
    }

    pub(crate) fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        self.0.validate_peers_sleep(level)
    }

    pub(crate) fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<SleepOutcome> {
        self.0.sleep_peers(level, timeout)
    }

    pub(crate) fn downgrade_peers(&mut self, timeout: Duration) -> Result<SleepOutcome> {
        self.0.downgrade_peers(timeout)
    }

    pub(crate) fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        self.0.wake_peers(current_level, timeout)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: OffloadPriority,
        required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        self.0.start_kv_migration(pairs, priority, required_fence)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        self.0.poll_kv_migration()
    }

    pub fn close(&mut self) -> Shutdown {
        self.0.close()
    }
}

fn drain_peers_on_close(
    peers: &mut [Peer],
    watchdog: Option<&WatchdogState>,
) -> Result<()> {
    let mut first_error: Option<Error> = None;
    let mut sent = vec![false; peers.len()];
    for (peer, did_send) in peers.iter_mut().zip(&mut sent) {
        match peer
            .channel
            .nonblocking(false)
            .and_then(|()| peer.channel.send(DRAIN, &[]))
        {
            Ok(()) => {
                *did_send = true;
            }
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    let deadline = Instant::now() + TIMEOUT;
    for (peer, did_send) in peers.iter_mut().zip(sent) {
        if !did_send {
            continue;
        }
        let mut saw_migrated_kv = false;
        loop {
            match peer.channel.wait_until(Some(deadline)) {
                Ok((DRAINED, bytes)) if bytes.is_empty() => break,
                Ok((DRAINED, _)) => {
                    first_error.get_or_insert_with(|| invalid("unexpected rank drain payload"));
                    break;
                }
                Ok((MIGRATED_KV, _)) if !saw_migrated_kv => {
                    // A healthy peer with an active migration may emit its trailing MIGRATED_KV
                    // reply before calling executor.close() and sending DRAINED.
                    saw_migrated_kv = true;
                    if let Some(watchdog) = watchdog {
                        watchdog.record_progress();
                    }
                }
                Ok((tag, _)) => {
                    first_error.get_or_insert_with(|| {
                        invalid(format!("expected rank message {DRAINED}, received {tag}"))
                    });
                    break;
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                    break;
                }
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn outstanding(&self) -> usize {
        self.pending.len()
    }

    fn park(&self) -> bool {
        if self.pending.is_empty() && self.migration.is_none() {
            return false;
        }
        if self
            .peers
            .iter()
            .any(|peer| peer.channel.has_complete_buffered_packet())
        {
            return true;
        }
        // A local fence wake on an active frame cannot signal peer READY for a
        // second, uncommitted frame or an in-flight KV migration; service peer
        // sockets instead of local.park().
        let awaiting_peer_handoff = self.local.outstanding() == 0
            || self.pending.iter().any(|frame| !frame.committed);
        #[cfg(unix)]
        {
            let slice = if self.pending.is_empty() {
                // Only KV migration is in flight: start with a short poll slice when local rank 0
                // is copying so small local batches complete promptly, then widen to the standard
                // handoff slice.
                let local_busy = self.migration.as_ref().is_some_and(|m| !m.local_done);
                Some(if local_busy {
                    migration_poll_slice(self.last_activity.elapsed())
                        .min(COORDINATOR_HANDOFF_POLL_SLICE)
                } else {
                    COORDINATOR_HANDOFF_POLL_SLICE
                })
            } else if awaiting_peer_handoff {
                Some(COORDINATOR_HANDOFF_POLL_SLICE)
            } else {
                self.local.park_sleep_hint()
            };
            if let Some(slice) = slice {
                if self.last_activity.elapsed() < HANDOFF_SPIN_BUDGET {
                    return false;
                }
                let mut fds = [0 as std::os::fd::RawFd; 16];
                let mut fd_count = 0usize;
                for (index, peer) in self.peers.iter().enumerate() {
                    let waited_frame = self.pending.iter().any(|frame| {
                        (!frame.committed && !frame.ready[index])
                            || (frame.committed && frame.completions[index + 1].is_none())
                    });
                    let waited_migration = self
                        .migration
                        .as_ref()
                        .is_some_and(|m| !m.peer_done[index]);
                    if (waited_frame || waited_migration) && fd_count < fds.len() {
                        fds[fd_count] = peer.channel.stream.raw_fd();
                        fd_count += 1;
                    }
                }
                if fd_count > 0 {
                    return RankStream::poll_any_readable(&fds[..fd_count], slice).is_ok();
                }
            }
        }
        if self.pending.is_empty() || awaiting_peer_handoff {
            return false;
        }
        self.local.park()
    }

    fn manifest(&self) -> &ExecutionManifest {
        self.local.manifest()
    }

    fn can_submit(&self, grammar: bool) -> bool {
        self.poison.is_none()
            && self.shutdown.is_none()
            && !(self.reset_pending && (!self.pending.is_empty() || self.migration.is_some()))
            && window_available(&self.pending, grammar, self.local.manifest())
            && self.local.can_submit(grammar)
    }

    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        self.poison.is_none()
            && self.shutdown.is_none()
            && !(self.reset_pending && (!self.pending.is_empty() || self.migration.is_some()))
            && protocol::can_submit_pending_step(
                &self.pending,
                graph,
                requires_empty_queue,
                blocks_following,
                self.local.manifest(),
            )
            && self
                .local
                .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    fn next_fence(&self) -> Result<Fence> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        match self.pending.back() {
            Some(frame) if !frame.committed => Ok(Fence(frame.fence.0 + 1)),
            _ => self.local.next_fence(),
        }
    }

    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let (requires_empty_queue, blocks_following) =
            protocol::single_flag_step_barriers(self.local.manifest(), graph, grammar);
        self.submit_step(graph, uploads, requires_empty_queue, blocks_following)
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard = WatchdogCallGuard::enter(
            &self.watchdog_state,
            !self.pending.is_empty() || self.migration.is_some(),
        );
        let Some(descriptor) = self.local.manifest().graphs.get(graph) else {
            return Err(Error::execution(
                crate::ExecutionError::Upload,
                "graph index out of range",
            ));
        };
        let (requires_empty_queue, blocks_following) =
            protocol::effective_step_barriers(descriptor, requires_empty_queue, blocks_following);
        if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
            return Ok(None);
        }
        if self.pending.is_empty()
            && (self.reset_pending || self.local.needs_collective_rollover())
        {
            if self.migration.is_some() {
                self.reset_pending = true;
                return Ok(None);
            }
            self.rollover_collectives()?;
        }
        let Some(fence) = self.local.validate_submission_step(
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
        )?
        else {
            return Ok(None);
        };
        let queued = !self.pending.is_empty();
        self.pending.push_back(Pending {
            fence,
            graph,
            requires_empty_queue,
            blocks_following,
            dispatched: Instant::now(),
            committed: false,
            queued,
            uploads: uploads
                .iter()
                .map(|u| OwnedUpload {
                    buffer: u.buffer.to_owned(),
                    offset: u.offset,
                    bytes: u.bytes.to_vec(),
                })
                .collect(),
            ready: vec![false; self.peers.len()],
            completions: (0..=self.peers.len()).map(|_| None).collect(),
            peer_output_digests: vec![Vec::new(); self.peers.len()],
        });
        let result = wire::prepare_into(
            &mut self.prepare_buf,
            self.local.manifest(),
            fence,
            graph,
            requires_empty_queue,
            blocks_following,
            uploads,
            |tag, bytes| {
                for peer in &mut self.peers {
                    peer.channel.send(tag, bytes)?;
                }
                Ok(())
            },
        );
        if let Err(error) = result {
            self.poison = Some(error.clone());
            return Err(error);
        }
        #[cfg(unix)]
        {
            self.last_activity = Instant::now();
        }
        self.watchdog_state.record_progress();
        wd_guard.keep_busy = true;
        Ok(Some(fence))
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: OffloadPriority,
        required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        if self.migration.is_some() {
            return Err(invalid("KV page migration is already in flight"));
        }
        if pairs.is_empty() {
            return Ok(KvMigrationStart::Completed);
        }
        let mut wd_guard = WatchdogCallGuard::enter(&self.watchdog_state, !self.pending.is_empty());
        if self.pending.is_empty() && self.reset_pending {
            self.rollover_collectives()?;
        }
        // Dispatch to peers before starting local rank 0 so peer ranks overlap immediately.
        let payload = encode_kv_migration_request(pairs, priority, required_fence);
        for peer in &mut self.peers {
            if let Err(error) = peer.channel.send(MIGRATE_KV, &payload) {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        let (local_done, first_error) =
            match self.local.start_kv_migration(pairs, priority, required_fence) {
                Ok(KvMigrationStart::Completed) => (true, None),
                Ok(KvMigrationStart::Pending) => (false, None),
                Err(error) => (true, Some(error)),
            };
        #[cfg(unix)]
        {
            self.last_activity = Instant::now();
        }
        self.watchdog_state.record_progress();
        if local_done && self.peers.is_empty() {
            if let Some(error) = first_error {
                return Err(error);
            }
            return Ok(KvMigrationStart::Completed);
        }
        self.migration = Some(InFlightParallelMigration {
            local_done,
            peer_done: vec![false; self.peers.len()],
            first_error,
            started: Instant::now(),
        });
        wd_guard.keep_busy = true;
        Ok(KvMigrationStart::Pending)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        if self.migration.is_none() {
            return Ok(None);
        }
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard = WatchdogCallGuard::enter(&self.watchdog_state, true);
        if let Err(error) = self.poll_peer_channels() {
            self.poison = Some(error.clone());
            self.migration = None;
            return Err(error);
        }
        if let Some(state) = self.migration.as_mut()
            && !state.local_done
        {
            match self.local.poll_kv_migration() {
                Ok(Some(outcome)) => {
                    state.local_done = true;
                    if let Err(error) = outcome.result {
                        if !outcome.drained {
                            self.poison = Some(error.clone());
                            self.migration = None;
                            return Err(error);
                        }
                        state.first_error.get_or_insert(error);
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    self.poison = Some(error.clone());
                    self.migration = None;
                    return Err(error);
                }
            }
        }
        let finished = self
            .migration
            .as_ref()
            .is_some_and(|s| s.local_done && s.peer_done.iter().all(|&done| done));
        if finished {
            let state = self.migration.take().unwrap();
            self.watchdog_state.record_progress();
            wd_guard.keep_busy = !self.pending.is_empty();
            if let Some(error) = state.first_error {
                return Ok(Some(KvMigrationOutcome::err(error, true)));
            }
            return Ok(Some(KvMigrationOutcome::ok()));
        }
        if let Some(state) = self.migration.as_ref()
            && state.started.elapsed() > self.timeout
        {
            let error = invalid("rank KV migration response deadline expired");
            self.poison = Some(error.clone());
            self.migration = None;
            return Err(error);
        }
        wd_guard.keep_busy = true;
        Ok(None)
    }

    /// Starts a migration and polls it to completion.
    #[cfg(test)]
    fn migrate_kv_pages(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
    ) -> Result<()> {
        let _wd_guard = WatchdogCallGuard::enter(&self.watchdog_state, false);
        match self.start_kv_migration(pairs, OffloadPriority::Urgent, Fence(0))? {
            KvMigrationStart::Completed => Ok(()),
            KvMigrationStart::Pending => loop {
                if let Some(outcome) = self.poll_kv_migration()? {
                    if let Err(error) = outcome.result {
                        self.poison = Some(error.clone());
                        return Err(error);
                    }
                    return Ok(());
                }
                if !self.park() {
                    std::thread::sleep(Duration::from_micros(50));
                }
            },
        }
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.poll_inner(true)
    }

    fn poll_inner(&mut self, allow_rollover: bool) -> Result<Option<FrameCompletion>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard = WatchdogCallGuard::enter(
            &self.watchdog_state,
            !self.pending.is_empty() || self.migration.is_some(),
        );
        let outcome = match self.poll_ranks(allow_rollover) {
            Ok(None) => Ok(None),
            Ok(Some(completion)) => {
                self.watchdog_state.record_progress();
                Ok(Some(completion))
            }
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        };
        wd_guard.keep_busy = !self.pending.is_empty() || self.migration.is_some();
        outcome
    }

    fn poll_peer_channels(&mut self) -> Result<()> {
        for (index, peer) in self.peers.iter_mut().enumerate() {
            peer.channel.nonblocking(true)?;
            let result = (|| -> Result<()> {
                while let Some((tag, bytes)) = peer.channel.poll()? {
                    if tag == READY {
                        let (fence, graph) = read_identity(&bytes)?;
                        ready_frame(&mut self.pending, index, fence, graph)?;
                        #[cfg(unix)]
                        {
                            self.last_activity = Instant::now();
                        }
                        self.watchdog_state.record_progress();
                    } else if tag == COMPLETE {
                        let mut reader = Reader(&bytes);
                        let fence = Fence(reader.number()? as u64);
                        let graph = reader.number()?;
                        let timing = wire::timing(&mut reader)?;
                        let proposal_confidence = wire::proposal_confidence(
                            &mut reader,
                            self.local.manifest().request_capacity(),
                            self.local.manifest().completion_token_capacity,
                        )?;
                        let speculative_survival = wire::speculative_survival(
                            &mut reader,
                            self.local.manifest().request_capacity(),
                            self.local.manifest().completion_token_capacity,
                        )?;
                        let completion_bytes = self.local.manifest().completion_bytes();
                        if reader.0.len() < completion_bytes {
                            return Err(invalid("rank completion size differs from its ABI"));
                        }
                        let allow_audio_output_samples = self
                            .local
                            .manifest()
                            .allows_audio_output_samples(graph);
                        let records = super::transport::decode_records_with_options(
                            reader.bytes(completion_bytes)?,
                            fence,
                            self.local.manifest().request_capacity(),
                            self.local.manifest().completion_fields(),
                            allow_audio_output_samples,
                        )?;
                        let output_digests =
                            wire::output_digests(&mut reader, self.local.manifest(), graph)?;
                        reader.end()?;
                        let completion = FrameCompletion {
                            logprobs: None,
                            prompt_logprobs: None,
                            proposal_confidence,
                            speculative_survival,
                            outputs: Vec::new(),
                            video_outputs: Vec::new(),
                            fence,
                            graph_index: graph,
                            timing,
                            records,
                        };
                        protocol::record_peer_completion(&mut self.pending, index, completion)?;
                        if let Some(frame) =
                            self.pending.iter_mut().find(|frame| frame.fence == fence)
                        {
                            frame.peer_output_digests[index] = output_digests;
                        }
                        #[cfg(unix)]
                        {
                            self.last_activity = Instant::now();
                        }
                        self.watchdog_state.record_progress();
                    } else if tag == MIGRATED_KV {
                        let outcome = decode_kv_migration_outcome(index + 1, &bytes)?;
                        let Some(state) = self.migration.as_mut() else {
                            return Err(invalid(format!(
                                "rank {} sent unexpected KV migration reply with no migration in flight",
                                index + 1
                            )));
                        };
                        if state.peer_done[index] {
                            return Err(invalid(format!(
                                "rank {} sent duplicate KV migration reply",
                                index + 1
                            )));
                        }
                        state.peer_done[index] = true;
                        #[cfg(unix)]
                        {
                            self.last_activity = Instant::now();
                        }
                        self.watchdog_state.record_progress();
                        if let Err(error) = outcome.result {
                            if !outcome.drained {
                                // The peer's copy stream did not drain and the peer stops serving.
                                // Fail immediately so `poll_ranks` poisons before committing any
                                // READY frame and `poll_kv_migration` blocks further submissions.
                                self.migration = None;
                                return Err(error);
                            }
                            state.first_error.get_or_insert(error);
                        }
                    } else {
                        return Err(invalid("unexpected rank message"));
                    }
                }
                Ok(())
            })();
            #[cfg(not(unix))]
            peer.channel.nonblocking(false)?;
            result?;
        }
        Ok(())
    }

    fn poll_ranks(&mut self, allow_rollover: bool) -> Result<Option<FrameCompletion>> {
        if allow_rollover
            && self.reset_pending
            && self.pending.is_empty()
            && self.migration.is_none()
        {
            self.rollover_collectives()?;
        }
        if self.pending.is_empty() {
            // When only a KV migration is active, `poll_kv_migration()` services peer sockets once
            // per worker tick; avoid duplicating socket reads inside `poll_ranks()`.
            if self.migration.is_none() {
                self.poll_peer_channels()?;
            }
            return Ok(None);
        }
        if let Some((frame, elapsed)) = self.pending.iter().find_map(|frame| {
            let elapsed = frame.dispatched.elapsed();
            (elapsed > self.timeout).then_some((frame, elapsed))
        }) {
            return Err(invalid(protocol::format_completion_deadline_error(
                frame,
                self.local.manifest(),
                elapsed,
                self.pending.len(),
            )));
        }
        if let Some(completion) = self.local.poll()? {
            protocol::record_local_completion(&mut self.pending, completion)?;
            #[cfg(unix)]
            {
                self.last_activity = Instant::now();
            }
            self.watchdog_state.record_progress();
        }
        self.poll_peer_channels()?;
        for frame in &mut self.pending {
            if frame.committed { continue; }
            if !protocol::ready_to_commit(frame) { break; }
            let uploads = frame.uploads();
            if self.local.validate_submission_step(
                frame.graph,
                &uploads,
                frame.requires_empty_queue,
                frame.blocks_following,
            )? != Some(frame.fence)
            {
                return Err(invalid("rank-zero reservation changed before commit"));
            }
            let payload = identity(frame.fence, frame.graph);
            protocol::commit_and_launch(
                &mut self.peers,
                |peer| peer.channel.send(COMMIT, &payload),
                || {
                    if self.local.submit_step(
                        frame.graph,
                        &uploads,
                        frame.requires_empty_queue,
                        frame.blocks_following,
                    )? != Some(frame.fence)
                    {
                        return Err(invalid(
                            "rank-zero submission changed after coordinated validation",
                        ));
                    }
                    Ok(())
                },
            )?;
            frame.committed = true;
            #[cfg(unix)]
            {
                self.last_activity = Instant::now();
            }
            self.watchdog_state.record_progress();
        }
        let Some(mut frame) = protocol::pop_completed_front(&mut self.pending) else {
            return Ok(None);
        };
        let mut root = frame.completions[0].take().unwrap();
        let descriptor = &self.local.manifest().graphs[root.graph_index];
        let root_digests = protocol::root_output_digests(&root, self.local.manifest())?;
        let peer_digests = frame.peer_output_digests;
        for (index, completion) in frame.completions.into_iter().skip(1).enumerate() {
            let completion = completion.unwrap();
            let agreement = if uses_speculative_agreement(descriptor) {
                agree_speculative
            } else { agree };
            agreement(&root, &completion).map_err(|error| invalid(format!("rank {}: {error}", index + 1)))?;
            protocol::agree_output_digests(&root_digests, &peer_digests[index])
                .map_err(|error| invalid(format!("rank {}: {error}", index + 1)))?;
            root.timing.merge_rank(index + 1, completion.timing)?;
        }
        root.timing.queued = frame.queued;
        root.timing.wall_ns = frame.dispatched.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        if allow_rollover && self.local.needs_collective_rollover() {
            self.reset_pending = true;
        }
        Ok(Some(root))
    }

    /// Coordinate a two-phase collective sequence rollover across rank zero and all peers while
    /// idle: first pause and drain every rank's GPU stream and RDMA proxy, then reset device
    /// counters, host control/flag regions, and proxy workers before resuming submissions.
    fn rollover_collectives(&mut self) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            let error = invalid("cannot roll over collectives while frames or KV migrations are outstanding");
            self.poison = Some(error.clone());
            return Err(error);
        }
        self.watchdog_state.record_progress();
        let operation = (|| -> Result<()> {
            let deadline = Instant::now() + self.timeout.max(Duration::from_secs(1));

            // Barrier 1: pause and drain every rank before any rank zeroes control/flag memory
            // or device counters.
            for peer in &mut self.peers {
                peer.channel.send(PAUSE_ROCE, &[])?;
            }
            self.local.pause_collectives()?;
            for peer in &mut self.peers {
                let reply = peer
                    .channel
                    .receive_until(PAUSED_ROCE, deadline)
                    .map_err(|error| invalid(format!("rank RoCE pause barrier failed: {error}")))?;
                if !reply.is_empty() {
                    return Err(invalid("unexpected rank RoCE pause reply payload"));
                }
            }
            self.watchdog_state.record_progress();

            // Barrier 2: every rank is now paused with zero GPU kernels and zero RDMA WRs in
            // flight. Reset counters, zero host control/flag slices, and restart all proxies.
            for peer in &mut self.peers {
                peer.channel.send(RESET_ROCE, &[])?;
            }
            self.local.reset_collectives()?;
            for peer in &mut self.peers {
                let reply = peer
                    .channel
                    .receive_until(RESUMED_ROCE, deadline)
                    .map_err(|error| invalid(format!("rank RoCE reset barrier failed: {error}")))?;
                if !reply.is_empty() {
                    return Err(invalid("unexpected rank RoCE reset reply payload"));
                }
            }
            self.watchdog_state.record_progress();
            Ok(())
        })();
        match operation {
            Ok(()) => {
                self.reset_pending = false;
                Ok(())
            }
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        }
    }

    fn synchronize_idle(&self) -> Result<()> {
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(invalid(
                "cannot synchronize parallel executor while frames or KV migrations are outstanding",
            ));
        }
        self.local.synchronize_idle()
    }

    /// Broadcast an idle control message to every peer and collect every reply within `timeout`.
    ///
    /// Transport/framing failures poison the coordinator. Recoverable peer rejections encoded in
    /// the reply body are returned without poisoning so callers can roll back or retry cleanly.
    fn exchange_idle_peers(
        &mut self,
        sync_local: bool,
        send_tag: u8,
        payload: &[u8],
        reply_tag: u8,
        timeout: Duration,
    ) -> Result<Vec<Vec<u8>>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(invalid(
                "cannot run idle rank control while frames or KV migrations are outstanding",
            ));
        }
        if sync_local {
            self.local.synchronize_idle()?;
        }
        let deadline = Instant::now() + timeout.max(Duration::from_secs(1));
        let operation = (|| -> Result<Vec<Vec<u8>>> {
            for peer in &mut self.peers {
                #[cfg(not(unix))]
                peer.channel.nonblocking(false)?;
                peer.channel.send(send_tag, payload)?;
            }
            let mut replies = Vec::with_capacity(self.peers.len());
            for peer in &mut self.peers {
                replies.push(peer.channel.receive_until(reply_tag, deadline)?);
            }
            Ok(replies)
        })();
        match operation {
            Ok(replies) => Ok(replies),
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        }
    }

    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        let replies = self.exchange_idle_peers(
            false,
            SLEEP,
            &[SLEEP_OP_VALIDATE, level.as_u8()],
            SLEPT,
            TIMEOUT,
        )?;
        let mut recoverable_err: Option<Error> = None;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    if let Err(err) = Reader(payload).end() {
                        self.poison = Some(err.clone());
                        return Err(err);
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            return Err(err);
        }
        Ok(())
    }

    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<SleepOutcome> {
        self.sleep_peers_inner(level, timeout, false, true)
    }

    /// Downgrade already-sleeping peers from level 1 to level 2 without ever invoking `wake_peers`
    /// on failure. If every peer rejects with a recoverable admission error, peers stay at level 1
    /// and the coordinator remains healthy; if any peer already dropped level-1 backups while
    /// another peer failed, poison the coordinator and fail closed.
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<SleepOutcome> {
        self.sleep_peers_inner(SleepLevel::Level2, timeout, true, false)
    }

    fn sleep_peers_inner(
        &mut self,
        level: SleepLevel,
        timeout: Duration,
        is_downgrade: bool,
        allow_rollback: bool,
    ) -> Result<SleepOutcome> {
        let wait = timeout.saturating_add(SLEEP_TIMEOUT_PAD).max(TIMEOUT);
        let replies = self.exchange_idle_peers(
            !is_downgrade && allow_rollback,
            SLEEP,
            &[SLEEP_OP_EXECUTE, level.as_u8()],
            SLEPT,
            wait,
        )?;
        let mut reclaimed_bytes = 0u64;
        let mut kept_mapped_bytes = 0u64;
        let mut host_backup_bytes = 0u64;
        let mut recoverable_err: Option<Error> = None;
        let mut any_slept = false;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    any_slept = true;
                    let parsed = (|| -> Result<(u64, u64, u64)> {
                        let mut reader = Reader(payload);
                        let reclaimed = reader.number()? as u64;
                        let kept = reader.number()? as u64;
                        let backup = reader.number()? as u64;
                        reader.end()?;
                        Ok((reclaimed, kept, backup))
                    })();
                    match parsed {
                        Ok((reclaimed, kept, backup)) => {
                            reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
                            kept_mapped_bytes = kept_mapped_bytes.saturating_add(kept);
                            host_backup_bytes = host_backup_bytes.saturating_add(backup);
                        }
                        Err(err) => {
                            self.poison = Some(err.clone());
                            return Err(err);
                        }
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            if is_downgrade {
                if any_slept {
                    let split = invalid(format!(
                        "partial level-1 -> level-2 downgrade split peer ranks: {err}"
                    ));
                    self.poison = Some(split.clone());
                    return Err(split);
                }
                return Err(err);
            }
            if any_slept && allow_rollback {
                // Roll back peers that already slept so the cluster remains awake and consistent.
                if let Err(wake_err) = self.wake_peers_inner(None, WAKE_TIMEOUT) {
                    let fatal = invalid(format!(
                        "sleep rollback failed to wake already-sleeping peers: {wake_err}"
                    ));
                    self.poison = Some(fatal.clone());
                    return Err(fatal);
                }
            }
            return Err(err);
        }
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        })
    }

    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        self.wake_peers_inner(Some(current_level), timeout)
    }

    fn wake_peers_inner(
        &mut self,
        rollback_level: Option<SleepLevel>,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        let wait = timeout.max(WAKE_TIMEOUT);
        let replies = self.exchange_idle_peers(false, WAKE, &[], WOKEN, wait)?;
        let mut restored_bytes = 0u64;
        let mut recoverable_err: Option<Error> = None;
        let mut any_woken = false;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    any_woken = true;
                    let parsed = (|| -> Result<u64> {
                        let mut reader = Reader(payload);
                        let restored = reader.number()? as u64;
                        reader.end()?;
                        Ok(restored)
                    })();
                    match parsed {
                        Ok(restored) => {
                            restored_bytes = restored_bytes.saturating_add(restored);
                        }
                        Err(err) => {
                            self.poison = Some(err.clone());
                            return Err(err);
                        }
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            if any_woken
                && let Some(level) = rollback_level
                && let Err(resleep_err) = self.sleep_peers_inner(level, WAKE_TIMEOUT, false, false)
            {
                let fatal = invalid(format!(
                    "wake rollback failed to re-sleep already-awake peers after peer rejected ({err}): {resleep_err}"
                ));
                self.poison = Some(fatal.clone());
                return Err(fatal);
            }
            return Err(err);
        }
        Ok(WakeOutcome { restored_bytes })
    }

    fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        self.watchdog_state.begin_close();
        // A drained migration failure leaves the executor serviceable, so close still drains
        // every rank cleanly but reports the copy error in `Shutdown::error`.
        let mut migration_error = None;
        let pending_result = (|| -> Result<()> {
            while !self.pending.is_empty() || self.migration.is_some() {
                if !self.pending.is_empty() {
                    self.poll_inner(false)?;
                }
                if self.migration.is_some()
                    && let Some(KvMigrationOutcome {
                        result: Err(error), ..
                    }) = self.poll_kv_migration()?
                {
                    migration_error.get_or_insert(error);
                }
                if (!self.pending.is_empty() || self.migration.is_some()) && !self.park() {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            Ok(())
        })();
        self.watchdog_state.record_progress();
        let poison = self.poison.clone();
        // When no frame or migration remains pending, send DRAIN to idle peers even on poisoned
        // close so healthy peers synchronize their local streams instead of hitting raw socket
        // EOF, while keeping local abandoned and withholding RELEASE to preserve
        // FailureRetainsOwnership.
        let drain_result = match pending_result {
            Ok(()) => drain_peers_on_close(&mut self.peers, Some(&self.watchdog_state)),
            Err(error) => Err(error),
        };
        let result = match (poison, drain_result) {
            (Some(error), _) => Err(error),
            (None, other) => other,
        };
        self.watchdog_state.record_progress();
        let shutdown = match result {
            Err(error) => self.local.abandon(error),
            Ok(()) => {
                let mut shutdown = self.local.close();
                if shutdown.error.is_none() {
                    shutdown.error = migration_error;
                }
                shutdown
            }
        };
        if shutdown.drained {
            // All GPU streams have drained. A lost release can retain a peer's
            // owner, but cannot make any rank free resources still used by CUDA.
            for peer in &mut self.peers {
                let _ = peer.channel.send(RELEASE, &[]);
            }
        }
        for peer in &self.peers {
            let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
        }
        drop(self.watchdog.take());
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

impl<E: ParallelRankEngine> Drop for ParallelCoordinator<E> {
    fn drop(&mut self) {
        self.close();
    }
}

pub(super) fn agree(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    if root.fence != peer.fence || root.graph_index != peer.graph_index {
        return Err(invalid("rank completion identity differs"));
    }
    if root.records.len() != peer.records.len() {
        return Err(invalid("rank completion record counts differ"));
    }
    match (&root.proposal_confidence, &peer.proposal_confidence) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            for (values, records) in [(root_values, &root.records), (peer_values, &peer.records)] {
                if values.len() != records.len() || values.iter().zip(records.iter()).any(|(row, record)|
                    record.vector.as_ref().is_none_or(|vector| row.len() + 1 != vector.tokens.len())) {
                    return Err(invalid("proposal confidence geometry differs from completion capacity"));
                }
            }
            // Only the root completion is returned to the shared scheduler.
            // Peer estimates do not select execution or enter the root's curve;
            // their floating-point agreement is not a control-plane invariant.
            // Validate every reported probability and keep exact request-state
            // agreement below, without requiring replicated arithmetic identity.
            for (row, (a, b)) in root_values.iter().zip(peer_values).enumerate() {
                for (draft, (&a, &b)) in a.iter().zip(b).enumerate() {
                    if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
                        return Err(invalid(format!(
                            "tensor-parallel proposal confidence is invalid at row {row}, draft {draft}: root {a:?}, peer {b:?}; graph {}, fence {}",
                            root.graph_index, root.fence.0,
                        )));
                    }
                }
            }
        }
        _ => return Err(invalid("tensor-parallel proposal confidence presence differs")),
    }
    match (&root.speculative_survival, &peer.speculative_survival) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            super::validate_speculative_survival(root_values, &root.records)?;
            super::validate_speculative_survival(peer_values, &peer.records)?;
            if root_values.iter().flatten().zip(peer_values.iter().flatten())
                .any(|(a, b)| (*a == -1.0) != (*b == -1.0)) {
                return Err(invalid("tensor-parallel speculative survival observation extents differ"));
            }
        }
        _ => return Err(invalid("tensor-parallel speculative survival presence differs")),
    }
    for (lane, (a, b)) in root.records.iter().zip(peer.records.iter()).enumerate() {
        if a.generation != b.generation
            || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens
            || a.error_code != b.error_code
            || !(a.status == b.status || a.status == 2 && b.status == 1)
        {
            return Err(invalid(format!(
                "tensor-parallel request epochs, consumption, or status differ at graph {}, fence {}, lane {lane}: root {a:?}, peer {b:?}",
                root.graph_index, root.fence.0,
            )));
        }
    }
    Ok(())
}

pub(super) fn uses_speculative_agreement(graph: &super::GraphDescriptor) -> bool {
    graph.kind == super::GraphKind::Speculative
        || (graph.kind == super::GraphKind::Mixed && graph.token_capacity > 1)
}

pub(super) fn agree_speculative(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    agree(root, peer)?;
    for (a, b) in root.records.iter().zip(peer.records.iter()) {
        // Inactive token/vector payload is undefined. Retain the base
        // transport agreement above, and compare only committed active values.
        if a.status == 0 && b.status == 0 { continue; }
        if a.generation != b.generation || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens || a.generated_tokens != b.generated_tokens
            || a.token_id != b.token_id || a.status != b.status || a.error_code != b.error_code
            || a.reserved != b.reserved || a.vector != b.vector {
            return Err(invalid("speculative rank completion prefixes or committed state differ"));
        }
    }
    Ok(())
}

fn startup_message<E: ParallelRankEngine>(channel: &mut Channel, executor: &mut E, expected: u8) -> Result<Option<Vec<u8>>> {
    let (tag, bytes) = channel.wait(false)?;
    if tag == DRAIN && bytes.is_empty() {
        let shutdown = executor.close();
        if !shutdown.drained {
            return Err(shutdown.error.unwrap_or_else(|| invalid("startup rank did not drain")));
        }
        channel.send(DRAINED, &[])?;
        if !channel.receive(RELEASE)?.is_empty() {
            return Err(invalid("unexpected startup release payload"));
        }
        return Ok(None);
    }
    if tag != expected { return Err(invalid("unexpected startup rank command")); }
    Ok(Some(bytes))
}

/// Poll this peer's migration. A poll error (such as a disconnected worker) leaves the copy
/// stream state unknown and is reported as an undrained failure so submitted frames still drain.
fn poll_rank_migration<E: ParallelRankEngine>(executor: &mut E) -> Option<KvMigrationOutcome> {
    executor
        .poll_kv_migration()
        .unwrap_or_else(|error| Some(KvMigrationOutcome::err(error, false)))
}

/// Error of a migration whose copy stream could not be drained; this peer must stop serving.
fn undrained_migration_error(outcome: &KvMigrationOutcome) -> Option<Error> {
    match &outcome.result {
        Err(error) if !outcome.drained => Some(error.clone()),
        _ => None,
    }
}

/// Drain graph frames already submitted on a peer before abandoning after an undrained migration.
fn drain_peer_outstanding_frames<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    started: &mut VecDeque<Instant>,
    completion_buf: &mut Vec<u8>,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    while executor.outstanding() != 0 {
        if let Some(completed) = executor.poll()? {
            leases.release_through(completed.fence);
            started.pop_front();
            wire::completion_into(&completed, completion_buf);
            wire::append_output_digests(completion_buf, &completed.outputs);
            let _ = channel.send(COMPLETE, completion_buf);
            watchdog_state.record_progress();
            continue;
        }
        if Instant::now() >= deadline {
            return Err(invalid("rank graph completion deadline expired during drain"));
        }
        if !executor.park() {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
    Ok(())
}

fn serve_rank_loop<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
    sleep_controller: Option<&Arc<dyn SleepController>>,
) -> Result<()> {
    #[cfg(unix)]
    channel.nonblocking(true)?;
    let mut prepared: Option<(Fence, usize, bool, bool, Vec<OwnedUpload>)> = None;
    let mut ready_pending = false;
    let mut prepared_at: Option<Instant> = None;
    let mut migration_started: Option<Instant> = None;
    // Set when an undrained migration failure or timeout occurs after `READY` was already sent
    // for `prepared`. The peer must resolve that prepared frame (`COMMIT` -> submit & drain, or
    // `DRAIN`/EOF/timeout -> drop & drain prior frames) before exiting so no collective strands.
    let mut latched_undrained_error: Option<Error> = None;
    let mut started = VecDeque::new();
    let mut completion_buf = Vec::new();
    let mut idle_since: Option<Instant> = None;
    let mut roce_paused = false;
    loop {
        let migrating =
            latched_undrained_error.is_none() && peer_migration_active(migration_started, executor);
        let active = executor.outstanding() != 0 || prepared.is_some() || migrating;
        if active {
            watchdog_state.mark_busy();
        } else {
            watchdog_state.mark_idle();
        }
        let message = if active {
            #[cfg(not(unix))]
            channel.nonblocking(true)?;
            let message = channel.poll();
            #[cfg(not(unix))]
            channel.nonblocking(false)?;
            match message {
                Ok(message) => message,
                Err(error) => {
                    if let Some(undrained_error) = latched_undrained_error.take() {
                        let drain = drain_peer_outstanding_frames(
                            executor,
                            channel,
                            leases,
                            &mut started,
                            &mut completion_buf,
                            watchdog_state,
                            timeout,
                        );
                        return Err(finish_undrained_migration_exit(undrained_error, drain));
                    }
                    return Err(error);
                }
            }
        } else {
            idle_since = None;
            Some(channel.wait(true)?)
        };
        let mut progress = message.is_some();
        if let Some((tag, bytes)) = message {
            if tag == DRAIN {
                watchdog_state.begin_close();
            } else if tag == SLEEP || tag == WAKE {
                // Sleep backup and level-2 disk reload can legitimately exceed the 150 s step
                // watchdog stall timeout; keep the watchdog idle across idle VMM transitions
                // while retaining peer-exit and active-step stall detection.
                watchdog_state.mark_idle();
                watchdog_state.record_progress();
            } else {
                watchdog_state.mark_busy();
                watchdog_state.record_progress();
            }
            if latched_undrained_error.is_some() && tag != COMMIT {
                // Once an undrained migration error is latched while awaiting a prepared frame's
                // decision, `DRAIN` (or any unexpected command) proves `COMMIT` was never sent on
                // this ordered control stream; drop the uncommitted frame, drain already-submitted
                // frames, and exit without accepting further work.
                let error = latched_undrained_error.take().unwrap();
                let drain = drain_peer_outstanding_frames(
                    executor,
                    channel,
                    leases,
                    &mut started,
                    &mut completion_buf,
                    watchdog_state,
                    timeout,
                );
                return Err(finish_undrained_migration_exit(error, drain));
            }
            match tag {
                DRAIN if bytes.is_empty() => {
                    if executor.outstanding() != 0 || prepared.is_some() {
                        return Err(invalid("rank drain arrived with outstanding frames"));
                    }
                    let mig_start = Instant::now();
                    while peer_migration_active(migration_started, executor) {
                        if let Some(outcome) = poll_rank_migration(executor) {
                            let undrained = undrained_migration_error(&outcome);
                            let reply = encode_kv_migration_outcome(&outcome);
                            let _ = channel.send(MIGRATED_KV, &reply);
                            watchdog_state.record_progress();
                            if let Some(error) = undrained {
                                return Err(error);
                            }
                            break;
                        }
                        if mig_start.elapsed() > timeout {
                            return Err(invalid("rank KV migration drain deadline expired"));
                        }
                        std::thread::sleep(migration_poll_slice(mig_start.elapsed()));
                    }
                    let shutdown = executor.close();
                    if !shutdown.drained {
                        return Err(shutdown.error.unwrap_or_else(|| invalid("rank did not drain")));
                    }
                    watchdog_state.record_progress();
                    channel.nonblocking(false)?;
                    channel.send(DRAINED, &[])?;
                    watchdog_state.record_progress();
                    if !channel.receive(RELEASE)?.is_empty() {
                        return Err(invalid("unexpected rank release payload"));
                    }
                    return Ok(());
                }
                PREPARE | PREPARE_MORE => {
                    if roce_paused {
                        return Err(invalid("rank prepare arrived while RoCE collectives are paused"));
                    }
                    if prepared.is_some() { return Err(invalid("rank already has a prepared frame")); }
                    let (fence, graph, requires_empty_queue, blocks_following, owned) =
                        receive_prepare(channel, executor.manifest(), tag, bytes)?;
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    if executor.validate_submission_step(
                        graph,
                        &uploads,
                        requires_empty_queue,
                        blocks_following,
                    )? != Some(fence)
                    {
                        return Err(invalid("rank submission sequence or capacity differs"));
                    }
                    prepared = Some((fence, graph, requires_empty_queue, blocks_following, owned));
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                        prepared_at = None;
                    } else {
                        let payload = identity(fence, graph);
                        channel.send(READY, &payload)?;
                        prepared_at = Some(Instant::now());
                    }
                    watchdog_state.record_progress();
                }
                COMMIT => {
                    if roce_paused {
                        return Err(invalid("rank commit arrived while RoCE collectives are paused"));
                    }
                    if ready_pending {
                        return Err(invalid("rank commit arrived before READY"));
                    }
                    let (fence, graph) = read_identity(&bytes)?;
                    prepared_at = None;
                    let (expected, expected_graph, requires_empty_queue, blocks_following, owned) =
                        prepared.take()
                            .ok_or_else(|| invalid("rank commit arrived without preparation"))?;
                    if fence != expected || graph != expected_graph {
                        return Err(invalid("rank commit identity differs"));
                    }
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    let submitted = leases.with_submit_lease(
                        graph,
                        executor,
                        |executor| {
                            if executor.submit_step(
                                graph,
                                &uploads,
                                requires_empty_queue,
                                blocks_following,
                            )? != Some(fence)
                            {
                                return Err(invalid("rank lost its prepared submission"));
                            }
                            Ok(Some(fence))
                        },
                        |_| true,
                    )?;
                    debug_assert_eq!(submitted, Some(fence));
                    started.push_back(Instant::now());
                    watchdog_state.record_progress();
                    if let Some(error) = latched_undrained_error.take() {
                        // Frame `fence` was already committed by rank zero before it observed our
                        // undrained migration failure; drain all submitted frames (including this
                        // newly launched collective) before exiting.
                        let drain = drain_peer_outstanding_frames(
                            executor,
                            channel,
                            leases,
                            &mut started,
                            &mut completion_buf,
                            watchdog_state,
                            timeout,
                        );
                        return Err(finish_undrained_migration_exit(error, drain));
                    }
                }
                SLEEP => {
                    if roce_paused {
                        return Err(invalid("rank sleep arrived while RoCE collectives are paused"));
                    }
                    if active {
                        return Err(invalid("rank sleep arrived with outstanding frames"));
                    }
                    if bytes.len() != 2 {
                        return Err(invalid("invalid rank sleep payload"));
                    }
                    let op = bytes[0];
                    let level = SleepLevel::from_u8(bytes[1])?;
                    let Some(controller) = sleep_controller else {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer rank has no VMM sleep controller",
                        ));
                        channel.send(SLEPT, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    };
                    match op {
                        SLEEP_OP_VALIDATE => {
                            let reply = match controller.validate(level) {
                                Ok(()) => vec![REPLY_OK],
                                Err(err) if matches!(err, Error::Admission(_)) => {
                                    encode_recoverable_error(&err)
                                }
                                Err(err) => return Err(err),
                            };
                            channel.send(SLEPT, &reply)?;
                        }
                        SLEEP_OP_EXECUTE => {
                            executor.synchronize_idle()?;
                            let reply = match controller.sleep(level) {
                                Ok(outcome) => {
                                    let mut out = Vec::with_capacity(25);
                                    out.push(REPLY_OK);
                                    number(&mut out, outcome.reclaimed_bytes as usize);
                                    number(&mut out, outcome.kept_mapped_bytes as usize);
                                    number(&mut out, outcome.host_backup_bytes as usize);
                                    out
                                }
                                Err(err) if matches!(err, Error::Admission(_)) => {
                                    encode_recoverable_error(&err)
                                }
                                Err(err) => return Err(err),
                            };
                            channel.send(SLEPT, &reply)?;
                        }
                        _ => return Err(invalid("invalid rank sleep operation")),
                    }
                    watchdog_state.record_progress();
                }
                WAKE if bytes.is_empty() => {
                    if roce_paused {
                        return Err(invalid("rank wake arrived while RoCE collectives are paused"));
                    }
                    if active {
                        return Err(invalid("rank wake arrived with outstanding frames"));
                    }
                    let Some(controller) = sleep_controller else {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer rank has no VMM sleep controller",
                        ));
                        channel.send(WOKEN, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    };
                    let reply = match controller.wake() {
                        Ok(outcome) => {
                            let mut out = Vec::with_capacity(9);
                            out.push(REPLY_OK);
                            number(&mut out, outcome.restored_bytes as usize);
                            out
                        }
                        Err(err) if matches!(err, Error::Admission(_)) => {
                            encode_recoverable_error(&err)
                        }
                        Err(err) => return Err(err),
                    };
                    channel.send(WOKEN, &reply)?;
                    watchdog_state.record_progress();
                }
                MIGRATE_KV => {
                    if roce_paused {
                        return Err(invalid("rank KV migration arrived while RoCE collectives are paused"));
                    }
                    if peer_migration_active(migration_started, executor) {
                        return Err(invalid("rank KV migration arrived while another migration is in flight"));
                    }
                    let (priority, required_fence, pairs) = decode_kv_migration_request(&bytes)?;
                    match executor.start_kv_migration(&pairs, priority, required_fence) {
                        Ok(KvMigrationStart::Completed) => {
                            let reply = encode_kv_migration_outcome(&KvMigrationOutcome::ok());
                            channel.send(MIGRATED_KV, &reply)?;
                        }
                        Ok(KvMigrationStart::Pending) => {
                            migration_started = Some(Instant::now());
                        }
                        Err(error) => {
                            let reply = encode_kv_migration_outcome(
                                &KvMigrationOutcome::err(error, true),
                            );
                            channel.send(MIGRATED_KV, &reply)?;
                        }
                    }
                    watchdog_state.record_progress();
                }
                PAUSE_ROCE if bytes.is_empty() => {
                    if active {
                        return Err(invalid("rank RoCE pause arrived with outstanding frames"));
                    }
                    if roce_paused {
                        return Err(invalid("duplicate rank RoCE pause"));
                    }
                    executor.pause_collectives()?;
                    roce_paused = true;
                    channel.send(PAUSED_ROCE, &[])?;
                    watchdog_state.record_progress();
                }
                RESET_ROCE if bytes.is_empty() => {
                    if active {
                        return Err(invalid("rank RoCE reset arrived with outstanding frames"));
                    }
                    if !roce_paused {
                        return Err(invalid("rank RoCE reset arrived without prior pause"));
                    }
                    executor.reset_collectives()?;
                    roce_paused = false;
                    channel.send(RESUMED_ROCE, &[])?;
                    watchdog_state.record_progress();
                }
                _ => return Err(invalid("unexpected rank command")),
            }
        }
        if let Some(completed) = executor.poll()? {
            progress = true;
            leases.release_through(completed.fence);
            started.pop_front();
            wire::completion_into(&completed, &mut completion_buf);
            wire::append_output_digests(&mut completion_buf, &completed.outputs);
            channel.send(COMPLETE, &completion_buf)?;
            watchdog_state.record_progress();
        }
        if latched_undrained_error.is_none()
            && peer_migration_active(migration_started, executor)
            && let Some(outcome) = poll_rank_migration(executor)
        {
            progress = true;
            migration_started = None;
            let undrained = undrained_migration_error(&outcome);
            let reply = encode_kv_migration_outcome(&outcome);
            let send_result = channel.send(MIGRATED_KV, &reply);
            watchdog_state.record_progress();
            if let Some(error) = undrained {
                if prepared.is_some() && !ready_pending {
                    // `READY` was already sent for `prepared`; keep the loop alive until rank zero
                    // sends `COMMIT` (which we must launch and drain) or `DRAIN`/EOF/timeout.
                    latched_undrained_error = Some(error);
                } else {
                    // No `READY` is outstanding, so rank zero cannot commit `prepared`; drain
                    // frames already submitted and exit without accepting further steps.
                    let drain = drain_peer_outstanding_frames(
                        executor,
                        channel,
                        leases,
                        &mut started,
                        &mut completion_buf,
                        watchdog_state,
                        timeout,
                    );
                    return Err(finish_undrained_migration_exit(error, drain));
                }
            } else {
                send_result?;
            }
        }
        if latched_undrained_error.is_none()
            && ready_pending
            && !leases.should_drain_for_offload()
        {
            progress = true;
            if let Some((fence, graph, _, _, _)) = prepared.as_ref() {
                let payload = identity(*fence, *graph);
                channel.send(READY, &payload)?;
                prepared_at = Some(Instant::now());
                watchdog_state.record_progress();
            }
            ready_pending = false;
        }
        if prepared_at.is_some_and(|time| time.elapsed() > timeout) {
            if let Some(error) = latched_undrained_error.take() {
                let drain = drain_peer_outstanding_frames(
                    executor,
                    channel,
                    leases,
                    &mut started,
                    &mut completion_buf,
                    watchdog_state,
                    timeout,
                );
                return Err(finish_undrained_migration_exit(error, drain));
            }
            return Err(invalid("rank commit deadline expired after preparation"));
        }
        if started.front().is_some_and(|time| time.elapsed() > timeout) {
            return Err(invalid("rank graph completion deadline expired"));
        }
        if latched_undrained_error.is_none()
            && migration_started.is_some_and(|time| time.elapsed() > timeout)
        {
            migration_started = None;
            let error = invalid("rank KV migration completion deadline expired");
            let reply = encode_kv_migration_outcome(&KvMigrationOutcome::err(error.clone(), false));
            let _ = channel.send(MIGRATED_KV, &reply);
            watchdog_state.record_progress();
            if prepared.is_some() && !ready_pending {
                latched_undrained_error = Some(error);
            } else {
                let drain = drain_peer_outstanding_frames(
                    executor,
                    channel,
                    leases,
                    &mut started,
                    &mut completion_buf,
                    watchdog_state,
                    timeout,
                );
                return Err(finish_undrained_migration_exit(error, drain));
            }
        }
        let still_migrating =
            latched_undrained_error.is_none() && peer_migration_active(migration_started, executor);
        let still_active = executor.outstanding() != 0 || prepared.is_some() || still_migrating;
        if !still_active {
            idle_since = None;
            continue;
        }
        watchdog_state.mark_busy();
        if progress || channel.has_complete_buffered_packet() {
            idle_since = None;
            continue;
        }
        let waited = idle_since.get_or_insert_with(Instant::now).elapsed();
        if prepared.is_some() && !ready_pending && executor.outstanding() == 0 {
            // Pure handoff wait: no GPU work in flight, waiting strictly for COMMIT (and
            // polling an overlapping KV migration with adaptive backoff if active).
            if waited < HANDOFF_SPIN_BUDGET {
                std::hint::spin_loop();
            } else {
                #[cfg(unix)]
                {
                    if let Some(at) = prepared_at {
                        let remaining = timeout.saturating_sub(at.elapsed());
                        if remaining.is_zero() {
                            if let Some(error) = latched_undrained_error.take() {
                                return Err(error);
                            }
                            return Err(invalid(
                                "rank commit deadline expired after preparation",
                            ));
                        }
                        let cap = if still_migrating {
                            migration_poll_slice(waited)
                        } else {
                            PEER_COMMIT_POLL_SLICE
                        };
                        let _ = channel.poll_readable_once(remaining.min(cap))?;
                    }
                }
                #[cfg(not(unix))]
                {
                    if still_migrating {
                        std::thread::sleep(migration_poll_slice(waited));
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        } else if ready_pending {
            // Draining in-flight GPU work for offload leases before sending READY.
            if !executor.park() {
                std::hint::spin_loop();
                std::thread::yield_now();
            }
        } else if executor.outstanding() == 0 && still_migrating {
            // Only KV migration is in flight: wake immediately on incoming PREPARE/DRAIN,
            // otherwise poll migration completion with adaptive backoff.
            let slice = migration_poll_slice(waited);
            #[cfg(unix)]
            {
                let _ = channel.poll_readable_once(slice)?;
            }
            #[cfg(not(unix))]
            {
                std::thread::sleep(slice);
            }
        } else {
            // Active GPU frame in flight and socket may deliver pipelined PREPARE or COMMIT.
            #[cfg(unix)]
            let parked = if let Some(slice) = executor.park_sleep_hint() {
                if waited < HANDOFF_SPIN_BUDGET {
                    std::hint::spin_loop();
                } else {
                    let _ = channel.poll_readable_once(slice)?;
                }
                true
            } else {
                false
            };
            #[cfg(not(unix))]
            let parked = false;
            // A local fence wake cannot signal COMMIT for a second, prepared frame.
            if !parked && (prepared.is_some() || !executor.park()) {
                std::hint::spin_loop();
                std::thread::yield_now();
            }
        }
    }
}

/// Run a peer's native control loop until coordinated drain and release.
///
/// # Safety
/// The caller retains all graph owners and b12x IPC mappings when drained is
/// false. A failed collective requires coordinated process termination before
/// reclaiming those resources; this function never synchronizes a stranded graph.
pub unsafe fn serve_rank(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
) -> Shutdown {
    unsafe { serve_rank_with_sleep(manifest, socket, rank, world, None) }
}

/// Run a peer's native control loop with optional VMM sleep/wake control.
///
/// # Safety
/// Same ownership and drain obligations as [`serve_rank`].
pub unsafe fn serve_rank_with_sleep(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
    sleep_controller: Option<Arc<dyn SleepController>>,
) -> Shutdown {
    if !manifest.persistent_workers.is_empty() {
        return Shutdown {
            drained: true,
            error: Some(invalid(
                "persistent workers are only supported on single-rank cores",
            )),
        };
    }
    if manifest.grammar_delivery.is_some() {
        return Shutdown {
            drained: true,
            error: Some(invalid(
                "grammar_delivery is only supported on single-rank cores",
            )),
        };
    }
    if let Err(error) = manifest.validate().and_then(|_| wire::validate_completion_packet(&manifest)) {
        return Shutdown { drained: true, error: Some(error) };
    }
    let leases = crate::offload::PeerGraphLeases::new(
        manifest
            .copy_gate
            .clone()
            .or_else(|| manifest.offload.as_ref().and_then(|b| b.copy_gate())),
        manifest.peer_copy_graphs.clone(),
    );
    let executor = match unsafe { GraphExecutor::new_unstarted_peer(manifest) } {
        Ok(executor) => executor,
        Err(error) => {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    };
    serve_rank_with_controller(socket, rank, world, leases, executor, sleep_controller)
}

#[cfg(test)]
fn serve_rank_with<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
) -> Shutdown {
    serve_rank_with_controller(socket, rank, world, leases, executor, None)
}

fn serve_rank_with_controller<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
    sleep_controller: Option<Arc<dyn SleepController>>,
) -> Shutdown {
    // Rebind in original serve_rank declaration order so local-variable LIFO drop
    // guarantees executor always drops before leases on return, error, or unwind.
    let mut leases = leases;
    let mut executor = executor;
    let watchdog_state = Arc::new(WatchdogState::new());
    let mut watchdog: Option<RankWedgeWatchdog> = None;
    let result = (|| -> Result<()> {
        if world < 2 || !(1..world).contains(&rank) {
            return Err(invalid("invalid tensor-parallel peer identity"));
        }
        if executor.manifest().grammar_delivery.is_some() {
            return Err(invalid(
                "grammar_delivery is only supported on single-rank cores",
            ));
        }
        let mut channel = Channel::new(socket)?;
        let result = (|| -> Result<()> {
            let mut hello = Vec::new();
            number(&mut hello, rank);
            number(&mut hello, world);
            hello.extend(layout(executor.manifest()));
            channel.send(HELLO, &hello)?;
            for index in executor.manifest().referenced_tuning_graphs() {
                let Some(bytes) = startup_message(&mut channel, &mut executor, TUNE)? else { return Ok(()); };
                let mut reader = Reader(&bytes);
                if reader.number()? != index { return Err(invalid("rank startup tuning order differs")); }
                reader.end()?;
                let mut reply = bytes;
                if let Err(error) = executor.run_tuning_graph(index) {
                    reply.extend(error.to_string().as_bytes());
                }
                channel.send(TUNED, &reply)?;
            }
            let Some(ready) = startup_message(&mut channel, &mut executor, READY)? else { return Ok(()); };
            if !ready.is_empty() {
                return Err(invalid("unexpected coordinator readiness payload"));
            }
            executor.finish_startup()?;
            channel.send(STARTED, &[])?;
            watchdog = Some(RankWedgeWatchdog::spawn(
                "flare-peer-wd",
                || false,
                Arc::clone(&watchdog_state),
                TIMEOUT + WATCHDOG_GRACE,
                WATCHDOG_GRACE,
                WATCHDOG_POLL,
                move |reason| {
                    eprintln!(
                        "tensor-parallel peer rank {rank} wedged ({reason:?}); terminating the CUDA process",
                    );
                    std::process::abort();
                },
            )?);
            flare_eos::prefer_high_capacity_cpus();
            serve_rank_loop(
                &mut executor,
                &mut channel,
                &mut leases,
                &watchdog_state,
                TIMEOUT,
                sleep_controller.as_ref(),
            )
        })();
        if let Err(error) = &result {
            watchdog_state.begin_close();
            let _ = channel.nonblocking(false);
            let _ = channel.send(FAILED, error.to_string().as_bytes());
        }
        result
    })();
    watchdog_state.begin_close();
    let shutdown = match result {
        Ok(()) => executor.close(),
        Err(error) => executor.abandon(error),
    };
    leases.finish_shutdown(&shutdown);
    drop(watchdog.take());
    shutdown
}
