/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! External rank-wedge watchdog shared by threaded and socket tensor-parallel executors.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::{Error, ExecutionError, Result};

pub(super) const WATCHDOG_GRACE: Duration = Duration::from_secs(30);
pub(super) const WATCHDOG_POLL: Duration = Duration::from_secs(1);

#[repr(align(64))]
pub(super) struct CacheAligned<T>(pub(super) T);

fn invalid(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WedgeReason {
    /// A peer rank exited while the coordinator remained outside teardown past `peer_exit_grace`.
    PeerExitedWithoutRecovery {
        #[allow(dead_code)]
        elapsed: Duration,
    },
    /// Rank remained busy or held in-flight frames with no forward progress past `stall_timeout`.
    CoordinatorStalled {
        #[allow(dead_code)]
        elapsed: Duration,
    },
    /// Rank entered teardown (`close()`) and failed to return within `stall_timeout`.
    CloseStalled {
        #[allow(dead_code)]
        elapsed: Duration,
    },
}

/// Lock-free heartbeat state observed by [`RankWedgeWatchdog`].
pub(super) struct WatchdogState {
    pub(super) activity: CacheAligned<AtomicU64>,
    busy: CacheAligned<AtomicBool>,
    closing: CacheAligned<AtomicBool>,
    stopped: CacheAligned<AtomicBool>,
    wake_lock: Mutex<()>,
    wake: Condvar,
}

impl WatchdogState {
    pub(super) fn new() -> Self {
        Self {
            activity: CacheAligned(AtomicU64::new(0)),
            busy: CacheAligned(AtomicBool::new(false)),
            closing: CacheAligned(AtomicBool::new(false)),
            stopped: CacheAligned(AtomicBool::new(false)),
            wake_lock: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    pub(super) fn wake(&self) {
        let _guard = self.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_all();
    }

    pub(super) fn mark_busy(&self) {
        if !self.busy.0.swap(true, Ordering::AcqRel) {
            self.wake();
        }
    }

    pub(super) fn mark_idle(&self) {
        self.busy.0.store(false, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn is_busy(&self) -> bool {
        self.busy.0.load(Ordering::Acquire)
    }

    pub(super) fn record_progress(&self) {
        self.activity.0.fetch_add(1, Ordering::Release);
    }

    pub(super) fn begin_close(&self) {
        self.closing.0.store(true, Ordering::Release);
        self.activity.0.fetch_add(1, Ordering::Release);
        self.wake();
    }

    pub(super) fn stop(&self) {
        self.stopped.0.store(true, Ordering::Release);
        self.wake();
    }
}

pub(super) struct WatchdogCallGuard {
    state: Arc<WatchdogState>,
    pub(super) keep_busy: bool,
}

impl WatchdogCallGuard {
    pub(super) fn enter(state: &Arc<WatchdogState>, keep_busy: bool) -> Self {
        state.mark_busy();
        Self {
            state: Arc::clone(state),
            keep_busy,
        }
    }
}

impl Drop for WatchdogCallGuard {
    fn drop(&mut self) {
        if !self.keep_busy {
            self.state.mark_idle();
        }
    }
}

/// Background monitor that detects unrecoverable CUDA or network wedges when cooperative
/// software deadlines cannot execute because the rank thread is blocked in native I/O or CUDA.
pub(super) struct RankWedgeWatchdog {
    state: Arc<WatchdogState>,
    thread: Option<JoinHandle<()>>,
}

impl RankWedgeWatchdog {
    pub(super) fn spawn(
        thread_name: &str,
        peer_exited: impl Fn() -> bool + Send + 'static,
        state: Arc<WatchdogState>,
        stall_timeout: Duration,
        peer_exit_grace: Duration,
        poll_interval: Duration,
        on_wedge: impl FnOnce(WedgeReason) + Send + 'static,
    ) -> Result<Self> {
        let thread_state = state.clone();
        let thread = thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                let mut last_activity = thread_state.activity.0.load(Ordering::Acquire);
                let mut stall_since: Option<Instant> = None;
                let mut peer_exit_since: Option<Instant> = None;
                let mut close_since: Option<Instant> = None;
                let mut on_wedge = Some(on_wedge);
                loop {
                    if thread_state.stopped.0.load(Ordering::Acquire) {
                        break;
                    }
                    let busy = thread_state.busy.0.load(Ordering::Acquire);
                    let closing = thread_state.closing.0.load(Ordering::Acquire);
                    let exited = peer_exited();
                    if !busy && !closing && !exited {
                        stall_since = None;
                        peer_exit_since = None;
                        close_since = None;
                        let guard = thread_state
                            .wake_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        drop(thread_state.wake.wait_while(guard, |_| {
                            !thread_state.stopped.0.load(Ordering::Acquire)
                                && !thread_state.busy.0.load(Ordering::Acquire)
                                && !thread_state.closing.0.load(Ordering::Acquire)
                                && !peer_exited()
                        }));
                        continue;
                    }
                    let now = Instant::now();
                    if closing {
                        let current = thread_state.activity.0.load(Ordering::Acquire);
                        if current != last_activity {
                            last_activity = current;
                            close_since = Some(now);
                        } else {
                            let since = *close_since.get_or_insert(now);
                            let elapsed = now.saturating_duration_since(since);
                            if elapsed >= stall_timeout {
                                if let Some(fire) = on_wedge.take() {
                                    fire(WedgeReason::CloseStalled { elapsed });
                                }
                                break;
                            }
                        }
                    } else {
                        close_since = None;
                        if exited {
                            let since = *peer_exit_since.get_or_insert(now);
                            let elapsed = now.saturating_duration_since(since);
                            if elapsed >= peer_exit_grace {
                                if let Some(fire) = on_wedge.take() {
                                    fire(WedgeReason::PeerExitedWithoutRecovery { elapsed });
                                }
                                break;
                            }
                        } else {
                            peer_exit_since = None;
                        }
                        if busy {
                            let current = thread_state.activity.0.load(Ordering::Acquire);
                            if current != last_activity {
                                last_activity = current;
                                stall_since = Some(now);
                            } else {
                                let since = *stall_since.get_or_insert(now);
                                let elapsed = now.saturating_duration_since(since);
                                if elapsed >= stall_timeout {
                                    if let Some(fire) = on_wedge.take() {
                                        fire(WedgeReason::CoordinatorStalled { elapsed });
                                    }
                                    break;
                                }
                            }
                        } else {
                            stall_since = None;
                        }
                    }
                    let guard = thread_state
                        .wake_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if thread_state.stopped.0.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = thread_state.wake.wait_timeout(guard, poll_interval);
                }
            })
            .map_err(|e| invalid(format!("cannot start rank wedge watchdog: {e}")))?;
        Ok(Self {
            state,
            thread: Some(thread),
        })
    }
}

impl Drop for RankWedgeWatchdog {
    fn drop(&mut self) {
        self.state.stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
