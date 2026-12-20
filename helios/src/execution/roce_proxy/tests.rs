/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic CPU unit tests for `roce_proxy` over an in-process `MockVerbs` RDMA fabric.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use super::abi::{
    CTRL_CREDIT, CTRL_ERROR, CTRL_PIPE_DONE, CTRL_READY_AG, CTRL_READY_RS, CTRL_READY_VL, CTRL_SEQ,
    CTRL_SLOT_CHUNK_PACKS, CTRL_SLOT_CHUNKS, CTRL_SLOT_KIND, CTRL_SLOT_NBYTES, CTRL15_CREDIT,
    CTRL15_PIPE_DONE, CTRL15_READY_AG, CTRL15_READY_RS, CTRL15_READY_VL, CTRL15_SEQ,
    CTRL15_SLOT_CHUNK_PACKS, CTRL15_SLOT_CHUNKS, CTRL15_SLOT_KIND, CTRL15_SLOT_NBYTES,
    HAIRPIN_MAX_INFLIGHT_SEGS, HAIRPIN_SEG_BYTES, KIND_GATHER_SHARDS, KIND_ONESHOT,
    KIND_REDUCE_SCATTER, KIND_RING_AG, KIND_RING_RS, KIND_RING_RSAG, KIND_RING2_STEP1,
    KIND_RING2_STEP2, KIND_TWOSHOT, KIND_VARLEN, RING2_SIGNAL_STRIDE, ROCE_ABI_VERSION,
    ROCE_ABI_VERSION_V14, ROCE_BLOB_BYTES, ROCE_CTRL_BYTES, ROCE_CTRL_BYTES_V14,
    ROCE_CTRL_BYTES_V15, ROCE_FLAG_STRIDE, ROCE_MAX_CHUNKS, ROCE_SLOTS, ROCE_VARLEN_MAX_CHUNKS,
    RingDescriptor, RingMailbox, RoceBlob, RoceLayout, RoceSeqAbi, credit_phases,
    ring_inbox_offset, ring_slot, roce_layout_for_abi,
};
use super::engine::{IdleProbe, RoceProxy, park_slice_for};
use super::verbs::{
    CreatedQp, HcaPortInfo, IBV_WC_SUCCESS, QpConnectParams, RdmaWriteOp, RegisteredMr,
    VerbsBackend, WorkCompletion,
};

#[derive(Clone)]
struct MockMrEntry {
    addr: usize,
    len: usize,
    is_region: bool,
}

struct MockQpState {
    cq_id: usize,
    dest_qp_num: u32,
}

struct MockCompletion {
    wc: WorkCompletion,
    hca_id: usize,
    is_hairpin: bool,
    payload_bytes: usize,
}

struct MockFabricInner {
    next_id: usize,
    mrs_by_rkey: HashMap<u32, MockMrEntry>,
    region_addrs: HashSet<usize>,
    reg_mr_calls: usize,
    fail_reg_mr_on_call: Option<usize>,
    dereg_mr_calls: usize,
    granted_max_inline: u32,
    cqs: HashMap<usize, VecDeque<MockCompletion>>,
    qps: HashMap<usize, MockQpState>,
    qp_hca: HashMap<usize, usize>,
    hca_rank: HashMap<usize, usize>,
    current_rank: usize,
    hairpin_pairs: HashSet<(usize, usize)>,
    /// Optional artificial completion throttling: when true, `poll_cq` releases at most
    /// one completion per call so per-HCA in-flight ceilings are exercised deterministically.
    hold_completions: bool,
    inflight_per_hca: HashMap<usize, usize>,
    peak_inflight_per_hca: HashMap<usize, usize>,
    hairpin_inflight_segs: HashMap<usize, usize>,
    peak_hairpin_inflight_segs: HashMap<usize, usize>,
    hairpin_inflight_bytes: HashMap<usize, usize>,
    peak_hairpin_inflight_bytes: HashMap<usize, usize>,
    max_hairpin_seg_bytes: usize,
    total_posted_ops: usize,
    zero_byte_signaled_writes: usize,
    region_inline_4b_writes: usize,
    region_inline_8b_writes: usize,
}

#[derive(Clone)]
struct MockVerbs {
    inner: Arc<Mutex<MockFabricInner>>,
}

impl MockVerbs {
    fn new(hold_completions: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MockFabricInner {
                next_id: 1,
                mrs_by_rkey: HashMap::new(),
                region_addrs: HashSet::new(),
                reg_mr_calls: 0,
                fail_reg_mr_on_call: None,
                dereg_mr_calls: 0,
                granted_max_inline: 256,
                cqs: HashMap::new(),
                qps: HashMap::new(),
                qp_hca: HashMap::new(),
                hca_rank: HashMap::new(),
                current_rank: 0,
                hairpin_pairs: HashSet::new(),
                hold_completions,
                inflight_per_hca: HashMap::new(),
                peak_inflight_per_hca: HashMap::new(),
                hairpin_inflight_segs: HashMap::new(),
                peak_hairpin_inflight_segs: HashMap::new(),
                hairpin_inflight_bytes: HashMap::new(),
                peak_hairpin_inflight_bytes: HashMap::new(),
                max_hairpin_seg_bytes: 0,
                total_posted_ops: 0,
                zero_byte_signaled_writes: 0,
                region_inline_4b_writes: 0,
                region_inline_8b_writes: 0,
            })),
        }
    }

    fn register_region_addr(&self, addr: usize) {
        self.inner.lock().unwrap().region_addrs.insert(addr);
    }

    fn set_granted_max_inline(&self, max_inline: u32) {
        self.inner.lock().unwrap().granted_max_inline = max_inline;
    }

    fn region_inline_4b_writes(&self) -> usize {
        self.inner.lock().unwrap().region_inline_4b_writes
    }

    fn region_inline_8b_writes(&self) -> usize {
        self.inner.lock().unwrap().region_inline_8b_writes
    }

    fn set_current_rank(&self, rank: usize) {
        self.inner.lock().unwrap().current_rank = rank;
    }

    fn set_hairpin_masks(&self, masks: &[Vec<u8>]) {
        let mut g = self.inner.lock().unwrap();
        g.hairpin_pairs.clear();
        for (src, row) in masks.iter().enumerate() {
            for (dst, &flag) in row.iter().enumerate() {
                if flag != 0 {
                    g.hairpin_pairs.insert((src, dst));
                }
            }
        }
    }

    fn set_fail_reg_mr_on_call(&self, call_num: Option<usize>) {
        self.inner.lock().unwrap().fail_reg_mr_on_call = call_num;
    }

    fn active_mr_count(&self) -> usize {
        self.inner.lock().unwrap().mrs_by_rkey.len()
    }

    fn dereg_mr_calls(&self) -> usize {
        self.inner.lock().unwrap().dereg_mr_calls
    }

    fn peak_inflight(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_inflight_per_hca
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn peak_hairpin_inflight_segs(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_hairpin_inflight_segs
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn peak_hairpin_inflight_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_hairpin_inflight_bytes
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn max_hairpin_seg_bytes(&self) -> usize {
        self.inner.lock().unwrap().max_hairpin_seg_bytes
    }

    fn total_posted_ops(&self) -> usize {
        self.inner.lock().unwrap().total_posted_ops
    }

    fn zero_byte_signaled_writes(&self) -> usize {
        self.inner.lock().unwrap().zero_byte_signaled_writes
    }
}

impl VerbsBackend for MockVerbs {
    type HcaHandle = usize;
    type MrHandle = u32;
    type CqHandle = usize;
    type QpHandle = usize;

    fn open_hca(&self, name: &str, gid_index: u8) -> Result<(Self::HcaHandle, HcaPortInfo), String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        let owner = g.current_rank;
        g.hca_rank.insert(id, owner);
        let mut gid = [0u8; 16];
        gid[0] = id as u8;
        gid[1] = gid_index;
        gid[2] = name.len() as u8;
        Ok((
            id,
            HcaPortInfo {
                lid: id as u16,
                mtu: 5, // IBV_MTU_4096
                gid,
            },
        ))
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        self.inner.lock().unwrap().hca_rank.remove(&hca);
    }

    unsafe fn reg_mr(
        &self,
        _hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, String> {
        let mut g = self.inner.lock().unwrap();
        g.reg_mr_calls += 1;
        if g.fail_reg_mr_on_call == Some(g.reg_mr_calls) {
            return Err("injected reg_mr ENOMEM".into());
        }
        let key = g.next_id as u32;
        g.next_id += 1;
        let is_region = g.region_addrs.contains(&(addr as usize));
        g.mrs_by_rkey.insert(
            key,
            MockMrEntry {
                addr: addr as usize,
                len,
                is_region,
            },
        );
        Ok(RegisteredMr {
            handle: key,
            lkey: key,
            rkey: key,
        })
    }

    fn dereg_mr(&self, _hca: Self::HcaHandle, mr: Self::MrHandle) {
        let mut g = self.inner.lock().unwrap();
        g.dereg_mr_calls += 1;
        let removed = g.mrs_by_rkey.remove(&mr);
        assert!(removed.is_some(), "dereg_mr called for unknown or already-deregistered MR {mr}");
    }

    fn create_cq(&self, _hca: Self::HcaHandle, _cqe: i32) -> Result<Self::CqHandle, String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.cqs.insert(id, VecDeque::new());
        Ok(id)
    }

    fn destroy_cq(&self, _hca: Self::HcaHandle, cq: Self::CqHandle) {
        self.inner.lock().unwrap().cqs.remove(&cq);
    }

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        _max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.qps.insert(
            id,
            MockQpState {
                cq_id: cq,
                dest_qp_num: 0,
            },
        );
        g.qp_hca.insert(id, hca);
        let max_inline = g.granted_max_inline;
        Ok(CreatedQp {
            handle: id,
            qp_num: id as u32,
            max_inline,
        })
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.qps.get_mut(&qp).ok_or_else(|| "unknown mock QP".to_string())?;
        entry.dest_qp_num = params.dest_qp_num;
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        let mut g = self.inner.lock().unwrap();
        g.qps.remove(&qp);
        g.qp_hca.remove(&qp);
    }

    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32> {
        let mut g = self.inner.lock().unwrap();
        let cq_id = g.qps.get(&qp).ok_or(libc::EINVAL)?.cq_id;
        let hca_id = *g.qp_hca.get(&qp).ok_or(libc::EINVAL)?;
        let src_rank = g.hca_rank.get(&hca_id).copied().unwrap_or(0);
        g.total_posted_ops += ops.len();
        // Capture payload bytes carried by this WR chain (excluding a trailing 4/8-byte inline flag).
        let chain_payload_bytes: usize = if ops.len() >= 2 {
            ops[0].length as usize
        } else if ops.len() == 1 && !(ops[0].inline && (ops[0].length == 4 || ops[0].length == 8)) {
            ops[0].length as usize
        } else {
            0
        };

        for op in ops {
            let mr = g.mrs_by_rkey.get(&op.rkey).ok_or(libc::EFAULT)?.clone();
            let remote = op.remote_addr as usize;
            let len = op.length as usize;
            if remote < mr.addr || remote + len > mr.addr + mr.len {
                return Err(libc::EFAULT);
            }
            if mr.is_region && op.inline && op.lkey == 0 {
                if len == 4 {
                    g.region_inline_4b_writes += 1;
                } else if len == 8 {
                    g.region_inline_8b_writes += 1;
                }
            }
            if len > 0 {
                // SAFETY: Both local source and registered remote MR are live pinned allocations
                // owned by the test harness for the duration of the mock cluster.
                unsafe {
                    if len == 4 && remote % 4 == 0 {
                        let val = std::ptr::read_unaligned(op.local_addr as *const u32);
                        (*(remote as *const AtomicU32)).store(val, Ordering::Release);
                    } else if len == 8 && remote % 8 == 0 {
                        let val = std::ptr::read_unaligned(op.local_addr as *const u64);
                        (*(remote as *const AtomicU64)).store(val, Ordering::Release);
                    } else {
                        std::ptr::copy_nonoverlapping(
                            op.local_addr as *const u8,
                            remote as *mut u8,
                            len,
                        );
                    }
                }
            }
            if op.signaled {
                if len == 0 {
                    g.zero_byte_signaled_writes += 1;
                }
                let entry = g.inflight_per_hca.entry(hca_id).or_insert(0);
                *entry += 1;
                let cur = *entry;
                let peak = g.peak_inflight_per_hca.entry(hca_id).or_insert(0);
                if cur > *peak {
                    *peak = cur;
                }
                let dst_peer = (op.wr_id & 0xff) as usize;
                let is_hairpin = g.hairpin_pairs.contains(&(src_rank, dst_peer));
                if is_hairpin {
                    let h_segs = g.hairpin_inflight_segs.entry(hca_id).or_insert(0);
                    *h_segs += 1;
                    let cur_segs = *h_segs;
                    let peak_segs = g.peak_hairpin_inflight_segs.entry(hca_id).or_insert(0);
                    if cur_segs > *peak_segs {
                        *peak_segs = cur_segs;
                    }
                    let h_bytes = g.hairpin_inflight_bytes.entry(hca_id).or_insert(0);
                    *h_bytes += chain_payload_bytes;
                    let cur_bytes = *h_bytes;
                    let peak_bytes = g.peak_hairpin_inflight_bytes.entry(hca_id).or_insert(0);
                    if cur_bytes > *peak_bytes {
                        *peak_bytes = cur_bytes;
                    }
                    if chain_payload_bytes > g.max_hairpin_seg_bytes {
                        g.max_hairpin_seg_bytes = chain_payload_bytes;
                    }
                }
                g.cqs.get_mut(&cq_id).unwrap().push_back(MockCompletion {
                    wc: WorkCompletion {
                        wr_id: op.wr_id,
                        status: IBV_WC_SUCCESS,
                        vendor_err: 0,
                    },
                    hca_id,
                    is_hairpin,
                    payload_bytes: chain_payload_bytes,
                });
            }
        }
        Ok(())
    }

    fn poll_cq(&self, cq: Self::CqHandle, out: &mut [WorkCompletion]) -> Result<usize, i32> {
        let mut g = self.inner.lock().unwrap();
        let max_release = if g.hold_completions {
            1.min(out.len())
        } else {
            out.len()
        };
        let mut drained = Vec::with_capacity(max_release);
        {
            let queue = g.cqs.get_mut(&cq).ok_or(libc::EINVAL)?;
            while drained.len() < max_release {
                let Some(comp) = queue.pop_front() else {
                    break;
                };
                out[drained.len()] = comp.wc;
                drained.push((comp.hca_id, comp.is_hairpin, comp.payload_bytes));
            }
        }
        for (hca_id, is_hairpin, payload_bytes) in &drained {
            if let Some(v) = g.inflight_per_hca.get_mut(hca_id) {
                *v = v.saturating_sub(1);
            }
            if *is_hairpin {
                if let Some(v) = g.hairpin_inflight_segs.get_mut(hca_id) {
                    *v = v.saturating_sub(1);
                }
                if let Some(v) = g.hairpin_inflight_bytes.get_mut(hca_id) {
                    *v = v.saturating_sub(*payload_bytes);
                }
            }
        }
        Ok(drained.len())
    }

    fn wc_status_str(&self, status: u32) -> String {
        if status == IBV_WC_SUCCESS {
            "success".into()
        } else {
            format!("err({status})")
        }
    }
}

struct AlignedRegion {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    len: usize,
}

// SAFETY: Exclusively owned by `MockCluster` and freed only after proxies drop.
unsafe impl Send for AlignedRegion {}
unsafe impl Sync for AlignedRegion {}

impl AlignedRegion {
    fn new_zeroed(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len.max(4096), 4096).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned region allocation failed");
        Self { ptr, layout, len }
    }

    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl std::ops::Deref for AlignedRegion {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedRegion {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct MockCluster {
    seq_abi: RoceSeqAbi,
    n_rail: usize,
    layout: RoceLayout,
    regions: Vec<AlignedRegion>,
    proxies: Vec<RoceProxy<MockVerbs>>,
    fabric: MockVerbs,
}

impl MockCluster {
    #[allow(clippy::too_many_arguments)]
    fn new(
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
    ) -> Self {
        Self::new_with_abi(
            RoceSeqAbi::V14U32,
            world,
            n_rail,
            slot_bytes,
            pipe_bytes,
            varlen_bytes,
            ring_mode,
            hairpin_masks,
            relay_plans,
            hold_completions,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_abi(
        seq_abi: RoceSeqAbi,
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
        initial_seq: u64,
    ) -> Self {
        Self::build(
            seq_abi,
            world,
            n_rail,
            slot_bytes,
            pipe_bytes,
            varlen_bytes,
            ring_mode,
            hairpin_masks,
            relay_plans,
            hold_completions,
            initial_seq,
            None,
        )
    }

    /// A two-rail mesh, ring or chain cluster with 4096-byte slots at `seq_abi`, with `probe`
    /// attached to rank 0 before start; the probe holds rank 0's proxy thread on its chosen idle
    /// iteration.
    fn new_with_probe(
        seq_abi: RoceSeqAbi,
        world: usize,
        ring_mode: Option<bool>,
        hairpin_masks: Option<&[Vec<u8>]>,
        probe: Arc<IdleProbe>,
    ) -> Self {
        Self::build(
            seq_abi,
            world,
            2,
            4096,
            0,
            0,
            ring_mode,
            hairpin_masks,
            None,
            false,
            0,
            Some(probe),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        seq_abi: RoceSeqAbi,
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
        initial_seq: u64,
        probe: Option<Arc<IdleProbe>>,
    ) -> Self {
        let layout =
            roce_layout_for_abi(seq_abi, world, slot_bytes, pipe_bytes, varlen_bytes).unwrap();
        let fabric = MockVerbs::new(hold_completions);
        if let Some(masks) = hairpin_masks {
            fabric.set_hairpin_masks(masks);
        }
        let mut regions: Vec<AlignedRegion> = (0..world)
            .map(|_| AlignedRegion::new_zeroed(layout.total_bytes as usize))
            .collect();
        let hca_names: Vec<&str> = (0..n_rail)
            .map(|k| if k == 0 { "mlx5_0" } else { "mlx5_1" })
            .collect();
        let gids = vec![3i32; n_rail];

        let mut proxies = Vec::with_capacity(world);
        for r in 0..world {
            fabric.set_current_rank(r);
            fabric.register_region_addr(regions[r].as_ptr() as usize);
            let proxy = unsafe {
                RoceProxy::create_with_backend_and_abi(
                    fabric.clone(),
                    seq_abi,
                    world,
                    r,
                    &hca_names,
                    &gids,
                    0,
                    4,
                    regions[r].as_mut_ptr(),
                    layout.total_bytes,
                    slot_bytes,
                    pipe_bytes,
                    varlen_bytes,
                )
            }
            .unwrap();
            match ring_mode {
                Some(false) => proxy.enable_ring().unwrap(),
                Some(true) => proxy.enable_ring_open().unwrap(),
                None => {}
            }
            if let Some(masks) = hairpin_masks {
                proxy.set_hairpin_peers(&masks[r]).unwrap();
            }
            if let (0, Some(probe)) = (r, &probe) {
                proxy.set_idle_probe(Arc::clone(probe)).unwrap();
            }
            proxies.push(proxy);
        }

        let mut all_blobs = Vec::with_capacity(world * ROCE_BLOB_BYTES);
        for p in &proxies {
            all_blobs.extend_from_slice(&p.local_blob().unwrap());
        }
        let mut routes = vec![0i32; world * n_rail * 2];
        for p in 0..world {
            for k in 0..n_rail {
                routes[(p * n_rail + k) * 2] = k as i32;
                routes[(p * n_rail + k) * 2 + 1] = k as i32;
            }
        }
        for (r, p) in proxies.iter().enumerate() {
            p.connect(&all_blobs, &routes, n_rail).unwrap();
            if let Some(plans) = relay_plans {
                p.set_relay(&plans[r]).unwrap();
            }
            if initial_seq != 0 {
                unsafe {
                    let ctrl = regions[r].as_ptr().add(layout.ctrl_off as usize);
                    match seq_abi {
                        RoceSeqAbi::V14U32 => {
                            (&*(ctrl.add(CTRL_SEQ * 4) as *const AtomicU32))
                                .store(initial_seq as u32, Ordering::Release);
                        }
                        RoceSeqAbi::V15U64 => {
                            (&*(ctrl.add(CTRL15_SEQ) as *const AtomicU64))
                                .store(initial_seq, Ordering::Release);
                        }
                    }
                }
            }
            p.start().unwrap();
        }
        Self {
            seq_abi,
            n_rail,
            layout,
            regions,
            proxies,
            fabric,
        }
    }

    fn ctrl_word(&self, rank: usize, idx: usize) -> &AtomicU32 {
        assert_eq!(self.seq_abi, RoceSeqAbi::V14U32);
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize) as *const AtomicU32)
                .add(idx)
        }
    }

    fn ctrl15_u64(&self, rank: usize, byte_off: usize) -> &AtomicU64 {
        assert_eq!(self.seq_abi, RoceSeqAbi::V15U64);
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize + byte_off) as *const AtomicU64)
        }
    }

    fn ctrl15_u32(&self, rank: usize, byte_off: usize) -> &AtomicU32 {
        assert_eq!(self.seq_abi, RoceSeqAbi::V15U64);
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize + byte_off) as *const AtomicU32)
        }
    }

    fn flag_word(&self, rank: usize, byte_off: u64) -> &AtomicU32 {
        unsafe { &*(self.regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU32) }
    }

    fn flag_u64(&self, rank: usize, byte_off: u64) -> &AtomicU64 {
        unsafe { &*(self.regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU64) }
    }

    fn wait_u32(&self, word: &AtomicU32, expected: u32, label: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while word.load(Ordering::Acquire) != expected {
            for (r, p) in self.proxies.iter().enumerate() {
                assert!(!p.failed(), "rank {r} failed while waiting for {label}: {}", p.error());
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {label} == {expected} (got {})",
                word.load(Ordering::Acquire)
            );
            std::thread::yield_now();
        }
    }

    fn wait_u64(&self, word: &AtomicU64, expected: u64, label: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while word.load(Ordering::Acquire) != expected {
            for (r, p) in self.proxies.iter().enumerate() {
                assert!(!p.failed(), "rank {r} failed while waiting for {label}: {}", p.error());
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {label} == {expected} (got {})",
                word.load(Ordering::Acquire)
            );
            std::thread::yield_now();
        }
    }
}

impl Drop for MockCluster {
    fn drop(&mut self) {
        for p in &self.proxies {
            p.stop();
        }
        // Drop proxies before `self.regions` drops so MRs deregister while regions are live.
        self.proxies.clear();
    }
}

#[test]
fn layout_and_blob_constants_match_abi_14_and_15() {
    assert_eq!(ROCE_ABI_VERSION_V14, 14);
    assert_eq!(ROCE_ABI_VERSION, 15);
    assert_eq!(ROCE_CTRL_BYTES_V14, 4096);
    assert_eq!(ROCE_CTRL_BYTES_V15, 8192);
    assert_eq!(ROCE_CTRL_BYTES, 8192);
    assert_eq!(ROCE_BLOB_BYTES, 1176);

    for abi in [9, 10, 11, 14] {
        let resolved = RoceSeqAbi::from_core_abi(abi).unwrap();
        assert_eq!(resolved, RoceSeqAbi::V14U32);
        assert_eq!(resolved.wire_abi(), 14);
        assert_eq!(resolved.ctrl_bytes(), 4096);
        assert_eq!(resolved.flag_bytes(), 4);
        assert_eq!(resolved.max_seq(), i32::MAX as u64);
    }
    let abi15 = RoceSeqAbi::from_core_abi(15).unwrap();
    assert_eq!(abi15, RoceSeqAbi::V15U64);
    assert_eq!(abi15.wire_abi(), 15);
    assert_eq!(abi15.ctrl_bytes(), 8192);
    assert_eq!(abi15.flag_bytes(), 8);
    assert_eq!(abi15.max_seq(), i64::MAX as u64);
    for bad in [0, 8, 12, 13, 16, 17, u32::MAX] {
        assert_eq!(RoceSeqAbi::from_core_abi(bad), None, "ABI {bad}");
    }

    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 1, 4096, 0, 0).is_none());
    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 17, 4096, 0, 0).is_none());
    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 4, 0, 0, 0).is_none());
    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 4, 4097, 0, 0).is_none());

    for (world, slot_bytes, pipe_bytes, varlen_bytes) in [
        (2, 4096, 0, 0),
        (4, 4096, 4096, 4096),
        (8, 2 << 20, 8 << 20, 1 << 20),
        (16, 4096, 16384, 0),
    ] {
        let l14 =
            roce_layout_for_abi(RoceSeqAbi::V14U32, world, slot_bytes, pipe_bytes, varlen_bytes)
                .unwrap();
        let l15 =
            roce_layout_for_abi(RoceSeqAbi::V15U64, world, slot_bytes, pipe_bytes, varlen_bytes)
                .unwrap();

        assert_eq!(l14.recv_off, 0);
        assert_eq!(l15.recv_off, l14.recv_off);
        assert_eq!(l15.flag_off, l14.flag_off);
        assert_eq!(l15.send_off, l14.send_off);
        assert_eq!(l15.ctrl_off, l14.ctrl_off);
        assert_eq!(l15.shard_cap, l14.shard_cap);
        assert_eq!(l14.pipe_send_off, l14.ctrl_off + 4096);
        assert_eq!(l15.pipe_send_off, l15.ctrl_off + 8192);
        assert_eq!(l15.pipe_send_off - l14.pipe_send_off, 4096);
        assert_eq!(l15.pipe_recv_off - l14.pipe_recv_off, 4096);
        assert_eq!(l15.pipe_flag_off - l14.pipe_flag_off, 4096);
        assert_eq!(l15.varlen_recv_off - l14.varlen_recv_off, 4096);
        assert_eq!(l15.varlen_flag_off - l14.varlen_flag_off, 4096);
        assert_eq!(l15.total_bytes - l14.total_bytes, 4096);
    }

    let mut blob = RoceBlob::default();
    blob.region_addr = 0xdead_beef_0000;
    blob.lanes = 4;
    blob.ring_window = 16;
    blob.qp_num[1][3][2] = 777;
    let roundtrip = RoceBlob::from_bytes(&blob.to_bytes()).unwrap();
    assert_eq!(roundtrip, blob);
}

#[test]
fn credit_transition_matrix_matches_protocol() {
    assert_eq!(credit_phases(KIND_ONESHOT, KIND_TWOSHOT), 0);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_TWOSHOT), 0);
    assert_eq!(credit_phases(KIND_REDUCE_SCATTER, KIND_REDUCE_SCATTER), 1);
    assert_eq!(credit_phases(KIND_REDUCE_SCATTER, KIND_TWOSHOT), 1);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_GATHER_SHARDS), 2);
    assert_eq!(credit_phases(KIND_GATHER_SHARDS, KIND_GATHER_SHARDS), 2);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_RING_RS), 1);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_RING_AG), 2);
    assert_eq!(credit_phases(KIND_RING_RSAG, KIND_TWOSHOT), 1);
}

#[test]
fn oneshot_mesh_and_cpu_ring_relay_deliver_exact_bytes() {
    for ring_mode in [None, Some(false), Some(true)] {
        let cluster = MockCluster::new(4, 2, 4096, 0, 0, ring_mode, None, None, false);
        let seq = 1u32;
        let slot = (seq & 1) as usize;
        let nbytes = 256u32;

        // Stage distinct patterns in each rank's send[slot], then ring the doorbell.
        for r in 0..4 {
            let send_off = cluster.layout.send_off as usize + slot * 4096;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                        ((r * 41 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(KIND_ONESHOT, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }

        // Verify every rank receives every peer's payload and both rail flags.
        for dst in 0..4 {
            for src in 0..4 {
                if src == dst {
                    continue;
                }
                let flag_base = cluster.layout.flag_off
                    + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("oneshot mode={ring_mode:?} dst={dst} src={src} rail={k}"),
                    );
                }
                let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
                for i in 0..(nbytes as usize) {
                    let got = cluster.regions[dst][recv_off + i];
                    let expected = ((src * 41 + i) & 0xff) as u8;
                    assert_eq!(got, expected, "mismatch mode={ring_mode:?} dst={dst} src={src} byte={i}");
                }
            }
        }
        if ring_mode.is_some() {
            let total_relayed: u64 = cluster.proxies.iter().map(|p| p.stat(3)).sum();
            assert!(total_relayed > 0, "expected CPU ring relay forwards for {ring_mode:?}");
        }
    }
}

#[test]
fn hairpin_pacing_bounds_per_hca_inflight_segments_below_128kib() {
    // 4-rank open chain where rank 0 reaches peers 2 and 3 via intermediate NIC hairpinning
    // on the same egress HCAs. An over-budget 512 KiB one-shot write must stay <= 2 segments
    // (128 KiB) in flight per egress HCA.
    let masks = vec![
        vec![0, 0, 1, 1],
        vec![0, 0, 0, 1],
        vec![1, 0, 0, 0],
        vec![1, 1, 0, 0],
    ];
    let slot_bytes = 512 * 1024;
    let cluster = MockCluster::new(4, 2, slot_bytes, 0, 0, None, Some(&masks), None, true);
    let seq = 1u32;
    let slot = 1usize;
    let nbytes = 512 * 1024u32;

    for r in 0..4 {
        let send_off = cluster.layout.send_off as usize + slot * slot_bytes as usize;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((r * 17 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_KIND + slot)
            .store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
    }

    for dst in 0..4 {
        for src in 0..4 {
            if src == dst {
                continue;
            }
            let flag_base = cluster.layout.flag_off
                + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u32(
                    cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("hairpin dst={dst} src={src} rail={k}"),
                );
            }
        }
    }
    // Check that each 256 KiB rail stripe was sub-segmented into <= 64 KiB paced writes.
    assert!(
        cluster.fabric.total_posted_ops() > 4 * 3 * 2 * 2,
        "expected sub-segmented 64 KiB hairpin writes"
    );
    // For rank 0, peers 1 (1-hop unpaced) runs pass 0, then peers 2 and 3 (multi-hop paced)
    // run pass 1 bounded by HAIRPIN_MAX_INFLIGHT_SEGS + unpaced pass-0 drain. Verify bytes intact.
    let recv_off = cluster.layout.recv_off as usize + (0 * ROCE_SLOTS + slot) * slot_bytes as usize;
    for i in [0, 65535, 65536, 262143, 262144, (nbytes as usize) - 1] {
        assert_eq!(cluster.regions[3][recv_off + i], (i & 0xff) as u8);
    }
    assert!(
        cluster.fabric.peak_inflight() > 0,
        "expected tracked in-flight signaled WRs in mock fabric"
    );
    let peak_hairpin_segs = cluster.fabric.peak_hairpin_inflight_segs();
    let peak_hairpin_bytes = cluster.fabric.peak_hairpin_inflight_bytes();
    let max_hairpin_seg = cluster.fabric.max_hairpin_seg_bytes();
    assert!(
        peak_hairpin_segs > 0 && peak_hairpin_segs <= HAIRPIN_MAX_INFLIGHT_SEGS as usize,
        "per-egress-HCA peak in-flight hairpin segments {peak_hairpin_segs} exceeded cap {}",
        HAIRPIN_MAX_INFLIGHT_SEGS
    );
    assert!(
        peak_hairpin_bytes > 0
            && peak_hairpin_bytes <= (HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS) as usize,
        "per-egress-HCA peak in-flight hairpin bytes {peak_hairpin_bytes} exceeded 128 KiB cap"
    );
    assert!(
        max_hairpin_seg > 0 && max_hairpin_seg <= HAIRPIN_SEG_BYTES as usize,
        "hairpin segment size {max_hairpin_seg} exceeded 64 KiB cap"
    );
    assert_eq!(HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS, 128 * 1024);
}

#[test]
fn pipelined_twoshot_credit_transitions_and_allgather_relay_work_end_to_end() {
    // Paired-cable all-gather relay for 4 ranks: pairs (0,1) and (2,3).
    // Rank 0 sends directly to 1 and 2; rank 2 forwards 0's AG chunks to 3.
    let relay_plans = vec![
        vec![-1, -1, -1, 2, -1, -1, 1, -1], // rank 0: via[3]=2, forward 2->1
        vec![-1, -1, 3, -1, -1, -1, -1, 0], // rank 1: via[2]=3, forward 3->0
        vec![-1, 0, -1, -1, 3, -1, -1, -1], // rank 2: via[1]=0, forward 0->3
        vec![1, -1, -1, -1, -1, 2, -1, -1], // rank 3: via[0]=1, forward 1->2
    ];
    let cluster = MockCluster::new(4, 2, 4096, 8192, 4096, None, None, Some(&relay_plans), false);

    // Op 1: KIND_REDUCE_SCATTER, Op 2: KIND_REDUCE_SCATTER (triggers CREDIT_RS),
    // Op 3: KIND_GATHER_SHARDS, Op 4: KIND_GATHER_SHARDS (triggers CREDIT_AG + relay forwarding).
    let ops = [
        (1u32, KIND_REDUCE_SCATTER),
        (2u32, KIND_REDUCE_SCATTER),
        (3u32, KIND_GATHER_SHARDS),
        (4u32, KIND_GATHER_SHARDS),
    ];
    let nbytes = 4096u32;
    let total_packs = nbytes / 16; // 256 packs -> 64 packs per shard
    let chunk_packs = 32u32;
    let chunks = 2u32;

    for &(seq, kind) in &ops {
        let slot = (seq & 1) as usize;
        for r in 0..4 {
            let ps_off = cluster.layout.pipe_send_off as usize;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(ps_off + i).cast_mut() =
                        ((seq as usize * 13 + r * 31 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                .store(chunk_packs, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                .store(chunks, Ordering::Relaxed);
            for c in 0..chunks as usize {
                if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + c)
                        .store(seq, Ordering::Release);
                }
                if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
            }
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for r in 0..4 {
            cluster.wait_u32(
                cluster.ctrl_word(r, CTRL_PIPE_DONE),
                seq,
                &format!("pipe_done rank={r} seq={seq} kind={kind}"),
            );
        }
        assert_eq!(total_packs / 4, chunk_packs * chunks);
    }

    let relayed: u64 = cluster.proxies.iter().map(|p| p.stat(5)).sum();
    assert!(relayed > 0, "expected all-gather relay forwards across paired cables");
    assert!(cluster.proxies.iter().all(|p| p.stat(6) == 1));
}

#[test]
fn ring2_and_1hop_closed_ring_collectives_deliver_all_shards() {
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(false), None, None, false);

    // 1. Two-step 4-rank closed ring (KIND_RING2_STEP1 & KIND_RING2_STEP2).
    for (seq, kind) in [(1u32, KIND_RING2_STEP1), (2u32, KIND_RING2_STEP2)] {
        let slot = (seq & 1) as usize;
        let nbytes = 512u32;
        for r in 0..4 {
            let send_off = cluster.layout.send_off as usize + slot * 4096;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                        ((seq as usize + r * 7 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for dst in 0..4 {
            for nb in [(dst + 1) & 3, (dst + 3) & 3] {
                let flag_base = cluster.layout.flag_off
                    + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("ring2 seq={seq} dst={dst} nb={nb} rail={k}"),
                    );
                }
            }
        }
    }

    // 2. 1-hop bidirectional closed-ring RS, AG, and fused RSAG (op kinds 7, 8, 9).
    let nbytes = 4096u32; // 256 packs -> 128 per dir -> 32 per shard -> 2 chunks of 16 packs
    let chunk_packs = 16u32;
    let chunks = 2u32;
    for (seq, kind) in [(3u32, KIND_RING_RS), (4u32, KIND_RING_AG), (5u32, KIND_RING_RSAG)] {
        let slot = (seq & 1) as usize;
        for r in 0..4 {
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                .store(chunk_packs, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                .store(chunks, Ordering::Relaxed);
            if kind == KIND_RING_RS || kind == KIND_RING_RSAG {
                for word in 0..(3 * chunks as usize) {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + word)
                        .store(seq, Ordering::Release);
                }
            }
            if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
                for c in 0..chunks as usize {
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
            }
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for r in 0..4 {
            cluster.wait_u32(
                cluster.ctrl_word(r, CTRL_PIPE_DONE),
                seq,
                &format!("ring_bidir rank={r} seq={seq} kind={kind}"),
            );
        }
        // Verify final AG flags landed on both directions for AG/RSAG.
        if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
            for r in 0..4 {
                for dir in 0..2 {
                    let flag_row = 4 + dir;
                    let last_flag_idx = (2 * chunks as usize) + (chunks as usize - 1);
                    let flag_off = cluster.layout.pipe_flag_off
                        + (((flag_row * ROCE_MAX_CHUNKS + last_flag_idx) * cluster.n_rail) as u64)
                            * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        assert_eq!(
                            cluster
                                .flag_word(r, flag_off + k as u64 * ROCE_FLAG_STRIDE)
                                .load(Ordering::Acquire),
                            seq
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn varlen_allgather_handles_nonzero_and_empty_contributions() {
    let cluster = MockCluster::new(4, 2, 4096, 0, 4096, None, None, None, false);
    let seq = 1u32;
    let slot = 1usize;
    let chunk_packs = 16u32;

    // Ranks 0, 1, 2 send 512 B (2 chunks); rank 3 sends 0 B (1 empty flag chunk).
    for r in 0..4 {
        let nbytes = if r == 3 { 0u32 } else { 512u32 };
        let chunks = if r == 3 { 1u32 } else { 2u32 };
        let row_off =
            cluster.layout.varlen_recv_off as usize + (slot * 4 + r) * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                    ((r * 53 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_KIND + slot)
            .store(KIND_VARLEN, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
            .store(chunks, Ordering::Relaxed);
        for c in 0..chunks as usize {
            cluster
                .ctrl_word(r, CTRL_READY_VL + c)
                .store(seq, Ordering::Release);
        }
        cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
    }

    for dst in 0..4 {
        for src in 0..4 {
            if src == dst {
                continue;
            }
            let chunks = if src == 3 { 1usize } else { 2usize };
            for c in 0..chunks {
                let flag_off = cluster.layout.varlen_flag_off
                    + ((((slot * 4 + src) * ROCE_VARLEN_MAX_CHUNKS + c) * cluster.n_rail) as u64)
                        * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("varlen dst={dst} src={src} chunk={c} rail={k}"),
                    );
                }
            }
            if src != 3 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * 4 + src) * 4096;
                for i in 0..512 {
                    assert_eq!(cluster.regions[dst][row_off + i], ((src * 53 + i) & 0xff) as u8);
                }
            }
        }
    }
}

#[test]
fn peer_commit_precedes_rank_zero_doorbell_launch_across_barrier() {
    // Multi-thread CPU barrier test verifying rank-zero doorbell submission happens
    // strictly after peer commit publication across a cross-rank Barrier.
    let cluster = Arc::new(MockCluster::new(2, 2, 4096, 0, 0, None, None, None, false));
    let barrier = Arc::new(Barrier::new(2));
    let peer_committed = Arc::new(AtomicUsize::new(0));
    let rank0_observed_commit = Arc::new(AtomicUsize::new(0));

    let c_peer = Arc::clone(&cluster);
    let b_peer = Arc::clone(&barrier);
    let committed_peer = Arc::clone(&peer_committed);
    let peer_thread = std::thread::spawn(move || {
        // Peer publishes commit first, then releases the cross-rank barrier before launching op 1.
        committed_peer.store(1, Ordering::Release);
        b_peer.wait();
        c_peer.ctrl_word(1, CTRL_SLOT_NBYTES + 1).store(64, Ordering::Relaxed);
        c_peer.ctrl_word(1, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
        c_peer.ctrl_word(1, CTRL_SEQ).store(1, Ordering::Release);
    });

    barrier.wait();
    rank0_observed_commit.store(peer_committed.load(Ordering::Acquire), Ordering::Release);
    cluster.ctrl_word(0, CTRL_SLOT_NBYTES + 1).store(64, Ordering::Relaxed);
    cluster.ctrl_word(0, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
    cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);

    peer_thread.join().unwrap();
    assert_eq!(rank0_observed_commit.load(Ordering::Acquire), 1);

    for (dst, src) in [(0usize, 1usize), (1usize, 0usize)] {
        let flag_base = cluster.layout.flag_off
            + ((src * ROCE_SLOTS + 1) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
        for k in 0..cluster.n_rail {
            cluster.wait_u32(
                cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                1,
                "barrier oneshot",
            );
        }
    }
}

#[test]
fn enable_ring_partial_reg_mr_failure_deregisters_before_free() {
    let layout = roce_layout_for_abi(RoceSeqAbi::V15U64, 4, 4096, 0, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut region = AlignedRegion::new_zeroed(layout.total_bytes as usize);
    let hca_names = ["mlx5_0", "mlx5_1"];
    let gids = [3i32, 3i32];

    let proxy = unsafe {
        RoceProxy::create_with_backend(
            fabric.clone(),
            4,
            0,
            &hca_names,
            &gids,
            0,
            4,
            region.as_mut_ptr(),
            layout.total_bytes,
            4096,
            0,
            0,
        )
    }
    .unwrap();
    // Main region registered on both HCAs (2 reg_mr calls).
    assert_eq!(fabric.active_mr_count(), 2);
    assert_eq!(fabric.dereg_mr_calls(), 0);

    // Fail the 4th reg_mr call (HCA 1 during enable_ring) after HCA 0 succeeds (3rd call).
    fabric.set_fail_reg_mr_on_call(Some(4));
    let err = proxy.enable_ring().unwrap_err();
    assert!(err.contains("register ring mailboxes"), "{err}");
    // HCA 0's ring MR must have been deregistered immediately before returning Err.
    assert_eq!(fabric.active_mr_count(), 2);
    assert_eq!(fabric.dereg_mr_calls(), 1);

    // Clear fault injection and verify retry with enable_ring_open succeeds atomically
    // and sets the open-ring endpoint peer count (1 for rank 0 of 4) without leaking MRs.
    fabric.set_fail_reg_mr_on_call(None);
    proxy.enable_ring_open().unwrap();
    assert_eq!(fabric.active_mr_count(), 4);
    assert_eq!(proxy.stat(4), 1);

    drop(proxy);
    assert_eq!(fabric.active_mr_count(), 0);
    assert_eq!(fabric.dereg_mr_calls(), 5);
}

#[test]
fn pause_drain_reset_resume_supports_multiple_rollovers_across_mesh_ring_and_chain() {
    for ring_mode in [None, Some(false), Some(true)] {
        let cluster = MockCluster::new(4, 2, 4096, 8192, 4096, ring_mode, None, None, true);

        for cycle in 0..3usize {
            // Op 1: KIND_ONESHOT
            let seq = 1u32;
            let slot = (seq & 1) as usize;
            let nbytes = 256u32;
            for r in 0..4 {
                let send_off = cluster.layout.send_off as usize + slot * 4096;
                for i in 0..(nbytes as usize) {
                    unsafe {
                        *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                            ((cycle * 73 + r * 41 + i) & 0xff) as u8;
                    }
                }
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(KIND_ONESHOT, Ordering::Relaxed);
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    let flag_base = cluster.layout.flag_off
                        + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        cluster.wait_u32(
                            cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                            seq,
                            &format!("rollover oneshot mode={ring_mode:?} cycle={cycle} dst={dst} src={src} rail={k}"),
                        );
                    }
                    let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
                    for i in 0..(nbytes as usize) {
                        assert_eq!(
                            cluster.regions[dst][recv_off + i],
                            ((cycle * 73 + src * 41 + i) & 0xff) as u8
                        );
                    }
                }
            }

            // Op 2: KIND_TWOSHOT (exercises pipe_flag_off zeroing across rollovers)
            let seq = 2u32;
            let slot = (seq & 1) as usize;
            let pipe_nbytes = 4096u32;
            let chunk_packs = 32u32;
            let chunks = 2u32;
            for r in 0..4 {
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(pipe_nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(KIND_TWOSHOT, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                    .store(chunk_packs, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                    .store(chunks, Ordering::Relaxed);
                for c in 0..chunks as usize {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + c)
                        .store(seq, Ordering::Release);
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for r in 0..4 {
                cluster.wait_u32(
                    cluster.ctrl_word(r, CTRL_PIPE_DONE),
                    seq,
                    &format!("rollover twoshot mode={ring_mode:?} cycle={cycle} rank={r}"),
                );
            }
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    for phase in 0..2usize {
                        for c in 0..chunks as usize {
                            let flag_off = cluster.layout.pipe_flag_off
                                + ((((phase * 4 + src) * ROCE_MAX_CHUNKS + c) * cluster.n_rail)
                                    as u64)
                                    * ROCE_FLAG_STRIDE;
                            for k in 0..cluster.n_rail {
                                cluster.wait_u32(
                                    cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                                    seq,
                                    &format!(
                                        "rollover twoshot flag mode={ring_mode:?} cycle={cycle} dst={dst} src={src} phase={phase} chunk={c} rail={k}"
                                    ),
                                );
                            }
                        }
                    }
                }
            }

            // Op 3: KIND_VARLEN (exercises varlen_flag_off zeroing across rollovers)
            let seq = 3u32;
            let slot = (seq & 1) as usize;
            let vl_nbytes = 256u32;
            let vl_chunk_packs = 16u32;
            let vl_chunks = 1u32;
            for r in 0..4 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * 4 + r) * 4096;
                for i in 0..(vl_nbytes as usize) {
                    unsafe {
                        *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                            ((cycle * 29 + r * 53 + i) & 0xff) as u8;
                    }
                }
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(vl_nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(KIND_VARLEN, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                    .store(vl_chunk_packs, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                    .store(vl_chunks, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_READY_VL)
                    .store(seq, Ordering::Release);
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    let flag_off = cluster.layout.varlen_flag_off
                        + ((((slot * 4 + src) * ROCE_VARLEN_MAX_CHUNKS) * cluster.n_rail) as u64)
                            * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        cluster.wait_u32(
                            cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                            seq,
                            &format!("rollover varlen mode={ring_mode:?} cycle={cycle} dst={dst} src={src} rail={k}"),
                        );
                    }
                }
            }

            // Barrier 1: pause and drain all ranks concurrently so multi-hop ring ACKs complete.
            std::thread::scope(|s| {
                for p in &cluster.proxies {
                    s.spawn(move || p.pause_and_drain().unwrap());
                }
            });
            for p in &cluster.proxies {
                assert!(!p.failed());
                assert_eq!(p.stat(2), 3);
            }

            // Barrier 2: reset control/flag slices and resume all proxies.
            for p in &cluster.proxies {
                p.reset_and_resume().unwrap();
            }
            for r in 0..4 {
                assert_eq!(cluster.proxies[r].stat(2), 0);
                assert_eq!(cluster.ctrl_word(r, CTRL_SEQ).load(Ordering::Acquire), 0);
                assert_eq!(cluster.ctrl_word(r, CTRL_PIPE_DONE).load(Ordering::Acquire), 0);
                let flag_base = cluster.layout.flag_off;
                assert_eq!(cluster.flag_word(r, flag_base).load(Ordering::Acquire), 0);
                assert_eq!(
                    cluster.flag_word(r, cluster.layout.pipe_flag_off).load(Ordering::Acquire),
                    0
                );
                assert_eq!(
                    cluster.flag_word(r, cluster.layout.varlen_flag_off).load(Ordering::Acquire),
                    0
                );
            }
        }
    }
}

#[test]
fn pause_and_drain_flushes_unsignaled_ring2_wrs_mid_and_full_stride() {
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(false), None, None, true);

    let run_ring2_ops = |count: u32, tag: u8| {
        for seq in 1..=count {
            let kind = if (seq & 1) == 1 {
                KIND_RING2_STEP1
            } else {
                KIND_RING2_STEP2
            };
            let slot = (seq & 1) as usize;
            let nbytes = 512u32;
            for r in 0..4 {
                let send_off = cluster.layout.send_off as usize + slot * 4096;
                for i in 0..(nbytes as usize) {
                    unsafe {
                        *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                            ((tag as usize + seq as usize + r * 7 + i) & 0xff) as u8;
                    }
                }
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(kind, Ordering::Relaxed);
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for dst in 0..4 {
                for nb in [(dst + 1) & 3, (dst + 3) & 3] {
                    let flag_base = cluster.layout.flag_off
                        + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        cluster.wait_u32(
                            cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                            seq,
                            &format!("ring2 flush tag={tag} seq={seq} dst={dst} nb={nb} rail={k}"),
                        );
                    }
                }
            }
        }
    };

    // Case A: mid-stride (2 ops -> 1 unsignaled WR on every neighbor/rail).
    run_ring2_ops(2, 1);
    assert_eq!(cluster.fabric.zero_byte_signaled_writes(), 0);
    std::thread::scope(|s| {
        for p in &cluster.proxies {
            s.spawn(move || p.pause_and_drain().unwrap());
        }
    });
    // 4 ranks * 2 neighbors * 2 rails = 16 zero-byte signaled flush writes.
    assert_eq!(cluster.fabric.zero_byte_signaled_writes(), 4 * 2 * 2);
    for p in &cluster.proxies {
        p.reset_and_resume().unwrap();
    }

    // Case B: exact RING2_SIGNAL_STRIDE (16 ops -> ring2_unsignaled wraps back to 0 while
    // 15 unsignaled WRs remain unretired on every neighbor/rail).
    run_ring2_ops(RING2_SIGNAL_STRIDE as u32, 2);
    let before = cluster.fabric.zero_byte_signaled_writes();
    std::thread::scope(|s| {
        for p in &cluster.proxies {
            s.spawn(move || p.pause_and_drain().unwrap());
        }
    });
    assert_eq!(cluster.fabric.zero_byte_signaled_writes() - before, 4 * 2 * 2);
    for p in &cluster.proxies {
        p.reset_and_resume().unwrap();
    }

    // Post-rollover ring2 op at seq = 1 delivers exact bytes.
    run_ring2_ops(1, 3);
    let recv_off = cluster.layout.recv_off as usize + (1 * ROCE_SLOTS + 1) * 4096;
    // Rank 1's low half goes to its CCW neighbor (rank 0) on step 1 (odd rank -> pick_cw=false).
    assert_eq!(cluster.regions[0][recv_off], ((3 + 1 + 7) & 0xff) as u8);
}

#[test]
fn pause_and_drain_rejects_ctrl_error_unprocessed_doorbell_and_failed_proxy() {
    // 1. Latched CTRL_ERROR fails pause_and_drain and poisons subsequent reset_and_resume.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.ctrl_word(0, CTRL_ERROR).store(7, Ordering::Release);
        let err = cluster.proxies[0].pause_and_drain().unwrap_err();
        assert!(err.contains("seq 7"), "{err}");
        assert!(cluster.proxies[0].failed());
        assert!(cluster.proxies[0].reset_and_resume().is_err());
    }

    // 2. Unprocessed doorbell (CTRL_SEQ != last_seq) fails pause_and_drain.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.proxies[0].stop();
        cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
        let err = cluster.proxies[0].pause_and_drain().unwrap_err();
        assert!(err.contains("unprocessed doorbell"), "{err}");
        assert!(cluster.proxies[0].failed());
    }

    // 3. Already-failed proxy fails pause_and_drain immediately.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.ctrl_word(0, CTRL_SLOT_NBYTES + 1).store(1, Ordering::Relaxed);
        cluster.ctrl_word(0, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "proxy did not fail on unaligned payload");
            std::thread::yield_now();
        }
        let err = cluster.proxies[0].pause_and_drain().unwrap_err();
        assert!(err.contains("already failed"), "{err}");
    }

    // 4. Calling reset_and_resume after stop() without pause_and_drain() fails closed.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.proxies[0].stop();
        let err = cluster.proxies[0].reset_and_resume().unwrap_err();
        assert!(err.contains("pause_and_drain"), "{err}");
        assert!(cluster.proxies[0].failed());
    }
}

#[test]
fn credit_transitions_on_four_rank_open_chain_pause_and_roll_over_without_deadlock() {
    // 4-rank open chain (3 hops between ranks 0 and 3) with 2 rails and held completions.
    // Credit-requiring pipelined ops must only send relayed credits on rail 0 so no unawaited
    // rail-1 credit packet remains in transit when PAUSE_ROCE drains the chain.
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(true), None, None, true);
    let nbytes = 4096u32;
    let chunk_packs = 32u32;
    let chunks = 2u32;

    for cycle in 0..2usize {
        let ops: &[(u32, u32)] = if cycle == 0 {
            &[
                (1, KIND_REDUCE_SCATTER),
                (2, KIND_REDUCE_SCATTER), // triggers CREDIT_RS over 3-hop chain
                (3, KIND_TWOSHOT),
                (4, KIND_GATHER_SHARDS), // triggers CREDIT_AG over 3-hop chain
            ]
        } else {
            &[
                (1, KIND_REDUCE_SCATTER),
                (2, KIND_REDUCE_SCATTER),
            ]
        };

        for &(seq, kind) in ops {
            let slot = (seq & 1) as usize;
            for r in 0..4 {
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(kind, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                    .store(chunk_packs, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                    .store(chunks, Ordering::Relaxed);
                for c in 0..chunks as usize {
                    if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
                        cluster
                            .ctrl_word(r, CTRL_READY_RS + c)
                            .store(seq, Ordering::Release);
                    }
                    if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
                        cluster
                            .ctrl_word(r, CTRL_READY_AG + c)
                            .store(seq, Ordering::Release);
                    }
                }
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for r in 0..4 {
                cluster.wait_u32(
                    cluster.ctrl_word(r, CTRL_PIPE_DONE),
                    seq,
                    &format!("chain credit cycle={cycle} rank={r} seq={seq} kind={kind}"),
                );
            }
            // Wait for every destination rank to observe all incoming chunk flags before
            // starting the next op or pausing the chain, matching GPU kernel synchronization
            // prior to pause_and_drain so no multi-hop relay packet is still unforwarded at
            // an intermediate hop when downstream ranks stop.
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    for phase in 0..2usize {
                        let active = (phase == 0
                            && (kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT))
                            || (phase == 1
                                && (kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT));
                        if !active {
                            continue;
                        }
                        for c in 0..chunks as usize {
                            let flag_off = cluster.layout.pipe_flag_off
                                + ((((phase * 4 + src) * ROCE_MAX_CHUNKS + c) * cluster.n_rail)
                                    as u64)
                                    * ROCE_FLAG_STRIDE;
                            for k in 0..cluster.n_rail {
                                cluster.wait_u32(
                                    cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                                    seq,
                                    &format!(
                                        "chain credit flag cycle={cycle} seq={seq} kind={kind} dst={dst} src={src} phase={phase} chunk={c} rail={k}"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }

        // Verify rail-1 credit slots were never written on any rank.
        for r in 0..4 {
            for peer in 0..4 {
                let rail1_credit_off = cluster.layout.ctrl_off
                    + 4 * ((CTRL_CREDIT + peer) as u64)
                    + ROCE_FLAG_STRIDE;
                assert_eq!(
                    cluster.flag_word(r, rail1_credit_off).load(Ordering::Acquire),
                    0,
                    "unexpected rail-1 credit write on rank {r} for peer {peer}"
                );
            }
        }

        std::thread::scope(|s| {
            for p in &cluster.proxies {
                s.spawn(move || p.pause_and_drain().unwrap());
            }
        });
        for p in &cluster.proxies {
            assert!(!p.failed());
            p.reset_and_resume().unwrap();
        }
    }
}

fn run_abi15_oneshot(cluster: &MockCluster, world: usize, seq: u64, nbytes: u32, tag: u8) {
    let slot = (seq & 1) as usize;
    for r in 0..world {
        let send_off = cluster.layout.send_off as usize + slot * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((tag as usize + r * 41 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for dst in 0..world {
        for src in 0..world {
            if src == dst {
                continue;
            }
            let flag_base = cluster.layout.flag_off
                + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u64(
                    cluster.flag_u64(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("abi15 oneshot seq={seq:#x} dst={dst} src={src} rail={k}"),
                );
            }
            let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
            for i in 0..(nbytes as usize) {
                assert_eq!(
                    cluster.regions[dst][recv_off + i],
                    ((tag as usize + src * 41 + i) & 0xff) as u8
                );
            }
        }
    }
}

fn run_abi15_pipe(
    cluster: &MockCluster,
    world: usize,
    seq: u64,
    kind: u32,
    nbytes: u32,
    chunk_packs: u32,
    chunks: u32,
) {
    let slot = (seq & 1) as usize;
    for r in 0..world {
        let ps_off = cluster.layout.pipe_send_off as usize;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(ps_off + i).cast_mut() =
                    (((seq as usize) * 13 + r * 31 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(kind, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNK_PACKS + slot * 4)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNKS + slot * 4)
            .store(chunks, Ordering::Relaxed);
        if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
            for c in 0..chunks as usize {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_RS + c * 8)
                    .store(seq, Ordering::Release);
            }
        }
        if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
            for c in 0..chunks as usize {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_AG + c * 8)
                    .store(seq, Ordering::Release);
            }
        }
        if kind == KIND_RING_RS || kind == KIND_RING_RSAG {
            for w in 0..((world - 1) * chunks as usize) {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_RS + w * 8)
                    .store(seq, Ordering::Release);
            }
        }
        if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
            for c in 0..chunks as usize {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_AG + c * 8)
                    .store(seq, Ordering::Release);
            }
        }
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for r in 0..world {
        cluster.wait_u64(
            cluster.ctrl15_u64(r, CTRL15_PIPE_DONE),
            seq,
            &format!("abi15 pipe_done seq={seq:#x} kind={kind} rank={r}"),
        );
    }
}

fn run_abi15_varlen(cluster: &MockCluster, world: usize, seq: u64, tag: u8) {
    let slot = (seq & 1) as usize;
    let chunk_packs = 16u32;
    for r in 0..world {
        let nbytes = if r == world - 1 { 0u32 } else { 512u32 };
        let chunks = if r == world - 1 { 1u32 } else { 2u32 };
        let row_off = cluster.layout.varlen_recv_off as usize + (slot * world + r) * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                    ((tag as usize + r * 53 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(KIND_VARLEN, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNK_PACKS + slot * 4)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNKS + slot * 4)
            .store(chunks, Ordering::Relaxed);
        for c in 0..chunks as usize {
            cluster
                .ctrl15_u64(r, CTRL15_READY_VL + c * 8)
                .store(seq, Ordering::Release);
        }
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for dst in 0..world {
        for src in 0..world {
            if src == dst {
                continue;
            }
            let chunks = if src == world - 1 { 1usize } else { 2usize };
            for c in 0..chunks {
                let flag_off = cluster.layout.varlen_flag_off
                    + ((((slot * world + src) * ROCE_VARLEN_MAX_CHUNKS + c) * cluster.n_rail)
                        as u64)
                        * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u64(
                        cluster.flag_u64(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("abi15 varlen seq={seq:#x} dst={dst} src={src} chunk={c} rail={k}"),
                    );
                }
            }
            if src != world - 1 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * world + src) * 4096;
                for i in 0..512 {
                    assert_eq!(
                        cluster.regions[dst][row_off + i],
                        ((tag as usize + src * 53 + i) & 0xff) as u8
                    );
                }
            }
        }
    }
}

fn run_abi15_ring2(cluster: &MockCluster, seq: u64, kind: u32, nbytes: u32, tag: u8) {
    let slot = (seq & 1) as usize;
    for r in 0..4 {
        let send_off = cluster.layout.send_off as usize + slot * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((tag as usize + r * 7 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(kind, Ordering::Relaxed);
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for dst in 0..4 {
        for nb in [(dst + 1) & 3, (dst + 3) & 3] {
            let flag_base = cluster.layout.flag_off
                + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u64(
                    cluster.flag_u64(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("abi15 ring2 seq={seq:#x} dst={dst} nb={nb} rail={k}"),
                );
            }
        }
    }
}

#[test]
fn abi15_all_collective_kinds_use_8byte_inline_flags_and_offsets() {
    // 1. Mesh with paired-cable all-gather relay: oneshot, RS -> RS (CREDIT_RS),
    //    twoshot, AG -> AG (CREDIT_AG + relay forwarding), and varlen.
    let relay_plans = vec![
        vec![-1, -1, -1, 2, -1, -1, 1, -1],
        vec![-1, -1, 3, -1, -1, -1, -1, 0],
        vec![-1, 0, -1, -1, 3, -1, -1, -1],
        vec![1, -1, -1, -1, -1, 2, -1, -1],
    ];
    let mesh = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        4,
        2,
        4096,
        8192,
        4096,
        None,
        None,
        Some(&relay_plans),
        false,
        0,
    );
    run_abi15_oneshot(&mesh, 4, 1, 256, 1);
    run_abi15_pipe(&mesh, 4, 2, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 3, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 4, KIND_TWOSHOT, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 5, KIND_GATHER_SHARDS, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 6, KIND_GATHER_SHARDS, 4096, 32, 2);
    run_abi15_varlen(&mesh, 4, 7, 2);
    let ag_relayed: u64 = mesh.proxies.iter().map(|p| p.stat(5)).sum();
    assert!(ag_relayed > 0, "expected ABI 15 all-gather relay forwards");
    assert_eq!(mesh.fabric.region_inline_4b_writes(), 0);
    assert!(mesh.fabric.region_inline_8b_writes() > 0);

    // 2. Closed 4-rank ring: RING2_STEP1/2, RING_RS, RING_AG, RING_RSAG, and relayed oneshot.
    let ring = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        4,
        2,
        4096,
        8192,
        4096,
        Some(false),
        None,
        None,
        false,
        0,
    );
    run_abi15_oneshot(&ring, 4, 1, 256, 3);
    run_abi15_ring2(&ring, 2, KIND_RING2_STEP1, 512, 4);
    run_abi15_ring2(&ring, 3, KIND_RING2_STEP2, 512, 5);
    run_abi15_pipe(&ring, 4, 4, KIND_RING_RS, 4096, 16, 2);
    run_abi15_pipe(&ring, 4, 5, KIND_RING_AG, 4096, 16, 2);
    run_abi15_pipe(&ring, 4, 6, KIND_RING_RSAG, 4096, 16, 2);
    let ring_relayed: u64 = ring.proxies.iter().map(|p| p.stat(3)).sum();
    assert!(ring_relayed > 0, "expected ABI 15 CPU ring mailbox forwards");
    assert_eq!(ring.fabric.region_inline_4b_writes(), 0);
    assert!(ring.fabric.region_inline_8b_writes() > 0);

    // 3. Open 4-rank chain: relayed credits only land on rail 0 (never rail 1 at +ROCE_FLAG_STRIDE).
    let chain = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        4,
        2,
        4096,
        8192,
        4096,
        Some(true),
        None,
        None,
        true,
        0,
    );
    run_abi15_pipe(&chain, 4, 1, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&chain, 4, 2, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&chain, 4, 3, KIND_TWOSHOT, 4096, 32, 2);
    run_abi15_pipe(&chain, 4, 4, KIND_GATHER_SHARDS, 4096, 32, 2);
    for r in 0..4 {
        for peer in 0..4 {
            let rail1_credit_off =
                chain.layout.ctrl_off + (CTRL15_CREDIT + peer * 8) as u64 + ROCE_FLAG_STRIDE;
            assert_eq!(
                chain.flag_u64(r, rail1_credit_off).load(Ordering::Acquire),
                0,
                "unexpected ABI 15 rail-1 credit write on rank {r} for peer {peer}"
            );
        }
    }
    assert_eq!(chain.fabric.region_inline_4b_writes(), 0);
    assert!(chain.fabric.region_inline_8b_writes() > 0);
}

#[test]
fn abi15_crosses_i32_max_and_u32_max_across_mesh_ring_and_chain() {
    for ring_mode in [None, Some(false), Some(true)] {
        // Crossing i32::MAX (0x7FFF_FFFE -> 0x8000_0002).
        {
            let seed = (i32::MAX as u64) - 1;
            let cluster = MockCluster::new_with_abi(
                RoceSeqAbi::V15U64,
                4,
                2,
                4096,
                8192,
                4096,
                ring_mode,
                None,
                None,
                false,
                seed,
            );
            run_abi15_oneshot(&cluster, 4, seed + 1, 256, 11);
            run_abi15_pipe(&cluster, 4, seed + 2, KIND_REDUCE_SCATTER, 4096, 32, 2);
            run_abi15_pipe(&cluster, 4, seed + 3, KIND_REDUCE_SCATTER, 4096, 32, 2);
            run_abi15_varlen(&cluster, 4, seed + 4, 12);
            for (r, p) in cluster.proxies.iter().enumerate() {
                let deadline = Instant::now() + Duration::from_secs(5);
                while p.stat(2) != seed + 4 && !p.failed() {
                    assert!(
                        Instant::now() < deadline,
                        "mode={ring_mode:?} rank={r} last_seq={} expected {}",
                        p.stat(2),
                        seed + 4
                    );
                    std::thread::yield_now();
                }
                assert!(!p.failed(), "mode={ring_mode:?} rank={r}: {}", p.error());
                assert_eq!(p.stat(2), seed + 4);
            }
            assert_eq!(cluster.fabric.region_inline_4b_writes(), 0);
            assert!(cluster.fabric.region_inline_8b_writes() > 0);
        }

        // Crossing u32::MAX (0xFFFF_FFFE -> 0x1_0000_0002, plus ring2/ring_bidir on closed ring).
        {
            let seed = (u32::MAX as u64) - 1;
            let cluster = MockCluster::new_with_abi(
                RoceSeqAbi::V15U64,
                4,
                2,
                4096,
                8192,
                4096,
                ring_mode,
                None,
                None,
                false,
                seed,
            );
            run_abi15_oneshot(&cluster, 4, seed + 1, 256, 21);
            run_abi15_pipe(&cluster, 4, seed + 2, KIND_TWOSHOT, 4096, 32, 2);
            run_abi15_pipe(&cluster, 4, seed + 3, KIND_GATHER_SHARDS, 4096, 32, 2);
            run_abi15_varlen(&cluster, 4, seed + 4, 22);
            let mut last = seed + 4;
            if ring_mode == Some(false) {
                run_abi15_ring2(&cluster, last + 1, KIND_RING2_STEP1, 512, 23);
                run_abi15_ring2(&cluster, last + 2, KIND_RING2_STEP2, 512, 24);
                run_abi15_pipe(&cluster, 4, last + 3, KIND_RING_RSAG, 4096, 16, 2);
                last += 3;
            }
            for (r, p) in cluster.proxies.iter().enumerate() {
                let deadline = Instant::now() + Duration::from_secs(5);
                while p.stat(2) != last && !p.failed() {
                    assert!(
                        Instant::now() < deadline,
                        "mode={ring_mode:?} rank={r} last_seq={} expected {last}",
                        p.stat(2)
                    );
                    std::thread::yield_now();
                }
                assert!(!p.failed(), "mode={ring_mode:?} rank={r}: {}", p.error());
                assert_eq!(p.stat(2), last);
                // Confirm high 32 bits of the 64-bit sequence actually crossed u32::MAX.
                assert_eq!(last >> 32, 1);
            }
            assert_eq!(cluster.fabric.region_inline_4b_writes(), 0);
            assert!(cluster.fabric.region_inline_8b_writes() > 0);
        }
    }
}

#[test]
fn sequence_exhaustion_ceiling_enforces_i32_max_for_v14_and_i64_max_for_v15() {
    // ABI 14 accepts i32::MAX and rejects i32::MAX + 1.
    {
        let seed = (i32::MAX as u64) - 1;
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V14U32,
            2,
            1,
            4096,
            0,
            0,
            None,
            None,
            None,
            false,
            seed,
        );
        let max_v14 = i32::MAX as u32;
        let slot = (max_v14 & 1) as usize;
        for r in 0..2 {
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(64, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(KIND_ONESHOT, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(max_v14, Ordering::Release);
        }
        let flag_off = cluster.layout.flag_off + (slot as u64) * ROCE_FLAG_STRIDE;
        cluster.wait_u32(cluster.flag_word(1, flag_off), max_v14, "v14 max_seq");
        assert!(!cluster.proxies[0].failed());

        // Pushing past i32::MAX fails immediately before posting.
        cluster
            .ctrl_word(0, CTRL_SEQ)
            .store(max_v14.wrapping_add(1), Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "V14 proxy did not fail at i32::MAX + 1");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[0]
                .error()
                .contains("RoCE sequence space exhausted"),
            "{}",
            cluster.proxies[0].error()
        );
    }

    // ABI 15 accepts i64::MAX and rejects i64::MAX + 1.
    {
        let seed = (i64::MAX as u64) - 1;
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            2,
            1,
            4096,
            0,
            0,
            None,
            None,
            None,
            false,
            seed,
        );
        let max_v15 = i64::MAX as u64;
        run_abi15_oneshot(&cluster, 2, max_v15, 64, 9);
        let deadline = Instant::now() + Duration::from_secs(5);
        while cluster.proxies[0].stat(2) != max_v15 && !cluster.proxies[0].failed() {
            assert!(
                Instant::now() < deadline,
                "V15 rank 0 last_seq={} expected {max_v15}",
                cluster.proxies[0].stat(2)
            );
            std::thread::yield_now();
        }
        assert!(!cluster.proxies[0].failed());
        assert_eq!(cluster.proxies[0].stat(2), max_v15);

        cluster
            .ctrl15_u64(0, CTRL15_SEQ)
            .store(max_v15 + 1, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "V15 proxy did not fail at i64::MAX + 1");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[0]
                .error()
                .contains("RoCE sequence space exhausted"),
            "{}",
            cluster.proxies[0].error()
        );
    }
}

#[test]
fn abi15_rejects_insufficient_max_inline_data_below_8_bytes() {
    let fabric = MockVerbs::new(false);
    fabric.set_granted_max_inline(4);
    let hca_names = ["mlx5_0"];
    let gids = [3i32];

    let layout15 = roce_layout_for_abi(RoceSeqAbi::V15U64, 2, 4096, 0, 0).unwrap();
    let mut region15 = AlignedRegion::new_zeroed(layout15.total_bytes as usize);
    let err = unsafe {
        RoceProxy::create_with_backend_and_abi(
            fabric.clone(),
            RoceSeqAbi::V15U64,
            2,
            0,
            &hca_names,
            &gids,
            0,
            1,
            region15.as_mut_ptr(),
            layout15.total_bytes,
            4096,
            0,
            0,
        )
    }
    .err()
    .expect("ABI 15 must reject HCA with max_inline_data < 8");
    assert!(err.contains("need at least 8 bytes"), "{err}");
    assert_eq!(fabric.active_mr_count(), 0);

    let layout14 = roce_layout_for_abi(RoceSeqAbi::V14U32, 2, 4096, 0, 0).unwrap();
    let mut region14 = AlignedRegion::new_zeroed(layout14.total_bytes as usize);
    let proxy14 = unsafe {
        RoceProxy::create_with_backend_and_abi(
            fabric.clone(),
            RoceSeqAbi::V14U32,
            2,
            0,
            &hca_names,
            &gids,
            0,
            1,
            region14.as_mut_ptr(),
            layout14.total_bytes,
            4096,
            0,
            0,
        )
    }
    .expect("ABI 14 only requires 4 bytes inline for flags");
    let ring_err = proxy14
        .enable_ring()
        .expect_err("ring mode requires 8-byte inline bell/ACK writes");
    assert!(ring_err.contains("at least 8 bytes"), "{ring_err}");
    drop(proxy14);
    assert_eq!(fabric.active_mr_count(), 0);
}

#[test]
fn abi15_ring_service_slot_enforces_8byte_flag_offset_and_i64_max_value() {
    let inject_mailbox = |cluster: &MockCluster, flag_offset: u64, flag_value: u64| {
        cluster.proxies[1].stop();
        let blob1 = RoceBlob::from_bytes(&cluster.proxies[1].local_blob().unwrap()).unwrap();
        assert_ne!(blob1.ring_addr, 0);
        cluster.proxies[1].start().unwrap();
        let inbox_ptr = (blob1.ring_addr as *mut u8)
            .wrapping_add(ring_inbox_offset(ring_slot(0, 0, 0)))
            as *mut RingMailbox;
        unsafe {
            let desc = RingDescriptor {
                serial: 0,
                target: 2,
                offset: 0,
                flag_offset,
                flag_value,
                nbytes: 0,
                previous: 0,
                padding: [0; 72],
            };
            std::ptr::write_volatile(std::ptr::addr_of_mut!((*inbox_ptr).descriptor), desc);
            let serial_ptr =
                std::ptr::addr_of!((*inbox_ptr).descriptor.serial) as *const AtomicU64;
            (*serial_ptr).store(1, Ordering::Release);
        }
    };

    // 1. Rejects flag_offset == region_bytes - 4 without posting any RDMA write.
    {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            0,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let region_bytes = cluster.layout.total_bytes;
        inject_mailbox(&cluster, region_bytes - 4, 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[1].failed() {
            assert!(Instant::now() < deadline, "rank 1 did not reject out-of-bounds 8B flag_offset");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[1].error().contains("invalid ring mailbox"),
            "{}",
            cluster.proxies[1].error()
        );
        assert_eq!(cluster.fabric.total_posted_ops(), 0);
    }

    // 2. Rejects flag_value == i64::MAX + 1 without posting any RDMA write.
    {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            0,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let region_bytes = cluster.layout.total_bytes;
        inject_mailbox(&cluster, region_bytes - 8, (i64::MAX as u64) + 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[1].failed() {
            assert!(Instant::now() < deadline, "rank 1 did not reject flag_value > i64::MAX");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[1].error().contains("invalid ring mailbox"),
            "{}",
            cluster.proxies[1].error()
        );
        assert_eq!(cluster.fabric.total_posted_ops(), 0);
    }

    // 3. Accepts exact boundary flag_offset == region_bytes - 8 and flag_value == i64::MAX.
    {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            0,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let region_bytes = cluster.layout.total_bytes;
        let max_v15 = i64::MAX as u64;
        inject_mailbox(&cluster, region_bytes - 8, max_v15);
        cluster.wait_u64(
            cluster.flag_u64(2, region_bytes - 8),
            max_v15,
            "abi15 ring boundary flag",
        );
        assert!(!cluster.proxies[1].failed());
        assert_eq!(cluster.fabric.region_inline_4b_writes(), 0);
        assert_eq!(cluster.fabric.region_inline_8b_writes(), 1);
    }
}

#[test]
fn idle_park_gating_parks_only_mesh_transports_on_wfxt_cores() {
    // (mesh, hairpin_pacing, FEAT_WFxT, counter Hz) -> ticks per 1 ms park, 0 = poll.
    assert_eq!(park_slice_for(true, false, true, 1_000_000_000), 1_000_000);
    assert_eq!(park_slice_for(true, false, true, 1000), 1);
    assert_eq!(park_slice_for(true, false, true, 999), 0);
    assert_eq!(park_slice_for(true, false, false, 1_000_000_000), 0);
    assert_eq!(park_slice_for(false, false, true, 1_000_000_000), 0);
    assert_eq!(park_slice_for(true, true, true, 1_000_000_000), 0);
}

/// What this host's proxy does early in an idle stretch: park on FEAT_WFxT Linux aarch64 cores
/// with a counter of at least 1 kHz, otherwise poll. Derived from the Linux arm64 ABI directly.
fn host_parks() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        let wfxt = unsafe { libc::getauxval(libc::AT_HWCAP2) } & (1 << 31) != 0;
        wfxt && crate::execution::host_wait::frequency() >= 1000
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    {
        false
    }
}

/// Idle parks before the nap in the idle-loop tests: short enough that, even if every park ran to
/// its 1 ms deadline, the transition comes within about 64 ms.
const TEST_PARK_LIMIT: u64 = 64;

/// A two-rank cluster at `seq_abi` whose rank-0 proxy holds on idle iteration `hold_at`.
fn held_cluster(
    seq_abi: RoceSeqAbi,
    hold_at: u64,
    ring_mode: Option<bool>,
    hairpin: bool,
) -> (MockCluster, Arc<IdleProbe>) {
    let probe = Arc::new(IdleProbe::new(TEST_PARK_LIMIT, hold_at));
    let masks = [vec![0u8, 1], vec![1u8, 0]];
    let cluster = MockCluster::new_with_probe(
        seq_abi,
        2,
        ring_mode,
        if hairpin { Some(&masks[..]) } else { None },
        Arc::clone(&probe),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while !probe.held.load(Ordering::Acquire) {
        assert!(
            !cluster.proxies[0].failed(),
            "{}",
            cluster.proxies[0].error()
        );
        assert!(
            Instant::now() < deadline,
            "proxy never reached idle iteration {hold_at}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    (cluster, probe)
}

/// Ring rank 0's doorbell for sequence 1 with an op kind (10) the proxy rejects, at the cluster's
/// ABI, so dispatch shows as a failure naming that kind.
fn ring_rejected_doorbell(cluster: &MockCluster) {
    match cluster.seq_abi {
        RoceSeqAbi::V14U32 => {
            cluster
                .ctrl_word(0, CTRL_SLOT_NBYTES + 1)
                .store(64, Ordering::Relaxed);
            cluster
                .ctrl_word(0, CTRL_SLOT_KIND + 1)
                .store(10, Ordering::Relaxed);
            cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
        }
        RoceSeqAbi::V15U64 => {
            cluster
                .ctrl15_u32(0, CTRL15_SLOT_NBYTES + 4)
                .store(64, Ordering::Relaxed);
            cluster
                .ctrl15_u32(0, CTRL15_SLOT_KIND + 4)
                .store(10, Ordering::Relaxed);
            cluster
                .ctrl15_u64(0, CTRL15_SEQ)
                .store(1, Ordering::Release);
        }
    }
}

#[test]
fn idle_proxy_parks_then_naps_and_dispatches_and_stops_in_each_wait() {
    let parks = host_parks();
    // (hold at, ring mode, hairpin pacing) -> expected (parking, napping) on that iteration.
    let cases: [(u64, Option<bool>, bool, (bool, bool)); 5] = [
        (16, None, false, (parks, false)),
        (TEST_PARK_LIMIT, None, false, (parks, false)),
        (TEST_PARK_LIMIT + 1, None, false, (false, parks)),
        (16, None, true, (false, false)),
        (16, Some(false), false, (false, false)),
    ];
    for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
        for (hold_at, ring_mode, hairpin, expected) in cases {
            for dispatch in [true, false] {
                let label =
                    format!("{seq_abi:?} hold_at={hold_at} ring={ring_mode:?} hairpin={hairpin}");
                let (cluster, probe) = held_cluster(seq_abi, hold_at, ring_mode, hairpin);
                let held = (
                    probe.held_parking.load(Ordering::Relaxed),
                    probe.held_napping.load(Ordering::Relaxed),
                );
                assert_eq!(held, expected, "{label}");
                if dispatch {
                    // The doorbell rings while rank 0 is held, then it resumes into the selected
                    // wait.
                    ring_rejected_doorbell(&cluster);
                    probe.release.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !cluster.proxies[0].failed() {
                        assert!(
                            Instant::now() < deadline,
                            "{label}: doorbell not dispatched"
                        );
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    assert!(
                        cluster.proxies[0]
                            .error()
                            .contains("unknown op kind 10 at seq 1"),
                        "{label}: {}",
                        cluster.proxies[0].error()
                    );
                } else {
                    // Stop while held: the proxy enters the selected wait once more and must end. A
                    // watchdog aborts the test process if `stop` (which joins the thread) hangs.
                    let stopped = Arc::new(AtomicBool::new(false));
                    let watchdog = {
                        let (stopped, label) = (Arc::clone(&stopped), label.clone());
                        std::thread::spawn(move || {
                            let deadline = Instant::now() + Duration::from_secs(10);
                            while !stopped.load(Ordering::Acquire) {
                                if Instant::now() > deadline {
                                    eprintln!(
                                        "{label}: RoceProxy::stop did not return within 10 s"
                                    );
                                    std::process::abort();
                                }
                                std::thread::sleep(Duration::from_millis(10));
                            }
                        })
                    };
                    cluster.proxies[0].stop();
                    stopped.store(true, Ordering::Release);
                    watchdog.join().unwrap();
                    assert!(
                        !cluster.proxies[0].failed(),
                        "{label}: {}",
                        cluster.proxies[0].error()
                    );
                }
            }
        }
    }
}

/// Smoke test: a doorbell rung shortly after the proxy resumes its idle loop is dispatched. On
/// cores with FEAT_WFxT the proxy is usually parked by then (the GPU-store wake itself is checked
/// in `host_wait`), but the test only asserts eventual dispatch.
#[test]
fn doorbell_rung_after_the_idle_loop_resumes_is_dispatched() {
    for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
        let (cluster, probe) = held_cluster(seq_abi, 16, None, false);
        assert_eq!(probe.held_parking.load(Ordering::Relaxed), host_parks());
        probe.release.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(1));
        ring_rejected_doorbell(&cluster);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(
                Instant::now() < deadline,
                "{seq_abi:?}: doorbell was not dispatched"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            cluster.proxies[0]
                .error()
                .contains("unknown op kind 10 at seq 1"),
            "{seq_abi:?}: {}",
            cluster.proxies[0].error()
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod wfet_wait {
    //! `host_wait::wait_change_wfet` on cores with FEAT_WFxT, against a bare `WFET` reference that
    //! no store can wake. Linux's event stream ends parks too; every bound scales with the measured
    //! background wake interval and is skipped, with a message, when that interval is too short to
    //! tell the behaviours apart. Bounds are on medians so that a few descheduled samples cannot
    //! fail them.
    use crate::execution::host_wait::{
        frequency, ticks, wait_change_wfet, wait_change_wfet_u64, wfxt_available,
    };
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    #[repr(C, align(4096))]
    struct Page<T>(T);

    // Each word on its own page, so on its own exclusive reservation granule.
    static PARK_WORD: Page<AtomicU32> = Page(AtomicU32::new(5));
    static TRIAL_WORD: Page<AtomicU32> = Page(AtomicU32::new(u32::MAX));
    static CONTROL_WORD: Page<AtomicU32> = Page(AtomicU32::new(u32::MAX));
    static STORED_AT: Page<AtomicU64> = Page(AtomicU64::new(0));
    static PARK_WORD_64: Page<AtomicU64> = Page(AtomicU64::new(5 << 32 | 5));

    /// Bare WFET with no monitor armed: only events and the deadline end it.
    fn reference_wait(deadline: u64) {
        unsafe {
            std::arch::asm!(
                "clrex",
                "sevl",
                "wfe",
                ".inst 0xd5031009", // wfet x9
                in("x9") deadline,
                options(nostack),
            );
        }
    }

    fn median(mut v: Vec<u64>) -> u64 {
        v.sort_unstable();
        v[(v.len() - 1) / 2]
    }

    /// Median length in counter ticks of `n` parks with a deadline `slice` ticks away.
    fn median_park(reference: bool, slice: u64, n: usize) -> u64 {
        median(
            (0..n)
                .map(|_| {
                    let start = ticks();
                    if reference {
                        reference_wait(start + slice);
                    } else {
                        unsafe { wait_change_wfet(PARK_WORD.0.as_ptr(), 5, start + slice) };
                    }
                    ticks() - start
                })
                .collect(),
        )
    }

    /// Restrict the calling thread to `cpus`; false if the kernel refuses.
    fn pin_to(cpus: &[usize]) -> bool {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }

    /// Restores the test thread's CPU affinity when dropped, including on a panic.
    struct AffinityGuard(Vec<usize>);

    impl Drop for AffinityGuard {
        fn drop(&mut self) {
            pin_to(&self.0);
        }
    }

    /// Spin until `word` holds `want` or `deadline` passes; false on timeout.
    fn await_value(word: &AtomicU32, want: u32, deadline: std::time::Instant) -> bool {
        while word.load(Ordering::Acquire) != want {
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::hint::spin_loop();
        }
        true
    }

    fn allowed_cpus() -> Vec<usize> {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set),
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| libc::CPU_ISSET(c, &set))
                .collect()
        }
    }

    #[test]
    fn wait_change_wfet_returns_parks_honours_deadline_and_wakes_on_store() {
        if !wfxt_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs FEAT_WFxT and a counter of at least 1 MHz");
            return;
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let cpus = allowed_cpus();
        let _restore = AffinityGuard(cpus.clone());
        assert!(pin_to(&cpus[..1]), "could not pin the test thread");

        // A value that already differs returns at once: the best of three batches of 5000 calls
        // takes far less than 50 ms; parking on each call would take at least about 0.3 s.
        let best = (0..3)
            .map(|_| {
                let start = ticks();
                for _ in 0..5000 {
                    unsafe { wait_change_wfet(PARK_WORD.0.as_ptr(), 4, start + f) };
                }
                ticks() - start
            })
            .min()
            .unwrap();
        assert!(
            best < f / 20,
            "changed value parked: {:.0} us for 5000 calls",
            us(best)
        );

        let wake = median_park(true, f / 1000, 100);
        let park = median_park(false, f / 1000, 100);
        let short = wake / 8;
        let short_park = median_park(false, short, 400);
        eprintln!(
            "park, 1 ms deadline: median {:.1} us, reference {:.1} us; {:.1} us deadline: {:.1} us",
            us(park),
            us(wake),
            us(short),
            us(short_park)
        );
        let conclusive = wake >= f / 50_000; // background wakes at least 20 us apart
        if conclusive {
            // An unchanged value parks as long as the reference; a deadline at an eighth of the
            // wake interval ends most parks (ignored deadline: about eight deadlines).
            assert!(
                2 * park >= wake,
                "did not park: {:.1} us vs {:.1} us",
                us(park),
                us(wake)
            );
            assert!(
                short_park >= short / 4 && short_park <= 2 * short,
                "deadline not honoured"
            );
        } else {
            eprintln!(
                "park timing checks inconclusive: background wakes every {:.1} us",
                us(wake)
            );
        }

        // A store from another CPU ends a park through the exclusive monitor, far sooner than
        // the matched control parked in `reference_wait`. Reader and writer on two distinct CPUs.
        if cpus.len() < 2 {
            eprintln!("store trials skipped: fewer than two CPUs");
        } else {
            // Both sides of the handshake have deadlines, so neither thread can wait forever: the
            // writer gives up when a trial does not start, and the reader stops when the writer
            // reports a failed setup or a store does not arrive.
            const TRIALS: u32 = 50;
            let writer_cpu = cpus[1];
            let (ready_tx, ready_rx) = std::sync::mpsc::channel();
            let writer = std::thread::spawn(move || {
                let pinned = pin_to(&[writer_cpu]);
                ready_tx.send(pinned).unwrap();
                if !pinned {
                    return;
                }
                for i in 0..2 * TRIALS {
                    let word = if i % 2 == 1 {
                        &CONTROL_WORD.0
                    } else {
                        &TRIAL_WORD.0
                    };
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    if !await_value(word, 2 * i, deadline) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(
                        200 + (i as u64 * 97) % 500,
                    ));
                    STORED_AT.0.store(ticks(), Ordering::Relaxed);
                    word.store(2 * i + 1, Ordering::Release);
                }
            });
            assert!(ready_rx.recv().unwrap(), "could not pin the writer thread");
            let (mut woken, mut control) = (Vec::new(), Vec::new());
            for i in 0..2 * TRIALS {
                let word = if i % 2 == 1 {
                    &CONTROL_WORD.0
                } else {
                    &TRIAL_WORD.0
                };
                word.store(2 * i, Ordering::Release);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while word.load(Ordering::Acquire) == 2 * i {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "store trial {i} timed out"
                    );
                    if i % 2 == 1 {
                        reference_wait(ticks() + f / 1000);
                    } else {
                        unsafe { wait_change_wfet(word.as_ptr(), 2 * i, ticks() + f / 1000) };
                    }
                }
                let (now, at) = (ticks(), STORED_AT.0.load(Ordering::Acquire));
                if now >= at {
                    if i % 2 == 1 {
                        control.push(now - at)
                    } else {
                        woken.push(now - at)
                    }
                }
            }
            writer.join().unwrap();
            assert!(woken.len() >= 45 && control.len() >= 45);
            let (w, c) = (median(woken), median(control));
            eprintln!(
                "store seen after: median {:.1} us; control {:.1} us",
                us(w),
                us(c)
            );
            if conclusive && c >= f / 50_000 {
                assert!(
                    4 * w <= c,
                    "store did not wake the park: {:.1} vs {:.1} us",
                    us(w),
                    us(c)
                );
            } else {
                eprintln!(
                    "store-wake check inconclusive: background wakes alone take {:.1} us",
                    us(c)
                );
            }
        }
    }

    /// The 64-bit wait compares the whole word: a value differing in either half returns at once,
    /// and an unchanged one parks as long as the bare `WFET` reference.
    #[test]
    fn wait_change_wfet_u64_compares_the_whole_word_and_parks_on_an_unchanged_one() {
        if !wfxt_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs FEAT_WFxT and a counter of at least 1 MHz");
            return;
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let cpus = allowed_cpus();
        let _restore = AffinityGuard(cpus.clone());
        assert!(pin_to(&cpus[..1]), "could not pin the test thread");
        let word = PARK_WORD_64.0.as_ptr();
        let held = PARK_WORD_64.0.load(Ordering::Relaxed);
        // Values differing only in the high half, only in the low half, or in both return at
        // once: 5000 calls each take far less than 50 ms; parking would take at least 0.3 s.
        for old in [held ^ (1 << 40), held ^ 1, !held] {
            let best = (0..3)
                .map(|_| {
                    let start = ticks();
                    for _ in 0..5000 {
                        unsafe { wait_change_wfet_u64(word, old, start + f) };
                    }
                    ticks() - start
                })
                .min()
                .unwrap();
            assert!(
                best < f / 20,
                "{old:#x} parked: {:.0} us for 5000 calls",
                us(best)
            );
        }
        // An unchanged word parks: interleaved with the reference, so that both see the same
        // background wakes, the median of 200 parks with a 1 ms deadline is as long.
        let (mut wide, mut reference) = (Vec::new(), Vec::new());
        for i in 0..400 {
            let start = ticks();
            if i % 2 == 0 {
                unsafe { wait_change_wfet_u64(word, held, start + f / 1000) };
                wide.push(ticks() - start);
            } else {
                reference_wait(start + f / 1000);
                reference.push(ticks() - start);
            }
        }
        let (wide, reference) = (median(wide), median(reference));
        eprintln!(
            "unchanged u64 word, 1 ms deadline: median {:.1} us, reference {:.1} us",
            us(wide),
            us(reference)
        );
        if reference >= f / 50_000 {
            assert!(
                2 * wide >= reference,
                "u64 wait did not park: {:.1} us vs {:.1} us",
                us(wide),
                us(reference)
            );
        } else {
            eprintln!(
                "park timing check inconclusive: background wakes every {:.1} us",
                us(reference)
            );
        }
    }
}
