/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    thread,
    time::{Duration, Instant},
};

use super::*;
use crate::{
    execution::{OwnedUpload, rank_stream},
    runtime_core::{NativeResources, test_support},
};

fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `CLOCK_THREAD_CPUTIME_ID` is always supported on Linux and `ts` is valid.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0, "clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed");
    (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
}

fn uploads(
    limits: [i32; 4],
    confidence: f32,
    reset: bool,
    terminal: bool,
    slots: [i32; 4],
) -> Vec<OwnedUpload> {
    let mut values = vec![
        (
            "speculative_prefix_limits",
            limits.into_iter().flat_map(i32::to_le_bytes).collect(),
        ),
        (
            "test_confidence",
            [confidence; 12]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
        ("live_rows", 2i32.to_le_bytes().to_vec()),
        ("reset_state", i32::from(reset).to_le_bytes().to_vec()),
        (
            "terminal_after_round",
            i32::from(terminal).to_le_bytes().to_vec(),
        ),
        (
            "row_slot_ids",
            slots.into_iter().flat_map(i32::to_le_bytes).collect(),
        ),
        (
            "row_generations",
            slots
                .into_iter()
                .flat_map(|slot| (11 + i64::from(slot)).to_le_bytes())
                .collect(),
        ),
    ];
    values
        .drain(..)
        .map(|(buffer, bytes)| OwnedUpload {
            buffer: buffer.into(),
            offset: 0,
            bytes,
        })
        .collect()
}

fn borrowed(owned: &[OwnedUpload]) -> Vec<Upload<'_>> {
    owned
        .iter()
        .map(|upload| Upload {
            buffer: &upload.buffer,
            offset: upload.offset,
            bytes: &upload.bytes,
        })
        .collect()
}

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ns.len() - 1) as f64) * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1_000.0
}

#[test]
#[ignore = "requires four assigned CUDA devices and FLARE_THREADED_TEST_CORE"]
fn four_cuda_ranks_over_tcp_measure_active_pipelined_and_idle_handoff() {
    let root = std::path::PathBuf::from(
        std::env::var_os("FLARE_THREADED_TEST_CORE").expect("FLARE_THREADED_TEST_CORE directory"),
    );
    let owners: Vec<_> = (0..4)
        .map(|rank| unsafe {
            NativeResources::load(
                test_support::authorize(root.join(format!("rank-{rank}/core"))),
                rank,
            )
            .unwrap()
        })
        .collect();
    let mut manifests: Vec<_> = owners
        .iter()
        .map(|owner| owner.execution_manifest().unwrap())
        .collect();
    let root_manifest = manifests.remove(0);

    let mut coord_streams = Vec::with_capacity(3);
    let mut peer_handles = Vec::with_capacity(3);
    let spawn_result = catch_unwind(AssertUnwindSafe(|| -> std::io::Result<()> {
        for (idx, manifest) in manifests.into_iter().enumerate() {
            let rank = idx + 1;
            let (coord_side, peer_side) = rank_stream::test_tcp_pair()?;
            let handle = thread::Builder::new().spawn(move || {
                let cpu_start = thread_cpu_ns();
                let shutdown = unsafe { serve_rank(manifest, peer_side, rank, 4) };
                let cpu_elapsed_ns = thread_cpu_ns().saturating_sub(cpu_start);
                (shutdown, cpu_elapsed_ns)
            })?;
            coord_streams.push(coord_side);
            peer_handles.push(handle);
        }
        Ok(())
    }));
    match spawn_result {
        Ok(Ok(())) => {}
        err => {
            drop(coord_streams);
            let mut all_peers_drained = true;
            for handle in peer_handles {
                match handle.join() {
                    Ok((shutdown, _)) => all_peers_drained &= shutdown.drained,
                    Err(_) => all_peers_drained = false,
                }
            }
            if !all_peers_drained {
                std::mem::forget(owners);
            }
            match err {
                Ok(Err(io_err)) => panic!("failed to spawn peer rank: {io_err}"),
                Err(payload) => resume_unwind(payload),
                Ok(Ok(())) => unreachable!(),
            }
        }
    }

    let mut executor = match unsafe { TensorParallelExecutor::new(root_manifest, coord_streams) } {
        Ok(executor) => executor,
        Err(error) => {
            let mut all_peers_drained = true;
            for handle in peer_handles {
                match handle.join() {
                    Ok((shutdown, _)) => all_peers_drained &= shutdown.drained,
                    Err(_) => all_peers_drained = false,
                }
            }
            if !all_peers_drained {
                std::mem::forget(owners);
            }
            panic!("TensorParallelExecutor::new failed: {error}");
        }
    };

    let body_result = catch_unwind(AssertUnwindSafe(|| {
        let owned_pair = [
            uploads([2, 1, 0, 0], 0.75, true, false, [3, 0, 2, 1]),
            uploads([1, 3, 0, 0], 0.25, false, false, [3, 0, 2, 1]),
        ];

        // Warmup 20 rounds.
        for i in 0..20usize {
            let fence = executor
                .submit(0, &borrowed(&owned_pair[i & 1]), false)
                .unwrap()
                .unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
        }

        // 1. Active single-frame rounds (200 rounds) + 2-frame pipelined rounds (100 pairs).
        let active_cpu_start = thread_cpu_ns();
        let active_wall_start = Instant::now();
        let mut single_round_ns = Vec::with_capacity(200);
        for i in 0..200usize {
            let t0 = Instant::now();
            let fence = executor
                .submit(0, &borrowed(&owned_pair[i & 1]), false)
                .unwrap()
                .unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    single_round_ns.push(t0.elapsed().as_nanos() as u64);
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
        }

        let mut pipelined_round_ns = Vec::with_capacity(200);
        let mut overlapped_pairs = 0usize;
        for pair in 0..100usize {
            let t1 = Instant::now();
            let f1 = executor
                .submit(0, &borrowed(&owned_pair[pair & 1]), false)
                .unwrap()
                .unwrap();
            let mut completed_first = false;
            while !executor.can_submit(false) {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, f1);
                    pipelined_round_ns.push(t1.elapsed().as_nanos() as u64);
                    completed_first = true;
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
            let t2 = Instant::now();
            let f2 = executor
                .submit(0, &borrowed(&owned_pair[(pair + 1) & 1]), false)
                .unwrap()
                .unwrap();
            if !completed_first {
                overlapped_pairs += 1;
                assert_eq!(executor.outstanding(), 2);
                assert!(
                    executor
                        .submit(0, &borrowed(&owned_pair[(pair + 1) & 1]), false)
                        .unwrap()
                        .is_none()
                );
            }
            let remaining: &[(Fence, Instant)] = if completed_first {
                &[(f2, t2)]
            } else {
                &[(f1, t1), (f2, t2)]
            };
            for &(expected, started_at) in remaining {
                loop {
                    if let Some(done) = executor.poll().unwrap() {
                        assert_eq!(done.fence, expected);
                        pipelined_round_ns.push(started_at.elapsed().as_nanos() as u64);
                        break;
                    }
                    if !executor.park() {
                        std::hint::spin_loop();
                        thread::yield_now();
                    }
                }
            }
        }
        let active_wall_ms = active_wall_start.elapsed().as_secs_f64() * 1_000.0;
        let active_coord_cpu_ms =
            thread_cpu_ns().saturating_sub(active_cpu_start) as f64 / 1_000_000.0;

        // 2. Idle window (500 ms with 0 outstanding frames), then resume 20 rounds.
        thread::sleep(Duration::from_millis(500));

        let mut resume_ns = Vec::with_capacity(20);
        for i in 0..20usize {
            let t0 = Instant::now();
            let fence = executor
                .submit(0, &borrowed(&owned_pair[i & 1]), false)
                .unwrap()
                .unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    resume_ns.push(t0.elapsed().as_nanos() as u64);
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
        }
        (
            overlapped_pairs,
            single_round_ns,
            pipelined_round_ns,
            resume_ns,
            active_wall_ms,
            active_coord_cpu_ms,
        )
    }));

    // Always close coordinator and join every peer BEFORE dropping CUDA owners;
    // retain owners if any rank failed to drain so GPU contexts are never freed while active.
    let coord_shutdown = executor.close();
    let mut peer_results = Vec::with_capacity(peer_handles.len());
    let mut all_peers_drained = true;
    for handle in peer_handles {
        match handle.join() {
            Ok((shutdown, cpu_ns)) => {
                all_peers_drained &= shutdown.drained;
                peer_results.push(Ok((shutdown, cpu_ns)));
            }
            Err(panic_err) => {
                all_peers_drained = false;
                peer_results.push(Err(panic_err));
            }
        }
    }
    if !coord_shutdown.drained || !all_peers_drained {
        std::mem::forget(owners);
    } else {
        drop(owners);
    }

    let (
        overlapped_pairs,
        mut single_round_ns,
        mut pipelined_round_ns,
        mut resume_ns,
        active_wall_ms,
        active_coord_cpu_ms,
    ) = match body_result {
        Ok(stats) => stats,
        Err(payload) => resume_unwind(payload),
    };

    assert!(
        coord_shutdown.drained && coord_shutdown.error.is_none(),
        "coordinator shutdown failed: {:?}",
        coord_shutdown.error
    );
    let mut peer_cpu_ms = Vec::with_capacity(peer_results.len());
    for (idx, result) in peer_results.into_iter().enumerate() {
        let (shutdown, cpu_ns) = result.unwrap_or_else(|_| panic!("peer {} thread panicked", idx + 1));
        assert!(
            shutdown.drained && shutdown.error.is_none(),
            "peer {} shutdown failed: {:?}",
            idx + 1,
            shutdown.error
        );
        peer_cpu_ms.push(cpu_ns as f64 / 1_000_000.0);
    }

    single_round_ns.sort_unstable();
    pipelined_round_ns.sort_unstable();
    resume_ns.sort_unstable();
    eprintln!(
        "TCP_4GPU_HANDOFF_RESULT overlapped_pairs={} single_p50_us={:.1} single_p99_us={:.1} pipelined_p50_us={:.1} pipelined_p99_us={:.1} resume_p50_us={:.1} active_wall_ms={:.2} coord_active_cpu_ms={:.2} peer_total_cpu_ms={:?}",
        overlapped_pairs,
        percentile_us(&single_round_ns, 0.50),
        percentile_us(&single_round_ns, 0.99),
        percentile_us(&pipelined_round_ns, 0.50),
        percentile_us(&pipelined_round_ns, 0.99),
        percentile_us(&resume_ns, 0.50),
        active_wall_ms,
        active_coord_cpu_ms,
        peer_cpu_ms,
    );
}

mod four_gpu_migration_cuda_tests {
    use super::*;
    use crate::{
        cache::PageId,
        execution::{
            COMPLETION_METADATA_FIELDS, SharedHostKvBacking, Upload,
        },
        offload::{CopyEngineGate, OffloadPriority},
        runtime_core::{
            driver::{
                Access, AllocationProperties, CopyEndpoint, CopyParams, Driver, Handle,
                KernelParams, Location,
            },
            host::host_vmm_properties,
        },
    };
    use flare_selene::{CacheGeometry, Plane, offload::KvCompression};
    use std::{ffi::CString, ptr::null_mut};

    const STAMP_FRAME_SEQ_PTX: &str = "\
.version 7.0
.target sm_80
.address_size 64
.visible .entry stamp_frame_seq(
    .param .u64 p_frame_idx,
    .param .u64 p_seq,
    .param .u64 p_records
) {
    .reg .u32 %slot;
    .reg .u64 %fi, %sp, %rp, %seq, %slot64, %off, %base;
    ld.param.u64 %fi, [p_frame_idx];
    ld.param.u64 %sp, [p_seq];
    ld.param.u64 %rp, [p_records];
    ld.global.u32 %slot, [%fi];
    ld.global.u64 %seq, [%sp];
    cvt.u64.u32 %slot64, %slot;
    mul.lo.u64 %off, %slot64, 1024;
    add.u64 %base, %rp, %off;
    st.global.u64 [%base + 8], %seq;
    st.global.u64 [%base + 264], %seq;
    st.global.u64 [%base + 520], %seq;
    st.global.u64 [%base + 776], %seq;
    ret;
}
";

    const RANKS: usize = 4;
    const VECTOR_RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + 16;
    const DEVICE_PAGES: u64 = 32;
    const HOST_PAGES: u64 = 64;
    const TOTAL_PAGES: u64 = DEVICE_PAGES + HOST_PAGES;
    const GRAPH_WORK_BYTES: usize = 32 * 1024 * 1024;
    const GRAPH_WORK_COPIES: usize = 4;

    fn encoded_completion_template() -> Vec<u8> {
        let mut words = vec![0i64; 4 * VECTOR_RECORD_FIELDS];
        for lane in 0..4 {
            let base = lane * VECTOR_RECORD_FIELDS;
            words[base] = 1; // generation
            words[base + 1] = 1; // submission_sequence (stamped live by CUDA graph)
            words[base + 2] = 4; // consumed_tokens
            words[base + 3] = 1; // generated_tokens
            words[base + 4] = 42; // token_id
            words[base + 5] = 1; // status: active
            words[base + 8] = 1; // emitted_count
            words[base + 15] = 1; // verification_width
            words[base + 16] = 42;
            for idx in 17..VECTOR_RECORD_FIELDS {
                words[base + idx] = -1;
            }
        }
        words.into_iter().flat_map(i64::to_le_bytes).collect()
    }

    fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }

    struct FourGpuVmmRig {
        driver: Driver,
        contexts: Vec<Handle>,
        modules: Vec<Handle>,
        allocations: Vec<Vec<u64>>,
        templates: Vec<Vec<Handle>>,
        executables: Vec<Vec<Handle>>,
        vmm_reservations: Vec<Vec<(u64, usize)>>,
        vmm_mappings: Vec<Vec<(u64, usize)>>,
        vmm_handles: Vec<u64>,
        geometries: Vec<CacheGeometry>,
        manifests: Vec<ExecutionManifest>,
        units: [u64; 2],
        retained: bool,
    }

    impl FourGpuVmmRig {
        fn new() -> Option<Self> {
            let driver = Driver::load().expect("CUDA driver must load");
            unsafe {
                driver.check("cuInit", (driver.init)(0)).unwrap();
                let mut device_count = 0i32;
                driver
                    .check("cuDeviceGetCount", (driver.device_count)(&mut device_count))
                    .unwrap();
                if (device_count as usize) < RANKS {
                    eprintln!(
                        "skipping: only {device_count} CUDA device(s) visible, need {RANKS}"
                    );
                    return None;
                }
                let mut devices = [0i32; RANKS];
                for (rank, dev) in devices.iter_mut().enumerate() {
                    driver
                        .check("cuDeviceGet", (driver.device)(dev, rank as i32))
                        .unwrap();
                }
                let Some((host_props, host_gran)) = host_vmm_properties(&driver, devices[0]).unwrap()
                else {
                    eprintln!("skipping: device 0 does not report host VMM support");
                    return None;
                };
                let dev0_props = AllocationProperties {
                    kind: 1,
                    handles: 0,
                    location: Location {
                        kind: 1,
                        device: devices[0],
                    },
                    windows: null_mut(),
                    flags: [0; 8],
                };
                let mut dev_gran = 0usize;
                driver
                    .check(
                        "cuMemGetAllocationGranularity",
                        (driver.granularity)(&mut dev_gran, &dev0_props, 0),
                    )
                    .unwrap();
                let align = {
                    let d = dev_gran as u64;
                    let h = host_gran as u64;
                    (d / gcd_u64(d, h)) * h
                };
                // Size units to multiples of align so the device/host split at DEVICE_PAGES falls
                // cleanly on VMM granularity boundaries while keeping total VRAM < 200 MiB/GPU.
                // On SM120, align = 2 MiB -> plane-0 = 2 MiB/page, plane-1 = 1 MiB/page (3 MiB/page).
                let unit0 = align;
                let unit1 = (align / 2).max(4096);
                let units = [unit0, unit1];
                let dev_bytes = [
                    (DEVICE_PAGES * unit0).next_multiple_of(align),
                    (DEVICE_PAGES * unit1).next_multiple_of(align),
                ];
                let host_bytes = [
                    (HOST_PAGES * unit0).next_multiple_of(align),
                    (HOST_PAGES * unit1).next_multiple_of(align),
                ];
                let total_bytes = [dev_bytes[0] + host_bytes[0], dev_bytes[1] + host_bytes[1]];

                // One shared physical host allocation for replicated plane-0, mapped PROT_READWRITE
                // on rank 0 and PROT_READ on ranks 1..3.
                let mut vmm_handles = Vec::new();
                let mut shared_plane0_host_handle = 0u64;
                driver
                    .check(
                        "cuMemCreate(shared plane-0 host)",
                        (driver.physical_create)(
                            &mut shared_plane0_host_handle,
                            host_bytes[0] as usize,
                            &host_props,
                            0,
                        ),
                    )
                    .unwrap();
                vmm_handles.push(shared_plane0_host_handle);

                let mut contexts = Vec::with_capacity(RANKS);
                let mut modules = Vec::with_capacity(RANKS);
                let mut allocations = Vec::with_capacity(RANKS);
                let mut templates = Vec::with_capacity(RANKS);
                let mut executables = Vec::with_capacity(RANKS);
                let mut vmm_reservations = Vec::with_capacity(RANKS);
                let mut vmm_mappings = Vec::with_capacity(RANKS);
                let mut geometries = Vec::with_capacity(RANKS);
                let mut manifests = Vec::with_capacity(RANKS);

                let slot_bytes = 4 * VECTOR_RECORD_FIELDS * 8;
                let records_bytes = 2 * slot_bytes;
                let template_bytes = encoded_completion_template();
                let copy_gate = Arc::new(CopyEngineGate::new());

                for (rank, &dev) in devices.iter().enumerate() {
                    let mut ctx = null_mut();
                    driver
                        .check("cuCtxCreate_v2", (driver.context_create)(&mut ctx, 0, dev))
                        .unwrap();
                    driver
                        .check("cuCtxSetCurrent", (driver.context_set)(ctx))
                        .unwrap();
                    contexts.push(ctx);

                    let mut rank_allocs = Vec::new();
                    let mut alloc_dev = |bytes: usize| -> u64 {
                        let mut ptr = 0u64;
                        driver
                            .check("cuMemAlloc_v2", (driver.allocate)(&mut ptr, bytes))
                            .unwrap();
                        rank_allocs.push(ptr);
                        ptr
                    };

                    let frame_index = alloc_dev(4);
                    let submission_sequence = alloc_dev(8);
                    let completion_records = alloc_dev(records_bytes);
                    let tokens = alloc_dev(32);
                    let work_src = alloc_dev(GRAPH_WORK_BYTES);
                    let work_dst = alloc_dev(GRAPH_WORK_BYTES);
                    // Pre-populate both completion ring slots with valid template records; the
                    // graph kernel stamps only `completion_records[*frame_index]`'s live
                    // `submission_sequence` so 2-deep pipelined frames never clobber each other's
                    // ring slot while concurrent CopyEngine migrations delay D2H readback.
                    driver
                        .check(
                            "cuMemcpyHtoD_v2(slot0)",
                            (driver.upload)(
                                completion_records,
                                template_bytes.as_ptr().cast(),
                                template_bytes.len(),
                            ),
                        )
                        .unwrap();
                    driver
                        .check(
                            "cuMemcpyHtoD_v2(slot1)",
                            (driver.upload)(
                                completion_records + slot_bytes as u64,
                                template_bytes.as_ptr().cast(),
                                template_bytes.len(),
                            ),
                        )
                        .unwrap();
                    driver
                        .check("cuMemsetD8_v2(work_src)", (driver.zero)(work_src, 0x3C, GRAPH_WORK_BYTES))
                        .unwrap();

                    let mut module = null_mut();
                    let mut stamp_fn = null_mut();
                    let ptx_c = CString::new(STAMP_FRAME_SEQ_PTX).unwrap();
                    let fn_c = CString::new("stamp_frame_seq").unwrap();
                    driver
                        .check(
                            "cuModuleLoadData",
                            (driver.module_load)(&mut module, ptx_c.as_ptr().cast()),
                        )
                        .unwrap();
                    driver
                        .check(
                            "cuModuleGetFunction",
                            (driver.function)(&mut stamp_fn, module, fn_c.as_ptr()),
                        )
                        .unwrap();
                    modules.push(module);

                    // Build a real CUDA graph doing GRAPH_WORK_COPIES x 32 MiB D2D copies +
                    // active-slot completion sequence stamping.
                    let mut graph = null_mut();
                    driver
                        .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                        .unwrap();
                    let add_copy = |src: u64, dst: u64, width: usize, dep: Option<Handle>| -> Handle {
                        let endpoint = |addr| CopyEndpoint {
                            memory_type: 2,
                            device: addr,
                            pitch: width,
                            height: 1,
                            ..CopyEndpoint::default()
                        };
                        let params = CopyParams {
                            source: endpoint(src),
                            destination: endpoint(dst),
                            width,
                            height: 1,
                            depth: 1,
                        };
                        let mut node = null_mut();
                        let deps = dep.as_ref().map_or(std::ptr::null(), |d| d as *const _);
                        let dep_count = usize::from(dep.is_some());
                        driver
                            .check(
                                "cuGraphAddMemcpyNode",
                                (driver.graph_copy)(
                                    &mut node, graph, deps, dep_count, &params, ctx,
                                ),
                            )
                            .unwrap();
                        node
                    };
                    let mut work_dep = None;
                    for _ in 0..GRAPH_WORK_COPIES {
                        work_dep = Some(add_copy(work_src, work_dst, GRAPH_WORK_BYTES, work_dep));
                    }
                    let mut arg_fi = frame_index;
                    let mut arg_seq = submission_sequence;
                    let mut arg_rec = completion_records;
                    let mut kargs: [Handle; 3] = [
                        (&mut arg_fi as *mut u64).cast(),
                        (&mut arg_seq as *mut u64).cast(),
                        (&mut arg_rec as *mut u64).cast(),
                    ];
                    let kparams = KernelParams {
                        function: stamp_fn,
                        grid: [1, 1, 1],
                        block: [1, 1, 1],
                        shared: 0,
                        arguments: kargs.as_mut_ptr(),
                        extra: null_mut(),
                        kernel: null_mut(),
                        context: null_mut(),
                    };
                    let mut knode = null_mut();
                    let deps = work_dep.as_ref().map_or(std::ptr::null(), |d| d as *const _);
                    let dep_count = usize::from(work_dep.is_some());
                    driver
                        .check(
                            "cuGraphAddKernelNode_v2",
                            (driver.graph_kernel)(&mut knode, graph, deps, dep_count, &kparams),
                        )
                        .unwrap();
                    let mut exec = null_mut();
                    driver
                        .check(
                            "cuGraphInstantiateWithFlags",
                            (driver.graph_instantiate)(&mut exec, graph, 0),
                        )
                        .unwrap();

                    // Allocate two-tier VMM planes (plane-0 replicated host, plane-1 private).
                    let dev_props = AllocationProperties {
                        kind: 1,
                        handles: 0,
                        location: Location {
                            kind: 1,
                            device: dev,
                        },
                        windows: null_mut(),
                        flags: [0; 8],
                    };
                    let mut rank_res = Vec::new();
                    let mut rank_maps = Vec::new();
                    let mut plane_addrs = [0u64; 2];

                    for p in 0..2 {
                        let mut va = 0u64;
                        driver
                            .check(
                                "cuMemAddressReserve",
                                (driver.reserve)(
                                    &mut va,
                                    total_bytes[p] as usize,
                                    align as usize,
                                    0,
                                    0,
                                ),
                            )
                            .unwrap();
                        rank_res.push((va, total_bytes[p] as usize));
                        plane_addrs[p] = va;

                        let mut dev_handle = 0u64;
                        driver
                            .check(
                                "cuMemCreate(device)",
                                (driver.physical_create)(
                                    &mut dev_handle,
                                    dev_bytes[p] as usize,
                                    &dev_props,
                                    0,
                                ),
                            )
                            .unwrap();
                        vmm_handles.push(dev_handle);
                        driver
                            .check(
                                "cuMemMap(device)",
                                (driver.map)(va, dev_bytes[p] as usize, 0, dev_handle, 0),
                            )
                            .unwrap();
                        rank_maps.push((va, dev_bytes[p] as usize));
                        let rw_access = Access {
                            location: Location {
                                kind: 1,
                                device: dev,
                            },
                            flags: 3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                        };
                        driver
                            .check(
                                "cuMemSetAccess(device)",
                                (driver.access)(va, dev_bytes[p] as usize, &rw_access, 1),
                            )
                            .unwrap();

                        let host_handle = if p == 0 {
                            shared_plane0_host_handle
                        } else {
                            let mut priv_host = 0u64;
                            driver
                                .check(
                                    "cuMemCreate(private host)",
                                    (driver.physical_create)(
                                        &mut priv_host,
                                        host_bytes[p] as usize,
                                        &host_props,
                                        0,
                                    ),
                                )
                                .unwrap();
                            vmm_handles.push(priv_host);
                            priv_host
                        };
                        let host_va = va + dev_bytes[p];
                        driver
                            .check(
                                "cuMemMap(host)",
                                (driver.map)(host_va, host_bytes[p] as usize, 0, host_handle, 0),
                            )
                            .unwrap();
                        rank_maps.push((host_va, host_bytes[p] as usize));
                        let host_access = Access {
                            location: Location {
                                kind: 1,
                                device: dev,
                            },
                            // Replicated plane-0 host backing is PROT_READWRITE on rank 0 and
                            // PROT_READ (1) on peer ranks 1..3.
                            flags: if p == 0 && rank > 0 { 1 } else { 3 },
                        };
                        driver
                            .check(
                                "cuMemSetAccess(host)",
                                (driver.access)(host_va, host_bytes[p] as usize, &host_access, 1),
                            )
                            .unwrap();
                    }

                    let row_dev = alloc_dev(align as usize);
                    let geom = CacheGeometry {
                        page_tokens: 16,
                        page_capacity: TOTAL_PAGES,
                        row_capacity: 4,
                        row: Plane {
                            name: "rows".into(),
                            address: row_dev,
                            unit_bytes: 4096,
                        },
                        planes: vec![
                            Plane {
                                name: "plane-0".into(),
                                address: plane_addrs[0],
                                unit_bytes: unit0,
                            },
                            Plane {
                                name: "plane-1".into(),
                                address: plane_addrs[1],
                                unit_bytes: unit1,
                            },
                        ],
                        snapshot_pages: Vec::new(),
                        codec_fields: Vec::new(),
                        placement: KvCompression::Off,
                    };
                    let shared_backing = SharedHostKvBacking {
                        is_writer_rank: rank == 0,
                        shared_byte_ranges: vec![vec![dev_bytes[0]..total_bytes[0]], Vec::new()],
                    };

                    let mut manifest = crate::execution::tests::manifest();
                    let expected_buffers = [
                        ("frame_index", 4, frame_index),
                        ("submission_sequence", 8, submission_sequence),
                        ("completion_records", records_bytes, completion_records),
                        ("tokens", 32, tokens),
                    ];
                    for (buf, (name, nbytes, address)) in
                        manifest.buffers.iter_mut().zip(expected_buffers)
                    {
                        assert_eq!((buf.name.as_str(), buf.nbytes), (name, nbytes));
                        buf.address = address as usize;
                    }
                    manifest.context = ctx as usize;
                    manifest.device = dev;
                    manifest.graphs[0].handle = exec as usize;
                    manifest.cache = Some(geom.clone());
                    manifest.shared_host_kv = Some(shared_backing);
                    manifest.copy_gate = Some(Arc::clone(&copy_gate));
                    manifest.validate().unwrap();

                    allocations.push(rank_allocs);
                    templates.push(vec![graph]);
                    executables.push(vec![exec]);
                    vmm_reservations.push(rank_res);
                    vmm_mappings.push(rank_maps);
                    geometries.push(geom);
                    manifests.push(manifest);
                }

                Some(Self {
                    driver,
                    contexts,
                    modules,
                    allocations,
                    templates,
                    executables,
                    vmm_reservations,
                    vmm_mappings,
                    vmm_handles,
                    geometries,
                    manifests,
                    units,
                    retained: false,
                })
            }
        }

        fn seed_device_page(&self, rank: usize, page: u64, plane0: &[u8], plane1: &[u8]) {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.contexts[rank]))
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyHtoD_v2(plane0)",
                        (self.driver.upload)(
                            self.geometries[rank].planes[0].unit_address(page),
                            plane0.as_ptr().cast(),
                            plane0.len(),
                        ),
                    )
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyHtoD_v2(plane1)",
                        (self.driver.upload)(
                            self.geometries[rank].planes[1].unit_address(page),
                            plane1.as_ptr().cast(),
                            plane1.len(),
                        ),
                    )
                    .unwrap();
                self.driver
                    .check("cuCtxSynchronize", (self.driver.context_sync)())
                    .unwrap();
            }
        }

        fn read_device_page(&self, rank: usize, page: u64) -> (Vec<u8>, Vec<u8>) {
            let mut p0 = vec![0u8; self.units[0] as usize];
            let mut p1 = vec![0u8; self.units[1] as usize];
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.contexts[rank]))
                    .unwrap();
                self.driver
                    .check("cuCtxSynchronize", (self.driver.context_sync)())
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyDtoH_v2(plane0)",
                        (self.driver.download)(
                            p0.as_mut_ptr().cast(),
                            self.geometries[rank].planes[0].unit_address(page),
                            p0.len(),
                        ),
                    )
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyDtoH_v2(plane1)",
                        (self.driver.download)(
                            p1.as_mut_ptr().cast(),
                            self.geometries[rank].planes[1].unit_address(page),
                            p1.len(),
                        ),
                    )
                    .unwrap();
            }
            (p0, p1)
        }

        fn spawn_executor(
            &self,
        ) -> (TensorParallelExecutor, Vec<thread::JoinHandle<Shutdown>>) {
            let mut coord_streams = Vec::with_capacity(RANKS - 1);
            let mut peer_handles = Vec::with_capacity(RANKS - 1);
            for rank in 1..RANKS {
                let (coord_side, peer_side) = rank_stream::test_tcp_pair().unwrap();
                let manifest = self.manifests[rank].clone();
                let handle = thread::spawn(move || unsafe {
                    serve_rank(manifest, peer_side, rank, RANKS)
                });
                coord_streams.push(coord_side);
                peer_handles.push(handle);
            }
            let executor = unsafe {
                TensorParallelExecutor::new(self.manifests[0].clone(), coord_streams).unwrap()
            };
            (executor, peer_handles)
        }
    }

    impl Drop for FourGpuVmmRig {
        fn drop(&mut self) {
            if self.retained {
                return;
            }
            unsafe {
                for rank in 0..self.contexts.len() {
                    let ctx = self.contexts[rank];
                    if self.driver.check("cuCtxSetCurrent", (self.driver.context_set)(ctx)).is_err()
                        || self.driver.check("cuCtxSynchronize", (self.driver.context_sync)()).is_err()
                    {
                        return;
                    }
                    for &(va, size) in &self.vmm_mappings[rank] {
                        let _ = (self.driver.unmap)(va, size);
                    }
                    for &(va, size) in &self.vmm_reservations[rank] {
                        let _ = (self.driver.release_address)(va, size);
                    }
                    for exec in self.executables[rank].drain(..).rev() {
                        let _ = (self.driver.executable_destroy)(exec);
                    }
                    for graph in self.templates[rank].drain(..).rev() {
                        let _ = (self.driver.graph_destroy)(graph);
                    }
                    if let Some(&module) = self.modules.get(rank) {
                        let _ = (self.driver.module_unload)(module);
                    }
                    for ptr in self.allocations[rank].drain(..).rev() {
                        let _ = (self.driver.free)(ptr);
                    }
                }
                for handle in self.vmm_handles.drain(..).rev() {
                    let _ = (self.driver.physical_release)(handle);
                }
                for ctx in self.contexts.drain(..).rev() {
                    let _ = (self.driver.context_destroy)(ctx);
                }
            }
        }
    }

    fn pattern(salt: u8, plane: u8, page: u64, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| {
                ((i ^ (i >> 7)) as u8)
                    .wrapping_add(salt.wrapping_mul(37))
                    .wrapping_add(plane.wrapping_mul(73))
                    .wrapping_add((page as u8).wrapping_mul(19))
            })
            .collect()
    }

    #[test]
    #[ignore = "requires four assigned CUDA_VISIBLE_DEVICES GPUs with host VMM support"]
    fn four_gpu_tcp_parallel_overlaps_replicated_kv_migration_with_graphs_and_drains_cleanly() {
        let Some(mut rig) = FourGpuVmmRig::new() else {
            return;
        };

        // Seed 8 device pages (0..8) across all 4 GPUs; peer replicated plane-0 gets sentinel
        // 0xEE so promotion parity proves peer D2H write elision and shared host-VMM reads.
        let mut expected_p0 = Vec::new();
        let mut expected_p1 = vec![Vec::new(); RANKS];
        for page in 0..8u64 {
            let p0 = pattern(0xA5, 0, page, rig.units[0] as usize);
            for rank in 0..RANKS {
                let p0_seed = if rank == 0 {
                    p0.clone()
                } else {
                    vec![0xEE; rig.units[0] as usize]
                };
                let p1 = pattern((rank + 1) as u8, 1, page, rig.units[1] as usize);
                rig.seed_device_page(rank, page, &p0_seed, &p1);
                expected_p1[rank].push(p1);
            }
            expected_p0.push(p0);
        }

        let (mut executor, peer_handles) = rig.spawn_executor();
        let tokens = [0u8; 32];
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &tokens,
        }];

        // Warm up 4 graph frames across all 4 GPUs over TCP.
        for _ in 0..4 {
            let fence = executor.submit(0, &uploads, false).unwrap().unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    break;
                }
                if !executor.park() {
                    thread::yield_now();
                }
            }
        }

        // 1. Overlap 8-page D2H demotion (24 MiB on rank 0, 8 MiB on peers) with 12 continuous
        // 2-deep pipelined CUDA graph steps across all 4 GPUs.
        let demote_pairs: Vec<_> = (0..8u32)
            .map(|i| (PageId(i), PageId(DEVICE_PAGES as u32 + i)))
            .collect();
        assert_eq!(
            executor
                .start_kv_migration(&demote_pairs, OffloadPriority::Background, Fence(4))
                .unwrap(),
            KvMigrationStart::Pending
        );
        let mut demote_done = false;
        let mut frames_completed_during_demote = 0usize;
        let mut submitted = 0usize;
        let mut completed = 0usize;
        let deadline = Instant::now() + Duration::from_secs(30);
        while completed < 12 || !demote_done {
            assert!(Instant::now() < deadline, "timed out overlapping demotion + graphs");
            while submitted < 12 && executor.can_submit(false) {
                let _ = executor.submit(0, &uploads, false).unwrap().unwrap();
                submitted += 1;
            }
            while let Some(_done) = executor.poll().unwrap() {
                completed += 1;
                if !demote_done {
                    frames_completed_during_demote += 1;
                }
            }
            if !demote_done
                && let Some(outcome) = executor.poll_kv_migration().unwrap()
            {
                assert!(outcome.result.is_ok(), "{:?}", outcome.result);
                assert!(outcome.drained);
                demote_done = true;
            }
            if (completed < 12 || !demote_done) && !executor.park() {
                thread::yield_now();
            }
        }

        // 2. Overlap 8-page H2D promotion (24 MiB/rank) with 12 continuous graph steps.
        let promote_pairs: Vec<_> = (0..8u32)
            .map(|i| (PageId(DEVICE_PAGES as u32 + i), PageId(16 + i)))
            .collect();
        assert_eq!(
            executor
                .start_kv_migration(&promote_pairs, OffloadPriority::Urgent, Fence(4))
                .unwrap(),
            KvMigrationStart::Pending
        );
        let mut promote_done = false;
        let mut frames_completed_during_promote = 0usize;
        let mut submitted2 = 0usize;
        let mut completed2 = 0usize;
        while completed2 < 12 || !promote_done {
            assert!(Instant::now() < deadline, "timed out overlapping promotion + graphs");
            while submitted2 < 12 && executor.can_submit(false) {
                let _ = executor.submit(0, &uploads, false).unwrap().unwrap();
                submitted2 += 1;
            }
            while let Some(_done) = executor.poll().unwrap() {
                completed2 += 1;
                if !promote_done {
                    frames_completed_during_promote += 1;
                }
            }
            if !promote_done
                && let Some(outcome) = executor.poll_kv_migration().unwrap()
            {
                assert!(outcome.result.is_ok(), "{:?}", outcome.result);
                assert!(outcome.drained);
                promote_done = true;
            }
            if (completed2 < 12 || !promote_done) && !executor.park() {
                thread::yield_now();
            }
        }

        // 3. Submit both a live CUDA graph frame AND a live 8-page migration right before close()
        // to verify live 4-GPU coordinated close() drains both GPU streams and copy streams cleanly.
        let _ = executor.submit(0, &uploads, false).unwrap().unwrap();
        let close_pairs: Vec<_> = (0..8u32)
            .map(|i| (PageId(i), PageId(DEVICE_PAGES as u32 + 16 + i)))
            .collect();
        assert_eq!(
            executor
                .start_kv_migration(&close_pairs, OffloadPriority::Background, Fence(4))
                .unwrap(),
            KvMigrationStart::Pending
        );
        let coord_shutdown = executor.close();
        let mut all_drained = coord_shutdown.drained;
        let mut peer_shutdowns = Vec::with_capacity(RANKS - 1);
        for h in peer_handles {
            let s = h.join().unwrap();
            all_drained &= s.drained;
            peer_shutdowns.push(s);
        }
        if !all_drained {
            rig.retained = true;
        }
        assert!(
            coord_shutdown.drained && coord_shutdown.error.is_none(),
            "coord close failed: {coord_shutdown:?}"
        );
        for (idx, s) in peer_shutdowns.iter().enumerate() {
            assert!(
                s.drained && s.error.is_none(),
                "peer {} close failed: {s:?}",
                idx + 1
            );
        }

        // 4. Verify byte-for-byte parity of all 8 promoted pages across all 4 GPUs.
        for page in 0..8usize {
            for rank in 0..RANKS {
                let (got_p0, got_p1) = rig.read_device_page(rank, 16 + page as u64);
                assert_eq!(
                    got_p0, expected_p0[page],
                    "rank {rank} replicated plane-0 page {page} mismatch"
                );
                assert_eq!(
                    got_p1, expected_p1[rank][page],
                    "rank {rank} private plane-1 page {page} mismatch"
                );
            }
        }

        eprintln!(
            "FOUR_GPU_PARALLEL_OVERLAP_OK frames_during_demote={frames_completed_during_demote} frames_during_promote={frames_completed_during_promote} unit0_bytes={} unit1_bytes={}",
            rig.units[0], rig.units[1]
        );
    }

    #[test]
    #[ignore = "requires four assigned CUDA_VISIBLE_DEVICES GPUs with host VMM support"]
    fn four_gpu_tcp_parallel_kv_migration_ab_overlapped_vs_idle_drain() {
        let Some(mut rig) = FourGpuVmmRig::new() else {
            return;
        };

        let tokens = [0u8; 32];
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &tokens,
        }];
        let demote_batches: Vec<Vec<(PageId, PageId)>> = (0..4usize)
            .map(|b| {
                (0..16u32)
                    .map(|i| {
                        let src = (b as u32 * 4 + i) % (DEVICE_PAGES as u32);
                        let dst = DEVICE_PAGES as u32 + (b as u32 * 16 + i) % (HOST_PAGES as u32);
                        (PageId(src), PageId(dst))
                    })
                    .collect()
            })
            .collect();

        let run_mode = |rig: &mut FourGpuVmmRig, overlap: bool| -> (f64, f64, f64, f64) {
            let (mut executor, peer_handles) = rig.spawn_executor();
            // Warm up 8 frames + 1 migration so CUDA copy workers and streams are initialized.
            for _ in 0..8 {
                let fence = executor.submit(0, &uploads, false).unwrap().unwrap();
                loop {
                    if let Some(done) = executor.poll().unwrap() {
                        assert_eq!(done.fence, fence);
                        break;
                    }
                    if !executor.park() {
                        thread::yield_now();
                    }
                }
            }
            assert_eq!(
                executor
                    .start_kv_migration(&demote_batches[0], OffloadPriority::Background, Fence(1))
                    .unwrap(),
                KvMigrationStart::Pending
            );
            loop {
                if let Some(outcome) = executor.poll_kv_migration().unwrap() {
                    assert!(outcome.result.is_ok(), "{:?}", outcome.result);
                    break;
                }
                if !executor.park() {
                    thread::yield_now();
                }
            }

            const TOTAL_STEPS: usize = 40;
            let trigger_steps = [5usize, 15, 25, 35];
            let mut next_mig = 0usize;
            let mut mig_in_flight = false;
            let mut submitted = 0usize;
            let mut completed = 0usize;
            let mut step_intervals_ns = Vec::with_capacity(TOTAL_STEPS);

            let wall_start = Instant::now();
            let mut last_complete = wall_start;
            let deadline = Instant::now() + Duration::from_secs(60);

            while completed < TOTAL_STEPS || mig_in_flight {
                assert!(Instant::now() < deadline, "A/B run timed out (overlap={overlap})");
                if !overlap {
                    // Baseline (`main` behavior): wait for pipeline to drain idle before running
                    // migration synchronously to completion, stalling graph submission.
                    if next_mig < trigger_steps.len() && submitted == trigger_steps[next_mig] {
                        while executor.outstanding() > 0 {
                            if let Some(_done) = executor.poll().unwrap() {
                                let now = Instant::now();
                                step_intervals_ns.push(now.duration_since(last_complete).as_nanos() as u64);
                                last_complete = now;
                                completed += 1;
                            } else if !executor.park() {
                                thread::yield_now();
                            }
                        }
                        assert_eq!(
                            executor
                                .start_kv_migration(
                                    &demote_batches[next_mig],
                                    OffloadPriority::Background,
                                    Fence(1),
                                )
                                .unwrap(),
                            KvMigrationStart::Pending
                        );
                        loop {
                            if let Some(outcome) = executor.poll_kv_migration().unwrap() {
                                assert!(outcome.result.is_ok(), "{:?}", outcome.result);
                                break;
                            }
                            if !executor.park() {
                                thread::yield_now();
                            }
                        }
                        next_mig += 1;
                    }
                    while submitted < TOTAL_STEPS
                        && (next_mig >= trigger_steps.len() || submitted < trigger_steps[next_mig])
                        && executor.can_submit(false)
                    {
                        let _ = executor.submit(0, &uploads, false).unwrap().unwrap();
                        submitted += 1;
                    }
                } else {
                    // Candidate (this branch): start migration immediately without draining
                    // active frames and keep submitting pipelined CUDA graphs continuously.
                    if !mig_in_flight
                        && next_mig < trigger_steps.len()
                        && submitted >= trigger_steps[next_mig]
                    {
                        assert_eq!(
                            executor
                                .start_kv_migration(
                                    &demote_batches[next_mig],
                                    OffloadPriority::Background,
                                    Fence(1),
                                )
                                .unwrap(),
                            KvMigrationStart::Pending
                        );
                        mig_in_flight = true;
                        next_mig += 1;
                    }
                    while submitted < TOTAL_STEPS && executor.can_submit(false) {
                        let _ = executor.submit(0, &uploads, false).unwrap().unwrap();
                        submitted += 1;
                    }
                }
                while let Some(_done) = executor.poll().unwrap() {
                    let now = Instant::now();
                    step_intervals_ns.push(now.duration_since(last_complete).as_nanos() as u64);
                    last_complete = now;
                    completed += 1;
                }
                if mig_in_flight
                    && let Some(outcome) = executor.poll_kv_migration().unwrap()
                {
                    assert!(outcome.result.is_ok(), "{:?}", outcome.result);
                    mig_in_flight = false;
                }
                if (completed < TOTAL_STEPS || mig_in_flight) && !executor.park() {
                    thread::yield_now();
                }
            }
            let wall_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;

            let coord_shutdown = executor.close();
            let mut all_drained = coord_shutdown.drained;
            for h in peer_handles {
                let s = h.join().unwrap();
                all_drained &= s.drained;
                assert!(s.drained && s.error.is_none(), "{s:?}");
            }
            if !all_drained {
                rig.retained = true;
            }
            assert!(coord_shutdown.drained && coord_shutdown.error.is_none(), "{coord_shutdown:?}");

            step_intervals_ns.sort_unstable();
            let p50_ms = percentile_us(&step_intervals_ns, 0.50) / 1_000.0;
            let p99_ms = percentile_us(&step_intervals_ns, 0.99) / 1_000.0;
            let max_ms = *step_intervals_ns.last().unwrap_or(&0) as f64 / 1_000_000.0;
            (wall_ms, p50_ms, p99_ms, max_ms)
        };

        for round in 1..=3 {
            let (base_wall, base_p50, base_p99, base_max) = run_mode(&mut rig, false);
            let (ovlp_wall, ovlp_p50, ovlp_p99, ovlp_max) = run_mode(&mut rig, true);
            eprintln!(
                "FOUR_GPU_AB_ROUND={round} baseline_idle_drain(wall_ms={base_wall:.2}, p50_ms={base_p50:.2}, p99_ms={base_p99:.2}, max_stall_ms={base_max:.2}) overlapped(wall_ms={ovlp_wall:.2}, p50_ms={ovlp_p50:.2}, p99_ms={ovlp_p99:.2}, max_stall_ms={ovlp_max:.2}) wall_speedup={:.2}x max_stall_reduction={:.2}x",
                base_wall / ovlp_wall,
                base_max / ovlp_max,
            );
        }
    }
}
