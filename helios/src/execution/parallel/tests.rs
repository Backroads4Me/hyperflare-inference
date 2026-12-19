/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::io::Write;
use std::time::Duration;

use super::*;
use crate::execution::{CompletionRecord, Dtype};

#[test]
fn logical_layout_excludes_process_addresses_and_detects_contract_changes() {
    let manifest = super::super::tests::manifest();
    let expected = layout(&manifest);
    let mut peer = manifest.clone();
    peer.abi_version = 5;
    peer.context += 10;
    peer.device += 1;
    for buffer in &mut peer.buffers {
        buffer.address += 0x10000;
    }
    peer.graphs[0].handle += 0x10000;
    assert_eq!(expected, layout(&peer));
    peer.buffers[3].dtype = Dtype::Float32;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.graphs[0].token_capacity += 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.graphs[0].prefill_capacity = 64;
    assert_ne!(expected, layout(&peer));
    peer = manifest;
    peer.graphs[0].input_bindings[2].host_offset += 8;
    assert_ne!(expected, layout(&peer));
}

#[test]
fn rank_layout_includes_resolved_completion_capacity() {
    let manifest = crate::execution::tests::manifest();
    let mut peer = manifest.clone();
    peer.completion_token_capacity = 33;
    assert_ne!(layout(&manifest), layout(&peer));
}

#[test]
fn rank_layout_requires_equal_cache_capacities_and_snapshot_exclusions() {
    let mut manifest = super::super::tests::manifest();
    let mut cache = flare_selene::testing::geometry(64, &[("kv", 4096)], 65536);
    cache.snapshot_pages = vec![100..120, 115..135];
    manifest.cache = Some(cache);
    let expected = layout(&manifest);
    let mut peer = manifest.clone();
    let cache = peer.cache.as_mut().unwrap();
    cache.row.address += 0x10000;
    cache.planes[0].address += 0x20000;
    assert_eq!(expected, layout(&peer));
    peer.cache.as_mut().unwrap().snapshot_pages[0].start += 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.cache.as_mut().unwrap().page_capacity -= 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest.clone();
    peer.cache.as_mut().unwrap().row_capacity -= 1;
    assert_ne!(expected, layout(&peer));
    peer = manifest;
    peer.cache = None;
    assert_ne!(expected, layout(&peer));
}

#[test]
fn fragmented_completion_remains_pending_until_all_bytes_arrive() {
    let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut channel = Channel::new(receiver).unwrap();
    channel.nonblocking(true).unwrap();
    sender.write_all(&[COMPLETE, 3]).unwrap();
    assert!(channel.poll().unwrap().is_none());
    sender.write_all(&[0, 0, 0, 10]).unwrap();
    assert!(channel.poll().unwrap().is_none());
    sender.write_all(&[11, 12]).unwrap();
    assert_eq!(channel.poll().unwrap(), Some((COMPLETE, vec![10, 11, 12])));
    drop(sender);
    assert!(
        channel
            .poll()
            .unwrap_err()
            .to_string()
            .contains("disconnected")
    );
}

#[test]
fn packet_bounds_and_peer_errors_are_reported() {
    let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut channel = Channel::new(receiver).unwrap();
    sender.write_all(&[COMPLETE, 255, 255, 255, 255]).unwrap();
    assert!(
        channel
            .poll()
            .unwrap_err()
            .to_string()
            .contains("oversized")
    );
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut sender = Channel::new(sender).unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    sender.send(FAILED, b"rank fence differs").unwrap();
    assert!(
        receiver
            .receive(READY)
            .unwrap_err()
            .to_string()
            .contains("rank fence differs")
    );
}

#[cfg(unix)]
fn assert_blocking(channel: &Channel) {
    use std::os::fd::AsRawFd;
    let fd = match &channel.stream {
        RankStream::Unix(stream) => stream.as_raw_fd(),
        RankStream::Tcp(stream) => stream.as_raw_fd(),
    };
    // SAFETY: F_GETFL reads flags from the live socket without retaining its descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(flags & libc::O_NONBLOCK, 0);
}

#[test]
fn receive_preserves_control_tags_on_both_transports() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    for (sender, receiver) in [crate::execution::rank_stream::test_pair().unwrap(),
                               (client.into(), server.into())] {
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        for tag in [READY, COMMIT, PREPARE, DRAIN] {
            sender.send(tag, &[tag]).unwrap();
            assert_eq!(receiver.receive(tag).unwrap(), vec![tag]);
            #[cfg(unix)]
            assert_blocking(&receiver);
        }
    }
}

#[test]
fn nonblocking_poll_preserves_fragment_for_receive_and_idle_wait() {
    let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    sender.write_all(&[PREPARE, 3, 0]).unwrap();
    receiver.nonblocking(true).unwrap();
    assert!(receiver.poll().unwrap().is_none());
    receiver.nonblocking(false).unwrap();
    #[cfg(unix)]
    assert_blocking(&receiver);
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        sender.write_all(&[0, 0, 10, 11, 12]).unwrap();
        let mut sender = Channel::new(sender).unwrap();
        sender.send(DRAIN, &[]).unwrap();
    });
    assert_eq!(receiver.receive(PREPARE).unwrap(), vec![10, 11, 12]);
    assert_eq!(receiver.wait(true).unwrap(), (DRAIN, vec![]));
    #[cfg(unix)]
    assert_blocking(&receiver);
    writer.join().unwrap();
}

#[test]
fn receive_reports_wrong_tags_peer_errors_and_disconnects() {
    for tag in [COMMIT, FAILED] {
        let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        sender.send(tag, b"rank failed").unwrap();
        let error = receiver.receive(READY).unwrap_err().to_string();
        assert!(error.contains(if tag == FAILED { "rank failed" } else { "received 4" }), "{error}");
        #[cfg(unix)]
        assert_blocking(&receiver);
    }
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    drop(sender);
    assert!(receiver.receive(READY).unwrap_err().to_string().contains("disconnected"));
    #[cfg(unix)]
    assert_blocking(&receiver);
}

#[cfg(unix)]
#[test]
fn nonblocking_rank_receive_waits_for_split_header_and_payload() {
    let (mut peer, socket) = std::os::unix::net::UnixStream::pair().unwrap();
    let monitor = RankStream::from(socket.try_clone().unwrap());
    let mut channel = Channel::new(socket).unwrap();
    channel.nonblocking(true).unwrap();
    peer.write_all(&[READY, 2]).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let writer = std::thread::spawn(move || {
        for suffix in [&[0, 0, 0, 17][..], &[23][..]] {
            // Withhold each fragment until the receiver has consumed its predecessor.
            while monitor.poll_readable_once(Duration::ZERO).unwrap() {
                assert!(Instant::now() < deadline, "receiver did not consume the fragment");
                std::thread::yield_now();
            }
            peer.write_all(suffix).unwrap();
        }
    });
    let packet = channel.receive_until(READY, deadline);
    writer.join().unwrap();
    assert_eq!(packet.unwrap(), [17, 23]);
}

#[test]
fn channel_clears_read_timeout_and_blocking_wait_fails_closed_on_native_timeout() {
    for pair in [
        crate::execution::rank_stream::test_pair,
        crate::execution::rank_stream::test_tcp_pair,
    ] {
        let (mut peer, socket) = pair().unwrap();
        // Simulate a socket arriving from rendezvous with a non-None SO_RCVTIMEO.
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut channel = Channel::new(socket).unwrap();
        let current_timeout = match &channel.stream {
            #[cfg(unix)]
            RankStream::Unix(s) => s.read_timeout().unwrap(),
            RankStream::Tcp(s) => s.read_timeout().unwrap(),
        };
        assert_eq!(current_timeout, None);

        // Idle blocking wait receives a framed command cleanly with SO_RCVTIMEO unset.
        peer.write_all(&[READY, 1, 0, 0, 0, 99]).unwrap();
        assert_eq!(channel.wait(true).unwrap(), (READY, vec![99]));

        // If a native read timeout is externally armed on a blocking socket and expires,
        // wait(true) must fail closed rather than retrying an indeterminate socket.
        channel
            .stream
            .set_read_timeout(Some(Duration::from_millis(20)))
            .unwrap();
        let err = channel.wait(true).unwrap_err().to_string();
        assert!(
            err.contains("socket failed") || err.contains("timed out"),
            "expected fail-closed timeout error, got: {err}"
        );
    }
}

#[test]
fn rank_receive_expired_deadline_only_consumes_complete_buffered_frames() {
    for nonblocking in [false, true] {
        for pair in [crate::execution::rank_stream::test_pair, crate::execution::rank_stream::test_tcp_pair] {
            let (mut peer, socket) = pair().unwrap();
            let mut channel = Channel::new(socket).unwrap();
            channel.nonblocking(nonblocking).unwrap();
            let timeout = Some(Duration::from_secs(3));
            channel.stream.set_read_timeout(timeout).unwrap();
            let read_timeout = |ch: &Channel| match &ch.stream {
                #[cfg(unix)]
                RankStream::Unix(s) => s.read_timeout().unwrap(),
                RankStream::Tcp(s) => s.read_timeout().unwrap(),
            };
            // One write: two complete frames followed by a payload missing its last byte.
            peer.write_all(&[READY, 0, 0, 0, 0, COMMIT, 1, 0, 0, 0, 42, COMPLETE, 1, 0, 0, 0]).unwrap();
            assert!(channel.receive(READY).unwrap().is_empty());
            assert!(channel.has_complete_buffered_packet());
            assert_eq!(channel.receive_until(COMMIT, Instant::now()).unwrap(), [42]);
            assert_eq!(read_timeout(&channel), timeout);
            peer.write_all(&[19]).unwrap();
            let err = channel.receive_until(COMPLETE, Instant::now()).unwrap_err();
            assert!(err.to_string().contains("deadline expired"), "{err}");
            assert_eq!(read_timeout(&channel), timeout);
            assert_eq!(channel.receive(COMPLETE).unwrap(), [19]);
            drop(peer);
            assert!(channel.wait(true).unwrap_err().to_string().contains("disconnected"));
            assert_eq!(read_timeout(&channel), timeout);
        }
    }
}

#[cfg(unix)]
#[test]
fn rank_receive_deadline_preserves_fragment_and_socket_mode() {
    for nonblocking in [false, true] {
        let (mut peer, socket) = std::os::unix::net::UnixStream::pair().unwrap();
        let monitor = socket.try_clone().unwrap();
        let mut channel = Channel::new(socket).unwrap();
        channel.nonblocking(nonblocking).unwrap();
        monitor.set_read_timeout(None).unwrap();
        peer.write_all(&[READY, 2, 0, 0, 0, 17]).unwrap();

        let deadline = Instant::now() + Duration::from_millis(30);
        let error = channel.receive_until(READY, deadline).unwrap_err();
        assert!(error.to_string().contains("deadline expired"), "{error}");
        assert!(Instant::now() >= deadline, "incomplete frame failed before its deadline");
        assert_eq!(monitor.read_timeout().unwrap(), None);
        peer.write_all(&[23, COMMIT, 0, 0, 0, 0]).unwrap();
        assert_eq!(channel.receive(READY).unwrap(), [17, 23]);
        assert!(channel.receive(COMMIT).unwrap().is_empty());
        assert_eq!(monitor.read_timeout().unwrap(), None);

        // SAFETY: F_GETFL only inspects the live socket descriptor.
        let flags = unsafe { libc::fcntl(channel.stream.raw_fd(), libc::F_GETFL) };
        assert!(flags >= 0);
        assert_eq!(flags & libc::O_NONBLOCK != 0, nonblocking);
        peer.write_all(&[READY, 1]).unwrap();
        drop(peer);
        let error = channel.receive(READY).unwrap_err();
        assert!(error.to_string().contains("disconnected"), "{error}");
    }
}

#[test]
fn upload_decoder_rejects_unbounded_or_truncated_fragments() {
    let manifest = super::super::tests::manifest();
    let mut bytes = Vec::new();
    number(&mut bytes, usize::MAX);
    let mut remaining = manifest.input_frame_bytes;
    assert!(uploads(&manifest, &mut Reader(&bytes), &mut remaining).is_err());
    bytes.clear();
    for number_value in [1, 3, 8, 8] {
        number(&mut bytes, number_value);
    }
    bytes.extend_from_slice(&7_i64.to_le_bytes());
    let mut remaining = manifest.input_frame_bytes;
    let decoded = uploads(&manifest, &mut Reader(&bytes), &mut remaining).unwrap();
    assert_eq!(decoded[0].buffer, "tokens");
    assert_eq!(decoded[0].offset, 8);
    assert_eq!(decoded[0].bytes, 7_i64.to_le_bytes());
    let mut remaining = manifest.input_frame_bytes;
    assert!(uploads(&manifest, &mut Reader(&bytes[..bytes.len() - 1]), &mut remaining).is_err());
}

#[test]
fn prepare_packets_preserve_large_and_partial_uploads_on_both_transports() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    let mut bytes = vec![0x5a; 80 * 1024 * 1024];
    bytes[..8].copy_from_slice(&1u64.to_le_bytes());
    let end = bytes.len();
    bytes[end - 8..].copy_from_slice(&2u64.to_le_bytes());
    let mut manifest = super::super::tests::manifest();
    let buffer = &mut manifest.buffers[3];
    buffer.nbytes = bytes.len() + 16;
    buffer.shape = vec![buffer.nbytes / 8];
    manifest.graphs[0].input_bindings[2].nbytes = buffer.nbytes;
    manifest.input_frame_bytes = 16 + buffer.nbytes;
    manifest.validate().unwrap();
    assert_eq!(u64::from_le_bytes(layout(&manifest)[..8].try_into().unwrap()), 13);
    for (sender, receiver) in [crate::execution::rank_stream::test_pair().unwrap(),
                               (client.into(), server.into())] {
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        for parts in [1, 2] {
            std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    let uploads: Vec<_> = bytes.chunks(bytes.len() / parts).enumerate()
                        .map(|(index, bytes)| Upload {
                            buffer: "tokens", offset: 8 + index * 80 * 1024 * 1024 / parts, bytes,
                        }).collect();
                    let mut packets = 0;
                    wire::prepare_into(&mut Vec::new(), &manifest, Fence(7), 0, true, true, &uploads, |tag, data| {
                        assert!(data.len() <= 64 * 1024 * 1024);
                        assert_eq!(tag, if packets == 0 { PREPARE_MORE } else { PREPARE });
                        packets += 1;
                        sender.send(tag, data)
                    }).unwrap();
                    assert_eq!(packets, 2);
                    sender.send(DRAIN, &[]).unwrap();
                });
                let (tag, packet) = receiver.wait(false).unwrap();
                let (fence, graph, requires_empty_queue, blocks_following, owned) =
                    receive_prepare(&mut receiver, &manifest, tag, packet).unwrap();
                assert_eq!(
                    (fence, graph, requires_empty_queue, blocks_following),
                    (Fence(7), 0, true, true)
                );
                assert_eq!(owned.len(), 1);
                let mut offset = 8;
                for upload in &owned {
                    assert_eq!(upload.buffer, "tokens");
                    assert_eq!(upload.offset, offset);
                    assert_eq!(upload.bytes.len() % 8, 0);
                    assert_eq!(upload.bytes, bytes[offset - 8..offset - 8 + upload.bytes.len()]);
                    offset += upload.bytes.len();
                }
                assert_eq!(offset, bytes.len() + 8);
                let borrowed: Vec<_> = owned.iter().map(|upload| Upload {
                    buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                }).collect();
                super::super::transport::validate_uploads(&manifest, graph, &borrowed, &mut Vec::new()).unwrap();
                assert!(receiver.receive(DRAIN).unwrap().is_empty());
                writer.join().unwrap();
            });
        }
    }
}

#[test]
fn small_prepare_preserves_one_packet_and_upload_extents() {
    let manifest = super::super::tests::manifest();
    let bytes = 7_i64.to_le_bytes();
    let input = [Upload { buffer: "tokens", offset: 8, bytes: &bytes }];
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut sender = Channel::new(sender).unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    wire::prepare_into(&mut Vec::new(), &manifest, Fence(3), 0, false, false, &input, |tag, data| {
        assert_eq!(tag, PREPARE);
        sender.send(tag, data)
    }).unwrap();
    let (tag, packet) = receiver.wait(false).unwrap();
    let (fence, graph, requires_empty_queue, blocks_following, owned) =
        receive_prepare(&mut receiver, &manifest, tag, packet).unwrap();
    assert_eq!(
        (fence, graph, requires_empty_queue, blocks_following),
        (Fence(3), 0, false, false)
    );
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].offset, 8);
    assert_eq!(owned[0].bytes, bytes);
}

#[test]
fn prepare_step_flags_roundtrip_all_combinations() {
    let manifest = super::super::tests::manifest();
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut sender = Channel::new(sender).unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    let mut packet = Vec::new();
    for (index, (req_empty, blocks_following)) in [
        (false, false),
        (false, true),
        (true, false),
        (true, true),
    ]
    .into_iter()
    .enumerate()
    {
        let fence = Fence(index as u64 + 1);
        wire::prepare_into(
            &mut packet,
            &manifest,
            fence,
            0,
            req_empty,
            blocks_following,
            &[],
            |tag, data| {
                assert_eq!(tag, PREPARE);
                sender.send(tag, data)
            },
        )
        .unwrap();
        let (tag, bytes) = receiver.wait(false).unwrap();
        let (got_fence, got_graph, got_req_empty, got_blocks, owned) =
            receive_prepare(&mut receiver, &manifest, tag, bytes).unwrap();
        assert_eq!(
            (got_fence, got_graph, got_req_empty, got_blocks),
            (fence, 0, req_empty, blocks_following)
        );
        assert!(owned.is_empty());
    }
}

#[test]
fn prepare_continuations_reject_identity_changes_wrong_tags_and_frame_overflow() {
    let manifest = super::super::tests::manifest();
    let packet = |fence, graph, grammar, size: usize| {
        let mut bytes = Vec::new();
        for value in [fence, graph, grammar, 1, 3, 0, size] {
            number(&mut bytes, value);
        }
        bytes.resize(bytes.len() + size, 0);
        bytes
    };
    for (tag, next, expected) in [
        (PREPARE, packet(8, 0, 0, 8), "identity differs"),
        (PREPARE, packet(7, 1, 0, 8), "identity differs"),
        (PREPARE, packet(7, 0, 1, 8), "identity differs"),
        (PREPARE, packet(7, 0, 2, 8), "identity differs"),
        (PREPARE, packet(7, 0, 3, 8), "identity differs"),
        (PREPARE, packet(7, 0, 4, 8), "invalid step barrier flags"),
        (COMMIT, vec![], "expected rank prepare"),
        (PREPARE, packet(7, 0, 0, 32), "input-frame extent"),
    ] {
        let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        sender.send(tag, &next).unwrap();
        let error = receive_prepare(&mut receiver, &manifest, PREPARE_MORE, packet(7, 0, 0, 24))
            .err().unwrap().to_string();
        assert!(error.contains(expected), "{error}");
    }
    let (sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
    let mut receiver = Channel::new(receiver).unwrap();
    drop(sender);
    let error = receive_prepare(&mut receiver, &manifest, PREPARE_MORE, packet(7, 0, 0, 8))
        .err().unwrap().to_string();
    assert!(error.contains("disconnected"), "{error}");
    let mut empty = Vec::new();
    for value in [7, 0, 0, 0] { number(&mut empty, value); }
    let error = receive_prepare(&mut receiver, &manifest, PREPARE_MORE, empty).err().unwrap().to_string();
    assert!(error.contains("empty rank prepare"), "{error}");
}

fn completed(status: i64) -> FrameCompletion {
    let record = CompletionRecord {
        generation: 7,
        submission_sequence: 3,
        consumed_tokens: 65,
        generated_tokens: 0,
        token_id: -1,
        status,
        error_code: 0,
        reserved: 0,
        vector: Some(crate::execution::TokenVector { tokens: vec![-1; 16], ..Default::default() }),
    };
    FrameCompletion {
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(),
        video_outputs: Vec::new(),
        fence: Fence(3),
        graph_index: 2,
        timing: Default::default(),
        records: vec![record.clone(); 4].into(),
    }
}

#[test]
fn peers_agree_on_request_consumption_without_sampling() {
    let mut root = completed(2);
    root.records[0].generated_tokens = 2;
    root.records[0].token_id = 19;
    let mut peer = completed(1);
    agree(&root, &peer).unwrap();
    peer.records[0].consumed_tokens -= 1;
    let error = agree(&root, &peer).unwrap_err().to_string();
    assert!(error.contains("graph 2, fence 3, lane 0"), "{error}");
    assert!(error.contains("consumed_tokens: 65"), "{error}");
    assert!(error.contains("consumed_tokens: 64"), "{error}");
    peer = completed(1);
    peer.records[0].generation += 1;
    assert!(agree(&root, &peer).is_err());
    peer = completed(3);
    assert!(agree(&root, &peer).is_err());
    root = completed(3);
    agree(&root, &peer).unwrap();
}

#[test]
fn completion_wire_preserves_the_execution_abi() {
    let mut root = completed(1);
    root.timing.gpu_ns[0] = Some(1250);
    root.timing.wall_ns = 2345;
    root.timing.queued = true;
    root.timing.readiness = Some(super::super::ReadinessIntervals::decode(
        &[100u64, 110, 111, 200, 210, 215].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<_>>()
    ).unwrap());
    let bytes = completion(&root);
    let mut reader = Reader(&bytes);
    assert_eq!(reader.number().unwrap(), 3);
    assert_eq!(reader.number().unwrap(), 2);
    assert_eq!(timing(&mut reader).unwrap(), root.timing);
    assert_eq!(proposal_confidence(&mut reader, 4, 16).unwrap(), root.proposal_confidence);
    assert_eq!(speculative_survival(&mut reader, 4, 16).unwrap(), root.speculative_survival);
    let records = super::super::transport::decode_records(reader.0, Fence(3), 4, 32).unwrap();
    for (expected, actual) in root.records.iter().zip(records.iter()) {
        assert_eq!(expected.fields(), actual.fields());
    }
}

#[test]
fn speculative_survival_is_optional_and_validated_per_rank_without_numeric_consensus() {
    let mut root = completed(1);
    for record in root.records.iter_mut() {
        record.vector = Some(crate::execution::TokenVector {
            emitted_count: 1, offered_drafts: 3, accepted_drafts: 0, verification_width: 4,
            tokens: vec![-1; 16],
            ..Default::default()
        });
    }
    let mut values = vec![vec![-1.; 15]; 4];
    values[..4].fill(vec![0.75, 0.5, 0.25, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.]);
    root.speculative_survival = Some(values.clone());
    let mut peer = completed(1);
    peer.records = root.records.clone();
    assert!(agree(&root, &peer).is_err());
    peer.speculative_survival = Some(values.clone());
    peer.speculative_survival.as_mut().unwrap()[1][1] = 0.6;
    agree(&root, &peer).unwrap();
    assert_eq!(root.speculative_survival, Some(values.clone()));
    for (slot, depth, invalid) in [(0, 0, f32::NAN), (0, 0, 1.1), (0, 0, -0.1),
        (0, 1, 0.8), (0, 1, -1.), (0, 2, -1.), (0, 3, 0.1)] {
        peer.speculative_survival = Some(values.clone());
        peer.speculative_survival.as_mut().unwrap()[slot][depth] = invalid;
        assert!(agree(&root, &peer).is_err(), "slot {slot}, depth {depth}, value {invalid}");
    }
    let bytes = completion(&root);
    let mut reader = Reader(&bytes);
    reader.number().unwrap();
    reader.number().unwrap();
    timing(&mut reader).unwrap();
    proposal_confidence(&mut reader, 4, 16).unwrap();
    let offset = bytes.len() - reader.0.len();
    assert_eq!(speculative_survival(&mut reader, 4, 16).unwrap(), Some(values.clone()));
    for length in [0, 1, 7, 8, 9, 8 + 4 * 15 * 4 - 1] {
        assert!(speculative_survival(&mut Reader(&bytes[offset..offset + length]), 4, 16).is_err());
    }
}

#[test]
fn rank_timing_rejects_truncation_and_preserves_zero_duration() {
    for gpu in [None, Some(0), Some(731)] {
        let mut root = completed(1);
        root.timing.gpu_ns[0] = gpu;
        root.timing.wall_ns = 1234;
        let bytes = completion(&root);
        for length in 0..40 {
            assert!(timing(&mut Reader(&bytes[16..16 + length])).is_err());
        }
        assert_eq!(timing(&mut Reader(&bytes[16..])).unwrap(), root.timing);
    }
    let mut invalid = vec![];
    for value in [2, 0, 1234, 0] {
        number(&mut invalid, value);
    }
    assert!(timing(&mut Reader(&invalid)).is_err());
}

#[test]
fn rank_completion_requires_every_record() {
    let root = completed(1);
    let mut peer = completed(1);
    peer.records = vec![peer.records[0].clone(); 3].into();
    assert!(agree(&root, &peer).is_err());
}

#[test]
fn proposal_confidence_survives_rank_transport_without_numeric_consensus() {
    let mut root = completed(1);
    root.proposal_confidence = Some(vec![vec![0.5; 15]; 4]);
    let mut peer = completed(1);
    assert!(agree(&root, &peer).is_err());
    peer.proposal_confidence = root.proposal_confidence.clone();
    agree(&root, &peer).unwrap();
    peer.proposal_confidence.as_mut().unwrap()[3][2] = 0.6;
    agree(&root, &peer).unwrap();
    let bytes = completion(&root);
    let mut reader = Reader(&bytes);
    reader.number().unwrap();
    reader.number().unwrap();
    timing(&mut reader).unwrap();
    assert_eq!(proposal_confidence(&mut reader, 4, 16).unwrap(), root.proposal_confidence);
    assert_eq!(speculative_survival(&mut reader, 4, 16).unwrap(), root.speculative_survival);
    assert_eq!(reader.0.len(), 4 * 32 * 8);
}

#[test]
fn proposal_confidence_validates_each_rank_without_changing_root_values() {
    let mut root = completed(1);
    let mut peer = completed(1);
    root.proposal_confidence = Some(vec![vec![0.0; 15]; 4]);
    peer.proposal_confidence = root.proposal_confidence.clone();
    root.proposal_confidence.as_mut().unwrap()[1][2] = f32::from_bits(0x3f79148d);
    peer.proposal_confidence.as_mut().unwrap()[1][2] = f32::from_bits(0x3f79149e);
    agree(&root, &peer).unwrap();
    peer.proposal_confidence.as_mut().unwrap()[1][2] = 0.973;
    let authoritative = root.proposal_confidence.clone();
    agree(&root, &peer).unwrap();
    assert_eq!(root.proposal_confidence, authoritative);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.000001, 1.000001] {
        root.proposal_confidence = authoritative.clone();
        peer.proposal_confidence = authoritative.clone();
        root.proposal_confidence.as_mut().unwrap()[1][2] = invalid;
        assert!(agree(&root, &peer).is_err());
        root.proposal_confidence = authoritative.clone();
        peer.proposal_confidence.as_mut().unwrap()[1][2] = invalid;
        assert!(agree(&root, &peer).is_err());
    }
}

#[test]
fn rank_zero_confidence_is_authoritative_without_relaxing_request_agreement() {
    let mut root = completed(1);
    let mut peer = completed(1);
    root.proposal_confidence = Some(vec![vec![0.5; 15]; 4]);
    peer.proposal_confidence = root.proposal_confidence.clone();
    root.proposal_confidence.as_mut().unwrap()[2][2] = 0.51028365;
    peer.proposal_confidence.as_mut().unwrap()[2][2] = 0.5102996;
    let authoritative = root.proposal_confidence.clone();
    agree(&root, &peer).unwrap();
    assert_eq!(root.proposal_confidence, authoritative);
    peer.records[0].consumed_tokens += 1;
    assert!(agree(&root, &peer).is_err());
}

#[test]
fn speculative_process_schema_rejects_a_different_proposal_depth() {
    let mut root = crate::execution::tests::manifest();
    let graph = &mut root.graphs[0];
    graph.kind = crate::execution::GraphKind::Speculative;
    graph.token_capacity = 6;
    graph.packed_token_capacity = 8;
    graph.draft_tokens = 1;
    let mut peer = root.clone();
    assert_eq!(layout(&root), layout(&peer));
    peer.graphs[0].draft_tokens = 3;
    assert_ne!(layout(&root), layout(&peer), "different proposal contracts must fail before any rank launch");
}

#[test]
fn logprob_uploads_budget_count_and_prefix_wire_bytes_separately() {
    let manifest = super::super::tests::with_logprobs(crate::execution::MAX_LOGPROB_TOKEN_IDS);
    let measure = |uploads: &[Upload<'_>]| {
        let mut size = 0;
        wire::prepare_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, uploads, |_, bytes| {
            size += bytes.len();
            Ok(())
        })
        .unwrap();
        size
    };
    let empty = measure(&[]);
    let counts = [0u8; 16];
    assert_eq!(
        measure(&[Upload {
            buffer: "logprob_token_id_counts",
            offset: 0,
            bytes: &counts
        }]) - empty,
        16 + 24
    );
    for count in [1, 20, 21, 127, 128] {
        let ids: Vec<_> = (0..count as i32).flat_map(i32::to_ne_bytes).collect();
        let additional = measure(&[
            Upload {
                buffer: "logprob_token_id_counts",
                offset: 0,
                bytes: &counts,
            },
            Upload {
                buffer: "logprob_token_ids",
                offset: 0,
                bytes: &ids,
            },
        ]) - empty;
        assert_eq!(additional, 16 + 24 + 4 * count + 24);
        eprintln!(
            "C=4 N={count}: H2D={} remote_peer={additional}",
            16 + 4 * count
        );
    }
}

#[test]
fn two_frame_window_retains_preparing_and_unconsumed_completions() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.graphs[0].kind = crate::execution::GraphKind::Decode;
    let frame = |sequence| Pending {
        fence: Fence(sequence), graph: 0, requires_empty_queue: false, blocks_following: false, uploads: Vec::new(),
        dispatched: Instant::now(), committed: false, queued: sequence > 1,
        ready: vec![false; 3], completions: (0..4).map(|_| None).collect(),
        peer_output_digests: vec![Vec::new(); 3],
    };
    let mut pending = VecDeque::new();
    assert!(window_available(&pending, false, &manifest));
    pending.push_back(frame(1));
    assert!(!window_available(&pending, false, &manifest));
    for rank in 0..3 { ready_frame(&mut pending, rank, Fence(1), 0).unwrap(); }
    assert!(pending[0].ready.iter().all(|ready| *ready));
    pending[0].committed = true;
    assert!(window_available(&pending, false, &manifest));
    assert!(!window_available(&pending, true, &manifest));
    pending.push_back(frame(2));
    for rank in 0..3 { ready_frame(&mut pending, rank, Fence(2), 0).unwrap(); }
    pending[1].committed = true;
    assert!(!window_available(&pending, false, &manifest));
    for rank in 0..3 {
        assert!(completion_frame(&mut pending, rank, Fence(2), 0).is_err());
        let mut value = completed(1);
        value.graph_index = 0;
        value.fence = Fence(1);
        for record in value.records.iter_mut() { record.submission_sequence = 1; }
        completion_frame(&mut pending, rank, Fence(1), 0).unwrap().completions[rank + 1] = Some(value);
    }
    pending[0].completions[0] = Some(completed(1));
    assert!(!window_available(&pending, false, &manifest));
    pending.pop_front();
    assert!(window_available(&pending, false, &manifest));
    assert!(ready_frame(&mut pending, 0, Fence(2), 0).is_err());
    assert!(ready_frame(&mut pending, 0, Fence(3), 0).is_err());
    assert!(completion_frame(&mut pending, 0, Fence(1), 0).is_err());
    assert!(completion_frame(&mut pending, 0, Fence(2), 1).is_err());
    completion_frame(&mut pending, 0, Fence(2), 0).unwrap();
}

#[test]
fn rank_commit_identity_rejects_truncation_and_trailing_bytes() {
    let bytes = identity(Fence(7), 3);
    assert_eq!(read_identity(&bytes).unwrap(), (Fence(7), 3));
    assert!(read_identity(&bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert!(read_identity(&trailing).is_err());
}

#[test]
fn startup_tuning_rank_agreement_includes_producers_bindings_and_buffer_schemas() {
    let value = super::super::tests::tuning_manifest();
    let expected = layout(&value);
    let mut moved = value.clone();
    moved.tuning_graphs[0].handle += 32;
    assert_eq!(layout(&moved), expected);
    for mutation in 0..5 {
        let mut peer = value.clone();
        match mutation {
            0 => peer.tuning_graphs[0].name.push('x'),
            1 => peer.tuning_graphs[0].outputs[0].push('x'),
            2 => peer.tuning_graphs[0].status_buffer.push('x'),
            3 => peer.graphs[0].tuned_bindings[0].tuning_graph.push('x'),
            _ => peer.buffers.last_mut().unwrap().dtype = super::super::Dtype::Float32,
        }
        assert_ne!(layout(&peer), expected, "mutation {mutation}");
    }
}

#[test]
fn socket_completion_capacity_is_checked_before_rank_startup() {
    let mut manifest = crate::execution::tests::manifest();
    // With no peer outputs the legacy packet has no trailer, even at the exact limit.
    manifest.max_active = 1;
    let metadata = manifest.completion_fields() - manifest.completion_token_capacity;
    manifest.completion_token_capacity = (64 << 20) / 8 - 9 - metadata;
    validate_completion_packet(&manifest).unwrap();
    manifest.completion_token_capacity += 1;
    assert!(validate_completion_packet(&manifest).is_err());
    manifest.max_active = 64;
    manifest.completion_token_capacity = 65;
    validate_completion_packet(&manifest).unwrap();
    manifest.completion_token_capacity = 131072;
    assert!(validate_completion_packet(&manifest).unwrap_err().to_string().contains("packet capacity"));
    manifest.completion_token_capacity = 65536;
    validate_completion_packet(&manifest).unwrap();
    manifest.graphs[0].confidence_width = 1;
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "completion_speculative_survival".into(), address: 1, nbytes: 1,
        dtype: crate::execution::Dtype::Float32, shape: vec![2, 64, 65535], strides: vec![64 * 65535, 65535, 1],
    });
    assert!(validate_completion_packet(&manifest).is_err());
}

#[test]
fn socket_parallel_execution_rejects_persistent_workers() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.persistent_workers.push(crate::execution::PersistentWorkerDescriptor {
        worker_sm_count: 8,
        graph: "worker_loop".into(),
        handle: 0x99000,
        stop_flag_allocation: "worker_ctrl".into(),
        stop_flag_offset: 0,
        stop_flag_address: 0x2000_0000_0000,
        metrics_allocation: None,
        metrics_offset: 0,
        metrics_address: 0,
        metrics_count: 0,
        control: None,
    });
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let root_err = unsafe { TensorParallelExecutor::new(manifest.clone(), vec![root_stream]) }
        .err()
        .expect("TensorParallelExecutor::new must reject persistent workers");
    assert!(
        root_err.to_string().contains("single-rank"),
        "unexpected error: {root_err}"
    );
    let shutdown = unsafe { serve_rank(manifest, peer_stream, 1, 2) };
    assert!(shutdown.drained);
    let peer_err = shutdown
        .error
        .expect("serve_rank must reject persistent workers");
    assert!(
        peer_err.to_string().contains("single-rank"),
        "unexpected error: {peer_err}"
    );
}

#[test]
fn socket_parallel_execution_rejects_grammar_delivery() {
    let mut manifest = crate::execution::tests::manifest();
    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "grammar_proposal_mailbox".into(),
            row_mask_index_buffer: "grammar_row_mask_index".into(),
            masks_buffer: "grammar_masks".into(),
            ready_event: "grammar_ready".into(),
            max_packed_rows: 8,
            mask_words: 4,
            commit_token_capacity: 16,
            readiness_interval: None,
        },
        manifest.request_capacity(),
        manifest.completion_token_capacity,
    )
    .unwrap();
    manifest.grammar_delivery = Some(crate::grammar_delivery::Binding {
        controller,
        event: 0x1234,
    });
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let root_err = unsafe { TensorParallelExecutor::new(manifest.clone(), vec![root_stream]) }
        .err()
        .expect("TensorParallelExecutor::new must reject grammar_delivery");
    assert!(
        root_err.to_string().contains("single-rank"),
        "unexpected error: {root_err}"
    );
    let shutdown = unsafe { serve_rank(manifest, peer_stream, 1, 2) };
    assert!(shutdown.drained);
    let peer_err = shutdown
        .error
        .expect("serve_rank must reject grammar_delivery");
    assert!(
        peer_err.to_string().contains("single-rank"),
        "unexpected error: {peer_err}"
    );
}

#[test]
fn socket_parallel_execution_budgets_output_digest_trailer_and_allows_large_all_rank_outputs() {
    let mut manifest = crate::execution::tests::manifest();
    // Each all-rank output carries only a 40-byte (nbytes, blake2b-256) digest on COMPLETE,
    // so a 128 MiB all-rank output buffer easily fits inside the 64 MiB control packet.
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "video_out".into(),
        address: 0x2_0000_0000,
        nbytes: 128 * 1024 * 1024,
        dtype: Dtype::Uint8,
        shape: vec![4, 32 * 1024 * 1024],
        strides: vec![32 * 1024 * 1024, 1],
    });
    manifest.graphs[0].output_bindings.push(crate::execution::OutputReadback {
        buffer_name: "video_out".into(),
        rank_zero_only: false,
    });
    validate_completion_packet(&manifest).unwrap();

    // Verify exact per-graph digest trailer boundary (8-byte count + 40 bytes per binding):
    // size completion_records so room is 56 bytes (fits 1 digest trailer = 48 B, rejects 2 = 88 B).
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "extra_out".into(),
        address: 0x3_0000_0000,
        nbytes: 16,
        dtype: Dtype::Uint8,
        shape: vec![4, 4],
        strides: vec![4, 1],
    });
    let metadata = manifest.completion_fields() - manifest.completion_token_capacity;
    let req_cap = manifest.request_capacity();
    let fields = ((64 << 20) - 9 * 8 - 48) / (req_cap * 8);
    manifest.completion_token_capacity = fields - metadata;
    let comp = manifest
        .buffers
        .iter_mut()
        .find(|b| b.name == "completion_records")
        .unwrap();
    comp.address = 0x1_0000_0000;
    comp.shape = vec![2, req_cap, fields];
    comp.strides = vec![req_cap * fields, fields, 1];
    comp.nbytes = 2 * req_cap * fields * 8;
    // A second graph with one small binding must not add trailer bytes to graphs[0].
    let mut other = manifest.graphs[0].clone();
    other.name = "other_graph".into();
    other.handle += 0x100;
    other.output_bindings = vec![crate::execution::OutputReadback {
        buffer_name: "extra_out".into(),
        rank_zero_only: false,
    }];
    manifest.graphs.push(other);
    validate_completion_packet(&manifest).unwrap();
    manifest.graphs.pop();

    // Adding a second all-rank binding on graphs[0] requires 8 + 80 = 88 bytes > 56 bytes room.
    manifest.graphs[0].output_bindings.push(crate::execution::OutputReadback {
        buffer_name: "extra_out".into(),
        rank_zero_only: false,
    });
    assert!(validate_completion_packet(&manifest)
        .unwrap_err()
        .to_string()
        .contains("packet capacity"));
    // Marking the second binding rank_zero_only drops its digest from the peer trailer.
    manifest.graphs[0].output_bindings[1].rank_zero_only = true;
    validate_completion_packet(&manifest).unwrap();
    manifest.graphs[0].output_bindings[1].rank_zero_only = false;

    manifest.validate().unwrap();
    let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
    let root_err = unsafe { TensorParallelExecutor::new(manifest.clone(), vec![root_stream]) }
        .err()
        .expect("TensorParallelExecutor::new must reject a digest trailer beyond one packet");
    assert!(
        root_err.to_string().contains("packet capacity"),
        "unexpected error: {root_err}"
    );
    let shutdown = unsafe { serve_rank(manifest, peer_stream, 1, 2) };
    assert!(shutdown.drained);
    let peer_err = shutdown
        .error
        .expect("serve_rank must reject a digest trailer beyond one packet");
    assert!(
        peer_err.to_string().contains("packet capacity"),
        "unexpected error: {peer_err}"
    );
}

#[test]
fn receive_prepare_coalesces_split_uploads_across_64mib_packet_boundaries() {
    let mut manifest = super::super::tests::with_logprobs(crate::execution::MAX_LOGPROB_TOKEN_IDS);
    let large_len = (64 << 20) + 4096;
    let host_offset = manifest.input_frame_bytes;
    manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "engram_hashes".into(),
        address: 0x1_0000_0000,
        nbytes: large_len,
        dtype: Dtype::Int64,
        shape: vec![large_len / 8],
        strides: vec![1],
    });
    manifest.graphs[0].input_bindings.push(crate::execution::InputBinding {
        buffer_name: "engram_hashes".into(),
        host_offset,
        nbytes: large_len,
    });
    manifest.input_frame_bytes = host_offset + large_len;
    manifest.validate().unwrap();

    // Build a >64 MiB hash upload, followed by logprob gates/counts/ids (including two adjacent
    // full/partial rows of logprob_token_ids) so every boundary is exercised.
    let mut hashes = vec![0u8; large_len];
    for (i, chunk) in hashes.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&(i as i64).to_le_bytes());
    }
    let requested: Vec<u8> = [1i32, 1, 0, 0]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let counts: Vec<u8> = [crate::execution::MAX_LOGPROB_TOKEN_IDS as i32, 3, 0, 0]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let slot0_ids: Vec<u8> = (0..crate::execution::MAX_LOGPROB_TOKEN_IDS as i32)
        .flat_map(i32::to_ne_bytes)
        .collect();
    let slot1_ids: Vec<u8> = [10i32, 20, 30]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let uploads = [
        Upload { buffer: "engram_hashes", offset: 0, bytes: &hashes },
        Upload { buffer: "logprob_requested", offset: 0, bytes: &requested },
        Upload { buffer: "logprob_token_id_counts", offset: 0, bytes: &counts },
        Upload { buffer: "logprob_token_ids", offset: 0, bytes: &slot0_ids },
        Upload {
            buffer: "logprob_token_ids",
            offset: crate::execution::MAX_LOGPROB_TOKEN_IDS * 4,
            bytes: &slot1_ids,
        },
    ];

    let (client, server) = crate::execution::rank_stream::test_pair().unwrap();
    let mut tx = Channel::new(client).unwrap();
    let mut rx = Channel::new(server).unwrap();
    let rx_manifest = manifest.clone();
    let receiver = std::thread::spawn(move || {
        let (tag, bytes) = rx.wait(false).unwrap();
        receive_prepare(&mut rx, &rx_manifest, tag, bytes).unwrap()
    });
    let mut packet_count = 0usize;
    wire::prepare_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, &uploads, |tag, packet| {
        packet_count += 1;
        tx.send(tag, packet)
    })
    .unwrap();
    assert!(
        packet_count >= 2,
        "test must split uploads across multiple prepare packets"
    );

    let (fence, graph, requires_empty_queue, blocks_following, received) = receiver.join().unwrap();
    assert_eq!(
        (fence, graph, requires_empty_queue, blocks_following),
        (Fence(1), 0, false, false)
    );
    let received_hashes: Vec<_> = received
        .iter()
        .filter(|u| u.buffer == "engram_hashes")
        .collect();
    assert_eq!(
        received_hashes.len(),
        1,
        "split >64 MiB upload must coalesce into one contiguous entry"
    );
    assert_eq!(received_hashes[0].offset, 0);
    assert_eq!(received_hashes[0].bytes.len(), large_len);
    assert_eq!(received_hashes[0].bytes, hashes);

    let borrowed: Vec<_> = received
        .iter()
        .map(|u| Upload {
            buffer: &u.buffer,
            offset: u.offset,
            bytes: &u.bytes,
        })
        .collect();
    let mut storage = Vec::new();
    let resolved =
        crate::execution::transport::validate_uploads(&manifest, 0, &borrowed, &mut storage)
            .unwrap();
    assert_eq!(resolved.logprobs, 0b11);
    assert_eq!(
        resolved.logprob_token_ids[0].len(),
        crate::execution::MAX_LOGPROB_TOKEN_IDS
    );
    assert_eq!(resolved.logprob_token_ids[1], vec![10, 20, 30]);
}

#[test]
fn kv_migration_wire_encoding_roundtrips_and_rejects_malformed_payloads() {
    use crate::cache::PageId;

    let pairs = vec![(PageId(3), PageId(99)), (PageId(12), PageId(105))];
    for priority in [OffloadPriority::Background, OffloadPriority::Urgent] {
        let encoded = encode_kv_migration_request(&pairs, priority, Fence(42));
        let (dec_prio, dec_fence, dec_pairs) = decode_kv_migration_request(&encoded).unwrap();
        assert_eq!(dec_prio, priority);
        assert_eq!(dec_fence, Fence(42));
        assert_eq!(dec_pairs, pairs);
    }
    assert!(
        decode_kv_migration_request(&[9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_err()
    );

    let ok_bytes = encode_kv_migration_outcome(&KvMigrationOutcome::ok());
    let ok_dec = decode_kv_migration_outcome(1, &ok_bytes).unwrap();
    assert!(ok_dec.result.is_ok() && ok_dec.drained);

    let drained_bytes =
        encode_kv_migration_outcome(&KvMigrationOutcome::err(invalid("soft"), true));
    let drained_dec = decode_kv_migration_outcome(2, &drained_bytes).unwrap();
    assert!(drained_dec.drained);
    assert!(drained_dec.result.unwrap_err().to_string().contains("soft"));

    let undrained_bytes =
        encode_kv_migration_outcome(&KvMigrationOutcome::err(invalid("hard"), false));
    let undrained_dec = decode_kv_migration_outcome(3, &undrained_bytes).unwrap();
    assert!(!undrained_dec.drained);
    assert!(undrained_dec.result.unwrap_err().to_string().contains("hard"));

    assert!(decode_kv_migration_outcome(1, &[]).is_err());
    assert!(decode_kv_migration_outcome(1, &[0, 1]).is_err());
    assert!(decode_kv_migration_outcome(1, &[7]).is_err());
}

#[test]
fn speculative_agreement_applies_to_speculative_and_speculative_mixed_graphs() {
    let mut manifest = crate::execution::tests::manifest();
    manifest.graphs[0].kind = crate::execution::GraphKind::Decode;
    manifest.graphs[0].token_capacity = 1;
    assert!(!uses_speculative_agreement(&manifest.graphs[0]));

    manifest.graphs[0].kind = crate::execution::GraphKind::Mixed;
    manifest.graphs[0].token_capacity = 1;
    assert!(!uses_speculative_agreement(&manifest.graphs[0]));

    manifest.graphs[0].kind = crate::execution::GraphKind::Mixed;
    manifest.graphs[0].token_capacity = 4;
    assert!(uses_speculative_agreement(&manifest.graphs[0]));

    manifest.graphs[0].kind = crate::execution::GraphKind::Speculative;
    manifest.graphs[0].token_capacity = 1;
    assert!(uses_speculative_agreement(&manifest.graphs[0]));
}

mod coordinator_tests {
    use super::*;
    use crate::execution::watchdog::WedgeReason;
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    };

    fn test_coordinator<E: ParallelRankEngine>(
        local: E,
        peer_streams: impl IntoIterator<Item = RankStream>,
    ) -> ParallelCoordinator<E> {
        ParallelCoordinator {
            local,
            peers: peer_streams
                .into_iter()
                .map(|stream| Peer { channel: Channel::new(stream).unwrap() })
                .collect(),
            pending: VecDeque::with_capacity(2),
            migration: None,
            prepare_buf: Vec::new(),
            #[cfg(unix)]
            last_activity: Instant::now(),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        }
    }

    #[derive(Default)]
    struct FakeTrace {
        submitted: Mutex<Vec<Fence>>,
        migrated: Mutex<Vec<Vec<(crate::cache::PageId, crate::cache::PageId)>>>,
        migration_priorities: Mutex<Vec<OffloadPriority>>,
        migration_fences: Mutex<Vec<Fence>>,
        closed: AtomicBool,
        abandoned: Mutex<Option<String>>,
    }

    type SubmitHook = Box<dyn FnMut(Fence, usize) -> Result<()> + Send>;
    type CompleteHook = Box<dyn FnMut(Fence, usize) -> Result<FrameCompletion> + Send>;
    type ParkHook = Box<dyn FnMut() + Send>;
    type CloseHook = Box<dyn FnMut() -> Shutdown + Send>;
    type MigrateHook =
        Box<dyn FnMut(&[(crate::cache::PageId, crate::cache::PageId)]) -> Result<()> + Send>;
    type AsyncMigrationOutcomeHook = Box<dyn FnMut() -> Result<KvMigrationOutcome> + Send>;
    type RolloverHook = Box<dyn FnMut() -> Result<()> + Send>;

    struct FakeParallelEngine {
        manifest: ExecutionManifest,
        next_fence: u64,
        in_flight: VecDeque<(Fence, usize, bool)>,
        release_fence: Arc<AtomicU64>,
        trace: Arc<FakeTrace>,
        on_submit: Option<SubmitHook>,
        on_complete: Option<CompleteHook>,
        on_close: Option<CloseHook>,
        on_migrate: Option<MigrateHook>,
        async_migration_release: Option<Arc<AtomicBool>>,
        on_migration_complete: Option<AsyncMigrationOutcomeHook>,
        migration_in_flight: bool,
        needs_rollover: Arc<AtomicBool>,
        on_pause: Option<RolloverHook>,
        on_reset: Option<RolloverHook>,
        closed: bool,
    }

    impl FakeParallelEngine {
        fn new(manifest: ExecutionManifest, release_fence: Arc<AtomicU64>) -> (Self, Arc<FakeTrace>) {
            let trace = Arc::new(FakeTrace::default());
            (
                Self {
                    manifest,
                    next_fence: 1,
                    in_flight: VecDeque::new(),
                    release_fence,
                    trace: Arc::clone(&trace),
                    on_submit: None,
                    on_complete: None,
                    on_close: None,
                    on_migrate: None,
                    async_migration_release: None,
                    on_migration_complete: None,
                    migration_in_flight: false,
                    needs_rollover: Arc::new(AtomicBool::new(false)),
                    on_pause: None,
                    on_reset: None,
                    closed: false,
                },
                trace,
            )
        }
    }

    fn ok_completion(manifest: &ExecutionManifest, fence: Fence, graph: usize) -> FrameCompletion {
        let empty_vector = (manifest.completion_token_capacity > 0).then(|| {
            crate::execution::TokenVector {
                tokens: vec![-1; manifest.completion_token_capacity],
                ..Default::default()
            }
        });
        let mut records: Vec<CompletionRecord> = (0..manifest.request_capacity())
            .map(|_| CompletionRecord {
                vector: empty_vector.clone(),
                ..Default::default()
            })
            .collect();
        let active_vector = (manifest.completion_token_capacity > 0).then(|| {
            let mut tokens = vec![-1; manifest.completion_token_capacity];
            tokens[0] = 42;
            crate::execution::TokenVector {
                emitted_count: 1,
                tokens,
                ..Default::default()
            }
        });
        records[0] = CompletionRecord {
            generation: 1,
            submission_sequence: fence.0 as i64,
            consumed_tokens: 16 + fence.0 as i64,
            generated_tokens: fence.0 as i64,
            token_id: 42,
            status: 1,
            error_code: 0,
            reserved: 0,
            vector: active_vector,
        };
        FrameCompletion {
            fence,
            graph_index: graph,
            records: records.into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: Vec::new(),
            video_outputs: Vec::new(),
            timing: Default::default(),
        }
    }

    impl ParallelRankEngine for FakeParallelEngine {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn outstanding(&self) -> usize {
            self.in_flight.len()
        }
        fn park(&self) -> bool {
            // Hooks that simulate blocking inside CUDA park live behind interior mutability
            // in tests using on_park; here park() is a no-op unless wrapped.
            false
        }
        fn can_submit(&self, grammar: bool) -> bool {
            !self.closed
                && self.in_flight.len() < 2
                && !self.in_flight.iter().any(|&(_, _, blocks)| blocks)
                && (!grammar || self.in_flight.is_empty())
        }
        fn can_submit_step(
            &self,
            graph: usize,
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> bool {
            let Some(descriptor) = self.manifest.graphs.get(graph) else {
                return false;
            };
            let (requires_empty_queue, blocks_following) = protocol::effective_step_barriers(
                descriptor,
                requires_empty_queue,
                blocks_following,
            );
            let pending_matches_predecessor = protocol::pending_matches_predecessor(
                descriptor.kind,
                self.in_flight
                    .iter()
                    .map(|&(_, g, blocks)| (blocks, self.manifest.graphs[g].kind)),
            );
            let must_be_empty = protocol::step_requires_empty_queue(
                descriptor.kind,
                requires_empty_queue,
                blocks_following,
                pending_matches_predecessor,
            );
            !self.closed
                && self.in_flight.len() < 2
                && !self.in_flight.iter().any(|&(_, _, blocks)| blocks)
                && (!must_be_empty || self.in_flight.is_empty())
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }
        fn validate_submission_step(
            &mut self,
            graph: usize,
            _uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if graph >= self.manifest.graphs.len() {
                return Err(Error::execution(
                    crate::ExecutionError::Upload,
                    "graph index out of range",
                ));
            }
            if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
                return Ok(None);
            }
            Ok(Some(Fence(self.next_fence)))
        }
        fn submit_step(
            &mut self,
            graph: usize,
            _uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if graph >= self.manifest.graphs.len() {
                return Err(Error::execution(
                    crate::ExecutionError::Upload,
                    "graph index out of range",
                ));
            }
            if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
                return Ok(None);
            }
            let (_, blocks_following) = protocol::effective_step_barriers(
                &self.manifest.graphs[graph],
                requires_empty_queue,
                blocks_following,
            );
            let fence = Fence(self.next_fence);
            if let Some(hook) = &mut self.on_submit {
                hook(fence, graph)?;
            }
            self.next_fence += 1;
            self.in_flight.push_back((fence, graph, blocks_following));
            self.trace.submitted.lock().unwrap().push(fence);
            Ok(Some(fence))
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            let Some(&(fence, graph, _)) = self.in_flight.front() else {
                return Ok(None);
            };
            if self.release_fence.load(Ordering::Acquire) < fence.0 {
                return Ok(None);
            }
            self.in_flight.pop_front();
            if let Some(hook) = &mut self.on_complete {
                return hook(fence, graph).map(Some);
            }
            Ok(Some(ok_completion(&self.manifest, fence, graph)))
        }
        fn close(&mut self) -> Shutdown {
            self.closed = true;
            self.trace.closed.store(true, Ordering::Release);
            if let Some(hook) = &mut self.on_close {
                return hook();
            }
            Shutdown {
                drained: true,
                error: None,
            }
        }
        fn start_kv_migration(
            &mut self,
            pairs: &[(crate::cache::PageId, crate::cache::PageId)],
            priority: OffloadPriority,
            required_fence: Fence,
        ) -> Result<KvMigrationStart> {
            self.trace.migration_priorities.lock().unwrap().push(priority);
            self.trace.migration_fences.lock().unwrap().push(required_fence);
            if let Some(hook) = &mut self.on_migrate {
                hook(pairs)?;
            }
            self.trace.migrated.lock().unwrap().push(pairs.to_vec());
            if self.async_migration_release.is_some() {
                self.migration_in_flight = true;
                return Ok(KvMigrationStart::Pending);
            }
            Ok(KvMigrationStart::Completed)
        }
        fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
            if !self.migration_in_flight {
                return Ok(None);
            }
            let Some(release) = self.async_migration_release.as_ref() else {
                self.migration_in_flight = false;
                return Ok(Some(KvMigrationOutcome::ok()));
            };
            if !release.load(Ordering::Acquire) {
                return Ok(None);
            }
            self.migration_in_flight = false;
            if let Some(hook) = &mut self.on_migration_complete {
                return hook().map(Some);
            }
            Ok(Some(KvMigrationOutcome::ok()))
        }
        fn migration_in_flight(&self) -> bool {
            self.migration_in_flight
        }
        fn needs_collective_rollover(&self) -> bool {
            self.needs_rollover.load(Ordering::Acquire)
        }
        fn pause_collectives(&mut self) -> Result<()> {
            assert_eq!(self.in_flight.len(), 0, "pause_collectives must run while idle");
            if let Some(hook) = &mut self.on_pause {
                hook()?;
            }
            Ok(())
        }
        fn reset_collectives(&mut self) -> Result<()> {
            assert_eq!(self.in_flight.len(), 0, "reset_collectives must run while idle");
            if let Some(hook) = &mut self.on_reset {
                hook()?;
            }
            self.needs_rollover.store(false, Ordering::Release);
            Ok(())
        }
        fn abandon(&mut self, error: Error) -> Shutdown {
            self.closed = true;
            *self.trace.abandoned.lock().unwrap() = Some(error.to_string());
            Shutdown {
                drained: false,
                error: Some(error),
            }
        }
    }

    struct BlockingParkEngine {
        inner: FakeParallelEngine,
        park_gate: Option<Arc<Mutex<Option<ParkHook>>>>,
    }

    impl ParallelRankEngine for BlockingParkEngine {
        fn manifest(&self) -> &ExecutionManifest {
            self.inner.manifest()
        }
        fn outstanding(&self) -> usize {
            self.inner.outstanding()
        }
        fn park(&self) -> bool {
            if let Some(gate) = &self.park_gate
                && let Some(mut hook) = gate.lock().unwrap().take()
            {
                hook();
                return true;
            }
            false
        }
        fn can_submit(&self, grammar: bool) -> bool {
            self.inner.can_submit(grammar)
        }
        fn can_submit_step(
            &self,
            graph: usize,
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> bool {
            self.inner
                .can_submit_step(graph, requires_empty_queue, blocks_following)
        }
        fn next_fence(&self) -> Result<Fence> {
            self.inner.next_fence()
        }
        fn validate_submission_step(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            self.inner.validate_submission_step(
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
            self.inner
                .submit_step(graph, uploads, requires_empty_queue, blocks_following)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            self.inner.poll()
        }
        fn close(&mut self) -> Shutdown {
            self.inner.close()
        }
        fn abandon(&mut self, error: Error) -> Shutdown {
            self.inner.abandon(error)
        }
    }

    fn spawn_peer<E: ParallelRankEngine + Send + 'static>(
        mut engine: E,
        socket: RankStream,
        watchdog_state: Arc<WatchdogState>,
        timeout: Duration,
    ) -> std::thread::JoinHandle<Shutdown> {
        std::thread::spawn(move || {
            let mut channel = Channel::new(socket).unwrap();
            let mut leases = crate::offload::PeerGraphLeases::default();
            let result = serve_rank_loop(
                &mut engine,
                &mut channel,
                &mut leases,
                &watchdog_state,
                timeout,
                None,
            );
            if let Err(error) = &result {
                watchdog_state.begin_close();
                let _ = channel.nonblocking(false);
                let _ = channel.send(FAILED, error.to_string().as_bytes());
            }
            watchdog_state.begin_close();
            let shutdown = match result {
                Ok(()) => engine.close(),
                Err(error) => engine.abandon(error),
            };
            leases.clear();
            shutdown
        })
    }

    fn poll_until<E: ParallelRankEngine>(
        coord: &mut ParallelCoordinator<E>,
        timeout: Duration,
    ) -> Result<FrameCompletion> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(completion) = coord.poll()? {
                return Ok(completion);
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for parallel coordinator completion"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn parallel_coordinator_and_serve_rank_pipeline_with_blocking_cross_rank_barrier() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        // Blocking 3-rank barrier inside submit() proves rank zero dispatches COMMIT to every
        // peer before launching its own local collective; inverting the order deadlocks here.
        let commit_barrier = Arc::new(Barrier::new(3));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let b0 = Arc::clone(&commit_barrier);
        local.on_submit = Some(Box::new(move |_fence, _graph| {
            b0.wait();
            Ok(())
        }));

        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let b1 = Arc::clone(&commit_barrier);
        peer1.on_submit = Some(Box::new(move |_fence, _graph| {
            b1.wait();
            Ok(())
        }));

        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let b2 = Arc::clone(&commit_barrier);
        peer2.on_submit = Some(Box::new(move |_fence, _graph| {
            b2.wait();
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let watchdog_state = Arc::new(WatchdogState::new());
        let (wd_tx, wd_rx) = mpsc::channel();
        let watchdog = RankWedgeWatchdog::spawn(
            "test-parallel-wd",
            || false,
            Arc::clone(&watchdog_state),
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_millis(5),
            move |reason| {
                let _ = wd_tx.send(reason);
            },
        )
        .unwrap();

        let mut coord = test_coordinator(local, [root1, root2]);
        coord.watchdog_state = watchdog_state;
        coord.watchdog = Some(watchdog);

        // Submit frame 1, drive READY -> COMMIT -> barrier-synchronized submit on all 3 ranks.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        // Pipeline frame 2 while frame 1 is still in flight.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[1].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.outstanding(), 2);

        release.store(1, Ordering::Release);
        let c1 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c1.fence, Fence(1));
        assert_eq!(coord.outstanding(), 1);

        // Release frame 2 and let close() drain both pending work and peer sockets cleanly.
        release.store(2, Ordering::Release);
        let shutdown = coord.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        assert!(wd_rx.try_recv().is_err());

        let peer1_shutdown = peer1_handle.join().unwrap();
        let peer2_shutdown = peer2_handle.join().unwrap();
        assert!(peer1_shutdown.drained && peer1_shutdown.error.is_none());
        assert!(peer2_shutdown.drained && peer2_shutdown.error.is_none());
        assert_eq!(*local_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
        assert_eq!(*peer1_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
        assert_eq!(*peer2_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2)]);
        assert!(local_trace.closed.load(Ordering::Acquire));
        assert!(peer1_trace.closed.load(Ordering::Acquire));
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }

    #[test]
    fn poisoned_close_with_empty_pending_drains_idle_peers_and_withholds_release() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let m2 = manifest.clone();
        peer2.on_complete = Some(Box::new(move |fence, graph| {
            let mut c = ok_completion(&m2, fence, graph);
            c.records[0].consumed_tokens += 99;
            Ok(c)
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1, root2]);

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let err = poll_until(&mut coord, Duration::from_secs(5))
            .expect_err("disagreeing rank 2 record must poison coordinator");
        assert!(err.to_string().contains("rank 2:"), "unexpected error: {err}");
        assert_eq!(coord.outstanding(), 0);

        // With pending empty and poison set, close() must still DRAIN both idle peers so their
        // local streams synchronize, while abandoning local and withholding RELEASE.
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("rank 2:")),
            "expected preserved agreement error, got {shutdown:?}"
        );
        assert!(!local_trace.closed.load(Ordering::Acquire));
        assert!(local_trace.abandoned.lock().unwrap().is_some());

        let peer1_shutdown = peer1_handle.join().unwrap();
        let peer2_shutdown = peer2_handle.join().unwrap();
        assert!(
            peer1_trace.closed.load(Ordering::Acquire),
            "idle peer 1 must drain local streams on poisoned close"
        );
        assert!(
            peer2_trace.closed.load(Ordering::Acquire),
            "idle peer 2 must drain local streams on poisoned close"
        );
        assert!(
            !peer1_shutdown.drained && !peer2_shutdown.drained,
            "RELEASE must not be sent on poisoned close so peers retain IPC ownership"
        );
    }

    #[test]
    fn poisoned_close_with_empty_pending_still_drains_healthy_peer_when_sibling_disconnected() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, dead_peer_sock) = crate::execution::rank_stream::test_pair().unwrap();
        drop(dead_peer_sock);
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root2, root1]);
        coord.poison = Some(invalid("prior agreement failure"));

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("prior agreement failure"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());

        let peer1_shutdown = peer1_handle.join().unwrap();
        assert!(
            peer1_trace.closed.load(Ordering::Acquire),
            "healthy idle sibling must still receive DRAIN even when peer 0 socket is dead"
        );
        assert!(!peer1_shutdown.drained);
    }

    #[test]
    fn poisoned_close_with_nonempty_pending_does_not_drain_or_release_peers() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle =
            spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1]);

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        // Poison while frame 1 is still uncompleted in pending.
        coord.poison = Some(invalid("injected mid-flight poison"));
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("injected mid-flight poison"))
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!local_trace.closed.load(Ordering::Acquire));

        let peer1_shutdown = peer1_handle.join().unwrap();
        assert!(!peer1_shutdown.drained);
        assert!(
            !peer1_trace.closed.load(Ordering::Acquire),
            "poisoned close with in-flight frames must not send DRAIN to peers"
        );
    }

    #[test]
    fn parallel_coordinator_and_serve_rank_watchdogs_detect_stalls_and_stay_silent_when_idle() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));

        // 1. Peer watchdog stays silent while idle in channel.wait(true), then fires
        //    CoordinatorStalled when serve_rank_loop wedges inside executor.park().
        let park_release = Arc::new(Barrier::new(2));
        let park_entered = Arc::new(Barrier::new(2));
        let (peer_inner, _peer_trace) =
            FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let pe = Arc::clone(&park_entered);
        let pr = Arc::clone(&park_release);
        let peer_engine = BlockingParkEngine {
            inner: peer_inner,
            park_gate: Some(Arc::new(Mutex::new(Some(Box::new(move || {
                pe.wait();
                pr.wait();
            }))))),
        };

        let (root_sock, peer_sock) = crate::execution::rank_stream::test_pair().unwrap();
        let peer_wd_state = Arc::new(WatchdogState::new());
        let (peer_wd_tx, peer_wd_rx) = mpsc::channel();
        let peer_wd = RankWedgeWatchdog::spawn(
            "test-peer-wd",
            || false,
            Arc::clone(&peer_wd_state),
            Duration::from_millis(40),
            Duration::from_secs(5),
            Duration::from_millis(5),
            move |reason| {
                let _ = peer_wd_tx.send(reason);
            },
        )
        .unwrap();
        let peer_handle = spawn_peer(
            peer_engine,
            peer_sock,
            Arc::clone(&peer_wd_state),
            Duration::from_secs(5),
        );

        let coord_wd_state = Arc::new(WatchdogState::new());
        let (coord_wd_tx, coord_wd_rx) = mpsc::channel();
        let coord_wd = RankWedgeWatchdog::spawn(
            "test-coord-wd",
            || false,
            Arc::clone(&coord_wd_state),
            Duration::from_millis(40),
            Duration::from_secs(5),
            Duration::from_millis(5),
            move |reason| {
                let _ = coord_wd_tx.send(reason);
            },
        )
        .unwrap();
        let (mut local, _local_trace) =
            FakeParallelEngine::new(manifest, Arc::clone(&release));
        let close_entered = Arc::new(Barrier::new(2));
        let close_release = Arc::new(Barrier::new(2));
        let ce = Arc::clone(&close_entered);
        let cr = Arc::clone(&close_release);
        local.on_close = Some(Box::new(move || {
            ce.wait();
            cr.wait();
            Shutdown {
                drained: true,
                error: None,
            }
        }));

        let mut coord = test_coordinator(local, [root_sock]);
        coord.watchdog_state = coord_wd_state;
        coord.watchdog = Some(coord_wd);

        // Both watchdogs must remain completely silent while idle past stall_timeout.
        std::thread::sleep(Duration::from_millis(75));
        assert!(peer_wd_rx.try_recv().is_err(), "idle peer watchdog must not fire");
        assert!(coord_wd_rx.try_recv().is_err(), "idle coordinator watchdog must not fire");

        // Submit frame 1 -> peer commits and wedges inside park().
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        park_entered.wait();
        let peer_reason = peer_wd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("peer watchdog must detect serve_rank wedged in executor.park()");
        assert!(
            matches!(peer_reason, WedgeReason::CoordinatorStalled { .. }),
            "unexpected peer wedge reason: {peer_reason:?}"
        );
        // Coordinator watchdog also fires while frame 1 stays stalled with no progress.
        let coord_reason = coord_wd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("coordinator watchdog must detect stalled in-flight frame");
        assert!(
            matches!(coord_reason, WedgeReason::CoordinatorStalled { .. }),
            "unexpected coordinator wedge reason: {coord_reason:?}"
        );

        // Unblock peer park, complete frame 1, and verify CloseStalled fires when close() wedges.
        park_release.wait();
        drop(peer_wd);
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));

        drop(coord.watchdog.take());
        coord.watchdog_state = Arc::new(WatchdogState::new());
        let (close_wd_tx, close_wd_rx) = mpsc::channel();
        coord.watchdog = Some(
            RankWedgeWatchdog::spawn(
                "test-close-wd",
                || false,
                Arc::clone(&coord.watchdog_state),
                Duration::from_millis(40),
                Duration::from_secs(5),
                Duration::from_millis(5),
                move |reason| {
                    let _ = close_wd_tx.send(reason);
                },
            )
            .unwrap(),
        );
        let closer = std::thread::spawn(move || coord.close());
        close_entered.wait();
        let close_reason = close_wd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("coordinator watchdog must detect stalled close()");
        assert!(
            matches!(close_reason, WedgeReason::CloseStalled { .. }),
            "unexpected close wedge reason: {close_reason:?}"
        );
        close_release.wait();
        let shutdown = closer.join().unwrap();
        assert!(shutdown.drained);
        assert!(peer_handle.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_migrate_kv_pages_runs_across_socket_peers_and_propagates_errors() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let (local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1]);

        let batch = vec![(PageId(0), PageId(32)), (PageId(3), PageId(33))];
        coord.migrate_kv_pages(&batch).unwrap();
        assert_eq!(*local_trace.migrated.lock().unwrap(), vec![batch.clone()]);
        assert_eq!(*peer1_trace.migrated.lock().unwrap(), vec![batch.clone()]);

        // Overlapping migration while a frame is in flight succeeds without blocking the frame.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        coord.migrate_kv_pages(&batch).unwrap();
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.close().drained);
        assert!(peer1_handle.join().unwrap().drained);

        // Synchronous migrate_kv_pages helper propagates peer failure and poisons the coordinator.
        let (local2, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer2, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer2.on_migrate = Some(Box::new(|_| Err(invalid("socket peer KV migration failed"))));
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord2 = test_coordinator(local2, [root2]);
        let err = coord2.migrate_kv_pages(&batch).unwrap_err();
        assert!(err.to_string().contains("socket peer KV migration failed"), "{err}");
        assert!(!coord2.close().drained);
        // Peer returned a drained migration rejection (stream never launched), so the peer
        // itself stayed clean and exits on close/EOF without wedging.
        let _ = peer2_handle.join().unwrap();
    }

    #[test]
    fn parallel_coordinator_overlaps_async_kv_migration_with_in_flight_frames_and_barrier() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));
        let commit_barrier = Arc::new(Barrier::new(3));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));
        let b0 = Arc::clone(&commit_barrier);
        local.on_submit = Some(Box::new(move |_, _| {
            b0.wait();
            Ok(())
        }));

        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release));
        let b1 = Arc::clone(&commit_barrier);
        peer1.on_submit = Some(Box::new(move |_, _| {
            b1.wait();
            Ok(())
        }));

        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer2.async_migration_release = Some(Arc::clone(&mig_release));
        let b2 = Arc::clone(&commit_barrier);
        peer2.on_submit = Some(Box::new(move |_, _| {
            b2.wait();
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let h2 = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1, root2]);

        // 1. Submit Frame 1 (barrier proves peer COMMIT precedes rank-zero local submit).
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while coord.local.outstanding() == 0 {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline, "timed out waiting for frame 1 commit");
            std::thread::sleep(Duration::from_millis(1));
        }

        // 2. Start non-blocking KV migration while Frame 1 is in flight.
        let batch = vec![(PageId(4), PageId(40)), (PageId(5), PageId(41))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Background, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );
        assert!(coord.poll_kv_migration().unwrap().is_none());

        // 3. Reject overlapping migration without poisoning.
        let dup_err = coord
            .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
            .unwrap_err();
        assert!(dup_err.to_string().contains("already in flight"), "{dup_err}");
        assert!(coord.poison.is_none());

        // 4. Complete Frame 1 and submit+complete Frame 2 while migration stays in flight.
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.poll_kv_migration().unwrap().is_none());

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        release.store(2, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(2));
        assert!(coord.poll_kv_migration().unwrap().is_none());

        // 5. Release async migration and verify completion and forwarded priority/fence across all ranks.
        mig_release.store(true, Ordering::Release);
        let mig_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(outcome) = coord.poll_kv_migration().unwrap() {
                assert!(outcome.result.is_ok(), "{:?}", outcome.result);
                assert!(outcome.drained);
                break;
            }
            assert!(Instant::now() < mig_deadline, "timed out waiting for async KV migration");
            std::thread::sleep(Duration::from_millis(1));
        }

        for trace in [&local_trace, &peer1_trace, &peer2_trace] {
            assert_eq!(*trace.migrated.lock().unwrap(), vec![batch.clone()]);
            assert_eq!(*trace.migration_priorities.lock().unwrap(), vec![OffloadPriority::Background]);
            assert_eq!(*trace.migration_fences.lock().unwrap(), vec![Fence(0)]);
        }

        assert!(coord.close().drained);
        assert!(h1.join().unwrap().drained);
        assert!(h2.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_recoverable_drained_peer_migration_failure_does_not_poison() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(true));

        let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));
        let (mut peer1, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release));
        peer1.on_migration_complete = Some(Box::new(|| {
            Ok(KvMigrationOutcome::err(invalid("transient copy error"), true))
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);

        let batch = vec![(PageId(0), PageId(16))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        let outcome = loop {
            if let Some(outcome) = coord.poll_kv_migration().unwrap() {
                break outcome;
            }
            assert!(Instant::now() < deadline, "timed out waiting for drained error outcome");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert!(outcome.drained);
        assert!(outcome.result.unwrap_err().to_string().contains("transient copy error"));
        assert!(coord.poison.is_none());

        // Subsequent graph execution and clean close continue normally.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.close().drained);
        assert!(h1.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_undrained_peer_migration_failure_drains_frames_and_poisons() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));

        let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));
        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release));
        peer1.on_migration_complete = Some(Box::new(|| {
            Ok(KvMigrationOutcome::err(invalid("undrained peer copy fault"), false))
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);

        // Submit Frame 1 and wait until committed on both ranks.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while coord.local.outstanding() == 0 {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline, "timed out waiting for frame 1 commit");
            std::thread::sleep(Duration::from_millis(1));
        }

        // Start migration while Frame 1 is in flight, then fail migration undrained.
        let batch = vec![(PageId(0), PageId(16))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );
        mig_release.store(true, Ordering::Release);
        // Release Frame 1 shortly after so peer can drain Frame 1 before abandoning.
        let rel_clone = Arc::clone(&release);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            rel_clone.store(1, Ordering::Release);
        });

        let poll_deadline = Instant::now() + Duration::from_secs(5);
        let saw_error = loop {
            match coord.poll_kv_migration() {
                Ok(Some(KvMigrationOutcome {
                    result: Err(error),
                    drained: false,
                })) => break error,
                Err(error) => break error,
                Ok(None) => {}
                Ok(Some(other)) => panic!("unexpected undrained migration outcome: {other:?}"),
            }
            assert!(Instant::now() < poll_deadline, "timed out waiting for undrained failure");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert!(
            saw_error.to_string().contains("undrained peer copy fault"),
            "{saw_error}"
        );
        assert!(coord.poison.is_some());
        assert!(!coord.close().drained);
        let peer_shutdown = h1.join().unwrap();
        assert!(!peer_shutdown.drained);
        // Peer drained Frame 1 before exiting.
        assert_eq!(*peer1_trace.submitted.lock().unwrap(), vec![Fence(1)]);
    }

    #[test]
    fn parallel_coordinator_close_drains_in_flight_migration_and_frames() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));

        let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));
        let (mut peer1, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let batch = vec![(PageId(2), PageId(20))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Background, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );

        let rel_frame = Arc::clone(&release);
        let rel_mig = Arc::clone(&mig_release);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            rel_frame.store(1, Ordering::Release);
            std::thread::sleep(Duration::from_millis(20));
            rel_mig.store(true, Ordering::Release);
        });

        let shutdown = coord.close();
        assert!(shutdown.drained, "{:?}", shutdown.error);
        assert!(shutdown.error.is_none(), "{:?}", shutdown.error);
        assert!(h1.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_migration_timeout_poisons_and_errors() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release_local = Arc::new(AtomicBool::new(true));
        let mig_release_peer = Arc::new(AtomicBool::new(false));

        let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release_local));
        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release_peer));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);
        coord.timeout = Duration::from_millis(80);

        let batch = vec![(PageId(0), PageId(16))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        let err = loop {
            match coord.poll_kv_migration() {
                Err(err) => break err,
                Ok(None) => {}
                Ok(Some(other)) => panic!("expected timeout, got {other:?}"),
            }
            assert!(Instant::now() < deadline, "expected migration timeout");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(err.to_string().contains("deadline expired"), "{err}");
        assert!(coord.poison.is_some());
        // Release the surviving peer's migration during `close()` so it emits its trailing
        // `MIGRATED_KV` before calling `executor.close()` and sending `DRAINED`; `drain_peers_on_close`
        // must consume that trailing `MIGRATED_KV` rather than aborting peer drain prematurely.
        let rel_peer = Arc::clone(&mig_release_peer);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            rel_peer.store(true, Ordering::Release);
        });
        assert!(!coord.close().drained);
        releaser.join().unwrap();
        let peer_shutdown = h1.join().unwrap();
        assert_eq!(*peer1_trace.migrated.lock().unwrap(), vec![batch]);
        assert!(
            peer1_trace.closed.load(Ordering::Acquire),
            "surviving peer must drain its migration and call executor.close() during DRAIN"
        );
        // Coordinator withheld RELEASE because it was poisoned, preserving FailureRetainsOwnership.
        assert!(!peer_shutdown.drained);
    }

    #[test]
    fn peer_undrained_migration_failure_after_ready_resolves_commit_and_drains_without_stranding() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));
        let (mut peer, peer_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        peer.async_migration_release = Some(Arc::clone(&mig_release));
        peer.on_migration_complete = Some(Box::new(|| {
            Ok(KvMigrationOutcome::err(invalid("undrained peer copy fault"), false))
        }));

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let handle = spawn_peer(
            peer,
            peer_stream,
            Arc::new(WatchdogState::new()),
            Duration::from_secs(5),
        );
        let mut coord_chan = Channel::new(root_stream).unwrap();

        // 1. Send PREPARE(1) and wait for READY(1).
        let mut prepare_buf = Vec::new();
        wire::prepare_into(&mut prepare_buf, &manifest, Fence(1), 0, false, false, &[], |t, b| {
            coord_chan.send(t, b)
        })
        .unwrap();
        let ready = coord_chan.receive(READY).unwrap();
        assert_eq!(read_identity(&ready).unwrap(), (Fence(1), 0));

        // 2. Start migration and fail it undrained while READY(1) is already sent.
        let batch = vec![(PageId(0), PageId(16))];
        let payload = encode_kv_migration_request(&batch, OffloadPriority::Urgent, Fence(0));
        coord_chan.send(MIGRATE_KV, &payload).unwrap();
        mig_release.store(true, Ordering::Release);
        let reply = coord_chan.receive(MIGRATED_KV).unwrap();
        let outcome = decode_kv_migration_outcome(1, &reply).unwrap();
        assert!(!outcome.drained);
        assert!(
            outcome
                .result
                .unwrap_err()
                .to_string()
                .contains("undrained peer copy fault")
        );

        // Peer must NOT exit before COMMIT(1) resolves the already-READY collective.
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !handle.is_finished(),
            "peer must wait for COMMIT or DRAIN/EOF after sending READY before exiting"
        );

        // 3. Coordinator already committed Frame 1; peer must launch, drain, and report COMPLETE(1).
        coord_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();
        release.store(1, Ordering::Release);
        let _complete = coord_chan.receive(COMPLETE).unwrap();

        let shutdown = handle.join().unwrap();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("undrained peer copy fault")),
            "{:?}",
            shutdown.error
        );
        assert_eq!(*peer_trace.submitted.lock().unwrap(), vec![Fence(1)]);
    }

    #[test]
    fn peer_undrained_migration_failure_after_ready_drops_frame_on_drain_and_eof() {
        use crate::cache::PageId;

        for send_drain in [true, false] {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_release = Arc::new(AtomicBool::new(false));
            let (mut peer, peer_trace) =
                FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            peer.async_migration_release = Some(Arc::clone(&mig_release));
            peer.on_migration_complete = Some(Box::new(|| {
                Ok(KvMigrationOutcome::err(invalid("undrained peer copy fault"), false))
            }));

            let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(
                peer,
                peer_stream,
                Arc::new(WatchdogState::new()),
                Duration::from_secs(5),
            );
            let mut coord_chan = Channel::new(root_stream).unwrap();

            // Submit Frame 1 so it stays in flight on GPU, then PREPARE(2) -> READY(2).
            let mut prepare_buf = Vec::new();
            wire::prepare_into(&mut prepare_buf, &manifest, Fence(1), 0, false, false, &[], |t, b| {
                coord_chan.send(t, b)
            })
            .unwrap();
            assert_eq!(read_identity(&coord_chan.receive(READY).unwrap()).unwrap(), (Fence(1), 0));
            coord_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();

            wire::prepare_into(&mut prepare_buf, &manifest, Fence(2), 0, false, false, &[], |t, b| {
                coord_chan.send(t, b)
            })
            .unwrap();
            assert_eq!(read_identity(&coord_chan.receive(READY).unwrap()).unwrap(), (Fence(2), 0));

            // Fail migration undrained while Frame 1 is in flight and Frame 2 is READY.
            let batch = vec![(PageId(1), PageId(17))];
            let payload = encode_kv_migration_request(&batch, OffloadPriority::Urgent, Fence(0));
            coord_chan.send(MIGRATE_KV, &payload).unwrap();
            mig_release.store(true, Ordering::Release);
            let outcome = decode_kv_migration_outcome(1, &coord_chan.receive(MIGRATED_KV).unwrap())
                .unwrap();
            assert!(!outcome.drained);

            // Coordinator aborts before committing Frame 2 (either via DRAIN or socket EOF).
            if send_drain {
                coord_chan.send(DRAIN, &[]).unwrap();
            } else {
                drop(coord_chan);
            }
            std::thread::sleep(Duration::from_millis(15));
            release.store(1, Ordering::Release);

            let shutdown = handle.join().unwrap();
            assert!(!shutdown.drained);
            assert!(
                shutdown
                    .error
                    .as_ref()
                    .is_some_and(|e| e.to_string().contains("undrained peer copy fault")),
                "send_drain={send_drain}: {:?}",
                shutdown.error
            );
            // Frame 1 was submitted and drained; uncommitted Frame 2 was dropped cleanly.
            assert_eq!(*peer_trace.submitted.lock().unwrap(), vec![Fence(1)]);
        }
    }

    #[test]
    fn peer_migration_timeout_after_ready_resolves_commit_without_stranding() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));
        let (mut peer, peer_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        peer.async_migration_release = Some(Arc::clone(&mig_release));

        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let handle = spawn_peer(
            peer,
            peer_stream,
            Arc::new(WatchdogState::new()),
            Duration::from_millis(120),
        );
        let mut coord_chan = Channel::new(root_stream).unwrap();

        // Start a stalling migration first so its deadline expires before PREPARE(1)'s prepared_at.
        let batch = vec![(PageId(0), PageId(16))];
        let payload = encode_kv_migration_request(&batch, OffloadPriority::Urgent, Fence(0));
        coord_chan.send(MIGRATE_KV, &payload).unwrap();
        std::thread::sleep(Duration::from_millis(50));

        let mut prepare_buf = Vec::new();
        wire::prepare_into(&mut prepare_buf, &manifest, Fence(1), 0, false, false, &[], |t, b| {
            coord_chan.send(t, b)
        })
        .unwrap();
        assert_eq!(read_identity(&coord_chan.receive(READY).unwrap()).unwrap(), (Fence(1), 0));

        // Peer migration deadline expires; peer emits MIGRATED_KV(ERR_UNDRAINED) and stays alive
        // awaiting COMMIT(1) instead of stranding the collective.
        let reply = coord_chan.receive(MIGRATED_KV).unwrap();
        let outcome = decode_kv_migration_outcome(1, &reply).unwrap();
        assert!(!outcome.drained);
        assert!(
            outcome
                .result
                .unwrap_err()
                .to_string()
                .contains("deadline expired")
        );
        assert!(
            !handle.is_finished(),
            "peer must not exit on migration timeout while READY frame is unresolved"
        );

        coord_chan.send(COMMIT, &identity(Fence(1), 0)).unwrap();
        release.store(1, Ordering::Release);
        let _complete = coord_chan.receive(COMPLETE).unwrap();

        let shutdown = handle.join().unwrap();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("deadline expired")),
            "{:?}",
            shutdown.error
        );
        assert_eq!(*peer_trace.submitted.lock().unwrap(), vec![Fence(1)]);
    }

    #[test]
    fn coordinator_undrained_migration_reply_poisons_before_committing_ready_frame() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));
        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));

        let (root1, peer1_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, peer2_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let mut p1 = Channel::new(peer1_stream).unwrap();
        let mut p2 = Channel::new(peer2_stream).unwrap();
        let mut coord = test_coordinator(local, [root1, root2]);

        let batch = vec![(PageId(0), PageId(16))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );
        let _ = p1.receive(MIGRATE_KV).unwrap();
        let _ = p2.receive(MIGRATE_KV).unwrap();

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let _ = p1.receive(PREPARE).unwrap();
        let _ = p2.receive(PREPARE).unwrap();

        // Both peers report READY(1), and peer 2 also reports an undrained migration error before
        // coordinator calls poll(). Coordinator must poison immediately and MUST NOT commit Frame 1.
        p1.send(READY, &identity(Fence(1), 0)).unwrap();
        p2.send(READY, &identity(Fence(1), 0)).unwrap();
        let err_reply = encode_kv_migration_outcome(&KvMigrationOutcome::err(
            invalid("rank 2 undrained copy fault"),
            false,
        ));
        p2.send(MIGRATED_KV, &err_reply).unwrap();

        let err = coord
            .poll()
            .expect_err("coordinator must poison before committing READY frame after undrained migration reply");
        assert!(err.to_string().contains("rank 2 undrained copy fault"), "{err}");
        assert!(coord.poison.is_some());
        assert!(
            local_trace.submitted.lock().unwrap().is_empty(),
            "coordinator must not launch local collective after undrained migration failure"
        );
        for peer in [&mut p1, &mut p2] {
            peer.nonblocking(true).unwrap();
            assert!(
                peer.poll().unwrap().is_none(),
                "coordinator must not send COMMIT after observing MIGRATED_KV(ERR_UNDRAINED)"
            );
        }
        assert!(
            coord.submit(0, &[], false).is_err(),
            "coordinator must reject further submissions after undrained migration failure"
        );
        assert!(!coord.close().drained);
    }

    #[test]
    fn coordinator_undrained_migration_poisons_immediately_while_other_ranks_migrate() {
        use crate::cache::PageId;

        // Case 1: Peer 1 fails undrained while local rank 0 and peer 2 are still migrating.
        {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_slow = Arc::new(AtomicBool::new(false));
            let mig_fail = Arc::new(AtomicBool::new(true));

            let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            local.async_migration_release = Some(Arc::clone(&mig_slow));
            let (mut peer1, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            peer1.async_migration_release = Some(Arc::clone(&mig_fail));
            peer1.on_migration_complete = Some(Box::new(|| {
                Ok(KvMigrationOutcome::err(invalid("peer1 undrained fault"), false))
            }));
            let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
            peer2.async_migration_release = Some(Arc::clone(&mig_slow));

            let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
            let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
            let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let h2 = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut coord = test_coordinator(local, [root1, root2]);

            let batch = vec![(PageId(0), PageId(16))];
            assert_eq!(
                coord
                    .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                    .unwrap(),
                KvMigrationStart::Pending
            );

            let deadline = Instant::now() + Duration::from_secs(2);
            let err = loop {
                match coord.poll_kv_migration() {
                    Err(err) => break err,
                    Ok(None) => {}
                    Ok(Some(other)) => panic!("expected immediate poison error, got {other:?}"),
                }
                assert!(Instant::now() < deadline, "timed out waiting for immediate poison");
                std::thread::sleep(Duration::from_millis(1));
            };
            assert!(err.to_string().contains("peer1 undrained fault"), "{err}");
            assert!(coord.poison.is_some());
            assert!(
                coord.submit(0, &[], false).is_err(),
                "submit must be rejected immediately after peer undrained migration failure"
            );

            // Release healthy peer 2 during close() to verify drain_peers_on_close consumes
            // peer 2's trailing MIGRATED_KV and lets peer 2 call executor.close() even though
            // peer 1 already exited.
            let rel_slow = Arc::clone(&mig_slow);
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                rel_slow.store(true, Ordering::Release);
            });
            assert!(!coord.close().drained);
            releaser.join().unwrap();
            assert!(!h1.join().unwrap().drained);
            let _ = h2.join().unwrap();
            assert!(
                peer2_trace.closed.load(Ordering::Acquire),
                "healthy peer 2 must drain its migration and call close() during poisoned close"
            );
        }

        // Case 2: Local rank 0 fails undrained while peer 1 is still migrating.
        {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_local = Arc::new(AtomicBool::new(true));
            let mig_peer = Arc::new(AtomicBool::new(false));

            let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            local.async_migration_release = Some(Arc::clone(&mig_local));
            local.on_migration_complete = Some(Box::new(|| {
                Ok(KvMigrationOutcome::err(invalid("local undrained fault"), false))
            }));
            let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
            peer1.async_migration_release = Some(Arc::clone(&mig_peer));

            let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
            let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut coord = test_coordinator(local, [root1]);

            let batch = vec![(PageId(0), PageId(16))];
            assert_eq!(
                coord
                    .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                    .unwrap(),
                KvMigrationStart::Pending
            );
            let err = coord.poll_kv_migration().unwrap_err();
            assert!(err.to_string().contains("local undrained fault"), "{err}");
            assert!(coord.poison.is_some());
            assert!(coord.submit(0, &[], false).is_err());

            let rel_peer = Arc::clone(&mig_peer);
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                rel_peer.store(true, Ordering::Release);
            });
            assert!(!coord.close().drained);
            releaser.join().unwrap();
            let _ = h1.join().unwrap();
            assert!(
                peer1_trace.closed.load(Ordering::Acquire),
                "surviving peer must drain cleanly after local rank-zero undrained migration failure"
            );
        }
    }

    #[test]
    fn submit_step_early_return_keeps_watchdog_busy_during_in_flight_migration() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));
        let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));
        let rollover_flag = Arc::clone(&local.needs_rollover);
        let (mut peer1, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);

        let batch = vec![(PageId(0), PageId(16))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Background, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );
        assert!(coord.watchdog_state.is_busy());

        // Early return on RoCE rollover deferral while `pending.is_empty() && migration.is_some()`
        // must keep the watchdog busy instead of disarming stall detection.
        rollover_flag.store(true, Ordering::Release);
        assert_eq!(coord.submit(0, &[], false).unwrap(), None);
        assert!(
            coord.watchdog_state.is_busy(),
            "submit_step early return must not clear watchdog busy while KV migration is active"
        );

        mig_release.store(true, Ordering::Release);
        assert!(coord.close().drained);
        assert!(h1.join().unwrap().drained);
    }

    #[test]
    fn finish_undrained_migration_exit_preserves_root_and_drain_error() {
        let primary = finish_undrained_migration_exit(invalid("root copy fault"), Ok(()));
        assert!(primary.to_string().contains("root copy fault"), "{primary}");
        let combined = finish_undrained_migration_exit(
            invalid("root copy fault"),
            Err(invalid("drain deadline expired")),
        );
        let msg = combined.to_string();
        assert!(msg.contains("root copy fault"), "{msg}");
        assert!(msg.contains("drain deadline expired"), "{msg}");
    }

    #[test]
    fn drain_peers_on_close_consumes_trailing_migrated_kv_before_drained() {
        let (coord_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let peer_thread = std::thread::spawn(move || {
            let mut ch = Channel::new(peer_stream).unwrap();
            assert!(ch.receive(DRAIN).unwrap().is_empty());
            let reply = encode_kv_migration_outcome(&KvMigrationOutcome::ok());
            ch.send(MIGRATED_KV, &reply).unwrap();
            ch.send(DRAINED, &[]).unwrap();
        });
        let mut peers = vec![Peer {
            channel: Channel::new(coord_stream).unwrap(),
        }];
        let result = drain_peers_on_close(&mut peers, None);
        assert!(
            result.is_ok(),
            "drain_peers_on_close must consume trailing MIGRATED_KV before DRAINED: {result:?}"
        );
        peer_thread.join().unwrap();
    }

    #[test]
    fn parallel_protocol_matches_model_edges() {
        use crate::cache::PageId;

        #[derive(Clone, Copy)]
        struct ModelSnapshot {
            coord_phase: usize,              // 0=Idle, 1=Draining, 2=Closed, 3=Abandoned
            poisoned: bool,
            coord_epoch: usize,              // 1..=3
            pending: usize,                  // bitmask of {1,2}
            committed: usize,                // bitmask of {1,2}
            local_in_flight: usize,          // bitmask of {1,2}
            coord_mig_active: bool,
            mig_epoch: usize,                // 0..=1
            coord_mig_peer_done: [bool; 2],
            drain_sent: [bool; 2],
            drain_acked: [bool; 2],
            peer_phase: [usize; 2],          // 0=Serving, 1=DrainingFrames, 2=DrainingMig, 3=Closed, 4=Abandoned
            peer_prepared: [usize; 2],       // 0..=2
            peer_ready_sent: [bool; 2],
            peer_in_flight: [usize; 2],      // bitmask of {1,2}
            peer_launched: [usize; 2],       // bitmask of {1,2}
            peer_mig_state: [usize; 2],      // 0=None, 1=InFlight, 2=RepliedOk, 3=RepliedDrainedErr, 4=RepliedUndrainedErr
            peer_mig_reply: [usize; 2],      // 0=None, 1=Ok, 2=DrainedErr, 3=UndrainedErr
            peer_latched_undrained: [bool; 2],
        }

        impl ModelSnapshot {
            fn initial() -> Self {
                Self {
                    coord_phase: 0,
                    poisoned: false,
                    coord_epoch: 1,
                    pending: 0,
                    committed: 0,
                    local_in_flight: 0,
                    coord_mig_active: false,
                    mig_epoch: 0,
                    coord_mig_peer_done: [false; 2],
                    drain_sent: [false; 2],
                    drain_acked: [false; 2],
                    peer_phase: [0; 2],
                    peer_prepared: [0; 2],
                    peer_ready_sent: [false; 2],
                    peer_in_flight: [0; 2],
                    peer_launched: [0; 2],
                    peer_mig_state: [0; 2],
                    peer_mig_reply: [0; 2],
                    peer_latched_undrained: [false; 2],
                }
            }

            fn proj(&self) -> [usize; 25] {
                let b = |v: bool| usize::from(v);
                let pb = |f: [bool; 2]| b(f[0]) + 2 * b(f[1]);
                [
                    self.coord_phase,
                    b(self.poisoned),
                    self.coord_epoch,
                    self.pending,
                    self.committed,
                    self.local_in_flight,
                    b(self.coord_mig_active),
                    self.mig_epoch,
                    pb(self.coord_mig_peer_done),
                    pb(self.drain_sent),
                    pb(self.drain_acked),
                    self.peer_phase[0],
                    self.peer_phase[1],
                    self.peer_prepared[0],
                    self.peer_prepared[1],
                    pb(self.peer_ready_sent),
                    self.peer_in_flight[0],
                    self.peer_in_flight[1],
                    self.peer_launched[0],
                    self.peer_launched[1],
                    self.peer_mig_state[0],
                    self.peer_mig_state[1],
                    self.peer_mig_reply[0],
                    self.peer_mig_reply[1],
                    pb(self.peer_latched_undrained),
                ]
            }
        }

        let mut edges = Vec::new();
        let mut emit = |state: &mut ModelSnapshot, action: [usize; 3], update: &dyn Fn(&mut ModelSnapshot)| {
            let before = state.proj();
            update(state);
            let after = state.proj();
            edges.push((before, action, after));
        };

        // Trace 1: 3-rank production ParallelCoordinator + serve_rank_loop overlapping 2-frame
        // pipeline with async migration (Ok + recoverable drained error) and clean close().
        for drained_err in [false, true] {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_release = Arc::new(AtomicBool::new(false));
            let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            local.async_migration_release = Some(Arc::clone(&mig_release));
            let (mut peer1, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            peer1.async_migration_release = Some(Arc::clone(&mig_release));
            if drained_err {
                peer1.on_migration_complete = Some(Box::new(|| {
                    Ok(KvMigrationOutcome::err(invalid("recoverable copy err"), true))
                }));
            }
            let (mut peer2, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
            peer2.async_migration_release = Some(Arc::clone(&mig_release));

            let (r1, s1) = crate::execution::rank_stream::test_pair().unwrap();
            let (r2, s2) = crate::execution::rank_stream::test_pair().unwrap();
            let h1 = spawn_peer(peer1, s1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let h2 = spawn_peer(peer2, s2, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut coord = test_coordinator(local, [r1, r2]);
            let mut st = ModelSnapshot::initial();

            let batch = vec![(PageId(0), PageId(16))];
            assert_eq!(
                coord
                    .start_kv_migration(&batch, OffloadPriority::Background, Fence(0))
                    .unwrap(),
                KvMigrationStart::Pending
            );
            emit(&mut st, [10, 0, 0], &|s| {
                s.mig_epoch = 1;
                s.coord_mig_active = true;
            });
            for p in 0..2 {
                emit(&mut st, [11, p, 0], &|s| s.peer_mig_state[p] = 1);
            }

            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
            emit(&mut st, [1, 0, 0], &|s| {
                s.pending |= 1;
                s.coord_epoch = 2;
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while coord.local.outstanding() == 0 {
                assert!(coord.poll().unwrap().is_none());
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
            for p in 0..2 {
                emit(&mut st, [2, p, 1], &|s| {
                    s.peer_prepared[p] = 1;
                    s.peer_ready_sent[p] = true;
                });
            }
            emit(&mut st, [5, 1, 0], &|s| {
                s.committed |= 1;
                s.local_in_flight |= 1;
            });
            for p in 0..2 {
                emit(&mut st, [6, p, 0], &|s| {
                    s.peer_in_flight[p] |= 1;
                    s.peer_launched[p] |= 1;
                    s.peer_prepared[p] = 0;
                    s.peer_ready_sent[p] = false;
                });
            }

            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
            emit(&mut st, [1, 0, 0], &|s| {
                s.pending |= 2;
                s.coord_epoch = 3;
            });
            while coord.local.outstanding() < 2 {
                assert!(coord.poll().unwrap().is_none());
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
            for p in 0..2 {
                emit(&mut st, [2, p, 2], &|s| {
                    s.peer_prepared[p] = 2;
                    s.peer_ready_sent[p] = true;
                });
            }
            emit(&mut st, [5, 2, 0], &|s| {
                s.committed |= 2;
                s.local_in_flight |= 2;
            });
            for p in 0..2 {
                emit(&mut st, [6, p, 0], &|s| {
                    s.peer_in_flight[p] |= 2;
                    s.peer_launched[p] |= 2;
                    s.peer_prepared[p] = 0;
                    s.peer_ready_sent[p] = false;
                });
            }

            release.store(1, Ordering::Release);
            assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
            emit(&mut st, [8, 1, 0], &|s| s.local_in_flight &= !1);
            for p in 0..2 {
                emit(&mut st, [7, p, 1], &|s| s.peer_in_flight[p] &= !1);
            }
            emit(&mut st, [9, 1, 0], &|s| s.pending &= !1);

            mig_release.store(true, Ordering::Release);
            let outcome = loop {
                if let Some(o) = coord.poll_kv_migration().unwrap() {
                    break o;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            };
            assert!(outcome.drained);
            assert_eq!(outcome.result.is_err(), drained_err);
            let err_flag = usize::from(drained_err);
            emit(&mut st, [12, 0, err_flag], &|s| {
                s.peer_mig_state[0] = if drained_err { 3 } else { 2 };
                s.peer_mig_reply[0] = if drained_err { 2 } else { 1 };
            });
            emit(&mut st, [12, 1, 0], &|s| {
                s.peer_mig_state[1] = 2;
                s.peer_mig_reply[1] = 1;
            });
            emit(&mut st, [14, 0, 0], &|s| {
                s.peer_mig_reply[0] = 0;
                s.coord_mig_peer_done[0] = true;
            });
            emit(&mut st, [14, 1, 0], &|s| {
                s.peer_mig_reply[1] = 0;
                s.coord_mig_peer_done[1] = true;
                s.coord_mig_active = false;
            });

            release.store(2, Ordering::Release);
            assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(2));
            emit(&mut st, [8, 2, 0], &|s| s.local_in_flight &= !2);
            for p in 0..2 {
                emit(&mut st, [7, p, 2], &|s| s.peer_in_flight[p] &= !2);
            }
            emit(&mut st, [9, 2, 0], &|s| s.pending &= !2);

            assert!(coord.close().drained);
            assert!(h1.join().unwrap().drained);
            assert!(h2.join().unwrap().drained);
            emit(&mut st, [16, 0, 0], &|s| {
                s.coord_phase = 1;
                s.drain_sent = [true; 2];
            });
            for p in 0..2 {
                emit(&mut st, [17, p, 0], &|s| s.peer_phase[p] = 3);
                emit(&mut st, [22, p, 0], &|s| s.drain_acked[p] = true);
            }
            emit(&mut st, [23, 0, 0], &|s| s.coord_phase = 2);
        }

        // Trace 2 (Blocker #1): Peer 0 hits undrained migration failure AFTER sending READY(1);
        // coordinator commits Frame 1; peer 0 receives COMMIT(1), launches and drains Frame 1
        // before abandoning (no stranded collective).
        {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_release = Arc::new(AtomicBool::new(false));
            let (mut peer0, peer0_trace) =
                FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            peer0.async_migration_release = Some(Arc::clone(&mig_release));
            peer0.on_migration_complete = Some(Box::new(|| {
                Ok(KvMigrationOutcome::err(invalid("peer0 undrained"), false))
            }));
            let (r0, s0) = crate::execution::rank_stream::test_pair().unwrap();
            let h0 = spawn_peer(peer0, s0, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch0 = Channel::new(r0).unwrap();
            let mut st = ModelSnapshot::initial();

            let batch = vec![(PageId(0), PageId(16))];
            ch0.send(MIGRATE_KV, &encode_kv_migration_request(&batch, OffloadPriority::Urgent, Fence(0)))
                .unwrap();
            emit(&mut st, [10, 0, 0], &|s| {
                s.mig_epoch = 1;
                s.coord_mig_active = true;
            });
            emit(&mut st, [11, 0, 0], &|s| s.peer_mig_state[0] = 1);
            emit(&mut st, [11, 1, 0], &|s| s.peer_mig_state[1] = 1);

            let mut buf = Vec::new();
            wire::prepare_into(&mut buf, &manifest, Fence(1), 0, false, false, &[], |t, b| {
                ch0.send(t, b)
            })
            .unwrap();
            assert_eq!(read_identity(&ch0.receive(READY).unwrap()).unwrap(), (Fence(1), 0));
            emit(&mut st, [1, 0, 0], &|s| {
                s.pending |= 1;
                s.coord_epoch = 2;
            });
            emit(&mut st, [2, 0, 1], &|s| {
                s.peer_prepared[0] = 1;
                s.peer_ready_sent[0] = true;
            });
            emit(&mut st, [2, 1, 1], &|s| {
                s.peer_prepared[1] = 1;
                s.peer_ready_sent[1] = true;
            });
            emit(&mut st, [5, 1, 0], &|s| {
                s.committed |= 1;
                s.local_in_flight |= 1;
            });

            mig_release.store(true, Ordering::Release);
            let outcome = decode_kv_migration_outcome(1, &ch0.receive(MIGRATED_KV).unwrap()).unwrap();
            assert!(!outcome.drained);
            emit(&mut st, [13, 0, 0], &|s| {
                s.peer_mig_state[0] = 4;
                s.peer_mig_reply[0] = 3;
                s.peer_latched_undrained[0] = true;
            });

            ch0.send(COMMIT, &identity(Fence(1), 0)).unwrap();
            release.store(1, Ordering::Release);
            let _ = ch0.receive(COMPLETE).unwrap();
            let shutdown = h0.join().unwrap();
            assert!(!shutdown.drained);
            assert_eq!(*peer0_trace.submitted.lock().unwrap(), vec![Fence(1)]);

            emit(&mut st, [6, 0, 0], &|s| {
                s.peer_in_flight[0] |= 1;
                s.peer_launched[0] |= 1;
                s.peer_prepared[0] = 0;
                s.peer_ready_sent[0] = false;
                s.peer_latched_undrained[0] = false;
                s.peer_phase[0] = 1;
            });
            emit(&mut st, [7, 0, 1], &|s| s.peer_in_flight[0] &= !1);
            emit(&mut st, [19, 0, 0], &|s| s.peer_phase[0] = 4);
        }

        // Trace 3 (Blocker #2): Coordinator receives MIGRATED_KV(ERR_UNDRAINED) before committing
        // READY(1), immediately poisons without committing, and abandons cleanly.
        {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_slow = Arc::new(AtomicBool::new(false));
            let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            local.async_migration_release = Some(Arc::clone(&mig_slow));
            let (r1, s1) = crate::execution::rank_stream::test_pair().unwrap();
            let (r2, s2) = crate::execution::rank_stream::test_pair().unwrap();
            let mut p1 = Channel::new(s1).unwrap();
            let mut p2 = Channel::new(s2).unwrap();
            let mut coord = test_coordinator(local, [r1, r2]);
            let mut st = ModelSnapshot::initial();

            let batch = vec![(PageId(0), PageId(16))];
            assert_eq!(
                coord
                    .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                    .unwrap(),
                KvMigrationStart::Pending
            );
            let _ = p1.receive(MIGRATE_KV).unwrap();
            let _ = p2.receive(MIGRATE_KV).unwrap();
            emit(&mut st, [10, 0, 0], &|s| {
                s.mig_epoch = 1;
                s.coord_mig_active = true;
            });
            for p in 0..2 {
                emit(&mut st, [11, p, 0], &|s| s.peer_mig_state[p] = 1);
            }

            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
            let _ = p1.receive(PREPARE).unwrap();
            let _ = p2.receive(PREPARE).unwrap();
            emit(&mut st, [1, 0, 0], &|s| {
                s.pending |= 1;
                s.coord_epoch = 2;
            });

            p1.send(READY, &identity(Fence(1), 0)).unwrap();
            p2.send(READY, &identity(Fence(1), 0)).unwrap();
            let err_reply = encode_kv_migration_outcome(&KvMigrationOutcome::err(
                invalid("peer0 undrained"),
                false,
            ));
            p1.send(MIGRATED_KV, &err_reply).unwrap();
            for p in 0..2 {
                emit(&mut st, [2, p, 1], &|s| {
                    s.peer_prepared[p] = 1;
                    s.peer_ready_sent[p] = true;
                });
            }
            emit(&mut st, [13, 0, 0], &|s| {
                s.peer_mig_state[0] = 4;
                s.peer_mig_reply[0] = 3;
                s.peer_latched_undrained[0] = true;
            });

            assert!(coord.poll().is_err());
            assert!(local_trace.submitted.lock().unwrap().is_empty());
            emit(&mut st, [14, 0, 0], &|s| {
                s.peer_mig_reply[0] = 0;
                s.poisoned = true;
                s.coord_mig_active = false;
            });

            assert!(!coord.close().drained);
            emit(&mut st, [16, 0, 0], &|s| s.coord_phase = 3);
            for p in 0..2 {
                emit(&mut st, [18, p, 0], &|s| {
                    s.peer_prepared[p] = 0;
                    s.peer_ready_sent[p] = false;
                    s.peer_latched_undrained[p] = false;
                    s.peer_phase[p] = 4;
                });
            }
        }

        // Trace 4 (Blocker #3): Coordinator migration timeout poisons with empty pending; close()
        // sends DRAIN, surviving peers finish in-flight migration (emitting trailing MIGRATED_KV)
        // before DRAINED, and drain_peers_on_close consumes trailing MIGRATED_KV cleanly.
        {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let mig_local = Arc::new(AtomicBool::new(true));
            let mig_peers = Arc::new(AtomicBool::new(false));
            let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            local.async_migration_release = Some(Arc::clone(&mig_local));
            let (mut peer1, peer1_trace) =
                FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            peer1.async_migration_release = Some(Arc::clone(&mig_peers));
            let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
            peer2.async_migration_release = Some(Arc::clone(&mig_peers));

            let (r1, s1) = crate::execution::rank_stream::test_pair().unwrap();
            let (r2, s2) = crate::execution::rank_stream::test_pair().unwrap();
            let h1 = spawn_peer(peer1, s1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let h2 = spawn_peer(peer2, s2, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut coord = test_coordinator(local, [r1, r2]);
            coord.timeout = Duration::from_millis(60);
            let mut st = ModelSnapshot::initial();

            let batch = vec![(PageId(0), PageId(16))];
            assert_eq!(
                coord
                    .start_kv_migration(&batch, OffloadPriority::Urgent, Fence(0))
                    .unwrap(),
                KvMigrationStart::Pending
            );
            emit(&mut st, [10, 0, 0], &|s| {
                s.mig_epoch = 1;
                s.coord_mig_active = true;
            });
            for p in 0..2 {
                emit(&mut st, [11, p, 0], &|s| s.peer_mig_state[p] = 1);
            }

            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                if coord.poll_kv_migration().is_err() {
                    break;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(5));
            }
            emit(&mut st, [15, 0, 0], &|s| {
                s.poisoned = true;
                s.coord_mig_active = false;
            });

            let rel = Arc::clone(&mig_peers);
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                rel.store(true, Ordering::Release);
            });
            assert!(!coord.close().drained);
            releaser.join().unwrap();
            let _ = h1.join().unwrap();
            let _ = h2.join().unwrap();
            assert!(peer1_trace.closed.load(Ordering::Acquire));
            assert!(peer2_trace.closed.load(Ordering::Acquire));

            emit(&mut st, [16, 0, 0], &|s| {
                s.coord_phase = 1;
                s.drain_sent = [true; 2];
            });
            for p in 0..2 {
                emit(&mut st, [17, p, 0], &|s| s.peer_phase[p] = 2);
                emit(&mut st, [12, p, 0], &|s| {
                    s.peer_mig_state[p] = 2;
                    s.peer_mig_reply[p] = 1;
                });
                emit(&mut st, [20, p, 0], &|s| s.peer_phase[p] = 3);
                emit(&mut st, [21, p, 0], &|s| s.peer_mig_reply[p] = 0);
                emit(&mut st, [22, p, 0], &|s| s.drain_acked[p] = true);
            }
            emit(&mut st, [23, 0, 0], &|s| s.coord_phase = 3);
        }

        for (before, action, after) in edges {
            println!("PARALLEL_PROTOCOL_EDGE [{before:?}, {action:?}, {after:?}]");
        }
    }

    #[test]
    fn parallel_coordinator_defers_roce_rollover_until_in_flight_migration_completes() {
        use crate::cache::PageId;

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let mig_release = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));

        let (mut local, _) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.async_migration_release = Some(Arc::clone(&mig_release));
        let rollover_flag = Arc::clone(&local.needs_rollover);
        let paused_local = Arc::clone(&paused);
        local.on_pause = Some(Box::new(move || {
            paused_local.store(true, Ordering::Release);
            Ok(())
        }));

        let (mut peer1, _) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        peer1.async_migration_release = Some(Arc::clone(&mig_release));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let h1 = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);

        let batch = vec![(PageId(0), PageId(16))];
        assert_eq!(
            coord
                .start_kv_migration(&batch, OffloadPriority::Background, Fence(0))
                .unwrap(),
            KvMigrationStart::Pending
        );

        // Trigger collective rollover while KV migration is still in flight.
        rollover_flag.store(true, Ordering::Release);
        assert_eq!(coord.submit(0, &[], false).unwrap(), None);
        assert!(coord.reset_pending);
        assert!(!paused.load(Ordering::Acquire));
        assert!(coord.poll().unwrap().is_none());
        assert!(!paused.load(Ordering::Acquire));

        // Finish migration; rollover now runs cleanly and subsequent frame submits.
        mig_release.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(outcome) = coord.poll_kv_migration().unwrap() {
                assert!(outcome.result.is_ok());
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for migration");
            std::thread::sleep(Duration::from_millis(1));
        }

        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        assert!(paused.load(Ordering::Acquire));
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.close().drained);
        assert!(h1.join().unwrap().drained);
    }

    #[test]
    fn parallel_coordinator_migrate_kv_pages_dispatches_peers_before_local_copy() {
        use crate::cache::PageId;
        use std::sync::{Condvar, Mutex};

        struct LocalTimedBarrier {
            parties: usize,
            state: Mutex<(usize, usize)>,
            cv: Condvar,
        }
        impl LocalTimedBarrier {
            fn new(parties: usize) -> Self {
                Self {
                    parties,
                    state: Mutex::new((0, 0)),
                    cv: Condvar::new(),
                }
            }
            fn wait(&self, timeout: Duration) {
                let mut guard = self.state.lock().unwrap();
                let generation = guard.1;
                guard.0 += 1;
                if guard.0 == self.parties {
                    guard.0 = 0;
                    guard.1 += 1;
                    self.cv.notify_all();
                    return;
                }
                let deadline = Instant::now() + timeout;
                while guard.1 == generation {
                    let remaining = deadline
                        .checked_duration_since(Instant::now())
                        .unwrap_or(Duration::ZERO);
                    assert!(
                        !remaining.is_zero(),
                        "timed out waiting for peer KV migration; MIGRATE_KV send must precede local copy"
                    );
                    let (next, _) = self.cv.wait_timeout(guard, remaining).unwrap();
                    guard = next;
                }
            }
        }

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(LocalTimedBarrier::new(2));
        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        {
            let b = Arc::clone(&barrier);
            local.on_migrate = Some(Box::new(move |_| {
                b.wait(Duration::from_secs(5));
                Ok(())
            }));
        }
        {
            let b = Arc::clone(&barrier);
            peer1.on_migrate = Some(Box::new(move |_| {
                b.wait(Duration::from_secs(5));
                Ok(())
            }));
        }
        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let mut coord = test_coordinator(local, [root1]);
        let batch = vec![(PageId(0), PageId(32)), (PageId(1), PageId(33))];
        // Passes only if rank 0 sends MIGRATE_KV to the peer before executing local.migrate_kv_pages.
        coord.migrate_kv_pages(&batch).unwrap();
        assert_eq!(*local_trace.migrated.lock().unwrap(), vec![batch.clone()]);
        assert_eq!(*peer1_trace.migrated.lock().unwrap(), vec![batch.clone()]);
        assert!(coord.close().drained);
        assert!(peer1_handle.join().unwrap().drained);
    }

    #[test]
    fn roce_rollover_drains_inflight_frames_with_backpressure_and_enforces_two_phase_barrier() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let events: Arc<Mutex<Vec<(usize, &'static str)>>> = Arc::new(Mutex::new(Vec::new()));
        // Blocking 3-rank barriers inside pause_collectives and reset_collectives prove all ranks
        // execute each phase concurrently and strictly complete Barrier 1 before Barrier 2 begins.
        let pause_barrier = Arc::new(Barrier::new(3));
        let reset_barrier = Arc::new(Barrier::new(3));

        let make_engine = |rank: usize| {
            let (mut engine, trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let ev_p = Arc::clone(&events);
            let pb = Arc::clone(&pause_barrier);
            engine.on_pause = Some(Box::new(move || {
                ev_p.lock().unwrap().push((rank, "pause"));
                pb.wait();
                Ok(())
            }));
            let ev_r = Arc::clone(&events);
            let rb = Arc::clone(&reset_barrier);
            engine.on_reset = Some(Box::new(move || {
                ev_r.lock().unwrap().push((rank, "reset"));
                rb.wait();
                Ok(())
            }));
            (engine, trace)
        };

        let (local, local_trace) = make_engine(0);
        let rollover_flag = Arc::clone(&local.needs_rollover);
        let (peer1, peer1_trace) = make_engine(1);
        let (peer2, peer2_trace) = make_engine(2);

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1, root2]);

        // Pipeline 2 frames so both slots are in flight.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[1].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.outstanding(), 2);

        // Threshold crossed while 2 frames are in flight.
        rollover_flag.store(true, Ordering::Release);
        release.store(1, Ordering::Release);
        let c1 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c1.fence, Fence(1));
        assert_eq!(coord.outstanding(), 1);
        // Backpressure holds new submissions until frame 2 drains; no rollover yet.
        assert!(coord.reset_pending);
        assert!(!coord.can_submit(false));
        assert_eq!(coord.submit(0, &[], false).unwrap(), None);
        assert!(events.lock().unwrap().is_empty());

        // Frame 2 finishes and returns its completion before rollover runs so a rollover
        // failure can never discard an already-completed frame.
        release.store(2, Ordering::Release);
        let c2 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c2.fence, Fence(2));
        assert_eq!(coord.outstanding(), 0);
        assert!(coord.reset_pending);
        assert!(events.lock().unwrap().is_empty());

        // Next idle poll executes the two-phase PAUSE_ROCE -> RESET_ROCE barrier cleanly.
        assert!(coord.poll().unwrap().is_none());
        assert!(!coord.reset_pending);
        assert!(coord.can_submit(false));

        {
            let log = events.lock().unwrap();
            assert_eq!(log.len(), 6, "expected 3 pause + 3 reset events: {log:?}");
            assert!(
                log[..3].iter().all(|(_, phase)| *phase == "pause"),
                "all ranks must finish PAUSE_ROCE before any rank enters RESET_ROCE: {log:?}"
            );
            assert!(
                log[3..].iter().all(|(_, phase)| *phase == "reset"),
                "second barrier must run RESET_ROCE on all ranks: {log:?}"
            );
            let mut pause_ranks: Vec<_> = log[..3].iter().map(|(r, _)| *r).collect();
            pause_ranks.sort();
            assert_eq!(pause_ranks, vec![0, 1, 2]);
            let mut reset_ranks: Vec<_> = log[3..].iter().map(|(r, _)| *r).collect();
            reset_ranks.sort();
            assert_eq!(reset_ranks, vec![0, 1, 2]);
        }

        // Normal submissions resume cleanly after rollover.
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(3)));
        release.store(3, Ordering::Release);
        let c3 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c3.fence, Fence(3));

        let shutdown = coord.close();
        assert!(shutdown.drained && shutdown.error.is_none());
        assert!(peer1_handle.join().unwrap().drained);
        assert!(peer2_handle.join().unwrap().drained);
        assert_eq!(*local_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2), Fence(3)]);
        assert_eq!(*peer1_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2), Fence(3)]);
        assert_eq!(*peer2_trace.submitted.lock().unwrap(), vec![Fence(1), Fence(2), Fence(3)]);
    }

    #[test]
    fn roce_rollover_triggers_on_submit_when_idle_and_threshold_already_reached() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let events: Arc<Mutex<Vec<(usize, &'static str)>>> = Arc::new(Mutex::new(Vec::new()));

        let make_engine = |rank: usize| {
            let (mut engine, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let ev_p = Arc::clone(&events);
            engine.on_pause = Some(Box::new(move || {
                ev_p.lock().unwrap().push((rank, "pause"));
                Ok(())
            }));
            let ev_r = Arc::clone(&events);
            engine.on_reset = Some(Box::new(move || {
                ev_r.lock().unwrap().push((rank, "reset"));
                Ok(())
            }));
            let ev_s = Arc::clone(&events);
            engine.on_submit = Some(Box::new(move |_fence, _graph| {
                ev_s.lock().unwrap().push((rank, "submit"));
                Ok(())
            }));
            engine
        };

        let local = make_engine(0);
        local.needs_rollover.store(true, Ordering::Release);
        let peer1 = make_engine(1);

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1]);

        assert!(coord.can_submit(false));
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let c1 = poll_until(&mut coord, Duration::from_secs(5)).unwrap();
        assert_eq!(c1.fence, Fence(1));

        let log = events.lock().unwrap();
        assert_eq!(log.len(), 6, "{log:?}");
        assert!(log[..2].iter().all(|(_, p)| *p == "pause"), "{log:?}");
        assert!(log[2..4].iter().all(|(_, p)| *p == "reset"), "{log:?}");
        assert!(log[4..].iter().all(|(_, p)| *p == "submit"), "{log:?}");

        assert!(coord.close().drained);
        assert!(peer1_handle.join().unwrap().drained);
    }

    #[test]
    fn roce_rollover_pause_failure_skips_reset_and_poisons_coordinator() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let reset_count = Arc::new(AtomicU64::new(0));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let rc0 = Arc::clone(&reset_count);
        local.on_reset = Some(Box::new(move || {
            rc0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        local.needs_rollover.store(true, Ordering::Release);

        let (mut peer1, _peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        peer1.on_pause = Some(Box::new(|| Err(invalid("injected peer 1 pause drain failure"))));
        let rc1 = Arc::clone(&reset_count);
        peer1.on_reset = Some(Box::new(move || {
            rc1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer2, _peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        let rc2 = Arc::clone(&reset_count);
        peer2.on_reset = Some(Box::new(move || {
            rc2.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1, root2]);

        let err = coord
            .submit(0, &[], false)
            .expect_err("peer 1 pause failure must fail and poison coordinator");
        assert!(
            err.to_string().contains("injected peer 1 pause drain failure"),
            "unexpected error: {err}"
        );
        assert!(coord.poison.is_some());
        assert_eq!(
            reset_count.load(Ordering::Relaxed),
            0,
            "RESET_ROCE must never run when PAUSE_ROCE fails"
        );
        assert!(coord.submit(0, &[], false).is_err());
        assert!(coord.poll().is_err());

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!peer1_handle.join().unwrap().drained);
        assert!(!peer2_handle.join().unwrap().drained);
    }

    #[test]
    fn roce_rollover_reset_failure_poisons_coordinator_and_abandons_safely() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let pause_count = Arc::new(AtomicU64::new(0));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let pc0 = Arc::clone(&pause_count);
        local.on_pause = Some(Box::new(move || {
            pc0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        local.needs_rollover.store(true, Ordering::Release);

        let (mut peer1, _peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let pc1 = Arc::clone(&pause_count);
        peer1.on_pause = Some(Box::new(move || {
            pc1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer2, _peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        let pc2 = Arc::clone(&pause_count);
        peer2.on_pause = Some(Box::new(move || {
            pc2.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        peer2.on_reset = Some(Box::new(|| Err(invalid("injected peer 2 counters memset failure"))));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1, root2]);

        let err = coord
            .submit(0, &[], false)
            .expect_err("peer 2 reset failure must fail and poison coordinator");
        assert!(
            err.to_string().contains("injected peer 2 counters memset failure"),
            "unexpected error: {err}"
        );
        assert_eq!(pause_count.load(Ordering::Relaxed), 3);
        assert!(coord.poison.is_some());

        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!peer1_handle.join().unwrap().drained);
        assert!(!peer2_handle.join().unwrap().drained);
    }

    #[test]
    fn close_with_reset_pending_drains_inflight_frames_without_running_rollover() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));
        let pause_count = Arc::new(AtomicU64::new(0));
        let reset_count = Arc::new(AtomicU64::new(0));

        let make_engine = || {
            let (mut engine, trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let pc = Arc::clone(&pause_count);
            engine.on_pause = Some(Box::new(move || {
                pc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));
            let rc = Arc::clone(&reset_count);
            engine.on_reset = Some(Box::new(move || {
                rc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));
            (engine, trace)
        };

        let (local, _local_trace) = make_engine();
        let rollover_flag = Arc::clone(&local.needs_rollover);
        let (peer1, _peer1_trace) = make_engine();
        let (peer2, _peer2_trace) = make_engine();

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1, root2]);

        // Pipeline 2 frames, trip rollover on frame 1 so `reset_pending` is armed with frame 2
        // still in flight, then close().
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[0].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(2)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !coord.pending[1].committed {
            assert!(coord.poll().unwrap().is_none());
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }

        rollover_flag.store(true, Ordering::Release);
        release.store(1, Ordering::Release);
        assert_eq!(poll_until(&mut coord, Duration::from_secs(5)).unwrap().fence, Fence(1));
        assert!(coord.reset_pending);
        assert_eq!(coord.outstanding(), 1);

        // Close must drain frame 2 and shut down peers without executing a rollover barrier.
        release.store(2, Ordering::Release);
        let shutdown = coord.close();
        assert!(shutdown.drained && shutdown.error.is_none());
        assert!(peer1_handle.join().unwrap().drained);
        assert!(peer2_handle.join().unwrap().drained);
        assert_eq!(pause_count.load(Ordering::Relaxed), 0);
        assert_eq!(reset_count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn roce_rollover_failure_during_poll_returns_error_poisons_and_abandons() {
        for fail_on_reset in [false, true] {
            let manifest = crate::execution::tests::manifest();
            let release = Arc::new(AtomicU64::new(0));
            let reset_count = Arc::new(AtomicU64::new(0));

            let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let rollover_flag = Arc::clone(&local.needs_rollover);
            let rc0 = Arc::clone(&reset_count);
            local.on_reset = Some(Box::new(move || {
                rc0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));

            let (mut peer1, _peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            if !fail_on_reset {
                peer1.on_pause = Some(Box::new(|| Err(invalid("poll-time peer 1 pause failure"))));
            }
            let rc1 = Arc::clone(&reset_count);
            peer1.on_reset = Some(Box::new(move || {
                rc1.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }));

            let (mut peer2, _peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
            if fail_on_reset {
                peer2.on_reset = Some(Box::new(|| Err(invalid("poll-time peer 2 reset failure"))));
            }

            let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
            let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
            let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

            let mut coord = test_coordinator(local, [root1, root2]);

            assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
            rollover_flag.store(true, Ordering::Release);
            release.store(1, Ordering::Release);

            // Frame 1's already-completed result is returned first so a rollover failure never
            // discards a valid completed frame; the next idle poll runs the deferred rollover,
            // fails closed, and poisons the coordinator.
            let c1 = poll_until(&mut coord, Duration::from_secs(5))
                .expect("completed frame must be delivered before deferred rollover runs");
            assert_eq!(c1.fence, Fence(1));
            assert!(coord.reset_pending);
            let err = coord
                .poll()
                .expect_err("deferred rollover failure inside idle poll() must fail closed");
            let expected = if fail_on_reset {
                "poll-time peer 2 reset failure"
            } else {
                "poll-time peer 1 pause failure"
            };
            assert!(err.to_string().contains(expected), "unexpected error: {err}");
            assert!(coord.poison.is_some());
            if !fail_on_reset {
                assert_eq!(reset_count.load(Ordering::Relaxed), 0);
            }
            assert!(coord.poll().is_err());
            assert!(coord.submit(0, &[], false).is_err());

            let shutdown = coord.close();
            assert!(!shutdown.drained);
            assert!(local_trace.abandoned.lock().unwrap().is_some());
            assert!(!peer1_handle.join().unwrap().drained);
            assert!(!peer2_handle.join().unwrap().drained);
        }
    }

    #[test]
    fn roce_rollover_local_rank_zero_pause_failure_tears_down_without_hanging() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(1));
        let reset_count = Arc::new(AtomicU64::new(0));

        let (mut local, local_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        local.needs_rollover.store(true, Ordering::Release);
        local.on_pause = Some(Box::new(|| Err(invalid("local rank 0 pause failed"))));
        let rc0 = Arc::clone(&reset_count);
        local.on_reset = Some(Box::new(move || {
            rc0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer1, peer1_trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
        let rc1 = Arc::clone(&reset_count);
        peer1.on_reset = Some(Box::new(move || {
            rc1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (mut peer2, peer2_trace) = FakeParallelEngine::new(manifest, Arc::clone(&release));
        let rc2 = Arc::clone(&reset_count);
        peer2.on_reset = Some(Box::new(move || {
            rc2.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));

        let (root1, sock1) = crate::execution::rank_stream::test_pair().unwrap();
        let (root2, sock2) = crate::execution::rank_stream::test_pair().unwrap();
        let peer1_handle = spawn_peer(peer1, sock1, Arc::new(WatchdogState::new()), Duration::from_secs(5));
        let peer2_handle = spawn_peer(peer2, sock2, Arc::new(WatchdogState::new()), Duration::from_secs(5));

        let mut coord = test_coordinator(local, [root1, root2]);

        // Rank 0 broadcasts PAUSE_ROCE, then fails locally; peers have replied PAUSED_ROCE and
        // are waiting in serve_rank_loop with roce_paused == true.
        let err = coord
            .submit(0, &[], false)
            .expect_err("local rank 0 pause failure must fail closed");
        assert!(err.to_string().contains("local rank 0 pause failed"), "{err}");
        assert!(coord.poison.is_some());
        assert_eq!(reset_count.load(Ordering::Relaxed), 0);

        // close() must tear down promptly without hanging and preserve the original pause error.
        let shutdown = coord.close();
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("local rank 0 pause failed")),
            "unexpected shutdown error: {shutdown:?}"
        );
        assert!(local_trace.abandoned.lock().unwrap().is_some());
        assert!(!peer1_handle.join().unwrap().drained);
        assert!(!peer2_handle.join().unwrap().drained);
        // Both peers accepted DRAIN even while `roce_paused == true`.
        assert!(peer1_trace.closed.load(Ordering::Acquire));
        assert!(peer2_trace.closed.load(Ordering::Acquire));
    }

    #[test]
    fn peer_loop_enforces_roce_pause_reset_state_machine() {
        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicU64::new(0));

        // 1. RESET_ROCE without prior PAUSE_ROCE is rejected.
        {
            let (peer, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let (root, sock) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(peer, sock, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch = Channel::new(root).unwrap();
            ch.send(RESET_ROCE, &[]).unwrap();
            let err = ch.receive(RESUMED_ROCE).unwrap_err().to_string();
            assert!(err.contains("without prior pause"), "{err}");
            assert!(!handle.join().unwrap().drained);
        }

        // 2. Duplicate PAUSE_ROCE is rejected.
        {
            let (peer, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let (root, sock) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(peer, sock, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch = Channel::new(root).unwrap();
            ch.send(PAUSE_ROCE, &[]).unwrap();
            assert!(ch.receive(PAUSED_ROCE).unwrap().is_empty());
            ch.send(PAUSE_ROCE, &[]).unwrap();
            let err = ch.receive(PAUSED_ROCE).unwrap_err().to_string();
            assert!(err.contains("duplicate rank RoCE pause"), "{err}");
            assert!(!handle.join().unwrap().drained);
        }

        // 3. PREPARE / SLEEP / WAKE while paused for rollover are rejected.
        for (bad_tag, payload, reply_tag) in [
            (PREPARE, vec![0u8; 32], READY),
            (SLEEP, vec![SLEEP_OP_VALIDATE, 1], SLEPT),
            (WAKE, vec![], WOKEN),
            (
                MIGRATE_KV,
                encode_kv_migration_request(&[], OffloadPriority::Urgent, Fence(0)),
                MIGRATED_KV,
            ),
        ] {
            let (peer, _trace) = FakeParallelEngine::new(manifest.clone(), Arc::clone(&release));
            let (root, sock) = crate::execution::rank_stream::test_pair().unwrap();
            let handle = spawn_peer(peer, sock, Arc::new(WatchdogState::new()), Duration::from_secs(5));
            let mut ch = Channel::new(root).unwrap();
            ch.send(PAUSE_ROCE, &[]).unwrap();
            assert!(ch.receive(PAUSED_ROCE).unwrap().is_empty());
            ch.send(bad_tag, &payload).unwrap();
            let err = ch.receive(reply_tag).unwrap_err().to_string();
            assert!(err.contains("RoCE collectives are paused"), "tag {bad_tag}: {err}");
            assert!(!handle.join().unwrap().drained);
        }
    }
}


mod handoff_perf_tests {
    use super::*;


    struct MockInFlight {
        fence: Fence,
        graph: usize,
        blocks_following: bool,
        dispatched: Instant,
        ready_at: Instant,
    }

    struct MockRankEngine {
        manifest: ExecutionManifest,
        next_sequence: u64,
        frame_duration: Duration,
        pending: VecDeque<MockInFlight>,
        fail_on_validate: Option<String>,
        /// Optional gate holding the oldest in-flight frame open until released by the test,
        /// eliminating scheduler-timing assumptions in pipelining and offload-drain tests.
        release_gate: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        closed: bool,
    }

    impl MockRankEngine {
        fn new(manifest: ExecutionManifest, frame_duration: Duration) -> Self {
            Self {
                manifest,
                next_sequence: 1,
                frame_duration,
                pending: VecDeque::with_capacity(2),
                fail_on_validate: None,
                release_gate: None,
                closed: false,
            }
        }
    }

    impl ParallelRankEngine for MockRankEngine {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }

        fn outstanding(&self) -> usize {
            self.pending.len()
        }

        fn can_submit(&self, grammar: bool) -> bool {
            !self.closed
                && self.pending.len() < 2
                && !self.pending.iter().any(|frame| frame.blocks_following)
                && (!grammar || self.pending.is_empty())
        }

        fn can_submit_step(
            &self,
            graph: usize,
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> bool {
            let Some(descriptor) = self.manifest.graphs.get(graph) else {
                return false;
            };
            let (requires_empty_queue, blocks_following) = protocol::effective_step_barriers(
                descriptor,
                requires_empty_queue,
                blocks_following,
            );
            let pending_matches_predecessor = protocol::pending_matches_predecessor(
                descriptor.kind,
                self.pending
                    .iter()
                    .map(|frame| (frame.blocks_following, self.manifest.graphs[frame.graph].kind)),
            );
            let must_be_empty = protocol::step_requires_empty_queue(
                descriptor.kind,
                requires_empty_queue,
                blocks_following,
                pending_matches_predecessor,
            );
            !self.closed
                && self.pending.len() < 2
                && !self.pending.iter().any(|frame| frame.blocks_following)
                && (!must_be_empty || self.pending.is_empty())
        }

        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_sequence))
        }

        fn validate_submission_step(
            &mut self,
            graph: usize,
            _uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if let Some(message) = &self.fail_on_validate {
                return Err(invalid(message.clone()));
            }
            if graph >= self.manifest.graphs.len() {
                return Err(invalid("mock graph index out of range"));
            }
            if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
                return Ok(None);
            }
            Ok(Some(Fence(self.next_sequence)))
        }

        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            let Some(fence) = self.validate_submission_step(
                graph,
                uploads,
                requires_empty_queue,
                blocks_following,
            )?
            else {
                return Ok(None);
            };
            let (_, blocks_following) = protocol::effective_step_barriers(
                &self.manifest.graphs[graph],
                requires_empty_queue,
                blocks_following,
            );
            let now = Instant::now();
            let start = self
                .pending
                .back()
                .map_or(now, |prev| prev.ready_at.max(now));
            self.next_sequence += 1;
            self.pending.push_back(MockInFlight {
                fence,
                graph,
                blocks_following,
                dispatched: now,
                ready_at: start + self.frame_duration,
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            let Some(front) = self.pending.front() else {
                return Ok(None);
            };
            if let Some(gate) = &self.release_gate {
                if !gate.load(std::sync::atomic::Ordering::Acquire) {
                    return Ok(None);
                }
            }
            if Instant::now() < front.ready_at {
                return Ok(None);
            }
            let front = self.pending.pop_front().unwrap();
            let record = CompletionRecord {
                generation: 1,
                submission_sequence: front.fence.0 as i64,
                consumed_tokens: 1,
                generated_tokens: 1,
                token_id: 42,
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: Some({
                    let mut tokens = vec![-1; self.manifest.completion_token_capacity];
                    tokens[0] = 42;
                    crate::execution::TokenVector {
                        emitted_count: 1,
                        tokens,
                        ..Default::default()
                    }
                }),
            };
            let records = vec![record; self.manifest.request_capacity()].into();
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(self.frame_duration.as_nanos() as u64);
            timing.wall_ns = front.dispatched.elapsed().as_nanos() as u64;
            Ok(Some(FrameCompletion {
                fence: front.fence,
                graph_index: front.graph,
                timing,
                records,
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(),
                video_outputs: Vec::new(),
            }))
        }

        fn park(&self) -> bool {
            false
        }

        fn park_sleep_hint(&self) -> Option<Duration> {
            let front = self.pending.front()?;
            if let Some(gate) = &self.release_gate {
                if !gate.load(std::sync::atomic::Ordering::Acquire) {
                    return Some(Duration::from_millis(20));
                }
            }
            let remaining = front.ready_at.saturating_duration_since(Instant::now());
            if remaining > Duration::from_micros(600) {
                Some(
                    remaining
                        .saturating_sub(Duration::from_micros(600))
                        .min(Duration::from_micros(500)),
                )
            } else {
                None
            }
        }

        fn close(&mut self) -> Shutdown {
            self.closed = true;
            Shutdown {
                drained: self.pending.is_empty(),
                error: None,
            }
        }

        fn abandon(&mut self, error: Error) -> Shutdown {
            self.closed = true;
            Shutdown {
                drained: false,
                error: Some(error),
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn current_thread_cpu_ns() -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `CLOCK_THREAD_CPUTIME_ID` is supported on Linux and `ts` is valid.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        assert_eq!(rc, 0);
        (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
    }

    #[test]
    fn channel_coalesces_packets_distinguishes_partial_frames_and_shrinks_rx_capacity() {
        // Unix stream pair delivers written bytes synchronously into the peer socket buffer,
        // allowing deterministic testing of partial headers, partial payloads, and coalesced frames.
        let (mut sender, receiver) = crate::execution::rank_stream::test_pair().unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        receiver.nonblocking(true).unwrap();

        // Partial header must not report a complete buffered packet (prevents spin-looping).
        sender.write_all(&[READY, 4, 0]).unwrap();
        assert!(receiver.poll().unwrap().is_none());
        assert!(!receiver.has_complete_buffered_packet());

        // Partial payload still must not report complete.
        sender.write_all(&[0, 0, 1, 2]).unwrap();
        assert!(receiver.poll().unwrap().is_none());
        assert!(!receiver.has_complete_buffered_packet());

        // Complete first packet plus coalesced second packet and trailing FAILED packet.
        let mut tail = vec![3, 4];
        tail.extend_from_slice(&[COMMIT, 2, 0, 0, 0, 9, 8]);
        tail.extend_from_slice(&[FAILED, 4, 0, 0, 0]);
        tail.extend_from_slice(b"boom");
        sender.write_all(&tail).unwrap();

        let poll_until = |ch: &mut Channel| {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                match ch.poll() {
                    Ok(Some(msg)) => return Ok(msg),
                    Ok(None) => {
                        assert!(Instant::now() < deadline, "timed out waiting for packet");
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(err) => return Err(err),
                }
            }
        };
        assert_eq!(poll_until(&mut receiver).unwrap(), (READY, vec![1, 2, 3, 4]));
        assert_eq!(poll_until(&mut receiver).unwrap(), (COMMIT, vec![9, 8]));
        assert!(poll_until(&mut receiver).unwrap_err().to_string().contains("boom"));
        assert!(!receiver.has_complete_buffered_packet());

        // Large burst shrinks retained rx buffer capacity once drained.
        let (s2, r2) = crate::execution::rank_stream::test_pair().unwrap();
        let mut s2 = Channel::new(s2).unwrap();
        let mut r2 = Channel::new(r2).unwrap();
        let big = vec![0x5Au8; 512 * 1024];
        let reader = std::thread::spawn(move || {
            let got = r2.receive(PREPARE).unwrap();
            assert_eq!(got.len(), 512 * 1024);
            assert!(got.iter().all(|&b| b == 0x5A));
            r2
        });
        s2.send(PREPARE, &big).unwrap();
        let r2 = reader.join().unwrap();
        assert!(
            r2.rx_capacity() <= 64 * 1024,
            "rx buffer did not shrink after large packet: capacity={}",
            r2.rx_capacity()
        );
    }

    #[test]
    fn channel_nonblocking_send_handles_multi_mib_backpressure_on_tcp_and_unix() {
        for (sender, receiver) in [
            crate::execution::rank_stream::test_pair().unwrap(),
            crate::execution::rank_stream::test_tcp_pair().unwrap(),
        ] {
            let mut sender = Channel::new(sender).unwrap();
            let mut receiver = Channel::new(receiver).unwrap();
            sender.nonblocking(true).unwrap();
            #[cfg(unix)]
            receiver.nonblocking(true).unwrap();

            let payload = vec![0xA5u8; 4 * 1024 * 1024];
            let reader = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                let received = receiver.receive(PREPARE).unwrap();
                assert_eq!(received.len(), 4 * 1024 * 1024);
                assert_eq!(received[0], 0xA5);
                assert_eq!(received[received.len() - 1], 0xA5);
            });
            sender.send(PREPARE, &payload).unwrap();
            reader.join().unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn channel_keeps_nonblocking_flag_stable_across_poll_send_and_wait() {
        let (sender, receiver) = crate::execution::rank_stream::test_tcp_pair().unwrap();
        let mut sender = Channel::new(sender).unwrap();
        let mut receiver = Channel::new(receiver).unwrap();
        sender.nonblocking(true).unwrap();
        receiver.nonblocking(true).unwrap();

        let assert_nonblocking = |ch: &Channel| {
            // SAFETY: F_GETFL inspects live descriptor flags without modifying ownership.
            let flags = unsafe { libc::fcntl(ch.stream.raw_fd(), libc::F_GETFL) };
            assert!(flags >= 0);
            assert_ne!(flags & libc::O_NONBLOCK, 0);
        };

        assert!(receiver.poll().unwrap().is_none());
        assert_nonblocking(&receiver);
        sender.send(READY, &[1, 2, 3]).unwrap();
        assert_nonblocking(&sender);
        assert_eq!(receiver.wait(true).unwrap(), (READY, vec![1, 2, 3]));
        assert_nonblocking(&receiver);
    }

    #[test]
    fn agree_rejects_malformed_equal_shape_proposal_confidence() {
        let mut root = completed(1);
        let mut peer = completed(1);
        root.proposal_confidence = Some(Vec::new());
        peer.proposal_confidence = Some(Vec::new());
        assert!(
            agree(&root, &peer)
                .unwrap_err()
                .to_string()
                .contains("geometry")
        );
    }

    #[test]
    fn four_rank_tcp_and_unix_coordinator_and_peers_complete_single_and_pipelined_rounds() {
        for use_tcp in [false, true] {
            let manifest = crate::execution::tests::manifest();
            let mut coord_streams = Vec::with_capacity(3);
            let mut peers = Vec::with_capacity(3);
            for rank in 1..4usize {
                let (c, p) = if use_tcp {
                    crate::execution::rank_stream::test_tcp_pair().unwrap()
                } else {
                    crate::execution::rank_stream::test_pair().unwrap()
                };
                coord_streams.push(c);
                let peer_manifest = manifest.clone();
                peers.push(std::thread::spawn(move || {
                    let leases = crate::offload::PeerGraphLeases::new(None, Vec::new());
                    let engine = MockRankEngine::new(peer_manifest, Duration::from_millis(2));
                    serve_rank_with(p, rank, 4, leases, engine)
                }));
            }

            let mut coord = ParallelCoordinator::new_with(
                manifest.clone(),
                coord_streams,
                |m| Ok(MockRankEngine::new(m, Duration::from_millis(2))),
            )
            .unwrap();

            let step_bytes = [0u8; 8];
            let uploads = [Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &step_bytes,
            }];

            for _ in 0..15 {
                let fence = coord.submit(0, &uploads, false).unwrap().unwrap();
                loop {
                    if let Some(done) = coord.poll().unwrap() {
                        assert_eq!(done.fence, fence);
                        assert_eq!(done.records[0].token_id, 42);
                        break;
                    }
                    if !coord.park() {
                        std::hint::spin_loop();
                        std::thread::yield_now();
                    }
                }
            }

            for _ in 0..10 {
                let f1 = coord.submit(0, &uploads, false).unwrap().unwrap();
                let mut completed_first = false;
                while !coord.can_submit(false) {
                    if let Some(done) = coord.poll().unwrap() {
                        assert_eq!(done.fence, f1);
                        completed_first = true;
                        break;
                    }
                    if !coord.park() {
                        std::hint::spin_loop();
                        std::thread::yield_now();
                    }
                }
                let f2 = coord.submit(0, &uploads, false).unwrap().unwrap();
                if !completed_first {
                    assert_eq!(coord.outstanding(), 2);
                    assert!(coord.submit(0, &uploads, false).unwrap().is_none());
                }
                let expected_fences: &[Fence] = if completed_first { &[f2] } else { &[f1, f2] };
                for &expected in expected_fences {
                    loop {
                        if let Some(done) = coord.poll().unwrap() {
                            assert_eq!(done.fence, expected);
                            break;
                        }
                        if !coord.park() {
                            std::hint::spin_loop();
                            std::thread::yield_now();
                        }
                    }
                }
            }

            std::thread::sleep(Duration::from_millis(20));
            let fence = coord.submit(0, &uploads, false).unwrap().unwrap();
            loop {
                if let Some(done) = coord.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    break;
                }
                if !coord.park() {
                    std::hint::spin_loop();
                    std::thread::yield_now();
                }
            }

            let shutdown = coord.close();
            assert!(shutdown.drained && shutdown.error.is_none(), "{:?}", shutdown.error);
            for (idx, handle) in peers.into_iter().enumerate() {
                let peer_shutdown = handle.join().unwrap();
                assert!(
                    peer_shutdown.drained && peer_shutdown.error.is_none(),
                    "peer {} shutdown failed: {:?}",
                    idx + 1,
                    peer_shutdown.error
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn peer_pipelined_prepare_wakes_while_frame_one_is_held_open() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let manifest = crate::execution::tests::manifest();
        let release = Arc::new(AtomicBool::new(false));
        let (c, p) = crate::execution::rank_stream::test_tcp_pair().unwrap();
        let peer_manifest = manifest.clone();
        let peer_release = release.clone();
        let peer = std::thread::spawn(move || {
            let leases = crate::offload::PeerGraphLeases::new(None, Vec::new());
            let mut engine = MockRankEngine::new(peer_manifest, Duration::from_millis(1));
            engine.release_gate = Some(peer_release);
            serve_rank_with(p, 1, 2, leases, engine)
        });

        let root_release = release.clone();
        let mut coord = ParallelCoordinator::new_with(manifest.clone(), vec![c], |m| {
            let mut engine = MockRankEngine::new(m, Duration::from_millis(1));
            engine.release_gate = Some(root_release);
            Ok(engine)
        })
        .unwrap();

        let step_bytes = [0u8; 8];
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &step_bytes,
        }];

        // Submit frame 1; release_gate == false guarantees frame 1 stays in-flight deterministically.
        let f1 = coord.submit(0, &uploads, false).unwrap().unwrap();
        while !coord.can_submit(false) {
            assert!(coord.poll().unwrap().is_none());
            if !coord.park() {
                std::hint::spin_loop();
            }
        }
        // Give the peer time to park inside its 20 ms ppoll slice while frame 1 is held open.
        std::thread::sleep(Duration::from_millis(5));

        // Submit pipelined frame 2; peer must wake immediately on socket POLLIN and commit frame 2
        // BEFORE release_gate is opened.
        let f2 = coord.submit(0, &uploads, false).unwrap().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !coord.pending.get(1).is_some_and(|frame| frame.committed) {
            assert!(Instant::now() < deadline, "pipelined frame 2 did not commit");
            assert!(coord.poll().unwrap().is_none());
            if !coord.park() {
                std::hint::spin_loop();
            }
        }
        assert_eq!(coord.outstanding(), 2);

        // Now release the gate and drain both frames cleanly.
        release.store(true, Ordering::Release);
        for expected in [f1, f2] {
            loop {
                if let Some(done) = coord.poll().unwrap() {
                    assert_eq!(done.fence, expected);
                    break;
                }
                if !coord.park() {
                    std::hint::spin_loop();
                }
            }
        }
        assert!(coord.close().drained);
        assert!(peer.join().unwrap().drained);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn adaptive_yielding_keeps_cpu_time_low_during_active_gpu_commit_wait_and_idle() {
        let manifest = crate::execution::tests::manifest();
        let mut coord_streams = Vec::with_capacity(3);
        let mut peers = Vec::with_capacity(3);
        for rank in 1..4usize {
            let (c, p) = crate::execution::rank_stream::test_tcp_pair().unwrap();
            coord_streams.push(c);
            let peer_manifest = manifest.clone();
            peers.push(std::thread::spawn(move || {
                let cpu_start = current_thread_cpu_ns();
                let leases = crate::offload::PeerGraphLeases::new(None, Vec::new());
                let engine = MockRankEngine::new(peer_manifest, Duration::from_millis(10));
                let shutdown = serve_rank_with(p, rank, 4, leases, engine);
                let cpu_ms = current_thread_cpu_ns().saturating_sub(cpu_start) as f64 / 1_000_000.0;
                (shutdown, cpu_ms)
            }));
        }

        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            coord_streams,
            |m| Ok(MockRankEngine::new(m, Duration::from_millis(10))),
        )
        .unwrap();

        let step_bytes = [0u8; 8];
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &step_bytes,
        }];

        // 1. Active workload: 15 x 10 ms rounds (~150 ms wall).
        let wall_start = Instant::now();
        let coord_cpu_start = current_thread_cpu_ns();
        for _ in 0..15 {
            let fence = coord.submit(0, &uploads, false).unwrap().unwrap();
            loop {
                if let Some(done) = coord.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    break;
                }
                if !coord.park() {
                    std::hint::spin_loop();
                    std::thread::yield_now();
                }
            }
        }
        // 2. Idle period: 100 ms with zero outstanding frames.
        std::thread::sleep(Duration::from_millis(100));
        let coord_cpu_ms =
            current_thread_cpu_ns().saturating_sub(coord_cpu_start) as f64 / 1_000_000.0;
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;

        assert!(coord.close().drained);
        let mut peer_cpus = Vec::new();
        for handle in peers {
            let (shutdown, cpu_ms) = handle.join().unwrap();
            assert!(shutdown.drained && shutdown.error.is_none());
            peer_cpus.push(cpu_ms);
        }

        eprintln!(
            "SYNTHETIC_4RANK_TCP wall_ms={wall_ms:.1} coord_cpu_ms={coord_cpu_ms:.2} peer_cpu_ms={peer_cpus:?}"
        );
        assert!(
            coord_cpu_ms < wall_ms * 0.50,
            "coordinator burned excessive CPU: {coord_cpu_ms:.2} ms over {wall_ms:.1} ms wall"
        );
        for (idx, &cpu_ms) in peer_cpus.iter().enumerate() {
            assert!(
                cpu_ms < wall_ms * 0.50,
                "peer {} burned excessive CPU: {cpu_ms:.2} ms over {wall_ms:.1} ms wall",
                idx + 1
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn peer_commit_wait_parks_without_spinning_and_wakes_promptly() {
        let manifest = crate::execution::tests::manifest();
        let (coord_side, peer_side) = crate::execution::rank_stream::test_tcp_pair().unwrap();
        let peer_manifest = manifest.clone();
        let peer = std::thread::spawn(move || {
            let cpu_start = current_thread_cpu_ns();
            let leases = crate::offload::PeerGraphLeases::new(None, Vec::new());
            let engine = MockRankEngine::new(peer_manifest, Duration::from_micros(100));
            let shutdown = serve_rank_with(peer_side, 1, 2, leases, engine);
            let cpu_ms = current_thread_cpu_ns().saturating_sub(cpu_start) as f64 / 1_000_000.0;
            (shutdown, cpu_ms)
        });

        let mut chan = Channel::new(coord_side).unwrap();
        let _hello = chan.receive(HELLO).unwrap();
        chan.send(READY, &[]).unwrap();
        assert!(chan.receive(STARTED).unwrap().is_empty());

        let step_bytes = [0u8; 8];
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &step_bytes,
        }];
        wire::prepare_into(&mut Vec::new(), &manifest, Fence(1), 0, false, false, &uploads, |tag, data| {
            chan.send(tag, data)
        })
        .unwrap();
        let ready = chan.receive(READY).unwrap();
        assert_eq!(read_identity(&ready).unwrap(), (Fence(1), 0));

        // Hold COMMIT for 60 ms while peer has 0 GPU frames in flight.
        std::thread::sleep(Duration::from_millis(60));
        let payload = identity(Fence(1), 0);
        chan.send(COMMIT, &payload).unwrap();
        let _complete = chan.receive(COMPLETE).unwrap();

        chan.send(DRAIN, &[]).unwrap();
        assert!(chan.receive(DRAINED).unwrap().is_empty());
        chan.send(RELEASE, &[]).unwrap();
        let (shutdown, cpu_ms) = peer.join().unwrap();
        assert!(shutdown.drained && shutdown.error.is_none());
        assert!(
            cpu_ms < 25.0,
            "peer burned {cpu_ms:.2} ms CPU during 60 ms pure COMMIT wait"
        );
    }

    #[test]
    fn peer_validation_failure_poisons_coordinator_cleanly() {
        let manifest = crate::execution::tests::manifest();
        let (c, p) = crate::execution::rank_stream::test_tcp_pair().unwrap();
        let peer_manifest = manifest.clone();
        let peer = std::thread::spawn(move || {
            let leases = crate::offload::PeerGraphLeases::new(None, Vec::new());
            let mut engine = MockRankEngine::new(peer_manifest, Duration::from_micros(100));
            engine.fail_on_validate = Some("simulated peer validation fault".into());
            serve_rank_with(p, 1, 2, leases, engine)
        });

        let mut coord = ParallelCoordinator::new_with(
            manifest.clone(),
            vec![c],
            |m| Ok(MockRankEngine::new(m, Duration::from_micros(100))),
        )
        .unwrap();
        let step_bytes = [0u8; 8];
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &step_bytes,
        }];
        let _fence = coord.submit(0, &uploads, false).unwrap().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let err = loop {
            assert!(Instant::now() < deadline, "coordinator did not observe peer fault");
            match coord.poll() {
                Ok(None) => {
                    if !coord.park() {
                        std::hint::spin_loop();
                    }
                }
                Ok(Some(_)) => panic!("unexpected completion after peer fault"),
                Err(error) => break error,
            }
        };
        assert!(
            err.to_string().contains("simulated peer validation fault"),
            "unexpected error: {err}"
        );
        assert!(!coord.can_submit(false));
        let peer_shutdown = peer.join().unwrap();
        assert!(peer_shutdown.error.is_some());
        let coord_shutdown = coord.close();
        assert!(!coord_shutdown.drained);
    }

}
