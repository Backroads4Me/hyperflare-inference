/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::proto::{
    AppendResponse, ContinuationInfo, DeleteContinuationRequest, DeleteContinuationResponse,
    GetCapabilitiesRequest, GetContinuationRequest, ReasoningDelta, SessionServerEvent, TextDelta,
    ToolCallDelta, ToolChoiceMode, TurnCompleted, TurnStarted,
    continuation_service_server::{ContinuationService, ContinuationServiceServer},
};
use futures_util::Stream;
use serde_json::json;
use std::{
    fs,
    net::SocketAddr,
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    },
    time::Duration,
};
use tempfile::TempDir;
use tonic::{Request, Response, Status, Streaming, transport::Server};

type ServerStream =
    Pin<Box<dyn Stream<Item = Result<SessionServerEvent, Status>> + Send + 'static>>;

fn init_git_repo(dir: &Path) {
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-q"]);
    run(&["config", "user.name", "Test"]);
    run(&["config", "user.email", "test@example.com"]);
    fs::write(
        dir.join("lib.rs"),
        "pub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("shared.rs"),
        "fn top() -> i32 { 1 }\n\nfn mid() -> i32 { 2 }\n\nfn bot() -> i32 { 3 }\n",
    )
    .unwrap();
    fs::write(dir.join("clash.rs"), "pub const X: i32 = 1;\n").unwrap();
    fs::write(dir.join("untouched.rs"), "pub const KEEP: bool = true;\n").unwrap();
    run(&["add", "-A"]);
    run(&["commit", "-q", "-m", "init"]);
}

async fn spawn_mock_service<S: ContinuationService + 'static>(
    svc: S,
) -> (SocketAddr, FlareClient, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream_from_listener(listener);
    let task = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(ContinuationServiceServer::new(svc))
            .serve_with_incoming(incoming)
            .await;
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let client = FlareClient::connect(format!("http://{addr}"), None)
        .await
        .unwrap();
    (addr, client, task)
}

fn tokio_stream_from_listener(
    listener: tokio::net::TcpListener,
) -> impl Stream<Item = Result<tokio::net::TcpStream, std::io::Error>> {
    futures_util::stream::unfold(listener, |l| async move {
        match l.accept().await {
            Ok((stream, _)) => Some((Ok(stream), l)),
            Err(err) => Some((Err(err), l)),
        }
    })
}

fn cont_info(id: &str, parent: &str, tokens: u64) -> ContinuationInfo {
    ContinuationInfo {
        continuation_id: id.to_owned(),
        parent_continuation_id: parent.to_owned(),
        consumed_tokens: tokens,
        message_count: 1,
        created_unix_ms: 1,
        model_id: "mock-model".into(),
    }
}

fn extract_delta_text(start: &StartTurn) -> String {
    let mut out = String::new();
    for msg in &start.delta_messages {
        for part in &msg.parts {
            match &part.part {
                Some(message_part::Part::Text(t)) => {
                    out.push_str(t);
                    out.push('\n');
                }
                Some(message_part::Part::ToolResult(tr)) => {
                    out.push_str(&format!(
                        "[tool:{}:{} err={}] {}\n",
                        tr.id, tr.name, tr.is_error, tr.content
                    ));
                }
                _ => {}
            }
        }
    }
    out
}

fn active_fork_call_id(start: &StartTurn) -> Option<String> {
    for msg in &start.delta_messages {
        for part in &msg.parts {
            if let Some(message_part::Part::ToolResult(tr)) = &part.part
                && (tr.content.starts_with("[READ-ONLY TRANSACTION]")
                    || tr.content.starts_with("[EDIT TRANSACTION]")
                    || tr.content.starts_with("[SPECULATIVE TRANSACTION"))
            {
                return Some(tr.id.clone());
            }
        }
    }
    None
}

fn allowed_tools(start: &StartTurn) -> Vec<&str> {
    start
        .tool_choice
        .as_ref()
        .filter(|tc| tc.mode == ToolChoiceMode::ToolChoiceAllowed as i32)
        .map(|tc| tc.allowed_tools.iter().map(String::as_str).collect())
        .unwrap_or_default()
}

fn send_tool_call_turn(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    cont_id: &str,
    calls: Vec<(u32, &str, &str, String)>,
    prompt_tokens: u64,
) {
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 1,
        event: Some(session_server_event::Event::Started(TurnStarted {
            turn_id: format!("t-{cont_id}"),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            speculative_grammar_active: true,
            parent_prefix_tokens: prompt_tokens / 2,
        })),
    }));
    let mut seq = 2u64;
    for (idx, id, name, args) in calls {
        let _ = tx.try_send(Ok(SessionServerEvent {
            sequence: seq,
            event: Some(session_server_event::Event::ToolCallDelta(ToolCallDelta {
                call_index: idx,
                id: id.to_owned(),
                name: name.to_owned(),
                arguments_delta: String::new(),
                completed: true,
                arguments_json: args,
            })),
        }));
        seq += 1;
    }
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: seq,
        event: Some(session_server_event::Event::Completed(TurnCompleted {
            continuation: Some(cont_info(cont_id, "", prompt_tokens + 20)),
            finish_reason: "tool_calls".into(),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            output_tokens: 20,
            ttft_ms: 5,
            elapsed_ms: 10,
        })),
    }));
}

fn send_finish_turn(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    cont_id: &str,
    payload: serde_json::Value,
    prompt_tokens: u64,
) {
    send_tool_call_turn(
        tx,
        cont_id,
        vec![(0, "fin-0", "finish", payload.to_string())],
        prompt_tokens,
    );
}

fn send_text_turn(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    cont_id: &str,
    text: &str,
    prompt_tokens: u64,
) {
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 1,
        event: Some(session_server_event::Event::Started(TurnStarted {
            turn_id: format!("t-{cont_id}"),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            speculative_grammar_active: true,
            parent_prefix_tokens: prompt_tokens / 2,
        })),
    }));
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 2,
        event: Some(session_server_event::Event::TextDelta(TextDelta {
            text: text.to_owned(),
        })),
    }));
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 3,
        event: Some(session_server_event::Event::Completed(TurnCompleted {
            continuation: Some(cont_info(cont_id, "", prompt_tokens + 20)),
            finish_reason: "stop".into(),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            output_tokens: 20,
            ttft_ms: 5,
            elapsed_ms: 10,
        })),
    }));
}

#[tokio::test]
async fn parallel_explore_and_probe_fork_directly_from_trunk_with_exact_prefix_hydrate_pins_and_clean_up() {
    #[derive(Default)]
    struct State {
        created_tools: Vec<(String, Vec<String>, bool)>,
        deleted_ids: Vec<String>,
        trunk_fork_cont_id: Option<String>,
        worker_first_parents: Vec<(String, bool)>,
        main_tool_results_seen: Vec<String>,
        next_id: AtomicUsize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let r = req.into_inner();
            let mut st = self.0.lock().unwrap();
            let seq = st.next_id.fetch_add(1, AtomicOrdering::Relaxed);
            let id = format!("base-{seq}");
            let names: Vec<String> = r.tools.iter().map(|t| t.name.clone()).collect();
            st.created_tools.push((id.clone(), names, r.prefill));
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            let id = format!("app-{seq}");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 120)),
                prompt_tokens: 120,
                reused_tokens: 100,
                elapsed_ms: 2,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    // Every chained turn must inherit declared tools & salt from its parent.
                    assert!(
                        start.tools.is_empty(),
                        "chained StartTurn must not re-declare tools"
                    );
                    assert!(
                        start.cache_salt.is_empty(),
                        "chained StartTurn must inherit parent cache_salt"
                    );

                    let delta = extract_delta_text(&start);
                    let allowed = allowed_tools(&start);
                    let seq = state
                        .lock()
                        .unwrap()
                        .next_id
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    let cont_id = format!("turn-{seq}");

                    if allowed == vec!["explore", "modify", "race"] {
                        if delta.contains("Investigate alpha and beta") {
                            state.lock().unwrap().trunk_fork_cont_id = Some(cont_id.clone());
                            send_tool_call_turn(
                                &tx,
                                &cont_id,
                                vec![
                                    (
                                        0,
                                        "exp-1",
                                        "explore",
                                        json!({"question": "Where is alpha?"}).to_string(),
                                    ),
                                    (
                                        1,
                                        "exp-2",
                                        "explore",
                                        json!({"question": "Where is beta?"}).to_string(),
                                    ),
                                ],
                                200,
                            );
                        } else {
                            assert!(
                                start.require_exact_prefix,
                                "trunk tool-result round must require exact prefix"
                            );
                            state.lock().unwrap().main_tool_results_seen.push(delta);
                            send_text_turn(
                                &tx,
                                &cont_id,
                                "Alpha is at L1-L3, beta is at L5-L7.",
                                400,
                            );
                        }
                    } else if allowed == vec!["read", "shell", "finish"] {
                        assert!(
                            start.tool_choice.as_ref().unwrap().require_tool_call,
                            "worker turns must set require_tool_call=true"
                        );
                        match active_fork_call_id(&start).as_deref() {
                            Some("exp-1") => {
                                state.lock().unwrap().worker_first_parents.push((
                                    start.parent_continuation_id.clone(),
                                    start.require_exact_prefix,
                                ));
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![(
                                        0,
                                        "r-alpha",
                                        "read",
                                        json!({"path": "lib.rs", "start_line": 1, "end_line": 3})
                                            .to_string(),
                                    )],
                                    150,
                                );
                            }
                            Some("exp-2") => {
                                state.lock().unwrap().worker_first_parents.push((
                                    start.parent_continuation_id.clone(),
                                    start.require_exact_prefix,
                                ));
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![(
                                        0,
                                        "sh-beta",
                                        "shell",
                                        json!({"command": "grep -n beta lib.rs", "cwd": null, "timeout_seconds": 10}).to_string(),
                                    )],
                                    150,
                                );
                            }
                            _ if delta.contains("L1: pub fn alpha()") => {
                                assert!(start.require_exact_prefix);
                                // Include both a valid pin and an invalid `.git/HEAD` pin that harness must drop.
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "alpha returns 1",
                                        "pins": [
                                            {"path": "lib.rs", "start_line": 1, "end_line": 3, "note": "alpha definition"},
                                            {"path": ".git/HEAD", "start_line": 1, "end_line": 1, "note": "forbidden"}
                                        ]
                                    }),
                                    180,
                                );
                            }
                            _ if delta.contains("Inspect shared.rs") => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "shared.rs defines top/mid/bot",
                                        "pins": [
                                            {"path": "shared.rs", "start_line": 1, "end_line": 5, "note": "shared funcs"}
                                        ]
                                    }),
                                    140,
                                );
                            }
                            _ if delta.contains("beta")
                                || start.parent_continuation_id.starts_with("app-") =>
                            {
                                assert!(start.require_exact_prefix);
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "beta returns 2",
                                        "pins": [
                                            {"path": "lib.rs", "start_line": 5, "end_line": 7, "note": "beta definition"}
                                        ]
                                    }),
                                    180,
                                );
                            }
                            _ => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({"success": true, "summary": "fallback", "pins": []}),
                                    140,
                                );
                            }
                        }
                    } else {
                        panic!("unexpected allowed_tools: {allowed:?}");
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client).await.unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let turn = session
        .run_turn(
            "Investigate alpha and beta",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(turn.text, "Alpha is at L1-L3, beta is at L5-L7.");
    assert_eq!(turn.tool_cards.len(), 2);

    {
        let st = state.lock().unwrap();
        // Exactly ONE root continuation created with all 8 tools and prefill=true (no W_ro/W_rw!).
        assert_eq!(st.created_tools.len(), 1);
        assert_eq!(
            st.created_tools[0].1,
            vec![
                "explore", "modify", "race", "read", "edit", "write", "shell", "finish"
            ]
        );
        assert!(st.created_tools[0].2);
        // Both parallel explore forks branched directly off the live trunk continuation with
        // require_exact_prefix=true!
        let trunk_fork_id = st.trunk_fork_cont_id.as_deref().unwrap();
        assert_eq!(st.worker_first_parents.len(), 2);
        assert_eq!(st.worker_first_parents[0], (trunk_fork_id.to_owned(), true));
        assert_eq!(st.worker_first_parents[1], (trunk_fork_id.to_owned(), true));

        // Hydrated verbatim lines from disk were injected into main tool results, and `.git/HEAD` was dropped.
        let combined_results = st.main_tool_results_seen.join("\n");
        assert!(combined_results.contains("L1: pub fn alpha() -> i32 {"));
        assert!(combined_results.contains("L5: pub fn beta() -> i32 {"));
        assert!(combined_results.contains("dropped 1 invalid/out-of-repo pin"));
        assert!(!combined_results.contains("refs/heads"));
        assert!(!st.deleted_ids.is_empty(), "worker continuations must be deleted");
    }

    // Live worker tool events streamed under the ForkStarted / ForkCompleted card.
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ForkStarted { kind: ForkKind::Explore, .. })));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::WorkerToolCall { name, .. } if name == "read")));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::WorkerToolCall { name, .. } if name == "shell")));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ForkCompleted { kind: ForkKind::Explore, succeeded: 2, total: 2, .. })));

    // `/probe` runs read-only explore without mutating main trunk continuation ID.
    let trunk_before_probe = session.continuation_id().to_owned();
    let probe = session
        .run_probe("Inspect shared.rs", cancel_rx, &AutoAllowApproval)
        .await
        .unwrap();
    assert_eq!(session.continuation_id(), trunk_before_probe);
    assert!(probe.success);
    assert_eq!(probe.pins.len(), 1);
    assert!(probe.pins[0].snippet.contains("L1: fn top() -> i32 { 1 }"));

    server_task.abort();
}

#[tokio::test]
async fn parallel_modify_3way_merges_writes_conflict_markers_auto_pins_and_discards_failed_worker() {
    #[derive(Default)]
    struct State {
        next_id: AtomicUsize,
        created_count: usize,
        deleted_ids: Vec<String>,
        main_results: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.created_count += 1;
            let seq = st.next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(cont_info(&format!("base-{seq}"), "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                80,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            while let Some(Ok(_)) = s.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&format!("app-{seq}"), "", 90)),
                prompt_tokens: 90,
                reused_tokens: 80,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let delta = extract_delta_text(&start);
                    let allowed = allowed_tools(&start);
                    let seq = state
                        .lock()
                        .unwrap()
                        .next_id
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    let cont_id = format!("t-{seq}");

                    if allowed == vec!["explore", "modify", "race"] {
                        if delta.contains("Run 3 parallel modifies") {
                            send_tool_call_turn(
                                &tx,
                                &cont_id,
                                vec![
                                    (0, "m1", "modify", json!({"task": "WORK_ONE"}).to_string()),
                                    (1, "m2", "modify", json!({"task": "WORK_TWO"}).to_string()),
                                    (2, "m3", "modify", json!({"task": "WORK_FAIL"}).to_string()),
                                ],
                                200,
                            );
                        } else {
                            state.lock().unwrap().main_results.push(delta);
                            send_text_turn(&tx, &cont_id, "Merged cleanly except clash.rs.", 500);
                        }
                    } else {
                        assert!(start.require_exact_prefix);
                        match active_fork_call_id(&start).as_deref() {
                            Some("m1") => {
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![
                                        (0, "e1a", "edit", json!({"path": "shared.rs", "target": "fn top() -> i32 { 1 }", "replacement": "fn top() -> i32 { 10 }"}).to_string()),
                                        (1, "e1b", "edit", json!({"path": "clash.rs", "target": "1", "replacement": "100"}).to_string()),
                                        (2, "w1", "write", json!({"path": "a.txt", "content": "from-1\n"}).to_string()),
                                    ],
                                    120,
                                );
                            }
                            Some("m2") => {
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![
                                        (0, "e2a", "edit", json!({"path": "shared.rs", "target": "fn bot() -> i32 { 3 }", "replacement": "fn bot() -> i32 { 30 }"}).to_string()),
                                        (1, "e2b", "edit", json!({"path": "clash.rs", "target": "1", "replacement": "200"}).to_string()),
                                        (2, "w2", "write", json!({"path": "b.txt", "content": "from-2\n"}).to_string()),
                                    ],
                                    120,
                                );
                            }
                            Some("m3") => {
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![
                                        (0, "ef1", "edit", json!({"path": "untouched.rs", "target": "true", "replacement": "false"}).to_string()),
                                        (1, "wf1", "write", json!({"path": "bad.txt", "content": "must-not-apply\n"}).to_string()),
                                    ],
                                    120,
                                );
                            }
                            _ if delta.contains("wrote a.txt") => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "Updated top and a.txt",
                                        "pins": [{"path": "shared.rs", "start_line": 1, "end_line": 1, "note": "updated top"}]
                                    }),
                                    150,
                                );
                            }
                            _ if delta.contains("wrote b.txt") => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "Updated bot and b.txt",
                                        "pins": [{"path": "shared.rs", "start_line": 5, "end_line": 5, "note": "updated bot"}]
                                    }),
                                    150,
                                );
                            }
                            _ => {
                                // WORK_FAIL reports success: false after editing its isolated overlay.
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": false,
                                        "summary": "tests failed for WORK_FAIL",
                                        "pins": []
                                    }),
                                    150,
                                );
                            }
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let turn = session
        .run_turn(
            "Run 3 parallel modifies",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(turn.text, "Merged cleanly except clash.rs.");
    // Disjoint files + clean 3-way merge on shared.rs applied cleanly!
    assert_eq!(fs::read_to_string(repo.path().join("a.txt")).unwrap(), "from-1\n");
    assert_eq!(fs::read_to_string(repo.path().join("b.txt")).unwrap(), "from-2\n");
    assert_eq!(
        fs::read_to_string(repo.path().join("shared.rs")).unwrap(),
        "fn top() -> i32 { 10 }\n\nfn mid() -> i32 { 2 }\n\nfn bot() -> i32 { 30 }\n"
    );
    // Conflict markers written to disk for clash.rs!
    let clash = fs::read_to_string(repo.path().join("clash.rs")).unwrap();
    assert!(clash.contains("<<<<<<< task 1") && clash.contains(">>>>>>> task 2"));
    // Failed worker contributed ZERO changes!
    assert_eq!(
        fs::read_to_string(repo.path().join("untouched.rs")).unwrap(),
        "pub const KEEP: bool = true;\n"
    );
    assert!(!repo.path().join("bad.txt").exists());

    // Main received conflict listing + auto-pinned conflict hunks from disk, with only 1 root continuation.
    let st = state.lock().unwrap();
    assert_eq!(st.created_count, 1);
    let seen = st.main_results.join("\n");
    assert!(seen.contains("Conflicts (standard conflict markers written to disk):"));
    assert!(seen.contains("clash.rs"));
    assert!(seen.contains("L1: <<<<<<< task 1"));
    assert!(seen.contains("0 file changes were applied"));
    assert!(!st.deleted_ids.is_empty());

    server_task.abort();
}

#[tokio::test]
async fn race_or_join_cancels_siblings_on_first_success_and_all_fail_preserves_repo() {
    #[derive(Default)]
    struct State {
        next_id: AtomicUsize,
        seen_samplings: Vec<Option<SamplingConfig>>,
        cancel_count: AtomicUsize,
        deleted_ids: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(cont_info(&format!("base-{seq}"), "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                80,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            while let Some(Ok(_)) = s.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&format!("app-{seq}"), "", 90)),
                prompt_tokens: 90,
                reused_tokens: 80,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    match msg.event {
                        Some(session_client_event::Event::Cancel(_)) => {
                            state
                                .lock()
                                .unwrap()
                                .cancel_count
                                .fetch_add(1, AtomicOrdering::AcqRel);
                            break;
                        }
                        Some(session_client_event::Event::Start(start)) => {
                            let delta = extract_delta_text(&start);
                            let allowed = allowed_tools(&start);
                            let seq = state
                                .lock()
                                .unwrap()
                                .next_id
                                .fetch_add(1, AtomicOrdering::Relaxed);
                            let cont_id = format!("r-{seq}");

                            if allowed == vec!["explore", "modify", "race"] {
                                if delta.contains("Race winner test") {
                                    send_tool_call_turn(
                                        &tx,
                                        &cont_id,
                                        vec![(
                                            0,
                                            "rc-1",
                                            "race",
                                            json!({"task": "RACE_WIN", "attempts": 3}).to_string(),
                                        )],
                                        200,
                                    );
                                } else if delta.contains("Race all fail test") {
                                    send_tool_call_turn(
                                        &tx,
                                        &cont_id,
                                        vec![(
                                            0,
                                            "rc-2",
                                            "race",
                                            json!({"task": "RACE_FAIL", "attempts": 2}).to_string(),
                                        )],
                                        200,
                                    );
                                } else {
                                    send_text_turn(&tx, &cont_id, "Race complete.", 400);
                                }
                            } else {
                                assert!(start.require_exact_prefix);
                                match active_fork_call_id(&start).as_deref() {
                                    Some("rc-1") => {
                                        state.lock().unwrap().seen_samplings.push(start.sampling);
                                        match start.sampling.as_ref().and_then(|s| s.temperature) {
                                            // Worker 0 (default sampling): fails quickly; must NOT stop siblings.
                                            None => {
                                                send_tool_call_turn(
                                                    &tx,
                                                    &cont_id,
                                                    vec![(
                                                        0,
                                                        "ed-0",
                                                        "edit",
                                                        json!({"path": "clash.rs", "target": "1", "replacement": "10"}).to_string(),
                                                    )],
                                                    120,
                                                );
                                            }
                                            // Worker 1 (temp ~0.4): edits to 42 and wins after slight delay.
                                            Some(t) if t < 0.45 => {
                                                tokio::time::sleep(Duration::from_millis(30)).await;
                                                send_tool_call_turn(
                                                    &tx,
                                                    &cont_id,
                                                    vec![(
                                                        0,
                                                        "ed-1",
                                                        "edit",
                                                        json!({"path": "clash.rs", "target": "1", "replacement": "42"}).to_string(),
                                                    )],
                                                    120,
                                                );
                                            }
                                            // Worker 2 (temp ~0.5): stalls until OR-join cancels it!
                                            Some(_) => {
                                                let _ = tx.try_send(Ok(SessionServerEvent {
                                                    sequence: 1,
                                                    event: Some(
                                                        session_server_event::Event::Started(
                                                            TurnStarted {
                                                                turn_id: format!("slow-{cont_id}"),
                                                                prompt_tokens: 120,
                                                                reused_tokens: 80,
                                                                speculative_grammar_active: true,
                                                                parent_prefix_tokens: 100,
                                                            },
                                                        ),
                                                    ),
                                                }));
                                                // Stay open until CancelTurn arrives from OR-join!
                                            }
                                        }
                                    }
                                    Some("rc-2") => {
                                        send_tool_call_turn(
                                            &tx,
                                            &cont_id,
                                            vec![(
                                                0,
                                                "edf",
                                                "edit",
                                                json!({"path": "clash.rs", "target": "42", "replacement": "999"}).to_string(),
                                            )],
                                            120,
                                        );
                                    }
                                    _ if delta.contains("+pub const X: i32 = 42;") => {
                                        send_finish_turn(
                                            &tx,
                                            &cont_id,
                                            json!({
                                                "success": true,
                                                "summary": "Set X = 42 and verified",
                                                "pins": [{"path": "clash.rs", "start_line": 1, "end_line": 1, "note": "winner"}]
                                            }),
                                            140,
                                        );
                                    }
                                    _ => {
                                        send_finish_turn(
                                            &tx,
                                            &cont_id,
                                            json!({
                                                "success": false,
                                                "summary": "attempt failed",
                                                "pins": []
                                            }),
                                            140,
                                        );
                                    }
                                }
                            }
                        }
                        None => {}
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();

    // 1. Race winner test: attempt 1 wins, cancels stalled attempt 2, applies ONLY 42.
    let turn1 = session
        .run_turn(
            "Race winner test",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(turn1.text, "Race complete.");
    assert_eq!(
        fs::read_to_string(repo.path().join("clash.rs")).unwrap(),
        "pub const X: i32 = 42;\n"
    );
    assert!(events.iter().any(|e| matches!(
        e,
        AgentEvent::ForkCompleted {
            kind: ForkKind::Race,
            succeeded: 1,
            total: 3,
            winner_index: Some(1),
            ..
        }
    )));
    {
        let st = state.lock().unwrap();
        assert_eq!(st.seen_samplings.len(), 3);
        assert!(st.seen_samplings.iter().any(Option::is_none));
        assert!(
            st.seen_samplings
                .iter()
                .filter_map(|s| s.as_ref().and_then(|c| c.temperature))
                .count()
                == 2
        );
        assert!(
            st.cancel_count.load(AtomicOrdering::Acquire) >= 1,
            "OR-join must send CancelTurn to stalled sibling"
        );
    }

    // The winning result reports the losing attempts as negative evidence.
    let race_card = &turn1.tool_cards[0];
    assert!(!race_card.is_error);
    assert!(
        race_card
            .content
            .contains("Other attempts (no changes applied to the repository):"),
        "winner must list the losing attempts: {}",
        race_card.content
    );
    // Attempt 1 failed on its own; attempt 3 was cancelled by the OR-join. Attempt 2 won.
    assert!(
        race_card.content.contains("\n- attempt 1: attempt failed"),
        "winner must report attempt 1's own failure summary: {}",
        race_card.content
    );
    assert!(
        race_card
            .content
            .contains("\n- attempt 3: cancelled when the winner succeeded"),
        "winner must report the OR-join cancelled sibling: {}",
        race_card.content
    );
    assert!(!race_card.content.contains("\n- attempt 2:"));

    // 2. All-fail race test: repo remains untouched at 42.
    let turn2 = session
        .run_turn(
            "Race all fail test",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(turn2.text, "Race complete.");
    assert_eq!(
        fs::read_to_string(repo.path().join("clash.rs")).unwrap(),
        "pub const X: i32 = 42;\n"
    );
    assert!(turn2.tool_cards[0].is_error);
    assert!(turn2.tool_cards[0].content.contains("repository was left untouched"));

    server_task.abort();
}

#[tokio::test]
async fn loop_guard_steer_rewind_fork_and_compaction_work_end_to_end() {
    #[derive(Default)]
    struct State {
        next_id: AtomicUsize,
        turns: Vec<StartTurn>,
        deleted_ids: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: false,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(cont_info(&format!("c-{seq}"), "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            while let Some(Ok(_)) = s.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&format!("app-{seq}"), "", 110)),
                prompt_tokens: 110,
                reused_tokens: 100,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let idx = {
                        let mut st = state.lock().unwrap();
                        let idx = st.turns.len();
                        st.turns.push(start.clone());
                        idx
                    };
                    let cont_id = format!("turn-c-{idx}");
                    let delta = extract_delta_text(&start);

                    if idx == 0 {
                        // Emit clean reasoning prefix followed by a 4x repeating 64-char chunk to trip LoopGuard.
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "loop-t0".into(),
                                prompt_tokens: 200,
                                reused_tokens: 100,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 100,
                            })),
                        }));
                        let clean = "I analyzed the config parser and verified the defaults carefully before answering. ";
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 2,
                            event: Some(session_server_event::Event::ReasoningDelta(
                                ReasoningDelta {
                                    text: clean.into(),
                                },
                            )),
                        }));
                        let repeated =
                            "Wait let me double check the exact same field name over again!! ";
                        for i in 0..5u64 {
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 3 + i,
                                event: Some(session_server_event::Event::ReasoningDelta(
                                    ReasoningDelta {
                                        text: repeated.into(),
                                    },
                                )),
                            }));
                        }
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    } else if idx == 1 {
                        // Recovered turn after LoopGuard break (continue_final_message == "content");
                        // report 900 prompt tokens (>= 85% of 1000) to trigger compaction!
                        send_text_turn(&tx, &cont_id, "Recovered cleanly.", 900);
                    } else if delta.contains("Summarize our session so far") {
                        // Compaction synthesis turn uses TOOL_CHOICE_ALLOWED with empty
                        // allowed_tools and embeds the exact JSON schema in the user delta.
                        assert!(
                            delta.contains("[OUTPUT FORMAT]") && delta.contains("touched_files"),
                            "compaction prompt must carry the exact JSON schema: {delta:?}"
                        );
                        assert_eq!(
                            start.tool_choice.as_ref().unwrap().mode,
                            ToolChoiceMode::ToolChoiceAllowed as i32
                        );
                        assert!(start.tool_choice.as_ref().unwrap().allowed_tools.is_empty());
                        send_text_turn(
                            &tx,
                            &cont_id,
                            &json!({
                                "goal": "Verify loop break and compaction",
                                "completed_edits": ["none"],
                                "open_issues": [],
                                "touched_files": []
                            })
                            .to_string(),
                            920,
                        );
                    } else if delta.contains("Steer me mid-turn") && !delta.contains("Use BTreeMap")
                    {
                        // Hold open briefly so steer arrives mid-stream.
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "steer-hold".into(),
                                prompt_tokens: 200,
                                reused_tokens: 100,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 100,
                            })),
                        }));
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    } else {
                        send_text_turn(&tx, &cont_id, "Steered to BTreeMap.", 250);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client).await.unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    // 1. Turn 1 trips LoopGuard -> restarts with continue_final_message="content" -> compacts at 900/1000.
    let mut ev1 = Vec::new();
    let r1 = session
        .run_turn(
            "Explain defaults",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| ev1.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(r1.text, "Recovered cleanly.");
    assert!(ev1.iter().any(|e| matches!(e, AgentEvent::LoopBroken { .. })));
    assert!(ev1.iter().any(|e| matches!(
        e,
        AgentEvent::ContextCompacted {
            before_tokens: 900,
            after_tokens: 100
        }
    )));
    {
        let st = state.lock().unwrap();
        assert_eq!(st.turns[1].continue_final_message, "content");
    }

    // 2. Turn 2 mid-stream steer.
    let (steer_tx, steer_rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = steer_tx.send("Use BTreeMap".into());
    });
    let mut ev2 = Vec::new();
    let r2 = session
        .run_turn_steerable(
            "Steer me mid-turn",
            AnswerFormat::None,
            cancel_rx,
            Some(steer_rx),
            |ev| ev2.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(r2.text, "Steered to BTreeMap.");
    assert!(ev2.iter().any(|e| matches!(
        e,
        AgentEvent::Steered { message } if message == "Use BTreeMap"
    )));

    // 3. /fork shares continuation_id; /rewind restores git tree OID and earlier continuation.
    let forked = session.fork(Some("branch-a".into())).unwrap();
    assert_eq!(forked.continuation_id, session.continuation_id());
    assert_ne!(forked.session_id, session.session_id());

    fs::write(repo.path().join("clash.rs"), "pub const X: i32 = 777;\n").unwrap();
    let cp = session.rewind(Some(1)).await.unwrap();
    assert_eq!(cp.turn_index, 1);
    assert_eq!(
        fs::read_to_string(repo.path().join("clash.rs")).unwrap(),
        "pub const X: i32 = 1;\n"
    );

    server_task.abort();
}

/// Real bounded-LRU in-memory continuation table for mock gRPC tests so continuation eviction,
/// missing parents (`not_found`), and peak live residency are exercised accurately.
struct BoundedMockStore {
    max_entries: usize,
    tick: u64,
    next_id: usize,
    entries: BTreeMap<String, u64>,
    peak_live: usize,
    evicted_ids: Vec<String>,
    deleted_ids: Vec<String>,
    created_requests: Vec<CreateContinuationRequest>,
}

impl BoundedMockStore {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 1,
            next_id: 1,
            entries: BTreeMap::new(),
            peak_live: 0,
            evicted_ids: Vec::new(),
            deleted_ids: Vec::new(),
            created_requests: Vec::new(),
        }
    }

    fn alloc_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick += 1;
        t
    }

    fn put(&mut self, prefix: &str) -> String {
        while self.entries.len() >= self.max_entries {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, tick)| *tick)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.entries.remove(&oldest);
            self.evicted_ids.push(oldest);
        }
        let id = format!("{prefix}-{}", self.next_id);
        self.next_id += 1;
        let t = self.alloc_tick();
        self.entries.insert(id.clone(), t);
        self.peak_live = self.peak_live.max(self.entries.len());
        id
    }

    fn get(&mut self, id: &str) -> bool {
        let t = self.alloc_tick();
        if let Some(entry_tick) = self.entries.get_mut(id) {
            *entry_tick = t;
            true
        } else {
            false
        }
    }

    fn delete(&mut self, id: &str) -> bool {
        if self.entries.remove(id).is_some() {
            self.deleted_ids.push(id.to_owned());
            true
        } else {
            false
        }
    }

    fn wipe_all(&mut self) {
        self.entries.clear();
    }

    fn live_ids(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
}

fn send_session_error(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    code: &str,
    message: String,
) {
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 1,
        event: Some(session_server_event::Event::Error(crate::proto::SessionError {
            code: code.to_owned(),
            message,
        })),
    }));
}

#[tokio::test]
async fn worker_eagerly_deletes_intermediate_continuations_across_many_rounds_and_shell_appends() {
    struct State {
        store: BoundedMockStore,
        worker_round: usize,
        worker_exact_flags: Vec<bool>,
        worker_empty_delta_after_append: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            let mut parent_id = String::new();
            while let Some(Ok(item)) = stream.next().await {
                if let Some(append_request::Payload::Header(h)) = item.payload {
                    parent_id = h.parent_continuation_id;
                }
            }
            let mut st = self.0.lock().unwrap();
            if !parent_id.is_empty() && !st.store.get(&parent_id) {
                return Err(Status::not_found(format!(
                    "parent continuation {parent_id:?} not found"
                )));
            }
            let id = st.store.put("app");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, &parent_id, 130)),
                prompt_tokens: 130,
                reused_tokens: 120,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"explore") {
                        if delta.contains("Summary:") {
                            let id = st.store.put("trunk-final");
                            drop(st);
                            send_text_turn(&tx, &id, "Deep exploration succeeded.", 220);
                        } else {
                            let id = st.store.put("trunk-call");
                            drop(st);
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-deep",
                                    "explore",
                                    json!({"question": "Run 15 mixed read/shell rounds"}).to_string(),
                                )],
                                150,
                            );
                        }
                    } else {
                        // Explore worker: 15 rounds alternating read and single-shell Append.
                        st.worker_exact_flags.push(start.require_exact_prefix);
                        if start.delta_messages.is_empty() {
                            st.worker_empty_delta_after_append += 1;
                        }
                        let round = st.worker_round;
                        st.worker_round += 1;
                        let id = st.store.put("worker");
                        drop(st);
                        if round < 14 {
                            if round.is_multiple_of(2) {
                                let start = (round / 2) * 20 + 1;
                                let end = start + 19;
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        &format!("r-{round}"),
                                        "read",
                                        json!({"path": "many.txt", "start_line": start, "end_line": end}).to_string(),
                                    )],
                                    160 + round as u64,
                                );
                            } else {
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        &format!("sh-{round}"),
                                        "shell",
                                        json!({"command": format!("echo ok-{round}"), "cwd": ".", "timeout_seconds": null}).to_string(),
                                    )],
                                    160 + round as u64,
                                );
                            }
                        } else {
                            send_finish_turn(
                                &tx,
                                &id,
                                json!({
                                    "success": true,
                                    "summary": "Completed 15 worker rounds with eager cleanup.",
                                    "pins": [{"path": "lib.rs", "start_line": 1, "end_line": 3, "note": "alpha"}]
                                }),
                                180,
                            );
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let many_lines: String = (1..=200).map(|i| format!("line-{i}\n")).collect();
    fs::write(repo.path().join("many.txt"), many_lines).unwrap();

    // Tight 5-entry LRU cap: without eager deletion, 15 rounds + 7 Appends = 22 worker
    // continuations would evict both `root-1` and `trunk-call` mid-turn!
    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(5),
        worker_round: 0,
        worker_exact_flags: Vec::new(),
        worker_empty_delta_after_append: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let res = session
        .run_turn(
            "Run deep explore",
            AnswerFormat::None,
            cancel_rx,
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Deep exploration succeeded.");
    assert!(!res.tool_cards[0].is_error);
    let worker_turn_events = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::WorkerTurnCompleted { .. }))
        .count();
    assert_eq!(worker_turn_events, 15);

    let st = state.lock().unwrap();
    assert!(
        st.store.evicted_ids.is_empty(),
        "zero LRU evictions should occur with eager deletion, evicted={:?}",
        st.store.evicted_ids
    );
    assert!(
        st.store.peak_live <= 4,
        "peak live continuations must stay O(1) across 22 worker continuations, got {}",
        st.store.peak_live
    );
    assert_eq!(st.worker_exact_flags.len(), 15);
    assert!(
        st.worker_exact_flags.iter().all(|&req| req),
        "every worker round including post-Append turns must enforce require_exact_prefix"
    );
    assert_eq!(st.worker_empty_delta_after_append, 7);
    let live = st.store.live_ids();
    assert_eq!(
        live.len(),
        2,
        "only root pre-turn checkpoint and final trunk continuation should remain live: {live:?}"
    );

    server_task.abort();
}

#[tokio::test]
async fn cancelled_turn_cleans_up_ephemeral_continuations_and_preserves_next_turn_and_fork() {
    struct State {
        store: BoundedMockStore,
        cancel_turn_round: usize,
        saw_post_cancel_fork_exact: bool,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let should_stall = {
                        let mut st = state.lock().unwrap();
                        if !st.store.get(&parent) {
                            send_session_error(
                                &tx,
                                "not_found",
                                format!("parent continuation {parent:?} not found"),
                            );
                            continue;
                        }

                        if tools.contains(&"explore") {
                            if delta.contains("cancel me") {
                                st.cancel_turn_round = 1;
                                let id = st.store.put("ephemeral-r1");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "exp-c1",
                                        "explore",
                                        json!({"question": "Quick read before cancel"}).to_string(),
                                    )],
                                    120,
                                );
                                false
                            } else if delta.contains("Quick read summary") {
                                // Round 2 of the cancelled turn: stall until client sends CancelTurn.
                                st.cancel_turn_round = 2;
                                let _ = tx.try_send(Ok(SessionServerEvent {
                                    sequence: 1,
                                    event: Some(session_server_event::Event::Started(
                                        TurnStarted {
                                            turn_id: "stall-r2".into(),
                                            prompt_tokens: 150,
                                            reused_tokens: 120,
                                            speculative_grammar_active: true,
                                            parent_prefix_tokens: 120,
                                        },
                                    )),
                                }));
                                true
                            } else if delta.contains("think of a number") {
                                let id = st.store.put("num-trunk");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "exp-num",
                                        "explore",
                                        json!({"question": "Return the number"}).to_string(),
                                    )],
                                    120,
                                );
                                false
                            } else {
                                let id = st.store.put("num-final");
                                send_text_turn(&tx, &id, "The fork returned 42791.", 160);
                                false
                            }
                        } else {
                            let id = st.store.put("w");
                            if active_fork_call_id(&start).as_deref() == Some("exp-num") {
                                st.saw_post_cancel_fork_exact = start.require_exact_prefix;
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "42791", "pins": []}),
                                    140,
                                );
                            } else {
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "Quick read summary", "pins": []}),
                                    140,
                                );
                            }
                            false
                        }
                    };
                    if should_stall {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        cancel_turn_round: 0,
        saw_post_cancel_fork_exact: false,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let root_cont = session.continuation_id().to_owned();

    // 1. Run Turn 1 and cancel as soon as Round 2 starts (after Round 1 explore finished).
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let cancel_trigger = cancel_tx.clone();
    let cancelled_turn = session
        .run_turn(
            "please cancel me",
            AnswerFormat::None,
            cancel_rx,
            move |ev| {
                if let AgentEvent::TurnStarted { turn_id, .. } = ev
                    && turn_id == "stall-r2"
                {
                    let _ = cancel_trigger.send(true);
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(cancelled_turn.cancelled);
    assert_eq!(session.continuation_id(), root_cont);
    assert!(
        session.checkpoints().is_empty(),
        "read-only cancelled turn must pop its uncommitted checkpoint"
    );
    {
        let st = state.lock().unwrap();
        assert_eq!(
            st.store.live_ids(),
            vec![root_cont.clone()],
            "ephemeral trunk and worker continuations from cancelled turn must be deleted"
        );
    }

    // 2. Immediately run Turn 2 off the preserved root continuation and fork `explore`.
    let (_cancel_tx2, cancel_rx2) = watch::channel(false);
    let follow_up = session
        .run_turn(
            "do this test: think of a number and explore",
            AnswerFormat::None,
            cancel_rx2,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(!follow_up.cancelled);
    assert_eq!(follow_up.text, "The fork returned 42791.");
    assert!(state.lock().unwrap().saw_post_cancel_fork_exact);

    server_task.abort();
}

#[tokio::test]
async fn evicted_trunk_continuation_recovers_automatically_on_next_turn_and_probe() {
    struct State {
        store: BoundedMockStore,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"explore") {
                        if delta.contains("Turn 1") {
                            let id = st.store.put("t1-call");
                            drop(st);
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "explore",
                                    json!({"question": "Check alpha"}).to_string(),
                                )],
                                120,
                            );
                        } else if delta.contains("alpha returns 1") {
                            let id = st.store.put("t1-final");
                            drop(st);
                            send_text_turn(&tx, &id, "Turn 1 complete.", 150);
                        } else {
                            let id = st.store.put("t2-final");
                            drop(st);
                            send_text_turn(&tx, &id, "Recovered seamlessly after eviction.", 180);
                        }
                    } else {
                        let id = st.store.put("w");
                        drop(st);
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "alpha returns 1",
                                "pins": [{"path": "lib.rs", "start_line": 1, "end_line": 3, "note": "alpha"}]
                            }),
                            140,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    // Turn 1 populates transcript_fallback with user, assistant(tool_call), tool, assistant.
    let t1 = session
        .run_turn(
            "Turn 1",
            AnswerFormat::None,
            cancel_rx.clone(),
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(t1.text, "Turn 1 complete.");

    // Simulate server restart / LRU eviction wiping every continuation on the server.
    state.lock().unwrap().store.wipe_all();

    let mut t2_events = Vec::new();
    let t2 = session
        .run_turn(
            "Turn 2 after server restart",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| t2_events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(t2.text, "Recovered seamlessly after eviction.");
    assert!(
        t2_events.iter().any(|e| matches!(
            e,
            AgentEvent::Warning { message } if message.contains("was missing; rebuilt")
        )),
        "not_found recovery must emit a visible warning"
    );

    // Verify rebuilt CreateContinuation preserved all 8 tools plus the assistant ToolCall chain.
    {
        let st = state.lock().unwrap();
        assert_eq!(st.store.created_requests.len(), 2);
        let rebuilt_req = &st.store.created_requests[1];
        assert!(rebuilt_req.prefill);
        assert_eq!(rebuilt_req.tools.len(), 8);
        assert!(
            rebuilt_req.messages.iter().any(|m| {
                m.parts
                    .iter()
                    .any(|p| matches!(p.part, Some(message_part::Part::ToolCall(_))))
            }),
            "rebuilt continuation must preserve assistant ToolCall parts"
        );
    }

    // Wipe again and verify `/probe` also recovers cleanly from NotFound.
    state.lock().unwrap().store.wipe_all();
    let mut probe_events = Vec::new();
    let probe = session
        .run_probe_with_events(
            "Check alpha again",
            cancel_rx,
            |ev| probe_events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(probe.success);
    assert_eq!(probe.pins.len(), 1);
    assert!(probe_events.iter().any(|e| matches!(
        e,
        AgentEvent::Warning { message } if message.contains("was missing; rebuilt")
    )));

    server_task.abort();
}

#[tokio::test]
async fn cancelled_turn_after_modify_keeps_rewind_checkpoint_and_rewinds_files() {
    struct State {
        store: BoundedMockStore,
        worker_step: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let should_stall = {
                        let mut st = state.lock().unwrap();
                        if !st.store.get(&parent) {
                            send_session_error(
                                &tx,
                                "not_found",
                                format!("parent continuation {parent:?} not found"),
                            );
                            continue;
                        }

                        if tools.contains(&"modify") {
                            if delta.contains("Updated alpha") {
                                let _ = tx.try_send(Ok(SessionServerEvent {
                                    sequence: 1,
                                    event: Some(session_server_event::Event::Started(
                                        TurnStarted {
                                            turn_id: "cancel-after-modify".into(),
                                            prompt_tokens: 160,
                                            reused_tokens: 130,
                                            speculative_grammar_active: true,
                                            parent_prefix_tokens: 130,
                                        },
                                    )),
                                }));
                                true
                            } else {
                                let id = st.store.put("ephemeral-mod");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "mod-1",
                                        "modify",
                                        json!({"task": "Change alpha to return 99"}).to_string(),
                                    )],
                                    120,
                                );
                                false
                            }
                        } else {
                            let step = st.worker_step;
                            st.worker_step += 1;
                            let id = st.store.put("w");
                            if step == 0 {
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "ed-1",
                                        "edit",
                                        json!({
                                            "path": "lib.rs",
                                            "target": "pub fn alpha() -> i32 {\n    1\n}",
                                            "replacement": "pub fn alpha() -> i32 {\n    99\n}"
                                        })
                                        .to_string(),
                                    )],
                                    130,
                                );
                            } else {
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "Updated alpha to 99", "pins": []}),
                                    140,
                                );
                            }
                            false
                        }
                    };
                    if should_stall {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let original_lib = fs::read_to_string(repo.path().join("lib.rs")).unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        worker_step: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let cancel_trigger = cancel_tx.clone();
    let res = session
        .run_turn(
            "Modify alpha then cancel",
            AnswerFormat::None,
            cancel_rx,
            move |ev| {
                if let AgentEvent::TurnStarted { turn_id, .. } = ev
                    && turn_id == "cancel-after-modify"
                {
                    let _ = cancel_trigger.send(true);
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(res.cancelled);
    assert!(
        fs::read_to_string(repo.path().join("lib.rs"))
            .unwrap()
            .contains("99")
    );
    assert_eq!(
        session.checkpoints().len(),
        1,
        "cancelled turn that already wrote repo edits must retain its pre-turn checkpoint for /rewind"
    );

    session.rewind(None).await.unwrap();
    assert_eq!(
        fs::read_to_string(repo.path().join("lib.rs")).unwrap(),
        original_lib
    );

    server_task.abort();
}

#[tokio::test]
async fn multi_round_trunk_eagerly_deletes_superseded_trunk_continuations() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"explore") {
                        let round = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put(&format!("trunk-r{round}"));
                        drop(st);
                        if round < 4 {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    &format!("exp-r{round}"),
                                    "explore",
                                    json!({"question": format!("Round {round}")}).to_string(),
                                )],
                                120 + round as u64 * 10,
                            );
                        } else {
                            send_text_turn(&tx, &id, "All 4 rounds complete.", 180);
                        }
                    } else {
                        let id = st.store.put("w");
                        drop(st);
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({"success": true, "summary": "round ok", "pins": []}),
                            150,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    // Tight 4-entry LRU cap across 4 trunk rounds + 4 explore forks (9 continuations total).
    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(4),
        trunk_round: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Run 4 trunk rounds",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(res.text, "All 4 rounds complete.");
    assert_eq!(res.tool_rounds, 4);

    let st = state.lock().unwrap();
    assert!(
        st.store.evicted_ids.is_empty(),
        "zero LRU evictions should occur across multi-round trunk turns, evicted={:?}",
        st.store.evicted_ids
    );
    assert!(
        st.store.peak_live <= 3,
        "peak live continuations must stay <= 3, got {}",
        st.store.peak_live
    );
    let live = st.store.live_ids();
    assert_eq!(
        live.len(),
        2,
        "only pre-turn root and final trunk continuation should remain live: {live:?}"
    );

    server_task.abort();
}

#[test]
fn fork_activation_deltas_unambiguously_identify_active_call_without_relying_on_call_ids() {
    let calls = vec![
        make_tool_call_part("c1", "modify", r#"{"task":"FEATURE A: indexes"}"#),
        make_tool_call_part("c2", "modify", r#"{"task":"FEATURE B: transactions"}"#),
        make_tool_call_part("c3", "modify", r#"{"task":"FEATURE C: CLI binary"}"#),
    ];
    let deltas = build_fork_activation_deltas(
        &calls,
        "c2",
        "FEATURE B: transactions",
        "[FORK: modify active]",
    );
    assert_eq!(deltas.len(), 3);
    let texts: Vec<String> = deltas
        .into_iter()
        .map(|m| match &m.parts[0].part {
            Some(message_part::Part::ToolResult(tr)) => tr.content.clone(),
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect();
    assert!(texts[0].contains("SKIP"));
    assert!(texts[0].contains("call 1 of 3"));
    assert!(texts[0].contains("call 2 of 3"));
    assert!(texts[0].contains("FEATURE B: transactions"));

    assert!(texts[1].contains("ACTIVE CALL 2 OF 3"));
    assert!(texts[1].contains("FEATURE B: transactions"));
    assert!(!texts[1].contains("FEATURE C"));

    assert!(texts[2].contains("SKIP"));
    assert!(texts[2].contains("call 3 of 3"));
    assert!(texts[2].contains("call 2 of 3"));
    assert!(texts[2].contains("FEATURE B: transactions"));

    // Single-call activation must also echo the active transaction scope.
    let single = vec![make_tool_call_part(
        "only",
        "explore",
        r#"{"question":"Check Cargo.toml dependencies"}"#,
    )];
    let single_deltas = build_fork_activation_deltas(
        &single,
        "only",
        "Check Cargo.toml dependencies",
        "[READ-ONLY TRANSACTION]",
    );
    assert_eq!(single_deltas.len(), 1);
    let single_text = match &single_deltas[0].parts[0].part {
        Some(message_part::Part::ToolResult(tr)) => tr.content.clone(),
        other => panic!("expected ToolResult, got {other:?}"),
    };
    assert!(single_text.contains("ACTIVE TRANSACTION SCOPE: Check Cargo.toml dependencies"));
}

#[tokio::test]
async fn loop_guard_on_strict_tools_avoids_continue_final_message_on_trunk_and_worker() {
    struct State {
        store: BoundedMockStore,
        trunk_attempts: usize,
        worker_attempts: usize,
        saw_continue_final_message: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-strict-qwen".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "qwen_coder".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let should_stall = {
                        let mut st = state.lock().unwrap();
                        if !st.store.get(&parent) {
                            send_session_error(
                                &tx,
                                "not_found",
                                format!("parent continuation {parent:?} not found"),
                            );
                            continue;
                        }
                        st.saw_continue_final_message
                            .push(start.continue_final_message.clone());
                        // Reject continue_final_message with strict_tools, matching real Helios.
                        if !start.continue_final_message.is_empty() {
                            send_session_error(
                                &tx,
                                "internal",
                                "structured output cannot continue an existing assistant message"
                                    .into(),
                            );
                            continue;
                        }

                        let emit_loop = |tx: &mpsc::Sender<Result<SessionServerEvent, Status>>| {
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Started(TurnStarted {
                                    turn_id: "loop-strict".into(),
                                    prompt_tokens: 150,
                                    reused_tokens: 100,
                                    speculative_grammar_active: true,
                                    parent_prefix_tokens: 100,
                                })),
                            }));
                            let clean = "I inspected the parser carefully and verified the AST enum before looping. ";
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 2,
                                event: Some(session_server_event::Event::ReasoningDelta(
                                    ReasoningDelta {
                                        text: clean.into(),
                                    },
                                )),
                            }));
                            let rep = "Wait let me double check the exact same SQL token rule again!! ";
                            for i in 0..5u64 {
                                let _ = tx.try_send(Ok(SessionServerEvent {
                                    sequence: 3 + i,
                                    event: Some(session_server_event::Event::ReasoningDelta(
                                        ReasoningDelta { text: rep.into() },
                                    )),
                                }));
                            }
                        };

                        if tools.contains(&"explore") {
                            let attempt = st.trunk_attempts;
                            st.trunk_attempts += 1;
                            if attempt == 0 {
                                emit_loop(&tx);
                                true
                            } else if attempt == 1 {
                                assert!(
                                    delta.contains("repetition loop"),
                                    "strict-tools loop recovery must use a User nudge: {delta:?}"
                                );
                                let id = st.store.put("trunk-call");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "exp-strict",
                                        "explore",
                                        json!({"question": "Trigger worker loop too"}).to_string(),
                                    )],
                                    160,
                                );
                                false
                            } else {
                                let id = st.store.put("trunk-final");
                                send_text_turn(&tx, &id, "Both trunk and worker recovered cleanly.", 200);
                                false
                            }
                        } else {
                            let attempt = st.worker_attempts;
                            st.worker_attempts += 1;
                            if attempt == 0 {
                                emit_loop(&tx);
                                true
                            } else {
                                assert!(
                                    delta.contains("repetition loop"),
                                    "strict-tools worker loop recovery must use a User nudge: {delta:?}"
                                );
                                let id = st.store.put("w-recovered");
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "worker recovered", "pins": []}),
                                    180,
                                );
                                false
                            }
                        }
                    };
                    if should_stall {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        trunk_attempts: 0,
        worker_attempts: 0,
        saw_continue_final_message: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let res = session
        .run_turn(
            "Test strict loop recovery",
            AnswerFormat::None,
            cancel_rx,
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Both trunk and worker recovered cleanly.");
    assert!(!res.tool_cards[0].is_error);
    let loop_broken_count = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::LoopBroken { kept_reasoning_chars: 0, .. }))
        .count();
    assert_eq!(
        loop_broken_count, 2,
        "both trunk and worker must emit LoopBroken with kept_reasoning_chars=0 under strict_tools"
    );
    {
        let st = state.lock().unwrap();
        assert!(
            st.saw_continue_final_message.iter().all(String::is_empty),
            "must never send continue_final_message when strict_tools is true: {:?}",
            st.saw_continue_final_message
        );
    }

    server_task.abort();
}

#[tokio::test]
async fn output_schema_instructs_user_delta_and_repeated_identical_tool_calls_break_cleanly() {
    struct State {
        store: BoundedMockStore,
        trunk_starts: Vec<StartTurn>,
        worker_rounds: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"explore") {
                        st.trunk_starts.push(start.clone());
                        let id = st.store.put("t");
                        drop(st);
                        if delta.contains("Repeated identical tool call detected") {
                            send_text_turn(&tx, &id, r#"{"ok":true}"#, 200);
                        } else {
                            // Repeat the exact same explore call across rounds until nudged.
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "dup-exp",
                                    "explore",
                                    json!({"question": "ez merge"}).to_string(),
                                )],
                                150,
                            );
                        }
                    } else {
                        st.worker_rounds += 1;
                        let id = st.store.put("w");
                        drop(st);
                        // Worker repeats the exact same read call forever; harness must break it
                        // cleanly after 4 consecutive identical rounds without spinning forever.
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "dup-read",
                                "read",
                                json!({"path": "lib.rs", "start_line": 1, "end_line": 2}).to_string(),
                            )],
                            160,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        trunk_starts: Vec::new(),
        worker_rounds: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    })
    .to_string();

    let res = session
        .run_turn(
            "Verify and return JSON",
            AnswerFormat::JsonSchema(schema.clone()),
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, r#"{"ok":true}"#);
    assert_eq!(res.tool_rounds, 3);
    assert!(
        res.tool_cards[0]
            .content
            .contains("worker repeated identical tool calls across 4 consecutive rounds")
    );
    assert!(
        res.tool_cards[2]
            .content
            .contains("Repeated identical tool call detected")
    );
    assert!(res.tool_cards[2].content.contains("[OUTPUT FORMAT]"));

    {
        let st = state.lock().unwrap();
        let first_delta = extract_delta_text(&st.trunk_starts[0]);
        assert!(
            first_delta.contains("[OUTPUT FORMAT]") && first_delta.contains(&schema),
            "first user delta must carry the AnswerFormat schema when TOOL_CHOICE_ALLOWED preserves system prefix: {first_delta:?}"
        );
        // First 2 identical trunk rounds each ran the looping worker (4 worker rounds each = 8);
        // the 3rd identical trunk round returned the error nudge directly without spawning a 3rd fork.
        assert_eq!(st.worker_rounds, 8);
    }

    server_task.abort();
}

#[tokio::test]
async fn lark_answer_format_defers_to_tool_free_final_turn_under_strict_tools() {
    struct State {
        store: BoundedMockStore,
        trunk_starts: Vec<StartTurn>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }
                    // Reject Lark + active strict tools just like real Helios on tag-delimited models.
                    if !tools.is_empty()
                        && matches!(
                            start.answer_constraint.as_ref().and_then(|c| c.constraint.as_ref()),
                            Some(answer_constraint::Constraint::Lark(_))
                        )
                    {
                        send_session_error(
                            &tx,
                            "invalid_argument",
                            "custom Lark response grammars cannot be combined with strict function tools on tag-delimited models".into(),
                        );
                        continue;
                    }

                    if tools.contains(&"explore") {
                        st.trunk_starts.push(start.clone());
                        let round = st.trunk_starts.len();
                        let id = st.store.put(&format!("t-{round}"));
                        drop(st);
                        if round == 1 {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-lark",
                                    "explore",
                                    json!({"question": "Count tests"}).to_string(),
                                )],
                                120,
                            );
                        } else {
                            send_text_turn(&tx, &id, "Found 64 passing tests.", 160);
                        }
                    } else if tools.is_empty() {
                        st.trunk_starts.push(start.clone());
                        let id = st.store.put("t-lark");
                        drop(st);
                        send_text_turn(&tx, &id, "TESTS=64 STATUS=PASS", 190);
                    } else {
                        let id = st.store.put("w");
                        drop(st);
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({"success": true, "summary": "64 passed", "pins": []}),
                            140,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        trunk_starts: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let lark = "start: \"TESTS=\" /[0-9]+/ \" STATUS=\" (\"PASS\" | \"FAIL\")".to_owned();

    let res = session
        .run_turn(
            "Count tests and report status",
            AnswerFormat::Lark(lark.clone()),
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "TESTS=64 STATUS=PASS");
    let st = state.lock().unwrap();
    assert_eq!(st.trunk_starts.len(), 3);
    assert!(st.trunk_starts[0].answer_constraint.is_none());
    assert!(st.trunk_starts[1].answer_constraint.is_none());
    assert!(matches!(
        st.trunk_starts[2]
            .answer_constraint
            .as_ref()
            .and_then(|c| c.constraint.as_ref()),
        Some(answer_constraint::Constraint::Lark(src)) if src == &lark
    ));
    assert!(allowed_tools(&st.trunk_starts[2]).is_empty());
    assert_eq!(
        st.store.live_ids().len(),
        2,
        "intermediate pre-Lark trunk continuations must be eagerly deleted"
    );

    server_task.abort();
}

#[tokio::test]
async fn worker_blocks_redundant_rereads_and_jittered_read_cycles_while_allowing_post_edit_rereads() {
    struct State {
        store: BoundedMockStore,
        explore_round: usize,
        modify_round: usize,
        explore_tool_results: Vec<(bool, String)>,
        modify_tool_results: Vec<(bool, String)>,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = self.0.lock().unwrap().store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            if !self.0.lock().unwrap().store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let deleted = self
                .0
                .lock()
                .unwrap()
                .store
                .delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted }))
        }

        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        type SessionStream = Pin<Box<dyn Stream<Item = Result<SessionServerEvent, Status>> + Send>>;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(64);
            tokio::spawn(async move {
                while let Some(Ok(ev)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = ev.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let is_trunk = tools.contains(&"explore");
                    let is_modify = tools.contains(&"edit");
                    let mut st = state.lock().unwrap();
                    if is_trunk {
                        let id = st.store.put("trunk");
                        let has_explore_res = start.delta_messages.iter().any(|m| {
                            m.parts.iter().any(|p| {
                                matches!(
                                    &p.part,
                                    Some(message_part::Part::ToolResult(tr)) if tr.name == "explore"
                                )
                            })
                        });
                        let has_modify_res = start.delta_messages.iter().any(|m| {
                            m.parts.iter().any(|p| {
                                matches!(
                                    &p.part,
                                    Some(message_part::Part::ToolResult(tr)) if tr.name == "modify"
                                )
                            })
                        });
                        drop(st);
                        if has_modify_res {
                            send_text_turn(&tx, &id, "Done.", 180);
                        } else if has_explore_res {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "mod-1",
                                    "modify",
                                    json!({"task": "Update lib.rs and re-read it"}).to_string(),
                                )],
                                150,
                            );
                        } else {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "explore",
                                    json!({"question": "Inspect lib.rs"}).to_string(),
                                )],
                                120,
                            );
                        }
                    } else if !is_modify {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part
                                    && tr.name == "read"
                                {
                                    st.explore_tool_results
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.explore_round;
                        st.explore_round += 1;
                        let id = st.store.put("exp-w");
                        drop(st);
                        let (s, e) = match r {
                            0 => (1, 50),
                            1 => (10, 10),
                            2 => (10, 12),
                            3 => (10, 10),
                            _ => (10, 11),
                        };
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                &format!("rd-{r}"),
                                "read",
                                json!({"path": "src/big.rs", "start_line": s, "end_line": e})
                                    .to_string(),
                            )],
                            140 + r as u64,
                        );
                    } else {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part
                                    && tr.name == "read"
                                {
                                    st.modify_tool_results
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.modify_round;
                        st.modify_round += 1;
                        let id = st.store.put("mod-w");
                        drop(st);
                        match r {
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "mr-0",
                                    "read",
                                    json!({"path": "src/big.rs", "start_line": 1, "end_line": 50})
                                        .to_string(),
                                )],
                                160,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "me-1",
                                    "edit",
                                    json!({"path": "src/big.rs", "target": "line 10", "replacement": "line 10 updated"})
                                        .to_string(),
                                )],
                                170,
                            ),
                            2 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "mr-2",
                                    "read",
                                    json!({"path": "src/big.rs", "start_line": 1, "end_line": 50})
                                        .to_string(),
                                )],
                                180,
                            ),
                            _ => send_finish_turn(
                                &tx,
                                &id,
                                json!({"success": true, "summary": "Edited and verified.", "pins": []}),
                                190,
                            ),
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::create_dir_all(repo.path().join("src")).unwrap();
    let big_src: String = (1..=60).map(|i| format!("// line {i}\n")).collect();
    fs::write(repo.path().join("src/big.rs"), big_src).unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        explore_round: 0,
        modify_round: 0,
        explore_tool_results: Vec::new(),
        modify_tool_results: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Check then edit src/big.rs",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Done.");
    assert!(
        res.tool_cards[0]
            .content
            .contains("worker repeatedly re-read unchanged file ranges"),
        "expected redundant-read termination, got: {}",
        res.tool_cards[0].content
    );
    assert!(!res.tool_cards[1].is_error, "modify worker must succeed");

    let st = state.lock().unwrap();
    assert_eq!(st.explore_round, 5, "jittered redundant read loop must terminate on 4th strike");
    assert_eq!(st.explore_tool_results.len(), 4);
    assert!(!st.explore_tool_results[0].0, "initial read succeeds");
    assert!(st.explore_tool_results[1].0 && st.explore_tool_results[1].1.contains("Redundant read"));
    assert!(st.explore_tool_results[2].0 && st.explore_tool_results[2].1.contains("Redundant read"));
    assert!(st.explore_tool_results[3].0 && st.explore_tool_results[3].1.contains("Redundant read"));

    assert_eq!(st.modify_tool_results.len(), 2);
    assert!(!st.modify_tool_results[0].0, "initial modify read succeeds");
    assert!(
        !st.modify_tool_results[1].0 && st.modify_tool_results[1].1.contains("line 10 updated"),
        "post-edit re-read must succeed after workspace mutation"
    );

    server_task.abort();
}

#[tokio::test]
async fn explore_guard_blocks_readonly_writes_and_consecutive_noop_shells_with_explicit_redirect() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        explore_one_round: usize,
        explore_two_round: usize,
        explore_one_deltas: Vec<(bool, String)>,
        explore_two_deltas: Vec<(bool, String)>,
        appended_texts: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 32_768,
                max_concurrency: 4,
                strict_tools: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = self.0.lock().unwrap().store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            if self.0.lock().unwrap().store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 80)))
            } else {
                Err(Status::not_found(format!("continuation {id} not found")))
            }
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let deleted = self
                .0
                .lock()
                .unwrap()
                .store
                .delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            let mut parent = String::new();
            let mut appended = String::new();
            while let Some(Ok(item)) = s.next().await {
                match item.payload {
                    Some(append_request::Payload::Header(h)) => {
                        parent = h.parent_continuation_id;
                    }
                    Some(append_request::Payload::Chunk(c)) => {
                        appended.push_str(&c.text);
                    }
                    None => {}
                }
            }
            let mut st = self.0.lock().unwrap();
            st.appended_texts.push(appended);
            let id = st.store.put("append");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, &parent, 120)),
                prompt_tokens: 120,
                reused_tokens: 80,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let mut st = state.lock().unwrap();
                    let parent = start.parent_continuation_id.clone();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", format!("missing {parent}"));
                        continue;
                    }

                    if tools.contains(&"explore") {
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put("trunk");
                        drop(st);
                        match r {
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-ro",
                                    "explore",
                                    json!({"question": "Inspect lib.rs only"}).to_string(),
                                )],
                                120,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-noop",
                                    "explore",
                                    json!({"question": "Check directory layout"}).to_string(),
                                )],
                                150,
                            ),
                            _ => send_text_turn(&tx, &id, "Both explore guards verified.", 180),
                        }
                    } else if st.trunk_round == 1 {
                        // First explore: read (sees scope reminder), write attempt (gets EROFS
                        // redirect), then two no-op echo probes (nudged on #1 after EROFS,
                        // terminated on #2).
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.explore_one_deltas
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.explore_one_round;
                        st.explore_one_round += 1;
                        let id = st.store.put("exp1");
                        drop(st);
                        match r {
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "r1",
                                    "read",
                                    json!({"path": "lib.rs", "start_line": 1, "end_line": 10})
                                        .to_string(),
                                )],
                                130,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "w1",
                                    "shell",
                                    json!({"command": "touch lib.rs.probe", "cwd": ".", "timeout_seconds": null})
                                        .to_string(),
                                )],
                                135,
                            ),
                            2 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "n1",
                                    "shell",
                                    json!({"command": "echo switching to modify", "cwd": ".", "timeout_seconds": null})
                                        .to_string(),
                                )],
                                140,
                            ),
                            _ => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "n2",
                                    "shell",
                                    json!({"command": "echo still stuck", "cwd": ".", "timeout_seconds": null})
                                        .to_string(),
                                )],
                                145,
                            ),
                        }
                    } else {
                        // Second explore: 1st echo allowed, real `ls` resets counter, then 3
                        // consecutive echoes -> #1 allowed, #2 nudged, #3 terminated.
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.explore_two_deltas
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.explore_two_round;
                        st.explore_two_round += 1;
                        let id = st.store.put("exp2");
                        drop(st);
                        let cmd = match r {
                            0 => "echo warmup",
                            1 => "ls -1",
                            2 => "echo probe-1",
                            3 => "echo probe-2",
                            _ => "echo probe-3",
                        };
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                &format!("s-{r}"),
                                "shell",
                                json!({"command": cmd, "cwd": ".", "timeout_seconds": null})
                                    .to_string(),
                            )],
                            160 + r as u64,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        explore_one_round: 0,
        explore_two_round: 0,
        explore_one_deltas: Vec::new(),
        explore_two_deltas: Vec::new(),
        appended_texts: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Verify explore guards",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Both explore guards verified.");
    assert!(
        res.tool_cards[0]
            .content
            .contains("consecutive no-op shell commands"),
        "expected no-op termination after EROFS, got: {}",
        res.tool_cards[0].content
    );
    assert!(
        res.tool_cards[1]
            .content
            .contains("consecutive no-op shell commands"),
        "expected no-op termination on 3rd consecutive echo, got: {}",
        res.tool_cards[1].content
    );
    assert!(!repo.path().join("lib.rs.probe").exists());

    let st = state.lock().unwrap();
    assert_eq!(st.explore_one_round, 4);
    // Delta 0: activation with scope; Delta 1: read with scope reminder; Delta 2: EROFS redirect;
    // Delta 3: immediate no-op shell nudge after EROFS.
    assert!(st.explore_one_deltas[0].1.contains("ACTIVE TRANSACTION SCOPE: Inspect lib.rs only"));
    assert!(st.explore_one_deltas[1].1.contains("`read`, `shell`, `finish`"));
    assert!(st.explore_one_deltas[1].1.contains("Inspect lib.rs only"));
    assert!(
        st.explore_one_deltas[2].0
            && st.explore_one_deltas[2]
                .1
                .contains("[READ-ONLY TRANSACTION — WRITE BLOCKED]"),
        "expected EROFS redirect, got: {:?}",
        st.explore_one_deltas[2]
    );
    assert!(
        st.explore_one_deltas[3].0
            && st.explore_one_deltas[3]
                .1
                .contains("No-op shell command blocked"),
        "expected immediate no-op nudge after EROFS, got: {:?}",
        st.explore_one_deltas[3]
    );

    assert_eq!(st.explore_two_round, 5);
    // Delta 0 is activation; rounds 0, 1, 2 used Append (no delta); round 3 (2nd consecutive
    // echo after ls reset) produced the no-op nudge delta!
    assert_eq!(st.explore_two_deltas.len(), 2);
    assert!(
        st.explore_two_deltas[1].0
            && st.explore_two_deltas[1]
                .1
                .contains("No-op shell command blocked"),
        "expected no-op nudge on 2nd consecutive echo, got: {:?}",
        st.explore_two_deltas[1]
    );
    assert!(
        st.appended_texts
            .iter()
            .any(|t| t.contains("`read`, `shell`, `finish`") && t.contains("Check directory layout")),
        "explore Append stream must include the read-only scope trailer: {:?}",
        st.appended_texts
    );

    server_task.abort();
}

fn continuation_message_text(message: &ConversationMessage) -> String {
    let mut text = String::new();
    for part in &message.parts {
        if let Some(message_part::Part::Text(body)) = &part.part {
            text.push_str(body);
        }
    }
    text
}

#[test]
fn main_system_prompt_text_appends_repository_guidance_once_and_stays_byte_identical() {
    let repo = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(repo.path().join("AGENTS.md"), "Run cargo test offline.\n").unwrap();

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    let first = AgentSession::main_system_prompt_text(&cfg);
    let second = AgentSession::main_system_prompt_text(&cfg);
    assert_eq!(
        first, second,
        "message 0 must be byte-identical across constructions so forks keep sharing the KV prefix"
    );
    assert!(first.starts_with(DEFAULT_MAIN_SYSTEM_PROMPT));
    assert!(first.contains("Run cargo test offline."));

    cfg.load_agents_md = false;
    assert_eq!(
        AgentSession::main_system_prompt_text(&cfg),
        DEFAULT_MAIN_SYSTEM_PROMPT
    );
}

#[tokio::test]
async fn repository_guidance_reaches_created_continuation_message_zero_until_disabled() {
    #[derive(Default)]
    struct State {
        created_system_text: Vec<String>,
        next_id: AtomicUsize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let r = req.into_inner();
            let mut st = self.0.lock().unwrap();
            let seq = st.next_id.fetch_add(1, AtomicOrdering::Relaxed);
            let text = r
                .messages
                .first()
                .map(continuation_message_text)
                .unwrap_or_default();
            st.created_system_text.push(text);
            Ok(Response::new(cont_info(&format!("base-{seq}"), "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse { deleted: true }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unimplemented!("session creation does not stream background prefill")
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unimplemented!("session creation does not start a turn")
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(
        repo.path().join("AGENTS.md"),
        "Run cargo test --offline --locked in flare-code/.\n",
    )
    .unwrap();

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    let mut plain_cfg = cfg.clone();
    plain_cfg.load_agents_md = false;

    let _guided = AgentSession::connect_with_client(cfg, client.clone())
        .await
        .unwrap();
    let _plain = AgentSession::connect_with_client(plain_cfg, client)
        .await
        .unwrap();

    let created = state.lock().unwrap().created_system_text.clone();
    assert_eq!(created.len(), 2);
    assert!(
        created[0].starts_with(DEFAULT_MAIN_SYSTEM_PROMPT),
        "message 0 keeps the orchestrator contract ahead of the guidance"
    );
    assert!(created[0].contains("Run cargo test --offline --locked in flare-code/."));
    assert!(
        !created[1].contains("Run cargo test --offline --locked in flare-code/."),
        "load_agents_md=false must leave message 0 free of repository guidance"
    );
    assert_eq!(created[1], DEFAULT_MAIN_SYSTEM_PROMPT);

    server_task.abort();
}

#[test]
fn redundant_read_guard_counts_parallel_batch_once_and_resets_after_fresh_progress() {
    let mut guard = WorkerProgressGuard::default();
    let full = json!({"path": "src/lib.rs", "start_line": 1, "end_line": 100}).to_string();
    assert!(matches!(
        guard.check_read_before_exec(&full, false),
        RepeatVerdict::Allow
    ));
    guard.record_read_success(&full, "src/lib.rs:1-100 (100 lines)", "L1: fn a() {}");

    // Four overlapping reads inside a single parallel round must count as only 1 strike, never
    // immediately terminating the worker before it sees a nudge.
    let mut struck = false;
    for (s, e) in [(1, 10), (20, 30), (40, 50), (60, 70)] {
        let args = json!({"path": "src/lib.rs", "start_line": s, "end_line": e}).to_string();
        match guard.check_read_before_exec(&args, struck) {
            RepeatVerdict::Nudge(_) => struck = true,
            other => panic!("expected Nudge for parallel batch overlap, got {other:?}"),
        }
    }
    assert_eq!(guard.redundant_read_strikes, 1);

    // Fresh progress on a subsequent round resets the consecutive strike counter.
    guard.reset_redundant_read_strikes();
    assert_eq!(guard.redundant_read_strikes, 0);

    // Four consecutive rounds of redundant reads still terminate cleanly.
    for round in 1..=4 {
        let args = json!({"path": "src/lib.rs", "start_line": round, "end_line": round + 5})
            .to_string();
        let verdict = guard.check_read_before_exec(&args, false);
        if round < 4 {
            assert!(matches!(verdict, RepeatVerdict::Nudge(_)));
        } else {
            assert!(matches!(verdict, RepeatVerdict::Terminate(_)));
        }
    }
}

#[tokio::test]
async fn disables_strict_tools_when_core_lacks_speculative_grammar_delivery_and_rejects_disallowed_tools_cleanly() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
        trunk_deltas: Vec<(bool, String)>,
        worker_deltas: Vec<(bool, String)>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            // Core supports strict tool grammars in principle, but lacks in-graph speculative
            // grammar delivery (matching TP deployments such as DeepSeek-V4.1-Flash TP4).
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-tp-dsml".into(),
                max_model_len: 32_768,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: false,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            if self.0.lock().unwrap().store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 80)))
            } else {
                Err(Status::not_found(format!("missing {id}")))
            }
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let deleted = self
                .0
                .lock()
                .unwrap()
                .store
                .delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted }))
        }

        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let mut st = state.lock().unwrap();
                    let parent = start.parent_continuation_id.clone();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", format!("missing {parent}"));
                        continue;
                    }

                    if tools.contains(&"explore") {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.trunk_deltas.push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put("trunk");
                        drop(st);
                        match r {
                            // Without strict grammars, the model may try `read` on the main
                            // thread; harness must reject it cleanly and guide it into `explore`.
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "bad-read",
                                    "read",
                                    json!({"path": "lib.rs", "start_line": 1, "end_line": 5})
                                        .to_string(),
                                )],
                                100,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "explore",
                                    json!({"question": "Inspect lib.rs"}).to_string(),
                                )],
                                120,
                            ),
                            _ => send_text_turn(&tx, &id, "Recovered without strict grammar.", 150),
                        }
                    } else {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.worker_deltas.push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.worker_round;
                        st.worker_round += 1;
                        let id = st.store.put("worker");
                        drop(st);
                        match r {
                            // Inside `explore`, disallowed `edit` and `modify` calls must return
                            // explicit error guidance instead of mutating or failing silently.
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![
                                    (
                                        0,
                                        "bad-edit",
                                        "edit",
                                        json!({"path": "lib.rs", "target": "1", "replacement": "2"})
                                            .to_string(),
                                    ),
                                    (
                                        1,
                                        "bad-mod",
                                        "modify",
                                        json!({"task": "edit lib.rs"}).to_string(),
                                    ),
                                ],
                                130,
                            ),
                            _ => send_finish_turn(
                                &tx,
                                &id,
                                json!({"success": true, "summary": "Inspected lib.rs.", "pins": []}),
                                140,
                            ),
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        worker_round: 0,
        trunk_deltas: Vec::new(),
        worker_deltas: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Inspect lib.rs",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Recovered without strict grammar.");

    let st = state.lock().unwrap();
    assert_eq!(st.store.created_requests.len(), 1);
    assert!(
        st.store.created_requests[0]
            .tools
            .iter()
            .all(|t| !t.strict),
        "all 8 session tools must have strict=false when speculative_grammar_delivery is false"
    );
    assert!(
        st.trunk_deltas[0].0
            && st.trunk_deltas[0]
                .1
                .contains("Tool `read` is not callable on the main thread"),
        "main thread must reject disallowed read cleanly: {:?}",
        st.trunk_deltas[0]
    );
    assert!(
        st.worker_deltas
            .iter()
            .any(|(err, msg)| *err && msg.contains("Tool `edit` is not callable inside a read-only")),
        "explore worker must reject edit cleanly: {:?}",
        st.worker_deltas
    );
    assert!(
        st.worker_deltas
            .iter()
            .any(|(err, msg)| *err && msg.contains("Tool `modify` is only callable on the main thread")),
        "explore worker must reject modify cleanly: {:?}",
        st.worker_deltas
    );

    server_task.abort();
}
