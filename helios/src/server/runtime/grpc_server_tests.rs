/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end single-port HTTP/1.1 + HTTP/2 gRPC integration tests for
//! `ContinuationService` (`GetCapabilities`, `CreateContinuation`,
//! `GetContinuation`, `DeleteContinuation`, streaming `Append`, bidirectional
//! `Session` with strict tools and `CancelTurn`, and Bearer auth).

use super::*;
use crate::server::{
    continuations::ContinuationStore,
    grpc::proto::{
        AnswerConstraint, AppendChunk, AppendHeader, AppendRequest, CancelTurn,
        ConversationMessage, CreateContinuationRequest, DeleteContinuationRequest,
        GetCapabilitiesRequest, GetContinuationRequest, MessagePart, Role, SessionClientEvent,
        StartTurn, ToolChoice, ToolChoiceMode, ToolDefinition, ToolResultPart, answer_constraint,
        append_request, continuation_service_client::ContinuationServiceClient, message_part,
        session_client_event, session_server_event,
    },
    router,
};
use axum::http::StatusCode;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tonic::{Code, Request, metadata::MetadataValue, transport::Endpoint};

/// Byte-level ChatML fixture with `<think>...</think>` reasoning and Qwen tool calls.
fn grpc_tool_fixture() -> Fixture {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "flare-grpc-test-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&directory);
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let vocabulary: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ]
            .map(|s| tokenizers::AddedToken::from(s, true)),
        )
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let template = concat!(
        "{% if tools %}<|im_start|>tools\n{{ tools | tojson }}<|im_end|>\n{% endif %}",
        "{% for m in messages %}<|im_start|>{{ m.role }}\n",
        "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
        "{% if m.content is string %}{{ m.content }}{% endif %}",
        "{% if m.tool_calls %}{% for tc in m.tool_calls %}",
        "<tool_call><function={{ tc.function.name }}>",
        "{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>{{ v }}</parameter>{% endfor %}",
        "</function></tool_call>",
        "{% endfor %}{% endif %}",
        "<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant{{ '\n' }}"
    );
    let tok_bytes = tokenizer.to_string(false).unwrap();
    let tok_path = directory.join("tokenizer.json");
    let tpl_path = directory.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tpl_path, template).unwrap();
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                range: None,
            },
            tokens: crate::frontend::TokenizerSettings::default(),
            chat_template: Some(Asset {
                path: tpl_path,
                sha256: format!("{:x}", Sha256::digest(template.as_bytes())),
                range: None,
            }),
        },
        serde_json::Map::new(),
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&directory);

    let mut fixture = Fixture::new();
    fixture.frontend = frontend;
    fixture.config.eos_token_ids = vec![eos];
    fixture.config.limits.max_sequence_tokens = 16_384;
    fixture.config.max_new_tokens = 512;
    fixture.config.logprob_token_id_capacity = 16;
    fixture.config.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
    fixture.config.contract.frontend.reasoning = Some(crate::model::contract::ReasoningParser {
        kind: crate::model::contract::ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: Vec::new(),
    });
    fixture.config.contract.frontend.tools = Some(crate::model::contract::ToolParser {
        kind: crate::model::contract::ToolParserKind::QwenCoder,
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        tag_separator: "=".into(),
        wrapping_newlines: 0,
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    fixture
}

async fn spawn_grpc_http_server(
    api_key: Option<String>,
    served_names: Vec<String>,
    has_grammar_delivery: bool,
) -> (
    SocketAddr,
    Arc<Frontend>,
    mpsc::Receiver<WorkerMessage>,
    tokio::task::JoinHandle<()>,
) {
    let mut fixture = grpc_tool_fixture();
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    fixture.config.sampling_defaults.top_k = -1;
    let delimiters =
        crate::model::reasoning_delimiter_tokens(&fixture.frontend, &fixture.config.contract.frontend)
            .unwrap();
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocabulary,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let (admin_tx, _admin_rx) = mpsc::sync_channel(4);
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 256,
        capacity: Arc::new(tokio::sync::Semaphore::new(8)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(Some(Shutdown {
            drained: true,
            error: None,
        })),
        finished: Arc::new((Mutex::new(true), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
        has_grammar_delivery,
    });
    let manifest = crate::model::testing::manifest(model.config());
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&model.config().contract, &manifest)
            .unwrap(),
    );
    let frontend = Arc::new(fixture.frontend);
    let continuations = Arc::new(ContinuationStore::default());
    let response_model =
        crate::server::models::response_name(model.config(), &served_names).to_owned();
    let state = Arc::new(crate::server::HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: crate::server::ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: frontend.clone(),
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations,
        served_names: served_names.clone(),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        started: std::time::Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
    });
    let app = router(state, &served_names, 1024 * 1024);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, frontend, receiver, server_task)
}

async fn http_get_json(addr: SocketAddr, uri: &str, bearer: Option<&str>) -> (StatusCode, Value) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let mut req = format!("GET {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(token) = bearer {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let header_str = std::str::from_utf8(&raw[..split]).unwrap();
    let code_u16: u16 = header_str
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let status = StatusCode::from_u16(code_u16).unwrap();
    let body_bytes = &raw[split + 4..];
    let body = if header_str
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut out = Vec::new();
        let mut input = body_bytes;
        while let Some(pos) = input.windows(2).position(|w| w == b"\r\n") {
            let size_str = std::str::from_utf8(&input[..pos]).unwrap().trim();
            let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
            input = &input[pos + 2..];
            if size == 0 {
                break;
            }
            out.extend_from_slice(&input[..size]);
            input = &input[size + 2..];
        }
        serde_json::from_slice(&out).unwrap()
    } else {
        serde_json::from_slice(body_bytes).unwrap()
    };
    (status, body)
}

fn user_msg(text: &str) -> ConversationMessage {
    ConversationMessage {
        role: Role::User as i32,
        parts: vec![MessagePart {
            part: Some(message_part::Part::Text(text.to_owned())),
        }],
        phase: String::new(),
    }
}

#[tokio::test]
async fn single_port_http_and_grpc_capabilities_continuations_append_and_session() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["flare-code-alias".into()], true).await;

    // 1. Verify HTTP/1.1 endpoints continue working on the exact same port.
    let (health_status, health_json) = http_get_json(addr, "/health", None).await;
    assert_eq!(health_status, StatusCode::OK);
    assert_eq!(health_json["status"], "ok");

    let (models_status, models_json) = http_get_json(addr, "/v1/models", None).await;
    assert_eq!(models_status, StatusCode::OK);
    let model_ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(model_ids.contains(&"flare-code-alias"));

    // 2. Connect real tonic HTTP/2 gRPC client on the same bound port.
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    // 3. GetCapabilities reports every structural field accurately.
    let caps = client
        .get_capabilities(GetCapabilitiesRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(caps.model_id, "qwen-worker-phases");
    assert!(caps.served_names.contains(&"qwen-worker-phases".to_owned()));
    assert!(caps.served_names.contains(&"flare-code-alias".to_owned()));
    assert_eq!(caps.max_model_len, 16_384);
    assert!(caps.strict_tools);
    assert!(caps.speculative_grammar_delivery);
    assert_eq!(caps.tool_parser_kind, "qwen_coder");
    assert!(caps.allow_logprobs);
    assert!(!caps.is_sleeping);
    assert_eq!(caps.sleep_level, 0);

    // Spawn mock worker thread handling incoming text/prefill requests.
    let worker_frontend = frontend.clone();
    let prefill_seen = Arc::new(AtomicUsize::new(0));
    let worker_prefill_seen = prefill_seen.clone();
    let cancel_observed = Arc::new(AtomicBool::new(false));
    let worker_cancel_observed = cancel_observed.clone();
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let worker_turn_counter = turn_counter.clone();
    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_flag = worker_stop.clone();
    let worker_thread = std::thread::spawn(move || {
        while !worker_stop_flag.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.len();
            if incoming.prompt.prefill_only {
                assert_eq!(incoming.prompt.max_new_tokens, 0);
                assert!(incoming.prompt.preserve_message_anchor);
                let idx = worker_prefill_seen.fetch_add(1, Ordering::AcqRel);
                let reused = if idx > 0 { (prompt_tokens / 2) as u64 } else { 0 };
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens: 0,
                    reused_prompt_tokens: reused,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            let turn = worker_turn_counter.fetch_add(1, Ordering::AcqRel);
            if turn == 0 {
                assert!(
                    incoming.prompt.grammar.is_some(),
                    "StartTurn with strict tool must compile RequestGrammar"
                );
                let reply = "<think>Check README</think><tool_call><function=read_file><parameter=path>helios/Cargo.toml</parameter></function></tool_call>";
                let tokens = worker_frontend.encode(reply, false).unwrap();
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                if let Some(ft) = incoming.first_token.take() {
                    let _ = ft.send(Ok(prompt_tokens as u64));
                }
                for &tok in &tokens {
                    let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens: tokens.len() as u32,
                    reused_prompt_tokens: prompt_tokens as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
            } else {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let started = std::time::Instant::now();
                while started.elapsed() < Duration::from_secs(5) {
                    if incoming.cancelled.load(Ordering::Acquire) {
                        worker_cancel_observed.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    });

    // 4. CreateContinuation (prefill), GetContinuation, DeleteContinuation.
    let static_params = json!({
        "type": "object",
        "properties": { "path": { "type": "string" } },
        "required": ["path"],
        "additionalProperties": false
    });
    let created = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![user_msg("Let's inspect the repo.")],
            tools: vec![ToolDefinition {
                name: "read_file".into(),
                description: "Read a file".into(),
                parameters_json: static_params.to_string(),
                strict: true,
            }],
            core_parameters: HashMap::new(),
            cache_salt: "session-1".into(),
            prefill: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert!(!created.continuation_id.is_empty());
    assert!(created.consumed_tokens > 0);
    assert_eq!(created.message_count, 1);

    let fetched = client
        .get_continuation(GetContinuationRequest {
            continuation_id: created.continuation_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(fetched.continuation_id, created.continuation_id);
    assert_eq!(fetched.consumed_tokens, created.consumed_tokens);

    // 5. Client-streaming Append with intermediate flush_prefill + final EOF flush.
    let append_stream = futures_util::stream::iter(vec![
        AppendRequest {
            payload: Some(append_request::Payload::Header(AppendHeader {
                parent_continuation_id: created.continuation_id.clone(),
                role: Role::User as i32,
                tool_call_id: String::new(),
                tool_name: String::new(),
                is_error: false,
                tools: Vec::new(),
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "chunk one ".into(),
                flush_prefill: true,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "chunk two".into(),
                flush_prefill: false,
            })),
        },
    ]);
    let appended = client.append(append_stream).await.unwrap().into_inner();
    let appended_info = appended
        .continuation
        .expect("Append must return ContinuationInfo");
    assert_eq!(appended_info.parent_continuation_id, created.continuation_id);
    assert_eq!(appended_info.message_count, 2);
    assert!(appended.prompt_tokens > created.consumed_tokens);
    assert!(appended.reused_tokens > 0);
    assert_eq!(prefill_seen.load(Ordering::Acquire), 3);

    // 6. Bidirectional Session: StartTurn (with strict tool) and CancelTurn.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut session_stream = client.session(outbound).await.unwrap().into_inner();

    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: appended_info.continuation_id.clone(),
            delta_messages: vec![user_msg("Read helios/Cargo.toml")],
            tools: vec![ToolDefinition {
                name: "read_file".into(),
                description: "Read a file".into(),
                parameters_json: static_params.to_string(),
                strict: true,
            }],
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceRequired as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: false,
        })),
    })
    .await
    .unwrap();

    let mut saw_started = false;
    let mut reasoning_acc = String::new();
    let mut tool_args_deltas = String::new();
    let mut tool_completed_json = None;
    let mut completed_turn = None;
    while let Some(msg) = session_stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(s) => {
                saw_started = true;
                assert!(s.speculative_grammar_active);
            }
            session_server_event::Event::ReasoningDelta(r) => reasoning_acc.push_str(&r.text),
            session_server_event::Event::ToolCallDelta(tc) => {
                assert_eq!(tc.name, "read_file");
                if tc.completed {
                    tool_completed_json = Some(tc.arguments_json);
                } else {
                    tool_args_deltas.push_str(&tc.arguments_delta);
                }
            }
            session_server_event::Event::Completed(c) => {
                completed_turn = Some(c);
                break;
            }
            session_server_event::Event::Error(e) => panic!("unexpected session error: {e:?}"),
            _ => {}
        }
    }
    assert!(saw_started);
    assert_eq!(reasoning_acc, "Check README");
    assert!(!tool_args_deltas.is_empty());
    let final_args: Value = serde_json::from_str(&tool_completed_json.unwrap()).unwrap();
    assert_eq!(final_args, json!({"path": "helios/Cargo.toml"}));
    let completed_turn = completed_turn.unwrap();
    assert_eq!(completed_turn.finish_reason, "tool_calls");
    let turn_cont = completed_turn.continuation.unwrap();
    assert_eq!(turn_cont.message_count, 4);

    // StartTurn + CancelTurn cancels the live Helios generation handle.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: turn_cont.continuation_id.clone(),
            delta_messages: vec![user_msg("block until cancelled")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceNone as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
        })),
    })
    .await
    .unwrap();

    let wait_start = std::time::Instant::now();
    while turn_counter.load(Ordering::Acquire) < 2 && wait_start.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(turn_counter.load(Ordering::Acquire), 2);
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
    })
    .await
    .unwrap();
    let cancel_wait = std::time::Instant::now();
    while !cancel_observed.load(Ordering::Acquire) && cancel_wait.elapsed() < Duration::from_secs(2)
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        cancel_observed.load(Ordering::Acquire),
        "CancelTurn must immediately cancel the in-flight Helios generation handle"
    );

    // DeleteContinuation removes the record and returns NotFound on subsequent lookups.
    let del = client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: created.continuation_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(del.deleted);
    let missing = client
        .get_continuation(GetContinuationRequest {
            continuation_id: created.continuation_id,
        })
        .await
        .unwrap_err();
    assert_eq!(missing.code(), Code::NotFound);

    drop(tx);
    drop(session_stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_bearer_auth_returns_unauthenticated_and_accepts_valid_key() {
    let (addr, _frontend, _receiver, server_task) =
        spawn_grpc_http_server(Some("flare-secret-key".into()), vec!["auth-alias".into()], false)
            .await;

    let (health_status, _) = http_get_json(addr, "/health", None).await;
    assert_eq!(health_status, StatusCode::OK);

    let (unauth_http, _) = http_get_json(addr, "/v1/models", None).await;
    assert_eq!(unauth_http, StatusCode::UNAUTHORIZED);
    let (auth_http, _) = http_get_json(addr, "/v1/models", Some("flare-secret-key")).await;
    assert_eq!(auth_http, StatusCode::OK);

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let missing_err = client
        .get_capabilities(GetCapabilitiesRequest {})
        .await
        .unwrap_err();
    assert_eq!(missing_err.code(), Code::Unauthenticated);

    let mut wrong_req = Request::new(GetCapabilitiesRequest {});
    wrong_req
        .metadata_mut()
        .insert("authorization", MetadataValue::from_static("Bearer wrong-key"));
    let wrong_err = client.get_capabilities(wrong_req).await.unwrap_err();
    assert_eq!(wrong_err.code(), Code::Unauthenticated);

    let mut ok_req = Request::new(GetCapabilitiesRequest {});
    ok_req.metadata_mut().insert(
        "authorization",
        MetadataValue::from_static("Bearer flare-secret-key"),
    );
    let caps = client.get_capabilities(ok_req).await.unwrap().into_inner();
    assert_eq!(caps.model_id, "qwen-worker-phases");

    drop(client);
    server_task.abort();
    let _ = server_task.await;
}

#[tokio::test]
async fn grpc_allowed_tools_preserves_exact_prefix_and_enforces_header_immutability() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["prefix-test".into()], true).await;

    let worker_frontend = frontend.clone();
    let captured_prompts: Arc<std::sync::Mutex<Vec<Vec<u32>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let worker_prompts = captured_prompts.clone();
    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_flag = worker_stop.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_flag.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.clone();
            let prompt_len = prompt_tokens.len();
            if incoming.prompt.prefill_only {
                worker_prompts.lock().unwrap().push(prompt_tokens);
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: 0,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            worker_prompts.lock().unwrap().push(prompt_tokens);
            generation_idx += 1;
            let grammar = incoming
                .prompt
                .grammar
                .as_ref()
                .expect("TOOL_CHOICE_ALLOWED turns must compile strict grammar");
            let eos_id = worker_frontend.encode("<|im_end|>", false).unwrap()[0];
            let grammar_accepts = |text: &str| -> bool {
                let mut g = grammar.clone();
                for tok in worker_frontend.encode(text, false).unwrap() {
                    if g.advance(tok).is_err() {
                        return false;
                    }
                }
                g.advance(eos_id).is_ok()
            };
            let reply_text = match generation_idx {
                1 => {
                    // Trunk turn: grammar must accept `explore` and reject `read`.
                    let ok_call = "<tool_call><function=explore><parameter=q>hi</parameter></function></tool_call>";
                    assert!(
                        grammar_accepts(ok_call),
                        "trunk grammar must accept allowed tool `explore`"
                    );
                    let bad_call = "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>";
                    assert!(
                        !grammar_accepts(bad_call),
                        "trunk grammar must reject disallowed tool `read`"
                    );
                    ok_call
                }
                2 => {
                    // Fork turn: grammar must accept `read` and reject `explore` and plain text.
                    let ok_call = "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>";
                    assert!(
                        grammar_accepts(ok_call),
                        "fork grammar must accept allowed tool `read`"
                    );
                    let bad_tool = "<tool_call><function=explore><parameter=q>x</parameter></function></tool_call>";
                    assert!(
                        !grammar_accepts(bad_tool),
                        "fork grammar must reject disallowed tool `explore`"
                    );
                    assert!(
                        !grammar_accepts("just prose"),
                        "fork grammar with require_tool_call=true must reject plain prose"
                    );
                    ok_call
                }
                _ => {
                    // Empty allowed_tools + JsonSchema answer_constraint: accept JSON, reject tools.
                    let ok_json = "{\"ok\":true}";
                    assert!(
                        grammar_accepts(ok_json),
                        "empty allowed_tools + JsonSchema must accept schema JSON"
                    );
                    let bad_call = "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>";
                    assert!(
                        !grammar_accepts(bad_call),
                        "empty allowed_tools must reject tool calls"
                    );
                    ok_json
                }
            };
            let tokens = worker_frontend.encode(reply_text, false).unwrap();
            let generated = tokens.len() as u32;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            for tok in tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens: prompt_len,
                generated_tokens: generated,
                reused_prompt_tokens: prompt_len as u64,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let explore_schema = json!({
        "type": "object",
        "properties": { "q": { "type": "string" } },
        "required": ["q"],
        "additionalProperties": false
    });
    let read_schema = json!({
        "type": "object",
        "properties": { "path": { "type": "string" } },
        "required": ["path"],
        "additionalProperties": false
    });
    let all_tools = vec![
        ToolDefinition {
            name: "explore".into(),
            description: "Explore".into(),
            parameters_json: explore_schema.to_string(),
            strict: true,
        },
        ToolDefinition {
            name: "read".into(),
            description: "Read".into(),
            parameters_json: read_schema.to_string(),
            strict: true,
        },
    ];

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: all_tools.clone(),
            core_parameters: HashMap::new(),
            cache_salt: "zero-dup-session".into(),
            prefill: true,
        })
        .await
        .unwrap()
        .into_inner();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();

    // 1. Trunk turn: only `explore` allowed, require_exact_prefix=true.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Inspect a")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["explore".into()],
                require_tool_call: false,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        })),
    })
    .await
    .unwrap();

    let mut trunk_call_id = String::new();
    let mut trunk_cont_id = String::new();
    let mut trunk_parent_prefix = 0u64;
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(s) => trunk_parent_prefix = s.parent_prefix_tokens,
            session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                trunk_call_id = tc.id;
            }
            session_server_event::Event::Completed(c) => {
                trunk_cont_id = c.continuation.unwrap().continuation_id;
                break;
            }
            session_server_event::Event::Error(e) => panic!("trunk turn failed: {e:?}"),
            _ => {}
        }
    }
    assert!(trunk_parent_prefix > 0);
    assert!(!trunk_call_id.is_empty());

    // 2. Direct fork off trunk continuation with only `read` allowed + require_exact_prefix=true.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_cont_id.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id.clone(),
                        name: "explore".into(),
                        content: "Fork active.".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["read".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        })),
    })
    .await
    .unwrap();

    let mut fork_call_id = String::new();
    let mut fork_cont_id = String::new();
    let mut fork_parent_prefix = 0u64;
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(s) => fork_parent_prefix = s.parent_prefix_tokens,
            session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                fork_call_id = tc.id;
            }
            session_server_event::Event::Completed(c) => {
                fork_cont_id = c.continuation.unwrap().continuation_id;
                break;
            }
            session_server_event::Event::Error(e) => panic!("fork turn failed: {e:?}"),
            _ => {}
        }
    }
    assert!(fork_parent_prefix > trunk_parent_prefix);

    // 3. Empty allowed_tools + JsonSchema answer_constraint: prefix must remain 100% intact.
    let ok_schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    });
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: fork_cont_id.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: fork_call_id,
                        name: "read".into(),
                        content: "L1: ok".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::JsonSchema(
                    ok_schema.to_string(),
                )),
            }),
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        })),
    })
    .await
    .unwrap();

    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Completed(_) => break,
            session_server_event::Event::Error(e) => panic!("json turn failed: {e:?}"),
            _ => {}
        }
    }

    // Verify token-for-token exact prefix continuity across root -> trunk -> fork -> json turns.
    {
        let prompts = captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 4);
        assert!(
            prompts[2].starts_with(&prompts[1]),
            "fork prompt must start with 100% of trunk prompt tokens"
        );
        assert!(
            prompts[3].starts_with(&prompts[2]),
            "empty allowed_tools + JsonSchema turn must start with 100% of fork prompt tokens"
        );
    }

    // 4. Attempting to replace declared tools on a child turn fails closed with failed_precondition.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_cont_id.clone(),
            delta_messages: vec![user_msg("swap tools")],
            tools: vec![all_tools[0].clone()],
            tool_choice: None,
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
        })),
    })
    .await
    .unwrap();
    let err = match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::Error(e) => e,
        other => panic!("expected failed_precondition error, got {other:?}"),
    };
    assert_eq!(err.code, "failed_precondition");
    assert!(err.message.contains("cannot change declared tools"));

    // 5. ToolChoice::None (which strips `tools` from token 0) with require_exact_prefix=true
    // fails closed with failed_precondition.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_cont_id,
            delta_messages: vec![user_msg("wipe tools")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceNone as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: true,
        })),
    })
    .await
    .unwrap();
    let err = match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::Error(e) => e,
        other => panic!("expected failed_precondition on prefix divergence, got {other:?}"),
    };
    assert_eq!(err.code, "failed_precondition");
    assert!(err.message.contains("exact continuation prefix violated"));

    drop(tx);
    drop(stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_parallel_forks_inherit_thinking_and_append_chains_with_exact_prefix() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["grpc-fork-test".into()], true).await;

    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = worker_stop.clone();
    let worker_frontend = frontend.clone();
    let captured_prompts: Arc<Mutex<Vec<Vec<u32>>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_prompts_bg = captured_prompts.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_bg.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.clone();
            let prompt_len = prompt_tokens.len();
            captured_prompts_bg.lock().unwrap().push(prompt_tokens);

            if incoming.prompt.prefill_only {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }

            generation_idx += 1;
            let reply_text = match generation_idx {
                1 => "<think>secret number 84729</think><tool_call><function=explore><parameter=q>guess</parameter></function></tool_call>",
                2 => "<tool_call><function=shell><parameter=cmd>echo ok</parameter></function></tool_call>",
                3 => "<tool_call><function=finish><parameter=summary>84729</parameter></function></tool_call>",
                4 => "<tool_call><function=finish><parameter=summary>sibling-84729</parameter></function></tool_call>",
                _ => "Fork reported 84729.",
            };
            let tokens = worker_frontend.encode(reply_text, false).unwrap();
            let generated = tokens.len() as u32;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            for tok in tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens: prompt_len,
                generated_tokens: generated,
                reused_prompt_tokens: prompt_len as u64,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let obj_one = |field: &str| {
        json!({
            "type": "object",
            "properties": { field: { "type": "string" } },
            "required": [field],
            "additionalProperties": false
        })
        .to_string()
    };
    let all_tools = vec![
        ToolDefinition {
            name: "explore".into(),
            description: "Explore".into(),
            parameters_json: obj_one("q"),
            strict: true,
        },
        ToolDefinition {
            name: "shell".into(),
            description: "Shell".into(),
            parameters_json: obj_one("cmd"),
            strict: true,
        },
        ToolDefinition {
            name: "finish".into(),
            description: "Finish".into(),
            parameters_json: obj_one("summary"),
            strict: true,
        },
    ];

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: all_tools,
            core_parameters: HashMap::new(),
            cache_salt: "think-fork-session".into(),
            prefill: true,
        })
        .await
        .unwrap()
        .into_inner();

    let run_one = |mut c: ContinuationServiceClient<tonic::transport::Channel>, start: StartTurn| async move {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
        let outbound = async_stream::stream! {
            while let Some(ev) = rx.recv().await {
                yield ev;
            }
        };
        let mut stream = c.session(outbound).await.unwrap().into_inner();
        tx.send(SessionClientEvent {
            event: Some(session_client_event::Event::Start(start)),
        })
        .await
        .unwrap();
        let mut parent_prefix = 0u64;
        let mut prompt_tokens = 0u64;
        let mut call_id = String::new();
        let mut cont_id = String::new();
        while let Some(msg) = stream.message().await.unwrap() {
            match msg.event.unwrap() {
                session_server_event::Event::Started(s) => {
                    parent_prefix = s.parent_prefix_tokens;
                    prompt_tokens = s.prompt_tokens;
                }
                session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                    call_id = tc.id;
                }
                session_server_event::Event::Completed(done) => {
                    cont_id = done.continuation.unwrap().continuation_id;
                    break;
                }
                session_server_event::Event::Error(e) => panic!("unexpected turn error: {e:?}"),
                _ => {}
            }
        }
        (cont_id, call_id, prompt_tokens, parent_prefix)
    };

    // 1. Trunk turn thinks `<think>secret number 84729</think>` and calls `explore`.
    let (trunk_cont, trunk_call_id, trunk_prompt_tokens, _) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Think of a number and explore")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["explore".into()],
                require_tool_call: false,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        },
    )
    .await;

    // 2. Fork 1 off `trunk_cont` runs `shell`, streams tool output via `Append`, then resumes with
    //    `delta_messages = []` and `require_exact_prefix = true`.
    let (fork1_cont, shell_call_id, _fork1_prompt, fork1_parent_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: trunk_cont.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id.clone(),
                        name: "explore".into(),
                        content: "Fork 1 active.".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["shell".into(), "finish".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        },
    )
    .await;
    assert!(
        fork1_parent_prefix > trunk_prompt_tokens,
        "fork1 parent_prefix_tokens ({fork1_parent_prefix}) must cover trunk prompt ({trunk_prompt_tokens}) plus generated <think> tokens; fork1_tail={:?}",
        {
            let prompts = captured_prompts.lock().unwrap();
            let tail = &prompts[2][trunk_prompt_tokens.saturating_sub(2) as usize..];
            (tail.to_vec(), frontend.decode(tail, false).unwrap())
        }
    );

    let append_stream = futures_util::stream::iter(vec![
        AppendRequest {
            payload: Some(append_request::Payload::Header(AppendHeader {
                parent_continuation_id: fork1_cont.clone(),
                role: Role::Tool as i32,
                tool_call_id: shell_call_id,
                tool_name: "shell".into(),
                is_error: false,
                tools: Vec::new(),
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "ok\n".into(),
                flush_prefill: true,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "[exit code: 0]".into(),
                flush_prefill: false,
            })),
        },
    ]);
    let app_resp = client.append(append_stream).await.unwrap().into_inner();
    let app_cont = app_resp.continuation.unwrap().continuation_id;
    let app_prompt_tokens = app_resp.prompt_tokens;

    // Eagerly delete fork1_cont immediately after Append advances the worker lineage.
    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: fork1_cont,
        })
        .await
        .unwrap();

    // Resume Fork 1 directly from Append continuation with empty delta_messages + exact prefix.
    let (fork1_done, _, _, fork1_after_append_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: app_cont.clone(),
            delta_messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["shell".into(), "finish".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        },
    )
    .await;
    assert_eq!(fork1_after_append_prefix, app_prompt_tokens);

    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: app_cont,
        })
        .await
        .unwrap();
    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: fork1_done,
        })
        .await
        .unwrap();

    // 3. Sibling Fork 2 branches off the SAME `trunk_cont` with require_exact_prefix=true.
    let (fork2_done, _, _, fork2_parent_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: trunk_cont.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id.clone(),
                        name: "explore".into(),
                        content: "Fork 2 active.".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["shell".into(), "finish".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        },
    )
    .await;
    assert_eq!(fork2_parent_prefix, fork1_parent_prefix);
    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: fork2_done,
        })
        .await
        .unwrap();

    // 4. Verify `trunk_cont` survived all fork deletions and trunk continues with exact prefix.
    client
        .get_continuation(GetContinuationRequest {
            continuation_id: trunk_cont.clone(),
        })
        .await
        .unwrap();
    let (_trunk_final, _, _, trunk_round2_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: trunk_cont,
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id,
                        name: "explore".into(),
                        content: "Summary: 84729".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["explore".into()],
                require_tool_call: false,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        },
    )
    .await;
    assert_eq!(trunk_round2_prefix, fork1_parent_prefix);

    // Verify rendered Fork 1 prompt actually contains the trunk's `<think>secret number 84729</think>`.
    {
        let prompts = captured_prompts.lock().unwrap();
        let fork1_decoded = frontend.decode(&prompts[2], false).unwrap();
        assert!(
            fork1_decoded.contains("<think>secret number 84729</think>"),
            "fork prompt must inherit trunk's thinking block verbatim: {fork1_decoded:?}"
        );
    }

    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_cancel_turn_preserves_parent_continuation_and_allows_exact_prefix_retry() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["grpc-cancel-test".into()], true).await;

    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = worker_stop.clone();
    let worker_frontend = frontend.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_bg.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_len = incoming.prompt.tokens.len();
            if incoming.prompt.prefill_only {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            generation_idx += 1;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            if generation_idx == 1 {
                // Emit one token and wait for cancellation (receiver closed).
                let tok = worker_frontend.encode("wait", false).unwrap()[0];
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !incoming.events.is_closed() && std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
            } else {
                let tokens = worker_frontend.encode("Recovered after cancel.", false).unwrap();
                let generated = tokens.len() as u32;
                for tok in tokens {
                    let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: generated,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
            }
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            core_parameters: HashMap::new(),
            cache_salt: "cancel-session".into(),
            prefill: true,
        })
        .await
        .unwrap()
        .into_inner();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();

    // Start turn 1 and cancel immediately after TurnStarted arrives.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Long turn to cancel")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        })),
    })
    .await
    .unwrap();
    // Wait for Turn 1's Started + first streamed token before cancelling so no stale Turn 1
    // TextDelta stays queued ahead of Turn 2 on the same bidirectional session stream.
    match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::Started(_) => {}
        other => panic!("expected Started before cancel, got {other:?}"),
    }
    match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::TextDelta(_) => {}
        other => panic!("expected first TextDelta before cancel, got {other:?}"),
    }
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
    })
    .await
    .unwrap();

    // Parent continuation must remain intact and immediately usable for the next turn.
    client
        .get_continuation(GetContinuationRequest {
            continuation_id: root.continuation_id.clone(),
        })
        .await
        .unwrap();

    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Retry after cancel")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
        })),
    })
    .await
    .unwrap();
    let mut recovered_text = String::new();
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::TextDelta(t) => recovered_text.push_str(&t.text),
            session_server_event::Event::Completed(_) => break,
            session_server_event::Event::Error(e) => panic!("retry after cancel failed: {e:?}"),
            _ => {}
        }
    }
    assert_eq!(recovered_text, "Recovered after cancel.");

    drop(tx);
    drop(stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}
