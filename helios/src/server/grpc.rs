/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native HTTP/2 gRPC `ContinuationService` mounted on the Flare listener.

pub mod proto {
    tonic::include_proto!("flare.continuations.v1");
}

use super::{
    HttpState, ServingRuntime, admit_generation_with_wake,
    continuations::{ContinuationError, ContinuationRecord, NewContinuation},
    inference, output, request, runtime,
};
use crate::{
    AdmissionError, Error,
    frontend::RenderedPrefix,
    model::contract::ToolParserKind,
    output::{Event as OutputEvent, OutputPipeline, Termination},
};
use axum::http::StatusCode;
use futures_util::StreamExt;
use proto::{
    AnswerConstraint, AppendRequest, AppendResponse, CapabilitiesResponse, ConversationMessage,
    CoreParameterSpec, CreateContinuationRequest, DeleteContinuationRequest,
    DeleteContinuationResponse, GetCapabilitiesRequest, GetContinuationRequest, ReasoningDelta,
    SamplingConfig, SessionClientEvent, SessionError, SessionServerEvent, StartTurn, TextDelta,
    ToolCallDelta, ToolChoice, ToolChoiceMode, ToolDefinition, TurnCompleted, TurnStarted,
    append_request,
    continuation_service_server::{ContinuationService, ContinuationServiceServer},
    message_part, session_client_event, session_server_event,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    pin::Pin,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};
use tokio::sync::mpsc;
use tonic::{Request, Response, Status, Streaming};

const SESSION_EVENT_BUFFER: usize = 256;
const MIN_GRPC_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

pub(super) struct ContinuationsGrpc {
    state: Arc<HttpState>,
}

pub(super) fn service(state: Arc<HttpState>) -> ContinuationServiceServer<ContinuationsGrpc> {
    let limit = state.max_body_bytes.max(MIN_GRPC_MESSAGE_BYTES);
    ContinuationServiceServer::new(ContinuationsGrpc { state })
        .max_decoding_message_size(limit)
        .max_encoding_message_size(limit)
}

fn tool_parser_kind_name(kind: ToolParserKind) -> &'static str {
    match kind {
        ToolParserKind::QwenCoder => "qwen_coder",
        ToolParserKind::GlmArgumentTags => "glm_argument_tags",
        ToolParserKind::Dsml => "dsml",
        ToolParserKind::Xtml => "xtml",
        ToolParserKind::MiniMaxXml => "minimax_xml",
        ToolParserKind::GemmaCall => "gemma_call",
        ToolParserKind::Atem => "atem",
        ToolParserKind::TmlJson => "tml_json",
        ToolParserKind::TaggedJson => "tagged_json",
        ToolParserKind::DelimitedArgsJson => "delimited_args_json",
    }
}

fn supports_strict_tools_dialect(kind: ToolParserKind) -> bool {
    matches!(
        kind,
        ToolParserKind::TmlJson
            | ToolParserKind::DelimitedArgsJson
            | ToolParserKind::Dsml
            | ToolParserKind::QwenCoder
            | ToolParserKind::GlmArgumentTags
    )
}

fn map_error_to_status(err: &Error) -> Status {
    match err {
        Error::Admission(
            AdmissionError::Invalid(_) | AdmissionError::Grammar(_) | AdmissionError::Image(_),
        ) => Status::invalid_argument(err.to_string()),
        Error::Admission(AdmissionError::Context(_)) => Status::invalid_argument(err.to_string()),
        Error::Admission(AdmissionError::Feature(_)) => {
            Status::failed_precondition(err.to_string())
        }
        Error::Admission(AdmissionError::Capacity(_)) => {
            Status::resource_exhausted(err.to_string())
        }
        Error::Admission(AdmissionError::Unavailable(_)) => Status::unavailable(err.to_string()),
        Error::Admission(AdmissionError::Conflict(_)) => Status::aborted(err.to_string()),
        _ => Status::internal(err.to_string()),
    }
}

fn map_error_to_session_code(err: &Error) -> &'static str {
    match err {
        Error::Admission(
            AdmissionError::Invalid(_) | AdmissionError::Grammar(_) | AdmissionError::Image(_),
        ) => "invalid_argument",
        Error::Admission(AdmissionError::Context(_)) => "context_length_exceeded",
        Error::Admission(AdmissionError::Feature(_)) => "failed_precondition",
        Error::Admission(AdmissionError::Capacity(_)) => "resource_exhausted",
        Error::Admission(AdmissionError::Unavailable(_)) => "unavailable",
        Error::Admission(AdmissionError::Conflict(_)) => "aborted",
        _ => "internal",
    }
}

fn map_http_admit_error_to_status((code, message): (StatusCode, String)) -> Status {
    match code {
        StatusCode::TOO_MANY_REQUESTS => Status::resource_exhausted(message),
        StatusCode::SERVICE_UNAVAILABLE => Status::unavailable(message),
        StatusCode::CONFLICT => Status::aborted(message),
        StatusCode::BAD_REQUEST => Status::invalid_argument(message),
        _ => Status::internal(message),
    }
}

fn map_http_admit_error_to_session_code(code: StatusCode) -> &'static str {
    match code {
        StatusCode::TOO_MANY_REQUESTS => "resource_exhausted",
        StatusCode::SERVICE_UNAVAILABLE => "unavailable",
        StatusCode::CONFLICT => "aborted",
        StatusCode::BAD_REQUEST => "invalid_argument",
        _ => "internal",
    }
}

fn map_continuation_error_to_status(err: ContinuationError) -> Status {
    match err {
        ContinuationError::InvalidId(_) => Status::invalid_argument(err.to_string()),
        ContinuationError::TooLarge { .. } => Status::resource_exhausted(err.to_string()),
    }
}

fn map_continuation_error_to_session_code(err: &ContinuationError) -> &'static str {
    match err {
        ContinuationError::InvalidId(_) => "invalid_argument",
        ContinuationError::TooLarge { .. } => "resource_exhausted",
    }
}

fn continuation_info(record: &ContinuationRecord) -> proto::ContinuationInfo {
    proto::ContinuationInfo {
        continuation_id: record.continuation_id.clone(),
        parent_continuation_id: record.parent_continuation_id.clone().unwrap_or_default(),
        consumed_tokens: record.consumed_tokens,
        message_count: record.messages.len().min(u32::MAX as usize) as u32,
        created_unix_ms: record.created_unix_ms,
        model_id: record.model_id.clone(),
    }
}

fn convert_role(raw: i32) -> std::result::Result<inference::Role, Status> {
    match proto::Role::try_from(raw) {
        Ok(proto::Role::System) => Ok(inference::Role::System),
        Ok(proto::Role::Developer) => Ok(inference::Role::Developer),
        Ok(proto::Role::User) => Ok(inference::Role::User),
        Ok(proto::Role::Assistant) => Ok(inference::Role::Assistant),
        Ok(proto::Role::Tool) => Ok(inference::Role::Tool),
        _ => Err(Status::invalid_argument("message role must be specified")),
    }
}

fn convert_message(msg: ConversationMessage) -> std::result::Result<inference::Message, Status> {
    let role = convert_role(msg.role)?;
    let mut parts = Vec::with_capacity(msg.parts.len());
    for part in msg.parts {
        let Some(inner) = part.part else {
            return Err(Status::invalid_argument("message part must be populated"));
        };
        match inner {
            message_part::Part::Text(text) => parts.push(inference::Part::Text(text)),
            message_part::Part::Reasoning(text) => parts.push(inference::Part::Reasoning(text)),
            message_part::Part::ToolCall(tc) => {
                if tc.name.is_empty() {
                    return Err(Status::invalid_argument("tool_call name must be nonempty"));
                }
                let (arguments, arguments_source) = if tc.arguments_json.is_empty() {
                    (json!({}), None)
                } else {
                    let parsed: Value = serde_json::from_str(&tc.arguments_json).map_err(|e| {
                        Status::invalid_argument(format!(
                            "invalid tool_call arguments_json for {:?}: {e}",
                            tc.name
                        ))
                    })?;
                    if !parsed.is_object() {
                        return Err(Status::invalid_argument(format!(
                            "tool_call arguments_json for {:?} must be a JSON object",
                            tc.name
                        )));
                    }
                    (parsed, Some(tc.arguments_json))
                };
                parts.push(inference::Part::ToolCall {
                    id: (!tc.id.is_empty()).then_some(tc.id),
                    name: tc.name,
                    arguments,
                    arguments_source,
                });
            }
            message_part::Part::ToolResult(tr) => {
                let mut content = Vec::with_capacity(1 + tr.image_urls.len());
                if !tr.content.is_empty() || tr.image_urls.is_empty() {
                    content.push(inference::Part::Text(tr.content));
                }
                for url in tr.image_urls {
                    if url.is_empty() {
                        return Err(Status::invalid_argument(
                            "tool_result image_url must be nonempty",
                        ));
                    }
                    content.push(inference::Part::Image(url));
                }
                parts.push(inference::Part::ToolResult {
                    id: (!tr.id.is_empty()).then_some(tr.id),
                    name: (!tr.name.is_empty()).then_some(tr.name),
                    content,
                    is_error: tr.is_error,
                });
            }
            message_part::Part::ImageUrl(url) => {
                if url.is_empty() {
                    return Err(Status::invalid_argument("image_url must be nonempty"));
                }
                parts.push(inference::Part::Image(url));
            }
        }
    }
    Ok(inference::Message {
        role,
        parts,
        phase: (!msg.phase.is_empty()).then_some(msg.phase),
    })
}

fn convert_tools(defs: Vec<ToolDefinition>) -> std::result::Result<Vec<inference::Tool>, Status> {
    let mut tools = Vec::with_capacity(defs.len());
    for def in defs {
        if def.name.is_empty() {
            return Err(Status::invalid_argument("tool name must be nonempty"));
        }
        let (parameters, raw_parameters, declared_parameters) = if def.parameters_json.is_empty() {
            (json!({"type":"object","properties":{}}), None, false)
        } else {
            let parsed: Value = serde_json::from_str(&def.parameters_json).map_err(|e| {
                Status::invalid_argument(format!(
                    "invalid parameters_json for tool {:?}: {e}",
                    def.name
                ))
            })?;
            if !parsed.is_object() {
                return Err(Status::invalid_argument(format!(
                    "parameters_json for tool {:?} must be a JSON object",
                    def.name
                )));
            }
            (parsed, Some(def.parameters_json), true)
        };
        tools.push(inference::Tool {
            name: def.name,
            namespace: None,
            namespace_description: None,
            description: def.description,
            parameters,
            raw_parameters,
            declared_parameters,
            strict: def.strict,
            custom: false,
            grammar: None,
        });
    }
    Ok(tools)
}

fn convert_tool_choice(
    choice: Option<ToolChoice>,
) -> std::result::Result<inference::ToolChoice, Status> {
    let Some(choice) = choice else {
        return Ok(inference::ToolChoice::Auto);
    };
    match ToolChoiceMode::try_from(choice.mode) {
        Ok(ToolChoiceMode::ToolChoiceAuto) => Ok(inference::ToolChoice::Auto),
        Ok(ToolChoiceMode::ToolChoiceNone) => Ok(inference::ToolChoice::None),
        Ok(ToolChoiceMode::ToolChoiceRequired) => Ok(inference::ToolChoice::Required),
        Ok(ToolChoiceMode::ToolChoiceNamed) => {
            if choice.named_tool.is_empty() {
                return Err(Status::invalid_argument(
                    "TOOL_CHOICE_NAMED requires a nonempty named_tool",
                ));
            }
            Ok(inference::ToolChoice::Named(choice.named_tool))
        }
        Ok(ToolChoiceMode::ToolChoiceAllowed) => {
            let mut seen = std::collections::HashSet::new();
            let mut allowed = Vec::with_capacity(choice.allowed_tools.len());
            for name in choice.allowed_tools {
                if name.is_empty() {
                    return Err(Status::invalid_argument(
                        "TOOL_CHOICE_ALLOWED entries must be nonempty tool names",
                    ));
                }
                if seen.insert(name.clone()) {
                    allowed.push(name);
                }
            }
            if choice.require_tool_call && allowed.is_empty() {
                return Err(Status::invalid_argument(
                    "TOOL_CHOICE_ALLOWED with require_tool_call requires at least one allowed tool",
                ));
            }
            Ok(inference::ToolChoice::Allowed {
                tools: allowed,
                required: choice.require_tool_call,
            })
        }
        Err(_) => Err(Status::invalid_argument("unknown tool_choice mode")),
    }
}

fn convert_answer_constraint(
    constraint: Option<AnswerConstraint>,
) -> std::result::Result<Option<inference::Constraint>, Status> {
    let Some(constraint) = constraint.and_then(|c| c.constraint) else {
        return Ok(None);
    };
    match constraint {
        proto::answer_constraint::Constraint::JsonObject(true) => {
            Ok(Some(inference::Constraint::JsonObject))
        }
        proto::answer_constraint::Constraint::JsonObject(false) => Ok(None),
        proto::answer_constraint::Constraint::JsonSchema(raw) => {
            let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                Status::invalid_argument(format!("invalid answer_constraint json_schema: {e}"))
            })?;
            if !parsed.is_object() {
                return Err(Status::invalid_argument(
                    "answer_constraint json_schema must be a JSON object",
                ));
            }
            Ok(Some(inference::Constraint::Json(parsed)))
        }
        proto::answer_constraint::Constraint::Lark(source) => {
            Ok(Some(inference::Constraint::Lark(source)))
        }
    }
}

fn convert_sampling(sampling: Option<SamplingConfig>) -> inference::Sampling {
    let Some(s) = sampling else {
        return inference::Sampling::default();
    };
    inference::Sampling {
        seed: s.seed,
        temperature: s.temperature,
        top_p: s.top_p,
        min_p: s.min_p,
        top_k: s.top_k.map(serde_json::Number::from),
        repetition_penalty: s.repetition_penalty,
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
    }
}

fn convert_core_parameters(
    map: std::collections::HashMap<String, f32>,
) -> crate::model::CoreParameters {
    map.into_iter().collect()
}

fn next_continuation_id(state: &HttpState) -> String {
    format!(
        "cont-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    )
}

struct ActivityGuard<'a>(&'a HttpState);
impl Drop for ActivityGuard<'_> {
    fn drop(&mut self) {
        self.0.touch_activity();
    }
}

struct PrefillAnchorOutcome {
    prompt_tokens: Arc<Vec<u32>>,
    prefix_boundary_tokens: usize,
    reused_tokens: u64,
    prefix: Option<Arc<RenderedPrefix>>,
}

fn closed_prefix_boundary(prefix: Option<&RenderedPrefix>, prompt_len: usize) -> usize {
    prefix
        .and_then(RenderedPrefix::last_message_token_end)
        .filter(|&end| end <= prompt_len)
        .unwrap_or(prompt_len)
}

fn common_prefix_len(
    candidate: &[u32],
    parent_prompt: &[u32],
    parent_generated: &[u32],
) -> usize {
    candidate
        .iter()
        .zip(parent_prompt.iter().chain(parent_generated.iter()))
        .take_while(|(a, b)| a == b)
        .count()
}

fn parent_has_assistant_reasoning(parent: &super::continuations::ContinuationRecord) -> bool {
    parent.messages.last().is_some_and(|msg| {
        msg.role == inference::Role::Assistant
            && msg
                .parts
                .iter()
                .any(|p| matches!(p, inference::Part::Reasoning(text) if !text.is_empty()))
    })
}

fn required_parent_prefix_len(
    parent: &super::continuations::ContinuationRecord,
    delta_messages_empty: bool,
) -> usize {
    if delta_messages_empty {
        return parent.prompt_tokens.len();
    }
    if !parent.generated_tokens.is_empty() {
        // After a completed assistant turn, all tokens up through the opening of that assistant
        // turn remain invariant whenever reasoning is present or the prompt had no stripped open
        // reasoning header; otherwise the closed-message boundary prior to that header stays exact.
        if parent_has_assistant_reasoning(parent)
            || parent.prefix_boundary_tokens == parent.prompt_tokens.len()
        {
            return parent.prompt_tokens.len();
        }
        return parent.prefix_boundary_tokens;
    }
    parent.prefix_boundary_tokens
}

fn validate_inherited_header(
    parent: &super::continuations::ContinuationRecord,
    req_tools: Vec<ToolDefinition>,
    req_core_params: std::collections::HashMap<String, f32>,
    req_cache_salt: String,
) -> std::result::Result<
    (
        Vec<inference::Tool>,
        crate::model::CoreParameters,
        Option<String>,
    ),
    (&'static str, String),
> {
    if !req_tools.is_empty() {
        let converted =
            convert_tools(req_tools).map_err(|s| ("invalid_argument", s.message().to_owned()))?;
        if converted != parent.tools {
            return Err((
                "failed_precondition",
                "cannot change declared tools when continuing from parent continuation; use TOOL_CHOICE_ALLOWED to restrict callable tools without invalidating the KV prefix"
                    .to_owned(),
            ));
        }
    }
    if !req_core_params.is_empty() {
        let converted = convert_core_parameters(req_core_params);
        if converted != parent.core_parameters {
            return Err((
                "failed_precondition",
                "cannot change core_parameters when continuing from parent continuation".to_owned(),
            ));
        }
    }
    if !req_cache_salt.is_empty() && Some(req_cache_salt.as_str()) != parent.cache_salt.as_deref() {
        return Err((
            "failed_precondition",
            "cannot change cache_salt when continuing from parent continuation".to_owned(),
        ));
    }
    Ok((
        parent.tools.clone(),
        parent.core_parameters.clone(),
        parent.cache_salt.clone(),
    ))
}

async fn run_prefill_anchor(
    state: &Arc<HttpState>,
    messages: Vec<inference::Message>,
    tools: Vec<inference::Tool>,
    core_parameters: crate::model::CoreParameters,
    cache_salt: Option<String>,
    previous_prefix: Option<Arc<RenderedPrefix>>,
) -> std::result::Result<PrefillAnchorOutcome, Status> {
    if messages.is_empty() {
        return Err(Status::invalid_argument(
            "prefill requires at least one message",
        ));
    }
    let (model, grammar) = state.text_runtime().map_err(|e| map_error_to_status(&e))?;
    let model = model.clone();
    let grammar = grammar.clone();
    let _ingress = admit_generation_with_wake(state)
        .await
        .map_err(map_http_admit_error_to_status)?;
    let _activity = ActivityGuard(state);
    let frontend_permit = state
        .frontend_slots
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Status::unavailable("server is shutting down"))?;

    let inf_request = inference::Request {
        input: inference::Input::Conversation(messages),
        checkpoint_hints: Vec::new(),
        options: inference::Options {
            core_parameters,
            cache_salt,
            ..Default::default()
        },
        tools,
        tool_choice: inference::ToolChoice::Auto,
        parallel_tool_calls: true,
        choices: 1,
    };
    inf_request
        .validate()
        .map_err(|e| map_error_to_status(&e))?;

    let prep_state = state.clone();
    let prep_model = model.clone();
    let prep_grammar = grammar.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        let _permit = frontend_permit;
        request::compile_strict_validators_requiring_raw(&prep_grammar, &inf_request)?;
        request::prepare_validated_inference_with_prefix(
            &prep_state.frontend,
            prep_state.images.as_deref(),
            &prep_grammar,
            prep_model.config(),
            &inf_request,
            0,
            true,
            prep_model.input_store(),
            previous_prefix.as_deref(),
            true,
        )
    })
    .await
    .map_err(|e| Status::internal(format!("frontend task failed: {e}")))?
    .map_err(|e| map_error_to_status(&e))?;

    let next_prefix = prepared.prefix.map(Arc::new);
    let rendered_tokens = Arc::new(prepared.prompt.tokens.clone());
    let prefix_boundary_tokens =
        closed_prefix_boundary(next_prefix.as_deref(), rendered_tokens.len());
    let mut generation = model
        .prefill_anchor(prepared.prompt)
        .map_err(|e| map_error_to_status(&e))?;

    while let Some(event) = generation.events.recv().await {
        match event {
            runtime::GenerationEvent::Finished {
                reused_prompt_tokens,
                ..
            } => {
                return Ok(PrefillAnchorOutcome {
                    prompt_tokens: rendered_tokens,
                    prefix_boundary_tokens,
                    reused_tokens: reused_prompt_tokens,
                    prefix: next_prefix,
                });
            }
            runtime::GenerationEvent::Error(err)
            | runtime::GenerationEvent::AdmissionRejected(err) => {
                return Err(map_error_to_status(&err));
            }
            _ => {}
        }
    }
    Err(map_error_to_status(&generation.failure()))
}

#[tonic::async_trait]
impl ContinuationService for ContinuationsGrpc {
    async fn get_capabilities(
        &self,
        _request: Request<GetCapabilitiesRequest>,
    ) -> std::result::Result<Response<CapabilitiesResponse>, Status> {
        let config = self.state.runtime.config();
        let (text_model, has_grammar) = match &self.state.runtime {
            ServingRuntime::Text { model, grammar } => (Some(model), grammar.is_some()),
            ServingRuntime::Diffusion(_) => (None, false),
        };
        let tool_kind = config.contract.frontend.tools.as_ref().map(|t| t.kind);
        let strict_tools = has_grammar && tool_kind.is_some_and(supports_strict_tools_dialect);
        let sleep = self.state.runtime.sleep_status();
        let mut served_names = Vec::new();
        for name in std::iter::once(config.model_id.as_str())
            .chain(self.state.served_names.iter().map(String::as_str))
        {
            if !name.is_empty() && !served_names.iter().any(|existing| existing == name) {
                served_names.push(name.to_owned());
            }
        }
        let core_parameters = config
            .contract
            .core_parameters
            .iter()
            .map(|p| CoreParameterSpec {
                name: p.name.clone(),
                default_value: p.default_value,
                min_value: p.range.map_or(p.default_value, |r| r.min),
                max_value: p.range.map_or(p.default_value, |r| r.max),
            })
            .collect();

        Ok(Response::new(CapabilitiesResponse {
            model_id: config.model_id.clone(),
            served_names,
            max_model_len: config.limits.max_sequence_tokens as u32,
            vocab_size: config.contract.vocabulary as u32,
            max_concurrency: config.limits.max_active as u32,
            strict_tools,
            speculative_grammar_delivery: text_model
                .is_some_and(|model| model.has_grammar_delivery()),
            tool_parser_kind: tool_kind
                .map(tool_parser_kind_name)
                .unwrap_or_default()
                .to_owned(),
            allow_logprobs: config.logprob_token_id_capacity > 0,
            core_parameters,
            default_max_tokens: config.max_new_tokens,
            prefill_chunk_size: config.limits.prefill_chunk_size as u32,
            is_sleeping: sleep.is_sleeping,
            sleep_level: u32::from(sleep.level.unwrap_or(0)),
            supports_vision: self.state.images.is_some(),
            max_image_bytes: self
                .state
                .images
                .as_ref()
                .map_or(0, |p| p.max_encoded_bytes() as u64),
            max_images_per_prompt: self
                .state
                .images
                .as_ref()
                .map_or(0, |p| p.limits().max_images.min(u32::MAX as usize) as u32),
        }))
    }

    async fn create_continuation(
        &self,
        request: Request<CreateContinuationRequest>,
    ) -> std::result::Result<Response<proto::ContinuationInfo>, Status> {
        let req = request.into_inner();
        let (model, _) = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let messages: Vec<inference::Message> = req
            .messages
            .into_iter()
            .map(convert_message)
            .collect::<std::result::Result<_, _>>()?;
        let tools = convert_tools(req.tools)?;
        let core_parameters = convert_core_parameters(req.core_parameters);
        let cache_salt = (!req.cache_salt.is_empty()).then_some(req.cache_salt);

        model
            .config()
            .contract
            .resolve_core_parameters(&core_parameters)
            .map_err(|e| map_error_to_status(&e))?;

        let (consumed_tokens, prefix, prompt_tokens, prefix_boundary_tokens) = if req.prefill {
            let outcome = run_prefill_anchor(
                &self.state,
                messages.clone(),
                tools.clone(),
                core_parameters.clone(),
                cache_salt.clone(),
                None,
            )
            .await?;
            let count = outcome.prompt_tokens.len() as u64;
            (
                count,
                outcome.prefix,
                outcome.prompt_tokens,
                outcome.prefix_boundary_tokens,
            )
        } else {
            let validation_req = inference::Request {
                input: inference::Input::Conversation(messages.clone()),
                checkpoint_hints: Vec::new(),
                options: inference::Options {
                    core_parameters: core_parameters.clone(),
                    cache_salt: cache_salt.clone(),
                    ..Default::default()
                },
                tools: tools.clone(),
                tool_choice: inference::ToolChoice::Auto,
                parallel_tool_calls: true,
                choices: 1,
            };
            validation_req
                .validate()
                .map_err(|e| map_error_to_status(&e))?;
            (0, None, Arc::new(Vec::new()), 0)
        };

        let continuation_id = next_continuation_id(&self.state);
        let saved = self
            .state
            .continuations
            .put(NewContinuation {
                continuation_id,
                parent_continuation_id: None,
                messages,
                tools,
                core_parameters,
                cache_salt,
                consumed_tokens,
                model_id: model.config().model_id.clone(),
                prefix,
                prompt_tokens,
                generated_tokens: Arc::new(Vec::new()),
                prefix_boundary_tokens,
            })
            .map_err(map_continuation_error_to_status)?;

        Ok(Response::new(continuation_info(&saved)))
    }

    async fn get_continuation(
        &self,
        request: Request<GetContinuationRequest>,
    ) -> std::result::Result<Response<proto::ContinuationInfo>, Status> {
        let id = request.into_inner().continuation_id;
        let record = self
            .state
            .continuations
            .get(&id)
            .ok_or_else(|| Status::not_found(format!("continuation {id:?} not found")))?;
        Ok(Response::new(continuation_info(&record)))
    }

    async fn delete_continuation(
        &self,
        request: Request<DeleteContinuationRequest>,
    ) -> std::result::Result<Response<DeleteContinuationResponse>, Status> {
        let id = request.into_inner().continuation_id;
        if !self.state.continuations.delete(&id) {
            return Err(Status::not_found(format!("continuation {id:?} not found")));
        }
        Ok(Response::new(DeleteContinuationResponse { deleted: true }))
    }

    async fn append(
        &self,
        request: Request<Streaming<AppendRequest>>,
    ) -> std::result::Result<Response<AppendResponse>, Status> {
        let started = Instant::now();
        let (model, _) = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let model_id = model.config().model_id.clone();

        let mut stream = request.into_inner();
        let first = stream
            .next()
            .await
            .ok_or_else(|| Status::invalid_argument("Append stream ended before AppendHeader"))??;
        let header = match first.payload {
            Some(append_request::Payload::Header(header)) => header,
            _ => {
                return Err(Status::invalid_argument(
                    "first Append message must be AppendHeader",
                ));
            }
        };

        let role = convert_role(header.role)?;
        let parent = if header.parent_continuation_id.is_empty() {
            None
        } else {
            let found = self
                .state
                .continuations
                .get(&header.parent_continuation_id)
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "parent continuation {:?} not found",
                        header.parent_continuation_id
                    ))
                })?;
            Some(found)
        };

        let base_messages = parent
            .as_ref()
            .map_or_else(Vec::new, |p| p.messages.clone());
        let (tools, core_parameters, cache_salt) = if let Some(parent_rec) = parent.as_ref() {
            validate_inherited_header(
                parent_rec,
                header.tools,
                header.core_parameters,
                header.cache_salt,
            )
            .map_err(|(code, msg)| match code {
                "invalid_argument" => Status::invalid_argument(msg),
                _ => Status::failed_precondition(msg),
            })?
        } else {
            (
                convert_tools(header.tools)?,
                convert_core_parameters(header.core_parameters),
                (!header.cache_salt.is_empty()).then_some(header.cache_salt),
            )
        };
        model
            .config()
            .contract
            .resolve_core_parameters(&core_parameters)
            .map_err(|e| map_error_to_status(&e))?;

        let tool_call_id = (!header.tool_call_id.is_empty()).then_some(header.tool_call_id);
        let tool_name = (!header.tool_name.is_empty()).then_some(header.tool_name);
        let is_error = header.is_error;
        let parent_prefix = parent.as_ref().and_then(|p| p.prefix.clone());

        let build_messages = |text: &str| {
            let mut msgs = base_messages.clone();
            let appended = if role == inference::Role::Tool {
                inference::Message {
                    role,
                    parts: vec![inference::Part::ToolResult {
                        id: tool_call_id.clone(),
                        name: tool_name.clone(),
                        content: vec![inference::Part::Text(text.to_owned())],
                        is_error,
                    }],
                    phase: None,
                }
            } else {
                inference::Message {
                    role,
                    parts: vec![inference::Part::Text(text.to_owned())],
                    phase: None,
                }
            };
            msgs.push(appended);
            msgs
        };

        let mut accumulated = String::new();
        let mut last_prompt_tokens: Arc<Vec<u32>> = Arc::new(Vec::new());
        let mut last_prefix_boundary: usize = 0;
        let mut last_reused_tokens: u64 = 0;
        let mut last_prefix = parent_prefix;
        let mut prefilled_once = false;
        let mut dirty = false;

        while let Some(item) = stream.next().await {
            let item = item?;
            match item.payload {
                Some(append_request::Payload::Chunk(chunk)) => {
                    if accumulated.len().saturating_add(chunk.text.len())
                        > self.state.max_body_bytes
                    {
                        return Err(Status::invalid_argument(format!(
                            "Append text exceeds maximum body size ({} bytes)",
                            self.state.max_body_bytes
                        )));
                    }
                    accumulated.push_str(&chunk.text);
                    dirty = true;
                    if chunk.flush_prefill {
                        let msgs = build_messages(&accumulated);
                        let outcome = run_prefill_anchor(
                            &self.state,
                            msgs,
                            tools.clone(),
                            core_parameters.clone(),
                            cache_salt.clone(),
                            last_prefix.clone(),
                        )
                        .await?;
                        last_prompt_tokens = outcome.prompt_tokens;
                        last_prefix_boundary = outcome.prefix_boundary_tokens;
                        last_reused_tokens = outcome.reused_tokens;
                        if outcome.prefix.is_some() {
                            last_prefix = outcome.prefix;
                        }
                        prefilled_once = true;
                        dirty = false;
                    }
                }
                Some(append_request::Payload::Header(_)) => {
                    return Err(Status::invalid_argument(
                        "duplicate AppendHeader in Append stream",
                    ));
                }
                None => {
                    return Err(Status::invalid_argument("empty AppendRequest payload"));
                }
            }
        }

        let final_messages = build_messages(&accumulated);
        if dirty || !prefilled_once {
            let outcome = run_prefill_anchor(
                &self.state,
                final_messages.clone(),
                tools.clone(),
                core_parameters.clone(),
                cache_salt.clone(),
                last_prefix.clone(),
            )
            .await?;
            last_prompt_tokens = outcome.prompt_tokens;
            last_prefix_boundary = outcome.prefix_boundary_tokens;
            last_reused_tokens = outcome.reused_tokens;
            if outcome.prefix.is_some() {
                last_prefix = outcome.prefix;
            }
        }

        let continuation_id = next_continuation_id(&self.state);
        let parent_id = (!header.parent_continuation_id.is_empty())
            .then_some(header.parent_continuation_id);
        let consumed_tokens = last_prompt_tokens.len() as u64;
        let saved = self
            .state
            .continuations
            .put(NewContinuation {
                continuation_id,
                parent_continuation_id: parent_id,
                messages: final_messages,
                tools,
                core_parameters,
                cache_salt,
                consumed_tokens,
                model_id,
                prefix: last_prefix,
                prompt_tokens: last_prompt_tokens,
                generated_tokens: Arc::new(Vec::new()),
                prefix_boundary_tokens: last_prefix_boundary,
            })
            .map_err(map_continuation_error_to_status)?;

        Ok(Response::new(AppendResponse {
            continuation: Some(continuation_info(&saved)),
            prompt_tokens: consumed_tokens,
            reused_tokens: last_reused_tokens,
            elapsed_ms: started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        }))
    }

    type SessionStream = Pin<
        Box<
            dyn futures_util::Stream<Item = std::result::Result<SessionServerEvent, Status>>
                + Send
                + 'static,
        >,
    >;

    async fn session(
        &self,
        request: Request<Streaming<SessionClientEvent>>,
    ) -> std::result::Result<Response<Self::SessionStream>, Status> {
        let _ = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;

        let inbound = request.into_inner();
        let state = self.state.clone();
        let (out_tx, out_rx) = mpsc::channel::<std::result::Result<SessionServerEvent, Status>>(
            SESSION_EVENT_BUFFER,
        );

        tokio::spawn(async move {
            run_session_loop(state, inbound, out_tx).await;
        });

        let stream = async_stream::stream! {
            let mut rx = out_rx;
            while let Some(item) = rx.recv().await {
                yield item;
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }
}

struct TurnOutput {
    event: session_server_event::Event,
    terminal: bool,
}

struct ActiveTurnTask {
    handle: tokio::task::JoinHandle<()>,
    rx: mpsc::Receiver<TurnOutput>,
}

impl ActiveTurnTask {
    async fn cancel(self) {
        self.handle.abort();
        let _ = self.handle.await;
    }

    fn abort(self) {
        self.handle.abort();
    }
}

async fn send_session_event(
    tx: &mpsc::Sender<std::result::Result<SessionServerEvent, Status>>,
    sequence: &mut u64,
    event: session_server_event::Event,
) -> bool {
    *sequence += 1;
    tx.send(Ok(SessionServerEvent {
        sequence: *sequence,
        event: Some(event),
    }))
    .await
    .is_ok()
}

fn make_session_error(
    code: impl Into<String>,
    message: impl Into<String>,
) -> session_server_event::Event {
    session_server_event::Event::Error(SessionError {
        code: code.into(),
        message: message.into(),
    })
}

async fn run_session_loop(
    state: Arc<HttpState>,
    mut inbound: Streaming<SessionClientEvent>,
    out_tx: mpsc::Sender<std::result::Result<SessionServerEvent, Status>>,
) {
    let mut shutdown = state.shutdown_tx.subscribe();
    let mut sequence: u64 = 0;
    let mut active_turn: Option<ActiveTurnTask> = None;

    loop {
        if *shutdown.borrow() {
            if let Some(turn) = active_turn.take() {
                turn.abort();
            }
            break;
        }

        if let Some(turn) = active_turn.as_mut() {
            tokio::select! {
                _ = out_tx.closed() => {
                    if let Some(turn) = active_turn.take() {
                        turn.abort();
                    }
                    break;
                }
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        if let Some(turn) = active_turn.take() {
                            turn.abort();
                        }
                        break;
                    }
                }
                maybe_event = turn.rx.recv() => {
                    match maybe_event {
                        Some(output) => {
                            let terminal = output.terminal;
                            if !send_session_event(&out_tx, &mut sequence, output.event).await {
                                if let Some(turn) = active_turn.take() {
                                    turn.abort();
                                }
                                break;
                            }
                            if terminal {
                                active_turn = None;
                            }
                        }
                        None => {
                            active_turn = None;
                        }
                    }
                }
                maybe_client = inbound.next() => {
                    match maybe_client {
                        Some(Ok(msg)) => {
                            if !handle_session_client_event(
                                &state,
                                msg,
                                &out_tx,
                                &mut sequence,
                                &mut active_turn,
                            ).await {
                                if let Some(turn) = active_turn.take() {
                                    turn.abort();
                                }
                                break;
                            }
                        }
                        Some(Err(_)) | None => {
                            if let Some(turn) = active_turn.take() {
                                turn.abort();
                            }
                            break;
                        }
                    }
                }
            }
        } else {
            tokio::select! {
                _ = out_tx.closed() => break,
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                maybe_client = inbound.next() => {
                    match maybe_client {
                        Some(Ok(msg)) => {
                            if !handle_session_client_event(
                                &state,
                                msg,
                                &out_tx,
                                &mut sequence,
                                &mut active_turn,
                            ).await {
                                if let Some(turn) = active_turn.take() {
                                    turn.abort();
                                }
                                break;
                            }
                        }
                        Some(Err(_)) | None => break,
                    }
                }
            }
        }
    }
}

async fn handle_session_client_event(
    state: &Arc<HttpState>,
    msg: SessionClientEvent,
    out_tx: &mpsc::Sender<std::result::Result<SessionServerEvent, Status>>,
    sequence: &mut u64,
    active_turn: &mut Option<ActiveTurnTask>,
) -> bool {
    match msg.event {
        Some(session_client_event::Event::Cancel(_)) => {
            if let Some(turn) = active_turn.take() {
                // Aborting and awaiting the turn task drops the active `Generation` handle and
                // releases its ingress permit before returning control to the session loop.
                turn.cancel().await;
            }
            true
        }
        Some(session_client_event::Event::Start(start)) => {
            if active_turn.is_some() {
                return send_session_event(
                    out_tx,
                    sequence,
                    make_session_error(
                        "failed_precondition",
                        "a turn is already in progress in this session",
                    ),
                )
                .await;
            }
            let (turn_tx, turn_rx) = mpsc::channel(SESSION_EVENT_BUFFER);
            let turn_state = state.clone();
            let handle = tokio::spawn(async move {
                run_session_turn(turn_state, start, turn_tx).await;
            });
            *active_turn = Some(ActiveTurnTask {
                handle,
                rx: turn_rx,
            });
            true
        }
        None => {
            send_session_event(
                out_tx,
                sequence,
                make_session_error("invalid_argument", "empty SessionClientEvent"),
            )
            .await
        }
    }
}

async fn emit_turn(
    tx: &mpsc::Sender<TurnOutput>,
    event: session_server_event::Event,
    terminal: bool,
) -> bool {
    tx.send(TurnOutput { event, terminal }).await.is_ok()
}

async fn emit_turn_error(
    tx: &mpsc::Sender<TurnOutput>,
    code: impl Into<String>,
    message: impl Into<String>,
    terminal: bool,
) -> bool {
    emit_turn(tx, make_session_error(code, message), terminal).await
}

fn assistant_message_from_output(blocks: &[output::Block]) -> Option<inference::Message> {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            output::Block::Text(text) => parts.push(inference::Part::Text(text.clone())),
            output::Block::Reasoning(text) => parts.push(inference::Part::Reasoning(text.clone())),
            output::Block::Tool {
                id,
                name,
                arguments,
                ..
            } => {
                let parsed = serde_json::from_str::<Value>(arguments)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| json!({}));
                parts.push(inference::Part::ToolCall {
                    id: Some(id.clone()),
                    name: name.clone(),
                    arguments: parsed,
                    arguments_source: Some(arguments.clone()),
                });
            }
        }
    }
    (!parts.is_empty()).then_some(inference::Message {
        role: inference::Role::Assistant,
        parts,
        phase: None,
    })
}

async fn apply_parsed_events(
    tx: &mpsc::Sender<TurnOutput>,
    turn_id: &str,
    turn_started: Instant,
    tool_choice: &inference::ToolChoice,
    strict_validators: &HashMap<String, crate::grammar::TextGrammar>,
    events: Vec<OutputEvent>,
    response_output: &mut output::ResponseOutput,
    ttft_ms: &mut Option<u64>,
) -> std::result::Result<bool, Error> {
    for event in events {
        let changes = response_output.apply(event, turn_id)?;
        for change in changes {
            match change {
                output::Change::Start(idx) => {
                    if let output::Block::Tool {
                        index, id, name, ..
                    } = &response_output.blocks[idx]
                    {
                        match tool_choice {
                            inference::ToolChoice::None => {
                                return Err(format!(
                                    "model emitted tool {name:?}, but tool_choice is none"
                                )
                                .into());
                            }
                            inference::ToolChoice::Named(selected) if name != selected => {
                                return Err(format!(
                                    "model emitted tool {name:?}, but tool_choice selects {selected:?}"
                                )
                                .into());
                            }
                            inference::ToolChoice::Allowed { tools, .. }
                                if !tools.iter().any(|allowed| allowed == name) =>
                            {
                                return Err(format!(
                                    "model emitted tool {name:?}, which is outside allowed_tools"
                                )
                                .into());
                            }
                            _ => {}
                        }
                        ttft_ms.get_or_insert_with(|| {
                            turn_started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64
                        });
                        if !emit_turn(
                            tx,
                            session_server_event::Event::ToolCallDelta(ToolCallDelta {
                                call_index: *index as u32,
                                id: id.clone(),
                                name: name.clone(),
                                arguments_delta: String::new(),
                                completed: false,
                                arguments_json: String::new(),
                            }),
                            false,
                        )
                        .await
                        {
                            return Ok(false);
                        }
                    }
                }
                output::Change::Delta(idx, delta) => {
                    ttft_ms.get_or_insert_with(|| {
                        turn_started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64
                    });
                    let ev = match &response_output.blocks[idx] {
                        output::Block::Text(_) => {
                            session_server_event::Event::TextDelta(TextDelta { text: delta })
                        }
                        output::Block::Reasoning(_) => {
                            session_server_event::Event::ReasoningDelta(ReasoningDelta {
                                text: delta,
                            })
                        }
                        output::Block::Tool {
                            index, id, name, ..
                        } => session_server_event::Event::ToolCallDelta(ToolCallDelta {
                            call_index: *index as u32,
                            id: id.clone(),
                            name: name.clone(),
                            arguments_delta: delta,
                            completed: false,
                            arguments_json: String::new(),
                        }),
                    };
                    if !emit_turn(tx, ev, false).await {
                        return Ok(false);
                    }
                }
                output::Change::End(idx) => {
                    if response_output.is_abandoned(idx) {
                        response_output.discard_abandoned();
                        continue;
                    }
                    if let output::Block::Tool {
                        index,
                        id,
                        name,
                        arguments,
                        ..
                    } = &response_output.blocks[idx]
                    {
                        if let Some(validator) = strict_validators.get(name) {
                            validator.validate(arguments)?;
                        }
                        if !emit_turn(
                            tx,
                            session_server_event::Event::ToolCallDelta(ToolCallDelta {
                                call_index: *index as u32,
                                id: id.clone(),
                                name: name.clone(),
                                arguments_delta: String::new(),
                                completed: true,
                                arguments_json: arguments.clone(),
                            }),
                            false,
                        )
                        .await
                        {
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

async fn run_session_turn(
    state: Arc<HttpState>,
    start: StartTurn,
    tx: mpsc::Sender<TurnOutput>,
) {
    let turn_started = Instant::now();
    let (model, grammar) = match state.text_runtime() {
        Ok((model, grammar)) => (model.clone(), grammar.clone()),
        Err(err) => {
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
    };

    let parent = if start.parent_continuation_id.is_empty() {
        None
    } else {
        match state.continuations.get(&start.parent_continuation_id) {
            Some(found) => Some(found),
            None => {
                let _ = emit_turn_error(
                    &tx,
                    "not_found",
                    format!(
                        "parent continuation {:?} not found",
                        start.parent_continuation_id
                    ),
                    true,
                )
                .await;
                return;
            }
        }
    };

    if start.require_exact_prefix && parent.is_none() {
        let _ = emit_turn_error(
            &tx,
            "invalid_argument",
            "require_exact_prefix requires a parent_continuation_id",
            true,
        )
        .await;
        return;
    }

    let delta_messages_empty = start.delta_messages.is_empty();
    let mut messages = parent
        .as_ref()
        .map_or_else(Vec::new, |p| p.messages.clone());
    for delta in start.delta_messages {
        match convert_message(delta) {
            Ok(msg) => messages.push(msg),
            Err(status) => {
                let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
                return;
            }
        }
    }
    if messages.is_empty() {
        let _ = emit_turn_error(
            &tx,
            "invalid_argument",
            "StartTurn requires at least one message (via parent continuation or delta_messages)",
            true,
        )
        .await;
        return;
    }

    let tool_choice = match convert_tool_choice(start.tool_choice) {
        Ok(tc) => tc,
        Err(status) => {
            let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
            return;
        }
    };
    let (tools, core_parameters, cache_salt) = if let Some(parent_rec) = parent.as_ref() {
        match validate_inherited_header(
            parent_rec,
            start.tools,
            start.core_parameters,
            start.cache_salt,
        ) {
            Ok(inherited) => inherited,
            Err((code, msg)) => {
                let _ = emit_turn_error(&tx, code, msg, true).await;
                return;
            }
        }
    } else {
        let tools = match convert_tools(start.tools) {
            Ok(tools) => tools,
            Err(status) => {
                let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
                return;
            }
        };
        let core_parameters = convert_core_parameters(start.core_parameters);
        let cache_salt = (!start.cache_salt.is_empty()).then_some(start.cache_salt);
        (tools, core_parameters, cache_salt)
    };
    let stored_tools = tools.clone();

    let constraint = match convert_answer_constraint(start.answer_constraint) {
        Ok(c) => c,
        Err(status) => {
            let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
            return;
        }
    };

    let mut template = serde_json::Map::new();
    match start.continue_final_message.as_str() {
        "" => {}
        "true" => {
            template.insert("continue_final_message".into(), Value::Bool(true));
        }
        "content" | "reasoning_content" => {
            template.insert(
                "continue_final_message".into(),
                Value::String(start.continue_final_message.clone()),
            );
        }
        other => {
            let _ = emit_turn_error(
                &tx,
                "invalid_argument",
                format!("invalid continue_final_message value {other:?}"),
                true,
            )
            .await;
            return;
        }
    }

    let thinking_budget = match start.thinking_token_budget {
        Some(0) => {
            let _ = emit_turn_error(
                &tx,
                "invalid_argument",
                "thinking_token_budget must be positive",
                true,
            )
            .await;
            return;
        }
        Some(n) => Some(inference::ThinkingBudget::Required(u64::from(n))),
        None => state
            .thinking_token_budget
            .map(|n| inference::ThinkingBudget::Advisory(u64::from(n))),
    };

    let inf_request = inference::Request {
        input: inference::Input::Conversation(messages.clone()),
        checkpoint_hints: Vec::new(),
        options: inference::Options {
            sampling: convert_sampling(start.sampling),
            core_parameters: core_parameters.clone(),
            output_limit: start.max_output_tokens.map(u64::from),
            thinking_budget,
            constraint,
            cache_salt: cache_salt.clone(),
            template,
            ..Default::default()
        },
        tools,
        tool_choice: tool_choice.clone(),
        parallel_tool_calls: start.parallel_tool_calls,
        choices: 1,
    };
    if let Err(err) = inf_request.validate() {
        let _ = emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
        return;
    }

    let _ingress = match admit_generation_with_wake(&state).await {
        Ok(permit) => permit,
        Err((code, message)) => {
            let _ = emit_turn_error(&tx, map_http_admit_error_to_session_code(code), message, true)
                .await;
            return;
        }
    };
    let _activity = ActivityGuard(&state);

    let frontend_permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => {
            let _ = emit_turn_error(&tx, "unavailable", "server is shutting down", true).await;
            return;
        }
    };

    let parent_prefix = parent.as_ref().and_then(|p| p.prefix.clone());
    let prep_state = state.clone();
    let prep_model = model.clone();
    let prep_grammar = grammar.clone();
    let prep_result = tokio::task::spawn_blocking(move || {
        let _permit = frontend_permit;
        let strict_validators =
            request::compile_strict_validators_requiring_raw(&prep_grammar, &inf_request)?;
        let prepared = request::prepare_validated_inference_with_prefix(
            &prep_state.frontend,
            prep_state.images.as_deref(),
            &prep_grammar,
            prep_model.config(),
            &inf_request,
            0,
            false,
            prep_model.input_store(),
            parent_prefix.as_deref(),
            true,
        )?;
        Ok::<_, Error>((prepared, strict_validators))
    })
    .await;

    let (prepared, strict_validators) = match prep_result {
        Ok(Ok(tuple)) => tuple,
        Ok(Err(err)) => {
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
        Err(err) => {
            let _ = emit_turn_error(&tx, "internal", format!("frontend task failed: {err}"), true)
                .await;
            return;
        }
    };

    let prompt_tokens = prepared.prompt.tokens.len();
    let parent_prefix_tokens = parent.as_ref().map_or(0usize, |p| {
        common_prefix_len(&prepared.prompt.tokens, &p.prompt_tokens, &p.generated_tokens)
    });
    if start.require_exact_prefix {
        let Some(parent_rec) = parent.as_ref() else {
            let _ = emit_turn_error(
                &tx,
                "invalid_argument",
                "require_exact_prefix requires a parent_continuation_id",
                true,
            )
            .await;
            return;
        };
        if parent_rec.prompt_tokens.is_empty() {
            let _ = emit_turn_error(
                &tx,
                "failed_precondition",
                "parent continuation has no anchored token prefix (create with prefill=true or fork from a completed turn)",
                true,
            )
            .await;
            return;
        }
        let required_len = required_parent_prefix_len(parent_rec, delta_messages_empty);
        if parent_prefix_tokens < required_len {
            let _ = emit_turn_error(
                &tx,
                "failed_precondition",
                format!(
                    "exact continuation prefix violated: matched {parent_prefix_tokens} of {required_len} required parent tokens (prompt_tokens={prompt_tokens})"
                ),
                true,
            )
            .await;
            return;
        }
    }

    let turn_prompt_tokens = Arc::new(prepared.prompt.tokens.clone());
    let speculative_grammar_active =
        prepared.prompt.grammar.is_some() && model.has_grammar_delivery();
    let next_prefix = prepared.prefix.map(Arc::new);
    let prefix_boundary_tokens = closed_prefix_boundary(next_prefix.as_deref(), prompt_tokens);
    let output_config = prepared.output;
    let sampling_clamps = prepared.sampling_clamps;
    let turn_id = format!(
        "turn-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );

    let mut generation = match model.generate(prepared.prompt) {
        Ok(generation) => generation,
        Err(err) => {
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
    };

    if let Err(err) = runtime::await_admission(std::slice::from_mut(&mut generation)).await {
        let _ = emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
        return;
    }
    if !sampling_clamps.is_empty() {
        model.metrics().sampling_clamps.record(sampling_clamps);
    }

    let mut decoder = output::Decoder::<OutputPipeline>::new(
        &state.frontend,
        &model.config().eos_token_ids,
        output_config,
    );
    let mut response_output = output::ResponseOutput::default();
    let mut generated_token_ids: Vec<u32> = Vec::new();
    let mut started_emitted = false;
    let mut ttft_ms: Option<u64> = None;

    while let Some(event) = generation.events.recv().await {
        match event {
            runtime::GenerationEvent::Token(token) => {
                generated_token_ids.push(token);
                if !started_emitted {
                    started_emitted = true;
                    let reused = generation.take_reused_prompt_tokens().unwrap_or(0);
                    if !emit_turn(
                        &tx,
                        session_server_event::Event::Started(TurnStarted {
                            turn_id: turn_id.clone(),
                            prompt_tokens: prompt_tokens as u64,
                            reused_tokens: reused,
                            speculative_grammar_active,
                            parent_prefix_tokens: parent_prefix_tokens as u64,
                        }),
                        false,
                    )
                    .await
                    {
                        return;
                    }
                }
                match decoder.push(token) {
                    Ok(parsed) => match apply_parsed_events(
                        &tx,
                        &turn_id,
                        turn_started,
                        &tool_choice,
                        &strict_validators,
                        parsed,
                        &mut response_output,
                        &mut ttft_ms,
                    )
                    .await
                    {
                        Ok(true) => {}
                        Ok(false) => return,
                        Err(err) => {
                            let _ = emit_turn_error(
                                &tx,
                                map_error_to_session_code(&err),
                                err.to_string(),
                                true,
                            )
                            .await;
                            return;
                        }
                    },
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
            }
            runtime::GenerationEvent::Protocol(pieces) => {
                for piece in &pieces {
                    if let crate::output::Piece::Token(token) = piece {
                        generated_token_ids.push(*token);
                    }
                }
                if !started_emitted {
                    started_emitted = true;
                    let reused = generation.take_reused_prompt_tokens().unwrap_or(0);
                    if !emit_turn(
                        &tx,
                        session_server_event::Event::Started(TurnStarted {
                            turn_id: turn_id.clone(),
                            prompt_tokens: prompt_tokens as u64,
                            reused_tokens: reused,
                            speculative_grammar_active,
                            parent_prefix_tokens: parent_prefix_tokens as u64,
                        }),
                        false,
                    )
                    .await
                    {
                        return;
                    }
                }
                match decoder.push_protocol(pieces) {
                    Ok(parsed) => match apply_parsed_events(
                        &tx,
                        &turn_id,
                        turn_started,
                        &tool_choice,
                        &strict_validators,
                        parsed,
                        &mut response_output,
                        &mut ttft_ms,
                    )
                    .await
                    {
                        Ok(true) => {}
                        Ok(false) => return,
                        Err(err) => {
                            let _ = emit_turn_error(
                                &tx,
                                map_error_to_session_code(&err),
                                err.to_string(),
                                true,
                            )
                            .await;
                            return;
                        }
                    },
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
            }
            runtime::GenerationEvent::Finished {
                prompt_tokens: final_prompt_tokens,
                generated_tokens,
                reused_prompt_tokens,
                reason,
                termination,
                ..
            } => {
                if !started_emitted
                    && !emit_turn(
                        &tx,
                        session_server_event::Event::Started(TurnStarted {
                            turn_id: turn_id.clone(),
                            prompt_tokens: final_prompt_tokens as u64,
                            reused_tokens: reused_prompt_tokens,
                            speculative_grammar_active,
                            parent_prefix_tokens: parent_prefix_tokens as u64,
                        }),
                        false,
                    )
                    .await
                {
                    return;
                }
                let tail = match decoder.finish(termination) {
                    Ok(events) => events,
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                };
                match apply_parsed_events(
                    &tx,
                    &turn_id,
                    turn_started,
                    &tool_choice,
                    &strict_validators,
                    tail,
                    &mut response_output,
                    &mut ttft_ms,
                )
                .await
                {
                    Ok(true) => {}
                    Ok(false) => return,
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
                match response_output.finish(termination) {
                    Ok(changes) => {
                        for change in changes {
                            if let output::Change::End(idx) = change
                                && response_output.is_abandoned(idx)
                            {
                                response_output.discard_abandoned();
                            }
                        }
                    }
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
                if termination == Termination::Eos
                    && matches!(
                        tool_choice,
                        inference::ToolChoice::Required
                            | inference::ToolChoice::Named(_)
                            | inference::ToolChoice::Allowed { required: true, .. }
                    )
                    && !response_output.has_tools()
                {
                    let _ = emit_turn_error(
                        &tx,
                        "invalid_argument",
                        "required tool choice was not satisfied: the model did not produce a completed tool call",
                        true,
                    )
                    .await;
                    return;
                }

                let finish_reason = if response_output.has_tools() && termination == Termination::Eos
                {
                    "tool_calls".to_owned()
                } else {
                    reason.to_owned()
                };

                if let Some(assistant) = assistant_message_from_output(&response_output.blocks) {
                    messages.push(assistant);
                }

                let continuation_id = next_continuation_id(&state);
                let parent_id = (!start.parent_continuation_id.is_empty())
                    .then_some(start.parent_continuation_id);
                let saved = match state.continuations.put(NewContinuation {
                    continuation_id,
                    parent_continuation_id: parent_id,
                    messages,
                    tools: stored_tools,
                    core_parameters,
                    cache_salt,
                    consumed_tokens: final_prompt_tokens as u64 + u64::from(generated_tokens),
                    model_id: model.config().model_id.clone(),
                    prefix: next_prefix,
                    prompt_tokens: turn_prompt_tokens,
                    generated_tokens: Arc::new(generated_token_ids),
                    prefix_boundary_tokens,
                }) {
                    Ok(rec) => rec,
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_continuation_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                };
                let info = continuation_info(&saved);
                let elapsed_ms =
                    turn_started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                let resolved_ttft_ms = ttft_ms.unwrap_or(elapsed_ms);

                let _ = emit_turn(
                    &tx,
                    session_server_event::Event::Completed(TurnCompleted {
                        continuation: Some(info),
                        finish_reason,
                        prompt_tokens: final_prompt_tokens as u64,
                        reused_tokens: reused_prompt_tokens,
                        output_tokens: u64::from(generated_tokens),
                        ttft_ms: resolved_ttft_ms,
                        elapsed_ms,
                    }),
                    true,
                )
                .await;
                return;
            }
            runtime::GenerationEvent::Error(err)
            | runtime::GenerationEvent::AdmissionRejected(err) => {
                let _ = emit_turn_error(
                    &tx,
                    map_error_to_session_code(&err),
                    err.to_string(),
                    true,
                )
                .await;
                return;
            }
            _ => {}
        }
    }

    let err = generation.failure();
    let _ = emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_message_maps_user_and_tool_result_images() {
        let user_msg = ConversationMessage {
            role: proto::Role::User as i32,
            parts: vec![
                proto::MessagePart {
                    part: Some(message_part::Part::Text("Inspect this".into())),
                },
                proto::MessagePart {
                    part: Some(message_part::Part::ImageUrl(
                        "data:image/png;base64,AAAA".into(),
                    )),
                },
            ],
            phase: String::new(),
        };
        let converted_user = convert_message(user_msg).expect("valid user image message");
        assert_eq!(converted_user.role, inference::Role::User);
        assert_eq!(converted_user.parts.len(), 2);
        assert!(matches!(
            &converted_user.parts[1],
            inference::Part::Image(url) if url == "data:image/png;base64,AAAA"
        ));

        let tool_msg = ConversationMessage {
            role: proto::Role::Tool as i32,
            parts: vec![proto::MessagePart {
                part: Some(message_part::Part::ToolResult(proto::ToolResultPart {
                    id: "call-1".into(),
                    name: "explore".into(),
                    content: "Summary: header overlaps".into(),
                    is_error: false,
                    image_urls: vec![
                        "data:image/png;base64,BBBB".into(),
                        "data:image/jpeg;base64,CCCC".into(),
                    ],
                })),
            }],
            phase: String::new(),
        };
        let converted_tool = convert_message(tool_msg).expect("valid tool result with images");
        assert_eq!(converted_tool.role, inference::Role::Tool);
        match &converted_tool.parts[0] {
            inference::Part::ToolResult {
                id,
                name,
                content,
                is_error,
            } => {
                assert_eq!(id.as_deref(), Some("call-1"));
                assert_eq!(name.as_deref(), Some("explore"));
                assert!(!is_error);
                assert_eq!(content.len(), 3);
                assert!(matches!(&content[0], inference::Part::Text(t) if t == "Summary: header overlaps"));
                assert!(matches!(&content[1], inference::Part::Image(u) if u == "data:image/png;base64,BBBB"));
                assert!(matches!(&content[2], inference::Part::Image(u) if u == "data:image/jpeg;base64,CCCC"));
            }
            other => panic!("expected ToolResult part, got {other:?}"),
        }

        // Empty image URLs must be rejected as invalid_argument.
        let bad_tool = ConversationMessage {
            role: proto::Role::Tool as i32,
            parts: vec![proto::MessagePart {
                part: Some(message_part::Part::ToolResult(proto::ToolResultPart {
                    id: "call-2".into(),
                    name: "view_image".into(),
                    content: "ok".into(),
                    is_error: false,
                    image_urls: vec![String::new()],
                })),
            }],
            phase: String::new(),
        };
        assert_eq!(
            convert_message(bad_tool).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    }
}
