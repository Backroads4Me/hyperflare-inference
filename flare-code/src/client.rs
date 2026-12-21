/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native gRPC (`ContinuationService`), HTTP (`/health`, `/v1/models`, `/metrics`, `/v1/sleep`,
//! `/v1/wake_up`, `/v1/systemone`), and mDNS (`_ai-gateway._tcp.local.`) client for Flare servers.

use std::{
    net::IpAddr,
    pin::Pin,
    task::{Context, Poll},
    time::{Duration, Instant},
};

use futures_util::Stream;
use mdns_sd::{ResolvedService, ServiceDaemon, ServiceEvent};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::mpsc;
use tonic::{
    metadata::MetadataValue,
    transport::{Channel, Endpoint},
};

use crate::proto::{
    AppendRequest, AppendResponse, CapabilitiesResponse, ContinuationInfo,
    CreateContinuationRequest, DeleteContinuationRequest, DeleteContinuationResponse,
    GetCapabilitiesRequest, GetContinuationRequest, SessionClientEvent, SessionServerEvent,
    continuation_service_client::ContinuationServiceClient,
};

/// DNS-SD service type advertised by Flare HTTP/gRPC endpoints.
pub const AI_GATEWAY_SERVICE_TYPE: &str = "_ai-gateway._tcp.local.";
/// Default loopback endpoint probed before mDNS browsing.
pub const DEFAULT_LOOPBACK_URL: &str = "http://127.0.0.1:8000";

const LOCAL_PROBE_TIMEOUT: Duration = Duration::from_millis(300);
/// Default mDNS browse window when discovering all advertised `_ai-gateway._tcp.local.` servers.
pub const DEFAULT_MDNS_DISCOVERY_TIMEOUT: Duration = Duration::from_millis(1200);
const MDNS_BROWSE_TIMEOUT: Duration = Duration::from_millis(1500);
const MDNS_TEARDOWN_TIMEOUT: Duration = Duration::from_millis(500);
const CAPABILITY_PROBE_TIMEOUT: Duration = Duration::from_millis(1000);
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const WAKE_HTTP_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Error)]
pub enum ClientError {
    #[error("invalid server URL {url:?}: {message}")]
    InvalidUrl { url: String, message: String },
    #[error("server discovery failed: {0}")]
    Discovery(String),
    #[error("gRPC transport error: {0}")]
    Transport(#[from] tonic::transport::Error),
    #[error("gRPC RPC error: {0}")]
    Grpc(#[from] tonic::Status),
    #[error("HTTP request to {url} failed: {message}")]
    Http { url: String, message: String },
    #[error("HTTP {status} from {url}: {detail}")]
    HttpStatus {
        url: String,
        status: u16,
        detail: String,
    },
    #[error("invalid response payload from {url}: {message}")]
    Decode { url: String, message: String },
}

/// Minimal `Stream` adapter over a Tokio `mpsc::Receiver` for client-streaming gRPC RPCs.
pub struct ReceiverStream<T> {
    rx: mpsc::Receiver<T>,
}

impl<T> ReceiverStream<T> {
    pub fn new(rx: mpsc::Receiver<T>) -> Self {
        Self { rx }
    }
}

impl<T> Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// Parsed response from `GET /health`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthStatus {
    pub status: String,
    #[serde(default)]
    pub level: Option<u32>,
}

impl HealthStatus {
    pub fn is_sleeping(&self) -> bool {
        self.status == "sleeping"
    }
}

/// Nested sleep status included in `GET /metrics?format=json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SleepSnapshot {
    pub is_sleeping: bool,
    pub level: Option<u32>,
}

/// Telemetry counters and gauges parsed from `GET /metrics?format=json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricsSnapshot {
    pub prefill_tokens: u64,
    pub generated_tokens: u64,
    pub accepted_drafts: u64,
    pub draft_rounds: u64,
    pub verification_drafts: u64,
    pub verification_rounds: u64,
    pub request_kv_pages: u64,
    pub reserved_kv_pages: u64,
    pub cached_pages: u64,
    pub free_pages: u64,
    pub total_pages: u64,
    pub page_tokens: u64,
    pub reused_tokens: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    pub host_memory_records: u64,
    pub host_disk_records: u64,
    pub sleep: Option<SleepSnapshot>,
}

/// Candidate endpoint extracted from `_ai-gateway._tcp.local.` mDNS records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredService {
    pub fullname: String,
    pub addresses: Vec<IpAddr>,
    pub port: u16,
    pub protocols: Vec<String>,
    pub product: String,
    pub server_id: String,
    pub tls: bool,
    pub path: String,
}

impl DiscoveredService {
    fn from_resolved(service: &ResolvedService) -> Self {
        let mut protocols = Vec::new();
        let mut product = String::new();
        let mut server_id = String::new();
        let mut tls = false;
        let mut path = "/".to_owned();
        for prop in service.txt_properties.iter() {
            match prop.key().to_ascii_lowercase().as_str() {
                "protocols" => {
                    protocols = prop
                        .val_str()
                        .split(',')
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
                "product" => product = prop.val_str().trim().to_ascii_lowercase(),
                "id" => server_id = prop.val_str().trim().to_owned(),
                "tls" => tls = prop.val_str().trim() == "1",
                "path" => {
                    let raw = prop.val_str().trim();
                    if !raw.is_empty() {
                        path = raw.to_owned();
                    }
                }
                _ => {}
            }
        }
        let addresses = service
            .addresses
            .iter()
            .map(|addr| addr.to_ip_addr())
            .collect();
        Self {
            fullname: service.fullname.clone(),
            addresses,
            port: service.port,
            protocols,
            product,
            server_id,
            tls,
            path,
        }
    }

    /// Friendly instance label stripped of the `._ai-gateway._tcp.local.` service suffix.
    pub fn instance_name(&self) -> String {
        let suffix = format!(".{AI_GATEWAY_SERVICE_TYPE}");
        self.fullname
            .strip_suffix(&suffix)
            .unwrap_or(self.fullname.trim_end_matches('.'))
            .to_owned()
    }

    pub fn supports_continuations_grpc(&self) -> bool {
        self.protocols.iter().any(|p| p == "continuations-grpc")
    }

    pub fn preferred_ip(&self) -> Option<IpAddr> {
        let mut ipv4_fallback = None;
        let mut ipv6_global = None;
        let mut ipv6_fallback = None;
        for &ip in &self.addresses {
            match ip {
                IpAddr::V4(v4) => {
                    if !v4.is_loopback() {
                        return Some(ip);
                    }
                    if ipv4_fallback.is_none() {
                        ipv4_fallback = Some(ip);
                    }
                }
                IpAddr::V6(v6) => {
                    if !v6.is_loopback() && !v6.is_unicast_link_local() && ipv6_global.is_none() {
                        ipv6_global = Some(ip);
                    } else if ipv6_fallback.is_none() {
                        ipv6_fallback = Some(ip);
                    }
                }
            }
        }
        ipv4_fallback.or(ipv6_global).or(ipv6_fallback)
    }

    pub fn to_url(&self) -> Option<String> {
        let ip = self.preferred_ip()?;
        let scheme = if self.tls { "https" } else { "http" };
        let host = match ip {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        let suffix = self.path.trim_end_matches('/');
        if suffix.is_empty() {
            Some(format!("{scheme}://{host}:{}", self.port))
        } else if suffix.starts_with('/') {
            Some(format!("{scheme}://{host}:{}{suffix}", self.port))
        } else {
            Some(format!("{scheme}://{host}:{}/{suffix}", self.port))
        }
    }
}

/// Selects the highest-priority endpoint from discovered `_ai-gateway._tcp.local.` services.
///
/// Services advertising `continuations-grpc` in TXT `protocols` rank ahead of other services,
/// Flare endpoints rank ahead of generic gateways, and IPv4 addresses rank ahead of IPv6.
pub fn select_discovered_endpoint(candidates: &[DiscoveredService]) -> Option<String> {
    let mut ranked: Vec<(&DiscoveredService, IpAddr)> = candidates
        .iter()
        .filter_map(|svc| svc.preferred_ip().map(|ip| (svc, ip)))
        .collect();
    ranked.sort_by(|(a, ip_a), (b, ip_b)| {
        b.supports_continuations_grpc()
            .cmp(&a.supports_continuations_grpc())
            .then_with(|| (b.product == "flare").cmp(&(a.product == "flare")))
            .then_with(|| ip_b.is_ipv4().cmp(&ip_a.is_ipv4()))
            .then_with(|| a.fullname.cmp(&b.fullname))
            .then_with(|| a.port.cmp(&b.port))
    });
    ranked.into_iter().find_map(|(svc, _)| svc.to_url())
}

/// Normalizes a server base URL by stripping trailing slashes and defaulting to `http://`.
pub fn normalize_base_url(raw: &str) -> Result<String, ClientError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(ClientError::InvalidUrl {
            url: raw.to_owned(),
            message: "URL is empty".into(),
        });
    }
    let with_scheme = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let _: tonic::transport::Uri = with_scheme
        .parse()
        .map_err(|err| ClientError::InvalidUrl {
            url: raw.to_owned(),
            message: format!("{err}"),
        })?;
    Ok(with_scheme)
}

/// Discovered Flare server endpoint enriched with live `GetCapabilities` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredServer {
    pub name: String,
    pub url: String,
    pub model_id: String,
    pub server_id: String,
    pub product: String,
    pub supports_continuations_grpc: bool,
    pub supports_vision: bool,
    pub strict_tools_active: bool,
    pub max_model_len: u64,
    pub is_local: bool,
    pub reachable: bool,
}

/// Outcome of resolving which discovered Flare server to connect to at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartupServerSelection {
    /// Unambiguous selection (matched saved `(server, model)` or only one reachable server).
    Selected(DiscoveredServer),
    /// Multiple reachable Flare servers found and the saved `(server, model)` did not match any.
    Multiple(Vec<DiscoveredServer>),
    /// No reachable Flare servers found on localhost or mDNS.
    NoneFound,
}

/// Selects a startup server from `servers` using the user's saved `(server, model)` preference.
///
/// When both a saved server (`last_url` or `last_name`) and `last_model` are present, any
/// reachable discovered server matching that server and loaded model is automatically selected.
/// Otherwise a single reachable server auto-selects, while multiple candidates return
/// [`StartupServerSelection::Multiple`] for interactive selection.
pub fn select_startup_server(
    servers: &[DiscoveredServer],
    last_url: Option<&str>,
    last_name: Option<&str>,
    last_model: Option<&str>,
) -> StartupServerSelection {
    let reachable: Vec<DiscoveredServer> =
        servers.iter().filter(|s| s.reachable).cloned().collect();
    let pool = if reachable.is_empty() {
        servers.to_vec()
    } else {
        reachable
    };
    if pool.is_empty() {
        return StartupServerSelection::NoneFound;
    }

    let want_model = last_model.map(str::trim).filter(|s| !s.is_empty());
    let want_url = last_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/'));
    let want_name = last_name.map(str::trim).filter(|s| !s.is_empty());

    if let Some(model) = want_model
        && (want_url.is_some() || want_name.is_some())
        && let Some(matched) = pool.iter().find(|srv| {
            srv.model_id == model
                && (want_url.is_some_and(|u| srv.url.trim_end_matches('/') == u)
                    || want_name.is_some_and(|n| srv.name.eq_ignore_ascii_case(n)))
        })
    {
        return StartupServerSelection::Selected(matched.clone());
    }

    if pool.len() == 1 {
        return StartupServerSelection::Selected(pool.into_iter().next().unwrap());
    }

    StartupServerSelection::Multiple(pool)
}

fn local_hostname_label() -> Option<String> {
    #[cfg(target_os = "linux")]
    let raw = std::fs::read_to_string("/proc/sys/kernel/hostname").ok()?;
    #[cfg(not(target_os = "linux"))]
    let raw = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let short = trimmed.split('.').next().unwrap_or(trimmed).trim();
    (!short.is_empty()).then(|| short.to_ascii_lowercase())
}

fn deduplicate_local_and_mdns(
    mut servers: Vec<DiscoveredServer>,
    local_host: Option<&str>,
) -> Vec<DiscoveredServer> {
    if let Some(local_idx) = servers
        .iter()
        .position(|s| s.is_local && s.url == DEFAULT_LOOPBACK_URL)
    {
        let local_model = servers[local_idx].model_id.clone();
        let host_prefix = local_host.map(|h| format!("{h}:8000"));
        let dup_mdns_idx = servers.iter().enumerate().find_map(|(idx, s)| {
            if idx == local_idx || s.is_local {
                return None;
            }
            let same_model = !local_model.is_empty() && s.model_id == local_model;
            let same_host_port = host_prefix
                .as_deref()
                .is_some_and(|p| s.name.to_ascii_lowercase().starts_with(p));
            (same_model && same_host_port).then_some(idx)
        });
        if let Some(mdns_idx) = dup_mdns_idx {
            // Keep the mDNS advertisement (friendly host name + LAN URL) and mark it local so
            // the same `flare run --host 0.0.0.0` process never appears twice.
            servers[mdns_idx].is_local = true;
            servers.remove(local_idx);
        }
    }

    servers.sort_by(|a, b| {
        b.supports_continuations_grpc
            .cmp(&a.supports_continuations_grpc)
            .then_with(|| b.reachable.cmp(&a.reachable))
            .then_with(|| (b.product == "flare").cmp(&(a.product == "flare")))
            .then_with(|| b.is_local.cmp(&a.is_local))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.url.cmp(&b.url))
    });
    servers
}

async fn probe_server_capabilities(
    mut candidate: DiscoveredServer,
    api_key: Option<String>,
) -> DiscoveredServer {
    let probe_url = candidate.url.clone();
    let res = tokio::time::timeout(CAPABILITY_PROBE_TIMEOUT, async move {
        let client = FlareClient::connect(probe_url, api_key).await?;
        client.get_capabilities().await
    })
    .await;
    if let Ok(Ok(caps)) = res {
        candidate.reachable = true;
        candidate.supports_continuations_grpc = true;
        candidate.model_id = caps.model_id;
        candidate.supports_vision = caps.supports_vision;
        candidate.strict_tools_active = caps.strict_tools && caps.speculative_grammar_delivery;
        candidate.max_model_len = u64::from(caps.max_model_len);
    }
    candidate
}

/// Discovers all reachable Flare servers on the local network (`_ai-gateway._tcp.local.` mDNS)
/// and on `http://127.0.0.1:8000`, probing `GetCapabilities` concurrently for each endpoint.
pub async fn discover_servers(
    api_key: Option<&str>,
    mdns_timeout: Duration,
) -> Vec<DiscoveredServer> {
    let mdns_task = tokio::task::spawn_blocking(move || {
        browse_all_mdns_gateways(mdns_timeout).unwrap_or_default()
    });
    let local_task = tokio::task::spawn_blocking(|| {
        probe_health_sync(DEFAULT_LOOPBACK_URL, LOCAL_PROBE_TIMEOUT).is_ok()
    });

    let (mdns_res, local_res) = tokio::join!(mdns_task, local_task);
    let mdns_services = mdns_res.unwrap_or_default();
    let local_alive = local_res.unwrap_or(false);

    let mut raw_candidates: Vec<DiscoveredServer> = Vec::new();
    let mut seen_urls = std::collections::HashSet::new();

    for svc in mdns_services {
        let Some(url) = svc.to_url() else {
            continue;
        };
        if !seen_urls.insert(url.clone()) {
            continue;
        }
        raw_candidates.push(DiscoveredServer {
            name: svc.instance_name(),
            url,
            model_id: String::new(),
            server_id: svc.server_id.clone(),
            product: svc.product.clone(),
            supports_continuations_grpc: svc.supports_continuations_grpc(),
            supports_vision: false,
            strict_tools_active: false,
            max_model_len: 0,
            is_local: false,
            reachable: false,
        });
    }

    if local_alive && seen_urls.insert(DEFAULT_LOOPBACK_URL.to_owned()) {
        raw_candidates.push(DiscoveredServer {
            name: "localhost:8000".into(),
            url: DEFAULT_LOOPBACK_URL.to_owned(),
            model_id: String::new(),
            server_id: String::new(),
            product: "flare".into(),
            supports_continuations_grpc: true,
            supports_vision: false,
            strict_tools_active: false,
            max_model_len: 0,
            is_local: true,
            reachable: false,
        });
    }

    let key = api_key.map(str::to_owned);
    let mut handles = Vec::with_capacity(raw_candidates.len());
    for cand in raw_candidates {
        let k = key.clone();
        handles.push(tokio::spawn(async move {
            probe_server_capabilities(cand, k).await
        }));
    }
    let mut probed = Vec::with_capacity(handles.len());
    for handle in handles {
        if let Ok(srv) = handle.await {
            probed.push(srv);
        }
    }

    let host = local_hostname_label();
    deduplicate_local_and_mdns(probed, host.as_deref())
}

/// Resolves the target Flare server URL.
///
/// When `explicit_url` is provided, it is normalized and returned directly. Otherwise this probes
/// `http://127.0.0.1:8000/health` with a 300 ms timeout before browsing `_ai-gateway._tcp.local.`
/// via mDNS.
pub fn discover_server(explicit_url: Option<&str>) -> Result<String, ClientError> {
    if let Some(url) = explicit_url.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_base_url(url);
    }
    if probe_health_sync(DEFAULT_LOOPBACK_URL, LOCAL_PROBE_TIMEOUT).is_ok() {
        return Ok(DEFAULT_LOOPBACK_URL.to_owned());
    }
    let discovered = browse_mdns_gateways(MDNS_BROWSE_TIMEOUT)?;
    if let Some(url) = select_discovered_endpoint(&discovered) {
        return Ok(url);
    }
    Err(ClientError::Discovery(format!(
        "{DEFAULT_LOOPBACK_URL}/health was unreachable and no {AI_GATEWAY_SERVICE_TYPE} services were found; pass --url <URL>"
    )))
}

/// Constructs a `ureq::Agent` with `ring` installed as the process default `rustls`
/// `CryptoProvider`, sharing `flare`'s TLS stack without pulling in `aws-lc-sys`.
pub(crate) fn build_http_agent(timeout: Duration) -> ureq::Agent {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into()
}

fn probe_health_sync(base_url: &str, timeout: Duration) -> Result<HealthStatus, ClientError> {
    let agent = build_http_agent(timeout);
    let url = format!("{base_url}/health");
    let mut response = agent.get(&url).call().map_err(|err| ClientError::Http {
        url: url.clone(),
        message: err.to_string(),
    })?;
    let status = response.status().as_u16();
    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|err| ClientError::Http {
            url: url.clone(),
            message: err.to_string(),
        })?;
    if !(200..300).contains(&status) {
        return Err(ClientError::HttpStatus {
            url,
            status,
            detail: extract_error_detail(&body),
        });
    }
    serde_json::from_str::<HealthStatus>(&body).map_err(|err| ClientError::Decode {
        url,
        message: err.to_string(),
    })
}

fn browse_mdns_gateways(timeout: Duration) -> Result<Vec<DiscoveredService>, ClientError> {
    browse_mdns_gateways_inner(timeout, true)
}

fn browse_all_mdns_gateways(timeout: Duration) -> Result<Vec<DiscoveredService>, ClientError> {
    browse_mdns_gateways_inner(timeout, false)
}

fn browse_mdns_gateways_inner(
    timeout: Duration,
    stop_on_first_preferred: bool,
) -> Result<Vec<DiscoveredService>, ClientError> {
    let daemon = ServiceDaemon::new().map_err(|err| ClientError::Discovery(err.to_string()))?;
    let receiver = daemon
        .browse(AI_GATEWAY_SERVICE_TYPE)
        .map_err(|err| ClientError::Discovery(err.to_string()))?;
    let deadline = Instant::now() + timeout;
    let mut services: Vec<DiscoveredService> = Vec::new();
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        match receiver.recv_timeout(remaining) {
            Ok(ServiceEvent::ServiceResolved(info)) => {
                let svc = DiscoveredService::from_resolved(&info);
                let found_preferred = svc.supports_continuations_grpc()
                    && svc.preferred_ip().is_some_and(|ip| ip.is_ipv4());
                services.retain(|existing| existing.fullname != svc.fullname);
                services.push(svc);
                if stop_on_first_preferred && found_preferred {
                    break;
                }
            }
            Ok(ServiceEvent::ServiceRemoved(_, fullname)) => {
                services.retain(|existing| existing.fullname != fullname);
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    let _ = daemon.stop_browse(AI_GATEWAY_SERVICE_TYPE);
    if let Ok(reply) = daemon.shutdown() {
        let _ = reply.recv_timeout(MDNS_TEARDOWN_TIMEOUT);
    }
    Ok(services)
}

fn extract_error_detail(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| body.trim().to_owned())
}

/// Combined HTTP/2 gRPC and HTTP/1.1 client targeting one Flare server instance.
#[derive(Clone, Debug)]
pub struct FlareClient {
    base_url: String,
    api_key: Option<String>,
    grpc: ContinuationServiceClient<Channel>,
}

impl FlareClient {
    /// Connects a gRPC HTTP/2 channel to `base_url` and stores optional bearer credentials.
    pub async fn connect(base_url: String, api_key: Option<String>) -> Result<Self, ClientError> {
        let base_url = normalize_base_url(&base_url)?;
        let endpoint = Endpoint::from_shared(base_url.clone())?
            .connect_timeout(Duration::from_secs(10))
            .http2_keep_alive_interval(Duration::from_secs(30));
        let channel = endpoint.connect().await?;
        Ok(Self::from_channel(base_url, channel, api_key))
    }

    /// Constructs a client from a pre-established Tonic [`Channel`].
    pub fn from_channel(base_url: String, channel: Channel, api_key: Option<String>) -> Self {
        let base_url = base_url.trim_end_matches('/').to_owned();
        let grpc = ContinuationServiceClient::new(channel)
            .max_decoding_message_size(32 * 1024 * 1024)
            .max_encoding_message_size(32 * 1024 * 1024);
        Self {
            base_url,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            grpc,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    fn auth_request<T>(&self, payload: T) -> Result<tonic::Request<T>, ClientError> {
        let mut request = tonic::Request::new(payload);
        if let Some(key) = &self.api_key {
            let value = MetadataValue::try_from(format!("Bearer {key}")).map_err(|err| {
                ClientError::InvalidUrl {
                    url: self.base_url.clone(),
                    message: format!("invalid API key metadata header: {err}"),
                }
            })?;
            request.metadata_mut().insert("authorization", value);
        }
        Ok(request)
    }

    /// Calls `ContinuationService/GetCapabilities`.
    pub async fn get_capabilities(&self) -> Result<CapabilitiesResponse, ClientError> {
        let mut client = self.grpc.clone();
        let req = self.auth_request(GetCapabilitiesRequest {})?;
        Ok(client.get_capabilities(req).await?.into_inner())
    }

    /// Calls `ContinuationService/CreateContinuation`.
    pub async fn create_continuation(
        &self,
        request: CreateContinuationRequest,
    ) -> Result<ContinuationInfo, ClientError> {
        let mut client = self.grpc.clone();
        let req = self.auth_request(request)?;
        Ok(client.create_continuation(req).await?.into_inner())
    }

    /// Calls `ContinuationService/GetContinuation`.
    pub async fn get_continuation(
        &self,
        continuation_id: String,
    ) -> Result<ContinuationInfo, ClientError> {
        let mut client = self.grpc.clone();
        let req = self.auth_request(GetContinuationRequest { continuation_id })?;
        Ok(client.get_continuation(req).await?.into_inner())
    }

    /// Calls `ContinuationService/DeleteContinuation`.
    pub async fn delete_continuation(
        &self,
        continuation_id: String,
    ) -> Result<DeleteContinuationResponse, ClientError> {
        let mut client = self.grpc.clone();
        let req = self.auth_request(DeleteContinuationRequest { continuation_id })?;
        Ok(client.delete_continuation(req).await?.into_inner())
    }

    /// Calls client-streaming `ContinuationService/Append`.
    pub async fn append<S>(&self, stream: S) -> Result<AppendResponse, ClientError>
    where
        S: Stream<Item = AppendRequest> + Send + 'static,
    {
        let mut client = self.grpc.clone();
        let req = self.auth_request(stream)?;
        Ok(client.append(req).await?.into_inner())
    }

    /// Opens a bidirectional `ContinuationService/Session` stream.
    pub async fn session<S>(
        &self,
        stream: S,
    ) -> Result<tonic::Streaming<SessionServerEvent>, ClientError>
    where
        S: Stream<Item = SessionClientEvent> + Send + 'static,
    {
        let mut client = self.grpc.clone();
        let req = self.auth_request(stream)?;
        Ok(client.session(req).await?.into_inner())
    }

    /// Calls `GET /health`.
    pub async fn health(&self) -> Result<HealthStatus, ClientError> {
        let base_url = self.base_url.clone();
        tokio::task::spawn_blocking(move || probe_health_sync(&base_url, DEFAULT_HTTP_TIMEOUT))
            .await
            .map_err(|err| ClientError::Http {
                url: format!("{}/health", self.base_url),
                message: err.to_string(),
            })?
    }

    /// Calls `GET /v1/models` and returns advertised model IDs.
    pub async fn models(&self) -> Result<Vec<String>, ClientError> {
        let url = format!("{}/v1/models", self.base_url);
        let api_key = self.api_key.clone();
        let body = self
            .http_get_json_string(url.clone(), api_key, DEFAULT_HTTP_TIMEOUT)
            .await?;
        let parsed: Value = serde_json::from_str(&body).map_err(|err| ClientError::Decode {
            url,
            message: err.to_string(),
        })?;
        let ids = parsed
            .get("data")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.get("id").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        Ok(ids)
    }

    /// Calls `GET /metrics?format=json` and parses the JSON telemetry snapshot.
    pub async fn metrics(&self) -> Result<MetricsSnapshot, ClientError> {
        let url = format!("{}/metrics?format=json", self.base_url);
        let api_key = self.api_key.clone();
        let body = self
            .http_get_json_string(url.clone(), api_key, Duration::from_secs(5))
            .await?;
        serde_json::from_str::<MetricsSnapshot>(&body).map_err(|err| ClientError::Decode {
            url,
            message: err.to_string(),
        })
    }

    /// Calls `POST /v1/sleep`.
    pub async fn sleep(&self, level: Option<u8>) -> Result<Value, ClientError> {
        let url = format!("{}/v1/sleep", self.base_url);
        let payload = match level {
            Some(level) => json!({ "level": level }),
            None => json!({}),
        };
        self.http_post_json(url, payload, DEFAULT_HTTP_TIMEOUT).await
    }

    /// Calls `POST /v1/wake_up`.
    pub async fn wake_up(&self) -> Result<Value, ClientError> {
        let url = format!("{}/v1/wake_up", self.base_url);
        self.http_post_json(url, json!({}), WAKE_HTTP_TIMEOUT).await
    }

    /// Evaluates a single boolean (`noul`) decision question through `POST /v1/systemone` and
    /// returns the calibrated `true` probability in `[0.0, 1.0]`.
    pub async fn systemone_noul(
        &self,
        model: &str,
        state: Value,
        instructions: &str,
        false_criteria: &str,
        true_criteria: &str,
    ) -> Result<f64, ClientError> {
        let url = format!("{}/v1/systemone", self.base_url);
        let payload = json!({
            "model": model,
            "state": state,
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {
                        "false": false_criteria,
                        "true": true_criteria
                    }
                }
            }
        });
        let response = self
            .http_post_json(url.clone(), payload, DEFAULT_HTTP_TIMEOUT)
            .await?;
        let prob = response
            .get("answers")
            .and_then(|answers| answers.get("safe"))
            .and_then(|safe| safe.get("noul"))
            .and_then(Value::as_f64)
            .ok_or_else(|| ClientError::Decode {
                url: url.clone(),
                message: "missing numeric answers.safe.noul field".into(),
            })?;
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(ClientError::Decode {
                url,
                message: format!("answers.safe.noul out of range: {prob}"),
            });
        }
        Ok(prob)
    }

    async fn http_get_json_string(
        &self,
        url: String,
        api_key: Option<String>,
        timeout: Duration,
    ) -> Result<String, ClientError> {
        tokio::task::spawn_blocking(move || {
            let agent = build_http_agent(timeout);
            let mut request = agent.get(&url).header("Accept", "application/json");
            if let Some(key) = api_key {
                request = request.header("Authorization", &format!("Bearer {key}"));
            }
            let mut response = request.call().map_err(|err| ClientError::Http {
                url: url.clone(),
                message: err.to_string(),
            })?;
            let status = response.status().as_u16();
            let body = response
                .body_mut()
                .read_to_string()
                .map_err(|err| ClientError::Http {
                    url: url.clone(),
                    message: err.to_string(),
                })?;
            if !(200..300).contains(&status) {
                return Err(ClientError::HttpStatus {
                    url,
                    status,
                    detail: extract_error_detail(&body),
                });
            }
            Ok(body)
        })
        .await
        .map_err(|err| ClientError::Http {
            url: self.base_url.clone(),
            message: err.to_string(),
        })?
    }

    async fn http_post_json(
        &self,
        url: String,
        payload: Value,
        timeout: Duration,
    ) -> Result<Value, ClientError> {
        let api_key = self.api_key.clone();
        let bytes = serde_json::to_vec(&payload).map_err(|err| ClientError::Decode {
            url: url.clone(),
            message: err.to_string(),
        })?;
        tokio::task::spawn_blocking(move || {
            let agent = build_http_agent(timeout);
            let mut request = agent
                .post(&url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json");
            if let Some(key) = api_key {
                request = request.header("Authorization", &format!("Bearer {key}"));
            }
            let mut response = request.send(bytes).map_err(|err| ClientError::Http {
                url: url.clone(),
                message: err.to_string(),
            })?;
            let status = response.status().as_u16();
            let body = response
                .body_mut()
                .read_to_string()
                .map_err(|err| ClientError::Http {
                    url: url.clone(),
                    message: err.to_string(),
                })?;
            if !(200..300).contains(&status) {
                return Err(ClientError::HttpStatus {
                    url,
                    status,
                    detail: extract_error_detail(&body),
                });
            }
            serde_json::from_str::<Value>(&body).map_err(|err| ClientError::Decode {
                url,
                message: err.to_string(),
            })
        })
        .await
        .map_err(|err| ClientError::Http {
            url: self.base_url.clone(),
            message: err.to_string(),
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    #[test]
    fn discovered_endpoint_prefers_continuations_grpc_and_ipv4() {
        let generic_v4 = DiscoveredService {
            fullname: "a._ai-gateway._tcp.local.".into(),
            addresses: vec![IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))],
            port: 8000,
            protocols: vec!["chat-completions".into()],
            product: "flare".into(),
            server_id: String::new(),
            tls: false,
            path: "/".into(),
        };
        let grpc_v6 = DiscoveredService {
            fullname: "b._ai-gateway._tcp.local.".into(),
            addresses: vec![IpAddr::V6("fd00::20".parse::<Ipv6Addr>().unwrap())],
            port: 8001,
            protocols: vec!["chat-completions".into(), "continuations-grpc".into()],
            product: "flare".into(),
            server_id: String::new(),
            tls: false,
            path: "/".into(),
        };
        let grpc_dual = DiscoveredService {
            fullname: "c._ai-gateway._tcp.local.".into(),
            addresses: vec![
                IpAddr::V6("fd00::30".parse::<Ipv6Addr>().unwrap()),
                IpAddr::V4(Ipv4Addr::new(192, 168, 1, 30)),
            ],
            port: 8002,
            protocols: vec!["continuations-grpc".into()],
            product: "flare".into(),
            server_id: String::new(),
            tls: false,
            path: "/".into(),
        };

        assert_eq!(
            select_discovered_endpoint(&[generic_v4.clone(), grpc_v6.clone()]).as_deref(),
            Some("http://[fd00::20]:8001")
        );
        assert_eq!(
            select_discovered_endpoint(&[generic_v4, grpc_v6, grpc_dual]).as_deref(),
            Some("http://192.168.1.30:8002")
        );
    }

    #[test]
    fn startup_server_selection_honors_sticky_server_and_model_and_deduplicates_local() {
        let s1 = DiscoveredServer {
            name: "pulsar:8000".into(),
            url: "http://192.168.1.10:8000".into(),
            model_id: "deepseek-v4".into(),
            server_id: "aaa".into(),
            product: "flare".into(),
            supports_continuations_grpc: true,
            supports_vision: true,
            strict_tools_active: true,
            max_model_len: 1_048_576,
            is_local: false,
            reachable: true,
        };
        let s2 = DiscoveredServer {
            name: "orion:8000".into(),
            url: "http://192.168.1.20:8000".into(),
            model_id: "qwen-coder".into(),
            server_id: "bbb".into(),
            product: "flare".into(),
            supports_continuations_grpc: true,
            supports_vision: false,
            strict_tools_active: true,
            max_model_len: 262_144,
            is_local: false,
            reachable: true,
        };
        let local_dup = DiscoveredServer {
            name: "localhost:8000".into(),
            url: DEFAULT_LOOPBACK_URL.into(),
            model_id: "deepseek-v4".into(),
            server_id: String::new(),
            product: "flare".into(),
            supports_continuations_grpc: true,
            supports_vision: true,
            strict_tools_active: true,
            max_model_len: 1_048_576,
            is_local: true,
            reachable: true,
        };

        // Same-host mDNS advertisement merges with localhost:8000 when model matches.
        let deduped = deduplicate_local_and_mdns(
            vec![s1.clone(), s2.clone(), local_dup],
            Some("pulsar"),
        );
        assert_eq!(deduped.len(), 2);
        assert!(deduped.iter().any(|s| s.name == "pulsar:8000" && s.is_local));
        assert!(!deduped.iter().any(|s| s.name == "localhost:8000"));

        // Exact sticky `(server, model)` match auto-selects even when multiple servers exist.
        assert_eq!(
            select_startup_server(
                &deduped,
                Some("http://192.168.1.20:8000"),
                Some("orion:8000"),
                Some("qwen-coder"),
            ),
            StartupServerSelection::Selected(s2.clone())
        );

        // If the saved server now runs a DIFFERENT model, fall back to Multiple so user chooses.
        assert!(matches!(
            select_startup_server(
                &deduped,
                Some("http://192.168.1.20:8000"),
                Some("orion:8000"),
                Some("old-model"),
            ),
            StartupServerSelection::Multiple(list) if list.len() == 2
        ));

        // Single server auto-selects without prompting.
        assert_eq!(
            select_startup_server(std::slice::from_ref(&s2), None, None, None),
            StartupServerSelection::Selected(s2)
        );
        assert_eq!(
            select_startup_server(&[], None, None, None),
            StartupServerSelection::NoneFound
        );
    }

    #[test]
    fn explicit_url_normalization_adds_scheme_and_strips_trailing_slash() {
        assert_eq!(
            normalize_base_url("127.0.0.1:8000/").unwrap(),
            "http://127.0.0.1:8000"
        );
        assert_eq!(
            normalize_base_url("http://localhost:9000///").unwrap(),
            "http://localhost:9000"
        );
        assert!(normalize_base_url("   ").is_err());
    }

    #[tokio::test]
    async fn http_helpers_cover_health_models_sleep_wake_metrics_and_systemone() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_auth = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_auth_srv = seen_auth.clone();

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten().take(6) {
                let mut stream = stream;
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                for line in req.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("authorization")
                    {
                        seen_auth_srv.lock().unwrap().push(v.trim().to_owned());
                    }
                }
                let body = if first_line.starts_with("GET /health ") {
                    r#"{"status":"sleeping","level":1}"#
                } else if first_line.starts_with("GET /v1/models ") {
                    r#"{"object":"list","data":[{"id":"flare/coder"}]}"#
                } else if first_line.starts_with("POST /v1/sleep ") {
                    r#"{"is_sleeping":true,"level":1}"#
                } else if first_line.starts_with("POST /v1/wake_up ") {
                    r#"{"is_sleeping":false,"level":null}"#
                } else if first_line.starts_with("GET /metrics?format=json ") {
                    r#"{"prefill_tokens":50,"generated_tokens":20,"accepted_drafts":10,"draft_rounds":5,"request_kv_pages":1,"reserved_kv_pages":1,"cached_pages":2,"total_pages":10,"page_tokens":64,"reused_tokens":40,"host_disk_records":2,"sleep":{"is_sleeping":false,"level":null}}"#
                } else if first_line.starts_with("POST /v1/systemone ") {
                    r#"{"model":"flare/coder","answers":{"safe":{"type":"noul","noul":0.91}}}"#
                } else {
                    r#"{}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect_lazy();
        let client = FlareClient::from_channel(
            format!("http://{addr}"),
            channel,
            Some("my-secret".into()),
        );

        let health = client.health().await.unwrap();
        assert!(health.is_sleeping());
        assert_eq!(health.level, Some(1));

        let models = client.models().await.unwrap();
        assert_eq!(models, vec!["flare/coder".to_owned()]);

        let sleep = client.sleep(Some(1)).await.unwrap();
        assert_eq!(sleep["is_sleeping"], true);

        let wake = client.wake_up().await.unwrap();
        assert_eq!(wake["is_sleeping"], false);

        let metrics = client.metrics().await.unwrap();
        assert_eq!(metrics.page_tokens, 64);
        assert_eq!(metrics.host_disk_records, 2);

        let prob = client
            .systemone_noul("flare/coder", json!({"cmd": "ls"}), "safe?", "no", "yes")
            .await
            .unwrap();
        assert!((prob - 0.91).abs() < 1e-9);

        let auths = seen_auth.lock().unwrap();
        assert!(auths.iter().all(|h| h == "Bearer my-secret"));
        assert!(auths.len() >= 5);
    }
}
