/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The I/O thread: connect, check Hello, open the session, and run the engine
//! until the session ends; then drain and reconnect.

use crate::shared::region::{ARENA_FILE, STAGING_FILE};
use rustls::pki_types::ServerName;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio_rustls::TlsConnector;

use hyper_util::rt::TokioIo;
use tokio::sync::{Notify, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Channel, Endpoint, Uri};
use tower::service_fn;

use crate::{CLOSE_TIMEOUT, Error, Result};

use super::{
    client::PoolAddress,
    engine::{Ended, Engine, PROTOCOL},
    net::{self, Dial},
    shared::PoolStatus,
    shm::{Attachment, Regions},
    startup::{Approve, PlannedRegion, RegisteredRegion, Startup},
    wire::{self, client_message::M as Out, server_message::M as In},
};

pub(crate) struct Link {
    pub address: PoolAddress,
    pub ca: Option<std::path::PathBuf>,
    /// Where the trusted certificates come from when there is no CA file.
    pub roots: net::Roots,
    pub wake: Arc<Notify>,
    pub stop: Arc<AtomicBool>,
    /// The registration window `PoolClient::start` waits on.
    pub startup: Arc<Startup>,
    /// The startup approval of the registration plan, if any.
    pub approve: Option<Approve>,
}

pub(crate) const HELLO_TIMEOUT: Duration = Duration::from_secs(3);
pub(crate) const OPEN_TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) const FIRST_BACKOFF: Duration = Duration::from_millis(100);
/// Reconnect promptly so a restarted manager can release the previous run's region hold.
pub(crate) const MAX_BACKOFF: Duration = Duration::from_secs(1);
pub(crate) const BUSY_TICK: Duration = Duration::from_micros(200);
pub(crate) const IDLE_TICK: Duration = Duration::from_millis(20);
const OUTBOUND: usize = 4096;
const GOODBYE_WAIT: Duration = Duration::from_millis(500);

pub(crate) fn checked_limits(stated: Option<wire::Limits>) -> wire::Limits {
    stated.expect("Hello limits were validated")
}

/// Check the manager's protocol and network encryption mode. Unix sockets use
/// filesystem permissions for trust, so they pass no network encryption mode.
pub(crate) fn check_hello(
    reply: &wire::HelloReply,
    connected_with: Option<wire::Encryption>,
) -> std::result::Result<(), String> {
    if reply.status == wire::HelloStatus::VersionMismatch as i32 || reply.protocol != PROTOCOL {
        return Err(format!(
            "the pool manager speaks protocol {}, this client speaks {PROTOCOL}; use matching manager and instance versions",
            reply.protocol
        ));
    }
    if reply.status != wire::HelloStatus::HelloOk as i32 {
        return Err("the pool manager refused Hello; check the manager's configuration".into());
    }
    if !matches!(
        wire::Encryption::try_from(reply.encryption),
        Ok(wire::Encryption::Plaintext | wire::Encryption::Tls)
    ) || connected_with.is_some_and(|mode| reply.encryption != mode as i32)
    {
        return Err(format!(
            "the pool manager declares {:?} but this client connected with {connected_with:?}; use the matching pool address encryption mode",
            wire::Encryption::try_from(reply.encryption)
        ));
    }
    if reply.pool_name.is_empty()
        || reply.pool_name.len() > 255
        || reply.pool_name.chars().any(char::is_control)
    {
        return Err("the manager returned an invalid pool name".into());
    }
    super::limits::validate(reply.limits)?;
    Ok(())
}

/// What ended an attempt to reach the manager.
pub(crate) enum Attempt {
    /// Try again after a backoff.
    Retry(String),
    /// The pool is off for this process.
    Disabled(String),
    /// The session ended after it was open.
    Ended,
}

pub(crate) fn run(mut engine: Engine, link: Link) -> Result<()> {
    let _startup = super::startup::StartupGuard(link.startup.clone());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::caused_by("cannot start the pool runtime", e))?;
    runtime.block_on(serve(&mut engine, &link))
}

async fn serve(engine: &mut Engine, link: &Link) -> Result<()> {
    let mut backoff = FIRST_BACKOFF;
    let mut warned = false;
    loop {
        if link.stop.load(Ordering::SeqCst) {
            break;
        }
        let started = Instant::now();
        match attempt(engine, link).await {
            Attempt::Disabled(reason) => {
                // After startup, changed regions disable the pool until restart.
                if link.startup.is_open() {
                    eprintln!("warning: {reason}");
                }
                link.startup.fail(reason.clone());
                engine.shared.set_status(PoolStatus::Disabled(reason));
                engine.shared.fail_lookups();
                engine.close_ranks();
                idle_until_stop(engine, link).await;
                break;
            }
            Attempt::Retry(why) => {
                link.startup.retry(why.clone());
                if link.startup.is_open() && !warned {
                    warned = true;
                    eprintln!(
                        "warning: the pool manager is not reachable ({why}); using local tiers while retrying the existing attachment"
                    );
                }
            }
            Attempt::Ended => {
                warned = false;
                if started.elapsed() > MAX_BACKOFF {
                    backoff = FIRST_BACKOFF;
                }
            }
        }
        if link.stop.load(Ordering::SeqCst) {
            break;
        }
        // The lost session's copies drain before anything is released.
        if !drain(engine, link, Some(backoff)).await {
            break;
        }
        if engine.quarantined() {
            idle_until_stop(engine, link).await;
            break;
        }
        backoff = (backoff * 2).min(MAX_BACKOFF);
    }
    shutdown(engine, link).await
}

/// Keep serving commands and ticking until `wait` passes (or forever when
/// `None`) and the engine is quiet. `false` when stop was requested.
async fn drain(engine: &mut Engine, link: &Link, wait: Option<Duration>) -> bool {
    let until = wait.map(|w| Instant::now() + w);
    loop {
        let now = Instant::now();
        for command in engine.shared.take_commands() {
            engine.command(now, command);
        }
        engine.tick(now);
        if link.stop.load(Ordering::SeqCst) {
            return false;
        }
        if engine.quarantined() {
            return true;
        }
        if engine.quiet() && until.is_none_or(|u| now >= u) {
            return true;
        }
        let tick = if engine.busy() { BUSY_TICK } else { IDLE_TICK };
        let _ = tokio::time::timeout(tick, link.wake.notified()).await;
    }
}

async fn idle_until_stop(engine: &mut Engine, link: &Link) {
    while !link.stop.load(Ordering::SeqCst) {
        let now = Instant::now();
        for command in engine.shared.take_commands() {
            engine.command(now, command);
        }
        engine.tick(now);
        let _ = tokio::time::timeout(IDLE_TICK, link.wake.notified()).await;
    }
}

/// Close: stop submitting, drain, release, and say Goodbye if a session is open.
async fn shutdown(engine: &mut Engine, link: &Link) -> Result<()> {
    let _ = link;
    let started = Instant::now();
    engine.begin_close(Instant::now());
    while !engine.quiet() && started.elapsed() < CLOSE_TIMEOUT && !engine.quarantined() {
        engine.tick(Instant::now());
        tokio::time::sleep(BUSY_TICK).await;
    }
    if engine.quiet() && !engine.quarantined() {
        Ok(())
    } else {
        engine.quarantine();
        Err(Error::new(
            "the pool could not drain its transfers at close",
        ))
    }
}

/// Why the manager could not be reached.
pub(crate) enum Unreachable {
    /// Possibly for now.
    Retry(String),
    /// For as long as this process runs: its certificate cannot be verified.
    Untrusted(String),
}

impl From<String> for Unreachable {
    fn from(why: String) -> Self {
        Unreachable::Retry(why)
    }
}

/// The failure of a TLS handshake in a connection error's causes, if that is what failed.
fn tls_failure(error: &(dyn std::error::Error + 'static)) -> Option<String> {
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = cause {
        let found = current.downcast_ref::<rustls::Error>().or_else(|| {
            current
                .downcast_ref::<std::io::Error>()
                .and_then(|io| io.get_ref())
                .and_then(|inner| inner.downcast_ref::<rustls::Error>())
        });
        if let Some(found) = found {
            return Some(match found {
                rustls::Error::InvalidCertificate(why) => {
                    use rustls::CertificateError as Cert;
                    match why {
                        Cert::UnknownIssuer => {
                            "the manager's certificate was issued by a CA that is not trusted"
                                .to_string()
                        }
                        Cert::BadSignature => {
                            "the manager's certificate was not signed by a trusted CA".to_string()
                        }
                        Cert::Expired | Cert::ExpiredContext { .. } => {
                            "the manager's certificate has expired".to_string()
                        }
                        Cert::NotValidYet | Cert::NotValidYetContext { .. } => {
                            "the manager's certificate is not valid yet".to_string()
                        }
                        Cert::NotValidForName | Cert::NotValidForNameContext { .. } => {
                            "the manager's certificate is not valid for the name it was reached by"
                                .to_string()
                        }
                        other => format!("the manager's certificate is not valid: {other:?}"),
                    }
                }
                other => format!("the TLS handshake failed: {other}"),
            });
        }
        cause = current.source();
    }
    None
}

fn retry_reason(error: &(dyn std::error::Error + 'static)) -> String {
    let mut reason = error.to_string();
    let mut cause = error.source();
    while let Some(error) = cause {
        reason.push_str(&format!(": {error}"));
        cause = error.source();
    }
    reason
}

pub(crate) async fn connect(
    link: &Link,
) -> std::result::Result<
    (
        Channel,
        wire::Encryption,
        Option<(TlsConnector, ServerName<'static>)>,
    ),
    Unreachable,
> {
    match &link.address {
        #[cfg(not(unix))]
        PoolAddress::Unix(_) => Err("Unix-socket pool addresses need a Unix host".to_string().into()),
        #[cfg(unix)]
        PoolAddress::Unix(path) => {
            let path = path.clone();
            let channel = Endpoint::try_from("http://selene.local")
                .map_err(|e| e.to_string())?
                .connect_timeout(Duration::from_secs(2))
                .connect_with_connector(service_fn(move |_: Uri| {
                    let path = path.clone();
                    async move {
                        Ok::<_, std::io::Error>(TokioIo::new(
                            tokio::net::UnixStream::connect(path).await?,
                        ))
                    }
                }))
                .await
                .map_err(|error| retry_reason(&error))?;
            Ok((channel, wire::Encryption::Plaintext, None))
        }
        PoolAddress::Tcp(address) | PoolAddress::TcpPlaintext(address) => {
            let tls = if matches!(link.address, PoolAddress::Tcp(_)) {
                let host = address
                    .rsplit_once(':')
                    .map_or(address.as_str(), |(h, _)| h);
                Some(
                    net::tls_trusting(
                        net::trusted(link.ca.as_deref(), &link.roots)
                            .map_err(|e| Unreachable::Untrusted(e.to_string()))?,
                        host,
                    )
                    .map_err(|e| Unreachable::Untrusted(e.to_string()))?,
                )
            } else {
                None
            };
            let endpoint = Endpoint::from_shared(format!("http://{address}"))
                .map_err(|e| e.to_string())?
                .connect_timeout(Duration::from_secs(2));
            let channel = match tls.clone() {
                Some((connector, name)) => {
                    let address = address.clone();
                    endpoint
                        .connect_with_connector(service_fn(move |_: Uri| {
                            let (address, connector, name) =
                                (address.clone(), connector.clone(), name.clone());
                            async move {
                                let stream = tokio::net::TcpStream::connect(address).await?;
                                stream.set_nodelay(true)?;
                                connector.connect(name, stream).await.map(TokioIo::new)
                            }
                        }))
                        .await
                }
                None => endpoint.tcp_nodelay(true).connect().await,
            }
            .map_err(|e| match tls_failure(&e) {
                Some(why) => Unreachable::Untrusted(why),
                None => Unreachable::Retry(retry_reason(&e)),
            })?;
            let encryption = if tls.is_some() {
                wire::Encryption::Tls
            } else {
                wire::Encryption::Plaintext
            };
            Ok((channel, encryption, tls))
        }
    }
}

/// Resolves once the owner asked to stop.
async fn stop_requested(link: &Link) {
    while !link.stop.load(Ordering::SeqCst) {
        let _ = tokio::time::timeout(Duration::from_millis(50), link.wake.notified()).await;
    }
}

/// An open session, ready to hand to the engine.
struct Established {
    hello: wire::HelloReply,
    opened: wire::SessionOpened,
    regions: Option<Arc<Regions>>,
    /// How this session opens data-channel transfers when it has no shared memory.
    dial: Option<Arc<dyn Dial>>,
    stream: tonic::Streaming<wire::ServerMessage>,
    tx: mpsc::Sender<wire::ClientMessage>,
}

async fn attempt(engine: &mut Engine, link: &Link) -> Attempt {
    engine.shared.set_status(PoolStatus::Connecting);
    // Stopping interrupts connecting; once a session is open the engine owns it.
    let established = tokio::select! {
        result = establish(engine, link) => result,
        _ = stop_requested(link) => return Attempt::Ended,
    };
    let Established {
        hello,
        opened,
        regions,
        dial,
        mut stream,
        tx,
    } = match established {
        Ok(established) => established,
        Err(attempt) => return attempt,
    };
    if let Some(dial) = dial {
        engine.set_dial(dial);
    }
    engine.session_opened(
        hello.manager_incarnation,
        &opened,
        checked_limits(hello.limits),
        regions,
    );
    link.startup.opened();
    run_session(engine, link, &mut stream, tx).await;
    Attempt::Ended
}

pub(crate) async fn reach(
    link: &Link,
    timeout: Duration,
) -> std::result::Result<
    (
        wire::pool_client::PoolClient<tonic::transport::Channel>,
        wire::HelloReply,
        Option<(TlsConnector, ServerName<'static>)>,
    ),
    Attempt,
> {
    let (channel, connected_with, tls) = connect(link).await.map_err(|error| match error {
        Unreachable::Retry(why) => Attempt::Retry(why),
        Unreachable::Untrusted(why) => Attempt::Disabled(format!("cannot verify the pool manager over TLS ({why}); trust its CA on this host or give --prefix-cache-pool-ca")),
    })?;
    let mut client = wire::pool_client::PoolClient::new(channel);
    let hello = match tokio::time::timeout(
        timeout,
        client.hello(wire::HelloRequest { protocol: PROTOCOL }),
    )
    .await
    {
        Ok(Ok(reply)) => reply.into_inner(),
        Ok(Err(status)) => return Err(Attempt::Retry(format!("Hello failed: {status}"))),
        Err(_) => return Err(Attempt::Retry("Hello timed out".into())),
    };
    check_hello(
        &hello,
        (!matches!(link.address, PoolAddress::Unix(_))).then_some(connected_with),
    )
    .map_err(Attempt::Disabled)?;
    Ok((client, hello, tls))
}

async fn establish(engine: &mut Engine, link: &Link) -> std::result::Result<Established, Attempt> {
    let hello_started = Instant::now();
    let (mut client, hello, tls) = reach(link, HELLO_TIMEOUT).await?;
    if !matches!(link.address, PoolAddress::Unix(_)) {
        engine.shared.set_lookup_rtt(hello_started.elapsed());
    }
    Arc::make_mut(&mut engine.st)
        .bind_pool(&hello.pool_name)
        .map_err(|error| Attempt::Disabled(error.to_string()))?;
    if let Some(ranks) = &mut engine.ranks {
        ranks.bind(engine.st.instance_id);
    }
    let (regions, dial) = match attach(engine, link, &hello, tls).await {
        Ok(memory) => memory,
        Err(attempt) => return Err(attempt),
    };
    let st = engine.st.clone();
    let (tx, rx) = mpsc::channel::<wire::ClientMessage>(OUTBOUND);
    let caps = engine.codec_caps();
    let open = wire::OpenSession {
        codec: (!caps.receive_profiles.is_empty()).then_some(caps),
        manager_incarnation: hello.manager_incarnation,
        instance_id: st.instance_id.to_vec(),
        scope: Some(super::codec::scope_to(&st.scope)),
        process_nonce: st.nonce.to_vec(),
        rank_secret: st.rank_secret.map(|s| s.to_vec()).unwrap_or_default(),
        export_slots: if regions.is_some() || dial.is_some() {
            st.export_slots
        } else {
            0
        },
        claim_slots: if regions.is_some() || dial.is_some() {
            st.claim_slots
        } else {
            0
        },
    };
    let _ = tx
        .send(wire::ClientMessage {
            header: None,
            m: Some(Out::Open(open)),
        })
        .await;
    let response =
        tokio::time::timeout(OPEN_TIMEOUT, client.session(ReceiverStream::new(rx))).await;
    let mut stream = match response {
        Ok(Ok(response)) => response.into_inner(),
        Ok(Err(status)) => return Err(Attempt::Retry(format!("session failed: {status}"))),
        Err(_) => return Err(Attempt::Retry("opening the session timed out".into())),
    };
    let opened = match tokio::time::timeout(OPEN_TIMEOUT, stream.message()).await {
        Ok(Ok(Some(wire::ServerMessage {
            m: Some(In::Opened(opened)),
            ..
        }))) => opened,
        Ok(Ok(_)) => {
            return Err(Attempt::Retry(
                "the manager did not open the session".into(),
            ));
        }
        Ok(Err(status)) => return Err(Attempt::Retry(format!("session failed: {status}"))),
        Err(_) => return Err(Attempt::Retry("opening the session timed out".into())),
    };
    match wire::OpenStatus::try_from(opened.status) {
        Ok(wire::OpenStatus::OpenOk) => {}
        Ok(wire::OpenStatus::InvalidScope) => {
            return Err(Attempt::Disabled(
                "the pool manager refused this instance's scope; check manager and instance versions and cache geometry".into(),
            ));
        }
        other => return Err(Attempt::Retry(format!("session not opened ({other:?})"))),
    }
    if opened.scope_id != st.scope_id {
        return Err(Attempt::Disabled(
            "the pool manager and this instance disagree on the scope id; use matching manager and instance versions"
                .into(),
        ));
    }
    Ok(Established {
        hello,
        opened,
        regions,
        dial,
        stream,
        tx,
    })
}

/// The data channel over TCP to the manager at `address`: staging made once for the
/// process, sharing the session's verified TLS configuration.
fn net_dial(
    engine: &mut Engine,
    tls: Option<(TlsConnector, ServerName<'static>)>,
    address: &str,
    limits: wire::Limits,
    rdma_offered: bool,
) -> Result<Arc<dyn Dial>> {
    let staging = engine.net_staging(&limits)?;
    Ok(dial(
        tls,
        address,
        staging,
        engine.net_events.clone(),
        engine.rdma_broken.clone(),
        rdma_offered,
    ))
}

pub(crate) fn dial(
    tls: Option<(TlsConnector, ServerName<'static>)>,
    address: &str,
    staging: Arc<net::Staging>,
    events: Arc<net::Events>,
    rdma_broken: Arc<std::sync::atomic::AtomicBool>,
    rdma_offered: bool,
) -> Arc<dyn Dial> {
    let host = address
        .rsplit_once(':')
        .map_or(address, |(host, _)| host)
        .trim_matches(['[', ']'])
        .to_string();
    Arc::new(net::Tcp {
        host,
        tls,
        staging,
        events,
        rdma_offered,
        rdma_broken,
    })
}

/// What this connection copies through: the manager's shared regions, this process's own
/// data-channel staging.
///
/// The first connect decides, and registers what it needs while registration is open. Every
/// later connect must find what the first attached to: the same shared files continue with the
/// existing registrations; different ones turn the pool off, since they cannot be registered now.
async fn attach(
    engine: &mut Engine,
    link: &Link,
    hello: &wire::HelloReply,
    tls: Option<(TlsConnector, ServerName<'static>)>,
) -> std::result::Result<(Option<Arc<Regions>>, Option<Arc<dyn Dial>>), Attempt> {
    let limits = checked_limits(hello.limits);
    let rdma_offered = hello
        .data_transports
        .contains(&(wire::DataTransport::Rdma as i32));
    let network = match &link.address {
        PoolAddress::Tcp(address) | PoolAddress::TcpPlaintext(address)
            if !hello.data_transports.is_empty() =>
        {
            Some(address)
        }
        _ => None,
    };
    let dial = |engine: &mut Engine, address: &String| match net_dial(
        engine,
        tls.clone(),
        address,
        limits.clone(),
        rdma_offered,
    ) {
        Ok(dial) => Some(dial),
        Err(error) => {
            eprintln!(
                "warning: cannot use the pool's data channel ({error}); restores and puts are off"
            );
            None
        }
    };
    match &engine.attachment {
        Some(Attachment::Shm { shared, regions }) => {
            let regions = regions.clone();
            match hello.shared_memory.as_ref() {
                Some(now) if now == shared => Ok((Some(regions), None)),
                other => Err(Attempt::Disabled(regions_changed(shared, other))),
            }
        }
        Some(Attachment::Net) => Ok((None, network.and_then(|address| dial(engine, address)))),
        None => {
            // The first connect: the only time anything is registered.
            if !link.startup.begin() {
                return Err(Attempt::Ended);
            }
            let net_shape = network.map(|_| engine.net_shape(&limits));
            let prepared = register_memory_blocking(
                hello.shared_memory.clone(),
                net_shape.filter(|_| hello.shared_memory.is_none()),
                engine.registrar(),
                engine.st.context,
                link.approve.clone(),
            )
            .await;
            let (regions, staging, registered) = match prepared {
                Ok(prepared) => prepared,
                Err(error) => {
                    engine.close_registration();
                    return Err(Attempt::Disabled(error.to_string()));
                }
            };
            engine.net = staging;
            engine.attachment = Some(match &regions {
                Some(regions) => Attachment::Shm {
                    shared: hello.shared_memory.clone().expect("mapped"),
                    regions: regions.clone(),
                },
                None => Attachment::Net,
            });
            let net = if engine.net.is_some() {
                network.and_then(|address| dial(engine, address))
            } else {
                None
            };
            engine.close_registration();
            link.startup.registered(registered);
            Ok((regions, net))
        }
    }
}

pub(crate) fn registered_region(
    name: &'static str,
    region: &super::shm::Region,
) -> RegisteredRegion {
    RegisteredRegion {
        name,
        address: region.base(),
        bytes: region.len(),
    }
}

/// Why the manager's shared files no longer are the ones this process registered.
pub(crate) fn regions_changed(
    registered: &wire::SharedMemory,
    now: Option<&wire::SharedMemory>,
) -> String {
    let what = match now {
        None => "no longer offers shared memory".to_string(),
        Some(now) if now.regions_generation != registered.regions_generation => format!(
            "recreated its shared memory (generation {:016x}, was {:016x})",
            now.regions_generation, registered.regions_generation
        ),
        Some(_) => "moved its shared memory".to_string(),
    };
    format!(
        "the pool manager {what}; this instance registered the old regions at startup and cannot register others, so it uses its local tiers only until it is restarted"
    )
}

pub(crate) async fn register_memory_blocking(
    shared: Option<wire::SharedMemory>,
    staging: Option<(u32, u64)>,
    registrar: Arc<dyn crate::HostRegistrar + Send + Sync>,
    context: usize,
    approve: Option<Approve>,
) -> Result<(
    Option<Arc<Regions>>,
    Option<Arc<net::Staging>>,
    Vec<RegisteredRegion>,
)> {
    tokio::task::spawn_blocking(move || {
        register_memory(
            shared.as_ref(),
            staging,
            registrar.as_ref(),
            context,
            approve.as_ref(),
        )
    })
    .await
    .unwrap_or_else(|error| Err(Error::caused_by("pool registration task failed", error)))
}

pub(crate) fn register_memory(
    shared: Option<&wire::SharedMemory>,
    staging: Option<(u32, u64)>,
    registrar: &dyn crate::HostRegistrar,
    context: usize,
    approve: Option<&super::startup::Approve>,
) -> Result<(
    Option<Arc<Regions>>,
    Option<Arc<net::Staging>>,
    Vec<RegisteredRegion>,
)> {
    let started = Instant::now();
    let mut plan = Vec::new();
    if let Some(shared) = shared {
        plan.extend([
            PlannedRegion {
                name: ARENA_FILE,
                bytes: shared.arena_bytes,
            },
            PlannedRegion {
                name: STAGING_FILE,
                bytes: shared.staging_bytes,
            },
        ]);
    }
    if let Some((slots, bytes)) = staging {
        plan.push(PlannedRegion {
            name: "data-staging",
            bytes: net::Staging::planned_bytes(slots, bytes),
        });
    }
    if let Some(approve) = approve
        && let Err(reason) = approve(&plan)
    {
        let sizes = plan
            .iter()
            .map(|r| format!("{} {} bytes", r.name, r.bytes))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(crate::Error::new(format!(
            "the pool's host memory ({sizes}) was not approved ({reason}); free host/device memory or reduce the manager's --memory and --staging sizes"
        )));
    }
    let regions = shared
        .map(|shared| {
            Regions::map(shared)
                .and_then(|mut regions| {
                    regions.arena.register(registrar, context)?;
                    regions.staging.register(registrar, context)?;
                    Ok(Arc::new(regions))
                })
                .map_err(|error| {
                    let reason = format!(
                        "cannot register the pool's shared memory ({error}); \
                         check shared-file access and GPU registration resources"
                    );
                    Error::caused_by(reason, error)
                })
        })
        .transpose()?;
    let staging = staging
        .map(|(slots, bytes)| {
            net::Staging::new(registrar, context, slots, bytes)
                .map_err(|error| {
                    let reason = format!(
                        "cannot register the pool's data staging ({error}); \
                         check GPU registration resources"
                    );
                    Error::caused_by(reason, error)
                })
                .map(Arc::new)
        })
        .transpose()?;
    if regions.is_none() && staging.is_none() {
        return Err(Error::new(
            "the pool manager offered no usable shared memory or data staging; check for a \
             different uid/gid from the manager or /dev/shm not shared between containers. \
             The manager and client may be in separate PID namespaces on a kernel without \
             SO_PEERPIDFD (before Linux 6.5); share a PID namespace or connect over TCP to \
             the manager's --listen address and check its data listener",
        ));
    }
    let mut registered = Vec::new();
    if let Some(regions) = &regions {
        registered.push(registered_region(ARENA_FILE, &regions.arena));
        registered.push(registered_region(STAGING_FILE, &regions.staging));
    }
    if let Some(staging) = &staging {
        registered.push(registered_region("data-staging", staging.region()));
    }
    let bytes: usize = registered.iter().map(|region| region.bytes).sum();
    eprintln!(
        "registered {:.1} GiB of pool memory in {:.1} s",
        bytes as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    Ok((regions, staging, registered))
}

async fn run_session(
    engine: &mut Engine,
    link: &Link,
    stream: &mut tonic::Streaming<wire::ServerMessage>,
    tx: mpsc::Sender<wire::ClientMessage>,
) {
    let mut closing = false;
    let mut close_started = None;
    let mut said_goodbye = false;
    let mut pending_out = std::collections::VecDeque::new();
    let mut stalled_since: Option<Instant> = None;
    let mut next_tick = tokio::time::Instant::now() + BUSY_TICK;
    loop {
        let now = Instant::now();
        pending_out.extend(engine.take_out());
        match drain_out(&mut pending_out, &tx) {
            DrainOut::Closed => break,
            DrainOut::Drained => stalled_since = None,
            DrainOut::Full => {
                let since = *stalled_since.get_or_insert(now);
                if now.duration_since(since) > CLOSE_TIMEOUT {
                    break;
                }
            }
        }
        if link.stop.load(Ordering::SeqCst) && !closing {
            closing = true;
            close_started = Some(now);
            engine.begin_close(now);
            continue;
        }
        if close_started.is_some_and(|started| now.duration_since(started) > CLOSE_TIMEOUT) {
            break;
        }
        if closing && engine.quiet() && pending_out.is_empty() {
            engine.goodbye();
            pending_out.extend(engine.take_out());
            let _ = drain_out(&mut pending_out, &tx);
            said_goodbye = true;
            break;
        }
        // Leave headroom in `tx` for control/fence traffic before pumping bulk resync chunks.
        let can_flow = pending_out.is_empty() && tx.capacity() > 64;
        if engine.pump_flow(now, can_flow) {
            tokio::task::yield_now().await;
            continue;
        }
        let tick = if engine.busy() { BUSY_TICK } else { IDLE_TICK };
        let capped = tokio::time::Instant::now() + tick;
        if next_tick > capped {
            next_tick = capped;
        }
        let need_permit = !pending_out.is_empty() || tx.capacity() <= 64;
        tokio::select! {
            message = stream.message() => match message {
                Ok(Some(message)) => {
                    if let Err(ended) = engine.handle(Instant::now(), message) {
                        match ended {
                            Ended::Closing(why) | Ended::Violation(why) => {
                                eprintln!("warning: pool session ended: {why}");
                            }
                        }
                        break;
                    }
                }
                Ok(None) | Err(_) => break,
            },
            permit = tx.reserve(), if need_permit => {
                let Ok(permit) = permit else {
                    break;
                };
                if let Some(msg) = pending_out.pop_front() {
                    permit.send(msg);
                    stalled_since = None;
                }
            }
            _ = link.wake.notified() => {
                let now = Instant::now();
                for command in engine.shared.take_commands() {
                    engine.command(now, command);
                }
            }
            _ = tokio::time::sleep_until(next_tick) => {
                engine.tick(Instant::now());
                let next = if engine.busy() { BUSY_TICK } else { IDLE_TICK };
                next_tick = tokio::time::Instant::now() + next;
            }
        }
    }
    // Return any unsent queued messages to the engine so `session_lost` can preserve
    // fence-class messages in `owed` for the next session.
    for msg in pending_out {
        if let Some(m) = msg.m {
            engine.emit(m);
        }
    }
    drop(tx);
    if said_goodbye {
        // Let the transport deliver Goodbye: the manager ends its side of the
        // stream when ours ends.
        let _ = tokio::time::timeout(GOODBYE_WAIT, async {
            while let Ok(Some(_)) = stream.message().await {}
        })
        .await;
    }
    engine.session_lost(Instant::now());
}

enum DrainOut {
    Drained,
    Full,
    Closed,
}

/// Send queued outbound frames without dropping the session on transient channel pressure.
fn drain_out(
    pending: &mut std::collections::VecDeque<wire::ClientMessage>,
    tx: &mpsc::Sender<wire::ClientMessage>,
) -> DrainOut {
    while let Some(message) = pending.pop_front() {
        match tx.try_send(message) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(message)) => {
                pending.push_front(message);
                return DrainOut::Full;
            }
            Err(mpsc::error::TrySendError::Closed(message)) => {
                pending.push_front(message);
                return DrainOut::Closed;
            }
        }
    }
    DrainOut::Drained
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_shared_memory_names_container_access_causes() {
        let reason = register_memory(None, None, &super::super::startup::ClosedRegistrar, 0, None)
            .err()
            .expect("no memory must fail startup")
            .to_string();
        assert!(reason.contains("different uid/gid"), "{reason}");
        assert!(reason.contains("/dev/shm not shared"), "{reason}");
        assert!(reason.contains("PID namespaces on a kernel without"), "{reason}");
        assert!(reason.contains("before Linux 6.5"), "{reason}");
        assert!(reason.contains("SO_PEERPIDFD"), "{reason}");
    }

    #[test]
    fn registration_failure_is_returned_instead_of_discarding_the_staging() {
        let reason = register_memory(
            None,
            Some((1, 4096)),
            &super::super::startup::ClosedRegistrar,
            0,
            None,
        )
        .err()
        .expect("registration failure must be returned")
        .to_string();
        assert!(
            reason.contains("cannot register the pool's data staging"),
            "{reason}"
        );
        assert!(reason.contains("registration is closed"), "{reason}");
    }

    fn reply(
        status: wire::HelloStatus,
        protocol: u32,
        encryption: wire::Encryption,
    ) -> wire::HelloReply {
        wire::HelloReply {
            pool_name: "test".into(),
            limits: Some(super::super::limits::wire_defaults()),
            status: status as i32,
            protocol,
            encryption: encryption as i32,
            ..Default::default()
        }
    }

    #[test]
    fn hello_requires_a_valid_pool_name() {
        let mut hello = reply(
            wire::HelloStatus::HelloOk,
            PROTOCOL,
            wire::Encryption::Plaintext,
        );
        for name in [String::new(), "x".repeat(256), "bad\nname".into()] {
            hello.pool_name = name;
            assert!(check_hello(&hello, Some(wire::Encryption::Plaintext)).is_err());
        }
    }

    #[test]
    fn a_version_mismatch_disables_the_pool_with_one_reason() {
        let mismatch = reply(
            wire::HelloStatus::VersionMismatch,
            1,
            wire::Encryption::Plaintext,
        );
        let reason = check_hello(&mismatch, Some(wire::Encryption::Plaintext)).unwrap_err();
        assert!(reason.contains("protocol 1") && reason.contains("matching"));
        let other = reply(wire::HelloStatus::HelloOk, 3, wire::Encryption::Plaintext);
        assert!(check_hello(&other, Some(wire::Encryption::Plaintext)).is_err());
    }

    #[test]
    fn a_client_with_a_ca_never_accepts_plaintext_and_the_reverse_is_refused_too() {
        let plain = reply(
            wire::HelloStatus::HelloOk,
            PROTOCOL,
            wire::Encryption::Plaintext,
        );
        assert!(check_hello(&plain, Some(wire::Encryption::Tls)).is_err());
        let tls = reply(wire::HelloStatus::HelloOk, PROTOCOL, wire::Encryption::Tls);
        assert!(check_hello(&tls, Some(wire::Encryption::Plaintext)).is_err());
        assert!(check_hello(&tls, Some(wire::Encryption::Tls)).is_ok());
        assert!(check_hello(&plain, Some(wire::Encryption::Plaintext)).is_ok());
    }

    #[test]
    fn unix_clients_accept_either_network_mode_but_reject_unknown_modes() {
        let mut hello = reply(wire::HelloStatus::HelloOk, PROTOCOL, wire::Encryption::Tls);
        assert!(check_hello(&hello, None).is_ok());
        hello.encryption = wire::Encryption::Plaintext as i32;
        assert!(check_hello(&hello, None).is_ok());
        for mode in [wire::Encryption::Unspecified as i32, 99] {
            hello.encryption = mode;
            assert!(check_hello(&hello, None).is_err());
        }
    }

    #[test]
    fn limits_must_be_stated_and_nonzero() {
        assert!(super::super::limits::validate(None).is_err());
        let mut limits = super::super::limits::wire_defaults();
        limits.max_candidates = 3;
        assert!(super::super::limits::validate(Some(limits)).is_ok());
        assert_eq!(checked_limits(Some(limits)).max_candidates, 3);
        limits.max_window_bytes = 0;
        assert!(super::super::limits::validate(Some(limits)).is_err());
    }
}
