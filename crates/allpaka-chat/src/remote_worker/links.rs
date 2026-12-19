//! A worker behind a firewall can make a single outbound connection instead.
//! The CLI pins the coordinator's temporary certificate to the invitation.
//! After the operator confirms the code in Studio we run HTTP/2 in the
//! opposite direction over that same TLS stream. Only local model inference
//! is available here. There is no file, command, workspace or Studio route.

use super::{discovery, App, Inventory, Probe, Report, Task, DIALOGUE, INFO, RESEARCH};
use crate::{
    provider,
    storage::hex_sha256,
    types::{Message, Mode},
    ApiResult,
};
use anyhow::{bail, Context, Result};
use axum::{
    body::{to_bytes, Body},
    extract::{DefaultBodyLimit, State},
    http::{Request, StatusCode},
    routing::post,
    Json, Router,
};
use hyper::client::conn::http2::{self, SendRequest};
use hyper_util::{
    rt::{TokioExecutor, TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    task::AbortHandle,
    time::timeout,
};
use tokio_rustls::{
    rustls::{
        pki_types::{PrivatePkcs8KeyDer, ServerName},
        ClientConfig, RootCertStore, ServerConfig,
    },
    TlsAcceptor, TlsConnector,
};

const NAME: &str = "coordinator.allpaka.invalid";
const SUFFIX: &str = ".joined.allpaka.invalid";
const WINDOW: Duration = Duration::from_secs(180);
const SETUP: Duration = Duration::from_secs(10);
const ACCEPT: &str = "/api/worker/accept";
const AGENTS: &str = "/api/worker/agents";
const BINDING: &[u8] = b"EXPORTER-Allpaka-Studio-pairing-v2";

mod client;
mod nearby;
pub(crate) use client::{client_action, client_status, notify_agents};
pub(crate) use nearby::find as invitations;

#[derive(Clone, Default)]
pub(crate) struct Connections(Arc<Mutex<Registry>>);

#[derive(Default)]
struct Registry {
    invitation: Option<AbortHandle>,
    links: BTreeMap<String, Link>,
    outgoing: Option<client::Outgoing>,
}

#[derive(Serialize, Deserialize)]
struct Hello {
    name: String,
    os: String,
    #[serde(default)]
    desktop: bool,
}

struct Link {
    hello: Hello,
    address: IpAddr,
    code: Option<String>,
    accepting: bool,
    sender: SendRequest<Body>,
    stop: AbortHandle,
}

impl Drop for Link {
    fn drop(&mut self) {
        self.stop.abort();
    }
}

impl Drop for Registry {
    fn drop(&mut self) {
        if let Some(listener) = self.invitation.take() {
            listener.abort();
        }
    }
}

pub(super) fn is_link(url: &reqwest::Url) -> bool {
    url.host_str().is_some_and(|host| host.ends_with(SUFFIX))
}

impl Connections {
    /// Reject stale or unconfirmed session routes before starting any peers.
    /// Persistent, authenticated workers have their own transport.
    pub(crate) fn check_member(&self, member: &crate::types::SwarmMember) -> Result<()> {
        let url = super::validate_url(&member.worker)?;
        if !is_link(&url) {
            return Ok(());
        }
        let registry = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let link = registry
            .links
            .get(&url.origin().ascii_serialization())
            .filter(|l| l.code.is_none() && !l.sender.is_closed() && !l.stop.is_finished())
            .with_context(|| {
                format!(
                    "{} офлайн. Пригласите компьютер в Координаторе.",
                    member.label
                )
            })?;
        if !member.worker_name.is_empty()
            && !link.hello.name.eq_ignore_ascii_case(&member.worker_name)
        {
            bail!("Имя подключённого компьютера изменилось. Выберите его в Координаторе.");
        }
        if member.provider != "local" {
            bail!("По приглашению доступна только локальная модель компьютера.");
        }
        Ok(())
    }

    pub(super) async fn request(
        &self,
        endpoint: &reqwest::Url,
        route: &str,
        body: Vec<u8>,
        seconds: u64,
    ) -> Result<Value> {
        let origin = endpoint.origin().ascii_serialization();
        let mut sender = {
            let registry = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let link = registry
                .links
                .get(&origin)
                .context("Соединение закрыто. Пригласите компьютер заново.")?;
            if link.code.is_some() {
                bail!("Сначала подтвердите код подключения");
            }
            link.sender.clone()
        };
        let request = Request::post(format!("{origin}{route}"))
            .header("content-type", "application/json")
            .body(Body::from(body))?;
        timeout(Duration::from_secs(seconds), async move {
            let response = sender.send_request(request).await?;
            let status = response.status();
            if !status.is_success() {
                bail!("Удалённый узел вернул HTTP {status}");
            }
            let bytes = to_bytes(Body::new(response.into_body()), 100_000).await?;
            Ok(serde_json::from_slice(&bytes)?)
        })
        .await
        .context("Узел не ответил вовремя")?
    }
}

pub(crate) async fn connections(State(app): State<App>) -> Json<Value> {
    let registry = app
        .ext
        .connections
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut connected = vec![];
    let mut pending = vec![];
    for (worker, link) in &registry.links {
        let mut data = json!({"name":link.hello.name,"os":link.hello.os,"address":link.address,
            "worker":worker,"joined":true,"desktop":link.hello.desktop});
        if let Some(code) = &link.code {
            data["code"] = json!(code);
            data["accepting"] = json!(link.accepting);
            pending.push(data);
        } else {
            connected.push(data);
        }
    }
    Json(json!({"workers":connected,"pending":pending,
        "inviting":registry.invitation.as_ref().is_some_and(|task| !task.is_finished())}))
}

#[derive(Deserialize)]
pub(crate) struct Decision {
    worker: String,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    disconnect: bool,
}

pub(crate) async fn decide(
    State(app): State<App>,
    Json(input): Json<Decision>,
) -> ApiResult<Value> {
    let mut registry = app
        .ext
        .connections
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if input.disconnect && input.worker.is_empty() {
        if let Some(task) = registry.invitation.take() {
            task.abort();
        }
        registry.links.retain(|_, link| link.code.is_none());
    } else if input.disconnect {
        registry.links.remove(&input.worker);
    } else {
        let link = registry
            .links
            .get_mut(&input.worker)
            .ok_or_else(|| crate::error(StatusCode::NOT_FOUND, "Компьютер отключился"))?;
        // Compare the one-time code without leaking how many bytes matched.
        let code_matches = match (&link.code, &input.code) {
            (Some(saved), Some(supplied)) => crate::ptc::constant_time_eq(saved, supplied),
            _ => false,
        };
        if !code_matches {
            return Err(crate::bad_request("Код подключения не совпадает"));
        }
        if link.hello.desktop {
            if !link.accepting {
                link.accepting = true;
                let weak = Arc::downgrade(&app.ext.connections.0);
                let mut sender = link.sender.clone();
                tokio::spawn(async move {
                    let accepted = timeout(WINDOW, async {
                        let request = Request::post(format!("{}{ACCEPT}", input.worker))
                            .body(Body::empty())?;
                        let response = sender.send_request(request).await?;
                        anyhow::Ok(response.status() == StatusCode::NO_CONTENT)
                    })
                    .await;
                    if let Some(state) = weak.upgrade() {
                        let mut registry = state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if matches!(accepted, Ok(Ok(true))) {
                            if let Some(link) = registry.links.get_mut(&input.worker) {
                                link.code = None;
                            }
                        } else {
                            registry.links.remove(&input.worker);
                        }
                    }
                });
            }
        } else {
            link.code = None;
        }
    }
    Ok(Json(json!({"ok":true})))
}

fn local_address() -> Result<Ipv4Addr> {
    let address = if let Ok(selected) = std::env::var("ALLPAKA_COORDINATOR_IP") {
        selected.parse::<Ipv4Addr>()?
    } else {
        let socket = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        socket.connect((Ipv4Addr::new(239, 255, 65, 71), 45871))?;
        match socket.local_addr()?.ip() {
            IpAddr::V4(ip) => ip,
            _ => bail!("IPv4 interface unavailable"),
        }
    };
    if !(address.is_private() || address.is_loopback()) {
        bail!("Укажите локальный IPv4-адрес в ALLPAKA_COORDINATOR_IP");
    }
    Ok(address)
}

pub(crate) async fn invite(State(app): State<App>) -> ApiResult<Value> {
    begin(&app.ext.connections)
        .await
        .map(Json)
        .map_err(|e| crate::error(StatusCode::BAD_REQUEST, format!("{e:#}")))
}

async fn begin(pool: &Connections) -> Result<Value> {
    let listener = TcpListener::bind((local_address()?, 0)).await?;
    let address = listener.local_addr()?;
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec![NAME.into()])?;
    let der = cert.der().clone();
    let pin = hex_sha256(der.as_ref());
    let server = ServerConfig::builder_with_provider(Arc::new(
        tokio_rustls::rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .with_no_client_auth()
    .with_single_cert(
        vec![der.clone()],
        PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
    )?;
    let acceptor = TlsAcceptor::from(Arc::new(server));
    let weak = Arc::downgrade(&pool.0);
    let mut registry = pool
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if registry.links.len() >= 12 {
        bail!("Сначала отключите один из узлов");
    }
    if let Some(old) = registry.invitation.take() {
        old.abort();
    }
    let advertisement = nearby::publish(address, pin.clone());
    let task = tokio::spawn(async move {
        tokio::pin!(advertisement);
        let until = tokio::time::Instant::now() + WINDOW;
        let mut advertised = true;
        loop {
            let (mut stream, peer) = tokio::select! {
                ()=&mut advertisement, if advertised=>{advertised=false;continue;},
                result=tokio::time::timeout_at(until,listener.accept())=>{
                    let Ok(Ok(pair))=result else {break;};pair
                }
            };
            if !matches!(peer.ip(), IpAddr::V4(ip) if ip.is_private() || ip.is_loopback()) {
                continue;
            }
            let greeting = async {
                stream.write_u16(der.len() as u16).await?;
                stream.write_all(&der).await?;
                let mut encrypted = acceptor.accept(stream).await?;
                let len = encrypted.read_u16().await? as usize;
                if len > 512 {
                    bail!("Invalid worker identity");
                }
                let mut bytes = vec![0; len];
                encrypted.read_exact(&mut bytes).await?;
                let hello: Hello = serde_json::from_slice(&bytes)?;
                if hello.name.is_empty()
                    || hello.name.len() > 80
                    || hello.os.len() > 24
                    || hello
                        .name
                        .chars()
                        .chain(hello.os.chars())
                        .any(char::is_control)
                {
                    bail!("Invalid worker name");
                }
                let code = if hello.desktop {
                    let bytes = encrypted
                        .get_ref()
                        .1
                        .export_keying_material([0u8; 4], BINDING, None)?;
                    format!("{:08X}", u32::from_be_bytes(bytes))
                } else {
                    discovery::fresh_id()?[..8].to_uppercase()
                };
                encrypted.write_all(code.as_bytes()).await?;
                encrypted.flush().await?;
                let (sender, connection) = http2::Builder::new(TokioExecutor::new())
                    .timer(TokioTimer::new())
                    .keep_alive_interval(Duration::from_secs(20))
                    .keep_alive_while_idle(true)
                    .handshake::<_, Body>(TokioIo::new(encrypted))
                    .await?;
                anyhow::Ok((hello, code, sender, connection, discovery::fresh_id()?))
            };
            let Ok(Ok((hello, code, sender, connection, id))) =
                tokio::time::timeout_at(until.min(tokio::time::Instant::now() + SETUP), greeting)
                    .await
            else {
                continue;
            };
            let Some(entries) = weak.upgrade() else { break };
            let worker = format!("https://{id}{SUFFIX}");
            let key = worker.clone();
            let mut state = entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let stop = tokio::spawn(async move {
                let _ = connection.await;
                if let Some(registry) = weak.upgrade() {
                    registry
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .links
                        .remove(&key);
                }
            })
            .abort_handle();
            state.links.insert(
                worker.clone(),
                Link {
                    hello,
                    address: peer.ip(),
                    code: Some(code),
                    accepting: false,
                    sender,
                    stop,
                },
            );
            let registry = Arc::downgrade(&entries);
            tokio::spawn(async move {
                tokio::time::sleep(WINDOW).await;
                if let Some(registry) = registry.upgrade() {
                    let mut state = registry
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if state.links.get(&worker).is_some_and(|l| l.code.is_some()) {
                        state.links.remove(&worker);
                    }
                }
            });
            break;
        }
    });
    registry.invitation = Some(task.abort_handle());
    Ok(json!({"invitation":format!("allpaka://{address}/{pin}"),"expires_in":WINDOW.as_secs()}))
}

fn parse_invitation(invite: &str) -> Result<(SocketAddr, &str)> {
    let (host, pin) = invite
        .strip_prefix("allpaka://")
        .and_then(|s| s.split_once('/'))
        .context("Ожидается приглашение из координатора Allpaka")?;
    let address = host.parse::<SocketAddr>()?;
    if !matches!(address.ip(), IpAddr::V4(ip) if ip.is_private() || ip.is_loopback())
        || address.port() == 0
        || pin.len() != 64
        || !pin.bytes().all(|c| c.is_ascii_hexdigit())
    {
        bail!("Недопустимое приглашение Allpaka");
    }
    Ok((address, pin))
}

pub(crate) async fn join(invite: &str) -> Result<()> {
    let upstream = LocalModel::new()?;
    let models = upstream.models().await?;
    if models.is_empty() {
        bail!("Сначала запустите allpaka serve с локальной моделью");
    }
    connect(invite, upstream, models.len()).await
}

async fn connect(invite: &str, upstream: LocalModel, count: usize) -> Result<()> {
    let (address, pin) = parse_invitation(invite)?;
    let desktop = upstream.activity.is_some();
    let (stream, code) = timeout(SETUP, async {
        let mut stream = TcpStream::connect(address).await?;
        let len = stream.read_u16().await? as usize;
        if !(64..=2048).contains(&len) {
            bail!("Invalid coordinator certificate");
        }
        let mut der = vec![0; len];
        stream.read_exact(&mut der).await?;
        if hex_sha256(&der) != pin {
            bail!("Сертификат координатора не соответствует приглашению");
        }
        let mut roots = RootCertStore::empty();
        roots.add(der.into())?;
        let config = ClientConfig::builder_with_provider(Arc::new(
            tokio_rustls::rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
        let mut encrypted = TlsConnector::from(Arc::new(config))
            .connect(ServerName::try_from(NAME)?, stream)
            .await?;
        let identity = serde_json::to_vec(&Hello {
            name: discovery::hostname(),
            os: std::env::consts::OS.into(),
            desktop,
        })?;
        encrypted.write_u16(identity.len() as u16).await?;
        encrypted.write_all(&identity).await?;
        encrypted.flush().await?;
        let mut code = [0u8; 8];
        encrypted.read_exact(&mut code).await?;
        if !code.iter().all(u8::is_ascii_hexdigit) {
            bail!("Invalid confirmation code");
        }
        if desktop {
            let bytes = encrypted
                .get_ref()
                .1
                .export_keying_material([0u8; 4], BINDING, None)?;
            if code != *format!("{:08X}", u32::from_be_bytes(bytes)).as_bytes() {
                bail!("Обновите Studio на обоих компьютерах и сверьте код подключения");
            }
        }
        anyhow::Ok((encrypted, String::from_utf8(code.to_vec())?))
    })
    .await
    .context("Coordinator connection timed out")??;
    if let Some(activity) = &upstream.activity {
        activity.show_code(code);
    } else {
        eprintln!("Allpaka · {address} · verify code in Studio: {code}");
        eprintln!("Model inference only · {count} local models · Ctrl+C to disconnect");
    }
    let service = Router::new()
        .route(ACCEPT, post(client::approve))
        .route(AGENTS, post(client::assign))
        .route(INFO, post(list))
        .route(RESEARCH, post(generate))
        .route(DIALOGUE, post(generate))
        .layer(DefaultBodyLimit::max(1_500_000))
        .with_state(upstream);
    hyper::server::conn::http2::Builder::new(TokioExecutor::new())
        .max_concurrent_streams(8)
        .serve_connection(TokioIo::new(stream), TowerToHyperService::new(service))
        .await?;
    Ok(())
}

#[derive(Clone)]
struct LocalModel {
    client: reqwest::Client,
    provider: provider::Provider,
    slots: Arc<tokio::sync::Semaphore>,
    activity: Option<client::Activity>,
    selected: Option<String>,
}

impl LocalModel {
    fn new() -> Result<Self> {
        let provider = provider::defaults()
            .into_iter()
            .find(|p| p.id == "local")
            .context("Missing local provider")?;
        Self::with_provider(provider)
    }
    fn with_provider(provider: provider::Provider) -> Result<Self> {
        let base = reqwest::Url::parse(&provider.base)?;
        let local = base.host_str().is_some_and(|host| {
            host == "localhost"
                || host
                    .trim_matches(['[', ']'])
                    .parse::<IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        });
        if !local
            || !matches!(base.scheme(), "http" | "https")
            || !base.username().is_empty()
            || base.password().is_some()
            || base.query().is_some()
            || base.fragment().is_some()
        {
            bail!("Join supports only a loopback local model API");
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(280))
            .build()?;
        Ok(Self {
            client,
            provider,
            slots: Arc::new(tokio::sync::Semaphore::new(3)),
            activity: None,
            selected: None,
        })
    }

    async fn models(&self) -> Result<Vec<String>> {
        Ok(timeout(
            Duration::from_secs(8),
            provider::models(&self.client, &self.provider),
        )
        .await??
        .into_iter()
        .filter_map(|m| m["id"].as_str().map(str::to_owned))
        .filter(|s| self.selected.as_ref().is_none_or(|selected| s == selected))
        .filter(|s| !s.is_empty() && s.len() <= 200 && !s.chars().any(char::is_control))
        .take(256)
        .collect())
    }
}

async fn list(State(local): State<LocalModel>, Json(input): Json<Probe>) -> ApiResult<Inventory> {
    client::require_approval(&local)?;
    let models = if input.provider == "local" {
        local.models().await.ok()
    } else {
        None
    };
    Ok(Json(Inventory {
        providers: vec!["local".into()],
        projects: vec!["default".into()],
        catalog_available: models.is_some(),
        models: models.unwrap_or_default(),
        dialogue: true,
    }))
}

async fn generate(State(local): State<LocalModel>, Json(task): Json<Task>) -> ApiResult<Report> {
    client::require_approval(&local)?;
    let _slot = local
        .slots
        .try_acquire()
        .map_err(|_| crate::error(StatusCode::TOO_MANY_REQUESTS, "worker busy"))?;
    if task.settings.provider != "local"
        || task.project != "default"
        || task.system.len() > 100_000
        || task.prompt.len() > 100_000
    {
        return Err(crate::bad_request(
            "Connection supports only local model inference",
        ));
    }
    let models = local
        .models()
        .await
        .map_err(|_| crate::error(StatusCode::BAD_GATEWAY, "Model catalog unavailable"))?;
    if !models.contains(&task.settings.model) {
        return Err(crate::bad_request("Unknown local model"));
    }
    let mut item = local.activity.as_ref().map(|a| a.start(&task));
    let mut settings = task.settings;
    settings.mode = Mode::Chat;
    settings.max_output_tokens = settings.max_output_tokens.clamp(1, 8192);
    settings.allow_writes = false;
    settings.json_mode = false;
    let messages = [Message::text("user", task.prompt)];
    let request = provider::generate(
        &local.client,
        &local.provider,
        &settings,
        &task.system,
        &messages,
        &[],
        |delta, _| {
            if let Some(job) = &mut item {
                job.append(&delta);
            }
        },
    );
    let generated = tokio::select! {
        result=request => result,
        ()=client::disconnected(local.activity.as_ref()) => return Err(crate::conflict("Connection closed")),
    };
    let (msg, usage) = generated
        .map_err(|_| crate::error(StatusCode::BAD_GATEWAY, "Local model request failed"))?;
    if let Some(item) = &mut item {
        item.finish(&msg, &usage);
    }
    Ok(Json(Report {
        content: super::swarm::clip(&msg.content, 24_000),
        usage,
        truncated: msg.truncated || msg.content.len() > 24_000 || !msg.tool_calls.is_empty(),
    }))
}
