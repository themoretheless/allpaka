//! Discover only workers that prove possession of the shared key. The
//! authenticated reply binds a fresh challenge to a worker ID and a temporary
//! TLS certificate. The source IP is just a transport hint. A synthetic DNS
//! name lets saved teams survive DHCP changes without using public DNS.
use super::key;
use anyhow::{bail, Context, Result};
use axum::Json;
use base64::{engine::general_purpose::STANDARD, Engine};
use ring::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};
use serde::{Deserialize, Serialize};
use socket2::{Domain, Protocol, Socket, Type};
use std::{
    collections::HashMap,
    future::Future,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::Path,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};
use tokio::net::UdpSocket;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

mod neighbors;

const GROUP: Ipv4Addr = Ipv4Addr::new(239, 255, 65, 71);
const PORT: u16 = 45871;
const QUERY: &[u8] = b"allpaka-find-v1\0";
const REPLY: &[u8] = b"allpaka-node-v1\0";
const MAX_PACKET: usize = 1400;
const SUFFIX: &str = ".allpaka.invalid";
const TTL: Duration = Duration::from_secs(180);
const MAX_WORKERS: usize = 32;

#[derive(Clone, Serialize, Deserialize)]
struct Announcement {
    id: String,
    name: String,
    os: String,
    port: u16,
    certificate: String,
}

#[derive(Clone, Serialize)]
struct Worker {
    name: String,
    os: String,
    address: SocketAddr,
    worker: String,
    #[serde(skip)]
    client: reqwest::Client,
    #[serde(skip)]
    seen: Instant,
}

fn registry() -> &'static Mutex<HashMap<String, Worker>> {
    static WORKERS: OnceLock<Mutex<HashMap<String, Worker>>> = OnceLock::new();
    WORKERS.get_or_init(Default::default)
}

pub(super) fn fresh_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| anyhow::anyhow!("OS randomness unavailable"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn valid_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase())
}

pub(super) fn hostname() -> String {
    std::env::var("ALLPAKA_WORKER_NAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok()
        .or_else(|| {
            std::process::Command::new("hostname")
                .arg("-s")
                .output()
                .ok()
                .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        })
        .filter(|name| !name.is_empty() && name.len() <= 80 && !name.chars().any(char::is_control))
        .unwrap_or_else(|| std::env::consts::OS.to_string())
}

fn sign(prefix: &[u8], challenge: &[u8], payload: &[u8], secret: &hmac::Key) -> Vec<u8> {
    let mut packet = [prefix, challenge, payload].concat();
    packet.extend_from_slice(hmac::sign(secret, &packet).as_ref());
    packet
}

fn verified<'a>(bytes: &'a [u8], prefix: &[u8], secret: &hmac::Key) -> Option<&'a [u8]> {
    if bytes.len() > MAX_PACKET || bytes.len() < prefix.len() + 64 || !bytes.starts_with(prefix) {
        return None;
    }
    let (message, tag) = bytes.split_at(bytes.len() - 32);
    hmac::verify(secret, message, tag).ok()?;
    Some(&message[prefix.len()..])
}

fn secret() -> Result<hmac::Key> {
    Ok(hmac::Key::new(hmac::HMAC_SHA256, key()?.as_bytes()))
}

pub(super) struct Identity {
    pub certificate: CertificateDer<'static>,
    pub private_key: PrivateKeyDer<'static>,
    announcement: Announcement,
    address: SocketAddr,
}

pub(super) fn identity(data: &Path, address: SocketAddr) -> Result<Identity> {
    let path = data.join("worker-id");
    let id = if path.exists() {
        std::fs::read_to_string(&path)?
    } else {
        let id = fresh_id()?;
        std::fs::write(path, &id)?;
        id
    };
    if !valid_id(&id) {
        bail!("Invalid worker-id in the data directory");
    }
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec![format!("{id}{SUFFIX}")])?;
    let announcement = Announcement {
        id,
        name: hostname(),
        os: std::env::consts::OS.into(),
        port: address.port(),
        certificate: STANDARD.encode(cert.der()),
    };
    Ok(Identity {
        certificate: cert.der().clone(),
        private_key: PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
        announcement,
        address,
    })
}

impl Identity {
    pub async fn responder(self) -> Result<impl Future<Output = ()> + Send + 'static> {
        let secret = secret()?;
        let payload = serde_json::to_vec(&self.announcement)?;
        if payload.len() + REPLY.len() + 64 > MAX_PACKET {
            bail!("Worker identity exceeds the discovery datagram size");
        }
        let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        socket.set_reuse_address(true)?;
        #[cfg(unix)]
        socket.set_reuse_port(true)?;
        let IpAddr::V4(interface) = self.address.ip() else {
            bail!("LAN discovery needs IPv4")
        };
        let bind = if interface.is_loopback() {
            interface
        } else {
            Ipv4Addr::UNSPECIFIED
        };
        socket
            .bind(&SocketAddr::from((bind, PORT)).into())
            .context("Cannot bind worker discovery UDP port")?;
        if !interface.is_loopback() {
            socket.join_multicast_v4(&GROUP, &interface)?;
        }
        socket.set_nonblocking(true)?;
        let socket = UdpSocket::from_std(socket.into())?;
        Ok(async move {
            let mut buf = [0; MAX_PACKET + 1];
            while let Ok((len, peer)) = socket.recv_from(&mut buf).await {
                if peer.ip().is_loopback() != interface.is_loopback() && !interface.is_unspecified()
                {
                    continue;
                }
                let Some(challenge) =
                    verified(&buf[..len], QUERY, &secret).filter(|p| p.len() == 32)
                else {
                    continue;
                };
                let reply = sign(REPLY, challenge, &payload, &secret);
                let _ = socket.send_to(&reply, peer).await;
            }
        })
    }
}

fn decode(bytes: &[u8], peer: SocketAddr, nonce: &[u8], secret: &hmac::Key) -> Option<Worker> {
    let payload = verified(bytes, REPLY, secret)?.strip_prefix(nonce)?;
    let hello: Announcement = serde_json::from_slice(payload).ok()?;
    if !valid_id(&hello.id)
        || hello.port == 0
        || hello.name.is_empty()
        || hello.name.len() > 80
        || hello.name.chars().any(char::is_control)
        || hello.os.len() > 24
    {
        return None;
    }
    let address = SocketAddr::new(peer.ip(), hello.port);
    let name = format!("{}{SUFFIX}", hello.id);
    let certificate =
        reqwest::Certificate::from_der(&STANDARD.decode(hello.certificate).ok()?).ok()?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .tls_built_in_root_certs(false)
        .add_root_certificate(certificate)
        .resolve(&name, address)
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    Some(Worker {
        name: hello.name,
        os: hello.os,
        address,
        worker: format!("https://{name}:{}", hello.port),
        client,
        seen: Instant::now(),
    })
}

async fn search() -> Result<Vec<Worker>> {
    let secret = secret()?;
    let nonce = fresh_id()?;
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await?;
    socket.set_multicast_ttl_v4(1)?;
    socket.set_multicast_loop_v4(true)?;
    let packet = sign(QUERY, nonce.as_bytes(), &[], &secret);
    let mut workers: HashMap<String, Worker> = HashMap::new();
    let mut buf = [0; MAX_PACKET + 1];
    for _ in 0..2 {
        let _ = socket.send_to(&packet, (Ipv4Addr::LOCALHOST, PORT)).await;
        let _ = socket.send_to(&packet, (GROUP, PORT)).await;
        let until = tokio::time::Instant::now() + Duration::from_millis(550);
        while workers.len() < MAX_WORKERS {
            let Ok(Ok((len, peer))) =
                tokio::time::timeout_at(until, socket.recv_from(&mut buf)).await
            else {
                break;
            };
            if let Some(worker) = decode(&buf[..len], peer, nonce.as_bytes(), &secret) {
                workers.insert(worker.worker.clone(), worker);
            }
        }
    }
    let mut cache = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.retain(|_, w| w.seen.elapsed() < TTL);
    if cache.len() + workers.len() > 2 * MAX_WORKERS {
        cache.clear();
    }
    cache.extend(workers.clone());
    let mut list: Vec<_> = workers.into_values().collect();
    list.sort_by(|a, b| (&a.name, a.address).cmp(&(&b.name, b.address)));
    Ok(list)
}

pub(super) fn is_lan(endpoint: &reqwest::Url) -> bool {
    endpoint
        .host_str()
        .is_some_and(|host| host.ends_with(SUFFIX))
}

pub(super) async fn client(endpoint: &reqwest::Url) -> Result<reqwest::Client> {
    let origin = endpoint.origin().ascii_serialization();
    let find = || {
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&origin)
            .filter(|worker| worker.seen.elapsed() < TTL)
            .map(|worker| worker.client.clone())
    };
    if let Some(client) = find() {
        return Ok(client);
    }
    search().await?;
    find().context("Узел не найден. Проверьте сеть, общий ключ и запуск Allpaka на второй машине.")
}

pub(crate) async fn discover() -> Json<serde_json::Value> {
    let configured = key().is_ok();
    let (workers, nearby) = tokio::join!(
        async {
            if configured {
                search().await
            } else {
                Ok(vec![])
            }
        },
        neighbors::named_computers()
    );
    let error = workers.as_ref().err().map(ToString::to_string);
    let workers = workers.unwrap_or_default();
    let nearby: Vec<_> = nearby
        .into_iter()
        .filter(|hint| {
            workers
                .iter()
                .all(|node| node.address.ip() != IpAddr::V4(hint.address))
        })
        .collect();
    Json(serde_json::json!({
        "local":{"name":hostname(),"os":std::env::consts::OS},
        "configured":configured, "workers":workers,"nearby":nearby,"error":error
    }))
}
