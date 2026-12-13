//! An invitation advertises a public certificate fingerprint only while
//! its owner is waiting. Replies are hints; they never authorize a model call.
use super::*;
use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;

const GROUP: Ipv4Addr = Ipv4Addr::new(239, 255, 65, 71);
const PORT: u16 = 45872;
const PREFIX: &[u8] = b"allpaka-studio-invitations-v2\0";

#[derive(Serialize, Deserialize)]
struct Offer {
    name: String,
    port: u16,
    fingerprint: String,
}

pub(super) async fn publish(address: SocketAddr, pin: String) {
    let _ = responder(address, pin).await;
}

async fn responder(address: SocketAddr, pin: String) -> Result<()> {
    let IpAddr::V4(interface) = address.ip() else {
        bail!("IPv4 only");
    };
    let payload = serde_json::to_vec(&Offer {
        name: discovery::hostname(),
        port: address.port(),
        fingerprint: pin,
    })?;
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    socket.set_reuse_address(true)?;
    #[cfg(unix)]
    socket.set_reuse_port(true)?;
    let bind = if interface.is_loopback() {
        interface
    } else {
        Ipv4Addr::UNSPECIFIED
    };
    socket.bind(&SocketAddr::from((bind, PORT)).into())?;
    if !interface.is_loopback() {
        socket.join_multicast_v4(&GROUP, &interface)?;
    }
    socket.set_nonblocking(true)?;
    let socket = UdpSocket::from_std(socket.into())?;
    let mut buf = [0; 128];
    let mut last = None::<tokio::time::Instant>;
    loop {
        let (length, peer) = socket.recv_from(&mut buf).await?;
        if !matches!(peer.ip(),IpAddr::V4(ip) if (ip.is_private()||ip.is_loopback())&&ip.is_loopback()==interface.is_loopback())
        {
            continue;
        }
        let query = &buf[..length];
        if !query.starts_with(PREFIX)
            || query.len() != PREFIX.len() + 32
            || last.is_some_and(|t| t.elapsed() < Duration::from_millis(60))
        {
            continue;
        }
        last = Some(tokio::time::Instant::now());
        let _ = socket.send_to(&[query, &payload].concat(), peer).await;
    }
}

fn decode(bytes: &[u8], peer: SocketAddr, query: &[u8]) -> Option<(String, Value)> {
    let offer: Offer = serde_json::from_slice(bytes.strip_prefix(query)?).ok()?;
    if offer.name.is_empty() || offer.name.len() > 80 || offer.name.chars().any(char::is_control) {
        return None;
    }
    // Use the actual datagram sender, never a target address from a packet.
    let address = SocketAddr::new(peer.ip(), offer.port);
    let invitation = format!("allpaka://{address}/{}", offer.fingerprint);
    parse_invitation(&invitation).ok()?;
    Some((
        invitation.clone(),
        json!({"name":offer.name,"address":address,"invitation":invitation}),
    ))
}

pub(crate) async fn find() -> ApiResult<Vec<Value>> {
    search().await.map(Json).map_err(|_| {
        crate::bad_request("Автопоиск недоступен. Вставьте приглашение от координатора.")
    })
}

async fn search() -> Result<Vec<Value>> {
    let query = [PREFIX, discovery::fresh_id()?.as_bytes()].concat();
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await?;
    socket.set_multicast_ttl_v4(1)?;
    socket.set_multicast_loop_v4(true)?;
    let mut found = BTreeMap::new();
    for _ in 0..2 {
        let _ = socket.send_to(&query, (GROUP, PORT)).await;
        let _ = socket.send_to(&query, (Ipv4Addr::LOCALHOST, PORT)).await;
        let mut buffer = [0; 600];
        let until = tokio::time::Instant::now() + Duration::from_millis(420);
        while found.len() < 16 {
            let Ok(Ok((length, peer))) =
                tokio::time::timeout_at(until, socket.recv_from(&mut buffer)).await
            else {
                break;
            };
            if let Some((key, data)) = decode(&buffer[..length], peer, &query) {
                found.insert(key, data);
            }
        }
    }
    Ok(found.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn response_is_bound_to_query_source_and_local_address() {
        let offer = serde_json::to_vec(&Offer {
            name: "studio".into(),
            port: 8765,
            fingerprint: "c".repeat(64),
        })
        .unwrap();
        let packet = [b"current".as_slice(), &offer].concat();
        let addr = "192.168.0.20:45872".parse().unwrap();
        assert!(decode(&packet, addr, b"stale").is_none());
        assert!(decode(&packet, "198.51.100.20:45872".parse().unwrap(), b"current").is_none());
        let (url, _) = decode(&packet, addr, b"current").unwrap();
        assert!(url.starts_with("allpaka://192.168.0.20:8765/"));
    }
}
