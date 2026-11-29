//! Request admission: who may talk to this server at all.
//!
//! A loopback bind is reachable from any web page the user opens, so the
//! server refuses what a browser can send cross-site without a preflight: a
//! foreign `Host` (DNS rebinding), a foreign `Origin`, and non-JSON POST
//! bodies. `ALLPAKA_API_KEY`, when set, additionally requires
//! `Authorization: Bearer <key>` on every route but `/health`.

use super::http::Request;
use std::net::ToSocketAddrs;
use std::sync::OnceLock;

#[derive(Default)]
pub(crate) struct Policy {
    /// Port the server listens on when every bound address is loopback; the
    /// `Host` header must then name a loopback host with this port.
    loopback_port: Option<u16>,
    api_key: Option<String>,
}

static POLICY: OnceLock<Policy> = OnceLock::new();

impl Policy {
    pub(crate) fn new(bind: &str, api_key: Option<String>) -> Self {
        let addrs: Vec<_> = bind
            .to_socket_addrs()
            .map(|addrs| addrs.collect())
            .unwrap_or_default();
        let loopback_port = (!addrs.is_empty() && addrs.iter().all(|a| a.ip().is_loopback()))
            .then(|| addrs[0].port());
        Self {
            loopback_port,
            api_key: api_key.filter(|key| !key.is_empty()),
        }
    }

    /// `Err((status, message))` when the request must be refused.
    pub(crate) fn check(&self, request: &Request) -> Result<(), (u16, &'static str)> {
        let host = request.header("host");
        if let Some(port) = self.loopback_port {
            if !host.is_some_and(|host| is_loopback_authority(host, port)) {
                return Err((403, "host not allowed"));
            }
        }
        if let Some(origin) = request.header("origin") {
            let authority = origin.split_once("://").map(|(_, rest)| rest);
            let same = match (authority, host) {
                (Some(authority), Some(host)) => authority.eq_ignore_ascii_case(host),
                _ => false,
            };
            if !same {
                return Err((403, "cross-origin requests are not allowed"));
            }
        }
        let path = request.line.split(' ').nth(1).unwrap_or("");
        if let Some(key) = &self.api_key {
            if path != "/health" {
                let presented = request
                    .header("authorization")
                    .and_then(|value| value.strip_prefix("Bearer "))
                    .unwrap_or("");
                if !constant_time_eq(presented.trim().as_bytes(), key.as_bytes()) {
                    return Err((401, "missing or invalid API key"));
                }
            }
        }
        if request.line.starts_with("POST ") && !request.body.is_empty() {
            let json = request.header("content-type").is_some_and(|value| {
                value
                    .split(';')
                    .next()
                    .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
            });
            if !json {
                return Err((415, "Content-Type must be application/json"));
            }
        }
        Ok(())
    }
}

/// Install the server-wide policy; called once by `serve::run`.
pub(crate) fn install(policy: Policy) {
    let _ = POLICY.set(policy);
}

/// The installed policy, or a permissive default (tests, embedded use).
pub(crate) fn policy() -> &'static Policy {
    POLICY.get_or_init(Policy::default)
}

fn is_loopback_authority(host: &str, port: u16) -> bool {
    let (name, host_port) = match host.rsplit_once(':') {
        Some((name, p)) if !name.ends_with(':') && !p.contains(']') => (name, p.parse().ok()),
        _ => (host, Some(80)),
    };
    if host_port != Some(port) {
        return false;
    }
    let name = name.to_ascii_lowercase();
    name == "localhost"
        || name.ends_with(".localhost")
        || name == "[::1]"
        || name
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(line: &str, headers: &[(&str, &str)], body: &str) -> Request {
        Request {
            line: line.into(),
            headers: headers
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            body: body.into(),
        }
    }

    #[test]
    fn loopback_bind_rejects_foreign_hosts() {
        let policy = Policy::new("127.0.0.1:8099", None);
        let get = |host: &str| request("GET /stats HTTP/1.1", &[("Host", host)], "");
        assert!(policy.check(&get("127.0.0.1:8099")).is_ok());
        assert!(policy.check(&get("localhost:8099")).is_ok());
        assert!(policy.check(&get("[::1]:8099")).is_ok());
        assert_eq!(
            policy.check(&get("evil.example:8099")),
            Err((403, "host not allowed"))
        );
        assert!(policy.check(&get("localhost:9999")).is_err());
        assert!(policy.check(&get("localhost")).is_err());
        assert!(policy
            .check(&request("GET /stats HTTP/1.1", &[], ""))
            .is_err());
    }

    #[test]
    fn foreign_origin_and_non_json_posts_are_refused() {
        let policy = Policy::new("127.0.0.1:8099", None);
        let host = ("Host", "127.0.0.1:8099");
        let json = ("Content-Type", "application/json; charset=utf-8");
        let line = "POST /v1/chat/completions HTTP/1.1";
        assert!(policy.check(&request(line, &[host, json], "{}")).is_ok());
        assert_eq!(
            policy.check(&request(
                line,
                &[host, ("Content-Type", "text/plain")],
                "{}"
            )),
            Err((415, "Content-Type must be application/json"))
        );
        assert_eq!(
            policy.check(&request(line, &[host], "{}")).unwrap_err().0,
            415
        );
        let same = ("Origin", "http://127.0.0.1:8099");
        assert!(policy
            .check(&request(line, &[host, json, same], "{}"))
            .is_ok());
        let foreign = ("Origin", "https://evil.example");
        assert_eq!(
            policy
                .check(&request(line, &[host, json, foreign], "{}"))
                .unwrap_err()
                .0,
            403
        );
    }

    #[test]
    fn api_key_guards_everything_but_health() {
        let policy = Policy::new("0.0.0.0:8099", Some("secret".into()));
        assert!(policy
            .check(&request("GET /health HTTP/1.1", &[], ""))
            .is_ok());
        assert_eq!(
            policy
                .check(&request("GET /stats HTTP/1.1", &[], ""))
                .unwrap_err()
                .0,
            401
        );
        assert!(policy
            .check(&request(
                "GET /stats HTTP/1.1",
                &[("Authorization", "Bearer wrong!")],
                ""
            ))
            .is_err());
        assert!(policy
            .check(&request(
                "GET /stats HTTP/1.1",
                &[("Authorization", "Bearer secret")],
                ""
            ))
            .is_ok());
    }
}
