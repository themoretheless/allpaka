//! Optional hints from the local OS neighbor cache. These names never
//! participate in routing or receive credentials, probes or inference data.
use serde::Serialize;
use std::{net::Ipv4Addr, time::Duration};

#[derive(Serialize)]
pub(super) struct Computer {
    pub name: String,
    pub address: Ipv4Addr,
}

fn computer_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let base = lower.split('.').next().unwrap_or("");
    [
        "macbook",
        "imac",
        "mac-mini",
        "macmini",
        "mac-studio",
        "macpro",
        "desktop-",
        "laptop-",
        "workstation",
        "thinkpad",
        "windows",
        "studio-pc",
    ]
    .iter()
    .any(|needle| base.contains(needle))
        || base
            .split(['-', '_'])
            .any(|word| matches!(word, "pc" | "linux" | "ubuntu" | "debian"))
}

fn parse(text: &str, local: Option<Ipv4Addr>) -> Vec<Computer> {
    let mut computers = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_ascii_whitespace();
        let (Some(name), Some(address)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Ok(address) = address.trim_matches(['(', ')']).parse::<Ipv4Addr>() else {
            continue;
        };
        if Some(address) == local
            || !address.is_private()
            || line.contains("incomplete")
            || name.len() > 96
            || !computer_name(name)
            || computers
                .iter()
                .any(|hint: &Computer| hint.address == address)
        {
            continue;
        }
        computers.push(Computer {
            name: name.trim_end_matches('.').to_owned(),
            address,
        });
        if computers.len() == 32 {
            break;
        }
    }
    computers.sort_by(|a, b| a.name.cmp(&b.name));
    computers
}

pub(super) async fn named_computers() -> Vec<Computer> {
    let local = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
        .ok()
        .and_then(|socket| {
            socket.connect((super::GROUP, super::PORT)).ok()?;
            match socket.local_addr().ok()?.ip() {
                std::net::IpAddr::V4(ip) => Some(ip),
                _ => None,
            }
        });
    #[cfg(not(windows))]
    let mut command = tokio::process::Command::new("/usr/sbin/arp");
    #[cfg(not(windows))]
    command.arg(if cfg!(target_os = "macos") {
        "-an"
    } else {
        "-a"
    });
    #[cfg(windows)]
    let mut command = tokio::process::Command::new("powershell.exe");
    #[cfg(windows)]
    command.args(["-NoProfile", "-NonInteractive", "-Command",
        r#"Get-NetNeighbor -AddressFamily IPv4 -State Reachable,Stale | Where-Object { $_.IPAddress -match '^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)' } | Select-Object -First 32 | ForEach-Object { $ip = $_.IPAddress; $ptr = Resolve-DnsName -Name $ip -Type PTR -CacheOnly -ErrorAction SilentlyContinue | Select-Object -First 1; if ($ptr.NameHost) { "$($ptr.NameHost) $ip" } }"#]);
    let Ok(Ok(output)) =
        tokio::time::timeout(Duration::from_secs(5), command.kill_on_drop(true).output()).await
    else {
        return Vec::new();
    };
    let lines = String::from_utf8_lossy(&output.stdout);
    #[cfg(target_os = "macos")]
    let lines = resolve_cached(&lines, local).await;
    parse(&lines, local)
}

#[cfg(target_os = "macos")]
async fn resolve_cached(lines: &str, local: Option<Ipv4Addr>) -> String {
    use futures_util::{stream, StreamExt};
    let recent: Vec<_> = lines
        .lines()
        .filter(|line| !line.contains("incomplete"))
        .filter_map(|line| {
            line.split_ascii_whitespace()
                .nth(1)?
                .trim_matches(['(', ')'])
                .parse::<Ipv4Addr>()
                .ok()
        })
        .filter(|ip| ip.is_private() && Some(*ip) != local)
        .take(32)
        .collect();
    let mut lookups = stream::iter(recent)
        .map(|ip| async move {
            let response = tokio::process::Command::new("/usr/bin/dscacheutil")
                .args(["-q", "host", "-a", "ip_address", &ip.to_string()])
                .kill_on_drop(true)
                .output()
                .await
                .ok()?;
            let raw = String::from_utf8_lossy(&response.stdout);
            let name = raw.lines().find_map(|line| line.strip_prefix("name: "))?;
            Some(format!("{name} {ip}\n"))
        })
        .buffer_unordered(4);
    let mut result = String::new();
    let until = tokio::time::Instant::now() + Duration::from_secs(2);
    while let Ok(Some(line)) = tokio::time::timeout_at(until, lookups.next()).await {
        if let Some(line) = line {
            result.push_str(&line);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hints_are_private_named_computers_only() {
        let result = parse("my-pc (192.168.2.1) at x\ndesktop-box 10.1.2.3\nmacbookpro (10.1.2.3) at x\nlaptop-alt (10.2.3.4) at (incomplete)\nmy-macbook (10.0.0.1) at x\nmy-pc (2.3.4.5) at x\nwatch (192.168.2.5) at x", Some(Ipv4Addr::new(10,0,0,1)));
        assert_eq!(
            result.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            ["desktop-box", "my-pc"]
        );
    }
}
