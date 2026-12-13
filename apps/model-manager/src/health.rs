//! A checked model and a live model are different facts. Only a successful
//! prefill and decode in the sibling CLI count as a check. Live status comes
//! from the exact file stamp in /v1/models, never a name substring.
use allpaka_model_hub::local_file_key;
use anyhow::{bail, ensure, Context, Result};
use reqwest::{redirect, Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Check {
    #[default]
    Unknown,
    Checking,
    Passed {
        at: u64,
        architecture: String,
    },
    Failed {
        at: u64,
        error: String,
    },
}
impl Check {
    pub fn finished(&self) -> bool {
        matches!(self, Self::Passed { .. } | Self::Failed { .. })
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Unknown => "Запуск не проверен",
            Self::Checking => "Проверяем запуск…",
            Self::Passed { .. } => "Запуск проверен",
            Self::Failed { .. } => "Не запустилась",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Server {
    #[default]
    Unknown,
    Offline,
    Protected,
    Incompatible,
    Online {
        models: BTreeMap<String, String>,
    },
}
impl Server {
    pub fn running(&self, key: Option<&str>) -> Option<bool> {
        let key = key?;
        match self {
            Self::Online { models } => Some(models.contains_key(key)),
            _ => None,
        }
    }
}
pub fn engine() -> Result<PathBuf> {
    let path = match std::env::var_os("ALLPAKA_ENGINE_BIN") {
        Some(p) => PathBuf::from(p),
        None => std::env::current_exe()?
            .with_file_name(format!("allpaka{}", std::env::consts::EXE_SUFFIX)),
    };
    ensure!(
        path.is_absolute() && path.is_file(),
        "Рядом с менеджером нет allpaka"
    );
    Ok(path)
}

pub fn client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()?)
}
pub async fn resident(client: &Client, addr: SocketAddr) -> Server {
    if !addr.ip().is_loopback() || addr.port() == 0 {
        return Server::Incompatible;
    }
    let mut request = client.get(format!("http://{addr}/v1/models"));
    if let Ok(token) = std::env::var("ALLPAKA_MODELS_SERVER_KEY") {
        request = request.bearer_auth(token);
    }
    let Ok(mut response) = request.send().await else {
        return Server::Offline;
    };
    match response.status() {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => return Server::Protected,
        StatusCode::OK => (),
        _ => return Server::Incompatible,
    }
    let mut bytes = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) if bytes.len() + chunk.len() <= 1024 * 1024 => {
                bytes.extend_from_slice(&chunk)
            }
            Ok(None) => break,
            _ => return Server::Incompatible,
        }
    }
    decode_resident(&bytes).unwrap_or(Server::Incompatible)
}

fn decode_resident(bytes: &[u8]) -> Option<Server> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    let list = value["data"].as_array()?;
    let mut models = BTreeMap::new();
    for model in list {
        if model["owned_by"] != "allpaka" {
            return None;
        }
        let key = model["allpaka_file_key"].as_str()?;
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let name = model["id"].as_str()?;
        if name.is_empty() || name.len() > 1024 || name.chars().any(char::is_control) {
            return None;
        }
        models.insert(key.into(), name.into());
    }
    Some(Server::Online { models })
}

async fn run(path: &Path, key: &str) -> Result<String> {
    ensure!(
        local_file_key(path)? == key,
        "Файл изменился. Обновите список"
    );
    let mut command = tokio::process::Command::new(engine()?);
    command
        .args(["models", "--probe"])
        .arg(path)
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .env_remove("ALLPAKA_MODELS_SERVER_KEY");
    let output = tokio::time::timeout(Duration::from_secs(300), command.output())
        .await
        .context("Проверка дольше пяти минут")??;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        let message = err
            .lines()
            .find_map(|s| s.strip_prefix("Error: "))
            .unwrap_or("Ошибка движка Allpaka");
        bail!("{}", message.chars().take(500).collect::<String>());
    }
    let stdout = std::str::from_utf8(&output.stdout)?;
    let data: Value =
        serde_json::from_str(stdout.lines().next_back().context("Нет ответа движка")?)?;
    ensure!(
        data["ok"] == true
            && data["file_key"] == key
            && data["prefill_tokens"].as_u64().is_some_and(|v| v > 0)
            && data["decoded_tokens"]
                .as_array()
                .is_some_and(|t| t.len() == 2 && t.iter().all(Value::is_u64)),
        "Запуск не подтверждён"
    );
    Ok(data["architecture"]
        .as_str()
        .context("Нет архитектуры")?
        .into())
}
pub async fn probe(path: &Path, key: &str) -> Check {
    let result = run(path, key).await;
    let at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    match result {
        Ok(architecture) => Check::Passed { at, architecture },
        Err(error) => Check::Failed {
            at,
            error: error.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn running_requires_the_right_file_key_and_issuer() {
        let first = "1".repeat(64);
        let second = "2".repeat(64);
        let model = |owner: &str, key: Option<&str>| {
            serde_json::to_vec(
                &json!({"data":[{"id":"same","owned_by":owner,"allpaka_file_key":key}]}),
            )
            .unwrap()
        };
        assert!(decode_resident(&model("allpaka", None)).is_none());
        assert!(decode_resident(&model("test", Some(&first))).is_none());
        let server = decode_resident(&model("allpaka", Some(&first))).unwrap();
        assert_eq!(server.running(Some(&first)), Some(true));
        assert_eq!(server.running(Some(&second)), Some(false));
        assert_eq!(Server::Offline.running(Some(&first)), None);
    }
}
