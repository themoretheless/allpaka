//! The desktop window can start one copy of its bundled engine on the local
//! provider's loopback port. No path, executable or command comes from HTTP.
//! Remote worker and headless servers never install these routes.
use crate::{bad_request, blocking, conflict, internal, ApiError, ApiResult, App};
use allpaka_model_hub::{default_directory, default_libraries, discovery, local_file_key};
use axum::{extract::State, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    net::{Ipv4Addr, SocketAddr, TcpListener},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Clone, Default)]
pub(crate) struct Manager(Arc<Mutex<Processes>>);

#[derive(Default)]
struct Processes {
    server: Option<Server>,
    downloads: Option<Child>,
    failure: Option<String>,
}

struct Server {
    child: Child,
    key: String,
    name: String,
    instance: String,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Action {
    List,
    Start { key: String },
    Status,
    Stop { instance: String },
    Downloads,
}

fn sibling(name: &str) -> Result<PathBuf, ApiError> {
    Ok(std::env::current_exe()
        .map_err(internal)?
        .with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX)))
}

fn command(program: &std::path::Path) -> Command {
    let mut cmd = Command::new(program);
    // Don't copy provider credentials or plugin environment into the engine.
    cmd.env_clear();
    for key in [
        "PATH",
        "HOME",
        "USER",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "SystemRoot",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "ALLPAKA_PROFILE",
        "HF_HUB_CACHE",
        "MODELSCOPE_CACHE",
        "OLLAMA_MODELS",
    ] {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
    cmd.stdout(Stdio::null()).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

fn address(app: &App) -> Result<SocketAddr, ApiError> {
    let providers = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let provider = providers
        .iter()
        .find(|p| p.id == "local")
        .ok_or_else(|| bad_request("Нет локального провайдера"))?;
    let url = reqwest::Url::parse(&provider.base).map_err(bad_request)?;
    let port = url
        .port_or_known_default()
        .filter(|p| *p > 0)
        .ok_or_else(|| bad_request("Укажите порт локальной модели"))?;
    if !provider.key.is_empty()
        || provider.key_error.is_some()
        || provider.base.trim_end_matches('/') != format!("http://127.0.0.1:{port}/v1")
        || std::env::var_os("ALLPAKA_API_KEY").is_some_and(|key| !key.is_empty())
    {
        return Err(bad_request(
            "Для настроенного сервера запустите модель отдельно и обновите список.",
        ));
    }
    Ok(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))
}

fn inventory() -> discovery::Inventory {
    let mut roots: Vec<_> = default_directory().into_iter().collect();
    roots.extend(default_libraries());
    if let Ok(exe) = std::env::current_exe() {
        roots.push(exe.with_file_name("models"));
    }
    discovery::scan(&roots, None)
}

impl Processes {
    fn reap(&mut self) -> Result<(), ApiError> {
        if let Some(server) = &mut self.server {
            if let Some(status) = server.child.try_wait().map_err(internal)? {
                self.failure = Some(format!("Сервер «{}» завершился ({status}). Проверьте модель в менеджере загрузок и свободную память.", server.name));
                self.server = None;
            }
        }
        if let Some(downloads) = &mut self.downloads {
            if downloads.try_wait().map_err(internal)?.is_some() {
                self.downloads = None;
            }
        }
        Ok(())
    }

    fn start(&mut self, addr: SocketAddr, file: discovery::Local) -> Result<(), ApiError> {
        if self.server.is_some() {
            return Err(conflict(
                "Studio уже запустила модель. Сначала остановите её.",
            ));
        }
        let engine = sibling("allpaka")?;
        if !engine.is_file() {
            return Err(bad_request("Положите allpaka рядом с приложением Studio."));
        }
        // Reject an occupied port before loading weights. The server also
        // performs a real bind and the UI verifies the resident file key.
        let reservation = TcpListener::bind(addr).map_err(|_| {
            conflict(format!(
                "Порт {} занят. Обновите список уже запущенных моделей.",
                addr.port()
            ))
        })?;
        if local_file_key(&file.path).ok().as_deref() != Some(&file.file_key) {
            return Err(conflict("Модель изменилась. Обновите список."));
        }
        let mut cmd = command(&engine);
        cmd.arg("serve")
            .arg("--model")
            .arg(&file.path)
            .arg("--bind")
            .arg(addr.to_string())
            .stdin(Stdio::piped())
            .env("ALLPAKA_EXIT_WITH_STDIN", "1");
        let instance = crate::ext::random_hex_token(16);
        drop(reservation);
        let child = cmd
            .spawn()
            .map_err(|e| bad_request(format!("Не удалось открыть сервер моделей. {e}")))?;
        self.server = Some(Server {
            child,
            key: file.file_key,
            name: file.name,
            instance,
        });
        self.failure = None;
        Ok(())
    }

    fn stop(&mut self, instance: &str) -> Result<(), ApiError> {
        let server = self
            .server
            .as_mut()
            .filter(|s| s.instance == instance)
            .ok_or_else(|| conflict("Эта модель уже остановлена. Обновите список."))?;
        // The engine exits on EOF, including when the desktop process quits.
        // Only the child we created can be stopped here. Never use a PID or
        // a port supplied by the page to terminate an external process.
        drop(server.child.stdin.take());
        for _ in 0..50 {
            if server.child.try_wait().map_err(internal)?.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        if server.child.try_wait().map_err(internal)?.is_none() {
            server.child.kill().map_err(internal)?;
            server.child.wait().map_err(internal)?;
        }
        self.server = None;
        self.failure = None;
        Ok(())
    }

    fn downloads(&mut self, addr: SocketAddr) -> Result<(), ApiError> {
        if self.downloads.is_some() {
            return Err(conflict("Менеджер уже открыт в отдельном окне."));
        }
        let path = sibling("allpaka-model-manager")?;
        if !path.is_file() {
            return Err(bad_request(
                "Менеджер моделей не установлен рядом со Studio.",
            ));
        }
        self.downloads = Some(
            command(&path)
                .arg("--server")
                .arg(addr.to_string())
                .env("ALLPAKA_ENGINE_BIN", sibling("allpaka")?)
                .spawn()
                .map_err(internal)?,
        );
        Ok(())
    }
}

fn select(key: &str, mut files: discovery::Inventory) -> Result<discovery::Local, ApiError> {
    files
        .models
        .remove(key)
        .ok_or_else(|| bad_request("Выберите скачанную модель из библиотеки."))
}

fn snapshot(manager: Manager, action: Action, addr: SocketAddr) -> Result<Value, ApiError> {
    // Scan only on demand, outside the process lock, and resolve against a
    // fresh inventory at launch. Never accept paths from the webview.
    let mut list = None;
    let mut selected = None;
    match &action {
        Action::List => {
            let mut files: Vec<_> = inventory().models.into_values().collect();
            files.sort_by(|a, b| a.name.cmp(&b.name));
            list=Some(files.into_iter().map(|f|json!({"key":f.file_key,"name":f.name,"bytes":f.bytes,"source":f.source})).collect::<Vec<_>>());
        }
        Action::Start { key } => selected = Some(select(key, inventory())?),
        _ => {}
    }
    let mut state = manager
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.reap()?;
    match action {
        Action::Start { .. } => state.start(addr, selected.unwrap())?,
        Action::Stop { instance } => state.stop(&instance)?,
        Action::Downloads => state.downloads(addr)?,
        _ => {}
    }
    Ok(
        json!({"port":addr.port(),"models":list,"error":state.failure,
        "downloads":sibling("allpaka-model-manager")?.is_file(),
        "managed":state.server.as_ref().map(|s|json!({"name":s.name,"key":s.key,"instance":s.instance}))}),
    )
}

fn resident(data: &Value, key: &str) -> Option<String> {
    data.get("data")?
        .as_array()?
        .iter()
        .find(|m| m["owned_by"] == "allpaka" && m["allpaka_file_key"] == key)?
        .get("id")?
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 200 && !s.chars().any(char::is_control))
        .map(str::to_owned)
}

async fn running(addr: SocketAddr, key: &str) -> Option<String> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()
        .ok()?;
    let mut response = client
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if bytes.len() + chunk.len() > 1024 * 1024 {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    resident(&serde_json::from_slice(&bytes).ok()?, key)
}

pub(crate) async fn action(State(app): State<App>, Json(action): Json<Action>) -> ApiResult<Value> {
    let manager = app
        .ext
        .desktop_models
        .clone()
        .ok_or_else(|| crate::forbidden("Откройте окно Studio"))?;
    let addr = address(&app)?;
    let mut status = blocking(move || snapshot(manager, action, addr)).await?;
    if let Some(key) = status["managed"]["key"].as_str() {
        let id = running(addr, key).await;
        status["managed"]["model"] = json!(id);
    }
    Ok(Json(status))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_http_paths_processes_or_flags() {
        for input in [
            json!({"action":"start","path":"file.gguf","key":"abc"}),
            json!({"action":"start","key":"abc","bind":"0.0.0.0:9000"}),
            json!({"action":"stop","instance":"x","pid":42}),
            json!({"action":"execute","command":"test"}),
        ] {
            assert!(serde_json::from_value::<Action>(input).is_err());
        }
        assert!(select("/tmp/foo.gguf", discovery::Inventory::default()).is_err());
        assert!(Processes::default().stop("unknown").is_err());
    }

    #[test]
    fn running_requires_the_right_file() {
        let data = json!({"data":[{"id":"same","owned_by":"allpaka","allpaka_file_key":"other"},
            {"id":"copied","owned_by":"other","allpaka_file_key":"mine"}]});
        assert_eq!(resident(&data, "mine"), None);
        assert_eq!(resident(&data, "other").as_deref(), Some("same"));
    }
}
