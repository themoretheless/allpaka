//! Outbound connection owned by a local Studio window. This module never
//! exposes an inbound Studio listener, project data, or provider credentials.
use super::*;
use crate::{bad_request, conflict, forbidden, ApiError};
use std::{collections::VecDeque, time::Instant};
use tokio::sync::watch;

#[derive(Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Connecting,
    Verify,
    Waiting,
    Ready,
    Closed,
    Failed,
}

#[derive(Serialize)]
struct Entry {
    id: u64,
    agent: String,
    model: String,
    stage: String,
    prompt: String,
    status: &'static str,
    content: String,
    tokens: Option<u64>,
    elapsed_ms: u64,
}

#[derive(Serialize)]
struct View {
    address: SocketAddr,
    model: String,
    phase: Phase,
    code: Option<String>,
    error: Option<String>,
    calls: u64,
    agents: Vec<String>,
    jobs: VecDeque<Entry>,
}

/// Each connection has its own gate and in-memory history. It is impossible
/// for an old task to publish an update to a newly connected computer.
#[derive(Clone)]
pub(super) struct Activity {
    view: Arc<Mutex<View>>,
    gate: watch::Sender<Phase>,
}
impl Activity {
    fn new(address: SocketAddr, model: String) -> Self {
        let (gate, _) = watch::channel(Phase::Connecting);
        Self {
            view: Arc::new(Mutex::new(View {
                address,
                model,
                phase: Phase::Connecting,
                code: None,
                error: None,
                calls: 0,
                agents: Vec::new(),
                jobs: VecDeque::new(),
            })),
            gate,
        }
    }
    pub(super) fn show_code(&self, code: String) {
        let mut view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if view.phase == Phase::Connecting {
            view.code = Some(code);
            view.phase = Phase::Verify;
            self.gate.send_replace(Phase::Verify);
        }
    }
    fn confirm(&self, code: &str) -> Result<(), ApiError> {
        let mut view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if view.phase != Phase::Verify || view.code.as_deref() != Some(code) {
            return Err(bad_request("Проверьте код активного подключения"));
        }
        view.phase = Phase::Waiting;
        self.gate.send_replace(Phase::Waiting);
        Ok(())
    }
    fn close(&self, error: Option<String>) {
        let mut view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(view.phase, Phase::Closed | Phase::Failed) {
            return;
        }
        view.phase = if error.is_some() {
            Phase::Failed
        } else {
            Phase::Closed
        };
        view.error = error;
        view.code = None;
        for job in &mut view.jobs {
            if job.status == "running" {
                job.status = "cancelled";
            }
        }
        self.gate.send_replace(view.phase);
    }
    pub(super) fn start(&self, task: &Task) -> Job {
        let mut view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        view.calls += 1;
        let id = view.calls;
        view.jobs.push_front(Entry {
            id,
            agent: crate::swarm::clip(&task.agent, 180),
            model: task.settings.model.clone(),
            stage: crate::swarm::clip(&task.phase, 32),
            prompt: crate::swarm::clip(&task.prompt, 6_000),
            status: "running",
            content: String::new(),
            tokens: None,
            elapsed_ms: 0,
        });
        // Keep active steps visible even if other agents complete rapidly.
        if view.jobs.len() > 32 {
            if let Some(i) = view.jobs.iter().rposition(|job| job.status != "running") {
                view.jobs.remove(i);
            }
        }
        Job {
            start: Instant::now(),
            id,
            view: self.view.clone(),
        }
    }
}
pub(super) struct Job {
    start: Instant,
    id: u64,
    view: Arc<Mutex<View>>,
}
impl Job {
    pub(super) fn append(&mut self, delta: &str) {
        if !delta.is_empty() {
            self.change(|job| {
                if job.content.len() < 3000 {
                    job.content.push_str(delta);
                    if job.content.len() > 3000 {
                        job.content = crate::swarm::clip(&job.content, 3000);
                    }
                }
            });
        }
    }
    fn change(&mut self, edit: impl FnOnce(&mut Entry)) {
        let mut view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(job) = view
            .jobs
            .iter_mut()
            .find(|j| j.id == self.id && j.status == "running")
        {
            job.elapsed_ms = self.start.elapsed().as_millis() as u64;
            edit(job)
        }
    }
    pub(super) fn finish(&mut self, message: &Message, usage: &Value) {
        self.change(|job| {
            job.status = if message.truncated
                || message.content.len() > 24_000
                || !message.tool_calls.is_empty()
            {
                "truncated"
            } else {
                "done"
            };
            job.tokens = usage["total_tokens"].as_u64();
            job.content = crate::swarm::clip(&message.content, 3000);
        });
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        self.change(|job| job.status = "error");
    }
}

pub(super) struct Outgoing {
    activity: Activity,
    abort: AbortHandle,
}
impl Drop for Outgoing {
    fn drop(&mut self) {
        self.activity.close(None);
        self.abort.abort();
    }
}

pub(super) async fn approve(State(local): State<LocalModel>) -> StatusCode {
    let Some(activity) = local.activity else {
        return StatusCode::NOT_FOUND;
    };
    let mut gate = activity.gate.subscribe();
    let ok = timeout(
        WINDOW,
        gate.wait_for(|p| matches!(p, Phase::Waiting | Phase::Closed | Phase::Failed)),
    )
    .await
    .is_ok();
    let mut view = activity
        .view
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !ok || view.phase != Phase::Waiting {
        return StatusCode::FORBIDDEN;
    }
    view.phase = Phase::Ready;
    view.code = None;
    activity.gate.send_replace(Phase::Ready);
    StatusCode::NO_CONTENT
}
pub(super) fn require_approval(local: &LocalModel) -> Result<(), ApiError> {
    if local.activity.as_ref().is_some_and(|a| {
        a.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .phase
            != Phase::Ready
    }) {
        return Err(forbidden("Подтвердите подключение на обоих компьютерах"));
    }
    Ok(())
}

/// Publish only this client's labels after an explicit team selection. There
/// is no generation, task, system prompt, role or other computer in this RPC.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Agents {
    model: String,
    labels: Vec<String>,
}

impl Agents {
    fn validate(&self) -> Result<(), ApiError> {
        if self.labels.len() > 6
            || self.model.is_empty()
            || self.model.len() > 200
            || self.model.chars().any(char::is_control)
            || self.labels.iter().any(|label| {
                label.trim().is_empty()
                    || label.chars().count() > 60
                    || label.chars().any(char::is_control)
            })
        {
            return Err(bad_request("Проверьте имена агентов и модель"));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Assignment {
    worker: String,
    agents: Agents,
}

pub(crate) async fn notify_agents(
    State(app): State<App>,
    Json(input): Json<Assignment>,
) -> ApiResult<Value> {
    input.agents.validate()?;
    let endpoint = super::super::validate_url(&input.worker).map_err(bad_request)?;
    if !is_link(&endpoint) {
        return Err(bad_request("Выберите подключённый клиент Studio"));
    }
    let data = serde_json::to_vec(&input.agents).map_err(crate::internal)?;
    let response = app
        .ext
        .connections
        .request(&endpoint, AGENTS, data, 5)
        .await
        .map_err(bad_request)?;
    Ok(Json(json!({"ok":response["ok"]==true})))
}

pub(super) async fn assign(
    State(local): State<LocalModel>,
    Json(agents): Json<Agents>,
) -> ApiResult<Value> {
    require_approval(&local)?;
    agents.validate()?;
    let Some(activity) = local.activity else {
        return Err(bad_request("Нет активного окна"));
    };
    let mut view = activity
        .view
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if agents.model != view.model {
        return Err(bad_request("Подключена другая модель"));
    }
    view.agents = agents.labels;
    Ok(Json(json!({"ok":true})))
}
pub(super) async fn disconnected(activity: Option<&Activity>) {
    let Some(activity) = activity else {
        return std::future::pending().await;
    };
    let mut gate = activity.gate.subscribe();
    let _ = gate
        .wait_for(|p| matches!(p, Phase::Closed | Phase::Failed))
        .await;
}

const PROFILE: &str = "studio-client";

/// Only a preferred local endpoint and model. Invitations, confirmations,
/// requests and the identity of the coordinator never enter this file.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Profile {
    port: u16,
    model: String,
}

impl Profile {
    fn validate(&self) -> Result<()> {
        if self.port == 0
            || self.model.trim().is_empty()
            || self.model.len() > 200
            || self.model.chars().any(char::is_control)
        {
            bail!("Проверьте порт и имя модели");
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum RequestAction {
    Profile,
    SaveProfile {
        profile: Option<Profile>,
    },
    Models {
        port: Option<u16>,
    },
    Connect {
        invitation: String,
        port: Option<u16>,
        model: String,
    },
    Confirm {
        code: String,
    },
    Disconnect,
}

fn provider_for(app: &App, port: Option<u16>) -> Result<LocalModel> {
    let mut p = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|p| p.id == "local")
        .cloned()
        .context("Missing local provider")?;
    if let Some(port) = port {
        if port == 0 {
            bail!("Укажите порт локального сервера моделей");
        }
        if reqwest::Url::parse(&p.base)?.port_or_known_default() != Some(port) {
            if !p.key.is_empty() {
                bail!("Настройте ALLPAKA_LOCAL_BASE_URL для сервера с ключом");
            }
            p.base = format!("http://127.0.0.1:{port}/v1");
        }
    }
    LocalModel::with_provider(p)
}
async fn models(local: &LocalModel) -> Result<Vec<String>, ApiError> {
    local.models().await.map_err(|_| {
        bad_request("Локальный сервер моделей не отвечает. Проверьте порт и запуск модели.")
    })
}

pub(crate) async fn client_action(
    State(app): State<App>,
    Json(action): Json<RequestAction>,
) -> ApiResult<Value> {
    match action {
        RequestAction::Profile => {
            let mut list = crate::blocking(move || {
                crate::state_file::load_list(
                    &app.data,
                    PROFILE,
                    "client profile",
                    Profile::validate,
                )
            })
            .await
            .map_err(crate::internal)?;
            return Ok(Json(json!({"profile":list.pop()})));
        }
        RequestAction::SaveProfile { profile } => {
            if let Some(ref p) = profile {
                p.validate().map_err(bad_request)?;
                let local = provider_for(&app, Some(p.port)).map_err(bad_request)?;
                if !models(&local).await?.contains(&p.model) {
                    return Err(bad_request("Выберите запущенную локальную модель"));
                }
            }
            return crate::blocking(move || {
                crate::state_file::save_list(&app.data, PROFILE, profile.as_slice())
                    .map_err(crate::internal)?;
                Ok(Json(json!({"profile":profile})))
            })
            .await;
        }
        RequestAction::Models { port } => {
            let local = provider_for(&app, port).map_err(bad_request)?;
            return Ok(Json(json!({"models":models(&local).await?})));
        }
        RequestAction::Connect {
            invitation,
            port,
            model,
        } => {
            let invitation = invitation.trim().to_owned();
            let address = parse_invitation(&invitation).map_err(bad_request)?.0;
            let mut local = provider_for(&app, port).map_err(bad_request)?;
            if !models(&local).await?.contains(&model) {
                return Err(bad_request("Выберите запущенную локальную модель"));
            }
            let mut registry = app
                .ext
                .connections
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if registry
                .outgoing
                .as_ref()
                .is_some_and(|c| !c.abort.is_finished())
            {
                return Err(conflict("Сначала отключитесь от текущего координатора"));
            }
            let activity = Activity::new(address, model.clone());
            local.selected = Some(model);
            local.activity = Some(activity.clone());
            let signal = activity.clone();
            let abort = tokio::spawn(async move {
                let result = connect(&invitation, local, 1).await;
                signal.close(
                    result
                        .err()
                        .map(|e| crate::swarm::clip(&format!("{e:#}"), 300)),
                );
            })
            .abort_handle();
            registry.outgoing = Some(Outgoing { activity, abort });
        }
        RequestAction::Confirm { code } => {
            let registry = app
                .ext
                .connections
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            registry
                .outgoing
                .as_ref()
                .ok_or_else(|| bad_request("Нет подключения"))?
                .activity
                .confirm(&code)?;
        }
        RequestAction::Disconnect => {
            app.ext
                .connections
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .outgoing
                .take();
        }
    }
    Ok(snapshot(&app))
}

fn snapshot(app: &App) -> Json<Value> {
    let port = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|p| p.id == "local")
        .and_then(|p| reqwest::Url::parse(&p.base).ok())
        .and_then(|u| u.port_or_known_default());
    let registry = app
        .ext
        .connections
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let current = registry.outgoing.as_ref().map(|c| {
        json!(&*c
            .activity
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner))
    });
    #[cfg(feature = "desktop-models")]
    let desktop = app.ext.desktop_models.is_some();
    #[cfg(not(feature = "desktop-models"))]
    let desktop = false;
    Json(
        json!({"connection":current,"port":port,"name":super::discovery::hostname(),"desktop_models":desktop}),
    )
}
pub(crate) async fn client_status(State(app): State<App>) -> Json<Value> {
    snapshot(&app)
}
