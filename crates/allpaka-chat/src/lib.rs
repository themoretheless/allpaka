mod acp;
mod agent_team;
mod api;
mod automation_seams;
mod background;
mod bookmarks;
mod bundles;
mod cancel;
mod code_search;
mod compact;
mod context;
mod conversation_search;
mod credentials;
mod data_lock;
#[cfg(feature = "desktop-models")]
mod desktop_models;
mod documents;
mod evaluation;
mod experiments;
mod ext;
mod extract;
mod feedback;
mod files;
mod forge;
mod guardrail_policies;
mod harness;
mod harness_library;
mod harness_prompts;
mod harness_refine;
mod harness_scorecard;
mod history;
mod interaction;
mod judge;
mod judge_presets;
mod judge_runs;
mod liveshare;
mod lsp;
mod mcp;
mod memory;
mod memory_extract;
mod mentions;
mod model_evaluators;
mod observability;
mod online_evaluation;
mod online_sources;
mod otel;
mod patch;
mod plan;
mod plugins;
mod progress;
mod prompts;
mod provider;
mod ptc;
mod quality_jobs;
mod rag;
mod remote_worker;
mod repo_map;
mod review_queues;
mod runtime;
mod sandbox;
mod schedule;
mod shell;
mod spill;
mod ssh;
mod state_file;
pub mod storage;
mod strict_json;
mod swarm;
mod swarm_teams;
mod terminal;
mod tools;
mod types;
mod undo;
mod verify;
mod web_tools;
mod webhook;
mod workflow;
mod worktree;

use anyhow::{bail, Context, Result};
use api::*;
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
pub use runtime::flush_saves;
use runtime::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{sync::mpsc, task::JoinHandle};
use types::*;

type SharedSession = Arc<Mutex<Session>>;
type SessionRegistry = Arc<Mutex<HashMap<String, (SharedSession, mpsc::Sender<Action>)>>>;
#[derive(Clone)]
pub(crate) struct App {
    pub(crate) sessions: SessionRegistry,
    pub(crate) background: background::Manager,
    pub(crate) observability: observability::Store,
    pub(crate) evaluation: evaluation::Store,
    pub(crate) memory: memory::Store,
    pub(crate) judge_runs: judge_runs::Manager,
    pub(crate) judges: Arc<tokio::sync::Semaphore>,
    pub(crate) memory_extractions: Arc<tokio::sync::Semaphore>,
    pub(crate) memory_extraction_cancels: memory_extract::Cancels,
    pub(crate) prompts: prompts::Store,
    pub(crate) experiments: experiments::Manager,
    pub(crate) matrix_jobs: experiments::matrix_jobs::Manager,
    pub(crate) feedback: feedback::Store,
    pub(crate) review_queues: review_queues::Store,
    pub(crate) providers: Arc<Mutex<Vec<provider::Provider>>>,
    pub(crate) projects: Arc<Mutex<Vec<context::Project>>>,
    pub(crate) client: reqwest::Client,
    pub(crate) workspace: Arc<PathBuf>,
    pub(crate) data: Arc<PathBuf>,
    pub(crate) origin: String,
    /// Per-launch secret every API mutation must carry in `x-allpaka-token`.
    /// The Studio page receives it embedded in `/`; local tools read it from
    /// `<data>/studio.token` (owner-only). Never passed to child processes.
    pub(crate) api_token: Arc<str>,
    pub(crate) key_mutations: Arc<tokio::sync::Mutex<()>>,
    pub(crate) plugins: plugins::Registry,
    pub(crate) harness_jobs: harness_refine::Manager,
    pub(crate) interactions: interaction::Broker,
    pub(crate) ext: ext::RuntimeExt,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommandExecution {
    Disabled,
    Sandboxed(sandbox::SandboxMode),
    TrustedUnsandboxed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExecutionPolicy {
    pub(crate) commands: CommandExecution,
    pub(crate) external_tools: bool,
    /// Network access for commands and hooks. MCP/RAG remain governed by
    /// `external_tools`, since they do not pass through the OS sandbox.
    pub(crate) allow_network: bool,
    /// Restrict command reads to project roots, harness scripts and system
    /// runtime files instead of allowing the whole host filesystem.
    pub(crate) restrict_read: bool,
}
impl ExecutionPolicy {
    pub(crate) const fn files_only() -> Self {
        Self {
            commands: CommandExecution::Disabled,
            external_tools: false,
            allow_network: false,
            restrict_read: true,
        }
    }
    pub(crate) const fn trusted_unsandboxed() -> Self {
        Self {
            commands: CommandExecution::TrustedUnsandboxed,
            external_tools: true,
            allow_network: true,
            restrict_read: false,
        }
    }
    pub(crate) const fn sandboxed(mode: sandbox::SandboxMode) -> Self {
        Self {
            commands: CommandExecution::Sandboxed(mode),
            external_tools: true,
            allow_network: true,
            restrict_read: false,
        }
    }
    pub(crate) const fn sandboxed_probe(allow_network: bool) -> Self {
        Self {
            commands: CommandExecution::Sandboxed(sandbox::SandboxMode::WorkspaceWrite),
            external_tools: false,
            allow_network,
            restrict_read: true,
        }
    }
}
/// What a headless session runs with instead of the registry: its own
/// project (a probe works on copied roots), an explicit harness and an extra
/// system prompt for a subagent. `nested` turns cannot delegate again.
#[derive(Debug)]
pub(crate) struct Ephemeral {
    pub(crate) project: context::Project,
    pub(crate) harness: Option<harness::Tree>,
    pub(crate) system: Option<String>,
    pub(crate) nested: bool,
    /// Applies to tool schemas and direct calls, and is inherited by subagents.
    pub(crate) policy: ExecutionPolicy,
}
#[derive(Deserialize)]
struct Action {
    #[serde(skip)]
    wake_epoch: Option<u64>,
    #[serde(skip)]
    reply: Option<tokio::sync::oneshot::Sender<std::result::Result<(), String>>>,
    #[serde(default)]
    images: Vec<context::Image>,
    kind: ActionKind,
    #[serde(default)]
    text: String,
    settings: Option<Settings>,
    /// Filled by the handler from `@` mentions in `text`; never client input.
    #[serde(skip)]
    citations: Vec<types::Citation>,
    #[serde(skip)]
    context_budget: Option<types::ContextBudget>,
}
/// The only kinds `POST /api/sessions/:id/actions` accepts. Serde rejects
/// anything else, and the actor must name every variant it does not handle,
/// so a new kind cannot be added to one list and forgotten in another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ActionKind {
    #[serde(skip)]
    BackgroundDone,
    Send,
    SendNow,
    Steer,
    Stop,
    Resume,
    ClearQueue,
    Compact,
    /// Re-run one member of the last Swarm turn and rebuild the synthesis. The
    /// member is named by `text`; nothing about the roster is required to match.
    RetryMember,
    Rename,
    Move,
    /// Restore the file the agent's last write changed, if it is unchanged since.
    Undo,
}
/// A handler failure: an HTTP status and the message sent as `{"error": message}`.
#[derive(Debug)]
pub(crate) struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) message: String,
}

impl axum::response::IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        (self.status, Json(json!({"error": self.message}))).into_response()
    }
}

pub(crate) type ApiResult<T> = std::result::Result<Json<T>, ApiError>;

pub(crate) fn error(status: StatusCode, message: impl ToString) -> ApiError {
    ApiError {
        status,
        message: message.to_string(),
    }
}
pub(crate) fn bad_request(message: impl ToString) -> ApiError {
    error(StatusCode::BAD_REQUEST, message)
}
pub(crate) fn not_found(message: impl ToString) -> ApiError {
    error(StatusCode::NOT_FOUND, message)
}
pub(crate) fn conflict(message: impl ToString) -> ApiError {
    error(StatusCode::CONFLICT, message)
}
pub(crate) fn forbidden(message: impl ToString) -> ApiError {
    error(StatusCode::FORBIDDEN, message)
}
pub(crate) fn unauthorized(message: impl ToString) -> ApiError {
    error(StatusCode::UNAUTHORIZED, message)
}
pub(crate) fn internal(message: impl ToString) -> ApiError {
    error(StatusCode::INTERNAL_SERVER_ERROR, message)
}
/// Run synchronous filesystem work on Tokio's blocking pool so a slow disk
/// does not stall the async worker threads that serve every other request.
///
/// A panic inside `work` is resumed in the caller, exactly as if the work had
/// run inline; the work itself always runs to completion once started.
pub(crate) async fn blocking<T, F>(work: F) -> T
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(work).await {
        Ok(value) => value,
        Err(error) => match error.try_into_panic() {
            Ok(payload) => std::panic::resume_unwind(payload),
            Err(error) => panic!("Blocking task did not complete: {error}"),
        },
    }
}
#[derive(Clone, Debug)]
pub struct StudioOptions {
    pub bind: SocketAddr,
    pub worker_only: bool,
    pub lan: bool,
    pub join: Option<String>,
    pub worker_cert: Option<PathBuf>,
    pub worker_key: Option<PathBuf>,
    pub workspace: PathBuf,
    pub data_dir: Option<PathBuf>,
    pub profile: Option<String>,
    pub headless: bool,
    pub prompt: Option<String>,
    pub dump_config: bool,
    pub acp: bool,
}

impl Default for StudioOptions {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], 8100)),
            worker_only: false,
            lan: false,
            join: None,
            worker_cert: None,
            worker_key: None,
            workspace: PathBuf::from("."),
            data_dir: None,
            profile: None,
            headless: false,
            prompt: None,
            dump_config: false,
            acp: false,
        }
    }
}

pub fn run(bind: SocketAddr, workspace: PathBuf, data_dir: Option<PathBuf>) -> Result<()> {
    run_with_options(StudioOptions {
        bind,
        workspace,
        data_dir,
        ..Default::default()
    })
}

pub fn run_with_options(opts: StudioOptions) -> Result<()> {
    run_service(opts, None)
}

/// Embed the same authenticated Studio API in the desktop process. Only
/// report the bound loopback address after history and routes are ready.
pub struct DesktopWindow {
    pub ready: std::sync::mpsc::Sender<Result<SocketAddr>>,
    pub closed: tokio::sync::oneshot::Receiver<()>,
}

pub fn run_desktop(opts: StudioOptions, window: DesktopWindow) -> Result<()> {
    if opts.worker_only
        || opts.join.is_some()
        || opts.headless
        || opts.prompt.is_some()
        || opts.acp
        || opts.dump_config
    {
        bail!("Desktop Studio needs a local Studio server");
    }
    run_service(opts, Some(window))
}

fn run_service(opts: StudioOptions, desktop: Option<DesktopWindow>) -> Result<()> {
    let non_server = opts.dump_config || opts.acp || opts.headless || opts.prompt.is_some();
    if let Some(invite) = &opts.join {
        if non_server
            || opts.worker_only
            || opts.lan
            || opts.worker_cert.is_some()
            || opts.worker_key.is_some()
        {
            bail!("--join only connects local models to the inviting coordinator");
        }
        return tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?
            .block_on(remote_worker::join(invite));
    }
    if opts.worker_only && non_server {
        bail!("--worker-only requires server mode");
    }
    if !opts.worker_only && (opts.lan || opts.worker_cert.is_some() || opts.worker_key.is_some()) {
        bail!("Worker TLS and LAN discovery require --worker-only");
    }
    if opts.worker_only {
        remote_worker::validate_server(&opts)?;
    } else if !non_server && !opts.bind.ip().is_loopback() {
        bail!("Studio is a local single-user service: bind to a loopback address");
    }
    let workspace = opts
        .workspace
        .canonicalize()
        .context("Workspace does not exist")?;
    if !workspace.is_dir() {
        bail!("Workspace must be a directory");
    }
    let _workspace_lock = data_lock::DataLock::acquire_workspace(&workspace)?;
    let data = opts.data_dir.unwrap_or_else(|| {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        home.join(".allpaka").join("studio")
    });
    std::fs::create_dir_all(&data)?;
    let data = data.canonicalize()?;
    let _data_lock = data_lock::DataLock::acquire(&data)?;
    let result = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let listener = if !non_server {
                Some(tokio::net::TcpListener::bind(opts.bind).await?)
            } else {
                None
            };
            let addr = match &listener {
                Some(l) => l.local_addr()?,
                None => opts.bind,
            };
            let projects_file = data.join("projects.state");
            let projects: Vec<context::Project> = if projects_file.exists() {
                state_file::load_list(&data, "projects", "project", |_| Ok(()))?
            } else {
                vec![context::Project {
                    id: "default".into(),
                    name: "allpaka".into(),
                    roots: vec![context::Root {
                        alias: "workspace".into(),
                        path: workspace.clone(),
                        writable: false,
                        repository: workspace.join(".git").exists(),
                        ssh: None,
                    }],
                    instructions: String::new(),
                }]
            };
            let mut providers=provider::defaults();
            let claude_workspace = provider::load_workspace_id(&data)?;
            for p in &mut providers {
                if p.anthropic && p.workspace_id.is_empty() { p.workspace_id = claude_workspace.clone(); }
            }
            for c in provider::load_custom_providers(&data)? {
                providers.push(provider::custom_to_provider(&c));
            }
            let store=credentials::Store::new(&data);
            for p in &mut providers {
                match store.saved() {
                    Ok(ids)=>p.saved=ids.contains(&p.id),
                    Err(_)=>{p.key_error=Some("Не удалось прочитать индекс сохранённых ключей".into());continue;}
                }
                if p.key.is_empty() && p.saved {
                    match store.load(&credentials::SystemVault,p.id.as_str()) {
                        Ok(Some(key))=>{p.key=key;p.key_source="system".into();},
                        Ok(None)=>p.key_error=Some("Сохранённый ключ не найден в системном хранилище".into()),
                        Err(_)=>p.key_error=Some("Системное хранилище ключей заблокировано или недоступно".into()),
                    }
                }
            }
            let http = provider::client()?;
            let mut plugin_configs = plugins::load(&data)?;
            if plugin_configs.is_empty() {
                plugin_configs = plugins::defaults();
            }
            if let Ok(url) = std::env::var("RAG_MCP_URL") {
                let url = url.trim().to_string();
                if !url.is_empty() && !plugin_configs.iter().any(|p| p.id == "rag") {
                    plugin_configs.push(plugins::PluginConfig {
                        id: "rag".into(),
                        name: "rag-mcp".into(),
                        kind: plugins::PluginKind::Mcp,
                        url,
                        command: None,
                        args: Vec::new(),
                        env: std::collections::BTreeMap::new(),
                        enabled: true,
                        instructions: None,
                        unlocks_tool: None,
                    });
                }
            }
            let plugin_registry = plugins::Registry::default();
            for config in &plugin_configs {
                plugin_registry.write().unwrap_or_else(std::sync::PoisonError::into_inner).insert(
                    config.id.clone(),
                    plugins::PluginState {
                        config: config.clone(),
                        client: None,
                        error: None,
                    },
                );
            }
            if !plugin_configs.is_empty() {
                let _ = plugins::save(&data, &plugin_configs);
            }
            let app = App {
                projects: Arc::new(Mutex::new(projects)),
                sessions: Default::default(),
                background: background::Manager::open(&data)?,
                observability: observability::Store::new(&data)?,
                evaluation: evaluation::Store::new(&data)?,
                memory: memory::Store::new(&data)?,
                judge_runs: judge_runs::Manager::new(&data)?,
                judges: Arc::new(tokio::sync::Semaphore::new(2)),
                memory_extractions: Arc::new(tokio::sync::Semaphore::new(2)),
                memory_extraction_cancels: Default::default(),
                prompts: prompts::Store::new(&data)?,
                experiments: experiments::Manager::new(&data)?,
                matrix_jobs: experiments::matrix_jobs::Manager::new(&data)?,
                feedback: feedback::Store::new(&data)?,
                review_queues: review_queues::Store::new(&data)?,
                providers: Arc::new(Mutex::new(providers)),
                key_mutations:Default::default(),
                client: http,
                workspace: Arc::new(workspace),
                data: Arc::new(data),
                origin: format!("http://{addr}"),
                api_token: Arc::from(ext::random_hex_token(32)),
                plugins: plugin_registry,
                harness_jobs: Default::default(),
                interactions: Default::default(),
                ext: ext::RuntimeExt {
                    #[cfg(feature = "desktop-models")]
                    desktop_models: desktop.as_ref().map(|_| desktop_models::Manager::default()),
                    ..Default::default()
                },
            };
            if opts.worker_only {
                return remote_worker::serve(app, listener.unwrap(), opts.lan, opts.worker_cert, opts.worker_key).await;
            }
            app.judge_runs.recover()?;
            let recovered_traces = app.observability.recover()?;
            let recovered_runs = app.experiments.recover()?;
            app.matrix_jobs.recover()?;
            quality_jobs::recover(&app.data)?;
            harness_refine::recover(&app.data)?;
            if opts.dump_config {
                let profiles = bundles::all_profiles(&app)?;
                let projects_snap = app.projects.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
                let providers_snap: Vec<Value> = app
                    .providers
                    .lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                    .iter()
                    .map(|p| json!({ "id": p.id, "name": p.name, "configured": !p.key.is_empty() }))
                    .collect();
                let summary = json!({
                    "workspace": app.workspace.display().to_string(),
                    "data_dir": app.data.display().to_string(),
                    "profile": opts.profile,
                    "projects": projects_snap,
                    "providers": providers_snap,
                    "profiles": profiles,
                });
                println!("{}", serde_json::to_string_pretty(&summary)?);
                return Ok(());
            }
            for config in &plugin_configs {
                if config.enabled {
                    plugins::spawn_plugin_connect(app.clone(), config.id.clone());
                }
            }
            if opts.acp {
                return acp::run_stdio(app).await;
            }
            if opts.headless || opts.prompt.is_some() {
                let mut settings = ext::default_settings(&app, "default");
                if let Some(pid) = &opts.profile {
                    let prof = bundles::resolve_profile(&app, pid)?;
                    bundles::apply_profile(&prof, &mut settings);
                }
                if let Some(prompt_text) = opts.prompt {
                    let sid = evaluation::new_id();
                    let mut session = Session::new(sid.clone(), settings);
                    session.messages.push(Message::text("user", &prompt_text));
                    save(&app, &session)?;
                    let shared: SharedSession = Arc::new(Mutex::new(session));
                    let trace = app.observability.begin(&sid, "default")?;
                    let mut span = trace.span("turn", "cli.headless", None);
                    let outcome = turn_traced(app.clone(), shared.clone(), None, &trace, span.id()).await;
                    span.finish(if outcome.is_ok() { "completed" } else { "failed" }, &Value::Null);
                    let reply = {
                        let s = shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        let _ = save(&app, &s);
                        s.messages
                            .iter()
                            .rev()
                            .find(|m| m.role == "assistant")
                            .map(|m| m.content.clone())
                            .unwrap_or_default()
                    };
                    if let Err(err) = outcome {
                        bail!("Headless turn failed: {err:#}");
                    }
                    println!("{reply}");
                }
                return Ok(());
            }
            let _quality_worker=quality_jobs::spawn(app.clone());
            let _online_worker = (std::env::var("ALLPAKA_ONLINE_WORKER").as_deref()!=Ok("0")).then(||online_evaluation::spawn_worker(app.data.clone()));
            let _schedule_worker = (std::env::var("ALLPAKA_SCHEDULE_WORKER").as_deref() != Ok("0"))
                .then(|| schedule::spawn_worker(app.clone()));
            if recovered_traces > 0 || recovered_runs > 0 {
                eprintln!("Studio recovered {recovered_traces} interrupted traces and {recovered_runs} interrupted evaluation runs");
            }
            rag::spawn_rag_maintenance(app.clone());
            for entry in std::fs::read_dir(app.data.as_ref())? {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "json") {
                    let data = std::fs::read(&path)?;
                    let mut session: Session =
                        serde_json::from_slice(&data).with_context(|| {
                            format!("Invalid conversation file: {}", path.display())
                        })?;
                    if !valid_id(&session.id) {
                        bail!("Invalid saved session ID");
                    }
                    let old_plan_revision=session.plan_revision;
                    plan::restore(&mut session)?;
                    if session.plan_revision!=old_plan_revision {save(&app,&session)?;}
                    if session.status == SessionStatus::Running {
                        session.status = SessionStatus::Paused;
                        if let Some(message) = session.messages.last_mut() {
                            message.stop_dialogue("Сервер перезапущен");
                        }
                        session.error = Some(
                            "Server restarted. Partial output retained; resume explicitly.".into(),
                        );
                        session.close_pending_tools();
                    }
                    if session.pending_approval.is_some() || session.pending_question.is_some() {
                        interaction::clear_pending_fields(&mut session);
                        let _ = save(&app, &session);
                    }
                    if session.error.as_deref().is_some_and(|e|e == "Provider stopped: length" || e == "Provider stopped: max_tokens") {
                    session.error=None;session.status=SessionStatus::Paused;
                    session.notice=Some("Предыдущий ответ достиг лимита токенов. Увеличьте лимит ответа и нажмите «Продолжить».".into());
                    if let Some(m)=session.messages.last_mut().filter(|m|m.role=="assistant") {m.truncated=true;}
                }
                attach(&app, session);
                }
            }
            api::write_token_file(&app.data, &app.api_token)?;
            let router = routes(app.clone());
            eprintln!(
                "allpaka studio: {}\nWorkspace: {}\nHistory: {}",
                app.origin,
                app.workspace.display(),
                app.data.display()
            );
            let server = axum::serve(listener.unwrap(), router);
            if let Some(window) = desktop {
                window.ready.send(Ok(addr)).map_err(|_| anyhow::anyhow!("Window closed during startup"))?;
                server.with_graceful_shutdown(async move {let _ = window.closed.await;}).await?;
            } else {
                tokio::select! {
                    served = server => served?,
                    code = stop_signal() => {
                        flush_saves();
                        std::process::exit(code);
                    }
                }
            }
            Ok(())
        });
    flush_saves();
    result
}

/// The exit code of the signal that asked the server to stop. Conversations
/// are saved in the background, so dying on the spot would drop the last one.
async fn stop_signal() -> i32 {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            return tokio::select! {
                () = interrupt => 130,
                _ = terminate.recv() => 143,
            };
        }
    }
    interrupt.await;
    130
}
