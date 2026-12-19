//! Grouped runtime extension managers and shared session/project helpers for harness waves.

use crate::context::{Project, Root};
use crate::lsp::LspManager;
use crate::patch::CheckpointManager;
use crate::runtime::AgentTreeManager;
use crate::terminal::TerminalManager;
use crate::types::{Mode, SwarmConfig, Verbosity};
use crate::{
    attach, bad_request, not_found, save, storage, ApiError, App, Session, Settings, SharedSession,
};
use anyhow::{bail, Context, Result};
use ring::rand::SecureRandom;

/// Generate a cryptographically random hex string of `2 * byte_len` hex characters.
pub(crate) fn random_hex_token(byte_len: usize) -> String {
    let mut buf = vec![0u8; byte_len];
    ring::rand::SystemRandom::new()
        .fill(&mut buf)
        .expect("Studio requires an operating system random number generator");
    let mut hex = String::with_capacity(byte_len * 2);
    for b in buf {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Tracks SHA-256 content hashes of files read/written within each session so
/// external on-disk modifications between read and edit are detected (`StaleFileRead`).
#[derive(Clone, Default)]
pub(crate) struct FileReadTracker {
    seen: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<(String, String), String>>>,
}

impl FileReadTracker {
    fn key(session_id: &str, path: &std::path::Path) -> (String, String) {
        let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        (session_id.to_owned(), canon.to_string_lossy().into_owned())
    }

    pub(crate) fn record_hash(&self, session_id: &str, path: &std::path::Path, bytes: &[u8]) {
        if session_id.is_empty() {
            return;
        }
        let sha = storage::hex_sha256(bytes);
        self.seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(Self::key(session_id, path), sha);
    }

    pub(crate) fn check_fresh(&self, session_id: &str, path: &std::path::Path) -> Result<()> {
        if session_id.is_empty() {
            return Ok(());
        }
        let key = Self::key(session_id, path);
        let expected = self
            .seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned();
        let Some(expected_sha) = expected else {
            return Ok(());
        };
        let Ok(bytes) = storage::read_bounded_bytes(path, 8 * 1024 * 1024) else {
            return Ok(());
        };
        let actual_sha = storage::hex_sha256(&bytes);
        if actual_sha != expected_sha {
            bail!(
                "stale_file_read: `{}` was modified externally since it was last read; call read_file again before editing",
                path.display()
            );
        }
        Ok(())
    }

    pub(crate) fn clear_session(&self, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        self.seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(sid, _), _| sid != session_id);
    }
}

/// Consolidated extension state mounted at `App.ext`.
#[derive(Clone, Default)]
pub(crate) struct RuntimeExt {
    #[cfg(feature = "desktop-models")]
    pub(crate) desktop_models: Option<crate::desktop_models::Manager>,
    pub(crate) connections: crate::remote_worker::Connections,
    pub(crate) checkpoints: CheckpointManager,
    pub(crate) terminals: TerminalManager,
    pub(crate) lsp: LspManager,
    pub(crate) agents: AgentTreeManager,
    pub(crate) file_reads: FileReadTracker,
}

/// Resolve an active or persisted session by ID (rejecting malformed IDs).
pub(crate) fn get_session(app: &App, id: &str) -> std::result::Result<SharedSession, ApiError> {
    if !storage::valid_id(id) {
        return Err(bad_request("Invalid session ID"));
    }
    if let Some((shared, _)) = app
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(id)
    {
        return Ok(shared.clone());
    }
    let path = app.data.join(format!("{id}.json"));
    if path.is_file() {
        let bytes = storage::read_bounded_bytes(&path, 16 * 1024 * 1024)
            .map_err(|_| not_found("Conversation not found"))?;
        let session: Session =
            serde_json::from_slice(&bytes).map_err(|_| not_found("Conversation not found"))?;
        attach(app, session);
        if let Some((shared, _)) = app
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(id)
        {
            return Ok(shared.clone());
        }
    }
    Err(not_found("Conversation not found"))
}

/// Snapshot `(session_id, settings, project)` for a validated `SharedSession`.
pub(crate) fn project_for_session(
    app: &App,
    shared: &SharedSession,
) -> std::result::Result<(String, Settings, Project), ApiError> {
    let (id, settings) = {
        let s = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (s.id.clone(), s.settings.clone())
    };
    let project = app
        .projects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|p| p.id == settings.project_id)
        .cloned()
        .ok_or_else(|| bad_request("Project not found"))?;
    Ok((id, settings, project))
}

/// Resolve `path` against `project`: tries explicit `alias/...` prefix first, and falls back to
/// the sole root for single-root projects while still enforcing `write => root.writable`.
pub(crate) fn resolve_project_root<'a>(
    project: &'a Project,
    path: &str,
    write: bool,
) -> Result<(&'a Root, String)> {
    let trimmed = path.trim();
    if trimmed.is_empty() || trimmed == "." {
        let root = project.roots.first().context("No project root available")?;
        if write && !root.writable {
            bail!("This context folder is read-only");
        }
        return Ok((root, ".".into()));
    }
    let (head, rest) = trimmed.split_once('/').unwrap_or((trimmed, "."));
    if let Some(root) = project.roots.iter().find(|r| r.alias == head) {
        if write && !root.writable {
            bail!("This context folder is read-only");
        }
        return Ok((root, rest.into()));
    }
    if project.roots.len() == 1 {
        let root = &project.roots[0];
        if write && !root.writable {
            bail!("This context folder is read-only");
        }
        return Ok((root, trimmed.into()));
    }
    bail!("Use context-alias/relative-path; list context roots with path '.'")
}

pub(crate) fn default_settings(app: &App, project_id: &str) -> Settings {
    let provider = {
        let ps = app
            .providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ps.iter()
            .find(|p| !p.key.is_empty())
            .or_else(|| ps.first())
            .map(|p| p.id.clone())
            .unwrap_or_else(|| "openai".into())
    };
    let model = match provider.as_str() {
        "deepseek" => "deepseek-chat",
        "anthropic" => "claude-sonnet-4-5",
        _ => "gpt-4o-mini",
    }
    .to_owned();
    Settings {
        prepared_guardrails: None,
        guardrails: None,
        verbosity: Verbosity::Normal,
        project_id: project_id.to_owned(),
        provider,
        model,
        mode: Mode::Auto,
        max_steps: 12,
        max_output_tokens: 8192,
        allow_writes: false,
        swarm: SwarmConfig::default(),
        auto_compact: true,
        compact_threshold: 24_000,
        json_mode: false,
        reasoning_effort: None,
        sandbox_mode: crate::sandbox::SandboxMode::default(),
        approval_policy: crate::sandbox::ApprovalPolicy::default(),
        permission_preset: None,
        team_mode: false,
        budget: crate::types::Budget::default(),
        fallbacks: Vec::new(),
        mcp_on_demand: false,
        allow_cross_session_messaging: false,
        todo_reminder_interval: None,
        subagent_provider: None,
        subagent_model: None,
        auto_repo_map: false,
        auto_verify: false,
        verify_commands: Vec::new(),
        micro_compact: false,
        editor_provider: None,
        editor_model: None,
    }
}

/// Webhook and scheduled sessions run without a user watching: they get an
/// OS-sandboxed read-only workspace unless an explicitly selected profile
/// chose its own sandbox mode.
pub(crate) fn harden_unattended(settings: &mut Settings, profile_applied: bool) {
    if !profile_applied {
        settings.sandbox_mode = crate::sandbox::SandboxMode::ReadOnly;
        settings.allow_writes = false;
    }
}

pub(crate) fn spawn_scheduled_session(
    app: &App,
    title: String,
    settings: Settings,
    prompt: String,
) -> Result<String> {
    let id = crate::evaluation::new_id();
    let mut session = Session::new(id.clone(), settings.clone());
    session.title = title;
    session.scheduled_origin = true;
    save(app, &session)?;
    attach(app, session);
    let tx = app
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&id)
        .map(|(_, tx)| tx.clone())
        .context("Failed to locate attached scheduled session actor")?;
    tx.try_send(crate::Action {
        wake_epoch: None,
        reply: None,
        images: Vec::new(),
        kind: crate::ActionKind::Send,
        text: prompt,
        settings: Some(settings),
        citations: Vec::new(),
        context_budget: None,
    })
    .map_err(|_| anyhow::anyhow!("Failed to enqueue prompt on scheduled session"))?;
    Ok(id)
}

pub(crate) fn workspace_session_schemas(allow_send: bool) -> Vec<serde_json::Value> {
    use serde_json::json;
    let mut schemas = vec![
        json!({
            "type": "function",
            "function": {
                "name": "list_workspaces",
                "description": "List registered Studio workspaces (projects) and their root aliases.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "list_sessions",
                "description": "List active Studio conversation sessions (metadata only: id, title, project_id, status, unread, message_count).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "project_id": { "type": "string", "description": "Optional project filter" }
                    },
                    "additionalProperties": false
                }
            }
        }),
    ];
    if allow_send {
        schemas.push(json!({
            "type": "function",
            "function": {
                "name": "send_session_message",
                "description": "Send a user message into another active Studio session (opt-in cross-session messaging).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": { "type": "string", "description": "Target active session ID" },
                        "message": { "type": "string", "description": "Message text to queue for the target session" }
                    },
                    "required": ["session_id", "message"],
                    "additionalProperties": false
                }
            }
        }));
    }
    schemas
}

pub(crate) async fn execute_workspace_session_tool(
    app: &App,
    current_session_id: &str,
    allow_send: bool,
    name: &str,
    args: &serde_json::Value,
) -> Result<serde_json::Value> {
    use serde_json::json;
    match name {
        "list_workspaces" => {
            let projects = app
                .projects
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let list: Vec<_> = projects
                .into_iter()
                .map(|p| {
                    json!({
                        "id": p.id,
                        "name": p.name,
                        "roots": p.roots.into_iter().map(|r| json!({
                            "alias": r.alias,
                            "writable": r.writable,
                            "repository": r.repository,
                        })).collect::<Vec<_>>(),
                    })
                })
                .collect();
            Ok(json!({ "workspaces": list }))
        }
        "list_sessions" => {
            let filter_project = args
                .get("project_id")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let sessions: Vec<_> = app
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .values()
                .map(|(s, _)| s.clone())
                .collect();
            let mut rows = Vec::new();
            for shared in sessions {
                let s = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if s.ephemeral.is_some() || s.folder != crate::types::HistoryFolder::Active {
                    continue;
                }
                if filter_project.is_some_and(|p| p != s.settings.project_id) {
                    continue;
                }
                rows.push(json!({
                    "id": s.id,
                    "title": s.title,
                    "project_id": s.settings.project_id,
                    "status": s.status,
                    "unread": s.unread,
                    "message_count": s.messages.len(),
                }));
            }
            rows.sort_by(|a, b| b["id"].as_str().cmp(&a["id"].as_str()));
            Ok(json!({ "sessions": rows }))
        }
        "send_session_message" => {
            if !allow_send {
                bail!("Cross-session messaging is disabled in session settings");
            }
            let target_id = args["session_id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("Missing `session_id`")?;
            if target_id == current_session_id {
                bail!("Cannot send a cross-session message to the current session");
            }
            let message = args["message"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("Missing `message`")?;
            if message.len() > 24_000 {
                bail!("Cross-session message must be <= 24000 bytes");
            }
            let (target_shared, tx) = {
                let reg = app
                    .sessions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                reg.get(target_id)
                    .cloned()
                    .with_context(|| format!("Target session `{target_id}` not found"))?
            };
            let target_settings = {
                let ts = target_shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if ts.ephemeral.is_some() || ts.folder != crate::types::HistoryFolder::Active {
                    bail!("Target session `{target_id}` is not active");
                }
                ts.settings.clone()
            };
            tx.send(crate::Action {
                wake_epoch: None,
                reply: None,
                images: Vec::new(),
                kind: crate::ActionKind::Send,
                text: message.to_owned(),
                settings: Some(target_settings),
                citations: Vec::new(),
                context_budget: None,
            })
            .await
            .map_err(|_| anyhow::anyhow!("Target session `{target_id}` is closed"))?;
            Ok(json!({
                "sent": true,
                "target_session_id": target_id,
            }))
        }
        other => bail!("Unsupported workspace/session tool `{other}`"),
    }
}

#[cfg(test)]
pub(crate) fn test_app(
    data: &std::path::Path,
    workspace: &std::path::Path,
    projects: Vec<Project>,
) -> App {
    std::fs::create_dir_all(data).unwrap();
    std::fs::create_dir_all(workspace).unwrap();
    let data = data.canonicalize().unwrap();
    let workspace = workspace.canonicalize().unwrap();
    App {
        projects: std::sync::Arc::new(std::sync::Mutex::new(projects)),
        sessions: Default::default(),
        background: Default::default(),
        observability: crate::observability::Store::new(&data).unwrap(),
        feedback: crate::feedback::Store::new(&data).unwrap(),
        review_queues: crate::review_queues::Store::new(&data).unwrap(),
        evaluation: crate::evaluation::Store::new(&data).unwrap(),
        memory: crate::memory::Store::new(&data).unwrap(),
        judge_runs: crate::judge_runs::Manager::new(&data).unwrap(),
        judges: std::sync::Arc::new(tokio::sync::Semaphore::new(2)),
        memory_extractions: std::sync::Arc::new(tokio::sync::Semaphore::new(2)),
        memory_extraction_cancels: Default::default(),
        prompts: crate::prompts::Store::new(&data).unwrap(),
        experiments: crate::experiments::Manager::new(&data).unwrap(),
        matrix_jobs: crate::experiments::matrix_jobs::Manager::new(&data).unwrap(),
        providers: Default::default(),
        key_mutations: Default::default(),
        client: crate::provider::client().unwrap(),
        workspace: std::sync::Arc::new(workspace),
        data: std::sync::Arc::new(data),
        origin: "http://127.0.0.1:0".into(),
        api_token: std::sync::Arc::from("test-token"),
        plugins: Default::default(),
        harness_jobs: Default::default(),
        interactions: Default::default(),
        ext: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State;
    use axum::Json;
    use serde_json::json;

    #[tokio::test]
    async fn workspace_session_tools_list_without_exposing_contents_and_gate_cross_send() {
        let root = std::env::temp_dir().join(format!("allpaka-ext-test-{}", storage::now_ms()));
        let ws = root.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let project = Project {
            id: "default".into(),
            name: "Demo".into(),
            roots: vec![Root {
                alias: "workspace".into(),
                path: ws.canonicalize().unwrap(),
                writable: true,
                repository: false,
                ssh: None,
            }],
            instructions: String::new(),
        };
        let app = test_app(&root.join("data"), &ws, vec![project]);
        let s1 = Session::new("s1".into(), default_settings(&app, "default"));
        let mut s2 = Session::new("s2".into(), default_settings(&app, "default"));
        s2.unread = true;
        crate::attach(&app, s1);
        crate::attach(&app, s2);

        let workspaces =
            execute_workspace_session_tool(&app, "s1", false, "list_workspaces", &json!({}))
                .await
                .unwrap();
        assert_eq!(workspaces["workspaces"][0]["id"], "default");

        let sessions =
            execute_workspace_session_tool(&app, "s1", false, "list_sessions", &json!({}))
                .await
                .unwrap();
        assert_eq!(sessions["sessions"].as_array().unwrap().len(), 2);

        let blocked = execute_workspace_session_tool(
            &app,
            "s1",
            false,
            "send_session_message",
            &json!({"session_id": "s2", "message": "hi"}),
        )
        .await;
        assert!(blocked.is_err());

        let self_send = execute_workspace_session_tool(
            &app,
            "s1",
            true,
            "send_session_message",
            &json!({"session_id": "s1", "message": "hi"}),
        )
        .await;
        assert!(self_send.is_err());

        let sent = execute_workspace_session_tool(
            &app,
            "s1",
            true,
            "send_session_message",
            &json!({"session_id": "s2", "message": "hello from s1"}),
        )
        .await
        .unwrap();
        assert_eq!(sent["sent"], true);

        let branch_res = crate::branch_session(
            State(app.clone()),
            axum::extract::Path("s1".into()),
            Json(crate::BranchRequest {
                message_count: 0,
                source: Some("timeline".into()),
            }),
        )
        .await
        .unwrap()
        .0;
        let bid = branch_res["id"].as_str().unwrap().to_owned();
        let b_sess = get_session(&app, &bid).unwrap();
        assert_eq!(
            b_sess
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .parent
                .as_ref()
                .unwrap()
                .source
                .as_deref(),
            Some("timeline")
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
