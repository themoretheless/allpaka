use crate::{attach, context, error, save, types::*, ApiResult, App};
use anyhow::{bail, Context, Result};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Default, Deserialize)]
pub struct Search {
    #[serde(default)]
    q: String,
    project: Option<String>,
    #[serde(default)]
    folder: HistoryFolder,
    sort: Option<String>,
    offset: Option<usize>,
    limit: Option<usize>,
    #[serde(default)]
    bookmarked: bool,
}
pub async fn list(State(app): State<App>, Query(search): Query<Search>) -> ApiResult<Value> {
    crate::blocking(move || {
        if search.q.len() > 1000 {
            return Err(error(StatusCode::BAD_REQUEST, "Search query too long"));
        }
        if search.limit.is_some_and(|l| l > 500) {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "History page limit too large",
            ));
        }
        let query = search.q.to_lowercase();
        let sessions: Vec<_> = app
            .sessions
            .lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|(session, _)| session.clone())
            .collect();
        let mut rows = Vec::new();
        for session in sessions {
            let s = session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if (search.bookmarked && s.bookmarks.is_empty())
                || s.folder != search.folder
                || search
                    .project
                    .as_ref()
                    .is_some_and(|p| p != &s.settings.project_id)
            {
                continue;
            }
            let matched = if query.is_empty() {
                None
            } else {
                s.messages
                    .iter()
                    .find(|m| m.content.to_lowercase().contains(&query))
            };
            let bookmark_match = s
                .bookmarks
                .iter()
                .find(|b| b.label.to_lowercase().contains(&query));
            if !query.is_empty()
                && !s.title.to_lowercase().contains(&query)
                && matched.is_none()
                && bookmark_match.is_none()
            {
                continue;
            }
            rows.push(json!({
                "id": s.id,
                "title": s.title,
                "status": s.status,
                "provider": s.settings.provider,
                "project_id": s.settings.project_id,
                "folder": s.folder,
                "unread": s.unread,
                "bookmarks":s.bookmarks.len(),
                "match_preview": matched.map(|m| m.content.chars().take(160).collect::<String>()).or_else(||if query.is_empty(){None}else{bookmark_match.map(|b|b.label.clone())})
            }));
        }
        match search.sort.as_deref().unwrap_or("recent") {
            "oldest" => rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str())),
            "title" => rows.sort_by_cached_key(|r| r["title"].as_str().unwrap_or("").to_lowercase()),
            "title_desc" => rows.sort_by_cached_key(|r| {
                std::cmp::Reverse(r["title"].as_str().unwrap_or("").to_lowercase())
            }),
            _ => rows.sort_by(|a, b| b["id"].as_str().cmp(&a["id"].as_str())),
        }
        if let Some(limit) = search.limit {
            let offset = search.offset.unwrap_or(0);
            rows = rows.into_iter().skip(offset).take(limit).collect();
        }
        Ok(Json(json!(rows)))
    })
    .await
}
#[derive(Deserialize)]
pub struct Import {
    session: Session,
    project_id: String,
}
fn validate_messages(messages: &[Message]) -> Result<()> {
    if messages.len() > 10000 {
        bail!("Too many messages");
    }
    let mut pending = HashSet::new();
    for m in messages {
        if !["user", "assistant", "tool"].contains(&m.role.as_str()) {
            bail!("Unsupported message role");
        }
        context::validate_images(&m.images, "import")?;
        if m.role != "tool" && !pending.is_empty() {
            bail!("Tool calls must be followed by their results");
        }
        if m.role == "tool" {
            let id = m.tool_call_id.as_ref().context("Tool result has no ID")?;
            if !pending.remove(id) {
                bail!("Orphan or duplicate tool result");
            }
        } else if m.tool_call_id.is_some() {
            bail!("Unexpected tool result ID");
        }
        if !m.tool_calls.is_empty() && m.role != "assistant" {
            bail!("Only assistant messages may call tools");
        }
        for call in &m.tool_calls {
            let id = call["id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .context("Tool call has no ID")?;
            if !pending.insert(id.to_owned()) {
                bail!("Duplicate tool call ID");
            }
            serde_json::from_str::<Value>(
                call["function"]["arguments"]
                    .as_str()
                    .context("Missing tool arguments")?,
            )?;
            if call["function"]["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .is_none()
            {
                bail!("Missing tool name");
            }
        }
    }
    if !pending.is_empty() {
        bail!("Unfinished tool exchange in import");
    }
    Ok(())
}
pub async fn import(State(app): State<App>, Json(input): Json<Import>) -> ApiResult<Value> {
    crate::blocking(move || {
        if !app
            .projects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|p| p.id == input.project_id)
        {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "Unknown destination project",
            ));
        }
        validate_messages(&input.session.messages).map_err(crate::bad_request)?;
        crate::bookmarks::validate(&input.session).map_err(crate::bad_request)?;
        if input.session.title.chars().count() > 100 || input.session.title.trim().is_empty() {
            return Err(error(StatusCode::BAD_REQUEST, "Invalid title"));
        }
        let id = format!(
            "{:x}-{:x}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            std::process::id()
        );
        let mut settings = input.session.settings;
        settings.project_id = input.project_id;
        if settings.model.trim().is_empty() || settings.model.len() > 200 {
            return Err(error(StatusCode::BAD_REQUEST, "Invalid imported model ID"));
        }
        // Imported settings never enable writes, unsafe approvals, or execute queued actions.
        settings.allow_writes = false;
        settings.guardrails = None;
        settings.prepared_guardrails = None;
        settings.mode = Mode::Chat;
        // Only local, explicitly selected teams may supply worker destinations.
        // Never offer an imported origin to the cluster authentication client.
        settings.swarm = Default::default();
        settings.sandbox_mode = crate::sandbox::SandboxMode::ReadOnly;
        settings.approval_policy = crate::sandbox::ApprovalPolicy::Commands;
        settings.permission_preset = None;
        settings.team_mode = false;
        settings.max_steps = settings.max_steps.clamp(1, 50);
        settings.max_output_tokens = settings.max_output_tokens.clamp(
            256,
            if settings.provider == "deepseek"
                && ["deepseek-v4-pro", "deepseek-flash", "deepseek-v4-flash"]
                    .contains(&settings.model.as_str())
            {
                393216
            } else {
                131072
            },
        );
        settings.compact_threshold = settings.compact_threshold.clamp(4096, 1000000);
        if !app
            .providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|p| p.id == settings.provider)
        {
            return Err(error(StatusCode::BAD_REQUEST, "Unknown imported provider"));
        }
        let mut session = Session::new(id.clone(), settings);
        session.title = input.session.title;
        session.messages = input.session.messages;
        session.imported_messages = session.messages.len();
        for message in &mut session.messages {
            if !message.swarm.is_empty() {
                for report in &mut message.swarm {
                    if !report.worker.is_empty() {
                        message.imported_reports = true;
                        report.worker_name = "Удалённый узел · импорт".into();
                        report.worker.clear();
                        report.worker_project.clear();
                    }
                }
            }
        }
        session.bookmarks = input.session.bookmarks;
        session.folder = HistoryFolder::Active;
        // Restore original history; imported summaries are not authoritative replacements.
        session.notice = Some(
            "Импортирована копия. Выбран режим Chat; очередь и разрешения записи не перенесены."
                .into(),
        );
        save(&app, &session).map_err(crate::internal)?;
        attach(&app, session);
        Ok(Json(json!({"id":id})))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str) -> Message {
        Message {
            role: role.into(),
            ..Default::default()
        }
    }

    fn call(id: &str) -> Value {
        json!({
            "id": id,
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"},
        })
    }

    #[test]
    fn an_imported_tool_exchange_must_be_complete_and_paired() {
        let mut assistant = message("assistant");
        assistant.tool_calls = vec![call("a")];
        let mut result = message("tool");
        result.tool_call_id = Some("a".into());
        assert!(validate_messages(&[message("user"), assistant.clone(), result]).is_ok());

        // A call without its result.
        assert!(validate_messages(&[message("user"), assistant.clone()]).is_err());

        // A result for a call that was never made.
        let mut orphan = message("tool");
        orphan.tool_call_id = Some("missing".into());
        assert!(validate_messages(&[orphan]).is_err());

        // Two calls with the same ID.
        let mut duplicate = assistant.clone();
        duplicate.tool_calls = vec![call("a"), call("a")];
        assert!(validate_messages(&[duplicate]).is_err());

        // A tool result naming an unknown message role.
        let mut wrong_role = message("tool");
        wrong_role.tool_call_id = Some("a".into());
        assert!(validate_messages(&[wrong_role]).is_err());
    }

    #[test]
    fn imported_roles_and_tool_arguments_are_validated() {
        assert!(validate_messages(&[message("system")]).is_err());
        assert!(validate_messages(&[message("user"), message("assistant")]).is_ok());

        let mut result_id_on_assistant = message("assistant");
        result_id_on_assistant.tool_call_id = Some("a".into());
        assert!(validate_messages(&[result_id_on_assistant]).is_err());

        let mut malformed = message("assistant");
        malformed.tool_calls = vec![json!({
            "id": "a",
            "type": "function",
            "function": {"name": "lookup", "arguments": "not json"},
        })];
        assert!(validate_messages(&[malformed]).is_err());

        let mut unnamed = message("assistant");
        unnamed.tool_calls = vec![json!({
            "id": "a",
            "type": "function",
            "function": {"name": "", "arguments": "{}"},
        })];
        assert!(validate_messages(&[unnamed]).is_err());

        let mut call_on_user = message("user");
        call_on_user.tool_calls = vec![call("a")];
        assert!(validate_messages(&[call_on_user]).is_err());
    }
}
