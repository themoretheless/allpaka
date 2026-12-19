//! Deterministic, privacy-safe engineering scorecards for sessions and projects (`H7`).
//!
//! Aggregates tool success rates, structured error histograms, checkpoint/undo counts,
//! verification status, micro-compaction savings, and model routing attribution
//! (Architect vs Editor) without invoking any LLM or leaking message contents.

use crate::ext::{get_session, project_for_session};
use crate::{compact, internal, ApiResult, App, Session};
use axum::{
    extract::{Path as AxumPath, State},
    Json,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn compute_session_scorecard(app: &App, session: &Session) -> Value {
    let turns = session.messages.iter().filter(|m| m.role == "user").count();

    let mut tool_calls_total = 0usize;
    let mut tool_calls_failed = 0usize;
    let mut error_codes: BTreeMap<String, usize> = BTreeMap::new();
    for m in &session.messages {
        if m.role != "tool" {
            continue;
        }
        tool_calls_total += 1;
        if let Ok(v) = serde_json::from_str::<Value>(&m.content) {
            if let Some(code) = v.get("error_code").and_then(Value::as_str) {
                tool_calls_failed += 1;
                *error_codes.entry(code.to_owned()).or_default() += 1;
            } else if v.get("error").is_some() {
                tool_calls_failed += 1;
                *error_codes.entry("E_TOOL_ERROR".to_owned()).or_default() += 1;
            }
        }
    }
    let tool_success_rate = if tool_calls_total == 0 {
        1.0
    } else {
        (tool_calls_total - tool_calls_failed) as f64 / tool_calls_total as f64
    };

    let checkpoints = app
        .ext
        .checkpoints
        .list(&app.data, &session.id)
        .unwrap_or_default();
    let checkpoints_count = checkpoints.len();
    let reverted_checkpoints = checkpoints.iter().filter(|c| c.reverted).count();
    let mut edited_files = BTreeSet::new();
    for cp in &checkpoints {
        if !cp.reverted {
            for f in &cp.files {
                edited_files.insert(f.clone());
            }
        }
    }
    for fcp in &session.file_checkpoints {
        edited_files.insert(fcp.path.clone());
    }

    let (_, micro) = compact::history_for_model(session);
    let trace_stats = app
        .observability
        .scorecard_span_stats(Some(&session.id), None)
        .unwrap_or_else(|_| json!({"trace_count": 0, "model_breakdown": []}));

    let verification = session.last_verification.as_ref().map(|v| {
        json!({
            "ok": v.ok,
            "stack": v.stack,
            "profile": v.profile,
            "diagnostics_count": v.diagnostics_count,
            "ran_at_ms": v.ran_at_ms,
        })
    });

    // Transparent 0..=100 engineering health score
    let mut health_score: i64 = 100;
    if tool_calls_total > 0 {
        let penalty = ((tool_calls_failed as f64 / tool_calls_total as f64) * 35.0).round() as i64;
        health_score -= penalty;
    }
    if reverted_checkpoints > 0 {
        health_score -= (reverted_checkpoints as i64 * 4).min(12);
    }
    if let Some(ref ver) = session.last_verification {
        if !ver.ok {
            health_score -= 25;
        }
    }
    if session.error.is_some() {
        health_score -= 15;
    }
    let health_score = health_score.clamp(0, 100);

    json!({
        "scope": "session",
        "session_id": session.id,
        "project_id": session.settings.project_id,
        "turns": turns,
        "tool_calls_total": tool_calls_total,
        "tool_calls_failed": tool_calls_failed,
        "tool_success_rate": tool_success_rate,
        "error_codes": error_codes,
        "checkpoints_count": checkpoints_count,
        "reverted_checkpoints": reverted_checkpoints,
        "edited_files_count": edited_files.len(),
        "last_verification": verification,
        "micro_compacted_saved_tokens": micro.saved_tokens,
        "usage_total": session.usage_total,
        "trace_count": trace_stats["trace_count"],
        "model_breakdown": trace_stats["model_breakdown"],
        "health_score": health_score,
    })
}

pub(crate) async fn session_api(
    State(app): State<App>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Value> {
    let shared = get_session(&app, &id)?;
    let _ = project_for_session(&app, &shared)?;
    let session = shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    crate::blocking(move || Ok::<_, anyhow::Error>(compute_session_scorecard(&app, &session)))
        .await
        .map(Json)
        .map_err(internal)
}

pub(crate) async fn project_api(
    State(app): State<App>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Value> {
    let exists = app
        .projects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|p| p.id == id);
    if !exists {
        return Err(crate::not_found("Project not found"));
    }
    let sessions: Vec<Session> = app
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .values()
        .filter_map(|(shared, _)| {
            let s = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (s.settings.project_id == id).then(|| s.clone())
        })
        .collect();
    crate::blocking(move || -> anyhow::Result<Value> {
        let trace_stats = app.observability.scorecard_span_stats(None, Some(&id))?;
        let tool_total = trace_stats["tool_spans_total"].as_u64().unwrap_or(0);
        let tool_failed = trace_stats["tool_spans_failed"].as_u64().unwrap_or(0);
        let tool_success_rate = if tool_total == 0 {
            1.0
        } else {
            (tool_total - tool_failed) as f64 / tool_total as f64
        };
        let verified_ok = sessions
            .iter()
            .filter(|s| s.last_verification.as_ref().is_some_and(|v| v.ok))
            .count();
        let verified_failed = sessions
            .iter()
            .filter(|s| s.last_verification.as_ref().is_some_and(|v| !v.ok))
            .count();
        let health_score = if tool_total == 0 && verified_failed == 0 {
            100
        } else {
            let fail_pen = if tool_total > 0 {
                ((tool_failed as f64 / tool_total as f64) * 40.0).round() as i64
            } else {
                0
            };
            let ver_pen = (verified_failed as i64 * 15).min(30);
            (100 - fail_pen - ver_pen).clamp(0, 100)
        };
        Ok(json!({
            "scope": "project",
            "project_id": id,
            "active_sessions": sessions.len(),
            "trace_count": trace_stats["trace_count"],
            "tool_calls_total": tool_total,
            "tool_calls_failed": tool_failed,
            "tool_success_rate": tool_success_rate,
            "verified_sessions_ok": verified_ok,
            "verified_sessions_failed": verified_failed,
            "model_breakdown": trace_stats["model_breakdown"],
            "health_score": health_score,
        }))
    })
    .await
    .map(Json)
    .map_err(internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness_refine::tests::{auto_settings, fixture, say};

    #[tokio::test]
    async fn session_scorecard_aggregates_metrics_without_leaking_messages() {
        let f = fixture(|_| say("ok")).await;
        let mut settings = auto_settings();
        settings.micro_compact = true;
        let mut s = Session::new("ses-score".into(), settings);
        s.messages.push(crate::types::Message::text(
            "user",
            "TOP_SECRET_PROMPT_DO_NOT_LEAK",
        ));
        s.messages.push(crate::types::Message {
            role: "tool".into(),
            content: r#"{"written":"a.rs"}"#.into(),
            ..Default::default()
        });
        s.messages.push(crate::types::Message {
            role: "tool".into(),
            content: r#"{"error":"boom","error_code":"E_TIMEOUT"}"#.into(),
            ..Default::default()
        });
        let card = compute_session_scorecard(&f.app, &s);
        let serialized = card.to_string();
        assert!(!serialized.contains("TOP_SECRET_PROMPT_DO_NOT_LEAK"));
        assert_eq!(card["turns"], 1);
        assert_eq!(card["tool_calls_total"], 2);
        assert_eq!(card["tool_calls_failed"], 1);
        assert_eq!(card["error_codes"]["E_TIMEOUT"], 1);
        assert!(card["health_score"].as_i64().unwrap() < 100);
        f.server.abort();
        let _ = std::fs::remove_dir_all(&f.root);
    }
}
