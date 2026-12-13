//! The HTTP surface: every route of the Studio API in one table, and the
//! guard middleware in front of it.

use crate::*;

pub(crate) fn routes(app: App) -> Router {
    let router = Router::new();
    #[cfg(feature = "desktop-models")]
    let router = if app.ext.desktop_models.is_some() {
        router.route("/api/desktop/models", post(desktop_models::action))
    } else {
        router
    };
    router
        .route(
            "/",
            get(|State(app): State<App>| async move {
                Html(include_str!("../../web/index.html").replacen(
                    "<head>",
                    &format!(
                        "<head>\n  <meta name=\"allpaka-token\" content=\"{}\">",
                        app.api_token
                    ),
                    1,
                ))
            }),
        )
        .route(
            "/app.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/app.js"),
                )
            }),
        )
        .route(
            "/files.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/files.js"),
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
                    include_str!("../../web/style.css"),
                )
            }),
        )
        .route(
            "/content.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/content.js"),
                )
            }),
        )
        .route(
            "/harness-ext.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/harness-ext.js"),
                )
            }),
        )
        .route(
            "/coordinator.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/coordinator.js"),
                )
            }),
        )
        .route(
            "/swarm-teams.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/swarm-teams.js"),
                )
            }),
        )
        .route(
            "/studio-client.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../web/studio-client.js"),
                )
            }),
        )
        .route("/api/swarm/probe", post(remote_worker::probe))
        .route(
            "/api/swarm/teams",
            get(swarm_teams::list).post(swarm_teams::save),
        )
        .route("/api/swarm/teams/remove", post(swarm_teams::remove))
        .route(
            "/api/swarm/client",
            get(remote_worker::client_status).post(remote_worker::client_action),
        )
        .route(
            "/api/swarm/client/agents",
            post(remote_worker::notify_agents),
        )
        .route("/api/swarm/discover", post(remote_worker::discover))
        .route("/api/swarm/invite", post(remote_worker::invite))
        .route("/api/swarm/invitations", post(remote_worker::invitations))
        .route(
            "/api/swarm/connections",
            get(remote_worker::connections).post(remote_worker::decide),
        )
        .route("/api/config", get(config))
        .route("/api/permission-presets", get(sandbox::presets_api))
        .route("/api/memory/notes", get(memory::list).post(memory::save))
        .route("/api/memory/expiry", get(memory::expiry))
        .route(
            "/api/memory/consolidation-input",
            post(memory::consolidation_input),
        )
        .route(
            "/api/memory/consolidation-proposals",
            get(memory_extract::list_consolidations).post(memory_extract::consolidate),
        )
        .route(
            "/api/memory/notes/:id/versions/:version/source-status",
            get(memory::source_status),
        )
        .route(
            "/api/memory/notes/:id/versions/:version",
            get(memory::snapshot),
        )
        .route("/api/observability/traces", get(observability::list))
        .route(
            "/api/observability/online-jobs",
            get(online_evaluation::jobs_api),
        )
        .route(
            "/api/observability/external-traces",
            post(observability::ingest),
        )
        .route(
            "/api/observability/evaluations/summary",
            get(observability::evaluation_summary),
        )
        .route(
            "/api/observability/trace-exports",
            post(observability::bulk_export),
        )
        .route("/api/observability/summary", get(observability::summary))
        .route(
            "/api/evaluation/datasets/:id/lifecycle",
            post(evaluation::lifecycle),
        )
        .route(
            "/api/evaluation/datasets/:id/versions",
            get(evaluation::versions),
        )
        .route(
            "/api/evaluation/datasets/:id/compare",
            get(evaluation::compare),
        )
        .route(
            "/api/guardrail-policies",
            get(guardrail_policies::list_api).post(guardrail_policies::save_api),
        )
        .route(
            "/api/guardrail-policies/create",
            post(guardrail_policies::create_api),
        )
        .route(
            "/api/guardrail-policies/:hash/check",
            post(guardrail_policies::check_api),
        )
        .route(
            "/api/observability/online-rules",
            get(online_evaluation::list_api).post(online_evaluation::save_api),
        )
        .route(
            "/api/observability/online-rules/:hash",
            get(online_evaluation::get_api),
        )
        .route(
            "/api/observability/online-rule-bindings",
            get(online_evaluation::binding_api).post(online_evaluation::bind_api),
        )
        .route(
            "/api/observability/online-selections",
            get(online_evaluation::selection_archive_api).post(online_evaluation::select_api),
        )
        .route(
            "/api/observability/online-model-evaluators",
            post(model_evaluators::save_api),
        )
        .route(
            "/api/observability/online-model-evaluators/:hash",
            get(model_evaluators::read_api),
        )
        .route(
            "/api/observability/online-quality-jobs",
            get(quality_jobs::list_api).post(quality_jobs::submit_api),
        )
        .route(
            "/api/observability/online-quality-jobs/:id",
            get(quality_jobs::get_api),
        )
        .route(
            "/api/observability/online-quality-sources",
            post(online_sources::save_api),
        )
        .route(
            "/api/observability/online-quality-sources/:hash/judge",
            post(judge::judge_source),
        )
        .route(
            "/api/observability/online-quality-sources/:hash",
            get(online_sources::read_api),
        )
        .route(
            "/api/observability/online-assessments",
            post(online_evaluation::assess_api),
        )
        .route(
            "/api/observability/online-jobs/drain",
            post(online_evaluation::drain_api),
        )
        .route(
            "/api/guardrail-policies/:hash",
            get(guardrail_policies::get_api),
        )
        .route(
            "/api/observability/time-series",
            get(observability::time_series),
        )
        .route("/api/observability/traces/:id", get(observability::get))
        .route(
            "/api/observability/traces/:id/export",
            get(observability::export),
        )
        .route(
            "/api/observability/traces/:id/remove",
            post(observability::remove),
        )
        .route(
            "/api/observability/traces/:id/restore",
            post(observability::restore),
        )
        .route(
            "/api/observability/review-queues",
            get(review_queues::list).post(review_queues::create),
        )
        .route(
            "/api/observability/review-queues/:id",
            get(review_queues::detail),
        )
        .route(
            "/api/observability/review-queues/:id/history",
            get(review_queues::history),
        )
        .route(
            "/api/observability/review-queues/:id/assignments",
            post(review_queues::assign),
        )
        .route(
            "/api/observability/review-queues/:id/completion",
            post(review_queues::complete),
        )
        .route(
            "/api/observability/review-queues/:id/lifecycle",
            post(review_queues::lifecycle),
        )
        .route(
            "/api/observability/traces/:id/feedback/versions",
            get(feedback::history),
        )
        .route(
            "/api/observability/traces/:id/feedback",
            get(feedback::list).post(feedback::save),
        )
        .route(
            "/api/evaluation/prompts",
            get(prompts::list).post(prompts::save),
        )
        .route(
            "/api/evaluation/prompts/:id/versions",
            get(prompts::history),
        )
        .route(
            "/api/evaluation/prompts/:id/versions/:version",
            get(prompts::snapshot),
        )
        .route("/api/evaluation/playground", post(experiments::playground))
        .route(
            "/api/evaluation/prompts/:id/versions/:version/preview",
            post(prompts::preview),
        )
        .route(
            "/api/evaluation/datasets",
            get(evaluation::list).post(evaluation::save),
        )
        .route(
            "/api/evaluation/experiments",
            get(experiments::list).post(experiments::start),
        )
        .route("/api/evaluation/experiments/:id", get(experiments::detail))
        .route(
            "/api/evaluation/experiments/:id/export",
            get(experiments::export),
        )
        .route(
            "/api/evaluation/experiments/:id/cancel",
            post(experiments::cancel),
        )
        .route(
            "/api/evaluation/judge-runs",
            get(judge_runs::list).post(judge_runs::start),
        )
        .route("/api/evaluation/judge-runs/:id", get(judge_runs::get))
        .route(
            "/api/evaluation/judge-runs/:id/cancel",
            post(judge_runs::cancel),
        )
        .route(
            "/api/evaluation/judge-runs/compare",
            post(judge_runs::compare),
        )
        .route("/api/evaluation/judge-presets", get(judge_presets::catalog))
        .route("/api/evaluation/judge-plans", post(judge::plan))
        .route("/api/evaluation/judge-plans/:id", get(judge::read_plan))
        .route("/api/evaluation/judge", post(judge::judge))
        .route("/api/evaluation/judge/:id", get(judge::read))
        .route(
            "/api/evaluation/score",
            post(experiments::offline_score).get(experiments::list_offline_scores),
        )
        .route(
            "/api/evaluation/score/:id",
            get(experiments::read_offline_score),
        )
        .route(
            "/api/evaluation/score/compare",
            post(experiments::compare_offline_scores),
        )
        .route("/api/evaluation/metrics", get(experiments::metric_catalog))
        .route("/api/evaluation/compare", post(experiments::compare))
        .route(
            "/api/evaluation/comparisons/:id",
            get(experiments::read_comparison),
        )
        .route(
            "/api/evaluation/comparisons",
            get(experiments::list_comparisons),
        )
        .route(
            "/api/evaluation/matrices",
            post(experiments::save_matrix).get(experiments::list_matrices),
        )
        .route(
            "/api/evaluation/matrices/:id",
            get(experiments::read_matrix),
        )
        .route(
            "/api/evaluation/matrix-jobs",
            post(experiments::matrix_jobs::start).get(experiments::matrix_jobs::list),
        )
        .route(
            "/api/evaluation/matrix-jobs/:id",
            get(experiments::matrix_jobs::detail),
        )
        .route(
            "/api/evaluation/matrix-jobs/:id/cancel",
            post(experiments::matrix_jobs::cancel),
        )
        .route(
            "/api/evaluation/matrix-jobs/:id/resume",
            post(experiments::matrix_jobs::resume),
        )
        .route(
            "/api/evaluation/matrix-jobs/:id/retry",
            post(experiments::matrix_jobs::retry),
        )
        .route(
            "/api/evaluation/datasets/:id/versions/:version",
            get(evaluation::snapshot),
        )
        .route(
            "/api/plugins",
            get(plugins::list_plugins).post(plugins::save_plugin),
        )
        .route("/api/plugins/test", post(plugins::test_plugin))
        .route("/api/plugins/:id/delete", post(plugins::delete_plugin))
        .route("/api/plugins/:id/reload", post(plugins::reload_plugin))
        .route("/api/projects", post(save_project))
        .route("/api/files/list", post(files::list))
        .route("/api/files/search", post(files::search))
        .route("/api/files/read", post(files::read))
        .route("/api/extract/upload", post(extract::upload))
        .route("/api/extract/url", post(extract::url))
        .route("/api/extract/:id", get(extract::get))
        .route(
            "/api/harness",
            get(harness::get_api).post(harness::save_api),
        )
        .route("/api/harness/validate", post(harness::validate_api))
        .route("/api/harness/activate", post(harness::activate_api))
        .route("/api/harness/import-skill", post(harness::import_skill_api))
        .route("/api/harness/revisions/:id", get(harness::revision_api))
        .route(
            "/api/harness/jobs",
            get(harness_refine::list_api).post(harness_refine::start_api),
        )
        .route(
            "/api/harness/fit-preview",
            post(harness_refine::fit_preview_api),
        )
        .route("/api/harness/jobs/:id", get(harness_refine::get_api))
        .route(
            "/api/harness/jobs/:id/cancel",
            post(harness_refine::cancel_api),
        )
        .route(
            "/api/harness/jobs/:id/resume",
            post(harness_refine::resume_api),
        )
        .route(
            "/api/harness/jobs/:id/adopt",
            post(harness_refine::adopt_api),
        )
        .route("/api/harness/library", get(harness_library::list_api))
        .route(
            "/api/harness/library/enabled",
            post(harness_library::enable_api),
        )
        .route("/api/providers", post(provider::save_provider))
        .route("/api/providers/:id/delete", post(provider::delete_provider))
        .route("/api/providers/:id/key", post(provider::set_key))
        .route("/api/providers/:id/models", get(provider::model_list))
        .route("/api/providers/:id/doctor", post(provider::doctor))
        .route("/api/sessions", get(history::list).post(create_session))
        .route("/api/sessions/:id/background", post(background_action))
        .route("/api/sessions/import", post(history::import))
        .route("/api/sessions/:id", get(session).delete(delete_session))
        .route("/api/sessions/:id/branch", post(branch_session))
        .route("/api/sessions/:id/read", post(set_session_read))
        .route(
            "/api/sessions/:id/memory-proposals",
            get(memory_extract::list).post(memory_extract::extract),
        )
        .route("/api/memory/proposals/:id", get(memory_extract::read))
        .route(
            "/api/memory/proposals/:id/source-status",
            get(memory_extract::source_status),
        )
        .route("/api/sessions/:id/bookmarks", post(bookmarks::save))
        .route(
            "/api/sessions/:id/bookmarks/:index",
            axum::routing::delete(bookmarks::remove),
        )
        .route("/api/sessions/:id/actions", post(action))
        .route(
            "/api/sessions/:id/interaction",
            post(interaction::respond_api),
        )
        .route("/api/sessions/:id/spills", get(spill::list_api))
        .route("/api/sessions/:id/spills/:spill_id", get(spill::get_api))
        .route("/api/sessions/:id/checkpoints", get(patch::list_api))
        .route(
            "/api/sessions/:id/checkpoints/:cid/undo",
            post(patch::undo_api),
        )
        .route(
            "/api/sessions/:id/terminals",
            get(terminal::list_api).post(terminal::create_api),
        )
        .route(
            "/api/sessions/:id/terminals/:tid",
            get(terminal::read_api).delete(terminal::close_api),
        )
        .route(
            "/api/sessions/:id/terminals/:tid/input",
            post(terminal::input_api),
        )
        .route(
            "/api/sessions/:id/terminals/:tid/resize",
            post(terminal::resize_api),
        )
        .route("/api/sessions/:id/worktrees", get(worktree::list_api))
        .route("/api/sessions/:id/worktree", post(worktree::action_api))
        .route(
            "/api/sessions/:id/forge-pr",
            get(forge::get_api).post(forge::post_api),
        )
        .route(
            "/api/sessions/:id/agents",
            get(crate::runtime::subagent::list_api),
        )
        .route(
            "/api/sessions/:id/agents/:aid/message",
            post(crate::runtime::subagent::message_api),
        )
        .route(
            "/api/sessions/:id/agents/:aid/interrupt",
            post(crate::runtime::subagent::interrupt_api),
        )
        .route(
            "/api/sessions/:id/team",
            get(agent_team::get_api).post(agent_team::post_api),
        )
        .route(
            "/api/workflows",
            get(workflow::list_api).post(workflow::save_api),
        )
        .route(
            "/api/workflows/:wid",
            axum::routing::delete(workflow::delete_api),
        )
        .route(
            "/api/sessions/:id/workflow",
            post(workflow::run_session_api),
        )
        .route("/api/ssh/test", post(ssh::test_api))
        .route("/api/documents/extract", post(documents::extract_api))
        .route(
            "/api/voice/transcribe",
            post(automation_seams::transcribe_api),
        )
        .route(
            "/api/profiles",
            get(bundles::list_profiles_api).post(bundles::save_profile_api),
        )
        .route(
            "/api/profiles/:pid",
            axum::routing::delete(bundles::delete_profile_api),
        )
        .route("/api/bundles/export", get(bundles::export_bundle_api))
        .route("/api/bundles/import", post(bundles::import_bundle_api))
        .route("/api/harness/reload", post(bundles::reload_harness_api))
        .route(
            "/api/schedules",
            get(schedule::list_api).post(schedule::create_api),
        )
        .route(
            "/api/schedules/:sid",
            axum::routing::delete(schedule::delete_api),
        )
        .route("/api/schedules/:sid/trigger", post(schedule::trigger_api))
        .route(
            "/api/webhooks",
            get(webhook::list_api).post(webhook::create_api),
        )
        .route(
            "/api/webhooks/:wid",
            axum::routing::delete(webhook::delete_api),
        )
        .route("/api/webhooks/trigger/:wid", post(webhook::trigger_api))
        .route(
            "/api/sessions/:id/shares",
            get(liveshare::list_session_shares_api).post(liveshare::create_session_share_api),
        )
        .route(
            "/api/sessions/:id/shares/:sid",
            axum::routing::delete(liveshare::revoke_session_share_api),
        )
        .route("/api/shares/:token", get(liveshare::get_public_share_api))
        .route("/share/:token", get(liveshare::get_public_share_html))
        .route(
            "/api/observability/traces/:id/otlp",
            get(otel::get_otlp_api),
        )
        .route(
            "/api/observability/traces/:id/export",
            post(otel::export_otlp_api),
        )
        .route("/api/projects/:id/repo-map", get(repo_map::project_api))
        .route("/api/sessions/:id/repo-map", get(repo_map::session_api))
        .route("/api/sessions/:id/verify", post(verify::session_verify_api))
        .route("/api/sessions/:id/diff", get(patch::session_diff_api))
        .route(
            "/api/sessions/:id/checkpoints/:cid/rollback",
            post(patch::rollback_api),
        )
        .route(
            "/api/sessions/:id/scorecard",
            get(harness_scorecard::session_api),
        )
        .route(
            "/api/projects/:id/scorecard",
            get(harness_scorecard::project_api),
        )
        .route("/api/sessions/:id/plan", get(read_plan).post(save_plan))
        .layer(DefaultBodyLimit::max(10_000_000))
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .merge(remote_worker::routes())
        .with_state(app)
}
pub(crate) async fn guard(
    State(app): State<App>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    let path = req.uri().path();
    let is_webhook_trigger =
        path.starts_with("/api/webhooks/trigger/") && req.method() == axum::http::Method::POST;
    let is_public_share = (path.starts_with("/share/") || path.starts_with("/api/shares/"))
        && req.method() == axum::http::Method::GET;
    let expected = app.origin.strip_prefix("http://").unwrap();
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        == Some(expected);
    let origin_ok = if is_webhook_trigger || is_public_share {
        true
    } else {
        req.headers()
            .get(header::ORIGIN)
            .map(|h| h.to_str().ok() == Some(app.origin.as_str()))
            .unwrap_or(true)
    };
    let site_ok = if is_webhook_trigger || is_public_share {
        true
    } else {
        req.headers()
            .get("sec-fetch-site")
            .map(|s| s != "cross-site")
            .unwrap_or(true)
    };
    let mutation = req.method() != axum::http::Method::GET && !is_webhook_trigger;
    let intent_ok = !mutation
        || (req
            .headers()
            .get("x-allpaka-client")
            .is_some_and(|v| v == "studio")
            && req
                .headers()
                .get("x-allpaka-token")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| crate::ptc::constant_time_eq(v, &app.api_token)));
    if !host_ok || !origin_ok || !site_ok || !intent_ok {
        return error(StatusCode::FORBIDDEN, "Use the local Studio page").into_response();
    }
    let mut response = next.run(req).await;
    let h = response.headers_mut();
    h.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    h.insert("x-content-type-options", "nosniff".parse().unwrap());
    h.insert("content-security-policy","default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'".parse().unwrap());
    response
}

/// Store the API token where only the local user can read it, for the SDK and
/// scripts. The data dir is hidden from sandboxed commands.
pub(crate) fn write_token_file(data: &std::path::Path, token: &str) -> Result<()> {
    use std::io::Write;
    let path = data.join("studio.token");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(0o600);
        if path.exists() {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        }
    }
    options.open(&path)?.write_all(token.as_bytes())?;
    Ok(())
}
