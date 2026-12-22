//! A whole turn against a fake model: how each stage ends the turn, what
//! the session holds afterwards, what is written to disk and which spans
//! the trace records. These pin `turn` before its stages are split apart.

use crate::harness_refine::tests::{auto_settings, call, fixture, results_of, say, Fixture};
use crate::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn session(settings: Settings, text: &str) -> SharedSession {
    let mut session = Session::new(crate::evaluation::new_id(), settings);
    session.messages.push(Message::text("user", text));
    Arc::new(Mutex::new(session))
}

/// (kind, name, status) of every span in the only trace recorded so far.
fn spans(f: &Fixture) -> Vec<(String, String, String)> {
    let files: Vec<_> = std::fs::read_dir(f.data.join("observability/traces"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    let record: Value = serde_json::from_slice(&std::fs::read(&files[0]).unwrap()).unwrap();
    record["spans"]
        .as_array()
        .unwrap()
        .iter()
        .map(|span| {
            (
                span["kind"].as_str().unwrap().to_string(),
                span["name"].as_str().unwrap().to_string(),
                span["status"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}
fn span(kind: &str, name: &str, status: &str) -> (String, String, String) {
    (kind.into(), name.into(), status.into())
}
fn stored(f: &Fixture, s: &SharedSession) -> Session {
    let id = s.lock().unwrap().id.clone();
    flush_saves();
    serde_json::from_slice(&std::fs::read(f.data.join(format!("{id}.json"))).unwrap()).unwrap()
}
fn finish(f: Fixture) {
    f.server.abort();
    flush_saves();
    std::fs::remove_dir_all(&f.root).unwrap();
}

static COMPLETE_SYSTEMS: Mutex<Vec<String>> = Mutex::new(Vec::new());
fn complete_model(request: &Value) -> Value {
    let system = request["messages"][0]["content"].as_str().unwrap_or("");
    COMPLETE_SYSTEMS.lock().unwrap().push(system.to_string());
    let results = results_of(request);
    match results.len() {
        0 => call("read_file", json!({"path":"workspace/readme.txt"})),
        1 => {
            assert!(results[0].contains("hello"), "{}", results[0]);
            call("list_files", json!({"path":"."}))
        }
        _ => {
            assert!(results[1].contains("contexts"), "{}", results[1]);
            say("done")
        }
    }
}

/// Steering becomes a user message, tool results are recorded in order,
/// both assistant messages name the provider and model, and the file on
/// disk matches the session.
#[tokio::test]
async fn a_complete_turn_records_tools_answer_trace_and_file() {
    let f = fixture(complete_model).await;
    let s = session(auto_settings(), "Read the readme");
    s.lock().unwrap().steering.push("be brief".into());
    let outcome = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(outcome, TurnOutcome::Complete), "{outcome:?}");
    {
        let state = s.lock().unwrap();
        let shape: Vec<_> = state
            .messages
            .iter()
            .map(|m| {
                (
                    m.role.as_str(),
                    m.tool_calls.len(),
                    m.tool_call_id.is_some(),
                )
            })
            .collect();
        assert_eq!(
            shape,
            [
                ("user", 0, false),
                ("user", 0, false),
                ("assistant", 1, false),
                ("tool", 0, true),
                ("assistant", 1, false),
                ("tool", 0, true),
                ("assistant", 0, false),
            ]
        );
        assert_eq!(
            state.messages[1].content,
            "User steering for the current task: be brief"
        );
        assert_eq!(state.messages[6].content, "done");
        for index in [2, 4, 6] {
            assert_eq!(state.messages[index].provider.as_deref(), Some("fixture"));
            assert_eq!(state.messages[index].model.as_deref(), Some("tiny"));
        }
        assert!(state.steering.is_empty());
        assert_eq!(state.step, 3);
    }
    let messages = serde_json::to_value(&s.lock().unwrap().messages).unwrap();
    assert_eq!(
        serde_json::to_value(&stored(&f, &s).messages).unwrap(),
        messages
    );
    let systems = COMPLETE_SYSTEMS.lock().unwrap().clone();
    assert_eq!(systems.len(), 3);
    assert!(systems[0].starts_with("You are allpaka in Auto mode."));
    assert!(systems[0].contains("\nProject: fixture\n"));
    let tools = systems[0]
        .split("Tools actually available for THIS request: ")
        .nth(1)
        .unwrap();
    assert!(tools.contains("read_file") && tools.contains("memory_recall"));
    assert_eq!(
        spans(&f),
        [
            span("turn", "agent", "completed"),
            span("model", "tiny", "completed"),
            span("tool", "read_file", "completed"),
            span("model", "tiny", "completed"),
            span("tool", "list_files", "completed"),
            span("model", "tiny", "completed"),
        ]
    );
    finish(f);
}

fn truncated_model(_: &Value) -> Value {
    json!({"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}]})
}

/// A truncated reply ends the turn at once and keeps what arrived.
#[tokio::test]
async fn a_truncated_reply_ends_with_token_limit() {
    let f = fixture(truncated_model).await;
    let s = session(auto_settings(), "Write a lot");
    let outcome = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(outcome, TurnOutcome::TokenLimit), "{outcome:?}");
    let last = s.lock().unwrap().messages.last().unwrap().clone();
    assert_eq!((last.content.as_str(), last.truncated), ("partial", true));
    assert_eq!(stored(&f, &s).messages.last().unwrap().content, "partial");
    assert_eq!(
        spans(&f),
        [
            span("turn", "agent", "token_limit"),
            span("model", "tiny", "token_limit"),
        ]
    );
    finish(f);
}

fn goal_model(request: &Value) -> Value {
    let system = request["messages"][0]["content"].as_str().unwrap_or("");
    assert!(system.contains("Durable milestone plan revision: 0."));
    say("finished")
}

/// Goal mode without a ready plan asks once to continue, then gives up.
#[tokio::test]
async fn goal_mode_continues_once_then_reports_incomplete() {
    let f = fixture(goal_model).await;
    let mut settings = auto_settings();
    settings.mode = Mode::Goal;
    let s = session(settings, "Reach the goal");
    let outcome = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(
        matches!(outcome, TurnOutcome::GoalIncomplete),
        "{outcome:?}"
    );
    let roles: Vec<_> = s
        .lock()
        .unwrap()
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content.starts_with("Goal continuation:")))
        .collect();
    assert_eq!(
        roles,
        [
            ("user".to_string(), false),
            ("assistant".to_string(), false),
            ("user".to_string(), true),
            ("assistant".to_string(), false),
        ]
    );
    assert_eq!(spans(&f)[0], span("turn", "agent", "goal_incomplete"));
    finish(f);
}

fn stop_model(request: &Value) -> Value {
    let last = request["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap_or("")
        .to_string();
    if last.starts_with("Pre-completion check from the harness:\nCheck the deliverable.") {
        say("final")
    } else {
        say("draft")
    }
}

/// A stop hook runs once before the turn may complete.
#[tokio::test]
async fn a_stop_hook_asks_once_before_completion() {
    let f = fixture(stop_model).await;
    let tree = harness::Tree::from([(
        "hooks.json".to_string(),
        r#"{"stop":[{"inject":"Check the deliverable."}]}"#.to_string(),
    )]);
    let s = session(auto_settings(), "Deliver");
    s.lock().unwrap().ephemeral = Some(Arc::new(crate::Ephemeral {
        project: f.project.clone(),
        harness: Some(tree),
        system: None,
        nested: false,
        policy: crate::ExecutionPolicy::trusted_unsandboxed(),
    }));
    let outcome = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(outcome, TurnOutcome::Complete), "{outcome:?}");
    let contents: Vec<_> = s
        .lock()
        .unwrap()
        .messages
        .iter()
        .map(|m| m.content.lines().next().unwrap_or("").to_string())
        .collect();
    assert_eq!(
        contents,
        [
            "Deliver",
            "draft",
            "Pre-completion check from the harness:",
            "final"
        ]
    );
    finish(f);
}

fn failing_model(request: &Value) -> Value {
    assert!(
        results_of(request).is_empty(),
        "no step after the no-progress pause"
    );
    let call = |n: usize| json!({"index":n,"id":format!("c{n}"),"type":"function","function":{"name":"read_file","arguments":"{\"path\":\"workspace/missing.txt\"}"}});
    json!({"choices":[{"delta":{"tool_calls":[call(0),call(1),call(2),call(3)]},"finish_reason":"tool_calls"}]})
}

/// The third identical failure pauses the turn; the rest of the batch is
/// recorded as cancelled, not run.
#[tokio::test]
async fn repeated_tool_failure_pauses_with_no_progress() {
    let f = fixture(failing_model).await;
    let s = session(auto_settings(), "Read a missing file");
    let outcome = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(outcome, TurnOutcome::NoProgress), "{outcome:?}");
    let results: Vec<Value> = s
        .lock()
        .unwrap()
        .messages
        .iter()
        .filter(|m| m.role == "tool")
        .map(|m| serde_json::from_str(&m.content).unwrap())
        .collect();
    assert_eq!(results.len(), 4);
    assert!(results[..3].iter().all(|r| r["error"].is_string()));
    assert_eq!(
        results[3]["cancelled"],
        "Repeated tool failure paused this turn; this call was not executed"
    );
    let statuses: Vec<_> = spans(&f).into_iter().map(|(_, _, status)| status).collect();
    assert_eq!(
        statuses,
        [
            "no_progress",
            "completed",
            "failed",
            "failed",
            "failed",
            "cancelled"
        ]
    );
    finish(f);
}

fn busy_model(_: &Value) -> Value {
    call("read_file", json!({"path":"workspace/readme.txt"}))
}

/// Running out of steps is an error that names the limit.
#[tokio::test]
async fn the_step_limit_is_an_error() {
    let f = fixture(busy_model).await;
    let mut settings = auto_settings();
    settings.max_steps = 2;
    let s = session(settings, "Keep reading");
    let error = crate::turn(f.app.clone(), s.clone(), None)
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Step limit reached (2). Review the result and Resume to continue."
    );
    assert_eq!(s.lock().unwrap().step, 2);
    assert_eq!(spans(&f)[0], span("turn", "agent", "failed"));
    finish(f);
}

static GUARDED_CALLS: AtomicUsize = AtomicUsize::new(0);
fn guarded_model(_: &Value) -> Value {
    GUARDED_CALLS.fetch_add(1, Ordering::SeqCst);
    say("the SECRET")
}
fn secret_model(_: &Value) -> Value {
    say("the SECRET")
}
fn guarded_settings(f: &Fixture, action: &str) -> (Settings, String) {
    let manifest = guardrail_policies::Manifest::create(vec![guardrail_policies::Rule {
        id: "secret".into(),
        kind: guardrail_policies::RuleKind::ForbiddenSubstrings,
        value: json!(["SECRET"]),
    }])
    .unwrap();
    guardrail_policies::Store::open(&f.data)
        .unwrap()
        .put(&manifest)
        .unwrap();
    let hash = manifest.policy_sha256;
    let mut settings = serde_json::to_value(auto_settings()).unwrap();
    settings["guardrails"] =
        json!({"input_policy_sha256":hash,"output_policy_sha256":hash,"action":action});
    (serde_json::from_value(settings).unwrap(), hash)
}

/// A blocked input stops the turn before any model call.
#[tokio::test]
async fn a_blocked_input_never_reaches_the_model() {
    let f = fixture(guarded_model).await;
    let (settings, hash) = guarded_settings(&f, "block");
    let s = session(settings, "share the SECRET");
    let error = crate::turn(f.app.clone(), s.clone(), None)
        .await
        .unwrap_err();
    assert_eq!(error.to_string(), "guardrail_blocked");
    assert_eq!(GUARDED_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(s.lock().unwrap().messages.len(), 1);
    assert_eq!(
        spans(&f),
        [
            span("turn", "agent", "failed"),
            span(
                "tool",
                &format!("guardrail.input.block.fail.{hash}"),
                "failed"
            ),
        ]
    );
    finish(f);
}

/// A blocked output is never shown: the assistant message is emptied and
/// saved that way before the turn fails.
#[tokio::test]
async fn a_blocked_output_is_emptied_and_saved() {
    let f = fixture(secret_model).await;
    let (settings, hash) = guarded_settings(&f, "block");
    let s = session(settings, "hello");
    let error = crate::turn(f.app.clone(), s.clone(), None)
        .await
        .unwrap_err();
    assert_eq!(error.to_string(), "guardrail_blocked");
    {
        let state = s.lock().unwrap();
        assert_eq!(state.messages.len(), 2);
        assert_eq!(state.messages[1].role, "assistant");
        assert_eq!(state.messages[1].content, "");
    }
    assert_eq!(stored(&f, &s).messages[1].content, "");
    assert_eq!(
        spans(&f),
        [
            span("turn", "agent", "failed"),
            span(
                "tool",
                &format!("guardrail.input.block.pass.{hash}"),
                "completed"
            ),
            span("model", "tiny", "completed"),
            span(
                "tool",
                &format!("guardrail.output.block.fail.{hash}"),
                "failed"
            ),
        ]
    );
    finish(f);
}

/// In observe mode a failing output is recorded and kept.
#[tokio::test]
async fn an_observed_output_failure_is_recorded_and_kept() {
    let f = fixture(secret_model).await;
    let (settings, hash) = guarded_settings(&f, "observe");
    let s = session(settings, "hello");
    let outcome = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(outcome, TurnOutcome::Complete), "{outcome:?}");
    assert_eq!(s.lock().unwrap().messages[1].content, "the SECRET");
    assert_eq!(
        spans(&f)[3],
        span(
            "tool",
            &format!("guardrail.output.observe.fail.{hash}"),
            "completed"
        )
    );
    finish(f);
}

fn trace_model_spans(f: &Fixture) -> Vec<(String, String, Option<String>, String)> {
    let files: Vec<_> = std::fs::read_dir(f.data.join("observability/traces"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    let record: Value = serde_json::from_slice(&std::fs::read(&files[0]).unwrap()).unwrap();
    record["spans"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["kind"] == "model")
        .map(|s| {
            (
                s["name"].as_str().unwrap().to_string(),
                s["status"].as_str().unwrap().to_string(),
                s["provider_id"].as_str().map(ToString::to_string),
                s["kind"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

/// When the primary provider fails (HTTP 429 or incomplete mid-stream drop),
/// `turn` clears any partial streamed output and continues on the configured
/// fallback route, attributing both `Message.{provider,model}` and the trace's
/// failed primary + completed fallback `model` spans.
#[tokio::test]
async fn fallback_route_continues_turn_on_primary_failure_with_trace_attribution() {
    use axum::{http::StatusCode, response::IntoResponse, routing::post, Router};

    let f = fixture(|req| {
        let model = req["model"].as_str().unwrap_or("");
        say(&format!("fallback answered via {model}"))
    })
    .await;

    // 1. Primary provider that always returns HTTP 429.
    let listener_429 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_429 = listener_429.local_addr().unwrap();
    let srv_429 = tokio::spawn(async move {
        let router = Router::new().route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::TOO_MANY_REQUESTS, "rate limited").into_response() }),
        );
        axum::serve(listener_429, router).await.unwrap();
    });

    // 2. Primary provider that streams partial tokens, then drops without [DONE].
    let listener_drop = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_drop = listener_drop.local_addr().unwrap();
    let srv_drop = tokio::spawn(async move {
        let router = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    [("content-type", "text/event-stream")],
                    "data: {\"choices\":[{\"delta\":{\"content\":\"STALE_PRIMARY \"}}]}\n\n",
                )
                    .into_response()
            }),
        );
        axum::serve(listener_drop, router).await.unwrap();
    });

    {
        let mut providers = f.app.providers.lock().unwrap();
        let mut p_429 = f.provider.clone();
        p_429.id = "primary_429".into();
        p_429.name = "Primary 429".into();
        p_429.base = format!("http://{addr_429}/v1");
        providers.push(p_429);

        let mut p_drop = f.provider.clone();
        p_drop.id = "primary_drop".into();
        p_drop.name = "Primary Drop".into();
        p_drop.base = format!("http://{addr_drop}/v1");
        providers.push(p_drop);
    }

    // Validate settings validation rules for fallbacks.
    let mut base_s = auto_settings();
    base_s.provider = "primary_429".into();
    base_s.model = "primary-m".into();
    base_s.fallbacks = vec![FallbackRoute {
        provider: "fixture".into(),
        model: "backup-m".into(),
    }];
    crate::api::validate_settings(&base_s, &f.app).unwrap();

    let mut dup_s = base_s.clone();
    dup_s.fallbacks = vec![FallbackRoute {
        provider: "primary_429".into(),
        model: "primary-m".into(),
    }];
    assert!(crate::api::validate_settings(&dup_s, &f.app).is_err());

    let mut too_many = base_s.clone();
    too_many.fallbacks = (0..5)
        .map(|i| FallbackRoute {
            provider: "fixture".into(),
            model: format!("m-{i}"),
        })
        .collect();
    assert!(crate::api::validate_settings(&too_many, &f.app).is_err());

    // Execute HTTP 429 failover.
    let s1 = session(base_s.clone(), "hello");
    let out1 = crate::turn(f.app.clone(), s1.clone(), None).await.unwrap();
    assert!(matches!(out1, TurnOutcome::Complete), "{out1:?}");
    {
        let st = s1.lock().unwrap();
        let reply = st.messages.last().unwrap();
        assert_eq!(reply.content, "fallback answered via backup-m");
        assert_eq!(reply.provider.as_deref(), Some("fixture"));
        assert_eq!(reply.model.as_deref(), Some("backup-m"));
    }
    let mspans = trace_model_spans(&f);
    assert_eq!(
        mspans,
        [
            (
                "primary-m".into(),
                "failed".into(),
                Some("primary_429".into()),
                "model".into()
            ),
            (
                "backup-m".into(),
                "completed".into(),
                Some("fixture".into()),
                "model".into()
            ),
        ]
    );

    // Execute mid-stream drop failover and confirm stale partial prefix is wiped.
    let mut drop_s = base_s;
    drop_s.provider = "primary_drop".into();
    let s2 = session(drop_s, "hello drop");
    let out2 = crate::turn(f.app.clone(), s2.clone(), None).await.unwrap();
    assert!(matches!(out2, TurnOutcome::Complete), "{out2:?}");
    {
        let st = s2.lock().unwrap();
        let reply = st.messages.last().unwrap();
        assert_eq!(reply.content, "fallback answered via backup-m");
        assert!(!reply.content.contains("STALE_PRIMARY"));
        assert_eq!(reply.provider.as_deref(), Some("fixture"));
        assert_eq!(reply.model.as_deref(), Some("backup-m"));
    }

    srv_429.abort();
    srv_drop.abort();
    finish(f);
}

#[tokio::test]
async fn parallel_read_batch_preserves_order_and_stale_read_guard_catches_external_edit() {
    let f = fixture(|req| {
        let results = results_of(req);
        match results.len() {
            0 => json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "par-r1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"workspace/alpha.txt\"}"}},
                            {"index": 1, "id": "par-r2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"workspace/beta.txt\"}"}}
                        ]
                    },
                    "finish_reason": "tool_calls"
                }]
            }),
            2 => {
                assert!(results[0].contains("ALPHA_CONTENT"), "{}", results[0]);
                assert!(results[1].contains("BETA_CONTENT"), "{}", results[1]);
                say("parallel reads ordered")
            }
            _ => say("unexpected"),
        }
    })
    .await;

    let ws = &f.project.roots[0].path;
    std::fs::write(ws.join("alpha.txt"), "ALPHA_CONTENT\n").unwrap();
    std::fs::write(ws.join("beta.txt"), "BETA_CONTENT\n").unwrap();

    // Hook a small external mutation once 2 read_file results exist by spawning a watcher
    // isn't needed if we run step 1 vs direct FileReadTracker OR mutate between reads:
    // Actually let's test direct FileReadTracker freshness + parallel reads cleanly in two phases!
    let s = session(auto_settings(), "read both files in parallel");
    // Pre-populate stale expectation for a second check after turn or test directly:
    let out = crate::turn(f.app.clone(), s.clone(), None).await;
    // Note: without external change between step 1 and 2, step 2 succeeds; let's assert order + test stale guard explicitly!
    assert!(matches!(out, Ok(TurnOutcome::Complete)), "{out:?}");
    let tool_msgs: Vec<String> = {
        let st = s.lock().unwrap();
        st.messages
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| m.content.clone())
            .collect()
    };
    assert!(tool_msgs[0].contains("ALPHA_CONTENT"));
    assert!(tool_msgs[1].contains("BETA_CONTENT"));

    // Verify FileReadTracker rejects external modification on disk and clears after re-read
    let alpha_path = ws.join("alpha.txt");
    let sid = s.lock().unwrap().id.clone();
    std::fs::write(&alpha_path, "EXTERNAL_TAMPER\n").unwrap();
    let stale_err = f
        .app
        .ext
        .file_reads
        .check_fresh(&sid, &alpha_path)
        .unwrap_err();
    assert!(stale_err.to_string().contains("stale_file_read"));
    let fresh_bytes = std::fs::read(&alpha_path).unwrap();
    f.app
        .ext
        .file_reads
        .record_hash(&sid, &alpha_path, &fresh_bytes);
    f.app.ext.file_reads.check_fresh(&sid, &alpha_path).unwrap();

    finish(f);
}

#[tokio::test]
async fn architect_editor_routing_and_auto_repo_map() {
    let f = fixture(|req| {
        let system = req["messages"][0]["content"].as_str().unwrap_or("");
        assert!(
            system.contains("<repo-map>"),
            "missing <repo-map> in system: {system}"
        );
        assert!(system.contains("architect_target"));
        let results = results_of(req);
        if results.is_empty() {
            call("read_file", json!({"path": "workspace/lib.rs"}))
        } else {
            let model = req["model"].as_str().unwrap_or("");
            say(&format!("answered by {model}"))
        }
    })
    .await;

    std::fs::write(
        f.project.roots[0].path.join("lib.rs"),
        "pub fn architect_target() -> i32 { 42 }\n",
    )
    .unwrap();
    {
        let mut providers = f.app.providers.lock().unwrap();
        let mut ed = f.provider.clone();
        ed.id = "fast_editor".into();
        ed.name = "Fast Editor".into();
        providers.push(ed);
    }

    let mut s_cfg = auto_settings();
    s_cfg.auto_repo_map = true;
    s_cfg.editor_provider = Some("fast_editor".into());
    s_cfg.editor_model = Some("editor-v1".into());
    let s = session(s_cfg, "inspect lib.rs");
    let out = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(out, TurnOutcome::Complete), "{out:?}");
    {
        let st = s.lock().unwrap();
        let reply = st.messages.last().unwrap();
        assert_eq!(reply.content, "answered by editor-v1");
        assert_eq!(reply.provider.as_deref(), Some("fast_editor"));
        assert_eq!(reply.model.as_deref(), Some("editor-v1"));
    }
    let model_spans = trace_model_spans(&f);
    assert_eq!(model_spans[0].0, "tiny");
    assert_eq!(model_spans[1].0, "editor-v1");

    let trace_files: Vec<_> = std::fs::read_dir(f.data.join("observability/traces"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    let rec: Value = serde_json::from_slice(&std::fs::read(&trace_files[0]).unwrap()).unwrap();
    let sources = rec["turn_context"]["instruction_sources"]
        .as_array()
        .unwrap();
    assert!(sources.iter().any(|v| v == "repo_map"), "{sources:?}");

    finish(f);
}

#[tokio::test]
async fn auto_verify_gate_blocks_broken_edit_then_passes_after_fix() {
    let f = fixture(|req| {
        let results = results_of(req);
        let msgs = req["messages"].as_array().unwrap();
        let verify_failed = msgs.iter().any(|m| {
            m["role"].as_str() == Some("user")
                && m["content"]
                    .as_str()
                    .is_some_and(|c| c.contains("<verification-failed"))
        });
        if results.is_empty() {
            call(
                "write_file",
                json!({"path": "workspace/code.txt", "content": "v1\n"}),
            )
        } else if !verify_failed {
            // Try finishing before flag file exists -> triggers auto_verify failure!
            say("premature claim")
        } else if results.len() == 1 {
            call(
                "write_file",
                json!({"path": "workspace/must_exist.flag", "content": "ok\n"}),
            )
        } else {
            say("verified complete")
        }
    })
    .await;

    let mut s_cfg = auto_settings();
    s_cfg.auto_verify = true;
    s_cfg.verify_commands = vec!["test -f must_exist.flag".into()];
    let cmd_plugin = crate::plugins::defaults()
        .into_iter()
        .find(|p| p.unlocks_tool.as_deref() == Some("run_command"))
        .unwrap();
    f.app.plugins.write().unwrap().insert(
        cmd_plugin.id.clone(),
        crate::plugins::PluginState {
            config: cmd_plugin,
            client: None,
            error: None,
        },
    );
    let s = session(s_cfg, "edit code and pass verification");
    let out = crate::turn(f.app.clone(), s.clone(), None).await.unwrap();
    assert!(matches!(out, TurnOutcome::Complete), "{out:?}");
    let st = s.lock().unwrap();
    assert_eq!(st.messages.last().unwrap().content, "verified complete");
    assert_eq!(st.last_verification.as_ref().map(|v| v.ok), Some(true));
    assert!(st
        .messages
        .iter()
        .any(|m| m.role == "user" && m.content.contains("<verification-failed")));
    drop(st);
    finish(f);
}
