use super::*;
use axum::{extract::State, http::HeaderMap, routing::post, Json, Router};
use std::sync::{Arc, Mutex};

#[test]
fn each_active_peer_gets_one_question_per_round_and_never_their_own() {
    assert!(questions(&[], 1).is_empty());
    assert!(questions(&[5], 1).is_empty());
    let active = [0, 2, 4, 5];
    let mut pairs = std::collections::BTreeSet::new();
    for round in 1..active.len() {
        let jobs = questions(&active, round as u8);
        let mut recipients = Vec::new();
        for job in jobs {
            let to = job.recipient.unwrap();
            assert_ne!(job.sender, to);
            assert!(pairs.insert((job.sender, to)));
            recipients.push(to);
        }
        recipients.sort();
        assert_eq!(recipients, active);
    }
    assert_eq!(pairs.len(), 12);
}

type Traffic = Arc<Mutex<Vec<(&'static str, String)>>>;
async fn openai(State(log): State<Traffic>, h: HeaderMap, Json(body): Json<Value>) -> String {
    assert_eq!(h["authorization"], "Bearer fixture-openai");
    assert!(!h.contains_key("x-api-key"));
    assert_eq!(body["model"], "chat-1");
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert!(body.get("tools").is_none());
    let mut log = log.lock().unwrap();
    let n = log.iter().filter(|(p, _)| *p == "openai").count() + 1;
    log.push(("openai", body.to_string()));
    let event = json!({"choices":[{"delta":{"content":format!("OPENAI_{n}")},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}});
    format!("data: {event}\n\ndata: [DONE]\n\n")
}

async fn claude(State(log): State<Traffic>, h: HeaderMap, Json(body): Json<Value>) -> String {
    assert!(!h.contains_key("authorization"));
    assert_eq!(h["x-api-key"], "fixture-anthropic");
    assert_eq!(h["anthropic-version"], "2023-06-01");
    assert_eq!(body["model"], "claude-1");
    assert!(body.get("tools").is_none());
    let mut log = log.lock().unwrap();
    let n = log.iter().filter(|(p, _)| *p == "anthropic").count() + 1;
    log.push(("anthropic", body.to_string()));
    [
        json!({"type":"message_start","message":{"usage":{"input_tokens":2}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":format!("CLAUDE_{n}")}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
        json!({"type":"message_stop"}),
    ].iter().map(|e|format!("data: {e}\n\n")).collect()
}

#[tokio::test]
async fn openai_and_claude_exchange_evidence_with_no_tools_or_workspace_context() {
    let traffic = Traffic::default();
    let router = Router::new()
        .route("/v1/messages", post(claude))
        .route("/v1/chat/completions", post(openai))
        .with_state(traffic.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let endpoint = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let root =
        std::env::temp_dir().join(format!("allpaka-dialogue-{}", crate::evaluation::new_id()));
    let project = crate::context::Project {
        id: "default".into(),
        name: "PRIVATE_PROJECT".into(),
        instructions: "PRIVATE_INSTRUCTIONS".into(),
        roots: vec![],
    };
    let app = crate::ext::test_app(
        &root.join("data"),
        &root.join("workspace"),
        vec![project.clone()],
    );
    for mut p in provider::defaults()
        .into_iter()
        .filter(|p| matches!(p.id.as_str(), "openai" | "anthropic"))
    {
        p.base = base.clone();
        p.key = format!("fixture-{}", p.id);
        p.workspace_id.clear();
        p.model_limits
            .lock()
            .unwrap()
            .insert("claude-1".into(), 1024);
        app.providers.lock().unwrap().push(p);
    }
    let settings: Settings = serde_json::from_value(json!({
        "provider":"anthropic","model":"unused","mode":"swarm","project_id":"default",
        "swarm":{"members":[
            {"label":"A","provider":"openai","model":"chat-1","model_only":true},
            {"label":"B","provider":"anthropic","model":"claude-1","model_only":true}
        ],"rounds":1,"dialogue_rounds":1,"synthesis_member":"A"}
    }))
    .unwrap();
    crate::validate_settings(&settings, &app).unwrap();
    let mut stale = settings.clone();
    stale.swarm.members[1].worker = "https://old.joined.allpaka.invalid".into();
    assert!(crate::validate_settings(&stale, &app)
        .unwrap_err()
        .to_string()
        .contains("офлайн"));
    let shared = Arc::new(Mutex::new(Session::new(
        "cloud-fixture".into(),
        settings.clone(),
    )));
    shared
        .lock()
        .unwrap()
        .messages
        .push(Message::text("user", "test task"));
    let trace = app.observability.begin("cloud-fixture", "default").unwrap();
    let turn = trace.span("turn", "dialogue", None);
    run(
        SwarmTurn {
            app: &app,
            shared: &shared,
            settings: &settings,
            project: &project,
            system: "SECRET_WORKSPACE",
        },
        &trace,
        turn.id(),
    )
    .await
    .unwrap();
    endpoint.abort();
    let s = shared.lock().unwrap();
    let reply = s.messages.last().unwrap();
    assert_eq!(reply.content, "OPENAI_5");
    assert_eq!(reply.provider.as_deref(), Some("openai"));
    assert_eq!(reply.model.as_deref(), Some("chat-1"));
    assert_eq!(reply.swarm_dialogue.len(), 6);
    assert!(reply
        .swarm_dialogue
        .iter()
        .all(|p| p.status == MemberStatus::Done));
    let calls = traffic.lock().unwrap();
    assert_eq!(calls.len(), 9);
    let prompts = |id: &str| {
        calls
            .iter()
            .filter(|(p, _)| *p == id)
            .map(|(_, b)| b.as_str())
            .collect::<Vec<_>>()
    };
    let a = prompts("openai");
    let b = prompts("anthropic");
    for (i, other) in ["CLAUDE_1", "CLAUDE_2", "CLAUDE_3", "CLAUDE_4"]
        .iter()
        .enumerate()
    {
        assert!(a[i + 1].contains(other), "{i}");
    }
    for (i, other) in ["OPENAI_1", "OPENAI_2", "OPENAI_3"].iter().enumerate() {
        assert!(b[i + 1].contains(other), "{i}");
    }
    for forbidden in [
        "PRIVATE_PROJECT",
        "PRIVATE_INSTRUCTIONS",
        "SECRET_WORKSPACE",
        "fixture-anthropic",
        "fixture-openai",
    ] {
        assert!(calls.iter().all(|(_, body)| !body.contains(forbidden)));
        assert!(!serde_json::to_string(reply).unwrap().contains(forbidden));
    }
    // A save still in flight would write into the directory being removed.
    crate::flush_saves();
    std::fs::remove_dir_all(&root).unwrap();
}
