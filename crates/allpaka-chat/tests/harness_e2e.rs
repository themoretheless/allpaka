//! Studio's harness end to end over HTTP, against a local streaming model; no
//! paid API calls.
//!
//! Covers the editable harness (validation, activation, load_skill, hooks), a
//! JSON Propose-Probe-Compose job (probes on copies, adoption), an agentic
//! job over a stream of two tasks with a report-only rubric, a dataset
//! stream, an external executor and the experience library.
//!
//! With `ALLPAKA_CODEX_BIN` and/or `ALLPAKA_OPENCODE_BIN` set, the real Codex
//! and OpenCode CLIs also run as external executors against the same mock.

use axum::{
    extract::State,
    http::Uri,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const SKILL: &str = "---\nname: note\ndescription: the task asks for a note file\n---\nWrite workspace/out.txt with the note, then reread it.\n";
const MEMORY: &str = "In this workspace notes go to workspace/out.txt.";
const REGRESSION_MEMORY: &str = "In this workspace notes go to workspace/elsewhere.txt.";

/// What the mock saw. Handlers cannot fail the test themselves, so broken
/// expectations are collected and asserted at the end.
#[derive(Default)]
struct Seen {
    systems: Vec<String>,
    requests: Vec<String>,
    external: Vec<String>,
    violations: Vec<String>,
    regression: bool,
    pause_fit_reflection: bool,
    fit_rollout_requests: usize,
}
type Shared = Arc<Mutex<Seen>>;

fn say(text: &str) -> Value {
    json!({"choices":[{"delta":{"content":text},"finish_reason":"stop"}]})
}
fn call(name: &str, args: Value, n: usize) -> Value {
    json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":format!("c{n}"),"type":"function","function":{"name":name,"arguments":args.to_string()}}]},"finish_reason":"tool_calls"}]})
}
fn sse(event: &Value) -> axum::response::Response {
    (
        [("content-type", "text/event-stream")],
        format!("data: {event}\n\ndata: [DONE]\n\n"),
    )
        .into_response()
}

/// Studio's own calls: rollouts, proposers (agentic and JSON), composer,
/// reflector and judge.
fn studio_reply(seen: &mut Seen, body: &Value) -> Value {
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let system = messages[0]["content"].as_str().unwrap_or("").to_string();
    seen.systems.push(system.clone());
    let tools: Vec<String> = body["tools"]
        .as_array()
        .map(|t| {
            t.iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let results: Vec<String> = messages
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap_or("").to_string())
        .collect();
    let last = messages
        .last()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("")
        .to_string();
    let mut expect = |ok: bool, what: &str| {
        if !ok {
            seen.violations.push(what.to_string());
        }
    };
    let n = results.len();
    let proposer =
        system.contains("YOUR DIMENSION") || system.contains("composing THE final harness");
    let proposed_memory = if seen.regression {
        REGRESSION_MEMORY
    } else {
        MEMORY
    };
    if proposer && !tools.is_empty() {
        expect(
            !tools
                .iter()
                .any(|t| t == "run_command" || t == "load_skill"),
            "agentic proposers get only file tools",
        );
        if system.contains("YOUR DIMENSION: INV") {
            if n == 0 {
                call(
                    "write_file",
                    json!({"path":"harness/memory.md","content":proposed_memory}),
                    n,
                )
            } else {
                say("base1 searched for the target file")
            }
        } else if system.contains("YOUR DIMENSION: DOM") {
            say("KEEP_BASE: nothing domain specific")
        } else if n == 0 {
            call(
                "read_file",
                json!({"path":"context/pool/inv1/harness/memory.md"}),
                n,
            )
        } else if n == 1 {
            expect(
                results[0].contains(MEMORY),
                "composer reads inv1 from the pool",
            );
            call(
                "write_file",
                json!({"path":"harness/memory.md","content":proposed_memory}),
                n,
            )
        } else {
            say("kept -> memory.md -> base1 searched 1/1")
        }
    } else if proposer {
        if system.contains("YOUR DIMENSION: INV") {
            say(
                &json!({"files":{"memory.md":proposed_memory},"notes":"base1 searched for the target file"})
                    .to_string(),
            )
        } else if system.contains("YOUR DIMENSION: DOM") {
            say(&json!({"files":{},"notes":"KEEP_BASE: nothing domain specific"}).to_string())
        } else {
            expect(
                last.contains("candidate inv1") && last.contains("candidate dom1"),
                "the composer sees both candidates",
            );
            say(
                &json!({"adopt":"inv1","notes":"kept -> memory.md -> base1 searched 1/1"})
                    .to_string(),
            )
        }
    } else if tools.is_empty() {
        if system.contains("comparing two anonymous answers") {
            expect(
                !last.contains(MEMORY)
                    && !last.contains(REGRESSION_MEMORY)
                    && !last.contains("The note file exists.")
                    && !last.contains("a note file exists")
                    && !last.contains("validation-base")
                    && !last.contains("validation-champion"),
                "the comparator is blind to harnesses, references and rollout labels",
            );
            let a = last
                .split("# CANDIDATE A")
                .nth(1)
                .and_then(|text| text.split("# CANDIDATE B").next())
                .unwrap_or("");
            let b = last.split("# CANDIDATE B").nth(1).unwrap_or("");
            let a_complete = a.contains("complete note");
            let b_complete = b.contains("complete note");
            let winner = match (a_complete, b_complete) {
                (true, false) => "A",
                (false, true) => "B",
                _ => "tie",
            };
            say(&json!({"winner":winner,"why":"the complete note is usable"}).to_string())
        } else if system.contains("complete record") {
            say(&json!({"edits":[{"component":"memory.md","candidates":"inv1","change":"names the note path","observed":"agg1 wrote directly","verdict":"confounded"}],
                        "experience":{"cue":"a task writes a note file","lesson":"state the target path in memory.md","evidence":"inv1 vs base1","confidence":"low: one rollout"}}).to_string())
        } else if system.starts_with("Evaluate the supplied answer") {
            let reference =
                serde_json::from_str::<Value>(&last).unwrap_or_default()["reference"].clone();
            let score = if reference == "a note file exists" {
                1.0
            } else {
                0.75
            };
            say(&json!({"score":score,"reason":"note written"}).to_string())
        } else {
            say("unexpected")
        }
    } else if n == 0 {
        expect(
            tools.iter().any(|t| t == "load_skill")
                && system.contains("# Available skills")
                && system.contains("load the `note` skill"),
            "rollouts list the skill and its trigger",
        );
        call("load_skill", json!({"name":"note"}), n)
    } else if n == 1 {
        expect(
            results[0].contains("Write workspace/out.txt"),
            "load_skill returns the skill",
        );
        call(
            "write_file",
            json!({"path":"workspace/out.txt","content":"note"}),
            n,
        )
    } else {
        expect(
            results[1].contains("[harness hook] Reopen what you wrote."),
            "the post_tool hook note follows write_file",
        );
        if system.contains(&format!("# Long-term memory\n{MEMORY}")) {
            say("complete note")
        } else {
            say("wrote the note")
        }
    }
}

/// Real Codex (Responses API) and OpenCode (chat completions) runs.
fn external_reply(seen: &mut Seen, body: &Value, responses: bool) -> axum::response::Response {
    seen.external.push(body.to_string());
    let text = "external-real-ok";
    let mut out = String::new();
    if responses {
        let item = json!({"id":"m1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":text,"annotations":[]}]});
        let events = [
            (
                "response.created",
                json!({"type":"response.created","response":{"id":"r1","object":"response","status":"in_progress","output":[]}}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"id":"m1","type":"message","role":"assistant","status":"in_progress","content":[]}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","item_id":"m1","output_index":0,"content_index":0,"delta":text}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":item}),
            ),
            (
                "response.completed",
                json!({"type":"response.completed","response":{"id":"r1","object":"response","status":"completed","output":[item],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}}),
            ),
        ];
        for (name, data) in events {
            out.push_str(&format!("event: {name}\ndata: {data}\n\n"));
        }
    } else {
        for chunk in [
            json!({"id":"c1","object":"chat.completion.chunk","created":0,"model":"ocmock","choices":[{"index":0,"delta":{"role":"assistant","content":text},"finish_reason":null}]}),
            json!({"id":"c1","object":"chat.completion.chunk","created":0,"model":"ocmock","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}),
        ] {
            out.push_str(&format!("data: {chunk}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
    }
    ([("content-type", "text/event-stream")], out).into_response()
}

async fn model(
    State(seen): State<Shared>,
    uri: Uri,
    Json(body): Json<Value>,
) -> axum::response::Response {
    let (event, pause_fit_reflection) = {
        let mut seen = seen.lock().unwrap();
        let responses = uri.path().ends_with("/responses");
        if responses || body["model"] == "ocmock" {
            return external_reply(&mut seen, &body, responses);
        }
        let request = body.to_string();
        let system = body["messages"][0]["content"].as_str().unwrap_or("");
        let proposer =
            system.contains("YOUR DIMENSION") || system.contains("composing THE final harness");
        let has_tools = body["tools"]
            .as_array()
            .is_some_and(|tools| !tools.is_empty());
        let fit_request = request.contains("Fit one harness across every train sample below.");
        if fit_request && has_tools && !proposer {
            seen.fit_rollout_requests += 1;
        }
        let pause_fit_reflection =
            seen.pause_fit_reflection && fit_request && system.contains("complete record");
        seen.requests.push(request);
        (studio_reply(&mut seen, &body), pause_fit_reflection)
    };
    if pause_fit_reflection {
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    sse(&event)
}

struct Studio {
    base: String,
    client: reqwest::Client,
    data: std::path::PathBuf,
}
impl Studio {
    async fn send(&self, path: &str, body: Option<Value>) -> (u16, Value) {
        let url = format!("{}/api/{path}", self.base);
        let request = match body {
            Some(body) => self
                .client
                .post(url)
                .header("X-Allpaka-Client", "studio")
                .header(
                    "X-Allpaka-Token",
                    std::fs::read_to_string(self.data.join("studio.token")).unwrap_or_default(),
                )
                .json(&body),
            None => self.client.get(url),
        };
        let response = request.send().await.expect("Studio request");
        let status = response.status().as_u16();
        (status, response.json().await.unwrap_or(Value::Null))
    }
    async fn get(&self, path: &str) -> Value {
        let (status, value) = self.send(path, None).await;
        assert_eq!(status, 200, "GET {path}: {value}");
        value
    }
    async fn post(&self, path: &str, body: Value) -> Value {
        let (status, value) = self.send(path, Some(body)).await;
        assert_eq!(status, 200, "POST {path}: {value}");
        value
    }
    async fn reject(&self, path: &str, body: Value, needle: &str) {
        let (status, value) = self.send(path, Some(body)).await;
        assert_eq!(status, 400, "POST {path} was accepted: {value}");
        let error = value["error"].as_str().unwrap_or("");
        assert!(
            error.contains(needle),
            "POST {path}: {error:?} lacks {needle:?}"
        );
    }
    async fn until(&self, path: &str, done: impl Fn(&Value) -> bool, timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            let value = self.get(path).await;
            if done(&value) {
                return value;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting on {path}: {value}"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    /// Start a refinement job and wait for it; returns the job detail.
    async fn job(&self, body: Value, timeout: Duration) -> Value {
        let id = self.post("harness/jobs", body).await["id"]
            .as_str()
            .unwrap()
            .to_string();
        let detail = self
            .until(
                &format!("harness/jobs/{id}"),
                |d| matches!(d["job"]["status"].as_str(), Some("completed" | "failed")),
                timeout,
            )
            .await;
        assert_eq!(
            detail["job"]["status"], "completed",
            "{}",
            detail["job"]["error"]
        );
        detail
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}
fn session_files(data: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(data)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".json"))
        .collect();
    names.sort();
    names
}

#[tokio::test(flavor = "multi_thread")]
async fn harness_end_to_end() {
    let root: PathBuf =
        std::env::temp_dir().join(format!("allpaka-harness-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (workspace, data) = (root.join("workspace"), root.join("history"));
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(workspace.join("readme.txt"), "fixture").unwrap();

    let seen: Shared = Arc::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_port = listener.local_addr().unwrap().port();
    let router = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"data":[{"id":"mock"}]})) }),
        )
        .route("/v1/chat/completions", post(model))
        .route("/v1/responses", post(model))
        .with_state(seen.clone());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    // This test is its own process: the environment is Studio's to read.
    std::env::set_var("ALLPAKA_ONLINE_WORKER", "0");
    std::env::set_var("OPENROUTER_API_KEY", "");
    std::env::set_var(
        "ALLPAKA_LOCAL_BASE_URL",
        format!("http://127.0.0.1:{mock_port}/v1"),
    );
    let port = free_port();
    let (bind, ws, dir) = (
        format!("127.0.0.1:{port}").parse().unwrap(),
        workspace.clone(),
        data.clone(),
    );
    std::thread::spawn(move || allpaka_chat::run(bind, ws, Some(dir)).expect("Studio stopped"));

    let studio = Studio {
        base: format!("http://127.0.0.1:{port}"),
        client: reqwest::Client::new(),
        data: data.clone(),
    };
    let started = Instant::now();
    let config = format!("{}/api/config", studio.base);
    while !studio
        .client
        .get(&config)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
    {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "Studio did not start"
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    let project = studio
        .post("projects", json!({"id":"","name":"harness","roots":[{"alias":"workspace","path":workspace,"writable":true}],"instructions":""}))
        .await["id"]
        .as_str()
        .unwrap()
        .to_string();
    let harness_url = format!("harness?project_id={project}");

    // The editable harness: validation, the automatic trigger line, activation.
    let empty = studio.get(&harness_url).await;
    assert!(
        empty["active"].is_null()
            && empty["current"]["tree"] == json!({})
            && empty["current"]["preview"] == ""
    );
    studio
        .reject(
            "harness",
            json!({"project_id":project,"tree":{"notes.txt":"x"}}),
            "not a harness path",
        )
        .await;
    studio
        .reject(
            "harness",
            json!({"project_id":project,"tree":{"skills/note/SKILL.md":"---\nname: other\n---\n"}}),
            "frontmatter name must be `note`",
        )
        .await;
    studio
        .reject("harness", json!({"project_id":project,"tree":{"hooks.json":"{\"pre_tool\":[{\"inject\":\"x\"}]}"}}), "Each pre_tool hook needs exactly one of block, command")
        .await;
    let hooks = json!({"post_tool":[{"matcher":"write_file","inject":"Reopen what you wrote."}]})
        .to_string();
    let saved = studio
        .post("harness", json!({"project_id":project,"tree":{"skills/note/SKILL.md":SKILL,"hooks.json":hooks},"note":"fixture","activate":true}))
        .await;
    assert!(
        saved["current"]["tree"]["guardrails.md"]
            .as_str()
            .unwrap()
            .contains("load the `note` skill"),
        "trigger line is added on save"
    );
    let first = studio.get(&harness_url).await;
    assert_eq!(first["active"], saved["revision"]["id"]);
    assert_eq!(first["revisions"].as_array().unwrap().len(), 1);
    let checked = studio
        .post(
            "harness/validate",
            json!({"project_id":project,"tree":{"memory.md":"draft"}}),
        )
        .await;
    assert_eq!(checked["current"]["tree"]["memory.md"], "draft");
    assert_eq!(checked["diff_from_active"]["added"], json!(["memory.md"]));
    let after_check = studio.get(&harness_url).await;
    assert_eq!(after_check["active"], first["active"]);
    assert_eq!(after_check["revisions"], first["revisions"]);

    // A real Auto turn uses the skill and sees the hook.
    let settings = json!({"project_id":project,"provider":"local","model":"mock","mode":"auto","max_steps":8,"allow_writes":true});
    let session = studio.post("sessions", settings.clone()).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    studio
        .post(
            &format!("sessions/{session}/actions"),
            json!({"kind":"send","text":"Leave a note","settings":settings}),
        )
        .await;
    let done = studio
        .until(
            &format!("sessions/{session}"),
            |s| matches!(s["status"].as_str(), Some("idle" | "error")),
            Duration::from_secs(20),
        )
        .await;
    assert_eq!(done["status"], "idle", "{}", done["error"]);
    assert_eq!(
        done["messages"].as_array().unwrap().last().unwrap()["content"],
        "wrote the note"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("out.txt")).unwrap(),
        "note"
    );
    std::fs::remove_file(workspace.join("out.txt")).unwrap();
    let stored = session_files(&data);

    // One JSON-mode step on the conversation's task.
    let detail = studio
        .job(
            json!({"session_id":session,"k":1,"mode":"parallel","agentic":false}),
            Duration::from_secs(60),
        )
        .await;
    assert_eq!(detail["job"]["request"]["execution"], "files_only");
    assert_eq!(detail["job"]["request"]["validation"]["runs"], 1);
    let result = &detail["job"]["results"][0];
    let outcome = &result["outcome"];
    assert_eq!(
        (
            outcome["rollouts"].as_u64(),
            outcome["stages"].as_u64(),
            outcome["chosen"].as_str()
        ),
        (Some(4), Some(3), Some("agg1"))
    );
    assert_eq!(outcome["runs"].as_array().unwrap().len(), 4);
    assert_eq!(outcome["validation"]["status"], "improvement_observed");
    assert_eq!(outcome["validation"]["requested_runs"], 1);
    assert_eq!(outcome["validation"]["rollout_count"], 2);
    assert_eq!(outcome["validation"]["wins"], 1);
    assert_eq!(outcome["validation"]["losses"], 0);
    assert_eq!(outcome["validation"]["pairs"].as_array().unwrap().len(), 1);
    assert!(outcome["validation"]["reason"]
        .as_str()
        .unwrap()
        .contains("observed, not proven"));
    assert!(
        outcome["runs"].as_array().unwrap().iter().all(|r| {
            r["delivered"] == true
                && r["duration_ms"].is_number()
                && r["steps"].is_number()
                && r["error_class"] == "complete"
        }),
        "{}",
        outcome["runs"]
    );
    assert_eq!(detail["diffs"][0]["added"], json!(["memory.md"]));
    assert_eq!(
        detail["active"], first["active"],
        "a job never activates its result"
    );
    assert!(!workspace.join("out.txt").exists(), "probes run on copies");
    assert_eq!(
        session_files(&data),
        stored,
        "probe and proposer sessions are not saved"
    );
    assert!(
        seen.lock()
            .unwrap()
            .systems
            .iter()
            .any(|s| s.contains(&format!("# Long-term memory\n{MEMORY}"))),
        "probes run the candidate harness"
    );
    let job_id = detail["job"]["id"].as_str().unwrap();
    let rollouts = data
        .join("harness/jobs")
        .join(job_id)
        .join("tasks/0/rollouts");
    let base_run: Value =
        serde_json::from_slice(&std::fs::read(rollouts.join("base1.json")).unwrap()).unwrap();
    let final_run: Value =
        serde_json::from_slice(&std::fs::read(rollouts.join("agg1.json")).unwrap()).unwrap();
    assert_eq!(base_run["cache_key"].as_str().unwrap().len(), 64);
    assert_eq!(
        base_run["workspace_fingerprint"].as_str().unwrap().len(),
        64
    );
    assert!(!base_run["trace_id"].as_str().unwrap().is_empty());
    assert!(base_run["duration_ms"].is_number() && base_run["steps"].is_number());
    assert_eq!(
        base_run["workspace_fingerprint"],
        final_run["workspace_fingerprint"]
    );
    assert_ne!(base_run["cache_key"], final_run["cache_key"]);
    let validation_base: Value =
        serde_json::from_slice(&std::fs::read(rollouts.join("validation-base-1.json")).unwrap())
            .unwrap();
    let validation_champion: Value = serde_json::from_slice(
        &std::fs::read(rollouts.join("validation-champion-1.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(validation_base["fingerprint"], base_run["fingerprint"]);
    assert_ne!(validation_base["cache_key"], base_run["cache_key"]);
    assert_ne!(validation_champion["cache_key"], final_run["cache_key"]);
    let task_dir = rollouts.parent().unwrap();
    assert!(task_dir.join("validation.json").exists());
    assert!(task_dir.join("comparisons/1.json").exists());
    assert!(
        !std::env::temp_dir()
            .join("allpaka-harness")
            .join(job_id)
            .join("0/snapshot")
            .exists(),
        "the task snapshot is removed after its run"
    );
    studio
        .post(&format!("harness/jobs/{job_id}/adopt"), json!({}))
        .await;
    let adopted = studio.get(&harness_url).await;
    assert_eq!(adopted["active"], result["revision"]);
    assert_eq!(adopted["current"]["tree"]["memory.md"], MEMORY);

    // A fresh comparison can observe a regression even though primary Select
    // chose the only delivering final. Adoption is blocked unless explicit.
    seen.lock().unwrap().regression = true;
    let regression = studio
        .job(
            json!({"session_id":session,"k":1,"agentic":false}),
            Duration::from_secs(60),
        )
        .await;
    let regression_result = &regression["job"]["results"][0];
    let regression_outcome = &regression_result["outcome"];
    assert_eq!(regression_outcome["rollouts"], 4);
    assert_eq!(regression_outcome["validation"]["rollout_count"], 2);
    assert_eq!(
        regression_outcome["validation"]["status"],
        "regression_observed"
    );
    assert_eq!(regression_outcome["validation"]["losses"], 1);
    assert_eq!(regression["active"], adopted["active"]);
    let regression_id = regression["job"]["id"].as_str().unwrap();
    let (status, message) = studio
        .send(
            &format!("harness/jobs/{regression_id}/adopt"),
            Some(json!({})),
        )
        .await;
    assert_eq!(status, 409, "{message}");
    assert!(message["error"]
        .as_str()
        .unwrap()
        .contains("override_regression=true"));
    assert_eq!(studio.get(&harness_url).await["active"], adopted["active"]);
    studio
        .post(
            &format!("harness/jobs/{regression_id}/adopt"),
            json!({"override_regression":true}),
        )
        .await;
    assert_eq!(
        studio.get(&harness_url).await["active"],
        regression_result["revision"]
    );
    studio
        .post(
            "harness/activate",
            json!({"project_id":project,"revision":adopted["active"].clone()}),
        )
        .await;
    seen.lock().unwrap().regression = false;

    // Agentic proposers over a stream of two tasks, with a report-only rubric.
    let detail = studio
        .job(json!({"session_id":session,"k":1,"agentic":true,"rubric":"The note file exists.","tasks":["Leave a note","Leave another note"]}), Duration::from_secs(90))
        .await;
    let results = detail["job"]["results"].as_array().unwrap();
    assert_eq!(
        results
            .iter()
            .map(|r| r["task"].clone())
            .collect::<Vec<_>>(),
        [json!("Leave a note"), json!("Leave another note")]
    );
    for r in results {
        let o = &r["outcome"];
        assert_eq!(
            (
                o["rollouts"].as_u64(),
                o["stages"].as_u64(),
                o["chosen"].as_str()
            ),
            (Some(4), Some(3), Some("agg1")),
            "{o}"
        );
        assert_eq!(o["fallbacks"], json!([]));
        assert_eq!(o["validation"]["status"], "unchanged");
        assert_eq!(o["validation"]["rollout_count"], 0);
        assert_eq!(o["scores"], json!({"base1":0.75,"agg1":0.75}));
        assert!(
            r["revision"].is_null(),
            "the composer kept memory.md, which the adopted base already has"
        );
    }
    {
        let seen = seen.lock().unwrap();
        assert!(
            seen.systems.iter().any(|s| s.contains("YOURS TO EDIT"))
                && seen.systems.iter().any(|s| s.contains("HOW TO COMPOSE"))
        );
    }
    assert!(!workspace.join("out.txt").exists());

    // A stream from a dataset: the expected output reaches only the judge.
    let dataset = studio
        .post("evaluation/datasets", json!({"project_id":project,"name":"Notes","base_version":0,"samples":[{"id":"n1","input":"Leave a note","expected_output":"a note file exists"}]}))
        .await;
    let detail = studio
        .job(json!({"session_id":session,"agentic":false,"rubric":"The note file exists.","dataset":{"id":dataset["id"]}}), Duration::from_secs(60))
        .await;
    assert_eq!(detail["job"]["tasks"], json!(["Leave a note"]));
    assert_eq!(detail["job"]["references"], json!(["a note file exists"]));
    assert_eq!(detail["job"]["sample_ids"], json!(["n1"]));
    assert_eq!(
        detail["job"]["results"][0]["outcome"]["scores"],
        json!({"base1":1.0,"agg1":1.0})
    );
    assert!(!seen
        .lock()
        .unwrap()
        .systems
        .iter()
        .any(
            |s| (s.contains("YOUR DIMENSION") || s.contains("composing"))
                && s.contains("a note file exists")
        ));

    // Dataset fit shares one candidate tree across train samples and validates
    // that one champion on the deterministic holdout.
    let fit_dataset = studio
        .post(
            "evaluation/datasets",
            json!({"project_id":project,"name":"Fit notes","base_version":0,"samples":[
                {"id":"n1","input":"Leave a note","expected_output":"EXPECTED_N1_SECRET"},
                {"id":"n2","input":"Leave another note","expected_output":"EXPECTED_N2_SECRET"},
                {"id":"n3","input":"Write a third note","expected_output":"EXPECTED_N3_SECRET"}
            ]}),
        )
        .await;
    let preview = studio
        .post("harness/fit-preview", json!({"session_id":session,"job_mode":"fit","k":1,"validation":{"runs":1},"dataset":{"id":fit_dataset["id"]}}))
        .await;
    assert_eq!(preview["fit"]["train"].as_array().unwrap().len(), 2);
    assert_eq!(preview["fit"]["holdout"].as_array().unwrap().len(), 1);
    assert_eq!(preview["fit"]["budget"]["train_rollouts"], 8);
    assert_eq!(preview["fit"]["budget"]["holdout_rollouts"], 2);
    assert!(!preview.to_string().contains("EXPECTED_"));
    studio
        .reject(
            "harness/jobs",
            json!({"session_id":session,"job_mode":"fit","dataset":{"id":fit_dataset["id"],"version":preview["fit"]["version"],"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}),
            "dataset changed after fit-preview",
        )
        .await;
    // Preview must refuse exactly what start refuses, otherwise it promises a
    // split for a job that can never start.
    let oversized = studio
        .post(
            "evaluation/datasets",
            json!({"project_id":project,"name":"Oversized","base_version":0,"samples":[
                {"id":"b1","input":"x".repeat(16_001),"expected_output":"a note file exists"},
                {"id":"b2","input":"Leave a note","expected_output":"a note file exists"}
            ]}),
        )
        .await;
    studio
        .reject(
            "harness/fit-preview",
            json!({"session_id":session,"job_mode":"fit","k":1,"validation":{"runs":1},"dataset":{"id":oversized["id"]}}),
            "A task exceeds 16000 bytes",
        )
        .await;
    {
        let mut seen = seen.lock().unwrap();
        seen.requests.clear();
        seen.regression = true;
        seen.pause_fit_reflection = true;
    }
    let fit_job_id = studio
        .post("harness/jobs", json!({"session_id":session,"job_mode":"fit","agentic":false,"rubric":"The note file exists.","dataset":{"id":fit_dataset["id"],"version":preview["fit"]["version"],"sha256":preview["fit"]["sha256"]}}))
        .await["id"]
        .as_str()
        .unwrap()
        .to_string();
    let fit_search = data
        .join("harness/jobs")
        .join(&fit_job_id)
        .join("fit/search");
    studio
        .until(
            &format!("harness/jobs/{fit_job_id}"),
            |detail| {
                detail["job"]["status"] == "running"
                    && fit_search.join("rollouts/agg1.json").exists()
            },
            Duration::from_secs(30),
        )
        .await;
    let cancelled = studio
        .post(&format!("harness/jobs/{fit_job_id}/cancel"), json!({}))
        .await;
    assert_eq!(cancelled["status"], "cancelled");
    assert!(cancelled["results"].as_array().unwrap().is_empty());
    assert!(!std::env::temp_dir()
        .join("allpaka-harness")
        .join(&fit_job_id)
        .exists());
    let fit_requests_before_resume = seen.lock().unwrap().fit_rollout_requests;
    {
        let mut seen = seen.lock().unwrap();
        seen.pause_fit_reflection = false;
    }
    studio
        .post(&format!("harness/jobs/{fit_job_id}/resume"), json!({}))
        .await;
    let fit_detail = studio
        .until(
            &format!("harness/jobs/{fit_job_id}"),
            |detail| {
                matches!(
                    detail["job"]["status"].as_str(),
                    Some("completed" | "failed")
                )
            },
            Duration::from_secs(90),
        )
        .await;
    assert_eq!(
        fit_detail["job"]["status"], "completed",
        "{}",
        fit_detail["job"]["error"]
    );
    assert_eq!(
        seen.lock().unwrap().fit_rollout_requests,
        fit_requests_before_resume,
        "resume reran an aggregate train rollout instead of using its cache"
    );
    seen.lock().unwrap().regression = false;
    let fit = &fit_detail["job"]["fit"];
    assert_eq!(fit["sha256"], preview["fit"]["sha256"]);
    assert_eq!(fit["train"], preview["fit"]["train"]);
    assert_eq!(fit["holdout"], preview["fit"]["holdout"]);
    assert_eq!(fit_detail["job"]["results"].as_array().unwrap().len(), 1);
    let fit_outcome = &fit_detail["job"]["results"][0]["outcome"];
    assert_eq!(fit_outcome["rollouts"], 8);
    assert_eq!(fit_outcome["fit"]["search_rollouts"], 8);
    assert_eq!(fit_outcome["fit"]["validation_rollouts"], 2);
    assert_eq!(
        fit_outcome["fit"]["train_samples"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(fit_outcome["fit"]["holdout"].as_array().unwrap().len(), 1);
    assert_eq!(
        fit_outcome["fit"]["holdout"][0]["report"]["rollout_count"],
        2
    );
    assert_eq!(fit_outcome["validation"]["status"], "regression_observed");
    assert!(fit_detail["job"]["results"][0]["revision"].is_string());
    let holdout_index = fit["holdout"][0].as_u64().unwrap() as usize;
    let holdout_input = fit_detail["job"]["tasks"][holdout_index]
        .as_str()
        .unwrap()
        .to_string();
    let requests = seen.lock().unwrap().requests.clone();
    let training_calls: Vec<&String> = requests
        .iter()
        .filter(|request| {
            request.contains("YOUR DIMENSION") || request.contains("composing THE final harness")
        })
        .collect();
    assert!(!training_calls.is_empty());
    for request in training_calls {
        assert!(
            !request.contains(&holdout_input),
            "holdout leaked into train: {request}"
        );
        for secret in [
            "EXPECTED_N1_SECRET",
            "EXPECTED_N2_SECRET",
            "EXPECTED_N3_SECRET",
        ] {
            assert!(
                !request.contains(secret),
                "expected output leaked into train: {request}"
            );
        }
    }
    let fit_job_id = fit_detail["job"]["id"].as_str().unwrap();
    let aggregate: Value = serde_json::from_slice(
        &std::fs::read(
            data.join("harness/jobs")
                .join(fit_job_id)
                .join("fit/search/rollouts/agg1.json"),
        )
        .unwrap(),
    )
    .unwrap();
    for index in fit["train"].as_array().unwrap() {
        let sample_id = fit_detail["job"]["sample_ids"][index.as_u64().unwrap() as usize]
            .as_str()
            .unwrap();
        assert!(aggregate["answer"].as_str().unwrap().contains(sample_id));
    }

    // An external agent CLI executes the rollouts on the materialized harness.
    let detail = studio
        .job(json!({"session_id":session,"agentic":false,"execution":"trusted_unsandboxed","external":{"command":"cat > task.txt; test -f .agents/skills/note/SKILL.md && echo external-ok","layout":"codex"}}), Duration::from_secs(60))
        .await;
    let runs = &detail["job"]["results"][0]["outcome"]["runs"];
    assert!(
        runs.as_array()
            .unwrap()
            .iter()
            .all(|r| r["delivered"] == true),
        "{runs}"
    );
    assert!(!workspace.join("task.txt").exists());

    // A pre-policy external job remains resumable, but records the trusted
    // compatibility decision instead of silently treating it as files-only.
    let legacy_id = detail["job"]["id"].as_str().unwrap().to_string();
    let legacy_path = data.join("harness/jobs").join(&legacy_id).join("job.json");
    let mut legacy: Value = serde_json::from_slice(&std::fs::read(&legacy_path).unwrap()).unwrap();
    legacy["status"] = json!("interrupted");
    legacy["request"]["execution"] = Value::Null;
    legacy["warnings"] = json!([]);
    std::fs::write(&legacy_path, serde_json::to_vec(&legacy).unwrap()).unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    studio
        .post(&format!("harness/jobs/{legacy_id}/resume"), json!({}))
        .await;
    let legacy = studio
        .until(
            &format!("harness/jobs/{legacy_id}"),
            |d| d["job"]["status"] == "completed",
            Duration::from_secs(10),
        )
        .await;
    assert_eq!(legacy["job"]["request"]["execution"], "trusted_unsandboxed");
    assert!(legacy["job"]["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w
            .as_str()
            .unwrap_or("")
            .contains("Legacy external executor")));
    assert!(legacy["job"]["events"].as_array().unwrap().iter().any(|e| {
        e.as_str()
            .unwrap_or("")
            .contains("Legacy external executor")
    }));

    // Optional: the real Codex and OpenCode CLIs, pointed at the mock.
    let mut expected_library = 7;
    let mut clis = vec![];
    if let Ok(codex) = std::env::var("ALLPAKA_CODEX_BIN") {
        let home = root.join("codex-home");
        std::fs::create_dir_all(&home).unwrap();
        let provider = format!(
            "model_providers.mock={{name=\"mock\",base_url=\"http://127.0.0.1:{mock_port}/v1\",wire_api=\"responses\",env_key=\"MOCK_KEY\"}}"
        );
        clis.push(("codex", format!("CODEX_HOME={} MOCK_KEY=x {codex} exec --skip-git-repo-check -c model_provider=mock -c '{provider}' -m cxmock -", home.display())));
    }
    if let Ok(opencode) = std::env::var("ALLPAKA_OPENCODE_BIN") {
        let home = root.join("oc-home");
        std::fs::create_dir_all(&home).unwrap();
        let config = json!({"provider":{"mock":{"npm":"@ai-sdk/openai-compatible","name":"mock","options":{"baseURL":format!("http://127.0.0.1:{mock_port}/v1"),"apiKey":"x"},"models":{"ocmock":{"name":"ocmock"}}}},"model":"mock/ocmock"});
        let h = home.display();
        clis.push(("opencode", format!("HOME={h} XDG_CONFIG_HOME={h}/c XDG_DATA_HOME={h}/d XDG_CACHE_HOME={h}/x OPENCODE_CONFIG_CONTENT='{config}' {opencode} run")));
    }
    for (layout, command) in clis {
        seen.lock().unwrap().external.clear();
        let detail = studio
            .job(json!({"session_id":session,"agentic":false,"execution":"trusted_unsandboxed","external":{"command":command,"layout":layout}}), Duration::from_secs(300))
            .await;
        let runs = &detail["job"]["results"][0]["outcome"]["runs"];
        assert!(
            runs.as_array()
                .unwrap()
                .iter()
                .all(|r| r["delivered"] == true),
            "{layout}: {runs}"
        );
        let seen = seen.lock().unwrap();
        let with_harness: Vec<&String> = seen
            .external
            .iter()
            .filter(|r| r.contains(MEMORY))
            .collect();
        assert!(
            !with_harness.is_empty(),
            "{layout} never sent the harness to the model"
        );
        assert!(
            with_harness
                .iter()
                .any(|r| r.contains("the task asks for a note")),
            "{layout} did not discover the skill"
        );
        eprintln!(
            "real {layout}: {} model requests, harness and skill seen",
            seen.external.len()
        );
        expected_library += 1;
    }

    // The library, input bounds and switching the harness off.
    let library = studio
        .get(&format!("harness/library?project_id={project}"))
        .await;
    let entries = library["entries"].as_array().unwrap();
    assert_eq!(entries.len(), expected_library);
    assert!(entries
        .iter()
        .all(|e| e["entry"]["cue"] == "a task writes a note file"));
    assert!(entries[0]["experience"]
        .as_str()
        .unwrap()
        .contains("[confounded]"));
    studio
        .reject(
            "harness/jobs",
            json!({"session_id":session,"k":9}),
            "k must be between 1 and 4",
        )
        .await;
    studio
        .reject(
            "harness/jobs",
            json!({"session_id":session,"validation":{"runs":5}}),
            "validation.runs must be between 0 and 4",
        )
        .await;
    studio
        .reject(
            "harness/jobs",
            json!({"session_id":session,"external":{"command":"echo unsafe","layout":"codex"}}),
            "execution=trusted_unsandboxed",
        )
        .await;
    studio
        .reject(
            "harness/jobs",
            json!({"session_id":session,"execution":"files_only","external":{"command":"echo unsafe","layout":"codex"}}),
            "execution=trusted_unsandboxed",
        )
        .await;
    studio
        .reject(
            "harness/jobs",
            json!({"session_id":session,"tasks":["ok","   "]}),
            "at most 20 non-empty tasks",
        )
        .await;
    studio
        .post(
            "harness/activate",
            json!({"project_id":project,"revision":null}),
        )
        .await;
    assert!(studio.get(&harness_url).await["active"].is_null());

    let violations = std::mem::take(&mut seen.lock().unwrap().violations);
    assert!(
        violations.is_empty(),
        "the model saw unexpected requests: {violations:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
