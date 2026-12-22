use crate::types::{Effort, Message, Settings};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[derive(Clone)]
pub struct Provider {
    pub id: String,
    pub name: String,
    pub base: String,
    pub key: String,
    pub env: String,
    pub anthropic: bool,
    pub custom: bool,
    pub key_source: String,
    pub key_error: Option<String>,
    pub saved: bool,
    pub workspace_id: String,
    pub(crate) model_limits: std::sync::Arc<std::sync::Mutex<BTreeMap<String, u32>>>,
}
#[derive(Serialize)]
pub struct PublicProvider {
    pub id: String,
    pub name: String,
    pub configured: bool,
    pub key_env: String,
    pub custom: bool,
    pub key_source: String,
    pub key_error: Option<String>,
    pub saved: bool,
    pub workspace_id: String,
}
impl Provider {
    pub fn public(&self) -> PublicProvider {
        PublicProvider {
            id: self.id.clone(),
            name: self.name.clone(),
            configured: self.id == "local" || self.custom || !self.key.is_empty(),
            key_env: self.env.clone(),
            custom: self.custom,
            key_source: self.key_source.clone(),
            key_error: self.key_error.clone(),
            saved: self.saved,
            workspace_id: self.workspace_id.clone(),
        }
    }
}
pub fn max_output_limit(provider: &str, model: &str) -> u32 {
    if provider == "deepseek"
        && ["deepseek-v4-pro", "deepseek-flash", "deepseek-v4-flash"].contains(&model)
    {
        393216
    } else {
        131072
    }
}

/// Resolve configured fallback routes against currently available providers.
pub(crate) fn resolve_fallback_routes(
    providers: &[Provider],
    base: &Settings,
) -> Result<Vec<(Provider, Settings)>> {
    let mut routes = Vec::with_capacity(base.fallbacks.len());
    for fb in &base.fallbacks {
        let p = providers
            .iter()
            .find(|p| p.id == fb.provider)
            .cloned()
            .with_context(|| format!("Unknown fallback provider: {}", fb.provider))?;
        let mut s = base.clone();
        s.provider = fb.provider.clone();
        s.model = fb.model.trim().to_string();
        s.max_output_tokens = s
            .max_output_tokens
            .min(max_output_limit(&s.provider, &s.model));
        s.fallbacks.clear();
        routes.push((p, s));
    }
    Ok(routes)
}

/// Fallback routing only applies to failures another provider could plausibly
/// avoid: timeouts, connection errors, HTTP 429/5xx and a stream that
/// disconnected mid-response. Auth, validation and 4xx errors are returned as is.
pub(crate) fn is_failover_eligible(err: &anyhow::Error) -> bool {
    for cause in err.chain() {
        if let Some(e) = cause.downcast_ref::<reqwest::Error>() {
            if e.is_timeout() || e.is_connect() || e.is_body() || e.is_request() {
                return true;
            }
            if let Some(status) = e.status() {
                return status.as_u16() == 429 || status.is_server_error();
            }
        }
        if cause.is::<tokio::time::error::Elapsed>() {
            return true;
        }
    }
    let text = err.to_string();
    if text.contains("Provider stream disconnected")
        || text.starts_with("Provider connection failed")
    {
        return true;
    }
    text.split("HTTP ")
        .skip(1)
        .filter_map(|rest| rest.get(..3)?.parse::<u16>().ok())
        .any(|code| code == 429 || (500..600).contains(&code))
}

pub fn defaults() -> Vec<Provider> {
    [
        (
            "openai",
            "OpenAI / ChatGPT",
            "https://api.openai.com/v1",
            "OPENAI_API_KEY",
            false,
        ),
        (
            "anthropic",
            "Claude",
            "https://api.anthropic.com/v1",
            "ANTHROPIC_API_KEY",
            true,
        ),
        (
            "deepseek",
            "DeepSeek",
            "https://api.deepseek.com/v1",
            "DEEPSEEK_API_KEY",
            false,
        ),
        (
            "kimi",
            "Kimi",
            "https://api.moonshot.ai/v1",
            "MOONSHOT_API_KEY",
            false,
        ),
        ("xai", "Grok", "https://api.x.ai/v1", "XAI_API_KEY", false),
        (
            "gemini",
            "Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "GEMINI_API_KEY",
            false,
        ),
        (
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1",
            "OPENROUTER_API_KEY",
            false,
        ),
        (
            "local",
            "allpaka local",
            "http://127.0.0.1:8099/v1",
            "ALLPAKA_LOCAL_API_KEY",
            false,
        ),
    ]
    .into_iter()
    .map(|(id, name, base, env, anthropic)| Provider {
        id: id.into(),
        name: name.into(),
        base: if id == "local" {
            std::env::var("ALLPAKA_LOCAL_BASE_URL").unwrap_or(base.into())
        } else {
            base.into()
        },
        key: std::env::var(env).unwrap_or_default(),
        key_source: if std::env::var(env).is_ok_and(|v| !v.is_empty()) {
            "environment"
        } else {
            "none"
        }
        .into(),
        key_error: None,
        saved: false,
        workspace_id: if anthropic {
            std::env::var("ANTHROPIC_WORKSPACE_ID").unwrap_or_default()
        } else {
            String::new()
        },
        model_limits: Default::default(),
        env: env.into(),
        anthropic,
        custom: false,
    })
    .collect()
}
pub fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(300))
        .redirect(reqwest::redirect::Policy::none())
        .build()?)
}
fn request(
    client: &reqwest::Client,
    p: &Provider,
    method: reqwest::Method,
    route: &str,
) -> reqwest::RequestBuilder {
    let r = client.request(method, format!("{}{route}", p.base.trim_end_matches('/')));
    let r = if p.id == "openrouter" {
        r.header("X-OpenRouter-Title", "allpaka Studio")
    } else {
        r
    };
    if p.anthropic {
        let r = r
            .header("x-api-key", &p.key)
            .header("anthropic-version", "2023-06-01");
        if p.workspace_id.is_empty() {
            r
        } else {
            r.header("anthropic-workspace-id", &p.workspace_id)
        }
    } else if !p.key.is_empty() {
        r.bearer_auth(&p.key)
    } else {
        r
    }
}
fn require_api_key(p: &Provider) -> Result<()> {
    if !p.custom && p.id != "local" && p.key.trim().is_empty() {
        bail!(
            "{} API key is not configured. Add it in Connections or set {} before starting Studio.",
            p.name,
            p.env
        );
    }
    Ok(())
}

pub async fn models(client: &reqwest::Client, p: &Provider) -> Result<Vec<Value>> {
    require_api_key(p)?;
    let mut catalog = Vec::new();
    let mut after_id = None;
    let mut cursors = std::collections::BTreeSet::new();
    loop {
        let mut req = request(client, p, reqwest::Method::GET, "/models");
        if p.anthropic {
            req = req.query(&[("limit", "100")]);
            if let Some(cursor) = &after_id {
                req = req.query(&[("after_id", cursor)]);
            }
        }
        let r = req.send().await?;
        if !r.status().is_success() {
            let status = r.status();
            if p.anthropic && status == reqwest::StatusCode::BAD_REQUEST {
                let detail = r.json::<Value>().await.unwrap_or(Value::Null);
                if detail["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("anthropic-workspace-id"))
                {
                    bail!("Claude requires a Workspace ID for this API key. Set Claude Workspace ID in Connections or ANTHROPIC_WORKSPACE_ID.");
                }
            }
            bail!("{}: HTTP {} while listing models", p.name, status);
        }
        let value: Value = r.json().await?;
        let page = value["data"]
            .as_array()
            .context("Provider returned no model catalog")?;
        catalog.extend(page.iter().filter(|m| m["id"].is_string()).map(|m| {
            let name = m.get("name").filter(|v| v.is_string())
                .or_else(|| m.get("display_name").filter(|v| v.is_string()));
            let output_limit = m.get("max_tokens").and_then(Value::as_u64);
            let top_provider = if p.anthropic && output_limit.is_some() {
                json!({"max_completion_tokens":output_limit})
            } else { m["top_provider"].clone() };
            json!({"id":m["id"],"name":name,"context_length":m.get("context_length").or_else(|| m.get("max_input_tokens")),"max_output_tokens":output_limit,"pricing":m["pricing"],"architecture":m["architecture"],"supported_parameters":m["supported_parameters"],"top_provider":top_provider})
        }));
        if !p.anthropic || value["has_more"] != true {
            break;
        }
        let cursor = value["last_id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .context("Claude model catalog has more pages but no cursor")?;
        if page.is_empty() || !cursors.insert(cursor.to_owned()) || cursors.len() >= 100 {
            bail!("Claude model catalog pagination did not finish");
        }
        after_id = Some(cursor.to_owned());
    }
    catalog.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    if p.anthropic {
        *p.model_limits
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = catalog
            .iter()
            .filter_map(|m| {
                let limit = u32::try_from(m["max_output_tokens"].as_u64()?).ok()?;
                (limit > 0).then(|| (m["id"].as_str().unwrap().to_owned(), limit))
            })
            .collect();
    }
    Ok(catalog)
}

#[cfg(test)]
pub fn body(
    p: &Provider,
    model: &str,
    system: &str,
    messages: &[Message],
    tools: &[Value],
    max_output_tokens: u32,
) -> Value {
    body_with_effort(p, model, system, messages, tools, max_output_tokens, None)
}

/// Anthropic thinking budget for `effort`, kept below `max_tokens` with room for the answer.
fn thinking_budget(effort: Effort, max_output_tokens: u32) -> Option<u32> {
    let budget = effort
        .thinking_budget()
        .min(max_output_tokens.saturating_sub(1024));
    (budget >= 1024).then_some(budget)
}

pub fn body_with_effort(
    p: &Provider,
    model: &str,
    system: &str,
    messages: &[Message],
    tools: &[Value],
    max_output_tokens: u32,
    effort: Option<Effort>,
) -> Value {
    if p.anthropic {
        let mut wire: Vec<Value> = vec![];
        for m in messages {
            let (role, blocks) = match m.role.as_str() {
                "tool" => (
                    "user",
                    vec![
                        json!({"type":"tool_result", "tool_use_id":m.tool_call_id, "content":m.content}),
                    ],
                ),
                "assistant" => {
                    let mut b = vec![];
                    // Signed thinking blocks must lead the turn and only replay to the model that made them.
                    if m.provider.as_deref() == Some(p.id.as_str())
                        && m.model.as_deref() == Some(model)
                        && !m.truncated
                    {
                        b.extend(
                            m.reasoning_details
                                .iter()
                                .filter(|d| {
                                    d["type"] == "thinking" && d["signature"].is_string()
                                        || d["type"] == "redacted_thinking"
                                })
                                .cloned(),
                        );
                    }
                    if !m.content.is_empty() {
                        b.push(json!({"type":"text","text":m.content}));
                    }
                    for c in &m.tool_calls {
                        b.push(json!({"type":"tool_use","id":c["id"],"name":c["function"]["name"],"input":serde_json::from_str::<Value>(c["function"]["arguments"].as_str().unwrap_or("{}")).unwrap_or(json!({}))}));
                    }
                    ("assistant", b)
                }
                _ => {
                    let mut b = vec![];
                    for i in &m.images {
                        b.push(json!({"type":"image","source":{"type":"base64","media_type":i.mime,"data":i.data}}));
                    }
                    if !m.content.is_empty() {
                        b.push(json!({"type":"text","text":m.content}));
                    }
                    ("user", b)
                }
            };
            if blocks.is_empty() {
                continue;
            }
            if let Some(last) = wire.last_mut().filter(|last| last["role"] == role) {
                last["content"].as_array_mut().unwrap().extend(blocks);
            } else {
                wire.push(json!({"role":role,"content":blocks}));
            }
        }
        let mut body = json!({"model":model,"system":system,"messages":wire,"max_tokens":max_output_tokens,"stream":true});
        if !tools.is_empty() {
            body["tools"] = json!(tools.iter().map(|t| json!({"name":t["function"]["name"],"description":t["function"]["description"],"input_schema":t["function"]["parameters"]})).collect::<Vec<_>>());
        }
        if let Some(budget) = effort.and_then(|e| thinking_budget(e, max_output_tokens)) {
            body["thinking"] = json!({"type":"enabled","budget_tokens":budget});
        }
        body
    } else {
        let mut wire = vec![json!({"role":"system","content":system})];
        for m in messages {
            if m.content.is_empty() && m.tool_calls.is_empty() && m.images.is_empty() {
                continue;
            }
            let mut obj = serde_json::Map::new();
            obj.insert("role".into(), json!(m.role));
            if !m.images.is_empty() {
                let mut content = vec![json!({"type":"text","text":m.content})];
                for i in &m.images {
                    content.push(json!({"type":"image_url","image_url":{"url":format!("data:{};base64,{}",i.mime,&*i.data)}}));
                }
                obj.insert("content".into(), Value::Array(content));
            } else {
                obj.insert("content".into(), json!(m.content));
            }
            if !m.tool_calls.is_empty() {
                let allow_extra = p.id == "gemini" && m.provider.as_deref() == Some(p.id.as_str());
                let calls = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        if allow_extra {
                            serde_json::to_value(c).unwrap()
                        } else {
                            let mut call = serde_json::to_value(c).unwrap();
                            if let Some(map) = call.as_object_mut() {
                                map.remove("extra_content");
                            }
                            call
                        }
                    })
                    .collect();
                obj.insert("tool_calls".into(), Value::Array(calls));
            }
            if let Some(id) = &m.tool_call_id {
                obj.insert("tool_call_id".into(), json!(id));
            }
            let same_router = p.id == "openrouter"
                && m.provider.as_deref() == Some(p.id.as_str())
                && m.model.as_deref() == Some(model)
                && !m.truncated;
            if same_router {
                if !m.reasoning_details.is_empty() {
                    obj.insert("reasoning_details".into(), json!(m.reasoning_details));
                } else if let Some(reasoning) = &m.reasoning_content {
                    obj.insert("reasoning".into(), json!(reasoning));
                }
            }
            if ["deepseek", "kimi"].contains(&p.id.as_str())
                && m.provider.as_deref() == Some(p.id.as_str())
            {
                if let Some(rc) = &m.reasoning_content {
                    obj.insert("reasoning_content".into(), json!(rc));
                }
            }
            wire.push(Value::Object(obj));
        }
        let mut body = json!({"model":model,"messages":wire,"stream":true});
        // Avoid unsupported temperature/reasoning defaults across model families.
        if p.id == "openai" {
            body["max_completion_tokens"] = json!(max_output_tokens);
        } else {
            body["max_tokens"] = json!(max_output_tokens);
        }
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        if matches!(p.id.as_str(), "deepseek" | "local" | "openai") {
            body["stream_options"] = json!({"include_usage": true});
        }
        if let Some(effort) = effort {
            match p.id.as_str() {
                "openai" | "xai" | "gemini" => body["reasoning_effort"] = json!(effort.as_str()),
                "openrouter" => body["reasoning"] = json!({"effort": effort.as_str()}),
                // DeepSeek, Kimi, local and custom endpoints have no portable effort knob.
                _ => {}
            }
        }
        body
    }
}

#[derive(Default)]
pub struct Accumulator {
    pub text: String,
    pub reasoning: String,
    pub reasoning_details: Vec<Value>,
    reasoning_bytes: usize,
    thinking_blocks: BTreeMap<usize, Value>,
    pub calls: BTreeMap<usize, Value>,
    pub usage: Value,
    pub done: bool,
    pub finish: String,
}
impl Accumulator {
    pub fn event(&mut self, data: &str, anthropic: bool) -> Result<String> {
        if data == "[DONE]" {
            self.done = true;
            return Ok(String::new());
        }
        let v: Value = serde_json::from_str(data).context("Invalid provider stream JSON")?;
        if v.get("error").is_some() || v["type"] == "error" {
            bail!("Provider returned a streaming error");
        }
        let mut text = String::new();
        if anthropic {
            let index = v["index"].as_u64().unwrap_or(0) as usize;
            match v["type"].as_str().unwrap_or("") {
                "content_block_start" if v["content_block"]["type"] == "tool_use" => {
                    let b = &v["content_block"];
                    self.calls.insert(index,json!({"id":b["id"],"type":"function","function":{"name":b["name"],"arguments":""}}));
                }
                "content_block_start" if v["content_block"]["type"] == "thinking" => {
                    let thinking = v["content_block"]["thinking"].as_str().unwrap_or("");
                    self.reasoning.push_str(thinking);
                    self.thinking_blocks.insert(
                        index,
                        json!({"type":"thinking","thinking":thinking,"signature":v["content_block"]["signature"].as_str().unwrap_or("")}),
                    );
                }
                "content_block_start" if v["content_block"]["type"] == "redacted_thinking" => {
                    self.reasoning_bytes += v["content_block"]["data"].as_str().map_or(0, str::len);
                    self.thinking_blocks.insert(
                        index,
                        json!({"type":"redacted_thinking","data":v["content_block"]["data"]}),
                    );
                }
                "content_block_start" if v["content_block"]["type"] == "text" => {
                    text = v["content_block"]["text"].as_str().unwrap_or("").into();
                }
                "content_block_delta" => match v["delta"]["type"].as_str().unwrap_or("") {
                    "text_delta" => text = v["delta"]["text"].as_str().unwrap_or("").into(),
                    "input_json_delta" => {
                        if let Some(c) = self.calls.get_mut(&index) {
                            append(&mut c["function"]["arguments"], &v["delta"]["partial_json"]);
                        }
                    }
                    "thinking_delta" => {
                        self.reasoning
                            .push_str(v["delta"]["thinking"].as_str().unwrap_or(""));
                        if let Some(b) = self.thinking_blocks.get_mut(&index) {
                            append(&mut b["thinking"], &v["delta"]["thinking"]);
                        }
                    }
                    "signature_delta" => {
                        if let Some(b) = self.thinking_blocks.get_mut(&index) {
                            self.reasoning_bytes +=
                                v["delta"]["signature"].as_str().map_or(0, str::len);
                            append(&mut b["signature"], &v["delta"]["signature"]);
                        }
                    }
                    _ => {}
                },
                "message_start" => self.usage = v["message"]["usage"].clone(),
                "message_delta" => {
                    self.finish = v["delta"]["stop_reason"].as_str().unwrap_or("").into();
                    if let Some(u) = v["usage"].as_object() {
                        for (k, val) in u {
                            self.usage[k] = val.clone();
                        }
                    }
                }
                "message_stop" => self.done = true,
                _ => {}
            }
        } else {
            if v.get("usage").is_some_and(|u| !u.is_null()) {
                self.usage = v["usage"].clone();
            }
            if let Some(choice) = v["choices"].as_array().and_then(|c| c.first()) {
                text = choice["delta"]["content"].as_str().unwrap_or("").into();
                self.reasoning.push_str(
                    choice["delta"]["reasoning_content"]
                        .as_str()
                        .or_else(|| choice["delta"]["reasoning"].as_str())
                        .unwrap_or(""),
                );
                if let Some(details) = choice["delta"]
                    .get("reasoning_details")
                    .filter(|v| !v.is_null())
                {
                    let details = details.as_array().context("Invalid reasoning_details")?;
                    self.reasoning_bytes += serde_json::to_vec(details)?.len();
                    if self.reasoning_bytes > 2_000_000
                        || self.reasoning_details.len() + details.len() > 16384
                    {
                        bail!("Reasoning output exceeded limit");
                    }
                    if details.iter().any(|d| !d.is_object()) {
                        bail!("Invalid reasoning detail");
                    }
                    self.reasoning_details.extend(details.iter().cloned());
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    self.finish = reason.into();
                }
                if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
                    for delta in calls {
                        let i =
                            delta["index"].as_u64().context("Tool delta has no index")? as usize;
                        let c = self.calls.entry(i).or_insert_with(|| json!({"id":"","type":"function","function":{"name":"","arguments":""}}));
                        append(&mut c["id"], &delta["id"]);
                        append(&mut c["function"]["name"], &delta["function"]["name"]);
                        append(
                            &mut c["function"]["arguments"],
                            &delta["function"]["arguments"],
                        );
                        if let Some(extra) = delta.get("extra_content") {
                            c["extra_content"] = extra.clone();
                        }
                    }
                }
            }
        }
        self.text.push_str(&text);
        if self.text.len() + self.reasoning.len() + self.reasoning_bytes > 4_000_000
            || self.thinking_blocks.len() > 1024
            || self.text.len() + self.reasoning.len() > 2_000_000
            || self.calls.len() > 64
            || self.calls.values().any(call_exceeds_limit)
        {
            bail!("Provider output exceeded limit");
        }
        Ok(text)
    }
    pub fn finish(mut self) -> Result<(Message, Value)> {
        let thinking = std::mem::take(&mut self.thinking_blocks);
        self.reasoning_details.extend(thinking.into_values());
        if !self.done {
            bail!("Provider stream disconnected before completion; partial text was retained");
        }
        if ["content_filter", "refusal"].contains(&self.finish.as_str()) {
            bail!("Provider stopped: {}", self.finish);
        }
        let truncated = ["length", "max_tokens"].contains(&self.finish.as_str());
        let mut calls: Vec<Value> = self.calls.into_values().collect();
        // Even syntactically complete calls from a truncated turn must not execute.
        let incomplete_tool_calls = if truncated {
            std::mem::take(&mut calls)
        } else {
            vec![]
        };
        for c in &mut calls {
            if c["id"].as_str().unwrap_or("").is_empty()
                || c["function"]["name"].as_str().unwrap_or("").is_empty()
            {
                bail!("Incomplete tool call");
            }
            if c["function"]["arguments"] == "" {
                c["function"]["arguments"] = json!("{}");
            }
            serde_json::from_str::<Value>(
                c["function"]["arguments"]
                    .as_str()
                    .context("Invalid tool arguments")?,
            )
            .context("Malformed tool arguments")?;
        }
        Ok((
            Message {
                role: "assistant".into(),
                truncated,
                incomplete_tool_calls,
                content: self.text,
                reasoning_details: self.reasoning_details,
                tool_calls: calls,
                reasoning_content: (!self.reasoning.is_empty()).then_some(self.reasoning),
                ..Message::default()
            },
            self.usage,
        ))
    }
}
fn call_exceeds_limit(v: &Value) -> bool {
    let base = v["id"].as_str().map_or(0, str::len)
        + v["function"]["name"].as_str().map_or(0, str::len)
        + v["function"]["arguments"].as_str().map_or(0, str::len);
    if base > 1_000_000 {
        return true;
    }
    let extra = v.get("extra_content").map_or(0, |e| {
        crate::evaluation::json_serialized_len(e).unwrap_or(0)
    });
    base + extra > 1_000_000
}
fn append(target: &mut Value, delta: &Value) {
    if let Some(s) = delta.as_str() {
        match target {
            Value::String(ref mut buf) => buf.push_str(s),
            _ => *target = Value::String(s.to_owned()),
        }
    }
}

#[derive(Debug)]
struct LocalToolsUnsupported;

impl std::fmt::Display for LocalToolsUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("This local model cannot call tools. Select a model with a ChatML or GLM template for tool use.")
    }
}
impl std::error::Error for LocalToolsUnsupported {}

// Only a known, pre-generation rejection is eligible. A local endpoint can
// also be a proxy, so never display its arbitrary response body to the user.
async fn local_bad_request(mut response: reqwest::Response) -> anyhow::Error {
    let mut bytes = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        if bytes.len() + chunk.len() > 4096 {
            break;
        }
        bytes.extend_from_slice(&chunk);
    }
    let body = serde_json::from_slice::<Value>(&bytes).unwrap_or_default();
    if body["error"] == "tools require a ChatML or GLM template"
        || body["code"] == "tools_unsupported"
    {
        return LocalToolsUnsupported.into();
    }
    if body["code"] == "images_unsupported" {
        return anyhow::anyhow!(
            "This local model cannot read images. Send text or select a vision model."
        );
    }
    anyhow::anyhow!("Local model: HTTP 400 Bad Request. Check the selected model, input and generation settings.")
}

/// Ordinary Chat can answer without optional read tools. Plans, agents,
/// explicit tool checks and jobs must never silently lose capabilities.
pub(crate) async fn generate_turn<F>(
    client: &reqwest::Client,
    provider: &Provider,
    settings: &Settings,
    system: &str,
    messages: &[Message],
    tools: &[Value],
    mut delta: F,
) -> Result<(Message, Value)>
where
    F: FnMut(String, String) + Send,
{
    let result = generate(
        client, provider, settings, system, messages, tools, &mut delta,
    )
    .await;
    if settings.mode != crate::types::Mode::Chat
        || tools.is_empty()
        || !matches!(&result, Err(e) if e.is::<LocalToolsUnsupported>())
    {
        return result;
    }
    let plain = format!("{system}\nFor this reply no tools, web access, or live data are available. Respond directly in the user's language. If current facts are required, explain the limitation. Never invent a forecast, search result or tool action.");
    let (message, mut usage) =
        generate(client, provider, settings, &plain, messages, &[], delta).await?;
    if !message.tool_calls.is_empty() {
        bail!("Unexpected tool call from a text-only local model");
    }
    if usage.is_object() {
        usage["tools_unavailable"] = json!(true);
    }
    Ok((message, usage))
}

pub async fn generate<F>(
    client: &reqwest::Client,
    provider: &Provider,
    settings: &Settings,
    system: &str,
    messages: &[Message],
    tools: &[Value],
    mut delta: F,
) -> Result<(Message, Value)>
where
    F: FnMut(String, String) + Send,
{
    require_api_key(provider)?;
    let mut max_output_tokens = settings.max_output_tokens;
    if provider.anthropic {
        if !provider
            .model_limits
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&settings.model)
        {
            models(client, provider).await?;
        }
        if let Some(limit) = provider
            .model_limits
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&settings.model)
        {
            max_output_tokens = max_output_tokens.min(*limit);
        }
    }
    let route = if provider.anthropic {
        "/messages"
    } else {
        "/chat/completions"
    };
    let mut request_body = body_with_effort(
        provider,
        &settings.model,
        system,
        messages,
        tools,
        max_output_tokens,
        settings.reasoning_effort,
    );
    if settings.json_mode
        && provider.id == "deepseek"
        && !settings.model.starts_with("deepseek-reasoner")
    {
        request_body["response_format"] = json!({"type":"json_object"});
    }
    let response = request(client, provider, reqwest::Method::POST, route)
        .json(&request_body)
        .send()
        .await
        .context("Provider connection failed")?;
    if !response.status().is_success() {
        if provider.id == "local" && response.status() == reqwest::StatusCode::BAD_REQUEST {
            return Err(local_bad_request(response).await);
        }
        // Do not echo upstream bodies: a proxy may reflect credentials or request content.
        bail!(
            "{}: HTTP {}. Check API key, model access, quota and provider limits.",
            provider.name,
            response.status()
        );
    }
    let mut stream = response.bytes_stream();
    let mut buffer = Vec::new();
    let mut cursor = 0usize;
    let mut acc = Accumulator::default();
    let mut event_data: Vec<String> = vec![];
    while let Some(chunk) = stream.next().await {
        buffer.extend_from_slice(&chunk?);
        if buffer.len() - cursor > 2_000_000 {
            bail!("Provider stream frame too large");
        }
        while let Some(end) = buffer[cursor..].iter().position(|b| *b == b'\n') {
            let line =
                std::str::from_utf8(&buffer[cursor..cursor + end])?.trim_end_matches(['\r', '\n']);
            cursor += end + 1;
            if line.is_empty() {
                if !event_data.is_empty() {
                    let reasoning_start = acc.reasoning.len();
                    let text = acc.event(&event_data.join("\n"), provider.anthropic)?;
                    event_data.clear();
                    let reasoning = acc.reasoning[reasoning_start..].to_owned();
                    if !text.is_empty() || !reasoning.is_empty() {
                        delta(text, reasoning);
                    }
                    if acc.done {
                        return acc.finish();
                    }
                }
            } else if let Some(data) = line.strip_prefix("data:") {
                if event_data.iter().map(String::len).sum::<usize>() + data.len() > 2_000_000 {
                    bail!("Provider event too large");
                }
                event_data.push(data.strip_prefix(' ').unwrap_or(data).to_owned());
            }
        }
        if cursor == buffer.len() {
            buffer.clear();
            cursor = 0;
        } else if cursor >= 65536 {
            buffer.drain(..cursor);
            cursor = 0;
        }
    }
    acc.finish()
}

use crate::credentials;
use crate::error;
use crate::state_file;
use crate::ApiResult;
use crate::App;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::Json;
use serde::Deserialize;

fn validate_workspace_id(value: &str) -> Result<()> {
    if !value.is_empty()
        && (value.len() > 200
            || !value.starts_with("wrkspc_")
            || value.len() <= 7
            || !value
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'))
    {
        bail!(
            "Claude Workspace ID must start with wrkspc_ and contain only letters, digits, _ or -"
        );
    }
    Ok(())
}

pub(crate) fn load_workspace_id(data: &std::path::Path) -> Result<String> {
    let ids: Vec<String> = state_file::load_list(
        data,
        "anthropic-workspace",
        "Claude workspace",
        |id: &String| validate_workspace_id(id),
    )?;
    Ok(ids.into_iter().next().unwrap_or_default())
}

fn save_workspace_id(data: &std::path::Path, id: &str) -> Result<()> {
    validate_workspace_id(id)?;
    state_file::save_list(data, "anthropic-workspace", &[id])
}

#[derive(Deserialize)]
pub(crate) struct Key {
    key: String,
    #[serde(default)]
    persist: bool,
    #[serde(default)]
    use_current: bool,
    #[serde(default)]
    workspace_id: Option<String>,
}
pub(crate) async fn set_key(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(mut key): Json<Key>,
) -> ApiResult<Value> {
    if key.key.len() > 4096 || key.key.chars().any(char::is_control) {
        return Err(error(StatusCode::BAD_REQUEST, "Invalid API key"));
    }
    if let Some(workspace) = &key.workspace_id {
        validate_workspace_id(workspace).map_err(crate::bad_request)?;
        if id != "anthropic" {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "Workspace ID is only supported for Claude",
            ));
        }
    }
    let _serial = app.key_mutations.lock().await;
    if key.use_current {
        if !key.key.is_empty() {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "Using the current key requires no replacement key",
            ));
        }
        key.key = app
            .providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|p| p.id == id)
            .map(|p| p.key.clone())
            .unwrap_or_default();
        if key.key.is_empty() {
            return Err(error(StatusCode::BAD_REQUEST, "No current key to save"));
        }
    }
    if !app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|p| p.id == id)
    {
        return Err(error(StatusCode::NOT_FOUND, "Unknown provider"));
    }
    if key.persist && !credentials::AVAILABLE {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "System credential storage is unavailable on this platform",
        ));
    }
    if let Some(workspace) = &key.workspace_id {
        save_workspace_id(&app.data, workspace).map_err(crate::internal)?;
        if key.use_current {
            let mut providers = app
                .providers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let p = providers.iter_mut().find(|p| p.id == id).unwrap();
            if p.saved == key.persist {
                // Workspace-only changes retain the key source. Never copy an
                // environment secret into the system store during this edit.
                p.workspace_id.clone_from(workspace);
                p.model_limits
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clear();
                return Ok(Json(
                    json!({"configured":p.public().configured,"saved":p.saved,"key_source":p.key_source}),
                ));
            }
        }
    }
    let data = app.data.clone();
    let account = id.clone();
    let secret = key.key.clone();
    let persist = key.persist;
    tokio::task::spawn_blocking(move || {
        credentials::Store::new(&data).update(&credentials::SystemVault, &account, &secret, persist)
    })
    .await
    .map_err(|_| {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Credential operation failed",
        )
    })?
    .map_err(crate::internal)?;
    let mut providers = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let p = providers.iter_mut().find(|p| p.id == id).unwrap();
    p.saved = key.persist && !key.key.is_empty();
    p.key_source = if key.key.is_empty() {
        "none"
    } else if key.persist {
        "system"
    } else {
        "memory"
    }
    .into();
    p.key = key.key;
    p.model_limits
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    p.key_error = None;
    if let Some(workspace) = key.workspace_id {
        p.workspace_id = workspace;
    }
    eprintln!(
        "studio credential update: provider={} source={} saved={} pid={}",
        p.id,
        p.key_source,
        p.saved,
        std::process::id()
    );
    Ok(Json(
        json!({"configured":p.public().configured,"saved":p.saved,"key_source":p.key_source}),
    ))
}

pub(crate) async fn model_list(State(app): State<App>, Path(id): Path<String>) -> ApiResult<Value> {
    let p = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|p| p.id == id)
        .cloned()
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "Unknown provider"))?;
    require_api_key(&p).map_err(crate::bad_request)?;
    let models = models(&app.client, &p)
        .await
        .map_err(|e| error(StatusCode::BAD_GATEWAY, e))?;
    Ok(Json(
        json!({"models":models.iter().map(|m|&m["id"]).collect::<Vec<_>>(),"catalog":models}),
    ))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DoctorRequest {
    model: Option<String>,
}
pub(crate) async fn doctor(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(input): Json<DoctorRequest>,
) -> ApiResult<Value> {
    let p = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|p| p.id == id)
        .cloned()
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "Unknown provider"))?;
    if input
        .model
        .as_ref()
        .is_some_and(|model| model.trim().is_empty() || model.len() > 200)
    {
        return Err(error(StatusCode::BAD_REQUEST, "Invalid diagnostic model"));
    }
    let started = std::time::Instant::now();
    let endpoint = reqwest::Url::parse(&p.base).ok().filter(|url| {
        matches!(url.scheme(), "http" | "https")
            && url.host_str().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none()
    });
    let mut report = json!({"provider_id":p.id,"model":input.model,"status":"pending","generation_calls":0,"credential_present":!p.key.is_empty(),"credential_source":p.key_source,"http_status":null,"model_count":null});
    let status = if endpoint.is_none() {
        "invalid_endpoint"
    } else if p.key_error.is_some() {
        "credential_store_error"
    } else if p.key.is_empty() && p.id != "local" && !p.custom {
        "missing_key"
    } else {
        let probe = async {
            let mut response = match request(&app.client, &p, reqwest::Method::GET, "/models")
                .send()
                .await
            {
                Ok(response) => response,
                Err(error) => {
                    return if error.is_timeout() {
                        "timeout"
                    } else {
                        "unreachable"
                    }
                }
            };
            report["http_status"] = json!(response.status().as_u16());
            match response.status().as_u16() {
                401 | 403 => return "unauthorized",
                429 => return "rate_limited",
                300..=399 => return "redirect_rejected",
                404 => return "catalog_unavailable",
                200..=299 => {}
                _ => return "provider_error",
            }
            if response
                .content_length()
                .is_some_and(|length| length > 1024 * 1024)
            {
                return "catalog_too_large";
            }
            let mut bytes = Vec::new();
            loop {
                match response.chunk().await {
                    Ok(Some(chunk)) => {
                        if bytes.len() + chunk.len() > 1024 * 1024 {
                            return "catalog_too_large";
                        }
                        bytes.extend_from_slice(&chunk);
                    }
                    Ok(None) => break,
                    Err(_) => return "unreachable",
                }
            }
            let catalog = match std::str::from_utf8(&bytes)
                .ok()
                .and_then(|text| crate::strict_json::parse(text).ok())
            {
                Some(value) => value,
                None => return "invalid_catalog",
            };
            let Some(models) = catalog["data"].as_array() else {
                return "invalid_catalog";
            };
            if models.len() > 10000 {
                return "catalog_too_large";
            }
            let mut ids = std::collections::HashSet::new();
            for model in models {
                let Some(id) = model["id"]
                    .as_str()
                    .filter(|id| !id.trim().is_empty() && id.len() <= 200)
                else {
                    return "invalid_catalog";
                };
                if !ids.insert(id) {
                    return "invalid_catalog";
                }
            }
            report["model_count"] = json!(ids.len());
            if ids.is_empty() {
                "empty_catalog"
            } else if input
                .model
                .as_ref()
                .is_some_and(|model| !ids.contains(model.as_str()))
            {
                "model_missing"
            } else {
                "ready"
            }
        };
        tokio::time::timeout(Duration::from_secs(10), probe)
            .await
            .unwrap_or("timeout")
    };
    report["status"] = json!(status);
    report["elapsed_ms"] = json!(started.elapsed().as_millis());
    report["inference_verified"] = json!(false);
    Ok(Json(report))
}
pub(crate) async fn save_provider(
    State(app): State<App>,
    Json(mut input): Json<CustomProviderInput>,
) -> ApiResult<Value> {
    if input.id.trim().is_empty() {
        input.id = format!(
            "custom-{:x}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
    }
    let candidate = CustomProvider {
        id: input.id.trim().to_string(),
        name: input.name.trim().to_string(),
        base: input.base.trim().to_string(),
    };
    validate_custom_provider(&candidate).map_err(crate::bad_request)?;
    if BUILTIN_PROVIDERS.contains(&candidate.id.as_str()) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "This provider ID is reserved",
        ));
    }
    let mut providers = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Hold the provider lock across the file update so concurrent edits
    // serialize in the same order on disk and in memory.
    update_custom_providers(app.data.as_path(), |list| {
        match list.iter().position(|p| p.id == candidate.id) {
            Some(i) => list[i] = candidate.clone(),
            None => list.push(candidate.clone()),
        }
        Ok(())
    })
    .map_err(crate::internal)?;
    let old = providers
        .iter()
        .find(|p| p.id == candidate.id)
        .map(|p| (p.key.clone(), p.key_source.clone(), p.saved));
    let mut next = custom_to_provider(&candidate);
    if let Some((key, key_source, saved)) = old {
        next.key = key;
        next.key_source = key_source;
        next.saved = saved;
        *providers.iter_mut().find(|p| p.id == candidate.id).unwrap() = next;
    } else {
        providers.push(next);
    }
    Ok(Json(json!({"id": candidate.id})))
}
pub(crate) async fn delete_provider(
    State(app): State<App>,
    Path(id): Path<String>,
) -> ApiResult<Value> {
    if BUILTIN_PROVIDERS.contains(&id.as_str()) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Built-in providers cannot be removed",
        ));
    }
    let mut providers = app
        .providers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let found = update_custom_providers(app.data.as_path(), |list| {
        let before = list.len();
        list.retain(|p| p.id != id);
        Ok(list.len() != before)
    })
    .map_err(crate::internal)?;
    if !found {
        return Err(error(StatusCode::NOT_FOUND, "Custom provider not found"));
    }
    if credentials::AVAILABLE {
        // Remove any persisted system-credential secret for this provider id.
        let _ = credentials::Store::new(app.data.as_path()).update(
            &credentials::SystemVault,
            &id,
            "",
            false,
        );
    }
    providers.retain(|p| p.id != id || !p.custom);
    Ok(Json(json!({"deleted": id})))
}
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CustomProvider {
    id: String,
    name: String,
    base: String,
}
#[derive(Deserialize)]
pub(crate) struct CustomProviderInput {
    #[serde(default)]
    id: String,
    name: String,
    base: String,
}
const BUILTIN_PROVIDERS: &[&str] = &[
    "openai",
    "anthropic",
    "deepseek",
    "kimi",
    "xai",
    "gemini",
    "openrouter",
    "local",
];
pub(crate) fn valid_custom_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() < 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}
pub(crate) fn validate_custom_provider(p: &CustomProvider) -> Result<()> {
    if !valid_custom_id(&p.id) {
        bail!("Custom provider ID must be 1–79 ASCII letters, digits, '-' or '_'");
    }
    if p.name.trim().is_empty()
        || p.name.chars().count() > 100
        || p.name.chars().any(char::is_control)
    {
        bail!("Provider name must be 1–100 characters");
    }
    if !(p.base.starts_with("http://") || p.base.starts_with("https://"))
        || p.base.len() > 500
        || p.base.chars().any(char::is_control)
    {
        bail!("Base URL must start with http:// or https:// and be at most 500 characters");
    }
    Ok(())
}
pub(crate) fn load_custom_providers(data: &std::path::Path) -> Result<Vec<CustomProvider>> {
    state_file::load_list(data, "custom-providers", "custom provider", |p| {
        validate_custom_provider(p)
    })
}
fn update_custom_providers<R>(
    data: &std::path::Path,
    change: impl FnOnce(&mut Vec<CustomProvider>) -> Result<R>,
) -> Result<R> {
    state_file::update_list(
        data,
        "custom-providers",
        "custom provider",
        validate_custom_provider,
        change,
    )
}
pub(crate) fn custom_to_provider(p: &CustomProvider) -> Provider {
    Provider {
        id: p.id.clone(),
        name: p.name.clone(),
        base: p.base.clone(),
        key: String::new(),
        env: String::new(),
        anthropic: false,
        custom: true,
        key_source: "none".into(),
        key_error: None,
        saved: false,
        workspace_id: String::new(),
        model_limits: Default::default(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn claude_missing_key_is_reported_before_connecting() {
        let mut p = defaults()
            .into_iter()
            .find(|p| p.id == "anthropic")
            .unwrap();
        p.base = "http://127.0.0.1:1/v1".into();
        p.key = " ".into();
        let error = models(&client().unwrap(), &p)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("Claude API key is not configured"));
        assert!(error.contains("ANTHROPIC_API_KEY"));
        assert!(!error.contains("fixture-key"));
        p.id = "local".into();
        assert!(require_api_key(&p).is_ok());
        p.id = "custom".into();
        p.custom = true;
        assert!(require_api_key(&p).is_ok());
    }

    async fn claude_fixture(router: axum::Router) -> (Provider, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let mut p = defaults()
            .into_iter()
            .find(|p| p.id == "anthropic")
            .unwrap();
        p.base = base;
        p.key = "fixture-key".into();
        (p, task)
    }

    #[tokio::test]
    async fn claude_catalog_uses_native_auth_and_loads_all_pages() {
        use axum::{extract::Query, http::HeaderMap, routing::get, Json, Router};
        let router = Router::new().route("/v1/models", get(|headers: HeaderMap, Query(q): Query<BTreeMap<String, String>>| async move {
            assert_eq!(headers["x-api-key"], "fixture-key");
            assert_eq!(headers["anthropic-version"], "2023-06-01");
            assert_eq!(headers["anthropic-workspace-id"], "wrkspc_test");
            assert!(!headers.contains_key("authorization"));
            assert_eq!(q["limit"], "100");
            Json(if let Some(cursor) = q.get("after_id") {
                assert_eq!(cursor, "claude-z");
                json!({"data":[{"id":"claude-a","display_name":"Claude A","max_tokens":128000,"max_input_tokens":1000000}],"has_more":false,"last_id":"claude-a"})
            } else {
                json!({"data":[{"id":"claude-z","display_name":"Claude Z"}],"has_more":true,"last_id":"claude-z"})
            })
        }));
        let (mut p, task) = claude_fixture(router).await;
        p.workspace_id = "wrkspc_test".into();
        let catalog = models(&client().unwrap(), &p).await.unwrap();
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog[0]["id"], "claude-a");
        assert_eq!(catalog[0]["name"], "Claude A");
        assert_eq!(catalog[0]["top_provider"]["max_completion_tokens"], 128000);
        assert_eq!(catalog[0]["context_length"], 1000000);
        assert_eq!(catalog[1]["name"], "Claude Z");
        task.abort();
    }

    #[tokio::test]
    async fn claude_catalog_rejects_a_repeated_cursor() {
        let router = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                axum::Json(json!({"data":[{"id":"claude-z"}],"has_more":true,"last_id":"claude-z"}))
            }),
        );
        let (p, task) = claude_fixture(router).await;
        let error = models(&client().unwrap(), &p).await.unwrap_err();
        assert!(error.to_string().contains("pagination did not finish"));
        task.abort();
    }

    #[tokio::test]
    async fn claude_messages_stream_over_native_http() {
        use axum::{http::HeaderMap, routing::post, Json, Router};
        let router = Router::new().route("/v1/messages", post(|headers: HeaderMap, Json(b): Json<Value>| async move {
            assert_eq!(headers["x-api-key"], "fixture-key");
            assert_eq!(headers["anthropic-version"], "2023-06-01");
            assert_eq!(b["model"], "claude-fixture");
            assert_eq!(b["system"], "system instruction");
            assert_eq!(b["max_tokens"], 64);
            assert_eq!(b["stream"], true);
            assert_eq!(b["messages"][0]["content"][0]["text"], "hello");
            let events = [
                json!({"type":"message_start","message":{"usage":{"input_tokens":3}}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello from Claude"}}),
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}),
                json!({"type":"message_stop"}),
            ];
            let stream = events.iter().map(|e| format!("data: {e}\n\n")).collect::<String>();
            ([("content-type", "text/event-stream")], stream)
        }));
        let router = router.route(
            "/v1/models",
            axum::routing::get(|| async {
                Json(json!({"data":[{"id":"claude-fixture","max_tokens":64}],"has_more":false}))
            }),
        );
        let (p, task) = claude_fixture(router).await;
        let settings: Settings = serde_json::from_value(
            json!({"provider":"anthropic","model":"claude-fixture","max_output_tokens":131072}),
        )
        .unwrap();
        let messages = [Message {
            role: "user".into(),
            content: "hello".into(),
            ..Message::default()
        }];
        let mut streamed = String::new();
        let (message, usage) = generate(
            &client().unwrap(),
            &p,
            &settings,
            "system instruction",
            &messages,
            &[],
            |text, _| streamed.push_str(&text),
        )
        .await
        .unwrap();
        assert_eq!(message.content, "Hello from Claude");
        assert_eq!(streamed, message.content);
        assert_eq!(usage["input_tokens"], 3);
        assert_eq!(usage["output_tokens"], 4);
        task.abort();
    }

    #[test]
    fn fragmented_tool_arguments_and_reasoning_survive() {
        let mut a = Accumulator::default();
        a.event(r#"{"choices":[{"delta":{"reasoning_content":"reason", "tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"path\":"}}]}}]}"#,false).unwrap();
        a.event(r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.txt\"}"},"extra_content":{"google":{"thought_signature":"sig"}}}]},"finish_reason":"tool_calls"}]}"#,false).unwrap();
        a.event("[DONE]", false).unwrap();
        let (m, _) = a.finish().unwrap();
        assert_eq!(
            m.tool_calls[0]["function"]["arguments"],
            r#"{"path":"a.txt"}"#
        );
        assert_eq!(
            m.tool_calls[0]["extra_content"]["google"]["thought_signature"],
            "sig"
        );
        assert_eq!(m.reasoning_content.as_deref(), Some("reason"));
    }
    #[test]
    fn router_reasoning_sequence_is_preserved_only_for_same_model() {
        let mut a = Accumulator::default();
        let first = json!({"type":"reasoning.text","index":0,"text":"first","signature":null});
        let second =
            json!({"type":"reasoning.encrypted","index":1,"data":"opaque","format":"unknown"});
        for block in [&first, &second] {
            a.event(
                &json!({"choices":[{"delta":{"reasoning_details":[block]}}]}).to_string(),
                false,
            )
            .unwrap();
        }
        a.event(r#"{"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}],"usage":{"cost":0.01}}"#,false).unwrap();
        a.event("[DONE]", false).unwrap();
        let (mut m, u) = a.finish().unwrap();
        m.provider = Some("openrouter".into());
        m.model = Some("test/model".into());
        assert_eq!(m.reasoning_details, vec![first, second]);
        assert_eq!(u["cost"], 0.01);
        let router = defaults()
            .into_iter()
            .find(|p| p.id == "openrouter")
            .unwrap();
        let same = body(&router, "test/model", "sys", &[m.clone()], &[], 1024);
        assert_eq!(
            same["messages"][1]["reasoning_details"],
            json!(m.reasoning_details)
        );
        assert!(same["messages"][1].get("model").is_none());
        let other = body(&router, "other/model", "sys", &[m.clone()], &[], 1024);
        assert!(other["messages"][1].get("reasoning_details").is_none());
        let openai = defaults().into_iter().find(|p| p.id == "openai").unwrap();
        assert!(
            body(&openai, "test/model", "sys", &[m.clone()], &[], 1024)["messages"][1]
                .get("reasoning_details")
                .is_none()
        );
        m.truncated = true;
        assert!(
            body(&router, "test/model", "sys", &[m], &[], 1024)["messages"][1]
                .get("reasoning_details")
                .is_none()
        );
    }
    #[test]
    fn router_request_uses_official_endpoint_and_bearer_auth() {
        let mut p = defaults()
            .into_iter()
            .find(|p| p.id == "openrouter")
            .unwrap();
        p.key = "test-secret".into();
        let r = request(
            &client().unwrap(),
            &p,
            reqwest::Method::POST,
            "/chat/completions",
        )
        .build()
        .unwrap();
        assert_eq!(
            r.url().as_str(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(r.headers()["authorization"], "Bearer test-secret");
        assert_eq!(r.headers()["x-openrouter-title"], "allpaka Studio");
    }
    #[test]
    fn disconnected_stream_is_not_success() {
        let mut a = Accumulator::default();
        a.event(r#"{"choices":[{"delta":{"content":"partial"}}]}"#, false)
            .unwrap();
        assert!(a.finish().is_err());
    }
    #[test]
    fn claude_tools_convert_without_losing_result_link() {
        let p = defaults().into_iter().find(|p| p.anthropic).unwrap();
        let messages = vec![
            Message::text("user", "read"),
            Message {
                role: "assistant".into(),
                tool_calls: vec![
                    json!({"id":"c","function":{"name":"read_file","arguments":"{}"}}),
                ],
                ..Message::default()
            },
            Message {
                role: "tool".into(),
                tool_call_id: Some("c".into()),
                content: "ok".into(),
                ..Message::default()
            },
        ];
        let b = body(&p, "model", "sys", &messages, &[], 4096);
        assert_eq!(b["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(b["messages"][2]["content"][0]["tool_use_id"], "c");
        assert_eq!(b["system"], "sys");
    }
    #[test]
    fn native_image_blocks_are_not_plain_text() {
        let mut m = Message::text("user", "describe");
        m.images.push(crate::context::Image {
            name: "x.png".into(),
            mime: "image/png".into(),
            data: "iVBORw0KGgo=".into(),
        });
        let providers = defaults();
        let claude = body(
            providers.iter().find(|p| p.id == "anthropic").unwrap(),
            "model",
            "sys",
            &[m.clone()],
            &[],
            4096,
        );
        assert_eq!(claude["messages"][0]["content"][0]["type"], "image");
        assert_eq!(
            claude["messages"][0]["content"][0]["source"]["data"],
            "iVBORw0KGgo="
        );
        let openai = body(
            providers.iter().find(|p| p.id == "openai").unwrap(),
            "model",
            "sys",
            &[m],
            &[],
            4096,
        );
        assert_eq!(openai["messages"][1]["content"][1]["type"], "image_url");
        assert!(openai["messages"][1].get("images").is_none());
    }
    #[test]
    fn foreign_reasoning_is_not_sent_to_openai() {
        let m = Message {
            role: "assistant".into(),
            content: "done".into(),
            provider: Some("deepseek".into()),
            reasoning_content: Some("private reasoning".into()),
            ..Message::default()
        };
        let b = body(
            &defaults().into_iter().find(|p| p.id == "openai").unwrap(),
            "model",
            "sys",
            &[m],
            &[],
            4096,
        );
        assert!(b["messages"][1].get("reasoning_content").is_none());
        assert!(b["messages"][1].get("provider").is_none());
    }
    #[test]
    fn claude_stream_collects_tools_and_usage() {
        let mut a = Accumulator::default();
        for event in [
            json!({"type":"message_start","message":{"usage":{"input_tokens":20}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"read_file","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"workspace/a\"}"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}),
            json!({"type":"message_stop"}),
        ] {
            a.event(&event.to_string(), true).unwrap();
        }
        let (m, u) = a.finish().unwrap();
        assert_eq!(
            m.tool_calls[0]["function"]["arguments"],
            r#"{"path":"workspace/a"}"#
        );
        assert_eq!(u["input_tokens"], 20);
        assert_eq!(u["output_tokens"], 5);
    }
    #[test]
    fn failover_only_for_transient_failures() {
        for msg in [
            "OpenAI: HTTP 429 Too Many Requests. Check API key",
            "OpenAI: HTTP 503 Service Unavailable. Check API key",
            "Provider stream disconnected before completion; partial text was retained",
        ] {
            assert!(is_failover_eligible(&anyhow::anyhow!(msg)), "{msg}");
        }
        for msg in [
            "OpenAI: HTTP 401 Unauthorized. Check API key",
            "OpenAI: HTTP 400 Bad Request. Check API key",
            "Malformed tool arguments",
        ] {
            assert!(!is_failover_eligible(&anyhow::anyhow!(msg)), "{msg}");
        }
    }

    #[test]
    fn token_limit_preserves_text_reasoning_usage_without_executing_partial_tools() {
        for reason in ["length", "max_tokens"] {
            let mut a = Accumulator {
                done: true,
                finish: reason.into(),
                text: "partial answer".into(),
                reasoning: "reasoning".into(),
                usage: json!({"output_tokens":4096}),
                ..Accumulator::default()
            };
            a.calls.insert(
                0,
                json!({"id":"partial","function":{"name":"write_file","arguments":"{\"path\":"}}),
            );
            let (m, usage) = a.finish().unwrap();
            assert!(m.truncated);
            assert_eq!(m.content, "partial answer");
            assert_eq!(m.reasoning_content.as_deref(), Some("reasoning"));
            assert!(m.tool_calls.is_empty());
            assert_eq!(m.incomplete_tool_calls.len(), 1);
            assert_eq!(usage["output_tokens"], 4096);
            let b = body(
                &defaults().into_iter().find(|p| p.id == "openai").unwrap(),
                "model",
                "sys",
                &[m],
                &[],
                16384,
            );
            assert_eq!(b["max_completion_tokens"], 16384);
            assert!(b["messages"][1].get("incomplete_tool_calls").is_none());
            assert!(b["messages"][1].get("truncated").is_none());
            assert!(b["messages"][1].get("tool_calls").is_none());
        }
    }
    #[test]
    fn configurable_output_budget_reaches_each_protocol() {
        for p in defaults() {
            let b = body(
                &p,
                "model",
                "sys",
                &[Message::text("user", "hi")],
                &[],
                12288,
            );
            let field = if p.id == "openai" {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            assert_eq!(b[field], 12288, "{}", p.id);
        }
    }

    fn provider(id: &str) -> Provider {
        defaults().into_iter().find(|p| p.id == id).unwrap()
    }

    #[tokio::test]
    async fn only_unsupported_chat_tools_get_one_text_retry() {
        use axum::{http::StatusCode, response::IntoResponse, routing::post, Json, Router};
        use std::sync::{Arc, Mutex};
        let calls = Arc::new(Mutex::new(Vec::new()));
        let log = calls.clone();
        let router=Router::new().route("/v1/chat/completions",post(move |Json(body):Json<Value>| {
            let log=log.clone();
            async move {
                log.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(body.clone());
                if body["model"]=="bad" {
                    return (StatusCode::BAD_REQUEST,Json(json!({"error":"sensitive upstream message"}))).into_response();
                }
                if body.get("tools").is_some() {
                    return (StatusCode::BAD_REQUEST,Json(json!({"error":"tools require a ChatML or GLM template"}))).into_response();
                }
                let event=json!({"choices":[{"delta":{"content":"60"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1}});
                ([("content-type","text/event-stream")],format!("data: {event}\n\ndata: [DONE]\n\n")).into_response()
            }
        }));
        let (fixture, task) = claude_fixture(router).await;
        let mut local = provider("local");
        local.base = fixture.base;
        local.key.clear();
        let client = client().unwrap();
        let tools = [json!({"type":"function","function":{"name":"list_files"}})];
        let messages = [Message::text("user", "37+23")];
        let mut settings: Settings =
            serde_json::from_value(json!({"provider":"local","model":"plain","mode":"chat"}))
                .unwrap();
        let mut streamed = String::new();
        let (message, usage) = generate_turn(
            &client,
            &local,
            &settings,
            "test",
            &messages,
            &tools,
            |s, _| streamed.push_str(&s),
        )
        .await
        .unwrap();
        assert_eq!(message.content, "60");
        assert_eq!(streamed, "60");
        assert_eq!(usage["tools_unavailable"], true);
        assert_eq!(usage["completion_tokens"], 1);
        {
            let log = calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(log.len(), 2);
            assert!(log[0]["tools"].is_array());
            assert!(log[1].get("tools").is_none());
            assert_eq!(log[1]["messages"][1], log[0]["messages"][1]);
        }
        settings.mode = crate::types::Mode::Auto;
        assert!(generate_turn(
            &client,
            &local,
            &settings,
            "test",
            &messages,
            &tools,
            |_, _| {}
        )
        .await
        .unwrap_err()
        .is::<LocalToolsUnsupported>());
        settings.mode = crate::types::Mode::Chat;
        settings.model = "bad".into();
        let error = generate_turn(
            &client,
            &local,
            &settings,
            "test",
            &messages,
            &tools,
            |_, _| {},
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("400") && !error.contains("sensitive") && !error.contains("API key")
        );
        assert_eq!(
            calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            4
        );
        task.abort();
    }
    #[test]
    fn no_effort_keeps_request_body_unchanged() {
        for p in defaults() {
            let msgs = [Message::text("user", "hi")];
            assert_eq!(
                body(&p, "m", "sys", &msgs, &[], 8192),
                body_with_effort(&p, "m", "sys", &msgs, &[], 8192, None),
                "{}",
                p.id
            );
        }
    }
    #[test]
    fn effort_maps_to_each_provider_wire_format() {
        let msgs = [Message::text("user", "hi")];
        let b = |id: &str, e, max| {
            body_with_effort(&provider(id), "m", "sys", &msgs, &[], max, Some(e))
        };
        for id in ["openai", "xai", "gemini"] {
            assert_eq!(
                b(id, Effort::High, 8192)["reasoning_effort"],
                "high",
                "{id}"
            );
        }
        assert_eq!(
            b("openrouter", Effort::Low, 8192)["reasoning"],
            json!({"effort":"low"})
        );
        assert!(b("openrouter", Effort::Low, 8192)
            .get("reasoning_effort")
            .is_none());
        for id in ["deepseek", "kimi", "local"] {
            let v = b(id, Effort::High, 8192);
            assert!(
                v.get("reasoning_effort").is_none() && v.get("reasoning").is_none(),
                "{id}"
            );
        }
        let claude = b("anthropic", Effort::Medium, 32000);
        assert_eq!(
            claude["thinking"],
            json!({"type":"enabled","budget_tokens":8192})
        );
        // Budget is clamped below max_tokens, and dropped when too small to be valid.
        assert_eq!(
            b("anthropic", Effort::High, 8192)["thinking"]["budget_tokens"],
            7168
        );
        assert!(b("anthropic", Effort::Low, 1500).get("thinking").is_none());
        assert!(claude.get("reasoning_effort").is_none());
    }
    #[test]
    fn claude_thinking_signature_is_collected_and_replayed_to_same_model() {
        let mut a = Accumulator::default();
        for event in [
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"let me "}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig=="}}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"c1","name":"read_file","input":{}}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
            json!({"type":"message_stop"}),
        ] {
            a.event(&event.to_string(), true).unwrap();
        }
        let (mut m, _) = a.finish().unwrap();
        assert_eq!(m.reasoning_content.as_deref(), Some("let me think"));
        assert_eq!(
            m.reasoning_details,
            vec![json!({"type":"thinking","thinking":"let me think","signature":"sig=="})]
        );
        m.provider = Some("anthropic".into());
        m.model = Some("claude-x".into());
        let p = provider("anthropic");
        let msgs = [Message::text("user", "go"), m.clone()];
        let same = body_with_effort(&p, "claude-x", "s", &msgs, &[], 16384, Some(Effort::Low));
        assert_eq!(same["messages"][1]["content"][0]["type"], "thinking");
        assert_eq!(same["messages"][1]["content"][0]["signature"], "sig==");
        assert_eq!(same["messages"][1]["content"][1]["type"], "tool_use");
        let other = body(&p, "claude-y", "s", &msgs, &[], 16384);
        assert_eq!(other["messages"][1]["content"][0]["type"], "tool_use");
        // Anthropic thinking blocks never leak into OpenAI-compatible requests.
        let router = body(&provider("openrouter"), "claude-x", "s", &msgs, &[], 16384);
        assert!(router["messages"][1].get("reasoning_details").is_none());
    }
}

#[cfg(test)]
mod request_body_bench {
    use super::*;
    use crate::types::Message;

    fn provider(id: &str, anthropic: bool) -> Provider {
        Provider {
            id: id.into(),
            name: id.into(),
            base: "https://example.invalid".into(),
            key: "k".into(),
            env: String::new(),
            anthropic,
            custom: false,
            key_source: "test".into(),
            key_error: None,
            saved: true,
            workspace_id: "w".into(),
            model_limits: Default::default(),
        }
    }

    /// What one model request costs in harness CPU before the socket opens:
    /// building the wire tree from the history, then serializing that tree.
    /// Both walk the whole conversation, so this is per step, and both allocate
    /// a copy of every byte of it.
    ///
    /// ```sh
    /// cargo test -p allpaka-chat --lib --locked --release request_body_bench -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "CPU cost of building one model request body"]
    fn request_body_stage() {
        let mut messages: Vec<Message> = Vec::new();
        for i in 0..2_000 {
            match i % 3 {
                0 => messages.push(Message::text("user", format!("question {i}"))),
                1 => {
                    let mut a = Message::text("assistant", "");
                    a.tool_calls = vec![serde_json::json!({
                        "id": format!("c{i}"),
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": format!("{{\"path\":\"src/m{i}.rs\",\"limit\":120}}")
                        }
                    })];
                    messages.push(a);
                }
                _ => messages.push(Message::text(
                    "tool",
                    format!("{{\"content\":\"{}\"}}", "q".repeat(4_000)),
                )),
            }
        }
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        for (label, p) in [
            ("openai", provider("openai", false)),
            ("anthropic", provider("anthropic", true)),
        ] {
            let mut build = f64::MAX;
            let mut ser = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let body =
                    body_with_effort(&p, "m", "system prompt", &messages, &tools, 1024, None);
                build = build.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                let bytes = serde_json::to_vec(&body).unwrap();
                ser = ser.min(t.elapsed().as_secs_f64());
                std::hint::black_box(bytes.len());
            }
            let bytes = serde_json::to_vec(&body_with_effort(
                &p,
                "m",
                "system prompt",
                &messages,
                &tools,
                1024,
                None,
            ))
            .unwrap();
            println!(
                "{label}: {} messages, wire {} KiB - tree build {:.2} ms, serialize {:.2} ms, total {:.2} ms per request",
                messages.len(),
                bytes.len() / 1024,
                build * 1e3,
                ser * 1e3,
                (build + ser) * 1e3
            );
        }
    }
}
