//! One typed tool catalog for MCP, Code Mode, and the CLI. No shell execution,
//! file path arguments or arbitrary URLs are accepted from tools.
mod plan;
mod stdio;
#[cfg(test)]
mod tests;

use crate::{
    control::Client,
    health::{Check, Server},
    library::{Action, Entry, Lookup, Snapshot},
    queue::Status,
    sources::{self, Query},
    transfer::Phase,
    view::serve_command,
};
use allpaka_model_hub::Options;
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    io::{self, Read},
    thread,
    time::{Duration, Instant},
};

const MAX_INPUT: usize = 1024 * 1024;

pub struct Api {
    client: Client,
    one_shot: bool,
}

fn tool(name: &str, description: &str, props: Value, required: &[&str]) -> Value {
    let read = matches!(
        name,
        "models_sources"
            | "models_list"
            | "models_status"
            | "models_wait"
            | "models_command"
            | "search"
    );
    json!({
        "name":name,"description":description,
        "annotations":{"readOnlyHint":read,"destructiveHint":matches!(name,"models_cancel"|"execute"),
            "openWorldHint":matches!(name,"models_lookup"|"models_download"|"models_resume"|"execute")},
        "inputSchema":{"type":"object","properties":props,"required":required,"additionalProperties":false}
    })
}
fn tools() -> Vec<Value> {
    let id =
        json!({"type":"string","description":"Model ID returned by models_list or models_lookup."});
    let timeout = json!({"type":"integer","minimum":1,"maximum":86400});
    let source = json!({"type":"string","enum":["hf","ms","ollama","https"]});
    let offset = json!({"type":"integer","minimum":0,"maximum":100000});
    let limit = json!({"type":"integer","minimum":1,"maximum":256});
    let list = json!({
        "scope":{"type":"string","enum":["all","catalog","queue","downloaded","running","tested","failed"]},
        "provider":{"type":"string","enum":["hf","ms","ollama","https","local","server"]},
        "query":{"type":"string"},"offset":offset,"limit":limit
    });
    let target = json!({"id":id});
    let job = json!({"id":id,"wait":{"type":"boolean"},"timeout_seconds":timeout});
    vec![
        tool("models_sources","List configured providers, library and local server status.",json!({}),&[]),
        tool("models_list","Filter the catalog, queue or downloaded models. running=null means the server could not confirm status. A successful probe is separate.",list,&[]),
        tool("models_status","Read the exact job, file parts, local path, probe and serving state.",target.clone(),&["id"]),
        tool("models_refresh","Rescan registered model directories without starting or removing downloads.",json!({}),&[]),
        tool("models_lookup","List GGUF variants. Use hf or ms with owner/repo, ollama with model:tag, or https with a registered index name.",json!({"provider":source,"repository":{"type":"string"},"offset":offset,"limit":limit}),&["repository"]),
        tool("models_download","Queue a model by ID. May transfer many GiB. Optionally wait for verification.",job.clone(),&["id"]),
        tool("models_pause","Pause this download without discarding the prefix.",target.clone(),&["id"]),
        tool("models_resume","Resume a paused or failed download with verification.",job.clone(),&["id"]),
        tool("models_cancel","Discard only this incomplete download. Requires confirm=true. Published files are protected.",json!({"id":id,"confirm":{"type":"boolean","const":true}}),&["id","confirm"]),
        tool("models_probe","Run tokenizer, prefill and decode in an isolated Allpaka process. May require significant RAM. Does not replace a server.",job,&["id"]),
        tool("models_wait","Wait for a download or probe to finish, pause or fail. Inspect the result to see which.",json!({"id":id,"timeout_seconds":timeout}),&["id"]),
        tool("models_command","Get the quoted serve command and path for a downloaded model without starting it.",target,&["id"]),
        tool("search","Find tools for Code Mode by keyword, optionally including schemas.",json!({"query":{"type":"string"},"includeSchema":{"type":"boolean"},"limit":limit}),&[]),
        tool("execute","Execute up to 32 declarative steps. Use {tool,args,as} or {op,input,as}, with $name.field.0 references. Ops: get, len, first, filter, pluck. No scripts.",json!({"steps":{"type":"array","items":{"type":"object"},"minItems":1,"maxItems":32},"return":{}}),&["steps"])
    ]
}

fn validate(name: &str, args: &Value) -> Result<()> {
    let t = tools()
        .into_iter()
        .find(|t| t["name"] == name)
        .context("Unknown model tool")?;
    let schema = &t["inputSchema"];
    let data = args.as_object().context("Expected an arguments object")?;
    for field in schema["required"].as_array().unwrap() {
        ensure!(
            data.contains_key(field.as_str().unwrap()),
            "Required field {field}"
        );
    }
    for (k, v) in data {
        let spec = &schema["properties"][k];
        ensure!(!spec.is_null(), "Unknown argument {k} for {name}");
        let valid = match spec["type"].as_str() {
            Some("string") => v.as_str().is_some_and(|s| s.len() <= 1024),
            Some("boolean") => v.is_boolean(),
            Some("integer") => v.as_u64().is_some_and(|x| {
                x >= spec["minimum"].as_u64().unwrap_or(0)
                    && x <= spec["maximum"].as_u64().unwrap_or(u64::MAX)
            }),
            Some("array") => v.is_array(),
            None => true,
            _ => false,
        };
        ensure!(
            valid
                && spec.get("const").is_none_or(|c| c == v)
                && spec["enum"]
                    .as_array()
                    .is_none_or(|values| values.contains(v)),
            "Invalid value for {k}"
        );
    }
    Ok(())
}

fn status(entry: &Entry) -> &'static str {
    match entry.status {
        Status::Available => "available",
        Status::Queued => "queued",
        Status::Paused => "paused",
        Status::Ready => "ready",
        Status::Serving => "serving",
        Status::Failed(_) => "failed",
        Status::Busy(p) => match p.phase {
            Phase::Connecting => "connecting",
            Phase::Downloading => "downloading",
            Phase::Verifying => "verifying",
        },
    }
}

fn model(s: &Snapshot, e: &Entry, detail: bool) -> Value {
    let m = &e.model;
    let mut item = json!({
        "id":e.id,"name":m.title,"source":m.provider.name(),"provider":m.provider.kind(),
        "repository":m.repository,"quant":m.quant(),"parts":m.parts(),"size_bytes":m.size(),
        "status":status(e),"downloaded":e.ready(),"running":s.live(e),
        "probe":e.check,"path":e.path(&s.root),"bytes":e.bytes,
    });
    match &e.status {
        Status::Serving => {
            for field in ["size_bytes", "bytes", "downloaded", "parts", "repository"] {
                item[field] = Value::Null;
            }
        }
        Status::Busy(p) => {
            item["part"] = json!(p.part);
            item["bytes_per_second"] = json!(p.rate);
            item["percent"] = json!(p.bytes.saturating_mul(100) / m.size());
        }
        Status::Failed(message) => item["error"] = json!(message),
        _ => (),
    }
    if detail {
        item["file_key"] = json!(e.file_key);
        if !matches!(m.provider.kind(), "local" | "server") {
            item["revision"] = json!(m.revision);
            item["files"] = json!(m.files);
            item["homepage"] = json!(sources::homepage(m));
        }
    }
    item
}

fn list(s: &Snapshot, args: &Value, found: Option<&[String]>) -> Value {
    let scope = args["scope"].as_str().unwrap_or("all");
    let query = args["query"].as_str().unwrap_or_default();
    let provider = args["provider"].as_str();
    let offset = args["offset"].as_u64().unwrap_or(0) as usize;
    let limit = args["limit"].as_u64().unwrap_or(64) as usize;
    let ids = found.map(|list| list.iter().collect::<HashSet<_>>());
    let mut entries: Vec<_> = s
        .entries
        .iter()
        .filter(|e| {
            let include = match scope {
                "catalog" => !matches!(e.model.provider.kind(), "local" | "server"),
                "queue" => e.status.in_queue(),
                "downloaded" => e.ready(),
                "running" => s.live(e) == Some(true),
                "tested" => matches!(e.check, Check::Passed { .. }),
                "failed" => {
                    matches!(e.status, Status::Failed(_)) || matches!(e.check, Check::Failed { .. })
                }
                _ => true,
            };
            include
                && ids.as_ref().is_none_or(|set| set.contains(&e.id))
                && provider.is_none_or(|p| p == e.model.provider.kind())
                && (query.is_empty() || e.model.matches(query))
        })
        .collect();
    if scope == "queue" {
        entries.sort_by_key(|e| e.order);
    }
    let total = entries.len();
    let items: Vec<_> = entries
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|e| model(s, e, false))
        .collect();
    let next = offset + items.len();
    json!({"total":total,"models":items,"next_offset": (next<total).then_some(next),
        "server":s.server,"skipped":s.skipped,"free_bytes":s.free})
}

impl Api {
    #[cfg(test)]
    pub fn testing(client: Client) -> Self {
        Self {
            client,
            one_shot: false,
        }
    }
    fn read(&mut self) -> Result<Snapshot> {
        let s = self.client.request(Action::Snapshot)?;
        if s.address.is_none() || s.server != Server::Unknown {
            return Ok(s);
        }
        self.until(s, Duration::from_secs(3), |s| s.server != Server::Unknown)
    }
    fn until(
        &mut self,
        mut state: Snapshot,
        timeout: Duration,
        done: impl Fn(&Snapshot) -> bool,
    ) -> Result<Snapshot> {
        let start = Instant::now();
        while !done(&state) {
            ensure!(
                start.elapsed() < timeout,
                "Timed out waiting for the model manager"
            );
            thread::sleep(Duration::from_millis(100));
            if let Some(next) = self.client.poll(Action::Snapshot, Some(state.version))? {
                state = next
            }
        }
        Ok(state)
    }
    pub fn call(&mut self, name: &str, args: &Value) -> Result<Value> {
        validate(name, args)?;
        match name {
            "search" => return Ok(plan::search(args)),
            "execute" => return self.execute(args),
            "models_sources" => {
                let s = self.read()?;
                return Ok(
                    json!({"providers":["hf","ms","ollama","https"],"indexes":s.indexes,
                    "directory":s.root,"server":s.server,"server_address":s.address,"attached":self.client.is_peer()}),
                );
            }
            "models_list" => return Ok(list(&self.read()?, args, None)),
            "models_refresh" => {
                self.client.request(Action::Refresh)?;
                return Ok(list(&self.read()?, &json!({"scope":"downloaded"}), None));
            }
            "models_lookup" => {
                let provider = args["provider"].as_str().unwrap_or("hf");
                let query = Query::parse(args["repository"].as_str().unwrap(), provider)
                    .context("Invalid repository")?;
                let key = query.canonical();
                if args.get("provider").is_some() {
                    ensure!(
                        key.starts_with(&format!("{provider}:")),
                        "Repository and provider disagree"
                    );
                }
                let state = self.client.request(Action::Lookup(key.clone()))?;
                let state = self.until(state, Duration::from_secs(70), |s| {
                    !matches!(s.lookups.get(&key), Some(Lookup::Pending))
                })?;
                match state.lookups.get(&key) {
                    Some(Lookup::Found(ids)) => {
                        return Ok(list(
                            &state,
                            &json!({"limit":args["limit"],"offset":args["offset"]}),
                            Some(ids),
                        ))
                    }
                    Some(Lookup::Error(e)) => bail!("{e}"),
                    _ => bail!("Repository not available"),
                }
            }
            _ => (),
        }
        let id = args["id"].as_str().context("Missing id")?.to_string();
        let job = matches!(name, "models_download" | "models_resume" | "models_probe");
        let standalone = self.one_shot && !self.client.is_peer();
        let wait_for_job = args["wait"].as_bool().unwrap_or(standalone);
        ensure!(
            !job || !standalone || wait_for_job,
            "wait=false needs an open model window or MCP host for this directory. Omit wait to finish in the CLI"
        );
        let mut state = match name {
            "models_status" | "models_wait" => self.read()?,
            "models_command" => {
                let s = self.read()?;
                let path = s.entry(&id)?.path(&s.root).context("Not downloaded")?;
                ensure!(path.is_file(), "File missing");
                return Ok(
                    json!({"path":path,"command":serve_command(path.to_str().context("Invalid path encoding")?, s.address)}),
                );
            }
            "models_download" => self.client.request(Action::Start(id.clone()))?,
            "models_pause" => self.client.request(Action::Pause(id.clone()))?,
            "models_resume" => self.client.request(Action::Resume(id.clone()))?,
            "models_cancel" => self.client.request(Action::Cancel(id.clone()))?,
            "models_probe" => self.client.request(Action::Probe(id.clone()))?,
            _ => bail!("Unknown tool"),
        };
        state.entry(&id)?;
        let wait = matches!(name, "models_wait" | "models_pause" | "models_cancel")
            || (job && wait_for_job);
        if wait {
            let timeout = args["timeout_seconds"]
                .as_u64()
                .unwrap_or(if self.one_shot { 86400 } else { 60 });
            let version = state.version;
            state = self.until(state, Duration::from_secs(timeout), |s| {
                s.entry(&id).is_ok_and(|e| match name {
                    "models_cancel" => {
                        s.version != version
                            && matches!(
                                e.status,
                                Status::Available | Status::Failed(_) | Status::Ready
                            )
                    }
                    "models_probe" => e.check.finished(),
                    _ => {
                        !matches!(e.status, Status::Queued | Status::Busy(_))
                            && !matches!(e.check, Check::Checking)
                    }
                })
            })?;
        }
        let entry = state.entry(&id)?;
        Ok(model(&state, entry, true))
    }
}

fn input(arg: &str) -> Result<Value> {
    if arg != "-" {
        ensure!(arg.len() <= MAX_INPUT, "Input exceeds 1 MiB");
        return Ok(serde_json::from_str(arg)?);
    }
    let mut bytes = Vec::new();
    io::stdin()
        .take((MAX_INPUT + 1) as u64)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= MAX_INPUT, "Input exceeds 1 MiB");
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn run(options: &Options, client: Client) -> Result<()> {
    let mut api = Api {
        client,
        one_shot: options.call.is_some() || options.execute.is_some(),
    };
    if let Some(arg) = &options.execute {
        println!("{}", api.call("execute", &input(arg)?)?);
    } else if let Some(name) = &options.call {
        println!(
            "{}",
            api.call(name, &input(options.json.as_deref().unwrap_or("{}"))?)?
        );
    } else {
        api.stdio(options.code_mode, io::stdin().lock(), io::stdout().lock())?;
    }
    Ok(())
}
