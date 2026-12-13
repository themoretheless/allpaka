//! The tool-loop stage of a turn step: run parallel-safe read-only calls
//! concurrently while keeping mutations/commands/hooks serialized, record each
//! result in order, and detect repeated failures or oscillating edits.

use super::Turn;
use crate::*;
use futures_util::stream::{self, StreamExt};

const MAX_PARALLEL_READS: usize = 8;

pub(super) struct ToolBatchOutcome {
    pub no_progress: bool,
    pub edited_files: Vec<String>,
    pub thrash_warning: Option<String>,
}

fn is_parallel_safe_call(call: &Value, settings: &Settings, hooks: &harness::Hooks) -> bool {
    if !hooks.pre_tool.is_empty()
        || !hooks.post_tool.is_empty()
        || settings.approval_policy == sandbox::ApprovalPolicy::Always
    {
        return false;
    }
    let name = call["function"]["name"].as_str().unwrap_or("");
    if matches!(
        name,
        "ask_user_question" | "wait_agent" | "terminal_read" | "background" | "working_directory"
    ) {
        return false;
    }
    let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
    let Ok(args) = serde_json::from_str::<Value>(raw_args) else {
        return false;
    };
    tools::reads(name) || interaction::is_read_only_builtin(name, &args)
}

impl Turn<'_> {
    /// Run every call of one reply, batching consecutive read-only calls concurrently.
    pub(super) async fn run_tools(
        &self,
        calls: Vec<Value>,
        failure_loop: &mut progress::FailureLoop,
    ) -> Result<ToolBatchOutcome> {
        let mut no_progress = false;
        let mut edited_files = Vec::new();
        let mut thrash_warning: Option<String> = None;

        let mut cursor = 0usize;
        while cursor < calls.len() {
            let steered_now = !self
                .s
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .steering
                .is_empty();
            let mut seen_sigs = std::collections::HashSet::new();
            let remaining_parallel = calls[cursor..]
                .iter()
                .take_while(|c| {
                    if !is_parallel_safe_call(c, self.settings, &self.ctx.harness_hooks) {
                        return false;
                    }
                    let name = c["function"]["name"].as_str().unwrap_or("");
                    let raw = c["function"]["arguments"].as_str().unwrap_or("");
                    let norm = serde_json::from_str::<Value>(raw)
                        .map(|v| v.to_string())
                        .unwrap_or_else(|_| raw.to_owned());
                    seen_sigs.insert((name.to_owned(), norm))
                })
                .count();

            if !steered_now && !no_progress && remaining_parallel >= 2 {
                let batch = &calls[cursor..cursor + remaining_parallel];
                let mut pairs = stream::iter(batch.iter().cloned().enumerate())
                    .map(|(local_idx, call)| async move {
                        let mut tool_span = self.trace.span(
                            "tool",
                            call["function"]["name"].as_str().unwrap_or("unknown"),
                            Some(self.parent_span),
                        );
                        let outcome = self.dispatch_tool(&call).await;
                        match outcome {
                            Ok((res, edits)) => {
                                tool_span.finish(
                                    if res.is_ok() { "completed" } else { "failed" },
                                    &Value::Null,
                                );
                                Ok((local_idx, call, res, edits))
                            }
                            Err(err) => {
                                tool_span.finish("failed", &Value::Null);
                                Err(err)
                            }
                        }
                    })
                    .buffer_unordered(MAX_PARALLEL_READS)
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?;
                pairs.sort_by_key(|(local_idx, _, _, _)| *local_idx);

                for (_, call, result, _edits) in pairs {
                    if !no_progress {
                        let error = result.as_ref().err().map(ToString::to_string);
                        no_progress = failure_loop.observe(&call, error.as_deref());
                    }
                    let value = match result {
                        Ok(v) => v,
                        Err(e) => {
                            let msg = e.to_string();
                            let (error_name, error_code) = classify_tool_error(&msg);
                            json!({
                                "error": msg,
                                "error_name": error_name,
                                "error_code": error_code,
                            })
                        }
                    };
                    self.push_message(Message {
                        role: "tool".into(),
                        content: value.to_string(),
                        tool_call_id: call["id"].as_str().map(str::to_owned),
                        ..Message::default()
                    });
                }
                cursor += remaining_parallel;
                continue;
            }

            let call = calls[cursor].clone();
            cursor += 1;
            let mut tool_span = self.trace.span(
                "tool",
                call["function"]["name"].as_str().unwrap_or("unknown"),
                Some(self.parent_span),
            );
            // A steering instruction invalidates the unexecuted remainder of this batch.
            let steered = !self
                .s
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .steering
                .is_empty();
            let (result, batch_edits) = if steered {
                (
                    Ok(
                        json!({"cancelled":"User steering arrived; re-evaluate this tool after reading it"}),
                    ),
                    Vec::new(),
                )
            } else if no_progress {
                (
                    Ok(
                        json!({"cancelled":"Repeated tool failure paused this turn; this call was not executed"}),
                    ),
                    Vec::new(),
                )
            } else {
                self.dispatch_tool(&call).await?
            };
            tool_span.finish(
                if steered || no_progress {
                    "cancelled"
                } else if result.is_ok() {
                    "completed"
                } else {
                    "failed"
                },
                &Value::Null,
            );
            if steered {
                failure_loop.reset();
            } else if !no_progress {
                let error = result.as_ref().err().map(ToString::to_string);
                no_progress = failure_loop.observe(&call, error.as_deref());
                if result.is_ok() {
                    for (path_key, post_sha) in batch_edits {
                        if !edited_files.contains(&path_key) {
                            edited_files.push(path_key.clone());
                        }
                        if !post_sha.is_empty() {
                            let (warn, stop) = failure_loop.observe_file_hash(&path_key, &post_sha);
                            if warn && thrash_warning.is_none() {
                                thrash_warning = Some(format!(
                                    "<system-reminder>Oscillating edits detected on `{path_key}` (reverting to a previous content state). Re-read the target file and any compiler/test errors before editing again.</system-reminder>"
                                ));
                            }
                            if stop {
                                no_progress = true;
                            }
                        }
                    }
                }
            }
            let value = match result {
                Ok(v) => v,
                Err(e) => {
                    let msg = e.to_string();
                    let (error_name, error_code) = classify_tool_error(&msg);
                    json!({
                        "error": msg,
                        "error_name": error_name,
                        "error_code": error_code,
                    })
                }
            };
            let mut content = value.to_string();
            if !steered && !self.ctx.harness_hooks.post_tool.is_empty() {
                content = self.post_tool_hooks(&call, content).await;
            }
            self.push_message(Message {
                role: "tool".into(),
                content,
                tool_call_id: call["id"].as_str().map(str::to_owned),
                ..Message::default()
            });
            tokio::task::yield_now().await;
        }
        Ok(ToolBatchOutcome {
            no_progress,
            edited_files,
            thrash_warning,
        })
    }

    /// Run one call. The outer error ends the turn (a malformed call or a
    /// missing project root); the inner tuple holds the tool result plus
    /// optional `(path, post_edit_sha256)` pairs for edit tracking.
    async fn dispatch_tool(&self, call: &Value) -> Result<(Result<Value>, Vec<(String, String)>)> {
        let (app, s, settings) = (self.app, self.s, self.settings);
        let ctx = self.ctx;
        let project = &ctx.project;
        let harness_tree = &ctx.harness_tree;
        let (cmd_enabled, harness_dynamic, nested, policy, restricted, scripts_runnable) = (
            ctx.cmd_enabled,
            ctx.harness_dynamic,
            ctx.nested,
            ctx.policy,
            ctx.restricted,
            ctx.scripts_runnable,
        );
        let name = call["function"]["name"]
            .as_str()
            .context("Missing tool name")?;
        let raw_args = call["function"]["arguments"]
            .as_str()
            .context("Missing tool arguments")?;
        let args: Value = serde_json::from_str(raw_args)?;
        let blocked = pre_tool_block(
            project,
            &ctx.harness_hooks.pre_tool,
            name,
            raw_args,
            cmd_enabled,
            &ctx.hook_exec(app),
        )
        .await;
        if let Some(reason) = blocked {
            return Ok((
                Err(anyhow::anyhow!("Blocked by a harness hook: {reason}")),
                Vec::new(),
            ));
        }
        if ctx.ephemeral.is_none() {
            if let Err(err) = interaction::request_approval_if_needed(
                app,
                s,
                settings.approval_policy,
                name,
                &args,
            )
            .await
            {
                return Ok((Err(err), Vec::new()));
            }
        }
        let effective_sandbox = match policy.commands {
            CommandExecution::Disabled => crate::sandbox::SandboxMode::ReadOnly,
            CommandExecution::Sandboxed(m) => m,
            CommandExecution::TrustedUnsandboxed => settings.sandbox_mode,
        };
        let writable_roots: Vec<PathBuf> = if settings.allow_writes {
            project
                .roots
                .iter()
                .filter(|r| r.writable)
                .map(|r| r.path.clone())
                .collect()
        } else {
            Vec::new()
        };
        let readable_roots: Vec<PathBuf> = project.roots.iter().map(|r| r.path.clone()).collect();
        let session_id_owned = s
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .id
            .clone();
        let exec_ctx = crate::ExecContext {
            data: Some(app.data.as_ref()),
            session_id: ctx.ephemeral.is_none().then_some(session_id_owned.as_str()),
            sandbox_mode: effective_sandbox,
            writable_roots: &writable_roots,
            allow_loopback_ipc: false,
            allow_network: policy.allow_network,
            readable_roots: policy.restrict_read.then_some(readable_roots),
        };
        if let Some(res) = self
            .try_dispatch_parity(
                name,
                &args,
                &session_id_owned,
                effective_sandbox,
                &writable_roots,
            )
            .await?
        {
            let mut edits = Vec::new();
            if name == "apply_patch" {
                if let Ok(ref v) = res {
                    if let Some(arr) = v.get("files").and_then(Value::as_array) {
                        for p in arr.iter().filter_map(Value::as_str) {
                            edits.push((p.to_owned(), String::new()));
                        }
                    }
                }
            }
            return Ok((res, edits));
        }
        let mut batch_edits: Vec<(String, String)> = Vec::new();
        let outcome = if name == "background" {
            if !matches!(settings.mode, Mode::Auto | Mode::Goal)
                || !cmd_enabled
                || ctx.ephemeral.is_some()
            {
                Err(anyhow::anyhow!(
                    "Background commands require a non-headless Auto/Goal turn with command execution enabled"
                ))
            } else {
                let root = project.roots.first().context("No project root available")?;
                execute_background(app, &session_id_owned, &root.path, &args).await
            }
        } else if name == "load_skill" && harness_dynamic {
            harness::load_skill(harness_tree, args["name"].as_str().unwrap_or(""))
        } else if name == "delegate" && harness_dynamic && !nested {
            let parent = SubagentParent {
                settings,
                project,
                tree: harness_tree,
                policy,
            };
            run_subagent(app, parent, &args, self.trace, self.parent_span).await
        } else if name == "run_script" && scripts_runnable {
            let root = project
                .roots
                .first()
                .map(|r| r.path.as_path())
                .context("No project root available")?;
            let script_args: Vec<String> =
                serde_json::from_value(args.get("args").cloned().unwrap_or(json!([])))
                    .context("args must be an array of strings")?;
            match harness::materialize_script(&app.data, harness_tree, args["path"].as_str().unwrap_or("")) {
                Ok(path) => execute_command_ctx(root, &json!({"command":harness::script_command(&path,&script_args),"timeout":args.get("timeout").cloned().unwrap_or(json!(30))}), &exec_ctx).await,
                Err(e) => Err(e),
            }
        } else if name == "memory_recall" {
            app.memory.recall(&settings.project_id, &args)
        } else if name == "conversation_search" {
            let session = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            conversation_search::search(
                &session.messages,
                session.compaction.as_ref().map_or(0, |c| c.through),
                &args,
            )
        } else if name == "set_plan" && settings.mode != Mode::Chat {
            tools::parse_plan(&args).and_then(|steps| {
                let base = args
                    .get("base_revision")
                    .map(|value| value.as_u64().context("Invalid plan base_revision"))
                    .transpose()?;
                let mut state = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let prev_plan = state.plan.clone();
                let prev_rev = state.plan_revision;
                plan::update(&mut state, steps, base, "agent", false)?;
                if let Err(err) = save(app, &state) {
                    state.plan = prev_plan;
                    state.plan_revision = prev_rev;
                    return Err(err);
                }
                Ok(json!({"updated":true,"revision":state.plan_revision,"steps":state.plan,"evidence_basis":"reported"}))
            })
        } else if name == "list_files" && args["path"] == "." {
            Ok(
                json!({"contexts":project.roots.iter().map(|r|json!({"alias":r.alias,"writable":r.writable,"repository":r.repository})).collect::<Vec<_>>()}),
            )
        } else if let Some((client, tool)) = mcp_lookup(app, name).filter(|_| !restricted) {
            client.call(&tool, &args).await
        } else if name == "run_command" && cmd_enabled {
            let requested_sandbox = args.get("sandbox_permissions").and_then(Value::as_str);
            match crate::sandbox::resolve_requested_sandbox(effective_sandbox, requested_sandbox) {
                Err(e) => Err(e),
                Ok(resolved_sandbox) => {
                    let mut cmd_exec_ctx = exec_ctx;
                    cmd_exec_ctx.sandbox_mode = resolved_sandbox;
                    match crate::ssh::execute_remote_command(project, &args).await {
                        Ok(Some(remote_res)) => Ok(remote_res),
                        Err(e) => Err(e),
                        Ok(None) => {
                            let cmd_cwd = self.default_cwd()?;
                            execute_command_ctx(&cmd_cwd, &args, &cmd_exec_ctx).await
                        }
                    }
                }
            }
        } else {
            if !restricted {
                let allow_ssh_write = !settings.mode.is_read_only() && settings.allow_writes;
                match crate::ssh::try_remote_fs(project, name, &args, allow_ssh_write).await {
                    Ok(Some(remote_res)) => return Ok((Ok(remote_res), Vec::new())),
                    Err(e) => return Ok((Err(e), Vec::new())),
                    Ok(None) => {}
                }
            }
            project
                .root(args["path"].as_str().unwrap_or(""), tools::writes(name))
                .and_then(|(root, path)| {
                    let candidate = root.join(&path);
                    let canonical = candidate.canonicalize().unwrap_or(candidate);
                    if canonical.starts_with(app.data.as_ref()) {
                        bail!("Conversation storage is not available to tools");
                    }
                    if ctx.ephemeral.is_none()
                        && tools::writes(name)
                        && !settings.mode.is_read_only()
                        && settings.allow_writes
                    {
                        if let Ok(resolved) = tools::resolve(root, &path, true) {
                            app.ext
                                .file_reads
                                .check_fresh(&session_id_owned, &resolved)?;
                            let alias = project
                                .roots
                                .iter()
                                .find(|r| r.path == root)
                                .map(|r| r.alias.clone())
                                .unwrap_or_else(|| "workspace".into());
                            let _ = app.ext.checkpoints.capture_before_edit(
                                app.data.as_ref(),
                                &session_id_owned,
                                name,
                                &format!("{name} {path}"),
                                &[(path.clone(), alias, path.clone(), resolved)],
                            );
                        }
                    }
                    let mut args = args.clone();
                    args["path"] = json!(path);
                    let res = tools::execute_scoped(
                        root,
                        settings,
                        name,
                        &args,
                        Some(app.data.as_ref()),
                    )?;
                    if ctx.ephemeral.is_none() && name == "read_file" {
                        if let Ok(resolved) = tools::resolve(root, &path, false) {
                            if let Ok(bytes) =
                                crate::storage::read_bounded_bytes(&resolved, 8 * 1024 * 1024)
                            {
                                app.ext.file_reads.record_hash(
                                    &session_id_owned,
                                    &resolved,
                                    &bytes,
                                );
                            }
                        }
                    }
                    if ctx.ephemeral.is_none() && tools::writes(name) {
                        if let Ok(resolved) = tools::resolve(root, &path, false) {
                            if let Ok(bytes) =
                                crate::storage::read_bounded_bytes(&resolved, 8 * 1024 * 1024)
                            {
                                app.ext.file_reads.record_hash(
                                    &session_id_owned,
                                    &resolved,
                                    &bytes,
                                );
                            }
                        }
                    }
                    Ok(res)
                })
                .map(|mut result| {
                    // A write's undo record stays with the conversation, not
                    // in what the model reads.
                    let record = result
                        .as_object_mut()
                        .and_then(|fields| fields.remove(tools::CHECKPOINT_KEY));
                    if let Some(record) = record {
                        let sha = record["after_sha256"]
                            .as_str()
                            .unwrap_or_default()
                            .to_owned();
                        let written_path = result["written"].as_str().unwrap_or("").to_owned();
                        if !written_path.is_empty() {
                            batch_edits.push((written_path, sha));
                        }
                        if let Ok(mut checkpoint) =
                            serde_json::from_value::<FileCheckpoint>(json!({
                                "tool": name,
                                "recorded_ms": crate::storage::now_ms(),
                                "path": record["path"],
                                "before": record["before"],
                                "after_sha256": record["after_sha256"],
                            }))
                        {
                            checkpoint.tool = name.to_owned();
                            let mut state =
                                s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            state.file_checkpoints.push(checkpoint);
                            let excess = state
                                .file_checkpoints
                                .len()
                                .saturating_sub(FILE_CHECKPOINTS_KEPT);
                            state.file_checkpoints.drain(..excess);
                        }
                    }
                    result
                })
        };
        Ok((outcome, batch_edits))
    }

    /// Apply the matching post_tool hooks to a result: transforms (only with
    /// command execution), then the output limit, then hook notes.
    async fn post_tool_hooks(&self, call: &Value, mut content: String) -> String {
        let (project, hooks, cmd_enabled) = (
            &self.ctx.project,
            &self.ctx.harness_hooks,
            self.ctx.cmd_enabled,
        );
        let tool = call["function"]["name"].as_str().unwrap_or("");
        let raw_args = call["function"]["arguments"].as_str().unwrap_or("");
        let limit = hooks
            .post_tool
            .iter()
            .filter(|h| h.matches(tool, raw_args))
            .filter_map(|h| h.max_output)
            .min();
        if cmd_enabled {
            let transforms = hooks
                .post_tool
                .iter()
                .filter(|h| h.matches(tool, raw_args))
                .filter_map(|h| h.transform.as_ref());
            for program in transforms {
                let Some(root) = project.roots.first() else {
                    break;
                };
                let exec = self.ctx.hook_exec(self.app);
                content =
                    match transform_output(&root.path, program, tool, raw_args, &content, &exec)
                        .await
                    {
                        Ok(text) => text,
                        Err(e) => {
                            format!("{content}\n\n[harness hook] transform failed: {e}")
                        }
                    };
            }
        }
        if let Some(limit) = limit {
            content = harness::trim_output(&content, limit);
        }
        let notes = hook_notes(
            project,
            &hooks.post_tool,
            Some((tool, raw_args)),
            cmd_enabled,
            &self.ctx.hook_exec(self.app),
        )
        .await;
        if !notes.is_empty() {
            content.push_str(&format!("\n\n[harness hook] {notes}"));
        }
        content
    }
}

pub(super) fn classify_tool_error(message: &str) -> (&'static str, &'static str) {
    let lower = message.to_ascii_lowercase();
    if lower.contains("stale_file_read") {
        ("StaleFileReadError", "E_STALE_READ")
    } else if lower.contains("timed out") || lower.contains("timeout") {
        ("TimeoutError", "E_TIMEOUT")
    } else if lower.contains("sandbox") {
        ("SandboxError", "E_SANDBOX")
    } else if lower.contains("permission")
        || lower.contains("denied")
        || lower.contains("read-only")
        || lower.contains("read only")
        || lower.contains("writes are disabled")
        || lower.contains("blocked by")
        || lower.contains("not allowed")
        || lower.contains("exceeds session sandbox")
    {
        ("PermissionDenied", "E_PERMISSION")
    } else if lower.contains("not found")
        || lower.contains("unknown ")
        || lower.contains("no such file")
    {
        ("NotFoundError", "E_NOT_FOUND")
    } else if lower.contains("invalid")
        || lower.contains("missing")
        || lower.contains("must ")
        || lower.contains("required")
    {
        ("InvalidInputError", "E_INVALID_INPUT")
    } else if lower.contains("http")
        || lower.contains("dns")
        || lower.contains("network")
        || lower.contains("connection")
    {
        ("NetworkError", "E_NETWORK")
    } else {
        ("ToolExecutionError", "E_TOOL_ERROR")
    }
}

#[cfg(test)]
mod tests {
    use super::classify_tool_error;

    #[test]
    fn classifies_common_tool_failures_into_structured_codes() {
        assert_eq!(
            classify_tool_error("Command timed out"),
            ("TimeoutError", "E_TIMEOUT")
        );
        assert_eq!(
            classify_tool_error("Requested sandbox_permissions exceeds session sandbox"),
            ("SandboxError", "E_SANDBOX")
        );
        assert_eq!(
            classify_tool_error("User denied tool approval"),
            ("PermissionDenied", "E_PERMISSION")
        );
        assert_eq!(
            classify_tool_error("Unknown tool `foo`"),
            ("NotFoundError", "E_NOT_FOUND")
        );
        assert_eq!(
            classify_tool_error("Missing `path`"),
            ("InvalidInputError", "E_INVALID_INPUT")
        );
    }
}
