use crate::types::{Mode, PlanItem, Settings};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};

type Handler = fn(&ToolCall<'_>) -> Result<Value>;

/// When a built-in tool is offered to the model.
#[derive(Clone, Copy)]
enum Offer {
    /// In every mode.
    Always,
    /// In every mode except Chat.
    BeyondChat,
    /// In Auto and Goal with workspace writes enabled.
    Writes,
    /// In Auto and Goal with command execution unlocked.
    Commands,
}
impl Offer {
    fn allows(self, settings: &Settings, cmd_enabled: bool) -> bool {
        let acting = matches!(settings.mode, Mode::Auto | Mode::Goal);
        match self {
            Offer::Always => true,
            Offer::BeyondChat => settings.mode != Mode::Chat,
            Offer::Writes => acting && settings.allow_writes,
            Offer::Commands => acting && cmd_enabled,
        }
    }
}
/// How a built-in tool is executed.
#[derive(Clone, Copy)]
enum Kind {
    /// Only inspects the connected context; Swarm members get these.
    Read(Handler),
    /// Changes workspace files.
    Write(Handler),
    /// Executed by the turn runtime (plan, commands), never by execute_scoped.
    Runtime,
}
/// One built-in tool: its schema, when it is offered and how it runs.
struct Tool {
    name: &'static str,
    description: &'static str,
    properties: fn() -> Value,
    required: &'static [&'static str],
    offer: Offer,
    kind: Kind,
}
impl Tool {
    fn schema(&self) -> Value {
        json!({"type":"function","function":{"name":self.name,"description":self.description,"parameters":{"type":"object","properties":(self.properties)(),"required":self.required,"additionalProperties":false}}})
    }
}
/// Every built-in tool, in the order its schema is offered. Adding a tool is
/// one entry here.
const TOOLS: &[Tool] = &[
    Tool {
        name: "list_files",
        description: "List one workspace directory (up to 200 entries).",
        properties: || json!({"path":{"type":"string"}}),
        required: &["path"],
        offer: Offer::Always,
        kind: Kind::Read(list_files),
    },
    Tool {
        name: "read_file",
        description: "Read a UTF-8 file (up to 8 MiB) with optional inclusive 1-based start_line/end_line. Output at most 128 KiB.",
        properties: || json!({"path":{"type":"string"},"start_line":{"type":"integer","minimum":1},"end_line":{"type":"integer","minimum":1}}),
        required: &["path"],
        offer: Offer::Always,
        kind: Kind::Read(read_file),
    },
    Tool {
        name: "set_plan",
        description: "Publish/update the durable task plan. Retain milestone IDs. Goal requires current base_revision, acceptance criteria for each milestone and reported evidence for completion. Completed Goal milestones cannot be silently removed, changed or repeated.",
        properties: || json!({"base_revision":{"type":"integer","minimum":0},"steps":{"type":"array","maxItems":30,"items":{"type":"object","properties":{"id":{"type":"string","maxLength":80},"title":{"type":"string"},"status":{"type":"string","enum":["pending","in_progress","completed"]},"acceptance":{"type":"array","maxItems":4,"items":{"type":"string"}},"evidence":{"type":"array","maxItems":4,"items":{"type":"string"}}},"required":["title","status"],"additionalProperties":false}}}),
        required: &["steps"],
        offer: Offer::BeyondChat,
        kind: Kind::Runtime,
    },
    Tool {
        name: "edit_file",
        description: "Replace one exact, unique non-empty fragment in an existing UTF-8 file. Fails if absent or ambiguous. Returns the actual diff.",
        properties: || json!({"path":{"type":"string"},"old_text":{"type":"string"},"new_text":{"type":"string"}}),
        required: &["path", "old_text", "new_text"],
        offer: Offer::Writes,
        kind: Kind::Write(edit_file),
    },
    Tool {
        name: "write_file",
        description: "Create or replace a UTF-8 file inside the workspace. Read existing content first. Cannot access hidden paths or leave the workspace.",
        properties: || json!({"path":{"type":"string"},"content":{"type":"string"}}),
        required: &["path", "content"],
        offer: Offer::Writes,
        kind: Kind::Write(write_file),
    },
    Tool {
        name: "run_command",
        description: "Run a shell command in the project root directory. Returns stdout, stderr and exit code. Timeout 30s by default (max 120s). Output truncated at 128 KiB.",
        properties: || json!({"command":{"type":"string"},"timeout":{"type":"integer","minimum":1,"maximum":120},"sandbox_permissions":{"type":"string","enum":["read_only","workspace_write","unsandboxed"]}}),
        required: &["command"],
        offer: Offer::Commands,
        kind: Kind::Runtime,
    },
    Tool {
        name: "agentgrep",
        description: "Search a context file or directory for literal text. Returns line numbers and preceding declaration hints (heuristic, not AST). Skips hidden files, symlinks and binary files. Bounded to 100 matches and 32 MiB scanned.",
        properties: || json!({"path":{"type":"string"},"query":{"type":"string","minLength":1,"maxLength":1000},"limit":{"type":"integer","minimum":1,"maximum":100}}),
        required: &["path", "query"],
        offer: Offer::Always,
        kind: Kind::Read(agentgrep),
    },
    Tool {
        name: "git_diff",
        description: "Show uncommitted changes in the git repository that contains a context path: `git diff` of the working tree, or of the index with staged=true, limited to that path. Read-only; output at most 128 KiB.",
        properties: || json!({"path":{"type":"string"},"staged":{"type":"boolean"}}),
        required: &["path"],
        offer: Offer::Always,
        kind: Kind::Read(git_diff),
    },
];
fn tool(name: &str) -> Option<&'static Tool> {
    TOOLS.iter().find(|tool| tool.name == name)
}
pub fn schemas(settings: &Settings, cmd_enabled: bool) -> Vec<Value> {
    TOOLS
        .iter()
        .filter(|tool| tool.offer.allows(settings, cmd_enabled))
        .map(Tool::schema)
        .collect()
}
pub(crate) fn resolve(root: &Path, path: &str, write: bool) -> Result<PathBuf> {
    let relative = Path::new(path);
    for c in relative.components() {
        match c {
            Component::CurDir => {}
            Component::Normal(s) if !s.to_string_lossy().starts_with('.') => {}
            _ => bail!("Only relative, non-hidden workspace paths are allowed"),
        }
    }
    let candidate = root.join(relative);
    let resolved = if candidate.exists() {
        candidate.canonicalize()?
    } else if write {
        let parent = candidate
            .parent()
            .context("Missing parent")?
            .canonicalize()?;
        parent.join(candidate.file_name().context("Missing file name")?)
    } else {
        bail!("File not found");
    };
    if !resolved.starts_with(root) {
        bail!("Path escapes workspace");
    }
    // Reject symlinks, including dangling links and links into the workspace.
    let mut current = root.to_path_buf();
    for c in relative.components() {
        current.push(c);
        if fs::symlink_metadata(&current).is_ok_and(|m| m.file_type().is_symlink()) {
            bail!("Symlinks are not available to chat tools");
        }
    }
    Ok(resolved)
}
/// Create the missing directories of a new file, one checked level at a
/// time: only plain, non-hidden names, never through a symlink or a file.
pub(crate) fn create_parents(root: &Path, path: &str) -> Result<()> {
    let relative = Path::new(path);
    let Some(parent) = relative.parent() else {
        return Ok(());
    };
    let mut current = root.to_path_buf();
    for (depth, c) in parent.components().enumerate() {
        match c {
            Component::CurDir => continue,
            Component::Normal(s) if !s.to_string_lossy().starts_with('.') && depth < 16 => {
                current.push(s)
            }
            _ => bail!("Only relative, non-hidden workspace paths are allowed"),
        }
        match fs::symlink_metadata(&current) {
            Ok(m) if m.file_type().is_symlink() => {
                bail!("Symlinks are not available to chat tools")
            }
            Ok(m) if !m.is_dir() => bail!("A parent of this path is a file"),
            Ok(_) => {}
            Err(_) => fs::create_dir(&current)?,
        }
    }
    Ok(())
}
// Shared across sessions: hold a path lock throughout each read-modify-write.
pub(crate) fn mutation_lock(path: &Path) -> std::sync::Arc<std::sync::Mutex<()>> {
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    static LOCKS: OnceLock<Mutex<std::collections::HashMap<PathBuf, Weak<Mutex<()>>>>> =
        OnceLock::new();
    let mut locks = LOCKS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    locks.retain(|_, lock| lock.strong_count() > 0);
    if let Some(lock) = locks.get(path).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(path.to_owned(), Arc::downgrade(&lock));
    lock
}

#[cfg(test)]
pub fn execute(root: &Path, settings: &Settings, name: &str, args: &Value) -> Result<Value> {
    execute_scoped(root, settings, name, args, None)
}
pub(crate) fn execute_scoped(
    root: &Path,
    settings: &Settings,
    name: &str,
    args: &Value,
    excluded: Option<&Path>,
) -> Result<Value> {
    let run = match tool(name).map(|tool| tool.kind) {
        Some(Kind::Read(run) | Kind::Write(run)) => run,
        Some(Kind::Runtime) | None => bail!("Unknown tool: {name}"),
    };
    run(&ToolCall {
        root,
        settings,
        args,
        excluded,
    })
}
/// What a built-in tool runs against: the resolved workspace root, the
/// turn's settings, the call's arguments and a directory hidden from search.
#[derive(Clone, Copy)]
struct ToolCall<'a> {
    root: &'a Path,
    settings: &'a Settings,
    args: &'a Value,
    excluded: Option<&'a Path>,
}
fn list_files(call: &ToolCall<'_>) -> Result<Value> {
    let ToolCall { root, args, .. } = *call;
    let path = resolve(
        root,
        args["path"].as_str().context("path is required")?,
        false,
    )?;
    let mut entries = vec![];
    for entry in fs::read_dir(path)?.take(201) {
        let e = entry?;
        let name = e.file_name().to_string_lossy().to_string();
        if !name.starts_with('.') {
            entries.push(json!({"name":name,"directory":e.file_type()?.is_dir()}));
        }
    }
    entries.sort_by_key(|v| v["name"].as_str().unwrap_or("").to_owned());
    let truncated = entries.len() > 200;
    entries.truncate(200);
    Ok(json!({"entries":entries,"truncated":truncated}))
}
fn read_file(call: &ToolCall<'_>) -> Result<Value> {
    let ToolCall { root, args, .. } = *call;
    let path = resolve(
        root,
        args["path"].as_str().context("path is required")?,
        false,
    )?;
    if !fs::metadata(&path)?.is_file() {
        bail!("Not a regular file");
    }
    let content = read_text(&path, 8 * 1024 * 1024)?;
    let lines: Vec<&str> = content.split_inclusive('\n').collect();
    let start = line_arg(args, "start_line")?.unwrap_or(1);
    let end = line_arg(args, "end_line")?.unwrap_or(lines.len().max(1));
    if end < start || start > lines.len().max(1) {
        bail!("Invalid line range for {} lines", lines.len());
    }
    let selected = lines
        .get(start - 1..end.min(lines.len()))
        .unwrap_or(&[])
        .concat();
    if selected.len() > 131072 {
        bail!("Output exceeds 128 KiB; request a smaller line range");
    }
    Ok(
        json!({"content":selected,"start_line":start,"end_line":end.min(lines.len()),"total_lines":lines.len()}),
    )
}
fn find_unique_trimmed_line_match(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    let needle_lines: Vec<&str> = needle
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).trim())
        .collect();
    if needle_lines.is_empty() || !needle_lines.iter().any(|l| !l.is_empty()) {
        return None;
    }
    let mut h_lines: Vec<(usize, usize, usize, &str)> = Vec::new();
    let mut offset = 0usize;
    for chunk in haystack.split_inclusive('\n') {
        let end_with_nl = offset + chunk.len();
        let line_no_nl = chunk
            .strip_suffix('\n')
            .unwrap_or(chunk)
            .strip_suffix('\r')
            .unwrap_or_else(|| chunk.strip_suffix('\n').unwrap_or(chunk));
        let end_without_nl = offset + line_no_nl.len();
        h_lines.push((offset, end_without_nl, end_with_nl, line_no_nl));
        offset = end_with_nl;
    }
    if h_lines.len() < needle_lines.len() {
        return None;
    }
    let needle_ends_nl = needle.ends_with('\n');
    let mut found: Vec<(usize, usize)> = Vec::new();
    for win_start in 0..=h_lines.len() - needle_lines.len() {
        let matches = h_lines[win_start..win_start + needle_lines.len()]
            .iter()
            .zip(needle_lines.iter())
            .all(|((_, _, _, h), n)| h.trim() == *n);
        if matches {
            let span_start = h_lines[win_start].0;
            let last = h_lines[win_start + needle_lines.len() - 1];
            let span_end = if needle_ends_nl { last.2 } else { last.1 };
            found.push((span_start, span_end));
            if found.len() > 1 {
                return None;
            }
        }
    }
    found.into_iter().next()
}

fn edit_file(call: &ToolCall<'_>) -> Result<Value> {
    let ToolCall {
        root,
        settings,
        args,
        ..
    } = *call;
    if !matches!(settings.mode, Mode::Auto | Mode::Goal) || !settings.allow_writes {
        bail!("Writing requires Auto or Goal mode and enabled workspace writes");
    }
    let name = args["path"].as_str().context("path is required")?;
    let path = resolve(root, name, false)?;
    let lock = mutation_lock(&path);
    let _guard = lock
        .lock()
        .map_err(|_| anyhow::anyhow!("File mutation lock poisoned"))?;
    let before = read_text(&path, 131072)?;
    let old = args["old_text"].as_str().context("old_text is required")?;
    let new = args["new_text"].as_str().context("new_text is required")?;
    if old.is_empty() {
        bail!("old_text must match exactly once; read the current file and include more context");
    }
    let (after, fuzzy_match) = if before.matches(old).count() == 1 {
        (before.replacen(old, new, 1), false)
    } else if before.matches(old).count() == 0 {
        let (start, end) = find_unique_trimmed_line_match(&before, old).context(
            "old_text must match exactly once; read the current file and include more context",
        )?;
        let mut updated = String::with_capacity(before.len() + new.len());
        updated.push_str(&before[..start]);
        updated.push_str(new);
        updated.push_str(&before[end..]);
        (updated, true)
    } else {
        bail!("old_text must match exactly once; read the current file and include more context");
    };
    if after.len() > 131072 {
        bail!("Write exceeds 128 KiB");
    }
    write_verified(&path, &after)?;
    let mut out = json!({
        "written": name,
        "bytes": after.len(),
        "diff": unified_diff(name, &before, &after),
        CHECKPOINT_KEY: checkpoint(&path, Some(&before), &after),
    });
    if fuzzy_match {
        out["fuzzy_match"] = json!(true);
    }
    Ok(out)
}

/// Result field that carries a write's undo record from the tool to the turn,
/// which stores it and removes it before the model sees the result.
pub(crate) const CHECKPOINT_KEY: &str = "_checkpoint";

fn checkpoint(path: &Path, before: Option<&str>, after: &str) -> Value {
    json!({
        "path": path.to_string_lossy(),
        "before": before,
        "after_sha256": crate::storage::hex_sha256(after.as_bytes()),
    })
}

/// Write `content` atomically via a temporary file and read it back: the
/// target must hold the exact bytes before the tool reports success.
pub(crate) fn write_verified(path: &Path, content: &str) -> Result<()> {
    let existing_perms = fs::metadata(path).ok().map(|m| m.permissions());
    crate::storage::atomic_write_bytes(path, content.as_bytes())?;
    if let Some(perms) = existing_perms {
        let _ = fs::set_permissions(path, perms);
    }
    let written = fs::read(path)?;
    if written != content.as_bytes() {
        bail!(
            "The file does not hold what was written ({} bytes read back, {} written); it may be changing under another program",
            written.len(),
            content.len()
        );
    }
    Ok(())
}
fn write_file(call: &ToolCall<'_>) -> Result<Value> {
    let ToolCall {
        root,
        settings,
        args,
        ..
    } = *call;
    if !matches!(settings.mode, Mode::Auto | Mode::Goal) || !settings.allow_writes {
        bail!("Writing requires Auto or Goal mode and enabled workspace writes");
    }
    create_parents(root, args["path"].as_str().context("path is required")?)?;
    let path = resolve(
        root,
        args["path"].as_str().context("path is required")?,
        true,
    )?;
    let lock = mutation_lock(&path);
    let _guard = lock
        .lock()
        .map_err(|_| anyhow::anyhow!("File mutation lock poisoned"))?;
    let content = args["content"].as_str().context("content is required")?;
    if content.len() > 131072 {
        bail!("Write exceeds 128 KiB");
    }
    if path.exists() && !path.is_file() {
        bail!("Not a regular file");
    }
    let existed = path.exists();
    let before = if existed {
        read_text(&path, 131072)?
    } else {
        String::new()
    };
    write_verified(&path, content)?;
    Ok(json!({
        "written": args["path"],
        "bytes": content.len(),
        "diff": unified_diff(args["path"].as_str().unwrap(), &before, content),
        CHECKPOINT_KEY: checkpoint(&path, existed.then_some(before.as_str()), content),
    }))
}
/// `git diff` for one path, run without a shell and without anything the
/// repository's config could turn into a program: no external diff tool, no
/// text conversion filters, no pager, no colour.
fn git_diff(call: &ToolCall<'_>) -> Result<Value> {
    let ToolCall { root, args, .. } = *call;
    let path = resolve(
        root,
        args["path"].as_str().context("path is required")?,
        false,
    )?;
    let staged = args
        .get("staged")
        .map(|v| v.as_bool().context("staged must be a boolean"))
        .transpose()?
        .unwrap_or(false);
    let dir = if path.is_dir() {
        path.clone()
    } else {
        path.parent().context("path has no parent")?.to_path_buf()
    };
    let mut command = std::process::Command::new("git");
    command
        .arg("-C")
        .arg(&dir)
        .args([
            "-c",
            "core.pager=cat",
            "-c",
            "diff.external=",
            "--no-pager",
            "diff",
        ])
        .args(["--no-color", "--no-ext-diff", "--no-textconv"]);
    if staged {
        command.arg("--cached");
    }
    let output = command
        .arg("--")
        .arg(&path)
        .env("GIT_PAGER", "cat")
        .env_remove("GIT_EXTERNAL_DIFF")
        .output()
        .context("git is not available")?;
    if !output.status.success() {
        bail!(
            "git diff failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    const LIMIT: usize = 131072;
    let truncated = output.stdout.len() > LIMIT;
    let shown = &output.stdout[..output.stdout.len().min(LIMIT)];
    Ok(json!({
        "diff": String::from_utf8_lossy(shown),
        "staged": staged,
        "truncated": truncated,
        "clean": output.stdout.is_empty(),
    }))
}
fn agentgrep(call: &ToolCall<'_>) -> Result<Value> {
    crate::code_search::search(call.root, call.args, call.excluded)
}

pub fn writes(name: &str) -> bool {
    tool(name).is_some_and(|tool| matches!(tool.kind, Kind::Write(_)))
}
/// Tools that only inspect the connected context. Swarm members get these.
pub fn reads(name: &str) -> bool {
    tool(name).is_some_and(|tool| matches!(tool.kind, Kind::Read(_)))
}
fn line_arg(args: &Value, key: &str) -> Result<Option<usize>> {
    match args.get(key) {
        None => Ok(None),
        Some(v) => Ok(Some(
            v.as_u64()
                .filter(|n| *n > 0 && *n <= usize::MAX as u64)
                .context("Line numbers must be positive integers")? as usize,
        )),
    }
}
pub(crate) fn read_text(path: &Path, max: usize) -> Result<String> {
    if !fs::metadata(path)?.is_file() {
        bail!("Not a regular file");
    }
    let f = fs::File::open(path)?;
    let mut bytes = Vec::new();
    f.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        bail!("File exceeds {} bytes", max);
    }
    String::from_utf8(bytes).context("Not a UTF-8 text file")
}
pub(crate) fn unified_diff(path: &str, before: &str, after: &str) -> String {
    if before == after {
        return String::new();
    }
    let a: Vec<_> = before.split_inclusive('\n').collect();
    let b: Vec<_> = after.split_inclusive('\n').collect();
    let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..]
        .iter()
        .rev()
        .zip(b[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let start = prefix.saturating_sub(3);
    let a_end = (a.len() - suffix + 3).min(a.len());
    let b_end = (b.len() - suffix + 3).min(b.len());
    let mut out = format!(
        "--- a/{path}\n+++ b/{path}\n@@ -{},{} +{},{} @@\n",
        if a_end == start { start } else { start + 1 },
        a_end - start,
        if b_end == start { start } else { start + 1 },
        b_end - start
    );
    let mut emit = |sign: char, line: &str| {
        out.push(sign);
        out.push_str(line);
        if !line.ends_with('\n') {
            out.push_str("\n\\ No newline at end of file\n");
        }
    };
    for line in &a[start..prefix] {
        emit(' ', line);
    }
    for line in &a[prefix..a.len() - suffix] {
        emit('-', line);
    }
    for line in &b[prefix..b.len() - suffix] {
        emit('+', line);
    }
    for line in &a[a.len() - suffix..a_end] {
        emit(' ', line);
    }
    out
}
pub fn parse_plan(args: &Value) -> Result<Vec<PlanItem>> {
    let items: Vec<PlanItem> = serde_json::from_value(args["steps"].clone())?;
    if items.is_empty() {
        bail!("Invalid plan");
    }
    crate::plan::validate_steps(&items)?;
    Ok(items)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plan_enforces_read_only_even_with_write_flag() {
        let s = Settings {
            guardrails: None,
            prepared_guardrails: None,
            verbosity: crate::types::Verbosity::Normal,
            project_id: "default".into(),
            provider: "test".into(),
            model: "test".into(),
            mode: Mode::Plan,
            max_steps: 5,
            max_output_tokens: 8192,
            allow_writes: true,
            swarm: Default::default(),
            auto_compact: true,
            compact_threshold: 24000,
            json_mode: false,
            reasoning_effort: None,
            sandbox_mode: Default::default(),
            approval_policy: Default::default(),
            permission_preset: None,
            team_mode: false,
            budget: Default::default(),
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
        };
        assert_eq!(schemas(&s, false).len(), 5);
        assert!(execute(
            Path::new("/tmp"),
            &s,
            "write_file",
            &json!({"path":"should-not-exist","content":"bad"})
        )
        .is_err());
    }
    #[test]
    fn ranges_and_precise_edits_preserve_surrounding_text() {
        let root = std::env::temp_dir().join(format!(
            "studio-edit-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        fs::write(root.join("sample.txt"), "first\nunique\nlast\n").unwrap();
        let mut settings: Settings = serde_json::from_value(
            json!({"provider":"local","model":"test","mode":"auto","allow_writes":true}),
        )
        .unwrap();
        let range = execute(
            &root,
            &settings,
            "read_file",
            &json!({"path":"sample.txt","start_line":2,"end_line":2}),
        )
        .unwrap();
        assert_eq!(range["content"], "unique\n");
        assert_eq!(range["total_lines"], 3);
        assert!(execute(
            &root,
            &settings,
            "read_file",
            &json!({"path":"sample.txt","start_line":0})
        )
        .is_err());
        let args = json!({"path":"sample.txt","old_text":"unique","new_text":"changed"});
        let result = execute(&root, &settings, "edit_file", &args).unwrap();
        assert_eq!(
            fs::read_to_string(root.join("sample.txt")).unwrap(),
            "first\nchanged\nlast\n"
        );
        assert!(result["diff"]
            .as_str()
            .unwrap()
            .contains("-unique\n+changed\n"));
        assert!(execute(&root, &settings, "edit_file", &args).is_err());
        fs::write(root.join("sample.txt"), "same same").unwrap();
        assert!(execute(
            &root,
            &settings,
            "edit_file",
            &json!({"path":"sample.txt","old_text":"same","new_text":"x"})
        )
        .is_err());
        settings.mode = Mode::Plan;
        assert!(execute(&root, &settings, "edit_file", &args).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn diff_handles_empty_files_and_missing_newlines() {
        assert_eq!(
            unified_diff("x", "", "new\n"),
            "--- a/x\n+++ b/x\n@@ -0,0 +1,1 @@\n+new\n"
        );
        assert_eq!(
            unified_diff("x", "old\n", ""),
            "--- a/x\n+++ b/x\n@@ -1,1 +0,0 @@\n-old\n"
        );
        assert!(unified_diff("x", "old", "new")
            .contains("-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n"));
        assert!(unified_diff("x", "same", "same").is_empty());
    }
    #[test]
    fn traversal_and_hidden_paths_are_rejected() {
        for p in [
            "../private",
            "/etc/passwd",
            ".env",
            "src/../../x",
            "src/.git/config",
        ] {
            assert!(resolve(Path::new("/tmp"), p, false).is_err(), "{p}");
        }
    }
    #[test]
    fn swarm_members_are_read_only_even_with_write_flag() {
        let mut s: Settings = serde_json::from_value(json!({
            "provider": "test",
            "model": "test",
            "mode": "swarm",
            "allow_writes": true
        }))
        .unwrap();
        assert!(matches!(s.mode, Mode::Swarm));
        assert_eq!(schemas(&s, false).len(), 5);
        assert!(execute(
            Path::new("/tmp"),
            &s,
            "write_file",
            &json!({"path": "should-not-exist", "content": "bad"})
        )
        .is_err());
        s.mode = Mode::Chat;
        assert_eq!(schemas(&s, false).len(), 4);
    }
    #[test]
    fn concurrent_edits_preserve_every_change() {
        let root = std::env::temp_dir().join(format!(
            "allpaka-concurrent-edits-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        std::fs::write(root.join("file.txt"), "ANCHOR").unwrap();
        let settings: Settings = serde_json::from_value(
            json!({"provider":"test","model":"test","mode":"auto","allow_writes":true}),
        )
        .unwrap();
        std::thread::scope(|scope| {
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(32));
            for index in 0..32 {
                let barrier = barrier.clone();
                let root = &root;
                let settings = &settings;
                scope.spawn(move || {
                    barrier.wait();
                    execute(root, settings, "edit_file", &json!({"path":"file.txt","old_text":"ANCHOR","new_text":format!("change-{index}\nANCHOR")})).unwrap();
                });
            }
        });
        let content = std::fs::read_to_string(root.join("file.txt")).unwrap();
        let changes: std::collections::HashSet<_> = content.lines().collect();
        for index in 0..32 {
            assert!(changes.contains(format!("change-{index}").as_str()));
        }
        assert_eq!(changes.len(), 33);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn writes_create_checked_parent_directories() {
        let root =
            std::env::temp_dir().join(format!("studio-parents-{}", crate::evaluation::new_id()));
        fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let mut s: Settings = serde_json::from_value(
            json!({"provider":"t","model":"t","mode":"auto","allow_writes":true}),
        )
        .unwrap();
        s.max_steps = 5;
        execute(
            &root,
            &s,
            "write_file",
            &json!({"path":"skills/new/SKILL.md","content":"x"}),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(root.join("skills/new/SKILL.md")).unwrap(),
            "x"
        );
        assert!(execute(
            &root,
            &s,
            "write_file",
            &json!({"path":".hidden/a","content":"x"})
        )
        .is_err());
        assert!(execute(
            &root,
            &s,
            "write_file",
            &json!({"path":"skills/new/SKILL.md/a","content":"x"})
        )
        .is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(std::env::temp_dir(), root.join("link")).unwrap();
            assert!(execute(
                &root,
                &s,
                "write_file",
                &json!({"path":"link/escape/a","content":"x"})
            )
            .is_err());
            assert!(!std::env::temp_dir().join("escape").exists());
        }
        assert!(!root.join(".hidden").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
#[cfg(test)]
mod registry {
    use super::*;
    fn offered(mode: &str, allow_writes: bool, cmd_enabled: bool) -> Vec<String> {
        let settings: Settings = serde_json::from_value(json!({"provider":"p","model":"m","project_id":"x","mode":mode,"allow_writes":allow_writes})).unwrap();
        schemas(&settings, cmd_enabled)
            .iter()
            .map(|schema| schema["function"]["name"].as_str().unwrap().to_owned())
            .collect()
    }
    /// The diff of a real repository: a change shows, a clean tree says so,
    /// and staged changes are reported only when asked for.
    #[test]
    fn git_diff_reports_working_tree_and_index_changes() {
        let root =
            std::env::temp_dir().join(format!("allpaka-gitdiff-{}", crate::evaluation::new_id()));
        fs::create_dir_all(&root).unwrap();
        // The temp directory may be reached through a short or linked name.
        let root = root.canonicalize().unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&root)
                .args(args)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "test@example.invalid"]);
        git(&["config", "user.name", "test"]);
        fs::write(
            root.join("a.txt"),
            "one
",
        )
        .unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-q", "-m", "init"]);
        let settings: Settings =
            serde_json::from_value(json!({"provider": "local", "model": "mock"})).unwrap();
        let diff = |staged: bool| {
            execute(
                &root,
                &settings,
                "git_diff",
                &json!({"path": "a.txt", "staged": staged}),
            )
            .unwrap()
        };
        assert_eq!(diff(false)["clean"], true);
        fs::write(
            root.join("a.txt"),
            "one
two
",
        )
        .unwrap();
        let unstaged = diff(false);
        assert!(
            unstaged["diff"].as_str().unwrap().contains("+two"),
            "{unstaged}"
        );
        assert_eq!(diff(true)["clean"], true);
        git(&["add", "a.txt"]);
        assert!(diff(true)["diff"].as_str().unwrap().contains("+two"));
        assert_eq!(diff(false)["clean"], true);
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn offers_tools_by_mode_in_a_stable_order() {
        let read_only = ["list_files", "read_file", "agentgrep", "git_diff"];
        assert_eq!(offered("chat", true, true), read_only);
        assert_eq!(
            offered("plan", true, true),
            [
                "list_files",
                "read_file",
                "set_plan",
                "agentgrep",
                "git_diff"
            ]
        );
        assert_eq!(
            offered("swarm", true, true),
            [
                "list_files",
                "read_file",
                "set_plan",
                "agentgrep",
                "git_diff"
            ]
        );
        assert_eq!(
            offered("auto", false, false),
            [
                "list_files",
                "read_file",
                "set_plan",
                "agentgrep",
                "git_diff"
            ]
        );
        assert_eq!(
            offered("goal", true, true),
            [
                "list_files",
                "read_file",
                "set_plan",
                "edit_file",
                "write_file",
                "run_command",
                "agentgrep",
                "git_diff"
            ]
        );
    }
    #[test]
    fn runtime_tools_are_not_executed_here_and_access_follows_the_table() {
        let mut names: Vec<_> = TOOLS.iter().map(|tool| tool.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), TOOLS.len(), "tool names must be unique");
        let root = std::env::temp_dir();
        let settings: Settings = serde_json::from_value(
            json!({"provider":"p","model":"m","project_id":"x","mode":"goal","allow_writes":true}),
        )
        .unwrap();
        for name in ["set_plan", "run_command", "missing"] {
            let error = execute(&root, &settings, name, &json!({})).unwrap_err();
            assert_eq!(error.to_string(), format!("Unknown tool: {name}"));
        }
        for name in ["list_files", "read_file", "agentgrep", "git_diff"] {
            assert!(reads(name) && !writes(name), "{name}");
        }
        for name in ["edit_file", "write_file"] {
            assert!(writes(name) && !reads(name), "{name}");
        }
        for name in ["set_plan", "run_command", "missing"] {
            assert!(!reads(name) && !writes(name), "{name}");
        }
    }
    #[test]
    fn write_verified_atomically_replaces_file_and_preserves_mode() {
        let dir = std::env::temp_dir().join(format!(
            "allpaka-write-verified-{}",
            crate::evaluation::new_id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("script.sh");
        write_verified(&path, "#!/bin/sh\necho one\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).unwrap();
        }
        write_verified(&path, "#!/bin/sh\necho two\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "#!/bin/sh\necho two\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o755
            );
        }
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn edit_file_supports_unique_whitespace_tolerant_match_and_rejects_ambiguous() {
        let dir = std::env::temp_dir().join(format!(
            "allpaka-fuzzy-edit-{}",
            crate::evaluation::new_id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let path = dir.join("sample.rs");
        fs::write(&path, "fn main() {\n    let x = 1;\n    let y = 2;\n}\n").unwrap();

        let mut s: Settings = serde_json::from_value(json!({
            "provider": "test",
            "model": "test",
            "project_id": "default",
            "mode": "auto",
            "allow_writes": true
        }))
        .unwrap();
        s.allow_writes = true;

        // Indentation differs (8 spaces instead of 4), but matches uniquely line-trimmed
        let res = execute_scoped(
            &dir,
            &s,
            "edit_file",
            &json!({
                "path": "sample.rs",
                "old_text": "        let x = 1;\n        let y = 2;",
                "new_text": "    let x = 10;\n    let y = 20;"
            }),
            None,
        )
        .unwrap();
        assert_eq!(res["fuzzy_match"], json!(true));
        let updated = fs::read_to_string(&path).unwrap();
        assert!(updated.contains("let x = 10;\n    let y = 20;"));

        // Duplicate line block must be rejected rather than guessing
        fs::write(&path, "  foo();\n  foo();\n").unwrap();
        assert!(execute_scoped(
            &dir,
            &s,
            "edit_file",
            &json!({ "path": "sample.rs", "old_text": "foo();", "new_text": "bar();" }),
            None,
        )
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
